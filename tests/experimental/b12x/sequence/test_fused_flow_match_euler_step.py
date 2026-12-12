# SPDX-License-Identifier: Apache-2.0

"""CPU, offline-SM120-compile, and SM120 GPU tests for ``b12x.sequence._fused_flow_match_euler_step``."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
import json
from types import SimpleNamespace
from unittest.mock import Mock
import weakref

import pytest
import torch

from b12x._lib import compile_plan, program_cache
from b12x._lib.compile_plan import (
    DeferredCuTeKernel,
    ProgramKey,
    evict_planning_artifacts,
    observe_programs,
    program_keys,
    retain_compiled_programs,
)
from b12x._lib.program_cache import (
    discard_added_programs,
    evict_unretained,
    program_cache_snapshot,
)
from b12x._lib.runtime_control import (
    KernelResolutionFrozenError,
    kernel_resolution_guard,
)
from b12x.preparation import plan_compile_jobs
from b12x.sequence import _fused_flow_match_euler_step as mod
from b12x.sequence._fused_flow_match_euler_step import (
    CompiledFlowMatchEulerStep,
    DEFAULT_THREADS_PER_BLOCK,
    FusedFlowMatchEulerStepKernel,
    FusedFlowMatchEulerStepKey,
    MAX_GRID_X,
    _check_output_aliasing,
    clear_caches,
    compile_fused_flow_match_euler_step,
    compute_grid_x,
    compute_shifted_sigmas_reference,
    fused_flow_match_euler_step,
    fused_flow_match_euler_step_reference,
    is_supported,
    plan_fused_flow_match_euler_step,
    program_cache_size,
    validate_flow_match_euler_config,
)

TARGET_SHAPES = (
    (1, 4096, 64),  # 1024x1024
    (1, 3840, 64),  # 1280x768
    (1, 6144, 64),  # 1536x1024
    (1, 16384, 64),  # 2048x2048
)


def _require_sm12x() -> torch.device:
    if not torch.cuda.is_available() or not is_supported():
        pytest.skip("SM120/SM121 CUDA device required")
    return torch.device("cuda", torch.cuda.current_device())


def _compiled_stub(program: ProgramKey) -> Mock:
    return Mock(__b12x_programs__=(program,), __b12x_dependencies__=())


@contextmanager
def _isolated_mapping_cache(monkeypatch, cache: dict):
    entries = [entry for entry in program_cache._MAPPING_CACHES if entry[0] is cache]
    assert len(entries) == 1, "mapping cache must be registered exactly once"
    _, mirrors, lock = entries[0]
    guard = lock if lock is not None else nullcontext()
    with guard:
        saved_cache = dict(cache)
        saved_mirrors = [dict(mirror) for mirror in mirrors]
        cache.clear()
        for mirror in mirrors:
            mirror.clear()
    monkeypatch.setattr(program_cache, "_CACHES", weakref.WeakSet())
    monkeypatch.setattr(program_cache, "_MAPPING_CACHES", entries)
    try:
        yield mirrors, lock
    finally:
        with guard:
            cache.clear()
            cache.update(saved_cache)
            for mirror, saved in zip(mirrors, saved_mirrors, strict=True):
                mirror.clear()
                mirror.update(saved)


# ---------------------------------------------------------------------------
# CPU tests (deterministic on both CPU-only and live SM120 GPU hosts)
# ---------------------------------------------------------------------------


def test_is_supported_validation_cpu(monkeypatch) -> None:
    # Deterministic False on BOTH CPU-only and live SM120 GPU hosts.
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
            torch.device("cuda", 0),
        ):
            assert is_supported(valid_dev) is False

    # Valid vs invalid devices when CUDA + SM120 are mocked available.
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setattr(torch.cuda, "device_count", lambda: 2)
        mp.setattr(mod, "default_is_supported", lambda device=None: True)
        for ok_dev in (
            None,
            0,
            1,
            "cuda",
            "cuda:0",
            "cuda:1",
            torch.device("cuda"),
            torch.device("cuda", 0),
            torch.device("cuda", 1),
        ):
            assert is_supported(ok_dev) is True

        for bad_dev in (
            True,
            False,
            -1,
            2,
            256,
            1024,
            "cuda:2",
            "cuda:256",
            "cuda:-1",
            "cuda:abc",
            "cuda:",
            "cuda:0:1",
            "cuda:+0",
            "cuda: 0",
            "cpu",
            "mps",
            "",
            1.5,
            object(),
            torch.device("cpu"),
            torch.device("cuda", 2),
        ):
            assert is_supported(bad_dev) is False

    # Never raises even if underlying default_is_supported raises RuntimeError/ValueError.
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setattr(torch.cuda, "device_count", lambda: 1)

        def _boom(device=None):
            raise RuntimeError("simulated accelerator error")

        mp.setattr(mod, "default_is_supported", _boom)
        assert is_supported(0) is False
        assert is_supported("cuda:0") is False


def test_strict_int_bool_and_config_validation_cpu() -> None:
    # Strict int (non-bool) checks.
    for bad_int in (True, False, 256.0, "256"):
        with pytest.raises(TypeError, match="int"):
            FusedFlowMatchEulerStepKernel(threads_per_block=bad_int)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="int"):
            compute_grid_x(bad_int)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="int"):
            compute_grid_x(1024, threads_per_block=bad_int)  # type: ignore[arg-type]

    # Strict bool checks.
    for bad_bool in (0, 1, "true", None):
        with pytest.raises(TypeError, match="bool"):
            FusedFlowMatchEulerStepKernel(use_pdl=bad_bool)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="bool"):
            FusedFlowMatchEulerStepKernel(fast_math=bad_bool)  # type: ignore[arg-type]

    # Reject bool device and malformed device strings in compile.
    for bad_dev in (True, False):
        with pytest.raises(TypeError, match="CUDA device"):
            compile_fused_flow_match_euler_step(device=bad_dev)
    for bad_dev in ("cuda:256", "cuda:-1", "cuda:abc", "cuda:", "cpu", -1, 256):
        with pytest.raises(ValueError):
            compile_fused_flow_match_euler_step(device=bad_dev)

    # Config value validation.
    with pytest.raises(ValueError, match="model_out_dtype"):
        validate_flow_match_euler_config(model_out_dtype="fp8")
    with pytest.raises(ValueError, match="out_dtype"):
        validate_flow_match_euler_config(out_dtype="int8")
    with pytest.raises(ValueError, match="schedule_mode"):
        validate_flow_match_euler_config(schedule_mode="cosine")
    with pytest.raises(ValueError, match="step_index_dtype"):
        validate_flow_match_euler_config(
            schedule_mode="step_index", step_index_dtype="u16"
        )
    with pytest.raises(ValueError, match="unscale_mode"):
        validate_flow_match_euler_config(unscale_mode="affine")
    with pytest.raises(ValueError, match="threads_per_block"):
        validate_flow_match_euler_config(threads_per_block=64)

    # Dynamic grid_x sizing including 64-bit large spatial tensors.
    assert compute_grid_x(0) == 0
    assert compute_grid_x(1) == 1
    assert compute_grid_x(8) == 1
    assert compute_grid_x(4096 * 64) == 128
    assert compute_grid_x(3840 * 64) == 120
    assert compute_grid_x(6144 * 64) == 192
    assert compute_grid_x(16384 * 64) == 512
    assert compute_grid_x(3_000_000_000) == MAX_GRID_X
    with pytest.raises(ValueError, match="non-negative"):
        compute_grid_x(-1)

    # Launcher/reference argument validation.
    lat = torch.randn((1, 8, 16), dtype=torch.float32)
    mo = torch.randn((1, 8, 16), dtype=torch.bfloat16)
    sk = torch.tensor(0.5, dtype=torch.float32)
    sn = torch.tensor(0.4, dtype=torch.float32)
    ki = torch.tensor(1, dtype=torch.int32)
    ni = torch.tensor(10, dtype=torch.int32)

    with pytest.raises(ValueError, match="not both"):
        fused_flow_match_euler_step_reference(
            latents=lat,
            model_out=mo,
            sigma_k=sk,
            sigma_next=sn,
            step_index=ki,
            step_count=ni,
        )
    with pytest.raises(ValueError, match="Must provide"):
        fused_flow_match_euler_step_reference(latents=lat, model_out=mo)
    with pytest.raises(ValueError, match="shift is only valid"):
        fused_flow_match_euler_step_reference(
            latents=lat, model_out=mo, sigma_k=sk, sigma_next=sn, shift=3.0
        )
    with pytest.raises(ValueError, match="shift must be > 0"):
        fused_flow_match_euler_step_reference(
            latents=lat, model_out=mo, step_index=ki, step_count=ni, shift=0.0
        )
    with pytest.raises(ValueError, match="scaling_factor must be non-zero"):
        fused_flow_match_euler_step_reference(
            latents=lat,
            model_out=mo,
            sigma_k=sk,
            sigma_next=sn,
            scaling_factor=0.0,
        )
    with pytest.raises(ValueError, match="Cannot combine"):
        fused_flow_match_euler_step_reference(
            latents=lat,
            model_out=mo,
            sigma_k=sk,
            sigma_next=sn,
            scaling_factor=0.3611,
            channel_std=torch.ones(16),
            channel_mean=torch.zeros(16),
        )
    with pytest.raises(TypeError, match="channel_dim"):
        fused_flow_match_euler_step_reference(
            latents=lat,
            model_out=mo,
            sigma_k=sk,
            sigma_next=sn,
            channel_dim=True,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="contiguous"):
        fused_flow_match_euler_step_reference(
            latents=lat.transpose(1, 2),
            model_out=mo.transpose(1, 2).contiguous(),
            sigma_k=sk,
            sigma_next=sn,
        )


@pytest.mark.parametrize("shape", TARGET_SHAPES)
def test_reference_all_dits_and_target_shapes_cpu(shape: tuple[int, ...]) -> None:
    torch.manual_seed(17 + shape[1])
    c = shape[-1]
    lat = torch.randn(shape, dtype=torch.float32)

    # 1. FLUX: velocity_sign=+1.0, sigmas schedule, none and scalar unscale.
    for mo_dtype in (torch.bfloat16, torch.float16, torch.float32):
        mo = torch.randn(shape, dtype=torch.float32).to(mo_dtype)
        sk = torch.tensor(0.625, dtype=torch.float32)
        sn = torch.tensor(0.500, dtype=torch.float32)
        out_step = fused_flow_match_euler_step_reference(
            latents=lat,
            model_out=mo,
            sigma_k=sk,
            sigma_next=sn,
            velocity_sign=1.0,
        )
        expected_step = lat + (sn - sk) * mo.float()
        torch.testing.assert_close(out_step, expected_step, atol=0.0, rtol=0.0)

        out_term = fused_flow_match_euler_step_reference(
            latents=lat,
            model_out=mo,
            sigma_k=sk,
            sigma_next=torch.tensor(0.0, dtype=torch.float32),
            velocity_sign=1.0,
            scaling_factor=0.3611,
            shift_factor=0.1159,
            out_dtype=torch.bfloat16,
        )
        expected_term = ((lat + (0.0 - sk) * mo.float()) / 0.3611 + 0.1159).to(
            torch.bfloat16
        )
        torch.testing.assert_close(out_term, expected_term, atol=0.0, rtol=0.0)

    # 2. Qwen-Image: velocity_sign=+1.0, shifted step_index (i32 & i64), per-channel affine.
    mo_bf16 = torch.randn(shape, dtype=torch.bfloat16)
    std = torch.rand((c,), dtype=torch.float32) * 0.5 + 0.5
    mean = torch.randn((c,), dtype=torch.float32) * 0.25
    for idx_dtype in (torch.int32, torch.int64):
        step_k = torch.tensor([27], dtype=idx_dtype)
        step_n = torch.tensor([28], dtype=idx_dtype)
        out_qwen = fused_flow_match_euler_step_reference(
            latents=lat,
            model_out=mo_bf16,
            step_index=step_k,
            step_count=step_n,
            shift=2.2,
            velocity_sign=1.0,
            channel_std=std,
            channel_mean=mean,
            out_dtype=torch.float32,
        )
        sk_ref, sn_ref = compute_shifted_sigmas_reference(step_k, step_n, shift=2.2)
        assert float(sn_ref.item()) == 0.0
        expected_qwen = (lat + (sn_ref - sk_ref) * mo_bf16.float()) * std.view(
            1, 1, c
        ) + mean.view(1, 1, c)
        torch.testing.assert_close(out_qwen, expected_qwen, atol=0.0, rtol=0.0)

    # 3. Z-Image: velocity_sign=-1.0, shift=3.0, exact opposite velocity update vs +1.0.
    step_k = torch.tensor(4, dtype=torch.int32)
    step_n = torch.tensor(9, dtype=torch.int32)
    out_z_neg = fused_flow_match_euler_step_reference(
        latents=lat,
        model_out=mo_bf16,
        step_index=step_k,
        step_count=step_n,
        shift=3.0,
        velocity_sign=-1.0,
    )
    out_z_pos = fused_flow_match_euler_step_reference(
        latents=lat,
        model_out=-mo_bf16,
        step_index=step_k,
        step_count=step_n,
        shift=3.0,
        velocity_sign=1.0,
    )
    torch.testing.assert_close(out_z_neg, out_z_pos, atol=0.0, rtol=0.0)


def test_reference_edge_cases_tails_nchw_and_schedule_boundaries_cpu() -> None:
    # Schedule boundary identities.
    s0, s1 = compute_shifted_sigmas_reference(
        torch.tensor(0, dtype=torch.int32),
        torch.tensor(28, dtype=torch.int32),
        shift=3.0,
    )
    assert float(s0.item()) == pytest.approx(1.0, abs=1e-7)
    assert 0.0 < float(s1.item()) < 1.0

    # Single-step schedule N=1, k=0 -> sigma_k=1.0, sigma_next=0.0.
    s_start, s_end = compute_shifted_sigmas_reference(
        torch.tensor(0, dtype=torch.int32),
        torch.tensor(1, dtype=torch.int32),
        shift=3.0,
    )
    assert float(s_start.item()) == 1.0
    assert float(s_end.item()) == 0.0

    # Unshifted shift=1.0 matches linear grid exactly.
    lin_k, lin_next = compute_shifted_sigmas_reference(
        torch.tensor(3, dtype=torch.int32),
        torch.tensor(8, dtype=torch.int32),
        shift=1.0,
    )
    assert float(lin_k.item()) == pytest.approx(5.0 / 8.0, abs=1e-7)
    assert float(lin_next.item()) == pytest.approx(4.0 / 8.0, abs=1e-7)

    # Non-positive step_count safely yields zero sigmas (no division by zero).
    z0, z1 = compute_shifted_sigmas_reference(
        torch.tensor(0, dtype=torch.int32),
        torch.tensor(0, dtype=torch.int32),
        shift=3.0,
    )
    assert float(z0.item()) == 0.0 and float(z1.item()) == 0.0
    for k in (-1, 10, 14, 2**63 - 1):
        sk, sn = compute_shifted_sigmas_reference(
            torch.tensor(k), torch.tensor(10), shift=3.0
        )
        assert sk.item() == sn.item() == 0.0

    # Odd tail shapes, C=4 wrap, NCHW channel_dim=1, and empty tensors.
    for shape, ch_dim in (
        ((1, 1, 7), -1),
        ((2, 13, 17), -1),
        ((3, 5, 4), -1),
        ((2, 16, 8, 8), 1),
        ((1, 7, 3, 5), 1),
    ):
        lat = torch.randn(shape, dtype=torch.float32)
        mo = torch.randn(shape, dtype=torch.float16)
        c = shape[ch_dim]
        std = torch.rand((c,), dtype=torch.float32) + 0.2
        mean = torch.randn((c,), dtype=torch.float32) * 0.1
        sk = torch.tensor(0.75, dtype=torch.float32)
        sn = torch.tensor(0.25, dtype=torch.float32)
        out = fused_flow_match_euler_step_reference(
            latents=lat,
            model_out=mo,
            sigma_k=sk,
            sigma_next=sn,
            channel_std=std,
            channel_mean=mean,
            channel_dim=ch_dim,
            out_dtype=torch.float16,
        )
        view = [1] * len(shape)
        view[ch_dim] = c
        expected = (
            (lat + (sn - sk) * mo.float()) * std.view(view) + mean.view(view)
        ).to(torch.float16)
        torch.testing.assert_close(out, expected, atol=0.0, rtol=0.0)

    # Empty tensor returns empty tensor with requested dtype.
    empty_lat = torch.empty((0, 64), dtype=torch.float32)
    empty_mo = torch.empty((0, 64), dtype=torch.bfloat16)
    empty_out = fused_flow_match_euler_step_reference(
        latents=empty_lat,
        model_out=empty_mo,
        sigma_k=torch.tensor(0.5, dtype=torch.float32),
        sigma_next=torch.tensor(0.0, dtype=torch.float32),
        out_dtype=torch.bfloat16,
    )
    assert empty_out.shape == (0, 64) and empty_out.dtype == torch.bfloat16


def test_benchmark_unfused_baselines_and_dry_run_cpu(tmp_path) -> None:
    from benchmarks.experimental.b12x import bench_fused_flow_match_euler_step as bench

    # Verify default CLI fast_math is False.
    parsed = bench.parse_args(["--dry-run"])
    assert parsed.fast_math is False
    assert parsed.cold_l2 is False

    # Directly exercise benchmark _unfused_flow_match_euler_step against reference on CPU
    # across every realistic target shape in DEFAULT_CASES.
    seen_shapes: set[tuple[int, ...]] = set()
    for idx, case in enumerate(bench.DEFAULT_CASES):
        seen_shapes.add(case.shape)
        inputs = bench._make_case_inputs(
            case, device=torch.device("cpu"), seed=500 + idx
        )
        lat = inputs["latents_init"].clone()
        out_unfused = (
            lat
            if case.in_place and case.out_dtype == "fp32"
            else torch.empty(
                case.shape, dtype=inputs["out_dtype"], device=torch.device("cpu")
            )
        )
        bench._unfused_flow_match_euler_step(
            latents=lat,
            model_out=inputs["model_out"],
            out=out_unfused,
            sigma_k=inputs["sigma_k"],
            sigma_next=inputs["sigma_next"],
            step_index=inputs["step_index"],
            step_count=inputs["step_count"],
            shift=case.shift,
            velocity_sign=case.velocity_sign,
            unscale_mode=case.unscale_mode,
            scaling_factor=case.scaling_factor,
            shift_factor=case.shift_factor,
            channel_std_view=inputs["channel_std_view"],
            channel_mean_view=inputs["channel_mean_view"],
        )
        ref = fused_flow_match_euler_step_reference(
            latents=inputs["latents_init"],
            model_out=inputs["model_out"],
            **bench._case_kwargs(case, inputs),
        )
        atol = 1e-6 if case.out_dtype == "fp32" else 1e-2
        rtol = 1e-6 if case.out_dtype == "fp32" else 1e-2
        torch.testing.assert_close(out_unfused, ref, atol=atol, rtol=rtol)

    assert set(TARGET_SHAPES) <= seen_shapes

    # Exercise --dry-run --cold-l2 --json-out on a nested non-existent directory.
    nested_cold = tmp_path / "nested" / "cold_dir" / "dry_cold.json"
    bench.main(["--dry-run", "--cold-l2", "--json-out", str(nested_cold)])
    assert nested_cold.is_file()
    cold_payload = json.loads(nested_cold.read_text(encoding="utf-8"))
    assert cold_payload["mode"] == "dry_run"
    assert cold_payload["baseline_label"] == "eager_unfused_pytorch"
    assert cold_payload["fast_math"] is False
    assert cold_payload["cold_l2"] is True
    assert cold_payload["l2_flush_bytes"] > 0
    assert len(cold_payload["cases"]) == len(bench.DEFAULT_CASES)
    assert all(c["cpu_baseline_parity"] is True for c in cold_payload["cases"])

    # Exercise --output alias in warm dry-run mode.
    nested_warm = tmp_path / "nested" / "warm_dir" / "dry_warm.json"
    bench.main(["--dry-run", "--output", str(nested_warm)])
    assert nested_warm.is_file()
    warm_payload = json.loads(nested_warm.read_text(encoding="utf-8"))
    assert warm_payload["cold_l2"] is False
    assert warm_payload["l2_flush_bytes"] == 0


def test_dynamic_grid_x_cache_reuse_cpu(monkeypatch) -> None:
    """Verify dynamic runtime grid_x and cache-size == 1 across varying B/S/C."""
    program = ProgramKey("cute", "test-flow-match-dynamic-grid")
    compiled_stub = _compiled_stub(program)
    compile_mock = Mock(return_value=compiled_stub)
    launched_args: list[tuple[int, int, int, int]] = []

    def _fake_run_compiled(prog, args):
        assert prog is compiled_stub
        # Trailing scalar args: (..., num_elements, num_channels, spatial_size, grid_x, stream)
        num_el, num_ch, spatial_sz, gx = args[-5], args[-4], args[-3], args[-2]
        launched_args.append((int(num_el), int(num_ch), int(spatial_sz), int(gx)))

    real_validate = mod._validate_and_resolve_inputs

    def _cpu_allow_validate(**kwargs):
        kwargs["require_cuda"] = False
        return real_validate(**kwargs)

    with _isolated_mapping_cache(monkeypatch, mod._PROGRAM_CACHE):
        monkeypatch.setattr(mod, "b12x_compile", compile_mock)
        monkeypatch.setattr(mod, "run_compiled", _fake_run_compiled)
        monkeypatch.setattr(mod, "load_programs", lambda x: x)
        monkeypatch.setattr(mod, "current_cuda_stream", lambda: 0)
        monkeypatch.setattr(
            mod, "_resolve_cuda_device", lambda _d: torch.device("cuda", 0)
        )
        monkeypatch.setattr(mod, "_validate_and_resolve_inputs", _cpu_allow_validate)
        monkeypatch.setattr(torch.cuda, "device", lambda _d: nullcontext())
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

        shapes = (
            (1, 4096, 64),
            (1, 3840, 64),
            (1, 6144, 64),
            (1, 16384, 64),
            (4, 2048, 64),
            (2, 512, 16),
        )
        sk = torch.tensor(0.5, dtype=torch.float32)
        sn = torch.tensor(0.4, dtype=torch.float32)

        for shape in shapes:
            lat = torch.randn(shape, dtype=torch.float32)
            mo = torch.randn(shape, dtype=torch.bfloat16)
            fused_flow_match_euler_step(
                latents=lat,
                model_out=mo,
                out=lat,
                sigma_k=sk,
                sigma_next=sn,
            )

        assert compile_mock.call_count == 1
        assert program_cache_size() == 1
        expected_grids = [
            compute_grid_x(lat_n, DEFAULT_THREADS_PER_BLOCK)
            for lat_n in (
                4096 * 64,
                3840 * 64,
                6144 * 64,
                16384 * 64,
                4 * 2048 * 64,
                2 * 512 * 16,
            )
        ]
        assert [row[3] for row in launched_args] == expected_grids
        assert len(set(expected_grids)) > 1


def test_program_cache_registration_attachment_and_eviction_cpu(monkeypatch) -> None:
    """Verify register_program_cache + attach_programs + record_program + retain + eviction."""
    prog_1 = ProgramKey("cute", "test-fme-1")
    prog_2 = ProgramKey("cute", "test-fme-2")
    unrelated = ProgramKey("cute", "test-fme-unrelated")
    deferred = DeferredCuTeKernel(prog_1, ("test", "fme"))
    compiled_1 = _compiled_stub(prog_1)
    compiled_2 = _compiled_stub(prog_2)
    compile_mock = Mock(side_effect=(deferred, compiled_1, compiled_2))

    with _isolated_mapping_cache(monkeypatch, mod._PROGRAM_CACHE) as (mirrors, lock):
        assert mirrors == ()
        assert lock is mod._PROGRAM_CACHE_LOCK

        monkeypatch.setattr(mod, "b12x_compile", compile_mock)
        monkeypatch.setattr(mod, "current_cuda_stream", lambda: 0)
        monkeypatch.setattr(torch.cuda, "device", lambda _d: nullcontext())
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        monkeypatch.setattr(mod, "load_programs", lambda x: x)

        # 1. Planning artifact eviction.
        with compile_plan.plan_compilations():
            planned = compile_fused_flow_match_euler_step(
                device=torch.device("cuda", 0)
            )
        assert isinstance(planned, CompiledFlowMatchEulerStep)
        assert planned.program is deferred
        assert program_keys(planned) == (prog_1,)
        assert program_cache_size() == 1

        assert evict_planning_artifacts((unrelated,)) == 0
        assert evict_planning_artifacts((prog_1,)) == 1
        assert program_cache_size() == 0

        # 2. Snapshot + observe_programs + retain_compiled_programs + discard_added + evict_unretained.
        snap = program_cache_snapshot()
        with observe_programs() as observed_miss:
            ready = compile_fused_flow_match_euler_step(device=torch.device("cuda", 0))
        assert ready.program is compiled_1
        assert prog_1 in observed_miss
        assert program_cache_size() == 1

        # Cache hit must record_program AND retain_program_carriers.
        with observe_programs() as observed_hit:
            with retain_compiled_programs() as retained:
                hit = compile_fused_flow_match_euler_step(
                    device=torch.device("cuda", 0)
                )
        assert hit is ready
        assert prog_1 in observed_hit
        assert compile_mock.call_count == 2
        assert retained is not None

        # evict_unretained preserves retained key, evicts when unretained.
        assert evict_unretained((prog_1,)) == 0
        assert program_cache_size() == 1
        assert evict_unretained(()) >= 1
        assert program_cache_size() == 0

        # Recompile after eviction -> gets compiled_2, then discard_added_programs drops it.
        rebuilt = compile_fused_flow_match_euler_step(device=torch.device("cuda", 0))
        assert rebuilt.program is compiled_2
        assert compile_mock.call_count == 3
        assert discard_added_programs(snap, (prog_2,), keep=(prog_2,)) == 0
        assert discard_added_programs(snap, (prog_2,)) == 1
        assert program_cache_size() == 0

    # 3. Verify custom_plan / PreparationSession contract on CPU.
    load_calls: list[object] = []
    with _isolated_mapping_cache(monkeypatch, mod._PROGRAM_CACHE):
        prog_plan = ProgramKey("cute", "test-fme-plan")
        stub_plan = _compiled_stub(prog_plan)
        monkeypatch.setattr(mod, "b12x_compile", Mock(return_value=stub_plan))
        monkeypatch.setattr(mod, "current_cuda_stream", lambda: 0)
        monkeypatch.setattr(torch.cuda, "device", lambda _d: nullcontext())
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        monkeypatch.setattr(
            mod, "load_programs", lambda x: (load_calls.append(x), x)[1]
        )

        plan = plan_fused_flow_match_euler_step(
            model_out_dtype="bf16",
            out_dtype="fp32",
            schedule_mode="step_index",
            unscale_mode="per_channel",
            use_pdl=True,
            fast_math=False,
            device=torch.device("cuda", 0),
        )
        detected = SimpleNamespace(
            ordinal=0,
            identity=SimpleNamespace(sm_count=170, compute_capability=(12, 0)),
        )
        cfg = plan.contract.default_config(plan.query, detected.identity)
        jobs = plan_compile_jobs(plan, cfg, detected)
        assert len(jobs) == 1
        mem = plan._memory_requirements(cfg, detected)
        assert mem.persistent == () and mem.scratch == ()
        state = plan._materialize(SimpleNamespace(config=cfg), detected)
        assert isinstance(state, CompiledFlowMatchEulerStep)
        assert program_keys(state) == (prog_plan,)
        assert len(load_calls) >= 1


def test_aliasing_cold_capture_freeze_and_prepared_mismatch_cpu(monkeypatch) -> None:
    import cuda.bindings.driver as cuda_drv

    lat = torch.randn((1, 16, 64), dtype=torch.float32)
    mo = torch.randn((1, 16, 64), dtype=torch.bfloat16)
    out = torch.empty((1, 16, 64), dtype=torch.float32)
    sk = torch.tensor(0.5, dtype=torch.float32)
    sn = torch.tensor(0.4, dtype=torch.float32)
    std = torch.ones((64,), dtype=torch.float32)
    mean = torch.zeros((64,), dtype=torch.float32)

    # Disjoint and exact in-place FP32 alias pass.
    _check_output_aliasing(
        out=out,
        latents=lat,
        model_out=mo,
        sigma_k=sk,
        sigma_next=sn,
        step_index=None,
        step_count=None,
        channel_std=std,
        channel_mean=mean,
    )
    _check_output_aliasing(
        out=lat,
        latents=lat,
        model_out=mo,
        sigma_k=sk,
        sigma_next=sn,
        step_index=None,
        step_count=None,
        channel_std=std,
        channel_mean=mean,
    )

    # Partial overlap with latents fails closed.
    big = torch.randn((1, 17, 64), dtype=torch.float32)
    with pytest.raises(ValueError, match="partially overlaps latents"):
        _check_output_aliasing(
            out=big[:, 1:, :],
            latents=big[:, :-1, :],
            model_out=mo,
            sigma_k=sk,
            sigma_next=sn,
            step_index=None,
            step_count=None,
            channel_std=None,
            channel_mean=None,
        )

    # Same base pointer with different dtype (partial byte alias) fails closed.
    half_view = lat.view(torch.bfloat16).reshape(-1)[: lat.numel()].view(lat.shape)
    with pytest.raises(ValueError, match="partially overlaps latents"):
        _check_output_aliasing(
            out=half_view,
            latents=lat,
            model_out=mo,
            sigma_k=sk,
            sigma_next=sn,
            step_index=None,
            step_count=None,
            channel_std=None,
            channel_mean=None,
        )

    # Overlap with model_out, schedule scalars, or per-channel affine fails closed.
    mo_fp32 = torch.randn((1, 16, 64), dtype=torch.float32)
    with pytest.raises(ValueError, match="overlap input model_out"):
        _check_output_aliasing(
            out=mo_fp32,
            latents=lat,
            model_out=mo_fp32,
            sigma_k=sk,
            sigma_next=sn,
            step_index=None,
            step_count=None,
            channel_std=None,
            channel_mean=None,
        )
    with pytest.raises(ValueError, match="overlap input sigma_k"):
        _check_output_aliasing(
            out=out,
            latents=lat,
            model_out=mo,
            sigma_k=out.reshape(-1)[0],
            sigma_next=sn,
            step_index=None,
            step_count=None,
            channel_std=None,
            channel_mean=None,
        )
    with pytest.raises(ValueError, match="overlap input channel_std"):
        _check_output_aliasing(
            out=out,
            latents=lat,
            model_out=mo,
            sigma_k=sk,
            sigma_next=sn,
            step_index=None,
            step_count=None,
            channel_std=out.reshape(-1)[:64],
            channel_mean=mean,
        )

    # Cold-capture fail-closed + frozen kernel resolution guard.
    with _isolated_mapping_cache(monkeypatch, mod._PROGRAM_CACHE):
        monkeypatch.setattr(torch.cuda, "device", lambda _d: nullcontext())
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        with pytest.raises(RuntimeError, match="CUDA Graph capture"):
            compile_fused_flow_match_euler_step(device=torch.device("cuda", 0))

        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        monkeypatch.setattr(
            cuda_drv,
            "cuStreamIsCapturing",
            lambda _s: (
                cuda_drv.CUresult.CUDA_SUCCESS,
                cuda_drv.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_ACTIVE,
            ),
        )
        with pytest.raises(RuntimeError, match="CUDA Graph capture"):
            compile_fused_flow_match_euler_step(
                device=torch.device("cuda", 0),
                stream=cuda_drv.CUstream(1),
            )

        with kernel_resolution_guard("test-frozen"):
            with pytest.raises(KernelResolutionFrozenError):
                compile_fused_flow_match_euler_step(device=torch.device("cuda", 0))

    # Prepared handle mismatch (wrong device or dtype) fails closed.
    bad_prepared = CompiledFlowMatchEulerStep(
        key=FusedFlowMatchEulerStepKey(
            device_ordinal=1,
            model_out_dtype="bf16",
            out_dtype="fp32",
            schedule_mode="sigmas",
            step_index_dtype="none",
            unscale_mode="none",
            use_pdl=False,
            fast_math=False,
            threads_per_block=DEFAULT_THREADS_PER_BLOCK,
        ),
        program=object(),
        pointer_types=(),
    )
    real_validate = mod._validate_and_resolve_inputs
    monkeypatch.setattr(
        mod,
        "_validate_and_resolve_inputs",
        lambda **kw: real_validate(**{**kw, "require_cuda": False}),
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    with pytest.raises(ValueError, match="does not match call key"):
        fused_flow_match_euler_step(
            latents=lat,
            model_out=mo,
            out=out,
            sigma_k=sk,
            sigma_next=sn,
            prepared=bad_prepared,
        )


def test_offline_sm120a_compile_matrix_cpu(monkeypatch, tmp_path) -> None:
    """Offline sm_120a CuTe-DSL compile across lowering branches (never executes)."""
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Int64

    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_120a")
    monkeypatch.setenv("CUTE_DSL_CACHE_DIR", str(tmp_path / "cute_cache"))

    cases = (
        ("bf16", "fp32", "sigmas", "i32", "none", False, False, 256),
        ("bf16", "bf16", "sigmas", "i32", "scalar", True, False, 256),
        ("fp16", "fp16", "step_index", "i32", "scalar", True, False, 256),
        ("fp32", "fp32", "step_index", "i64", "per_channel", True, False, 256),
        ("bf16", "fp32", "step_index", "i32", "per_channel", False, True, 128),
        ("fp16", "fp32", "sigmas", "i32", "none", True, False, 512),
    )
    fake_stream = cute.runtime.make_fake_stream()
    for mo_dt, out_dt, sched, idx_dt, unscale, pdl, fm, tpb in cases:
        kernel = FusedFlowMatchEulerStepKernel(
            model_out_dtype=mo_dt,
            out_dtype=out_dt,
            schedule_mode=sched,
            step_index_dtype=idx_dt,
            unscale_mode=unscale,
            use_pdl=pdl,
            fast_math=fm,
            threads_per_block=tpb,
        )
        fake_ptrs = tuple(
            cute.runtime.make_ptr(
                ty, 16, cute.AddressSpace.gmem, assumed_align=max(1, ty.width // 8)
            )
            for ty in kernel.pointer_types()
        )
        compiled = cute.compile(
            kernel,
            *fake_ptrs,
            Float32(1.0),
            Float32(3.0),
            Float32(0.3611),
            Float32(0.1159),
            Int64(262144),
            Int64(64),
            Int64(1),
            Int32(128),
            fake_stream,
            options="--gpu-arch=sm_120a",
            no_jit_engine=True,
        )
        assert compiled is not None


# ---------------------------------------------------------------------------
# SM120 GPU verification tests (run on live SM120/SM121 hardware)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape", TARGET_SHAPES)
@pytest.mark.parametrize("use_pdl", [False, True])
def test_gpu_parity_all_dits_and_target_shapes(
    shape: tuple[int, ...], use_pdl: bool
) -> None:
    device = _require_sm12x()
    c = shape[-1]
    lat0 = torch.randn(shape, dtype=torch.float32, device=device)

    # FLUX (sigmas, +1.0, scalar unscale, bf16->bf16)
    mo_bf16 = torch.randn(shape, dtype=torch.bfloat16, device=device)
    sk = torch.tensor(0.35, dtype=torch.float32, device=device)
    sn = torch.tensor(0.0, dtype=torch.float32, device=device)
    out_flux = torch.empty(shape, dtype=torch.bfloat16, device=device)
    fused_flow_match_euler_step(
        latents=lat0,
        model_out=mo_bf16,
        out=out_flux,
        sigma_k=sk,
        sigma_next=sn,
        velocity_sign=1.0,
        scaling_factor=0.3611,
        shift_factor=0.1159,
        use_pdl=use_pdl,
    )
    ref_flux = fused_flow_match_euler_step_reference(
        latents=lat0,
        model_out=mo_bf16,
        sigma_k=sk,
        sigma_next=sn,
        velocity_sign=1.0,
        scaling_factor=0.3611,
        shift_factor=0.1159,
        out_dtype=torch.bfloat16,
    )
    torch.testing.assert_close(out_flux, ref_flux, atol=1e-2, rtol=1e-2)

    # Qwen-Image (step_index, +1.0, shift=2.5, per-channel affine, bf16->fp32)
    std = torch.rand((c,), dtype=torch.float32, device=device) * 0.5 + 0.5
    mean = torch.randn((c,), dtype=torch.float32, device=device) * 0.25
    step_k = torch.tensor(27, dtype=torch.int32, device=device)
    step_n = torch.tensor(28, dtype=torch.int32, device=device)
    out_qwen = torch.empty(shape, dtype=torch.float32, device=device)
    fused_flow_match_euler_step(
        latents=lat0,
        model_out=mo_bf16,
        out=out_qwen,
        step_index=step_k,
        step_count=step_n,
        shift=2.5,
        velocity_sign=1.0,
        channel_std=std,
        channel_mean=mean,
        use_pdl=use_pdl,
    )
    ref_qwen = fused_flow_match_euler_step_reference(
        latents=lat0,
        model_out=mo_bf16,
        step_index=step_k,
        step_count=step_n,
        shift=2.5,
        velocity_sign=1.0,
        channel_std=std,
        channel_mean=mean,
    )
    torch.testing.assert_close(out_qwen, ref_qwen, atol=1e-5, rtol=1e-5)

    # Z-Image (step_index, -1.0, shift=3.0, in-place FP32 update)
    lat_inplace = lat0.clone()
    fused_flow_match_euler_step(
        latents=lat_inplace,
        model_out=mo_bf16,
        out=lat_inplace,
        step_index=torch.tensor(4, dtype=torch.int32, device=device),
        step_count=torch.tensor(9, dtype=torch.int32, device=device),
        shift=3.0,
        velocity_sign=-1.0,
        use_pdl=use_pdl,
    )
    ref_z = fused_flow_match_euler_step_reference(
        latents=lat0,
        model_out=mo_bf16,
        step_index=torch.tensor(4, dtype=torch.int32, device=device),
        step_count=torch.tensor(9, dtype=torch.int32, device=device),
        shift=3.0,
        velocity_sign=-1.0,
    )
    torch.testing.assert_close(lat_inplace, ref_z, atol=1e-5, rtol=1e-5)


def test_gpu_tails_unaligned_nchw_and_dtypes() -> None:
    device = _require_sm12x()
    sk = torch.tensor(0.8, dtype=torch.float32, device=device)
    sn = torch.tensor(0.6, dtype=torch.float32, device=device)

    for mo_dt, out_dt in (
        (torch.bfloat16, torch.float32),
        (torch.float16, torch.float16),
        (torch.float32, torch.bfloat16),
    ):
        atol = 1e-5 if out_dt == torch.float32 else 1e-2

        # 1. 16B-aligned odd tails (aligned16=True, numel % 8 != 0) including
        #    both vec_count > 0 ((1, 13, 19) -> 247 % 8 == 7) and tail-only
        #    vec_count == 0 ((1, 1, 3) -> 3 % 8 == 3).
        for shape in ((1, 13, 19), (1, 1, 3)):
            lat = torch.randn(shape, dtype=torch.float32, device=device)
            mo = torch.randn(shape, dtype=mo_dt, device=device)
            out = torch.empty(shape, dtype=out_dt, device=device)
            assert lat.data_ptr() % 16 == 0 and lat.numel() % 8 != 0
            assert mo.data_ptr() % 16 == 0 and out.data_ptr() % 16 == 0
            channels = shape[-1]
            std = torch.rand((channels,), dtype=torch.float32, device=device) + 0.3
            mean = torch.randn((channels,), dtype=torch.float32, device=device) * 0.2
            fused_flow_match_euler_step(
                latents=lat,
                model_out=mo,
                out=out,
                sigma_k=sk,
                sigma_next=sn,
                channel_std=std,
                channel_mean=mean,
            )
            ref = fused_flow_match_euler_step_reference(
                latents=lat,
                model_out=mo,
                sigma_k=sk,
                sigma_next=sn,
                channel_std=std,
                channel_mean=mean,
                out_dtype=out_dt,
            )
            torch.testing.assert_close(out, ref, atol=atol, rtol=atol)

        # 2. Truly non-16B-aligned contiguous views (aligned16=False -> scalar fallback)
        #    with odd total length (247 = 1 * 13 * 19).
        n_elem = 1 * 13 * 19
        lat_u = torch.randn(n_elem + 1, dtype=torch.float32, device=device)[1:].view(
            1, 13, 19
        )
        mo_u = torch.randn(n_elem + 1, dtype=mo_dt, device=device)[1:].view(1, 13, 19)
        out_u = torch.empty(n_elem + 1, dtype=out_dt, device=device)[1:].view(1, 13, 19)
        assert lat_u.is_contiguous() and lat_u.data_ptr() % 16 != 0
        assert mo_u.is_contiguous() and mo_u.data_ptr() % 16 != 0
        assert out_u.is_contiguous() and out_u.data_ptr() % 16 != 0
        std_19 = torch.rand((19,), dtype=torch.float32, device=device) + 0.3
        mean_19 = torch.randn((19,), dtype=torch.float32, device=device) * 0.2
        fused_flow_match_euler_step(
            latents=lat_u,
            model_out=mo_u,
            out=out_u,
            sigma_k=sk,
            sigma_next=sn,
            channel_std=std_19,
            channel_mean=mean_19,
        )
        ref_u = fused_flow_match_euler_step_reference(
            latents=lat_u,
            model_out=mo_u,
            sigma_k=sk,
            sigma_next=sn,
            channel_std=std_19,
            channel_mean=mean_19,
            out_dtype=out_dt,
        )
        torch.testing.assert_close(out_u, ref_u, atol=atol, rtol=atol)

    # 3. Non-multiple-of-8 NCHW channel_dim=1 (spatial=3*5=15, numel=105 % 8 == 1).
    lat_nchw_odd = torch.randn((1, 7, 3, 5), dtype=torch.float32, device=device)
    mo_nchw_odd = torch.randn((1, 7, 3, 5), dtype=torch.bfloat16, device=device)
    assert lat_nchw_odd.numel() % 8 != 0
    std_7 = torch.rand((7,), dtype=torch.float32, device=device) + 0.4
    mean_7 = torch.randn((7,), dtype=torch.float32, device=device) * 0.2
    out_nchw_odd = fused_flow_match_euler_step(
        latents=lat_nchw_odd,
        model_out=mo_nchw_odd,
        sigma_k=sk,
        sigma_next=sn,
        channel_std=std_7,
        channel_mean=mean_7,
        channel_dim=1,
    )
    ref_nchw_odd = fused_flow_match_euler_step_reference(
        latents=lat_nchw_odd,
        model_out=mo_nchw_odd,
        sigma_k=sk,
        sigma_next=sn,
        channel_std=std_7,
        channel_mean=mean_7,
        channel_dim=1,
        out_dtype=torch.float32,
    )
    torch.testing.assert_close(out_nchw_odd, ref_nchw_odd, atol=1e-5, rtol=1e-5)

    # NCHW channel_dim=1 (spatial_size = 16*16 = 256, multiple of 8).
    lat_nchw = torch.randn((2, 16, 16, 16), dtype=torch.float32, device=device)
    mo_nchw = torch.randn((2, 16, 16, 16), dtype=torch.bfloat16, device=device)
    std_16 = torch.rand((16,), dtype=torch.float32, device=device) + 0.5
    mean_16 = torch.randn((16,), dtype=torch.float32, device=device) * 0.1
    sk = torch.tensor(0.5, dtype=torch.float32, device=device)
    sn = torch.tensor(0.0, dtype=torch.float32, device=device)
    out_nchw = fused_flow_match_euler_step(
        latents=lat_nchw,
        model_out=mo_nchw,
        sigma_k=sk,
        sigma_next=sn,
        channel_std=std_16,
        channel_mean=mean_16,
        channel_dim=1,
    )
    ref_nchw = fused_flow_match_euler_step_reference(
        latents=lat_nchw,
        model_out=mo_nchw,
        sigma_k=sk,
        sigma_next=sn,
        channel_std=std_16,
        channel_mean=mean_16,
        channel_dim=1,
    )
    torch.testing.assert_close(out_nchw, ref_nchw, atol=1e-5, rtol=1e-5)


def test_gpu_cuda_graph_capture_and_changed_replay_inputs() -> None:
    device = _require_sm12x()
    shape = (1, 4096, 64)
    lat = torch.randn(shape, dtype=torch.float32, device=device)
    mo = torch.randn(shape, dtype=torch.bfloat16, device=device)
    out = torch.empty(shape, dtype=torch.float32, device=device)
    step_k = torch.tensor(0, dtype=torch.int32, device=device)
    step_n = torch.tensor(10, dtype=torch.int32, device=device)

    compiled = compile_fused_flow_match_euler_step(
        model_out_dtype="bf16",
        out_dtype="fp32",
        schedule_mode="step_index",
        step_index_dtype="i32",
        unscale_mode="none",
        use_pdl=True,
        fast_math=False,
        device=device,
    )
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        fused_flow_match_euler_step(
            latents=lat,
            model_out=mo,
            out=out,
            step_index=step_k,
            step_count=step_n,
            shift=3.0,
            velocity_sign=-1.0,
            use_pdl=True,
            prepared=compiled,
        )
    stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph, stream=stream):
            fused_flow_match_euler_step(
                latents=lat,
                model_out=mo,
                out=out,
                step_index=step_k,
                step_count=step_n,
                shift=3.0,
                velocity_sign=-1.0,
                use_pdl=True,
                prepared=compiled,
            )

        # Replay across multiple mutated device-scalar step indices and inputs.
        for next_k in (2, 5, 9, -1, 10, 14):
            lat.copy_(torch.randn(shape, dtype=torch.float32, device=device))
            mo.copy_(torch.randn(shape, dtype=torch.bfloat16, device=device))
            step_k.fill_(next_k)
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                graph.replay()
            stream.synchronize()
            ref = fused_flow_match_euler_step_reference(
                latents=lat,
                model_out=mo,
                step_index=step_k,
                step_count=step_n,
                shift=3.0,
                velocity_sign=-1.0,
            )
            torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
    finally:
        graph.reset()


def test_gpu_cache_size_one_across_dynamic_shapes() -> None:
    device = _require_sm12x()
    clear_caches()
    sk = torch.tensor(0.5, dtype=torch.float32, device=device)
    sn = torch.tensor(0.4, dtype=torch.float32, device=device)
    for shape in TARGET_SHAPES + ((2, 1024, 64), (1, 256, 16)):
        lat = torch.randn(shape, dtype=torch.float32, device=device)
        mo = torch.randn(shape, dtype=torch.bfloat16, device=device)
        out = fused_flow_match_euler_step(
            latents=lat, model_out=mo, sigma_k=sk, sigma_next=sn
        )
        ref = fused_flow_match_euler_step_reference(
            latents=lat, model_out=mo, sigma_k=sk, sigma_next=sn
        )
        torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
    assert program_cache_size() == 1
