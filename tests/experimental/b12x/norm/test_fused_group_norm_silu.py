# SPDX-FileCopyrightText: Copyright (c) 2026 FlashInfer team
# SPDX-License-Identifier: Apache-2.0

"""CPU, offline-SM120-compile, and SM120 GPU tests for ``_fused_group_norm_silu``."""

from __future__ import annotations

from contextlib import nullcontext
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from b12x._lib import compile_plan, program_cache
from b12x._lib.compile_plan import (
    DeferredCuTeKernel,
    ProgramKey,
    evict_planning_artifacts,
    program_keys,
    retain_compiled_programs,
)
from b12x._lib.runtime_control import (
    KernelResolutionFrozenError,
    kernel_resolution_guard,
)
from b12x.norm import _fused_group_norm_silu as mod
from b12x.norm._fused_group_norm_silu import (
    DEFAULT_EPS,
    DEFAULT_NUM_GROUPS,
    FusedGroupNormSiluKernel,
    _check_aliasing,
    clear_caches,
    compile_fused_group_norm_silu,
    fused_group_norm_silu,
    fused_group_norm_silu_operands,
    fused_group_norm_silu_reference,
    is_supported,
    program_cache_size,
    select_vec_width,
    validate_group_norm_config,
)
from benchmarks.experimental.b12x import bench_fused_group_norm_silu as bench_mod


def _require_sm12x() -> torch.device:
    if not torch.cuda.is_available() or not is_supported():
        pytest.skip("SM120/SM121 CUDA device required")
    return torch.device("cuda", torch.cuda.current_device())


def _compiled_stub(program: ProgramKey) -> Mock:
    return Mock(__b12x_programs__=(program,), __b12x_dependencies__=())


# ---------------------------------------------------------------------------
# CPU unit tests
# ---------------------------------------------------------------------------


def test_is_supported_gating_cpu(monkeypatch) -> None:
    """Verify is_supported handles unavailable CUDA, valid devices, and invalid specs cleanly."""
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: False)
        mp.setattr(torch.cuda, "device_count", lambda: 0)
        mp.setattr(mod, "default_is_supported", lambda *_a, **_kw: False)
        for valid_dev in (
            None,
            0,
            "cuda",
            "cuda:0",
            torch.device("cuda"),
            torch.device("cuda", 0),
        ):
            assert is_supported(valid_dev) is False

    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setattr(torch.cuda, "device_count", lambda: 2)
        mp.setattr(mod, "default_is_supported", lambda *_a, **_kw: True)
        for valid_dev in (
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
            assert is_supported(valid_dev) is True

        # Reject bool, non-CUDA, malformed strings, and out-of-range ordinals
        # (including >=128 and 256 which wrap in PyTorch torch.device).
        for bad_dev in (
            True,
            False,
            -1,
            2,
            128,
            256,
            999999,
            "cpu",
            "meta",
            "cuda:",
            "cuda:abc",
            "cuda:-1",
            "cuda:0\n",
            "cuda:00",
            "cuda:" + "1" * 5000,
            "cuda: 0",
            "cuda:2",
            "cuda:128",
            "cuda:256",
            "cuda:0:1",
            torch.device("cpu"),
            torch.device("cuda", 2),
            1.5,
            object(),
        ):
            assert is_supported(bad_dev) is False


def test_strict_int_and_config_validation_cpu() -> None:
    """Reject bool for int params, invalid dtypes/vec_widths/clusters, and bad runtime shapes."""
    for dtype, vw in (("bfloat16", 8), ("float16", 8), ("float32", 4)):
        for cs in (1, 2, 4):
            k = FusedGroupNormSiluKernel(
                dtype=dtype,
                vec_width=vw,
                cluster_size=cs,
                apply_silu=True,
                has_residual=True,
                has_residual_out=True,
                use_pdl=True,
                fast_math=False,
            )
            assert k.vec_width == vw
            assert k.cluster_size == cs
            assert k.fast_math is False

    # Bool rejected wherever strict int is required.
    with pytest.raises(ValueError, match="bool is not accepted"):
        FusedGroupNormSiluKernel(vec_width=True)
    with pytest.raises(ValueError, match="bool is not accepted"):
        FusedGroupNormSiluKernel(cluster_size=True)
    with pytest.raises(ValueError, match="bool is not accepted"):
        select_vec_width("bfloat16", True)
    with pytest.raises(ValueError, match="bool is not accepted"):
        validate_group_norm_config(cluster_size=False)
    with pytest.raises(ValueError, match="CUDA device"):
        compile_fused_group_norm_silu(device=True)
    with pytest.raises(ValueError, match="CUDA device"):
        compile_fused_group_norm_silu(device="cuda:256")
    with pytest.raises(ValueError, match="CUDA device"):
        compile_fused_group_norm_silu(device=256)

    # Invalid compile config combinations.
    with pytest.raises(ValueError, match="vec_width"):
        FusedGroupNormSiluKernel(dtype="float32", vec_width=8)
    with pytest.raises(ValueError, match="vec_width"):
        FusedGroupNormSiluKernel(dtype="bfloat16", vec_width=4)
    with pytest.raises(ValueError, match="cluster_size"):
        FusedGroupNormSiluKernel(cluster_size=3)
    with pytest.raises(ValueError, match="has_residual_out"):
        FusedGroupNormSiluKernel(has_residual=False, has_residual_out=True)
    with pytest.raises(ValueError, match="bool"):
        FusedGroupNormSiluKernel(apply_silu="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bool"):
        FusedGroupNormSiluKernel(fast_math=0)  # type: ignore[arg-type]

    # Runtime shape, eps, and num_groups validation via reference helper on CPU.
    x = torch.randn((1, 128, 4, 4), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="bool is not accepted"):
        fused_group_norm_silu_reference(x, num_groups=True)
    with pytest.raises(ValueError, match="divisible"):
        fused_group_norm_silu_reference(x, num_groups=30)
    with pytest.raises(ValueError, match="4D NCHW"):
        fused_group_norm_silu_reference(x.reshape(1, 128, 16), num_groups=32)
    with pytest.raises(ValueError, match="contiguous"):
        fused_group_norm_silu_reference(x.transpose(2, 3), num_groups=32)
    with pytest.raises(ValueError, match="eps"):
        fused_group_norm_silu_reference(x, num_groups=32, eps=-1e-6)
    with pytest.raises(ValueError, match="eps"):
        fused_group_norm_silu_reference(x, num_groups=32, eps=float("nan"))
    with pytest.raises(ValueError, match="eps"):
        fused_group_norm_silu_reference(x, num_groups=32, eps=True)
    with pytest.raises(ValueError, match="must match"):
        fused_group_norm_silu_reference(
            x,
            num_groups=32,
            weight=torch.ones(128, dtype=torch.float32),
            bias=torch.zeros(128, dtype=torch.bfloat16),
        )
    with pytest.raises(ValueError, match="CUDA device"):
        fused_group_norm_silu(x, num_groups=32)


@pytest.mark.parametrize(
    "shape,dtype,apply_silu,has_residual,has_affine",
    [
        ((1, 128, 16, 16), torch.bfloat16, True, False, True),
        ((1, 256, 16, 16), torch.bfloat16, True, True, True),
        ((1, 512, 8, 8), torch.bfloat16, False, False, True),
        ((2, 128, 17, 19), torch.float16, True, True, True),
        ((1, 128, 16, 16), torch.float32, True, True, False),
        ((0, 128, 8, 8), torch.bfloat16, True, False, True),
    ],
)
def test_reference_and_benchmark_unfused_baseline_cpu(
    shape: tuple[int, int, int, int],
    dtype: torch.dtype,
    apply_silu: bool,
    has_residual: bool,
    has_affine: bool,
) -> None:
    """Directly exercise both test reference and benchmark unfused helper on CPU."""
    gen = torch.Generator(device="cpu").manual_seed(77 + shape[1] + shape[2])
    x = torch.randn(shape, dtype=torch.float32, generator=gen).to(dtype)
    residual = (
        torch.randn(shape, dtype=torch.float32, generator=gen).to(dtype)
        if has_residual
        else None
    )
    weight = (
        (1.0 + 0.1 * torch.randn((shape[1],), dtype=torch.float32, generator=gen)).to(
            dtype
        )
        if has_affine
        else None
    )
    bias = (
        (0.05 * torch.randn((shape[1],), dtype=torch.float32, generator=gen)).to(dtype)
        if has_affine
        else None
    )

    ref = fused_group_norm_silu_reference(
        x,
        num_groups=DEFAULT_NUM_GROUPS,
        weight=weight,
        bias=bias,
        residual=residual,
        eps=DEFAULT_EPS,
        apply_silu=apply_silu,
        return_residual=has_residual,
    )
    if has_residual:
        ref_out, ref_res = ref
    else:
        ref_out, ref_res = ref, None

    out_buf = torch.empty_like(x)
    res_buf = torch.empty_like(x) if has_residual else None
    unfused = bench_mod._unfused_group_norm_silu(
        x,
        num_groups=DEFAULT_NUM_GROUPS,
        weight=weight,
        bias=bias,
        residual=residual,
        eps=DEFAULT_EPS,
        apply_silu=apply_silu,
        out=out_buf,
        residual_out=res_buf,
    )
    assert unfused is out_buf
    assert unfused.shape == x.shape and unfused.dtype == x.dtype
    if shape[0] == 0:
        assert ref_out.shape == x.shape
        return

    atol, rtol = (
        (2e-2, 2e-2)
        if dtype == torch.bfloat16
        else ((5e-3, 5e-3) if dtype == torch.float16 else (1e-5, 1e-5))
    )
    torch.testing.assert_close(unfused, ref_out, atol=atol, rtol=rtol)
    if has_residual and ref_res is not None and res_buf is not None:
        torch.testing.assert_close(res_buf, ref_res, atol=atol, rtol=rtol)


def test_reference_dc_offset_and_constant_plane_cpu() -> None:
    """SF1: Verify FP64 reference handles large DC offsets and constant planes with explicit affine params."""
    gen = torch.Generator(device="cpu").manual_seed(314)
    x = torch.randn((1, 128, 16, 16), dtype=torch.float32, generator=gen)
    weight = torch.randn((128,), dtype=torch.float32, generator=gen) * 0.5 + 1.0
    bias = torch.randn((128,), dtype=torch.float32, generator=gen) * 0.25

    shifted = x + 1000.0
    y_orig = fused_group_norm_silu_reference(
        x, num_groups=DEFAULT_NUM_GROUPS, weight=weight, bias=bias, apply_silu=False
    )
    y_shift = fused_group_norm_silu_reference(
        shifted,
        num_groups=DEFAULT_NUM_GROUPS,
        weight=weight,
        bias=bias,
        apply_silu=False,
    )
    torch.testing.assert_close(y_shift, y_orig, atol=1e-4, rtol=1e-4)

    x_const = torch.full((1, 128, 16, 16), 7.5, dtype=torch.float32)
    y_const = fused_group_norm_silu_reference(
        x_const,
        num_groups=DEFAULT_NUM_GROUPS,
        weight=weight,
        bias=bias,
        apply_silu=False,
    )
    torch.testing.assert_close(
        y_const,
        bias.view(1, 128, 1, 1).expand_as(x_const),
        atol=1e-7,
        rtol=1e-7,
    )


def test_aliasing_validation_cpu() -> None:
    """Allow exact in-place aliases and reject partial overlaps or output/param collisions."""
    storage = torch.zeros((2 * 128 * 8 * 8 + 16,), dtype=torch.bfloat16)
    n = 128 * 8 * 8
    x = storage[:n].view(1, 128, 8, 8)
    disjoint = storage[n : 2 * n].view(1, 128, 8, 8)
    partial = storage[8 : n + 8].view(1, 128, 8, 8)
    weight = torch.ones((128,), dtype=torch.bfloat16)
    bias = torch.zeros((128,), dtype=torch.bfloat16)

    # Disjoint and exact in-place combinations pass.
    _check_aliasing(
        x=x, residual=None, weight=weight, bias=bias, out=disjoint, residual_out=None
    )
    _check_aliasing(
        x=x, residual=None, weight=weight, bias=bias, out=x, residual_out=None
    )
    _check_aliasing(
        x=x,
        residual=disjoint,
        weight=weight,
        bias=bias,
        out=x,
        residual_out=disjoint,
    )

    # Partial overlap with x or residual fails.
    with pytest.raises(ValueError, match="partially overlap x"):
        _check_aliasing(
            x=x,
            residual=None,
            weight=weight,
            bias=bias,
            out=partial,
            residual_out=None,
        )
    with pytest.raises(ValueError, match="partially overlap residual"):
        _check_aliasing(
            x=torch.zeros_like(x),
            residual=x,
            weight=weight,
            bias=bias,
            out=partial,
            residual_out=None,
        )
    # out and residual_out overlapping each other fails.
    with pytest.raises(ValueError, match="out and residual_out must not overlap"):
        _check_aliasing(
            x=x,
            residual=disjoint,
            weight=weight,
            bias=bias,
            out=x,
            residual_out=x,
        )
    # Output overlapping weight or bias fails.
    with pytest.raises(ValueError, match="overlap weight"):
        _check_aliasing(
            x=x,
            residual=None,
            weight=x.reshape(-1)[:128],
            bias=bias,
            out=x,
            residual_out=None,
        )
    with pytest.raises(ValueError, match="overlap bias"):
        _check_aliasing(
            x=x,
            residual=None,
            weight=weight,
            bias=disjoint.reshape(-1)[:128],
            out=disjoint,
            residual_out=None,
        )


def test_program_cache_dynamic_grid_eviction_and_guards_cpu(monkeypatch) -> None:
    """Verify dynamic grid_x cache-size==1, program_cache_snapshot/evict_unretained, and capture/freeze guards."""
    import cuda.bindings.driver as cuda_drv

    clear_caches()
    prog_plan = ProgramKey("cute", "test-gn-silu-plan")
    prog_live = ProgramKey("cute", "test-gn-silu-live")
    deferred = DeferredCuTeKernel(prog_plan, ("test", "gn_silu"))
    compiled_1 = _compiled_stub(prog_live)
    compiled_2 = _compiled_stub(prog_live)
    compile_mock = Mock(side_effect=(deferred, compiled_1, compiled_2))
    launch_calls: list[tuple[int, int, int, int]] = []

    monkeypatch.setattr(mod, "b12x_compile", compile_mock)
    monkeypatch.setattr(mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", lambda *_a, **_kw: nullcontext())
    monkeypatch.setattr(mod, "sm120_dsmem_cluster_feasible", lambda *_a, **_kw: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        mod,
        "run_compiled",
        lambda _prog, args: launch_calls.append(
            (int(args[6]), int(args[7]), int(args[8]), int(args[10]))
        ),
    )

    try:
        # 1. Planning artifact isolation (planning() must not poison _PROGRAM_CACHE).
        with compile_plan.plan_compilations():
            planned = compile_fused_group_norm_silu(
                dtype="bfloat16",
                vec_width=8,
                cluster_size=4,
                use_pdl=True,
                device=torch.device("cuda", 0),
            )
        assert program_keys(planned) == (prog_plan,)
        assert program_cache_size() == 0
        assert evict_planning_artifacts((prog_plan,)) == 0
        assert program_cache_size() == 0

        # 2. Dynamic runtime grid_x across varying B, C, H, W, G stays cache-size == 1.
        snap_before = program_cache.program_cache_snapshot()
        assert id(mod._PROGRAM_CACHE) in snap_before
        assert len(snap_before[id(mod._PROGRAM_CACHE)][1]) == 0

        c1 = compile_fused_group_norm_silu(
            dtype="bfloat16",
            vec_width=8,
            cluster_size=4,
            use_pdl=True,
            device=torch.device("cuda", 0),
        )
        assert compile_mock.call_count == 2
        assert program_cache_size() == 1
        assert program_keys(c1) == (prog_live,)

        # Simulate launching across varying (B, C, H, W, G) without recompiling.
        for b, c, h, w, g in (
            (1, 128, 16, 16, 32),
            (2, 256, 32, 32, 32),
            (4, 512, 8, 16, 16),
        ):
            x_cpu = torch.empty((b, c, h, w), dtype=torch.bfloat16)
            w_cpu = torch.ones((c,), dtype=torch.bfloat16)
            b_cpu = torch.zeros((c,), dtype=torch.bfloat16)
            out_cpu = torch.empty_like(x_cpu)
            c_hit = compile_fused_group_norm_silu(
                dtype="bfloat16",
                vec_width=8,
                cluster_size=4,
                use_pdl=True,
                device=torch.device("cuda", 0),
            )
            assert c_hit is c1
            c_hit._launch_validated(
                x=x_cpu,
                residual=None,
                weight=w_cpu,
                bias=b_cpu,
                out=out_cpu,
                residual_out=None,
                num_groups=g,
                eps=DEFAULT_EPS,
                stream=0,  # type: ignore[arg-type]
            )
        assert program_cache_size() == 1
        assert compile_mock.call_count == 2
        assert launch_calls == [
            (128, 32, 256, 32),
            (256, 32, 1024, 64),
            (512, 16, 128, 64),
        ]

        # 3. Retention protects entry; evict_unretained reclaims when unretained.
        snap_after = program_cache.program_cache_snapshot()
        assert len(snap_after[id(mod._PROGRAM_CACHE)][1]) == 1

        with retain_compiled_programs():
            compile_fused_group_norm_silu(
                dtype="bfloat16",
                vec_width=8,
                cluster_size=4,
                use_pdl=True,
                device=torch.device("cuda", 0),
            )
            assert program_cache.evict_unretained(()) == 0
            assert program_cache_size() == 1

        assert program_cache.evict_unretained((prog_live,)) == 0
        assert program_cache_size() == 1
        assert program_cache.evict_unretained(()) >= 1
        assert program_cache_size() == 0

        # 4. Frozen kernel resolution guard fails closed on cache miss.
        with kernel_resolution_guard("frozen_test"):
            with pytest.raises(KernelResolutionFrozenError):
                compile_fused_group_norm_silu(
                    dtype="bfloat16",
                    vec_width=8,
                    cluster_size=1,
                    device=torch.device("cuda", 0),
                )

        # 5. CUDA Graph capture fails closed on cache miss.
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        with pytest.raises(RuntimeError, match="CUDA Graph capture"):
            compile_fused_group_norm_silu(
                dtype="bfloat16",
                vec_width=8,
                cluster_size=1,
                device=torch.device("cuda", 0),
            )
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
            compile_fused_group_norm_silu(
                dtype="bfloat16",
                vec_width=8,
                cluster_size=1,
                device=torch.device("cuda", 0),
                stream=cuda_drv.CUstream(1),
            )
    finally:
        clear_caches()


def test_benchmark_dry_run_and_json_out_cpu(tmp_path: Path) -> None:
    """Benchmark --dry-run creates nested parent dirs and emits valid warm/cold JSON."""
    nested_cold = tmp_path / "nested" / "cold_dir" / "report_cold.json"
    nested_warm = tmp_path / "nested" / "warm_dir" / "report_warm.json"
    assert not nested_cold.parent.exists()

    payload_cold = bench_mod.main(
        [
            "--dry-run",
            "--cold-l2",
            "--l2-flush-bytes",
            "67108864",
            "--json-out",
            str(nested_cold),
        ]
    )
    assert nested_cold.is_file()
    loaded_cold = json.loads(nested_cold.read_text(encoding="utf-8"))
    assert loaded_cold == payload_cold
    assert loaded_cold["dry_run"] is True
    assert loaded_cold["fast_math"] is False
    assert loaded_cold["cold_l2"] is True
    assert loaded_cold["l2_flush_bytes"] == 67108864
    assert len(loaded_cold["cases"]) == len(bench_mod.DEFAULT_CASES)

    payload_warm = bench_mod.main(
        [
            "--dry-run",
            "--filter",
            "1024x1024",
            "--output",
            str(nested_warm),
        ]
    )
    assert nested_warm.is_file()
    loaded_warm = json.loads(nested_warm.read_text(encoding="utf-8"))
    assert loaded_warm == payload_warm
    assert loaded_warm["cold_l2"] is False
    assert loaded_warm["l2_flush_bytes"] == 0
    assert len(loaded_warm["cases"]) >= 4


def test_offline_sm120_cute_compile_matrix_cpu(monkeypatch) -> None:
    """Offline sm_120a cute.compile with no_jit_engine=True across all lowering branches."""
    cute = pytest.importorskip("cutlass.cute")
    from cutlass import Float32, Int32, Int64
    from cutlass.cute.runtime import make_fake_stream, make_ptr as runtime_make_ptr

    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_120a")
    fake_stream = make_fake_stream()

    configs = (
        dict(
            dtype="bfloat16",
            param_dtype="bfloat16",
            has_weight=True,
            has_bias=True,
            has_residual=False,
            has_residual_out=False,
            apply_silu=True,
            vec_width=8,
            cluster_size=1,
            use_pdl=False,
            fast_math=False,
        ),
        dict(
            dtype="bfloat16",
            param_dtype="float32",
            has_weight=True,
            has_bias=True,
            has_residual=True,
            has_residual_out=True,
            apply_silu=True,
            vec_width=8,
            cluster_size=4,
            use_pdl=True,
            fast_math=False,
        ),
        dict(
            dtype="float16",
            param_dtype="float16",
            has_weight=True,
            has_bias=False,
            has_residual=True,
            has_residual_out=False,
            apply_silu=False,
            vec_width=8,
            cluster_size=2,
            use_pdl=True,
            fast_math=True,
        ),
        dict(
            dtype="float32",
            param_dtype="float32",
            has_weight=False,
            has_bias=False,
            has_residual=False,
            has_residual_out=False,
            apply_silu=True,
            vec_width=4,
            cluster_size=1,
            use_pdl=False,
            fast_math=False,
        ),
        dict(
            dtype="bfloat16",
            param_dtype="bfloat16",
            has_weight=True,
            has_bias=True,
            has_residual=True,
            has_residual_out=True,
            apply_silu=True,
            vec_width=1,
            cluster_size=4,
            use_pdl=True,
            fast_math=False,
        ),
    )

    for cfg in configs:
        kernel = FusedGroupNormSiluKernel(**cfg)
        ptrs = tuple(
            runtime_make_ptr(
                cutlass_dtype,
                16,
                cute.AddressSpace.gmem,
                assumed_align=align,
            )
            for _, cutlass_dtype, align in fused_group_norm_silu_operands(
                dtype=cfg["dtype"],
                param_dtype=cfg["param_dtype"],
                has_weight=cfg["has_weight"],
                has_bias=cfg["has_bias"],
                has_residual=cfg["has_residual"],
                has_residual_out=cfg["has_residual_out"],
                vec_width=cfg["vec_width"],
            )
        )
        compiled = cute.compile(
            kernel,
            *ptrs,
            Int32(128),
            Int32(32),
            Int64(1024 * 1024),
            Float32(DEFAULT_EPS),
            Int32(32),
            fake_stream,
            options="--gpu-arch=sm_120a",
            no_jit_engine=True,
        )
        assert compiled is not None


# ---------------------------------------------------------------------------
# SM120/SM121 GPU verification tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "shape,num_groups,dtype,apply_silu,cluster_size,use_pdl",
    [
        ((1, 512, 128, 128), 32, torch.bfloat16, True, 1, False),
        ((1, 512, 256, 256), 32, torch.bfloat16, True, 4, True),
        ((1, 256, 512, 512), 32, torch.bfloat16, True, 4, False),
        ((1, 128, 1024, 1024), 32, torch.bfloat16, True, 4, True),
        ((1, 128, 1024, 1024), 32, torch.bfloat16, False, 1, False),
        ((1, 128, 64, 64), 32, torch.float16, True, 2, True),
        ((1, 128, 64, 64), 32, torch.float32, True, 4, False),
        ((2, 128, 17, 19), 32, torch.bfloat16, True, 4, True),
        ((2, 64, 13, 11), 16, torch.float32, True, 1, False),
    ],
)
@torch.no_grad()
def test_fused_group_norm_silu_parity_gpu(
    shape: tuple[int, int, int, int],
    num_groups: int,
    dtype: torch.dtype,
    apply_silu: bool,
    cluster_size: int,
    use_pdl: bool,
) -> None:
    device = _require_sm12x()
    gen = torch.Generator(device="cpu").manual_seed(120 + shape[1] + shape[2])
    x = torch.randn(shape, dtype=torch.float32, generator=gen).to(
        device=device, dtype=dtype
    )
    weight = (
        1.0 + 0.1 * torch.randn((shape[1],), dtype=torch.float32, generator=gen)
    ).to(device=device, dtype=dtype)
    bias = (0.05 * torch.randn((shape[1],), dtype=torch.float32, generator=gen)).to(
        device=device, dtype=dtype
    )

    out = fused_group_norm_silu(
        x,
        num_groups=num_groups,
        weight=weight,
        bias=bias,
        eps=DEFAULT_EPS,
        apply_silu=apply_silu,
        cluster_size=cluster_size,
        use_pdl=use_pdl,
    )
    ref = fused_group_norm_silu_reference(
        x,
        num_groups=num_groups,
        weight=weight,
        bias=bias,
        eps=DEFAULT_EPS,
        apply_silu=apply_silu,
    )
    torch.cuda.synchronize(device)
    atol, rtol = (
        (2e-2, 2e-2)
        if dtype == torch.bfloat16
        else ((5e-3, 5e-3) if dtype == torch.float16 else (1e-4, 1e-4))
    )
    torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)


@pytest.mark.parametrize("cluster_size", [1, 4])
@pytest.mark.parametrize("inplace", [False, True])
@torch.no_grad()
def test_residual_inplace_and_dc_offset_gpu(cluster_size: int, inplace: bool) -> None:
    device = _require_sm12x()
    gen = torch.Generator(device="cpu").manual_seed(909 + cluster_size)
    shape = (2, 128, 64, 64)
    x = (500.0 + 0.1 * torch.randn(shape, dtype=torch.float32, generator=gen)).to(
        device=device, dtype=torch.float32
    )
    residual = (
        500.0 + 0.1 * torch.randn(shape, dtype=torch.float32, generator=gen)
    ).to(device=device, dtype=torch.float32)
    weight = torch.randn((128,), dtype=torch.float32, generator=gen).to(device=device)
    bias = torch.randn((128,), dtype=torch.float32, generator=gen).to(device=device)

    ref_out, ref_res = fused_group_norm_silu_reference(
        x,
        num_groups=DEFAULT_NUM_GROUPS,
        weight=weight,
        bias=bias,
        residual=residual,
        eps=DEFAULT_EPS,
        apply_silu=True,
        return_residual=True,
    )

    x_in = x.clone()
    res_in = residual.clone()
    out = x_in if inplace else torch.empty_like(x_in)
    res_out = res_in if inplace else torch.empty_like(res_in)
    fused_group_norm_silu(
        x_in,
        num_groups=DEFAULT_NUM_GROUPS,
        weight=weight,
        bias=bias,
        residual=res_in,
        out=out,
        residual_out=res_out,
        eps=DEFAULT_EPS,
        apply_silu=True,
        cluster_size=cluster_size,
        use_pdl=True,
    )
    torch.cuda.synchronize(device)
    torch.testing.assert_close(out, ref_out, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(res_out, ref_res, atol=1e-5, rtol=1e-5)


@torch.no_grad()
def test_dynamic_grid_cache_reuse_and_cuda_graph_gpu() -> None:
    device = _require_sm12x()
    clear_caches()

    # Cache size remains 1 across varying batch, channels, and spatial resolutions.
    for shape in ((1, 128, 32, 32), (2, 256, 64, 64), (3, 512, 16, 32)):
        x = torch.randn(shape, dtype=torch.bfloat16, device=device)
        w = torch.ones((shape[1],), dtype=torch.bfloat16, device=device)
        b = torch.zeros((shape[1],), dtype=torch.bfloat16, device=device)
        out = fused_group_norm_silu(
            x,
            num_groups=32,
            weight=w,
            bias=b,
            cluster_size=4,
            use_pdl=True,
        )
        ref = fused_group_norm_silu_reference(x, num_groups=32, weight=w, bias=b)
        torch.cuda.synchronize(device)
        torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
    assert program_cache_size() == 1

    # Capture + replay with mutated replay input under frozen resolution guard.
    x_buf = torch.randn((1, 128, 64, 64), dtype=torch.bfloat16, device=device)
    w_buf = torch.ones((128,), dtype=torch.bfloat16, device=device)
    b_buf = torch.zeros((128,), dtype=torch.bfloat16, device=device)
    out_buf = torch.empty_like(x_buf)

    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    graph = torch.cuda.CUDAGraph()
    try:
        with kernel_resolution_guard("gn_silu_cuda_graph"):
            with torch.cuda.graph(graph, stream=stream):
                fused_group_norm_silu(
                    x_buf,
                    num_groups=32,
                    weight=w_buf,
                    bias=b_buf,
                    out=out_buf,
                    cluster_size=4,
                    use_pdl=True,
                )
            for seed in (1, 2, 3):
                gen = torch.Generator(device="cpu").manual_seed(seed)
                x_new = torch.randn(x_buf.shape, dtype=torch.float32, generator=gen).to(
                    device=device, dtype=torch.bfloat16
                )
                x_buf.copy_(x_new)
                out_buf.fill_(float("nan"))
                stream.wait_stream(torch.cuda.current_stream(device))
                alloc_before = torch.cuda.memory_allocated(device)
                with torch.cuda.stream(stream):
                    graph.replay()
                stream.synchronize()
                assert torch.cuda.memory_allocated(device) == alloc_before
                ref = fused_group_norm_silu_reference(
                    x_buf, num_groups=32, weight=w_buf, bias=b_buf
                )
                torch.testing.assert_close(out_buf, ref, atol=2e-2, rtol=2e-2)
    finally:
        graph.reset()


@torch.no_grad()
def test_no_affine_fp32_params_constant_and_empty_batch_gpu() -> None:
    device = _require_sm12x()
    gen = torch.Generator(device="cpu").manual_seed(31415)

    # No-affine path (weight=None, bias=None)
    x = torch.randn((1, 128, 32, 32), dtype=torch.float32, generator=gen).to(
        device=device, dtype=torch.bfloat16
    )
    out_no_aff = fused_group_norm_silu(x, num_groups=32, cluster_size=4, use_pdl=True)
    ref_no_aff = fused_group_norm_silu_reference(x, num_groups=32)
    torch.cuda.synchronize(device)
    torch.testing.assert_close(out_no_aff, ref_no_aff, atol=2e-2, rtol=2e-2)

    # FP32 affine params with BF16 activation + fast_math=True
    w_f32 = (1.0 + 0.1 * torch.randn((128,), dtype=torch.float32, generator=gen)).to(
        device=device
    )
    b_f32 = (0.05 * torch.randn((128,), dtype=torch.float32, generator=gen)).to(
        device=device
    )
    out_fm = fused_group_norm_silu(
        x,
        num_groups=32,
        weight=w_f32,
        bias=b_f32,
        cluster_size=4,
        use_pdl=True,
        fast_math=True,
    )
    ref_fm = fused_group_norm_silu_reference(x, num_groups=32, weight=w_f32, bias=b_f32)
    torch.cuda.synchronize(device)
    torch.testing.assert_close(out_fm, ref_fm, atol=2e-2, rtol=2e-2)

    # Constant plane (zero variance -> finite normalized output)
    x_const = torch.full((1, 128, 16, 16), 7.5, dtype=torch.float32, device=device)
    out_const = fused_group_norm_silu(
        x_const, num_groups=32, weight=w_f32, bias=b_f32, apply_silu=False
    )
    ref_const = fused_group_norm_silu_reference(
        x_const, num_groups=32, weight=w_f32, bias=b_f32, apply_silu=False
    )
    torch.cuda.synchronize(device)
    assert bool(torch.isfinite(out_const).all().item())
    torch.testing.assert_close(out_const, ref_const, atol=1e-5, rtol=1e-5)

    # Empty batch B=0
    x_empty = torch.empty((0, 128, 16, 16), dtype=torch.bfloat16, device=device)
    out_empty = fused_group_norm_silu(x_empty, num_groups=32)
    assert out_empty.shape == x_empty.shape and out_empty.dtype == x_empty.dtype


def test_compiled_launch_rejects_cpu_and_dsmem_feasibility_and_planning_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B1 + SF2: launch() rejects CPU tensors, compile gates cluster_size > 1 on sm120_dsmem_cluster_feasible, and planning() never poisons cache."""
    from contextlib import nullcontext
    from b12x._lib.compile_plan import plan_compilations
    from b12x._lib.compiler import KernelCompileSpec

    key = mod.FusedGroupNormSiluKey(
        device_ordinal=0,
        dtype="bfloat16",
        param_dtype="bfloat16",
        has_weight=True,
        has_bias=True,
        has_residual=True,
        has_residual_out=False,
        apply_silu=True,
        vec_width=8,
        cluster_size=4,
        use_pdl=False,
        fast_math=False,
    )
    spec = KernelCompileSpec.from_key(
        mod.FUSED_GROUP_NORM_SILU_COMPILE_ID,
        mod.FUSED_GROUP_NORM_SILU_COMPILE_VERSION,
        ("bfloat16", "bfloat16", True, True, True, False, True, 8, 4, False, False),
    )
    stub = _compiled_stub(ProgramKey("cute", "test-gn-silu-launch"))
    carrier = mod.CompiledFusedGroupNormSilu(key=key, compiled=stub, spec=spec)
    assert len(carrier._operands) == 6

    x_cpu = torch.zeros((1, 128, 16, 16), dtype=torch.bfloat16)
    w_cpu = torch.ones((128,), dtype=torch.bfloat16)
    b_cpu = torch.zeros((128,), dtype=torch.bfloat16)
    out_cpu = torch.empty_like(x_cpu)
    with pytest.raises(ValueError, match="CUDA"):
        carrier.launch(
            x=x_cpu,
            residual=x_cpu,
            weight=w_cpu,
            bias=b_cpu,
            out=out_cpu,
            residual_out=None,
            num_groups=32,
            eps=DEFAULT_EPS,
        )

    # Also validate B1 key-mismatch, unaligned spatial_size, and B=0 early-return paths on CPU
    # by stubbing _validate_runtime_tensors(require_cuda=False) and matching device_ordinal.
    launched: list[object] = []
    monkeypatch.setattr(mod, "run_compiled", lambda prog, args: launched.append(args))
    monkeypatch.setattr(mod.torch.cuda, "device", lambda dev: nullcontext())
    monkeypatch.setattr(mod, "current_cuda_stream", lambda: 0)
    orig_val = mod._validate_runtime_tensors
    monkeypatch.setattr(
        mod,
        "_validate_runtime_tensors",
        lambda *a, **kw: orig_val(*a, **{**kw, "require_cuda": False}),
    )
    key_any = mod.FusedGroupNormSiluKey(
        device_ordinal=-1,
        dtype="bfloat16",
        param_dtype="bfloat16",
        has_weight=True,
        has_bias=True,
        has_residual=True,
        has_residual_out=False,
        apply_silu=True,
        vec_width=8,
        cluster_size=4,
        use_pdl=False,
        fast_math=False,
    )
    carrier_cpu = mod.CompiledFusedGroupNormSilu(key=key_any, compiled=stub, spec=spec)

    # Missing residual (has_residual=True) must fail instead of aliasing x.
    with pytest.raises(ValueError, match="residual presence"):
        carrier_cpu.launch(
            x=x_cpu,
            residual=None,
            weight=w_cpu,
            bias=b_cpu,
            out=out_cpu,
            residual_out=None,
            num_groups=32,
            eps=DEFAULT_EPS,
        )
    # Missing weight (has_weight=True) must fail instead of aliasing dummy_param.
    with pytest.raises(ValueError, match="weight presence"):
        carrier_cpu.launch(
            x=x_cpu,
            residual=x_cpu,
            weight=None,
            bias=b_cpu,
            out=out_cpu,
            residual_out=None,
            num_groups=32,
            eps=DEFAULT_EPS,
        )
    # Unaligned spatial_size=17*19=323 on vec_width=8 must fail instead of misaligned 128-bit fault.
    x_odd = torch.zeros((1, 128, 17, 19), dtype=torch.bfloat16)
    out_odd = torch.empty_like(x_odd)
    with pytest.raises(ValueError, match="divisible by compiled vec_width=8"):
        carrier_cpu.launch(
            x=x_odd,
            residual=x_odd,
            weight=w_cpu,
            bias=b_cpu,
            out=out_odd,
            residual_out=None,
            num_groups=32,
            eps=DEFAULT_EPS,
        )
    # channels % num_groups != 0 must fail instead of silently truncating cpg.
    with pytest.raises(ValueError, match="divisible"):
        carrier_cpu.launch(
            x=x_cpu,
            residual=x_cpu,
            weight=w_cpu,
            bias=b_cpu,
            out=out_cpu,
            residual_out=None,
            num_groups=30,
            eps=DEFAULT_EPS,
        )
    # out overlapping weight must fail via _check_aliasing inside launch().
    with pytest.raises(ValueError, match="must not overlap"):
        carrier_cpu.launch(
            x=x_cpu,
            residual=torch.zeros_like(x_cpu),
            weight=out_cpu.view(-1)[:128],
            bias=b_cpu,
            out=out_cpu,
            residual_out=None,
            num_groups=32,
            eps=DEFAULT_EPS,
        )
    # has_residual_out=True with residual_out=None must fail instead of aliasing out.
    key_resout = mod.FusedGroupNormSiluKey(
        device_ordinal=-1,
        dtype="bfloat16",
        param_dtype="bfloat16",
        has_weight=True,
        has_bias=True,
        has_residual=True,
        has_residual_out=True,
        apply_silu=True,
        vec_width=8,
        cluster_size=4,
        use_pdl=False,
        fast_math=False,
    )
    carrier_resout = mod.CompiledFusedGroupNormSilu(
        key=key_resout, compiled=stub, spec=spec
    )
    with pytest.raises(ValueError, match="residual_out presence"):
        carrier_resout.launch(
            x=x_cpu,
            residual=x_cpu,
            weight=w_cpu,
            bias=b_cpu,
            out=out_cpu,
            residual_out=None,
            num_groups=32,
            eps=DEFAULT_EPS,
        )
    # out aliasing residual_out must fail via _check_aliasing inside launch().
    with pytest.raises(ValueError, match="must not overlap"):
        carrier_resout.launch(
            x=x_cpu,
            residual=x_cpu,
            weight=w_cpu,
            bias=b_cpu,
            out=out_cpu,
            residual_out=out_cpu,
            num_groups=32,
            eps=DEFAULT_EPS,
        )
    # Empty batch B=0 returns cleanly without launching grid_x=0.
    x_empty = torch.zeros((0, 128, 16, 16), dtype=torch.bfloat16)
    out_empty = torch.empty_like(x_empty)
    carrier_cpu.launch(
        x=x_empty,
        residual=x_empty,
        weight=w_cpu,
        bias=b_cpu,
        out=out_empty,
        residual_out=None,
        num_groups=32,
        eps=DEFAULT_EPS,
    )
    assert launched == []

    # SF2: compile_fused_group_norm_silu rejects infeasible cluster_size > 1 on live CUDA devices.
    clear_caches()
    monkeypatch.setattr(mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(mod.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(
        mod,
        "sm120_dsmem_cluster_feasible",
        lambda dev, *, num_splits, stream=None: False,
    )
    with pytest.raises(ValueError, match="not feasible"):
        compile_fused_group_norm_silu(dtype="bfloat16", cluster_size=4, device=0)

    # planning() bypasses _PROGRAM_CACHE so DeferredCuTeKernel cannot poison live runs.
    monkeypatch.setattr(
        mod,
        "sm120_dsmem_cluster_feasible",
        lambda dev, *, num_splits, stream=None: True,
    )
    monkeypatch.setattr(mod.torch.cuda, "is_current_stream_capturing", lambda: False)
    compile_calls: list[bool] = []
    plan_stub_1 = _compiled_stub(ProgramKey("cute", "test-gn-silu-plan-1"))
    plan_stub_2 = _compiled_stub(ProgramKey("cute", "test-gn-silu-plan-2"))
    stubs = [plan_stub_1, plan_stub_2]
    monkeypatch.setattr(
        mod,
        "b12x_compile",
        lambda *a, **kw: (
            compile_calls.append(mod.planning()),
            stubs[len(compile_calls) - 1],
        )[1],
    )
    monkeypatch.setattr(mod, "load_programs", lambda prog: None)
    try:
        with plan_compilations():
            planned = compile_fused_group_norm_silu(
                dtype="bfloat16", cluster_size=4, device=0
            )
        assert planned.compiled is plan_stub_1
        assert program_cache_size() == 0
        ready = compile_fused_group_norm_silu(
            dtype="bfloat16", cluster_size=4, device=0
        )
        assert ready.compiled is plan_stub_2
        assert program_cache_size() == 1
        assert (
            compile_fused_group_norm_silu(dtype="bfloat16", cluster_size=4, device=0)
            is ready
        )
    finally:
        clear_caches()
