# SPDX-FileCopyrightText: Copyright (c) 2026 FlashInfer team
# SPDX-License-Identifier: Apache-2.0

"""CPU, offline-SM120-compile, and SM120 GPU tests for ``FusedGeluTanhQuantMxfp8Kernel``."""

from __future__ import annotations

from contextlib import nullcontext
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from b12x._lib import program_cache
from b12x._lib.compile_plan import (
    CompiledCuTeProgram,
    DeferredCuTeKernel,
    ProgramKey,
    compile_only_launches,
    evict_planning_artifacts,
    load_programs,
    observe_programs,
    program_keys,
    retain_compiled_programs,
)
from b12x._lib.intrinsics.reference import (
    as_grouped_scale_view_mx,
    swizzle_block_scale,
)
from b12x._lib.runtime_control import (
    KernelResolutionFrozenError,
    kernel_resolution_guard,
)
from b12x.preparation import PreparationSession, PreparedCall
from b12x.quantization.mxfp8 import _fused_gelu_tanh_quant_mxfp8 as mod
from b12x.quantization.mxfp8._fused_gelu_tanh_quant_mxfp8 import (
    DIT_FFN_WIDTHS,
    FusedGeluTanhQuantMxfp8Kernel,
    FusedGeluTanhQuantMxfp8Query,
    TUNING,
    UE8M0_MAX_FINITE_BYTE,
    UE8M0_ZERO_SCALE_BYTE,
    _check_no_aliasing,
    _resolve_cuda_device,
    _validate_scale_tensor,
    clear_caches,
    compile_fused_gelu_tanh_quant_mxfp8,
    compute_grid_x,
    dequantize_mxfp8,
    fused_gelu_tanh_quant_mxfp8,
    fused_gelu_tanh_quant_mxfp8_reference,
    is_supported,
    mxfp8_dense_mma_scale_shape,
    mxfp8_scale_nbytes,
    mxfp8_scale_shape,
    plan_fused_gelu_tanh_quant_mxfp8,
    program_cache_size,
    validate_gelu_tanh_mxfp8_config,
)


def _require_sm12x() -> torch.device:
    if not torch.cuda.is_available() or not is_supported():
        pytest.skip("SM120/SM121 CUDA device required")
    return torch.device("cuda", torch.cuda.current_device())


def _compiled_stub(program: ProgramKey) -> CompiledCuTeProgram:
    return CompiledCuTeProgram(Mock(), program)


# ---------------------------------------------------------------------------
# CPU validation, gating, math, aliasing, cache & AST invariant tests
# ---------------------------------------------------------------------------


def test_strict_int_and_bool_validation_cpu() -> None:
    for width in (32, 64, 96, 128, 160, *DIT_FFN_WIDTHS):
        for dtype in ("bf16", "fp16"):
            for layout in ("linear", "swizzled_128x4"):
                kernel = FusedGeluTanhQuantMxfp8Kernel(
                    k=width,
                    input_dtype=dtype,
                    has_bias=False,
                    scale_layout=layout,
                    fast_math=False,
                    use_pdl=False,
                    threads=256,
                )
                assert kernel.k == width
                assert kernel.groups_k == width // 32
                assert kernel.fast_math is False

    # Reject bool where strict int is required.
    with pytest.raises(TypeError, match="strict int"):
        FusedGeluTanhQuantMxfp8Kernel(k=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="strict int"):
        FusedGeluTanhQuantMxfp8Kernel(k=128, threads=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="strict int"):
        mxfp8_scale_shape(True, 128)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="strict int"):
        mxfp8_scale_shape(4, False)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="strict int"):
        compute_grid_x(True, 128, sm_count=80)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="strict int"):
        compute_grid_x(4, 128, sm_count=True)  # type: ignore[arg-type]

    # Reject non-bool for strict boolean flags.
    with pytest.raises(TypeError, match="strict bool"):
        FusedGeluTanhQuantMxfp8Kernel(k=128, has_bias=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="strict bool"):
        FusedGeluTanhQuantMxfp8Kernel(k=128, fast_math=0)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="strict bool"):
        FusedGeluTanhQuantMxfp8Kernel(k=128, use_pdl=1)  # type: ignore[arg-type]

    # Reject invalid widths, threads, dtypes, and layouts.
    for bad_k in (0, -32, 16, 48, 3070):
        with pytest.raises(ValueError, match="k"):
            validate_gelu_tanh_mxfp8_config(k=bad_k)
    for bad_threads in (0, 16, 48, 2048):
        with pytest.raises(ValueError, match="threads"):
            validate_gelu_tanh_mxfp8_config(k=128, threads=bad_threads)
    with pytest.raises(ValueError, match="input_dtype"):
        validate_gelu_tanh_mxfp8_config(k=128, input_dtype="fp32")
    with pytest.raises(ValueError, match="bias_dtype must be None"):
        validate_gelu_tanh_mxfp8_config(k=128, has_bias=False, bias_dtype="fp32")
    with pytest.raises(ValueError, match="bias_dtype"):
        validate_gelu_tanh_mxfp8_config(k=128, has_bias=True, bias_dtype="int32")
    with pytest.raises(ValueError, match="scale_layout"):
        validate_gelu_tanh_mxfp8_config(k=128, scale_layout="block_16")

    # Shape helpers match dense MXFP8 geometry.
    assert mxfp8_scale_shape(0, 3072, "linear") == (0, 96)
    assert mxfp8_scale_shape(0, 3072, "swizzled_128x4") == (0, 96)
    assert mxfp8_scale_shape(1, 96, "swizzled_128x4") == (128, 4)
    assert mxfp8_scale_nbytes(129, 3072, "swizzled_128x4") == 2 * 24 * 512
    assert mxfp8_dense_mma_scale_shape(129, 3072) == (1, 2, 24, 32, 4, 4)
    assert compute_grid_x(0, 3072, sm_count=128) == 0
    assert compute_grid_x(1, 3072, sm_count=128) == 2
    assert compute_grid_x(4096, 15360, sm_count=128) == 128 * 8


def test_is_supported_adversarial_devices_cpu(monkeypatch) -> None:
    # CUDA unavailable: everything returns False cleanly on both CPU and GPU hosts.
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: False)
        mp.setattr(torch.cuda, "device_count", lambda: 0)
        mp.setattr(mod, "default_is_supported", lambda *_args, **_kwargs: False)
        assert is_supported() is False
        assert is_supported(None) is False
        for bad in (
            True,
            False,
            -1,
            0,
            256,
            999999,
            "cpu",
            "meta",
            "cuda",
            "cuda:0",
            "cuda:256",
            "cuda:-1",
            "cuda:abc",
            "cuda:",
            "cuda:0:1",
            "cuda: 0",
            "",
            1.5,
            object(),
        ):
            assert is_supported(bad) is False

    # Simulate an SM120 1-GPU host where default_is_supported returns True.
    delegated: list[object] = []

    def fake_default_is_supported(dev=None, **_kwargs) -> bool:
        delegated.append(dev)
        return True

    monkeypatch.setattr(mod, "default_is_supported", fake_default_is_supported)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)

    assert is_supported(None) is True
    assert is_supported("cuda") is True
    assert is_supported("cuda:0") is True
    assert is_supported(0) is True
    assert is_supported(torch.device("cuda", 0)) is True
    assert len(delegated) == 5

    # Adversarial cases MUST be rejected BEFORE torch.device('cuda:256') wraparound!
    delegated.clear()
    for bad in (
        True,
        False,
        -1,
        1,
        256,
        512,
        "cuda:1",
        "cuda:256",
        "cuda:512",
        "cuda:" + "9" * 5000,
        "cuda:-1",
        "cuda:abc",
        "cuda:",
        "cuda:0:1",
        "cuda: 0",
        "cpu",
        "meta",
        torch.device("cpu"),
        torch.device("cuda", 1),
        1.5,
        object(),
    ):
        assert is_supported(bad) is False, f"expected False for {bad!r}"
    assert delegated == [], (
        f"invalid devices leaked to default_is_supported: {delegated}"
    )

    # If default_is_supported raises AcceleratorError/RuntimeError/ValueError, return False.
    def raising_default(_dev=None, **_kwargs) -> bool:
        raise RuntimeError("simulated AcceleratorError")

    monkeypatch.setattr(mod, "default_is_supported", raising_default)
    assert is_supported(None) is False
    assert is_supported("cuda:0") is False

    # Strict _resolve_cuda_device rejects bool, malformed strings, and cuda:256.
    with pytest.raises(TypeError, match="bool"):
        _resolve_cuda_device(True)
    with pytest.raises(TypeError, match="bool"):
        _resolve_cuda_device(False)
    for bad_dev in ("cuda:256", "cuda:-1", "cuda:abc", "cuda:", "cpu", -1, 1, 256):
        with pytest.raises(ValueError):
            _resolve_cuda_device(bad_dev)


@pytest.mark.parametrize("input_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("scale_layout", ["linear", "swizzled_128x4"])
@pytest.mark.parametrize("bias_dtype", [None, torch.bfloat16, torch.float32])
def test_reference_math_layouts_and_edge_cases_cpu(
    input_dtype: torch.dtype,
    scale_layout: str,
    bias_dtype: torch.dtype | None,
) -> None:
    torch.manual_seed(20261212)
    m, k = 131, 160  # Non-multiple of 128 in both M and K!
    x = (torch.randn((m, k), dtype=torch.float32) * 1.5).to(input_dtype)
    bias = (
        (torch.randn((k,), dtype=torch.float32) * 0.25).to(bias_dtype)
        if bias_dtype is not None
        else None
    )

    # Inject edge rows: all zeros, deep negative (GELU -> 0), large positive.
    x[0].zero_()
    x[1].fill_(-20.0)
    x[2].fill_(50.0)
    if bias is not None:
        bias_zero = torch.zeros_like(bias)
        y_z, s_z = fused_gelu_tanh_quant_mxfp8_reference(
            x[:2], bias=bias_zero, scale_layout="linear"
        )
        assert torch.all(s_z == UE8M0_ZERO_SCALE_BYTE)
        assert torch.all(y_z.float() == 0.0)
        assert torch.all((y_z.view(torch.uint8) & 0x7F) == 0)

    y_fp8, scale_u8 = fused_gelu_tanh_quant_mxfp8_reference(
        x, bias=bias, scale_layout=scale_layout, scale_dtype=torch.uint8
    )
    assert y_fp8.shape == (m, k) and y_fp8.dtype == torch.float8_e4m3fn
    assert scale_u8.shape == mxfp8_scale_shape(m, k, scale_layout)
    assert scale_u8.dtype == torch.uint8
    assert not torch.any(scale_u8 == 0xFF), "UE8M0 NaN byte 0xFF must never appear"

    # Compare dequantized output against exact FP32 GELU(tanh).
    expected_f32 = F.gelu(
        x.float() + (bias.float().unsqueeze(0) if bias is not None else 0.0),
        approximate="tanh",
    )
    dequant = dequantize_mxfp8(y_fp8, scale_u8, scale_layout=scale_layout)
    assert torch.isfinite(dequant).all()
    cos = F.cosine_similarity(dequant.flatten(), expected_f32.flatten(), dim=0)
    assert float(cos.item()) > 0.998

    # Check exact swizzled_128x4 agreement with swizzle_block_scale(linear) + 6D view.
    if scale_layout == "swizzled_128x4":
        y_lin, s_lin = fused_gelu_tanh_quant_mxfp8_reference(
            x, bias=bias, scale_layout="linear", scale_dtype=torch.uint8
        )
        torch.testing.assert_close(
            y_fp8.view(torch.uint8), y_lin.view(torch.uint8), rtol=0, atol=0
        )
        torch.testing.assert_close(scale_u8, swizzle_block_scale(s_lin), rtol=0, atol=0)
        # 6D dense-GEMM strided view dequantizes identically.
        mma_view = as_grouped_scale_view_mx(scale_u8.unsqueeze(0), m, k)
        dequant_6d = dequantize_mxfp8(y_fp8, mma_view, scale_layout="swizzled_128x4")
        torch.testing.assert_close(dequant_6d, dequant, rtol=0, atol=0)

    # Empty batch M=0.
    y0, s0 = fused_gelu_tanh_quant_mxfp8_reference(
        x[:0], bias=bias, scale_layout=scale_layout, scale_dtype=torch.float8_e8m0fnu
    )
    assert y0.shape == (0, k)
    assert s0.shape == mxfp8_scale_shape(0, k, scale_layout)
    assert s0.dtype == torch.float8_e8m0fnu


def test_reference_extreme_magnitudes_never_emit_nan_scale_cpu() -> None:
    x_bf16 = torch.full((2, 64), 1e20, dtype=torch.bfloat16)
    x_bf16[1] = -1e20
    y, s = fused_gelu_tanh_quant_mxfp8_reference(x_bf16, scale_layout="linear")
    assert torch.all(s <= UE8M0_MAX_FINITE_BYTE)
    assert torch.all(s >= 1)
    assert torch.isfinite(y.float()).all()
    assert torch.all(s[1] == UE8M0_ZERO_SCALE_BYTE)
    assert torch.all(y[1].float() == 0.0)
    assert torch.all((y[1].view(torch.uint8) & 0x7F) == 0)


def test_aliasing_and_scale_layout_guards_cpu() -> None:
    m, k = 8, 128
    x = torch.randn((m, k), dtype=torch.bfloat16)
    bias = torch.randn((k,), dtype=torch.float32)
    y = torch.empty((m, k), dtype=torch.float8_e4m3fn)
    s_lin = torch.empty((m, k // 32), dtype=torch.uint8)

    # Disjoint buffers pass.
    _check_no_aliasing(x=x, bias=bias, y_fp8=y, scale_out=s_lin)

    # Disjoint 2D column slices sharing one backing buffer pass.
    shared_2d = torch.empty((m, 2 * k), dtype=torch.uint8)
    _check_no_aliasing(
        x=x,
        bias=bias,
        y_fp8=shared_2d[:, :k].view(torch.float8_e4m3fn),
        scale_out=shared_2d[:, k : k + k // 32].contiguous(),
    )
    # Disjoint 2D column slices for y_fp8 and 2D x sharing one allocation pass.
    shared_u8 = torch.empty((m, 3 * k), dtype=torch.uint8)
    x_slice = shared_u8[:, : 2 * k].view(torch.bfloat16)
    y_slice = shared_u8[:, 2 * k :].view(torch.float8_e4m3fn)
    _check_no_aliasing(x=x_slice, bias=bias, y_fp8=y_slice, scale_out=s_lin)

    # Partial overlap between y_fp8 and x raises ValueError.
    overlap_y = shared_u8[:, k : 2 * k].view(torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="must not overlap input x"):
        _check_no_aliasing(x=x_slice, bias=bias, y_fp8=overlap_y, scale_out=s_lin)

    # Output overlapping bias raises ValueError.
    with pytest.raises(ValueError, match="must not overlap input bias"):
        _check_no_aliasing(
            x=x,
            bias=bias,
            y_fp8=y,
            scale_out=bias.view(torch.uint8)[: m * (k // 32)].reshape(m, k // 32),
        )

    # y_fp8 overlapping scale_out raises ValueError.
    with pytest.raises(ValueError, match="y_fp8 and scale_out must not overlap"):
        _check_no_aliasing(
            x=x,
            bias=bias,
            y_fp8=y,
            scale_out=y.view(torch.uint8)
            .reshape(-1)[: m * (k // 32)]
            .reshape(m, k // 32),
        )

    # Validate all 5 canonical swizzled_128x4 shapes and reject bad layouts.
    dev = torch.device("cpu")
    m_sw, k_sw = 129, 256
    m_tiles, k_tiles = 2, 2
    phys = torch.empty((1, m_tiles, k_tiles, 32, 4, 4), dtype=torch.uint8)
    for valid_scale in (
        phys.reshape(-1),
        torch.empty((m_tiles * k_tiles * 512 + 64,), dtype=torch.uint8),
        phys.reshape(m_tiles * 128, k_tiles * 4),
        phys.reshape(m_tiles, k_tiles, 32, 4, 4),
        phys,
        phys.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0),
    ):
        _validate_scale_tensor(
            valid_scale, m=m_sw, k=k_sw, scale_layout="swizzled_128x4", device=dev
        )

    with pytest.raises(ValueError, match="at least"):
        _validate_scale_tensor(
            torch.empty((m_tiles * k_tiles * 512 - 1,), dtype=torch.uint8),
            m=m_sw,
            k=k_sw,
            scale_layout="swizzled_128x4",
            device=dev,
        )
    bad_6d = phys.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0).transpose(0, 1)
    with pytest.raises(ValueError, match="swizzled_128x4"):
        _validate_scale_tensor(
            bad_6d, m=m_sw, k=k_sw, scale_layout="swizzled_128x4", device=dev
        )


def test_dynamic_m_cache_size_one_and_program_cache_eviction_cpu(monkeypatch) -> None:
    """Verify cache_size == 1 across varying M, program retention, eviction, and guards."""
    clear_caches()
    program = ProgramKey("cute", "test-fused-gelu-tanh-mxfp8-prog")
    deferred = DeferredCuTeKernel(program, ("test", "gelu_mxfp8"))
    compiled_1 = _compiled_stub(program)
    compiled_2 = _compiled_stub(program)
    compile_mock = Mock(side_effect=(deferred, compiled_1, compiled_2))
    launched_args: list[tuple[object, ...]] = []

    monkeypatch.setattr(mod, "b12x_compile", compile_mock)
    monkeypatch.setattr(mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(mod, "get_num_sm", lambda _dev: 128)
    monkeypatch.setattr(
        mod, "run_compiled", lambda _raw, args: launched_args.append(args)
    )
    monkeypatch.setattr(torch.cuda, "device", lambda *_a, **_kw: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    # 1. Planning artifact eviction via program_cache registry.
    snap_before = program_cache.program_cache_snapshot()
    with (
        mod.compile_only_launches()
        if hasattr(mod, "compile_only_launches")
        else compile_only_launches()
    ):
        planned = compile_fused_gelu_tanh_quant_mxfp8(
            k=3072,
            input_dtype="bf16",
            has_bias=True,
            bias_dtype="bf16",
            scale_layout="swizzled_128x4",
            use_pdl=True,
            device=0,
        )
    assert compile_mock.call_count == 1
    assert program_cache_size() == 1
    assert program_keys(planned) == (program,)
    assert evict_planning_artifacts((program,)) == 1
    assert program_cache_size() == 0

    # 2. Real compile + retention + varying M hits the exact same cache entry (cache_size == 1).
    clear_caches()

    with retain_compiled_programs():
        with observe_programs() as observed:
            entry = compile_fused_gelu_tanh_quant_mxfp8(
                k=3072,
                input_dtype="bf16",
                has_bias=False,
                scale_layout="swizzled_128x4",
                fast_math=False,
                use_pdl=True,
                device=0,
            )
            assert entry.raw is compiled_1
            assert program in observed

        # Cache hit records program even without recompiling.
        with observe_programs() as observed_hit:
            entry_hit = compile_fused_gelu_tanh_quant_mxfp8(
                k=3072,
                input_dtype="bf16",
                has_bias=False,
                scale_layout="swizzled_128x4",
                fast_math=False,
                use_pdl=True,
                device=0,
            )
            assert entry_hit is entry
            assert program in observed_hit
        assert compile_mock.call_count == 2
        assert program_cache_size() == 1

        # Drive FusedGeluTanhQuantMxfp8State.run across varying M with CPU tensors:
        # zero recompilation and dynamic (m, grid_x) per call!
        state = mod.FusedGeluTanhQuantMxfp8State(
            query=FusedGeluTanhQuantMxfp8Query(
                k=3072,
                input_dtype="bf16",
                has_bias=False,
                scale_layout="swizzled_128x4",
                fast_math=False,
                use_pdl=True,
            ),
            device=torch.device("cpu"),
            compiled=entry,
            sm_count=128,
        )
        for m_val in (1, 7, 32, 128, 129, 1024, 4096):
            x_t = torch.zeros((m_val, 3072), dtype=torch.bfloat16)
            y_t = torch.empty((m_val, 3072), dtype=torch.float8_e4m3fn)
            s_t = torch.empty(
                mxfp8_scale_shape(m_val, 3072, "swizzled_128x4"), dtype=torch.uint8
            )
            state.run(x_t, y_t, s_t)
        assert program_cache_size() == 1
        assert compile_mock.call_count == 2
        assert [int(call[4]) for call in launched_args] == [
            1,
            7,
            32,
            128,
            129,
            1024,
            4096,
        ]
        assert [int(call[7]) for call in launched_args] == [
            compute_grid_x(m_val, 3072, sm_count=128)
            for m_val in (1, 7, 32, 128, 129, 1024, 4096)
        ]

        # load_programs traverses both CompiledFusedGeluTanhQuantMxfp8 and state cleanly.
        load_programs(entry)
        load_programs(state)

        # Retained program survives evict_unretained(()).
        program_cache.evict_unretained(())
        assert program_cache_size() == 1

    # Outside retention scope, evict_unretained(()) reclaims the cache entry cleanly.
    removed = program_cache.evict_unretained(())
    assert removed >= 1
    assert program_cache_size() == 0

    # Frozen kernel resolution guard blocks cache misses.
    with kernel_resolution_guard("test-frozen"):
        with pytest.raises(KernelResolutionFrozenError):
            compile_fused_gelu_tanh_quant_mxfp8(
                k=4096,
                input_dtype="bf16",
                device=0,
            )

    # CUDA graph capture guard blocks cache misses.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="CUDA Graph capture"):
        compile_fused_gelu_tanh_quant_mxfp8(
            k=4096,
            input_dtype="bf16",
            device=0,
        )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    # snapshot + discard_added_programs reclaims newly added unretained entries.
    rebuilt = compile_fused_gelu_tanh_quant_mxfp8(
        k=3072,
        input_dtype="bf16",
        has_bias=False,
        scale_layout="swizzled_128x4",
        fast_math=False,
        use_pdl=True,
        device=0,
    )
    assert rebuilt.raw is compiled_2
    assert program_cache_size() == 1
    dropped = program_cache.discard_added_programs(snap_before, {program})
    assert dropped >= 1
    assert program_cache_size() == 0


def test_plan_declaration_and_contract_cpu(monkeypatch) -> None:
    query = FusedGeluTanhQuantMxfp8Query(
        k=4096,
        input_dtype="bf16",
        has_bias=True,
        bias_dtype="fp32",
        scale_layout="swizzled_128x4",
        fast_math=False,
        use_pdl=True,
    )
    TUNING.validate_query(query, None)
    declaration = plan_fused_gelu_tanh_quant_mxfp8(query)
    assert declaration.query == query
    assert declaration.component_id == mod.FUSED_GELU_TANH_QUANT_MXFP8_COMPILE_ID

    with pytest.raises(TypeError, match="FusedGeluTanhQuantMxfp8Query"):
        plan_fused_gelu_tanh_quant_mxfp8(object())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="semantics belong"):
        plan_fused_gelu_tanh_quant_mxfp8(
            query, invocation=mod.FrozenMapping({"extra": 1})
        )


def test_offline_sm120_cute_compile_variants_cpu(monkeypatch) -> None:
    """Offline sm_120a CuTe-DSL compile across dtypes, biases, layouts, fast_math, and PDL."""
    cutlass_cute = pytest.importorskip("cutlass.cute")
    from cutlass.cutlass_dsl import BFloat16, Float16, Float32, Int32, Uint8

    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_120a")
    fake_stream = cutlass_cute.runtime.make_fake_stream()
    cases = (
        dict(
            k=96,
            input_dtype="bf16",
            has_bias=False,
            bias_dtype=None,
            scale_layout="linear",
            fast_math=False,
            use_pdl=False,
        ),
        dict(
            k=96,
            input_dtype="fp16",
            has_bias=True,
            bias_dtype="fp16",
            scale_layout="swizzled_128x4",
            fast_math=False,
            use_pdl=True,
        ),
        dict(
            k=3072,
            input_dtype="bf16",
            has_bias=True,
            bias_dtype="bf16",
            scale_layout="swizzled_128x4",
            fast_math=False,
            use_pdl=True,
        ),
        dict(
            k=4096,
            input_dtype="bf16",
            has_bias=True,
            bias_dtype="fp32",
            scale_layout="linear",
            fast_math=True,
            use_pdl=False,
        ),
        dict(
            k=12288,
            input_dtype="fp16",
            has_bias=False,
            bias_dtype=None,
            scale_layout="swizzled_128x4",
            fast_math=False,
            use_pdl=True,
        ),
        dict(
            k=15360,
            input_dtype="bf16",
            has_bias=True,
            bias_dtype="bf16",
            scale_layout="swizzled_128x4",
            fast_math=False,
            use_pdl=True,
        ),
    )
    dtype_map = {"bf16": BFloat16, "fp16": Float16, "fp32": Float32, None: Uint8}
    for cfg in cases:
        kernel = FusedGeluTanhQuantMxfp8Kernel(**cfg)
        x_dt = dtype_map[cfg["input_dtype"]]
        b_dt = dtype_map[cfg["bias_dtype"] if cfg["has_bias"] else None]
        s_align = (
            4
            if (cfg["scale_layout"] == "swizzled_128x4" or (cfg["k"] // 32) % 4 == 0)
            else 1
        )
        compiled = cutlass_cute.compile(
            kernel,
            cutlass_cute.runtime.make_ptr(
                x_dt, 16, cutlass_cute.AddressSpace.gmem, assumed_align=16
            ),
            cutlass_cute.runtime.make_ptr(
                b_dt, 16, cutlass_cute.AddressSpace.gmem, assumed_align=16
            ),
            cutlass_cute.runtime.make_ptr(
                Uint8, 16, cutlass_cute.AddressSpace.gmem, assumed_align=8
            ),
            cutlass_cute.runtime.make_ptr(
                Uint8, 16, cutlass_cute.AddressSpace.gmem, assumed_align=s_align
            ),
            Int32(1),
            Int32(cfg["k"]),
            Int32(cfg["k"]),
            Int32(1),
            fake_stream,
            options="--gpu-arch=sm_120a",
            no_jit_engine=True,
        )
        assert compiled is not None


# ---------------------------------------------------------------------------
# SM120 / SM121 GPU tests (auto-skipped on CPU-only hosts)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k", [96, 128, 3072, 4096, 12288, 15360])
@pytest.mark.parametrize("input_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("scale_layout", ["linear", "swizzled_128x4"])
@pytest.mark.parametrize("use_pdl", [False, True])
def test_gpu_parity_linear_and_swizzled_dit_widths(
    k: int,
    input_dtype: torch.dtype,
    scale_layout: str,
    use_pdl: bool,
) -> None:
    device = _require_sm12x()
    clear_caches()
    torch.manual_seed(101 + k)
    bias = (torch.randn((k,), dtype=torch.float32, device=device) * 0.25).to(
        input_dtype
    )

    for m in (1, 17, 128, 129):
        x = (torch.randn((m, k), dtype=torch.float32, device=device) * 1.25).to(
            input_dtype
        )
        y_fp8 = torch.full((m, k), 0xFF, dtype=torch.uint8, device=device).view(
            torch.float8_e4m3fn
        )
        scale_out = torch.full(
            mxfp8_scale_shape(m, k, scale_layout),
            0xFF,
            dtype=torch.uint8,
            device=device,
        )
        fused_gelu_tanh_quant_mxfp8(
            x,
            bias=bias,
            y_fp8=y_fp8,
            scale_out=scale_out,
            scale_layout=scale_layout,
            fast_math=False,
            use_pdl=use_pdl,
        )
        ref_y, ref_scale = fused_gelu_tanh_quant_mxfp8_reference(
            x, bias=bias, scale_layout=scale_layout, scale_dtype=torch.uint8
        )
        torch.cuda.synchronize(device)
        # Exact bit match on all UE8M0 scale bytes (including swizzled zero padding).
        torch.testing.assert_close(scale_out, ref_scale, rtol=0, atol=0)
        assert not torch.any(scale_out == 0xFF)
        # Exact or 1-ULP E4M3 match against FP32 reference.
        deq_act = dequantize_mxfp8(y_fp8, scale_out, scale_layout=scale_layout)
        deq_ref = dequantize_mxfp8(ref_y, ref_scale, scale_layout=scale_layout)
        cos = F.cosine_similarity(deq_act.flatten(), deq_ref.flatten(), dim=0)
        assert float(cos.item()) > 0.99999

    # Dynamic M MUST compile only once (cache_size == 1).
    assert program_cache_size() == 1


@pytest.mark.parametrize(
    "bias_dtype", [None, torch.bfloat16, torch.float16, torch.float32]
)
def test_gpu_bias_dtypes_edge_rows_and_strided_views(
    bias_dtype: torch.dtype | None,
) -> None:
    device = _require_sm12x()
    m, k = 135, 3072
    torch.manual_seed(777)
    # Row-strided 2D slice inside wider allocation (16-byte aligned row stride).
    wide = torch.randn((m, k + 16), dtype=torch.bfloat16, device=device)
    x = wide[:, :k]
    x[0].zero_()
    x[1].fill_(-20.0)
    bias = (
        (torch.randn((k,), dtype=torch.float32, device=device) * 0.2).to(bias_dtype)
        if bias_dtype is not None
        else None
    )

    # Canonical 6D dense-GEMM MMA scale view.
    phys = torch.full(
        mxfp8_dense_mma_scale_shape(m, k), 0xFF, dtype=torch.uint8, device=device
    )
    mma_view = phys.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0)
    y_fp8 = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=device)

    fused_gelu_tanh_quant_mxfp8(
        x,
        bias=bias,
        y_fp8=y_fp8,
        scale_out=mma_view,
        scale_layout="swizzled_128x4",
        fast_math=False,
        use_pdl=True,
    )
    ref_y, ref_scale = fused_gelu_tanh_quant_mxfp8_reference(
        x.contiguous(),
        bias=bias,
        scale_layout="swizzled_128x4",
        scale_dtype=torch.uint8,
    )
    torch.cuda.synchronize(device)
    torch.testing.assert_close(phys.reshape(ref_scale.shape), ref_scale, rtol=0, atol=0)
    deq_act = dequantize_mxfp8(y_fp8, mma_view, scale_layout="swizzled_128x4")
    deq_ref = dequantize_mxfp8(ref_y, ref_scale, scale_layout="swizzled_128x4")
    assert (
        float(F.cosine_similarity(deq_act.flatten(), deq_ref.flatten(), dim=0).item())
        > 0.99999
    )


def test_gpu_cuda_graph_replay_mutated_inputs_under_frozen_session() -> None:
    """Verify CUDA graph capture + mutated-input replay under frozen PreparationSession."""
    device = _require_sm12x()
    m, k = 129, 4096
    torch.manual_seed(42)
    x = torch.randn((m, k), dtype=torch.bfloat16, device=device)
    bias = torch.randn((k,), dtype=torch.bfloat16, device=device) * 0.2
    y_fp8 = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=device)
    scale_out = torch.empty(
        mxfp8_scale_shape(m, k, "swizzled_128x4"), dtype=torch.uint8, device=device
    )

    query = FusedGeluTanhQuantMxfp8Query(
        k=k,
        input_dtype="bf16",
        has_bias=True,
        bias_dtype="bf16",
        scale_layout="swizzled_128x4",
        fast_math=False,
        use_pdl=True,
    )
    plan = plan_fused_gelu_tanh_quant_mxfp8(query)
    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:
        session.prepare(
            (
                plan.request(
                    name="fused-gelu-tanh-mxfp8-graph",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(x, y_fp8, scale_out, bias=bias),
                        owners=(x, bias, y_fp8, scale_out),
                    ),
                ),
            )
        )
        session.freeze()

        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            fused_gelu_tanh_quant_mxfp8(
                x, bias=bias, y_fp8=y_fp8, scale_out=scale_out, plan=plan
            )
        stream.synchronize()

        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph, stream=stream):
                fused_gelu_tanh_quant_mxfp8(
                    x, bias=bias, y_fp8=y_fp8, scale_out=scale_out, plan=plan
                )

            # Replay 1: batch A.
            x_a = torch.randn((m, k), dtype=torch.bfloat16, device=device) * 0.5
            x.copy_(x_a)
            y_fp8.view(torch.uint8).fill_(0xFF)
            scale_out.fill_(0xFF)
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                graph.replay()
            stream.synchronize()
            ref_y_a, ref_s_a = fused_gelu_tanh_quant_mxfp8_reference(
                x_a, bias=bias, scale_layout="swizzled_128x4", scale_dtype=torch.uint8
            )
            torch.testing.assert_close(scale_out, ref_s_a, rtol=0, atol=0)
            deq_a = dequantize_mxfp8(y_fp8, scale_out, scale_layout="swizzled_128x4")
            ref_deq_a = dequantize_mxfp8(
                ref_y_a, ref_s_a, scale_layout="swizzled_128x4"
            )
            assert (
                float(
                    F.cosine_similarity(
                        deq_a.flatten(), ref_deq_a.flatten(), dim=0
                    ).item()
                )
                > 0.99999
            )

            # Replay 2: mutated input batch B & mutated bias (distinct scale regime).
            x_b = torch.randn((m, k), dtype=torch.bfloat16, device=device) * 4.0 + 1.5
            bias_b = torch.randn((k,), dtype=torch.bfloat16, device=device) * 1.5
            x.copy_(x_b)
            bias.copy_(bias_b)
            y_fp8.view(torch.uint8).fill_(0xFF)
            scale_out.fill_(0xFF)
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                graph.replay()
            stream.synchronize()
            ref_y_b, ref_s_b = fused_gelu_tanh_quant_mxfp8_reference(
                x_b, bias=bias_b, scale_layout="swizzled_128x4", scale_dtype=torch.uint8
            )
            torch.testing.assert_close(scale_out, ref_s_b, rtol=0, atol=0)
            assert not torch.equal(ref_s_a, ref_s_b)
            deq_b = dequantize_mxfp8(y_fp8, scale_out, scale_layout="swizzled_128x4")
            ref_deq_b = dequantize_mxfp8(
                ref_y_b, ref_s_b, scale_layout="swizzled_128x4"
            )
            assert (
                float(
                    F.cosine_similarity(
                        deq_b.flatten(), ref_deq_b.flatten(), dim=0
                    ).item()
                )
                > 0.99999
            )
        finally:
            graph.reset()


def test_query_normalization_default_bias_and_alias_state_run_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SF1: omitted bias_dtype and dtype aliases normalize identically in Query, TUNING, and State.run."""
    from contextlib import nullcontext
    from cutlass import BFloat16

    q_default = mod.FusedGeluTanhQuantMxfp8Query(
        k=256, input_dtype="bf16", has_bias=True
    )
    q_explicit = mod.FusedGeluTanhQuantMxfp8Query(
        k=256, input_dtype="bfloat16", has_bias=True, bias_dtype="bfloat16"
    )
    q_fp32_alias = mod.FusedGeluTanhQuantMxfp8Query(
        k=256, input_dtype="float16", has_bias=True, bias_dtype="float32"
    )
    assert q_default.input_dtype == "bf16"
    assert q_default.bias_dtype == "bf16"
    assert q_default == q_explicit
    assert mod.TUNING.encode_query(q_default) == mod.TUNING.encode_query(q_explicit)
    assert q_fp32_alias.input_dtype == "fp16"
    assert q_fp32_alias.bias_dtype == "fp32"

    # Exercise plan_fused_gelu_tanh_quant_mxfp8 + FusedGeluTanhQuantMxfp8State.run() with normalized query.
    plan = mod.plan_fused_gelu_tanh_quant_mxfp8(q_default)
    assert plan is not None

    launched: list[tuple[object, int]] = []
    monkeypatch.setattr(mod.torch.cuda, "device", lambda dev: nullcontext())
    monkeypatch.setattr(mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(
        mod, "run_compiled", lambda raw, args: launched.append((raw, len(args)))
    )

    fake_compiled = mod.CompiledFusedGeluTanhQuantMxfp8(
        key=mod.FusedGeluTanhQuantMxfp8Key(
            k=256,
            input_dtype="bf16",
            has_bias=True,
            bias_dtype="bf16",
            scale_layout="linear",
            fast_math=False,
            use_pdl=False,
            threads=mod.DEFAULT_THREADS,
            device_ordinal=0,
        ),
        raw="fake-program",
        x_cute_dtype=BFloat16,
        bias_cute_dtype=BFloat16,
        scale_align=4,
    )
    state = mod.FusedGeluTanhQuantMxfp8State(
        query=q_default,
        device=torch.device("cpu"),
        compiled=fake_compiled,
        sm_count=1,
    )
    x = torch.zeros((4, 256), dtype=torch.bfloat16)
    bias = torch.zeros((256,), dtype=torch.bfloat16)
    y_fp8 = torch.empty((4, 256), dtype=torch.float8_e4m3fn)
    scale_out = torch.empty((4, 8), dtype=torch.uint8)
    out_y, out_s = state.run(x, y_fp8, scale_out, bias=bias)
    assert out_y is y_fp8 and out_s is scale_out
    assert launched == [("fake-program", 9)]
