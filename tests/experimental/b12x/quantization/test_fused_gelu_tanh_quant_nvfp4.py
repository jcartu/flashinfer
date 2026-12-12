# SPDX-FileCopyrightText: Copyright (c) 2026 FlashInfer team
# SPDX-License-Identifier: Apache-2.0

"""CPU, offline-compile, and SM120 tests for fused GELU NVFP4."""

from __future__ import annotations

from contextlib import nullcontext
import sys
from unittest.mock import Mock

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op
import pytest
import torch
import torch.nn.functional as F

from b12x._lib import program_cache
from b12x._lib.compile_plan import (
    CompiledCuTeProgram,
    DeferredCuTeKernel,
    ProgramKey,
    observe_programs,
    plan_compilations,
    program_keys,
    retain_compiled_programs,
)
from b12x._lib.intrinsics.memory import st_global_u32
from b12x._lib.intrinsics.reference import quantize_grouped_nvfp4_torch
from b12x.preparation import PreparationSession, PreparedCall
from b12x.quantization import _fused_gelu_tanh_quant_nvfp4 as mod
from b12x.quantization._fused_gelu_tanh_quant_nvfp4 import (
    DIT_FFN_WIDTHS,
    FusedGeluTanhQuantNvfp4Kernel,
    FusedGeluTanhQuantNvfp4Query,
    _check_no_aliasing,
    _resolve_cuda_device,
    compile_fused_gelu_tanh_quant_nvfp4,
    compute_grid_x,
    dequantize_nvfp4,
    fused_gelu_tanh_quant_nvfp4,
    fused_gelu_tanh_quant_nvfp4_reference,
    is_supported,
    nvfp4_scale_shape,
    plan_fused_gelu_tanh_quant_nvfp4,
    program_cache_size,
)
from benchmarks.experimental.b12x import bench_fused_gelu_tanh_quant_nvfp4 as bench


def _require_sm12x() -> torch.device:
    if not torch.cuda.is_available() or not is_supported():
        pytest.skip("SM120/SM121 CUDA device required")
    return torch.device("cuda", torch.cuda.current_device())


def _reference(x, global_scale, *, bias=None, scale_layout="linear"):
    return fused_gelu_tanh_quant_nvfp4_reference(
        x, global_scale, bias=bias, scale_layout=scale_layout
    )


def _assert_shipping_parity(x, global_scale, *, bias, scale_layout) -> None:
    packed, scale = _reference(x, global_scale, bias=bias, scale_layout=scale_layout)
    value = x.float()
    if bias is not None:
        value = value + bias.float().unsqueeze(0)
    activated = F.gelu(value, approximate="tanh")
    rows = torch.full((1,), x.shape[0], dtype=torch.int32, device=x.device)
    gs = torch.as_tensor(global_scale, dtype=torch.float32, device=x.device).reshape(1)
    expected_packed, scale_view = quantize_grouped_nvfp4_torch(
        activated.unsqueeze(0), rows, gs
    )
    expected_packed = expected_packed.view(torch.uint8).squeeze(-1)
    expected_scale = (
        scale_view.permute(5, 2, 4, 0, 1, 3)
        .contiguous()
        .view(torch.uint8)
        .reshape(nvfp4_scale_shape(x.shape[0], x.shape[1], "swizzled"))
    )
    if scale_layout == "linear":
        m, n = x.shape
        rows_padded, cols_padded = nvfp4_scale_shape(m, n, "swizzled")
        expected_scale = (
            expected_scale.reshape(rows_padded // 128, cols_padded // 4, 32, 4, 4)
            .permute(0, 3, 2, 1, 4)
            .reshape(rows_padded, cols_padded)[:m, : n // 16]
        )
    torch.testing.assert_close(packed, expected_packed, rtol=0, atol=0)
    torch.testing.assert_close(scale, expected_scale, rtol=0, atol=0)


def test_strict_config_geometry_and_device_validation_cpu() -> None:
    for n in (16, 48, 80, 3072, 4096, 8192, 12288, 14336, 16384):
        for dtype in ("bf16", "fp16"):
            for layout in ("linear", "swizzled"):
                kernel = FusedGeluTanhQuantNvfp4Kernel(
                    n=n, input_dtype=dtype, scale_layout=layout
                )
                assert kernel.n == n and kernel.blocks == n // 16
    assert nvfp4_scale_shape(129, 48, "linear") == (129, 3)
    assert nvfp4_scale_shape(129, 48, "swizzled") == (256, 4)
    assert nvfp4_scale_shape(0, 80, "swizzled") == (0, 8)
    assert compute_grid_x(1, 80) == 1
    assert compute_grid_x(5000, 80) == 4096
    for call in (
        lambda: FusedGeluTanhQuantNvfp4Kernel(n=True),
        lambda: FusedGeluTanhQuantNvfp4Kernel(n=128, threads=True),
        lambda: nvfp4_scale_shape(True, 128),
        lambda: compute_grid_x(4, True),
    ):
        with pytest.raises(TypeError, match="strict int"):
            call()
    for name in ("has_bias", "fast_math", "use_pdl", "x_aligned"):
        with pytest.raises(TypeError, match="strict bool"):
            FusedGeluTanhQuantNvfp4Kernel(n=128, **{name: 1})
    for n in (0, -16, 17, 32 + 1):
        with pytest.raises(ValueError, match="n"):
            FusedGeluTanhQuantNvfp4Kernel(n=n)
    with pytest.raises(ValueError, match="bias_dtype"):
        FusedGeluTanhQuantNvfp4Kernel(n=128, bias_dtype="fp32")
    with pytest.raises(ValueError, match="scale_layout"):
        FusedGeluTanhQuantNvfp4Kernel(n=128, scale_layout="swizzled_128x4")
    with pytest.raises(ValueError, match="input_dtype"):
        FusedGeluTanhQuantNvfp4Kernel(n=128, input_dtype="fp32")
    with pytest.raises(ValueError, match="bias_dtype"):
        FusedGeluTanhQuantNvfp4Kernel(n=128, has_bias=True, bias_dtype="int32")


def test_is_supported_is_portable_and_adversarial_cpu(monkeypatch) -> None:
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: False)
        mp.setattr(torch.cuda, "device_count", lambda: 0)
        mp.setattr(mod, "default_is_supported", lambda *_a, **_kw: False)
        for device in (None, 0, "cuda", "cuda:0"):
            assert is_supported(device) is False
        for device in (
            True,
            False,
            -1,
            256,
            "cuda:256",
            "cuda:999999",
            "cuda:-1",
            "cuda:abc",
            "cuda:",
            "cuda:0:1",
            "cuda: 0",
            "cuda:00",
            "cpu",
            "",
            1.5,
            object(),
        ):
            assert is_supported(device) is False

    delegated = []

    def supported(device=None):
        delegated.append(device)
        return True

    monkeypatch.setattr(mod, "default_is_supported", supported)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    for device in (None, 0, "cuda", "cuda:0", torch.device("cuda", 0)):
        assert is_supported(device) is True
    assert len(delegated) == 5
    delegated.clear()
    for device in (1, 256, "cuda:1", "cuda:256", torch.device("cpu")):
        assert is_supported(device) is False
    assert delegated == []
    with pytest.raises(TypeError, match="bool"):
        _resolve_cuda_device(True)
    with pytest.raises(ValueError, match="invalid CUDA device"):
        _resolve_cuda_device("cuda:256")


@pytest.mark.parametrize("input_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "bias_dtype", [None, torch.bfloat16, torch.float16, torch.float32]
)
@pytest.mark.parametrize("scale_layout", ["linear", "swizzled"])
def test_reference_matches_shipping_quantizer_cpu(
    input_dtype, bias_dtype, scale_layout
) -> None:
    torch.manual_seed(1205)
    m, n = 131, 80
    x = (torch.randn((m, n), dtype=torch.float32) * 1.5).to(input_dtype)
    bias = (
        (torch.randn((n,), dtype=torch.float32) * 0.2).to(bias_dtype)
        if bias_dtype is not None
        else None
    )
    x[0].zero_()
    x[1].fill_(-20.0)
    x[2].fill_(20.0)
    _assert_shipping_parity(x, 1.25, bias=bias, scale_layout=scale_layout)
    packed, scale = _reference(x, 1.25, bias=bias, scale_layout=scale_layout)
    dequant = dequantize_nvfp4(packed, scale, scale_layout=scale_layout)
    assert torch.isfinite(dequant).all()
    assert dequant.shape == (m, n)


def test_reference_large_shape_and_benchmark_unfused_cpu() -> None:
    torch.manual_seed(9)
    x = torch.randn((7, 3072), dtype=torch.bfloat16)
    bias = torch.randn((3072,), dtype=torch.float32) * 0.1
    expected = _reference(x, 0.75, bias=bias, scale_layout="swizzled")
    actual = bench._unfused(x, bias, 0.75, scale_layout="swizzled")
    assert bench._median_us({"replay_us": [2.0, 9.0, 1.0], "metadata_us": [0.0]}) == 2.0
    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
    torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)


def test_reference_zero_subnormal_ties_and_extremes_cpu() -> None:
    x = torch.zeros((5, 48), dtype=torch.bfloat16)
    packed, scale = _reference(x, 1.0, scale_layout="swizzled")
    assert torch.count_nonzero(packed) == 0
    assert torch.count_nonzero(scale) == 0
    packed, scale = _reference(x, 0.0)
    assert torch.count_nonzero(packed) == 0
    assert torch.count_nonzero(scale) == 0

    activated = torch.full((1, 16), 1.0, dtype=torch.float32)
    for scale in (2.0**-8, 2.0**-9, 2.0**-10, 2.0**-11):
        packed, sf = mod._quantize_activated_nvfp4(activated, scale * 6.0)
        expected_byte = torch.tensor(scale, dtype=torch.float32).to(torch.float8_e4m3fn)
        assert sf.item() == int(expected_byte.view(torch.uint8))
        assert torch.isfinite(dequantize_nvfp4(packed, sf)).all()

    values = torch.tensor(
        [
            [
                0.25,
                -0.25,
                0.75,
                -0.75,
                1.25,
                -1.25,
                1.75,
                -1.75,
                2.5,
                -2.5,
                3.5,
                -3.5,
                4.5,
                -4.5,
                5.5,
                -6.0,
            ]
        ],
        dtype=torch.float32,
    )
    packed, sf = mod._quantize_activated_nvfp4(values, 6.0)
    assert sf.item() == 0x4C
    assert packed.view(-1).tolist() == [0x00, 0xA2, 0xA2, 0xC4, 0xC4, 0xE6, 0xE6, 0xF7]

    extreme = torch.full((2, 48), torch.finfo(torch.bfloat16).max, dtype=torch.bfloat16)
    extreme[1].neg_()
    packed, scale = _reference(extreme, 1.0)
    assert torch.isfinite(dequantize_nvfp4(packed, scale)).all()
    assert torch.all(scale[0] == 0x7E)
    assert torch.count_nonzero(scale[1]) == 0
    for sign, row in ((1, 0), (-1, 1)):
        bias = torch.full((48,), sign * torch.finfo(torch.float32).max)
        output, scales = _reference(extreme[row : row + 1], 1.0, bias=bias)
        assert torch.all(scales == (0x7E if sign > 0 else 0))
        assert torch.all(output == (0x77 if sign > 0 else 0))
    with pytest.raises(ValueError, match="padded row"):
        nvfp4_scale_shape(2**31 - 1, 48, "swizzled")
    empty = _reference(extreme[:0], 1.0, scale_layout="swizzled")
    assert empty[0].shape == (0, 24) and empty[1].shape == (0, 4)


def test_partial_and_mixed_dtype_aliases_rejected_cpu() -> None:
    m, n = 3, 48
    x = torch.randn((m, n), dtype=torch.bfloat16)
    bias = torch.randn((n,), dtype=torch.float32)
    gs = torch.ones((1,), dtype=torch.float32)
    packed = torch.empty((m, n // 2), dtype=torch.uint8)
    scale = torch.empty((m, n // 16), dtype=torch.uint8)
    _check_no_aliasing(
        x=x, bias=bias, global_scale=gs, packed_out=packed, scale_out=scale
    )
    shared = torch.empty((m * n * 2,), dtype=torch.uint8)
    aliased_x = shared[: m * n * 2].view(torch.bfloat16).reshape(m, n)
    partial = shared[n : n + m * n // 2].reshape(m, n // 2)
    with pytest.raises(ValueError, match="packed_out must not overlap x"):
        _check_no_aliasing(
            x=aliased_x,
            bias=bias,
            global_scale=gs,
            packed_out=partial,
            scale_out=scale,
        )
    with pytest.raises(ValueError, match="scale_out must not overlap bias"):
        _check_no_aliasing(
            x=x,
            bias=bias,
            global_scale=gs,
            packed_out=packed,
            scale_out=bias.view(torch.uint8)[: m * n // 16].reshape(m, n // 16),
        )
    with pytest.raises(ValueError, match="packed_out and scale_out"):
        _check_no_aliasing(
            x=x,
            bias=bias,
            global_scale=gs,
            packed_out=packed,
            scale_out=packed.reshape(-1)[: m * n // 16].reshape(m, n // 16),
        )


def test_planning_bypass_warm_hit_dynamic_m_and_eviction_cpu(monkeypatch) -> None:
    mod.clear_caches()
    program = ProgramKey("cute", "fused-gelu-nvfp4-test")
    deferred_a = DeferredCuTeKernel(program, ("test", "a"))
    deferred_b = DeferredCuTeKernel(program, ("test", "b"))
    compiled_a = CompiledCuTeProgram(Mock(), program)
    compiled_b = CompiledCuTeProgram(Mock(), program)
    compile_mock = Mock(side_effect=(deferred_a, deferred_b, compiled_a, compiled_b))
    real_kernel = mod.FusedGeluTanhQuantNvfp4Kernel
    init_calls = 0

    def counted_kernel(**kwargs):
        nonlocal init_calls
        init_calls += 1
        return real_kernel(**kwargs)

    monkeypatch.setattr(mod, "FusedGeluTanhQuantNvfp4Kernel", counted_kernel)
    monkeypatch.setattr(mod, "b12x_compile", compile_mock)
    monkeypatch.setattr(mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", lambda *_a, **_kw: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    kwargs = dict(n=80, has_bias=True, bias_dtype="bf16", use_pdl=True, device=0)
    with plan_compilations():
        first = compile_fused_gelu_tanh_quant_nvfp4(**kwargs)
        second = compile_fused_gelu_tanh_quant_nvfp4(**kwargs)
        assert first is not second
        assert program_cache_size() == 0
    assert compile_mock.call_count == 2
    init_calls = 0
    spec = compile_mock.call_args.kwargs["compile_spec"]
    assert spec.legacy is False

    with retain_compiled_programs():
        with observe_programs() as observed:
            entry = compile_fused_gelu_tanh_quant_nvfp4(**kwargs)
        assert entry.raw is compiled_a and program in observed
        with observe_programs() as observed_hit:
            assert compile_fused_gelu_tanh_quant_nvfp4(**kwargs) is entry
        assert program in observed_hit
        assert compile_mock.call_count == 3
        assert init_calls == 1
        assert program_cache_size() == 1

        state = mod.FusedGeluTanhQuantNvfp4State(
            query=FusedGeluTanhQuantNvfp4Query(n=80, has_bias=True),
            device=torch.device("cpu"),
            compiled=entry,
        )
        launched = []
        monkeypatch.setattr(
            mod, "run_compiled", lambda _raw, args: launched.append(args)
        )
        for m in (1, 7, 128, 129, 4097):
            x = torch.zeros((m, 80), dtype=torch.bfloat16)
            bias = torch.zeros((80,), dtype=torch.bfloat16)
            gs = torch.ones((1,), dtype=torch.float32)
            packed = torch.empty((m, 40), dtype=torch.uint8)
            scale = torch.empty((m, 5), dtype=torch.uint8)
            state.run(x, gs, packed, scale, bias=bias)
        assert [int(args[5]) for args in launched] == [1, 7, 128, 129, 4097]
        assert [int(args[7]) for args in launched] == [1, 7, 128, 129, 4096]
        assert compile_mock.call_count == 3 and program_cache_size() == 1
        program_cache.evict_unretained(())
        assert program_cache_size() == 1
    assert program_cache.evict_unretained(()) >= 1
    assert program_cache_size() == 0
    rebuilt = compile_fused_gelu_tanh_quant_nvfp4(**kwargs)
    assert rebuilt.raw is compiled_b and init_calls == 2
    mod.clear_caches()


def test_unaligned_compiled_state_uses_scalar_launch_cpu(monkeypatch) -> None:
    program = ProgramKey("cute", "fused-gelu-nvfp4-unaligned")
    raw = CompiledCuTeProgram(Mock(), program)
    key = mod.FusedGeluTanhQuantNvfp4Key(
        device_ordinal=0,
        n=48,
        input_dtype="bf16",
        has_bias=True,
        bias_dtype="bf16",
        scale_layout="linear",
        fast_math=False,
        use_pdl=True,
        threads=256,
        x_aligned=False,
        bias_aligned=False,
        packed_aligned=False,
    )
    entry = mod.CompiledFusedGeluTanhQuantNvfp4(
        key=key,
        raw=raw,
        x_cute_dtype=cutlass.BFloat16,
        bias_cute_dtype=cutlass.BFloat16,
    )
    state = mod.FusedGeluTanhQuantNvfp4State(
        query=FusedGeluTanhQuantNvfp4Query(n=48, has_bias=True),
        device=torch.device("cpu"),
        compiled=entry,
    )
    m = 17
    x = torch.randn((m * 48 + 1,), dtype=torch.bfloat16)[1:].view(m, 48)
    bias = torch.randn((49,), dtype=torch.bfloat16)[1:]
    packed = torch.empty((m * 24 + 1,), dtype=torch.uint8)[1:].view(m, 24)
    scale = torch.empty((m * 3 + 1,), dtype=torch.uint8)[1:].view(m, 3)
    gs = torch.ones((1,), dtype=torch.float32)
    for tensor in (x, bias, packed, scale):
        assert tensor.is_contiguous() and tensor.data_ptr() % 16 != 0
    launched = []
    monkeypatch.setattr(torch.cuda, "device", lambda *_a, **_kw: nullcontext())
    monkeypatch.setattr(mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(mod, "run_compiled", lambda _raw, args: launched.append(args))
    state.run(x, gs, packed, scale, bias=bias)
    assert len(launched) == 1


def test_plan_contract_and_capture_miss_cpu(monkeypatch) -> None:
    query = FusedGeluTanhQuantNvfp4Query(n=80, has_bias=True)
    assert query.bias_dtype == "bf16"
    plan = plan_fused_gelu_tanh_quant_nvfp4(query)
    assert plan.component_id == mod.COMPILE_ID
    with pytest.raises(ValueError, match="semantics belong"):
        plan_fused_gelu_tanh_quant_nvfp4(query, invocation=mod.FrozenMapping({"x": 1}))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", lambda *_a, **_kw: nullcontext())
    with pytest.raises(RuntimeError, match="CUDA Graph capture"):
        compile_fused_gelu_tanh_quant_nvfp4(n=48, device=0)


@dsl_user_op
def _nanosleep_u32(ns: Int32, *, loc=None, ip=None) -> None:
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


def _early_release_body(address, value) -> None:
    cute.arch.griddepcontrol_launch_dependents()
    # A single nanosleep is capped at approximately one millisecond.
    for _ in range(16):
        _nanosleep_u32(Int32(500_000))
    st_global_u32(address, value)


class _EarlyReleaseProducer:
    @cute.jit
    def __call__(self, out_ptr: cute.Pointer, value: Uint32, stream: cuda.CUstream):
        self.kernel(out_ptr, value).launch(
            grid=(1, 1, 1), block=(32, 1, 1), stream=stream, use_pdl=False
        )

    @cute.kernel
    def kernel(self, out_ptr: cute.Pointer, value: Uint32) -> None:
        if cute.arch.thread_idx()[0] == Int32(0):
            _early_release_body(mod.Int64(out_ptr.toint()), value)


def test_early_release_body_orders_release_sleep_store_cpu(monkeypatch) -> None:
    events = []
    monkeypatch.setattr(
        cute.arch,
        "griddepcontrol_launch_dependents",
        lambda: events.append("release"),
    )
    monkeypatch.setattr(
        sys.modules[__name__], "_nanosleep_u32", lambda _ns: events.append("sleep")
    )
    monkeypatch.setattr(
        sys.modules[__name__],
        "st_global_u32",
        lambda _address, _value: events.append("store"),
    )
    _early_release_body(0, 0)
    assert events == ["release", *(["sleep"] * 16), "store"]


def _offline_compile(kernel, *args):
    return cute.compile(
        kernel,
        *args,
        cute.runtime.make_fake_stream(),
        options="--gpu-arch=sm_120a",
        no_jit_engine=True,
    )


def _ptr(dtype, align=16):
    return cute.runtime.make_ptr(dtype, 16, cute.AddressSpace.gmem, assumed_align=align)


def test_offline_sm120_compile_all_lowering_variants_cpu(monkeypatch) -> None:
    pytest.importorskip("cutlass.cute")
    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_120a")
    from cutlass import BFloat16, Float16, Float32, Uint8

    cases = (
        dict(n=48, input_dtype="bf16", scale_layout="linear"),
        dict(
            n=80,
            input_dtype="fp16",
            has_bias=True,
            bias_dtype="fp16",
            scale_layout="swizzled",
            use_pdl=True,
        ),
        dict(
            n=3072,
            input_dtype="bf16",
            has_bias=True,
            bias_dtype="bf16",
            scale_layout="swizzled",
            use_pdl=True,
        ),
        dict(
            n=4096, input_dtype="bf16", has_bias=True, bias_dtype="fp32", fast_math=True
        ),
        dict(n=8192, input_dtype="fp16", scale_layout="swizzled"),
        dict(
            n=12288,
            input_dtype="bf16",
            has_bias=True,
            bias_dtype="fp32",
            scale_layout="swizzled",
            use_pdl=True,
        ),
        dict(n=14336, input_dtype="fp16", has_bias=True, bias_dtype="fp16"),
        dict(
            n=16384,
            input_dtype="bf16",
            scale_layout="swizzled",
            fast_math=True,
            use_pdl=True,
        ),
        dict(
            n=80,
            input_dtype="bf16",
            has_bias=True,
            bias_dtype="fp32",
            x_aligned=False,
            bias_aligned=False,
            packed_aligned=False,
            use_pdl=True,
        ),
    )
    for config in cases:
        kernel = FusedGeluTanhQuantNvfp4Kernel(**config)
        x_dtype = {"bf16": BFloat16, "fp16": Float16}[config["input_dtype"]]
        bias_dtype = {
            None: Uint8,
            "bf16": BFloat16,
            "fp16": Float16,
            "fp32": Float32,
        }[config.get("bias_dtype")]
        compiled = _offline_compile(
            kernel,
            _ptr(x_dtype, 16 if config.get("x_aligned", True) else 2),
            _ptr(bias_dtype, 16 if config.get("bias_aligned", True) else 2),
            _ptr(Float32, 4),
            _ptr(Uint8, 8 if config.get("packed_aligned", True) else 1),
            _ptr(Uint8, 1),
            Int32(1),
            Int32(128 if config.get("scale_layout") == "swizzled" else 1),
            Int32(1),
        )
        assert compiled is not None
    producer = _offline_compile(_EarlyReleaseProducer(), _ptr(Uint32, 4), Uint32(0))
    assert producer is not None


@pytest.mark.parametrize("n", [48, 80, *DIT_FFN_WIDTHS])
@pytest.mark.parametrize("input_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("scale_layout", ["linear", "swizzled"])
def test_gpu_parity_tails_large_widths_and_dynamic_m(
    n, input_dtype, scale_layout
) -> None:
    device = _require_sm12x()
    mod.clear_caches()
    torch.manual_seed(100 + n)
    bias = torch.randn((n,), dtype=input_dtype, device=device) * 0.1
    gs = torch.tensor([1.25], dtype=torch.float32, device=device)
    for m in (1, 17, 129):
        x = torch.randn((m, n), dtype=input_dtype, device=device)
        packed = torch.empty((m, n // 2), dtype=torch.uint8, device=device)
        scale = torch.empty(
            nvfp4_scale_shape(m, n, scale_layout), dtype=torch.uint8, device=device
        )
        fused_gelu_tanh_quant_nvfp4(
            x,
            gs,
            bias=bias,
            packed_out=packed,
            scale_out=scale,
            scale_layout=scale_layout,
            use_pdl=True,
        )
        expected = _reference(x, gs, bias=bias, scale_layout=scale_layout)
        torch.cuda.synchronize(device)
        torch.testing.assert_close(packed, expected[0], rtol=0, atol=0)
        torch.testing.assert_close(scale, expected[1], rtol=0, atol=0)
    assert program_cache_size() == 1


@pytest.mark.parametrize("use_pdl", [False, True])
def test_gpu_fast_math_and_no_pdl(use_pdl) -> None:
    device = _require_sm12x()
    m, n = 17, 80
    x = torch.randn((m, n), dtype=torch.float16, device=device)
    # Exercise zero, negative-zero, and large-magnitude edge rows under fast_math=True.
    x[0, :16] = 0.0
    x[1, :16] = -0.0
    x[2, :16] = 1.0e4
    x[3, :16] = -1.0e4
    gs = torch.tensor([0.75], dtype=torch.float32, device=device)
    packed, scale = fused_gelu_tanh_quant_nvfp4(
        x, gs, scale_layout="swizzled", fast_math=True, use_pdl=use_pdl
    )
    expected = _reference(x, gs, scale_layout="swizzled")
    actual_deq = dequantize_nvfp4(packed, scale, scale_layout="swizzled")
    expected_deq = dequantize_nvfp4(*expected, scale_layout="swizzled")
    assert torch.isfinite(actual_deq).all()
    assert torch.count_nonzero(packed[0, :8]) == 0
    assert torch.count_nonzero(packed[1, :8]) == 0
    similarity = F.cosine_similarity(
        actual_deq.flatten(), expected_deq.flatten(), dim=0
    )
    assert similarity.item() > 0.999


@pytest.mark.parametrize("n", [48, 80])
def test_gpu_unaligned_scalar_fallback(n) -> None:
    device = _require_sm12x()
    m = 17
    x = torch.randn((m * n + 1,), dtype=torch.bfloat16, device=device)[1:].view(m, n)
    bias = torch.randn((n + 1,), dtype=torch.bfloat16, device=device)[1:].mul_(0.1)
    packed = torch.empty((m * n // 2 + 1,), dtype=torch.uint8, device=device)[1:].view(
        m, n // 2
    )
    scale = torch.empty((m * n // 16 + 1,), dtype=torch.uint8, device=device)[1:].view(
        m, n // 16
    )
    for tensor in (x, bias, packed, scale):
        assert tensor.is_contiguous()
        assert tensor.data_ptr() % 16 != 0
    gs = torch.tensor([1.25], dtype=torch.float32, device=device)
    fused_gelu_tanh_quant_nvfp4(
        x, gs, bias=bias, packed_out=packed, scale_out=scale, use_pdl=True
    )
    expected = _reference(x, gs, bias=bias)
    torch.cuda.synchronize(device)
    torch.testing.assert_close(packed, expected[0], rtol=0, atol=0)
    torch.testing.assert_close(scale, expected[1], rtol=0, atol=0)


def _assert_gpu_outputs(device, x, gs, packed, scale) -> None:
    expected = _reference(x, gs, scale_layout="swizzled")
    torch.cuda.synchronize(device)
    torch.testing.assert_close(packed, expected[0], rtol=0, atol=0)
    torch.testing.assert_close(scale, expected[1], rtol=0, atol=0)


def test_gpu_pdl_early_release_producer_chain() -> None:
    device = _require_sm12x()
    m, n = 2, 48
    x = torch.randn((m, n), dtype=torch.bfloat16, device=device)
    gs = torch.tensor([1.0], dtype=torch.float32, device=device)
    packed = torch.empty((m, n // 2), dtype=torch.uint8, device=device)
    scale = torch.empty(
        nvfp4_scale_shape(m, n, "swizzled"), dtype=torch.uint8, device=device
    )
    compiled = compile_fused_gelu_tanh_quant_nvfp4(
        n=n, scale_layout="swizzled", use_pdl=True, device=device
    )
    producer = cute.compile(
        _EarlyReleaseProducer(),
        _ptr(Uint32, 4),
        Uint32(0),
        mod.current_cuda_stream(),
    )
    value = Uint32(0x40003F80)

    def run_chain() -> None:
        producer(
            mod.make_ptr(Uint32, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            value,
            mod.current_cuda_stream(),
        )
        fused_gelu_tanh_quant_nvfp4(
            x,
            gs,
            packed_out=packed,
            scale_out=scale,
            scale_layout="swizzled",
            use_pdl=True,
            compiled=compiled,
        )

    x[0, 0] = -3.0
    x[0, 1] = -4.0
    run_chain()
    _assert_gpu_outputs(device, x, gs, packed, scale)

    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        run_chain()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph, stream=stream):
            run_chain()
        for _ in range(3):
            x[0, 0] = -3.0
            x[0, 1] = -4.0
            packed.fill_(0xFF)
            scale.fill_(0xFF)
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                graph.replay()
            stream.synchronize()
            _assert_gpu_outputs(device, x, gs, packed, scale)
    finally:
        graph.reset()


def test_gpu_prepared_graph_replay_mutates_inputs() -> None:
    device = _require_sm12x()
    m, n = 129, 80
    x = torch.randn((m, n), dtype=torch.bfloat16, device=device)
    bias = torch.randn((n,), dtype=torch.bfloat16, device=device) * 0.1
    gs = torch.tensor([1.25], dtype=torch.float32, device=device)
    packed = torch.empty((m, n // 2), dtype=torch.uint8, device=device)
    scale = torch.empty(
        nvfp4_scale_shape(m, n, "swizzled"), dtype=torch.uint8, device=device
    )
    query = FusedGeluTanhQuantNvfp4Query(
        n=n, has_bias=True, scale_layout="swizzled", use_pdl=True
    )
    plan = plan_fused_gelu_tanh_quant_nvfp4(query)
    with PreparationSession(
        device=device, autotune=False, compile_workers=1, reclaim_programs=False
    ) as session:
        session.prepare(
            (
                plan.request(
                    name="fused-gelu-nvfp4",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(x, gs, packed, scale, bias=bias),
                        owners=(x, gs, bias, packed, scale),
                    ),
                ),
            )
        )
        session.freeze()
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            fused_gelu_tanh_quant_nvfp4(
                x,
                gs,
                bias=bias,
                packed_out=packed,
                scale_out=scale,
                plan=plan,
            )
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph, stream=stream):
                fused_gelu_tanh_quant_nvfp4(
                    x,
                    gs,
                    bias=bias,
                    packed_out=packed,
                    scale_out=scale,
                    plan=plan,
                )
            for scale_factor in (0.5, 2.0):
                updated = torch.randn((m, n), dtype=torch.bfloat16, device=device)
                updated_bias = torch.randn((n,), dtype=torch.bfloat16, device=device)
                x.copy_(updated * scale_factor)
                bias.copy_(updated_bias * scale_factor)
                stream.wait_stream(torch.cuda.current_stream(device))
                with torch.cuda.stream(stream):
                    graph.replay()
                stream.synchronize()
                expected = _reference(x, gs, bias=bias, scale_layout="swizzled")
                torch.testing.assert_close(packed, expected[0], rtol=0, atol=0)
                torch.testing.assert_close(scale, expected[1], rtol=0, atol=0)
        finally:
            graph.reset()


def test_validate_config_rejects_unaligned_bias_without_bias_cpu() -> None:
    with pytest.raises(ValueError, match="bias_aligned must be True"):
        FusedGeluTanhQuantNvfp4Kernel(
            n=48, input_dtype="bf16", has_bias=False, bias_aligned=False
        )


class _FakeCudaTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, shape: tuple[int, ...], dtype: torch.dtype, ptr: int):
        base = torch.empty(shape, dtype=dtype)
        obj = torch.Tensor._make_subclass(cls, base, require_grad=False)
        obj._fake_ptr = ptr
        return obj

    @property
    def device(self) -> torch.device:  # type: ignore[override]
        return torch.device("cuda", 0)

    @property
    def is_cuda(self) -> bool:  # type: ignore[override]
        return True

    def data_ptr(self) -> int:
        return self._fake_ptr


def test_unaligned_bias_free_launch_uses_aligned_dummy_bias_ptr_cpu(
    monkeypatch,
) -> None:
    """B1 regression: unaligned x with bias=None must not fail make_ptr alignment."""
    from b12x._lib.compile_plan import ProgramKey, attach_programs

    key = mod.FusedGeluTanhQuantNvfp4Key(
        device_ordinal=0,
        n=48,
        input_dtype="bf16",
        has_bias=False,
        bias_dtype=None,
        scale_layout="linear",
        fast_math=False,
        use_pdl=True,
        threads=mod.DEFAULT_THREADS,
        x_aligned=False,
        bias_aligned=True,
        packed_aligned=False,
    )
    prog_key = ProgramKey("cute", "b1-unaligned-bias-free", "test")
    raw = type("Raw", (), {"__b12x_programs__": (prog_key,)})()
    compiled = mod.CompiledFusedGeluTanhQuantNvfp4(
        key=key, raw=raw, x_cute_dtype=cutlass.BFloat16, bias_cute_dtype=cutlass.Uint8
    )
    attach_programs(compiled, raw)
    launched_args = []

    # x is 2-byte aligned (NOT 16-byte aligned), packed_out is 1-byte aligned.
    fake_x = _FakeCudaTensor((4, 48), torch.bfloat16, 0x1002)
    fake_gs = _FakeCudaTensor((1,), torch.float32, 0x4000)
    fake_packed = _FakeCudaTensor((4, 24), torch.uint8, 0x5001)
    fake_scale = _FakeCudaTensor((4, 3), torch.uint8, 0x6001)

    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "device", lambda _d: nullcontext())
        mp.setattr(mod, "current_cuda_stream", lambda: cuda.CUstream(0))
        mp.setattr(
            mod,
            "run_compiled",
            lambda _raw, args: launched_args.append(args),
        )
        out_p, out_s = mod._launch(
            compiled,
            fake_x,
            fake_gs,
            fake_packed,
            fake_scale,
            bias=None,
            device=torch.device("cuda", 0),
            stream=None,
        )
    assert out_p is fake_packed and out_s is fake_scale
    assert len(launched_args) == 1
    assert int(launched_args[0][1]._pointer) == 16


def test_compiled_argument_rejects_option_mismatches_cpu(monkeypatch) -> None:
    """SF2 regression: mismatched scale_layout/fast_math/use_pdl/threads must raise ValueError."""
    key = mod.FusedGeluTanhQuantNvfp4Key(
        device_ordinal=0,
        n=3072,
        input_dtype="bf16",
        has_bias=False,
        bias_dtype=None,
        scale_layout="swizzled",
        fast_math=False,
        use_pdl=True,
        threads=mod.DEFAULT_THREADS,
        x_aligned=True,
        bias_aligned=True,
        packed_aligned=True,
    )
    compiled = mod.CompiledFusedGeluTanhQuantNvfp4(
        key=key,
        raw=Mock(),
        x_cute_dtype=cutlass.BFloat16,
        bias_cute_dtype=cutlass.Uint8,
    )

    fake_x = _FakeCudaTensor((128, 3072), torch.bfloat16, 0x1000)
    fake_gs = _FakeCudaTensor((1,), torch.float32, 0x4000)

    for kwargs in (
        dict(scale_layout="linear", fast_math=False, use_pdl=True),
        dict(scale_layout="swizzled", fast_math=True, use_pdl=True),
        dict(scale_layout="swizzled", fast_math=False, use_pdl=False),
        dict(scale_layout="swizzled", fast_math=False, use_pdl=True, threads=128),
    ):
        with pytest.raises(ValueError, match="compiled configuration"):
            fused_gelu_tanh_quant_nvfp4(
                fake_x,
                fake_gs,
                compiled=compiled,
                **kwargs,
            )


def test_offline_sm120_pdl_ptx_has_zero_noncoherent_loads_cpu(tmp_path) -> None:
    """SF1 regression: verify unaligned and aligned use_pdl=True PTX emit zero ld.global.nc."""
    from cutlass import BFloat16, Float32, Uint8

    for tag, cfg in (
        (
            "aligned_bias_pdl",
            dict(
                n=48,
                input_dtype="bf16",
                has_bias=True,
                bias_dtype="bf16",
                scale_layout="swizzled",
                use_pdl=True,
                x_aligned=True,
                bias_aligned=True,
                packed_aligned=True,
            ),
        ),
        (
            "unaligned_bias_pdl",
            dict(
                n=80,
                input_dtype="bf16",
                has_bias=True,
                bias_dtype="bf16",
                scale_layout="linear",
                use_pdl=True,
                x_aligned=False,
                bias_aligned=False,
                packed_aligned=False,
            ),
        ),
        (
            "unaligned_nobias_pdl",
            dict(
                n=80,
                input_dtype="bf16",
                has_bias=False,
                bias_dtype=None,
                scale_layout="swizzled",
                use_pdl=True,
                x_aligned=False,
                bias_aligned=True,
                packed_aligned=False,
            ),
        ),
    ):
        kernel = FusedGeluTanhQuantNvfp4Kernel(**cfg)
        dump_dir = tmp_path / tag
        dump_dir.mkdir(parents=True, exist_ok=True)
        bias_cute = BFloat16 if cfg["has_bias"] else Uint8
        compiled = cute.compile(
            kernel,
            mod.make_ptr(
                BFloat16,
                16,
                cute.AddressSpace.gmem,
                assumed_align=16 if cfg["x_aligned"] else 2,
            ),
            mod.make_ptr(
                bias_cute,
                16,
                cute.AddressSpace.gmem,
                assumed_align=16 if cfg["bias_aligned"] else 2,
            ),
            mod.make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            mod.make_ptr(
                Uint8,
                16,
                cute.AddressSpace.gmem,
                assumed_align=8 if cfg["packed_aligned"] else 1,
            ),
            mod.make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=1),
            Int32(1),
            Int32(128 if cfg["scale_layout"] == "swizzled" else 1),
            Int32(1),
            cuda.CUstream(0),
            options=f"--gpu-arch=sm_120a --keep-ptx --dump-dir {dump_dir}",
            no_jit_engine=True,
        )
        assert compiled is not None
        ptx_files = sorted(dump_dir.glob("*.ptx"))
        assert ptx_files
        ptx_text = "\n".join(p.read_text(encoding="utf-8") for p in ptx_files)
        assert ".target sm_120a" in ptx_text
        assert "griddepcontrol.wait" in ptx_text
        assert "griddepcontrol.launch_dependents" in ptx_text
        assert "ld.global.nc" not in ptx_text


@pytest.mark.parametrize("scale_layout", ["linear", "swizzled"])
def test_gpu_unaligned_bias_free_regression(scale_layout: str) -> None:
    """B1 SM120 regression: unaligned x with bias=None succeeds for linear and swizzled layouts."""
    device = _require_sm12x()
    m, n = 17, 80
    x = torch.randn((m * n + 1,), dtype=torch.bfloat16, device=device)[1:].view(m, n)
    assert x.is_contiguous() and x.data_ptr() % 16 != 0
    gs = torch.tensor([1.25], dtype=torch.float32, device=device)
    packed, scale = fused_gelu_tanh_quant_nvfp4(
        x, gs, bias=None, scale_layout=scale_layout, use_pdl=True
    )
    expected = _reference(x, gs, bias=None, scale_layout=scale_layout)
    torch.cuda.synchronize(device)
    torch.testing.assert_close(packed, expected[0], rtol=0, atol=0)
    torch.testing.assert_close(scale, expected[1], rtol=0, atol=0)


def test_gpu_pdl_early_release_unaligned_producer_chain() -> None:
    """SF1/Nit #4 SM120 regression: unaligned x + use_pdl=True waits for delayed early-release producer."""
    device = _require_sm12x()
    m, n = 2, 48
    backing = torch.randn((m * n + 1,), dtype=torch.bfloat16, device=device)
    x = backing[1:].view(m, n)
    assert x.is_contiguous() and x.data_ptr() % 16 != 0
    gs = torch.tensor([1.0], dtype=torch.float32, device=device)
    packed = torch.empty((m, n // 2), dtype=torch.uint8, device=device)
    scale = torch.empty(
        nvfp4_scale_shape(m, n, "swizzled"), dtype=torch.uint8, device=device
    )
    compiled = compile_fused_gelu_tanh_quant_nvfp4(
        n=n,
        scale_layout="swizzled",
        use_pdl=True,
        x_aligned=False,
        bias_aligned=True,
        packed_aligned=True,
        device=device,
    )
    producer = cute.compile(
        _EarlyReleaseProducer(),
        _ptr(Uint32, 4),
        Uint32(0),
        mod.current_cuda_stream(),
    )
    value = Uint32(0x40003F80)

    def run_chain() -> None:
        # Write x[0, 1..2] via 4-byte-aligned address inside unaligned x slice.
        aligned_addr = x.data_ptr() + 2
        assert aligned_addr % 4 == 0
        producer(
            mod.make_ptr(Uint32, aligned_addr, cute.AddressSpace.gmem, assumed_align=4),
            value,
            mod.current_cuda_stream(),
        )
        fused_gelu_tanh_quant_nvfp4(
            x,
            gs,
            packed_out=packed,
            scale_out=scale,
            scale_layout="swizzled",
            use_pdl=True,
            compiled=compiled,
        )

    x[0, 1] = -3.0
    x[0, 2] = -4.0
    run_chain()
    _assert_gpu_outputs(device, x, gs, packed, scale)
