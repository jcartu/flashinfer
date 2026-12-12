"""Wan RMS norm CPU contracts, offline compilation, and SM120 numerics."""

import math
from contextlib import nullcontext

import pytest
import torch
import torch.nn.functional as F

from b12x.norm import _fused_wan_rms_norm_silu as mod
from benchmarks.experimental.b12x.bench_fused_wan_rms_norm_silu import _unfused


def _reference(x, gamma, *, apply_silu=True, output_dtype=torch.float32):
    value = F.normalize(x.float(), p=2.0, dim=1, eps=1.0e-12)
    value = value * math.sqrt(x.shape[1]) * gamma.float().view(1, -1, 1, 1)
    if apply_silu:
        value = F.silu(value)
    return value.to(output_dtype)


@pytest.mark.parametrize("channels", mod.SUPPORTED_CHANNELS)
@pytest.mark.parametrize("channels_last", [False, True])
def test_cpu_reference_and_benchmark_baseline(channels, channels_last):
    generator = torch.Generator().manual_seed(5100 + channels)
    x = torch.randn((1, channels, 64, 64), generator=generator, dtype=torch.float32)
    gamma = torch.randn((channels,), generator=generator, dtype=torch.float32)
    if channels_last:
        x = x.to(memory_format=torch.channels_last)
    for apply_silu in (False, True):
        expected = _reference(x, gamma, apply_silu=apply_silu)
        actual = _unfused(x, gamma, apply_silu=apply_silu)
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
        assert actual.shape == x.shape
        assert actual.dtype == torch.float32
        assert float(actual.abs().sum()) > 0


def test_reference_uses_l2_epsilon_clamp_not_rms_epsilon():
    channels = 144
    x = torch.full((1, channels, 1, 2), 1.0e-14)
    gamma = torch.ones(channels)
    actual = _reference(x, gamma, apply_silu=False)
    expected_value = 1.0e-14 / 1.0e-12 * math.sqrt(channels)
    torch.testing.assert_close(
        actual, torch.full_like(actual, expected_value), atol=1.0e-6, rtol=1.0e-6
    )
    wrong = x * torch.rsqrt(x.square().mean(dim=1, keepdim=True) + 1.0e-12)
    wrong = wrong * math.sqrt(channels)
    assert not torch.allclose(actual, wrong)


def test_reference_zero_and_output_dtypes():
    x = torch.zeros((2, 288, 2, 3))
    gamma = torch.arange(288, dtype=torch.float32) / 288 + 0.5
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        actual = _reference(x, gamma, output_dtype=dtype)
        assert actual.dtype == dtype
        assert torch.count_nonzero(actual) == 0


@pytest.mark.parametrize("channels", [True, 0, 145, 144.0])
def test_constructor_rejects_invalid_channels(channels):
    with pytest.raises(ValueError, match="channels"):
        mod.FusedWanRmsNormSiluKernel(channels)


@pytest.mark.parametrize(
    "flag", ["channels_last", "apply_silu", "use_pdl", "fast_math"]
)
def test_constructor_rejects_non_bool_flags(flag):
    with pytest.raises(TypeError, match=flag):
        mod.FusedWanRmsNormSiluKernel(144, **{flag: 1})


def test_compiler_validates_static_arguments_before_device(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    with pytest.raises(ValueError, match="channels"):
        mod.compile_fused_wan_rms_norm_silu(True)
    with pytest.raises(TypeError, match="apply_silu"):
        mod.compile_fused_wan_rms_norm_silu(144, apply_silu=1)


def test_launcher_rejects_cpu_input():
    x = torch.zeros((1, 144, 2, 2))
    gamma = torch.ones(144)
    with pytest.raises(TypeError, match="CUDA"):
        mod.fused_wan_rms_norm_silu(x, gamma)


def test_is_supported_cpu_is_deterministic(monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, "is_available", lambda: False)
        patch.setattr(torch.cuda, "device_count", lambda: 0)
        patch.setattr(mod, "default_is_supported", lambda device: False)
        for device in (None, 0, "cuda", "cuda:0"):
            assert mod.is_supported(device) is False
        for device in (True, False, -1, 10**9, "cuda:nope", "cuda:999999", "cpu"):
            assert mod.is_supported(device) is False


def test_is_supported_delegates_and_contains_gate_errors(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        mod, "default_is_supported", lambda device: calls.append(device) or True
    )
    for device in (None, 0, "cuda", "cuda:0"):
        assert mod.is_supported(device) is True
    for bad in ("cuda:256", "cuda:01", "cuda:" + "9" * 5000, 2**100):
        assert not mod.is_supported(bad)
    assert calls == [None, 0, "cuda", "cuda:0"]

    def fail(_device):
        raise torch.AcceleratorError("invalid device")

    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, "is_available", lambda: False)
        patch.setattr(torch.cuda, "device_count", lambda: 0)
        patch.setattr(mod, "default_is_supported", fail)
        assert mod.is_supported(None) is False


def test_registered_program_cache_eviction():
    from b12x._lib.compile_plan import ProgramKey, attach_programs
    from b12x._lib.program_cache import evict_unretained, program_cache_snapshot

    program_key = ProgramKey("cute", "wan-cache-eviction-test", "test")
    program = type("Program", (), {"__b12x_programs__": (program_key,)})()
    launch = attach_programs(lambda: None, program)
    key = ("test", id(launch))
    with mod._PROGRAM_CACHE_LOCK:
        mod._PROGRAM_CACHE[key] = launch
    snapshot = program_cache_snapshot()
    assert id(mod._PROGRAM_CACHE) in snapshot
    assert key in snapshot[id(mod._PROGRAM_CACHE)][1]
    assert evict_unretained(()) >= 1
    assert key not in mod._PROGRAM_CACHE


def test_dynamic_launch_scalars_share_one_cached_program(monkeypatch):
    from b12x._lib.compile_plan import ProgramKey
    from cutlass import Int32

    program_key = ProgramKey("cute", "wan-dynamic-launch-test", "test")
    carrier = type("Program", (), {"__b12x_programs__": (program_key,)})()
    calls = []
    monkeypatch.setattr(mod, "_compile_device", lambda device: torch.device("cuda", 0))
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(mod, "compile_cute", lambda *args, **kwargs: carrier)
    monkeypatch.setattr(mod, "load_programs", lambda program: None)
    monkeypatch.setattr(mod, "current_cuda_stream", lambda: object())
    monkeypatch.setattr(
        mod, "run_compiled", lambda program, args: calls.append((program, args))
    )
    mod.clear_caches()
    try:
        launch = mod.compile_fused_wan_rms_norm_silu(144)
        for batch, height, width in ((1, 64, 64), (2, 65, 33), (1, 128, 128)):
            launch(None, None, None, Int32(batch), Int32(height), Int32(width), None)
        again = mod.compile_fused_wan_rms_norm_silu(144)
        assert again is launch
        assert len(mod._PROGRAM_CACHE) == 1
        assert launch.__b12x_dependencies__ == (carrier,)
        assert [tuple(map(int, call[1][3:6])) for call in calls] == [
            (1, 64, 64),
            (2, 65, 33),
            (1, 128, 128),
        ]
        assert all(call[0] is carrier for call in calls)
    finally:
        mod.clear_caches()


def _make_early_release_wan_producer(n_words: int):
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32, Int64
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import dsl_user_op

    from b12x._lib.intrinsics.memory import ld_global_u32, st_global_u32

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

    class _EarlyReleaseWanProducer:
        def __init__(self, words: int):
            self.n_words = int(words)

        @cute.jit
        def __call__(self, src_ptr, dst_ptr, stream):
            grid = (self.n_words + 255) // 256
            self.kernel(src_ptr, dst_ptr).launch(
                grid=(grid, 1, 1), block=(256, 1, 1), stream=stream
            )

        @cute.kernel
        def kernel(self, src_ptr, dst_ptr):
            tid, _, _ = cute.arch.thread_idx()
            bid, _, _ = cute.arch.block_idx()
            idx = Int32(bid) * Int32(256) + Int32(tid)
            # Release dependents BEFORE delaying and writing dst_ptr so a consumer
            # missing griddepcontrol_wait() would observe stale dst_ptr zeros.
            cute.arch.griddepcontrol_launch_dependents()
            for _ in cutlass.range_constexpr(8):
                _nanosleep_u32(Int32(1_000_000))
            if idx < Int32(self.n_words):
                off = Int64(idx) * Int64(4)
                st_global_u32(
                    dst_ptr.toint() + off, ld_global_u32(src_ptr.toint() + off)
                )

    return _EarlyReleaseWanProducer(n_words)


def test_compile_spec_uses_pod_facts_and_warm_hit_skips_kernel_init_cpu(monkeypatch):
    from b12x._lib.compile_plan import ProgramKey

    program_key = ProgramKey("cute", "wan-pod-spec-test", "test")
    carrier = type("Program", (), {"__b12x_programs__": (program_key,)})()
    captured_specs = []
    init_calls = 0
    orig_init = mod.FusedWanRmsNormSiluKernel.__init__

    def _counting_init(self, *args, **kwargs):
        nonlocal init_calls
        init_calls += 1
        return orig_init(self, *args, **kwargs)

    def _fake_compile(*args, **kwargs):
        captured_specs.append(kwargs["compile_spec"])
        return carrier

    monkeypatch.setattr(mod.FusedWanRmsNormSiluKernel, "__init__", _counting_init)
    monkeypatch.setattr(mod, "_compile_device", lambda device: torch.device("cuda", 0))
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(mod, "compile_cute", _fake_compile)
    monkeypatch.setattr(mod, "load_programs", lambda program: None)
    monkeypatch.setattr(mod, "current_cuda_stream", lambda: object())
    mod.clear_caches()
    try:
        l0 = mod.compile_fused_wan_rms_norm_silu(144)
        l1 = mod.compile_fused_wan_rms_norm_silu(144)
        assert l0 is l1
        assert init_calls == 1
        assert len(captured_specs) == 1
        assert captured_specs[0].legacy is False
        assert "bfloat16" in repr(captured_specs[0])
    finally:
        mod.clear_caches()


def test_early_release_wan_producer_ordering_and_compile_sm120_cpu():
    import inspect
    import cuda.bindings.driver as cuda_drv
    import cutlass.cute as cute
    from cutlass import Uint32
    from cutlass.cute.runtime import make_ptr

    prod = _make_early_release_wan_producer(1024)
    ksrc = inspect.getsource(type(prod).kernel)
    assert (
        ksrc.index("griddepcontrol_launch_dependents")
        < ksrc.index("_nanosleep_u32")
        < ksrc.index("st_global_u32")
    )
    gmem = cute.AddressSpace.gmem
    compiled = cute.compile(
        prod,
        make_ptr(Uint32, 16, gmem, assumed_align=4),
        make_ptr(Uint32, 16, gmem, assumed_align=4),
        cuda_drv.CUstream(0),
        options="--gpu-arch=sm_120a",
        no_jit_engine=True,
    )
    assert compiled is not None


@pytest.mark.parametrize(
    "channels,channels_last,apply_silu,use_pdl,fast_math,input_dtype,output_dtype",
    [
        (144, False, True, True, False, torch.bfloat16, torch.bfloat16),
        (288, False, True, False, True, torch.float32, torch.float16),
        (576, True, True, True, True, torch.bfloat16, torch.bfloat16),
        (1152, True, False, False, False, torch.float16, torch.float32),
    ],
)
def test_offline_sm120_compile(
    monkeypatch,
    channels,
    channels_last,
    apply_silu,
    use_pdl,
    fast_math,
    input_dtype,
    output_dtype,
):
    import cutlass.cute as cute
    from cutlass import Float32, Int32

    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_120a")
    entry = mod.FusedWanRmsNormSiluKernel(
        channels,
        input_dtype=mod._DTYPE_TO_CUTE[input_dtype],
        output_dtype=mod._DTYPE_TO_CUTE[output_dtype],
        channels_last=channels_last,
        apply_silu=apply_silu,
        use_pdl=use_pdl,
        fast_math=fast_math,
    )
    pointers = tuple(
        cute.runtime.make_ptr(
            dtype, 16, cute.AddressSpace.gmem, assumed_align=dtype.width // 8
        )
        for dtype in (
            mod._DTYPE_TO_CUTE[input_dtype],
            Float32,
            mod._DTYPE_TO_CUTE[output_dtype],
        )
    )
    cute.compile(
        entry,
        *pointers,
        Int32(2),
        Int32(3),
        Int32(5),
        cute.runtime.make_fake_stream(),
        options="--gpu-arch=sm_120a",
        no_jit_engine=True,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("channels", mod.SUPPORTED_CHANNELS)
@pytest.mark.parametrize("channels_last", [False, True])
def test_gpu_numerics(channels, channels_last):
    from ..conftest import require_b12x

    device = require_b12x()
    generator = torch.Generator(device=device).manual_seed(9200 + channels)
    x = torch.randn(
        (2, channels, 3, 5), device=device, dtype=torch.bfloat16, generator=generator
    )
    gamma = torch.randn((channels,), device=device, generator=generator)
    if channels_last:
        x = x.to(memory_format=torch.channels_last)
    for input_dtype, output_dtype in (
        (torch.bfloat16, torch.bfloat16),
        (torch.float16, torch.float32),
        (torch.float32, torch.float16),
    ):
        source = x.to(input_dtype)
        out = torch.empty_like(source, dtype=output_dtype)
        mod.fused_wan_rms_norm_silu(source, gamma, out=out)
        expected = _reference(source, gamma, output_dtype=output_dtype)
        tolerance = 2.0e-5 if output_dtype == torch.float32 else 2.0e-2
        torch.testing.assert_close(out, expected, atol=tolerance, rtol=tolerance)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gpu_dynamic_shapes_share_one_program():
    from ..conftest import require_b12x

    device = require_b12x()
    mod.clear_caches()
    gamma = torch.ones(144, device=device)
    for batch, height, width in ((1, 64, 64), (2, 65, 33), (1, 128, 128)):
        x = torch.randn((batch, 144, height, width), device=device)
        out = mod.fused_wan_rms_norm_silu(x, gamma, apply_silu=False)
        expected = _reference(x, gamma, apply_silu=False, output_dtype=out.dtype)
        torch.testing.assert_close(out, expected, atol=2.0e-5, rtol=2.0e-5)
        assert len(mod._PROGRAM_CACHE) == 1
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            mod.fused_wan_rms_norm_silu(x, gamma, out=out, apply_silu=False)
        x.fill_(1e-15)
        gamma.copy_(torch.linspace(-1, 1, 144, device=device))
        graph.replay()
        torch.testing.assert_close(
            out, _reference(x, gamma, apply_silu=False), atol=2e-6, rtol=1e-5
        )
    finally:
        graph.reset()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("channels_last", [False, True])
def test_gpu_nan_propagation_and_inplace_and_flags(channels_last):
    from ..conftest import require_b12x

    device = require_b12x()
    torch.manual_seed(9301)
    x = torch.randn((2, 144, 4, 4), device=device, dtype=torch.bfloat16)
    gamma = torch.randn((144,), device=device, dtype=torch.float32)
    if channels_last:
        x = x.to(memory_format=torch.channels_last)

    # 1. SF1: NaN in one channel at one spatial pixel propagates NaN across all
    #    channels at that pixel while leaving other pixels finite and matching ref.
    x_nan = x.clone()
    x_nan[0, 17, 1, 2] = float("nan")
    out_nan = mod.fused_wan_rms_norm_silu(x_nan, gamma, apply_silu=True)
    ref_nan = _reference(x_nan, gamma, apply_silu=True, output_dtype=x_nan.dtype)
    assert torch.isnan(out_nan[0, :, 1, 2]).all()
    assert torch.isnan(ref_nan[0, :, 1, 2]).all()
    # Clean pixel matches finite reference
    torch.testing.assert_close(out_nan[1], ref_nan[1], atol=2.0e-2, rtol=2.0e-2)

    # 2. SF3: use_pdl=False and fast_math=True GPU parity
    for use_pdl, fast_math in ((False, False), (True, True), (False, True)):
        out_cfg = mod.fused_wan_rms_norm_silu(
            x, gamma, apply_silu=True, use_pdl=use_pdl, fast_math=fast_math
        )
        ref_cfg = _reference(x, gamma, apply_silu=True, output_dtype=x.dtype)
        torch.testing.assert_close(out_cfg, ref_cfg, atol=2.0e-2, rtol=2.0e-2)

    # 3. Nit #3: Exact same-dtype/same-layout in-place out is x works race-free,
    #    while mixed-dtype aliasing or gamma overlap is rejected.
    x_inplace = x.clone()
    ref_inplace = _reference(x_inplace, gamma, apply_silu=True, output_dtype=x.dtype)
    ret = mod.fused_wan_rms_norm_silu(x_inplace, gamma, out=x_inplace, apply_silu=True)
    assert ret is x_inplace
    torch.testing.assert_close(x_inplace, ref_inplace, atol=2.0e-2, rtol=2.0e-2)

    x_f32 = torch.randn((1, 144, 2, 2), device=device, dtype=torch.float32)
    mixed_alias = (
        x_f32.view(torch.bfloat16).reshape(-1)[: x_f32.numel()].view(x_f32.shape)
    )
    assert mixed_alias.is_contiguous() and mixed_alias.data_ptr() == x_f32.data_ptr()
    with pytest.raises(ValueError, match="alias"):
        mod.fused_wan_rms_norm_silu(x_f32, gamma, out=mixed_alias)

    # Reject gamma overlap even when out is x (exact_inplace)
    gamma_alias = x_f32.reshape(-1)[:144]
    with pytest.raises(ValueError, match="gamma"):
        mod.fused_wan_rms_norm_silu(x_f32, gamma_alias, out=x_f32)

    # Partial overlap with x via storage slice
    big = torch.randn((2, 144, 2, 2), device=device, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="alias"):
        mod.fused_wan_rms_norm_silu(
            big[:1], gamma, out=big.view(-1)[1 : 1 + big[:1].numel()].view(1, 144, 2, 2)
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gpu_pdl_early_release_producer_chain():
    import cuda.bindings.driver as cuda_drv
    import cutlass.cute as cute
    from cutlass import Uint32
    from cutlass.cute.runtime import make_ptr
    from ..conftest import require_b12x

    device = require_b12x()
    torch.manual_seed(9401)
    src_x = torch.randn((1, 144, 8, 8), device=device, dtype=torch.bfloat16).to(
        memory_format=torch.channels_last
    )
    dst_x = torch.zeros_like(src_x)
    gamma = torch.randn((144,), device=device, dtype=torch.float32)
    out = torch.empty_like(src_x)

    prod = _make_early_release_wan_producer(src_x.numel() // 2)
    gmem = cute.AddressSpace.gmem
    c_prod = cute.compile(
        prod,
        make_ptr(Uint32, 16, gmem, assumed_align=4),
        make_ptr(Uint32, 16, gmem, assumed_align=4),
        cuda_drv.CUstream(0),
    )
    mod.compile_fused_wan_rms_norm_silu(
        144,
        input_dtype=torch.bfloat16,
        output_dtype=torch.bfloat16,
        channels_last=True,
        apply_silu=True,
        use_pdl=True,
        fast_math=False,
        device=device,
    )

    def _run_chain():
        stream = cuda_drv.CUstream(torch.cuda.current_stream().cuda_stream)
        c_prod(
            make_ptr(Uint32, src_x.data_ptr(), gmem, assumed_align=4),
            make_ptr(Uint32, dst_x.data_ptr(), gmem, assumed_align=4),
            stream,
        )
        mod.fused_wan_rms_norm_silu(
            dst_x, gamma, out=out, apply_silu=True, use_pdl=True
        )

    _run_chain()
    torch.cuda.synchronize(device)
    torch.testing.assert_close(
        out,
        _reference(src_x, gamma, apply_silu=True, output_dtype=src_x.dtype),
        atol=2.0e-2,
        rtol=2.0e-2,
    )

    g_chain = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g_chain):
            _run_chain()
        for rep in range(3):
            src_x.normal_(0.0, 1.0 + 0.1 * rep)
            dst_x.zero_()
            out.fill_(float("nan"))
            g_chain.replay()
            torch.cuda.synchronize(device)
            torch.testing.assert_close(
                out,
                _reference(src_x, gamma, apply_silu=True, output_dtype=src_x.dtype),
                atol=2.0e-2,
                rtol=2.0e-2,
            )
    finally:
        g_chain.reset()


def test_compile_under_planning_and_compile_only_launches_cpu(monkeypatch):
    from b12x._lib.compile_plan import (
        ProgramKey,
        compile_only_launches,
        plan_compilations,
    )

    program_key = ProgramKey("cute", "wan-planning-test", "test")
    deferred = type("Deferred", (), {"__b12x_programs__": (program_key,)})()
    ready = type("Ready", (), {"__b12x_programs__": (program_key,)})()
    load_calls = []

    def _fake_compile(*args, **kwargs):
        return deferred if mod.planning() else ready

    monkeypatch.setattr(mod, "_compile_device", lambda device: torch.device("cuda", 0))
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(mod, "compile_cute", _fake_compile)
    monkeypatch.setattr(mod, "load_programs", lambda prog: load_calls.append(prog))
    monkeypatch.setattr(mod, "current_cuda_stream", lambda: object())
    mod.clear_caches()
    try:
        with plan_compilations() as planned:
            planned_launch = mod.compile_fused_wan_rms_norm_silu(144)
        assert program_key in planned
        assert planned_launch.__b12x_dependencies__ == (deferred,)
        assert len(mod._PROGRAM_CACHE) == 0
        assert load_calls == []

        with compile_only_launches():
            compile_only_launch = mod.compile_fused_wan_rms_norm_silu(144)
        assert compile_only_launch.__b12x_dependencies__ == (ready,)
        assert load_calls == []
        assert len(mod._PROGRAM_CACHE) == 1

        mod.clear_caches()
        eager_launch = mod.compile_fused_wan_rms_norm_silu(144)
        assert eager_launch.__b12x_dependencies__ == (ready,)
        assert load_calls == [ready]
    finally:
        mod.clear_caches()


def test_zero_batch_early_return_and_validation_cpu(monkeypatch):
    class _FakeZeroBatchCudaTensor:
        def __init__(self, shape, dtype=torch.bfloat16, channels_last=False):
            self.ndim = len(shape)
            self.shape = tuple(shape)
            self.dtype = dtype
            self.device = torch.device("cuda", 0)
            self.is_cuda = True
            self._channels_last = channels_last

        def numel(self):
            return 0

        def data_ptr(self):
            return 0x1000

        @property
        def nbytes(self):
            return 0

        def stride(self):
            return (1, 1, 1, 1)

        def is_contiguous(self, memory_format=torch.contiguous_format):
            if memory_format == torch.channels_last:
                return self._channels_last
            return not self._channels_last

    x_ok = _FakeZeroBatchCudaTensor((0, 144, 2, 2))
    out_ok = _FakeZeroBatchCudaTensor((0, 144, 2, 2))
    gamma_ok = _FakeZeroBatchCudaTensor((144,), dtype=torch.float32)

    monkeypatch.setattr(
        mod,
        "compile_fused_wan_rms_norm_silu",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("zero-batch input must return early without compiling")
        ),
    )
    res = mod.fused_wan_rms_norm_silu(x_ok, gamma_ok, out=out_ok)  # type: ignore[arg-type]
    assert res is out_ok

    x_bad_ch = _FakeZeroBatchCudaTensor((0, 145, 2, 2))
    out_bad_ch = _FakeZeroBatchCudaTensor((0, 145, 2, 2))
    gamma_bad_ch = _FakeZeroBatchCudaTensor((145,), dtype=torch.float32)
    with pytest.raises(ValueError, match="channels"):
        mod.fused_wan_rms_norm_silu(x_bad_ch, gamma_bad_ch, out=out_bad_ch)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="bool"):
        mod.fused_wan_rms_norm_silu(x_ok, gamma_ok, out=out_ok, use_pdl=1)  # type: ignore[arg-type]
