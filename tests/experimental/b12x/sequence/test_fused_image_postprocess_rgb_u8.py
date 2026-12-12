from __future__ import annotations

import json
import sys
from contextlib import nullcontext

import numpy as np
import pytest
import torch

from b12x._lib import program_cache
from b12x._lib.compile_plan import (
    CompiledCuTeProgram,
    ProgramKey,
    observe_programs,
)
from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.sequence import _fused_image_postprocess_rgb_u8 as mod
from benchmarks.experimental.b12x import bench_fused_image_postprocess_rgb_u8 as bench

from ..conftest import require_b12x as require_sm120


_reference = bench._unfused


def _numpy_reference(source: torch.Tensor) -> torch.Tensor:
    values = source.float().numpy()
    scaled = (np.clip(values, -1.0, 1.0) + np.float32(1.0)) * np.float32(127.5)
    packed = np.rint(scaled).astype(np.uint8).transpose(0, 2, 3, 1)
    return torch.from_numpy(np.ascontiguousarray(packed))


def _cpu_image(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    count = int(np.prod(shape))
    values = torch.linspace(-1.25, 1.25, count, dtype=torch.float32)
    return values.reshape(shape).to(dtype)


def _half_tie_cases() -> tuple[torch.Tensor, list[int]]:
    values = []
    codes = []
    for code in range(255):
        value = torch.tensor((code + 0.5) / 127.5 - 1.0, dtype=torch.float32)
        scaled = (value + 1.0) * 127.5
        if scaled.item() == code + 0.5:
            values.append(value)
            codes.append(code)
    assert len(codes) > 100
    return torch.stack(values), codes


def test_reference_cpu_matches_numpy_on_target_rgb_shape() -> None:
    source = _cpu_image((2, 3, 1024, 1024), torch.float32)
    actual = _reference(source)
    expected = _numpy_reference(source)
    assert actual.shape == (2, 1024, 1024, 3)
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_benchmark_unfused_cpu_matches_numpy_on_target_rgba_shape() -> None:
    source = _cpu_image((1, 4, 1024, 1536), torch.bfloat16)
    actual = bench._unfused(source)
    expected = _numpy_reference(source)
    assert actual.shape == (1, 1024, 1536, 4)
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_reference_and_benchmark_handle_nan_inf_and_round_ties() -> None:
    ties, codes = _half_tie_cases()
    extras = torch.tensor([float("nan"), -float("inf"), float("inf"), -2.0, 2.0])
    source = torch.cat((ties, extras)).reshape(1, 1, 1, -1).expand(1, 3, 1, -1)
    expected_codes = [code if code % 2 == 0 else code + 1 for code in codes]
    expected = torch.tensor([*expected_codes, 0, 0, 255, 0, 255], dtype=torch.uint8)
    for helper in (_reference, bench._unfused):
        actual = helper(source)
        torch.testing.assert_close(actual[0, 0, :, 0], expected, rtol=0, atol=0)
        torch.testing.assert_close(actual, helper(source), rtol=0, atol=0)


def test_launch_grid_is_dynamic_and_strictly_validates_ints() -> None:
    assert mod.launch_grid(1, 1024, 1024) == (256, 1, 1)
    assert mod.launch_grid(4, 2048, 2048) == (1024, 4, 1)
    assert mod.launch_grid(2, 7, 13) == (1, 2, 1)
    for values in ((True, 8, 8), (1, False, 8), (1, 8, True)):
        with pytest.raises(TypeError, match="int, not bool"):
            mod.launch_grid(*values)
    for values in ((0, 8, 8), (1, -1, 8), (1, 8, 0)):
        with pytest.raises(ValueError, match="positive"):
            mod.launch_grid(*values)


def test_constructor_and_compiler_reject_bool_and_bad_dtypes() -> None:
    with pytest.raises(TypeError, match="channels.*int, not bool"):
        mod.FusedImagePostprocessRgbU8Kernel(True, torch.float32)
    with pytest.raises(ValueError, match="3 for RGB or 4 for RGBA"):
        mod.FusedImagePostprocessRgbU8Kernel(2, torch.float32)
    with pytest.raises(TypeError, match="input dtype"):
        mod.FusedImagePostprocessRgbU8Kernel(3, torch.int8)
    with pytest.raises(TypeError, match="use_pdl"):
        mod.FusedImagePostprocessRgbU8Kernel(3, torch.float32, use_pdl=1)
    with pytest.raises(TypeError, match="device.*non-bool int"):
        mod._compile_device(True)
    with pytest.raises(TypeError, match="ordinal.*int, not bool"):
        mod._get_program(3, torch.float32, True, True)


def test_support_rejects_malformed_devices_without_raising(monkeypatch) -> None:
    malformed = (
        True,
        False,
        -1,
        64,
        256,
        "cpu",
        "cuda:-1",
        "cuda:00",
        "cuda:01",
        "cuda:1\n",
        "cuda:256",
        "cuda:999999999999999999999",
        torch.device("cpu"),
        torch.device("cuda", 64),
        object(),
    )

    def forbidden(device):
        raise AssertionError(f"malformed device reached delegation: {device!r}")

    with monkeypatch.context() as isolated:
        isolated.setattr(mod, "default_is_supported", forbidden)
        for device in malformed:
            assert mod.is_supported(device) is False


def test_support_valid_devices_are_cpu_hermetic(monkeypatch) -> None:
    with monkeypatch.context() as isolated:
        isolated.setattr(torch.cuda, "is_available", lambda: False)
        isolated.setattr(torch.cuda, "device_count", lambda: 0)
        isolated.setattr(mod, "default_is_supported", lambda device: False)
        for device in (None, 0, "cuda", "cuda:0", torch.device("cuda")):
            assert mod.is_supported(device) is False


def test_support_delegates_valid_ordinal(monkeypatch) -> None:
    seen = []

    def supported(device) -> bool:
        seen.append(device)
        return True

    with monkeypatch.context() as isolated:
        isolated.setattr(mod, "default_is_supported", supported)
        isolated.setattr(torch.cuda, "device_count", lambda: 1)
        assert mod.is_supported(0) is True
        assert not mod.is_supported("cuda:1")
    assert seen == [0]


def test_cache_hit_records_program_and_eviction_releases_it(monkeypatch) -> None:
    key = ProgramKey("cute", "a" * 64, "image-test")
    compiled = CompiledCuTeProgram(lambda: None, key)
    calls = []

    def fake_compile(entry, *args, **kwargs):
        calls.append((entry, args, kwargs))
        return compiled

    with monkeypatch.context() as isolated:
        isolated.setattr(mod, "compile_cute", fake_compile)
        isolated.setattr(mod, "_fake_args", lambda dtype: ())
        isolated.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        isolated.setattr(torch.cuda, "device", lambda ordinal: nullcontext())
        isolated.setattr(
            program_cache,
            "_MAPPING_CACHES",
            [(mod._PROGRAM_CACHE, (), mod._PROGRAM_CACHE_LOCK)],
        )
        isolated.setattr(program_cache, "_CACHES", set())
        isolated.setattr(program_cache, "evict_unretained_triton", lambda keep: 0)
        mod.clear_caches()
        first = mod._get_program(3, torch.float32, True, 0)
        with observe_programs() as observed:
            second = mod._get_program(3, torch.float32, True, 0)
        assert first is second
        assert observed == {key}
        assert len(calls) == 1
        spec0 = calls[0][2]["compile_spec"]
        assert spec0.kernel_id == "sequence.fused_image_postprocess_rgb_u8"
        assert spec0.version == 1
        assert spec0.legacy is False
        assert len(mod._PROGRAM_CACHE) == 1
        assert program_cache.evict_unretained((key,)) == 0
        assert mod._get_program(3, torch.float32, True, 0) is first
        assert program_cache.evict_unretained(()) == 1
        assert not mod._PROGRAM_CACHE
        assert len(calls) == 1
        # Verify distinct compile_spec across (dtype, channels, use_pdl).
        mod._get_program(4, torch.float32, True, 0)
        mod._get_program(3, torch.bfloat16, True, 0)
        mod._get_program(3, torch.float32, False, 0)
        specs = [c[2]["compile_spec"] for c in calls]
        assert len({repr(s) for s in specs}) == 4
        mod.clear_caches()


def test_benchmark_dry_run_json_makes_parents_without_cuda_queries(
    monkeypatch, tmp_path
) -> None:
    destination = tmp_path / "absent" / "nested" / "result.json"

    def forbidden(*args, **kwargs):
        raise AssertionError("dry-run queried CUDA")

    with monkeypatch.context() as isolated:
        for name in ("is_available", "device_count", "current_device"):
            isolated.setattr(torch.cuda, name, forbidden)
        isolated.setattr(
            sys,
            "argv",
            [
                "bench",
                "--dry-run",
                "--filter",
                "b1_768x1280_rgb",
                "--json-out",
                str(destination),
            ],
        )
        bench.main()
    result = json.loads(destination.read_text(encoding="utf-8"))
    assert len(result) == 1
    assert result[0]["grid"] == [240, 1, 1]
    assert result[0]["use_pdl"] is True


def _run_case(
    source: torch.Tensor, *, use_pdl: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    output = torch.full(
        (source.shape[0], source.shape[2], source.shape[3], source.shape[1]),
        199,
        dtype=torch.uint8,
        device=source.device,
    )
    expected = _reference(source)
    actual = mod.fused_image_postprocess_rgb_u8(source, output=output, use_pdl=use_pdl)
    torch.cuda.synchronize(source.device)
    assert actual.data_ptr() == output.data_ptr()
    return actual, expected


def _packing_fixture(channels):
    ties, _ = _half_tie_cases()
    source = torch.linspace(-1.5, 1.5, 2 * channels * 17 * 20).reshape(
        2, channels, 17, 20
    )
    # Full half-tie sweep in batch 0 (aligned vector path).
    source[0, 0].reshape(-1)[: len(ties)] = ties
    # Crafted FP32 rounding-sensitivity values in BOTH batch 0 (vector) and batch 1 (scalar for RGB):
    # -0.9882352948188782 distinguishes two-step (x + 1.0) * 127.5 -> 1 from fl(x * 127.5) + 127.5 -> 2.
    # 394759 / 2**24 distinguishes two-step (x + 1.0) * 127.5 -> 131 from fma(x, 127.5, 127.5) -> 130.
    for batch_idx in (0, 1):
        source[batch_idx, 1, 0, 1] = -0.9882352948188782
        source[batch_idx, 1, 0, 2] = 394759.0 / float(1 << 24)
        source[batch_idx, -1, 0, :3] = torch.tensor(
            [float("nan"), -torch.inf, torch.inf]
        )
    return source


@pytest.mark.parametrize("channels", [3, 4])
def test_batch_channel_order_and_fp32_rounding_cpu(channels):
    source = _packing_fixture(channels)
    expected = _numpy_reference(source)
    assert expected[0, 0, 1, 1] == 1
    assert expected[1, 0, 1, 1] == 1
    assert expected[0, 0, 2, 1] == 131
    assert expected[1, 0, 2, 1] == 131
    torch.testing.assert_close(bench._unfused(source), expected, rtol=0, atol=0)
    with pytest.raises(ValueError, match="batch"):
        mod.launch_grid(65536, 1, 1)


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16, torch.float16))
@pytest.mark.parametrize("channels", (3, 4))
@pytest.mark.parametrize("use_pdl", (False, True))
def test_vector_tails_unaligned_planes_nan_and_ties_match_reference(
    dtype: torch.dtype, channels: int, use_pdl: bool
) -> None:
    device = require_sm120()
    source = _packing_fixture(channels).to(device=device, dtype=dtype)
    actual, expected = _run_case(source, use_pdl=use_pdl)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    unaligned = torch.randn((1, channels, 7, 13), device=device, dtype=dtype)
    actual, expected = _run_case(unaligned, use_pdl=use_pdl)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    n = source.numel()
    shifted = torch.empty(n + 1, dtype=dtype, device=device)[1:].view_as(source)
    shifted.copy_(source)
    guarded = torch.full((n + 2,), 199, device=device, dtype=torch.uint8)
    packed = guarded[1:-1].view(2, 17, 20, channels)
    mod.fused_image_postprocess_rgb_u8(shifted, output=packed, use_pdl=use_pdl)
    torch.testing.assert_close(packed, _reference(source), rtol=0, atol=0)
    assert guarded[0].item() == guarded[-1].item() == 199


@pytest.mark.parametrize("channels", (3, 4))
def test_one_compile_is_reused_for_dynamic_shapes(channels: int) -> None:
    device = require_sm120()
    mod.clear_caches()
    try:
        for batch, height, width in ((1, 7, 13), (2, 17, 20), (4, 32, 48), (1, 64, 80)):
            source = torch.randn(
                (batch, channels, height, width), device=device, dtype=torch.bfloat16
            )
            actual, expected = _run_case(source)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            assert len(mod._PROGRAM_CACHE) == 1
        with kernel_resolution_guard("dynamic image geometry reuses one program"):
            source = torch.randn(
                (2, channels, 33, 65), device=device, dtype=torch.bfloat16
            )
            actual, expected = _run_case(source)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert len(mod._PROGRAM_CACHE) == 1
    finally:
        mod.clear_caches()


def test_launch_rejects_partial_output_alias_and_bad_output() -> None:
    device = require_sm120()
    source = torch.randn((1, 3, 9, 19), device=device, dtype=torch.float32)
    output = torch.empty((1, 9, 19, 3), dtype=torch.uint8, device=device)
    alias = source.view(torch.uint8).flatten()[: output.numel()].view(output.shape)
    with pytest.raises(ValueError, match="must not alias"):
        mod.fused_image_postprocess_rgb_u8(source, output=alias)
    with pytest.raises(ValueError, match="output must be uint8"):
        mod.fused_image_postprocess_rgb_u8(source, output=torch.empty_like(source))


@pytest.mark.filterwarnings("ignore:The CUDA Graph is empty.*:UserWarning")
def test_cold_graph_capture_fails_closed() -> None:
    device = require_sm120()
    mod.clear_caches()
    source = torch.randn((1, 3, 16, 16), device=device, dtype=torch.float32)
    output = torch.empty((1, 16, 16, 3), dtype=torch.uint8, device=device)
    graph = torch.cuda.CUDAGraph()
    with pytest.raises(RuntimeError, match="compiled and warm before capture"):
        with torch.cuda.graph(graph):
            mod.fused_image_postprocess_rgb_u8(source, output=output)


def test_side_stream_graph_replay_orders_input_writes() -> None:
    device = require_sm120()
    mod.clear_caches()
    source = torch.randn((2, 4, 33, 65), device=device, dtype=torch.float16)
    output = torch.empty((2, 33, 65, 4), dtype=torch.uint8, device=device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        mod.fused_image_postprocess_rgb_u8(source, output=output)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        mod.fused_image_postprocess_rgb_u8(source, output=output)

    for _ in range(3):
        source.copy_(torch.randn_like(source))
        output.fill_(173)
        expected = _reference(source)
        allocated = torch.cuda.memory_allocated(device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            graph.replay()
        stream.synchronize()
        assert torch.cuda.memory_allocated(device) == allocated
        torch.testing.assert_close(output, expected, rtol=0, atol=0)


def test_planning_does_not_poison_program_cache_cpu(monkeypatch) -> None:
    from contextlib import nullcontext
    from b12x._lib.compile_plan import plan_compilations

    mod.clear_caches()
    calls: list[bool] = []

    def _fake_compile(*args, **kwargs):
        is_plan = mod.planning()
        calls.append(is_plan)
        return ("deferred" if is_plan else "ready", len(calls))

    monkeypatch.setattr(mod.torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(mod.torch.cuda, "device", lambda ordinal: nullcontext())
    monkeypatch.setattr(mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(mod, "compile_cute", _fake_compile)
    try:
        with plan_compilations():
            planned = mod._get_program(3, torch.bfloat16, True, 0)
        assert planned.raw == ("deferred", 1)
        assert len(mod._PROGRAM_CACHE) == 0

        ready = mod._get_program(3, torch.bfloat16, True, 0)
        assert ready.raw == ("ready", 2)
        assert len(mod._PROGRAM_CACHE) == 1
        assert mod._get_program(3, torch.bfloat16, True, 0) is ready
        assert calls == [True, False]
    finally:
        mod.clear_caches()


@pytest.mark.parametrize(
    ("channels", "input_dtype", "use_pdl"),
    [
        (3, torch.float32, True),
        (3, torch.float32, False),
        (3, torch.bfloat16, True),
        (3, torch.bfloat16, False),
        (4, torch.float16, True),
        (4, torch.float16, False),
    ],
)
def test_offline_sm120_compile_and_pdl_ptx_coherency_cpu(
    tmp_path,
    channels: int,
    input_dtype: torch.dtype,
    use_pdl: bool,
) -> None:
    """Lower FusedImagePostprocessRgbU8Kernel offline for sm_120a and verify PDL load coherency in PTX."""
    import cuda.bindings.driver as cuda
    from cutlass import Int32, Uint8
    import cutlass.cute as cute
    from b12x._lib.utils.pointers import make_ptr

    entry = mod.FusedImagePostprocessRgbU8Kernel(channels, input_dtype, use_pdl=use_pdl)
    cute_dtype, dtype_tag, _ = mod._input_type(input_dtype)
    dump_dir = tmp_path / f"ptx_c{channels}_{dtype_tag}_pdl{int(use_pdl)}"
    dump_dir.mkdir(parents=True, exist_ok=True)
    compiled = cute.compile(
        entry,
        make_ptr(
            cute_dtype,
            16,
            cute.AddressSpace.gmem,
            assumed_align=cute_dtype.width // 8,
        ),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=1),
        Int32(1),
        Int32(16),
        Int32(16),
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
        assert "griddepcontrol.wait" not in ptx_text
        assert "ld.global.nc" in ptx_text


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
def test_gpu_pdl_early_release_producer_chain(dtype: torch.dtype) -> None:
    """Verify use_pdl=True waits for a delayed early-release producer writing source."""
    import cuda.bindings.driver as cuda
    import cutlass
    from cutlass import Int32
    import cutlass.cute as cute
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import dsl_user_op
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

    class _EarlyReleaseImageProducer:
        @cute.jit
        def __call__(self, src, dst, n_elems, stream):
            self.kernel(src, dst, n_elems).launch(
                grid=((n_elems + Int32(255)) // Int32(256), 1, 1),
                block=(256, 1, 1),
                stream=stream,
            )

        @cute.kernel
        def kernel(self, src, dst, n_elems):
            cute.arch.griddepcontrol_launch_dependents()
            for _ in cutlass.range_constexpr(8):
                _nanosleep_u32(Int32(1_000_000))
            idx = Int32(cute.arch.block_idx()[0]) * Int32(256) + Int32(
                cute.arch.thread_idx()[0]
            )
            if idx < n_elems:
                dst[idx] = src[idx]

    device = require_sm120()
    mod.clear_caches()
    shape = (1, 3, 64, 64)
    src = (
        torch.linspace(-1.25, 1.25, int(np.prod(shape)), dtype=torch.float32)
        .reshape(shape)
        .to(device=device, dtype=dtype)
    )
    dst = torch.full_like(src, -1.0)
    output = torch.empty((1, 64, 64, 3), dtype=torch.uint8, device=device)

    src_flat = src.view(-1)
    dst_flat = dst.view(-1)
    producer = cute.compile(
        _EarlyReleaseImageProducer(),
        cute.runtime.from_dlpack(src_flat, assumed_align=16),
        cute.runtime.from_dlpack(dst_flat, assumed_align=16),
        Int32(src_flat.numel()),
        current_cuda_stream(),
    )
    mod.compile_fused_image_postprocess_rgb_u8(3, dtype, device=device, use_pdl=True)

    def _run_chain(stream_cu: cuda.CUstream) -> None:
        producer(
            cute.runtime.from_dlpack(src_flat, assumed_align=16),
            cute.runtime.from_dlpack(dst_flat, assumed_align=16),
            Int32(src_flat.numel()),
            stream_cu,
        )
        mod.fused_image_postprocess_rgb_u8(dst, output=output, use_pdl=True)

    # Eager execution with overwritten destination buffer.
    dst.fill_(-1.0)
    output.fill_(199)
    _run_chain(current_cuda_stream())
    torch.cuda.synchronize(device)
    torch.testing.assert_close(output, _reference(src), rtol=0, atol=0)

    # CUDA Graph replay x3, mutating src and resetting dst before each replay.
    replay_stream = torch.cuda.Stream(device=device)
    replay_stream.wait_stream(torch.cuda.current_stream(device))
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph, stream=replay_stream):
            _run_chain(current_cuda_stream())
        replay_stream.synchronize()

        for step in range(3):
            gen = torch.Generator(device="cpu").manual_seed(1300 + step)
            fresh = torch.randn(shape, generator=gen, dtype=torch.float32).to(
                device=device, dtype=dtype
            )
            src.copy_(fresh)
            dst.fill_(-1.0)
            output.fill_(199)
            replay_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(replay_stream):
                graph.replay()
            replay_stream.synchronize()
            torch.testing.assert_close(output, _reference(fresh), rtol=0, atol=0)
    finally:
        graph.reset()
