# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contracts, offline SM120 PTX, and optional SM120 behavior tests."""

from __future__ import annotations

from contextlib import nullcontext
import gc
import json
from pathlib import Path
import sys
import weakref

import cuda.bindings.driver as cuda
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.cute.runtime import make_fake_stream, make_ptr as cute_make_ptr
import pytest
import torch

from b12x._lib import compile_plan, program_cache
from b12x._lib.compile_plan import (
    CompiledCuTeProgram,
    DeferredCuTeKernel,
    ProgramKey,
    compile_only_launches,
    observe_programs,
    plan_compilations,
    program_keys,
    retain_compiled_programs,
)
from b12x._lib.intrinsics.memory import st_global_u32
from b12x._lib.utils.device import current_cuda_stream
from b12x.quantization import _fused_adaln_gate_residual_quant_mxfp8 as mod
from b12x.quantization._fused_adaln_gate_residual_quant_mxfp8 import (
    FusedAdaLnGateResidualQuantMxfp8Kernel,
    _check_aliasing,
    _make_fake_compile_pointers,
    clear_caches,
    compile_fused_adaln_gate_residual_quant_mxfp8,
    fused_adaln_gate_residual_quant_mxfp8,
    is_supported,
    mxfp8_scale_shape,
)
from b12x.quantization._fused_adaln_gate_residual_quant_mxfp8_reference import (
    dequantize_mxfp8_reference,
    fused_adaln_gate_residual_quant_mxfp8_reference as reference,
)
from benchmarks.experimental.b12x import (
    bench_fused_adaln_gate_residual_quant_mxfp8 as bench,
)


def _inputs(rows=8, width=96, dtype=torch.bfloat16, batch=2, seed=1729):
    generator = torch.Generator(device="cpu").manual_seed(seed)

    def native(shape, scale=1.0):
        return (scale * torch.randn(shape, generator=generator)).to(dtype)

    return (
        native((rows, width)),
        native((rows, width)),
        native((batch, width), 0.5),
        native((width,), 0.1),
        1.0 + 0.1 * native((width,)),
        native((width,), 0.1),
        native((batch, width), 0.1),
        native((batch, width), 0.1),
    )


def _oracle(
    residual,
    sublayer,
    gate,
    bias_1d,
    norm_mode,
    weight,
    bias,
    next_scale,
    next_shift,
    eps=1.0e-6,
):
    rows = int(residual.shape[0])
    h = residual.double() + gate.double().repeat_interleave(
        rows // gate.shape[0], dim=0
    ) * (sublayer.double() + bias_1d.double())
    if norm_mode == "rms":
        y = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + eps)
    else:
        mean = h.mean(-1, keepdim=True)
        y = (h - mean) * torch.rsqrt((h - mean).square().mean(-1, keepdim=True) + eps)
    y = y * weight.double() + bias.double()
    y = y * (
        1.0 + next_scale.double().repeat_interleave(rows // next_scale.shape[0], 0)
    ) + next_shift.double().repeat_interleave(rows // next_shift.shape[0], 0)
    return h.to(residual.dtype), y.float()


def _assert_residual_within_1ulp(actual: torch.Tensor, expected: torch.Tensor) -> None:
    """Verify finite BF16/FP16 residual outputs match within <= 1 ULP (FMA tie)."""
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
    actual_bits = actual.view(torch.int16).to(torch.int32)
    expected_bits = expected.view(torch.int16).to(torch.int32)
    actual_ord = torch.where(actual_bits < 0, -(actual_bits & 0x7FFF), actual_bits)
    expected_ord = torch.where(
        expected_bits < 0, -(expected_bits & 0x7FFF), expected_bits
    )
    max_ulp = (
        int((actual_ord - expected_ord).abs().max().item()) if actual.numel() else 0
    )
    assert max_ulp <= 1, (
        f"residual_out exceeded 1 ULP: max_ulp={max_ulp}, "
        f"max_abs={(actual.float() - expected.float()).abs().max().item()}"
    )


def _require_sm12x():
    if not torch.cuda.is_available() or not is_supported():
        pytest.skip("SM120 or SM121 CUDA device required")
    return torch.device("cuda", torch.cuda.current_device())


@dsl_user_op
def _nanosleep_u32(ns: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Uint32(ns).ir_value(loc=loc, ip=ip)],
        "nanosleep.u32 $0;",
        "r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _early_release_word(dst_addr: Int64, index: Int32) -> None:
    cute.arch.griddepcontrol_launch_dependents()
    for _ in range(4):
        _nanosleep_u32(Uint32(1_000_000))
    # Use both halves of each word. Varying an unbounded BF16 exponent can produce NaNs.
    lo = Uint32(0x3F00) + (Uint32(index) & Uint32(127))
    hi = Uint32(0xBF00) + ((Uint32(index) >> Uint32(7)) & Uint32(255))
    value = lo | (hi << Uint32(16))
    st_global_u32(dst_addr, value)


class _EarlyReleasePdlProducerKernel:
    """Release first, then write distinct finite BF16 word pairs after 4 ms."""

    @cute.jit
    def __call__(
        self, dst: cute.Pointer, num_words: Int32, stream: cuda.CUstream
    ) -> None:
        grid = (num_words + Int32(255)) // Int32(256)
        self.kernel(dst, num_words).launch(
            grid=(grid, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=False
        )

    @cute.kernel
    def kernel(self, dst: cute.Pointer, num_words: Int32) -> None:
        index = Int32(cute.arch.block_idx()[0]) * Int32(256) + Int32(
            cute.arch.thread_idx()[0]
        )
        if index < num_words:
            address = Int64(dst.toint()) + Int64(index) * Int64(4)
            _early_release_word(address, index)


def _compile_offline(entry, pointers, scalars, dump: Path):
    dump.mkdir(parents=True, exist_ok=True)
    compiled = cute.compile(
        entry,
        *pointers,
        *scalars,
        make_fake_stream(),
        options=f"--gpu-arch=sm_120a --keep-ptx --dump-dir={dump}",
        no_jit_engine=True,
    )
    assert compiled is not None
    files = tuple(dump.glob("*.ptx"))
    assert files
    return "\n".join(path.read_text(encoding="utf-8") for path in files)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("norm_mode", ["rms", "layer"])
@pytest.mark.parametrize("scale_layout", ["linear", "swizzled"])
def test_reference_and_benchmark_helpers_match_fp64_cpu(dtype, norm_mode, scale_layout):
    values = _inputs(dtype=dtype)
    residual, sublayer, gate, bias_1d, weight, bias, next_scale, next_shift = values
    expected_residual, expected_y = _oracle(*values[:4], norm_mode, *values[4:])
    kwargs = dict(
        bias_1d=bias_1d,
        norm_mode=norm_mode,
        weight=weight,
        bias=bias,
        next_scale=next_scale,
        next_shift=next_shift,
        scale_layout=scale_layout,
    )
    ref = reference(residual, sublayer, gate, **kwargs)
    bench_ref = bench._reference(residual, sublayer, gate, **kwargs)
    eager = bench._unfused(residual, sublayer, gate, **kwargs)
    torch.testing.assert_close(ref[0], expected_residual, atol=0, rtol=0)
    torch.testing.assert_close(
        bench_ref[1].view(torch.uint8), ref[1].view(torch.uint8), atol=0, rtol=0
    )
    decoded = dequantize_mxfp8_reference(ref[1], ref[2], scale_layout=scale_layout)
    tolerance = 0.055 if dtype is torch.bfloat16 else 0.03
    assert float((decoded - expected_y).norm() / expected_y.norm()) < tolerance
    eager_decoded = dequantize_mxfp8_reference(
        eager[1], eager[2], scale_layout=scale_layout
    )
    assert float((eager_decoded - expected_y).norm() / expected_y.norm()) < 0.09


def test_shipping_benchmark_helper_reaches_quantizer_cpu():
    values = _inputs(width=96, batch=2)
    residual, sublayer, gate, bias_1d, weight, bias, next_scale, next_shift = values
    m, n = residual.shape
    q = torch.empty((m, n), dtype=torch.float8_e4m3fn)
    rows = torch.empty((1, m, n // 32), dtype=torch.uint8)
    mma_base = torch.empty((1, 1, 1, 32, 4, 4), dtype=torch.uint8)
    mma = mma_base.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0)
    calls = []

    def quantize(source, values_out, rows_out, mma_out):
        calls.append(source)
        values, linear = bench._quantize_eager(source, "linear")
        values_out.copy_(values)
        rows_out.copy_(linear)
        swizzled = bench._quantize_eager(source, "swizzled")[1]
        mma_out.view(torch.uint8).copy_(
            swizzled.reshape(1, 1, 1, 32, 4, 4).permute(3, 4, 1, 5, 2, 0)
        )

    residual_out = torch.empty_like(residual)
    result = bench._unfused_b12x(
        residual,
        sublayer,
        gate,
        values=q,
        scale_rows=rows,
        scale_mma=mma,
        quantize_fn=quantize,
        bias_1d=bias_1d,
        residual_out=residual_out,
        weight=weight,
        bias=bias,
        next_scale=next_scale,
        next_shift=next_shift,
    )
    assert len(calls) == 1 and calls[0].dtype is residual.dtype
    assert result[0] is residual_out and result[1] is q
    linear = dequantize_mxfp8_reference(q, rows[0])
    swizzled = dequantize_mxfp8_reference(q, mma, scale_layout="swizzled")
    torch.testing.assert_close(linear, swizzled, atol=0, rtol=0)


def test_layer_large_dc_constant_and_scale_padding_cpu():
    generator = torch.Generator(device="cpu").manual_seed(9)
    residual = torch.full((3, 160), 1000.0, dtype=torch.float16)
    sublayer = (0.01 * torch.randn(3, 160, generator=generator)).half()
    gate = torch.ones(1, 160, dtype=torch.float16)
    for layout in ("linear", "swizzled"):
        residual_out, q, scales = reference(
            residual,
            sublayer,
            gate,
            norm_mode="layer",
            scale_layout=layout,
        )
        decoded = dequantize_mxfp8_reference(q, scales, scale_layout=layout)
        assert torch.isfinite(decoded).all()
        assert float(decoded.std()) > 0.5
        torch.testing.assert_close(
            residual_out, (residual.float() + sublayer.float()).half(), atol=0, rtol=0
        )
        if layout == "swizzled":
            linear_scales = reference(
                residual, sublayer, gate, norm_mode="layer", scale_layout="linear"
            )[2]
            physical = scales.reshape(1, 2, 32, 4, 4)
            for row in range(3, 128):
                tile, within = divmod(row, 128)
                for group in range(5):
                    byte = physical[
                        tile,
                        group // 4,
                        row % 32,
                        (within % 128) // 32,
                        group % 4,
                    ]
                    assert byte == 0
            for group in range(5, 8):
                assert torch.all(physical[:, 1, :, :, group % 4] == 0)
            assert linear_scales.shape == (3, 5)

    constant = torch.full((2, 96), 7.5, dtype=torch.bfloat16)
    zeros = torch.zeros_like(constant)
    _, q, scales = reference(
        constant, zeros, torch.ones(1, 96, dtype=torch.bfloat16), norm_mode="layer"
    )
    assert q.view(torch.uint8).sum() == 0 and scales.sum() == 0


def test_empty_rows_and_e8m0_reference_cpu():
    residual = torch.empty(0, 96, dtype=torch.bfloat16)
    sublayer = torch.empty_like(residual)
    gate = torch.empty(0, 96, dtype=torch.bfloat16)
    for layout, shape in (("linear", (0, 3)), ("swizzled", (0, 4))):
        residual_out, q, scales = reference(
            residual,
            sublayer,
            gate,
            scale_layout=layout,
            scale_dtype=torch.float8_e8m0fnu,
        )
        assert residual_out.shape == q.shape == (0, 96)
        assert scales.shape == shape and scales.dtype is torch.float8_e8m0fnu
        decoded = dequantize_mxfp8_reference(q, scales, scale_layout=layout)
        assert decoded.shape == (0, 96) and decoded.dtype is torch.float32
    for empty_swizzled in (
        torch.empty(0, dtype=torch.uint8),
        torch.empty((0, 1, 32, 4, 4), dtype=torch.uint8),
        torch.empty((32, 4, 0, 4, 1, 1), dtype=torch.uint8),
    ):
        decoded = dequantize_mxfp8_reference(q, empty_swizzled, scale_layout="swizzled")
        assert decoded.shape == (0, 96) and decoded.dtype is torch.float32
    full_q = torch.empty((4, 96), dtype=torch.float8_e4m3fn)
    noncontig = torch.empty((128, 8), dtype=torch.uint8)[:, ::2]
    assert not noncontig.is_contiguous()
    with pytest.raises(ValueError, match="contiguous"):
        dequantize_mxfp8_reference(full_q, noncontig, scale_layout="swizzled")
    with pytest.raises(ValueError, match="scale_layout"):
        dequantize_mxfp8_reference(q, scales, scale_layout="bad")


def test_validation_geometry_and_strict_scalars_cpu():
    for width in (32, 96, 160, 1536, 2560, 3072, 3840, 4096, 5120):
        kernel = FusedAdaLnGateResidualQuantMxfp8Kernel(hidden_size=width)
        assert kernel.groups_k == width // 32 and kernel.single_pass
    for wide in (20480, 65536):
        kernel = FusedAdaLnGateResidualQuantMxfp8Kernel(hidden_size=wide)
        assert kernel.groups_k == wide // 32 and not kernel.single_pass
    assert mxfp8_scale_shape(0, 96) == (0, 3)
    assert mxfp8_scale_shape(0, 96, scale_layout="swizzled") == (0, 4)
    assert mxfp8_scale_shape(129, 96, scale_layout="swizzled") == (256, 4)
    for invalid in (True, 32.0, 0, 31, 33, -32, 65568, 2**31):
        with pytest.raises((TypeError, ValueError)):
            FusedAdaLnGateResidualQuantMxfp8Kernel(hidden_size=invalid)
    for flag in (
        "has_bias_1d",
        "has_weight",
        "has_bias",
        "modulate",
        "use_pdl",
        "fast_math",
    ):
        with pytest.raises(TypeError, match=flag):
            FusedAdaLnGateResidualQuantMxfp8Kernel(hidden_size=96, **{flag: 1})
    with pytest.raises(ValueError, match="norm_mode"):
        FusedAdaLnGateResidualQuantMxfp8Kernel(hidden_size=96, norm_mode="none")
    with pytest.raises(ValueError, match="scale_layout"):
        FusedAdaLnGateResidualQuantMxfp8Kernel(hidden_size=96, scale_layout="other")
    with pytest.raises(TypeError, match="dtype"):
        FusedAdaLnGateResidualQuantMxfp8Kernel(hidden_size=96, dtype=torch.float32)
    for eps in (True, 0, -1, float("nan"), float("inf"), 1e-50):
        with pytest.raises((TypeError, ValueError)):
            reference(*_inputs()[:3], eps=eps)


def test_support_gate_is_portable_and_never_raises_cpu(monkeypatch):
    invalid = (
        True,
        False,
        -1,
        128,
        256,
        1 << 64,
        "cpu",
        "cuda:",
        "cuda:-1",
        "cuda:01",
        "cuda:0\n",
        "cuda:128",
        "cuda:999999999999",
        " cuda:0",
        torch.device("cpu"),
        object(),
    )
    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, "is_available", lambda: False)
        patch.setattr(torch.cuda, "device_count", lambda: 0)
        patch.setattr(mod, "default_is_supported", lambda *_: False)
        for device in (None, 0, "cuda", "cuda:0", torch.device("cuda", 0), *invalid):
            assert is_supported(device) is False
    delegated = []
    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, "is_available", lambda: True)
        patch.setattr(torch.cuda, "device_count", lambda: 2)
        patch.setattr(
            mod, "default_is_supported", lambda device: delegated.append(device) or True
        )
        assert is_supported() and is_supported(1) and is_supported("cuda:1")
        assert len(delegated) == 3
        for device in (2, "cuda:2", *invalid):
            assert is_supported(device) is False
        assert len(delegated) == 3


def test_real_mixed_dtype_aliases_and_readonly_aliases_cpu():
    residual, sublayer, gate, bias_1d, weight, bias, next_scale, next_shift = _inputs(
        rows=4, width=96
    )
    residual_out = torch.empty_like(residual)
    out_q = torch.empty(4, 96, dtype=torch.float8_e4m3fn)
    out_sf = torch.empty(4, 3, dtype=torch.uint8)
    common = dict(
        residual=residual,
        sublayer=sublayer,
        gate=gate,
        bias_1d=bias_1d,
        residual_out=residual_out,
        weight=weight,
        bias=bias,
        next_scale=next_scale,
        next_shift=next_shift,
        out_q=out_q,
        out_sf=out_sf,
    )
    _check_aliasing(**common)
    _check_aliasing(**{**common, "residual_out": residual})
    _check_aliasing(**{**common, "sublayer": residual})
    with pytest.raises(ValueError, match="overlap input sublayer"):
        _check_aliasing(**{**common, "residual_out": sublayer})
    _check_aliasing(**{**common, "next_scale": next_shift, "next_shift": next_shift})
    x_f32 = torch.empty(4 * 96 + 1, dtype=torch.float32)
    overlapping = x_f32.view(torch.bfloat16)[2 : 2 + 4 * 96].view(4, 96)
    assert overlapping.is_contiguous()
    with pytest.raises(ValueError, match="must not overlap"):
        _check_aliasing(
            **{
                **common,
                "residual_out": overlapping,
                "residual": x_f32[:-1].view(4, 96),
            }
        )
    with pytest.raises(ValueError, match="out_q must not overlap input residual"):
        _check_aliasing(**{**common, "out_q": residual.view(torch.float8_e4m3fn)})
    with pytest.raises(ValueError, match="out_q and out_sf"):
        _check_aliasing(**{**common, "out_sf": out_q.view(torch.uint8)[:4, :3]})


def test_zero_row_public_returns_without_compile_cpu(monkeypatch):
    residual = _fake_cuda(torch.empty(0, 96, dtype=torch.bfloat16))
    sublayer = _fake_cuda(torch.empty_like(residual))
    gate = _fake_cuda(torch.empty(0, 96, dtype=torch.bfloat16))
    residual_out = _fake_cuda(torch.empty_like(residual))
    out_q = _fake_cuda(torch.empty(0, 96, dtype=torch.float8_e4m3fn))
    out_sf = _fake_cuda(torch.empty(0, 4, dtype=torch.uint8))
    with monkeypatch.context() as patch:
        patch.setattr(
            mod,
            "_compile_device",
            lambda **_kwargs: pytest.fail("zero-row launch attempted compilation"),
        )
        patch.setattr(
            mod,
            "_resolve_use_pdl",
            lambda *_args: pytest.fail("zero-row launch queried PDL state"),
        )
        result = fused_adaln_gate_residual_quant_mxfp8(
            residual,
            sublayer,
            gate,
            residual_out=residual_out,
            out_q=out_q,
            out_sf=out_sf,
            scale_layout="swizzled",
        )
    assert result[0] is residual_out and result[1] is out_q and result[2] is out_sf


class _FakeCudaTensor(torch.Tensor):
    @property
    def device(self):
        return torch.device("cuda", 0)


def _fake_cuda(tensor):
    return tensor.as_subclass(_FakeCudaTensor)


@pytest.mark.parametrize("scope", [plan_compilations, compile_only_launches])
def test_deferred_public_launch_returns_real_outputs_and_skips_cache_cpu(
    monkeypatch, scope
):
    values = tuple(_fake_cuda(value) for value in _inputs(rows=4, width=96))
    residual, sublayer, gate, bias_1d, weight, bias, next_scale, next_shift = values
    residual_out = _fake_cuda(torch.empty_like(residual))
    out_q = _fake_cuda(torch.empty(4, 96, dtype=torch.float8_e4m3fn))
    out_sf = _fake_cuda(torch.empty(4, 3, dtype=torch.uint8))
    carrier = object()
    retained = []
    clear_caches()
    with monkeypatch.context() as patch:
        patch.setattr(mod, "_compile_device", lambda **kwargs: carrier)
        patch.setattr(mod, "retain_program_carriers", retained.append)
        patch.setattr(mod, "load_programs", lambda _: pytest.fail("deferred load"))
        patch.setattr(mod, "_resolve_use_pdl", lambda *_: False)
        with scope():
            result = fused_adaln_gate_residual_quant_mxfp8(
                residual,
                sublayer,
                gate,
                bias_1d=bias_1d,
                weight=weight,
                bias=bias,
                next_scale=next_scale,
                next_shift=next_shift,
                residual_out=residual_out,
                out_q=out_q,
                out_sf=out_sf,
            )
        assert result[0] is residual_out
        assert result[1] is out_q and result[2] is out_sf
        assert retained == [carrier]
        assert mod._PROGRAM_CACHE == {}
    with pytest.raises(TypeError, match="sublayer"):
        fused_adaln_gate_residual_quant_mxfp8(residual, None, gate)
    with pytest.raises(TypeError, match="gate"):
        fused_adaln_gate_residual_quant_mxfp8(residual, sublayer, None)
    with pytest.raises(TypeError, match="next_scale and next_shift"):
        fused_adaln_gate_residual_quant_mxfp8(
            residual, sublayer, gate, next_scale="bad", next_shift=next_shift
        )
    with pytest.raises(TypeError, match="next_scale and next_shift"):
        fused_adaln_gate_residual_quant_mxfp8(
            residual, sublayer, gate, next_scale=next_scale, next_shift="bad"
        )
    with pytest.raises(TypeError, match="out_sf"):
        fused_adaln_gate_residual_quant_mxfp8(
            residual,
            sublayer,
            gate,
            residual_out=residual_out,
            out_q=out_q,
            out_sf="bad",
        )
    clear_caches()


def test_cache_warm_hit_dynamic_rows_and_isolated_eviction_cpu(monkeypatch):
    clear_caches()
    program = ProgramKey(
        "cute", "a" * 64, mod.FUSED_ADALN_GATE_RESIDUAL_QUANT_MXFP8_COMPILE_ID
    )
    specs = []
    launches = []
    init_calls = 0
    original_init = FusedAdaLnGateResidualQuantMxfp8Kernel.__init__

    def counted_init(self, *args, **kwargs):
        nonlocal init_calls
        init_calls += 1
        original_init(self, *args, **kwargs)

    def fake_compile(_entry, *_args, compile_spec=None, **_kwargs):
        specs.append(compile_spec)
        if compile_plan.planning() or compile_plan.compile_only_launches_enabled():
            compile_plan.record_program(program)
            return DeferredCuTeKernel(program, ("test", "adaln_mxfp8"))
        return CompiledCuTeProgram(lambda *_: None, program)

    entries = [
        entry
        for entry in program_cache._MAPPING_CACHES
        if entry[0] is mod._PROGRAM_CACHE
    ]
    assert len(entries) == 1
    with monkeypatch.context() as patch:
        patch.setattr(FusedAdaLnGateResidualQuantMxfp8Kernel, "__init__", counted_init)
        patch.setattr(mod, "b12x_compile", fake_compile)
        patch.setattr(mod, "current_cuda_stream", lambda: cuda.CUstream(0))
        patch.setattr(mod, "raise_if_kernel_resolution_frozen", lambda *_a, **_k: None)
        patch.setattr(mod, "is_supported", lambda *_: True)
        patch.setattr(torch.cuda, "device", lambda *_: nullcontext())
        patch.setattr(torch.cuda, "is_available", lambda: False)
        patch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        patch.setattr(torch.cuda, "device_count", lambda: 0)
        patch.setattr("b12x._lib.utils.pdl.get_sm_version", lambda *_: 120)
        patch.delenv("B12X_SM120_CONSUMER_PDL", raising=False)
        patch.delenv(mod._PDL_ENV_VAR, raising=False)
        patch.setattr(
            mod, "run_compiled", lambda _, args: launches.append(int(args[-4]))
        )
        patch.setattr(program_cache, "_CACHES", weakref.WeakSet())
        patch.setattr(program_cache, "_MAPPING_CACHES", entries)
        patch.setattr(compile_plan, "_NATIVE_JITS", set())
        with plan_compilations() as planned:
            deferred = compile_fused_adaln_gate_residual_quant_mxfp8(
                hidden_size=96, device=0
            )
        assert isinstance(deferred.compiled, DeferredCuTeKernel)
        assert planned == {program} and mod._PROGRAM_CACHE == {}
        assert specs[-1].legacy is False
        with compile_only_launches():
            compile_fused_adaln_gate_residual_quant_mxfp8(hidden_size=96, device=0)
        assert mod._PROGRAM_CACHE == {}
        init_calls = 0
        first = compile_fused_adaln_gate_residual_quant_mxfp8(hidden_size=96, device=0)
        with observe_programs() as observed, retain_compiled_programs() as retained:
            sizes = [1, 7, 64, 256, 1024, 4096, 8192]
            for rows in sizes:
                x = _fake_cuda(torch.empty(rows, 96, dtype=torch.bfloat16))
                gate = _fake_cuda(torch.empty(1, 96, dtype=x.dtype))
                fused_adaln_gate_residual_quant_mxfp8(
                    x,
                    x,
                    gate,
                    residual_out=_fake_cuda(torch.empty_like(x)),
                    out_q=_fake_cuda(torch.empty(rows, 96, dtype=torch.float8_e4m3fn)),
                    out_sf=_fake_cuda(torch.empty(rows, 3, dtype=torch.uint8)),
                )
            assert launches == sizes
            assert init_calls == 1 and len(mod._PROGRAM_CACHE) == 1
            assert program in observed and program_keys(first) == (program,)
            assert program_cache.evict_unretained({program}) == 0
        retained.owners.clear()
        gc.collect()
        assert program_cache.evict_unretained(set()) >= 1
        assert mod._PROGRAM_CACHE == {}
        patch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        with pytest.raises(RuntimeError, match="CUDA Graph capture"):
            compile_fused_adaln_gate_residual_quant_mxfp8(hidden_size=96, device=0)
    clear_caches()


def test_pdl_default_and_cold_unsupported_gate_cpu(monkeypatch):
    program = ProgramKey(
        "cute", "b" * 64, mod.FUSED_ADALN_GATE_RESIDUAL_QUANT_MXFP8_COMPILE_ID
    )

    def fake_compile(_entry, *_args, compile_spec=None, **_kwargs):
        assert compile_spec.legacy is False
        return CompiledCuTeProgram(lambda *_: None, program)

    clear_caches()
    with monkeypatch.context() as patch:
        patch.setattr(mod, "b12x_compile", fake_compile)
        patch.setattr(mod, "current_cuda_stream", lambda: cuda.CUstream(0))
        patch.setattr(mod, "raise_if_kernel_resolution_frozen", lambda *_a, **_k: None)
        patch.setattr(torch.cuda, "device", lambda *_: nullcontext())
        patch.setattr(torch.cuda, "is_available", lambda: False)
        patch.setattr(torch.cuda, "device_count", lambda: 0)
        patch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        patch.setattr("b12x._lib.utils.pdl.get_sm_version", lambda *_: 120)
        patch.delenv("B12X_SM120_CONSUMER_PDL", raising=False)
        patch.delenv(mod._PDL_ENV_VAR, raising=False)
        patch.setattr(mod, "is_supported", lambda *_: False)
        with pytest.raises(RuntimeError, match="SM120/SM121"):
            compile_fused_adaln_gate_residual_quant_mxfp8(hidden_size=96, device=0)
        with compile_only_launches():
            with pytest.raises(RuntimeError, match="SM120/SM121"):
                compile_fused_adaln_gate_residual_quant_mxfp8(hidden_size=96, device=0)
        with plan_compilations():
            deferred = compile_fused_adaln_gate_residual_quant_mxfp8(
                hidden_size=96, device=0
            )
            assert deferred.use_pdl is False
        patch.setattr(mod, "is_supported", lambda *_: True)
        default = compile_fused_adaln_gate_residual_quant_mxfp8(
            hidden_size=96, device=0
        )
        assert default.use_pdl is False
        patch.setenv("B12X_SM120_CONSUMER_PDL", "1")
        enabled = compile_fused_adaln_gate_residual_quant_mxfp8(
            hidden_size=96, device=0
        )
        assert enabled.use_pdl is True and enabled.compile_spec != default.compile_spec
        patch.setenv(mod._PDL_ENV_VAR, "0")
        disabled = compile_fused_adaln_gate_residual_quant_mxfp8(
            hidden_size=96, device=0
        )
        assert (
            disabled.use_pdl is False and disabled.compile_spec == default.compile_spec
        )
        clear_caches()
        patch.setattr(torch.cuda, "device_count", lambda: 2)
        c0 = compile_fused_adaln_gate_residual_quant_mxfp8(hidden_size=96, device=0)
        c1 = compile_fused_adaln_gate_residual_quant_mxfp8(hidden_size=96, device=1)
        assert c0.compile_spec == c1.compile_spec
        assert len(mod._PROGRAM_CACHE) == 2
    clear_caches()


def test_early_release_producer_cpu_order_and_distinct_values(monkeypatch):
    events = []
    monkeypatch.setattr(
        cute.arch, "griddepcontrol_launch_dependents", lambda: events.append("release")
    )
    monkeypatch.setattr(
        sys.modules[__name__],
        "_nanosleep_u32",
        lambda ns: events.append(("sleep", int(ns))),
    )
    monkeypatch.setattr(
        sys.modules[__name__],
        "st_global_u32",
        lambda addr, value: events.append(("store", addr, int(value))),
    )
    _early_release_word(Int64(32), Int32(3))
    assert events[0] == "release"
    assert events[1:5] == [("sleep", 1_000_000)] * 4
    assert events[5] == ("store", 32, 0xBF003F03)
    _early_release_word(Int64(36), Int32(24575))
    assert events[-1] == ("store", 36, 0xBFBF3F7F)


def test_offline_sm120a_early_release_producer_ptx(tmp_path, monkeypatch):
    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_120a")
    ptx = _compile_offline(
        _EarlyReleasePdlProducerKernel(),
        (cute_make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),),
        (Int32(64),),
        tmp_path / "producer",
    )
    release = ptx.index("griddepcontrol.launch_dependents")
    sleeps = [
        index for index in range(len(ptx)) if ptx.startswith("nanosleep.u32", index)
    ]
    store = ptx.rindex("st.global.u32")
    assert len(sleeps) == 4 and release < sleeps[0] < sleeps[-1] < store


@pytest.mark.parametrize(
    "config",
    [
        dict(hidden_size=32, dtype=torch.bfloat16, norm_mode="rms", use_pdl=True),
        dict(
            hidden_size=96,
            dtype=torch.float16,
            norm_mode="layer",
            use_pdl=True,
            scale_layout="swizzled",
            has_bias_1d=True,
            has_weight=True,
            has_bias=True,
            modulate=True,
        ),
        dict(
            hidden_size=160,
            dtype=torch.bfloat16,
            norm_mode="layer",
            use_pdl=False,
            fast_math=True,
            has_bias_1d=True,
        ),
        dict(
            hidden_size=1536,
            dtype=torch.float16,
            norm_mode="rms",
            use_pdl=True,
            scale_layout="swizzled",
            has_weight=True,
            modulate=True,
        ),
        dict(
            hidden_size=5120,
            dtype=torch.bfloat16,
            norm_mode="layer",
            use_pdl=False,
            scale_layout="swizzled",
            has_bias=True,
        ),
        dict(
            hidden_size=20480,
            dtype=torch.bfloat16,
            norm_mode="rms",
            use_pdl=True,
            has_bias_1d=True,
        ),
    ],
)
def test_offline_sm120a_compile_and_ptx_contract(tmp_path, monkeypatch, config):
    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_120a")
    kernel = FusedAdaLnGateResidualQuantMxfp8Kernel(**config)
    ptx = _compile_offline(
        kernel,
        _make_fake_compile_pointers(kernel.dtype),
        (Float32(1e-6), Int32(7), Int32(7), Int32(1)),
        tmp_path / f"kernel_{config['hidden_size']}_{config['norm_mode']}",
    )
    assert "cvt.rn.satfinite.e4m3x2.f32" in ptx
    assert "ld.global.v4.u32" in ptx and "st.global.v4.u32" in ptx
    if kernel.use_pdl:
        assert "ld.global.nc" not in ptx and "ld.global.b16" not in ptx
        assert ptx.index("griddepcontrol.wait") < ptx.index("ld.global")
        assert ptx.rindex("st.global") < ptx.rindex("griddepcontrol.launch_dependents")
    else:
        assert "griddepcontrol.wait" not in ptx
        assert "griddepcontrol.launch_dependents" not in ptx
    if kernel.fast_math:
        assert "rsqrt.approx" in ptx and "sqrt.rn.f32" not in ptx
    else:
        assert "sqrt.rn.f32" in ptx and "div.rn.f32" in ptx
        assert "rsqrt.approx" not in ptx


def test_benchmark_dry_run_warm_cold_and_nested_json_cpu(monkeypatch, tmp_path):
    from benchmarks.experimental.b12x import common

    def forbidden(*_args, **_kwargs):
        raise AssertionError("dry-run queried CUDA hardware")

    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, "get_device_properties", forbidden)
        patch.setattr(torch.cuda, "current_device", forbidden)
        patch.setattr(common, "get_hardware_info", forbidden)
        target = tmp_path / "missing" / "nested" / "cold.json"
        cold = bench.main(
            [
                "--dry-run",
                "--cold-l2",
                "--warmup",
                "0",
                "--filter",
                "tail_m7",
                "--json-out",
                str(target),
            ]
        )
        assert cold["resolved_l2_flush_bytes"] > 0 and cold["fast_math"] is False
        assert json.loads(target.read_text()) == cold
        warm = bench.main(["--dry-run", "--warmup", "0", "--filter", "dit_m256"])
        assert (
            warm["resolved_l2_flush_bytes"] == 0
            and warm["l2_flush_bytes_requested"] == 0
        )


def test_reference_leaf_absent_from_kernel_sources_cpu():
    from b12x._lib.source_dependencies import callable_sources

    assert "fused_adaln_gate_residual_quant_mxfp8_reference" not in mod.__all__
    root = Path(mod.__file__).resolve().parents[1]
    names = {
        Path(path).name
        for _, path in callable_sources(FusedAdaLnGateResidualQuantMxfp8Kernel, root)
    }
    assert "_fused_adaln_gate_residual_quant_mxfp8_reference.py" not in names


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("norm_mode", ["rms", "layer"])
@pytest.mark.parametrize(
    "rows,width,layout",
    [
        (1, 32, "linear"),
        (7, 96, "swizzled"),
        (64, 160, "linear"),
        (256, 1536, "swizzled"),
        (64, 5120, "swizzled"),
        (4, 16416, "swizzled"),
    ],
)
def test_gpu_parity_dynamic_cache_alias_and_padding(
    dtype, norm_mode, rows, width, layout
):
    device = _require_sm12x()
    values = [
        value.to(device)
        for value in _inputs(
            rows=rows, width=width, dtype=dtype, batch=rows if rows % 2 else 2
        )
    ]
    residual, sublayer, gate, bias_1d, weight, bias, next_scale, next_shift = values
    original = residual.clone()
    out_sf = torch.full(
        mxfp8_scale_shape(rows, width, scale_layout=layout),
        0xAA,
        dtype=torch.uint8,
        device=device,
    )
    clear_caches()
    result = fused_adaln_gate_residual_quant_mxfp8(
        residual,
        sublayer,
        gate,
        bias_1d=bias_1d,
        residual_out=residual,
        norm_mode=norm_mode,
        weight=weight,
        bias=bias,
        next_scale=next_scale,
        next_shift=next_shift,
        out_sf=out_sf,
        scale_layout=layout,
        use_pdl=True,
    )
    expected = reference(
        original,
        sublayer,
        gate,
        bias_1d=bias_1d,
        norm_mode=norm_mode,
        weight=weight,
        bias=bias,
        next_scale=next_scale,
        next_shift=next_shift,
        scale_layout=layout,
    )
    torch.cuda.synchronize(device)
    _assert_residual_within_1ulp(result[0], expected[0])
    got = dequantize_mxfp8_reference(result[1], result[2], scale_layout=layout)
    want = dequantize_mxfp8_reference(expected[1], expected[2], scale_layout=layout)
    assert float((got - want).norm() / want.norm().clamp_min(1e-6)) < 0.015
    assert len(mod._PROGRAM_CACHE) == 1
    if layout == "swizzled":
        padding = expected[2] == 0
        assert torch.equal(out_sf[padding], torch.zeros_like(out_sf[padding]))


@pytest.mark.parametrize(
    "dtype,norm_mode,layout",
    [
        (torch.bfloat16, "rms", "swizzled"),
        (torch.bfloat16, "layer", "linear"),
        (torch.float16, "layer", "swizzled"),
    ],
)
def test_gpu_fast_math_parity(dtype, norm_mode, layout):
    device = _require_sm12x()
    rows, width = 64, 1536
    values = [
        value.to(device)
        for value in _inputs(rows=rows, width=width, dtype=dtype, batch=2)
    ]
    residual, sublayer, gate, bias_1d, weight, bias, next_scale, next_shift = values
    clear_caches()
    result = fused_adaln_gate_residual_quant_mxfp8(
        residual,
        sublayer,
        gate,
        bias_1d=bias_1d,
        norm_mode=norm_mode,
        weight=weight,
        bias=bias,
        next_scale=next_scale,
        next_shift=next_shift,
        scale_layout=layout,
        use_pdl=False,
        fast_math=True,
    )
    expected = reference(
        residual,
        sublayer,
        gate,
        bias_1d=bias_1d,
        norm_mode=norm_mode,
        weight=weight,
        bias=bias,
        next_scale=next_scale,
        next_shift=next_shift,
        scale_layout=layout,
    )
    torch.cuda.synchronize(device)
    _assert_residual_within_1ulp(result[0], expected[0])
    got = dequantize_mxfp8_reference(result[1], result[2], scale_layout=layout)
    want = dequantize_mxfp8_reference(expected[1], expected[2], scale_layout=layout)
    assert float((got - want).norm() / want.norm().clamp_min(1e-6)) < 0.015


def test_gpu_pdl_producer_eager_and_three_graph_replays():
    device = _require_sm12x()
    rows, width = 32, 1536
    words = rows * width // 2
    residual = torch.full((rows, width), -99.0, dtype=torch.bfloat16, device=device)
    sublayer = torch.zeros_like(residual)
    gate = torch.ones(1, width, dtype=torch.bfloat16, device=device)
    producer = cute.compile(
        _EarlyReleasePdlProducerKernel(),
        cute_make_ptr(
            Uint32, residual.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
        ),
        Int32(words),
        current_cuda_stream(),
    )
    compile_fused_adaln_gate_residual_quant_mxfp8(
        hidden_size=width, scale_layout="swizzled", use_pdl=True, device=device
    )

    def chain(stream=None):
        producer(
            cute_make_ptr(
                Uint32, residual.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            ),
            Int32(words),
            current_cuda_stream() if stream is None else stream,
        )
        return fused_adaln_gate_residual_quant_mxfp8(
            residual,
            sublayer,
            gate,
            scale_layout="swizzled",
            use_pdl=True,
            stream=stream,
        )

    def assert_result(result):
        indices = torch.arange(words, dtype=torch.int32, device=device)
        halves = torch.stack(
            (0x3F00 + (indices & 127), 0xBF00 + ((indices >> 7) & 255)), dim=1
        )
        source = halves.to(torch.int16).view(torch.bfloat16).view(rows, width)
        expected = reference(source, sublayer, gate, scale_layout="swizzled")
        got = dequantize_mxfp8_reference(result[1], result[2], scale_layout="swizzled")
        want = dequantize_mxfp8_reference(
            expected[1], expected[2], scale_layout="swizzled"
        )
        torch.testing.assert_close(result[0], expected[0], atol=0, rtol=0)
        torch.testing.assert_close(got, want, atol=1e-3, rtol=1e-2)

    assert_result(chain())
    torch.cuda.synchronize(device)
    replay_stream = torch.cuda.Stream(device=device)
    replay_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(replay_stream):
        chain(current_cuda_stream())
    replay_stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph, stream=replay_stream):
            result = chain(current_cuda_stream())
        for step in range(3):
            residual.fill_(-99.0 - step)
            replay_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(replay_stream):
                graph.replay()
            replay_stream.synchronize()
            assert_result(result)
    finally:
        graph.reset()
