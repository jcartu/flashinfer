"""CPU contracts, offline PTX, and SM120 behavior for the fused DiT bridge."""

from __future__ import annotations

import json
import sys
import warnings
from contextlib import nullcontext
from pathlib import Path

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import pytest
import torch
from cutlass import Float32, Int32, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

import b12x.norm._fused_adaln_gate_residual_norm as mod
from b12x._lib.compile_plan import (
    CompiledCuTeProgram,
    DeferredCuTeKernel,
    ProgramKey,
    compile_only_launches,
    observe_programs,
    plan_compilations,
    retain_compiled_programs,
    retained_program_keys,
)
from b12x._lib.compiler import run_compiled
from b12x._lib.intrinsics.memory import st_global_u32
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr
from b12x.norm._fused_adaln_gate_residual_norm import (
    FusedAdaLnGateResidualNormKernel,
)
from benchmarks.experimental.b12x import bench_fused_adaln_gate_residual_norm as bench


def _inputs(rows=8, width=96, dtype=torch.float32, *, bias_1d=True):
    generator = torch.Generator().manual_seed(1729)
    residual = torch.randn(rows, width, generator=generator, dtype=torch.float32)
    sublayer = torch.randn(rows, width, generator=generator, dtype=torch.float32)
    gate = torch.randn(2, width, generator=generator, dtype=torch.float32) * 0.5
    gate[0, ::3] = 0.0
    gate[1, 1::4] = 0.0
    bias_shape = (width,) if bias_1d else (rows, width)
    return tuple(
        value.to(dtype)
        for value in (
            residual,
            sublayer,
            gate,
            torch.randn(bias_shape, generator=generator) * 0.1,
            torch.randn(width, generator=generator),
            torch.randn(width, generator=generator) * 0.1,
            torch.randn(1, width, generator=generator) * 0.2,
            torch.randn(1, width, generator=generator) * 0.2,
        )
    )


def _oracle(residual, sublayer, gate, bias, weight, norm_bias, scale, shift, mode, eps):
    rows, width = residual.shape
    h_rows = []
    out_rows = []
    for row in range(rows):
        gate_row = row if gate.shape[0] == rows else row // (rows // gate.shape[0])
        h = []
        for column in range(width):
            r = float(residual[row, column])
            g = float(gate[gate_row, column])
            b_val = float(bias[column]) if bias.ndim == 1 else float(bias[row, column])
            s = float(sublayer[row, column]) + b_val
            h.append(r if g == 0.0 else r + g * s)
        h_rows.append(h)
        if mode == "none":
            continue
        if mode == "rms":
            inverse = 1.0 / (sum(value * value for value in h) / width + eps) ** 0.5
            values = [value * inverse for value in h]
        else:
            mean = sum(h) / width
            variance = sum((value - mean) ** 2 for value in h) / width
            inverse = 1.0 / (variance + eps) ** 0.5
            values = [(value - mean) * inverse for value in h]
        values = [
            value * float(weight[column]) + float(norm_bias[column])
            for column, value in enumerate(values)
        ]
        values = [
            value * (1.0 + float(scale[0, column])) + float(shift[0, column])
            for column, value in enumerate(values)
        ]
        out_rows.append(values)
    residual_out = torch.tensor(h_rows, dtype=torch.float64).to(residual.dtype)
    out = (
        None
        if mode == "none"
        else torch.tensor(out_rows, dtype=torch.float64).to(residual.dtype)
    )
    return residual_out, out


class _FakeCudaTensor:
    """CPU-only stand-in exposing the tensor metadata validated by ``__call__``."""

    def __init__(self, tensor: torch.Tensor, *, ordinal: int = 0) -> None:
        self._t = tensor
        self.device = torch.device("cuda", ordinal)
        self.is_cuda = True

    @property
    def shape(self):
        return self._t.shape

    @property
    def ndim(self):
        return self._t.ndim

    @property
    def dtype(self):
        return self._t.dtype

    @property
    def nbytes(self):
        return self._t.nbytes

    def is_contiguous(self) -> bool:
        return self._t.is_contiguous()

    def data_ptr(self) -> int:
        return self._t.data_ptr()

    def stride(self):
        return self._t.stride()


@pytest.mark.parametrize("mode", ["none", "rms", "layer"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("bias_1d", [True, False])
def test_cpu_reference_and_unfused_match_independent_oracle(mode, dtype, bias_1d):
    residual, sublayer, gate, bias, weight, norm_bias, scale, shift = _inputs(
        dtype=dtype, bias_1d=bias_1d
    )
    if mode == "none":
        weight = norm_bias = scale = shift = None
    kwargs = dict(
        bias=bias,
        norm_mode=mode,
        eps=1.0e-6,
        weight=weight,
        norm_bias=norm_bias,
        next_scale=scale,
        next_shift=shift,
    )
    expected = _oracle(
        residual, sublayer, gate, bias, weight, norm_bias, scale, shift, mode, 1.0e-6
    )
    for actual in (
        bench._reference(residual, sublayer, gate, **kwargs),
        bench._unfused(residual, sublayer, gate, **kwargs),
    ):
        tolerance = 2e-2 if dtype == torch.bfloat16 else 2e-3
        torch.testing.assert_close(
            actual[0], expected[0], rtol=tolerance, atol=tolerance
        )
        if mode != "none":
            torch.testing.assert_close(
                actual[1], expected[1], rtol=tolerance, atol=tolerance
            )
        else:
            assert actual[1] is None


def test_cpu_zero_gate_preserves_raw_bits_and_ignores_invalid_sublayer():
    bits = torch.zeros(2, 96, dtype=torch.int16)
    bits[0, 0] = torch.tensor(0x7FC1, dtype=torch.int32).to(torch.int16)
    bits[0, 1] = torch.tensor(0x8000, dtype=torch.int32).to(torch.int16)
    bits[1] = torch.tensor(0x3F80, dtype=torch.int32).to(torch.int16)
    residual = bits.view(torch.bfloat16)
    sublayer = torch.full_like(residual, float("nan"))
    gate = torch.zeros(2, 96, dtype=torch.bfloat16)
    for helper in (bench._reference, bench._unfused):
        if helper is bench._reference:
            residual_out, out = helper(residual, sublayer, gate, norm_mode="none")
            assert torch.equal(residual_out.view(torch.int16), bits)
            assert out is None
        residual_out, out = helper(residual, sublayer, gate, norm_mode="rms")
        if helper is bench._reference:
            assert torch.isfinite(out[1]).all()


def test_cpu_layer_reference_large_dc_and_constant_rows():
    residual = torch.full((3, 192), 1000.0, dtype=torch.float32)
    residual[1] += torch.linspace(-0.125, 0.125, 192)
    sublayer = torch.zeros_like(residual)
    gate = torch.ones(1, 192)
    weight = torch.full((192,), 1.25, dtype=torch.float32)
    norm_bias = torch.linspace(-0.05, 0.05, 192, dtype=torch.float32)
    _, out = bench._reference(
        residual, sublayer, gate, norm_mode="layer", weight=weight, norm_bias=norm_bias
    )
    torch.testing.assert_close(out[0], norm_bias, atol=1e-7, rtol=1e-7)
    assert torch.isfinite(out).all()
    assert out[1].abs().max() < 3.0


@pytest.mark.parametrize("width", [True, 0, -1, mod._MAX_WIDTH + 1, 2**31])
def test_width_is_strict_positive_int(width):
    with pytest.raises((TypeError, ValueError)):
        FusedAdaLnGateResidualNormKernel(width, torch.float32)


def test_max_width_boundary_accepted():
    kernel = FusedAdaLnGateResidualNormKernel(mod._MAX_WIDTH, torch.bfloat16)
    assert kernel.width == mod._MAX_WIDTH


@pytest.mark.parametrize("bad_pdl", [1, 0, "true", 1.0])
def test_use_pdl_strict_bool_or_none(bad_pdl):
    with pytest.raises(TypeError, match="use_pdl must be bool or None"):
        FusedAdaLnGateResidualNormKernel(96, torch.float32, use_pdl=bad_pdl)


def test_use_pdl_default_and_env_resolution(monkeypatch):
    monkeypatch.delenv("B12X_FUSED_ADALN_GATE_RESIDUAL_NORM_PDL", raising=False)
    monkeypatch.delenv("B12X_SM120_CONSUMER_PDL", raising=False)
    kernel = FusedAdaLnGateResidualNormKernel(96, torch.bfloat16)
    assert kernel.use_pdl is None

    seen = []

    def fake_pdl_enabled(device=None, *, env_var=None, default=False):
        seen.append((device, env_var, default))
        return default

    monkeypatch.setattr(mod, "sm120_consumer_pdl_enabled", fake_pdl_enabled)
    assert kernel._resolve_use_pdl(0) is False
    assert seen == [(0, "B12X_FUSED_ADALN_GATE_RESIDUAL_NORM_PDL", False)]

    explicit_true = FusedAdaLnGateResidualNormKernel(96, torch.bfloat16, use_pdl=True)
    explicit_false = FusedAdaLnGateResidualNormKernel(96, torch.bfloat16, use_pdl=False)
    assert explicit_true._resolve_use_pdl(0) is True
    assert explicit_false._resolve_use_pdl(0) is False


def test_cold_compile_rejects_unsupported_device_unless_deferred(monkeypatch):
    kernel = FusedAdaLnGateResidualNormKernel(
        96, torch.float32, norm_mode="none", use_pdl=False
    )
    monkeypatch.setattr(mod, "is_supported", lambda device=None: False)
    key = kernel._key(0, False, False, False, False)
    with pytest.raises(RuntimeError, match="requires an SM12x"):
        kernel._compile_device(key)

    deferred = _deferred("unsupported-deferred")
    monkeypatch.setattr(mod, "compile_cute", lambda *args, **kwargs: deferred)
    monkeypatch.setattr(mod, "current_cuda_stream", lambda: object())
    monkeypatch.setattr(torch.cuda, "device", lambda ordinal: nullcontext())
    with plan_compilations():
        assert kernel._compile_device(key) is deferred
    with compile_only_launches():
        assert kernel._compile_device(key) is deferred


@pytest.mark.parametrize(
    "device", [True, False, -1, 128, 256, "cuda:01", "cuda:128", "cuda:1\n", "gpu:0"]
)
def test_support_rejects_malformed_devices_without_raising(device):
    assert mod.is_supported(device) is False


def test_support_cpu_mock_and_valid_delegation(monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, "is_available", lambda: False)
        patch.setattr(torch.cuda, "device_count", lambda: 0)
        patch.setattr(mod, "default_is_supported", lambda device: False)
        assert mod.is_supported("cuda:0") is False
    with monkeypatch.context() as patch:
        patch.setattr(
            mod,
            "default_is_supported",
            lambda device: device == torch.device("cuda", 7),
        )
        assert mod.is_supported("cuda:7") is True
        assert mod.is_supported("cuda:6") is False


def test_aliasing_allows_readonly_and_exact_inplace_and_rejects_illegal_overlaps():
    storage = torch.zeros(2 * 96 + 1, dtype=torch.float32)
    residual = storage[:-1].view(2, 96)
    partial_out = storage.view(torch.bfloat16)[2:194].view(2, 96)
    assert partial_out.is_contiguous()
    sublayer = torch.zeros_like(residual)
    out = torch.zeros_like(residual)

    # Read-only input-to-input aliasing is allowed (shared storage or views).
    scale = torch.ones(1, 96)
    weight = scale[0]
    mod._reject_aliases(
        (
            ("residual", residual),
            ("sublayer", residual.view_as(residual)),
            ("next_scale", scale),
            ("next_shift", scale.view_as(scale)),
            ("weight", weight),
            ("norm_bias", weight),
        ),
        (("residual_out", sublayer), ("out", out)),
    )

    # Exact-buffer in-place residual_out == residual (including view_as) is allowed.
    mod._reject_aliases(
        (("residual", residual), ("sublayer", sublayer)),
        (("residual_out", residual.view_as(residual)), ("out", out)),
    )

    # Partial overlap between residual and residual_out is rejected.
    with pytest.raises(ValueError, match="residual and residual_out must not overlap"):
        mod._reject_aliases(
            (("residual", residual), ("sublayer", sublayer)),
            (("residual_out", partial_out),),
        )

    # In-place residual_out == residual is rejected if sublayer aliases residual.
    with pytest.raises(ValueError, match="sublayer and residual_out must not overlap"):
        mod._reject_aliases(
            (("residual", residual), ("sublayer", residual.view_as(residual))),
            (("residual_out", residual.view_as(residual)),),
        )

    # Output-vs-output overlap is rejected.
    with pytest.raises(ValueError, match="residual_out and out must not overlap"):
        mod._reject_aliases(
            (("residual", residual), ("sublayer", sublayer)),
            (("residual_out", out), ("out", out.view_as(out))),
        )

    # Output-vs-parameter overlap is rejected.
    with pytest.raises(ValueError, match="weight and out must not overlap"):
        mod._reject_aliases(
            (("residual", residual), ("weight", out[0])),
            (("residual_out", sublayer), ("out", out)),
        )


def _deferred(key="deferred"):
    return DeferredCuTeKernel(ProgramKey("cute", key, "proof"), object())


@pytest.mark.parametrize("scope", [plan_compilations, compile_only_launches])
def test_deferred_modes_bypass_cache_and_call_unpacks_outputs(monkeypatch, scope):
    kernel = FusedAdaLnGateResidualNormKernel(
        96, torch.float32, norm_mode="rms", use_pdl=False
    )
    program = ProgramKey("cute", f"deferred-call-{scope.__name__}", "proof")
    deferred = DeferredCuTeKernel(program, object())
    monkeypatch.setattr(kernel, "_compile_device", lambda key: deferred)
    monkeypatch.setattr(
        mod, "load_programs", lambda value: pytest.fail("deferred load was attempted")
    )
    monkeypatch.setattr(
        mod, "run_compiled", lambda *a, **kw: pytest.fail("deferred launch attempted")
    )
    mod._PROGRAM_CACHE.clear()
    mod._WARM_CACHE.clear()

    residual = _FakeCudaTensor(torch.zeros(4, 96, dtype=torch.float32))
    sublayer = _FakeCudaTensor(torch.zeros(4, 96, dtype=torch.float32))
    gate = _FakeCudaTensor(torch.ones(1, 96, dtype=torch.float32))
    bias = _FakeCudaTensor(torch.zeros(96, dtype=torch.float32))
    res_out_buf = _FakeCudaTensor(torch.zeros(4, 96, dtype=torch.float32))
    out_buf = _FakeCudaTensor(torch.zeros(4, 96, dtype=torch.float32))

    with retain_compiled_programs(), scope():
        res_out, y = kernel(
            residual,
            sublayer,
            gate,
            bias=bias,
            residual_out=res_out_buf,
            out=out_buf,
        )
        assert res_out is res_out_buf
        assert y is out_buf
        assert program in retained_program_keys()
    assert mod._PROGRAM_CACHE == {}
    assert mod._WARM_CACHE == {}


def test_empty_batch_rows_zero_validates_and_returns_noop(monkeypatch):
    monkeypatch.setattr(
        mod, "compile_cute", lambda *a, **kw: pytest.fail("empty batch compiled")
    )
    monkeypatch.setattr(
        mod, "run_compiled", lambda *a, **kw: pytest.fail("empty batch launched")
    )

    for mode in ("none", "rms"):
        kernel = FusedAdaLnGateResidualNormKernel(
            96, torch.float32, norm_mode=mode, use_pdl=False
        )
        res = _FakeCudaTensor(torch.empty(0, 96, dtype=torch.float32))
        sub = _FakeCudaTensor(torch.empty(0, 96, dtype=torch.float32))
        gate = _FakeCudaTensor(torch.empty(1, 96, dtype=torch.float32))
        bias_1d = _FakeCudaTensor(torch.zeros(96, dtype=torch.float32))
        res_out_buf = _FakeCudaTensor(torch.empty(0, 96, dtype=torch.float32))
        out_buf = (
            None
            if mode == "none"
            else _FakeCudaTensor(torch.empty(0, 96, dtype=torch.float32))
        )
        res_out, out = kernel(
            res, sub, gate, bias=bias_1d, residual_out=res_out_buf, out=out_buf
        )
        assert res_out is res_out_buf
        if mode == "none":
            assert out is None
        else:
            assert out is out_buf

        # Invalid bias shape must still fail validation even when rows == 0.
        bad_bias = _FakeCudaTensor(torch.zeros(2, 96, dtype=torch.float32))
        with pytest.raises(ValueError, match="bias must have shape"):
            kernel(res, sub, gate, bias=bad_bias, residual_out=res_out_buf, out=out_buf)


def test_warm_hit_defers_kernel_init_and_records_and_retains(monkeypatch):
    kernel = FusedAdaLnGateResidualNormKernel(
        96, torch.float32, norm_mode="none", use_pdl=False
    )
    program = ProgramKey("cute", "warm-hit-proof", "proof")
    raw = CompiledCuTeProgram(lambda: None, program)
    calls = []
    original_init = mod._Kernel.__init__

    def counted_init(self, *args, **kwargs):
        calls.append("init")
        original_init(self, *args, **kwargs)

    def fake_compile(entry, *args, **kwargs):
        calls.append("compile")
        assert kwargs["compile_spec"].legacy is False
        return raw

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(mod, "is_supported", lambda device=None: True)
    monkeypatch.setattr(mod._Kernel, "__init__", counted_init)
    monkeypatch.setattr(mod, "compile_cute", fake_compile)
    monkeypatch.setattr(mod, "current_cuda_stream", lambda: object())
    monkeypatch.setattr(torch.cuda, "device", lambda ordinal: nullcontext())
    mod._PROGRAM_CACHE.clear()
    mod._WARM_CACHE.clear()
    with retain_compiled_programs():
        key = kernel._key(0, False, False, False, False)
        first = kernel._resolve_program(key)
        with observe_programs() as observed:
            second = kernel._resolve_program(key)
        assert first is second
        assert observed == {program}
        assert len(mod._PROGRAM_CACHE) == 1
        assert program in retained_program_keys()
    assert calls == ["init", "compile"]
    mod._PROGRAM_CACHE.clear()
    mod._WARM_CACHE.clear()


def test_compile_spec_is_pure_pod_and_rank_invariant():
    kernel = FusedAdaLnGateResidualNormKernel(192, torch.float16, use_pdl=False)
    key0 = kernel._key(0, True, True, True, True, bias_1d=True, vec_width=8)
    key3 = kernel._key(3, True, True, True, True, bias_1d=True, vec_width=8)
    spec0 = mod._compile_spec(key0)
    spec3 = mod._compile_spec(key3)
    assert spec0.legacy is False
    assert spec0 == spec3
    assert spec0.hash_key == spec3.hash_key
    assert spec0.json_key == spec3.json_key


@dsl_user_op
def _nanosleep_u32(ns: int, *, loc=None, ip=None):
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


def _early_release_sequence(gate: cute.Pointer) -> None:
    cute.arch.griddepcontrol_launch_dependents()
    for _ in range(4):
        _nanosleep_u32(1_000_000)
    st_global_u32(gate.toint(), Uint32(0x3F800000))


class _EarlyReleasePdlProducerKernel:
    @cute.jit
    def __call__(self, gate: cute.Pointer, stream: cuda.CUstream) -> None:
        self.kernel(gate).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, gate: cute.Pointer) -> None:
        thread, _, _ = cute.arch.thread_idx()
        if thread == cutlass.Int32(0):
            _early_release_sequence(gate)


def test_early_release_cpu_order(monkeypatch):
    events = []
    monkeypatch.setattr(
        cute.arch,
        "griddepcontrol_launch_dependents",
        lambda: events.append("release"),
    )
    monkeypatch.setattr(
        sys.modules[__name__], "_nanosleep_u32", lambda ns: events.append(("sleep", ns))
    )

    class Flag:
        def toint(self):
            return 16

    monkeypatch.setattr(
        sys.modules[__name__],
        "st_global_u32",
        lambda address, value: events.append(("store", address)),
    )
    _early_release_sequence(Flag())
    assert events[0] == "release"
    assert events[1:5] == [("sleep", 1_000_000)] * 4
    assert events[5] == ("store", 16)


def _compile_offline(entry, dtype, dump: Path, producer=False, align=16):
    dump.mkdir(parents=True, exist_ok=True)
    pointer = cute.runtime.make_ptr(
        dtype, 16, cute.AddressSpace.gmem, assumed_align=align
    )
    args = (
        (pointer,)
        if producer
        else (pointer,) * 10
        + (
            Int32(7),
            Int32(1),
            Int32(7),
            Float32(1.0e-6),
        )
    )
    cute.compile(
        entry,
        *args,
        cute.runtime.make_fake_stream(),
        options=f"--gpu-arch=sm_120a --keep-ptx --dump-dir={dump}",
        no_jit_engine=True,
    )
    files = tuple(dump.rglob("*.ptx"))
    assert files
    return "\n".join(path.read_text() for path in files)


@pytest.mark.parametrize(
    "width,mode,dtype_name,dtype,use_pdl,fast_math,bias_1d,vec_width",
    [
        (96, "none", "bfloat16", mod.BFloat16, True, False, True, 8),
        (192, "rms", "float16", mod.Float16, True, False, False, 8),
        (1536, "layer", "float32", mod.Float32, True, False, True, 4),
        (2560, "rms", "bfloat16", mod.BFloat16, False, False, True, 8),
        (3072, "layer", "float16", mod.Float16, True, True, True, 8),
        (5120, "rms", "float32", mod.Float32, True, False, True, 4),
        (98, "layer", "bfloat16", mod.BFloat16, True, False, True, 1),
    ],
)
def test_offline_sm120a_ptx_variants(
    tmp_path,
    monkeypatch,
    width,
    mode,
    dtype_name,
    dtype,
    use_pdl,
    fast_math,
    bias_1d,
    vec_width,
):
    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_120a")
    entry = mod._Kernel(
        width,
        dtype_name,
        mode,
        use_pdl,
        fast_math,
        True,
        bias_1d,
        mode != "none",
        mode == "layer",
        mode != "none",
        vec_width,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        ptx = _compile_offline(
            entry,
            dtype,
            tmp_path / "main",
            align=16 if vec_width > 1 else dtype.width // 8,
        )
    smem_deprecations = [w for w in caught if "SmemAllocator" in str(w.message)]
    assert smem_deprecations == []
    if use_pdl:
        assert "ld.global.nc" not in ptx
        assert ptx.index("griddepcontrol.wait") < ptx.index("ld.global")
        assert ptx.rindex("griddepcontrol.launch_dependents") > ptx.rindex("st.global")
    else:
        assert "griddepcontrol.wait" not in ptx
    if vec_width > 1:
        assert "ld.global.v4" in ptx
        assert "st.global.v4" in ptx
    if mode != "none" and not fast_math:
        assert "sqrt.rn.f32" in ptx
        assert "div.rn.f32" in ptx
    if mode == "none":
        assert "sqrt.rn.f32" not in ptx


def test_offline_sm120a_early_release_producer(tmp_path, monkeypatch):
    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_120a")
    ptx = _compile_offline(
        _EarlyReleasePdlProducerKernel(), Uint32, tmp_path / "producer", True
    )
    release = ptx.index("griddepcontrol.launch_dependents")
    sleeps = [
        index for index in range(len(ptx)) if ptx.startswith("nanosleep.u32", index)
    ]
    store = ptx.rindex("st.global.u32")
    assert len(sleeps) == 4
    assert release < sleeps[0] < sleeps[-1] < store
    assert "ld.global.nc" not in ptx


def test_benchmark_dry_run_writes_nested_json_without_gpu(monkeypatch, tmp_path):
    monkeypatch.setattr(
        bench, "require_sm120", lambda: pytest.fail("GPU query on dry-run")
    )
    monkeypatch.setattr(
        bench,
        "resolve_l2_flush_bytes",
        lambda value: pytest.fail("L2 query on dry-run"),
    )
    target = tmp_path / "absent" / "nested" / "result.json"
    result = bench.main(
        ["--dry-run", "--cold-l2", "--warmup", "0", "--json-out", str(target)]
    )
    saved = json.loads(target.read_text())
    assert saved == result
    assert saved["dry_run"] is True
    assert saved["fast_math"] is False
    assert saved["l2_flush_bytes"] == bench._FALLBACK_L2_FLUSH_BYTES
    warm = bench.main(["--dry-run", "--warmup", "0"])
    assert warm["l2_flush_bytes"] == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires assigned SM120 GPU")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("mode", ["none", "rms", "layer"])
@pytest.mark.parametrize(
    "rows,width", [(1, 96), (7, 192), (7, 98), (64, 1536), (256, 2560), (64, 5120)]
)
def test_gpu_matches_reference_inplace_and_broadcast(dtype, mode, rows, width):
    if not mod.is_supported(torch.device("cuda", torch.cuda.current_device())):
        pytest.skip("requires SM120")
    residual, sublayer, gate, bias, weight, norm_bias, scale, shift = _inputs(
        rows=rows, width=width, dtype=dtype, bias_1d=(width != 192)
    )
    if gate.shape[0] > rows or rows % gate.shape[0]:
        gate = gate[:1]
    original_residual = residual.clone()
    values = [
        value.cuda()
        for value in (residual, sublayer, gate, bias, weight, norm_bias, scale, shift)
    ]
    residual, sublayer, gate, bias, weight, norm_bias, scale, shift = values
    if mode == "none":
        weight = norm_bias = scale = shift = None
    kernel = FusedAdaLnGateResidualNormKernel(width, dtype, norm_mode=mode)
    out = None if mode == "none" else torch.empty_like(residual)
    actual_residual, actual_out = kernel(
        residual,
        sublayer,
        gate,
        bias=bias,
        residual_out=residual.view_as(residual),
        weight=weight,
        norm_bias=norm_bias,
        next_scale=scale,
        next_shift=shift,
        out=out,
    )
    expected_residual, expected_out = bench._reference(
        original_residual.cuda(),
        sublayer,
        gate,
        bias=bias,
        norm_mode=mode,
        weight=weight,
        norm_bias=norm_bias,
        next_scale=scale,
        next_shift=shift,
    )
    torch.testing.assert_close(actual_residual, expected_residual, rtol=3e-2, atol=3e-2)
    if mode != "none":
        torch.testing.assert_close(actual_out, expected_out, rtol=3e-2, atol=3e-2)


@pytest.mark.parametrize("fast_math", [False, True])
def test_gpu_layer_shifted_dc_and_broadcast(fast_math):
    if not mod.is_supported():
        pytest.skip("requires SM120")
    kernel = FusedAdaLnGateResidualNormKernel(
        192, torch.float32, norm_mode="layer", use_pdl=False, fast_math=fast_math
    )
    for rows in (0, 1, 7, 64):
        x = torch.full((rows, 192), 1000.0, device="cuda")
        sub = torch.linspace(-0.02, 0.02, 192, device="cuda").repeat(rows, 1)
        gate = torch.ones_like(x)
        if rows > 1:
            gate[0].zero_()
        if rows == 0:
            res_out, y = kernel(x, sub, gate, residual_out=x)
            assert res_out.shape == (0, 192) and y.shape == (0, 192)
            continue
        expected = torch.nn.functional.layer_norm(
            (x + sub * gate).double(), (192,), eps=1e-6
        )
        res_out, y = kernel(x, sub, gate, residual_out=x)
        torch.testing.assert_close(y.double(), expected, atol=1e-4, rtol=1e-4)
        if rows > 1:
            with pytest.raises(ValueError, match="matching rows"):
                kernel(
                    x,
                    sub,
                    gate,
                    next_scale=torch.ones_like(x),
                    next_shift=torch.zeros(1, 192, device="cuda"),
                )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires assigned SM120 GPU")
def test_gpu_zero_gate_raw_nan_signed_zero_and_dynamic_cache():
    if not mod.is_supported():
        pytest.skip("requires SM120")
    kernel = FusedAdaLnGateResidualNormKernel(96, torch.bfloat16, norm_mode="none")
    for rows in (1, 7, 64, 256):
        bits = torch.zeros(rows, 96, dtype=torch.int16, device="cuda")
        bits[:, 0] = torch.tensor(0x7FC1, dtype=torch.int32).to(torch.int16).cuda()
        bits[:, 1] = torch.tensor(0x8000, dtype=torch.int32).to(torch.int16).cuda()
        residual = bits.view(torch.bfloat16)
        sublayer = torch.full_like(residual, float("nan"))
        gate = torch.zeros(1, 96, dtype=torch.bfloat16, device="cuda")
        residual_out, out = kernel(residual, sublayer, gate)
        assert out is None
        assert torch.equal(residual_out.view(torch.int16), bits)
    matching = [
        key
        for key in mod._PROGRAM_CACHE
        if key
        == kernel._key(
            torch.cuda.current_device(), False, False, False, False, vec_width=8
        )
    ]
    assert len(matching) == 1
    residual = torch.zeros(2, 96, dtype=torch.bfloat16, device="cuda")
    sublayer = torch.full_like(residual, float("nan"))
    gate = torch.zeros(1, 96, dtype=torch.bfloat16, device="cuda")
    rms = FusedAdaLnGateResidualNormKernel(96, torch.bfloat16)
    _, out = rms(residual, sublayer, gate)
    assert torch.isfinite(out).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires assigned SM120 GPU")
def test_gpu_pdl_early_release_producer_chain():
    if not mod.is_supported():
        pytest.skip("requires SM120")
    device = torch.device("cuda", torch.cuda.current_device())
    gate = torch.ones(1, 96, device=device)
    with torch.cuda.device(device):
        producer = mod.compile_cute(
            _EarlyReleasePdlProducerKernel(),
            make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
            current_cuda_stream(),
            compile_spec=mod.KernelCompileSpec.from_key(
                "norm.fused_adaln_gate_residual.producer", 1, ()
            ),
        )
        kernel = FusedAdaLnGateResidualNormKernel(
            96, torch.float32, use_pdl=True, device=device
        )
        residual = torch.randn(1, 96, device=device)
        sublayer = torch.ones_like(residual)
        joined = torch.empty_like(residual)
        out = torch.empty_like(residual)

        def chain():
            run_compiled(
                producer,
                (
                    make_ptr(
                        Uint32,
                        gate.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=4,
                    ),
                    current_cuda_stream(),
                ),
            )
            kernel(residual, sublayer, gate, residual_out=joined, out=out)

        gate[0, 0] = -9.0
        chain()
        torch.cuda.synchronize(device)
        torch.testing.assert_close(joined, residual + 1)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            chain()
        replay_stream = torch.cuda.Stream(device=device)
        for _ in range(3):
            gate[0, 0] = -9.0
            residual.normal_()
            replay_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(replay_stream):
                graph.replay()
            replay_stream.synchronize()
            torch.testing.assert_close(joined, residual + 1)
        graph.reset()
