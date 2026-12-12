# SPDX-License-Identifier: Apache-2.0
"""Gated NVFP4: byte contracts, real offline lowering and SM12x graph replay."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from itertools import combinations, product
from pathlib import Path
import re
from threading import Barrier

import cutlass.cute as cute
import pytest
import torch
import torch.nn.functional as F

from b12x._lib import compiler
from b12x._lib.compile_plan import (
    CompiledCuTeProgram,
    DeferredCuTeKernel,
    observe_programs,
    plan_compilations,
    program_keys,
)
from b12x._lib.intrinsics.reference import quantize_grouped_nvfp4_torch
from b12x._lib.runtime_control import (
    KernelResolutionFrozenError,
    kernel_resolution_guard,
)
from b12x._lib.source_dependencies import source_dependencies
from b12x.quantization import _fused_swiglu_quant_nvfp4 as op
from b12x.quantization._fused_swiglu_quant_nvfp4_reference import (
    canonicalize_e2m1,
    fused_swiglu_quant_nvfp4_reference as reference,
)

from ..conftest import require_b12x


def _assert_bytes(actual, expected):
    packed, sf = actual
    ref, ref_sf = expected
    torch.testing.assert_close(
        canonicalize_e2m1(packed), canonicalize_e2m1(ref), rtol=0, atol=0
    )
    torch.testing.assert_close(
        sf.view(torch.uint8), ref_sf.view(torch.uint8), rtol=0, atol=0
    )


def test_signed_zero_comparison_preserves_every_other_code():
    raw = torch.arange(256, dtype=torch.uint8)
    expected = [
        ((i >> 4 if i >> 4 != 8 else 0) << 4) | (i % 16 if i % 16 != 8 else 0)
        for i in range(256)
    ]
    assert canonicalize_e2m1(raw).tolist() == expected


@pytest.mark.parametrize("activation", ["swiglu", "geglu"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_ties_underflow_saturation_and_zero_scale(activation, dtype):
    # Both gates round to 32 exactly. The first group has unit block scale.
    up = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0], dtype=dtype)
    ties = torch.cat((up, -up)).reshape(1, 16)
    maxima = torch.tensor([0, 6 * 2**-10, 6 * 2**-9, 6.375, 7.125, 6144], dtype=dtype)
    values = torch.cat((ties, maxima[:, None].expand(-1, 16)))
    x = torch.cat((torch.full_like(values, 32), values * 0.03125), dim=1)
    packed, sf = reference(
        x, torch.tensor(1.0), activation=activation, sf_layout="linear"
    )
    assert packed[0].tolist() == [0x20, 0x42, 0x64, 0x76, 0xA0, 0xCA, 0xEC, 0xFE]
    assert sf.view(torch.uint8).flatten().tolist() == [56, 0, 0, 1, 56, 58, 126]
    assert not packed[1:3].any()
    assert (packed[-1] == 0x77).all()
    zero, zero_sf = reference(x, torch.zeros(1), activation=activation)
    assert not zero.any() and not zero_sf.view(torch.uint8).any()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("activation", ["swiglu", "geglu"])
def test_layouts_against_grouped_quantizer(dtype, activation):
    m, n = 131, 80
    gate, up = torch.randn(2, m, n, dtype=dtype)
    scale = torch.tensor([3.25])
    y = F.silu(gate) if activation == "swiglu" else F.gelu(gate, approximate="tanh")
    packed, sf = quantize_grouped_nvfp4_torch((y * up)[None], torch.tensor([m]), scale)
    split = torch.cat((gate, up), dim=1)
    interleaved = torch.stack((gate, up), dim=-1).flatten(1)
    mma = reference(split, scale, activation=activation)
    _assert_bytes(mma, (packed[..., 0], sf))
    linear = reference(
        interleaved,
        scale,
        activation=activation,
        input_layout="interleaved",
        sf_layout="linear",
    )
    padded = mma[1].view(torch.uint8).permute(5, 2, 1, 0, 4, 3).reshape(256, 8)
    assert not padded[m:].any() and not padded[:, n // 16 :].any()
    _assert_bytes(linear, (mma[0], padded[:m, : n // 16]))
    wrong = reference(interleaved, scale, activation=activation)
    assert not torch.equal(mma[0], wrong[0])


@pytest.mark.parametrize("layout", ["mma", "linear"])
@pytest.mark.parametrize("m,n", [(0, 16), (1, 16), (128, 64), (129, 1040)])
def test_buffer_contract(m, n, layout):
    x = torch.empty((m, 2 * n), dtype=torch.bfloat16)
    scale = torch.ones(1)
    out, sf = op.allocate_outputs(m, n, sf_layout=layout, device="cpu")
    assert op._validate_tensors(x, scale, out, sf, layout) == (m, n // 16)
    with pytest.raises(ValueError, match="CUDA"):
        op.fused_swiglu_quant_nvfp4(x, scale, out=out, out_sf=sf, sf_layout=layout)
    if layout == "mma":
        bad_stride = sf.as_strided(sf.shape, (*sf.stride()[:-1], 1))
        # A one-atom MMA view can already be contiguous. Transpose two
        # equal-size physical axes to corrupt strides without changing shape.
        for bad in (bad_stride, sf.transpose(1, 3), sf.permute(5, 2, 4, 0, 1, 3)):
            with pytest.raises(ValueError, match="canonical"):
                op._validate_tensors(x, scale, out, bad, layout)


def test_empty_cuda_metadata_needs_no_program():
    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

    mode = FakeTensorMode()
    out, sf = op.allocate_outputs(0, 80, device="meta")
    operands = (
        torch.empty(0, 160, device="meta", dtype=torch.float16),
        torch.empty((), device="meta"),
        out,
        sf,
    )
    x, scale, out, sf = (FakeTensor(mode, t, torch.device("cuda:0")) for t in operands)
    with kernel_resolution_guard(), plan_compilations() as planned:
        op.fused_swiglu_quant_nvfp4(x, scale, out=out, out_sf=sf)
    assert not planned and out.shape == (0, 40) and sf.numel() == 0


@pytest.mark.parametrize("lhs,rhs", tuple(combinations(range(4), 2)))
def test_overlapping_byte_ranges(lhs, rhs):
    buf = torch.empty(4096, dtype=torch.uint8)

    def tensors(offsets):
        a, b, c, d = offsets
        return (
            buf[a : a + 256].view(torch.float16).view(2, 64),
            buf[b : b + 4].view(torch.float32),
            buf[c : c + 32].view(2, 16),
            buf[d : d + 512]
            .view(torch.float8_e4m3fn)
            .view(1, 1, 1, 32, 4, 4)
            .permute(3, 4, 1, 5, 2, 0),
        )

    offsets = [0, 256, 260, 292]
    assert op._validate_tensors(*tensors(offsets), "mma") == (2, 2)
    # Overlap by exactly four bytes, including within the padded scale storage.
    offsets = [0, 1024, 2048, 3072]
    offsets[rhs] = offsets[lhs] + (256, 4, 32)[lhs] - 4
    with pytest.raises(ValueError, match="overlap"):
        op._validate_tensors(*tensors(offsets), "mma")


def test_invalid_operands_and_launch_limits():
    x = torch.zeros(2, 64, dtype=torch.float16)
    scale = torch.ones(())
    out, sf = op.allocate_outputs(2, 32, sf_layout="linear", device="cpu")
    for i, bad, reason in (
        (0, x.flatten(), "shape"),
        (0, x[:, :-1], "shape"),
        (0, x[:, :48], "multiple"),
        (0, x.t().contiguous().t(), "contiguous"),
        (0, torch.zeros(129, dtype=x.dtype)[1:].view_as(x), "aligned"),
        (1, torch.ones(2), "global_scale"),
        (1, scale.half(), "global_scale"),
        (1, scale.to("meta"), "must be on"),
        (2, out[:, :-1], "out"),
        (2, out.int(), "out"),
        (2, torch.empty(33, dtype=torch.uint8)[1:].view_as(out), "aligned"),
        (3, sf[:, :1], "out_sf"),
        (3, sf.float(), "out_sf"),
        (3, sf.t(), "contiguous"),
    ):
        operands = [x, scale, out, sf]
        operands[i] = bad
        with pytest.raises(ValueError, match=reason):
            op.fused_swiglu_quant_nvfp4(
                *operands[:2], out=operands[2], out_sf=operands[3], sf_layout="linear"
            )
    for m, n in ((-1, 16), (1, 0), (1, 17), (2**31, 16), (2**30, 2048), (1, 2**35)):
        with pytest.raises(ValueError, match="multiple|Int32"):
            op.allocate_outputs(m, n, device="meta")
    assert op._geometry(65536, 65536, "mma") == (4096, 512, 1024)


def test_bad_compile_arguments():
    for device in (
        True,
        -1,
        128,
        256,
        1.5,
        "cpu",
        "cuda:-1",
        "cuda:128",
        "cuda:256",
        torch.device("cpu"),
    ):
        with pytest.raises(ValueError, match="ordinal"):
            op.compile_fused_swiglu_quant_nvfp4(device=device)
    for arg, value in (
        ("dtype", torch.float32),
        ("activation", "relu"),
        ("input_layout", "packed"),
        ("sf_layout", "flat"),
        ("use_pdl", 1),
    ):
        with pytest.raises((ValueError, TypeError), match=arg):
            op.compile_fused_swiglu_quant_nvfp4(**{arg: value})


@pytest.fixture
def offline_target(monkeypatch):
    # Bind the normal compiler's architecture metadata without a CUDA context.
    monkeypatch.setattr(compiler, "_DEVICE_ARCH_KEYS", {})
    monkeypatch.setattr(compiler, "_DEVICE_COMPILE_CACHE_CONTEXTS", {})
    monkeypatch.setattr(compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", None)
    monkeypatch.setattr(compiler, "_OFFLINE_CUTE_NO_JIT", False)
    monkeypatch.setattr(op, "_CACHE", {})
    monkeypatch.setenv("B12X_COMPILE_DISK_CACHE", "1")
    monkeypatch.delenv("B12X_SM120_CONSUMER_PDL", raising=False)
    compiler._configure_offline_compile_target(0, (12, 0), 128)


def _plan(**kwargs):
    with plan_compilations() as planned:
        deferred = op.compile_fused_swiglu_quant_nvfp4(**kwargs)
    assert isinstance(deferred, DeferredCuTeKernel)
    (key,) = program_keys(deferred)
    assert planned == {key}
    return key


def test_real_offline_planning_and_specializations(offline_target, monkeypatch):
    default = _plan()
    assert default == _plan(device=0, use_pdl=False) == _plan(device="cuda:127")
    alternate = _plan(device=torch.device("cuda:0"), use_pdl=True)
    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
    assert alternate == _plan() and default == _plan(use_pdl=False)
    variants = {
        default,
        alternate,
        _plan(activation="geglu"),
        _plan(dtype=torch.float16),
        _plan(input_layout="interleaved"),
        _plan(sf_layout="linear"),
    }
    assert len(variants) == 6
    assert not op._CACHE
    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "invalid")
    with pytest.raises(ValueError, match="toggle"):
        _plan()
    assert _plan(use_pdl=False) == default
    resolver = source_dependencies(Path(op.__file__).resolve().parents[1])
    roots = resolver.callable_sources(op.FusedSwiGluQuantNvfp4Kernel)
    deps = {name for root in roots for name, _ in resolver.closure(*root)}
    assert "b12x._lib.intrinsics.memory" in deps
    assert reference.__module__ not in deps


def test_cold_capture_unsupported_and_freeze_guards(monkeypatch):
    monkeypatch.setattr(op, "_CACHE", {})
    monkeypatch.setattr(op, "is_supported", lambda dev: False)
    with pytest.raises(RuntimeError, match="SM120"):
        op.compile_fused_swiglu_quant_nvfp4(device=0, use_pdl=True)
    monkeypatch.setattr(op, "is_supported", lambda dev: True)
    monkeypatch.setattr(torch.cuda, "device", lambda dev: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="CUDA Graph capture"):
        op.compile_fused_swiglu_quant_nvfp4(device=0, use_pdl=False)
    with kernel_resolution_guard(), pytest.raises(KernelResolutionFrozenError):
        op.compile_fused_swiglu_quant_nvfp4(device=0, use_pdl=False)
    assert not op._CACHE


def _lower(kernel, tmp_path):
    return cute.compile(
        kernel,
        *kernel.arguments(0, 0, 0, 0, 129, 65, cute.runtime.make_fake_stream()),
        no_jit_engine=True,
        options=f"--gpu-arch=sm_120a --keep-ptx --dump-dir={tmp_path}",
    )


def test_concurrent_publication_and_warm_planning(
    offline_target, monkeypatch, tmp_path
):
    key = _plan()
    kernel = op.FusedSwiGluQuantNvfp4Kernel(True, False, False, True, False)
    artifact = _lower(kernel, tmp_path)
    rendezvous = Barrier(2, timeout=5)

    def competing_load(dev, variant):
        # Simulate two completed loads of the same real offline artifact. A
        # global lock around lowering prevents both threads reaching this point.
        rendezvous.wait()
        return CompiledCuTeProgram(artifact, key)

    def resolve(_):
        return op.compile_fused_swiglu_quant_nvfp4(device=0, use_pdl=False)

    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=2) as pool:
        patch.setattr(op, "_compile_device", competing_load)
        left, right = pool.map(resolve, range(2))
    assert left is right
    with kernel_resolution_guard(), observe_programs() as observed:
        assert resolve(0) is left
    assert observed == {key}
    assert _plan(device=0) == key
    assert resolve(0) is left


@pytest.mark.parametrize("pdl", [False, True])
@pytest.mark.parametrize(
    "bf16,geglu,interleaved,mma",
    [
        (True, False, False, True),
        (True, True, True, False),
        (False, True, False, True),
        (False, False, True, False),
    ],
)
def test_offline_sm120a_ptx(tmp_path, bf16, geglu, interleaved, mma, pdl):
    kernel = op.FusedSwiGluQuantNvfp4Kernel(bf16, geglu, interleaved, mma, pdl)
    _lower(kernel, tmp_path)
    (file,) = tmp_path.glob("*.ptx")
    ptx = file.read_text()
    assert ".target sm_120a" in ptx and ptx.count(".entry ") == 1
    assert "ld.global.v4.u32" in ptx and "ld.global.f32" in ptx
    assert "ld.global.nc" not in ptx and "ld.global.b16" not in ptx
    assert "cvt.rn.satfinite.e2m1x2.f32" in ptx and "cvt.rn.satfinite.e4m3x2.f32" in ptx
    assert "div.rn.f32" in ptx and "st.global.u32" in ptx
    if pdl:
        wait = ptx.index("griddepcontrol.wait")
        release = ptx.index("griddepcontrol.launch_dependents")
        assert wait < ptx.index("ld.global") and wait < ptx.index("st.global")
        assert re.search(r"bar(?:rier)?\.sync", ptx[ptx.rindex("st.global") : release])
    else:
        assert "griddepcontrol." not in ptx


@pytest.mark.parametrize(
    "dtype,activation,input_layout,sf_layout",
    tuple(
        product(
            [torch.bfloat16, torch.float16],
            ["swiglu", "geglu"],
            ["split", "interleaved"],
            ["linear", "mma"],
        )
    ),
)
def test_sm12x_dynamic_shapes_and_replay(dtype, activation, input_layout, sf_layout):
    device = require_b12x()
    options = dict(
        activation=activation, input_layout=input_layout, sf_layout=sf_layout
    )
    use_pdl = input_layout == "interleaved"
    program = op.compile_fused_swiglu_quant_nvfp4(
        dtype=dtype, device=device, use_pdl=use_pdl, **options
    )
    scale = torch.ones((), device=device)
    for m, n in ((0, 16), (1, 16), (128, 64), (129, 1040)):
        x = torch.randn(m, n * 2, dtype=dtype, device=device)
        out, sf = op.allocate_outputs(m, n, sf_layout=sf_layout, device=device)

        def run():
            op.fused_swiglu_quant_nvfp4(
                x, scale, out=out, out_sf=sf, use_pdl=use_pdl, **options
            )

        sf.view(torch.uint8).fill_(255)
        with kernel_resolution_guard(), observe_programs() as observed:
            run()
        assert observed == (set(program_keys(program)) if m else set())
        _assert_bytes((out, sf), reference(x, scale, **options))
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            run()
        for multiplier in (0.0, 0.03125, 3.25, 1024.0):
            scale.fill_(multiplier)
            x.neg_()
            sf.view(torch.uint8).fill_(255)
            out.fill_(255)
            graph.replay()
            _assert_bytes((out, sf), reference(x, scale, **options))
    finally:
        graph.reset()
