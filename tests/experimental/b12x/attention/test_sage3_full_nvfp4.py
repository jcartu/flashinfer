# SPDX-License-Identifier: Apache-2.0
"""Behavioral and offline lowering tests for bidirectional NVFP4 attention."""

from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import re
from threading import Barrier

import cutlass.cute as cute
from cutlass.cute.runtime import make_fake_stream
import pytest
import torch

from b12x._lib import compiler
from b12x._lib.compile_plan import DeferredCuTeKernel, plan_compilations, program_keys
from b12x._lib.source_dependencies import callable_sources, source_dependencies
from b12x.attention import sage3_full_nvfp4 as op
from b12x.attention.sage3_full_nvfp4._reference import _e2m1, _roundtrip, reference


_MMA = "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3"


def compile_ptx(d, masked, pdl, tmp_path):
    kernel = op.FusedSage3FullNvfp4DiffusionAttnKernel(d, masked, pdl)
    args = op._arguments((16,) * 5, 2, 3, 67, 129, make_fake_stream())
    cute.compile(
        kernel,
        *args,
        no_jit_engine=True,
        options=f"--gpu-arch=sm_120a --keep-ptx --dump-dir={tmp_path}",
    )
    (path,) = tmp_path.rglob("*.ptx")
    ptx = path.read_text()
    assert ".target sm_120a" in ptx and ptx.count(".entry ") == 1
    # QK consumes D/64 atoms per n8 key stripe. PV consumes one atom per
    # n8 output stripe, after softmax and fresh E2M1 probability packing.
    before, after = ptx.split("ex2.approx", 1)
    assert before.count(_MMA) == 8 * (d // 64)
    assert after.count(_MMA) == d // 8
    assert after.index("cvt.rn.satfinite.e2m1x2") < after.index(_MMA)
    assert "ld.global.v4.u32" in before and "ld.global.u32" in before
    assert ("ld.global.u8" in ptx) == masked
    assert "ld.global.nc" not in ptx and "ld.global.b16" not in ptx
    assert not re.search(r"\.local\b", ptx)
    if pdl:
        assert ptx.index("griddepcontrol.wait") < ptx.index("ld.global")
        tail = ptx[ptx.rindex("st.global") :]
        assert re.search(
            r"bar(?:rier)?\.sync[^;]*;.*griddepcontrol.launch_dependents", tail, re.S
        )
    else:
        assert "griddepcontrol" not in ptx
    return path


@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("pdl", [False, True])
def test_offline_ptx(d, masked, pdl, tmp_path):
    compile_ptx(d, masked, pdl, tmp_path)


def test_kernel_sources():
    root = Path(op.__file__).resolve().parents[2]
    roots = callable_sources(
        op.FusedSage3FullNvfp4DiffusionAttnKernel(64, True, False), root
    )
    deps = source_dependencies(root)
    names = {name for item in roots for name, _ in deps.closure(*item)}
    assert {
        "b12x._lib.intrinsics.mma",
        "b12x._lib.intrinsics.memory",
        "b12x._lib.intrinsics.quantization",
    } <= names
    assert op.__name__ + "._reference" not in names


@pytest.fixture
def offline_target(monkeypatch):
    # Bind the real offline compiler context without leaving the test process
    # pinned to this target for other (possibly CUDA) test modules.
    for name in ("_DEVICE_ARCH_KEYS", "_DEVICE_COMPILE_CACHE_CONTEXTS"):
        monkeypatch.setattr(compiler, name, {})
    monkeypatch.setattr(compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", None)
    monkeypatch.setattr(compiler, "_OFFLINE_CUTE_NO_JIT", False)
    monkeypatch.setenv("B12X_COMPILE_DISK_CACHE", "1")
    monkeypatch.delenv("B12X_SM120_CONSUMER_PDL", raising=False)
    compiler._configure_offline_compile_target(0, (12, 0), 128)


def test_planning_reuse_and_specialization(offline_target, monkeypatch):
    original = op._CACHE.copy()
    with plan_compilations() as planned:
        a = op.compile(64, device=0)
        b = op.compile(64, device=127, use_pdl=False)
        assert isinstance(a, DeferredCuTeKernel)
        assert program_keys(a) == program_keys(b)
        monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
        c = op.compile(64, device=0)
        assert program_keys(c) != program_keys(a)
        assert program_keys(c) == program_keys(op.compile(64, device=0, use_pdl=True))
        op.compile(128, device=0)
        op.compile(64, device=0, masked=True)
    assert len(planned) == 4
    assert op._CACHE == original


def test_dynamic_shapes_and_empty_planning(offline_target):
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode(), plan_compilations() as captured:
        for m, n in ((0, 3), (17, 131), (64, 64)):
            q = torch.empty((1, 2, m, 128), dtype=torch.bfloat16, device="cuda:0")
            k = torch.empty((1, 2, n, 128), dtype=q.dtype, device=q.device)
            out = torch.empty_like(q)
            assert op.run(q, k, k, out=out) is out
            assert len(captured) == int(m != 0)
        with pytest.raises(ValueError, match="overlaps"):
            op.run(q, k, k, out=q)


def test_concurrent_planners(offline_target):
    barrier = Barrier(2, timeout=15)

    def plan(ordinal):
        with plan_compilations() as captured:
            barrier.wait()
            a = op.compile(128, device=ordinal, masked=True)
            assert set(program_keys(a)) == captured
            return captured

    with ThreadPoolExecutor(2) as pool:
        left, right = pool.map(plan, (0, 1))
    assert left == right and len(left) == 1


@pytest.mark.parametrize("device", [-1, 128, 256, True, 1.0, "cuda:1"])
def test_device_bounds(device):
    with pytest.raises(ValueError, match="ordinal"):
        op.compile(64, device=device)


def test_bad_policy_and_shape(offline_target, monkeypatch):
    with plan_compilations() as planned:
        with pytest.raises(ValueError, match="head_dim"):
            op.compile(96, device=0)
        with pytest.raises(TypeError, match="use_pdl"):
            op.compile(64, device=0, use_pdl=1)
        monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "maybe")
        with pytest.raises(ValueError, match="PDL"):
            op.compile(64, device=0)
    assert not planned


def test_input_contract():
    q = torch.zeros((1, 2, 5, 64), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="CUDA"):
        op.run(q, q, q)
    with pytest.raises(ValueError, match="key_valid"):
        op._validate(q, q, q, torch.ones(5, dtype=torch.bool), None)
    with pytest.raises(TypeError, match="key_valid"):
        op._validate(q, q, q, torch.ones(1, 5), None)
    with pytest.raises(ValueError, match="contiguous"):
        op._validate(q, q, q, None, torch.empty_like(q[:, :1]).expand_as(q))
    with pytest.raises(ValueError, match="shapes"):
        op._validate(q, q, q[:, :, :-1], None, None)
    with pytest.raises(TypeError, match="dtype"):
        op._validate(q, q.float(), q, None, None)
    with pytest.raises(ValueError, match="aligned"):
        op._validate(
            q, q, q, None, torch.empty(q.numel() + 1, dtype=q.dtype)[1:].view_as(q)
        )


@pytest.mark.parametrize("index", range(4))
def test_output_intersections(index):
    storage = torch.zeros(1024, dtype=torch.bfloat16)
    out = storage[128:384].view(1, 1, 4, 64)
    args = [torch.empty_like(out) for _ in range(3)] + [
        torch.ones((1, 4), dtype=torch.bool)
    ]
    args[index] = (
        storage[:256].view_as(out)
        if index < 3
        else storage.view(torch.bool)[254:258].view(1, 4)
    )
    with pytest.raises(ValueError, match="overlaps"):
        op._validate(*args, out)
    assert op._validate(*args, storage[384:640].view_as(out)) == (1, 1, 4, 4, 64)


def test_rounding_and_block_axes():
    ties = torch.tensor([0.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 8.0])
    codes = _e2m1(torch.cat((ties, -ties)))
    codes[codes == 8] = 0
    assert codes.tolist() == [
        0,
        0,
        2,
        2,
        4,
        4,
        6,
        6,
        7,
        0,
        0,
        10,
        10,
        12,
        12,
        14,
        14,
        15,
    ]
    blocks = torch.zeros(3, 16)
    blocks[0, :3] = torch.tensor([6.0, -1.25, 0.25])
    blocks[1, :3] = torch.tensor([0.75, -0.25, 0.125])
    actual = _roundtrip(blocks.flatten()).view_as(blocks)
    blocks[0, 1:3] = torch.tensor([-1.0, 0.0])
    torch.testing.assert_close(actual, blocks, atol=0, rtol=0)


@pytest.mark.parametrize("d", [64, 128])
def test_odd_tail_online_rescale_and_poison(d):
    q = torch.zeros(2, 2, 17, d, dtype=torch.bfloat16)
    k = torch.full((2, 2, 131, d), torch.nan, dtype=q.dtype)
    v = torch.full_like(k, torch.nan)
    valid = torch.zeros(2, 131, dtype=torch.bool)
    valid[0, [65, 130]] = True
    q[..., 0] = 6
    k[0, :, [65, 130]] = 0
    k[0, :, 130, 0] = 6
    v[0, :, 65] = 6
    v[0, :, 130] = -6
    result = reference(q, k, v, key_valid=valid)
    ratio = math.exp(36 * d**-0.5)
    expected = torch.zeros_like(result)
    expected[0] = 6 * (1 - ratio) / (1 + ratio)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    assert torch.count_nonzero(reference(q, k[:, :, :0], v[:, :, :0])) == 0


def test_probability_rounding_and_unquantized_denominator():
    # Two different logits in one block. The second probability rounds to
    # 3/6, but its contribution to the denominator must stay exp(-0.75).
    q = torch.zeros(1, 1, 1, 64, dtype=torch.bfloat16)
    k = torch.zeros(1, 1, 2, 64, dtype=q.dtype)
    v = torch.zeros_like(k)
    q[..., 0] = 6
    k[..., 1, :2] = torch.tensor([-1.0, 6.0])
    v[..., 1, :] = 6
    actual = reference(q, k, v)
    expected = torch.full_like(q, 3 / (1 + math.exp(-0.75)))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.fixture
def gpu():
    from ..conftest import require_b12x

    return require_b12x()


@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("masked,pdl", [(False, False), (True, True), (True, False)])
@torch.no_grad()
def test_gpu_odd_tails_and_replay(gpu, d, masked, pdl):
    q = torch.randn(2, 3, 67, d, device=gpu, dtype=torch.bfloat16)
    k = torch.randn(2, 3, 131, d, device=gpu, dtype=q.dtype)
    v = torch.randn_like(k)
    mask = None
    if masked:
        mask = torch.zeros((2, 131), device=gpu, dtype=torch.bool)
        mask[0, 64::3] = True
        k.masked_fill_(~mask[:, None, :, None], torch.nan)
        v.masked_fill_(~mask[:, None, :, None], torch.nan)
    out = torch.empty_like(q)

    def launch():
        assert op.run(q, k, v, key_valid=mask, out=out, use_pdl=pdl) is out

    def check():
        ref = reference(q, k, v, key_valid=mask)
        assert torch.isfinite(out).all()
        if masked:
            assert torch.count_nonzero(out[1]) == 0
        torch.testing.assert_close(out.float(), ref.float(), atol=0.015625, rtol=0.02)

    launch()
    check()
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            launch()
        q.normal_()
        if masked:
            mask[0, 64:128] = False
        graph.replay()
        check()
    finally:
        graph.reset()
    warm = op._CACHE.copy()
    small = op.run(
        q[:1, :1, :7],
        k[:1, :1, :9],
        v[:1, :1, :9],
        key_valid=None if mask is None else mask[:1, :9],
        use_pdl=pdl,
    )
    assert op._CACHE == warm
    torch.testing.assert_close(
        small,
        reference(
            q[:1, :1, :7],
            k[:1, :1, :9],
            v[:1, :1, :9],
            key_valid=None if mask is None else mask[:1, :9],
        ),
        atol=0.015625,
        rtol=0.02,
    )


@torch.no_grad()
def test_gpu_cold_capture_empty_and_racing_misses(gpu, monkeypatch):
    monkeypatch.setattr(op, "_CACHE", {})
    q = torch.ones((1, 1, 17, 64), device=gpu, dtype=torch.bfloat16)
    out = torch.empty_like(q)
    empty = q[:, :, :0]
    assert op.run(empty, q, q, out=empty) is empty
    assert not op._CACHE
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph), pytest.raises(RuntimeError, match="warm up"):
            op.run(q, q, q, out=out, use_pdl=False)
    finally:
        graph.reset()
    barrier = Barrier(2, timeout=20)
    compile_device = op._compile_device

    def concurrent_compile(*args):
        barrier.wait()
        return compile_device(*args)

    monkeypatch.setattr(op, "_compile_device", concurrent_compile)
    with ThreadPoolExecutor(2) as pool:
        left, right = pool.map(
            lambda _: op.compile(64, device=q.device.index, use_pdl=False), range(2)
        )
    assert left is right
    assert torch.count_nonzero(op.run(q, empty, empty, use_pdl=False)) == 0
