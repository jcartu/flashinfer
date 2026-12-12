# SPDX-License-Identifier: Apache-2.0
"""Offline lowering, metadata and device parity for the fused FP8 writer."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
import re
from threading import Barrier
import weakref
from weakref import WeakValueDictionary

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64
from cutlass.runtime import make_fake_stream
import pytest
import torch

from b12x._lib import compile_plan, compiler, program_cache
from b12x._lib.compile_plan import (
    DeferredCuTeKernel,
    ProgramBundle,
    ProgramKey,
    compile_only_launches,
    observe_programs,
    plan_compilations,
    program_keys,
)
from b12x._lib.intrinsics.memory import ld_global_u32, st_global_u32
from b12x._lib.runtime_control import (
    KernelResolutionFrozenError,
    kernel_resolution_guard,
)
from b12x._lib.source_dependencies import callable_sources, source_dependencies
from b12x._lib.utils.device import current_cuda_stream
from b12x.attention import _fused_qk_norm_rope_fp8_kv_write as op
from b12x.attention._fused_qk_norm_rope_fp8_kv_write_reference import (
    fused_qk_norm_rope_fp8_kv_write_reference as reference,
)
from benchmarks.experimental.b12x import bench_fused_qk_norm_rope_fp8_kv_write as bench

from ..conftest import require_b12x


class _EarlyReleasePdlProducerKernel:
    """Stride-1 PDL producer releasing dependents before finishing stores."""

    def __init__(self, n_words: int) -> None:
        self.n_words = n_words

    @cute.jit
    def __call__(self, src: Int64, dst: Int64, stream: cuda.CUstream):
        self.kernel(src, dst).launch(
            grid=(1, 1, 1),
            block=(128, 1, 1),
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(self, src: Int64, dst: Int64):
        tid = cute.arch.thread_idx()[0]
        cute.arch.griddepcontrol_launch_dependents()
        n_iters = (self.n_words + 127) // 128
        for it in cutlass.range(n_iters, unroll=1):
            idx = tid + Int32(it * 128)
            if idx < Int32(self.n_words):
                off = Int64(idx) * Int64(4)
                st_global_u32(dst + off, ld_global_u32(src + off))


def _inputs(device="cpu", *, d=64, size=16, dtype=torch.bfloat16, dynamic=False, m=5):
    packed = torch.randn((m, 10, d), device=device, dtype=dtype)
    q, k, v = packed.split((6, 2, 2), dim=1)
    angle = torch.randn((8, d // 2), device=device)
    shape = (3, size, 2, d)
    cache = torch.full(shape, 0x35, device=device, dtype=torch.uint8).view(
        torch.float8_e4m3fn
    )
    k_scale = torch.tensor([0.012, 0.027], device=device)
    v_scale = torch.tensor(0.007, device=device)
    if dynamic:
        k_scale = torch.full(shape[:3], -1.0, device=device)
        v_scale = k_scale.clone()
    return dict(
        q=q,
        k=k,
        v=v,
        q_weight=torch.randn(d, device=device),
        k_weight=torch.randn(d, device=device),
        cos_sin_cache=torch.cat((angle.cos(), angle.sin()), dim=1),
        positions=torch.tensor(
            [2, 1, 5, 0, 2**40][:m], device=device, dtype=torch.int64
        ),
        slot_mapping=torch.tensor(
            [size, size - 1, -1, 2**40, 0][:m], device=device, dtype=torch.int64
        ),
        out_q=torch.full_like(q, 7),
        k_cache=cache,
        v_cache=cache.clone(),
        k_scale=k_scale,
        v_scale=v_scale,
    )


@pytest.mark.parametrize("is_neox", [True, False])
@pytest.mark.parametrize("dynamic", [True, False])
def test_known_rotation_page_boundary_and_saturation(is_neox, dynamic):
    args = _inputs(dynamic=dynamic)
    args["cos_sin_cache"].zero_()
    args["cos_sin_cache"][2, 32:] = 1
    args["cos_sin_cache"][1, :32] = 1
    for name in ("q", "k"):
        args[name].fill_(1)
        args[name][0, :, 0] = -1
    args["q_weight"].fill_(2)
    args["k_weight"].fill_(3)
    args["v"].zero_()
    args["v"][0, :, 0] = 100
    if not dynamic:
        args["k_scale"].copy_(torch.tensor([0.125, 0.25]))
    out = reference(**args, eps=3.0, is_neox=is_neox)
    partner = 32 if is_neox else 1
    assert out[0, 0, 0] == out[0, 0, partner] == -1
    assert out[0, 0, partner + (1 if is_neox else 2)] == 1
    assert out[1].eq(1).all() and out[2:4].eq(0).all() and out[4].eq(7).all()
    k = args["k_cache"].float()
    v = args["v_cache"].float()
    expected = torch.tensor([448.0, 448.0] if dynamic else [12.0, 6.0])
    torch.testing.assert_close(k[1, 0, :, partner], -expected)
    torch.testing.assert_close(k[0, -1, :, 0], expected)
    assert v[1, 0, :, 0].eq(448).all() and v[0, -1].eq(0).all()
    untouched = torch.ones((3, 16), dtype=torch.bool)
    untouched[1, 0] = untouched[0, -1] = False
    for name in ("k_cache", "v_cache"):
        assert args[name].view(torch.uint8)[untouched].eq(0x35).all()
    if dynamic:
        assert args["k_scale"][untouched].eq(-1).all()
        assert args["v_scale"][untouched].eq(-1).all()
        torch.testing.assert_close(
            args["k_scale"][1, 0], torch.full((2,), 1.5 / 448), rtol=0, atol=0
        )
        torch.testing.assert_close(
            args["v_scale"][0, -1], torch.full((2,), 1e-6 / 448), rtol=1e-6, atol=0
        )


@pytest.mark.parametrize("m", [0, 1, 5])
def test_packed_projections_and_empty_batch(m):
    args = _inputs(m=m)
    config, _ = op._validate(**args, eps=1e-6, is_neox=True)
    assert config == op.KernelConfig(64, 16)
    before = args["k_cache"].view(torch.uint8).clone()
    reference(**args)
    if m == 0:
        assert torch.equal(args["k_cache"].view(torch.uint8), before)
    with pytest.raises(ValueError, match="CUDA"):
        op.fused_qk_norm_rope_fp8_kv_write(**args)


@pytest.mark.parametrize(
    "bad,match",
    [
        (dict(eps=float("nan")), "eps"),
        (dict(eps=0), "eps"),
        (dict(is_neox=1), "boolean"),
        (dict(k_scale=torch.ones(5, 2)), "k_scale"),
        (dict(v_scale=torch.ones(3, 15, 2)), "v_scale"),
        (dict(k_weight=torch.ones(63)), "k_weight"),
        (dict(positions=torch.zeros(5, dtype=torch.int32)), "positions"),
        (dict(slot_mapping=torch.zeros(4, dtype=torch.int64)), "slot_mapping"),
        (dict(k_cache=torch.empty(3, 32, 2, 64)), "page_size"),
        (dict(q=torch.empty(5, 6, 96, dtype=torch.bfloat16)), "head_dim"),
        (
            dict(out_q=torch.empty(5, 6, 65, dtype=torch.bfloat16)[:, :, 1:]),
            "alignment",
        ),
        (dict(v=torch.empty(5, 2, 128, dtype=torch.bfloat16)[:, :, ::2]), "stride"),
    ],
)
def test_reject_metadata(bad, match):
    with pytest.raises((ValueError, TypeError), match=match):
        op._validate(**(_inputs() | dict(eps=1e-6, is_neox=True) | bad))


@pytest.mark.parametrize(
    "pair", ["internal", "q", "cache", "scale", "metadata", "cross_dtype"]
)
def test_reject_overlapping_views(pair):
    args = _inputs(dynamic=True)
    if pair == "internal":
        cache = args["k_cache"]
        args["k_cache"] = cache[:1].expand_as(cache)
    elif pair == "q":
        args["out_q"] = args["q"]
    elif pair == "cache":
        slab = torch.empty((4, 16, 2, 64), dtype=torch.float8_e4m3fn)
        args.update(k_cache=slab[1:], v_cache=slab[:-1])
    elif pair == "scale":
        args["k_scale"] = args["v_scale"]
    elif pair == "metadata":
        args["positions"] = args["k_scale"].view(torch.int64).flatten()[:5]
    else:
        args["k_weight"] = args["v_cache"].view(torch.float32).flatten()[-64:]
    with pytest.raises(ValueError, match="overlap"):
        op._validate(**args, eps=1e-6, is_neox=True)


@pytest.mark.parametrize("ordinal", [-1, 128, 256, True, 0.0, None])
def test_reject_ordinal_before_device_resolution(ordinal):
    with pytest.raises(ValueError, match="ordinal"):
        op._resolve_program(op.KernelConfig(64, 16), ordinal)


def test_is_supported_rejects_malformed_devices(monkeypatch):
    monkeypatch.setattr(op, "default_is_supported", lambda _dev=None: True)
    assert op.is_supported(None) is True
    assert op.is_supported(0) is True
    assert op.is_supported("cuda:0") is True
    for bad in (True, False, -1, 128, "cpu", "cuda:00", "cuda:256", "cuda:0\n"):
        assert op.is_supported(bad) is False


def test_benchmark_dry_run_modes():
    for mode in ("warm", "cold"):
        res = bench.main(
            [
                "--dry-run",
                "--tokens",
                "8",
                "--q-heads",
                "8",
                "--kv-heads",
                "2",
                "--head-dim",
                "64",
                "--scale-mode",
                "dynamic",
                "--cache-mode",
                mode,
            ]
        )
        assert res["dry_run"] is True
        assert (res["flush_bytes"] > 0) == (mode == "cold")


def test_offline_planning_and_source_identity(monkeypatch, tmp_path):
    # Bind the real compiler's offline target exactly as a compile worker does.
    fake_cache = {}
    monkeypatch.setattr(op, "_CACHE", fake_cache)
    monkeypatch.setattr(op, "_COMPILING", WeakValueDictionary())
    monkeypatch.setattr(program_cache, "_CACHES", weakref.WeakSet())
    monkeypatch.setattr(program_cache, "_MAPPING_CACHES", [(fake_cache, (), op._LOCK)])
    monkeypatch.setattr(compile_plan, "_NATIVE_JITS", set())
    for key in ("_DEVICE_ARCH_KEYS", "_DEVICE_COMPILE_CACHE_CONTEXTS"):
        monkeypatch.setattr(compiler, key, {})
    monkeypatch.setattr(compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", None)
    monkeypatch.setattr(compiler, "_OFFLINE_CUTE_NO_JIT", False)
    compiler._configure_offline_compile_target(0, (12, 0), 128)
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("B12X_COMPILE_DISK_CACHE", "1")
    monkeypatch.delenv("B12X_SM120_CONSUMER_PDL", raising=False)
    cfg = op.KernelConfig(128, 64)
    with plan_compilations() as planned:
        a = op._resolve_program(cfg, 0)
        b = op._resolve_program(cfg, 127, False)
        monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
        c = op._resolve_program(cfg, 0)
        d = op._resolve_program(cfg._replace(dynamic_k=True), 0)
    assert isinstance(a, DeferredCuTeKernel)
    assert program_keys(a) == program_keys(b)
    assert len(planned) == 3
    assert planned == {program_keys(p)[0] for p in (a, c, d)}
    assert len(fake_cache) == 0

    # Under compile_only_launches, SM12x gating still applies and _CACHE stays empty.
    # Disable disk-cache object export after planning so no_jit_engine compiles stay in memory.
    monkeypatch.setenv("B12X_COMPILE_DISK_CACHE", "0")
    monkeypatch.setattr(op, "is_supported", lambda _dev=None: False)
    with compile_only_launches(), pytest.raises(RuntimeError, match="SM120"):
        op._resolve_program(cfg, 0, False)
    monkeypatch.setattr(op, "is_supported", lambda _dev=None: True)
    with compile_only_launches():
        e = op._resolve_program(cfg, 0, False)
    assert e is not None and len(fake_cache) == 0

    root = Path(op.__file__).resolve().parents[1]
    resolver = source_dependencies(root)
    modules = {
        name
        for base in callable_sources(op.FusedQkNormRopeFp8KvWriteKernel, root)
        for name, _ in resolver.closure(*base)
    }
    assert "b12x._lib.intrinsics.memory" in modules
    assert reference.__module__ not in modules


def test_resolution_guards_and_concurrent_misses(monkeypatch):
    cfg = op.KernelConfig(64, 16)
    fake_cache = {}
    monkeypatch.setattr(op, "_CACHE", fake_cache)
    monkeypatch.setattr(op, "_COMPILING", WeakValueDictionary())
    monkeypatch.setattr(op, "load_programs", lambda _prog: None)
    monkeypatch.setattr(op, "is_supported", lambda dev: False)
    with pytest.raises(RuntimeError, match="SM120"):
        op._resolve_program(cfg, 0, True)
    monkeypatch.setattr(op, "is_supported", lambda dev: True)
    with kernel_resolution_guard(), pytest.raises(KernelResolutionFrozenError):
        op._resolve_program(cfg, 0, False)
    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="before capture"):
        op._resolve_program(cfg, 0, False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    # Force different keys to overlap, while requests for the same key race.
    entered = Barrier(2, timeout=5)
    calls = []

    def compile_metadata(config, dev, pdl):
        calls.append((dev, pdl))
        entered.wait()
        return ProgramBundle((ProgramKey("cute", str(pdl)),))

    monkeypatch.setattr(op, "_compile_device", compile_metadata)
    with ThreadPoolExecutor(max_workers=4) as pool:
        programs = list(
            pool.map(
                lambda flag: op._resolve_program(cfg, 0, flag),
                [False, True, False, True],
            )
        )
    assert len(calls) == 2
    assert programs[0] is programs[2] and programs[1] is programs[3]
    assert programs[0] is not programs[1]
    with kernel_resolution_guard(), observe_programs() as seen:
        assert op._resolve_program(cfg, 0, True) is programs[1]
    assert set(seen) == set(program_keys(programs[1]))


@pytest.mark.parametrize(
    "cfg",
    [
        op.KernelConfig(64, 16),
        op.KernelConfig(
            128, 64, fp16=True, fp32_weight=False, is_neox=False, dynamic_k=True
        ),
        op.KernelConfig(256, 16, fp32_weight=False, dynamic_k=True, dynamic_v=True),
    ],
)
@pytest.mark.parametrize("pdl", [False, True])
def test_offline_ptx(tmp_path, cfg, pdl):
    cute.compile(
        op.FusedQkNormRopeFp8KvWriteKernel(cfg, pdl),
        *op._compile_args(cfg, make_fake_stream()),
        no_jit_engine=True,
        options=f"--gpu-arch=sm_120a --keep-ptx --dump-dir={tmp_path}",
    )
    (path,) = tmp_path.glob("*.ptx")
    ptx = path.read_text()
    assert ".target sm_120a" in ptx and ptx.count(".entry ") == 1
    assert "cvt.rn.satfinite.e4m3x2.f32" in ptx and "div.rn.f32" in ptx
    assert "ld.global.nc" not in ptx and "ld.global.b16" not in ptx
    assert "ld.local" not in ptx and "st.local" not in ptx
    if pdl:
        assert ptx.index("griddepcontrol.wait") < ptx.index("ld.global")
        sync = re.search(
            r"bar(?:rier)?\.sync",
            ptx[
                ptx.rindex("st.global") : ptx.index("griddepcontrol.launch_dependents")
            ],
        )
        assert sync is not None
    else:
        assert "griddepcontrol" not in ptx


@pytest.mark.parametrize(
    "d,size,dtype,neox,dynamic,pdl",
    [
        (64, 16, torch.bfloat16, True, False, False),
        (128, 64, torch.float16, False, True, True),
        (256, 64, torch.bfloat16, True, True, False),
        (128, 16, torch.bfloat16, True, False, True),
    ],
)
def test_device_graph_replay(d, size, dtype, neox, dynamic, pdl):
    device = require_b12x()
    args = _inputs(device, d=d, size=size, dtype=dtype, dynamic=dynamic)
    if d == 256:
        for name in ("q_weight", "k_weight"):
            args[name] = args[name].to(dtype)
    wanted = {key: x.clone() for key, x in args.items()}
    run = op.fused_qk_norm_rope_fp8_kv_write
    run(**args, is_neox=neox, use_pdl=pdl)
    reference(**wanted, is_neox=neox)
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            run(**args, is_neox=neox, use_pdl=pdl)
        for update in (False, True):
            if update:
                args["slot_mapping"].copy_(
                    torch.tensor([2 * size, 1, -1, size * 3 - 1, 5], device=device)
                )
                args["positions"].copy_(torch.tensor([3, 4, -1, 7, 1], device=device))
                for name in ("slot_mapping", "positions"):
                    wanted[name].copy_(args[name])
                if not dynamic:
                    for name in ("k_scale", "v_scale"):
                        args[name].mul_(2)
                        wanted[name].copy_(args[name])
                reference(**wanted, is_neox=neox)
            graph.replay()
            torch.testing.assert_close(
                args["out_q"], wanted["out_q"], rtol=0.008, atol=2e-5
            )
            for name in ("k_scale", "v_scale"):
                torch.testing.assert_close(args[name], wanted[name], rtol=2e-6, atol=0)
            torch.testing.assert_close(
                args["v_cache"].view(torch.uint8),
                wanted["v_cache"].view(torch.uint8),
                atol=0,
                rtol=0,
            )
            # Reduction order can move a rotated K across an E4M3 midpoint.
            torch.testing.assert_close(
                args["k_cache"].float(),
                wanted["k_cache"].float(),
                rtol=0.125,
                atol=2**-9,
            )
    finally:
        graph.reset()


def test_device_empty_and_dynamic_token_reuse():
    device = require_b12x()
    run = op.fused_qk_norm_rope_fp8_kv_write
    with kernel_resolution_guard():
        empty = _inputs(device, m=0)
        assert run(**empty) is empty["out_q"]
    run(**_inputs(device, m=1))
    args = _inputs(device, m=5)
    with kernel_resolution_guard():
        out = run(**args)
    assert out is args["out_q"] and out[4].eq(7).all()


def test_device_pdl_producer_consumer_ordering():
    device = require_b12x()
    args = _inputs(device, d=128, size=16, dtype=torch.bfloat16, dynamic=False, m=5)
    args["positions"] = torch.arange(5, device=device, dtype=torch.int64)
    # Use a dedicated contiguous Q buffer so the PDL producer writes Q right before launch.
    q_src = args["q"].contiguous().clone()
    q_dst = torch.full_like(q_src, -77.0)
    args["q"] = q_dst
    wanted = {key: x.clone() for key, x in args.items()}
    wanted["q"] = q_src
    reference(**wanted, is_neox=True)
    # Warm consumer before back-to-back PDL launches.
    op.fused_qk_norm_rope_fp8_kv_write(**(args | {"q": q_src}), use_pdl=True)
    producer = _EarlyReleasePdlProducerKernel(q_src.numel() // 2)
    compiled_prod = compiler.compile(
        producer, Int64(0), Int64(0), current_cuda_stream()
    )
    torch.cuda.synchronize(device)
    for _ in range(5):
        q_dst.fill_(-77.0)
        args["out_q"].fill_(7)
        compiler.run_compiled(
            compiled_prod,
            (Int64(q_src.data_ptr()), Int64(q_dst.data_ptr()), current_cuda_stream()),
        )
        op.fused_qk_norm_rope_fp8_kv_write(**args, use_pdl=True)
        torch.cuda.synchronize(device)
        torch.testing.assert_close(
            args["out_q"], wanted["out_q"], rtol=0.008, atol=2e-5
        )
