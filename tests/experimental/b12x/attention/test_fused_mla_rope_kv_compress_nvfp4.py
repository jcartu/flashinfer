# SPDX-License-Identifier: Apache-2.0

"""Combined MLA page bytes, host contract, offline codegen and SM12x replay."""

from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
from pathlib import Path
import re
from threading import Barrier

import cutlass.cute as cute
from cutlass.cute.runtime import make_fake_stream
import pytest
import torch

from b12x._lib import compiler
from b12x._lib.compile_plan import DeferredCuTeKernel, plan_compilations, program_keys
from b12x._lib.intrinsics.reference import as_grouped_scale_view, swizzle_block_scale
from b12x._lib.runtime_control import (
    KernelResolutionFrozenError,
    kernel_resolution_guard,
)
from b12x._lib.source_dependencies import callable_sources, source_dependencies
from b12x.attention import _fused_mla_rope_kv_compress_nvfp4 as writer
from b12x.attention._fused_mla_rope_kv_compress_nvfp4_reference import (
    canonical_e2m1,
    fused_mla_rope_kv_compress_nvfp4_reference as reference,
)
from benchmarks.experimental.b12x import bench_fused_mla_rope_kv_compress_nvfp4 as bench
from ..conftest import require_b12x


_CASES = list(product((16, 64), (False, True), (False, True)))
_SENTINEL = 0xA5


def _inputs(page_size=16, mma_sf=False, device="cpu", m=8):
    pages = 128 // page_size + 1
    rows = torch.randn(m, 576, device=device, dtype=torch.bfloat16)
    phase = torch.randn(9, 32, device=device)
    data = torch.full(
        (pages, page_size + 1, 288), _SENTINEL, device=device, dtype=torch.uint8
    )
    if mma_sf:
        storage = torch.full((1, 256, 36), _SENTINEL, device=device, dtype=torch.uint8)
        scales = as_grouped_scale_view(storage, pages * page_size, 576)
    else:
        storage = torch.full(
            (pages, page_size + 1, 36), _SENTINEL, device=device, dtype=torch.uint8
        )
        scales = storage[:, :page_size]
    return dict(
        c_kv=rows[:, :512],
        k_rope=rows[:, 512:],
        weight=torch.randn(512, device=device, dtype=torch.bfloat16),
        cos_sin_cache=torch.cat((phase.cos(), phase.sin()), dim=1),
        positions=torch.arange(m, device=device) % 9,
        slot_mapping=torch.arange(m, device=device),
        out=data[:, :page_size],
        out_sf=scales,
    )


@pytest.mark.parametrize("page_size", [16, 64])
def test_known_latent_and_quarter_turn_bytes(page_size):
    args = _inputs(page_size)
    args["c_kv"].fill_(1)
    weight = args["weight"].zero_()
    # RMS = 2. Each midpoint appears with both signs at an E4M3 scale
    # with an inexact reciprocal. Other blocks saturate, underflow and hit 0x01.
    weight[:16] = (
        torch.tensor(
            [
                6,
                -6,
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
                5,
                -5,
            ]
        )
        * 2.25
    )
    weight[16:32] = 6144
    weight[32:48] = 0.001
    weight[48:64] = 12 * 2**-9
    args["k_rope"][:, ::2] = 6
    args["k_rope"][:, 1::2] = 3
    args["cos_sin_cache"][:2] = torch.eye(2).repeat_interleave(32, dim=1)
    args["positions"] = torch.tensor([0, 1, 0, 1, 0, -1, 9, 2**40])
    cap = args["out"].size(0) * page_size
    args["slot_mapping"] = torch.tensor(
        [page_size, page_size - 1, -1, cap, 2**40, 0, 1, 2]
    )
    expected = torch.full_like(args["out"], _SENTINEL)
    scales = torch.full_like(args["out_sf"], _SENTINEL)
    for page, row, tail in ((1, 0, 0x57), (0, page_size - 1, 0x7D)):
        record = expected[page, row].zero_()
        record[:8] = torch.tensor([0xF7, 0, 0xA2, 0xA2, 0xC4, 0xC4, 0xE6, 0xE6])
        record[8:16] = 0x77
        record[24:32] = 0x77
        record[256:] = tail
        sf = scales[page, row].zero_()
        sf[:4] = torch.tensor([0x39, 0x7E, 0, 1])
        sf[32:] = 0x38
    reference(**args, eps=3.0)
    assert torch.equal(args["out"], expected)
    assert torch.equal(args["out_sf"], scales)


def test_canonical_zero_keeps_nonzero_signs_in_both_nibbles():
    x = torch.tensor([0x80, 0x08, 0x88, 0x89, 0x98, 0xFF], dtype=torch.uint8)
    assert canonical_e2m1(x).tolist() == [0, 0, 0, 9, 0x90, 0xFF]


@pytest.mark.parametrize("page_size", [16, 64])
def test_logical_scale_tiles_match_swizzled_paged_slots(page_size):
    args = _inputs(page_size)
    args["slot_mapping"] = torch.tensor([128, 32, 31, 127, 0, 129, 63, 64])
    mma = _inputs(page_size, True)["out_sf"]
    writer._validate(**(args | {"out_sf": mma}), eps=1e-6)
    reference(**args)
    reference(**(args | {"out_sf": mma}))
    dense = torch.full((256, 36), _SENTINEL, dtype=torch.uint8)
    logical = args["out_sf"].reshape(-1, 36)
    dense[: logical.size(0)] = logical
    physical = mma.permute(5, 2, 4, 0, 1, 3).view(torch.uint8).view(256, 36)
    assert torch.equal(physical, swizzle_block_scale(dense))


@pytest.mark.parametrize("m", [0, 3])
def test_empty_or_fully_padded_batch_does_not_touch_pages(m):
    args = _inputs(m=m)
    args["slot_mapping"].fill_(-1)
    reference(**args)
    assert (args["out"] == _SENTINEL).all()
    assert (args["out_sf"] == _SENTINEL).all()
    with pytest.raises(ValueError, match="CUDA"):
        writer.fused_mla_rope_kv_compress_nvfp4(**args)


@pytest.mark.parametrize(
    "name, change",
    [
        ("c_kv", lambda x: x[:, :-1]),
        ("c_kv", lambda x: x[:1].expand_as(x)),
        ("k_rope", lambda x: x.float()),
        ("k_rope", lambda x: x[:, ::2]),
        ("weight", lambda x: x[:-1]),
        ("weight", lambda x: torch.empty(513, dtype=x.dtype)[1:]),
        ("cos_sin_cache", lambda x: x.t().contiguous().t()),
        ("positions", lambda x: x.int()),
        ("positions", lambda x: torch.empty_like(x, device="meta")),
        ("slot_mapping", lambda x: x[:1].expand_as(x)),
        ("slot_mapping", lambda x: x[:-1]),
        ("out", lambda x: x[:, :, :-1]),
        ("out", lambda x: x[:1].expand_as(x)),
        ("out", lambda x: x[:, :8]),
        ("out_sf", lambda x: x.float()),
        ("out_sf", lambda x: x[:, :, :-1]),
        ("out_sf", lambda x: x[:1].expand_as(x)),
    ],
)
def test_reject_bad_views_before_launch(name, change):
    args = _inputs()
    args[name] = change(args[name])
    with pytest.raises((ValueError, TypeError), match=name):
        writer._validate(**args, eps=1e-6)


@pytest.mark.parametrize(
    "eps", [True, -1, 0.0, 1e-60, 1e50, float("inf"), float("nan")]
)
def test_reject_invalid_rms_epsilon(eps):
    with pytest.raises(ValueError, match="eps"):
        writer._validate(**_inputs(), eps=eps)


def test_reject_mma_wrong_order_and_singleton_stride():
    args = _inputs(mma_sf=True)
    sf = args["out_sf"]
    for invalid in (
        sf.contiguous(),
        sf.transpose(1, 3),
        sf.as_strided(sf.shape, (*sf.stride()[:-1], 1)),
    ):
        with pytest.raises(ValueError, match="canonical MMA"):
            writer._validate(**(args | {"out_sf": invalid}), eps=1e-6)


@pytest.mark.parametrize("output", ["out", "out_sf"])
@pytest.mark.parametrize(
    "source", ["c_kv", "k_rope", "weight", "cos_sin_cache", "positions", "slot_mapping"]
)
def test_partial_byte_alias_with_any_input(output, source):
    args = _inputs(m=2)
    x = args[source]
    target = args[output].contiguous()
    args[output] = target
    args[source] = target.view(-1)[16 : 16 + x.nbytes].view(x.dtype).view(x.shape)
    with pytest.raises(ValueError, match=f"{output} must not overlap {source}"):
        writer._validate(**args, eps=1e-6)


def test_output_alias_checks_byte_intervals_not_storage_identity():
    args = _inputs(mma_sf=True)
    n = args["out"].numel()
    storage = torch.empty(n + 256 * 36, dtype=torch.uint8)
    args["out"] = storage[:n].view_as(args["out"])
    for offset in (n, n - 16):
        args["out_sf"] = as_grouped_scale_view(
            storage[offset : offset + 256 * 36].view(1, -1), 144, 576
        )
        if offset == n:
            writer._validate(**args, eps=1e-6)
            args["k_rope"].fill_(6)
            args["cos_sin_cache"][:, :32] = 1
            args["cos_sin_cache"][:, 32:] = 0
            reference(**args)
            assert (storage[256:288] == 0x77).all()
            assert (storage[n + 8 * 512 : n + 8 * 512 + 4] == 0x38).all()
        else:
            with pytest.raises(ValueError, match="out_sf must not overlap out"):
                writer._validate(**args, eps=1e-6)


@pytest.mark.parametrize("ordinal", [-1, 128, 256, True, 1.0, "0", None])
def test_strict_ordinal_precedes_torch_device_conversion(ordinal):
    with pytest.raises(ValueError, match="device_ordinal"):
        writer.compile_fused_mla_rope_kv_compress_nvfp4(ordinal, 16)


def test_unsupported_target_and_invalid_specialization_fail_closed(monkeypatch):
    monkeypatch.setattr(writer, "is_supported", lambda dev: False)
    compile_writer = writer.compile_fused_mla_rope_kv_compress_nvfp4
    with pytest.raises(RuntimeError, match="SM120"):
        compile_writer(0, 16, use_pdl=True)
    with pytest.raises(ValueError, match="page_size"):
        compile_writer(0, 32)
    with pytest.raises(TypeError, match="use_pdl"):
        compile_writer(0, 16, use_pdl=1)


def test_real_offline_planner_is_rank_invariant_and_separates_programs(monkeypatch):
    # Use the compiler's actual offline target contract, not device or JIT mocks.
    compile_writer = writer.compile_fused_mla_rope_kv_compress_nvfp4
    monkeypatch.setenv("B12X_COMPILE_DISK_CACHE", "1")
    monkeypatch.delenv("B12X_SM120_CONSUMER_PDL", raising=False)
    monkeypatch.setattr(writer, "_PROGRAMS", {})
    keys = []
    for rank in (0, 127):
        with monkeypatch.context() as scope:
            scope.setattr(compiler, "_DEVICE_ARCH_KEYS", {})
            scope.setattr(compiler, "_DEVICE_COMPILE_CACHE_CONTEXTS", {})
            scope.setattr(compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", None)
            scope.setattr(compiler, "_OFFLINE_CUTE_NO_JIT", False)
            compiler._configure_offline_compile_target(rank, (12, 0), 128)
            with plan_compilations() as observed:
                programs = [
                    compile_writer(rank, size, mma_sf=mma, use_pdl=pdl)
                    for size, mma, pdl in _CASES
                ]
                assert all(isinstance(p, DeferredCuTeKernel) for p in programs)
                assert program_keys(compile_writer(rank, 16)) == program_keys(
                    programs[0]
                )
                scope.setenv("B12X_SM120_CONSUMER_PDL", "on")
                assert program_keys(compile_writer(rank, 16)) == program_keys(
                    programs[1]
                )
                assert program_keys(
                    compile_writer(rank, 16, use_pdl=False)
                ) == program_keys(programs[0])
            assert len(observed) == len(_CASES)
            assert observed == set(program_keys(programs))
            keys.append(program_keys(programs))
    assert keys[0] == keys[1]
    assert not writer._PROGRAMS


def test_reference_not_a_compilation_dependency():
    root = Path(writer.__file__).resolve().parents[1]
    kernel = writer.FusedMlaRopeKvCompressNvfp4Kernel(64, True, False)
    roots = callable_sources(kernel, root)
    closure = {
        name
        for module, path in roots
        for name, _ in source_dependencies(root).closure(module, path)
    }
    assert writer.__name__ in closure
    assert "b12x._lib.intrinsics.memory" in closure
    assert reference.__module__ not in closure
    assert not kernel.compile_spec().legacy


def test_concurrent_resolution_serializes_only_identical_keys(monkeypatch):
    # Instrument the host miss boundary with real compile specs, not launches.
    barrier = Barrier(2, timeout=5)
    calls = []

    def describe(dev, page_size, mma_sf, use_pdl):
        calls.append(dev.index)
        barrier.wait()
        return writer.FusedMlaRopeKvCompressNvfp4Kernel(
            page_size, mma_sf, use_pdl
        ).compile_spec()

    monkeypatch.setattr(writer, "_PROGRAMS", {})
    monkeypatch.setattr(writer, "_compile_device", describe)

    def resolve(rank):
        return writer._resolve_program(torch.device("cuda", rank), 16, False, False)

    with ThreadPoolExecutor(max_workers=4) as pool:
        a, b, c, d = pool.map(resolve, [0, 0, 1, 1])
    assert sorted(calls) == [0, 1]
    assert a is b and c is d and a.hash_key == c.hash_key
    with kernel_resolution_guard("capture"):
        assert resolve(0) is a
        with pytest.raises(KernelResolutionFrozenError):
            resolve(2)


@pytest.mark.parametrize("page_size,mma_sf,use_pdl", _CASES)
def test_offline_sm120a_ptx(tmp_path, page_size, mma_sf, use_pdl):
    entry = writer.FusedMlaRopeKvCompressNvfp4Kernel(page_size, mma_sf, use_pdl)
    cute.compile(
        entry,
        *writer._compile_args(make_fake_stream()),
        no_jit_engine=True,
        options=f"--gpu-arch=sm_120a --keep-ptx --dump-dir={tmp_path}",
    )
    (path,) = tmp_path.glob("*.ptx")
    ptx = path.read_text()
    assert ptx.count(".entry ") == 1
    assert ".target sm_120a" in ptx
    assert "ld.global.v4.u32" in ptx and "ld.global.u64" in ptx
    assert "ld.global.nc" not in ptx and "ld.global.b16" not in ptx
    assert "cvt.rn.satfinite.e2m1x2" in ptx and "cvt.rn.satfinite.e4m3x2" in ptx
    assert "div.rn.f32" in ptx and "st.global.u32" in ptx and "st.global.u8" in ptx
    if use_pdl:
        wait = ptx.index("griddepcontrol.wait")
        release = ptx.index("griddepcontrol.launch_dependents")
        assert wait < ptx.index("ld.global")
        assert re.search(r"bar(?:rier)?\.sync", ptx[ptx.rindex("st.global") : release])
    else:
        assert "griddepcontrol" not in ptx


@pytest.mark.parametrize("mode", ["warm", "cold"])
def test_benchmark_dry_run_and_scatter_inputs(capsys, mode):
    bench.main(
        [
            "--dry-run",
            "--m",
            "65",
            "--cache-mode",
            mode,
            "--page-size",
            "64",
            "--mma-sf",
        ]
    )
    description = json.loads(capsys.readouterr().out)
    assert description["cache_mode"] == mode
    if mode == "warm":
        assert description["l2_flush_bytes"] == 0
    else:
        assert description["l2_flush_bytes"] >= 128 << 20
    assert "median_us" not in description
    args = bench.make_inputs(65, 64, True, torch.device("cpu"))
    writer._validate(**args, eps=1e-6)
    reference(**args)
    changed = (args["out"] != 0).any(-1).flatten().nonzero().flatten()
    assert torch.equal(changed, args["slot_mapping"].sort().values)
    bench.check_result(args)
    args["out"][0, 0, 0] ^= 1
    with pytest.raises(AssertionError):
        bench.check_result(args)


@pytest.mark.skipif(torch.version.cuda is None, reason="requires CUDA PyTorch")
@pytest.mark.parametrize("page_size,mma_sf,use_pdl", _CASES)
@torch.no_grad()
def test_sm12x_eager_and_replay(page_size, mma_sf, use_pdl):
    device = require_b12x()
    args = _inputs(page_size, mma_sf, device)
    write = writer.fused_mla_rope_kv_compress_nvfp4
    expected = torch.full_like(args["out"], _SENTINEL)
    expected_sf = torch.full_like(args["out_sf"].view(torch.uint8), _SENTINEL)

    def compare():
        reference(**(args | {"out": expected, "out_sf": expected_sf}))
        assert torch.equal(canonical_e2m1(args["out"]), canonical_e2m1(expected))
        assert torch.equal(args["out_sf"].view(torch.uint8), expected_sf)

    write(**args, use_pdl=use_pdl)
    compare()
    graph = torch.cuda.CUDAGraph()
    try:
        with kernel_resolution_guard("replay"):
            # Changing row count and FP32 epsilon must not require lowering.
            other = _inputs(page_size, mma_sf, device, m=3)
            other_data = torch.full_like(other["out"], _SENTINEL)
            other_scales = torch.full_like(other["out_sf"].view(torch.uint8), _SENTINEL)
            write(**other, eps=3.0, use_pdl=use_pdl)
            reference(**(other | {"out": other_data, "out_sf": other_scales}), eps=3.0)
            assert torch.equal(canonical_e2m1(other["out"]), canonical_e2m1(other_data))
            assert torch.equal(other["out_sf"].view(torch.uint8), other_scales)
            with torch.cuda.graph(graph):
                write(**args, use_pdl=use_pdl)
        for slots in ([127, 128, -1, 2**40, 32, 31, 64, 0], [-1] * 8):
            args["slot_mapping"].copy_(torch.tensor(slots, device=device))
            args["positions"].copy_(
                torch.tensor([4, 0, 1, 2, 3, -1, 9, 2**40], device=device)
            )
            args["k_rope"].neg_()
            args["c_kv"][0].zero_()
            args["weight"].neg_()
            graph.replay()
            compare()
    finally:
        graph.reset()


@pytest.mark.skipif(torch.version.cuda is None, reason="requires CUDA PyTorch")
@torch.no_grad()
def test_cold_capture_rejected_but_empty_write_needs_no_program(monkeypatch):
    device = require_b12x()
    monkeypatch.setattr(writer, "_PROGRAMS", {})
    empty = _inputs(device=device, m=0)
    live = _inputs(device=device)
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            live["positions"].zero_()
            writer.fused_mla_rope_kv_compress_nvfp4(**empty, use_pdl=False)
            with pytest.raises(RuntimeError, match="cache miss during capture"):
                writer.fused_mla_rope_kv_compress_nvfp4(**live, use_pdl=False)
        assert not writer._PROGRAMS
    finally:
        graph.reset()
