# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Paged NVFP4 append: numeric contract, offline lowering and device replay."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import re
from threading import Event
from unittest.mock import patch

import cutlass.cute as cute
from cutlass.cute.runtime import make_fake_stream
import pytest
import torch

from b12x._lib import compiler
from b12x._lib.compile_plan import DeferredCuTeKernel, plan_compilations, program_keys
from b12x._lib.intrinsics.reference import as_grouped_scale_view
from b12x._lib.runtime_control import (
    KernelResolutionFrozenError,
    kernel_resolution_guard,
)
from b12x._lib.source_dependencies import callable_sources, source_dependencies
from b12x.attention import _fused_qk_norm_rope_nvfp4_kv_write as op
from b12x.attention._fused_qk_norm_rope_nvfp4_kv_write_reference import (
    fused_qk_norm_rope_nvfp4_kv_write_reference as reference,
    quantize_block16,
)
from ..conftest import require_b12x

run = op.fused_qk_norm_rope_nvfp4_kv_write
compile_writer = op.compile_fused_qk_norm_rope_nvfp4_kv_write
_OUTPUTS = ("q_out", "k_cache", "v_cache", "k_scales", "v_scales")
_GEOMETRY = dict(num_q_heads=6, num_kv_heads=2, head_dim=128, page_size=16)


def _case(d=128, p=16, dtype=torch.bfloat16, *, mma=False, device="cpu", m=5):
    # Strided Q, K and V projections share storage. The last CTA has two live warps.
    qkv = torch.randn((m, 10, d), dtype=dtype, device=device)
    q, k, v = qkv.split((6, 2, 2), dim=1)
    angles = torch.randn((3 * p, d // 2), device=device)
    pages = 129 // p + 1

    def scales():
        if mma:
            storage = torch.full(
                (2, 256, d // 16), 0x55, dtype=torch.uint8, device=device
            )
            return as_grouped_scale_view(storage, pages * p, d)
        return torch.full(
            (pages, p, 2, d // 16), 0x55, dtype=torch.uint8, device=device
        )

    return dict(
        q=q,
        k=k,
        v=v,
        q_weight=torch.randn(d, device=device, dtype=dtype),
        k_weight=torch.randn(d, device=device, dtype=dtype),
        cos_sin_cache=torch.cat((angles.cos(), angles.sin()), dim=-1),
        positions=torch.arange(m, device=device),
        slot_mapping=torch.arange(m, device=device),
        q_out=torch.full_like(q, -17, memory_format=torch.contiguous_format),
        k_cache=torch.full(
            (pages, p, 2, d // 2), 0x55, dtype=torch.uint8, device=device
        ),
        v_cache=torch.full(
            (pages, p, 2, d // 2), 0x55, dtype=torch.uint8, device=device
        ),
        k_scales=scales(),
        v_scales=scales(),
    )


def _independent_outputs(args):
    return args | {name: args[name].clone() for name in _OUTPUTS}


def _canonical(x):
    # E2M1 has two zero codes. Canonicalize each nibble independently.
    lo, hi = x & 15, x >> 4
    return lo.masked_fill(lo == 8, 0) | (hi.masked_fill(hi == 8, 0) << 4)


def _check(actual, expected):
    torch.testing.assert_close(actual["q_out"], expected["q_out"], atol=2e-3, rtol=8e-3)
    for side in ("k", "v"):
        name = side + "_cache"
        assert torch.equal(_canonical(actual[name]), _canonical(expected[name]))
        name = side + "_scales"
        assert torch.equal(
            actual[name].view(torch.uint8), expected[name].view(torch.uint8)
        )


def test_block16_midpoints_underflow_zero_and_saturation():
    x = torch.tensor(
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
                5,
                -5,
                6,
                -6,
            ],
            [0.0] * 16,
            [2**-10] * 16,
            [-65504.0] * 16,
        ]
    )
    packed, sf = quantize_block16(x)
    assert sf[:, 0].tolist() == [0x38, 0, 1, 0x7E]
    assert _canonical(packed).tolist() == [
        [0, 0xA2, 0xA2, 0xC4, 0xC4, 0xE6, 0xE6, 0xF7],
        [0] * 8,
        [0x11] * 8,
        [0xFF] * 8,
    ]
    assert _canonical(
        torch.tensor([0x81, 0x18, 0x88, 0x89], dtype=torch.uint8)
    ).tolist() == [1, 0x10, 0, 9]


@pytest.mark.parametrize(
    "d,p,dtype",
    [(64, 16, torch.float16), (128, 64, torch.bfloat16), (256, 16, torch.bfloat16)],
)
def test_neox_normalizes_per_head_and_preserves_padding(d, p, dtype):
    args = _case(d, p, dtype)
    args["q"].fill_(3)
    args["q"][:, 1].fill_(-4)
    args["k"].fill_(2)
    args["v"].fill_(-3)
    args["q_weight"].fill_(2)
    args["q_weight"][d // 2 :].fill_(5)
    args["k_weight"].fill_(6)
    args["cos_sin_cache"][:, : d // 2].zero_()
    args["cos_sin_cache"][:, d // 2 :].fill_(1)
    args["positions"] = torch.tensor([0, 1, -1, 3 * p, p - 1])
    args["slot_mapping"] = torch.tensor([p, -1, 2, 3, 2**40])
    out = reference(**args)
    assert out is args["q_out"]
    assert (out[[0, 1, 4], 0, : d // 2] == -5).all()
    assert (out[[0, 1, 4], 1, d // 2 :] == -2).all()
    assert (out[2:4] == -17).all()
    for name, low, high in (
        ("k_cache", 0xFF, 0x77),
        ("v_cache", 0xFF, 0xFF),
        ("k_scales", 0x38, 0x38),
        ("v_scales", 0x30, 0x30),
    ):
        rows = args[name].flatten(0, 1)
        left, right = rows[p].chunk(2, dim=-1)
        assert (left == low).all() and (right == high).all()
        assert (rows[:p] == 0x55).all() and (rows[p + 1 :] == 0x55).all()


@pytest.mark.parametrize("p", [16, 64])
@pytest.mark.parametrize("indexed", [False, True])
def test_table_matches_physical_slots_and_mma_layout(p, indexed):
    args = _case(256, p, torch.float16, mma=True, m=8)
    args["positions"] = torch.tensor(
        [p, 0, p - 1, 2 * p, 1, p + 2, 3, p + 4], dtype=torch.int32
    )
    last = args["k_cache"].shape[0] - 1
    args["slot_mapping"] = torch.tensor([128, p, 2 * p - 1, -1, -1, -1, -1, -1])
    table = _independent_outputs(args)
    table.pop("slot_mapping")
    table["block_tables"] = torch.tensor([[1, last], [-1, last + 1]], dtype=torch.int32)
    ids = torch.tensor([0, 0, 0, 0, 1, 1, -1, 2], dtype=torch.int32)
    if indexed:
        table["batch_indices"] = ids
    else:
        table["block_tables"] = table["block_tables"][ids.clamp(0, 1)]
        table["block_tables"][6:].fill_(-1)
    reference(**args)
    reference(**table)
    _check(table, args)
    # Independently index the MMA axes at the page and 128-row tile boundaries.
    _, scales = quantize_block16(args["v"][:3])
    for token, slot in enumerate((128, p, 2 * p - 1)):
        sf = table["v_scales"][slot % 32, slot // 32 % 4, slot // 128]
        assert torch.equal(
            sf.permute(2, 1, 0).flatten(1).view(torch.uint8), scales[token]
        )
    assert (table["v_scales"][31, 3, 1].view(torch.uint8) == 0x55).all()


@pytest.mark.parametrize("m", [0, 3])
def test_empty_or_all_invalid_has_no_cache_effect(m):
    args = _case(m=m)
    args["slot_mapping"].fill_(-1)
    if not m:
        with kernel_resolution_guard():
            assert run(**args) is args["q_out"]
    else:
        with pytest.raises(ValueError, match="CUDA"):
            run(**args)
    reference(**args)
    for name in _OUTPUTS[1:]:
        assert (args[name] == 0x55).all()


@pytest.mark.parametrize(
    "device", [True, False, -1, 128, 256, "cuda:128", "cuda:256", "cuda:-1", "cpu", 1.0]
)
def test_invalid_devices_never_wrap(device):
    with pytest.raises(ValueError, match="CUDA"):
        compile_writer(**_GEOMETRY, device=device)


@pytest.mark.parametrize(
    "change,match",
    [
        ({"num_q_heads": 3}, "multiple"),
        ({"num_kv_heads": 0}, "multiple"),
        ({"head_dim": 32}, "head_dim"),
        ({"page_size": 32}, "page_size"),
        ({"num_q_heads": 262140}, "grid"),
        ({"dtype": torch.float32}, "BF16"),
        ({"use_pdl": 1}, "use_pdl"),
        ({"position_dtype": torch.float32}, "positions"),
    ],
)
def test_bad_specializations(change, match):
    with pytest.raises((ValueError, TypeError), match=match):
        compile_writer(**(_GEOMETRY | change), device=0)


@pytest.mark.parametrize("mma", [False, True])
def test_rejects_aliases_bad_metadata_and_strides(mma):
    args = _case(mma=mma)
    q, kc = args["q"], args["k_cache"]
    outer = torch.empty(kc.numel() + 16, dtype=torch.uint8)
    overlap = torch.empty(q.numel() + 8, dtype=q.dtype)
    for replacements, msg in [
        (dict(q=overlap[:-8].view_as(q), q_out=overlap[8:].view_as(q)), "overlap"),
        (
            dict(v_cache=outer[16:].view_as(kc), k_cache=outer[:-16].view_as(kc)),
            "overlap",
        ),
        (dict(v_scales=args["k_scales"]), "overlap"),
        (dict(positions=kc.view(torch.int64).flatten()[:5]), "overlap"),
        (dict(k_cache=kc[:1].expand_as(kc)), "contiguous"),
        (dict(v=q[:, :1].expand(-1, 2, -1)), "dense heads"),
        (dict(q=overlap[1 : 1 + q.numel()].view_as(q)), "aligned"),
        (dict(slot_mapping=args["slot_mapping"].int()), "int64"),
        (dict(slot_mapping=None), "either"),
        (dict(block_tables=torch.ones(2, 1)), "either"),
        (
            dict(slot_mapping=None, block_tables=torch.ones(2, 1, dtype=torch.int32)),
            "batch_indices",
        ),
        (dict(cos_sin_cache=args["cos_sin_cache"].half()), "cos_sin_cache"),
        (dict(eps=float("nan")), "eps"),
        (dict(eps=0.0), "eps"),
    ]:
        with pytest.raises(ValueError, match=msg):
            run(**(args | replacements))
    if mma:
        bad = args["k_scales"].transpose(1, 3)
        assert bad.shape == args["k_scales"].shape
        with pytest.raises(ValueError, match="as_grouped_scale_view"):
            run(**(args | {"k_scales": bad}))
        # Reaching device validation proves canonical strided views were accepted.
        with pytest.raises(ValueError, match="CUDA"):
            run(**args)


def test_real_offline_planner(monkeypatch):
    # Bind the same target description the compile pool supplies. Scope its
    # process-wide memo state to this test without substituting any CUDA APIs.
    monkeypatch.setattr(compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", None)
    monkeypatch.setattr(compiler, "_OFFLINE_CUTE_NO_JIT", False)
    monkeypatch.setattr(compiler, "_DEVICE_ARCH_KEYS", {})
    monkeypatch.setattr(compiler, "_DEVICE_COMPILE_CACHE_CONTEXTS", {})
    monkeypatch.setenv("B12X_COMPILE_DISK_CACHE", "1")
    monkeypatch.delenv("B12X_SM120_CONSUMER_PDL", raising=False)
    compiler._configure_offline_compile_target(0, (12, 0), 188)

    def key(ordinal, **kwargs):
        with plan_compilations() as plans:
            program = compile_writer(**(_GEOMETRY | kwargs), device=ordinal)
        assert isinstance(program, DeferredCuTeKernel)
        assert set(program_keys(program)) == plans
        (identity,) = plans
        return identity

    default = key(0)
    assert key("cuda:127", use_pdl=False) == default
    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
    pdl = key(7)
    assert pdl == key(0, use_pdl=True) and pdl != default
    assert key(0, use_pdl=False) == default
    keys = {
        key(0, **change)
        for change in (
            {"mapping": "table"},
            {"mapping": "indexed_table"},
            {"grouped_scales": True},
            {"head_dim": 64},
            {"dtype": torch.float16},
            {"page_size": 64},
            {"position_dtype": torch.int32},
            {"weight_dtype": torch.float32},
        )
    }
    assert len(keys | {default, pdl}) == 10
    with kernel_resolution_guard(), pytest.raises(KernelResolutionFrozenError):
        key(0)


def _offline_cache_checks():
    # Run in a fresh interpreter: the repository's offline compiler worker
    # binds a single target for its lifetime and never creates a CUDA context.
    from b12x._lib.compile_pool import _initialize_worker

    _initialize_worker(
        0,
        (12, 0),
        "offline",
        "test target",
        188,
        101376,
        102400,
        multiprocessing.Array("q", (0, 0)),
    )
    os.environ["B12X_COMPILE_DISK_CACHE"] = "1"
    kw = dict(**_GEOMETRY, device=0, use_pdl=False)
    with plan_compilations() as planned:
        deferred = compile_writer(**kw)
    assert isinstance(deferred, DeferredCuTeKernel)
    os.environ["B12X_COMPILE_DISK_CACHE"] = "0"
    entered, release = Event(), Event()
    original = op._compile_device
    calls = []

    def tracked(config, stream):
        calls.append(config.head_dim)
        if config.head_dim == 128:
            entered.set()
            assert release.wait(30)
        return original(config, stream)

    # Pause one cold resolution, not the compiler. A second shape must finish
    # while the first is paused, and a duplicate must share its executable.
    with patch.object(op, "_compile_device", tracked), ThreadPoolExecutor(3) as pool:
        first = pool.submit(compile_writer, **kw)
        try:
            assert entered.wait(10)
            duplicate = pool.submit(compile_writer, **kw)
            other = pool.submit(compile_writer, **(kw | {"head_dim": 64}))
            assert set(program_keys(other.result(timeout=25))).isdisjoint(planned)
        finally:
            release.set()
        program = first.result()
        assert program is duplicate.result()
        assert not isinstance(program, DeferredCuTeKernel)
        assert set(program_keys(program)) == planned
        assert calls == [128, 64]
    os.environ["B12X_COMPILE_DISK_CACHE"] = "1"
    with plan_compilations() as warm_plan:
        assert isinstance(compile_writer(**kw), DeferredCuTeKernel)
    assert warm_plan == planned
    with kernel_resolution_guard():
        assert compile_writer(**kw) is program
        with pytest.raises(KernelResolutionFrozenError):
            compile_writer(**(kw | {"head_dim": 256}))
    assert not torch.cuda.is_initialized()


def test_offline_concurrent_cache_misses(tmp_path, monkeypatch):
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        pool.apply(_offline_cache_checks)


@pytest.mark.parametrize("mode,size", [("warm", 0), ("cold", 128 << 20)])
def test_benchmark_dry_run(mode, size, capsys):
    from benchmarks.experimental.b12x import (
        bench_fused_qk_norm_rope_nvfp4_kv_write as bench,
    )

    bench.main(["--dry-run", "--cache-mode", mode, "--num-tokens", "3"])
    report = json.loads(capsys.readouterr().out)
    assert report["cache_mode"] == mode and report["flush_bytes"] == size
    assert not any(key.endswith("_us") for key in report)
    args = _case()
    reference(**args)
    actual = _independent_outputs(args)
    actual["k_cache"][0, 0, 0, 0] ^= 1
    with pytest.raises(AssertionError):
        bench._check(actual, args)


def test_compile_dependency_boundary():
    root = Path(op.__file__).resolve().parents[1]
    roots = callable_sources(op.FusedQkNormRopeNvfp4KvWriteKernel, root)
    sources = source_dependencies(root)
    closure = {
        name for module, path in roots for name, _ in sources.closure(module, path)
    }
    assert "b12x._lib.intrinsics.memory" in closure
    assert reference.__module__ not in closure


def _offline_config(d, dtype, pdl):
    return op._Config(
        num_q_heads=6,
        num_kv_heads=2,
        head_dim=d,
        page_size=64 if dtype == torch.float16 else 16,
        bf16=dtype == torch.bfloat16,
        fp32_weights=pdl,
        positions_i64=not pdl,
        mapping={64: "slots", 128: "table", 256: "indexed_table"}[d],
        grouped_scales=dtype == torch.float16,
        use_pdl=pdl,
    )


def _compile_ptx(config, directory):
    assert not config.compile_spec().legacy
    cute.compile(
        op.FusedQkNormRopeNvfp4KvWriteKernel(config),
        *op._compile_args(config, make_fake_stream()),
        no_jit_engine=True,
        options=f"--gpu-arch=sm_120a --keep-ptx --dump-dir={directory}",
    )
    (path,) = directory.glob("*.ptx")
    text = path.read_text()
    assert ".target sm_120a" in text and text.count(".entry ") == 1
    for instruction in (
        "cvt.rn.satfinite.e2m1x2.f32",
        "cvt.rn.satfinite.e4m3x2.f32",
        "div.rn.f32",
        "st.global.u8",
        "shfl.sync.bfly",
    ):
        assert instruction in text
    assert "ld.global.nc" not in text and "ld.global.b16" not in text
    if config.use_pdl:
        wait = text.index("griddepcontrol.wait")
        release = text.index("griddepcontrol.launch_dependents")
        assert wait < text.index("ld.global")
        last_store = text.rindex("st.global")
        assert last_store < release and re.search(
            r"bar(?:rier)?\.sync", text[last_store:release]
        )
    else:
        assert "griddepcontrol." not in text
    return path


@pytest.mark.parametrize("d", [64, 128, 256])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("use_pdl", [False, True])
def test_offline_sm120a(tmp_path, d, dtype, use_pdl):
    _compile_ptx(_offline_config(d, dtype, use_pdl), tmp_path)


@pytest.mark.parametrize("d,p", [(64, 16), (128, 64), (256, 16)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("use_pdl", [False, True])
def test_device_replay_changed_pages_positions_and_slots(d, p, dtype, use_pdl):
    device = require_b12x()
    args = _case(d, p, dtype, device=device, mma=use_pdl)
    if use_pdl:
        args["q_weight"] = args["q_weight"].float()
        args["k_weight"] = args["k_weight"].float()
        args["positions"] = args["positions"].int()
    if d != 64:
        args.pop("slot_mapping")
        args["block_tables"] = torch.tensor(
            [[0, 1], [1, 0]], dtype=torch.int32, device=device
        )
        if d == 256:
            args["batch_indices"] = torch.zeros(5, dtype=torch.int32, device=device)
        else:
            args["block_tables"] = args["block_tables"][:1]
    # Include a whole zero block and signed near-zero codes alongside live data.
    args["v"][0, :, :16].zero_()
    args["v"][1, :, :16].fill_(-(2**-10))
    expected = _independent_outputs(args)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(stream):
            run(**args, use_pdl=use_pdl)
            reference(**expected)
            _check(args, expected)
            with torch.cuda.graph(graph, stream=stream):
                run(**args, use_pdl=use_pdl)
            for step in range(2):
                args["q"].neg_()
                args["k"].neg_()
                args["positions"].copy_(
                    torch.tensor([p, p - 1, 2, -1, 3 * p], device=device)
                )
                if d == 64:
                    args["slot_mapping"].copy_(
                        torch.tensor([128 + step, -1, 2**40, 3, 4], device=device)
                    )
                else:
                    args["block_tables"][0, 1] = 128 // p - step
                    if d == 256:
                        args["batch_indices"][2] = 1
                graph.replay()
                reference(**expected)
                _check(args, expected)
        stream.synchronize()
    finally:
        graph.reset()


def test_device_capture_miss_and_dynamic_reuse():
    device = require_b12x()
    op.clear_caches()
    args = _case(device=device)
    graph = torch.cuda.CUDAGraph()
    try:
        with pytest.raises(RuntimeError, match="cache miss"), torch.cuda.graph(graph):
            run(**args)
    finally:
        graph.reset()
    run(**args)
    larger = _case(device=device, m=13)
    expected = _independent_outputs(larger)
    with kernel_resolution_guard():
        run(**larger)
    reference(**expected)
    _check(larger, expected)
