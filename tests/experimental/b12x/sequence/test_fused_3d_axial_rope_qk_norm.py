"""CPU contracts and native SM120 checks for fused 3D axial RoPE + QK norm."""

from __future__ import annotations

from contextlib import nullcontext
import functools
import importlib.util
import inspect
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from b12x._lib.compile_plan import ProgramKey, program_keys
from b12x._lib.program_cache import evict_unretained, program_cache_snapshot
from b12x.sequence import _fused_3d_axial_rope_qk_norm as fused

from ..conftest import require_b12x


AXES = ((32, 48, 48), (16, 56, 56))


def _require_sm12x() -> torch.device:
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    if not fused.is_supported(device):
        pytest.skip("SM120/SM121 b12x toolchain support required")
    return device


def _make_early_release_qk_producer(n_q_words: int, n_k_words: int):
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

    class _EarlyReleaseQkProducer:
        def __init__(self, q_words: int, k_words: int):
            self.n_q_words = int(q_words)
            self.n_k_words = int(k_words)

        @cute.jit
        def __call__(self, src_q, dst_q, src_k, dst_k, stream):
            total = max(self.n_q_words, self.n_k_words)
            grid = (total + 255) // 256
            self.kernel(src_q, dst_q, src_k, dst_k).launch(
                grid=(grid, 1, 1), block=(256, 1, 1), stream=stream
            )

        @cute.kernel
        def kernel(self, src_q, dst_q, src_k, dst_k):
            tid, _, _ = cute.arch.thread_idx()
            bid, _, _ = cute.arch.block_idx()
            idx = Int32(bid) * Int32(256) + Int32(tid)
            # Release dependents BEFORE delaying and writing dst_q/dst_k so a
            # consumer missing griddepcontrol_wait() would read stale zeros.
            cute.arch.griddepcontrol_launch_dependents()
            for _ in cutlass.range_constexpr(8):
                _nanosleep_u32(Int32(1_000_000))
            if idx < Int32(self.n_q_words):
                off = Int64(idx) * Int64(4)
                st_global_u32(dst_q.toint() + off, ld_global_u32(src_q.toint() + off))
            if idx < Int32(self.n_k_words):
                off = Int64(idx) * Int64(4)
                st_global_u32(dst_k.toint() + off, ld_global_u32(src_k.toint() + off))

    return _EarlyReleaseQkProducer(n_q_words, n_k_words)


def _tables(axes_dims, *, device="cpu", positions=(7, 11, 13)):
    generator = torch.Generator(device="cpu").manual_seed(17)
    result = []
    for axis, width in enumerate(axes_dims):
        cosine = torch.randn(
            positions[axis], width // 2, generator=generator, dtype=torch.float32
        )
        sine = torch.randn_like(cosine)
        result.extend((cosine.to(device), sine.to(device)))
    return tuple(result)


def _reference(
    x,
    pos_ids,
    tables,
    *,
    weight=None,
    qk_norm=True,
    eps=1e-6,
):
    value = x.float()
    if qk_norm:
        value = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + eps)
        if weight is not None:
            value = value * weight.float()
    result = torch.empty_like(value)
    start = 0
    for axis in range(3):
        cosine, sine = tables[2 * axis : 2 * axis + 2]
        width = 2 * cosine.shape[1]
        positions = pos_ids[..., axis].long()
        cos = cosine[positions].unsqueeze(2)
        sin = sine[positions].unsqueeze(2)
        a = value[..., start : start + width : 2]
        b = value[..., start + 1 : start + width : 2]
        result[..., start : start + width : 2] = a * cos - b * sin
        result[..., start + 1 : start + width : 2] = a * sin + b * cos
        start += width
    return result.to(x.dtype)


def _fake_compile(monkeypatch):
    key = ProgramKey("cute", "test-fused-3d-axial-rope-qk-norm")

    class Raw:
        __b12x_programs__ = (key,)

    raw = Raw()
    compile_mock = Mock(return_value=raw)
    launched = []
    monkeypatch.setattr(fused, "compile_cute", compile_mock)
    monkeypatch.setattr(fused, "make_ptr", lambda *args, **kwargs: object())
    monkeypatch.setattr(fused, "current_cuda_stream", lambda: object())
    monkeypatch.setattr(fused, "run_compiled", lambda raw, args: launched.append(args))
    monkeypatch.setattr(
        fused, "raise_if_kernel_resolution_frozen", lambda *a, **k: None
    )
    monkeypatch.setattr(torch.cuda, "device", lambda *a, **k: nullcontext())
    return key, raw, compile_mock, launched


@pytest.mark.parametrize("axes_dims", AXES)
def test_supported_dit_geometries(axes_dims):
    kernel = fused.Fused3dAxialRopeQkNormKernel(30, 6, axes_dims)
    assert kernel.q_heads == 30
    assert kernel.kv_heads == 6
    assert sum(axes_dims) == 128
    assert not kernel.fast_math


@pytest.mark.parametrize(
    "kwargs",
    [
        {"q_heads": True},
        {"q_heads": 0},
        {"kv_heads": False},
        {"kv_heads": -1},
        {"axes_dims": [32, 48, 48]},
        {"axes_dims": (True, 62, 64)},
        {"axes_dims": (31, 49, 48)},
        {"axes_dims": (16, 56, 54)},
        {"dtype": torch.float64},
        {"eps": float("nan")},
        {"eps": -1e-6},
        {"qk_norm": 1},
        {"weighted": 0},
        {"fast_math": 1},
        {"incoming_pdl": 1},
        {"release_dependents": 0},
    ],
)
def test_constructor_rejects_malformed_static_configuration(kwargs):
    positional = dict(q_heads=30, kv_heads=6, axes_dims=(32, 48, 48))
    positional.update(kwargs)
    axes = positional.pop("axes_dims")
    with pytest.raises((TypeError, ValueError)):
        fused.Fused3dAxialRopeQkNormKernel(
            positional.pop("q_heads"), positional.pop("kv_heads"), axes, **positional
        )


def test_compiler_rejects_bool_dimensions_before_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "device", lambda *a: pytest.fail("CUDA touched"))
    with pytest.raises(ValueError):
        fused.compile_fused_3d_axial_rope_qk_norm(
            True, 6, device=torch.device("cuda", 0)
        )
    with pytest.raises(TypeError):
        fused.compile_fused_3d_axial_rope_qk_norm(30, 6, device=True)


def test_is_supported_delegates_and_contains_device_errors(monkeypatch):
    delegate = Mock(return_value=True)
    monkeypatch.setattr(fused, "default_is_supported", delegate)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    assert fused.is_supported(0)
    for arg in (True, "cuda:1", "cuda:256", "cuda:" + "9" * 5000, 10**100, "cpu"):
        assert not fused.is_supported(arg)
    assert delegate.call_count == 1
    for error in (ValueError("bad device"), torch.AcceleratorError("bad ordinal")):
        delegate.side_effect = error
        assert not fused.is_supported("cuda:0")


def test_dynamic_token_grid_uses_one_cached_program(monkeypatch):
    key, raw, compile_mock, launched = _fake_compile(monkeypatch)
    monkeypatch.setattr(
        fused, "_validate_inputs", lambda *a, **k: torch.device("cuda", 0)
    )
    monkeypatch.setattr(fused, "_validate_aliases", lambda *a: None)
    fused._PROGRAM_CACHE.clear()
    try:
        for batch, sequence in ((1, 1), (2, 3), (1, 2), (0, 4)):
            q = torch.randn(batch, sequence, 4, 128, dtype=torch.bfloat16)
            k = torch.randn(batch, sequence, 2, 128, dtype=torch.bfloat16)
            pos = torch.zeros(batch, sequence, 3, dtype=torch.int32)
            out_q, out_k = fused.run(q, k, pos, *_tables((32, 48, 48)))
            assert out_q.shape == q.shape and out_k.shape == k.shape
        assert compile_mock.call_count == 1
        assert len(fused._PROGRAM_CACHE) == 1
        assert [int(args[-2]) for args in launched] == [1, 6, 2]
        assert program_keys(next(iter(fused._PROGRAM_CACHE.values()))) == (key,)
        assert raw is next(iter(fused._PROGRAM_CACHE.values())).raw
    finally:
        fused._PROGRAM_CACHE.clear()


def test_registered_cache_retains_and_evicts_program(monkeypatch):
    key, _, compile_mock, _ = _fake_compile(monkeypatch)
    fused._PROGRAM_CACHE.clear()
    snapshot = program_cache_snapshot()
    assert any(entries is fused._PROGRAM_CACHE for entries, _ in snapshot.values())
    try:
        compiled = fused.compile_fused_3d_axial_rope_qk_norm(
            30, 6, device=torch.device("cuda", 0)
        )
        assert compiled.__b12x_dependencies__ == (compiled.raw,)
        evict_unretained((key,))
        assert fused._PROGRAM_CACHE
        assert evict_unretained(()) >= 1
        assert not fused._PROGRAM_CACHE
        fused.compile_fused_3d_axial_rope_qk_norm(30, 6, device=torch.device("cuda", 0))
        assert compile_mock.call_count == 2
    finally:
        fused._PROGRAM_CACHE.clear()


def test_frozen_resolution_rejects_only_cold_compile(monkeypatch):
    _key, _, compile_mock, _ = _fake_compile(monkeypatch)
    guard = Mock(side_effect=RuntimeError("frozen"))
    monkeypatch.setattr(fused, "raise_if_kernel_resolution_frozen", guard)
    fused._PROGRAM_CACHE.clear()
    with pytest.raises(RuntimeError, match="frozen"):
        fused.compile_fused_3d_axial_rope_qk_norm(30, 6, device=torch.device("cuda", 0))
    assert compile_mock.call_count == 0
    guard.side_effect = None
    compiled = fused.compile_fused_3d_axial_rope_qk_norm(
        30, 6, device=torch.device("cuda", 0)
    )
    guard.side_effect = RuntimeError("frozen")
    assert (
        fused.compile_fused_3d_axial_rope_qk_norm(30, 6, device=torch.device("cuda", 0))
        is compiled
    )
    fused._PROGRAM_CACHE.clear()


def test_table_validation_and_axis_derivation_on_cpu():
    tables = _tables((16, 56, 56))
    assert fused._validate_tables(tables) == (16, 56, 56)
    bad = list(tables)
    bad[0] = bad[0].half()
    with pytest.raises(ValueError, match="FP32"):
        fused._validate_tables(tuple(bad))
    bad = list(tables)
    bad[1] = bad[1].flatten()
    with pytest.raises(ValueError, match="rank-2"):
        fused._validate_tables(tuple(bad))
    bad = list(tables)
    bad[2] = bad[2][:, :1]
    with pytest.raises(ValueError, match="matching"):
        fused._validate_tables(tuple(bad))


def _alias_inputs():
    q = torch.randn(1, 2, 3, 128)
    k = torch.randn(1, 2, 2, 128)
    pos = torch.zeros(1, 2, 3, dtype=torch.int32)
    tables = _tables((32, 48, 48))
    return q, k, pos, tables


def test_exact_inplace_alias_allowed_and_partial_or_cross_alias_rejected():
    q, k, pos, tables = _alias_inputs()
    fused._validate_aliases(q, k, pos, tables, None, None, q, k)

    storage = torch.empty(q.numel() + 1, dtype=q.dtype)
    source = storage[:-1].view_as(q)
    partial = storage[1:].view_as(q)
    with pytest.raises(ValueError, match="exactly"):
        fused._validate_aliases(source, k, pos, tables, None, None, partial, k)

    q, k, pos, tables = _alias_inputs()
    with pytest.raises(ValueError, match="other inputs"):
        fused._validate_aliases(q, k, pos, tables, None, None, k, q)


def test_empty_axis_table_is_rejected():
    tables = _tables((32, 48, 48), positions=(0, 11, 13))
    with pytest.raises(ValueError, match="matching"):
        fused._validate_tables(tables)


@pytest.mark.parametrize("axes_dims", AXES)
@pytest.mark.parametrize("qk_norm", [False, True])
def test_reference_and_benchmark_unfused_match_cpu(axes_dims, qk_norm):
    bench_path = (
        Path(__file__).resolve().parents[4]
        / "benchmarks"
        / "experimental"
        / "b12x"
        / "bench_fused_3d_axial_rope_qk_norm.py"
    )
    spec = importlib.util.spec_from_file_location(
        "_bench_fused_3d_axial_rope_qk_norm", bench_path
    )
    assert spec is not None and spec.loader is not None
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)

    generator = torch.Generator(device="cpu").manual_seed(31)
    x = torch.randn(2, 5, 4, 128, generator=generator, dtype=torch.bfloat16)
    weight = torch.randn(128, generator=generator, dtype=torch.bfloat16)
    pos = torch.stack(
        [
            torch.randint(0, limit, (2, 5), generator=generator, dtype=torch.int32)
            for limit in (7, 11, 13)
        ],
        dim=-1,
    )
    tables = []
    for axis, dim in enumerate(axes_dims):
        angles = torch.rand((7, 11, 13)[axis], dim // 2, generator=generator) * 6.283185
        tables.extend((angles.cos(), angles.sin()))
    tables = tuple(tables)

    ref = _reference(
        x, pos, tables, weight=weight if qk_norm else None, qk_norm=qk_norm
    )
    out = torch.full_like(x, float("nan"))
    bench._unfused(
        x,
        pos,
        tables,
        weight=weight if qk_norm else None,
        qk_norm=qk_norm,
        eps=1e-6,
        out=out,
    )
    assert torch.isfinite(ref).all()
    assert torch.equal(ref, out)
    if not qk_norm:
        torch.testing.assert_close(
            ref.float().norm(dim=-1), x.float().norm(dim=-1), rtol=2e-2, atol=2e-2
        )


def test_table_validation_rejects_wrong_total_width_and_zero_width_cpu():
    # Wrong total axis width (sum == 96 != 128)
    bad_sum = _tables((32, 32, 32))
    with pytest.raises(ValueError, match="sum to 128"):
        fused._validate_tables(bad_sum)

    # Zero-width table ([7, 0]) must be rejected even if cos/sin shapes match
    zero_pair = torch.empty((7, 0), dtype=torch.float32)
    tables = list(_tables((32, 48, 48)))
    tables[0], tables[1] = zero_pair, zero_pair.clone()
    with pytest.raises(ValueError, match="non-empty"):
        fused._validate_tables(tuple(tables))


def test_zero_row_run_still_validates_geometry_and_tables_cpu(monkeypatch):
    _key, _raw, compile_mock, _launched = _fake_compile(monkeypatch)
    monkeypatch.setattr(fused, "_validate_aliases", lambda *a: None)

    class _FakeCuda(torch.Tensor):
        @property
        def is_cuda(self):
            return True

        @property
        def device(self):
            return torch.device("cuda", 0)

    def _as_cuda(t):
        return torch.Tensor._make_subclass(_FakeCuda, t)

    q0 = _as_cuda(torch.empty((0, 4, 4, 128), dtype=torch.bfloat16))
    k0 = _as_cuda(torch.empty((0, 4, 2, 128), dtype=torch.bfloat16))
    pos0 = _as_cuda(torch.empty((0, 4, 3), dtype=torch.int32))
    good_tables = tuple(_as_cuda(t) for t in _tables((32, 48, 48)))
    bad_sum_tables = tuple(_as_cuda(t) for t in _tables((32, 32, 32)))
    zero_pair = _as_cuda(torch.empty((7, 0), dtype=torch.float32))

    # Wrong total width on rows == 0
    with pytest.raises(ValueError, match="sum to 128"):
        fused.run(q0, k0, pos0, *bad_sum_tables, out_q=q0, out_k=k0)

    # Zero-width table on rows == 0
    bad_zero = (zero_pair, zero_pair, *good_tables[2:])
    with pytest.raises(ValueError, match="non-empty"):
        fused.run(q0, k0, pos0, *bad_zero, out_q=q0, out_k=k0)

    # Zero head count on rows == 0
    q_zero_heads = _as_cuda(torch.empty((0, 4, 0, 128), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="head counts must be positive"):
        fused.run(q_zero_heads, k0, pos0, *good_tables, out_q=q_zero_heads, out_k=k0)

    # Combined head count > 65535 on rows == 0
    q_huge = _as_cuda(torch.empty((0, 1, 65535, 128), dtype=torch.bfloat16))
    k_huge = _as_cuda(torch.empty((0, 1, 1, 128), dtype=torch.bfloat16))
    pos_huge = _as_cuda(torch.empty((0, 1, 3), dtype=torch.int32))
    with pytest.raises(ValueError, match="CUDA grid y limit"):
        fused.run(q_huge, k_huge, pos_huge, *good_tables, out_q=q_huge, out_k=k_huge)

    assert compile_mock.call_count == 0


def test_warm_hit_skips_kernel_init_and_uses_pod_spec_key_cpu(monkeypatch):
    _key, _raw, compile_mock, _ = _fake_compile(monkeypatch)
    init_calls = 0
    orig_init = fused.Fused3dAxialRopeQkNormKernel.__init__

    def _counting_init(self, *args, **kwargs):
        nonlocal init_calls
        init_calls += 1
        return orig_init(self, *args, **kwargs)

    monkeypatch.setattr(fused.Fused3dAxialRopeQkNormKernel, "__init__", _counting_init)
    fused._PROGRAM_CACHE.clear()
    try:
        p0 = fused.compile_fused_3d_axial_rope_qk_norm(
            30, 6, device=torch.device("cuda", 0)
        )
        p1 = fused.compile_fused_3d_axial_rope_qk_norm(
            30, 6, device=torch.device("cuda", 0)
        )
        assert p0 is p1
        assert init_calls == 1
        spec = compile_mock.call_args.kwargs["compile_spec"]
        assert "bfloat16" in repr(spec)
    finally:
        fused._PROGRAM_CACHE.clear()


def test_early_release_qk_producer_ordering_and_compile_sm120_cpu():
    import cuda.bindings.driver as cuda_drv
    import cutlass.cute as cute
    from cutlass import Uint32
    from cutlass.cute.runtime import make_ptr

    prod = _make_early_release_qk_producer(512, 256)
    ksrc = inspect.getsource(type(prod).kernel)
    release_pos = ksrc.index("griddepcontrol_launch_dependents")
    sleep_pos = ksrc.index("_nanosleep_u32")
    store_pos = ksrc.index("st_global_u32")
    assert release_pos < sleep_pos < store_pos

    gmem = cute.AddressSpace.gmem
    compiled = cute.compile(
        prod,
        make_ptr(Uint32, 16, gmem, assumed_align=4),
        make_ptr(Uint32, 16, gmem, assumed_align=4),
        make_ptr(Uint32, 16, gmem, assumed_align=4),
        make_ptr(Uint32, 16, gmem, assumed_align=4),
        cuda_drv.CUstream(0),
        options="--gpu-arch=sm_120a",
    )
    assert compiled is not None


def test_offline_sm120_compile_and_pdl_variants_cpu(monkeypatch):
    import cuda.bindings.driver as cuda_drv
    import cutlass.cute as cute
    from cutlass.base_dsl.compiler import GPUArch

    from b12x._lib.compile_options import resolve_compile_options

    resolved = resolve_compile_options(cute.compile, None, "--gpu-arch=sm_120a")
    assert resolved._compile_options.options[GPUArch].value == "sm_120a"

    orig_compile_cute = fused.compile_cute
    pinned_compile_cute = functools.partial(
        orig_compile_cute, options="--gpu-arch=sm_120a"
    )
    monkeypatch.setattr(fused, "compile_cute", pinned_compile_cute)
    monkeypatch.setattr(fused, "current_cuda_stream", lambda: cuda_drv.CUstream(0))
    monkeypatch.setattr(torch.cuda, "device", lambda *a, **k: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    fused._PROGRAM_CACHE.clear()
    try:
        variants = (
            dict(
                axes_dims=(32, 48, 48),
                dtype=torch.bfloat16,
                qk_norm=True,
                weighted=True,
                incoming_pdl=False,
                release_dependents=False,
            ),
            dict(
                axes_dims=(32, 48, 48),
                dtype=torch.bfloat16,
                qk_norm=True,
                weighted=True,
                incoming_pdl=True,
                release_dependents=True,
            ),
            dict(
                axes_dims=(16, 56, 56),
                dtype=torch.float16,
                qk_norm=True,
                weighted=False,
                incoming_pdl=False,
                release_dependents=True,
            ),
            dict(
                axes_dims=(16, 56, 56),
                dtype=torch.float32,
                qk_norm=False,
                weighted=False,
                incoming_pdl=True,
                release_dependents=False,
            ),
        )
        programs = [
            fused.compile_fused_3d_axial_rope_qk_norm(
                30, 30, device=torch.device("cuda", 0), **cfg
            )
            for cfg in variants
        ]
        assert len(fused._PROGRAM_CACHE) == len(variants)
        assert (
            fused.compile_fused_3d_axial_rope_qk_norm(
                30, 30, device=torch.device("cuda", 0), **variants[0]
            )
            is programs[0]
        )
        assert evict_unretained(()) >= len(variants)
        assert not fused._PROGRAM_CACHE
    finally:
        fused._PROGRAM_CACHE.clear()


@pytest.mark.parametrize(
    "axes_dims,q_heads,kv_heads",
    [((32, 48, 48), 30, 30), ((16, 56, 56), 24, 24), ((16, 56, 56), 32, 8)],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_native_matches_fp32_reference(axes_dims, q_heads, kv_heads, dtype):
    torch.manual_seed(23)
    device = _require_sm12x()
    q = torch.randn(2, 5, q_heads, 128, device=device, dtype=dtype)
    k = torch.randn(2, 5, kv_heads, 128, device=device, dtype=dtype)
    q_weight = torch.randn(128, device=device, dtype=dtype)
    k_weight = torch.randn(128, device=device, dtype=dtype)
    pos = torch.stack(
        [
            torch.randint(0, limit, (2, 5), device=device, dtype=torch.int32)
            for limit in (7, 11, 13)
        ],
        dim=-1,
    )
    tables = _tables(axes_dims, device=device)
    out_q, out_k = fused.run(q, k, pos, *tables, q_weight=q_weight, k_weight=k_weight)
    expected_q = _reference(q, pos, tables, weight=q_weight)
    expected_k = _reference(k, pos, tables, weight=k_weight)
    tolerance = (
        0.02 if dtype == torch.bfloat16 else (0.005 if dtype == torch.float16 else 2e-5)
    )
    torch.testing.assert_close(out_q, expected_q, rtol=tolerance, atol=tolerance)
    torch.testing.assert_close(out_k, expected_k, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("qk_norm", [False, True])
def test_native_inplace_and_changed_graph_inputs(qk_norm):
    device = _require_sm12x()
    q = torch.randn(1, 3, 4, 128, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, 3, 2, 128, device=device, dtype=torch.bfloat16)
    pos = torch.randint(0, 7, (1, 3, 3), device=device, dtype=torch.int32).clamp_max(
        torch.tensor([6, 10, 12], device=device, dtype=torch.int32)
    )
    tables = _tables((32, 48, 48), device=device)
    original_q, original_k = q.clone(), k.clone()
    fused.run(q, k, pos, *tables, out_q=q, out_k=k, qk_norm=qk_norm)
    torch.testing.assert_close(
        q, _reference(original_q, pos, tables, qk_norm=qk_norm), rtol=0.02, atol=0.02
    )
    torch.testing.assert_close(
        k, _reference(original_k, pos, tables, qk_norm=qk_norm), rtol=0.02, atol=0.02
    )

    out_q, out_k = torch.empty_like(q), torch.empty_like(k)
    fused.run(q, k, pos, *tables, out_q=out_q, out_k=out_k, qk_norm=qk_norm)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fused.run(q, k, pos, *tables, out_q=out_q, out_k=out_k, qk_norm=qk_norm)
    q.copy_(torch.randn_like(q))
    k.copy_(torch.randn_like(k))
    pos.copy_(
        torch.randint_like(pos, 0, 7).clamp_max(
            torch.tensor([6, 10, 12], device=device, dtype=torch.int32)
        )
    )
    graph.replay()
    torch.cuda.synchronize(device)
    torch.testing.assert_close(
        out_q, _reference(q, pos, tables, qk_norm=qk_norm), rtol=0.02, atol=0.02
    )
    torch.testing.assert_close(
        out_k, _reference(k, pos, tables, qk_norm=qk_norm), rtol=0.02, atol=0.02
    )
    pos.copy_(torch.tensor([-1, 11, 2**31 - 1], dtype=torch.int32, device=device))
    graph.replay()
    for src, actual in ((q, out_q), (k, out_k)):
        expected = (
            torch.nn.functional.rms_norm(src.float(), (128,), eps=1e-6)
            if qk_norm
            else src
        )
        torch.testing.assert_close(actual, expected.to(src.dtype), rtol=0.02, atol=0.02)
    graph.reset()


@pytest.mark.parametrize(
    "incoming_pdl,release_dependents",
    [(True, False), (False, True), (True, True)],
)
def test_pdl_modes_parity_and_cuda_graph_replay_gpu(incoming_pdl, release_dependents):
    device = _require_sm12x()
    torch.manual_seed(41)
    q = torch.randn(2, 4, 8, 128, device=device, dtype=torch.bfloat16)
    k = torch.randn(2, 4, 4, 128, device=device, dtype=torch.bfloat16)
    qw = torch.randn(128, device=device, dtype=torch.bfloat16)
    kw = torch.randn(128, device=device, dtype=torch.bfloat16)
    pos = torch.stack(
        [
            torch.randint(0, limit, (2, 4), device=device, dtype=torch.int32)
            for limit in (7, 11, 13)
        ],
        dim=-1,
    )
    tables = _tables((32, 48, 48), device=device)
    out_q, out_k = torch.empty_like(q), torch.empty_like(k)

    # Warm compile before graph capture
    fused.run(
        q,
        k,
        pos,
        *tables,
        q_weight=qw,
        k_weight=kw,
        out_q=out_q,
        out_k=out_k,
        incoming_pdl=incoming_pdl,
        release_dependents=release_dependents,
    )
    torch.cuda.synchronize(device)
    torch.testing.assert_close(
        out_q, _reference(q, pos, tables, weight=qw), rtol=0.02, atol=0.02
    )
    torch.testing.assert_close(
        out_k, _reference(k, pos, tables, weight=kw), rtol=0.02, atol=0.02
    )

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fused.run(
            q,
            k,
            pos,
            *tables,
            q_weight=qw,
            k_weight=kw,
            out_q=out_q,
            out_k=out_k,
            incoming_pdl=incoming_pdl,
            release_dependents=release_dependents,
        )
    for rep in range(3):
        q.normal_(0.0, 1.0 + 0.1 * rep)
        k.normal_(0.0, 1.0 + 0.1 * rep)
        out_q.fill_(float("nan"))
        out_k.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize(device)
        torch.testing.assert_close(
            out_q, _reference(q, pos, tables, weight=qw), rtol=0.02, atol=0.02
        )
        torch.testing.assert_close(
            out_k, _reference(k, pos, tables, weight=kw), rtol=0.02, atol=0.02
        )
    graph.reset()


def test_pdl_early_release_producer_chain_gpu():
    import cuda.bindings.driver as cuda_drv
    import cutlass.cute as cute
    from cutlass import Uint32
    from cutlass.cute.runtime import make_ptr

    device = _require_sm12x()
    torch.manual_seed(99)
    src_q = torch.randn(2, 4, 8, 128, device=device, dtype=torch.bfloat16)
    src_k = torch.randn(2, 4, 4, 128, device=device, dtype=torch.bfloat16)
    dst_q = torch.zeros_like(src_q)
    dst_k = torch.zeros_like(src_k)
    qw = torch.randn(128, device=device, dtype=torch.bfloat16)
    kw = torch.randn(128, device=device, dtype=torch.bfloat16)
    pos = torch.stack(
        [
            torch.randint(0, limit, (2, 4), device=device, dtype=torch.int32)
            for limit in (7, 11, 13)
        ],
        dim=-1,
    )
    tables = _tables((32, 48, 48), device=device)
    out_q, out_k = torch.empty_like(src_q), torch.empty_like(src_k)

    prod = _make_early_release_qk_producer(src_q.numel() // 2, src_k.numel() // 2)
    gmem = cute.AddressSpace.gmem
    c_prod = cute.compile(
        prod,
        make_ptr(Uint32, 16, gmem, assumed_align=4),
        make_ptr(Uint32, 16, gmem, assumed_align=4),
        make_ptr(Uint32, 16, gmem, assumed_align=4),
        make_ptr(Uint32, 16, gmem, assumed_align=4),
        cuda_drv.CUstream(0),
    )
    fused.compile_fused_3d_axial_rope_qk_norm(
        8,
        4,
        (32, 48, 48),
        dtype=torch.bfloat16,
        device=device,
        incoming_pdl=True,
        release_dependents=True,
    )

    def _run_chain():
        stream = cuda_drv.CUstream(torch.cuda.current_stream().cuda_stream)
        c_prod(
            make_ptr(Uint32, src_q.data_ptr(), gmem, assumed_align=4),
            make_ptr(Uint32, dst_q.data_ptr(), gmem, assumed_align=4),
            make_ptr(Uint32, src_k.data_ptr(), gmem, assumed_align=4),
            make_ptr(Uint32, dst_k.data_ptr(), gmem, assumed_align=4),
            stream,
        )
        fused.run(
            dst_q,
            dst_k,
            pos,
            *tables,
            q_weight=qw,
            k_weight=kw,
            out_q=out_q,
            out_k=out_k,
            incoming_pdl=True,
            release_dependents=True,
        )

    # Eager early-release PDL chain
    _run_chain()
    torch.cuda.synchronize(device)
    torch.testing.assert_close(
        out_q, _reference(src_q, pos, tables, weight=qw), rtol=0.02, atol=0.02
    )
    torch.testing.assert_close(
        out_k, _reference(src_k, pos, tables, weight=kw), rtol=0.02, atol=0.02
    )

    # Captured CUDA-graph early-release PDL chain across 3 replays
    g_chain = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_chain):
        _run_chain()
    for rep in range(3):
        src_q.normal_(0.0, 1.0 + 0.15 * rep)
        src_k.normal_(0.0, 1.0 + 0.15 * rep)
        dst_q.zero_()
        dst_k.zero_()
        out_q.fill_(float("nan"))
        out_k.fill_(float("nan"))
        g_chain.replay()
        torch.cuda.synchronize(device)
        torch.testing.assert_close(
            out_q, _reference(src_q, pos, tables, weight=qw), rtol=0.02, atol=0.02
        )
        torch.testing.assert_close(
            out_k, _reference(src_k, pos, tables, weight=kw), rtol=0.02, atol=0.02
        )
    g_chain.reset()
