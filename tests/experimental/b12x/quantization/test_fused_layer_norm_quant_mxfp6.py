# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU and SM120 GPU tests for ``FusedLayerNormQuantMxfp6Kernel``."""

from __future__ import annotations

import importlib.util
import json
import warnings
from pathlib import Path
import sys
from unittest import mock

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
import pytest
import torch

from b12x._lib import compile_plan, program_cache
from b12x._lib.fp6 import (
    FLOAT6_E3M2_MAX,
    _decode_fp6_e3m2,
    unpack_fp6_packed_tensor,
)
from b12x._lib.intrinsics.memory import st_global_u32
from b12x._lib.source_dependencies import callable_sources
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr
from b12x.quantization import _fused_layer_norm_quant_mxfp6 as mod
from b12x.quantization._fused_layer_norm_quant_mxfp6 import (
    FusedLayerNormQuantMxfp6Kernel,
    MXFP6_BLOCK_SIZE,
    clear_caches,
    compile_fused_layer_norm_quant_mxfp6,
    fused_layer_norm_quant_mxfp6,
    is_supported,
    mxfp6_packed_cols,
    mxfp6_scale_nbytes,
    mxfp6_scale_shape,
)
from b12x.quantization._fused_layer_norm_quant_mxfp6_reference import (
    _quantize_e3m2_rne_codes,
    dequantize_mxfp6_reference,
    fused_layer_norm_quant_mxfp6_reference,
)

_REPO_ROOT = Path(__file__).resolve().parents[4]
_B12X_ROOT = _REPO_ROOT / "flashinfer" / "experimental" / "b12x"
_BENCH_PATH = (
    _REPO_ROOT
    / "benchmarks"
    / "experimental"
    / "b12x"
    / "bench_fused_layer_norm_quant_mxfp6.py"
)


def _load_bench_module():
    spec = importlib.util.spec_from_file_location(
        "_bench_fused_layer_norm_quant_mxfp6_test", _BENCH_PATH
    )
    assert spec is not None and spec.loader is not None
    bench_mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = bench_mod
    spec.loader.exec_module(bench_mod)
    return bench_mod


@dsl_user_op
def _nanosleep_u32(ns: Uint32, *, loc=None, ip=None) -> None:
    """Issue PTX nanosleep.u32 for PDL early-release ordering verification."""
    llvm.inline_asm(
        T.i32(),
        [Uint32(ns).ir_value(loc=loc, ip=ip)],
        "nanosleep.u32 $1;\nmov.u32 $0, 0;",
        "=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _producer_word(idx: Int32, seed: Uint32) -> Uint32:
    lo = Uint32(0x3F00) + Uint32(idx) + seed
    return lo | ((lo + Uint32(0x8000)) << Uint32(16))


def test_producer_writes_distinct_finite_bf16_values():
    words = [int(_producer_word(Int32(i), Uint32(13))) for i in range(256)]
    values = torch.tensor(words, dtype=torch.int64).to(torch.int32).view(torch.bfloat16)
    assert torch.isfinite(values).all()
    assert values.float().unique().numel() == 512


class _EarlyReleasePdlProducerKernel:
    """Module-level PDL producer that releases dependents before delayed stores.

    Releases dependents first, sleeps for several milliseconds in <=1 ms
    increments, then writes distinct per-element BF16 pairs into ``out_ptr``.
    A consumer missing ``griddepcontrol_wait()`` reads poisoned memory instead.
    """

    def __init__(self, *, num_u32: int, sleep_iters: int = 4) -> None:
        self.num_u32 = int(num_u32)
        self.sleep_iters = int(sleep_iters)
        self.threads = 128

    @cute.kernel
    def kernel(
        self,
        out_ptr: cute.Pointer,
        seed_u32: Uint32,
        num_u32: Int32,
    ) -> None:
        bid_u, _, _ = cute.arch.block_idx()
        tid_u, _, _ = cute.arch.thread_idx()
        idx = Int32(bid_u) * Int32(self.threads) + Int32(tid_u)

        # Release dependent consumer BEFORE sleeping and writing global memory.
        cute.arch.griddepcontrol_launch_dependents()
        for _ in cutlass.range_constexpr(self.sleep_iters):
            _nanosleep_u32(Uint32(800_000))

        if idx < num_u32:
            packed = _producer_word(idx, seed_u32)
            st_global_u32(Int64(out_ptr.toint()) + Int64(idx) * Int64(4), packed)

    @cute.jit
    def __call__(
        self,
        out_ptr: cute.Pointer,
        seed_u32: Uint32,
        num_u32: Int32,
        stream: cuda.CUstream,
    ) -> None:
        grid_x = (self.num_u32 + self.threads - 1) // self.threads
        self.kernel(out_ptr, seed_u32, num_u32).launch(
            grid=(grid_x, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=True,
        )


# =============================================================================
# CPU Tests (run on both CPU-only and SM120 GPU hosts)
# =============================================================================


def test_reference_excluded_from_kernel_callable_sources() -> None:
    """Reference leaf module must not appear in kernel callable_sources or __all__."""
    sources = callable_sources(FusedLayerNormQuantMxfp6Kernel, _B12X_ROOT)
    rel_paths = {Path(item[0]).name for item in sources}
    assert "_fused_layer_norm_quant_mxfp6_reference.py" not in rel_paths
    assert "fused_layer_norm_quant_mxfp6_reference" not in mod.__all__
    assert "dequantize_mxfp6_reference" not in mod.__all__


def test_mxfp6_geometry_and_strict_validation() -> None:
    """Verify packed column count, linear/swizzled scale shapes, and strict int/bool checks."""
    for n in (32, 96, 160, 768, 1536, 2560, 3072, 3840, 4096, 5120, 7168, 8192):
        assert mxfp6_packed_cols(n) == (n // 4) * 3
        assert mxfp6_scale_shape(0, n, scale_layout="linear") == (0, n // 32)
        assert mxfp6_scale_shape(1, n, scale_layout="linear") == (1, n // 32)
        m_pad, k_pad = mxfp6_scale_shape(1, n, scale_layout="swizzled")
        assert m_pad == 128
        assert k_pad == ((n // 32 + 3) // 4) * 4
        assert mxfp6_scale_nbytes(1, n, scale_layout="swizzled") == m_pad * k_pad

    with pytest.raises(TypeError):
        mxfp6_packed_cols(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        mxfp6_packed_cols(16)
    with pytest.raises(ValueError):
        mxfp6_scale_shape(-1, 32)
    with pytest.raises(ValueError):
        mxfp6_scale_shape(4, 32, scale_layout="invalid")


def test_is_supported_malformed_and_mocked_devices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """is_supported must return False cleanly on malformed/out-of-range devices."""
    for bad in (
        True,
        False,
        -1,
        128,
        256,
        "cpu",
        "cuda:256",
        "cuda:-1",
        "cuda:01",
        "cuda:0\n",
        "cuda:abc",
        object(),
    ):
        assert is_supported(bad) is False  # type: ignore[arg-type]

    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: False)
        mp.setattr(torch.cuda, "device_count", lambda: 0)
        mp.setattr(mod, "default_is_supported", lambda dev=None: False)
        assert is_supported("cuda:0") is False
        assert is_supported(0) is False
        assert is_supported(None) is False

    with monkeypatch.context() as mp:
        seen: list[torch.device] = []
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setattr(torch.cuda, "device_count", lambda: 2)
        mp.setattr(torch.cuda, "current_device", lambda: 0)

        def _fake_default(dev=None):
            seen.append(dev)
            return True

        mp.setattr(mod, "default_is_supported", _fake_default)
        assert is_supported("cuda:1") is True
        assert seen == [torch.device("cuda", 1)]
        assert is_supported("cuda:2") is False


def test_use_pdl_default_and_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """use_pdl=None delegates to sm120_consumer_pdl_enabled with default=False."""
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: False)
        mp.setattr(torch.cuda, "device_count", lambda: 0)
        mp.delenv("B12X_SM120_CONSUMER_PDL", raising=False)
        mp.delenv("B12X_FUSED_LAYER_NORM_QUANT_MXFP6_PDL", raising=False)
        mp.setattr("b12x._lib.utils.pdl.get_sm_version", lambda dev=None: 120)
        assert mod._resolve_use_pdl(None, torch.device("cuda", 0)) is False
        mp.setenv("B12X_FUSED_LAYER_NORM_QUANT_MXFP6_PDL", "1")
        assert mod._resolve_use_pdl(None, torch.device("cuda", 0)) is True
        assert mod._resolve_use_pdl(False, torch.device("cuda", 0)) is False
        assert mod._resolve_use_pdl(True, torch.device("cuda", 0)) is True


def test_reference_e3m2_rne_midpoints_and_roundtrip() -> None:
    """Verify E3M2 round-to-even midpoints, 4-in-3 packing, swizzled padding, and DC stability."""
    # Exact midpoints in E3M2: 5.5 -> 6.0, 2.25 -> 2.0, -5.5 -> -6.0, 40.0 -> 28.0
    test_vals = torch.tensor(
        [0.0, 5.5, -5.5, 2.25, -2.25, 28.0, 40.0, -40.0], dtype=torch.float32
    )
    codes = _quantize_e3m2_rne_codes(test_vals)
    decoded = [_decode_fp6_e3m2(int(c)) for c in codes.tolist()]
    assert decoded == [0.0, 6.0, -6.0, 2.0, -2.0, 28.0, 28.0, -28.0]

    # Zero-row early return
    x0 = torch.empty((0, 64), dtype=torch.bfloat16)
    q0, sf0 = fused_layer_norm_quant_mxfp6_reference(x0, scale_layout="swizzled")
    assert q0.shape == (0, 48)
    assert sf0.shape == (0, 4)
    assert dequantize_mxfp6_reference(q0, sf0, scale_layout="swizzled").shape == (0, 64)

    # Large DC offset + residual perturbation + affine + AdaLN broadcast
    gen = torch.Generator().manual_seed(42)
    b, s, n = 2, 3, 96
    m = b * s
    x = torch.full((m, n), 1000.0, dtype=torch.bfloat16)
    res = torch.randn((m, n), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    w = torch.randn((n,), generator=gen, dtype=torch.bfloat16)
    bias = torch.randn((n,), generator=gen, dtype=torch.bfloat16)
    shift = torch.randn((b, n), generator=gen, dtype=torch.bfloat16)
    scale = torch.randn((b, n), generator=gen, dtype=torch.bfloat16) * 0.25

    q_lin, sf_lin, res_out = fused_layer_norm_quant_mxfp6_reference(
        x,
        residual=res,
        return_residual_out=True,
        weight=w,
        bias=bias,
        shift=shift,
        scale=scale,
        scale_layout="linear",
    )
    q_swz, sf_swz = fused_layer_norm_quant_mxfp6_reference(
        x,
        residual=res,
        weight=w,
        bias=bias,
        shift=shift,
        scale=scale,
        scale_layout="swizzled",
    )
    assert q_lin.shape == (m, mxfp6_packed_cols(n))
    assert torch.equal(q_lin, q_swz)
    assert sf_lin.shape == (m, n // MXFP6_BLOCK_SIZE)
    assert sf_swz.shape == (128, 4)
    assert torch.equal(res_out, (x.float() + res.float()).to(torch.bfloat16))

    # Verify swizzled physical layout and zero padding bytes
    sf_flat = sf_swz.reshape(-1)
    used_offsets: set[int] = set()
    k_tiles = ((n // 32) + 3) // 4
    for r in range(m):
        for blk in range(n // 32):
            off = (
                (((r // 128) * k_tiles + blk // 4) * 32 + (r % 32)) * 4
                + ((r % 128) // 32)
            ) * 4 + (blk % 4)
            used_offsets.add(off)
            assert int(sf_flat[off]) == int(sf_lin[r, blk])
    for off in range(sf_flat.numel()):
        if off not in used_offsets:
            assert int(sf_flat[off]) == 0

    deq_lin = dequantize_mxfp6_reference(q_lin, sf_lin, scale_layout="linear")
    deq_swz = dequantize_mxfp6_reference(q_swz, sf_swz, scale_layout="swizzled")
    assert torch.equal(deq_lin, deq_swz)

    # Constant row -> zero-block ue8m0 == 0
    x_const = torch.full((4, 64), 7.5, dtype=torch.bfloat16)
    q_c, sf_c = fused_layer_norm_quant_mxfp6_reference(x_const, scale_layout="linear")
    assert torch.all(sf_c == 0)
    assert torch.all(unpack_fp6_packed_tensor(q_c, 64) == 0)


def test_deferred_compile_plan_and_compile_only_launches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both plan_compilations() and compile_only_launches() bypass cache and load_programs."""
    for mode_name, ctx_factory in (
        ("plan_compilations", compile_plan.plan_compilations),
        ("compile_only_launches", compile_plan.compile_only_launches),
    ):
        with monkeypatch.context() as mp:
            clear_caches()
            load_calls: list[object] = []
            retained: list[object] = []
            compile_calls: list[object] = []

            class _FakeDeviceCtx:
                def __init__(self, dev=None):
                    self.dev = dev

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

            supported_flag = mode_name == "compile_only_launches"
            mp.setattr(torch.cuda, "is_available", lambda: supported_flag)
            mp.setattr(torch.cuda, "device_count", lambda: 1 if supported_flag else 0)
            mp.setattr(mod, "default_is_supported", lambda dev=None: supported_flag)
            if supported_flag:
                mp.setattr(torch.cuda, "device", _FakeDeviceCtx)
                mp.setattr(mod, "current_cuda_stream", lambda: object())
            mp.setattr(mod, "load_programs", lambda carrier: load_calls.append(carrier))
            mp.setattr(
                mod,
                "retain_program_carriers",
                lambda *carriers: retained.extend(carriers),
            )

            class _FakeCompiled:
                __b12x_programs__ = ()

            mp.setattr(
                mod,
                "b12x_compile",
                lambda kernel, *args, compile_spec=None: (
                    compile_calls.append(compile_spec) or _FakeCompiled()
                ),
            )

            with ctx_factory():
                carrier = compile_fused_layer_norm_quant_mxfp6(
                    hidden_size=64,
                    dtype=torch.bfloat16,
                    use_pdl=False,
                    device="cuda:0",
                )
                assert isinstance(carrier, mod._CompiledLayerNormQuantMxfp6)
                assert carrier.compile_spec.legacy is False
                assert len(load_calls) == 0, f"{mode_name} must not call load_programs"
                assert len(mod._PROGRAM_CACHE) == 0, (
                    f"{mode_name} must not populate cache"
                )
                assert carrier in retained, f"{mode_name} must retain carrier"

                # Fake CUDA tensor launch in deferred mode returns real (out_q, out_sf)
                fake_x = mock.MagicMock(spec=torch.Tensor)
                fake_x.device = torch.device("cuda", 0)
                fake_x.ndim = 2
                fake_x.shape = (4, 64)
                fake_x.dtype = torch.bfloat16
                fake_x.is_contiguous.return_value = True
                fake_x.numel.return_value = 256
                fake_x.element_size.return_value = 2
                fake_x.data_ptr.return_value = 0x10000

                fake_q = mock.MagicMock(spec=torch.Tensor)
                fake_q.device = torch.device("cuda", 0)
                fake_q.ndim = 2
                fake_q.shape = (4, 48)
                fake_q.dtype = torch.uint8
                fake_q.is_contiguous.return_value = True
                fake_q.numel.return_value = 192
                fake_q.element_size.return_value = 1
                fake_q.data_ptr.return_value = 0x20000

                fake_sf = mock.MagicMock(spec=torch.Tensor)
                fake_sf.device = torch.device("cuda", 0)
                fake_sf.ndim = 2
                fake_sf.shape = (4, 2)
                fake_sf.dtype = torch.uint8
                fake_sf.is_contiguous.return_value = True
                fake_sf.numel.return_value = 8
                fake_sf.element_size.return_value = 1
                fake_sf.data_ptr.return_value = 0x30000

                ret = fused_layer_norm_quant_mxfp6(
                    fake_x, out_q=fake_q, out_sf=fake_sf, use_pdl=False
                )
                assert ret == (fake_q, fake_sf)
                assert len(load_calls) == 0
                assert len(mod._PROGRAM_CACHE) == 0


def test_program_cache_hit_pure_pod_spec_and_isolated_eviction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify warm-hit init_calls == 1, pure-POD CompileSpec, and isolated eviction."""
    with monkeypatch.context() as mp:
        mp.setattr(program_cache, "_CACHES", [])
        mp.setattr(program_cache, "_MAPPING_CACHES", [])
        mp.setattr(compile_plan, "_NATIVE_JITS", {})

        local_cache: dict[tuple[object, ...], object] = {}
        mp.setattr(mod, "_PROGRAM_CACHE", local_cache)
        program_cache.register_program_cache(local_cache, lock=mod._PROGRAM_CACHE_LOCK)

        init_calls = 0
        orig_init = FusedLayerNormQuantMxfp6Kernel.__init__

        def _counting_init(self, *args, **kwargs):
            nonlocal init_calls
            init_calls += 1
            return orig_init(self, *args, **kwargs)

        class _FakeDeviceCtx:
            def __init__(self, dev=None):
                self.dev = dev

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        mp.setattr(FusedLayerNormQuantMxfp6Kernel, "__init__", _counting_init)
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setattr(torch.cuda, "device_count", lambda: 1)
        mp.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        mp.setattr(mod, "default_is_supported", lambda dev=None: True)
        mp.setattr(torch.cuda, "device", _FakeDeviceCtx)
        mp.setattr(mod, "current_cuda_stream", lambda: object())
        mp.setattr(mod, "load_programs", lambda carrier: None)

        class _FakeCompiled:
            __b12x_programs__ = (
                compile_plan.ProgramKey("cute", "fake_hash", "fake_mxfp6"),
            )

        mp.setattr(
            mod,
            "b12x_compile",
            lambda kernel, *args, compile_spec=None: _FakeCompiled(),
        )

        c1 = compile_fused_layer_norm_quant_mxfp6(
            hidden_size=128, dtype=torch.bfloat16, use_pdl=False, device="cuda:0"
        )
        c2 = compile_fused_layer_norm_quant_mxfp6(
            hidden_size=128, dtype=torch.bfloat16, use_pdl=False, device="cuda:0"
        )
        assert c1 is c2
        assert init_calls == 1
        assert c1.compile_spec.legacy is False
        assert len(local_cache) == 1

        # Verify carrier.__call__ passes (compiled, args_tuple) to run_compiled
        seen_run: list[tuple[object, tuple[object, ...]]] = []
        mp.setattr(
            mod,
            "run_compiled",
            lambda compiled_obj, arg_tuple: seen_run.append((compiled_obj, arg_tuple))
            or "ok",
        )
        assert c1("p0", "p1", 42) == "ok"
        assert seen_run == [(c1.compiled, ("p0", "p1", 42))]

        program_cache.evict_unretained(set())
        assert len(local_cache) == 0


def test_cold_compile_unsupported_device_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cold compile on unsupported device must raise RuntimeError (including compile_only_launches)."""
    with monkeypatch.context() as mp:
        clear_caches()
        mp.setattr(torch.cuda, "is_available", lambda: False)
        mp.setattr(torch.cuda, "device_count", lambda: 0)
        mp.setattr(mod, "default_is_supported", lambda dev=None: False)
        with pytest.raises(RuntimeError, match="SM120/SM121"):
            compile_fused_layer_norm_quant_mxfp6(
                hidden_size=64, dtype=torch.bfloat16, use_pdl=False, device="cuda:0"
            )
        with compile_plan.compile_only_launches():
            with pytest.raises(RuntimeError, match="SM120/SM121"):
                compile_fused_layer_norm_quant_mxfp6(
                    hidden_size=64, dtype=torch.bfloat16, use_pdl=False, device="cuda:0"
                )


def test_hidden_size_upper_bound_and_cross_ordinal_compile_spec_invariance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """hidden_size is capped at MAX_HIDDEN_SIZE and CompileSpec excludes device ordinal."""
    with pytest.raises(ValueError, match="maximum supported width"):
        mod._validate_hidden_size(mod.MAX_HIDDEN_SIZE + MXFP6_BLOCK_SIZE)
    assert mod._validate_hidden_size(mod.MAX_HIDDEN_SIZE) == mod.MAX_HIDDEN_SIZE

    with monkeypatch.context() as mp:
        clear_caches()

        class _FakeCompiled:
            __b12x_programs__ = ()

        # Do NOT patch torch.cuda.device or current_cuda_stream: proves offline
        # plan_compilations() works natively when CUDA is unavailable.
        mp.setattr(torch.cuda, "is_available", lambda: False)
        mp.setattr(torch.cuda, "device_count", lambda: 0)
        mp.setattr(
            mod,
            "b12x_compile",
            lambda kernel, *args, compile_spec=None: _FakeCompiled(),
        )
        with compile_plan.plan_compilations():
            c0 = compile_fused_layer_norm_quant_mxfp6(
                hidden_size=128, dtype=torch.bfloat16, use_pdl=False, device="cuda:0"
            )
            c1 = compile_fused_layer_norm_quant_mxfp6(
                hidden_size=128, dtype=torch.bfloat16, use_pdl=False, device="cuda:1"
            )
        assert c0.compile_spec == c1.compile_spec
        assert c0.compile_spec.legacy is False


def test_aliasing_and_mixed_dtype_overlap_checks() -> None:
    """Allow exact in-place residual_out and input-to-input aliasing; reject partial/mixed overlaps."""
    buf = torch.empty((8, 64), dtype=torch.bfloat16)
    x = buf[:4]
    res = buf[4:]
    out_q = torch.empty((4, 48), dtype=torch.uint8)
    out_sf = torch.empty((4, 2), dtype=torch.uint8)

    # Allowed: exact in-place residual_out is x, and read-only x is residual
    mod._check_aliasing(
        x=x,
        residual=x,
        residual_out=x,
        weight=None,
        bias=None,
        shift=None,
        scale=None,
        out_q=out_q,
        out_sf=out_sf,
    )

    # Allowed: exact in-place residual_out is res
    mod._check_aliasing(
        x=x,
        residual=res,
        residual_out=res,
        weight=None,
        bias=None,
        shift=None,
        scale=None,
        out_q=out_q,
        out_sf=out_sf,
    )

    # Rejected: partial overlap between residual_out and x
    partial_out = buf[2:6]
    with pytest.raises(ValueError, match="partially overlap"):
        mod._check_aliasing(
            x=x,
            residual=res,
            residual_out=partial_out,
            weight=None,
            bias=None,
            shift=None,
            scale=None,
            out_q=out_q,
            out_sf=out_sf,
        )

    # Rejected: contiguous mixed-dtype alias (x_f32 viewed as bfloat16 vs weight_f32)
    raw_f32 = torch.empty((4, 32), dtype=torch.float32)
    x_bf16_alias = raw_f32.view(torch.bfloat16).reshape(4, 64)
    w_f32_alias = raw_f32.view(-1)[:64]
    with pytest.raises(ValueError, match="must not overlap parameter weight"):
        mod._check_aliasing(
            x=x_bf16_alias,
            residual=res,
            residual_out=x_bf16_alias,
            weight=w_f32_alias,
            bias=None,
            shift=None,
            scale=None,
            out_q=out_q,
            out_sf=out_sf,
        )

    # Rejected: out_q overlaps out_sf
    shared_u8 = torch.empty((64,), dtype=torch.uint8)
    with pytest.raises(ValueError, match="out_q must not overlap out_sf"):
        mod._check_aliasing(
            x=x,
            residual=None,
            residual_out=None,
            weight=None,
            bias=None,
            shift=None,
            scale=None,
            out_q=shared_u8[:48].view(1, 48),
            out_sf=shared_u8[:2].view(1, 2),
        )


def test_zero_row_early_return_no_compile(monkeypatch: pytest.MonkeyPatch) -> None:
    """rows == 0 returns valid empty outputs immediately without compiling."""
    with monkeypatch.context() as mp:
        mp.setattr(
            mod,
            "_compile_device",
            lambda **kw: (_ for _ in ()).throw(AssertionError("should not compile")),
        )
        fake_x = mock.MagicMock(spec=torch.Tensor)
        fake_x.device = torch.device("cuda", 0)
        fake_x.ndim = 2
        fake_x.shape = (0, 64)
        fake_x.dtype = torch.bfloat16
        fake_x.is_contiguous.return_value = True
        fake_x.numel.return_value = 0
        fake_x.element_size.return_value = 2
        fake_x.data_ptr.return_value = 0

        fake_q = mock.MagicMock(spec=torch.Tensor)
        fake_q.device = torch.device("cuda", 0)
        fake_q.ndim = 2
        fake_q.shape = (0, 48)
        fake_q.dtype = torch.uint8
        fake_q.is_contiguous.return_value = True
        fake_q.numel.return_value = 0
        fake_q.element_size.return_value = 1
        fake_q.data_ptr.return_value = 0

        fake_sf = mock.MagicMock(spec=torch.Tensor)
        fake_sf.device = torch.device("cuda", 0)
        fake_sf.ndim = 2
        fake_sf.shape = (0, 2)
        fake_sf.dtype = torch.uint8
        fake_sf.is_contiguous.return_value = True
        fake_sf.numel.return_value = 0
        fake_sf.element_size.return_value = 1
        fake_sf.data_ptr.return_value = 0

        out_q, out_sf = fused_layer_norm_quant_mxfp6(
            fake_x, out_q=fake_q, out_sf=fake_sf, use_pdl=False
        )
        assert out_q is fake_q
        assert out_sf is fake_sf


def test_swizzled_scale_6d_validation_and_reference_roundtrip() -> None:
    """Accept canonical 6-D MMA views, reject C-contiguous 6-D and 0-row AdaLN."""
    from b12x._lib.fp6 import as_grouped_mxfp6_scale_view

    for m, n in ((16, 256), (192, 256)):
        gen = torch.Generator().manual_seed(100 + m)
        x = torch.randn((m, n), generator=gen, dtype=torch.bfloat16)
        q_lin, sf_lin = fused_layer_norm_quant_mxfp6_reference(x, scale_layout="linear")
        q_swz, sf_swz = fused_layer_norm_quant_mxfp6_reference(
            x, scale_layout="swizzled"
        )
        assert torch.equal(q_lin, q_swz)

        # Canonical 6-D MMA view over the swizzled physical storage
        sf_6d = as_grouped_mxfp6_scale_view(sf_swz.unsqueeze(0), m, n)
        mod._validate_swizzled_scale_tensor(sf_6d, num_rows=m, hidden_size=n)

        # Aliasing check passes for disjoint 6-D view and rejects overlapping storage
        mod._check_aliasing(
            x=x,
            residual=None,
            residual_out=None,
            weight=None,
            bias=None,
            shift=None,
            scale=None,
            out_q=q_swz,
            out_sf=sf_6d,
        )
        with pytest.raises(ValueError, match="out_q must not overlap out_sf"):
            mod._check_aliasing(
                x=x,
                residual=None,
                residual_out=None,
                weight=None,
                bias=None,
                shift=None,
                scale=None,
                out_q=sf_swz[:1, :1],
                out_sf=sf_6d,
            )

        deq_lin = dequantize_mxfp6_reference(q_lin, sf_lin, scale_layout="linear")
        deq_6d = dequantize_mxfp6_reference(q_swz, sf_6d, scale_layout="swizzled")
        assert torch.equal(deq_lin, deq_6d)

    # C-contiguous 6-D tensors with m_tiles > 1 or k_tiles > 1 have non-MMA strides -> reject
    bad_6d_k = torch.empty((32, 4, 1, 4, 2, 1), dtype=torch.uint8)
    with pytest.raises(ValueError, match="canonical MMA strides"):
        mod._validate_swizzled_scale_tensor(bad_6d_k, num_rows=16, hidden_size=256)
    with pytest.raises(ValueError, match="canonical MMA strides"):
        dequantize_mxfp6_reference(
            torch.zeros((16, mxfp6_packed_cols(256)), dtype=torch.uint8),
            bad_6d_k,
            scale_layout="swizzled",
        )

    bad_6d_m = torch.empty((32, 4, 2, 4, 1, 1), dtype=torch.uint8)
    with pytest.raises(ValueError, match="canonical MMA strides"):
        mod._validate_swizzled_scale_tensor(bad_6d_m, num_rows=192, hidden_size=128)

    # Non-contiguous 2-D and 1-D swizzled buffers must still be rejected
    bad_2d = torch.empty((128, 16), dtype=torch.uint8)[:, :8]
    with pytest.raises(ValueError, match="contiguous"):
        mod._validate_swizzled_scale_tensor(bad_2d, num_rows=16, hidden_size=256)
    bad_1d = torch.empty((2048,), dtype=torch.uint8)[::2]
    with pytest.raises(ValueError, match="contiguous"):
        mod._validate_swizzled_scale_tensor(bad_1d, num_rows=16, hidden_size=256)

    # Zero-row AdaLN conditioning with m > 0 must raise ValueError (not ZeroDivisionError)
    x_pos = torch.randn((4, 128), dtype=torch.bfloat16)
    empty_cond = torch.empty((0, 128), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="divisible by AdaLN batch size"):
        fused_layer_norm_quant_mxfp6_reference(x_pos, scale=empty_cond)
    with pytest.raises(ValueError, match="divisible by AdaLN batch size"):
        fused_layer_norm_quant_mxfp6_reference(x_pos, shift=empty_cond)


def test_benchmark_helpers_cpu(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Invoke benchmark _reference, _unfused, and --dry-run JSON/stdout on CPU."""
    bench_mod = _load_bench_module()
    gen = torch.Generator().manual_seed(7)
    x = torch.randn((8, 128), generator=gen, dtype=torch.bfloat16)
    res = torch.randn((8, 128), generator=gen, dtype=torch.bfloat16)
    w = torch.randn((128,), generator=gen, dtype=torch.bfloat16)
    b = torch.randn((128,), generator=gen, dtype=torch.bfloat16)
    sh = torch.randn((2, 128), generator=gen, dtype=torch.bfloat16)
    sc = torch.randn((2, 128), generator=gen, dtype=torch.bfloat16) * 0.2

    q_ref, sf_ref = bench_mod._reference(
        x,
        residual=res,
        weight=w,
        bias=b,
        shift=sh,
        scale=sc,
        eps=1e-5,
        scale_layout="swizzled",
    )
    q_unf, sf_unf = bench_mod._unfused(
        x,
        residual=res,
        weight=w,
        bias=b,
        shift=sh,
        scale=sc,
        eps=1e-5,
        scale_layout="swizzled",
    )
    assert q_ref.shape == q_unf.shape == (8, mxfp6_packed_cols(128))
    assert sf_ref.shape == sf_unf.shape == (128, 4)

    json_out = tmp_path / "nested" / "dry_run.json"
    bench_mod.main(
        [
            "--dry-run",
            "--warmup",
            "0",
            "--iters",
            "2",
            "--cold-l2",
            "--json-out",
            str(json_out),
        ]
    )
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["dry_run"] is True
    assert payload["fast_math"] is False
    assert payload["warm_l2_flush_bytes"] == 0
    assert payload["cold_l2_flush_bytes"] > 0
    rows = payload["rows"]
    assert len(rows) == 2 * len(bench_mod.DEFAULT_SHAPES)
    half = len(bench_mod.DEFAULT_SHAPES)
    assert all(r["l2_mode"] == "warm" and r["l2_flush_bytes"] == 0 for r in rows[:half])
    assert all(r["l2_mode"] == "cold" and r["l2_flush_bytes"] > 0 for r in rows[half:])
    stdout = capsys.readouterr().out
    assert "fused_us" in stdout
    assert "warm" in stdout
    assert "cold" in stdout


@pytest.mark.parametrize(
    "hidden_size,dtype,scale_layout,use_pdl,fast_math",
    [
        (128, torch.bfloat16, "linear", True, False),
        (1536, torch.bfloat16, "swizzled", True, False),
        (4096, torch.float16, "swizzled", True, True),
        (8192, torch.bfloat16, "swizzled", False, False),
    ],
)
def test_offline_sm120a_ptx_variants(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    hidden_size: int,
    dtype: torch.dtype,
    scale_layout: str,
    use_pdl: bool,
    fast_math: bool,
) -> None:
    """Offline sm_120a PTX proves vectorized v4 loads, E3M2 cvt, zero ld.global.nc, and PDL order."""
    from cutlass.cute.runtime import make_fake_stream

    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_120a")
    dump = tmp_path / "ptx"
    dump.mkdir(parents=True, exist_ok=True)
    kernel = FusedLayerNormQuantMxfp6Kernel(
        hidden_size=hidden_size,
        dtype=dtype,
        has_residual=True,
        write_residual_out=True,
        has_weight=True,
        has_bias=True,
        has_shift=True,
        has_scale=True,
        scale_layout=scale_layout,
        use_pdl=use_pdl,
        fast_math=fast_math,
    )
    fake_ptrs = mod._make_fake_compile_pointers(
        dtype,
        weight_is_fp32=False,
        bias_is_fp32=False,
        shift_is_fp32=False,
        scale_is_fp32=False,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        cute.compile(
            kernel,
            *fake_ptrs,
            Float32(1.0e-5),
            Int32(4),
            Int32(1),
            make_fake_stream(),
            options=f"--gpu-arch=sm_120a --keep-ptx --dump-dir={dump}",
            no_jit_engine=True,
        )
    smem_deprecations = [w for w in caught if "SmemAllocator" in str(w.message)]
    assert smem_deprecations == []
    ptx_files = tuple(dump.rglob("*.ptx"))
    assert ptx_files
    ptx = "\n".join(p.read_text(encoding="utf-8") for p in ptx_files)
    assert "ld.global.v4" in ptx
    assert "st.global.v4" in ptx
    assert "e3m2x2" in ptx
    if use_pdl:
        assert "ld.global.nc" not in ptx
        assert ptx.index("griddepcontrol.wait") < ptx.index("ld.global")
        assert ptx.rindex("griddepcontrol.launch_dependents") > ptx.rindex("st.global")
    else:
        assert "griddepcontrol.wait" not in ptx


def test_offline_sm120a_ptx_two_pass_and_fp32_params(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Offline sm_120a PTX verifies two-pass runtime loop, FP32 params, and coherent scalar loads."""
    from cutlass.cute.runtime import make_fake_stream

    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_120a")
    ptx_sizes: dict[int, int] = {}
    for hidden_size in (20480, 65536):
        dump = tmp_path / f"ptx_{hidden_size}"
        dump.mkdir(parents=True, exist_ok=True)
        kernel = FusedLayerNormQuantMxfp6Kernel(
            hidden_size=hidden_size,
            dtype=torch.bfloat16,
            has_residual=True,
            write_residual_out=True,
            has_weight=True,
            has_bias=True,
            has_shift=True,
            has_scale=True,
            weight_is_fp32=True,
            bias_is_fp32=True,
            shift_is_fp32=True,
            scale_is_fp32=True,
            scale_layout="swizzled",
            use_pdl=True,
            fast_math=False,
        )
        assert kernel.single_pass is False
        fake_ptrs = mod._make_fake_compile_pointers(
            torch.bfloat16,
            weight_is_fp32=True,
            bias_is_fp32=True,
            shift_is_fp32=True,
            scale_is_fp32=True,
        )
        cute.compile(
            kernel,
            *fake_ptrs,
            Float32(1.0e-5),
            Int32(4),
            Int32(1),
            make_fake_stream(),
            options=f"--gpu-arch=sm_120a --keep-ptx --dump-dir={dump}",
            no_jit_engine=True,
        )
        ptx_files = tuple(dump.rglob("*.ptx"))
        assert ptx_files
        ptx = "\n".join(p.read_text(encoding="utf-8") for p in ptx_files)
        ptx_sizes[hidden_size] = len(ptx)
        assert "ld.global.v4" in ptx
        assert "ld.global.v4.f32" in ptx
        assert "ld.global.u16" in ptx
        assert "ld.global.f32" in ptx
        assert "st.global.v4" in ptx
        assert "e3m2x2" in ptx
        assert "ld.global.nc" not in ptx
        assert ptx.index("griddepcontrol.wait") < ptx.index("ld.global")
        assert ptx.rindex("griddepcontrol.launch_dependents") > ptx.rindex("st.global")

    # Runtime while loop prevents 16x PTX unroll bloat between N=20480 and N=65536
    assert ptx_sizes[65536] <= int(ptx_sizes[20480] * 1.5)


def test_offline_sm120a_early_release_producer_ptx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Offline sm_120a PTX proves early-release producer releases before sleep and store."""
    from cutlass.cute.runtime import make_fake_stream

    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_120a")
    dump = tmp_path / "prod_ptx"
    dump.mkdir(parents=True, exist_ok=True)
    producer = _EarlyReleasePdlProducerKernel(num_u32=256, sleep_iters=4)
    ptr = cute.runtime.make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4)
    cute.compile(
        producer,
        ptr,
        Uint32(7),
        Int32(256),
        make_fake_stream(),
        options=f"--gpu-arch=sm_120a --keep-ptx --dump-dir={dump}",
        no_jit_engine=True,
    )
    ptx_files = tuple(dump.rglob("*.ptx"))
    assert ptx_files
    ptx = "\n".join(p.read_text(encoding="utf-8") for p in ptx_files)
    assert "ld.global.nc" not in ptx
    rel = ptx.index("griddepcontrol.launch_dependents")
    sleeps = [i for i in range(len(ptx)) if ptx.startswith("nanosleep.u32", i)]
    store = ptx.rindex("st.global.u32")
    assert len(sleeps) == 4
    assert rel < sleeps[0] < sleeps[-1] < store


# =============================================================================
# SM120 GPU Tests (executed on Blackwell GPU windows)
# =============================================================================


_GPU_SKIP = pytest.mark.skipif(
    not is_supported(), reason="Requires SM120/SM121 CUDA device"
)


def _assert_mxfp6_parity(
    q_got: torch.Tensor,
    sf_got: torch.Tensor,
    q_ref: torch.Tensor,
    sf_ref: torch.Tensor,
    *,
    scale_layout: str,
    max_rel_l2: float = 1e-3,
    max_code_mismatch_rate: float = 5e-4,
) -> None:
    """Assert tight MXFP6 dequantization and code/scale agreement against reference."""
    deq_got = dequantize_mxfp6_reference(q_got, sf_got, scale_layout=scale_layout)
    deq_ref = dequantize_mxfp6_reference(q_ref, sf_ref, scale_layout=scale_layout)
    ref_norm = float(torch.linalg.norm(deq_ref).item())
    diff_norm = float(torch.linalg.norm(deq_got - deq_ref).item())
    rel_l2 = diff_norm / max(ref_norm, 1e-12)
    assert rel_l2 <= max_rel_l2, f"MXFP6 deq rel_l2={rel_l2:.6g} > {max_rel_l2}"
    sf_got_u8 = sf_got.view(torch.uint8)
    sf_ref_u8 = sf_ref.view(torch.uint8)
    if scale_layout == "swizzled" and sf_got_u8.shape != sf_ref_u8.shape:
        from b12x._lib.fp6 import unswizzle_mxfp6_scales

        m = int(q_got.shape[0])
        groups = ((int(q_got.shape[1]) // 3) * 4) // mod.MXFP6_BLOCK_SIZE
        sf_got_u8 = unswizzle_mxfp6_scales(sf_got_u8, m, groups)
        sf_ref_u8 = unswizzle_mxfp6_scales(sf_ref_u8, m, groups)
    sf_mismatch_rate = float((sf_got_u8 != sf_ref_u8).float().mean().item())
    assert sf_mismatch_rate <= max_code_mismatch_rate, (
        f"scale mismatch rate {sf_mismatch_rate:.6g} > {max_code_mismatch_rate}"
    )
    q_mismatch_rate = float((q_got != q_ref).float().mean().item())
    assert q_mismatch_rate <= max_code_mismatch_rate * 2.0, (
        f"packed code mismatch rate {q_mismatch_rate:.6g} > {max_code_mismatch_rate * 2.0}"
    )


@_GPU_SKIP
@pytest.mark.parametrize("hidden_size", [32, 96, 160, 768, 1536, 3072, 4096, 8192])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("scale_layout", ["linear", "swizzled"])
def test_gpu_parity_shapes_and_layouts(
    hidden_size: int, dtype: torch.dtype, scale_layout: str
) -> None:
    """Deterministic parity against FP32 reference across DiT/LLM shapes and tails."""
    device = torch.device("cuda")
    m = 16
    gen = torch.Generator(device="cpu").manual_seed(
        2026 + hidden_size + (1 if dtype is torch.float16 else 0)
    )
    x = torch.randn((m, hidden_size), dtype=torch.float32, generator=gen).to(
        device=device, dtype=dtype
    )
    res = torch.randn((m, hidden_size), dtype=torch.float32, generator=gen).to(
        device=device, dtype=dtype
    )
    w = torch.randn((hidden_size,), dtype=torch.float32, generator=gen).to(
        device=device, dtype=dtype
    )
    b = torch.randn((hidden_size,), dtype=torch.float32, generator=gen).to(
        device=device, dtype=dtype
    )
    sh = torch.randn((4, hidden_size), dtype=torch.float32, generator=gen).to(
        device=device, dtype=dtype
    )
    sc = (
        torch.randn((4, hidden_size), dtype=torch.float32, generator=gen).to(
            device=device, dtype=dtype
        )
        * 0.25
    )

    res_out = torch.empty_like(x)
    q_got, sf_got = fused_layer_norm_quant_mxfp6(
        x,
        residual=res,
        residual_out=res_out,
        weight=w,
        bias=b,
        shift=sh,
        scale=sc,
        scale_layout=scale_layout,
        use_pdl=False,
        fast_math=False,
    )
    q_ref, sf_ref, res_ref = fused_layer_norm_quant_mxfp6_reference(
        x,
        residual=res,
        return_residual_out=True,
        weight=w,
        bias=b,
        shift=sh,
        scale=sc,
        scale_layout=scale_layout,
    )
    assert torch.equal(res_out, res_ref)
    _assert_mxfp6_parity(q_got, sf_got, q_ref, sf_ref, scale_layout=scale_layout)


@_GPU_SKIP
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("scale_layout", ["linear", "swizzled"])
def test_gpu_fast_math_parity(dtype: torch.dtype, scale_layout: str) -> None:
    """Verify fast_math=True numerical parity against FP32 reference on SM120."""
    device = torch.device("cuda")
    m, n = 16, 1536
    gen = torch.Generator(device="cpu").manual_seed(
        777 + (1 if dtype is torch.float16 else 0)
    )
    x = torch.randn((m, n), dtype=torch.float32, generator=gen).to(
        device=device, dtype=dtype
    )
    res = torch.randn((m, n), dtype=torch.float32, generator=gen).to(
        device=device, dtype=dtype
    )
    w = torch.randn((n,), dtype=torch.float32, generator=gen).to(
        device=device, dtype=dtype
    )
    b = torch.randn((n,), dtype=torch.float32, generator=gen).to(
        device=device, dtype=dtype
    )
    sh = torch.randn((4, n), dtype=torch.float32, generator=gen).to(
        device=device, dtype=dtype
    )
    sc = (
        torch.randn((4, n), dtype=torch.float32, generator=gen).to(
            device=device, dtype=dtype
        )
        * 0.25
    )

    q_got, sf_got = fused_layer_norm_quant_mxfp6(
        x,
        residual=res,
        weight=w,
        bias=b,
        shift=sh,
        scale=sc,
        scale_layout=scale_layout,
        use_pdl=False,
        fast_math=True,
    )
    q_ref, sf_ref = fused_layer_norm_quant_mxfp6_reference(
        x,
        residual=res,
        weight=w,
        bias=b,
        shift=sh,
        scale=sc,
        scale_layout=scale_layout,
    )
    _assert_mxfp6_parity(
        q_got,
        sf_got,
        q_ref,
        sf_ref,
        scale_layout=scale_layout,
        max_rel_l2=5e-3,
        max_code_mismatch_rate=2e-3,
    )


@_GPU_SKIP
def test_gpu_dynamic_m_cache_and_large_dc_stability() -> None:
    """Dynamic runtime M shares 1 cache entry; large DC offset has zero cancellation."""
    device = torch.device("cuda")
    clear_caches()
    n = 1536
    for m in (1, 4, 16, 64):
        gen = torch.Generator(device="cpu").manual_seed(9000 + m)
        x = torch.full((m, n), 1000.0, dtype=torch.bfloat16, device=device)
        res = torch.randn((m, n), dtype=torch.float32, generator=gen).to(
            device=device, dtype=torch.bfloat16
        )
        q_got, sf_got = fused_layer_norm_quant_mxfp6(
            x, residual=res, scale_layout="swizzled", use_pdl=False, fast_math=False
        )
        q_ref, sf_ref = fused_layer_norm_quant_mxfp6_reference(
            x, residual=res, scale_layout="swizzled"
        )
        _assert_mxfp6_parity(q_got, sf_got, q_ref, sf_ref, scale_layout="swizzled")
    assert len(mod._PROGRAM_CACHE) == 1


@_GPU_SKIP
def test_gpu_pdl_early_release_producer_eager_and_graph_replays() -> None:
    """Verify PDL consumer waits for early-release producer in eager and 3 graph replays."""
    from b12x._lib.compiler import compile as b12x_compile, run_compiled

    device = torch.device("cuda")
    m, n = 4, 128
    num_u32 = (m * n) // 2
    producer = _EarlyReleasePdlProducerKernel(num_u32=num_u32, sleep_iters=4)
    x = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    out_q = torch.empty((m, mxfp6_packed_cols(n)), dtype=torch.uint8, device=device)
    out_sf = torch.empty(
        mxfp6_scale_shape(m, n, scale_layout="linear"), dtype=torch.uint8, device=device
    )

    compiled_prod = b12x_compile(
        producer,
        make_ptr(Uint32, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
        Uint32(1),
        Int32(num_u32),
        current_cuda_stream(),
    )
    compile_fused_layer_norm_quant_mxfp6(
        hidden_size=n, dtype=torch.bfloat16, scale_layout="linear", use_pdl=True
    )

    def expected_input(seed):
        lo = torch.arange(num_u32, device=device, dtype=torch.int32) + 0x3F00 + seed
        return (
            torch.stack((lo, lo + 0x8000), 1)
            .to(torch.int16)
            .view(torch.bfloat16)
            .reshape(m, n)
        )

    x.fill_(float("nan"))
    run_compiled(
        compiled_prod,
        (
            make_ptr(Uint32, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            Uint32(7),
            Int32(num_u32),
            current_cuda_stream(),
        ),
    )
    fused_layer_norm_quant_mxfp6(
        x, out_q=out_q, out_sf=out_sf, scale_layout="linear", use_pdl=True
    )
    torch.cuda.synchronize(device)
    assert torch.equal(x, expected_input(7))
    q_ref, sf_ref = fused_layer_norm_quant_mxfp6_reference(x, scale_layout="linear")
    assert torch.equal(out_sf, sf_ref)
    assert torch.equal(out_q, q_ref)

    # CUDA Graph capture + 3 replays
    replay_stream = torch.cuda.Stream(device=device)
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(replay_stream):
            with torch.cuda.graph(graph, stream=replay_stream):
                cu_s = current_cuda_stream()
                run_compiled(
                    compiled_prod,
                    (
                        make_ptr(
                            Uint32,
                            x.data_ptr(),
                            cute.AddressSpace.gmem,
                            assumed_align=4,
                        ),
                        Uint32(13),
                        Int32(num_u32),
                        cu_s,
                    ),
                )
                fused_layer_norm_quant_mxfp6(
                    x,
                    out_q=out_q,
                    out_sf=out_sf,
                    scale_layout="linear",
                    use_pdl=True,
                    stream=cu_s,
                )
        torch.cuda.synchronize(device)

        for _ in range(3):
            x.fill_(float("nan"))
            out_q.zero_()
            out_sf.zero_()
            replay_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(replay_stream):
                graph.replay()
            replay_stream.synchronize()
            assert torch.equal(x, expected_input(13))
            q_ref, sf_ref = fused_layer_norm_quant_mxfp6_reference(
                x, scale_layout="linear"
            )
            _assert_mxfp6_parity(out_q, out_sf, q_ref, sf_ref, scale_layout="linear")
    finally:
        graph.reset()


@_GPU_SKIP
@pytest.mark.parametrize("hidden_size", [16384, 20480])
@pytest.mark.parametrize("scale_layout", ["linear", "swizzled"])
def test_gpu_two_pass_streaming_parity(hidden_size: int, scale_layout: str) -> None:
    """Verify single-pass boundary (N=16384) and two-pass streaming (N=20480) parity."""
    device = torch.device("cuda")
    m = 4
    gen = torch.Generator(device="cpu").manual_seed(7000 + hidden_size)
    x = torch.randn((m, hidden_size), dtype=torch.float32, generator=gen).to(
        device=device, dtype=torch.bfloat16
    )
    res = torch.randn((m, hidden_size), dtype=torch.float32, generator=gen).to(
        device=device, dtype=torch.bfloat16
    )
    res_out = torch.empty_like(x)
    w = torch.randn((hidden_size,), dtype=torch.float32, generator=gen).to(
        device=device, dtype=torch.bfloat16
    )
    b = torch.randn((hidden_size,), dtype=torch.float32, generator=gen).to(
        device=device, dtype=torch.bfloat16
    )
    sh = torch.randn((2, hidden_size), dtype=torch.float32, generator=gen).to(
        device=device, dtype=torch.bfloat16
    )
    sc = (
        torch.randn((2, hidden_size), dtype=torch.float32, generator=gen).to(
            device=device, dtype=torch.bfloat16
        )
        * 0.25
    )

    q_got, sf_got = fused_layer_norm_quant_mxfp6(
        x,
        residual=res,
        residual_out=res_out,
        weight=w,
        bias=b,
        shift=sh,
        scale=sc,
        scale_layout=scale_layout,
        use_pdl=False,
        fast_math=False,
    )
    q_ref, sf_ref, res_ref = fused_layer_norm_quant_mxfp6_reference(
        x,
        residual=res,
        weight=w,
        bias=b,
        shift=sh,
        scale=sc,
        scale_layout=scale_layout,
        return_residual_out=True,
    )
    assert torch.equal(res_out, res_ref)
    _assert_mxfp6_parity(q_got, sf_got, q_ref, sf_ref, scale_layout=scale_layout)


@_GPU_SKIP
def test_gpu_fp32_params_e8m0_inplace_6d_and_unaligned() -> None:
    """Verify FP32 params, float8_e8m0fnu, in-place residual_out=x, 6-D MMA out_sf, and unaligned loads."""
    from b12x._lib.fp6 import as_grouped_mxfp6_scale_view

    device = torch.device("cuda")

    # 1) Canonical 6-D MMA out_sf views at k_tiles=2 (M=16, N=256) and m_tiles=2, k_tiles=2 (M=192, N=256)
    #    combined with FP32 weight/bias/shift/scale, float8_e8m0fnu dtype, and exact in-place residual_out=x.
    for m, n in ((16, 256), (192, 256)):
        gen = torch.Generator(device="cpu").manual_seed(8100 + m)
        x_orig = torch.randn((m, n), dtype=torch.float32, generator=gen).to(
            device=device, dtype=torch.bfloat16
        )
        x_inplace = x_orig.clone()
        res = torch.randn((m, n), dtype=torch.float32, generator=gen).to(
            device=device, dtype=torch.bfloat16
        )
        w = torch.randn((n,), dtype=torch.float32, generator=gen).to(device=device)
        b = torch.randn((n,), dtype=torch.float32, generator=gen).to(device=device)
        sh = torch.randn((4, n), dtype=torch.float32, generator=gen).to(device=device)
        sc = (
            torch.randn((4, n), dtype=torch.float32, generator=gen).to(device=device)
            * 0.2
        )

        sf_shape = mxfp6_scale_shape(m, n, scale_layout="swizzled")
        sf_backing = torch.empty((1, *sf_shape), dtype=torch.uint8, device=device)
        out_sf_6d = as_grouped_mxfp6_scale_view(sf_backing, m, n)
        assert out_sf_6d.dtype is torch.float8_e8m0fnu

        q_got, sf_got = fused_layer_norm_quant_mxfp6(
            x_inplace,
            residual=res,
            residual_out=x_inplace,
            weight=w,
            bias=b,
            shift=sh,
            scale=sc,
            out_sf=out_sf_6d,
            scale_layout="swizzled",
            scale_dtype=torch.float8_e8m0fnu,
            use_pdl=False,
            fast_math=False,
        )
        assert sf_got is out_sf_6d

        q_ref, sf_ref, res_ref = fused_layer_norm_quant_mxfp6_reference(
            x_orig,
            residual=res,
            weight=w,
            bias=b,
            shift=sh,
            scale=sc,
            scale_layout="swizzled",
            scale_dtype=torch.float8_e8m0fnu,
            return_residual_out=True,
        )
        assert torch.equal(x_inplace, res_ref)
        assert torch.equal(
            dequantize_mxfp6_reference(q_got, sf_got, scale_layout="swizzled"),
            dequantize_mxfp6_reference(
                q_got, sf_backing.squeeze(0), scale_layout="swizzled"
            ),
        )
        _assert_mxfp6_parity(q_got, sf_got, q_ref, sf_ref, scale_layout="swizzled")
        _assert_mxfp6_parity(
            q_got, sf_backing.squeeze(0), q_ref, sf_ref, scale_layout="swizzled"
        )

    # 2) Contiguous non-16B-aligned input & FP32 param slices (exercises coherent ld_global_u16 / ld_global_f32)
    m, n = 8, 256
    gen = torch.Generator(device="cpu").manual_seed(8400)
    raw_x = torch.randn((m * n + 2,), dtype=torch.float32, generator=gen).to(
        device=device, dtype=torch.bfloat16
    )
    raw_r = torch.randn((m * n + 2,), dtype=torch.float32, generator=gen).to(
        device=device, dtype=torch.bfloat16
    )
    raw_w = torch.randn((n + 2,), dtype=torch.float32, generator=gen).to(device=device)
    raw_b = torch.randn((n + 2,), dtype=torch.float32, generator=gen).to(device=device)
    x_unaligned = raw_x[1 : 1 + m * n].view(m, n)
    r_unaligned = raw_r[1 : 1 + m * n].view(m, n)
    w_unaligned = raw_w[1 : 1 + n]
    b_unaligned = raw_b[1 : 1 + n]
    assert x_unaligned.is_contiguous() and (x_unaligned.data_ptr() % 16) != 0
    assert w_unaligned.is_contiguous() and (w_unaligned.data_ptr() % 16) != 0

    q_got, sf_got = fused_layer_norm_quant_mxfp6(
        x_unaligned,
        residual=r_unaligned,
        weight=w_unaligned,
        bias=b_unaligned,
        scale_layout="linear",
        scale_dtype=torch.float8_e8m0fnu,
        use_pdl=False,
        fast_math=False,
    )
    q_ref, sf_ref = fused_layer_norm_quant_mxfp6_reference(
        x_unaligned,
        residual=r_unaligned,
        weight=w_unaligned,
        bias=b_unaligned,
        scale_layout="linear",
        scale_dtype=torch.float8_e8m0fnu,
    )
    assert sf_got.dtype is torch.float8_e8m0fnu
    _assert_mxfp6_parity(q_got, sf_got, q_ref, sf_ref, scale_layout="linear")
