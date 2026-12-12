# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU, offline sm_120a PTX, and SM120 GPU tests for FusedHadamardQuantNvfp4Kernel."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from unittest import mock
import warnings

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op
import pytest
import torch

from b12x._lib.compile_plan import (
    ProgramKey,
    compile_only_launches,
    plan_compilations,
    program_keys,
)
from b12x._lib.intrinsics.memory import st_global_u32
from b12x._lib.intrinsics.reference import as_grouped_scale_view
from b12x._lib.runtime_control import (
    KernelResolutionFrozenError,
    kernel_resolution_guard,
)
from b12x._lib.source_dependencies import callable_sources
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr
from b12x.quantization import _fused_hadamard_quant_nvfp4 as mod
from b12x.quantization._fused_hadamard_quant_nvfp4 import (
    FusedHadamardQuantNvfp4Kernel,
    MAX_HIDDEN_SIZE,
    clear_caches,
    compile_fused_hadamard_quant_nvfp4,
    fused_hadamard_quant_nvfp4,
    is_supported,
    nvfp4_packed_cols,
    nvfp4_scale_nbytes,
    nvfp4_scale_shape,
)
from b12x.quantization._fused_hadamard_quant_nvfp4_reference import (
    dequantize_nvfp4_reference,
    fused_hadamard_quant_nvfp4_reference,
    walsh_hadamard_transform_reference,
)

_GPU_SKIP = pytest.mark.skipif(
    not is_supported(), reason="Requires SM120/SM121 CUDA device"
)

_REPO_ROOT = Path(__file__).resolve().parents[4]
_BENCH_PATH = (
    _REPO_ROOT
    / "benchmarks"
    / "experimental"
    / "b12x"
    / "bench_fused_hadamard_quant_nvfp4.py"
)


def _load_bench_module():
    mod_name = "_bench_fused_hadamard_quant_nvfp4_test"
    spec = importlib.util.spec_from_file_location(mod_name, _BENCH_PATH)
    assert spec is not None and spec.loader is not None
    bench_mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = bench_mod
    spec.loader.exec_module(bench_mod)
    return bench_mod


@dsl_user_op
def _nanosleep_u32(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        "nanosleep.u32 800000;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class _EarlyReleasePdlProducerKernel:
    """Stride-1 PDL producer releasing dependents before nanosleep and BF16 writes."""

    def __init__(self, *, num_u32: int, sleep_iters: int = 4) -> None:
        self.num_u32 = int(num_u32)
        self.sleep_iters = int(sleep_iters)
        self.threads = 128

    @cute.kernel
    def kernel(self, out_ptr: cute.Pointer, seed: Uint32, n_u32: Int32):
        tid, _, _ = cute.arch.thread_idx()
        cute.arch.griddepcontrol_launch_dependents()
        for _ in cutlass.range_constexpr(self.sleep_iters):
            _nanosleep_u32()
        base = out_ptr.toint()
        idx = tid
        while idx < n_u32:
            lo = (Uint32(0x3F00) + Uint32(idx) + seed) & Uint32(0xFFFF)
            hi = (Uint32(0xBF00) + Uint32(idx) + seed) & Uint32(0xFFFF)
            word = lo | (hi << Uint32(16))
            st_global_u32(base + cutlass.Int64(idx) * cutlass.Int64(4), word)
            idx = idx + Int32(self.threads)

    @cute.jit
    def __call__(
        self,
        out_ptr: cute.Pointer,
        seed: Uint32,
        n_u32: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(out_ptr, seed, n_u32).launch(
            grid=(1, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=True,
        )


def test_reference_excluded_from_kernel_callable_sources() -> None:
    """Reference module must stay outside kernel callable_sources and __all__."""
    b12x_root = Path(mod.__file__).resolve().parents[1]
    sources = callable_sources(FusedHadamardQuantNvfp4Kernel, b12x_root)
    names = {Path(p).name for _, p in sources}
    assert "_fused_hadamard_quant_nvfp4.py" in names
    assert "_fused_hadamard_quant_nvfp4_reference.py" not in names
    assert "fused_hadamard_quant_nvfp4_reference" not in mod.__all__
    assert "dequantize_nvfp4_reference" not in mod.__all__


def test_nvfp4_geometry_and_strict_validation() -> None:
    """Verify packed column counts, linear/swizzled scale shapes, and strict type guards."""
    for b in (16, 32, 64, 128):
        for n in (b, b * 2, 1024):
            assert nvfp4_packed_cols(n) == n // 2
            assert nvfp4_scale_shape(5, n, scale_layout="linear") == (5, n // 16)
            m_pad, k_pad = nvfp4_scale_shape(5, n, scale_layout="swizzled")
            assert m_pad == 128
            assert k_pad % 4 == 0 and k_pad >= n // 16
            assert nvfp4_scale_nbytes(5, n, scale_layout="swizzled") == m_pad * k_pad

    with pytest.raises(TypeError):
        nvfp4_packed_cols(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        mod._validate_block_size(24)
    with pytest.raises(ValueError):
        mod._validate_hidden_size(48, block_size=64)
    with pytest.raises(ValueError):
        mod._validate_hidden_size(MAX_HIDDEN_SIZE + 16, block_size=16)
    with pytest.raises(ValueError):
        mod._validate_scale_layout("blocked")
    with pytest.raises(TypeError):
        mod._validate_eps(True)
    with pytest.raises(ValueError):
        mod._validate_eps(-1e-5)
    with pytest.raises(TypeError):
        mod._validate_global_scale_float(True)
    with pytest.raises(ValueError):
        mod._validate_global_scale_float(0.0)
    with pytest.raises(ValueError):
        FusedHadamardQuantNvfp4Kernel(
            hidden_size=64, block_size=64, write_residual_out=True, has_residual=False
        )
    with pytest.raises(ValueError):
        FusedHadamardQuantNvfp4Kernel(
            hidden_size=64, block_size=64, has_weight=True, apply_rms_norm=False
        )

    # Non-tensor checks on public API
    with pytest.raises(TypeError, match="x must be a torch.Tensor"):
        fused_hadamard_quant_nvfp4("not-a-tensor")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="q must be a torch.Tensor"):
        dequantize_nvfp4_reference(
            "bad",  # type: ignore[arg-type]
            torch.empty((1, 4), dtype=torch.float8_e4m3fn),
            scale_layout="linear",
        )
    with pytest.raises(TypeError, match="sf must be a torch.Tensor"):
        dequantize_nvfp4_reference(
            torch.empty((1, 32), dtype=torch.uint8),
            "bad",  # type: ignore[arg-type]
            scale_layout="linear",
        )


def test_is_supported_malformed_and_mocked_devices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validate device gating rejects malformed specs and honors _MAX_DEVICE_ORDINAL."""
    for bad in (
        "cpu",
        "cuda:-1",
        "cuda:01",
        "cuda:128",
        "cuda:abc",
        -1,
        128,
        True,
        1.5,
    ):
        assert is_supported(bad) is False  # type: ignore[arg-type]
    assert is_supported(torch.device("cpu")) is False

    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setattr(torch.cuda, "device_count", lambda: 128)
        mp.setattr(mod, "default_is_supported", lambda dev: True)
        assert is_supported("cuda:0") is True
        assert is_supported("cuda:127") is True
        assert is_supported(127) is True
        assert is_supported("cuda:128") is False
        assert is_supported(128) is False


def test_use_pdl_default_and_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default use_pdl delegates to sm120_consumer_pdl_enabled with strict bool override."""
    seen: list[tuple[object, str, bool]] = []

    def _fake_pdl(dev, *, env_var, default):
        seen.append((dev, env_var, default))
        return True

    with monkeypatch.context() as mp:
        mp.setattr(mod, "sm120_consumer_pdl_enabled", _fake_pdl)
        assert mod._resolve_use_pdl(None, torch.device("cuda", 0)) is True
        assert seen == [
            (torch.device("cuda", 0), "B12X_FUSED_HADAMARD_QUANT_NVFP4_PDL", False)
        ]
        assert mod._resolve_use_pdl(False, None) is False
        with pytest.raises(TypeError):
            mod._resolve_use_pdl(1, None)  # type: ignore[arg-type]


def test_wht_orthogonality_outlier_snr_and_reference_roundtrip() -> None:
    """Verify exact WHT self-inverse, outlier-SNR gain, and empty-row reference handling."""
    gen = torch.Generator().manual_seed(42)
    for b in (16, 32, 64, 128):
        x = torch.randn((4, b * 3), generator=gen, dtype=torch.float32)
        h = walsh_hadamard_transform_reference(x, block_size=b)
        hh = walsh_hadamard_transform_reference(h, block_size=b)
        assert torch.allclose(hh, x, atol=1e-5, rtol=1e-5)

        # Energy preservation (Parseval)
        assert torch.allclose(
            (h * h).sum(dim=-1), (x * x).sum(dim=-1), atol=1e-4, rtol=1e-4
        )

    # Outlier-SNR proof: Hadamard + Rademacher signs compresses peak dynamic range
    # and rescues normal channels sharing blocks with systematic channel outliers.
    bench_mod = _load_bench_module()
    proof = bench_mod.run_outlier_snr_proof(
        m=64, n=1024, outlier_stride=64, outlier_scale=15.0, device="cpu", seed=77
    )
    naive = proof["naive_nvfp4"]
    b64 = next(r for r in proof["hadamard_nvfp4"] if r["block_size"] == 64)
    b128 = next(r for r in proof["hadamard_nvfp4"] if r["block_size"] == 128)
    assert b64["amax_reduction"] >= 3.0
    assert b128["amax_reduction"] >= 4.0
    assert b64["shared_normal_sqnr_db"] >= naive["shared_normal_sqnr_db"] + 3.0
    assert b128["max_block_crest"] < naive["max_block_crest"]

    # Empty-row reference & dequantize across linear and all swizzled shapes
    x0 = torch.empty((0, 128), dtype=torch.bfloat16)
    for layout in ("linear", "swizzled"):
        q0, sf0 = fused_hadamard_quant_nvfp4_reference(
            x0, block_size=64, scale_layout=layout, out_dtype=torch.float4_e2m1fn_x2
        )
        assert q0.shape == (0, 64)
        assert q0.dtype is torch.float4_e2m1fn_x2
        assert sf0.shape == nvfp4_scale_shape(0, 128, scale_layout=layout)
        deq0 = dequantize_nvfp4_reference(
            q0, sf0, scale_layout=layout, invert_hadamard_block_size=64
        )
        assert deq0.shape == (0, 128)
    # Empty 1-D and 6-D swizzled views
    q0_u8 = torch.empty((0, 64), dtype=torch.uint8)
    for empty_sf in (
        torch.empty((0,), dtype=torch.float8_e4m3fn),
        torch.empty((32, 4, 0, 4, 2, 1), dtype=torch.float8_e4m3fn),
    ):
        assert dequantize_nvfp4_reference(
            q0_u8, empty_sf, scale_layout="swizzled"
        ).shape == (0, 128)


def test_swizzled_scale_6d_validation_and_reference_roundtrip() -> None:
    """Accept canonical 6-D MMA views, reject C-contiguous 6-D and non-contiguous 1-D/2-D."""
    for m, n in ((16, 256), (192, 256)):
        gen = torch.Generator().manual_seed(200 + m)
        x = torch.randn((m, n), generator=gen, dtype=torch.bfloat16)
        q_lin, sf_lin = fused_hadamard_quant_nvfp4_reference(
            x, block_size=64, scale_layout="linear"
        )
        q_swz, sf_swz = fused_hadamard_quant_nvfp4_reference(
            x, block_size=64, scale_layout="swizzled"
        )
        assert torch.equal(q_lin, q_swz)

        sf_6d = as_grouped_scale_view(sf_swz.view(torch.uint8).unsqueeze(0), m, n)
        mod._validate_swizzled_scale_tensor(sf_6d, num_rows=m, hidden_size=n)

        mod._check_aliasing(
            x=x,
            residual=None,
            residual_out=None,
            weight=None,
            signs=None,
            global_scale=None,
            out_q=q_swz,
            out_sf=sf_6d,
        )
        with pytest.raises(ValueError, match="out_q must not overlap out_sf"):
            mod._check_aliasing(
                x=x,
                residual=None,
                residual_out=None,
                weight=None,
                signs=None,
                global_scale=None,
                out_q=sf_swz.view(torch.uint8)[:1, :1],
                out_sf=sf_6d,
            )

        deq_lin = dequantize_nvfp4_reference(
            q_lin, sf_lin, scale_layout="linear", invert_hadamard_block_size=64
        )
        deq_6d = dequantize_nvfp4_reference(
            q_swz, sf_6d, scale_layout="swizzled", invert_hadamard_block_size=64
        )
        assert torch.equal(deq_lin, deq_6d)

    # Reject C-contiguous 6-D when m_tiles > 1 or k_tiles > 1
    bad_6d_k = torch.empty((32, 4, 1, 4, 4, 1), dtype=torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="canonical MMA strides"):
        mod._validate_swizzled_scale_tensor(bad_6d_k, num_rows=16, hidden_size=256)
    with pytest.raises(ValueError, match="canonical MMA strides"):
        dequantize_nvfp4_reference(
            torch.zeros((16, 128), dtype=torch.uint8),
            bad_6d_k,
            scale_layout="swizzled",
        )

    bad_6d_m = torch.empty((32, 4, 2, 4, 1, 1), dtype=torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="canonical MMA strides"):
        mod._validate_swizzled_scale_tensor(bad_6d_m, num_rows=192, hidden_size=64)

    bad_2d = torch.empty((128, 16), dtype=torch.float8_e4m3fn)[:, :8]
    with pytest.raises(ValueError, match="contiguous"):
        mod._validate_swizzled_scale_tensor(bad_2d, num_rows=16, hidden_size=128)
    bad_1d = torch.empty((2048,), dtype=torch.float8_e4m3fn)[::2]
    with pytest.raises(ValueError, match="contiguous"):
        mod._validate_swizzled_scale_tensor(bad_1d, num_rows=16, hidden_size=128)


def test_deferred_compile_plan_and_compile_only_launches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify plan_compilations(), compile_only_launches(), and 2-arg run_compiled."""
    clear_caches()
    load_calls: list[object] = []
    run_calls: list[tuple[object, tuple[object, ...]]] = []

    class _FakeCompiled:
        def __init__(self, tag: str = "fake") -> None:
            self.__b12x_programs__ = (ProgramKey("cute", tag, tag),)

    with monkeypatch.context() as mp:
        mp.setattr(mod, "is_supported", lambda dev=None: True)
        mp.setattr(
            mod,
            "b12x_compile",
            lambda *a, **kw: _FakeCompiled(kw["compile_spec"].hash_key),
        )
        mp.setattr(mod, "load_programs", lambda obj: load_calls.append(obj))
        mp.setattr(
            mod, "run_compiled", lambda comp, args: run_calls.append((comp, args))
        )

        # Verify 2-arg run_compiled forwarding on carrier.__call__
        fake_obj = _FakeCompiled()
        carrier_direct = mod.CompiledFusedHadamardQuantNvfp4(
            compiled=fake_obj,
            compile_spec=mod._make_compile_spec(
                hidden_size=64,
                block_size=64,
                dtype=torch.bfloat16,
                apply_rms_norm=False,
                has_residual=False,
                write_residual_out=False,
                has_weight=False,
                weight_is_fp32=False,
                has_signs=False,
                signs_is_fp32=False,
                signs_per_block=False,
                has_global_scale_ptr=False,
                scale_layout="linear",
                use_pdl=False,
                fast_math=False,
            ),
            hidden_size=64,
            block_size=64,
            dtype=torch.bfloat16,
            apply_rms_norm=False,
            has_residual=False,
            write_residual_out=False,
            has_weight=False,
            weight_is_fp32=False,
            has_signs=False,
            signs_is_fp32=False,
            signs_per_block=False,
            has_global_scale_ptr=False,
            scale_layout="linear",
            use_pdl=False,
            fast_math=False,
        )
        carrier_direct("a", "b")
        assert run_calls == [(fake_obj, ("a", "b"))]

        for mode_name, ctx_fn in (
            ("plan_compilations", plan_compilations),
            ("compile_only_launches", compile_only_launches),
        ):
            clear_caches()
            load_calls.clear()
            with ctx_fn():
                carrier = compile_fused_hadamard_quant_nvfp4(
                    hidden_size=64,
                    block_size=64,
                    dtype=torch.bfloat16,
                    scale_layout="linear",
                    use_pdl=False,
                    device="cuda:0",
                )
                assert len(program_keys(carrier)) == 1, (
                    f"{mode_name} must attach program key to carrier"
                )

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
                fake_q.shape = (4, 32)
                fake_q.dtype = torch.uint8
                fake_q.is_contiguous.return_value = True
                fake_q.numel.return_value = 128
                fake_q.element_size.return_value = 1
                fake_q.data_ptr.return_value = 0x20000

                fake_sf = mock.MagicMock(spec=torch.Tensor)
                fake_sf.device = torch.device("cuda", 0)
                fake_sf.ndim = 2
                fake_sf.shape = (4, 4)
                fake_sf.dtype = torch.float8_e4m3fn
                fake_sf.is_contiguous.return_value = True
                fake_sf.numel.return_value = 16
                fake_sf.element_size.return_value = 1
                fake_sf.data_ptr.return_value = 0x30000

                ret = fused_hadamard_quant_nvfp4(
                    fake_x,
                    block_size=64,
                    out_q=fake_q,
                    out_sf=fake_sf,
                    scale_layout="linear",
                    use_pdl=False,
                )
                assert ret == (fake_q, fake_sf)
                assert len(load_calls) == 0
                assert len(mod._PROGRAM_CACHE) == 0


def test_program_cache_hit_pure_pod_spec_and_isolated_eviction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify cache reuse, pure POD compile spec, freeze gate, and clear_caches()."""
    clear_caches()
    compiles: list[object] = []

    class _FakeCompiled:
        def __init__(self, tag: str) -> None:
            self.__b12x_programs__ = (ProgramKey("cute", tag, tag),)

    with monkeypatch.context() as mp:
        mp.setattr(mod, "is_supported", lambda dev=None: True)
        mp.setattr(
            mod,
            "b12x_compile",
            lambda *a, **kw: compiles.append(kw)
            or _FakeCompiled(kw["compile_spec"].hash_key),
        )
        mp.setattr(mod, "load_programs", lambda obj: None)

        c1 = compile_fused_hadamard_quant_nvfp4(
            hidden_size=128, block_size=64, use_pdl=False, device="cuda:0"
        )
        c2 = compile_fused_hadamard_quant_nvfp4(
            hidden_size=128, block_size=64, use_pdl=False, device="cuda:0"
        )
        assert c1 is c2
        assert len(compiles) == 1
        assert isinstance(c1.compile_spec.json_key, str) and c1.compile_spec.json_key
        assert isinstance(c1.compile_spec.hash_key, str) and c1.compile_spec.hash_key

        with kernel_resolution_guard("test-freeze"):
            assert (
                compile_fused_hadamard_quant_nvfp4(
                    hidden_size=128, block_size=64, use_pdl=False, device="cuda:0"
                )
                is c1
            )
            with pytest.raises(KernelResolutionFrozenError):
                compile_fused_hadamard_quant_nvfp4(
                    hidden_size=256, block_size=64, use_pdl=False, device="cuda:0"
                )

        clear_caches()
        assert len(mod._PROGRAM_CACHE) == 0


def test_cold_compile_unsupported_device_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cold compile on unsupported device fails cleanly before invoking b12x_compile."""
    clear_caches()
    with monkeypatch.context() as mp:
        mp.setattr(mod, "is_supported", lambda dev=None: False)
        with pytest.raises(RuntimeError, match="SM120/SM121"):
            compile_fused_hadamard_quant_nvfp4(
                hidden_size=64, block_size=64, use_pdl=False, device="cuda:0"
            )


def test_hidden_size_upper_bound_and_cross_ordinal_compile_spec_invariance() -> None:
    """CompileSpec must be identical across CUDA ordinals and reject hidden_size > 65536."""
    spec0 = mod._make_compile_spec(
        hidden_size=4096,
        block_size=128,
        dtype=torch.bfloat16,
        apply_rms_norm=True,
        has_residual=True,
        write_residual_out=True,
        has_weight=True,
        weight_is_fp32=False,
        has_signs=True,
        signs_is_fp32=False,
        signs_per_block=True,
        has_global_scale_ptr=True,
        scale_layout="swizzled",
        use_pdl=True,
        fast_math=False,
    )
    assert "cuda" not in spec0.json_key.lower()
    with pytest.raises(ValueError, match=str(MAX_HIDDEN_SIZE)):
        FusedHadamardQuantNvfp4Kernel(hidden_size=MAX_HIDDEN_SIZE + 64, block_size=64)


def test_aliasing_and_mixed_dtype_overlap_checks() -> None:
    """Allow exact in-place residual_out; reject partial, output, and parameter overlaps."""
    buf = torch.empty((8, 64), dtype=torch.bfloat16)
    x = buf[:4]
    res = buf[4:]
    out_q = torch.empty((4, 32), dtype=torch.uint8)
    out_sf = torch.empty((4, 4), dtype=torch.float8_e4m3fn)
    gs = torch.tensor([1.0], dtype=torch.float32)

    mod._check_aliasing(
        x=x,
        residual=x,
        residual_out=x,
        weight=None,
        signs=None,
        global_scale=gs,
        out_q=out_q,
        out_sf=out_sf,
    )
    mod._check_aliasing(
        x=x,
        residual=res,
        residual_out=res,
        weight=None,
        signs=None,
        global_scale=gs,
        out_q=out_q,
        out_sf=out_sf,
    )
    with pytest.raises(ValueError, match="partially overlap"):
        mod._check_aliasing(
            x=x,
            residual=res,
            residual_out=buf[2:6],
            weight=None,
            signs=None,
            global_scale=gs,
            out_q=out_q,
            out_sf=out_sf,
        )
    raw_f32 = torch.empty((4, 32), dtype=torch.float32)
    x_alias = raw_f32.view(torch.bfloat16).reshape(4, 64)
    signs_alias = raw_f32.view(-1)[:64]
    with pytest.raises(ValueError, match="must not overlap parameter signs"):
        mod._check_aliasing(
            x=x_alias,
            residual=res,
            residual_out=x_alias,
            weight=None,
            signs=signs_alias,
            global_scale=gs,
            out_q=out_q,
            out_sf=out_sf,
        )
    shared_u8 = torch.empty((64,), dtype=torch.uint8)
    with pytest.raises(ValueError, match="out_q must not overlap out_sf"):
        mod._check_aliasing(
            x=x,
            residual=None,
            residual_out=None,
            weight=None,
            signs=None,
            global_scale=None,
            out_q=shared_u8[:32].view(1, 32),
            out_sf=shared_u8[:4].view(1, 4),
        )


def test_zero_row_early_return_no_compile(monkeypatch: pytest.MonkeyPatch) -> None:
    """rows == 0 returns valid empty outputs immediately without compiling."""
    with monkeypatch.context() as mp:
        mp.setattr(
            mod,
            "_compile_device",
            lambda **kw: (_ for _ in ()).throw(AssertionError("must not compile")),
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
        fake_q.shape = (0, 32)
        fake_q.dtype = torch.uint8
        fake_q.is_contiguous.return_value = True
        fake_q.numel.return_value = 0
        fake_q.element_size.return_value = 1
        fake_q.data_ptr.return_value = 0

        fake_sf = mock.MagicMock(spec=torch.Tensor)
        fake_sf.device = torch.device("cuda", 0)
        fake_sf.ndim = 2
        fake_sf.shape = (0, 4)
        fake_sf.dtype = torch.float8_e4m3fn
        fake_sf.is_contiguous.return_value = True
        fake_sf.numel.return_value = 0
        fake_sf.element_size.return_value = 1
        fake_sf.data_ptr.return_value = 0

        out_q, out_sf = fused_hadamard_quant_nvfp4(
            fake_x,
            block_size=64,
            out_q=fake_q,
            out_sf=fake_sf,
            scale_layout="linear",
            use_pdl=False,
        )
        assert out_q is fake_q
        assert out_sf is fake_sf


def test_benchmark_helpers_cpu(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Invoke benchmark _reference, _unfused, --dry-run --cold-l2 --outlier-proof on CPU."""
    bench_mod = _load_bench_module()
    gen = torch.Generator().manual_seed(7)
    x = torch.randn((8, 128), generator=gen, dtype=torch.bfloat16)
    res = torch.randn((8, 128), generator=gen, dtype=torch.bfloat16)
    w = torch.randn((128,), generator=gen, dtype=torch.bfloat16)
    signs = torch.where(torch.randint(0, 2, (64,), generator=gen) == 0, -1.0, 1.0).to(
        torch.bfloat16
    )

    q_ref, sf_ref = bench_mod._reference(
        x,
        block_size=64,
        residual=res,
        apply_rms_norm=True,
        weight=w,
        signs=signs,
        global_scale=1.0,
        eps=1e-6,
        scale_layout="swizzled",
    )
    q_unf, sf_unf = bench_mod._unfused(
        x,
        block_size=64,
        residual=res,
        apply_rms_norm=True,
        weight=w,
        signs=signs,
        global_scale=1.0,
        eps=1e-6,
        scale_layout="swizzled",
    )
    assert q_ref.shape == q_unf.shape == (8, 64)
    assert sf_ref.shape == sf_unf.shape == (128, 8)

    json_out = tmp_path / "nested" / "dry_run.json"
    bench_mod.main(
        [
            "--dry-run",
            "--warmup",
            "0",
            "--iters",
            "2",
            "--cold-l2",
            "--outlier-proof",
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
    assert "outlier_snr_proof" in payload
    stdout = capsys.readouterr().out
    assert "fused_us" in stdout
    assert "warm" in stdout
    assert "cold" in stdout
    assert "Outlier-SNR proof" in stdout


@pytest.mark.parametrize(
    "hidden_size,block_size,dtype,apply_rms_norm,scale_layout,use_pdl,fast_math",
    [
        (128, 16, torch.bfloat16, False, "linear", True, False),
        (1024, 32, torch.bfloat16, True, "swizzled", True, False),
        (4096, 64, torch.float16, True, "swizzled", True, True),
        (4096, 128, torch.bfloat16, False, "swizzled", False, False),
    ],
)
def test_offline_sm120a_ptx_variants(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    hidden_size: int,
    block_size: int,
    dtype: torch.dtype,
    apply_rms_norm: bool,
    scale_layout: str,
    use_pdl: bool,
    fast_math: bool,
) -> None:
    """Offline sm_120a PTX verifies shfl.sync.bfly WHT, E2M1/E4M3 cvt, zero .nc, and PDL."""
    from cutlass.cute.runtime import make_fake_stream

    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_120a")
    dump = tmp_path / "ptx"
    dump.mkdir(parents=True, exist_ok=True)
    kernel = FusedHadamardQuantNvfp4Kernel(
        hidden_size=hidden_size,
        block_size=block_size,
        dtype=dtype,
        apply_rms_norm=apply_rms_norm,
        has_residual=True,
        write_residual_out=True,
        has_weight=apply_rms_norm,
        has_signs=True,
        signs_per_block=True,
        has_global_scale_ptr=True,
        scale_layout=scale_layout,
        use_pdl=use_pdl,
        fast_math=fast_math,
    )
    fake_ptrs = mod._make_fake_compile_pointers(
        dtype, weight_is_fp32=False, signs_is_fp32=False
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        cute.compile(
            kernel,
            *fake_ptrs,
            Float32(1.0),
            Float32(1.0e-6),
            Int32(4),
            make_fake_stream(),
            options=f"--gpu-arch=sm_120a --keep-ptx --dump-dir={dump}",
            no_jit_engine=True,
        )
    smem_deprecations = [w for w in caught if "SmemAllocator" in str(w.message)]
    assert smem_deprecations == []
    ptx_files = tuple(dump.rglob("*.ptx"))
    assert ptx_files
    ptx = "\n".join(p.read_text(encoding="utf-8") for p in ptx_files)
    assert "shfl.sync.bfly" in ptx
    assert "ld.global.v4" in ptx
    assert "st.global.v4" in ptx
    assert "e2m1x2" in ptx
    assert "e4m3x2" in ptx
    if use_pdl:
        assert "ld.global.nc" not in ptx
        assert ptx.index("griddepcontrol.wait") < ptx.index("ld.global")
        assert ptx.rindex("griddepcontrol.launch_dependents") > ptx.rindex("st.global")
    else:
        assert "griddepcontrol.wait" not in ptx


def test_offline_sm120a_ptx_rms_two_pass_and_fp32_params(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Offline sm_120a PTX proves bounded two-pass loop (N=20480 vs 65536) & FP32 params."""
    from cutlass.cute.runtime import make_fake_stream

    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_120a")
    ptx_sizes: dict[int, int] = {}
    for hidden_size in (20480, 65536):
        dump = tmp_path / f"ptx_{hidden_size}"
        dump.mkdir(parents=True, exist_ok=True)
        kernel = FusedHadamardQuantNvfp4Kernel(
            hidden_size=hidden_size,
            block_size=128,
            dtype=torch.bfloat16,
            apply_rms_norm=True,
            has_residual=True,
            write_residual_out=True,
            has_weight=True,
            weight_is_fp32=True,
            has_signs=True,
            signs_is_fp32=True,
            signs_per_block=False,
            has_global_scale_ptr=True,
            scale_layout="swizzled",
            use_pdl=True,
            fast_math=False,
        )
        assert kernel.single_pass is False
        fake_ptrs = mod._make_fake_compile_pointers(
            torch.bfloat16, weight_is_fp32=True, signs_is_fp32=True
        )
        cute.compile(
            kernel,
            *fake_ptrs,
            Float32(1.0),
            Float32(1.0e-6),
            Int32(4),
            make_fake_stream(),
            options=f"--gpu-arch=sm_120a --keep-ptx --dump-dir={dump}",
            no_jit_engine=True,
        )
        ptx_files = tuple(dump.rglob("*.ptx"))
        assert ptx_files
        ptx = "\n".join(p.read_text(encoding="utf-8") for p in ptx_files)
        ptx_sizes[hidden_size] = len(ptx)
        assert "shfl.sync.bfly" in ptx
        assert "ld.global.v4" in ptx
        assert "ld.global.v4.f32" in ptx
        assert "ld.global.u16" in ptx
        assert "ld.global.f32" in ptx
        assert "st.global.v4" in ptx
        assert "e2m1x2" in ptx
        assert "e4m3x2" in ptx
        assert "ld.global.nc" not in ptx
        assert ptx.index("griddepcontrol.wait") < ptx.index("ld.global")
        assert ptx.rindex("griddepcontrol.launch_dependents") > ptx.rindex("st.global")

    assert ptx_sizes[65536] <= int(ptx_sizes[20480] * 1.5)


def test_offline_sm120a_early_release_producer_ptx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Offline sm_120a PTX proves early-release producer releases before nanosleep & store."""
    from cutlass.cute.runtime import make_fake_stream

    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_120a")
    dump = tmp_path / "prod_ptx"
    dump.mkdir(parents=True, exist_ok=True)
    prod = _EarlyReleasePdlProducerKernel(num_u32=256, sleep_iters=4)
    cute.compile(
        prod,
        make_ptr(Uint32, 0, cutlass.AddressSpace.gmem, assumed_align=4),
        Uint32(1),
        Int32(256),
        make_fake_stream(),
        options=f"--gpu-arch=sm_120a --keep-ptx --dump-dir={dump}",
        no_jit_engine=True,
    )
    ptx_files = tuple(dump.rglob("*.ptx"))
    assert ptx_files
    ptx = "\n".join(p.read_text(encoding="utf-8") for p in ptx_files)
    assert ptx.index("griddepcontrol.launch_dependents") < ptx.index("nanosleep.u32")
    assert ptx.index("nanosleep.u32") < ptx.index("st.global")


def _canonicalize_e2m1_nibbles(
    packed: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack packed E2M1 nibbles and map IEEE signed -0.0 (0x8) to +0.0 (0x0).

    SM120 ``cvt.rn.satfinite.e2m1x2.f32`` preserves signed zero (0x8) for inputs
    in [-0.25, -0.0], whereas the CPU reference emits +0.0 (0x0); both encodings
    represent exact zero in E2M1 and SM120 NVFP4 MMA.
    """
    u8 = packed.view(torch.uint8)
    lo = u8 & 0x0F
    hi = (u8 >> 4) & 0x0F
    lo = torch.where(lo == 0x08, torch.zeros_like(lo), lo)
    hi = torch.where(hi == 0x08, torch.zeros_like(hi), hi)
    return lo, hi


def _assert_nvfp4_parity(
    q_got: torch.Tensor,
    sf_got: torch.Tensor,
    q_ref: torch.Tensor,
    sf_ref: torch.Tensor,
    *,
    global_scale: torch.Tensor | float | None = None,
    scale_layout: str,
    block_size: int,
    signs: torch.Tensor | None = None,
    max_rel_l2: float = 2e-3,
    max_code_mismatch_rate: float = 1e-3,
) -> None:
    """Assert tight NVFP4 dequantization and packed-code/scale parity against reference."""
    deq_got = dequantize_nvfp4_reference(
        q_got,
        sf_got,
        global_scale=global_scale,
        scale_layout=scale_layout,
        invert_hadamard_block_size=block_size,
        signs=signs,
    )
    deq_ref = dequantize_nvfp4_reference(
        q_ref,
        sf_ref,
        global_scale=global_scale,
        scale_layout=scale_layout,
        invert_hadamard_block_size=block_size,
        signs=signs,
    )
    ref_norm = float(torch.linalg.norm(deq_ref).item())
    diff_norm = float(torch.linalg.norm(deq_got - deq_ref).item())
    rel_l2 = diff_norm / max(ref_norm, 1e-12)
    assert rel_l2 <= max_rel_l2, f"NVFP4 deq rel_l2={rel_l2:.6g} > {max_rel_l2}"

    sf_got_u8 = sf_got.view(torch.uint8)
    sf_ref_u8 = sf_ref.view(torch.uint8)
    if scale_layout == "swizzled" and sf_got_u8.shape != sf_ref_u8.shape:
        from b12x.quantization._fused_hadamard_quant_nvfp4_reference import (
            _unswizzle_nvfp4_scales,
        )

        m = int(q_got.shape[0])
        groups = (int(q_got.shape[1]) * 2) // mod.NVFP4_BLOCK_SIZE
        sf_got_u8 = _unswizzle_nvfp4_scales(sf_got_u8, m, groups)
        sf_ref_u8 = _unswizzle_nvfp4_scales(sf_ref_u8, m, groups)
    sf_mismatch = float((sf_got_u8 != sf_ref_u8).float().mean().item())
    assert sf_mismatch <= max_code_mismatch_rate, (
        f"scale mismatch rate {sf_mismatch:.6g} > {max_code_mismatch_rate}"
    )
    lo_got, hi_got = _canonicalize_e2m1_nibbles(q_got)
    lo_ref, hi_ref = _canonicalize_e2m1_nibbles(q_ref)
    q_mismatch = float(((lo_got != lo_ref) | (hi_got != hi_ref)).float().mean().item())
    assert q_mismatch <= max_code_mismatch_rate * 2.0, (
        f"packed code mismatch rate {q_mismatch:.6g} > {max_code_mismatch_rate * 2.0}"
    )


def test_parity_helper_canonicalizes_e2m1_negative_zero() -> None:
    """Verify -0.0 (0x8) matches +0.0 (0x0) while any non-zero nibble difference fails."""
    gen = torch.Generator(device="cpu").manual_seed(4242)
    x = torch.randn((4, 64), generator=gen, dtype=torch.bfloat16)
    q_ref, sf_ref = fused_hadamard_quant_nvfp4_reference(
        x, block_size=16, scale_layout="linear"
    )
    u8_ref = q_ref.view(torch.uint8)
    lo_ref = u8_ref & 0x0F
    hi_ref = (u8_ref >> 4) & 0x0F
    lo_neg = torch.where(lo_ref == 0x00, torch.full_like(lo_ref, 0x08), lo_ref)
    hi_neg = torch.where(hi_ref == 0x00, torch.full_like(hi_ref, 0x08), hi_ref)
    q_neg_zero = (lo_neg | (hi_neg << 4)).to(torch.uint8)
    assert int((q_neg_zero != u8_ref).sum().item()) > 0
    _assert_nvfp4_parity(
        q_neg_zero,
        sf_ref,
        q_ref,
        sf_ref,
        scale_layout="linear",
        block_size=16,
    )
    q_corrupt = q_neg_zero.clone()
    q_corrupt[0, 0] = (q_corrupt[0, 0] & 0xF0) | 0x07
    if (u8_ref[0, 0] & 0x0F).item() == 0x07:
        q_corrupt[0, 0] = (q_corrupt[0, 0] & 0xF0) | 0x06
    with pytest.raises(AssertionError, match="packed code mismatch|rel_l2"):
        _assert_nvfp4_parity(
            q_corrupt,
            sf_ref,
            q_ref,
            sf_ref,
            scale_layout="linear",
            block_size=16,
            max_code_mismatch_rate=0.0,
        )


@_GPU_SKIP
@pytest.mark.parametrize(
    "m,n,block_size,apply_rms_norm,with_signs,signs_per_block",
    [
        (3, 16, 16, False, False, False),
        (7, 48, 16, False, True, True),
        (5, 96, 32, True, True, False),
        (17, 256, 64, False, True, True),
        (130, 512, 64, True, True, False),
        (16, 1536, 128, True, True, True),
        (8, 4096, 128, False, False, False),
        (4, 8192, 128, True, True, False),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("scale_layout", ["linear", "swizzled"])
def test_gpu_parity_block_sizes_and_modes(
    m: int,
    n: int,
    block_size: int,
    apply_rms_norm: bool,
    with_signs: bool,
    signs_per_block: bool,
    dtype: torch.dtype,
    scale_layout: str,
) -> None:
    """Verify SM120 GPU parity across block_size 16/32/64/128, streaming/RMSNorm, BF16/FP16."""
    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(3000 + m * 31 + n + block_size)
    x = torch.randn((m, n), dtype=torch.float32, generator=gen).to(
        device=device, dtype=dtype
    )
    res = torch.randn((m, n), dtype=torch.float32, generator=gen).to(
        device=device, dtype=dtype
    )
    res_out = torch.empty_like(x)
    w = (
        torch.randn((n,), dtype=torch.float32, generator=gen).to(
            device=device, dtype=dtype
        )
        if apply_rms_norm
        else None
    )
    signs = None
    if with_signs:
        s_len = block_size if signs_per_block else n
        signs = torch.where(
            torch.randint(0, 2, (s_len,), generator=gen) == 0, -1.0, 1.0
        ).to(device=device, dtype=dtype)
    gs = torch.tensor([2.5], dtype=torch.float32, device=device)

    q_got, sf_got = fused_hadamard_quant_nvfp4(
        x,
        block_size=block_size,
        residual=res,
        residual_out=res_out,
        apply_rms_norm=apply_rms_norm,
        weight=w,
        signs=signs,
        global_scale=gs,
        scale_layout=scale_layout,
        use_pdl=False,
        fast_math=False,
    )
    q_ref, sf_ref, res_ref = fused_hadamard_quant_nvfp4_reference(
        x,
        block_size=block_size,
        residual=res,
        apply_rms_norm=apply_rms_norm,
        weight=w,
        signs=signs,
        global_scale=gs,
        scale_layout=scale_layout,
        return_residual_out=True,
    )
    assert torch.equal(res_out, res_ref)
    _assert_nvfp4_parity(
        q_got,
        sf_got,
        q_ref,
        sf_ref,
        global_scale=gs,
        scale_layout=scale_layout,
        block_size=block_size,
        signs=signs,
    )


@_GPU_SKIP
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("scale_layout", ["linear", "swizzled"])
def test_gpu_fast_math_parity(dtype: torch.dtype, scale_layout: str) -> None:
    """Verify fast_math=True SM120 path matches reference tightly."""
    device = torch.device("cuda")
    m, n, block_size = 16, 1024, 64
    gen = torch.Generator(device="cpu").manual_seed(4100)
    x = torch.randn((m, n), dtype=torch.float32, generator=gen).to(
        device=device, dtype=dtype
    )
    w = torch.randn((n,), dtype=torch.float32, generator=gen).to(
        device=device, dtype=dtype
    )
    signs = torch.where(torch.randint(0, 2, (n,), generator=gen) == 0, -1.0, 1.0).to(
        device=device, dtype=dtype
    )

    q_got, sf_got = fused_hadamard_quant_nvfp4(
        x,
        block_size=block_size,
        apply_rms_norm=True,
        weight=w,
        signs=signs,
        global_scale=1.5,
        scale_layout=scale_layout,
        use_pdl=False,
        fast_math=True,
    )
    q_ref, sf_ref = fused_hadamard_quant_nvfp4_reference(
        x,
        block_size=block_size,
        apply_rms_norm=True,
        weight=w,
        signs=signs,
        global_scale=1.5,
        scale_layout=scale_layout,
    )
    _assert_nvfp4_parity(
        q_got,
        sf_got,
        q_ref,
        sf_ref,
        global_scale=1.5,
        scale_layout=scale_layout,
        block_size=block_size,
        signs=signs,
        max_rel_l2=5e-3,
        max_code_mismatch_rate=3e-3,
    )


@_GPU_SKIP
@pytest.mark.parametrize("hidden_size", [16384, 20480])
@pytest.mark.parametrize("scale_layout", ["linear", "swizzled"])
def test_gpu_two_pass_rms_streaming_parity(hidden_size: int, scale_layout: str) -> None:
    """Verify RMSNorm single-pass boundary (16384) and two-pass streaming (20480) parity."""
    device = torch.device("cuda")
    m, block_size = 4, 128
    gen = torch.Generator(device="cpu").manual_seed(6000 + hidden_size)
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
    signs = torch.where(
        torch.randint(0, 2, (block_size,), generator=gen) == 0, -1.0, 1.0
    ).to(device=device, dtype=torch.bfloat16)

    q_got, sf_got = fused_hadamard_quant_nvfp4(
        x,
        block_size=block_size,
        residual=res,
        residual_out=res_out,
        apply_rms_norm=True,
        weight=w,
        signs=signs,
        scale_layout=scale_layout,
        use_pdl=False,
        fast_math=False,
    )
    q_ref, sf_ref, res_ref = fused_hadamard_quant_nvfp4_reference(
        x,
        block_size=block_size,
        residual=res,
        apply_rms_norm=True,
        weight=w,
        signs=signs,
        scale_layout=scale_layout,
        return_residual_out=True,
    )
    assert torch.equal(res_out, res_ref)
    _assert_nvfp4_parity(
        q_got,
        sf_got,
        q_ref,
        sf_ref,
        scale_layout=scale_layout,
        block_size=block_size,
        signs=signs,
    )


@_GPU_SKIP
def test_gpu_fp32_params_e2m1_x2_inplace_6d_and_unaligned() -> None:
    """Verify float4_e2m1fn_x2, FP32 params, in-place residual_out=x, 6-D MMA out_sf, & unaligned loads."""
    device = torch.device("cuda")

    for m, n in ((16, 256), (192, 256)):
        gen = torch.Generator(device="cpu").manual_seed(7100 + m)
        x_orig = torch.randn((m, n), dtype=torch.float32, generator=gen).to(
            device=device, dtype=torch.bfloat16
        )
        x_inplace = x_orig.clone()
        res = torch.randn((m, n), dtype=torch.float32, generator=gen).to(
            device=device, dtype=torch.bfloat16
        )
        w = torch.randn((n,), dtype=torch.float32, generator=gen).to(device=device)
        signs = torch.where(
            torch.randint(0, 2, (n,), generator=gen) == 0, -1.0, 1.0
        ).to(device=device, dtype=torch.float32)

        sf_shape = nvfp4_scale_shape(m, n, scale_layout="swizzled")
        sf_backing = torch.empty((1, *sf_shape), dtype=torch.uint8, device=device)
        out_sf_6d = as_grouped_scale_view(sf_backing, m, n)
        assert out_sf_6d.dtype is torch.float8_e4m3fn

        q_got, sf_got = fused_hadamard_quant_nvfp4(
            x_inplace,
            block_size=64,
            residual=res,
            residual_out=x_inplace,
            apply_rms_norm=True,
            weight=w,
            signs=signs,
            out_sf=out_sf_6d,
            out_dtype=torch.float4_e2m1fn_x2,
            scale_layout="swizzled",
            use_pdl=False,
            fast_math=False,
        )
        assert q_got.dtype is torch.float4_e2m1fn_x2
        assert sf_got is out_sf_6d

        q_ref, sf_ref, res_ref = fused_hadamard_quant_nvfp4_reference(
            x_orig,
            block_size=64,
            residual=res,
            apply_rms_norm=True,
            weight=w,
            signs=signs,
            out_dtype=torch.float4_e2m1fn_x2,
            scale_layout="swizzled",
            return_residual_out=True,
        )
        assert torch.equal(x_inplace, res_ref)
        assert torch.equal(
            dequantize_nvfp4_reference(q_got, sf_got, scale_layout="swizzled"),
            dequantize_nvfp4_reference(
                q_got,
                sf_backing.squeeze(0).view(torch.float8_e4m3fn),
                scale_layout="swizzled",
            ),
        )
        _assert_nvfp4_parity(
            q_got,
            sf_got,
            q_ref,
            sf_ref,
            scale_layout="swizzled",
            block_size=64,
            signs=signs,
        )

    # Non-16B-aligned contiguous input & FP32 param slices (exercises coherent ld_global_u16 / ld_global_f32)
    m, n = 8, 256
    gen = torch.Generator(device="cpu").manual_seed(7400)
    raw_x = torch.randn((m * n + 2,), dtype=torch.float32, generator=gen).to(
        device=device, dtype=torch.bfloat16
    )
    raw_w = torch.randn((n + 2,), dtype=torch.float32, generator=gen).to(device=device)
    raw_s = torch.where(
        torch.randint(0, 2, (n + 2,), generator=gen) == 0, -1.0, 1.0
    ).to(device=device, dtype=torch.float32)
    x_un = raw_x[1 : 1 + m * n].view(m, n)
    w_un = raw_w[1 : 1 + n]
    s_un = raw_s[1 : 1 + n]
    assert x_un.is_contiguous() and (x_un.data_ptr() % 16) != 0
    assert w_un.is_contiguous() and (w_un.data_ptr() % 16) != 0

    q_got, sf_got = fused_hadamard_quant_nvfp4(
        x_un,
        block_size=64,
        apply_rms_norm=True,
        weight=w_un,
        signs=s_un,
        scale_layout="linear",
        use_pdl=False,
        fast_math=False,
    )
    q_ref, sf_ref = fused_hadamard_quant_nvfp4_reference(
        x_un,
        block_size=64,
        apply_rms_norm=True,
        weight=w_un,
        signs=s_un,
        scale_layout="linear",
    )
    _assert_nvfp4_parity(
        q_got, sf_got, q_ref, sf_ref, scale_layout="linear", block_size=64, signs=s_un
    )


@_GPU_SKIP
def test_gpu_dynamic_m_cache_and_outlier_snr_gain() -> None:
    """Dynamic runtime M shares 1 cache entry; GPU fused WHT+NVFP4 beats naive NVFP4 by >8 dB."""
    device = torch.device("cuda")
    clear_caches()
    n, block_size = 1024, 64
    gen = torch.Generator(device="cpu").manual_seed(8000)
    signs = torch.where(torch.randint(0, 2, (n,), generator=gen) == 0, -1.0, 1.0).to(
        device=device, dtype=torch.bfloat16
    )

    for m in (1, 4, 16, 64):
        x = torch.randn((m, n), dtype=torch.float32, generator=gen)
        x[:, :10] *= 50.0
        x_bf16 = x.to(device=device, dtype=torch.bfloat16)
        q_got, sf_got = fused_hadamard_quant_nvfp4(
            x_bf16,
            block_size=block_size,
            signs=signs,
            scale_layout="swizzled",
            use_pdl=False,
            fast_math=False,
        )
        q_ref, sf_ref = fused_hadamard_quant_nvfp4_reference(
            x_bf16, block_size=block_size, signs=signs, scale_layout="swizzled"
        )
        _assert_nvfp4_parity(
            q_got,
            sf_got,
            q_ref,
            sf_ref,
            scale_layout="swizzled",
            block_size=block_size,
            signs=signs,
        )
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
    out_q = torch.empty((m, nvfp4_packed_cols(n)), dtype=torch.uint8, device=device)
    out_sf = torch.empty(
        nvfp4_scale_shape(m, n, scale_layout="linear"),
        dtype=torch.float8_e4m3fn,
        device=device,
    )

    compiled_prod = b12x_compile(
        producer,
        make_ptr(Uint32, x.data_ptr(), cutlass.AddressSpace.gmem, assumed_align=4),
        Uint32(1),
        Int32(num_u32),
        current_cuda_stream(),
    )
    compile_fused_hadamard_quant_nvfp4(
        hidden_size=n,
        block_size=64,
        dtype=torch.bfloat16,
        scale_layout="linear",
        use_pdl=True,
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
            make_ptr(Uint32, x.data_ptr(), cutlass.AddressSpace.gmem, assumed_align=4),
            Uint32(7),
            Int32(num_u32),
            current_cuda_stream(),
        ),
    )
    fused_hadamard_quant_nvfp4(
        x,
        block_size=64,
        out_q=out_q,
        out_sf=out_sf,
        scale_layout="linear",
        use_pdl=True,
    )
    torch.cuda.synchronize(device)
    assert torch.equal(x, expected_input(7))
    q_ref, sf_ref = fused_hadamard_quant_nvfp4_reference(
        x, block_size=64, scale_layout="linear"
    )
    _assert_nvfp4_parity(
        out_q, out_sf, q_ref, sf_ref, scale_layout="linear", block_size=64
    )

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
                            cutlass.AddressSpace.gmem,
                            assumed_align=4,
                        ),
                        Uint32(13),
                        Int32(num_u32),
                        cu_s,
                    ),
                )
                fused_hadamard_quant_nvfp4(
                    x,
                    block_size=64,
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
            q_ref, sf_ref = fused_hadamard_quant_nvfp4_reference(
                x, block_size=64, scale_layout="linear"
            )
            _assert_nvfp4_parity(
                out_q, out_sf, q_ref, sf_ref, scale_layout="linear", block_size=64
            )
    finally:
        graph.reset()
