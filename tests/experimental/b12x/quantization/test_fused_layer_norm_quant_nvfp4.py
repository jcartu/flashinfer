# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, offline SM120a PTX, and SM120 GPU tests for FusedLayerNormQuantNvfp4Kernel."""

from __future__ import annotations

import weakref

from contextlib import nullcontext
import json
from pathlib import Path
import re

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32, dsl_user_op
from cutlass._mlir.dialects import llvm
import pytest
import torch

from b12x._lib import compile_plan, program_cache
from b12x._lib.compile_plan import (
    DeferredCuTeKernel,
    ProgramKey,
    compile_only_launches,
    observe_programs,
    plan_compilations,
    retain_compiled_programs,
)
from b12x._lib.intrinsics.math import align_up
from b12x._lib.intrinsics.memory import get_ptr_as_int64, ld_global_u32, st_global_u32
from b12x._lib.intrinsics.reference import quantize_grouped_nvfp4_torch
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr
from b12x.preparation import PreparationSession, PreparedCall
from b12x.quantization import _fused_layer_norm_quant_nvfp4 as mod
from b12x.quantization import nvfp4
from b12x.quantization._fused_layer_norm_quant_nvfp4 import (
    FUSED_LAYERNORM_NVFP4_COMPILE_ID,
    FusedLayerNormQuantNvfp4Kernel,
    allocate_outputs,
    cache_size,
    clear_caches,
    compile_fused_layer_norm_quant_nvfp4,
    fused_layer_norm_quant_nvfp4,
    is_supported,
    make_compile_args,
    scale_storage_shape,
)
from b12x.quantization._fused_layer_norm_quant_nvfp4_reference import (
    _quantize_nvfp4_blocks_torch,
    dequantize_nvfp4,
    fused_layer_norm_quant_nvfp4_reference,
)
from ..conftest import require_b12x

# ---------------------------------------------------------------------------
# Module-top-level early-release PDL producer (safe under postponed annotations)
# ---------------------------------------------------------------------------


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


class _EarlyReleasePdlProducerKernel:
    """Producer that releases PDL dependents BEFORE sleeping and storing consumer input."""

    def __init__(self, *, sleep_steps: int = 6, sleep_ns: int = 1_000_000) -> None:
        self.sleep_steps = int(sleep_steps)
        self.sleep_ns = int(sleep_ns)

    @cute.jit
    def __call__(
        self,
        dst_u32_ptr: cute.Pointer,
        src_u32_ptr: cute.Pointer,
        n_words: Int32,
        stream: cuda.CUstream,
    ) -> None:
        grid_x = (n_words + Int32(255)) // Int32(256)
        dst_t = cute.make_tensor(dst_u32_ptr, cute.make_layout((n_words,), stride=(1,)))
        src_t = cute.make_tensor(src_u32_ptr, cute.make_layout((n_words,), stride=(1,)))
        self.kernel(dst_t, src_t, n_words).launch(
            grid=(grid_x, 1, 1),
            block=(256, 1, 1),
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=False,
        )

    @cute.kernel
    def kernel(
        self,
        dst_u32: cute.Tensor,
        src_u32: cute.Tensor,
        n_words: Int32,
    ) -> None:
        idx = Int32(cute.arch.block_idx()[0]) * Int32(256) + Int32(
            cute.arch.thread_idx()[0]
        )
        # Release dependent consumer early so consumer MUST execute griddepcontrol_wait.
        cute.arch.griddepcontrol_launch_dependents()
        for _ in cutlass.range_constexpr(self.sleep_steps):
            _nanosleep_u32(Int32(self.sleep_ns))
        if idx < n_words:
            val = Uint32(ld_global_u32(get_ptr_as_int64(src_u32, Int64(idx))))
            st_global_u32(get_ptr_as_int64(dst_u32, Int64(idx)), val)


def _independent_fp64_oracle(
    *,
    x: torch.Tensor,
    residual: torch.Tensor | None = None,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Independent pure-FP64 LayerNorm + affine + AdaLN oracle (pre-quantization)."""
    h = x.to(torch.float64)
    if residual is not None:
        h = h + residual.to(torch.float64)
    mean = h.mean(dim=-1, keepdim=True)
    var = (h - mean).pow(2).mean(dim=-1, keepdim=True)
    y = (h - mean) / torch.sqrt(var + float(eps))
    if weight is not None:
        y = y * weight.to(torch.float64).unsqueeze(0)
    if bias is not None:
        y = y + bias.to(torch.float64).unsqueeze(0)
    m = int(x.shape[0])
    if scale is not None:
        b = int(scale.shape[0])
        y = y * (1.0 + scale.to(torch.float64).repeat_interleave(m // b, dim=0))
    if shift is not None:
        b = int(shift.shape[0])
        y = y + shift.to(torch.float64).repeat_interleave(m // b, dim=0)
    return y


def _assert_no_negative_zero_nibbles(out_fp4: torch.Tensor) -> None:
    u8 = out_fp4.view(torch.uint8)
    lo = u8 & 0x0F
    hi = (u8 >> 4) & 0x0F
    assert int(torch.count_nonzero(lo == 0x08).item()) == 0
    assert int(torch.count_nonzero(hi == 0x08).item()) == 0


def _assert_swizzled_padding_zero(out_scales: torch.Tensor, *, m: int, n: int) -> None:
    u8_flat = out_scales.view(torch.uint8).reshape(-1)
    num_blocks = n // 16
    rows_padded = align_up(m, 128) if m > 0 else 0
    cols_padded = align_up(num_blocks, 4)
    k_tiles = cols_padded // 4
    assert u8_flat.numel() == rows_padded * cols_padded
    for r in range(rows_padded):
        rt = r // 128
        rit = r % 128
        im = rit // 32
        om = rit % 32
        for c in range(cols_padded):
            if r < m and c < num_blocks:
                continue
            kt = c // 4
            ik = c % 4
            idx = (rt * k_tiles + kt) * 512 + om * 16 + im * 4 + ik
            assert int(u8_flat[idx].item()) == 0, (
                f"non-zero padding byte at logical ({r}, {c}), flat {idx}"
            )


def _offline_compile_to_ptx(
    kernel: object,
    compile_args: tuple[object, ...],
    dump_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> str:
    dump_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_120a")
    cute.compile(
        kernel,
        *compile_args,
        cute.runtime.make_fake_stream(),
        options=f"--gpu-arch=sm_120a --keep-ptx --dump-dir={dump_dir}",
        no_jit_engine=True,
    )
    ptx_files = sorted(dump_dir.glob("*.ptx"))
    assert ptx_files, f"no PTX emitted into {dump_dir}"
    return "\n".join(p.read_text(encoding="utf-8") for p in ptx_files)


def _ptx_instruction_lines(ptx: str) -> list[str]:
    lines: list[str] = []
    for raw in ptx.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith(("//", ".", "{", "}")):
            continue
        lines.append(stripped)
    return lines


def _extract_kernel_entry_ptx(ptx: str) -> list[str]:
    entries = ptx.split(".visible .entry ")
    assert len(entries) >= 2, "expected at least one .visible .entry in PTX"
    return _ptx_instruction_lines(entries[-1])


# ---------------------------------------------------------------------------
# CPU Contract Tests
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_is_supported_cpu_and_ordinal_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Works identically on CPU-only and live SM120 hosts by isolating CUDA probes.
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: False)
        mp.setattr(torch.cuda, "device_count", lambda: 0)
        mp.setattr(mod, "default_is_supported", lambda *_a, **_kw: False)
        for valid_dev in (None, "cuda", 0, "cuda:0", torch.device("cuda", 0)):
            assert is_supported(valid_dev) is False

    # Simulated 2-GPU supported host: verify delegation and malformed/wrapping rejections.
    delegated: list[object] = []

    def _fake_default(dev=None):
        delegated.append(dev)
        return True

    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setattr(torch.cuda, "device_count", lambda: 2)
        mp.setattr(mod, "default_is_supported", _fake_default)

        for ok_dev in (
            None,
            "cuda",
            0,
            1,
            "cuda:0",
            "cuda:1",
            torch.device("cuda"),
            torch.device("cuda", 0),
            torch.device("cuda", 1),
        ):
            assert is_supported(ok_dev) is True
        assert len(delegated) == 9

        # Every malformed, bool, out-of-range, or signed-int8-wrapping device returns False.
        delegated.clear()
        for bad_dev in (
            True,
            False,
            -1,
            2,
            127,
            128,
            256,
            1024,
            "cpu",
            "mps",
            "",
            "cuda:",
            "cuda:-1",
            "cuda:+0",
            "cuda:00",
            "cuda:01",
            "cuda:0\n",
            "cuda:0 ",
            "cuda: 0",
            "cuda:2",
            "cuda:128",
            "cuda:256",
            "cuda:999999999999",
            "cuda:abc",
            "cuda:\u00b2",
            torch.device("cpu"),
            1.5,
            object(),
        ):
            assert is_supported(bad_dev) is False, f"expected False for {bad_dev!r}"
        assert delegated == []


@pytest.mark.cpu_only
def test_static_validation_bool_int32_and_device_rejection_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_caches()
    compile_called = False

    def _unexpected_compile(*_a, **_kw):
        nonlocal compile_called
        compile_called = True
        raise AssertionError("b12x_compile should not be reached on invalid args")

    monkeypatch.setattr(mod, "b12x_compile", _unexpected_compile)

    # Strict non-bool ints & geometry checks before touching device or compiler.
    for bad_n in (True, False, 0, -16, 15, 17, 24, 40, (1 << 31)):
        with pytest.raises(ValueError):
            compile_fused_layer_norm_quant_nvfp4(hidden_size=bad_n, device="cuda:0")
    with pytest.raises(ValueError, match="has_residual_out"):
        compile_fused_layer_norm_quant_nvfp4(
            hidden_size=64, has_residual=False, has_residual_out=True, device="cuda:0"
        )
    with pytest.raises(ValueError, match="scale_layout"):
        compile_fused_layer_norm_quant_nvfp4(
            hidden_size=64, scale_layout="bogus", device="cuda:0"
        )
    with pytest.raises(TypeError, match="use_pdl"):
        compile_fused_layer_norm_quant_nvfp4(
            hidden_size=64,
            use_pdl=1,
            device="cuda:0",  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="fast_math"):
        compile_fused_layer_norm_quant_nvfp4(
            hidden_size=64,
            fast_math=0,
            device="cuda:0",  # type: ignore[arg-type]
        )

    # Device ordinal rejections (including Torch 2.14.1 int8 wrap 'cuda:256').
    for bad_dev in (
        True,
        False,
        -1,
        128,
        256,
        "cuda:00",
        "cuda:0\n",
        "cuda:128",
        "cuda:256",
        "cpu",
    ):
        with pytest.raises(ValueError, match="device"):
            compile_fused_layer_norm_quant_nvfp4(hidden_size=64, device=bad_dev)

    # Signed int32 limit for padded swizzled shapes: align_up(2**31 - 1, 128) = 2**31.
    with pytest.raises(ValueError, match="Int32"):
        scale_storage_shape((1 << 31) - 1, 64, scale_layout="swizzled")
    with pytest.raises(ValueError, match="int"):
        scale_storage_shape(True, 64, scale_layout="linear")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="int"):
        scale_storage_shape(16, True, scale_layout="linear")  # type: ignore[arg-type]

    # Invalid eps values.
    for bad_eps in (True, False, 0.0, -1e-5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="eps"):
            fused_layer_norm_quant_nvfp4_reference(
                x=torch.ones((2, 16), dtype=torch.bfloat16),
                global_scale=torch.ones((1,), dtype=torch.float32),
                eps=bad_eps,  # type: ignore[arg-type]
            )

    assert compile_called is False


@pytest.mark.cpu_only
def test_aliasing_guards_partial_mixed_dtype_parameter_and_scalar_cpu() -> None:
    m, n = 4, 32
    gs = torch.ones((1,), dtype=torch.float32)

    def _call_validate(**kw):
        mod._validate_runtime_inputs(
            eps=1e-5,
            scale_layout="linear",
            use_pdl=False,
            fast_math=False,
            require_cuda=False,
            **kw,
        )

    # 1. Real contiguous mixed-dtype alias: x_f32.view(torch.bfloat16) sharing exact storage.
    x_f32 = torch.randn((m, n // 2), dtype=torch.float32)
    x_bf16 = x_f32.view(torch.bfloat16)
    assert x_bf16.is_contiguous() and x_bf16.shape == (m, n)
    assert x_bf16.data_ptr() == x_f32.data_ptr()
    out_fp4_mixed = x_f32.view(torch.uint8).reshape(-1)[: m * (n // 2)].view(m, n // 2)
    assert (
        out_fp4_mixed.is_contiguous() and out_fp4_mixed.data_ptr() == x_bf16.data_ptr()
    )
    out_sf_ok = torch.empty((m, n // 16), dtype=torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="out_fp4.*overlap.*x"):
        _call_validate(
            x=x_bf16,
            global_scale=gs,
            out_fp4=out_fp4_mixed,
            out_scales=out_sf_ok,
            residual=None,
            residual_out=None,
            weight=None,
            bias=None,
            shift=None,
            scale=None,
        )

    # 2. Real contiguous mixed-dtype residual_out overlap with x (same storage, different dtype).
    backing_f32 = torch.randn((m, n), dtype=torch.float32)
    res_bf16 = backing_f32.view(torch.bfloat16).reshape(2 * m, n)[:m]
    assert res_bf16.is_contiguous()
    res_out_partial = backing_f32.view(torch.bfloat16).reshape(2 * m, n)[1 : m + 1]
    assert res_out_partial.is_contiguous()
    out_fp4_ok, out_sf_ok = allocate_outputs(m, n, scale_layout="linear", device="cpu")
    with pytest.raises(ValueError, match="residual_out partially or mixed-dtype"):
        _call_validate(
            x=res_bf16,
            global_scale=gs,
            out_fp4=out_fp4_ok,
            out_scales=out_sf_ok,
            residual=torch.randn((m, n), dtype=torch.bfloat16),
            residual_out=res_out_partial,
            weight=None,
            bias=None,
            shift=None,
            scale=None,
        )

    # 3. Exact same-buffer in-place residual_out (residual_out is residual) is ALLOWED.
    x_clean = torch.randn((m, n), dtype=torch.bfloat16)
    res_clean = torch.randn((m, n), dtype=torch.bfloat16)
    _call_validate(
        x=x_clean,
        global_scale=gs,
        out_fp4=out_fp4_ok,
        out_scales=out_sf_ok,
        residual=res_clean,
        residual_out=res_clean,
        weight=None,
        bias=None,
        shift=None,
        scale=None,
    )

    # 4. Parameter overlap (weight / bias / shift / scale overlapping out_fp4, out_scales, or residual_out).
    param_backing = torch.empty((m * n,), dtype=torch.bfloat16)
    weight_alias = param_backing[:n]
    res_out_alias_weight = param_backing.view(m, n)
    assert weight_alias.is_contiguous() and res_out_alias_weight.is_contiguous()
    with pytest.raises(ValueError, match="residual_out.*weight"):
        _call_validate(
            x=x_clean,
            global_scale=gs,
            out_fp4=out_fp4_ok,
            out_scales=out_sf_ok,
            residual=res_clean,
            residual_out=res_out_alias_weight,
            weight=weight_alias,
            bias=None,
            shift=None,
            scale=None,
        )

    shift_backing = torch.empty((2, n), dtype=torch.bfloat16)
    out_sf_alias_shift = (
        shift_backing.view(torch.uint8).reshape(-1)[: m * (n // 16)].view(m, n // 16)
    )
    assert out_sf_alias_shift.is_contiguous()
    with pytest.raises(ValueError, match="out_scales.*shift"):
        _call_validate(
            x=x_clean,
            global_scale=gs,
            out_fp4=out_fp4_ok,
            out_scales=out_sf_alias_shift,
            residual=None,
            residual_out=None,
            weight=None,
            bias=None,
            shift=shift_backing,
            scale=None,
        )

    # 5. Scalar global_scale aliasing (0-D shape=() AND 1-D shape=(1,)).
    gs_0d_alias = (
        out_fp4_ok.view(torch.uint8).reshape(-1)[:4].view(torch.float32).reshape(())
    )
    assert gs_0d_alias.ndim == 0 and gs_0d_alias.is_contiguous()
    with pytest.raises(ValueError, match="out_fp4.*global_scale"):
        _call_validate(
            x=x_clean,
            global_scale=gs_0d_alias,
            out_fp4=out_fp4_ok,
            out_scales=out_sf_ok,
            residual=None,
            residual_out=None,
            weight=None,
            bias=None,
            shift=None,
            scale=None,
        )

    gs_1d_alias = (
        out_sf_ok.view(torch.uint8).reshape(-1)[:4].view(torch.float32).reshape((1,))
    )
    with pytest.raises(ValueError, match="out_scales.*global_scale"):
        _call_validate(
            x=x_clean,
            global_scale=gs_1d_alias,
            out_fp4=out_fp4_ok,
            out_scales=out_sf_ok,
            residual=None,
            residual_out=None,
            weight=None,
            bias=None,
            shift=None,
            scale=None,
        )

    # 6. out_fp4 overlapping out_scales.
    shared_out = torch.empty((m * (n // 2),), dtype=torch.uint8)
    with pytest.raises(ValueError, match="out_fp4 and out_scales"):
        _call_validate(
            x=x_clean,
            global_scale=gs,
            out_fp4=shared_out.view(m, n // 2),
            out_scales=shared_out[: m * (n // 16)].view(m, n // 16),
            residual=None,
            residual_out=None,
            weight=None,
            bias=None,
            shift=None,
            scale=None,
        )

    # 7. residual_out without residual.
    with pytest.raises(ValueError, match="residual_out"):
        _call_validate(
            x=x_clean,
            global_scale=gs,
            out_fp4=out_fp4_ok,
            out_scales=out_sf_ok,
            residual=None,
            residual_out=torch.empty_like(x_clean),
            weight=None,
            bias=None,
            shift=None,
            scale=None,
        )


@pytest.mark.cpu_only
def test_deferred_compile_under_planning_and_compile_only_launches_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_caches()
    load_calls = 0
    compile_calls = 0

    def _spy_load(val):
        nonlocal load_calls
        load_calls += 1
        return val

    def _fake_compile(_kernel, *_args, compile_spec=None, **_kwargs):
        nonlocal compile_calls
        compile_calls += 1
        pk = ProgramKey("cute", f"{compile_calls:064x}", compile_spec.kernel_id)
        return DeferredCuTeKernel(pk, ("deferred", compile_calls))

    monkeypatch.setattr(mod, "b12x_compile", _fake_compile)
    monkeypatch.setattr(mod, "load_programs", _spy_load)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr("b12x._lib.utils.pdl.get_sm_version", lambda *_a, **_kw: 120)

    # 1. Under compile_plan.plan_compilations(): returns DeferredCuTeKernel, no load_programs, no cache entry.
    with plan_compilations() as planned:
        res_plan = compile_fused_layer_norm_quant_nvfp4(
            hidden_size=256, in_dtype=torch.bfloat16, device="cuda:0"
        )
    assert isinstance(res_plan, DeferredCuTeKernel)
    assert load_calls == 0
    assert cache_size() == 0
    assert res_plan.__b12x_programs__[0] in planned

    # 2. Under compile_plan.compile_only_launches(): same guarantees, zero cache poisoning.
    with compile_only_launches() as observed:
        res_col = compile_fused_layer_norm_quant_nvfp4(
            hidden_size=256, in_dtype=torch.bfloat16, device="cuda:0"
        )
    assert isinstance(res_col, DeferredCuTeKernel)
    assert load_calls == 0
    assert cache_size() == 0
    assert res_col.__b12x_programs__[0] in observed
    assert compile_calls == 2


@pytest.mark.cpu_only
def test_compile_spec_pod_deferred_init_cache_recording_and_cold_capture_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_caches()
    init_calls = 0
    captured_specs: list[object] = []
    compile_calls = 0
    capturing_flag = False

    orig_init = FusedLayerNormQuantNvfp4Kernel.__init__

    def _counting_init(self, *args, **kwargs):
        nonlocal init_calls
        init_calls += 1
        return orig_init(self, *args, **kwargs)

    def _fake_compile(_kernel, *_args, compile_spec=None, **_kwargs):
        nonlocal compile_calls
        compile_calls += 1
        captured_specs.append(compile_spec)
        pk = ProgramKey("cute", f"{compile_calls:064x}", compile_spec.kernel_id)
        return compile_plan.CompiledCuTeProgram(lambda *_a: None, pk)

    monkeypatch.setattr(FusedLayerNormQuantNvfp4Kernel, "__init__", _counting_init)
    monkeypatch.setattr(mod, "b12x_compile", _fake_compile)
    monkeypatch.setattr(
        mod, "current_cuda_stream", lambda: cute.runtime.make_fake_stream()
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(mod, "is_supported", lambda *_a, **_kw: True)
    monkeypatch.setattr("b12x._lib.utils.pdl.get_sm_version", lambda *_a, **_kw: 120)
    monkeypatch.setattr(torch.cuda, "device", lambda *_a, **_kw: nullcontext())
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: capturing_flag
    )
    # Isolate global program_cache registries so xdist sibling tests cannot affect eviction counts.
    mod_entries = [
        entry
        for entry in program_cache._MAPPING_CACHES
        if entry[0] is mod._PROGRAM_CACHE
    ]
    assert len(mod_entries) == 1
    monkeypatch.setattr(program_cache, "_CACHES", weakref.WeakSet())
    monkeypatch.setattr(program_cache, "_MAPPING_CACHES", mod_entries)
    monkeypatch.setattr(compile_plan, "_NATIVE_JITS", set())

    # First compile: miss -> constructs kernel once, spec is non-legacy POD without device ordinal.
    first = compile_fused_layer_norm_quant_nvfp4(
        hidden_size=768,
        in_dtype=torch.bfloat16,
        has_residual=True,
        weight_dtype=torch.bfloat16,
        shift_dtype=torch.bfloat16,
        scale_dtype=torch.bfloat16,
        scale_layout="swizzled",
        use_pdl=True,
        fast_math=False,
        device="cuda:0",
    )
    assert init_calls == 1
    assert compile_calls == 1
    assert cache_size() == 1
    spec = captured_specs[0]
    assert spec.legacy is False
    assert spec.kernel_id == FUSED_LAYERNORM_NVFP4_COMPILE_ID
    assert "device" not in spec.json_key

    # Warm cache hit: skips Kernel.__init__ (init_calls stays 1), records program in observers & retention.
    with observe_programs() as observed, retain_compiled_programs() as retained:
        second = compile_fused_layer_norm_quant_nvfp4(
            hidden_size=768,
            in_dtype=torch.bfloat16,
            has_residual=True,
            weight_dtype=torch.bfloat16,
            shift_dtype=torch.bfloat16,
            scale_dtype=torch.bfloat16,
            scale_layout="swizzled",
            use_pdl=True,
            fast_math=False,
            device="cuda:0",
        )
    assert second is first
    assert init_calls == 1
    assert compile_calls == 1
    assert first.__b12x_programs__[0] in observed
    assert id(first) in retained.owners

    # Cold-capture guard: cache miss during capture raises RuntimeError; warm hit succeeds.
    capturing_flag = True
    assert (
        compile_fused_layer_norm_quant_nvfp4(
            hidden_size=768,
            in_dtype=torch.bfloat16,
            has_residual=True,
            weight_dtype=torch.bfloat16,
            shift_dtype=torch.bfloat16,
            scale_dtype=torch.bfloat16,
            scale_layout="swizzled",
            use_pdl=True,
            fast_math=False,
            device="cuda:0",
        )
        is first
    )
    with pytest.raises(RuntimeError, match="CUDA Graph capture"):
        compile_fused_layer_norm_quant_nvfp4(
            hidden_size=1536, in_dtype=torch.bfloat16, device="cuda:0"
        )
    capturing_flag = False

    # While the retention scope object is alive, eviction preserves the retained carrier.
    assert program_cache.evict_unretained(frozenset()) == 0
    assert cache_size() == 1
    del retained
    # Once no retention scope holds it, registered cache eviction drops the entry cleanly.
    assert program_cache.evict_unretained(frozenset()) >= 1
    assert cache_size() == 0

    # Dynamic runtime M/B/S reuse: cache size stays 1 across varying token counts & splits.
    run_calls: list[tuple[int, int]] = []

    def _fake_run(_raw, args):
        run_calls.append((int(args[10]), int(args[11])))

    with monkeypatch.context() as mp:
        mp.setattr(mod, "run_compiled", _fake_run)
        mp.setattr(
            mod,
            "_resolve_cuda_device_for_compile",
            lambda *_a, **_k: (torch.device("cuda", 0), 0),
        )
        for m_val, b_val in ((1, 1), (4, 2), (16, 4), (64, 8), (256, 16)):
            x_cpu = torch.empty((m_val, 256), dtype=torch.bfloat16)
            sh_cpu = torch.empty((b_val, 256), dtype=torch.bfloat16)
            sc_cpu = torch.empty((b_val, 256), dtype=torch.bfloat16)
            gs_cpu = torch.ones((1,), dtype=torch.float32)
            fp4_cpu, sf_cpu = allocate_outputs(
                m_val, 256, scale_layout="swizzled", device="cpu"
            )
            spec_key = mod.validate_layer_norm_nvfp4_geometry(
                hidden_size=256,
                in_dtype=torch.bfloat16,
                shift_dtype=torch.bfloat16,
                scale_dtype=torch.bfloat16,
                scale_layout="swizzled",
                use_pdl=False,
                fast_math=False,
            )
            mp.setattr(
                mod,
                "_validate_runtime_inputs",
                lambda *_a, _m=m_val, _b=b_val, _sk=spec_key, **_k: (
                    _m,
                    256,
                    _m // _b,
                    1e-5,
                    _sk,
                ),
            )
            fused_layer_norm_quant_nvfp4(
                x=x_cpu,
                global_scale=gs_cpu,
                out_fp4=fp4_cpu,
                out_scales=sf_cpu,
                shift=sh_cpu,
                scale=sc_cpu,
                scale_layout="swizzled",
            )
    assert cache_size() == 1
    assert run_calls == [(1, 1), (4, 2), (16, 4), (64, 8), (256, 16)]


@pytest.mark.cpu_only
def test_reference_and_independent_oracle_edge_cases_cpu() -> None:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(777)

    # 1. Non-power-of-two widths (N=48, 80) + M-padding + K-tail zeroing + AdaLN broadcast.
    for m, n, b in ((1, 48, 1), (7, 80, 1), (12, 48, 4), (129, 80, 3)):
        x = torch.randn((m, n), generator=gen, dtype=torch.bfloat16)
        res = torch.randn((m, n), generator=gen, dtype=torch.bfloat16) * 0.25
        w = 1.0 + 0.1 * torch.randn((n,), generator=gen, dtype=torch.bfloat16)
        bias = 0.05 * torch.randn((n,), generator=gen, dtype=torch.bfloat16)
        shift = 0.1 * torch.randn((b, n), generator=gen, dtype=torch.bfloat16)
        scale = 0.1 * torch.randn((b, n), generator=gen, dtype=torch.bfloat16)
        gs = torch.tensor([6.0], dtype=torch.float32)

        fp4_swz, sf_swz, res_out = fused_layer_norm_quant_nvfp4_reference(
            x=x,
            global_scale=gs,
            residual=res,
            weight=w,
            bias=bias,
            shift=shift,
            scale=scale,
            scale_layout="swizzled",
        )
        fp4_lin, sf_lin, _ = fused_layer_norm_quant_nvfp4_reference(
            x=x,
            global_scale=gs,
            residual=res,
            weight=w,
            bias=bias,
            shift=shift,
            scale=scale,
            scale_layout="linear",
        )
        assert torch.equal(fp4_swz, fp4_lin)
        assert res_out is not None
        torch.testing.assert_close(
            res_out, (x.float() + res.float()).to(torch.bfloat16), atol=0.0, rtol=0.0
        )
        _assert_no_negative_zero_nibbles(fp4_swz)
        _assert_swizzled_padding_zero(sf_swz, m=m, n=n)

        dq_swz = dequantize_nvfp4(fp4_swz, sf_swz, gs, scale_layout="swizzled")
        dq_lin = dequantize_nvfp4(fp4_lin, sf_lin, gs, scale_layout="linear")
        torch.testing.assert_close(dq_swz, dq_lin, atol=0.0, rtol=0.0)
        oracle = _independent_fp64_oracle(
            x=x, residual=res, weight=w, bias=bias, shift=shift, scale=scale
        )
        # Dequantized NVFP4 tracks FP64 pre-quant oracle accurately.
        rel_err = (dq_swz - oracle).norm() / oracle.norm().clamp(min=1e-6)
        assert float(rel_err.item()) < 0.12

    # 2. Large DC offset (1000.0 BF16) + tiny residual perturbations:
    #    BF16 addition alone rounds away 0.05 (since ULP(1000.0 in bf16) = 4.0),
    #    whereas FP32/FP64 fused residual preserves the exact perturbation structure.
    dc = torch.full((4, 64), 1000.0, dtype=torch.bfloat16)
    eps_res = (torch.randn((4, 64), generator=gen, dtype=torch.float32) * 0.05).to(
        torch.bfloat16
    )
    assert torch.equal((dc + eps_res), dc), (
        "sanity: BF16 add rounds away small residual"
    )
    gs_dc = torch.tensor([6.0], dtype=torch.float32)
    fp4_dc, sf_dc, _ = fused_layer_norm_quant_nvfp4_reference(
        x=dc, residual=eps_res, global_scale=gs_dc, scale_layout="swizzled"
    )
    dq_dc = dequantize_nvfp4(fp4_dc, sf_dc, gs_dc, scale_layout="swizzled")
    oracle_dc = _independent_fp64_oracle(x=dc, residual=eps_res)
    assert int(torch.count_nonzero(fp4_dc).item()) > 0
    assert float(((dq_dc - oracle_dc).norm() / oracle_dc.norm()).item()) < 0.12

    # 3. Constant input 7.5 -> zero variance, zero norm -> all-zero FP4 and scales.
    const_x = torch.full((3, 48), 7.5, dtype=torch.bfloat16)
    fp4_c, sf_c, _ = fused_layer_norm_quant_nvfp4_reference(
        x=const_x, global_scale=gs_dc, scale_layout="swizzled"
    )
    assert int(torch.count_nonzero(fp4_c).item()) == 0
    assert int(torch.count_nonzero(sf_c.view(torch.uint8)).item()) == 0

    # 4. Exact E2M1 midpoint ties (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0 -> 0, 1, 1, 2, 2, 4, 4).
    # Construct unit-variance zero-mean input [-1, 1, ...] and put exact midpoints in weight!
    tie_x = torch.tensor(
        [[1.0, -1.0] * 8], dtype=torch.float32
    )  # mean=0, var=1, norm=[+1, -1, ...]
    # Choose eps tiny enough that 1/sqrt(1+eps) = 1.0 in fp32 (eps = 1e-12 -> 1.0 in fp32!).
    # Wait: make signs match midpoints and put 6.0 in slot 14, -6.0 in slot 15 so block_max = 6.0!
    mid_targets = [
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
        5.0,
        -5.0,
        6.0,
        -6.0,
    ]
    # Since tie_x[0, i] = +1 (even i) or -1 (odd i), weight[i] = abs(mid_targets[i]) gives exact mid_targets!
    tie_w = torch.tensor([abs(v) for v in mid_targets], dtype=torch.float32)
    tie_gs = torch.tensor(
        [1.0], dtype=torch.float32
    )  # block_max=6 -> scale=1.0 -> value_scale=1.0
    fp4_t, sf_t, _ = fused_layer_norm_quant_nvfp4_reference(
        x=tie_x, weight=tie_w, global_scale=tie_gs, eps=1e-12, scale_layout="linear"
    )
    _assert_no_negative_zero_nibbles(fp4_t)
    dq_t = dequantize_nvfp4(fp4_t, sf_t, tie_gs, scale_layout="linear")[0].tolist()
    expected_ties = [
        0.0,
        0.0,
        1.0,
        -1.0,
        1.0,
        -1.0,
        2.0,
        -2.0,
        2.0,
        -2.0,
        4.0,
        -4.0,
        4.0,
        -4.0,
        6.0,
        -6.0,
    ]
    assert dq_t == expected_ties

    # 5. Zero block, zero global_scale, and saturated block (0x7E clamp, never 0x7F NaN).
    zero_w = torch.zeros((32,), dtype=torch.bfloat16)
    zero_w[16:] = 1.0
    fp4_zb, sf_zb, _ = fused_layer_norm_quant_nvfp4_reference(
        x=torch.randn((2, 32), generator=gen, dtype=torch.bfloat16),
        weight=zero_w,
        global_scale=torch.tensor([6.0], dtype=torch.float32),
        scale_layout="linear",
    )
    assert int(torch.count_nonzero(fp4_zb[:, :8]).item()) == 0
    assert int(torch.count_nonzero(sf_zb.view(torch.uint8)[:, 0]).item()) == 0

    fp4_zgs, sf_zgs, _ = fused_layer_norm_quant_nvfp4_reference(
        x=torch.randn((2, 32), generator=gen, dtype=torch.bfloat16),
        global_scale=torch.tensor([0.0], dtype=torch.float32),
        scale_layout="swizzled",
    )
    assert int(torch.count_nonzero(fp4_zgs).item()) == 0
    assert int(torch.count_nonzero(sf_zgs.view(torch.uint8)).item()) == 0

    fp4_sat, sf_sat, _ = fused_layer_norm_quant_nvfp4_reference(
        x=torch.randn((2, 32), generator=gen, dtype=torch.bfloat16),
        global_scale=torch.tensor([1e6], dtype=torch.float32),
        scale_layout="linear",
    )
    assert torch.all(sf_sat.view(torch.uint8) == 0x7E).item()
    assert torch.all(sf_sat.view(torch.uint8) <= 0x7E).item()

    # 6. Agreement with shipping quantize_grouped_nvfp4_torch on aligned 128x128 BF16.
    x_128 = torch.randn((128, 128), generator=gen, dtype=torch.bfloat16)
    gs_128 = torch.tensor([6.0], dtype=torch.float32)
    fp4_ours, sf_ours, _ = fused_layer_norm_quant_nvfp4_reference(
        x=x_128, global_scale=gs_128, scale_layout="swizzled"
    )
    norm_bf16 = _independent_fp64_oracle(x=x_128).to(torch.float32)
    ref_p, ref_sv = quantize_grouped_nvfp4_torch(
        norm_bf16.unsqueeze(0),
        torch.tensor([128], dtype=torch.int32),
        gs_128,
    )
    ref_scales_u8 = (
        ref_sv.permute(5, 2, 4, 0, 1, 3).contiguous().view(torch.uint8).reshape(128, 8)
    )
    assert torch.equal(sf_ours.view(torch.uint8), ref_scales_u8)
    assert torch.equal(fp4_ours, ref_p[:, :, 0])


@pytest.mark.cpu_only
def test_benchmark_helpers_and_dry_run_json_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from benchmarks.experimental.b12x import (
        bench_fused_layer_norm_quant_nvfp4 as bench,
    )

    # 1. Verify shipping b12x baseline support gating explicitly marks unsupported arms.
    supported = [c for c in bench.DEFAULT_CASES if bench._b12x_unfused_support(c)[0]]
    unsupported = [
        c for c in bench.DEFAULT_CASES if not bench._b12x_unfused_support(c)[0]
    ]
    assert supported and unsupported
    for c in supported:
        assert (
            c.dtype == "bf16"
            and c.m % 128 == 0
            and c.n % 128 == 0
            and c.scale_layout == "swizzled"
        )
    for c in unsupported:
        ok, reason = bench._b12x_unfused_support(c)
        assert not ok and reason is not None and "unavailable" in reason

    # 2. Directly invoke _reference and _unfused_pytorch on realistic nonuniform CPU inputs.
    case = bench.BenchCase(
        "cpu_helper_check", 16, 80, "bf16", True, True, True, True, 4
    )
    inp = bench._make_inputs(case, device=torch.device("cpu"), seed=404)
    ref_fp4, ref_sf, ref_res = bench._reference(
        x=inp["x"],
        global_scale=inp["global_scale"],
        residual=inp["residual"],
        weight=inp["weight"],
        bias=inp["bias"],
        shift=inp["shift"],
        scale=inp["scale"],
        eps=case.eps,
        scale_layout=case.scale_layout,
    )
    eag_fp4, eag_sf, eag_res = bench._unfused_pytorch(
        x=inp["x"],
        global_scale=inp["global_scale"],
        residual=inp["residual"],
        weight=inp["weight"],
        bias=inp["bias"],
        shift=inp["shift"],
        scale=inp["scale"],
        eps=case.eps,
        scale_layout=case.scale_layout,
    )
    assert ref_fp4.shape == eag_fp4.shape == (16, 40)
    assert ref_sf.shape == eag_sf.shape == (128, 8)
    assert ref_res is not None and eag_res is not None
    torch.testing.assert_close(eag_res, ref_res, atol=0.0, rtol=0.0)
    dq_ref = dequantize_nvfp4(
        ref_fp4, ref_sf, inp["global_scale"], scale_layout="swizzled"
    )
    dq_eag = dequantize_nvfp4(
        eag_fp4, eag_sf, inp["global_scale"], scale_layout="swizzled"
    )
    assert float(((dq_ref - dq_eag).norm() / dq_ref.norm()).item()) < 0.05

    # Drive the shipping arm up to its GPU boundary using the CPU grouped quantizer.
    from types import SimpleNamespace

    def quantize_cpu(*, plan, x, global_scale, outputs):
        assert x.dtype == torch.bfloat16 and x.is_contiguous()
        assert (plan.query.rows, plan.query.columns) == x.shape
        values, sf = quantize_grouped_nvfp4_torch(
            x[None], torch.tensor([x.size(0)]), global_scale
        )
        outputs.packed_a_storage = values.contiguous()
        outputs.scale_flat = (
            sf.permute(5, 2, 4, 0, 1, 3).contiguous().view(torch.uint8).flatten()
        )

    with monkeypatch.context() as mp:
        mp.setattr(nvfp4, "run", quantize_cpu)
        x = torch.tensor([1.0, -1.0], dtype=torch.bfloat16).repeat(128, 64)
        gs = torch.tensor([6.0])
        packed, scales, _ = bench._unfused_b12x(
            plan=nvfp4.plan(128, 128), outputs=SimpleNamespace(), x=x, global_scale=gs
        )
        # Unit-normalized values with global scale 6 and block scale 1 encode +6, -6.
        assert packed.shape == (128, 64) and torch.all(packed == 0xF7)
        assert scales.shape == (1024,) and torch.all(scales == 0x38)

    # 3. Verify --dry-run issues ZERO GPU helper queries and creates absent nested JSON dirs.
    def _forbid_gpu(*_a, **_kw):
        raise AssertionError("dry-run must not invoke CUDA/GPU queries")

    monkeypatch.setattr(torch.cuda, "current_device", _forbid_gpu)
    monkeypatch.setattr(torch.cuda, "get_device_properties", _forbid_gpu)
    monkeypatch.setattr(bench, "resolve_l2_flush_bytes", _forbid_gpu)

    warm_json = tmp_path / "nested" / "warm" / "report.json"
    cold_json = tmp_path / "nested" / "cold" / "report.json"
    bench.main(
        [
            "--dry-run",
            "--warmup",
            "0",
            "--iters",
            "5",
            "--filter",
            "n4096",
            "--json-out",
            str(warm_json),
        ]
    )
    bench.main(
        [
            "--dry-run",
            "--cold-l2",
            "--warmup",
            "0",
            "--filter",
            "n4096",
            "--json-out",
            str(cold_json),
        ]
    )
    warm_data = json.loads(warm_json.read_text(encoding="utf-8"))
    cold_data = json.loads(cold_json.read_text(encoding="utf-8"))
    assert warm_data["mode"] == "dry_run"
    assert warm_data["fast_math"] is False
    assert warm_data["warmup"] == 0
    assert warm_data["l2_flush_bytes"] == 0
    assert cold_data["cold_l2"] is True
    assert cold_data["l2_flush_bytes"] > 0
    assert cold_data["fast_math"] is False


@pytest.mark.cpu_only
def test_offline_sm120a_ptx_pdl_coherency_and_producer_order_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Consumer with use_pdl=True, fast_math=False (full feature fusion, swizzled):
    #    - griddepcontrol.wait strictly before first ld.global and first st.global
    #    - griddepcontrol.launch_dependents strictly after last st.global
    #    - ZERO ld.global.nc
    #    - exact sqrt.rn.f32 and div.rn.f32 present
    k_pdl = FusedLayerNormQuantNvfp4Kernel(
        hidden_size=4096,
        in_dtype="bf16",
        has_residual=True,
        has_residual_out=True,
        weight_dtype="bf16",
        bias_dtype="bf16",
        shift_dtype="bf16",
        scale_dtype="bf16",
        scale_layout="swizzled",
        use_pdl=True,
        fast_math=False,
        vec_io=True,
    )
    ptx_pdl = _offline_compile_to_ptx(
        k_pdl,
        make_compile_args(
            in_dtype="bf16",
            weight_dtype="bf16",
            bias_dtype="bf16",
            shift_dtype="bf16",
            scale_dtype="bf16",
            vec_io=True,
        ),
        tmp_path / "pdl_exact",
        monkeypatch,
    )
    assert "ld.global.nc" not in ptx_pdl, "use_pdl=True must never emit ld.global.nc"
    insts = _extract_kernel_entry_ptx(ptx_pdl)
    wait_idxs = [i for i, l in enumerate(insts) if "griddepcontrol.wait" in l]
    rel_idxs = [
        i for i, l in enumerate(insts) if "griddepcontrol.launch_dependents" in l
    ]
    ld_idxs = [i for i, l in enumerate(insts) if re.search(r"\bld\.global\b", l)]
    st_idxs = [i for i, l in enumerate(insts) if re.search(r"\bst\.global\b", l)]
    assert wait_idxs and rel_idxs and ld_idxs and st_idxs
    assert wait_idxs[0] < ld_idxs[0], "griddepcontrol.wait must precede first ld.global"
    assert wait_idxs[0] < st_idxs[0], "griddepcontrol.wait must precede first st.global"
    assert rel_idxs[-1] > st_idxs[-1], (
        "griddepcontrol.launch_dependents must follow last st.global"
    )
    assert any("sqrt.rn.f32" in l for l in insts)
    assert any("div.rn.f32" in l for l in insts)

    # 2. Consumer with use_pdl=False: no griddepcontrol instructions.
    k_nopdl = FusedLayerNormQuantNvfp4Kernel(
        hidden_size=768,
        in_dtype="bf16",
        scale_layout="linear",
        use_pdl=False,
        fast_math=False,
        vec_io=True,
    )
    ptx_nopdl = _offline_compile_to_ptx(
        k_nopdl,
        make_compile_args(
            in_dtype="bf16",
            weight_dtype="none",
            bias_dtype="none",
            shift_dtype="none",
            scale_dtype="none",
            vec_io=True,
        ),
        tmp_path / "nopdl",
        monkeypatch,
    )
    assert "griddepcontrol" not in ptx_nopdl

    # 3. Consumer with use_pdl=True, fast_math=True, fp16, N=5120 (2 blocks/thread): ZERO ld.global.nc.
    k_fm = FusedLayerNormQuantNvfp4Kernel(
        hidden_size=5120,
        in_dtype="fp16",
        has_residual=True,
        weight_dtype="fp32",
        scale_layout="swizzled",
        use_pdl=True,
        fast_math=True,
        vec_io=True,
    )
    ptx_fm = _offline_compile_to_ptx(
        k_fm,
        make_compile_args(
            in_dtype="fp16",
            weight_dtype="fp32",
            bias_dtype="none",
            shift_dtype="none",
            scale_dtype="none",
            vec_io=True,
        ),
        tmp_path / "pdl_fastmath",
        monkeypatch,
    )
    assert "ld.global.nc" not in ptx_fm
    assert "griddepcontrol.wait" in ptx_fm

    # 4. Unaligned fallback (vec_io=False) on tail width N=48 (1-warp CTA) and 2-pass N=12288.
    k_tail = FusedLayerNormQuantNvfp4Kernel(
        hidden_size=48,
        in_dtype="bf16",
        has_residual=True,
        has_residual_out=True,
        scale_layout="swizzled",
        use_pdl=True,
        fast_math=False,
        vec_io=False,
    )
    ptx_tail = _offline_compile_to_ptx(
        k_tail,
        make_compile_args(
            in_dtype="bf16",
            weight_dtype="none",
            bias_dtype="none",
            shift_dtype="none",
            scale_dtype="none",
            vec_io=False,
        ),
        tmp_path / "tail_unaligned",
        monkeypatch,
    )
    assert "ld.global.nc" not in ptx_tail

    k_large = FusedLayerNormQuantNvfp4Kernel(
        hidden_size=12288,
        in_dtype="fp32",
        has_residual=True,
        has_residual_out=True,
        scale_layout="swizzled",
        use_pdl=True,
        fast_math=False,
        vec_io=True,
    )
    ptx_large = _offline_compile_to_ptx(
        k_large,
        make_compile_args(
            in_dtype="fp32",
            weight_dtype="none",
            bias_dtype="none",
            shift_dtype="none",
            scale_dtype="none",
            vec_io=True,
        ),
        tmp_path / "large_2pass",
        monkeypatch,
    )
    assert "ld.global.nc" not in ptx_large

    # 5. Early-release PDL producer: launch_dependents < nanosleep.u32 < st.global.u32.
    prod = _EarlyReleasePdlProducerKernel(sleep_steps=6, sleep_ns=1_000_000)
    ptx_prod = _offline_compile_to_ptx(
        prod,
        (
            make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
            Int32(256),
        ),
        tmp_path / "producer",
        monkeypatch,
    )
    p_insts = _extract_kernel_entry_ptx(ptx_prod)
    p_rel = [
        i for i, l in enumerate(p_insts) if "griddepcontrol.launch_dependents" in l
    ]
    p_sleep = [i for i, l in enumerate(p_insts) if "nanosleep.u32" in l]
    p_store = [i for i, l in enumerate(p_insts) if "st.global.u32" in l]
    assert p_rel and len(p_sleep) >= 6 and p_store
    assert p_rel[0] < p_sleep[0] < p_store[0]


# ---------------------------------------------------------------------------
# SM120 GPU Tests (skipped cleanly on CPU-only hosts via require_b12x())
# ---------------------------------------------------------------------------


def _rand_on_device(
    shape: tuple[int, ...],
    *,
    dtype: torch.dtype,
    device: torch.device,
    seed: int,
    scale: float = 1.0,
) -> torch.Tensor:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    t = torch.randn(shape, generator=gen, dtype=torch.float32) * scale
    return t.to(device=device, dtype=dtype).contiguous()


@pytest.mark.parametrize(
    (
        "m",
        "n",
        "dtype",
        "layout",
        "has_res",
        "has_res_out",
        "has_aff",
        "has_adaln",
        "batch_size",
    ),
    [
        (1, 48, torch.bfloat16, "swizzled", True, True, True, False, 1),
        (7, 80, torch.bfloat16, "swizzled", False, False, False, True, 1),
        (16, 768, torch.bfloat16, "linear", True, False, True, True, 4),
        (64, 1536, torch.float16, "swizzled", False, False, True, True, 8),
        (129, 2560, torch.bfloat16, "swizzled", True, True, False, True, 3),
        (32, 3072, torch.bfloat16, "swizzled", False, False, True, True, 32),
        (16, 3840, torch.float32, "linear", True, True, True, False, 1),
        (256, 4096, torch.bfloat16, "swizzled", True, True, True, False, 1),
        (64, 5120, torch.bfloat16, "swizzled", True, False, True, True, 4),
        (16, 7168, torch.bfloat16, "swizzled", True, True, True, False, 1),
        (8, 8192, torch.bfloat16, "swizzled", True, True, True, False, 1),
        (4, 12288, torch.bfloat16, "swizzled", True, True, True, False, 1),
    ],
)
def test_gpu_correctness_shapes_layouts_and_dtypes(
    m: int,
    n: int,
    dtype: torch.dtype,
    layout: str,
    has_res: bool,
    has_res_out: bool,
    has_aff: bool,
    has_adaln: bool,
    batch_size: int,
) -> None:
    device = require_b12x()
    x = _rand_on_device((m, n), dtype=dtype, device=device, seed=100 + m + n)
    res = (
        _rand_on_device((m, n), dtype=dtype, device=device, seed=200 + m + n, scale=0.5)
        if has_res
        else None
    )
    res_out = torch.empty_like(x) if has_res_out else None
    w = (
        (
            1.0
            + _rand_on_device((n,), dtype=dtype, device=device, seed=300 + n, scale=0.1)
        ).contiguous()
        if has_aff
        else None
    )
    b = (
        _rand_on_device((n,), dtype=dtype, device=device, seed=400 + n, scale=0.05)
        if has_aff
        else None
    )
    shift = (
        _rand_on_device(
            (batch_size, n), dtype=dtype, device=device, seed=500 + n, scale=0.1
        )
        if has_adaln
        else None
    )
    scale = (
        _rand_on_device(
            (batch_size, n), dtype=dtype, device=device, seed=600 + n, scale=0.1
        )
        if has_adaln
        else None
    )
    gs = torch.tensor([6.0], dtype=torch.float32, device=device)

    out_fp4, out_scales = allocate_outputs(m, n, scale_layout=layout, device=device)
    out_fp4.fill_(0xA5)
    out_scales.view(torch.uint8).fill_(0x5A)

    fused_layer_norm_quant_nvfp4(
        x=x,
        global_scale=gs,
        out_fp4=out_fp4,
        out_scales=out_scales,
        residual=res,
        residual_out=res_out,
        weight=w,
        bias=b,
        shift=shift,
        scale=scale,
        scale_layout=layout,
        use_pdl=False,
        fast_math=False,
    )
    torch.cuda.synchronize(device)

    ref_fp4, ref_sf, ref_res_out = fused_layer_norm_quant_nvfp4_reference(
        x=x,
        global_scale=gs,
        residual=res,
        weight=w,
        bias=b,
        shift=shift,
        scale=scale,
        scale_layout=layout,
    )
    _assert_no_negative_zero_nibbles(out_fp4)
    if layout == "swizzled":
        _assert_swizzled_padding_zero(out_scales, m=m, n=n)
    if res_out is not None and ref_res_out is not None:
        torch.testing.assert_close(res_out, ref_res_out, atol=0.0, rtol=0.0)

    dq_act = dequantize_nvfp4(out_fp4, out_scales, gs, scale_layout=layout)
    dq_ref = dequantize_nvfp4(ref_fp4, ref_sf, gs, scale_layout=layout)
    oracle = _independent_fp64_oracle(
        x=x, residual=res, weight=w, bias=b, shift=shift, scale=scale
    )
    assert torch.isfinite(dq_act).all().item()
    # Exact FP32 anchor-shifted Chan matches FP64 reference tightly.
    rel_vs_ref = float(
        ((dq_act - dq_ref).norm() / dq_ref.norm().clamp(min=1e-6)).item()
    )
    rel_vs_oracle = float(
        ((dq_act - oracle).norm() / oracle.norm().clamp(min=1e-6)).item()
    )
    assert rel_vs_ref < 0.02, f"rel_vs_ref={rel_vs_ref}"
    assert rel_vs_oracle < 0.12, f"rel_vs_oracle={rel_vs_oracle}"


def test_gpu_dc_offset_constant_exact_ties_zero_and_saturated_blocks() -> None:
    device = require_b12x()

    # 1. Large DC offset 1000.0 BF16 + tiny residual perturbations (no cancellation!).
    m, n = 8, 256
    dc = torch.full((m, n), 1000.0, dtype=torch.bfloat16, device=device)
    eps_res = _rand_on_device(
        (m, n), dtype=torch.bfloat16, device=device, seed=801, scale=0.05
    )
    gs = torch.tensor([6.0], dtype=torch.float32, device=device)
    out_fp4, out_sf = allocate_outputs(m, n, scale_layout="swizzled", device=device)
    out_sf.view(torch.uint8).fill_(0xFF)
    fused_layer_norm_quant_nvfp4(
        x=dc, residual=eps_res, global_scale=gs, out_fp4=out_fp4, out_scales=out_sf
    )
    torch.cuda.synchronize(device)
    ref_fp4, ref_sf, _ = fused_layer_norm_quant_nvfp4_reference(
        x=dc, residual=eps_res, global_scale=gs, scale_layout="swizzled"
    )
    _assert_swizzled_padding_zero(out_sf, m=m, n=n)
    dq_act = dequantize_nvfp4(out_fp4, out_sf, gs, scale_layout="swizzled")
    dq_ref = dequantize_nvfp4(ref_fp4, ref_sf, gs, scale_layout="swizzled")
    assert int(torch.count_nonzero(out_fp4).item()) > 0
    assert float(((dq_act - dq_ref).norm() / dq_ref.norm()).item()) < 0.02

    # 2. Constant input 7.5 -> zero variance, exact zero output.
    const_x = torch.full((4, 80), 7.5, dtype=torch.bfloat16, device=device)
    out_fp4_c, out_sf_c = allocate_outputs(
        4, 80, scale_layout="swizzled", device=device
    )
    out_fp4_c.fill_(0xFF)
    out_sf_c.view(torch.uint8).fill_(0xFF)
    fused_layer_norm_quant_nvfp4(
        x=const_x, global_scale=gs, out_fp4=out_fp4_c, out_scales=out_sf_c
    )
    torch.cuda.synchronize(device)
    assert int(torch.count_nonzero(out_fp4_c).item()) == 0
    assert int(torch.count_nonzero(out_sf_c.view(torch.uint8)).item()) == 0

    # 3. Exact E2M1 midpoint ties.
    tie_x = torch.tensor([[1.0, -1.0] * 8], dtype=torch.float32, device=device)
    mid_targets = [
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
        5.0,
        -5.0,
        6.0,
        -6.0,
    ]
    tie_w = torch.tensor(
        [abs(v) for v in mid_targets], dtype=torch.float32, device=device
    )
    tie_gs = torch.tensor([1.0], dtype=torch.float32, device=device)
    fp4_t, sf_t = allocate_outputs(1, 16, scale_layout="linear", device=device)
    fused_layer_norm_quant_nvfp4(
        x=tie_x,
        weight=tie_w,
        global_scale=tie_gs,
        out_fp4=fp4_t,
        out_scales=sf_t,
        eps=1e-12,
        scale_layout="linear",
    )
    torch.cuda.synchronize(device)
    _assert_no_negative_zero_nibbles(fp4_t)
    dq_t = (
        dequantize_nvfp4(fp4_t, sf_t, tie_gs, scale_layout="linear")[0].cpu().tolist()
    )
    assert dq_t == [
        0.0,
        0.0,
        1.0,
        -1.0,
        1.0,
        -1.0,
        2.0,
        -2.0,
        2.0,
        -2.0,
        4.0,
        -4.0,
        4.0,
        -4.0,
        6.0,
        -6.0,
    ]

    # 4. Zero block, zero global_scale, and saturated block (0x7E clamp).
    x_z = _rand_on_device((4, 32), dtype=torch.bfloat16, device=device, seed=802)
    w_z = torch.zeros((32,), dtype=torch.bfloat16, device=device)
    w_z[16:] = 1.0
    fp4_z, sf_z = allocate_outputs(4, 32, scale_layout="linear", device=device)
    fused_layer_norm_quant_nvfp4(
        x=x_z,
        weight=w_z,
        global_scale=gs,
        out_fp4=fp4_z,
        out_scales=sf_z,
        scale_layout="linear",
    )
    torch.cuda.synchronize(device)
    assert int(torch.count_nonzero(fp4_z[:, :8]).item()) == 0
    assert int(torch.count_nonzero(sf_z.view(torch.uint8)[:, 0]).item()) == 0

    gs_zero = torch.tensor([0.0], dtype=torch.float32, device=device)
    fp4_z.fill_(0xFF)
    sf_z.view(torch.uint8).fill_(0xFF)
    fused_layer_norm_quant_nvfp4(
        x=x_z,
        global_scale=gs_zero,
        out_fp4=fp4_z,
        out_scales=sf_z,
        scale_layout="linear",
    )
    torch.cuda.synchronize(device)
    assert int(torch.count_nonzero(fp4_z).item()) == 0
    assert int(torch.count_nonzero(sf_z.view(torch.uint8)).item()) == 0

    gs_sat = torch.tensor([1e6], dtype=torch.float32, device=device)
    fused_layer_norm_quant_nvfp4(
        x=x_z,
        global_scale=gs_sat,
        out_fp4=fp4_z,
        out_scales=sf_z,
        scale_layout="linear",
    )
    torch.cuda.synchronize(device)
    assert torch.all(sf_z.view(torch.uint8) == 0x7E).item()


def test_gpu_unaligned_contiguous_slices_inplace_residual_and_0d_global_scale() -> None:
    device = require_b12x()
    m, n = 6, 80

    # Slice LAST and mutate in-place via mul_ so contiguous unaligned pointers stay unaligned.
    x_buf = _rand_on_device((m * n + 3,), dtype=torch.bfloat16, device=device, seed=901)
    x_buf.mul_(0.5)
    x_unaligned = x_buf[1 : 1 + m * n].view(m, n)
    assert x_unaligned.is_contiguous() and (x_unaligned.data_ptr() % 16) != 0

    res_buf = _rand_on_device(
        (m * n + 5,), dtype=torch.bfloat16, device=device, seed=902
    )
    res_buf.mul_(0.25)
    res_unaligned = res_buf[3 : 3 + m * n].view(m, n)
    assert res_unaligned.is_contiguous() and (res_unaligned.data_ptr() % 16) != 0
    res_orig = res_unaligned.clone()

    fp4_buf = torch.full((m * (n // 2) + 5,), 0xA5, dtype=torch.uint8, device=device)
    out_fp4 = fp4_buf[1 : 1 + m * (n // 2)].view(m, n // 2)
    assert out_fp4.is_contiguous() and (out_fp4.data_ptr() % 8) != 0

    s_rows, s_cols = scale_storage_shape(m, n, scale_layout="swizzled")
    sf_buf = torch.full((s_rows * s_cols + 3,), 0x5A, dtype=torch.uint8, device=device)
    out_sf = (
        sf_buf[1 : 1 + s_rows * s_cols].view(s_rows, s_cols).view(torch.float8_e4m3fn)
    )
    assert out_sf.is_contiguous() and (out_sf.data_ptr() % 16) != 0

    gs_0d = torch.tensor(6.0, dtype=torch.float32, device=device)
    assert gs_0d.ndim == 0

    # Exact in-place residual_out = res_unaligned.
    fused_layer_norm_quant_nvfp4(
        x=x_unaligned,
        residual=res_unaligned,
        residual_out=res_unaligned,
        global_scale=gs_0d,
        out_fp4=out_fp4,
        out_scales=out_sf,
        scale_layout="swizzled",
    )
    torch.cuda.synchronize(device)

    ref_fp4, ref_sf, ref_res = fused_layer_norm_quant_nvfp4_reference(
        x=x_unaligned, residual=res_orig, global_scale=gs_0d, scale_layout="swizzled"
    )
    assert ref_res is not None
    torch.testing.assert_close(res_unaligned, ref_res, atol=0.0, rtol=0.0)
    _assert_swizzled_padding_zero(out_sf, m=m, n=n)
    dq_act = dequantize_nvfp4(out_fp4, out_sf, gs_0d, scale_layout="swizzled")
    dq_ref = dequantize_nvfp4(ref_fp4, ref_sf, gs_0d, scale_layout="swizzled")
    assert float(((dq_act - dq_ref).norm() / dq_ref.norm()).item()) < 0.02


def test_gpu_dynamic_m_cache_reuse_and_cuda_graph_side_stream_replay() -> None:
    device = require_b12x()
    clear_caches()
    n = 768
    gs = torch.tensor([6.0], dtype=torch.float32, device=device)
    w = _rand_on_device((n,), dtype=torch.bfloat16, device=device, seed=1001, scale=0.2)

    # Dynamic M reuse: single cached program across varying M and AdaLN batch splits.
    for m, b in ((1, 1), (4, 2), (16, 4), (64, 8), (256, 16)):
        x = _rand_on_device((m, n), dtype=torch.bfloat16, device=device, seed=1010 + m)
        sh = _rand_on_device(
            (b, n), dtype=torch.bfloat16, device=device, seed=1020 + b, scale=0.1
        )
        sc = _rand_on_device(
            (b, n), dtype=torch.bfloat16, device=device, seed=1030 + b, scale=0.1
        )
        fp4, sf = allocate_outputs(m, n, scale_layout="swizzled", device=device)
        fused_layer_norm_quant_nvfp4(
            x=x,
            global_scale=gs,
            out_fp4=fp4,
            out_scales=sf,
            weight=w,
            shift=sh,
            scale=sc,
        )
    torch.cuda.synchronize(device)
    assert cache_size() == 1

    # Side-stream CUDA Graph capture + 3 replays with mutated inputs and proper stream ordering.
    m, b = 32, 4
    x = _rand_on_device((m, n), dtype=torch.bfloat16, device=device, seed=1100)
    sh = _rand_on_device(
        (b, n), dtype=torch.bfloat16, device=device, seed=1101, scale=0.1
    )
    sc = _rand_on_device(
        (b, n), dtype=torch.bfloat16, device=device, seed=1102, scale=0.1
    )
    fp4, sf = allocate_outputs(m, n, scale_layout="swizzled", device=device)

    side_stream = torch.cuda.Stream(device=device)
    side_stream.wait_stream(torch.cuda.current_stream(device))
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph, stream=side_stream):
            fused_layer_norm_quant_nvfp4(
                x=x,
                global_scale=gs,
                out_fp4=fp4,
                out_scales=sf,
                weight=w,
                shift=sh,
                scale=sc,
            )
        side_stream.synchronize()

        for step in range(3):
            x.copy_(
                _rand_on_device(
                    (m, n), dtype=torch.bfloat16, device=device, seed=1200 + step
                )
            )
            sh.copy_(
                _rand_on_device(
                    (b, n),
                    dtype=torch.bfloat16,
                    device=device,
                    seed=1300 + step,
                    scale=0.1,
                )
            )
            fp4.fill_(0xA5)
            sf.view(torch.uint8).fill_(0x5A)
            # Order host/default-stream mutations strictly before side-stream replay.
            side_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(side_stream):
                graph.replay()
            side_stream.synchronize()

            ref_fp4, ref_sf, _ = fused_layer_norm_quant_nvfp4_reference(
                x=x,
                global_scale=gs,
                weight=w,
                shift=sh,
                scale=sc,
                scale_layout="swizzled",
            )
            _assert_swizzled_padding_zero(sf, m=m, n=n)
            dq_act = dequantize_nvfp4(fp4, sf, gs, scale_layout="swizzled")
            dq_ref = dequantize_nvfp4(ref_fp4, ref_sf, gs, scale_layout="swizzled")
            assert float(((dq_act - dq_ref).norm() / dq_ref.norm()).item()) < 0.02
    finally:
        graph.reset()


def test_gpu_pdl_early_release_producer_chain() -> None:
    """Verify PDL consumer waits for an early-release producer (eager + 3 graph replays)."""
    device = require_b12x()
    m, n = 32, 1024
    n_words = (m * n) // 2  # BF16 pairs packed as uint32 words

    dst_x = torch.full((m, n), -999.0, dtype=torch.bfloat16, device=device)
    src_x = _rand_on_device((m, n), dtype=torch.bfloat16, device=device, seed=2001)
    gs = torch.tensor([6.0], dtype=torch.float32, device=device)
    out_fp4, out_sf = allocate_outputs(m, n, scale_layout="swizzled", device=device)

    producer = _EarlyReleasePdlProducerKernel(sleep_steps=6, sleep_ns=1_000_000)
    with torch.cuda.device(device):
        compiled_producer = cute.compile(
            producer,
            make_ptr(Uint32, dst_x.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Uint32, src_x.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            Int32(n_words),
            current_cuda_stream(),
        )
    compile_fused_layer_norm_quant_nvfp4(
        hidden_size=n,
        in_dtype=torch.bfloat16,
        scale_layout="swizzled",
        use_pdl=True,
        fast_math=False,
        device=device,
    )

    def _run_chain() -> None:
        with torch.cuda.device(device):
            cu_s = current_cuda_stream()
            compiled_producer(
                make_ptr(
                    Uint32, dst_x.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                make_ptr(
                    Uint32, src_x.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                Int32(n_words),
                cu_s,
            )
            fused_layer_norm_quant_nvfp4(
                x=dst_x,
                global_scale=gs,
                out_fp4=out_fp4,
                out_scales=out_sf,
                scale_layout="swizzled",
                use_pdl=True,
                fast_math=False,
            )

    # Eager run.
    dst_x.fill_(-999.0)
    out_fp4.fill_(0xA5)
    out_sf.view(torch.uint8).fill_(0x5A)
    _run_chain()
    torch.cuda.synchronize(device)
    ref_fp4, ref_sf, _ = fused_layer_norm_quant_nvfp4_reference(
        x=src_x, global_scale=gs, scale_layout="swizzled"
    )
    dq_act = dequantize_nvfp4(out_fp4, out_sf, gs, scale_layout="swizzled")
    dq_ref = dequantize_nvfp4(ref_fp4, ref_sf, gs, scale_layout="swizzled")
    assert float(((dq_act - dq_ref).norm() / dq_ref.norm()).item()) < 0.02

    # 3 CUDA-graph replays with mutated producer inputs and re-poisoned destination.
    side_stream = torch.cuda.Stream(device=device)
    side_stream.wait_stream(torch.cuda.current_stream(device))
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph, stream=side_stream):
            _run_chain()
        side_stream.synchronize()

        for step in range(3):
            src_x.copy_(
                _rand_on_device(
                    (m, n), dtype=torch.bfloat16, device=device, seed=2100 + step
                )
            )
            dst_x.fill_(-999.0)
            out_fp4.fill_(0xA5)
            out_sf.view(torch.uint8).fill_(0x5A)
            side_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(side_stream):
                graph.replay()
            side_stream.synchronize()

            ref_fp4, ref_sf, _ = fused_layer_norm_quant_nvfp4_reference(
                x=src_x, global_scale=gs, scale_layout="swizzled"
            )
            _assert_swizzled_padding_zero(out_sf, m=m, n=n)
            dq_act = dequantize_nvfp4(out_fp4, out_sf, gs, scale_layout="swizzled")
            dq_ref = dequantize_nvfp4(ref_fp4, ref_sf, gs, scale_layout="swizzled")
            assert float(((dq_act - dq_ref).norm() / dq_ref.norm()).item()) < 0.02
    finally:
        graph.reset()


def test_gpu_matches_shipping_b12x_nvfp4_tma_on_aligned_bf16() -> None:
    device = require_b12x()
    m, n = 256, 512
    x = _rand_on_device((m, n), dtype=torch.bfloat16, device=device, seed=3001)
    w = (
        1.0
        + _rand_on_device(
            (n,), dtype=torch.bfloat16, device=device, seed=3002, scale=0.1
        )
    ).contiguous()
    b = _rand_on_device(
        (n,), dtype=torch.bfloat16, device=device, seed=3003, scale=0.05
    )
    gs = torch.tensor([6.0], dtype=torch.float32, device=device)

    out_fp4, out_sf = allocate_outputs(m, n, scale_layout="swizzled", device=device)
    fused_layer_norm_quant_nvfp4(
        x=x,
        global_scale=gs,
        out_fp4=out_fp4,
        out_scales=out_sf,
        weight=w,
        bias=b,
        scale_layout="swizzled",
    )
    torch.cuda.synchronize(device)

    y_bf16 = torch.nn.functional.layer_norm(x, (n,), w, b, 1e-5)
    plan = nvfp4.plan(m, n)
    tma_out = nvfp4.allocate_outputs(plan, device=device)
    req = plan.request(
        name="tma_cmp",
        prepare_call=lambda state: PreparedCall(
            run=lambda: state.run(y_bf16, gs, tma_out)
        ),
    )
    with PreparationSession(
        device=device, autotune=False, reclaim_programs=False
    ) as sess:
        sess.prepare((req,))
        nvfp4.run(plan=plan, x=y_bf16, global_scale=gs, outputs=tma_out)
        torch.cuda.synchronize(device)

    dq_fused = dequantize_nvfp4(out_fp4, out_sf, gs, scale_layout="swizzled")
    dq_tma = dequantize_nvfp4(
        tma_out.packed_a_storage.view(m, n // 2),
        tma_out.scale_flat,
        gs,
        scale_layout="swizzled",
    )
    # 1. Fused GPU kernel matches exact FP32-intermediate fused reference tightly.
    ref_fp4, ref_sf, _ = fused_layer_norm_quant_nvfp4_reference(
        x=x, global_scale=gs, weight=w, bias=b, scale_layout="swizzled"
    )
    dq_ref = dequantize_nvfp4(ref_fp4, ref_sf, gs, scale_layout="swizzled")
    rel_fused_ref = float(((dq_fused - dq_ref).norm() / dq_ref.norm()).item())
    assert rel_fused_ref < 0.005, f"fused vs fused ref rel_diff={rel_fused_ref}"

    # 2. Shipping b12x TMA matches our NVFP4 quantizer on identical BF16 inputs.
    bf16_ref_fp4, bf16_ref_sf = _quantize_nvfp4_blocks_torch(
        y_bf16.to(torch.float32), gs, scale_layout="swizzled"
    )
    dq_bf16_ref = dequantize_nvfp4(
        bf16_ref_fp4, bf16_ref_sf, gs, scale_layout="swizzled"
    )
    rel_tma_ref = float(((dq_tma - dq_bf16_ref).norm() / dq_bf16_ref.norm()).item())
    assert rel_tma_ref < 0.015, f"shipping b12x TMA vs BF16 ref rel_diff={rel_tma_ref}"

    # 3. Fused FP32 LN vs unfused BF16-rounded LN differs by ~3.3% due to BF16
    # 7-bit mantissa truncation flipping ~3% of E4M3 block-scale and E2M1 bucket boundaries.
    rel_diff = float(((dq_fused - dq_tma).norm() / dq_tma.norm()).item())
    assert rel_diff < 0.05, f"fused vs shipping b12x TMA rel_diff={rel_diff}"


@pytest.mark.parametrize(
    (
        "m",
        "n",
        "dtype",
        "layout",
        "has_res",
        "has_res_out",
        "has_aff",
        "has_adaln",
        "batch_size",
        "use_pdl",
    ),
    [
        # Single-pass BF16 + residual + AdaLN broadcast + swizzled scales (PDL off & on).
        (64, 1536, torch.bfloat16, "swizzled", True, True, True, True, 4, False),
        (64, 1536, torch.bfloat16, "swizzled", True, True, True, True, 4, True),
        # Single-pass FP16 + affine + linear scales.
        (32, 2560, torch.float16, "linear", False, False, True, False, 1, False),
        # 2-pass streaming (N > 8192) BF16 + residual + swizzled scales.
        (8, 10240, torch.bfloat16, "swizzled", True, True, True, False, 1, False),
        # 2-pass streaming (N > 8192) BF16 + linear scales.
        (4, 12288, torch.bfloat16, "linear", True, False, True, False, 1, False),
    ],
)
def test_gpu_fast_math_numerical_parity(
    m: int,
    n: int,
    dtype: torch.dtype,
    layout: str,
    has_res: bool,
    has_res_out: bool,
    has_aff: bool,
    has_adaln: bool,
    batch_size: int,
    use_pdl: bool,
) -> None:
    """Verify public fast_math=True path (approx rcp/rsqrt + PTX cvt.e2m1x2) on SM120 GPU.

    fast_math=True uses approximate reciprocal/rsqrt and hardware
    cvt.rn.satfinite.e2m1x2.f32 (which can differ from the exact threshold
    ladder at isolated E2M1 midpoints/-0.0), so we enforce finite outputs,
    exact residual_out parity, and the documented < 0.02 L2 relative norm bound
    against the FP64-LayerNorm reference across both 1-pass and 2-pass shapes.
    """
    device = require_b12x()
    x = _rand_on_device((m, n), dtype=dtype, device=device, seed=4100 + m + n)
    res = (
        _rand_on_device(
            (m, n), dtype=dtype, device=device, seed=4200 + m + n, scale=0.5
        )
        if has_res
        else None
    )
    res_out = torch.empty_like(x) if has_res_out else None
    w = (
        (
            1.0
            + _rand_on_device(
                (n,), dtype=dtype, device=device, seed=4300 + n, scale=0.1
            )
        ).contiguous()
        if has_aff
        else None
    )
    b = (
        _rand_on_device((n,), dtype=dtype, device=device, seed=4400 + n, scale=0.05)
        if has_aff
        else None
    )
    shift = (
        _rand_on_device(
            (batch_size, n), dtype=dtype, device=device, seed=4500 + n, scale=0.1
        )
        if has_adaln
        else None
    )
    scale = (
        _rand_on_device(
            (batch_size, n), dtype=dtype, device=device, seed=4600 + n, scale=0.1
        )
        if has_adaln
        else None
    )
    gs = torch.tensor([6.0], dtype=torch.float32, device=device)

    out_fp4, out_scales = allocate_outputs(m, n, scale_layout=layout, device=device)
    out_fp4.fill_(0xA5)
    out_scales.view(torch.uint8).fill_(0x5A)

    fused_layer_norm_quant_nvfp4(
        x=x,
        global_scale=gs,
        out_fp4=out_fp4,
        out_scales=out_scales,
        residual=res,
        residual_out=res_out,
        weight=w,
        bias=b,
        shift=shift,
        scale=scale,
        scale_layout=layout,
        use_pdl=use_pdl,
        fast_math=True,
    )
    torch.cuda.synchronize(device)

    ref_fp4, ref_sf, ref_res = fused_layer_norm_quant_nvfp4_reference(
        x=x,
        global_scale=gs,
        residual=res,
        weight=w,
        bias=b,
        shift=shift,
        scale=scale,
        scale_layout=layout,
    )
    if res_out is not None:
        assert ref_res is not None
        torch.testing.assert_close(res_out, ref_res, atol=0.0, rtol=0.0)

    dq_act = dequantize_nvfp4(out_fp4, out_scales, gs, scale_layout=layout)
    dq_ref = dequantize_nvfp4(ref_fp4, ref_sf, gs, scale_layout=layout)
    oracle = _independent_fp64_oracle(
        x=x, residual=res, weight=w, bias=b, shift=shift, scale=scale
    )
    assert torch.isfinite(dq_act).all().item()
    rel_vs_ref = float(
        ((dq_act - dq_ref).norm() / dq_ref.norm().clamp(min=1e-6)).item()
    )
    rel_vs_oracle = float(
        ((dq_act - oracle).norm() / oracle.norm().clamp(min=1e-6)).item()
    )
    assert rel_vs_ref < 0.02, f"fast_math rel_vs_ref={rel_vs_ref}"
    assert rel_vs_oracle < 0.12, f"fast_math rel_vs_oracle={rel_vs_oracle}"


@pytest.mark.parametrize(
    ("x_dtype", "layout"),
    [
        (torch.bfloat16, "swizzled"),
        (torch.float16, "linear"),
    ],
)
def test_gpu_mixed_fp32_params_with_low_precision_inputs(
    x_dtype: torch.dtype, layout: str
) -> None:
    """Verify fp32 affine/AdaLN parameters with bf16/fp16 activations on SM120 GPU."""
    device = require_b12x()
    m, n, batch_size = 32, 1536, 4
    x = _rand_on_device((m, n), dtype=x_dtype, device=device, seed=5100 + n)
    res = _rand_on_device(
        (m, n), dtype=x_dtype, device=device, seed=5200 + n, scale=0.5
    )
    res_out = torch.empty_like(x)
    w = (
        1.0
        + _rand_on_device(
            (n,), dtype=torch.float32, device=device, seed=5300 + n, scale=0.1
        )
    ).contiguous()
    b = _rand_on_device(
        (n,), dtype=torch.float32, device=device, seed=5400 + n, scale=0.05
    )
    shift = _rand_on_device(
        (batch_size, n), dtype=torch.float32, device=device, seed=5500 + n, scale=0.1
    )
    scale = _rand_on_device(
        (batch_size, n), dtype=torch.float32, device=device, seed=5600 + n, scale=0.1
    )
    gs = torch.tensor([6.0], dtype=torch.float32, device=device)

    out_fp4, out_scales = allocate_outputs(m, n, scale_layout=layout, device=device)
    out_fp4.fill_(0xA5)
    out_scales.view(torch.uint8).fill_(0x5A)

    fused_layer_norm_quant_nvfp4(
        x=x,
        global_scale=gs,
        out_fp4=out_fp4,
        out_scales=out_scales,
        residual=res,
        residual_out=res_out,
        weight=w,
        bias=b,
        shift=shift,
        scale=scale,
        scale_layout=layout,
        use_pdl=False,
        fast_math=False,
    )
    torch.cuda.synchronize(device)

    ref_fp4, ref_sf, ref_res = fused_layer_norm_quant_nvfp4_reference(
        x=x,
        global_scale=gs,
        residual=res,
        weight=w,
        bias=b,
        shift=shift,
        scale=scale,
        scale_layout=layout,
    )
    assert ref_res is not None
    torch.testing.assert_close(res_out, ref_res, atol=0.0, rtol=0.0)

    dq_act = dequantize_nvfp4(out_fp4, out_scales, gs, scale_layout=layout)
    dq_ref = dequantize_nvfp4(ref_fp4, ref_sf, gs, scale_layout=layout)
    oracle = _independent_fp64_oracle(
        x=x, residual=res, weight=w, bias=b, shift=shift, scale=scale
    )
    assert torch.isfinite(dq_act).all().item()
    rel_vs_ref = float(
        ((dq_act - dq_ref).norm() / dq_ref.norm().clamp(min=1e-6)).item()
    )
    rel_vs_oracle = float(
        ((dq_act - oracle).norm() / oracle.norm().clamp(min=1e-6)).item()
    )
    assert rel_vs_ref < 0.02, f"mixed-dtype rel_vs_ref={rel_vs_ref}"
    assert rel_vs_oracle < 0.12, f"mixed-dtype rel_vs_oracle={rel_vs_oracle}"


@pytest.mark.cpu_only
def test_pdl_default_and_unsupported_device_gate_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify opt-in PDL resolution via sm120_consumer_pdl_enabled and cold-compile SM12x gating."""
    clear_caches()
    compile_calls = 0
    seen_pdl: list[bool] = []

    def _fake_compile(kernel, *_args, compile_spec=None, **_kwargs):
        nonlocal compile_calls
        compile_calls += 1
        seen_pdl.append(kernel.use_pdl)
        assert compile_spec is not None
        assert compile_spec.legacy is False
        pk = ProgramKey("cute", f"{compile_calls:064x}", compile_spec.kernel_id)
        if compile_plan.planning() or compile_plan.compile_only_launches_enabled():
            compile_plan.record_program(pk)
            return DeferredCuTeKernel(pk, ("pdl_test", kernel.use_pdl))
        return compile_plan.CompiledCuTeProgram(lambda *_a: None, pk)

    with monkeypatch.context() as mp:
        mp.setattr(mod, "b12x_compile", _fake_compile)
        mp.setattr(mod, "current_cuda_stream", lambda: cute.runtime.make_fake_stream())
        mp.setattr(mod, "raise_if_kernel_resolution_frozen", lambda *_a, **_kw: None)
        mp.setattr(torch.cuda, "is_available", lambda: False)
        mp.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        mp.setattr("b12x._lib.utils.pdl.get_sm_version", lambda *_a, **_kw: 120)
        mp.setattr(torch.cuda, "device", lambda *_a, **_kw: nullcontext())
        mp.setattr(
            mod,
            "_resolve_cuda_device_for_compile",
            lambda *_a, **_kw: (torch.device("cuda", 0), 0),
        )
        mp.delenv("B12X_SM120_CONSUMER_PDL", raising=False)
        mp.delenv("B12X_FUSED_LN_QUANT_NVFP4_PDL", raising=False)

        # 1. Cold compile rejects unsupported non-SM12x devices with RuntimeError.
        mp.setattr(mod, "is_supported", lambda *_a, **_kw: False)
        with pytest.raises(RuntimeError, match="SM120/SM121"):
            compile_fused_layer_norm_quant_nvfp4(
                hidden_size=256, in_dtype=torch.bfloat16, device="cuda:0"
            )

        # 2. Deferred planning() still works on CPU without local SM120 hardware.
        with plan_compilations():
            deferred = compile_fused_layer_norm_quant_nvfp4(
                hidden_size=256, in_dtype=torch.bfloat16, device="cuda:0"
            )
            assert isinstance(deferred, DeferredCuTeKernel)
            assert seen_pdl[-1] is False

        # 3. On SM120+, use_pdl=None defaults False and respects global/op-specific env toggles.
        mp.setattr(mod, "is_supported", lambda *_a, **_kw: True)
        c_default = compile_fused_layer_norm_quant_nvfp4(
            hidden_size=256, in_dtype=torch.bfloat16, device="cuda:0"
        )
        assert c_default.use_pdl is False

        mp.setenv("B12X_SM120_CONSUMER_PDL", "1")
        c_global = compile_fused_layer_norm_quant_nvfp4(
            hidden_size=256, in_dtype=torch.bfloat16, device="cuda:0"
        )
        assert c_global.use_pdl is True

        mp.setenv("B12X_FUSED_LN_QUANT_NVFP4_PDL", "0")
        c_override = compile_fused_layer_norm_quant_nvfp4(
            hidden_size=256, in_dtype=torch.bfloat16, device="cuda:0"
        )
        assert c_override.use_pdl is False
        assert c_override is c_default
    clear_caches()


@pytest.mark.cpu_only
def test_reference_oracle_isolated_from_kernel_compile_sources_cpu() -> None:
    """Verify reference oracles live outside the kernel module so edits do not bust compile cache."""
    from b12x._lib.source_dependencies import callable_sources

    assert "fused_layer_norm_quant_nvfp4_reference" not in mod.__all__
    assert "dequantize_nvfp4" not in mod.__all__
    b12x_root = Path(mod.__file__).resolve().parents[1]
    source_names = {
        Path(path).name
        for _mod_name, path in callable_sources(
            FusedLayerNormQuantNvfp4Kernel, b12x_root
        )
    }
    assert "_fused_layer_norm_quant_nvfp4_reference.py" not in source_names


@pytest.mark.cpu_only
def test_warm_launcher_deduplicates_pdl_geometry_and_device_count_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify warm launcher resolves PDL/geometry once and skips device_count() on live CUDA device."""
    clear_caches()
    spec_key = mod.validate_layer_norm_nvfp4_geometry(
        hidden_size=256,
        in_dtype=torch.bfloat16,
        scale_layout="swizzled",
        use_pdl=False,
        fast_math=False,
    )
    dummy_carrier = mod._CompiledLayerNormNvfp4(
        raw=object(),
        spec=mod.KernelCompileSpec.from_key(
            mod.FUSED_LAYERNORM_NVFP4_COMPILE_ID,
            mod.FUSED_LAYERNORM_NVFP4_COMPILE_VERSION,
            spec_key,
            labels=mod._SPEC_LABELS,
        ),
        hidden_size=256,
        in_dtype="bf16",
        has_residual=False,
        has_residual_out=False,
        weight_dtype="none",
        bias_dtype="none",
        shift_dtype="none",
        scale_dtype="none",
        scale_layout="swizzled",
        use_pdl=False,
        fast_math=False,
        vec_io=True,
        device_index=0,
    )
    with mod._PROGRAM_CACHE_LOCK:
        mod._PROGRAM_CACHE[(0, *spec_key)] = dummy_carrier

    counts = {"pdl": 0, "geom": 0, "dev_count": 0, "resolve_dev": 0, "runs": 0}
    orig_pdl = mod._resolve_use_pdl
    orig_geom = mod.validate_layer_norm_nvfp4_geometry
    orig_validate = mod._validate_runtime_inputs

    def _spy_pdl(use_pdl, device):
        counts["pdl"] += 1
        return orig_pdl(use_pdl, device)

    def _spy_geom(*args, **kwargs):
        counts["geom"] += 1
        return orig_geom(*args, **kwargs)

    def _fail_dev_count():
        counts["dev_count"] += 1
        raise AssertionError("warm launcher should not call torch.cuda.device_count()")

    def _fail_resolve_dev(*_a, **_kw):
        counts["resolve_dev"] += 1
        raise AssertionError(
            "live CUDA tensor should skip _resolve_cuda_device_for_compile"
        )

    x = torch.empty((16, 256), dtype=torch.bfloat16)
    gs = torch.ones((1,), dtype=torch.float32)
    fp4, sf = allocate_outputs(16, 256, scale_layout="swizzled", device="cpu")

    # Part 1: Exercise real _validate_runtime_inputs end-to-end (require_cuda=False on CPU).
    with monkeypatch.context() as mp:
        mp.setattr(mod, "_resolve_use_pdl", _spy_pdl)
        mp.setattr(mod, "validate_layer_norm_nvfp4_geometry", _spy_geom)
        mp.setattr(
            mod,
            "_validate_runtime_inputs",
            lambda **kw: orig_validate(**{**kw, "require_cuda": False}),
        )
        mp.setattr(
            mod,
            "_resolve_cuda_device_for_compile",
            lambda *_a, **_kw: (torch.device("cuda", 0), 0),
        )
        mp.setattr(mod, "_can_use_vec_io", lambda *_a, **_kw: True)
        mp.setattr(mod, "_record_and_retain", lambda *_a, **_kw: None)
        mp.setattr(
            mod,
            "run_compiled",
            lambda _raw, _args: counts.__setitem__("runs", counts["runs"] + 1),
        )
        mp.setattr(mod, "current_cuda_stream", lambda: cute.runtime.make_fake_stream())
        mp.setattr(torch.cuda, "device", lambda *_a, **_kw: nullcontext())
        mp.setattr("b12x._lib.utils.pdl.get_sm_version", lambda *_a, **_kw: 120)
        mp.delenv("B12X_SM120_CONSUMER_PDL", raising=False)
        mp.delenv("B12X_FUSED_LN_QUANT_NVFP4_PDL", raising=False)
        out = fused_layer_norm_quant_nvfp4(
            x=x,
            global_scale=gs,
            out_fp4=fp4,
            out_scales=sf,
            scale_layout="swizzled",
        )
    assert out == (fp4, sf)
    assert counts == {"pdl": 1, "geom": 1, "dev_count": 0, "resolve_dev": 0, "runs": 1}

    # Part 2: Live CUDA device fast path skips _resolve_cuda_device_for_compile & device_count().
    class _LiveCudaProxy:
        def __init__(self, real: torch.Tensor):
            self.device = torch.device("cuda", 0)
            self.dtype = real.dtype
            self.shape = real.shape
            self.data_ptr = real.data_ptr

    fx, fgs, ffp4, fsf = (
        _LiveCudaProxy(x),
        _LiveCudaProxy(gs),
        _LiveCudaProxy(fp4),
        _LiveCudaProxy(sf),
    )
    with monkeypatch.context() as mp:
        mp.setattr(
            mod,
            "_validate_runtime_inputs",
            lambda **_kw: (16, 256, 1, 1e-5, spec_key),
        )
        mp.setattr(mod, "_resolve_cuda_device_for_compile", _fail_resolve_dev)
        mp.setattr(torch.cuda, "device_count", _fail_dev_count)
        mp.setattr(mod, "_can_use_vec_io", lambda *_a, **_kw: True)
        mp.setattr(mod, "_record_and_retain", lambda *_a, **_kw: None)
        mp.setattr(
            mod,
            "run_compiled",
            lambda _raw, _args: counts.__setitem__("runs", counts["runs"] + 1),
        )
        mp.setattr(mod, "current_cuda_stream", lambda: cute.runtime.make_fake_stream())
        mp.setattr(torch.cuda, "device", lambda *_a, **_kw: nullcontext())
        out2 = fused_layer_norm_quant_nvfp4(
            x=fx,  # type: ignore[arg-type]
            global_scale=fgs,  # type: ignore[arg-type]
            out_fp4=ffp4,  # type: ignore[arg-type]
            out_scales=fsf,  # type: ignore[arg-type]
            scale_layout="swizzled",
        )
    clear_caches()
    assert out2 == (ffp4, fsf)
    assert counts == {"pdl": 1, "geom": 1, "dev_count": 0, "resolve_dev": 0, "runs": 2}
