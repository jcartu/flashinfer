# Copyright (c) 2025 by the b12x authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU contract, offline SM120 compile, and SM120 GPU parity tests for FusedMhcCombineNormMxfp8Kernel."""

from __future__ import annotations

import ast
import ctypes
import functools
import inspect
from pathlib import Path
from unittest import mock

import pytest
import torch

import b12x.norm.mhc._fused_mhc_combine_norm_mxfp8 as mod
from b12x._lib.compile_plan import (
    DeferredCuTeKernel,
    compile_only_launches,
    load_programs,
    plan_compilations,
    program_keys,
    retain_compiled_programs,
)
from b12x._lib.program_cache import (
    _MAPPING_CACHES,
    discard_added_programs,
    program_cache_snapshot,
)
from b12x._lib.quant.mxfp8_rows import quantize_mxfp8_rows_cute
from b12x.norm.mhc._fused_mhc_combine_norm_mxfp8 import (
    FUSED_MHC_COMBINE_NORM_MXFP8_MAX_GRID_CTAS,
    FUSED_MHC_COMBINE_NORM_MXFP8_MAX_HIDDEN,
    FUSED_MHC_COMBINE_NORM_MXFP8_MAX_TOKENS,
    FusedMhcCombineNormMxfp8Kernel,
    _compute_runtime_grid_ctas,
    clear_fused_mhc_combine_norm_mxfp8_cache,
    compile_fused_mhc_combine_norm_mxfp8,
    fused_mhc_combine_norm_mxfp8_supported,
    is_supported,
    launch_fused_mhc_combine_norm_mxfp8,
    mxfp8_scale_nbytes,
)
from b12x.norm.mhc._kernels import _run_mhc_collapse_launch


def _make_early_release_copy_producer(n_words: int):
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

    class _EarlyReleaseCopyProducer:
        def __init__(self, words: int):
            self.n_words = int(words)

        @cute.jit
        def __call__(self, src_ptr, dst_ptr, stream):
            grid = (self.n_words + 255) // 256
            self.kernel(src_ptr, dst_ptr).launch(
                grid=(grid, 1, 1), block=(256, 1, 1), stream=stream
            )

        @cute.kernel
        def kernel(self, src_ptr, dst_ptr):
            tid, _, _ = cute.arch.thread_idx()
            bid, _, _ = cute.arch.block_idx()
            idx = Int32(bid) * Int32(256) + Int32(tid)
            # Release dependents BEFORE delaying and writing dst_ptr so a consumer
            # missing griddepcontrol_wait() would observe stale dst_ptr zeros.
            cute.arch.griddepcontrol_launch_dependents()
            for _ in cutlass.range_constexpr(8):
                _nanosleep_u32(Int32(1_000_000))
            if idx < Int32(self.n_words):
                off = Int64(idx) * Int64(4)
                val = ld_global_u32(src_ptr.toint() + off)
                st_global_u32(dst_ptr.toint() + off, val)

    return _EarlyReleaseCopyProducer(n_words)


def _require_sm120() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    dev = torch.device("cuda", torch.cuda.current_device())
    if not is_supported(dev):
        pytest.skip("SM120/SM121 Blackwell GPU required")
    return dev


def _ref_mhc_combine_norm_bf16(
    state: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    pre_mix: torch.Tensor | None,
    eps: float,
    weight_offset: float,
    norm_precision: str,
    round_combined: bool,
    eps_outside_sqrt: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent reference oracle returning (combined_bf16, normed_bf16)."""
    s_f32 = state.to(torch.float32)
    if pre_mix is None:
        comb_f32 = (
            0.25 * s_f32[:, 0, :]
            + 0.25 * s_f32[:, 1, :]
            + 0.25 * s_f32[:, 2, :]
            + 0.25 * s_f32[:, 3, :]
        )
    else:
        pm = pre_mix.to(torch.float32)
        comb_f32 = (
            pm[:, 0:1] * s_f32[:, 0, :]
            + pm[:, 1:2] * s_f32[:, 1, :]
            + pm[:, 2:3] * s_f32[:, 2, :]
            + pm[:, 3:4] * s_f32[:, 3, :]
        )
    comb_bf16 = comb_f32.to(torch.bfloat16)
    x = comb_bf16.to(torch.float32) if round_combined else comb_f32

    eps_f32 = float(ctypes.c_float(eps).value)
    woff_f32 = float(ctypes.c_float(weight_offset).value)

    if norm_precision == "fp64":
        xd = x.to(torch.float64)
        wd = norm_weight.to(torch.float64) + float(woff_f32)
        mean_sq = (xd * xd).mean(dim=-1, keepdim=True)
        if eps_outside_sqrt:
            denom = torch.sqrt(mean_sq) + float(eps_f32)
        else:
            denom = torch.sqrt(mean_sq + float(eps_f32))
        inv_rms = torch.where(denom > 0.0, 1.0 / denom, torch.zeros_like(denom))
        yd = (xd * inv_rms) * wd.unsqueeze(0)
        return comb_bf16, _f64_to_bf16_exact_rn(yd)

    w_f32 = norm_weight.to(torch.float32) + woff_f32
    mean_sq = (x * x).mean(dim=-1, keepdim=True)
    if eps_outside_sqrt:
        denom = torch.sqrt(mean_sq) + eps_f32
        # Match IEEE division semantics even when 1/denom overflows FP32 (subnormal denom)
        normed_x = torch.where(denom > 0.0, x / denom, torch.zeros_like(x))
        normed = normed_x * w_f32.unsqueeze(0)
    else:
        denom = torch.sqrt(mean_sq + eps_f32)
        inv_rms = torch.where(denom > 0.0, 1.0 / denom, torch.zeros_like(denom))
        normed = (x * inv_rms) * w_f32.unsqueeze(0)
    return comb_bf16, normed.to(torch.bfloat16)


def _f64_to_bf16_exact_rn(y_f64: torch.Tensor) -> torch.Tensor:
    """Exact single-rounded IEEE-754 binary64 -> bfloat16 via Boldo-Melquiond round-to-odd."""
    ay = y_f64.abs()
    flt_max = float(torch.finfo(torch.float32).max)
    clamped = torch.clamp(ay, max=flt_max)
    rn = clamped.to(torch.float32)
    rn_i = rn.view(torch.int32)
    # Round toward zero: decrement magnitude by 1 ULP whenever RN rounded upward
    gt = (rn.to(torch.float64) > clamped) & torch.isfinite(y_f64)
    rz_i = torch.where(gt, rn_i - 1, rn_i)
    # Restore sign bit and special values (inf/NaN)
    sign_mask = (y_f64.view(torch.int64) < 0).to(torch.int32) << 31
    rz_signed_i = rz_i | sign_mask
    rz_f32 = torch.where(
        torch.isfinite(y_f64), rz_signed_i.view(torch.float32), y_f64.to(torch.float32)
    )
    # Sticky bit (round-to-odd): if ordered y_f64 != f64(rz_f32), set LSB of FP32
    inexact = torch.isfinite(y_f64) & (y_f64 != rz_f32.to(torch.float64))
    rto_i = torch.where(inexact, rz_f32.view(torch.int32) | 1, rz_f32.view(torch.int32))
    return rto_i.view(torch.float32).to(torch.bfloat16)


def _split_mxfp8_scales(
    scale_buf: torch.Tensor, m: int, hidden_size: int, scale_layout: str
) -> tuple[torch.Tensor, torch.Tensor]:
    groups_k = hidden_size // 32
    if scale_layout == "linear":
        return scale_buf.view(m, groups_k), scale_buf.new_empty((0,))
    k_tiles = hidden_size // 128
    m_tiles = (m + 127) // 128
    logical = (
        scale_buf.view(m_tiles, k_tiles, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .reshape(m_tiles * 128, k_tiles * 4)
    )
    return logical[:m, :groups_k].contiguous(), logical[m:, :].reshape(-1).contiguous()


def _dequantize_mxfp8(fp8: torch.Tensor, live_sf: torch.Tensor) -> torch.Tensor:
    scale_f32 = torch.where(
        live_sf == 0,
        torch.zeros_like(live_sf, dtype=torch.float32),
        torch.ldexp(
            torch.ones_like(live_sf, dtype=torch.float32),
            live_sf.to(torch.int32) - 127,
        ),
    ).repeat_interleave(32, dim=-1)
    return fp8.to(torch.float32) * scale_f32


def _run_mxfp8_rows_oracle(
    normed_bf16: torch.Tensor,
    *,
    scale_layout: str,
    min_amax: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run in-repo b12x quantize_mxfp8_rows_cute as the exact bit-level MXFP8 oracle."""
    m, hd = map(int, normed_bf16.shape)
    src = normed_bf16.contiguous()
    fp8_ref = torch.empty((m, hd), device=src.device, dtype=torch.float8_e4m3fn)
    swiz_bytes = mxfp8_scale_nbytes(m, hd, "swizzled_128x4")
    # Pre-fill swizzled scale buffer with 0x7F so pad rows match our deterministic 0x7F fill.
    sf_mma_ref = torch.full((swiz_bytes,), 0x7F, device=src.device, dtype=torch.uint8)
    sf_rows_ref = (
        torch.empty((m, hd // 32), device=src.device, dtype=torch.uint8)
        if scale_layout == "linear"
        else None
    )
    quantize_mxfp8_rows_cute(
        src,
        fp8_ref,
        sf_rows_ref,
        sf_mma_ref,
        expected_m=m,
        min_amax=min_amax,
    )
    return fp8_ref, (sf_rows_ref if scale_layout == "linear" else sf_mma_ref)


# =============================================================================
# CPU Contract, Validation, AST, Cache, and Offline SM120 Compile Tests
# =============================================================================


def test_supported_gating_and_invalid_ordinals_cpu():
    with mock.patch.object(mod, "default_is_supported", return_value=True) as m_true:
        assert is_supported(None) is True
        m_true.assert_called_once_with(None)
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch.cuda, "device_count", return_value=1),
        mock.patch.object(mod, "default_is_supported", return_value=False) as m_false,
    ):
        assert is_supported("cuda:0") is False
        m_false.assert_called_once_with(torch.device("cuda", 0))
    with pytest.raises(TypeError, match="bool"):
        is_supported(True)
    # Negative, malformed, non-CUDA, or out-of-range device ordinals return False cleanly
    assert is_supported(-1) is False
    assert is_supported(999) is False
    assert is_supported(10**9) is False
    assert is_supported(torch.device("cpu")) is False
    assert is_supported(torch.device("cuda", 999)) is False
    assert is_supported("cpu") is False
    assert is_supported("cuda:999") is False
    assert is_supported("cuda:-1") is False
    assert is_supported("cuda:abc") is False
    assert is_supported("not_a_device") is False

    # compile rejects out-of-range device_ordinal when CUDA is available
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch.cuda, "device_count", return_value=1),
    ):
        with pytest.raises(ValueError, match="out of range"):
            compile_fused_mhc_combine_norm_mxfp8(
                max_tokens=4, hidden_size=256, device_ordinal=999
            )

    # Pure device-free geometry predicate
    assert fused_mhc_combine_norm_mxfp8_supported(num_tokens=0, hidden_size=7168)
    assert fused_mhc_combine_norm_mxfp8_supported(
        num_tokens=16, hidden_size=4096, norm_precision="fp64", min_amax=1e-4
    )
    assert not fused_mhc_combine_norm_mxfp8_supported(num_tokens=-1, hidden_size=4096)
    assert not fused_mhc_combine_norm_mxfp8_supported(num_tokens=4, hidden_size=96)
    assert not fused_mhc_combine_norm_mxfp8_supported(num_tokens=4, hidden_size=200)
    assert not fused_mhc_combine_norm_mxfp8_supported(
        num_tokens=4, hidden_size=FUSED_MHC_COMBINE_NORM_MXFP8_MAX_HIDDEN + 128
    )
    assert not fused_mhc_combine_norm_mxfp8_supported(
        num_tokens=4, hidden_size=4096, min_amax=1e-3
    )


def test_kernel_param_validation_and_dynamic_grid_cpu():
    k = FusedMhcCombineNormMxfp8Kernel(max_tokens=16, hidden_size=7168)
    assert k.threads == 512 and k.warps == 16 and k.num_passes == 2 and k.k_tiles == 56
    assert k.smem_bytes() == 68

    k64 = FusedMhcCombineNormMxfp8Kernel(
        max_tokens=16, hidden_size=2048, norm_precision="fp64"
    )
    assert k64.threads == 256 and k64.warps == 8 and k64.num_passes == 1
    assert k64.smem_bytes() == 72

    assert _compute_runtime_grid_ctas(0, "swizzled_128x4") == 0
    assert _compute_runtime_grid_ctas(1, "swizzled_128x4") == 128
    assert _compute_runtime_grid_ctas(1, "linear") == 1
    assert (
        _compute_runtime_grid_ctas(10000, "swizzled_128x4")
        == FUSED_MHC_COMBINE_NORM_MXFP8_MAX_GRID_CTAS
    )

    for bad_int in ({"max_tokens": True}, {"hidden_size": True}):
        kw = dict(max_tokens=4, hidden_size=1024)
        kw.update(bad_int)
        with pytest.raises(ValueError):
            FusedMhcCombineNormMxfp8Kernel(**kw)

    for bkw in (
        "has_pre_mix",
        "round_combined",
        "eps_outside_sqrt",
        "emit_norm_bf16",
        "emit_combined_bf16",
        "use_pdl",
    ):
        with pytest.raises(TypeError):
            FusedMhcCombineNormMxfp8Kernel(max_tokens=4, hidden_size=1024, **{bkw: 1})

    for bad in (
        {"max_tokens": 0},
        {"max_tokens": FUSED_MHC_COMBINE_NORM_MXFP8_MAX_TOKENS + 1},
        {"hidden_size": 64},
        {"hidden_size": 192},
        {"hidden_size": FUSED_MHC_COMBINE_NORM_MXFP8_MAX_HIDDEN + 128},
        {"norm_precision": "fp16"},
        {"scale_layout": "blocked"},
        {"weight_dtype": "float16"},
        {"pre_mix_dtype": "float16"},
        {"min_amax": 1e-5},
    ):
        kw = dict(max_tokens=4, hidden_size=1024)
        kw.update(bad)
        with pytest.raises(ValueError):
            FusedMhcCombineNormMxfp8Kernel(**kw)

    # Raw user params validated BEFORE canonicalizing disabled pre_mix_dtype
    with pytest.raises(ValueError, match="pre_mix_dtype"):
        compile_fused_mhc_combine_norm_mxfp8(
            max_tokens=4,
            hidden_size=1024,
            has_pre_mix=False,
            pre_mix_dtype="float16",
            device_ordinal=0,
        )


def test_launch_validation_alignment_and_aliasing_cpu():
    M, D = 5, 1024
    state = torch.empty((M, 4, D), dtype=torch.bfloat16)
    pre_mix = torch.empty((M, 4), dtype=torch.float32)
    weight = torch.empty((D,), dtype=torch.bfloat16)
    fp8_out = torch.empty((M, D), dtype=torch.float8_e4m3fn)
    scale_out = torch.empty(
        (mxfp8_scale_nbytes(M, D, "swizzled_128x4"),), dtype=torch.uint8
    )

    with pytest.raises(ValueError, match="requires CUDA tensors"):
        launch_fused_mhc_combine_norm_mxfp8(
            state, weight, fp8_out, scale_out, pre_mix=pre_mix
        )

    # Expanded writable norm_out / combined_out rejected
    norm_exp = torch.empty((1, D), dtype=torch.bfloat16).expand(M, D)
    with pytest.raises(ValueError, match="internally non-overlapping"):
        launch_fused_mhc_combine_norm_mxfp8(
            state, weight, fp8_out, scale_out, norm_out=norm_exp
        )
    with pytest.raises(ValueError, match="internally non-overlapping"):
        launch_fused_mhc_combine_norm_mxfp8(
            state, weight, fp8_out, scale_out, combined_out=norm_exp
        )

    # Overlapping output / input aliasing rejected
    with pytest.raises(ValueError, match="must not alias"):
        launch_fused_mhc_combine_norm_mxfp8(
            state, weight, fp8_out, scale_out, norm_out=state[:, 0, :]
        )
    with pytest.raises(ValueError, match="must not alias"):
        launch_fused_mhc_combine_norm_mxfp8(
            state,
            weight,
            fp8_out,
            scale_out,
            norm_out=torch.empty((M, D), dtype=torch.bfloat16),
            combined_out=state[:, 1, :],
        )

    # Misaligned state (16B required; offset by 2B)
    raw = torch.empty((M * 4 * D + 8,), dtype=torch.bfloat16)
    state_mis = raw[1 : 1 + M * 4 * D].view(M, 4, D)
    with pytest.raises(ValueError, match="16-byte aligned"):
        launch_fused_mhc_combine_norm_mxfp8(state_mis, weight, fp8_out, scale_out)

    # Wrong scale_out size rejected
    with pytest.raises(ValueError, match="swizzled_128x4 scale_out"):
        launch_fused_mhc_combine_norm_mxfp8(
            state,
            weight,
            fp8_out,
            torch.empty((16,), dtype=torch.uint8),
        )

    # Bool max_tokens rejected
    with pytest.raises(TypeError, match="max_tokens"):
        launch_fused_mhc_combine_norm_mxfp8(
            state, weight, fp8_out, scale_out, max_tokens=True
        )

    # Negative eps rejected
    with pytest.raises(ValueError, match="eps"):
        launch_fused_mhc_combine_norm_mxfp8(
            state, weight, fp8_out, scale_out, eps=-1e-6
        )

    # Misaligned fp8_out (8B required; offset by 1B)
    raw_u8 = torch.empty((M * D + 16,), dtype=torch.uint8)
    fp8_mis = raw_u8[1 : 1 + M * D].view(M, D).view(torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="8-byte aligned"):
        launch_fused_mhc_combine_norm_mxfp8(state, weight, fp8_mis, scale_out)

    # Misaligned scale_out (4B required; offset by 1B)
    sf_n = mxfp8_scale_nbytes(M, D, "swizzled_128x4")
    raw_sf = torch.empty((sf_n + 16,), dtype=torch.uint8)
    sf_mis = raw_sf[1 : 1 + sf_n]
    with pytest.raises(ValueError, match="4-byte aligned"):
        launch_fused_mhc_combine_norm_mxfp8(state, weight, fp8_out, sf_mis)

    # Misaligned norm_weight (16B required; offset by 2B)
    raw_w = torch.empty((D + 16,), dtype=torch.bfloat16)
    w_mis = raw_w[1 : 1 + D]
    with pytest.raises(ValueError, match="16-byte aligned"):
        launch_fused_mhc_combine_norm_mxfp8(state, w_mis, fp8_out, scale_out)

    # Misaligned norm_out and combined_out (16B required; offset by 2B)
    raw_out = torch.empty((M * D + 16,), dtype=torch.bfloat16)
    out_mis = raw_out[1 : 1 + M * D].view(M, D)
    with pytest.raises(ValueError, match="16-byte aligned"):
        launch_fused_mhc_combine_norm_mxfp8(
            state, weight, fp8_out, scale_out, norm_out=out_mis
        )
    with pytest.raises(ValueError, match="16-byte aligned"):
        launch_fused_mhc_combine_norm_mxfp8(
            state, weight, fp8_out, scale_out, combined_out=out_mis
        )

    # Output-to-output aliasing rejected (norm_out == combined_out)
    shared_out = torch.empty((M, D), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="must not alias"):
        launch_fused_mhc_combine_norm_mxfp8(
            state,
            weight,
            fp8_out,
            scale_out,
            norm_out=shared_out,
            combined_out=shared_out,
        )

    # Verify smem_bytes across 256/512 threads, FP32/FP64, eps_outside_sqrt
    assert (
        FusedMhcCombineNormMxfp8Kernel(
            max_tokens=1, hidden_size=2048, norm_precision="fp32"
        ).smem_bytes()
        == 36
    )
    assert (
        FusedMhcCombineNormMxfp8Kernel(
            max_tokens=1,
            hidden_size=2048,
            norm_precision="fp32",
            eps_outside_sqrt=True,
        ).smem_bytes()
        == 40
    )
    assert (
        FusedMhcCombineNormMxfp8Kernel(
            max_tokens=1, hidden_size=4096, norm_precision="fp32"
        ).smem_bytes()
        == 68
    )
    assert (
        FusedMhcCombineNormMxfp8Kernel(
            max_tokens=1,
            hidden_size=4096,
            norm_precision="fp32",
            eps_outside_sqrt=True,
        ).smem_bytes()
        == 72
    )
    assert (
        FusedMhcCombineNormMxfp8Kernel(
            max_tokens=1, hidden_size=2048, norm_precision="fp64"
        ).smem_bytes()
        == 72
    )
    assert (
        FusedMhcCombineNormMxfp8Kernel(
            max_tokens=1, hidden_size=4096, norm_precision="fp64"
        ).smem_bytes()
        == 136
    )


def test_pdl_ast_and_zero_cross_group_imports_cpu():
    src_path = Path(inspect.getsourcefile(mod))
    tree = ast.parse(src_path.read_text())

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(
                    ("b12x.moe", "b12x.quantization", "b12x.attention", "b12x.gemm")
                ), alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(
                ("b12x.moe", "b12x.quantization", "b12x.attention", "b12x.gemm")
            ), node.module

    cls_node = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "FusedMhcCombineNormMxfp8Kernel"
    )
    kern_fn = next(
        n
        for n in cls_node.body
        if isinstance(n, ast.FunctionDef) and n.name == "kernel"
    )
    assert not any(isinstance(n, ast.Return) for n in ast.walk(kern_fn))

    def _call_names(node: ast.AST) -> list[str]:
        names: list[str] = []
        for n in ast.walk(node):
            if isinstance(n, ast.Call):
                if isinstance(n.func, ast.Attribute):
                    names.append(n.func.attr)
                elif isinstance(n.func, ast.Name):
                    names.append(n.func.id)
        return names

    top_stmts = kern_fn.body
    if (
        isinstance(top_stmts[0], ast.Expr)
        and isinstance(top_stmts[0].value, ast.Constant)
        and isinstance(top_stmts[0].value.value, str)
    ):
        top_stmts = top_stmts[1:]
    assert isinstance(top_stmts[0], ast.If)
    assert "griddepcontrol_wait" in _call_names(top_stmts[0])
    assert isinstance(top_stmts[-1], ast.If)
    exit_calls = _call_names(top_stmts[-1])
    assert "sync_threads" in exit_calls
    assert "griddepcontrol_launch_dependents" in exit_calls
    assert exit_calls.index("sync_threads") < exit_calls.index(
        "griddepcontrol_launch_dependents"
    )


def test_program_cache_registration_and_deferred_guard_cpu():
    caches = [cache for cache, _, _ in _MAPPING_CACHES]
    assert any(entry is mod._KERNEL_CACHE for entry in caches)
    assert any(entry is mod._EXEC_CACHE for entry in caches)

    class _FakeDeferred(DeferredCuTeKernel):
        def __init__(self, resolved: bool):
            self._resolved = object() if resolved else None

    assert mod._is_unresolved_deferred_kernel(_FakeDeferred(False)) is True
    assert mod._is_unresolved_deferred_kernel(_FakeDeferred(True)) is False
    assert mod._is_unresolved_deferred_kernel(object()) is False

    # P1-3: Explicit compiled= launch path must record and retain the bundle
    # end-to-end through _record_and_retain (inside plan_compilations() scope).
    from b12x._lib.compile_plan import ProgramKey

    fake_key = ProgramKey("cute", "ms24-explicit-bundle-test", "fused_mhc_test")

    class _FakeAnnotatedKernel:
        __b12x_programs__ = (fake_key,)

    bundle = mod._FusedMhcCombineNormMxfp8Bundle(
        _kernels=(_FakeAnnotatedKernel(),),
        max_tokens=4,
        hidden_size=256,
        has_pre_mix=False,
        pre_mix_dtype="float32",
        weight_dtype="bfloat16",
        norm_precision="fp32",
        scale_layout="swizzled_128x4",
        round_combined=False,
        eps_outside_sqrt=False,
        emit_norm_bf16=False,
        emit_combined_bf16=False,
        min_amax=0.0,
        use_pdl=True,
        device_ordinal=0,
    )

    M, D = 2, 256
    st = torch.empty((M, 4, D), dtype=torch.bfloat16)
    wt = torch.empty((D,), dtype=torch.bfloat16)
    f8 = torch.empty((M, D), dtype=torch.float8_e4m3fn)
    sf = torch.empty((mxfp8_scale_nbytes(M, D, "swizzled_128x4"),), dtype=torch.uint8)
    fake_dev = torch.device("cuda", 0)
    with (
        mock.patch.object(mod, "_check_blackwell_capability"),
        mock.patch.object(mod, "_is_unresolved_deferred_kernel", return_value=False),
        mock.patch.object(mod, "run_compiled") as mock_run,
        mock.patch.object(mod, "current_cuda_stream", return_value=0),
        mock.patch.object(torch.cuda, "device", return_value=mock.MagicMock()),
        mock.patch.object(
            torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True
        ),
        mock.patch.object(
            torch.Tensor,
            "device",
            new_callable=mock.PropertyMock,
            return_value=fake_dev,
        ),
    ):
        with mock.patch.object(
            mod, "retain_program_carriers", wraps=mod.retain_program_carriers
        ) as spy_retain:
            with plan_compilations() as plan:
                launch_fused_mhc_combine_norm_mxfp8(st, wt, f8, sf, compiled=bundle)
            assert fake_key in plan
            spy_retain.assert_called_once_with(bundle)
            mock_run.assert_called_once()


def test_exact_f64_to_bf16_and_swizzled_scale_decoder_cpu():
    # Verify Boldo-Melquiond single-rounded f64->bf16 witness (midpoint + 2^-25 -> 0x3f81)
    y_up = torch.tensor([1.0 + 2.0**-8 + 2.0**-25], dtype=torch.float64)
    y_mid = torch.tensor([1.0 + 2.0**-8], dtype=torch.float64)
    y_dn = torch.tensor([1.0 + 2.0**-8 - 2.0**-25], dtype=torch.float64)
    assert int(_f64_to_bf16_exact_rn(y_up).view(torch.uint16).item()) == 0x3F81
    assert int(_f64_to_bf16_exact_rn(y_mid).view(torch.uint16).item()) == 0x3F80
    assert int(_f64_to_bf16_exact_rn(y_dn).view(torch.uint16).item()) == 0x3F80

    # Verify _split_mxfp8_scales exactly inverts the 128x4 swizzled address formula
    M, D = 130, 512
    k_tiles = D // 128
    groups_k = D // 32
    m_pad = 256
    buf = torch.full(
        (mxfp8_scale_nbytes(M, D, "swizzled_128x4"),), 0x7F, dtype=torch.uint8
    )
    expected = torch.empty((M, groups_k), dtype=torch.uint8)
    for r in range(M):
        tile_m = r >> 7
        row32 = r & 31
        row4 = (r >> 5) & 3
        for g in range(groups_k):
            kt = g >> 2
            sub = g & 3
            off = (tile_m * k_tiles + kt) * 512 + row32 * 16 + row4 * 4 + sub
            val = (r * 7 + g * 13) % 251
            buf[off] = val
            expected[r, g] = val
    live, pad = _split_mxfp8_scales(buf, M, D, "swizzled_128x4")
    assert torch.equal(live, expected)
    assert pad.numel() == (m_pad - M) * groups_k
    assert (pad == 0x7F).all()


def test_dequantize_mxfp8_ue8m0_zero_byte_is_zero_cpu():
    fp8 = torch.ones((1, 64), dtype=torch.float8_e4m3fn)
    live_sf = torch.tensor([[0, 127]], dtype=torch.uint8)
    deq = _dequantize_mxfp8(fp8, live_sf)
    assert torch.equal(deq[:, :32], torch.zeros((1, 32), dtype=torch.float32))
    assert torch.equal(deq[:, 32:], torch.ones((1, 32), dtype=torch.float32))


def test_early_release_producer_releases_before_copy_and_compiles_sm120_cpu():
    import cuda.bindings.driver as cuda_drv
    import cutlass.cute as cute
    from cutlass import Uint32
    from cutlass.cute.runtime import make_ptr

    prod = _make_early_release_copy_producer(1024)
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
        cuda_drv.CUstream(0),
        options="--gpu-arch=sm_120a",
    )
    assert compiled is not None


def test_offline_sm120_compile_exec_reuse_and_eviction_cpu():
    import cutlass.cute as cute
    from cutlass.base_dsl.compiler import GPUArch

    from b12x._lib.compile_options import resolve_compile_options

    clear_fused_mhc_combine_norm_mxfp8_cache()
    base_kw = dict(
        hidden_size=4096,
        has_pre_mix=True,
        pre_mix_dtype="float32",
        weight_dtype="bfloat16",
        norm_precision="fp32",
        scale_layout="swizzled_128x4",
        round_combined=False,
        eps_outside_sqrt=False,
        emit_norm_bf16=False,
        emit_combined_bf16=False,
        min_amax=0.0,
        use_pdl=True,
        device_ordinal=0,
    )

    resolved = resolve_compile_options(cute.compile, None, "--gpu-arch=sm_120a")
    assert resolved._compile_options.options[GPUArch].value == "sm_120a"

    orig_b12x_compile = mod.b12x_compile
    pinned_b12x_compile = functools.partial(
        orig_b12x_compile, options="--gpu-arch=sm_120a"
    )
    try:
        with (
            mock.patch.object(mod, "_check_blackwell_capability"),
            mock.patch.object(torch.cuda, "is_available", return_value=False),
            mock.patch.object(mod, "b12x_compile", pinned_b12x_compile),
        ):
            # Dynamic runtime grid_x: max_tokens=1, 17, 4096 share ONE _EXEC_CACHE executable
            b0 = compile_fused_mhc_combine_norm_mxfp8(max_tokens=1, **base_kw)
            b1 = compile_fused_mhc_combine_norm_mxfp8(max_tokens=17, **base_kw)
            b2 = compile_fused_mhc_combine_norm_mxfp8(max_tokens=4096, **base_kw)
            assert len(b0.programs) == 1
            assert b0._kernels[0] is b1._kernels[0] is b2._kernels[0]
            assert len(mod._EXEC_CACHE) == 1
            assert len(mod._KERNEL_CACHE) == 3

            # Warm hit inside plan_compilations() records program key
            with plan_compilations() as plan:
                b1_warm = compile_fused_mhc_combine_norm_mxfp8(max_tokens=17, **base_kw)
            assert b1_warm is b1
            assert len(plan) >= 1
            assert program_keys(b1)[0] in set(program_keys(b1_warm))

            # retain_compiled_programs + discard_added_programs eviction lifecycle
            clear_fused_mhc_combine_norm_mxfp8_cache()
            snap = program_cache_snapshot()
            with retain_compiled_programs():
                b_ret = compile_fused_mhc_combine_norm_mxfp8(max_tokens=17, **base_kw)
                owned = set(program_keys(b_ret))
                assert len(owned) == 1
                assert discard_added_programs(snap, owned=owned, keep=()) == 0
                assert len(mod._KERNEL_CACHE) == 1
            evicted = discard_added_programs(snap, owned=owned, keep=())
            assert evicted >= 1
            assert len(mod._KERNEL_CACHE) == 0
            assert len(mod._EXEC_CACHE) == 0

            # Multi-pass D=7168 (DeepSeek V4), FP64, linear, BF16 pre_mix, FP32 weight, min_amax=1e-4
            clear_fused_mhc_combine_norm_mxfp8_cache()
            for extra in (
                dict(hidden_size=7168, norm_precision="fp32", min_amax=1e-4),
                dict(
                    hidden_size=2048,
                    has_pre_mix=False,
                    weight_dtype="float32",
                    norm_precision="fp64",
                    scale_layout="linear",
                    eps_outside_sqrt=True,
                    emit_norm_bf16=True,
                    emit_combined_bf16=True,
                    use_pdl=False,
                ),
                dict(
                    hidden_size=128,
                    pre_mix_dtype="bfloat16",
                    round_combined=True,
                ),
            ):
                kw = dict(base_kw)
                kw.update(extra)
                b = compile_fused_mhc_combine_norm_mxfp8(max_tokens=8, **kw)
                assert len(b.programs) == 1
    finally:
        clear_fused_mhc_combine_norm_mxfp8_cache()


# =============================================================================
# SM120 GPU Bit-Exact Parity, Pad-Row, Edge-Case, PDL, and CUDA Graph Tests
# =============================================================================


@pytest.mark.parametrize(
    "m,hidden,norm_precision,scale_layout,has_pre_mix,pre_mix_dtype,weight_dtype,round_combined,eps_outside_sqrt,min_amax",
    [
        (
            1,
            128,
            "fp32",
            "swizzled_128x4",
            True,
            torch.float32,
            torch.bfloat16,
            False,
            False,
            0.0,
        ),
        (
            7,
            2048,
            "fp32",
            "swizzled_128x4",
            True,
            torch.float32,
            torch.bfloat16,
            True,
            False,
            0.0,
        ),
        (
            13,
            4096,
            "fp32",
            "swizzled_128x4",
            True,
            torch.bfloat16,
            torch.float32,
            False,
            False,
            1e-4,
        ),
        (
            19,
            7168,
            "fp32",
            "swizzled_128x4",
            True,
            torch.float32,
            torch.bfloat16,
            True,
            False,
            0.0,
        ),
        (
            130,
            7168,
            "fp32",
            "swizzled_128x4",
            True,
            torch.float32,
            torch.bfloat16,
            False,
            False,
            1e-4,
        ),
        (
            17,
            4096,
            "fp64",
            "swizzled_128x4",
            True,
            torch.float32,
            torch.bfloat16,
            False,
            False,
            0.0,
        ),
        (
            9,
            7168,
            "fp64",
            "linear",
            True,
            torch.float32,
            torch.float32,
            False,
            True,
            0.0,
        ),
        (
            5,
            2560,
            "fp32",
            "linear",
            False,
            torch.float32,
            torch.bfloat16,
            False,
            False,
            0.0,
        ),
        (
            3,
            8192,
            "fp32",
            "swizzled_128x4",
            False,
            torch.float32,
            torch.bfloat16,
            True,
            False,
            1e-4,
        ),
        (
            11,
            3072,
            "fp32",
            "swizzled_128x4",
            True,
            torch.float32,
            torch.bfloat16,
            True,
            True,
            0.0,
        ),
        (
            9,
            4224,
            "fp32",
            "swizzled_128x4",
            True,
            torch.float32,
            torch.bfloat16,
            True,
            False,
            1e-4,
        ),
        (
            2,
            16384,
            "fp32",
            "swizzled_128x4",
            True,
            torch.float32,
            torch.bfloat16,
            False,
            False,
            0.0,
        ),
    ],
)
def test_mhc_combine_norm_mxfp8_dual_oracle_bit_exact_gpu(
    m,
    hidden,
    norm_precision,
    scale_layout,
    has_pre_mix,
    pre_mix_dtype,
    weight_dtype,
    round_combined,
    eps_outside_sqrt,
    min_amax,
):
    device = _require_sm120()
    torch.manual_seed(2025 + m * 17 + hidden)
    eps = 1e-6
    weight_offset = 1.0 if eps_outside_sqrt else 0.0

    state = torch.randn((m, 4, hidden), device=device, dtype=torch.bfloat16) * 1.3
    pre_mix = (
        torch.randn((m, 4), device=device, dtype=pre_mix_dtype) * 0.5
        if has_pre_mix
        else None
    )
    weight = torch.randn((hidden,), device=device, dtype=weight_dtype) * 0.8 + 0.5

    fp8_out = torch.full((m, hidden), 0x7F, device=device, dtype=torch.uint8).view(
        torch.float8_e4m3fn
    )
    sf_shape = (
        (mxfp8_scale_nbytes(m, hidden, scale_layout),)
        if scale_layout == "swizzled_128x4"
        else (m, hidden // 32)
    )
    # Poison ALL bytes (including pad rows!) with 0x55 before launch
    scale_out = torch.full(sf_shape, 0x55, device=device, dtype=torch.uint8)
    norm_out = torch.full(
        (m, hidden), float("nan"), device=device, dtype=torch.bfloat16
    )
    comb_out = torch.full(
        (m, hidden), float("nan"), device=device, dtype=torch.bfloat16
    )

    launch_fused_mhc_combine_norm_mxfp8(
        state,
        weight,
        fp8_out,
        scale_out,
        pre_mix=pre_mix,
        norm_out=norm_out,
        combined_out=comb_out,
        eps=eps,
        weight_offset=weight_offset,
        norm_precision=norm_precision,
        scale_layout=scale_layout,
        round_combined=round_combined,
        eps_outside_sqrt=eps_outside_sqrt,
        min_amax=min_amax,
        use_pdl=True,
    )

    # Oracle 1: Independent FP32/FP64 combined + normed BF16 reference
    comb_ref, norm_ref = _ref_mhc_combine_norm_bf16(
        state,
        weight,
        pre_mix=pre_mix,
        eps=eps,
        weight_offset=weight_offset,
        norm_precision=norm_precision,
        round_combined=round_combined,
        eps_outside_sqrt=eps_outside_sqrt,
    )
    torch.testing.assert_close(comb_out, comb_ref, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(norm_out, norm_ref, rtol=1e-2, atol=2e-2)

    # If pre_mix is None or float32, verify combined_out matches _MhcCollapse bit-for-bit!
    if pre_mix is None or pre_mix.dtype == torch.float32:
        collapse_ref = torch.empty_like(comb_out)
        with compile_only_launches():
            prepared_collapse = _run_mhc_collapse_launch(state, pre_mix, collapse_ref)
        load_programs(prepared_collapse)
        _run_mhc_collapse_launch(
            state, pre_mix, collapse_ref, _prepared=prepared_collapse
        )
        # Assumes identical ptxas FMA contraction order across the 4-term BF16 collapse sums.
        assert torch.equal(comb_out.view(torch.int16), collapse_ref.view(torch.int16))

    # Oracle 2: BIT-EXACT equality vs in-repo b12x quantize_mxfp8_rows_cute on norm_out
    # (verifies BOTH live rows AND deterministic 0x7F swizzled pad rows!)
    fp8_ref, sf_ref = _run_mxfp8_rows_oracle(
        norm_out, scale_layout=scale_layout, min_amax=min_amax
    )
    assert torch.equal(fp8_out.view(torch.uint8), fp8_ref.view(torch.uint8))
    assert torch.equal(scale_out, sf_ref)


def test_zero_row_eps_zero_and_t0_noop_gpu():
    """All-zero row with eps=0 -> finite 0.0 & scale 0x7F (no NaN); T=0 leaves outputs untouched."""
    device = _require_sm120()
    M, D = 3, 2048
    state = torch.randn((M, 4, D), device=device, dtype=torch.bfloat16)
    state[1].zero_()
    weight = torch.ones((D,), device=device, dtype=torch.bfloat16)
    for norm_prec in ("fp32", "fp64"):
        fp8_out = torch.empty((M, D), device=device, dtype=torch.float8_e4m3fn)
        scale_out = torch.full(
            (mxfp8_scale_nbytes(M, D, "swizzled_128x4"),),
            0x55,
            device=device,
            dtype=torch.uint8,
        )
        norm_out = torch.empty((M, D), device=device, dtype=torch.bfloat16)
        launch_fused_mhc_combine_norm_mxfp8(
            state,
            weight,
            fp8_out,
            scale_out,
            norm_out=norm_out,
            eps=0.0,
            norm_precision=norm_prec,
            min_amax=0.0,
        )
        assert torch.isfinite(norm_out).all()
        assert (norm_out[1] == 0).all()
        assert (fp8_out[1].view(torch.uint8) == 0).all()
        fp8_ref, sf_ref = _run_mxfp8_rows_oracle(
            norm_out, scale_layout="swizzled_128x4", min_amax=0.0
        )
        assert torch.equal(fp8_out.view(torch.uint8), fp8_ref.view(torch.uint8))
        assert torch.equal(scale_out, sf_ref)

    # P0-2: Valid zero row + subnormal positive eps (2^-130) with eps_outside_sqrt=True
    # must NOT produce 0 * +inf = NaN, and subnormal nonzero element v=2^-130 must divide cleanly!
    sub_eps = 2.0**-130
    sub_state = torch.zeros((2, 4, D), device=device, dtype=torch.bfloat16)
    sub_state[1, 0, 0] = torch.tensor(
        2.0**-128, dtype=torch.bfloat16
    )  # 0.25 * 2^-128 = 2^-130
    for norm_prec in ("fp32", "fp64"):
        fp8_sub = torch.empty((2, D), device=device, dtype=torch.float8_e4m3fn)
        sf_sub = torch.full(
            (mxfp8_scale_nbytes(2, D, "swizzled_128x4"),),
            0x55,
            device=device,
            dtype=torch.uint8,
        )
        norm_sub = torch.full((2, D), float("nan"), device=device, dtype=torch.bfloat16)
        launch_fused_mhc_combine_norm_mxfp8(
            sub_state,
            weight,
            fp8_sub,
            sf_sub,
            norm_out=norm_sub,
            eps=sub_eps,
            norm_precision=norm_prec,
            eps_outside_sqrt=True,
            min_amax=0.0,
        )
        assert torch.isfinite(norm_sub).all()
        assert (norm_sub[0] == 0).all()
        assert (fp8_sub[0].view(torch.uint8) == 0).all()
        # Row 1 element 0: v = 2^-130, mean_sq underflows to 0 -> denom = 2^-130 (fp32), v/denom = 1.0
        if norm_prec == "fp32":
            assert float(norm_sub[1, 0].item()) == 1.0
        fp8_ref, sf_ref = _run_mxfp8_rows_oracle(
            norm_sub, scale_layout="swizzled_128x4", min_amax=0.0
        )
        assert torch.equal(fp8_sub.view(torch.uint8), fp8_ref.view(torch.uint8))
        assert torch.equal(sf_sub, sf_ref)

    # R2 P2-1: Controlled post-normalization UE8M0 exponent transition boundaries +
    # zero block with min_amax=1e-4. Unit combined inputs + eps=0 -> RMS=1.0 exactly,
    # so post-norm block magnitudes equal the exact BF16 weights below.
    edge_state = torch.ones((1, 4, 256), device=device, dtype=torch.bfloat16)
    w_edge = torch.empty((256,), device=device, dtype=torch.bfloat16)
    block_weights = (0.0, 446.0, 448.0, 450.0, 224.0, 225.0, 896.0, 900.0)
    for b_idx, w_val in enumerate(block_weights):
        w_edge[b_idx * 32 : (b_idx + 1) * 32] = w_val
    fp8_e = torch.empty((1, 256), device=device, dtype=torch.float8_e4m3fn)
    sf_e = torch.full(
        (mxfp8_scale_nbytes(1, 256, "swizzled_128x4"),),
        0x55,
        device=device,
        dtype=torch.uint8,
    )
    norm_e = torch.empty((1, 256), device=device, dtype=torch.bfloat16)
    launch_fused_mhc_combine_norm_mxfp8(
        edge_state,
        w_edge,
        fp8_e,
        sf_e,
        norm_out=norm_e,
        eps=0.0,
        min_amax=1e-4,
    )
    assert torch.equal(norm_e[0].view(torch.int16), w_edge.view(torch.int16))
    live_sf_e, pad_sf_e = _split_mxfp8_scales(sf_e, 1, 256, "swizzled_128x4")
    assert (pad_sf_e == 0x7F).all()
    # Exact UE8M0 transition assertions: 446->127, 448->127, 450->128, 224->126, 225->127, 896->128, 900->129
    assert live_sf_e[0, 1:].tolist() == [127, 127, 128, 126, 127, 128, 129]
    fp8_er, sf_er = _run_mxfp8_rows_oracle(
        norm_e, scale_layout="swizzled_128x4", min_amax=1e-4
    )
    assert torch.equal(fp8_e.view(torch.uint8), fp8_er.view(torch.uint8))
    assert torch.equal(sf_e, sf_er)

    # T=0 no-op
    launch_fused_mhc_combine_norm_mxfp8(
        torch.empty((0, 4, D), device=device, dtype=torch.bfloat16),
        weight,
        torch.empty((0, D), device=device, dtype=torch.float8_e4m3fn),
        torch.empty((0,), device=device, dtype=torch.uint8),
    )


def test_production_no_optional_outputs_and_fp64_affine_counterexample_gpu():
    """Verify production specialization (norm_out=None, combined_out=None, use_pdl=False)
    and exact single-rounded pure-FP64 affine rounding on the midpoint + 2^-25 witness.
    """
    device = _require_sm120()
    torch.manual_seed(314)
    M, D = 13, 4096
    state = torch.randn((M, 4, D), device=device, dtype=torch.bfloat16) * 1.1
    pre_mix = torch.randn((M, 4), device=device, dtype=torch.float32) * 0.6
    weight = torch.randn((D,), device=device, dtype=torch.bfloat16) * 0.5 + 1.0

    # 1. Production specialization: BOTH norm_out=None AND combined_out=None, use_pdl=False
    fp8_prod = torch.full((M, D), 0x7F, device=device, dtype=torch.uint8).view(
        torch.float8_e4m3fn
    )
    sf_prod = torch.full(
        (mxfp8_scale_nbytes(M, D, "swizzled_128x4"),),
        0x55,
        device=device,
        dtype=torch.uint8,
    )
    launch_fused_mhc_combine_norm_mxfp8(
        state,
        weight,
        fp8_prod,
        sf_prod,
        pre_mix=pre_mix,
        norm_out=None,
        combined_out=None,
        eps=1e-6,
        round_combined=True,
        use_pdl=False,
    )
    live_sf, pad_sf = _split_mxfp8_scales(sf_prod, M, D, "swizzled_128x4")
    assert (pad_sf == 0x7F).all()
    deq_prod = _dequantize_mxfp8(fp8_prod, live_sf)
    _, norm_ref = _ref_mhc_combine_norm_bf16(
        state,
        weight,
        pre_mix=pre_mix,
        eps=1e-6,
        weight_offset=0.0,
        norm_precision="fp32",
        round_combined=True,
        eps_outside_sqrt=False,
    )
    torch.testing.assert_close(
        deq_prod, norm_ref.to(torch.float32), rtol=1.5e-1, atol=2.5e-1
    )
    # Canonical MXFP8 encoding gate: run fused with norm_out enabled, quantize via
    # quantize_mxfp8_rows_cute, and assert BIT-EXACT raw FP8 + live & pad scale equality
    # against the production (norm_out=None, combined_out=None) output!
    norm_diag = torch.empty((M, D), device=device, dtype=torch.bfloat16)
    fp8_diag = torch.empty_like(fp8_prod)
    sf_diag = torch.empty_like(sf_prod)
    launch_fused_mhc_combine_norm_mxfp8(
        state,
        weight,
        fp8_diag,
        sf_diag,
        pre_mix=pre_mix,
        norm_out=norm_diag,
        combined_out=None,
        eps=1e-6,
        round_combined=True,
        use_pdl=False,
    )
    fp8_canon, sf_canon = _run_mxfp8_rows_oracle(
        norm_diag, scale_layout="swizzled_128x4", min_amax=0.0
    )
    assert torch.equal(fp8_prod.view(torch.uint8), fp8_canon.view(torch.uint8))
    assert torch.equal(sf_prod, sf_canon)

    # 2. Pure-FP64 affine + single-rounded binary64 -> bfloat16 counterexample:
    # normalized input = 1.0, FP32 weight = 1 + 2^-8 (exact BF16 midpoint between 1.0 and 1+2^-7),
    # weight_offset = 2^-25. FP32 addition drops 2^-25 -> rounds-to-even DOWN to 1.0 (0x3f80);
    # pure-FP64 addition + single-step RN stays strictly above midpoint -> rounds UP to 1+2^-7 (0x3f81)!
    Dc = 128
    st_c = torch.ones((1, 4, Dc), device=device, dtype=torch.bfloat16)
    w_c = torch.full((Dc,), 1.0 + 2.0**-8, device=device, dtype=torch.float32)
    woff_c = 2.0**-25
    norm_f64 = torch.empty((1, Dc), device=device, dtype=torch.bfloat16)
    norm_f32 = torch.empty((1, Dc), device=device, dtype=torch.bfloat16)
    fp8_c = torch.empty((1, Dc), device=device, dtype=torch.float8_e4m3fn)
    sf_c = torch.empty(
        (mxfp8_scale_nbytes(1, Dc, "swizzled_128x4"),),
        device=device,
        dtype=torch.uint8,
    )
    launch_fused_mhc_combine_norm_mxfp8(
        st_c,
        w_c,
        fp8_c,
        sf_c,
        norm_out=norm_f64,
        eps=0.0,
        weight_offset=woff_c,
        norm_precision="fp64",
    )
    launch_fused_mhc_combine_norm_mxfp8(
        st_c,
        w_c,
        fp8_c,
        sf_c,
        norm_out=norm_f32,
        eps=0.0,
        weight_offset=woff_c,
        norm_precision="fp32",
    )
    assert (norm_f64.view(torch.uint16) == 0x3F81).all()
    assert (norm_f32.view(torch.uint16) == 0x3F80).all()


def test_dynamic_grid_reuse_grid_stride_and_strided_state_gpu():
    """Verify multi-warp grid-stride race freedom (P0-1/P1-4), independent norm oracle,
    T=1 dynamic reuse of large-M bundle, and strided state views.
    """
    device = _require_sm120()

    # 1. Multi-warp & multi-pass grid-stride regression matrix with sharply different
    # deterministic magnitudes on colliding CTA-0 rows (0, 4096, 8192) to expose any
    # cross-iteration SMEM race, verified against the independent norm oracle FIRST!
    grid_stride_cases = [
        (4097, 4096, "fp32", True),
        (4097, 4096, "fp32", False),
        (4097, 4096, "fp64", True),
        (4097, 4096, "fp64", False),
        (4200, 7168, "fp32", True),
        (8193, 2048, "fp32", True),
        (4097, 4224, "fp32", True),
    ]
    for m_gs, d_gs, np_gs, pdl_gs in grid_stride_cases:
        torch.manual_seed(1000 + m_gs + d_gs)
        st = torch.randn((m_gs, 4, d_gs), device=device, dtype=torch.bfloat16)
        # Sharply distinct magnitudes across CTA-0 grid-stride rows (0, 4096, 8192)
        st[0].mul_(12.0)
        st[4096].mul_(0.04)
        if m_gs > 8192:
            st[8192].mul_(4.5)
        pm = torch.randn((m_gs, 4), device=device, dtype=torch.float32) * 0.5
        wt = torch.randn((d_gs,), device=device, dtype=torch.bfloat16) * 0.5 + 1.0
        f8 = torch.empty((m_gs, d_gs), device=device, dtype=torch.float8_e4m3fn)
        sf = torch.full(
            (mxfp8_scale_nbytes(m_gs, d_gs, "swizzled_128x4"),),
            0x55,
            device=device,
            dtype=torch.uint8,
        )
        no = torch.full((m_gs, d_gs), float("nan"), device=device, dtype=torch.bfloat16)
        launch_fused_mhc_combine_norm_mxfp8(
            st,
            wt,
            f8,
            sf,
            pre_mix=pm,
            norm_out=no,
            eps=1e-6,
            norm_precision=np_gs,
            use_pdl=pdl_gs,
        )
        # Independent normalization oracle FIRST (never circular!)
        _, no_ref = _ref_mhc_combine_norm_bf16(
            st,
            wt,
            pre_mix=pm,
            eps=1e-6,
            weight_offset=0.0,
            norm_precision=np_gs,
            round_combined=False,
            eps_outside_sqrt=False,
        )
        torch.testing.assert_close(no, no_ref, rtol=1e-2, atol=2e-2)
        f8_ref, sf_ref = _run_mxfp8_rows_oracle(
            no, scale_layout="swizzled_128x4", min_amax=0.0
        )
        assert torch.equal(f8.view(torch.uint8), f8_ref.view(torch.uint8))
        assert torch.equal(sf, sf_ref)

    # 2. Strided state view + dynamic M=1 reuse of max_tokens=4200 bundle
    M, D = 4200, 128
    torch.manual_seed(77)
    state_big = torch.randn((M, 6, D), device=device, dtype=torch.bfloat16)
    state = state_big[:, :4, :]  # Non-contiguous stream-padded view
    pre_mix = torch.randn((M, 4), device=device, dtype=torch.float32)
    weight = torch.randn((D,), device=device, dtype=torch.bfloat16)
    fp8_out = torch.empty((M, D), device=device, dtype=torch.float8_e4m3fn)
    scale_out = torch.full(
        (mxfp8_scale_nbytes(M, D, "swizzled_128x4"),),
        0x55,
        device=device,
        dtype=torch.uint8,
    )
    norm_out = torch.empty((M, D), device=device, dtype=torch.bfloat16)

    bundle = compile_fused_mhc_combine_norm_mxfp8(
        max_tokens=M,
        hidden_size=D,
        has_pre_mix=True,
        emit_norm_bf16=True,
        device_ordinal=device.index,
    )
    launch_fused_mhc_combine_norm_mxfp8(
        state,
        weight,
        fp8_out,
        scale_out,
        pre_mix=pre_mix,
        norm_out=norm_out,
        compiled=bundle,
    )
    _, norm_ref_s = _ref_mhc_combine_norm_bf16(
        state,
        weight,
        pre_mix=pre_mix,
        eps=1e-6,
        weight_offset=0.0,
        norm_precision="fp32",
        round_combined=False,
        eps_outside_sqrt=False,
    )
    torch.testing.assert_close(norm_out, norm_ref_s, rtol=1e-2, atol=2e-2)
    fp8_ref, sf_ref = _run_mxfp8_rows_oracle(
        norm_out, scale_layout="swizzled_128x4", min_amax=0.0
    )
    assert torch.equal(fp8_out.view(torch.uint8), fp8_ref.view(torch.uint8))
    assert torch.equal(scale_out, sf_ref)

    # Reuse the max_tokens=4200 bundle for M=1 dynamic runtime grid_x
    fp8_1 = torch.empty((1, D), device=device, dtype=torch.float8_e4m3fn)
    sf_1 = torch.full(
        (mxfp8_scale_nbytes(1, D, "swizzled_128x4"),),
        0x55,
        device=device,
        dtype=torch.uint8,
    )
    norm_1 = torch.empty((1, D), device=device, dtype=torch.bfloat16)
    launch_fused_mhc_combine_norm_mxfp8(
        state[:1],
        weight,
        fp8_1,
        sf_1,
        pre_mix=pre_mix[:1],
        norm_out=norm_1,
        compiled=bundle,
    )
    torch.testing.assert_close(norm_1, norm_ref_s[:1], rtol=1e-2, atol=2e-2)
    fp8_1_ref, sf_1_ref = _run_mxfp8_rows_oracle(
        norm_1, scale_layout="swizzled_128x4", min_amax=0.0
    )
    assert torch.equal(fp8_1.view(torch.uint8), fp8_1_ref.view(torch.uint8))
    assert torch.equal(sf_1, sf_1_ref)


def test_pdl_chain_cuda_graph_5_replays_and_deferred_capture_guards_gpu():
    """Verify PDL early-release producer->consumer chain, 5-replay CUDA graph, and DeferredCuTeKernel capture guard."""
    device = _require_sm120()
    import cuda.bindings.driver as cuda_drv
    import cutlass
    import cutlass.cute as cute
    from cutlass import Uint32
    from cutlass.cute.runtime import make_ptr

    M, D = 11, 4096
    torch.manual_seed(321)
    src_state = torch.randn((M, 4, D), device=device, dtype=torch.bfloat16)
    dst_state = torch.zeros_like(src_state)
    pre_mix = torch.randn((M, 4), device=device, dtype=torch.float32)
    weight = torch.randn((D,), device=device, dtype=torch.bfloat16)
    fp8_out = torch.empty((M, D), device=device, dtype=torch.float8_e4m3fn)
    scale_out = torch.full(
        (mxfp8_scale_nbytes(M, D, "swizzled_128x4"),),
        0x55,
        device=device,
        dtype=torch.uint8,
    )
    norm_out = torch.empty((M, D), device=device, dtype=torch.bfloat16)

    n_words = src_state.numel() // 2
    prod = _make_early_release_copy_producer(n_words)
    gmem = cutlass.cute.AddressSpace.gmem
    c_prod = cute.compile(
        prod,
        make_ptr(Uint32, 16, gmem, assumed_align=4),
        make_ptr(Uint32, 16, gmem, assumed_align=4),
        cuda_drv.CUstream(0),
    )
    bundle = compile_fused_mhc_combine_norm_mxfp8(
        max_tokens=M,
        hidden_size=D,
        has_pre_mix=True,
        emit_norm_bf16=True,
        use_pdl=True,
        device_ordinal=device.index,
    )
    stream = cuda_drv.CUstream(torch.cuda.current_stream().cuda_stream)
    c_prod(
        make_ptr(Uint32, src_state.data_ptr(), gmem, assumed_align=4),
        make_ptr(Uint32, dst_state.data_ptr(), gmem, assumed_align=4),
        stream,
    )
    launch_fused_mhc_combine_norm_mxfp8(
        dst_state,
        weight,
        fp8_out,
        scale_out,
        pre_mix=pre_mix,
        norm_out=norm_out,
        use_pdl=True,
        compiled=bundle,
    )
    _, norm_ref = _ref_mhc_combine_norm_bf16(
        src_state,
        weight,
        pre_mix=pre_mix,
        eps=1e-6,
        weight_offset=0.0,
        norm_precision="fp32",
        round_combined=False,
        eps_outside_sqrt=False,
    )
    torch.testing.assert_close(norm_out, norm_ref, rtol=1e-2, atol=2e-2)
    fp8_ref, sf_ref = _run_mxfp8_rows_oracle(
        norm_out, scale_layout="swizzled_128x4", min_amax=0.0
    )
    assert torch.equal(fp8_out.view(torch.uint8), fp8_ref.view(torch.uint8))
    assert torch.equal(scale_out, sf_ref)

    # 5-replay CUDA graph with mutated inputs and pre_mix
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        launch_fused_mhc_combine_norm_mxfp8(
            dst_state,
            weight,
            fp8_out,
            scale_out,
            pre_mix=pre_mix,
            norm_out=norm_out,
            use_pdl=True,
            compiled=bundle,
        )

    def _poison_and_verify_replay(graph_obj, rep_idx: int):
        dst_state.normal_(0.0, 1.0 + 0.1 * rep_idx)
        pre_mix.normal_(0.0, 0.5 + 0.1 * rep_idx)
        norm_out.fill_(float("nan"))
        fp8_out.view(torch.uint8).fill_(0x7F)
        scale_out.fill_(0x55)
        graph_obj.replay()
        torch.cuda.synchronize()
        _, nr = _ref_mhc_combine_norm_bf16(
            dst_state,
            weight,
            pre_mix=pre_mix,
            eps=1e-6,
            weight_offset=0.0,
            norm_precision="fp32",
            round_combined=False,
            eps_outside_sqrt=False,
        )
        torch.testing.assert_close(norm_out, nr, rtol=1e-2, atol=2e-2)
        fr, sr = _run_mxfp8_rows_oracle(
            norm_out, scale_layout="swizzled_128x4", min_amax=0.0
        )
        assert torch.equal(fp8_out.view(torch.uint8), fr.view(torch.uint8))
        assert torch.equal(scale_out, sr)

    for rep in range(5):
        _poison_and_verify_replay(g, rep)

    # P2-5: Capture and replay the FULL early-release PDL producer -> fused consumer chain
    # inside a single CUDA graph, verifying griddepcontrol_wait across replays.
    g_chain = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_chain):
        c_prod(
            make_ptr(
                cutlass.Uint32,
                src_state.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=4,
            ),
            make_ptr(
                cutlass.Uint32,
                dst_state.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=4,
            ),
            cuda_drv.CUstream(torch.cuda.current_stream().cuda_stream),
        )
        launch_fused_mhc_combine_norm_mxfp8(
            dst_state,
            weight,
            fp8_out,
            scale_out,
            pre_mix=pre_mix,
            norm_out=norm_out,
            use_pdl=True,
            compiled=bundle,
        )
    for rep in range(3):
        src_state.normal_(0.0, 1.0 + 0.15 * rep)
        pre_mix.normal_(0.0, 0.5 + 0.1 * rep)
        dst_state.zero_()
        norm_out.fill_(float("nan"))
        fp8_out.view(torch.uint8).fill_(0x7F)
        scale_out.fill_(0x55)
        g_chain.replay()
        torch.cuda.synchronize()
        _, nr_c = _ref_mhc_combine_norm_bf16(
            src_state,
            weight,
            pre_mix=pre_mix,
            eps=1e-6,
            weight_offset=0.0,
            norm_precision="fp32",
            round_combined=False,
            eps_outside_sqrt=False,
        )
        torch.testing.assert_close(norm_out, nr_c, rtol=1e-2, atol=2e-2)
        fr_c, sr_c = _run_mxfp8_rows_oracle(
            norm_out, scale_layout="swizzled_128x4", min_amax=0.0
        )
        assert torch.equal(fp8_out.view(torch.uint8), fr_c.view(torch.uint8))
        assert torch.equal(scale_out, sr_c)

    # P1-2: Capture and replay warm bundle under CUDA default-device context
    # (verifies host scalar narrowing performs zero CUDA tensor allocation / sync).
    g_defdev = torch.cuda.CUDAGraph()
    with torch.device(device):
        with torch.cuda.graph(g_defdev):
            launch_fused_mhc_combine_norm_mxfp8(
                dst_state,
                weight,
                fp8_out,
                scale_out,
                pre_mix=pre_mix,
                norm_out=norm_out,
                use_pdl=True,
                compiled=bundle,
            )
    _poison_and_verify_replay(g_defdev, 4)

    # Real plan_compilations() DeferredCuTeKernel capture guard + load_programs() materialization
    clear_fused_mhc_combine_norm_mxfp8_cache()
    with plan_compilations():
        deferred_bundle = compile_fused_mhc_combine_norm_mxfp8(
            max_tokens=M,
            hidden_size=D,
            has_pre_mix=True,
            emit_norm_bf16=True,
            use_pdl=True,
            device_ordinal=device.index,
        )
    assert mod._is_unresolved_deferred_kernel(deferred_bundle._kernels[0])

    g_fail = torch.cuda.CUDAGraph()
    with pytest.raises(
        RuntimeError, match="DeferredCuTeKernel during CUDA graph capture"
    ):
        with torch.cuda.graph(g_fail):
            launch_fused_mhc_combine_norm_mxfp8(
                dst_state,
                weight,
                fp8_out,
                scale_out,
                pre_mix=pre_mix,
                norm_out=norm_out,
                use_pdl=True,
                compiled=deferred_bundle,
            )

    load_programs(deferred_bundle)
    assert not mod._is_unresolved_deferred_kernel(deferred_bundle._kernels[0])
    g_mat = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_mat):
        launch_fused_mhc_combine_norm_mxfp8(
            dst_state,
            weight,
            fp8_out,
            scale_out,
            pre_mix=pre_mix,
            norm_out=norm_out,
            use_pdl=True,
            compiled=deferred_bundle,
        )
    _poison_and_verify_replay(g_mat, 2)

    # Cold compile during CUDA graph capture must raise RuntimeError
    clear_fused_mhc_combine_norm_mxfp8_cache()
    g_cold = torch.cuda.CUDAGraph()
    with pytest.raises(RuntimeError, match="CUDA graph capture"):
        with torch.cuda.graph(g_cold):
            launch_fused_mhc_combine_norm_mxfp8(
                dst_state,
                weight,
                fp8_out,
                scale_out,
                pre_mix=pre_mix,
                norm_out=norm_out,
                use_pdl=True,
            )
