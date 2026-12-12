# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU, offline-SM120-compile, and SM120 GPU tests for fused LayerNorm -> MXFP8."""

from __future__ import annotations

from contextlib import nullcontext
import gc
import json
import math
from pathlib import Path
import tempfile
import weakref

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.cute.runtime import make_fake_stream, make_ptr as cute_make_ptr
import pytest
import torch

from b12x._lib import compile_plan, program_cache
from b12x._lib.compile_plan import (
    CompiledCuTeProgram,
    DeferredCuTeKernel,
    ProgramKey,
    observe_programs,
    plan_compilations,
    program_keys,
    retain_compiled_programs,
)
from b12x._lib.intrinsics.constants import FLOAT8_E4M3_MAX
from b12x._lib.intrinsics.memory import ld_global_u32, st_global_u32
from b12x.quantization import _fused_layer_norm_quant_mxfp8 as mod
from b12x.quantization._fused_layer_norm_quant_mxfp8 import (
    FusedLayerNormQuantMxfp8Kernel,
    _check_aliasing,
    _make_fake_compile_pointers,
    _validate_swizzled_scale_tensor,
    clear_caches,
    compile_fused_layer_norm_quant_mxfp8,
    fused_layer_norm_quant_mxfp8,
    is_supported,
    mxfp8_scale_nbytes,
    mxfp8_scale_shape,
)
from b12x.quantization._fused_layer_norm_quant_mxfp8_reference import (
    _pow2_ceil_ue8m0_ref,
    _swizzle_scales_ref,
    dequantize_mxfp8_reference,
    fused_layer_norm_quant_mxfp8_reference,
)
from benchmarks.experimental.b12x import bench_fused_layer_norm_quant_mxfp8 as bench_mod


def _require_sm12x() -> torch.device:
    if not torch.cuda.is_available() or not is_supported():
        pytest.skip("SM120/SM121 CUDA device required")
    return torch.device("cuda", torch.cuda.current_device())


def _independent_fp64_oracle(
    x: torch.Tensor,
    *,
    residual: torch.Tensor | None = None,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Independent double-precision LayerNorm + optional residual/affine/AdaLN oracle."""
    h = x.to(torch.float64)
    if residual is not None:
        h = h + residual.to(torch.float64)
    mean = h.mean(dim=-1, keepdim=True)
    var = ((h - mean) ** 2).mean(dim=-1, keepdim=True)
    y = (h - mean) / torch.sqrt(var + float(eps))
    if weight is not None:
        y = y * weight.to(torch.float64).unsqueeze(0)
    if bias is not None:
        y = y + bias.to(torch.float64).unsqueeze(0)
    m = int(x.shape[0])
    if scale is not None:
        sc = scale.to(torch.float64)
        if sc.shape[0] != m:
            sc = sc.repeat_interleave(m // int(sc.shape[0]), dim=0)
        y = y * (1.0 + sc)
    if shift is not None:
        sh = shift.to(torch.float64)
        if sh.shape[0] != m:
            sh = sh.repeat_interleave(m // int(sh.shape[0]), dim=0)
        y = y + sh
    return y.to(torch.float32)


def _simulate_anchor_chan_welford_fp32(
    row_f32: torch.Tensor, *, hidden_size: int
) -> tuple[float, float]:
    """Exact Python FP32 mirror of kernel per-thread anchor + warp/block Chan merge."""
    warps = mod._select_warps(hidden_size)
    threads = warps * 32
    elems_per_step = threads * 8
    num_steps = (hidden_size + elems_per_step - 1) // elems_per_step
    vals = row_f32.to(torch.float32).tolist()

    def _f32(v: float) -> float:
        return float(torch.tensor(v, dtype=torch.float32).item())

    def _chan_merge(
        c_a: float,
        a_a: float,
        dm_a: float,
        m2_a: float,
        c_b: float,
        a_b: float,
        dm_b: float,
        m2_b: float,
    ) -> tuple[float, float, float, float]:
        tot = _f32(c_a + c_b)
        if c_b == 0.0:
            return c_a, a_a, dm_a, m2_a
        if c_a == 0.0:
            return c_b, a_b, dm_b, m2_b
        delta = _f32(_f32(a_b - a_a) + _f32(dm_b - dm_a))
        ratio = _f32(c_b / tot)
        ds = _f32(delta * ratio)
        return (
            tot,
            a_a,
            _f32(dm_a + ds),
            _f32(m2_a + m2_b + _f32(_f32(delta * ds) * c_a)),
        )

    thread_stats: list[tuple[float, float, float, float]] = []
    for tid in range(threads):
        anchor = 0.0
        has_anchor = False
        cnt = 0.0
        sum_d = 0.0
        sum_d2 = 0.0
        for step in range(num_steps):
            col = step * elems_per_step + tid * 8
            if col < hidden_size:
                chunk = vals[col : col + 8]
                if not has_anchor:
                    anchor = chunk[0]
                    has_anchor = True
                ds = [_f32(v - anchor) for v in chunk]
                sum_d = _f32(
                    sum_d
                    + _f32(
                        _f32(ds[0] + ds[1])
                        + _f32(ds[2] + ds[3])
                        + _f32(ds[4] + ds[5])
                        + _f32(ds[6] + ds[7])
                    )
                )
                sum_d2 = _f32(
                    sum_d2
                    + _f32(
                        _f32(_f32(ds[0] * ds[0]) + _f32(ds[1] * ds[1]))
                        + _f32(_f32(ds[2] * ds[2]) + _f32(ds[3] * ds[3]))
                        + _f32(_f32(ds[4] * ds[4]) + _f32(ds[5] * ds[5]))
                        + _f32(_f32(ds[6] * ds[6]) + _f32(ds[7] * ds[7]))
                    )
                )
                cnt = _f32(cnt + 8.0)
        if cnt > 0.0:
            d_mean = _f32(sum_d / cnt)
            m2 = max(_f32(sum_d2 - _f32(sum_d * d_mean)), 0.0)
        else:
            d_mean = 0.0
            m2 = 0.0
        thread_stats.append((cnt, anchor, d_mean, m2))

    warp_stats: list[tuple[float, float, float, float]] = []
    for w in range(warps):
        lanes = list(thread_stats[w * 32 : (w + 1) * 32])
        for off in (16, 8, 4, 2, 1):
            for lane in range(off):
                lanes[lane] = _chan_merge(*lanes[lane], *lanes[lane + off])
        warp_stats.append(lanes[0])

    cur = list(warp_stats)
    off = warps >> 1
    while off >= 1:
        for i in range(off):
            cur[i] = _chan_merge(*cur[i], *cur[i + off])
        off >>= 1
    total_c, final_anchor, final_dmean, final_m2 = cur[0]
    assert int(total_c) == hidden_size
    final_mean = _f32(final_anchor + final_dmean)
    final_var = max(_f32(final_m2 / float(hidden_size)), 0.0)
    return final_mean, final_var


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
    """Genuine early-release producer: launch_dependents -> multi-ms nanosleep -> st.global.u32."""

    def __init__(self, sleep_iters: int = 8, sleep_ns: int = 1_000_000) -> None:
        self.sleep_iters = int(sleep_iters)
        self.sleep_ns = int(sleep_ns)

    @cute.jit
    def __call__(
        self,
        dst_u32: cute.Pointer,
        src_u32: cute.Pointer,
        num_words: Int32,
        stream: cuda.CUstream,
    ) -> None:
        grid_x = (num_words + Int32(255)) // Int32(256)
        self.kernel(dst_u32, src_u32, num_words).launch(
            grid=(grid_x, 1, 1),
            block=(256, 1, 1),
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=False,
        )

    @cute.kernel
    def kernel(
        self,
        dst_u32: cute.Pointer,
        src_u32: cute.Pointer,
        num_words: Int32,
    ) -> None:
        cute.arch.griddepcontrol_launch_dependents()
        for _ in cutlass.range_constexpr(self.sleep_iters):
            _nanosleep_u32(Int32(self.sleep_ns))
        idx = Int32(cute.arch.block_idx()[0]) * Int32(256) + Int32(
            cute.arch.thread_idx()[0]
        )
        if idx < num_words:
            byte_off = Int64(idx) * Int64(4)
            val = ld_global_u32(Int64(src_u32.toint()) + byte_off)
            st_global_u32(Int64(dst_u32.toint()) + byte_off, val)


# ---------------------------------------------------------------------------
# CPU unit tests (portable on both CPU-only and live SM120 GPU hosts)
# ---------------------------------------------------------------------------


def test_validation_strict_int_bool_and_config_cpu() -> None:
    for n in (32, 96, 768, 1536, 2560, 3072, 3840, 4096, 5120, 7168, 8192, 20480):
        k = FusedLayerNormQuantMxfp8Kernel(hidden_size=n)
        assert k.hidden_size == n
        assert k.groups_k == n // 32
        assert k.single_pass == (n <= 16384)

    assert mxfp8_scale_shape(0, 96, scale_layout="linear") == (0, 3)
    assert mxfp8_scale_shape(0, 96, scale_layout="swizzled") == (0, 4)
    assert mxfp8_scale_shape(1, 32, scale_layout="swizzled") == (128, 4)
    assert mxfp8_scale_shape(129, 96, scale_layout="swizzled") == (256, 4)
    assert mxfp8_scale_nbytes(64, 768, scale_layout="linear") == 64 * 24
    assert mxfp8_scale_nbytes(64, 768, scale_layout="swizzled") == 128 * 24

    for bad_n in (True, False, 32.0, "64"):
        with pytest.raises(TypeError, match="hidden_size"):
            FusedLayerNormQuantMxfp8Kernel(hidden_size=bad_n)  # type: ignore[arg-type]
    for bad_n in (0, -32, 16, 48, 95):
        with pytest.raises(ValueError, match="hidden_size"):
            FusedLayerNormQuantMxfp8Kernel(hidden_size=bad_n)
    with pytest.raises(TypeError, match="num_rows"):
        mxfp8_scale_shape(True, 32)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="write_residual_out"):
        FusedLayerNormQuantMxfp8Kernel(
            hidden_size=64, has_residual=False, write_residual_out=True
        )
    with pytest.raises(ValueError, match="scale_layout"):
        FusedLayerNormQuantMxfp8Kernel(hidden_size=64, scale_layout="tiled")
    with pytest.raises(TypeError, match="dtype"):
        FusedLayerNormQuantMxfp8Kernel(hidden_size=64, dtype=torch.float32)

    for kw in (
        "has_residual",
        "write_residual_out",
        "has_weight",
        "has_bias",
        "has_shift",
        "has_scale",
        "use_pdl",
        "fast_math",
    ):
        with pytest.raises(TypeError, match=kw):
            FusedLayerNormQuantMxfp8Kernel(hidden_size=64, **{kw: 1})  # type: ignore[arg-type]

    for bad_eps in (0, -1, 1e-50, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="eps"):
            fused_layer_norm_quant_mxfp8_reference(
                torch.ones(1, 32, dtype=torch.float16), eps=bad_eps
            )

    for bad_dev in (
        True,
        False,
        -1,
        128,
        "cuda:255",
        256,
        1000,
        "cpu",
        "cuda:",
        "cuda:-1",
        "cuda:01",
        "cuda:0\n",
        "cuda:256",
        "cuda:999999999999999999",
        " cuda:0",
        "cuda:0:1",
        "cuda:abc",
        torch.device("cpu"),
    ):
        with pytest.raises(ValueError, match="CUDA device"):
            compile_fused_layer_norm_quant_mxfp8(hidden_size=64, device=bad_dev)  # type: ignore[arg-type]


def test_is_supported_gating_and_host_portability_cpu(monkeypatch) -> None:
    # Portable across both CPU-only and live SM120 GPU hosts.
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: False)
        mp.setattr(torch.cuda, "device_count", lambda: 0)
        mp.setattr(mod, "default_is_supported", lambda *_a, **_kw: False)
        for valid_dev in (
            None,
            0,
            "cuda",
            "cuda:0",
            torch.device("cuda"),
            torch.device("cuda", 0),
        ):
            assert is_supported(valid_dev) is False

    # Simulated 2-GPU SM120 host: verify valid delegation and strict rejection without raising.
    delegated: list[object] = []

    def _spy_default(target=None):
        delegated.append(target)
        return True

    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setattr(torch.cuda, "device_count", lambda: 2)
        mp.setattr(mod, "default_is_supported", _spy_default)

        assert is_supported() is True
        assert is_supported(None) is True
        assert is_supported(0) is True
        assert is_supported(1) is True
        assert is_supported("cuda") is True
        assert is_supported("cuda:0") is True
        assert is_supported("cuda:1") is True
        assert is_supported(torch.device("cuda", 1)) is True
        assert len(delegated) == 8

        delegated.clear()
        for invalid in (
            True,
            False,
            -1,
            2,
            256,
            1 << 64,
            "cpu",
            "meta",
            "cuda:",
            "cuda:-1",
            "cuda:01",
            "cuda:0\n",
            "cuda:2",
            "cuda:256",
            "cuda:999999999999999999999999",
            " cuda:0",
            "cuda:0:1",
            "cuda:foo",
            torch.device("cpu"),
            1.5,
            object(),
        ):
            assert is_supported(invalid) is False  # type: ignore[arg-type]
        assert delegated == []


def test_chan_welford_anchor_dc_offset_constant_empty_lanes_cpu() -> None:
    """Verify per-thread anchor + Chan merge on DC offsets, constants, and empty lanes."""
    gen = torch.Generator(device="cpu").manual_seed(2026)

    # 1. Large DC offset (1000.0 + 1e-3 residual): naive E[x^2] - E[x]^2 suffers catastrophic
    #    cancellation in FP32 while anchor-shifted Chan matches float64 ground truth!
    for n in (32, 96, 768, 5120):
        base = torch.full((n,), 1000.0, dtype=torch.float32)
        delta = torch.randn((n,), generator=gen, dtype=torch.float32) * 1e-3
        row = base + delta

        ref_mean = float(row.to(torch.float64).mean().item())
        ref_var = float(((row.to(torch.float64) - ref_mean) ** 2).mean().item())

        chan_mean, chan_var = _simulate_anchor_chan_welford_fp32(row, hidden_size=n)
        assert abs(chan_mean - ref_mean) < 1e-4
        assert abs(chan_var - ref_var) / ref_var < 1e-5

        # Prove naive E[x^2] - E[x]^2 suffers catastrophic cancellation on this exact input.
        naive_var = float(((row * row).mean() - row.mean() ** 2).item())
        assert abs(naive_var - ref_var) / ref_var >= 0.99

    # 2. Constant row 7.5 across empty-lane N=32, N=96, N=768, N=5120:
    #    exact mean=7.5, var=0.0, zero-block ue8m0 == 0 -> dequant == 0.0.
    for n in (32, 96, 768, 5120):
        const_row = torch.full((n,), 7.5, dtype=torch.float32)
        c_mean, c_var = _simulate_anchor_chan_welford_fp32(const_row, hidden_size=n)
        assert c_mean == 7.5
        assert c_var == 0.0

        x_const = torch.full((3, n), 7.5, dtype=torch.bfloat16)
        for layout in ("linear", "swizzled"):
            q, sf = fused_layer_norm_quant_mxfp8_reference(
                x_const, eps=1e-5, scale_layout=layout
            )
            assert int(sf.view(torch.uint8).sum().item()) == 0
            assert int(q.view(torch.uint8).sum().item()) == 0
            dq = dequantize_mxfp8_reference(q, sf, scale_layout=layout)
            assert torch.equal(dq, torch.zeros((3, n), dtype=torch.float32))

    # 3. Large DC offset through fused_layer_norm_quant_mxfp8_reference vs FP64 oracle.
    x_dc = torch.full((4, 96), 1000.0, dtype=torch.float16)
    res_dc = (torch.randn((4, 96), generator=gen, dtype=torch.float32) * 1e-2).to(
        torch.float16
    )
    q_dc, sf_dc, r_out = fused_layer_norm_quant_mxfp8_reference(
        x_dc,
        residual=res_dc,
        return_residual_out=True,
        eps=1e-5,
        scale_layout="swizzled",
    )
    dq_dc = dequantize_mxfp8_reference(q_dc, sf_dc, scale_layout="swizzled")
    oracle_dc = _independent_fp64_oracle(x_dc, residual=res_dc, eps=1e-5)
    rel_err = float((dq_dc - oracle_dc).norm() / oracle_dc.norm())
    assert rel_err < 0.04
    torch.testing.assert_close(
        r_out, (x_dc.float() + res_dc.float()).to(torch.float16), atol=0, rtol=0
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("scale_layout", ["linear", "swizzled"])
@pytest.mark.parametrize(
    "m,n,adaln_b,has_res,has_affine",
    [
        (1, 32, 0, False, True),
        (16, 96, 0, True, True),
        (64, 768, 2, True, False),
        (4, 3072, 4, True, True),
        (8, 3072, 2, False, True),
    ],
)
def test_reference_and_benchmark_unfused_baselines_cpu(
    dtype: torch.dtype,
    scale_layout: str,
    m: int,
    n: int,
    adaln_b: int,
    has_res: bool,
    has_affine: bool,
) -> None:
    """Directly invoke and verify module reference AND benchmark unfused helpers on CPU."""
    gen = torch.Generator(device="cpu").manual_seed(101 + m + n)
    x = torch.randn((m, n), generator=gen, dtype=torch.float32).to(dtype)
    res = (
        torch.randn((m, n), generator=gen, dtype=torch.float32).to(dtype)
        if has_res
        else None
    )
    w = (
        (1.0 + 0.1 * torch.randn((n,), generator=gen, dtype=torch.float32)).to(dtype)
        if has_affine
        else None
    )
    b = (
        (0.1 * torch.randn((n,), generator=gen, dtype=torch.float32)).to(dtype)
        if has_affine
        else None
    )
    sh = (
        (0.1 * torch.randn((adaln_b, n), generator=gen, dtype=torch.float32)).to(dtype)
        if adaln_b > 0
        else None
    )
    sc = (
        (0.1 * torch.randn((adaln_b, n), generator=gen, dtype=torch.float32)).to(dtype)
        if adaln_b > 0
        else None
    )

    oracle = _independent_fp64_oracle(
        x, residual=res, weight=w, bias=b, shift=sh, scale=sc, eps=1e-5
    )

    ref_q, ref_sf = fused_layer_norm_quant_mxfp8_reference(
        x,
        residual=res,
        weight=w,
        bias=b,
        shift=sh,
        scale=sc,
        eps=1e-5,
        scale_layout=scale_layout,
    )
    ref_dq = dequantize_mxfp8_reference(ref_q, ref_sf, scale_layout=scale_layout)
    assert float((ref_dq - oracle).norm() / oracle.norm().clamp_min(1e-6)) < 0.04

    # Invoke benchmark eager unfused baseline helper directly on CPU.
    eager_res_out = torch.empty_like(x) if has_res else None
    eager_q, eager_sf = bench_mod._unfused_eager(
        x,
        residual=res,
        residual_out=eager_res_out,
        weight=w,
        bias=b,
        shift=sh,
        scale=sc,
        eps=1e-5,
        scale_layout=scale_layout,
    )
    eager_dq = dequantize_mxfp8_reference(eager_q, eager_sf, scale_layout=scale_layout)
    assert float((eager_dq - ref_dq).norm() / ref_dq.norm().clamp_min(1e-6)) < 0.05
    if has_res and eager_res_out is not None:
        torch.testing.assert_close(
            eager_res_out, (x.float() + res.float()).to(dtype), atol=0, rtol=0
        )

    # Invoke benchmark shipping-b12x unfused baseline helper directly on CPU with CPU quant stub.
    groups = n // 32
    m_tiles = (m + 127) // 128
    k_tiles = (groups + 3) // 4
    b12x_q = torch.empty((m, n), dtype=torch.float8_e4m3fn)
    b12x_sf_rows = torch.empty((m, groups), dtype=torch.uint8)
    b12x_sf_mma_base = torch.empty((1, m_tiles, k_tiles, 32, 4, 4), dtype=torch.uint8)
    b12x_sf_mma = b12x_sf_mma_base.permute(3, 4, 1, 5, 2, 0)
    b12x_res_out = torch.empty_like(x) if has_res else None

    def _cpu_mxfp8_quant(src, vals, sr, sm):
        blocked = src.float().reshape(m, groups, 32)
        amax = blocked.abs().amax(dim=-1)
        sf_u8, inv = _pow2_ceil_ue8m0_ref(amax)
        q_local = (
            (blocked * inv.unsqueeze(-1))
            .clamp(-FLOAT8_E4M3_MAX, FLOAT8_E4M3_MAX)
            .to(torch.float8_e4m3fn)
            .reshape(m, n)
        )
        vals.copy_(q_local)
        sr.copy_(sf_u8)
        swz = _swizzle_scales_ref(sf_u8).reshape(1, m_tiles, k_tiles, 32, 4, 4)
        sm.copy_(swz.permute(3, 4, 1, 5, 2, 0))

    bench_mod._unfused_b12x(
        x,
        values=b12x_q,
        scale_rows=b12x_sf_rows,
        scale_mma=b12x_sf_mma,
        quantize_fn=_cpu_mxfp8_quant,
        residual=res,
        residual_out=b12x_res_out,
        weight=w,
        bias=b,
        shift=sh,
        scale=sc,
        eps=1e-5,
    )
    b12x_dq_lin = dequantize_mxfp8_reference(
        b12x_q, b12x_sf_rows, scale_layout="linear"
    )
    b12x_dq_swz = dequantize_mxfp8_reference(
        b12x_q, b12x_sf_mma, scale_layout="swizzled"
    )
    torch.testing.assert_close(b12x_dq_lin, b12x_dq_swz, atol=0, rtol=0)
    assert float((b12x_dq_lin - oracle).norm() / oracle.norm().clamp_min(1e-6)) < 0.04


def test_reference_optional_combos_fp32_params_e8m0_and_empty_m_cpu() -> None:
    """Verify shift-only, scale-only, FP32 params, float8_e8m0fnu scales, and M=0."""
    gen = torch.Generator(device="cpu").manual_seed(55)
    m, n = 6, 96
    x = torch.randn((m, n), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    w_fp32 = 1.0 + 0.1 * torch.randn((n,), generator=gen, dtype=torch.float32)
    b_fp32 = 0.1 * torch.randn((n,), generator=gen, dtype=torch.float32)
    sh_fp32 = 0.2 * torch.randn((2, n), generator=gen, dtype=torch.float32)
    sc_fp32 = 0.2 * torch.randn((2, n), generator=gen, dtype=torch.float32)

    for kw in (
        dict(weight=w_fp32, bias=None, shift=sh_fp32, scale=None),
        dict(weight=None, bias=b_fp32, shift=None, scale=sc_fp32),
        dict(weight=w_fp32, bias=b_fp32, shift=sh_fp32, scale=sc_fp32),
    ):
        oracle = _independent_fp64_oracle(x, **kw, eps=1e-5)
        for layout in ("linear", "swizzled"):
            q, sf = fused_layer_norm_quant_mxfp8_reference(
                x,
                **kw,
                eps=1e-5,
                scale_layout=layout,
                scale_dtype=torch.float8_e8m0fnu,
            )
            assert sf.dtype is torch.float8_e8m0fnu
            dq = dequantize_mxfp8_reference(q, sf, scale_layout=layout)
            assert float((dq - oracle).norm() / oracle.norm().clamp_min(1e-6)) < 0.04

    # M=0 empty batch across reference and benchmark eager baseline.
    x0 = torch.empty((0, 96), dtype=torch.bfloat16)
    r0 = torch.empty((0, 96), dtype=torch.bfloat16)
    q0, sf0, ro0 = fused_layer_norm_quant_mxfp8_reference(
        x0, residual=r0, return_residual_out=True, scale_layout="swizzled"
    )
    assert q0.shape == (0, 96) and sf0.shape == (0, 4) and ro0.shape == (0, 96)
    assert dequantize_mxfp8_reference(q0, sf0, scale_layout="swizzled").shape == (0, 96)
    eq0, esf0 = bench_mod._unfused_eager(x0, scale_layout="swizzled")
    assert eq0.shape == (0, 96) and esf0.shape == (0, 4)

    # Non-CUDA tensor rejection in public GPU launcher.
    with pytest.raises(ValueError, match="CUDA tensor"):
        fused_layer_norm_quant_mxfp8(x)


def test_benchmark_dry_run_no_gpu_queries_and_json_out_cpu(monkeypatch) -> None:
    """Benchmark dry-run supports warm/cold-l2, absent json-out dirs, and zero GPU queries."""
    from benchmarks.experimental.b12x import common as bench_common

    def _forbid_gpu(*_a, **_kw):
        raise AssertionError("dry-run must not query CUDA or HardwareInfo")

    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "get_device_properties", _forbid_gpu)
        mp.setattr(torch.cuda, "current_device", _forbid_gpu)
        mp.setattr(bench_common, "get_hardware_info", _forbid_gpu)

        with tempfile.TemporaryDirectory() as tmp:
            warm_json = Path(tmp) / "nested" / "warm" / "out.json"
            bench_mod.main(
                ["--dry-run", "--filter", "edge_", "--json-out", str(warm_json)]
            )
            assert warm_json.is_file()
            warm_data = json.loads(warm_json.read_text(encoding="utf-8"))
            assert warm_data["dry_run"] is True
            assert warm_data["cold_l2"] is False
            assert warm_data["resolved_l2_flush_bytes"] == 0
            assert warm_data["fast_math"] is False
            assert len(warm_data["cases"]) == 2

            cold_json = Path(tmp) / "nested" / "cold" / "out.json"
            bench_mod.main(
                [
                    "--dry-run",
                    "--cold-l2",
                    "--filter",
                    "dit_m64",
                    "--json-out",
                    str(cold_json),
                ]
            )
            assert cold_json.is_file()
            cold_data = json.loads(cold_json.read_text(encoding="utf-8"))
            assert cold_data["dry_run"] is True
            assert cold_data["cold_l2"] is True
            assert cold_data["resolved_l2_flush_bytes"] > 0
            assert cold_data["fast_math"] is False


def test_aliasing_residual_discipline_and_mixed_dtype_overlaps_cpu() -> None:
    m, n = 4, 64
    x = torch.empty((m, n), dtype=torch.bfloat16)
    res = torch.empty((m, n), dtype=torch.bfloat16)
    res_out = torch.empty((m, n), dtype=torch.bfloat16)
    w = torch.empty((n,), dtype=torch.bfloat16)
    b = torch.empty((n,), dtype=torch.bfloat16)
    sh = torch.empty((2, n), dtype=torch.bfloat16)
    sc = torch.empty((2, n), dtype=torch.bfloat16)
    out_q = torch.empty((m, n), dtype=torch.float8_e4m3fn)
    out_sf = torch.empty((m, n // 32), dtype=torch.uint8)

    # Disjoint buffers and exact in-place residual_out aliases pass.
    _check_aliasing(
        x=x,
        residual=res,
        residual_out=res_out,
        weight=w,
        bias=b,
        shift=sh,
        scale=sc,
        out_q=out_q,
        out_sf=out_sf,
    )
    _check_aliasing(
        x=x,
        residual=res,
        residual_out=res,
        weight=w,
        bias=b,
        shift=sh,
        scale=sc,
        out_q=out_q,
        out_sf=out_sf,
    )
    _check_aliasing(
        x=x,
        residual=res,
        residual_out=x,
        weight=w,
        bias=b,
        shift=sh,
        scale=sc,
        out_q=out_q,
        out_sf=out_sf,
    )
    _check_aliasing(
        x=x,
        residual=x,
        residual_out=x,
        weight=w,
        bias=b,
        shift=sh,
        scale=sc,
        out_q=out_q,
        out_sf=out_sf,
    )

    # Partial residual_out overlap with x or residual is rejected.
    big = torch.empty((m + 1, n), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="partially overlap"):
        _check_aliasing(
            x=big[:m],
            residual=res,
            residual_out=big[1:],
            weight=w,
            bias=b,
            shift=sh,
            scale=sc,
            out_q=out_q,
            out_sf=out_sf,
        )
    # Mixed-dtype overlap between out_q and x is rejected.
    x_as_fp8 = x.view(torch.float8_e4m3fn)[:, :n]
    with pytest.raises(ValueError, match="out_q must not overlap input x"):
        _check_aliasing(
            x=x,
            residual=res,
            residual_out=res_out,
            weight=w,
            bias=b,
            shift=sh,
            scale=sc,
            out_q=x_as_fp8,
            out_sf=out_sf,
        )
    # residual_out overlapping weight/shift/out_q/out_sf is rejected.
    with pytest.raises(ValueError, match="residual_out must not overlap parameter"):
        _check_aliasing(
            x=x,
            residual=res,
            residual_out=res_out,
            weight=res_out[0],
            bias=b,
            shift=sh,
            scale=sc,
            out_q=out_q,
            out_sf=out_sf,
        )
    # Canonical 6D MMA swizzled scale view validation and overlap detection.
    mma_base = torch.empty((1, 1, 1, 32, 4, 4), dtype=torch.uint8)
    mma_view = mma_base.permute(3, 4, 1, 5, 2, 0)
    _validate_swizzled_scale_tensor(mma_view, num_rows=m, hidden_size=n)
    with pytest.raises(ValueError, match="6D MMA view stride"):
        _validate_swizzled_scale_tensor(
            mma_view.transpose(0, 1).reshape(32, 4, 1, 4, 1, 1),
            num_rows=m,
            hidden_size=n,
        )
    with pytest.raises(ValueError, match="out_q and out_sf must not overlap"):
        _check_aliasing(
            x=x,
            residual=None,
            residual_out=None,
            weight=None,
            bias=None,
            shift=None,
            scale=None,
            out_q=mma_base.reshape(-1)[: m * n].view(torch.float8_e4m3fn).view(m, n),
            out_sf=mma_view,
        )


def test_program_cache_planning_bypass_deferred_init_dynamic_m_and_eviction_cpu(
    monkeypatch,
) -> None:
    """Verify planning() bypass, POD spec, deferred Kernel init, hit recording, dynamic M, eviction."""
    clear_caches()
    prog_key = ProgramKey("cute", "a" * 64, mod.FUSED_LAYER_NORM_QUANT_MXFP8_COMPILE_ID)
    init_calls = 0
    seen_specs = []
    real_init = FusedLayerNormQuantMxfp8Kernel.__init__

    def _counting_init(self, *args, **kwargs):
        nonlocal init_calls
        init_calls += 1
        return real_init(self, *args, **kwargs)

    def _fake_compile(_kernel, *_args, compile_spec=None, **_kw):
        seen_specs.append(compile_spec)
        if compile_plan.planning() or compile_plan.compile_only_launches_enabled():
            compile_plan.record_program(prog_key)
            return DeferredCuTeKernel(prog_key, ("test", "ln_mxfp8"))
        return CompiledCuTeProgram(lambda *_a: None, prog_key)

    with monkeypatch.context() as mp:
        mp.setattr(FusedLayerNormQuantMxfp8Kernel, "__init__", _counting_init)
        mp.setattr(mod, "b12x_compile", _fake_compile)
        mp.setattr(mod, "current_cuda_stream", lambda: cuda.CUstream(0))
        mp.setattr(mod, "raise_if_kernel_resolution_frozen", lambda *_a, **_kw: None)
        mp.setattr(torch.cuda, "device", lambda *_a, **_kw: nullcontext())
        mp.setattr(torch.cuda, "is_available", lambda: False)
        mp.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        mp.setattr(mod, "is_supported", lambda *_a, **_kw: True)
        # Isolate global program_cache registries so xdist sibling tests cannot affect eviction counts.
        mod_entries = [
            entry
            for entry in program_cache._MAPPING_CACHES
            if entry[0] is mod._PROGRAM_CACHE
        ]
        assert len(mod_entries) == 1
        mp.setattr(program_cache, "_CACHES", weakref.WeakSet())
        mp.setattr(program_cache, "_MAPPING_CACHES", mod_entries)
        mp.setattr(compile_plan, "_NATIVE_JITS", set())

        # 1. planning() bypass: DeferredCuTeKernel MUST NOT enter _PROGRAM_CACHE; spec.legacy is False.
        with plan_compilations() as planned:
            planned_carrier = compile_fused_layer_norm_quant_mxfp8(
                hidden_size=768,
                dtype=torch.bfloat16,
                has_residual=True,
                has_shift=True,
                has_scale=True,
                scale_layout="swizzled",
                use_pdl=True,
                fast_math=False,
                device=0,
            )
        assert isinstance(planned_carrier.compiled, DeferredCuTeKernel)
        assert planned == {prog_key}
        assert len(mod._PROGRAM_CACHE) == 0
        assert seen_specs[-1].legacy is False

        # 1b. compile_only_launches() bypass: skips load_programs() and MUST NOT poison _PROGRAM_CACHE.
        with compile_plan.compile_only_launches():
            compile_only_carrier = compile_fused_layer_norm_quant_mxfp8(
                hidden_size=768,
                dtype=torch.bfloat16,
                has_residual=True,
                has_shift=True,
                has_scale=True,
                scale_layout="swizzled",
                use_pdl=True,
                fast_math=False,
                device=0,
            )
        assert isinstance(compile_only_carrier.compiled, DeferredCuTeKernel)
        assert len(mod._PROGRAM_CACHE) == 0

        # 2. Normal compile populates _PROGRAM_CACHE once; warm hit skips Kernel.__init__.
        init_calls = 0
        first = compile_fused_layer_norm_quant_mxfp8(
            hidden_size=768,
            dtype=torch.bfloat16,
            has_residual=True,
            has_shift=True,
            has_scale=True,
            scale_layout="swizzled",
            use_pdl=True,
            fast_math=False,
            device=0,
        )
        assert init_calls == 1
        assert len(mod._PROGRAM_CACHE) == 1
        assert program_keys(first) == (prog_key,)

        # Warm hit must record program in active observers AND retain carriers without re-init.
        with observe_programs() as observed, retain_compiled_programs() as retained:
            second = compile_fused_layer_norm_quant_mxfp8(
                hidden_size=768,
                dtype=torch.bfloat16,
                has_residual=True,
                has_shift=True,
                has_scale=True,
                scale_layout="swizzled",
                use_pdl=True,
                fast_math=False,
                device=0,
            )
            assert second is first
            assert init_calls == 1
            assert prog_key in observed
            assert prog_key in compile_plan.program_keys(
                tuple(retained.owners.values())
            )

        # 3. Dynamic M and seq_len share one single cached program (cache size == 1).
        launched_args = []
        mp.setattr(mod, "run_compiled", lambda comp, a: launched_args.append((comp, a)))
        for m_val, cond_b in ((1, 1), (4, 1), (16, 4), (64, 4), (256, 256)):
            # Simulate CUDA device check for launcher path via _compile_device reuse.
            out_carrier = mod._compile_device(
                device=torch.device("cuda", 0),
                device_ordinal=0,
                hidden_size=768,
                dtype=torch.bfloat16,
                has_residual=True,
                write_residual_out=False,
                has_weight=False,
                has_bias=False,
                has_shift=True,
                has_scale=True,
                weight_is_fp32=False,
                bias_is_fp32=False,
                shift_is_fp32=False,
                scale_is_fp32=False,
                scale_layout="swizzled",
                use_pdl=True,
                fast_math=False,
            )
            assert out_carrier is first
            out_carrier(Int32(m_val), Int32(m_val // cond_b))
        assert len(mod._PROGRAM_CACHE) == 1
        assert len(launched_args) == 5

        # 4. Program cache eviction: live retention protects cached program until released.
        assert program_cache.evict_unretained({prog_key}) == 0
        assert program_cache.evict_unretained(set()) == 0
        assert len(mod._PROGRAM_CACHE) == 1
        retained.owners.clear()
        del retained
        gc.collect()
        assert program_cache.evict_unretained(set()) >= 1
        assert len(mod._PROGRAM_CACHE) == 0

        # 5. Cold compile miss during CUDA Graph capture fails closed.
        mp.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        with pytest.raises(RuntimeError, match="CUDA Graph capture"):
            compile_fused_layer_norm_quant_mxfp8(hidden_size=768, device=0)

        mp.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        mp.setattr(
            cuda,
            "cuStreamIsCapturing",
            lambda _s: (
                cuda.CUresult.CUDA_SUCCESS,
                cuda.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_ACTIVE,
            ),
        )
        with pytest.raises(RuntimeError, match="CUDA Graph capture"):
            compile_fused_layer_norm_quant_mxfp8(
                hidden_size=768, device=0, stream=cuda.CUstream(1)
            )
    clear_caches()


def test_pdl_early_release_producer_ordering_and_offline_compile_cpu() -> None:
    """Compile early-release PDL producer offline for sm_120a and assert release < sleep < store."""
    with tempfile.TemporaryDirectory() as dump_dir:
        producer = _EarlyReleasePdlProducerKernel(sleep_iters=4, sleep_ns=500_000)
        compiled = cute.compile(
            producer,
            cute_make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
            cute_make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
            Int32(64),
            make_fake_stream(),
            options=f"--gpu-arch=sm_120a --keep-ptx --dump-dir={dump_dir}",
            no_jit_engine=True,
        )
        assert compiled is not None
        ptx_files = list(Path(dump_dir).glob("*.ptx"))
        assert ptx_files, "expected generated sm_120a PTX for early-release producer"
        ptx = ptx_files[0].read_text(encoding="utf-8")
        pos_release = ptx.find("griddepcontrol.launch_dependents")
        pos_sleep = ptx.find("nanosleep.u32")
        pos_store = ptx.find("st.global.u32")
        assert pos_release >= 0 and pos_sleep >= 0 and pos_store >= 0
        assert pos_release < pos_sleep < pos_store


@pytest.mark.parametrize(
    "cfg",
    [
        dict(
            hidden_size=32,
            dtype=torch.bfloat16,
            scale_layout="linear",
            use_pdl=True,
            fast_math=False,
        ),
        dict(
            hidden_size=96,
            dtype=torch.float16,
            has_residual=True,
            write_residual_out=True,
            has_weight=True,
            has_bias=True,
            scale_layout="swizzled",
            use_pdl=True,
            fast_math=False,
        ),
        dict(
            hidden_size=768,
            dtype=torch.bfloat16,
            has_residual=True,
            write_residual_out=True,
            has_weight=True,
            has_bias=True,
            has_shift=True,
            has_scale=True,
            weight_is_fp32=True,
            scale_layout="swizzled",
            use_pdl=True,
            fast_math=False,
        ),
        dict(
            hidden_size=4096,
            dtype=torch.float16,
            has_weight=True,
            scale_layout="linear",
            use_pdl=False,
            fast_math=True,
        ),
        dict(
            hidden_size=8192,
            dtype=torch.bfloat16,
            has_residual=True,
            has_shift=True,
            has_scale=True,
            scale_layout="swizzled",
            use_pdl=True,
            fast_math=False,
        ),
        dict(
            hidden_size=20480,
            dtype=torch.bfloat16,
            has_residual=True,
            write_residual_out=True,
            has_weight=True,
            scale_layout="linear",
            use_pdl=False,
            fast_math=False,
        ),
    ],
)
def test_offline_sm120a_compile_variants_and_ptx_behavior_cpu(cfg: dict) -> None:
    """Offline sm_120a compile across tails, single/two-pass, PDL on/off, fast_math on/off."""
    kernel = FusedLayerNormQuantMxfp8Kernel(**cfg)
    fake_ptrs = _make_fake_compile_pointers(
        kernel.dtype,
        weight_is_fp32=kernel.weight_is_fp32,
        bias_is_fp32=kernel.bias_is_fp32,
        shift_is_fp32=kernel.shift_is_fp32,
        scale_is_fp32=kernel.scale_is_fp32,
    )
    with tempfile.TemporaryDirectory() as dump_dir:
        compiled = cute.compile(
            kernel,
            *fake_ptrs,
            Float32(1e-5),
            Int32(1),
            Int32(1),
            make_fake_stream(),
            options=f"--gpu-arch=sm_120a --keep-ptx --dump-dir={dump_dir}",
            no_jit_engine=True,
        )
        assert compiled is not None
        ptx_files = list(Path(dump_dir).glob("*.ptx"))
        assert ptx_files
        ptx = ptx_files[0].read_text(encoding="utf-8")

        if kernel.use_pdl:
            pos_wait = ptx.find("griddepcontrol.wait")
            pos_rel = ptx.rfind("griddepcontrol.launch_dependents")
            first_ld = ptx.find("ld.global")
            last_st = ptx.rfind("st.global")
            assert pos_wait >= 0 and pos_rel >= 0
            assert pos_wait < first_ld
            assert last_st < pos_rel
        else:
            assert "griddepcontrol.wait" not in ptx
            assert "griddepcontrol.launch_dependents" not in ptx

        if kernel.fast_math:
            assert "rsqrt.approx" in ptx
            assert "sqrt.rn.f32" not in ptx
        else:
            assert "sqrt.rn.f32" in ptx
            assert "div.rn.f32" in ptx
            assert "rsqrt.approx" not in ptx


# ---------------------------------------------------------------------------
# SM120 GPU parity, numerics, aliasing, unaligned tails, CUDA Graph & PDL tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "m,n,dtype,scale_layout,has_res,wr_res,has_w,has_b,adaln_b,use_pdl,fast_math",
    [
        # Small & non-power-of-two edges
        (0, 32, torch.bfloat16, "linear", False, False, True, True, 0, True, False),
        (1, 32, torch.bfloat16, "linear", False, False, False, False, 0, True, False),
        (1, 32, torch.float16, "swizzled", True, True, True, True, 1, False, False),
        (16, 96, torch.bfloat16, "swizzled", True, True, True, True, 4, True, False),
        # Target DiT & LLM dims across linear, swizzled, per-row & seq-broadcast AdaLN
        (64, 768, torch.bfloat16, "swizzled", True, True, False, False, 2, True, False),
        (16, 1536, torch.float16, "linear", True, False, True, True, 4, False, True),
        (
            4,
            2560,
            torch.bfloat16,
            "swizzled",
            False,
            False,
            True,
            False,
            0,
            True,
            False,
        ),
        (64, 3072, torch.bfloat16, "swizzled", True, True, True, True, 4, True, False),
        (
            16,
            3840,
            torch.float16,
            "swizzled",
            False,
            False,
            False,
            True,
            16,
            True,
            False,
        ),
        (256, 4096, torch.bfloat16, "swizzled", True, True, True, True, 0, True, False),
        (64, 5120, torch.bfloat16, "linear", True, True, True, True, 0, False, False),
        (16, 7168, torch.bfloat16, "swizzled", True, False, True, True, 4, True, False),
        (4, 8192, torch.bfloat16, "swizzled", True, True, True, True, 0, True, False),
        # Two-pass large-N fallback (> 16384)
        (2, 20480, torch.bfloat16, "linear", True, True, True, True, 0, False, False),
    ],
)
def test_gpu_parity_optional_combinations_and_scale_layouts(
    m: int,
    n: int,
    dtype: torch.dtype,
    scale_layout: str,
    has_res: bool,
    wr_res: bool,
    has_w: bool,
    has_b: bool,
    adaln_b: int,
    use_pdl: bool,
    fast_math: bool,
) -> None:
    device = _require_sm12x()
    torch.manual_seed(42 + m + n)
    x = torch.randn((m, n), dtype=torch.float32, device=device).to(dtype)
    res = (
        torch.randn((m, n), dtype=torch.float32, device=device).to(dtype)
        if has_res
        else None
    )
    res_out = torch.full((m, n), -7.0, dtype=dtype, device=device) if wr_res else None
    w = (
        (1.0 + 0.1 * torch.randn((n,), dtype=torch.float32, device=device)).to(dtype)
        if has_w
        else None
    )
    b = (
        (0.1 * torch.randn((n,), dtype=torch.float32, device=device)).to(dtype)
        if has_b
        else None
    )
    sh = (
        (0.1 * torch.randn((adaln_b, n), dtype=torch.float32, device=device)).to(dtype)
        if adaln_b > 0
        else None
    )
    sc = (
        (0.1 * torch.randn((adaln_b, n), dtype=torch.float32, device=device)).to(dtype)
        if adaln_b > 0
        else None
    )

    out_q = torch.full((m, n), 0x55, dtype=torch.uint8, device=device).view(
        torch.float8_e4m3fn
    )
    sf_shape = mxfp8_scale_shape(m, n, scale_layout=scale_layout)
    # Pre-fill with 0xAA to prove swizzled K-padding and M-padding are deterministically zeroed.
    out_sf = torch.full(sf_shape, 0xAA, dtype=torch.uint8, device=device)

    fused_layer_norm_quant_mxfp8(
        x,
        out_q=out_q,
        out_sf=out_sf,
        residual=res,
        residual_out=res_out,
        weight=w,
        bias=b,
        shift=sh,
        scale=sc,
        eps=1e-5,
        scale_layout=scale_layout,
        use_pdl=use_pdl,
        fast_math=fast_math,
    )
    torch.cuda.synchronize(device)

    ref = fused_layer_norm_quant_mxfp8_reference(
        x,
        residual=res,
        return_residual_out=wr_res,
        weight=w,
        bias=b,
        shift=sh,
        scale=sc,
        eps=1e-5,
        scale_layout=scale_layout,
    )
    if wr_res:
        ref_q, ref_sf, ref_res = ref
        assert res_out is not None
        torch.testing.assert_close(res_out, ref_res, atol=0, rtol=0)
    else:
        ref_q, ref_sf = ref

    if m == 0:
        assert out_q.shape == (0, n)
        assert out_sf.shape == sf_shape
        return

    dq_got = dequantize_mxfp8_reference(out_q, out_sf, scale_layout=scale_layout)
    dq_ref = dequantize_mxfp8_reference(ref_q, ref_sf, scale_layout=scale_layout)
    rel_l2 = float((dq_got - dq_ref).norm() / dq_ref.norm().clamp_min(1e-6))
    assert rel_l2 < (0.01 if not fast_math else 0.02)

    if scale_layout == "swizzled":
        # Verify padding bytes (M-padding and K-tail padding) are zeroed identically to ref_sf.
        pad_mask = ref_sf == 0
        if pad_mask.any():
            assert torch.equal(out_sf[pad_mask], torch.zeros_like(out_sf[pad_mask]))


def test_gpu_dynamic_m_single_cache_entry_and_6d_mma_view() -> None:
    """Verify cache size == 1 across varying M and seq_len, plus 6D MMA scale view."""
    device = _require_sm12x()
    clear_caches()
    n = 768
    w = torch.ones((n,), dtype=torch.bfloat16, device=device)
    for m, cond_b in (
        (1, 1),
        (4, 1),
        (16, 4),
        (64, 4),
        (256, 256),
        (1024, 4),
        (4096, 4),
    ):
        x = torch.randn((m, n), dtype=torch.bfloat16, device=device)
        sh = torch.zeros((cond_b, n), dtype=torch.bfloat16, device=device)
        sc = torch.zeros((cond_b, n), dtype=torch.bfloat16, device=device)
        out_q = torch.empty((m, n), dtype=torch.float8_e4m3fn, device=device)
        m_tiles = (m + 127) // 128
        k_tiles = (n // 32 + 3) // 4
        mma_base = torch.full(
            (1, m_tiles, k_tiles, 32, 4, 4), 0xAA, dtype=torch.uint8, device=device
        )
        mma_view = mma_base.permute(3, 4, 1, 5, 2, 0)
        fused_layer_norm_quant_mxfp8(
            x,
            out_q=out_q,
            out_sf=mma_view,
            weight=w,
            shift=sh,
            scale=sc,
            scale_layout="swizzled",
            use_pdl=True,
            fast_math=False,
        )
        assert len(mod._PROGRAM_CACHE) == 1
    torch.cuda.synchronize(device)


@pytest.mark.parametrize("n", [32, 96, 768, 4096])
def test_gpu_dc_offset_constant_and_zero_block_numerics(n: int) -> None:
    """Verify zero catastrophic cancellation on DC=1000+eps, constant 7.5, and zero blocks."""
    device = _require_sm12x()
    torch.manual_seed(777 + n)

    # Constant 7.5 -> zero variance -> norm == 0 -> ue8m0 == 0 -> dequant == 0.0.
    x_const = torch.full((4, n), 7.5, dtype=torch.bfloat16, device=device)
    for layout in ("linear", "swizzled"):
        q_c, sf_c = fused_layer_norm_quant_mxfp8(
            x_const, eps=1e-5, scale_layout=layout, use_pdl=False, fast_math=False
        )
        torch.cuda.synchronize(device)
        assert int(sf_c.view(torch.uint8).sum().item()) == 0
        assert int(q_c.view(torch.uint8).sum().item()) == 0
        dq_c = dequantize_mxfp8_reference(q_c, sf_c, scale_layout=layout)
        assert torch.equal(
            dq_c, torch.zeros((4, n), dtype=torch.float32, device=device)
        )

    # Large DC offset x = 1000.0 + residual(1e-2) in FP16 -> matches FP64 oracle closely.
    x_dc = torch.full((4, n), 1000.0, dtype=torch.float16, device=device)
    res_dc = (torch.randn((4, n), dtype=torch.float32, device=device) * 1e-2).to(
        torch.float16
    )
    q_dc, sf_dc = fused_layer_norm_quant_mxfp8(
        x_dc,
        residual=res_dc,
        eps=1e-5,
        scale_layout="swizzled",
        use_pdl=True,
        fast_math=False,
    )
    torch.cuda.synchronize(device)
    dq_dc = dequantize_mxfp8_reference(q_dc, sf_dc, scale_layout="swizzled")
    oracle_dc = _independent_fp64_oracle(
        x_dc.cpu(), residual=res_dc.cpu(), eps=1e-5
    ).to(device)
    rel_err = float((dq_dc - oracle_dc).norm() / oracle_dc.norm())
    assert rel_err < 0.04


@pytest.mark.parametrize("n", [96, 768, 4096, 20480])
def test_gpu_residual_in_place_aliasing(n: int) -> None:
    """Verify exact in-place residual_out aliases (is residual, is x) match out-of-place."""
    device = _require_sm12x()
    torch.manual_seed(909 + n)
    m = 4
    x0 = torch.randn((m, n), dtype=torch.bfloat16, device=device)
    r0 = torch.randn((m, n), dtype=torch.bfloat16, device=device)
    w = 1.0 + 0.1 * torch.randn((n,), dtype=torch.bfloat16, device=device)

    # Out-of-place baseline
    r_oop = torch.empty_like(r0)
    q_oop, sf_oop = fused_layer_norm_quant_mxfp8(
        x0,
        residual=r0,
        residual_out=r_oop,
        weight=w,
        scale_layout="linear",
        use_pdl=False,
    )

    # In-place residual_out is residual
    r_in = r0.clone()
    q_r, sf_r = fused_layer_norm_quant_mxfp8(
        x0,
        residual=r_in,
        residual_out=r_in,
        weight=w,
        scale_layout="linear",
        use_pdl=False,
    )

    # In-place residual_out is x
    x_in = x0.clone()
    q_x, sf_x = fused_layer_norm_quant_mxfp8(
        x_in,
        residual=r0,
        residual_out=x_in,
        weight=w,
        scale_layout="linear",
        use_pdl=False,
    )
    torch.cuda.synchronize(device)

    assert torch.equal(r_in, r_oop)
    assert torch.equal(x_in, r_oop)
    assert torch.equal(q_r.view(torch.uint8), q_oop.view(torch.uint8))
    assert torch.equal(q_x.view(torch.uint8), q_oop.view(torch.uint8))
    assert torch.equal(sf_r, sf_oop)
    assert torch.equal(sf_x, sf_oop)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("n", [32, 96])
@pytest.mark.parametrize("scale_layout", ["linear", "swizzled"])
def test_gpu_unaligned_and_odd_tail_fallback(
    dtype: torch.dtype, n: int, scale_layout: str
) -> None:
    """Force non-16B-aligned contiguous slices so scalar fallback paths genuinely run."""
    device = _require_sm12x()
    torch.manual_seed(314 + n)
    m = 5

    def _unaligned(shape: tuple[int, ...], dt: torch.dtype) -> torch.Tensor:
        numel = math.prod(shape)
        backing = torch.randn((numel + 1,), dtype=torch.float32, device=device).to(dt)
        sliced = backing[1:].view(*shape)
        assert sliced.is_contiguous()
        assert sliced.data_ptr() % 16 != 0
        return sliced

    x = _unaligned((m, n), dtype)
    res = _unaligned((m, n), dtype)
    res_out = _unaligned((m, n), dtype)
    w = _unaligned((n,), dtype)
    b = _unaligned((n,), dtype)
    sh = _unaligned((m, n), dtype)
    sc = _unaligned((m, n), dtype)

    out_q_backing = torch.empty((m * n + 1,), dtype=torch.uint8, device=device)
    out_q = out_q_backing[1:].view(m, n).view(torch.float8_e4m3fn)
    assert out_q.is_contiguous()
    assert out_q.data_ptr() % 16 != 0

    sf_shape = mxfp8_scale_shape(m, n, scale_layout=scale_layout)
    sf_backing = torch.full(
        (math.prod(sf_shape) + 1,), 0xAA, dtype=torch.uint8, device=device
    )
    out_sf = sf_backing[1:].view(*sf_shape)
    assert out_sf.is_contiguous()
    assert out_sf.data_ptr() % 16 != 0

    fused_layer_norm_quant_mxfp8(
        x,
        out_q=out_q,
        out_sf=out_sf,
        residual=res,
        residual_out=res_out,
        weight=w,
        bias=b,
        shift=sh,
        scale=sc,
        eps=1e-5,
        scale_layout=scale_layout,
        use_pdl=False,
        fast_math=False,
    )
    torch.cuda.synchronize(device)

    ref_q, ref_sf, ref_res = fused_layer_norm_quant_mxfp8_reference(
        x,
        residual=res,
        return_residual_out=True,
        weight=w,
        bias=b,
        shift=sh,
        scale=sc,
        eps=1e-5,
        scale_layout=scale_layout,
    )
    torch.testing.assert_close(res_out, ref_res, atol=0, rtol=0)
    dq_got = dequantize_mxfp8_reference(out_q, out_sf, scale_layout=scale_layout)
    dq_ref = dequantize_mxfp8_reference(ref_q, ref_sf, scale_layout=scale_layout)
    assert float((dq_got - dq_ref).norm() / dq_ref.norm().clamp_min(1e-6)) < 0.01


def test_gpu_pdl_early_release_producer_chain() -> None:
    """Real SM120 early-release PDL chain (eager + 3 mutated CUDA-graph replays)."""
    device = _require_sm12x()
    m, n = 32, 768
    num_words = (m * n) // 2

    src_x = torch.randn((m, n), dtype=torch.bfloat16, device=device)
    dst_x = torch.full((m, n), -99.0, dtype=torch.bfloat16, device=device)
    w = 1.0 + 0.1 * torch.randn((n,), dtype=torch.bfloat16, device=device)
    b = 0.1 * torch.randn((n,), dtype=torch.bfloat16, device=device)
    out_q = torch.empty((m, n), dtype=torch.float8_e4m3fn, device=device)
    out_sf = torch.empty(
        mxfp8_scale_shape(m, n, scale_layout="swizzled"),
        dtype=torch.uint8,
        device=device,
    )

    from b12x._lib.utils.device import current_cuda_stream

    producer = _EarlyReleasePdlProducerKernel(sleep_iters=8, sleep_ns=1_000_000)
    compiled_prod = cute.compile(
        producer,
        cute_make_ptr(
            Uint32, dst_x.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
        ),
        cute_make_ptr(
            Uint32, src_x.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
        ),
        Int32(num_words),
        current_cuda_stream(),
    )
    compile_fused_layer_norm_quant_mxfp8(
        hidden_size=n,
        dtype=torch.bfloat16,
        has_weight=True,
        has_bias=True,
        scale_layout="swizzled",
        use_pdl=True,
        fast_math=False,
        device=device,
    )

    # Eager chain check
    compiled_prod(
        cute_make_ptr(
            Uint32, dst_x.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
        ),
        cute_make_ptr(
            Uint32, src_x.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
        ),
        Int32(num_words),
        current_cuda_stream(),
    )
    fused_layer_norm_quant_mxfp8(
        dst_x,
        out_q=out_q,
        out_sf=out_sf,
        weight=w,
        bias=b,
        eps=1e-5,
        scale_layout="swizzled",
        use_pdl=True,
        fast_math=False,
    )
    torch.cuda.synchronize(device)
    ref_q, ref_sf = fused_layer_norm_quant_mxfp8_reference(
        src_x, weight=w, bias=b, eps=1e-5, scale_layout="swizzled"
    )
    torch.testing.assert_close(
        dequantize_mxfp8_reference(out_q, out_sf, scale_layout="swizzled"),
        dequantize_mxfp8_reference(ref_q, ref_sf, scale_layout="swizzled"),
        atol=1e-3,
        rtol=1e-2,
    )

    # 3 mutated CUDA-graph replays with explicit side-stream ordering
    replay_stream = torch.cuda.Stream(device=device)
    replay_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(replay_stream):
        cu_warm = current_cuda_stream()
        compiled_prod(
            cute_make_ptr(
                Uint32, dst_x.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            ),
            cute_make_ptr(
                Uint32, src_x.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            ),
            Int32(num_words),
            cu_warm,
        )
        fused_layer_norm_quant_mxfp8(
            dst_x,
            out_q=out_q,
            out_sf=out_sf,
            weight=w,
            bias=b,
            eps=1e-5,
            scale_layout="swizzled",
            use_pdl=True,
            fast_math=False,
            stream=cu_warm,
        )
    replay_stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph, stream=replay_stream):
            cu_s = current_cuda_stream()
            compiled_prod(
                cute_make_ptr(
                    Uint32, dst_x.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                cute_make_ptr(
                    Uint32, src_x.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                Int32(num_words),
                cu_s,
            )
            fused_layer_norm_quant_mxfp8(
                dst_x,
                out_q=out_q,
                out_sf=out_sf,
                weight=w,
                bias=b,
                eps=1e-5,
                scale_layout="swizzled",
                use_pdl=True,
                fast_math=False,
                stream=cu_s,
            )

        for step in range(3):
            dst_x.fill_(-99.0 - step)
            src_x.copy_(torch.randn_like(src_x))
            replay_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(replay_stream):
                graph.replay()
            replay_stream.synchronize()

            ref_q_step, ref_sf_step = fused_layer_norm_quant_mxfp8_reference(
                src_x, weight=w, bias=b, eps=1e-5, scale_layout="swizzled"
            )
            torch.testing.assert_close(
                dequantize_mxfp8_reference(out_q, out_sf, scale_layout="swizzled"),
                dequantize_mxfp8_reference(
                    ref_q_step, ref_sf_step, scale_layout="swizzled"
                ),
                atol=1e-3,
                rtol=1e-2,
            )
    finally:
        graph.reset()


def test_pdl_default_and_unsupported_device_gate_cpu(monkeypatch) -> None:
    """Verify opt-in PDL resolution via sm120_consumer_pdl_enabled and cold-compile SM12x gating."""
    assert FusedLayerNormQuantMxfp8Kernel(hidden_size=256).use_pdl is False

    prog_key = ProgramKey("cute", "b" * 64, mod.FUSED_LAYER_NORM_QUANT_MXFP8_COMPILE_ID)

    def _fake_compile(kernel, *_args, compile_spec=None, **_kw):
        assert compile_spec is not None
        assert compile_spec.legacy is False
        if compile_plan.planning() or compile_plan.compile_only_launches_enabled():
            compile_plan.record_program(prog_key)
            return DeferredCuTeKernel(prog_key, ("test", "ln_mxfp8_pdl"))
        return CompiledCuTeProgram(lambda *_a: None, prog_key)

    clear_caches()
    with monkeypatch.context() as mp:
        mp.setattr(mod, "b12x_compile", _fake_compile)
        mp.setattr(mod, "current_cuda_stream", lambda: cuda.CUstream(0))
        mp.setattr(mod, "raise_if_kernel_resolution_frozen", lambda *_a, **_kw: None)
        mp.setattr(torch.cuda, "device", lambda *_a, **_kw: nullcontext())
        mp.setattr(torch.cuda, "is_available", lambda: False)
        mp.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        mp.setattr("b12x._lib.utils.pdl.get_sm_version", lambda *_a, **_kw: 120)
        mp.delenv("B12X_SM120_CONSUMER_PDL", raising=False)
        mp.delenv("B12X_FUSED_LN_QUANT_MXFP8_PDL", raising=False)

        # 1. Cold compile rejects unsupported non-SM12x devices with a clear RuntimeError.
        mp.setattr(mod, "is_supported", lambda *_a, **_kw: False)
        with pytest.raises(RuntimeError, match="SM120/SM121"):
            compile_fused_layer_norm_quant_mxfp8(hidden_size=256, device=0)

        # 2. Deferred planning() still works on CPU without requiring local SM120 hardware.
        with plan_compilations():
            deferred = compile_fused_layer_norm_quant_mxfp8(hidden_size=256, device=0)
            assert deferred.use_pdl is False

        # 3. On SM120+, use_pdl=None defaults False and respects global/op-specific env toggles.
        mp.setattr(mod, "is_supported", lambda *_a, **_kw: True)
        c_default = compile_fused_layer_norm_quant_mxfp8(hidden_size=256, device=0)
        assert c_default.use_pdl is False

        mp.setenv("B12X_SM120_CONSUMER_PDL", "1")
        c_global = compile_fused_layer_norm_quant_mxfp8(hidden_size=256, device=0)
        assert c_global.use_pdl is True

        mp.setenv("B12X_FUSED_LN_QUANT_MXFP8_PDL", "0")
        c_override = compile_fused_layer_norm_quant_mxfp8(hidden_size=256, device=0)
        assert c_override.use_pdl is False
        assert c_default.compile_spec != c_global.compile_spec
        assert c_default.compile_spec == c_override.compile_spec
    clear_caches()


def test_reference_oracle_isolated_from_kernel_compile_sources_cpu() -> None:
    """Verify reference oracles live outside the kernel module so edits do not bust compile cache."""
    from b12x._lib.source_dependencies import callable_sources

    assert "fused_layer_norm_quant_mxfp8_reference" not in mod.__all__
    assert "dequantize_mxfp8_reference" not in mod.__all__
    b12x_root = Path(mod.__file__).resolve().parents[1]
    source_names = {
        Path(path).name
        for _mod_name, path in callable_sources(
            FusedLayerNormQuantMxfp8Kernel, b12x_root
        )
    }
    assert "_fused_layer_norm_quant_mxfp8_reference.py" not in source_names
