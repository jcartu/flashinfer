"""CPU contract and SM120 GPU parity tests for fused [Residual-Add] + RMSNorm + NVFP4 quantization."""

from __future__ import annotations

import copy
import pickle
from unittest.mock import patch

import pytest
import torch

from b12x._lib.intrinsics.reference import swizzle_block_scale
from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.quantization.nvfp4 import _fused_rmsnorm as mod
from b12x.quantization.nvfp4._fused_rmsnorm import (
    FUSED_RMSNORM_NVFP4_MAX_GRID_CTAS,
    FUSED_RMSNORM_NVFP4_MAX_K,
    FUSED_RMSNORM_NVFP4_MIN_K,
    FusedRmsNormNvfp4Kernel,
    _FusedRmsNormNvfp4Bundle,
    compile_fused_rmsnorm_nvfp4,
    fused_rmsnorm_nvfp4_scale_shape,
    fused_rmsnorm_nvfp4_supported,
    launch_fused_rmsnorm_nvfp4,
)
from ..conftest import require_b12x


# ---------------------------------------------------------------------------
# Independent Pure-PyTorch IEEE FP32 + E2M1-RNE Reference Oracle
# ---------------------------------------------------------------------------

_E2M1_LUT = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def _dequant_nvfp4_rows(
    fp4_u8: torch.Tensor,
    scale_u8: torch.Tensor,
    *,
    m: int,
    k: int,
    scale_layout: str,
) -> torch.Tensor:
    """Dequantize packed NVFP4 [m, k//2] + swizzled_128x4 or linear scales -> [m, k] FP32."""
    device = fp4_u8.device
    lut = torch.tensor(_E2M1_LUT, dtype=torch.float32, device=device)
    lo = lut[(fp4_u8 & 0x0F).to(torch.int64)]
    hi = lut[((fp4_u8 >> 4) & 0x0F).to(torch.int64)]
    vals = torch.stack((lo, hi), dim=-1).reshape(m, k)

    sf_cols = k // 16
    if scale_layout == "swizzled_128x4":
        rows_pad = ((m + 127) // 128) * 128
        logical = (
            scale_u8.view(torch.uint8)
            .reshape(rows_pad // 128, sf_cols // 4, 32, 4, 4)
            .permute(0, 3, 2, 1, 4)
            .contiguous()
            .reshape(rows_pad, sf_cols)[:m]
        )
    else:
        logical = scale_u8.view(torch.uint8).reshape(m, sf_cols)
    sf_f32 = logical.view(torch.float8_e4m3fn).to(torch.float32)
    return vals * sf_f32.repeat_interleave(16, dim=-1)


def _ref_fused_rmsnorm_nvfp4(
    *,
    x: torch.Tensor,
    weight: torch.Tensor,
    residual: torch.Tensor | None = None,
    global_scale: torch.Tensor | None = None,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
    scale_layout: str = "swizzled_128x4",
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent pure-PyTorch oracle returning (res_out, normed_bf16, gs_used, fp4_u8, scale_u8)."""
    m, k = int(x.shape[0]), int(x.shape[1])
    if residual is not None:
        h_bf16 = (x.to(torch.float32) + residual.to(torch.float32)).to(torch.bfloat16)
        res_out: torch.Tensor | None = h_bf16
    else:
        h_bf16 = x
        res_out = None

    h_f32 = h_bf16.to(torch.float32)
    inv_rms = torch.rsqrt(h_f32.square().mean(dim=-1, keepdim=True) + float(eps))
    w_f32 = weight.to(torch.float32) + float(weight_offset)
    normed_bf16 = ((h_f32 * inv_rms) * w_f32).to(torch.bfloat16)
    y_f32 = normed_bf16.to(torch.float32)

    if global_scale is None:
        row_amax = y_f32.abs().amax(dim=-1)
        gs_vec = torch.where(
            row_amax > 1.0e-12,
            (448.0 * 6.0) / row_amax.clamp(min=1.0e-12),
            torch.ones_like(row_amax),
        )
    elif int(global_scale.numel()) == 1:
        gs_vec = global_scale.reshape(1).expand(m).to(torch.float32)
    else:
        gs_vec = global_scale.reshape(m).to(torch.float32)

    blocks = y_f32.reshape(m, k // 16, 16)
    amax = blocks.abs().amax(dim=-1)
    gs_exp = gs_vec[:, None]
    sf_f32 = (amax * gs_exp / 6.0).clamp(max=448.0)
    sf_e4m3 = sf_f32.to(torch.float8_e4m3fn)
    sf_q = sf_e4m3.to(torch.float32)

    valid = (sf_q != 0.0) & (gs_exp != 0.0)
    vscale = torch.where(valid, sf_q / gs_exp, torch.ones_like(sf_q)).unsqueeze(-1)
    mag = blocks.abs()
    sign_bit = (blocks < 0.0).to(torch.uint8) << 3

    # Exact threshold quantization matching quantize_and_pack_16
    code = torch.zeros_like(sign_bit)
    code = torch.where(mag > vscale * 0.25, torch.full_like(code, 1), code)
    code = torch.where(mag >= vscale * 0.75, torch.full_like(code, 2), code)
    code = torch.where(mag > vscale * 1.25, torch.full_like(code, 3), code)
    code = torch.where(mag >= vscale * 1.75, torch.full_like(code, 4), code)
    code = torch.where(mag > vscale * 2.5, torch.full_like(code, 5), code)
    code = torch.where(mag >= vscale * 3.5, torch.full_like(code, 6), code)
    code = torch.where(mag > vscale * 5.0, torch.full_like(code, 7), code)
    # Match b12x quantize_block_fp4 canonical zero sign (nibble != 0 and q < 0 -> 0x8).
    sign_nonzero = torch.where(code != 0, sign_bit, torch.zeros_like(sign_bit))
    nibbles = torch.where(
        valid.unsqueeze(-1), code | sign_nonzero, torch.zeros_like(code)
    )
    nib_pairs = nibbles.reshape(m, k // 2, 2)
    fp4_u8 = (nib_pairs[..., 0] | (nib_pairs[..., 1] << 4)).contiguous()

    sf_lin_u8 = sf_e4m3.view(torch.uint8).contiguous()
    if scale_layout == "swizzled_128x4":
        sf_out = swizzle_block_scale(sf_lin_u8).contiguous()
    else:
        sf_out = sf_lin_u8
    return res_out, normed_bf16, gs_vec, fp4_u8, sf_out


# ---------------------------------------------------------------------------
# CPU Contract, Layout, Geometry, Bundle, Aliasing & Compile-Spec Tests
# ---------------------------------------------------------------------------


def test_fused_rmsnorm_nvfp4_supported_and_scale_shape_contracts() -> None:
    for k in (64, 256, 2048, 3072, 4096, 5120, 7168, 8192):
        for layout in ("swizzled_128x4", "linear"):
            for wdt in (torch.bfloat16, torch.float32):
                assert fused_rmsnorm_nvfp4_supported(
                    m=4, k=k, scale_layout=layout, weight_dtype=wdt, weight_offset=1.0
                )

    assert not fused_rmsnorm_nvfp4_supported(m=0, k=2048)
    assert not fused_rmsnorm_nvfp4_supported(m=True, k=2048)  # type: ignore[arg-type]
    assert not fused_rmsnorm_nvfp4_supported(m=4, k=32)
    assert not fused_rmsnorm_nvfp4_supported(m=4, k=96)
    assert not fused_rmsnorm_nvfp4_supported(m=4, k=FUSED_RMSNORM_NVFP4_MAX_K + 64)
    assert not fused_rmsnorm_nvfp4_supported(m=4, k=2048, scale_layout="bad")
    assert not fused_rmsnorm_nvfp4_supported(m=4, k=2048, weight_dtype=torch.float16)
    assert not fused_rmsnorm_nvfp4_supported(m=4, k=2048, eps=-1e-6)
    assert not fused_rmsnorm_nvfp4_supported(m=4, k=2048, eps=0.0)
    assert not fused_rmsnorm_nvfp4_supported(m=4, k=2048, eps=1e-50)
    assert not fused_rmsnorm_nvfp4_supported(m=4, k=2048, weight_offset=1e40)
    assert not fused_rmsnorm_nvfp4_supported(m=(1 << 31), k=2048)
    assert not fused_rmsnorm_nvfp4_supported(m=4, k=2048, eps=float("nan"))
    assert not fused_rmsnorm_nvfp4_supported(m=4, k=2048, weight_offset=float("inf"))

    assert fused_rmsnorm_nvfp4_scale_shape(0, 2048) == (0, 128)
    assert fused_rmsnorm_nvfp4_scale_shape(1, 2048, scale_layout="swizzled_128x4") == (
        128,
        128,
    )
    assert fused_rmsnorm_nvfp4_scale_shape(
        133, 4096, scale_layout="swizzled_128x4"
    ) == (
        256,
        256,
    )
    assert fused_rmsnorm_nvfp4_scale_shape(133, 4096, scale_layout="linear") == (
        133,
        256,
    )


def test_fused_rmsnorm_nvfp4_kernel_geometry_and_smem_bounds() -> None:
    k_reg = FusedRmsNormNvfp4Kernel(max_m=4, k=4096, scale_layout="swizzled_128x4")
    assert not k_reg.use_smem_row
    assert k_reg.chunks == 1
    assert k_reg.grid_ctas == 128
    assert k_reg.smem_bytes() == 48

    k_smem = FusedRmsNormNvfp4Kernel(
        max_m=7000,
        k=8192,
        scale_layout="swizzled_128x4",
        weight_dtype=torch.float32,
        fuse_residual=True,
        emit_normed=True,
        dynamic_global_scale=True,
    )
    assert k_smem.use_smem_row
    assert k_smem.chunks == 2
    assert k_smem.grid_ctas == FUSED_RMSNORM_NVFP4_MAX_GRID_CTAS
    assert k_smem.smem_bytes() == 48 + 8192 * 4 == 32816
    assert k_smem.smem_bytes() <= 49152

    k_lin = FusedRmsNormNvfp4Kernel(
        max_m=16, k=FUSED_RMSNORM_NVFP4_MIN_K, scale_layout="linear"
    )
    assert k_lin.grid_ctas == 16
    assert not k_lin.is_swizzled


def test_fused_rmsnorm_nvfp4_bundle_pickle_aliasing_and_launch_validation() -> None:
    bundle = _FusedRmsNormNvfp4Bundle(
        ("dummy",),
        max_m=8,
        k=2048,
        scale_layout="swizzled_128x4",
        weight_dtype=torch.bfloat16,
        fuse_residual=True,
        emit_normed=True,
        dynamic_global_scale=False,
        per_row_global_scale=False,
        has_weight_offset=True,
        fast_math=False,
        use_pdl=True,
        grid_ctas=128,
        device_ordinal=0,
    )
    for rt in (
        pickle.loads(pickle.dumps(bundle)),
        copy.copy(bundle),
        copy.deepcopy(bundle),
    ):
        assert tuple(rt) == ("dummy",)
        assert rt._metadata() == bundle._metadata()

    m, k = 4, 2048
    x = torch.zeros((m, k), dtype=torch.bfloat16)
    res = torch.zeros((m, k), dtype=torch.bfloat16)
    w = torch.ones((k,), dtype=torch.bfloat16)
    gs = torch.ones((1,), dtype=torch.float32)
    normed = torch.zeros((m, k), dtype=torch.bfloat16)
    fp4 = torch.zeros((m, k // 2), dtype=torch.uint8)
    sf = torch.zeros((128, k // 16), dtype=torch.uint8)

    base = dict(
        x=x,
        weight=w,
        fp4_out=fp4,
        scale_out=sf,
        global_scale=gs,
        residual=res,
        normed_out=normed,
        weight_offset=1.0,
        compiled=bundle,
    )

    # Matching metadata fails closed on CPU device requirement (including in-place residual)
    with pytest.raises(ValueError, match="CUDA tensors"):
        launch_fused_rmsnorm_nvfp4(**base)

    # Destructive aliasing rejections
    with pytest.raises(ValueError, match="output normed_out must not overlap input x"):
        launch_fused_rmsnorm_nvfp4(**{**base, "normed_out": x})
    with pytest.raises(
        ValueError, match="output residual_out must not overlap input x"
    ):
        launch_fused_rmsnorm_nvfp4(**{**base, "residual_out": x})
    with pytest.raises(
        ValueError, match="outputs residual_out and normed_out must not overlap"
    ):
        launch_fused_rmsnorm_nvfp4(**{**base, "normed_out": res})
    shared = torch.zeros((m + 1, k), dtype=torch.bfloat16)
    with pytest.raises(
        ValueError, match="output residual_out must not overlap input residual"
    ):
        launch_fused_rmsnorm_nvfp4(
            **{**base, "residual": shared[:m], "residual_out": shared[1 : m + 1]}
        )

    # Mode mismatch checks
    with pytest.raises(ValueError, match="mode flags"):
        launch_fused_rmsnorm_nvfp4(**{**base, "weight_offset": 0.0})
    with pytest.raises(ValueError, match="mode flags"):
        launch_fused_rmsnorm_nvfp4(**{**base, "fast_math": True})
    with pytest.raises(ValueError, match="exceeds planned capacity"):
        launch_fused_rmsnorm_nvfp4(
            x=torch.zeros((12, k), dtype=torch.bfloat16),
            weight=w,
            fp4_out=torch.zeros((12, k // 2), dtype=torch.uint8),
            scale_out=sf,
            global_scale=gs,
            residual=torch.zeros((12, k), dtype=torch.bfloat16),
            normed_out=torch.zeros((12, k), dtype=torch.bfloat16),
            weight_offset=1.0,
            compiled=bundle,
        )

    # m == 0 early return
    fp4_0 = torch.empty((0, k // 2), dtype=torch.uint8)
    sf_0 = torch.empty((0, k // 16), dtype=torch.uint8)
    r_fp4, r_sf = launch_fused_rmsnorm_nvfp4(
        x=torch.empty((0, k), dtype=torch.bfloat16),
        weight=w,
        fp4_out=fp4_0,
        scale_out=sf_0,
        global_scale=gs,
        residual=torch.empty((0, k), dtype=torch.bfloat16),
        normed_out=torch.empty((0, k), dtype=torch.bfloat16),
        weight_offset=1.0,
        compiled=bundle,
    )
    assert r_fp4 is fp4_0 and r_sf is sf_0

    # m == 0 early return with per_row_global_scale=True and empty (0,) global_scale
    bundle_per_row = _FusedRmsNormNvfp4Bundle(
        ("dummy",),
        max_m=8,
        k=k,
        scale_layout="swizzled_128x4",
        weight_dtype=torch.bfloat16,
        fuse_residual=False,
        emit_normed=False,
        dynamic_global_scale=False,
        per_row_global_scale=True,
        has_weight_offset=False,
        fast_math=False,
        use_pdl=True,
        grid_ctas=128,
        device_ordinal=0,
    )
    gs_0 = torch.empty((0,), dtype=torch.float32)
    r_fp4_pr, r_sf_pr = launch_fused_rmsnorm_nvfp4(
        x=torch.empty((0, k), dtype=torch.bfloat16),
        weight=w,
        fp4_out=fp4_0,
        scale_out=sf_0,
        global_scale=gs_0,
        compiled=bundle_per_row,
    )
    assert r_fp4_pr is fp4_0 and r_sf_pr is sf_0
    r_fp4_pr2, r_sf_pr2 = launch_fused_rmsnorm_nvfp4(
        x=torch.empty((0, k), dtype=torch.bfloat16),
        weight=w,
        fp4_out=fp4_0,
        scale_out=sf_0,
        global_scale=gs_0,
    )
    assert r_fp4_pr2 is fp4_0 and r_sf_pr2 is sf_0


def test_fused_rmsnorm_nvfp4_compile_spec_isolation_mocked() -> None:
    calls: list[tuple[FusedRmsNormNvfp4Kernel, tuple, object]] = []

    def fake_compile(kernel, *args, compile_spec=None):
        calls.append((kernel, args, compile_spec))
        return ("compiled", compile_spec.hash_key)

    mod._COMPILED_CACHE.clear()
    try:
        with (
            patch.object(mod, "b12x_compile", side_effect=fake_compile),
            patch.object(mod, "current_cuda_stream", return_value=object()),
            patch.object(mod, "sm120_consumer_pdl_enabled", return_value=True),
        ):
            b0 = compile_fused_rmsnorm_nvfp4(max_m=8, k=2048, device_ordinal=0)
            b1 = compile_fused_rmsnorm_nvfp4(
                max_m=8, k=2048, fuse_residual=True, device_ordinal=0
            )
            b2 = compile_fused_rmsnorm_nvfp4(
                max_m=8, k=2048, dynamic_global_scale=True, device_ordinal=0
            )
            b3 = compile_fused_rmsnorm_nvfp4(
                max_m=8, k=2048, weight_dtype=torch.float32, device_ordinal=0
            )
            b4 = compile_fused_rmsnorm_nvfp4(
                max_m=8, k=2048, scale_layout="linear", device_ordinal=0
            )
            assert compile_fused_rmsnorm_nvfp4(max_m=8, k=2048, device_ordinal=0) is b0

        assert len(calls) == 5
        assert len({spec.hash_key for _, _, spec in calls}) == 5
        assert all(
            spec.kernel_id == "quantization.fused_rmsnorm_nvfp4" for _, _, spec in calls
        )
        # 9 ptrs + 2 Float32 + 2 Int32 + 1 stream = 14 args
        assert all(len(args) == 14 for _, args, _ in calls)
        assert b1.fuse_residual and b2.dynamic_global_scale
        assert b3.weight_dtype == torch.float32 and b4.scale_layout == "linear"
    finally:
        mod._COMPILED_CACHE.clear()


# ---------------------------------------------------------------------------
# SM120 GPU Parity, Swizzle Padding, Dynamic Scale, Residual & CUDA Graph Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("m", [1, 4, 16, 133])
@pytest.mark.parametrize("k", [64, 2048, 3072, 4096, 5120, 7168, 8192])
@pytest.mark.parametrize("scale_layout", ["swizzled_128x4", "linear"])
def test_fused_rmsnorm_nvfp4_gpu_parity_and_padding(
    m: int, k: int, scale_layout: str
) -> None:
    """Verify exact FP4 + scale parity (and poisoned-buffer 128x4 zero padding) across K<=4096 and K>4096."""
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator(device=device).manual_seed(100 + m + k)
    x = (
        torch.randn((m, k), dtype=torch.bfloat16, device=device, generator=g) * 0.8
    ).contiguous()
    w = (
        torch.randn((k,), dtype=torch.bfloat16, device=device, generator=g) * 0.5 + 1.0
    ).contiguous()
    gs = torch.tensor([1.75], dtype=torch.float32, device=device)

    fp4_out = torch.full((m, k // 2), 0xAA, dtype=torch.uint8, device=device)
    sf_shape = fused_rmsnorm_nvfp4_scale_shape(m, k, scale_layout=scale_layout)
    # Poison scale_out with 0xFF to prove swizzled padding rows [m, align_up(m, 128)) are zeroed!
    sf_out = torch.full(sf_shape, 0xFF, dtype=torch.uint8, device=device)
    normed_out = torch.full((m, k), float("nan"), dtype=torch.bfloat16, device=device)

    launch_fused_rmsnorm_nvfp4(
        x=x,
        weight=w,
        fp4_out=fp4_out,
        scale_out=sf_out,
        global_scale=gs,
        normed_out=normed_out,
        eps=1e-6,
        scale_layout=scale_layout,
        fast_math=False,
    )
    torch.cuda.synchronize(device)

    _, ref_normed, _, ref_fp4, ref_sf = _ref_fused_rmsnorm_nvfp4(
        x=x, weight=w, global_scale=gs, eps=1e-6, scale_layout=scale_layout
    )
    # Normed BF16 output must match within 1 BF16 ULP (<= 1e-2)
    assert torch.isfinite(normed_out).all()
    assert torch.allclose(normed_out.float(), ref_normed.float(), atol=2e-2, rtol=2e-2)

    # Dequantized NVFP4 values must match oracle tightly (and zero-padded scale bytes must be 0!)
    dq_got = _dequant_nvfp4_rows(fp4_out, sf_out, m=m, k=k, scale_layout=scale_layout)
    dq_ref = _dequant_nvfp4_rows(ref_fp4, ref_sf, m=m, k=k, scale_layout=scale_layout)
    cos = float(
        torch.nn.functional.cosine_similarity(
            dq_got.reshape(1, -1), dq_ref.reshape(1, -1)
        ).item()
    )
    assert cos >= 0.9999, f"m={m}, k={k}, layout={scale_layout}: cos={cos:.6f}"
    fp4_exact = float((fp4_out == ref_fp4).float().mean().item())
    assert fp4_exact >= 0.995, (
        f"m={m}, k={k}, layout={scale_layout}: fp4_exact={fp4_exact:.4f}"
    )
    if scale_layout == "linear":
        sf_exact = float((sf_out == ref_sf).float().mean().item())
        assert sf_exact >= 0.995, f"m={m}, k={k}: linear sf_exact={sf_exact:.4f}"
    if scale_layout == "swizzled_128x4":
        rows_pad = sf_shape[0]
        unswiz = (
            sf_out.reshape(rows_pad // 128, (k // 16) // 4, 32, 4, 4)
            .permute(0, 3, 2, 1, 4)
            .contiguous()
            .reshape(rows_pad, k // 16)
        )
        ref_unswiz = (
            ref_sf.reshape(rows_pad // 128, (k // 16) // 4, 32, 4, 4)
            .permute(0, 3, 2, 1, 4)
            .contiguous()
            .reshape(rows_pad, k // 16)
        )
        sf_exact = float((unswiz[:m] == ref_unswiz[:m]).float().mean().item())
        assert sf_exact >= 0.995, f"m={m}, k={k}: swizzled sf_exact={sf_exact:.4f}"
        if m < rows_pad:
            assert int(unswiz[m:].sum().item()) == 0, (
                "padded 128x4 scale rows not zeroed"
            )


@pytest.mark.parametrize("k", [2048, 7168])
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("in_place_residual", [True, False])
@pytest.mark.parametrize("dynamic_gs", [False, True])
@pytest.mark.parametrize("scale_layout", ["swizzled_128x4", "linear"])
def test_fused_rmsnorm_nvfp4_residual_gemma_dynamic_gs_gpu(
    k: int,
    weight_dtype: torch.dtype,
    in_place_residual: bool,
    dynamic_gs: bool,
    scale_layout: str,
) -> None:
    """Test fused residual add (in-place & out-of-place), FP32/BF16 weights, weight_offset=1.0, and dynamic global scale."""
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    m = 5
    g = torch.Generator(device=device).manual_seed(404 + k)
    x = (
        torch.randn((m, k), dtype=torch.bfloat16, device=device, generator=g) * 0.7
    ).contiguous()
    res_orig = (
        torch.randn((m, k), dtype=torch.bfloat16, device=device, generator=g) * 0.5
    ).contiguous()
    # Make row 2 exact zero to test zero-row dynamic_gs fallback (gs == 1.0, fp4 == 0, sf == 0)
    x[2].zero_()
    res_orig[2].zero_()
    res_in = res_orig.clone()
    res_out = None if in_place_residual else torch.empty_like(res_in)
    w = (
        torch.randn((k,), dtype=weight_dtype, device=device, generator=g) * 0.3
    ).contiguous()

    gs_in = (
        None
        if dynamic_gs
        else torch.linspace(0.8, 2.0, m, dtype=torch.float32, device=device)
    )
    gs_out = (
        torch.full((m,), float("nan"), dtype=torch.float32, device=device)
        if dynamic_gs
        else None
    )
    fp4_out = torch.empty((m, k // 2), dtype=torch.uint8, device=device)
    sf_out = torch.full(
        fused_rmsnorm_nvfp4_scale_shape(m, k, scale_layout=scale_layout),
        0xFF,
        dtype=torch.uint8,
        device=device,
    )
    normed_out = torch.empty((m, k), dtype=torch.bfloat16, device=device)

    launch_fused_rmsnorm_nvfp4(
        x=x,
        weight=w,
        fp4_out=fp4_out,
        scale_out=sf_out,
        global_scale=gs_in,
        global_scale_out=gs_out,
        residual=res_in,
        residual_out=res_out,
        normed_out=normed_out,
        scale_layout=scale_layout,
        eps=1e-5,
        weight_offset=1.0,
        fast_math=True,
    )
    torch.cuda.synchronize(device)

    ref_res, ref_normed, ref_gs, ref_fp4, ref_sf = _ref_fused_rmsnorm_nvfp4(
        x=x,
        weight=w,
        residual=res_orig,
        global_scale=gs_in,
        scale_layout=scale_layout,
        eps=1e-5,
        weight_offset=1.0,
    )
    got_res = res_in if in_place_residual else res_out
    assert got_res is not None and ref_res is not None
    assert torch.equal(got_res, ref_res), "residual_out must be bit-exact BF16"
    assert torch.allclose(normed_out.float(), ref_normed.float(), atol=2e-2, rtol=2e-2)
    if dynamic_gs:
        assert gs_out is not None
        assert torch.allclose(gs_out, ref_gs, atol=1e-3, rtol=1e-2)
        assert float(gs_out[2].item()) == 1.0
    assert int(fp4_out[2].sum().item()) == 0

    dq_got = _dequant_nvfp4_rows(fp4_out, sf_out, m=m, k=k, scale_layout=scale_layout)
    dq_ref = _dequant_nvfp4_rows(ref_fp4, ref_sf, m=m, k=k, scale_layout=scale_layout)
    cos = float(
        torch.nn.functional.cosine_similarity(
            dq_got.reshape(1, -1), dq_ref.reshape(1, -1)
        ).item()
    )
    assert cos >= 0.9995, f"cos={cos:.6f}"


def test_fused_rmsnorm_nvfp4_cuda_graph_sub_capacity_and_replay_gpu() -> None:
    """Capture & replay 5 consecutive times under kernel_resolution_guard with mutated inputs + sub-capacity."""
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    max_m, rt_m, k = 16, 4, 3072
    bundle = compile_fused_rmsnorm_nvfp4(
        max_m=max_m,
        k=k,
        fuse_residual=True,
        emit_normed=True,
        dynamic_global_scale=True,
        device_ordinal=device.index,
    )
    x_buf = torch.zeros((rt_m, k), dtype=torch.bfloat16, device=device)
    res_buf = torch.zeros((rt_m, k), dtype=torch.bfloat16, device=device)
    res_out = torch.empty((rt_m, k), dtype=torch.bfloat16, device=device)
    w = torch.ones((k,), dtype=torch.bfloat16, device=device)
    gs_out = torch.empty((rt_m,), dtype=torch.float32, device=device)
    normed = torch.empty((rt_m, k), dtype=torch.bfloat16, device=device)
    fp4 = torch.empty((rt_m, k // 2), dtype=torch.uint8, device=device)
    sf = torch.empty(
        fused_rmsnorm_nvfp4_scale_shape(rt_m, k), dtype=torch.uint8, device=device
    )

    launch_fused_rmsnorm_nvfp4(
        x=x_buf,
        weight=w,
        fp4_out=fp4,
        scale_out=sf,
        global_scale_out=gs_out,
        residual=res_buf,
        residual_out=res_out,
        normed_out=normed,
        compiled=bundle,
    )
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream(device=device)
    with kernel_resolution_guard():
        with torch.cuda.stream(stream):
            with torch.cuda.graph(graph, stream=stream):
                launch_fused_rmsnorm_nvfp4(
                    x=x_buf,
                    weight=w,
                    fp4_out=fp4,
                    scale_out=sf,
                    global_scale_out=gs_out,
                    residual=res_buf,
                    residual_out=res_out,
                    normed_out=normed,
                    compiled=bundle,
                )
        torch.cuda.synchronize(device)

        for step in range(5):
            g = torch.Generator(device=device).manual_seed(900 + step)
            x_buf.copy_(
                torch.randn((rt_m, k), dtype=torch.bfloat16, device=device, generator=g)
            )
            res_buf.copy_(
                torch.randn((rt_m, k), dtype=torch.bfloat16, device=device, generator=g)
            )
            sf.fill_(0xFF)
            graph.replay()
            torch.cuda.synchronize(device)
            ref_res, ref_normed, ref_gs, ref_fp4, ref_sf = _ref_fused_rmsnorm_nvfp4(
                x=x_buf, weight=w, residual=res_buf
            )
            assert ref_res is not None
            assert torch.equal(res_out, ref_res)
            assert torch.allclose(
                normed.float(), ref_normed.float(), atol=2e-2, rtol=2e-2
            )
            assert torch.allclose(gs_out, ref_gs, atol=1e-3, rtol=1e-2)
            dq_got = _dequant_nvfp4_rows(
                fp4, sf, m=rt_m, k=k, scale_layout="swizzled_128x4"
            )
            dq_ref = _dequant_nvfp4_rows(
                ref_fp4, ref_sf, m=rt_m, k=k, scale_layout="swizzled_128x4"
            )
            cos = float(
                torch.nn.functional.cosine_similarity(
                    dq_got.reshape(1, -1), dq_ref.reshape(1, -1)
                ).item()
            )
            assert cos >= 0.9998


def test_fused_rmsnorm_nvfp4_e4m3_scale_and_m1_per_row_gs_gpu() -> None:
    """Verify float8_e4m3fn scale_out view and m==1 per_row_global_scale shape (1,) contract."""
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    m, k = 1, 2048
    g = torch.Generator(device=device).manual_seed(777)
    x = torch.randn((m, k), dtype=torch.bfloat16, device=device, generator=g)
    w = torch.randn((k,), dtype=torch.bfloat16, device=device, generator=g) * 0.25 + 1.0
    gs = torch.tensor([2.25], dtype=torch.float32, device=device)

    bundle = compile_fused_rmsnorm_nvfp4(
        max_m=8,
        k=k,
        per_row_global_scale=True,
        device_ordinal=device.index,
    )
    fp4_out = torch.empty((m, k // 2), dtype=torch.uint8, device=device)
    sf_out = torch.empty(
        fused_rmsnorm_nvfp4_scale_shape(m, k),
        dtype=torch.float8_e4m3fn,
        device=device,
    )
    sf_out.view(torch.uint8).fill_(0xFF)
    launch_fused_rmsnorm_nvfp4(
        x=x,
        weight=w,
        fp4_out=fp4_out,
        scale_out=sf_out,
        global_scale=gs,
        compiled=bundle,
    )
    torch.cuda.synchronize(device)

    _, _, _, ref_fp4, ref_sf = _ref_fused_rmsnorm_nvfp4(
        x=x, weight=w, global_scale=gs, scale_layout="swizzled_128x4"
    )
    dq_got = _dequant_nvfp4_rows(
        fp4_out, sf_out, m=m, k=k, scale_layout="swizzled_128x4"
    )
    dq_ref = _dequant_nvfp4_rows(
        ref_fp4, ref_sf, m=m, k=k, scale_layout="swizzled_128x4"
    )
    cos = float(
        torch.nn.functional.cosine_similarity(
            dq_got.reshape(1, -1), dq_ref.reshape(1, -1)
        ).item()
    )
    assert cos >= 0.9995, f"cos={cos:.6f}"
    # Verify padded scale rows [1, 128) were deterministically zeroed.
    sf_u8 = (
        sf_out.view(torch.uint8)
        .reshape(1, k // 64, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .reshape(128, k // 16)
    )
    assert int(sf_u8[1:].sum().item()) == 0


@pytest.mark.parametrize("k", [2048, 5120])
def test_fused_rmsnorm_nvfp4_dynamic_gs_nonfinite_fallback_gpu(k: int) -> None:
    """Verify dynamic global_scale falls back cleanly to 1.0 on +Inf and NaN rows."""
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    m = 3
    x = torch.randn((m, k), dtype=torch.bfloat16, device=device)
    x[0].zero_()
    x[1, 0] = float("inf")
    x[2, 0] = float("nan")
    w = torch.ones((k,), dtype=torch.bfloat16, device=device)
    fp4_out = torch.empty((m, k // 2), dtype=torch.uint8, device=device)
    sf_out = torch.empty(
        fused_rmsnorm_nvfp4_scale_shape(m, k), dtype=torch.uint8, device=device
    )
    gs_out = torch.empty((m,), dtype=torch.float32, device=device)
    launch_fused_rmsnorm_nvfp4(
        x=x,
        weight=w,
        fp4_out=fp4_out,
        scale_out=sf_out,
        global_scale_out=gs_out,
        eps=1e-6,
    )
    torch.cuda.synchronize(device)
    assert torch.isfinite(gs_out).all()
    assert float(gs_out[0].item()) == 1.0
    assert float(gs_out[1].item()) == 1.0
    assert float(gs_out[2].item()) == 1.0

    # Mixed finite + single NaN normalized element (via NaN weight) must NOT be swallowed by fmax_f32.
    x_fin = torch.ones((1, k), dtype=torch.bfloat16, device=device)
    w_nan = torch.ones((k,), dtype=torch.bfloat16, device=device)
    w_nan[0] = float("nan")
    fp4_1 = torch.empty((1, k // 2), dtype=torch.uint8, device=device)
    sf_1 = torch.empty(
        fused_rmsnorm_nvfp4_scale_shape(1, k), dtype=torch.uint8, device=device
    )
    gs_1 = torch.empty((1,), dtype=torch.float32, device=device)
    launch_fused_rmsnorm_nvfp4(
        x=x_fin,
        weight=w_nan,
        fp4_out=fp4_1,
        scale_out=sf_1,
        global_scale_out=gs_1,
        eps=1e-6,
    )
    torch.cuda.synchronize(device)
    assert torch.isfinite(gs_1).all()
    assert float(gs_1[0].item()) == 1.0


@pytest.mark.parametrize("k", [64, 5120])
def test_fused_rmsnorm_nvfp4_large_magnitude_no_overflow_gpu(k: int) -> None:
    """Verify adaptive row-scaled RMSNorm accumulation avoids pair-sum overflow at x=1.5*2**63."""
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    val = float(1.5 * (2.0**63))
    x = torch.full((1, k), val, dtype=torch.bfloat16, device=device)
    w = torch.ones((k,), dtype=torch.bfloat16, device=device)
    normed_out = torch.empty((1, k), dtype=torch.bfloat16, device=device)
    fp4_out = torch.empty((1, k // 2), dtype=torch.uint8, device=device)
    sf_out = torch.empty(
        fused_rmsnorm_nvfp4_scale_shape(1, k), dtype=torch.uint8, device=device
    )
    gs = torch.tensor([1.0], dtype=torch.float32, device=device)
    launch_fused_rmsnorm_nvfp4(
        x=x,
        weight=w,
        fp4_out=fp4_out,
        scale_out=sf_out,
        global_scale=gs,
        normed_out=normed_out,
        eps=1e-6,
    )
    torch.cuda.synchronize(device)
    assert torch.allclose(
        normed_out.float(),
        torch.ones((1, k), dtype=torch.float32, device=device),
        atol=1e-2,
        rtol=1e-2,
    )


@pytest.mark.parametrize("k", [4096, 5120])
def test_fused_rmsnorm_nvfp4_tiny_magnitude_no_underflow_gpu(k: int) -> None:
    """Verify row-scaled accumulation avoids underflow at x=2**-70, eps=2**-140 -> 0.70703125."""
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    x = torch.full((1, k), 2.0**-70, dtype=torch.bfloat16, device=device)
    w = torch.ones((k,), dtype=torch.bfloat16, device=device)
    normed_out = torch.empty((1, k), dtype=torch.bfloat16, device=device)
    fp4_out = torch.empty((1, k // 2), dtype=torch.uint8, device=device)
    sf_out = torch.empty(
        fused_rmsnorm_nvfp4_scale_shape(1, k), dtype=torch.uint8, device=device
    )
    gs = torch.tensor([1.0], dtype=torch.float32, device=device)
    launch_fused_rmsnorm_nvfp4(
        x=x,
        weight=w,
        fp4_out=fp4_out,
        scale_out=sf_out,
        global_scale=gs,
        normed_out=normed_out,
        eps=2.0**-140,
    )
    torch.cuda.synchronize(device)
    expected = torch.full((1, k), 0.70703125, dtype=torch.bfloat16, device=device)
    assert torch.equal(normed_out, expected)


@pytest.mark.parametrize("k", [4096, 5120])
def test_fused_rmsnorm_nvfp4_mixed_magnitude_and_huge_eps_gpu(k: int) -> None:
    """Verify combined inv_rms preserves mixed-magnitude rows and huge eps=FLT_MAX."""
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    # Case 1: Mixed-magnitude row h=[2^60, 2^-90, 0, ...], w[1]=2^120 -> normed[1] == 2^-24 (K=4096).
    x = torch.zeros((1, k), dtype=torch.bfloat16, device=device)
    x[0, 0] = 2.0**60
    x[0, 1] = 2.0**-90
    w = torch.ones((k,), dtype=torch.bfloat16, device=device)
    w[1] = 2.0**120
    normed = torch.empty((1, k), dtype=torch.bfloat16, device=device)
    fp4 = torch.empty((1, k // 2), dtype=torch.uint8, device=device)
    sf = torch.empty(
        fused_rmsnorm_nvfp4_scale_shape(1, k), dtype=torch.uint8, device=device
    )
    gs = torch.tensor([1.0], dtype=torch.float32, device=device)
    launch_fused_rmsnorm_nvfp4(
        x=x, weight=w, fp4_out=fp4, scale_out=sf, global_scale=gs, normed_out=normed
    )
    torch.cuda.synchronize(device)
    expected_1 = (2.0**-90) * (float(k) ** 0.5 / (2.0**60)) * (2.0**120)
    assert abs(float(normed[0, 1].float().item()) - expected_1) <= 0.05 * expected_1

    # Case 2: Large finite h=2^53 with huge eps=FLT_MAX -> 2^53 / sqrt(FLT_MAX) == 2^-11.
    flt_max = float(torch.finfo(torch.float32).max)
    x2 = torch.full((1, k), 2.0**53, dtype=torch.bfloat16, device=device)
    w2 = torch.ones((k,), dtype=torch.bfloat16, device=device)
    launch_fused_rmsnorm_nvfp4(
        x=x2,
        weight=w2,
        fp4_out=fp4,
        scale_out=sf,
        global_scale=gs,
        normed_out=normed,
        eps=flt_max,
    )
    torch.cuda.synchronize(device)
    expected_2 = torch.full((1, k), 2.0**-11, dtype=torch.bfloat16, device=device)
    assert torch.equal(normed, expected_2)


@pytest.mark.parametrize("k", [2048, 5120])
def test_fused_rmsnorm_nvfp4_nonfinite_preserves_inf_in_bf16_outputs_gpu(
    k: int,
) -> None:
    """Verify +/-Inf is preserved (not clamped to +/-BF16_MAX) in residual_out and normed_out."""
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())

    # 1. Residual add overflow (2e38 + 2e38 -> +Inf) and explicit +/-Inf preserve +/-Inf in residual_out.
    m = 2
    x = torch.full((m, k), 2.0e38, dtype=torch.bfloat16, device=device)
    residual = torch.full((m, k), 2.0e38, dtype=torch.bfloat16, device=device)
    x[1, :16] = float("inf")
    x[1, 16:32] = float("-inf")
    residual[1].zero_()
    w = torch.ones((k,), dtype=torch.bfloat16, device=device)
    res_out = torch.empty_like(x)
    normed_out = torch.empty_like(x)
    fp4_out = torch.empty((m, k // 2), dtype=torch.uint8, device=device)
    sf_out = torch.empty(
        fused_rmsnorm_nvfp4_scale_shape(m, k), dtype=torch.uint8, device=device
    )
    gs = torch.tensor([1.0], dtype=torch.float32, device=device)

    launch_fused_rmsnorm_nvfp4(
        x=x,
        weight=w,
        fp4_out=fp4_out,
        scale_out=sf_out,
        global_scale=gs,
        residual=residual,
        residual_out=res_out,
        normed_out=normed_out,
        eps=1e-6,
    )
    torch.cuda.synchronize(device)
    expected_res = (x.float() + residual.float()).to(torch.bfloat16)
    assert torch.equal(res_out, expected_res)
    assert bool(torch.isposinf(res_out[0]).all().item())
    assert bool(torch.isposinf(res_out[1, :16]).all().item())
    assert bool(torch.isneginf(res_out[1, 16:32]).all().item())

    # 2. BF16-overflowing normed_out (h_hat * w > BF16_MAX) preserves +/-Inf in normed_out.
    x_fin = torch.ones((1, k), dtype=torch.bfloat16, device=device)
    w_ovf = torch.full((k,), 2.0e38, dtype=torch.float32, device=device)
    w_ovf[:16] = 3.40e38
    w_ovf[16:32] = -3.40e38
    normed_ovf = torch.empty((1, k), dtype=torch.bfloat16, device=device)
    fp4_1 = torch.empty((1, k // 2), dtype=torch.uint8, device=device)
    sf_1 = torch.empty(
        fused_rmsnorm_nvfp4_scale_shape(1, k), dtype=torch.uint8, device=device
    )
    launch_fused_rmsnorm_nvfp4(
        x=x_fin,
        weight=w_ovf,
        fp4_out=fp4_1,
        scale_out=sf_1,
        global_scale=gs,
        normed_out=normed_ovf,
        eps=1e-6,
    )
    torch.cuda.synchronize(device)
    assert bool(torch.isposinf(normed_ovf[0, :16]).all().item())
    assert bool(torch.isneginf(normed_ovf[0, 16:32]).all().item())


def test_fused_rmsnorm_nvfp4_grid_stride_loop_gpu() -> None:
    """Verify multi-iteration M > 4096 grid-stride loop and SMEM row reuse at k=5120."""
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    m, k = 4200, 5120
    g = torch.Generator(device=device).manual_seed(4200 + k)
    x = torch.randn((m, k), dtype=torch.bfloat16, device=device, generator=g) * 0.7
    w = torch.randn((k,), dtype=torch.bfloat16, device=device, generator=g) * 0.25 + 1.0
    gs = torch.tensor([1.25], dtype=torch.float32, device=device)
    sf_shape = fused_rmsnorm_nvfp4_scale_shape(m, k, scale_layout="swizzled_128x4")
    fp4_out = torch.empty((m, k // 2), dtype=torch.uint8, device=device)
    sf_out = torch.full(sf_shape, 0xA5, dtype=torch.uint8, device=device)

    launch_fused_rmsnorm_nvfp4(
        x=x,
        weight=w,
        fp4_out=fp4_out,
        scale_out=sf_out,
        global_scale=gs,
        eps=1e-6,
    )
    torch.cuda.synchronize(device)

    _, _, _, ref_fp4, ref_sf = _ref_fused_rmsnorm_nvfp4(
        x=x,
        weight=w,
        eps=1e-6,
        scale_layout="swizzled_128x4",
        global_scale=gs,
    )
    dq_got = _dequant_nvfp4_rows(
        fp4_out, sf_out, m=m, k=k, scale_layout="swizzled_128x4"
    )
    dq_ref = _dequant_nvfp4_rows(
        ref_fp4, ref_sf, m=m, k=k, scale_layout="swizzled_128x4"
    )
    cos = float(
        torch.nn.functional.cosine_similarity(
            dq_got.reshape(1, -1), dq_ref.reshape(1, -1)
        ).item()
    )
    assert cos >= 0.9999, f"grid-stride m={m}, k={k}: cos={cos:.6f}"
    rows_pad = sf_shape[0]
    unswiz = (
        sf_out.reshape(rows_pad // 128, (k // 16) // 4, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .reshape(rows_pad, k // 16)
    )
    assert int(unswiz[m:].sum().item()) == 0, (
        "grid-stride padded 128x4 scale rows not zeroed"
    )
