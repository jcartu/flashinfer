"""CPU contract and SM120 GPU parity tests for FusedActNvfp4Kernel."""

from __future__ import annotations

import copy
import pickle
from unittest.mock import patch

import ctypes
import pytest
import torch
import torch.nn.functional as F

from b12x._lib.intrinsics.reference import swizzle_block_scale
from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.quantization.nvfp4 import _fused_act_nvfp4 as mod
from b12x.quantization.nvfp4._fused_act_nvfp4 import (
    FUSED_ACT_NVFP4_ACTIVATIONS,
    FUSED_ACT_NVFP4_GATED_ACTIVATIONS,
    FUSED_ACT_NVFP4_MAX_I_DYNAMIC,
    FUSED_ACT_NVFP4_MAX_I_STATIC,
    FUSED_ACT_NVFP4_MAX_M,
    SWIGLUOAI_DEFAULT_ALPHA,
    SWIGLUOAI_DEFAULT_BETA,
    SWIGLUOAI_DEFAULT_LIMIT,
    FusedActNvfp4Kernel,
    clear_fused_act_nvfp4_cache,
    compile_fused_act_nvfp4,
    fused_act_nvfp4_input_width,
    fused_act_nvfp4_scale_shape,
    fused_act_nvfp4_supported,
    is_supported,
    launch_fused_act_nvfp4,
)

from ..conftest import require_b12x

_FP4_E2M1_LUT = (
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
    inter: int,
    scale_layout: str,
) -> torch.Tensor:
    device = fp4_u8.device
    lut = torch.tensor(_FP4_E2M1_LUT, dtype=torch.float32, device=device)
    lo = (fp4_u8 & 0x0F).to(torch.long)
    hi = ((fp4_u8 >> 4) & 0x0F).to(torch.long)
    vals = torch.stack((lut[lo], lut[hi]), dim=-1).reshape(m, inter // 16, 16)
    sf_bytes = scale_u8.view(torch.uint8)
    if scale_layout == "swizzled_128x4":
        rows_pad = sf_bytes.shape[0]
        num_i_groups = inter // 64
        sf_lin = (
            sf_bytes.reshape(rows_pad // 128, num_i_groups, 32, 4, 4)
            .permute(0, 3, 2, 1, 4)
            .contiguous()
            .reshape(rows_pad, inter // 16)[:m]
        )
    else:
        sf_lin = sf_bytes.contiguous()
    scales = sf_lin.contiguous().view(torch.float8_e4m3fn).float()
    return (vals * scales.unsqueeze(-1)).reshape(m, inter)


def _ref_fused_act_nvfp4(
    *,
    x: torch.Tensor,
    activation: str,
    w13_layout: str = "w31",
    global_scale: torch.Tensor | None = None,
    scale_layout: str = "swizzled_128x4",
    swiglu_limit: float | None = None,
    swiglu_alpha: float | None = None,
    swiglu_beta: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """PyTorch reference returning (act_bf16, gs_vec, fp4_u8, sf_out_u8)."""
    m = int(x.shape[0])
    xf = x.float()
    if activation in FUSED_ACT_NVFP4_GATED_ACTIVATIONS:
        inter = int(x.shape[1]) // 2
        layout = w13_layout.lower()
        if layout in ("w31", "gate_up"):
            g, u = xf[:, :inter], xf[:, inter:]
        elif layout in ("w13", "up_gate"):
            u, g = xf[:, :inter], xf[:, inter:]
        else:
            raise ValueError(f"Unexpected w13_layout={w13_layout!r}")
        if activation == "silu_and_mul":
            act_f32 = F.silu(g) * u
        elif activation == "gelu_and_mul":
            act_f32 = F.gelu(g, approximate="tanh") * u
        else:
            lim = (
                SWIGLUOAI_DEFAULT_LIMIT if swiglu_limit is None else float(swiglu_limit)
            )
            alpha = (
                SWIGLUOAI_DEFAULT_ALPHA if swiglu_alpha is None else float(swiglu_alpha)
            )
            beta = SWIGLUOAI_DEFAULT_BETA if swiglu_beta is None else float(swiglu_beta)
            gc = g.clamp(max=lim)
            uc = u.clamp(min=-lim, max=lim)
            act_f32 = (gc * torch.sigmoid(alpha * gc)) * (uc + beta)
    else:
        inter = int(x.shape[1])
        act_f32 = F.relu(xf).square()

    act_bf16 = act_f32.to(torch.bfloat16)
    y = act_bf16.float()

    if global_scale is None:
        row_amax = y.abs().amax(dim=-1)
        row_has_nonfinite = (~torch.isfinite(y)).any(dim=-1)
        cand = torch.where(
            row_amax > 0.0,
            (448.0 * 6.0) / row_amax.clamp(min=torch.finfo(torch.float32).tiny),
            torch.ones_like(row_amax),
        )
        is_valid = (~row_has_nonfinite) & (row_amax > 0.0) & torch.isfinite(cand)
        gs_vec = torch.where(is_valid, cand, torch.ones_like(row_amax))
    else:
        if global_scale.numel() == 1:
            gs_vec = global_scale.reshape(1).expand(m).clone()
        else:
            gs_vec = global_scale.reshape(m).clone()

    blocks = y.reshape(m, inter // 16, 16)
    blk_finite = torch.isfinite(blocks).all(dim=-1)
    blk_amax = torch.where(
        blk_finite, blocks.abs().amax(dim=-1), torch.zeros_like(blocks[..., 0])
    )
    gs_exp = gs_vec.unsqueeze(-1)
    raw_scale = (blk_amax * (1.0 / 6.0) * gs_exp).clamp(max=448.0)
    sf_e4m3 = torch.where(blk_finite, raw_scale, torch.zeros_like(raw_scale)).to(
        torch.float8_e4m3fn
    )
    sf_f32 = sf_e4m3.float()

    valid = blk_finite & (gs_exp != 0.0) & (sf_f32 > 0.0)
    vscale = torch.where(valid, sf_f32 / gs_exp, torch.ones_like(sf_f32)).unsqueeze(-1)
    mag = blocks.abs()
    sign_bit = (blocks < 0.0).to(torch.uint8) << 3
    code = torch.zeros_like(sign_bit)
    code = torch.where(mag > vscale * 0.25, torch.ones_like(code), code)
    code = torch.where(mag >= vscale * 0.75, torch.full_like(code, 2), code)
    code = torch.where(mag > vscale * 1.25, torch.full_like(code, 3), code)
    code = torch.where(mag >= vscale * 1.75, torch.full_like(code, 4), code)
    code = torch.where(mag > vscale * 2.5, torch.full_like(code, 5), code)
    code = torch.where(mag >= vscale * 3.5, torch.full_like(code, 6), code)
    code = torch.where(mag > vscale * 5.0, torch.full_like(code, 7), code)
    sign_nonzero = torch.where(code != 0, sign_bit, torch.zeros_like(sign_bit))
    nibbles = torch.where(
        valid.unsqueeze(-1), code | sign_nonzero, torch.zeros_like(code)
    )
    nib_pairs = nibbles.reshape(m, inter // 2, 2)
    fp4_u8 = (nib_pairs[..., 0] | (nib_pairs[..., 1] << 4)).contiguous()

    sf_lin_u8 = sf_e4m3.view(torch.uint8).contiguous()
    if scale_layout == "swizzled_128x4":
        sf_out = swizzle_block_scale(sf_lin_u8).contiguous()
    else:
        sf_out = sf_lin_u8
    return act_bf16, gs_vec, fp4_u8, sf_out


# ---------------------------------------------------------------------------
# CPU Contract, Geometry, Bundle, Aliasing & Compile-Spec Tests
# ---------------------------------------------------------------------------


def test_fused_act_nvfp4_rejects_neg_and_conj_views_cpu() -> None:
    """Negative-view tensors (e.g., complex64.conj().imag) must be rejected before launch."""
    z_neg = torch.ones((1,), dtype=torch.complex64).conj().imag
    assert z_neg.is_neg()
    with pytest.raises(ValueError, match="negative or conjugate view"):
        launch_fused_act_nvfp4(
            x=torch.empty((1, 128), dtype=torch.bfloat16),
            fp4_out=torch.empty((1, 32), dtype=torch.uint8),
            scale_out=torch.empty((128, 4), dtype=torch.uint8),
            activation="silu_and_mul",
            global_scale_out=z_neg,
        )
    with pytest.raises(ValueError, match="negative or conjugate view"):
        launch_fused_act_nvfp4(
            x=torch.empty((1, 128), dtype=torch.bfloat16),
            fp4_out=torch.empty((1, 32), dtype=torch.uint8),
            scale_out=torch.empty((128, 4), dtype=torch.uint8),
            activation="silu_and_mul",
            global_scale=z_neg,
        )


def test_fused_act_nvfp4_supported_and_scale_shape_contracts() -> None:
    for act in FUSED_ACT_NVFP4_ACTIVATIONS:
        for inter in (64, 2048, 4096, 5120, 7168, 8192):
            for layout in ("swizzled_128x4", "linear"):
                for dyn in (False, True):
                    assert fused_act_nvfp4_supported(
                        m=4,
                        intermediate_size=inter,
                        activation=act,
                        scale_layout=layout,
                        dynamic_global_scale=dyn,
                    )
        # Wide dense FFN (> 8192) supported in static zero-SMEM streaming mode.
        assert fused_act_nvfp4_supported(
            m=4, intermediate_size=14336, activation=act, dynamic_global_scale=False
        )
        assert not fused_act_nvfp4_supported(
            m=4, intermediate_size=14336, activation=act, dynamic_global_scale=True
        )

    assert fused_act_nvfp4_input_width("silu_and_mul", 2048) == 4096
    assert fused_act_nvfp4_input_width("gelu_and_mul", 2048) == 4096
    assert fused_act_nvfp4_input_width("swigluoai", 2048) == 4096
    assert fused_act_nvfp4_input_width("relu2", 2048) == 2048

    assert not fused_act_nvfp4_supported(m=0, intermediate_size=2048)
    assert not fused_act_nvfp4_supported(m=True, intermediate_size=2048)  # type: ignore[arg-type]
    assert not fused_act_nvfp4_supported(
        m=FUSED_ACT_NVFP4_MAX_M + 1, intermediate_size=2048
    )
    assert not fused_act_nvfp4_supported(m=4, intermediate_size=32)
    assert not fused_act_nvfp4_supported(m=4, intermediate_size=96)
    assert not fused_act_nvfp4_supported(
        m=4, intermediate_size=FUSED_ACT_NVFP4_MAX_I_STATIC + 64
    )
    assert not fused_act_nvfp4_supported(m=4, intermediate_size=2048, activation="bad")
    assert not fused_act_nvfp4_supported(m=4, intermediate_size=2048, w13_layout="bad")
    assert not fused_act_nvfp4_supported(
        m=4, intermediate_size=2048, scale_layout="bad"
    )
    # swiglu_limit / alpha / beta validation + FP32 narrowing
    assert fused_act_nvfp4_supported(
        m=4,
        intermediate_size=2048,
        activation="swigluoai",
        swiglu_limit=5.0,
        swiglu_alpha=1.5,
        swiglu_beta=0.5,
    )
    assert not fused_act_nvfp4_supported(
        m=4, intermediate_size=2048, activation="swigluoai", swiglu_limit=0.0
    )
    assert not fused_act_nvfp4_supported(
        m=4, intermediate_size=2048, activation="swigluoai", swiglu_limit=1e-50
    )
    assert not fused_act_nvfp4_supported(
        m=4, intermediate_size=2048, activation="swigluoai", swiglu_limit=1e40
    )
    assert not fused_act_nvfp4_supported(
        m=4, intermediate_size=2048, activation="swigluoai", swiglu_limit=10**400
    )
    assert not fused_act_nvfp4_supported(
        m=4, intermediate_size=2048, activation="swigluoai", swiglu_alpha=float("nan")
    )
    assert not fused_act_nvfp4_supported(
        m=4, intermediate_size=2048, activation="silu_and_mul", swiglu_limit=7.0
    )

    assert fused_act_nvfp4_scale_shape(0, 2048) == (0, 128)
    assert fused_act_nvfp4_scale_shape(1, 2048, scale_layout="swizzled_128x4") == (
        128,
        128,
    )
    assert fused_act_nvfp4_scale_shape(133, 4096, scale_layout="swizzled_128x4") == (
        256,
        256,
    )
    assert fused_act_nvfp4_scale_shape(133, 4096, scale_layout="linear") == (133, 256)


def test_fused_act_nvfp4_kernel_geometry_and_smem_bounds() -> None:
    k_static_wide = FusedActNvfp4Kernel(
        max_m=16, intermediate_size=14336, dynamic_global_scale=False
    )
    assert k_static_wide.smem_bytes() == 0
    assert k_static_wide.use_smem_row is False

    k_dyn_reg = FusedActNvfp4Kernel(
        max_m=16, intermediate_size=4096, dynamic_global_scale=True
    )
    assert k_dyn_reg.use_smem_row is False
    assert k_dyn_reg.smem_bytes() == 48

    k_dyn_smem = FusedActNvfp4Kernel(
        max_m=16,
        intermediate_size=FUSED_ACT_NVFP4_MAX_I_DYNAMIC,
        dynamic_global_scale=True,
    )
    assert k_dyn_smem.use_smem_row is True
    assert k_dyn_smem.smem_bytes() == 48 + 8192 * 4
    assert k_dyn_smem.smem_bytes() <= 49152

    assert not hasattr(k_static_wide, "grid_ctas")
    assert k_static_wide.w13_layout == "w31"
    assert k_static_wide.gate_first is True

    k_w13 = FusedActNvfp4Kernel(
        intermediate_size=2048, activation="silu_and_mul", w13_layout="w13"
    )
    assert k_w13.w13_layout == "w13"
    assert k_w13.gate_first is False

    k_up_gate = FusedActNvfp4Kernel(
        intermediate_size=2048, activation="silu_and_mul", w13_layout="up_gate"
    )
    assert k_up_gate.w13_layout == "w13"
    assert k_up_gate.gate_first is False

    k_gate_up = FusedActNvfp4Kernel(
        intermediate_size=2048, activation="silu_and_mul", w13_layout="gate_up"
    )
    assert k_gate_up.w13_layout == "w31"
    assert k_gate_up.gate_first is True

    k_relu = FusedActNvfp4Kernel(
        max_m=4, intermediate_size=2048, activation="relu2", w13_layout="w13"
    )
    assert k_relu.is_gated is False
    assert k_relu.input_width == 2048
    assert k_relu.w13_layout == "w31"


def test_fused_act_nvfp4_bundle_pickle_aliasing_and_m0_validation() -> None:
    bundle = mod._FusedActNvfp4Bundle(
        ("sentinel_kernel",),
        max_m=16,
        intermediate_size=2048,
        activation="silu_and_mul",
        w13_layout="w31",
        scale_layout="swizzled_128x4",
        emit_act=False,
        dynamic_global_scale=False,
        per_row_global_scale=False,
        fast_math=False,
        use_pdl=True,
        device_ordinal=0,
    )
    rt = pickle.loads(pickle.dumps(bundle))
    assert rt._kernels == ("sentinel_kernel",)
    assert rt.max_m == 16 and rt.intermediate_size == 2048
    assert copy.deepcopy(bundle).activation == "silu_and_mul"

    # m == 0 early return succeeds on CPU after full validation
    x0 = torch.empty((0, 4096), dtype=torch.bfloat16)
    gs = torch.ones((1,), dtype=torch.float32)
    fp4_0 = torch.empty((0, 1024), dtype=torch.uint8)
    sf_0 = torch.empty((0, 128), dtype=torch.uint8)
    launch_fused_act_nvfp4(
        x=x0, fp4_out=fp4_0, scale_out=sf_0, global_scale=gs, compiled=bundle
    )

    # Destructive aliasing checks (CPU)
    x4 = torch.zeros((4, 4096), dtype=torch.bfloat16)
    fp4_4 = torch.zeros((4, 1024), dtype=torch.uint8)
    sf_4 = torch.zeros((128, 128), dtype=torch.uint8)
    with pytest.raises(ValueError, match="must not alias"):
        launch_fused_act_nvfp4(
            x=x4,
            fp4_out=x4.view(torch.uint8).reshape(-1)[: 4 * 1024].view(4, 1024),
            scale_out=sf_4,
            global_scale=gs,
            compiled=bundle,
        )
    with pytest.raises(ValueError, match="must not alias"):
        launch_fused_act_nvfp4(
            x=x4,
            fp4_out=sf_4.reshape(-1)[: 4 * 1024].view(4, 1024),
            scale_out=sf_4,
            global_scale=gs,
            compiled=bundle,
        )

    # Mode mismatch rejection
    with pytest.raises(ValueError, match="mode flags"):
        launch_fused_act_nvfp4(
            x=x0,
            fp4_out=fp4_0,
            scale_out=sf_0,
            activation="gelu_and_mul",
            global_scale=gs,
            compiled=bundle,
        )
    # Validate compiled type BEFORE reading compiled.per_row_global_scale on m==1
    with pytest.raises(TypeError, match="compile_fused_act_nvfp4"):
        launch_fused_act_nvfp4(
            x=torch.zeros((1, 4096), dtype=torch.bfloat16),
            fp4_out=torch.zeros((1, 1024), dtype=torch.uint8),
            scale_out=torch.zeros((128, 128), dtype=torch.uint8),
            global_scale=gs,
            compiled="not_a_bundle",  # type: ignore[arg-type]
        )
    # Validate explicit max_m even on m == 0
    with pytest.raises(ValueError, match="max_m"):
        launch_fused_act_nvfp4(
            x=x0, fp4_out=fp4_0, scale_out=sf_0, global_scale=gs, max_m=0
        )
    with pytest.raises(ValueError, match="max_m"):
        launch_fused_act_nvfp4(
            x=x0,
            fp4_out=fp4_0,
            scale_out=sf_0,
            global_scale=gs,
            max_m=1.5,  # type: ignore[arg-type]
        )

    # Mutual exclusion of static vs dynamic global_scale
    with pytest.raises(ValueError, match="not both"):
        launch_fused_act_nvfp4(
            x=x0,
            fp4_out=fp4_0,
            scale_out=sf_0,
            global_scale=gs,
            global_scale_out=torch.empty((0,), dtype=torch.float32),
        )


def test_fused_act_nvfp4_compile_spec_isolation_cpu() -> None:
    calls: list[tuple[object, tuple[object, ...], object]] = []

    def _fake_compile(kernel, *args, compile_spec=None, **kwargs):
        calls.append((kernel, args, compile_spec))
        return f"compiled_{len(calls)}"

    saved_bundles = dict(mod._KERNEL_CACHE)
    saved_execs = dict(mod._EXEC_CACHE)
    clear_fused_act_nvfp4_cache()
    try:
        with (
            patch.object(mod, "b12x_compile", side_effect=_fake_compile),
            patch.object(mod, "current_cuda_stream", return_value="fake_stream"),
        ):
            b0 = compile_fused_act_nvfp4(
                max_m=8,
                intermediate_size=2048,
                activation="silu_and_mul",
                device_ordinal=0,
            )
            b1 = compile_fused_act_nvfp4(
                max_m=8,
                intermediate_size=2048,
                activation="gelu_and_mul",
                device_ordinal=0,
            )
            b2 = compile_fused_act_nvfp4(
                max_m=8,
                intermediate_size=2048,
                activation="swigluoai",
                device_ordinal=0,
            )
            b3 = compile_fused_act_nvfp4(
                max_m=8, intermediate_size=2048, activation="relu2", device_ordinal=0
            )
            b4 = compile_fused_act_nvfp4(
                max_m=8,
                intermediate_size=2048,
                activation="silu_and_mul",
                dynamic_global_scale=True,
                device_ordinal=0,
            )
            b5 = compile_fused_act_nvfp4(
                max_m=8,
                intermediate_size=2048,
                activation="silu_and_mul",
                w13_layout="up_gate",
                device_ordinal=0,
            )
            # Cache hit for identical key and "gate_up" alias -> "w31"
            assert (
                compile_fused_act_nvfp4(
                    max_m=8,
                    intermediate_size=2048,
                    activation="silu_and_mul",
                    w13_layout="gate_up",
                    device_ordinal=0,
                )
                is b0
            )
            # "w13" hits "up_gate" bundle
            assert (
                compile_fused_act_nvfp4(
                    max_m=8,
                    intermediate_size=2048,
                    activation="silu_and_mul",
                    w13_layout="w13",
                    device_ordinal=0,
                )
                is b5
            )
            # relu2 normalizes w13_layout="w13" -> "w31" (cache hit!)
            assert (
                compile_fused_act_nvfp4(
                    max_m=8,
                    intermediate_size=2048,
                    activation="relu2",
                    w13_layout="w13",
                    device_ordinal=0,
                )
                is b3
            )
            # Distinct max_m reuses _EXEC_CACHE without recompiling even under resolution guard
            with kernel_resolution_guard("dynamic_grid_exec_reuse"):
                b0_large = compile_fused_act_nvfp4(
                    max_m=4096,
                    intermediate_size=2048,
                    activation="silu_and_mul",
                    device_ordinal=0,
                )
            assert b0_large is not b0
            assert b0_large.max_m == 4096
            assert b0_large._kernels == b0._kernels

        assert len(calls) == 6
        assert len({spec.hash_key for _, _, spec in calls}) == 6
        assert all(
            spec.kernel_id == "quantization.fused_act_nvfp4"
            and spec.version == 2
            and "grid_ctas" not in spec.json_key
            for _, _, spec in calls
        )
        # 6 ptrs/tensors + 3 Float32 + 3 Int32 (m, rows_padded, grid_ctas) + 1 stream = 13 args
        assert all(len(args) == 13 for _, args, _ in calls)
        assert b0.w13_layout == "w31" and b5.w13_layout == "w13"
        assert b1.activation == "gelu_and_mul" and b2.activation == "swigluoai"
        assert b4.dynamic_global_scale is True
    finally:
        clear_fused_act_nvfp4_cache()
        mod._KERNEL_CACHE.update(saved_bundles)
        mod._EXEC_CACHE.update(saved_execs)


# ---------------------------------------------------------------------------
# SM120 GPU Parity, Padding, Dynamic-GS, Edge-Case & CUDA-Graph Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("activation", list(FUSED_ACT_NVFP4_ACTIVATIONS))
@pytest.mark.parametrize("m", [1, 4, 16, 133])
@pytest.mark.parametrize("inter", [64, 2048, 5120, 8192])
@pytest.mark.parametrize("scale_layout", ["swizzled_128x4", "linear"])
def test_fused_act_nvfp4_gpu_parity_and_padding(
    activation: str, m: int, inter: int, scale_layout: str
) -> None:
    """Verify SM120 FP4 + scale parity across all 4 activations, shapes, and poisoned padding."""
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    x_width = fused_act_nvfp4_input_width(activation, inter)
    g = torch.Generator(device=device).manual_seed(101 + m * 17 + inter)
    x = (
        torch.randn((m, x_width), dtype=torch.bfloat16, device=device, generator=g)
        * 0.9
    ).contiguous()
    gs = torch.tensor([1.75], dtype=torch.float32, device=device)
    fp4_out = torch.empty((m, inter // 2), dtype=torch.uint8, device=device)
    sf_shape = fused_act_nvfp4_scale_shape(m, inter, scale_layout=scale_layout)
    sf_out = torch.full(sf_shape, 0xFF, dtype=torch.uint8, device=device)

    launch_fused_act_nvfp4(
        x=x,
        fp4_out=fp4_out,
        scale_out=sf_out,
        activation=activation,
        global_scale=gs,
        scale_layout=scale_layout,
        fast_math=False,
    )
    torch.cuda.synchronize(device)

    _, _, ref_fp4, ref_sf = _ref_fused_act_nvfp4(
        x=x,
        activation=activation,
        global_scale=gs,
        scale_layout=scale_layout,
    )
    dq_got = _dequant_nvfp4_rows(
        fp4_out, sf_out, m=m, inter=inter, scale_layout=scale_layout
    )
    dq_ref = _dequant_nvfp4_rows(
        ref_fp4, ref_sf, m=m, inter=inter, scale_layout=scale_layout
    )
    cos = float(
        torch.nn.functional.cosine_similarity(
            dq_got.reshape(1, -1), dq_ref.reshape(1, -1)
        ).item()
    )
    assert cos >= 0.9999, f"{activation} m={m} I={inter} {scale_layout}: cos={cos:.6f}"
    fp4_exact = float((fp4_out == ref_fp4).float().mean().item())
    assert fp4_exact >= 0.995, (
        f"{activation} m={m} I={inter} {scale_layout}: fp4_exact={fp4_exact:.4f}"
    )
    if scale_layout == "linear":
        sf_exact = float((sf_out == ref_sf).float().mean().item())
        assert sf_exact >= 0.995, (
            f"{activation} m={m} I={inter}: sf_exact={sf_exact:.4f}"
        )
    else:
        rows_pad = sf_shape[0]
        unswiz = (
            sf_out.reshape(rows_pad // 128, (inter // 16) // 4, 32, 4, 4)
            .permute(0, 3, 2, 1, 4)
            .contiguous()
            .reshape(rows_pad, inter // 16)
        )
        if m < rows_pad:
            assert int(unswiz[m:].sum().item()) == 0, (
                "padded 128x4 scale rows not zeroed"
            )


@pytest.mark.parametrize("activation", ["silu_and_mul", "relu2"])
def test_fused_act_nvfp4_wide_static_streaming_gpu(activation: str) -> None:
    """Verify zero-SMEM static register-streaming + 2-iter padding loop at I=16448 (257 groups)."""
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    m, inter = 5, 16448
    x_width = fused_act_nvfp4_input_width(activation, inter)
    g = torch.Generator(device=device).manual_seed(555 + inter)
    x = (
        torch.randn((m, x_width), dtype=torch.bfloat16, device=device, generator=g)
        * 0.8
    ).contiguous()
    gs = torch.tensor([1.5], dtype=torch.float32, device=device)
    fp4_out = torch.empty((m, inter // 2), dtype=torch.uint8, device=device)
    sf_shape = fused_act_nvfp4_scale_shape(m, inter, scale_layout="swizzled_128x4")
    sf_out = torch.full(sf_shape, 0xFF, dtype=torch.uint8, device=device)

    launch_fused_act_nvfp4(
        x=x,
        fp4_out=fp4_out,
        scale_out=sf_out,
        activation=activation,
        global_scale=gs,
        scale_layout="swizzled_128x4",
    )
    torch.cuda.synchronize(device)

    _, _, ref_fp4, ref_sf = _ref_fused_act_nvfp4(
        x=x, activation=activation, global_scale=gs, scale_layout="swizzled_128x4"
    )
    dq_got = _dequant_nvfp4_rows(
        fp4_out, sf_out, m=m, inter=inter, scale_layout="swizzled_128x4"
    )
    dq_ref = _dequant_nvfp4_rows(
        ref_fp4, ref_sf, m=m, inter=inter, scale_layout="swizzled_128x4"
    )
    cos = float(
        torch.nn.functional.cosine_similarity(
            dq_got.reshape(1, -1), dq_ref.reshape(1, -1)
        ).item()
    )
    assert cos >= 0.9998, f"cos={cos:.6f}"
    # Verify padded scale rows [5, 128) zeroed across all 257 k_groups (16448 // 64 > 256 threads)
    unswiz = (
        sf_out.reshape(1, inter // 64, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .reshape(128, inter // 16)
    )
    assert int(unswiz[m:].sum().item()) == 0


@pytest.mark.parametrize("inter", [2048, 7168])
@pytest.mark.parametrize(
    "activation", ["silu_and_mul", "gelu_and_mul", "swigluoai", "relu2"]
)
@pytest.mark.parametrize("scale_layout", ["swizzled_128x4", "linear"])
def test_fused_act_nvfp4_dynamic_gs_w31_and_emit_act_gpu(
    inter: int, activation: str, scale_layout: str
) -> None:
    """Verify dynamic per-row global_scale (reg & SMEM paths), w31 layout, custom swigluoai, emit_act, zero-row."""
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    m = 5
    x_width = fused_act_nvfp4_input_width(activation, inter)
    g = torch.Generator(device=device).manual_seed(707 + inter)
    x = (
        torch.randn((m, x_width), dtype=torch.bfloat16, device=device, generator=g)
        * 1.2
    ).contiguous()
    # Row 2 exact zero -> verifies dynamic_gs == 1.0 fallback & zero fp4 payload
    x[2].zero_()

    w13_layout = (
        "up_gate"
        if activation == "swigluoai"
        else ("w13" if activation in FUSED_ACT_NVFP4_GATED_ACTIVATIONS else "w31")
    )
    lim = 5.0 if activation == "swigluoai" else None
    alpha = 1.5 if activation == "swigluoai" else None
    beta = 0.5 if activation == "swigluoai" else None

    gs_out = torch.full((m,), float("nan"), dtype=torch.float32, device=device)
    act_out = torch.empty((m, inter), dtype=torch.bfloat16, device=device)
    fp4_out = torch.empty((m, inter // 2), dtype=torch.uint8, device=device)
    sf_out = torch.full(
        fused_act_nvfp4_scale_shape(m, inter, scale_layout=scale_layout),
        0xFF,
        dtype=torch.uint8,
        device=device,
    )

    launch_fused_act_nvfp4(
        x=x,
        fp4_out=fp4_out,
        scale_out=sf_out,
        activation=activation,
        w13_layout=w13_layout,
        global_scale_out=gs_out,
        act_out=act_out,
        scale_layout=scale_layout,
        swiglu_limit=lim,
        swiglu_alpha=alpha,
        swiglu_beta=beta,
        fast_math=True,
    )
    torch.cuda.synchronize(device)

    ref_act, ref_gs, ref_fp4, ref_sf = _ref_fused_act_nvfp4(
        x=x,
        activation=activation,
        w13_layout=w13_layout,
        global_scale=None,
        scale_layout=scale_layout,
        swiglu_limit=lim,
        swiglu_alpha=alpha,
        swiglu_beta=beta,
    )
    assert torch.allclose(act_out.float(), ref_act.float(), atol=2e-2, rtol=2e-2)
    assert torch.allclose(gs_out, ref_gs, atol=1e-3, rtol=1e-2)
    assert float(gs_out[2].item()) == 1.0
    assert int(fp4_out[2].sum().item()) == 0

    dq_got = _dequant_nvfp4_rows(
        fp4_out, sf_out, m=m, inter=inter, scale_layout=scale_layout
    )
    dq_ref = _dequant_nvfp4_rows(
        ref_fp4, ref_sf, m=m, inter=inter, scale_layout=scale_layout
    )
    cos = float(
        torch.nn.functional.cosine_similarity(
            dq_got.reshape(1, -1), dq_ref.reshape(1, -1)
        ).item()
    )
    assert cos >= 0.9995, f"{activation} I={inter} {scale_layout}: cos={cos:.6f}"


def test_fused_act_nvfp4_e4m3_scale_and_m1_per_row_gs_gpu() -> None:
    """Verify float8_e4m3fn scale_out view and m==1 per_row_global_scale shape (1,) contract."""
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    m, inter = 1, 2048
    g = torch.Generator(device=device).manual_seed(888)
    x = torch.randn((m, 2 * inter), dtype=torch.bfloat16, device=device, generator=g)
    gs = torch.tensor([2.25], dtype=torch.float32, device=device)

    bundle = compile_fused_act_nvfp4(
        max_m=8,
        intermediate_size=inter,
        activation="silu_and_mul",
        per_row_global_scale=True,
        device_ordinal=device.index,
    )
    fp4_out = torch.empty((m, inter // 2), dtype=torch.uint8, device=device)
    sf_out = torch.empty(
        fused_act_nvfp4_scale_shape(m, inter), dtype=torch.float8_e4m3fn, device=device
    )
    sf_out.view(torch.uint8).fill_(0xFF)
    launch_fused_act_nvfp4(
        x=x,
        fp4_out=fp4_out,
        scale_out=sf_out,
        activation="silu_and_mul",
        global_scale=gs,
        compiled=bundle,
    )
    torch.cuda.synchronize(device)

    _, _, ref_fp4, ref_sf = _ref_fused_act_nvfp4(
        x=x, activation="silu_and_mul", global_scale=gs, scale_layout="swizzled_128x4"
    )
    dq_got = _dequant_nvfp4_rows(
        fp4_out, sf_out, m=m, inter=inter, scale_layout="swizzled_128x4"
    )
    dq_ref = _dequant_nvfp4_rows(
        ref_fp4, ref_sf, m=m, inter=inter, scale_layout="swizzled_128x4"
    )
    cos = float(
        torch.nn.functional.cosine_similarity(
            dq_got.reshape(1, -1), dq_ref.reshape(1, -1)
        ).item()
    )
    assert cos >= 0.9995, f"cos={cos:.6f}"
    sf_u8 = (
        sf_out.view(torch.uint8)
        .reshape(1, inter // 64, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .reshape(128, inter // 16)
    )
    assert int(sf_u8[1:].sum().item()) == 0


@pytest.mark.parametrize("inter", [2048, 5120])
def test_fused_act_nvfp4_nonfinite_and_extreme_gelu_gpu(inter: int) -> None:
    """Verify dynamic_gs non-finite fallback (incl. mixed single NaN) and gelu_and_mul large-g stability."""
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    # 1. Mixed finite + single NaN / +Inf / -Inf rows under dynamic_gs across swigluoai & relu2
    m = 4
    x = torch.ones((m, 2 * inter), dtype=torch.bfloat16, device=device)
    x[0].zero_()
    x[1, 0] = float("nan")  # mixed finite + single NaN in gate
    x[2, inter] = float("nan")  # mixed finite + single NaN in up
    x[3, 0] = float("-inf")  # -inf * sigmoid(-inf) = NaN
    fp4 = torch.empty((m, inter // 2), dtype=torch.uint8, device=device)
    sf = torch.empty(
        fused_act_nvfp4_scale_shape(m, inter), dtype=torch.uint8, device=device
    )
    gs_out = torch.empty((m,), dtype=torch.float32, device=device)
    launch_fused_act_nvfp4(
        x=x,
        fp4_out=fp4,
        scale_out=sf,
        activation="swigluoai",
        global_scale_out=gs_out,
    )
    torch.cuda.synchronize(device)
    assert torch.isfinite(gs_out).all()
    for row_idx in range(m):
        assert float(gs_out[row_idx].item()) == 1.0

    # 2. gelu_and_mul with large finite |g| = 1e20 (g^3 would overflow FP32 naively)
    xg = torch.ones((2, 2 * inter), dtype=torch.bfloat16, device=device)
    xg[0, :inter] = 1.0e20
    xg[0, inter:] = 1.0e-20
    xg[1, :inter] = -1.0e20
    xg[1, inter:] = 1.0
    act_g = torch.empty((2, inter), dtype=torch.bfloat16, device=device)
    fp4_g = torch.empty((2, inter // 2), dtype=torch.uint8, device=device)
    sf_g = torch.empty(
        fused_act_nvfp4_scale_shape(2, inter), dtype=torch.uint8, device=device
    )
    gs_g = torch.tensor([1.0], dtype=torch.float32, device=device)
    launch_fused_act_nvfp4(
        x=xg,
        fp4_out=fp4_g,
        scale_out=sf_g,
        activation="gelu_and_mul",
        global_scale=gs_g,
        act_out=act_g,
    )
    torch.cuda.synchronize(device)
    assert torch.allclose(
        act_g[0].float(),
        torch.ones((inter,), dtype=torch.float32, device=device),
        atol=2e-2,
    )
    assert int((act_g[1] != 0).sum().item()) == 0


def test_fused_act_nvfp4_cuda_graph_sub_capacity_and_replay_gpu() -> None:
    """Capture & replay 5 consecutive times under kernel_resolution_guard with mutated inputs + sub-capacity."""
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    max_m, rt_m, inter = 129, 4, 3072
    bundle = compile_fused_act_nvfp4(
        max_m=max_m,
        intermediate_size=inter,
        activation="swigluoai",
        w13_layout="w13",
        emit_act=True,
        dynamic_global_scale=True,
        device_ordinal=device.index,
    )
    x_buf = torch.zeros((rt_m, 2 * inter), dtype=torch.bfloat16, device=device)
    gs_out = torch.empty((rt_m,), dtype=torch.float32, device=device)
    act_out = torch.empty((rt_m, inter), dtype=torch.bfloat16, device=device)
    fp4 = torch.empty((rt_m, inter // 2), dtype=torch.uint8, device=device)
    # Allocate 2 tiles (256 rows) with a 0xA5 canary in tile 1 to ensure rt_m=4 never writes past tile 0.
    sf_full = torch.full((256, inter // 16), 0xA5, dtype=torch.uint8, device=device)
    sf = sf_full[:128]

    launch_fused_act_nvfp4(
        x=x_buf,
        fp4_out=fp4,
        scale_out=sf,
        activation="swigluoai",
        w13_layout="w13",
        global_scale_out=gs_out,
        act_out=act_out,
        compiled=bundle,
    )
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream(device=device)
    with kernel_resolution_guard():
        with torch.cuda.stream(stream):
            with torch.cuda.graph(graph, stream=stream):
                launch_fused_act_nvfp4(
                    x=x_buf,
                    fp4_out=fp4,
                    scale_out=sf,
                    activation="swigluoai",
                    w13_layout="w13",
                    global_scale_out=gs_out,
                    act_out=act_out,
                    compiled=bundle,
                )
        torch.cuda.synchronize(device)

        for step in range(5):
            g = torch.Generator(device=device).manual_seed(950 + step)
            x_buf.copy_(
                torch.randn(
                    (rt_m, 2 * inter), dtype=torch.bfloat16, device=device, generator=g
                )
            )
            sf.fill_(0xFF)
            graph.replay()
            torch.cuda.synchronize(device)
            ref_act, ref_gs, ref_fp4, ref_sf = _ref_fused_act_nvfp4(
                x=x_buf, activation="swigluoai", w13_layout="w13"
            )
            assert torch.allclose(
                act_out.float(), ref_act.float(), atol=2e-2, rtol=2e-2
            )
            assert torch.allclose(gs_out, ref_gs, atol=1e-3, rtol=1e-2)
            dq_got = _dequant_nvfp4_rows(
                fp4, sf, m=rt_m, inter=inter, scale_layout="swizzled_128x4"
            )
            dq_ref = _dequant_nvfp4_rows(
                ref_fp4, ref_sf, m=rt_m, inter=inter, scale_layout="swizzled_128x4"
            )
            cos = float(
                torch.nn.functional.cosine_similarity(
                    dq_got.reshape(1, -1), dq_ref.reshape(1, -1)
                ).item()
            )
            assert cos >= 0.9998
            assert bool((sf_full[128:] == 0xA5).all().item())


@pytest.mark.parametrize("inter", [2048, 5120])
def test_fused_act_nvfp4_p1_edge_cases_gpu(inter: int) -> None:
    """Verify P1 edge contracts: exact BF16 Inf act_out, strict GELU g=-6*2**30, small dynamic_gs, NaN block zeroing."""
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())

    # 1. P1-1 + P1-5: Non-saturating act_out preserves +/-Inf and finite overflow; affected NVFP4 block is zeroed.
    x_inf = torch.ones((2, inter), dtype=torch.bfloat16, device=device)
    x_inf[0, 0] = float("inf")
    x_inf[0, 1] = 1.0e20  # relu2(1e20) overflows BF16 to +Inf
    x_inf[1, 0] = float("nan")
    act_inf = torch.empty((2, inter), dtype=torch.bfloat16, device=device)
    fp4_inf = torch.full((2, inter // 2), 0xFF, dtype=torch.uint8, device=device)
    sf_inf = torch.full(
        fused_act_nvfp4_scale_shape(2, inter, scale_layout="linear"),
        0xFF,
        dtype=torch.uint8,
        device=device,
    )
    gs_inf = torch.empty((2,), dtype=torch.float32, device=device)
    launch_fused_act_nvfp4(
        x=x_inf,
        fp4_out=fp4_inf,
        scale_out=sf_inf,
        activation="relu2",
        global_scale_out=gs_inf,
        act_out=act_inf,
        scale_layout="linear",
    )
    torch.cuda.synchronize(device)
    assert torch.isposinf(act_inf[0, 0]) and torch.isposinf(act_inf[0, 1])
    assert torch.isnan(act_inf[1, 0])
    assert float(gs_inf[0].item()) == 1.0 and float(gs_inf[1].item()) == 1.0
    assert int(sf_inf[0, 0].item()) == 0 and int(fp4_inf[0, :8].sum().item()) == 0
    assert int(sf_inf[1, 0].item()) == 0 and int(fp4_inf[1, :8].sum().item()) == 0

    # Also verify -Inf preserved in act_out via silu_and_mul(g=+10, u=-Inf) -> -Inf
    x_neg_inf = torch.ones((1, 2 * inter), dtype=torch.bfloat16, device=device)
    x_neg_inf[0, 0] = 10.0
    x_neg_inf[0, inter] = float("-inf")
    act_ni = torch.empty((1, inter), dtype=torch.bfloat16, device=device)
    fp4_ni = torch.empty((1, inter // 2), dtype=torch.uint8, device=device)
    sf_ni = torch.empty(
        fused_act_nvfp4_scale_shape(1, inter, scale_layout="linear"),
        dtype=torch.uint8,
        device=device,
    )
    launch_fused_act_nvfp4(
        x=x_neg_inf,
        fp4_out=fp4_ni,
        scale_out=sf_ni,
        activation="silu_and_mul",
        global_scale=torch.tensor([1.0], dtype=torch.float32, device=device),
        act_out=act_ni,
        scale_layout="linear",
    )
    torch.cuda.synchronize(device)
    assert torch.isneginf(act_ni[0, 0])
    assert int(sf_ni[0, 0].item()) == 0 and int(fp4_ni[0, :8].sum().item()) == 0

    # 2. P1-2: Strict GELU fast_math=False matches PyTorch tanhf at both g=-5.125 (act_out=-164.0)
    # and g=-6.0 (act_out=0.0) with u=2**30 in both w13 & w31 layouts.
    expected_row0 = (
        torch.nn.functional.gelu(
            torch.tensor(-5.125, dtype=torch.float32), approximate="tanh"
        )
        * float(2**30)
    ).to(torch.bfloat16)
    assert float(expected_row0.item()) == -164.0
    for layout in ("w31", "w13"):
        xg = torch.zeros((3, 2 * inter), dtype=torch.bfloat16, device=device)
        if layout == "w31":
            xg[0, :inter] = -5.125
            xg[0, inter:] = 2.0**30
            xg[1, :inter] = -6.0
            xg[1, inter:] = 2.0**30
            xg[2, :inter] = -12.0
            xg[2, inter:] = 1.0
        else:
            xg[0, :inter] = 2.0**30
            xg[0, inter:] = -5.125
            xg[1, :inter] = 2.0**30
            xg[1, inter:] = -6.0
            xg[2, :inter] = 1.0
            xg[2, inter:] = -12.0
        act_g = torch.empty((3, inter), dtype=torch.bfloat16, device=device)
        fp4_g = torch.empty((3, inter // 2), dtype=torch.uint8, device=device)
        sf_g = torch.empty(
            fused_act_nvfp4_scale_shape(3, inter, scale_layout="linear"),
            dtype=torch.uint8,
            device=device,
        )
        launch_fused_act_nvfp4(
            x=xg,
            fp4_out=fp4_g,
            scale_out=sf_g,
            activation="gelu_and_mul",
            w13_layout=layout,
            global_scale=torch.tensor([1.0], dtype=torch.float32, device=device),
            act_out=act_g,
            scale_layout="linear",
            fast_math=False,
        )
        torch.cuda.synchronize(device)
        assert torch.all(act_g[0] == expected_row0.to(device))
        assert int((act_g[1] != 0).sum().item()) == 0
        # Finite g <= -10 with u = +1 yields exact BF16 -0.0 (0x8000), matching PyTorch F.gelu.
        assert torch.all(act_g[2].view(torch.uint16) == 0x8000)

    # 3. P1-2: SiLU & custom-alpha SwiGLU around FP32 exp overflow (g=-90, u=2**40 -> exact 0.0).
    xs = torch.zeros((1, 2 * inter), dtype=torch.bfloat16, device=device)
    xs[0, :inter] = -90.0
    xs[0, inter:] = 2.0**40
    act_s = torch.empty((1, inter), dtype=torch.bfloat16, device=device)
    fp4_s = torch.empty((1, inter // 2), dtype=torch.uint8, device=device)
    sf_s = torch.empty(
        fused_act_nvfp4_scale_shape(1, inter, scale_layout="linear"),
        dtype=torch.uint8,
        device=device,
    )
    launch_fused_act_nvfp4(
        x=xs,
        fp4_out=fp4_s,
        scale_out=sf_s,
        activation="silu_and_mul",
        global_scale=torch.tensor([1.0], dtype=torch.float32, device=device),
        act_out=act_s,
        scale_layout="linear",
        fast_math=False,
    )
    torch.cuda.synchronize(device)
    assert int((act_s != 0).sum().item()) == 0

    launch_fused_act_nvfp4(
        x=xs,
        fp4_out=fp4_s,
        scale_out=sf_s,
        activation="swigluoai",
        swiglu_limit=7.0,
        swiglu_alpha=2.0,
        swiglu_beta=1.0,
        global_scale=torch.tensor([1.0], dtype=torch.float32, device=device),
        act_out=act_s,
        scale_layout="linear",
        fast_math=False,
    )
    torch.cuda.synchronize(device)
    assert int((act_s != 0).sum().item()) == 0

    # 4. P1-3: Small valid dynamic_gs row (x=2**-20 -> relu2 amax=2**-40 -> gs=2688*2**40)
    # vs nonzero BF16 square whose ratio overflows FP32 (x=2**-60 -> relu2 amax=2**-120 > 0,
    # 2688 / 2**-120 > FLT_MAX -> fallback gs=1.0).
    x_sm = torch.empty((2, inter), dtype=torch.bfloat16, device=device)
    x_sm[0].fill_(2.0**-20)
    x_sm[1].fill_(2.0**-60)
    fp4_sm = torch.empty((2, inter // 2), dtype=torch.uint8, device=device)
    sf_sm = torch.empty(
        fused_act_nvfp4_scale_shape(2, inter, scale_layout="linear"),
        dtype=torch.uint8,
        device=device,
    )
    act_sm = torch.empty((2, inter), dtype=torch.bfloat16, device=device)
    gs_sm = torch.empty((2,), dtype=torch.float32, device=device)
    launch_fused_act_nvfp4(
        x=x_sm,
        fp4_out=fp4_sm,
        scale_out=sf_sm,
        activation="relu2",
        global_scale_out=gs_sm,
        act_out=act_sm,
        scale_layout="linear",
    )
    torch.cuda.synchronize(device)
    expected_gs0 = 2688.0 * (2.0**40)
    assert abs(float(gs_sm[0].item()) - expected_gs0) <= 1e-4 * expected_gs0
    assert int(sf_sm[0].sum().item()) > 0
    assert float(act_sm[1, 0].float().item()) == 2.0**-120
    assert float(gs_sm[1].item()) == 1.0

    # 5. Overflow-safe fast quantization: gs=2**127, y0=2**-126, block sf=7/16 (0x2e).
    # Forming gs*(1/sf) overflows FP32 and saturates nibble to 0x7 (6.0), whereas
    # (y0*gs)*(1/sf) = 32/7 = 4.5714 rounds to FP4 4.0 (nibble 0x6).
    x_ovf = torch.zeros((1, inter), dtype=torch.bfloat16, device=device)
    x_ovf[0, 0] = 2.0**-63
    x_ovf[0, 1] = 1.1484375 * (2.0**-63)
    gs_ovf = torch.tensor([2.0**127], dtype=torch.float32, device=device)
    for fm in (False, True):
        fp4_ovf = torch.empty((1, inter // 2), dtype=torch.uint8, device=device)
        sf_ovf = torch.empty(
            fused_act_nvfp4_scale_shape(1, inter, scale_layout="linear"),
            dtype=torch.uint8,
            device=device,
        )
        launch_fused_act_nvfp4(
            x=x_ovf,
            fp4_out=fp4_ovf,
            scale_out=sf_ovf,
            activation="relu2",
            global_scale=gs_ovf,
            scale_layout="linear",
            fast_math=fm,
        )
        torch.cuda.synchronize(device)
        assert int(sf_ovf[0, 0].item()) == 0x2E
        assert (int(fp4_ovf[0, 0].item()) & 0xF) == 0x6


def test_fused_act_nvfp4_grid_stride_smem_reuse_and_pdl_chain_gpu() -> None:
    """Verify m=4097 (> grid_ctas=4096) dynamic SMEM reuse and dependent PDL producer/consumer chain."""
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())

    m, inter = 4097, 5120
    g = torch.Generator(device=device).manual_seed(321)
    x = torch.randn((m, inter), dtype=torch.bfloat16, device=device, generator=g) * 0.7
    fp4 = torch.empty((m, inter // 2), dtype=torch.uint8, device=device)
    sf = torch.full(
        fused_act_nvfp4_scale_shape(m, inter, scale_layout="swizzled_128x4"),
        0xFF,
        dtype=torch.uint8,
        device=device,
    )
    gs_out = torch.empty((m,), dtype=torch.float32, device=device)
    launch_fused_act_nvfp4(
        x=x,
        fp4_out=fp4,
        scale_out=sf,
        activation="relu2",
        global_scale_out=gs_out,
        scale_layout="swizzled_128x4",
    )
    torch.cuda.synchronize(device)
    _, ref_gs, ref_fp4, _ = _ref_fused_act_nvfp4(
        x=x, activation="relu2", scale_layout="swizzled_128x4"
    )
    assert torch.allclose(gs_out, ref_gs, atol=1e-3, rtol=1e-2)
    assert torch.equal(fp4[0], ref_fp4[0])
    assert torch.equal(fp4[4096], ref_fp4[4096])
    rows_pad = sf.shape[0]
    unswiz = (
        sf.reshape(rows_pad // 128, inter // 64, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .reshape(rows_pad, inter // 16)
    )
    assert int(unswiz[m:].sum().item()) == 0

    class _CuGraphEdgeData(ctypes.Structure):
        _fields_ = (
            ("from_port", ctypes.c_uint8),
            ("to_port", ctypes.c_uint8),
            ("type", ctypes.c_uint8),
            ("reserved", ctypes.c_uint8 * 5),
        )

    def _programmatic_edges(graph: torch.cuda.CUDAGraph) -> int:
        # Call driver cuGraphGetEdges_v2 directly via ctypes to avoid the
        # dangling edgeData lifetime bug in cuda-python < 13.3.
        driver = ctypes.CDLL("libcuda.so.1")
        get_edges = driver.cuGraphGetEdges_v2
        get_edges.restype = ctypes.c_int
        get_edges.argtypes = (
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(_CuGraphEdgeData),
            ctypes.POINTER(ctypes.c_size_t),
        )
        handle = ctypes.c_void_p(int(graph.raw_cuda_graph()))
        count = ctypes.c_size_t(0)
        assert get_edges(handle, None, None, None, ctypes.byref(count)) == 0
        total = count.value
        sources = (ctypes.c_void_p * total)()
        targets = (ctypes.c_void_p * total)()
        data = (_CuGraphEdgeData * total)()
        assert get_edges(handle, sources, targets, data, ctypes.byref(count)) == 0
        return sum(
            int(data[i].from_port) == 1 and int(data[i].type) == 1
            for i in range(count.value)
        )

    # P1-4: Producer -> FusedActNvfp4Kernel(use_pdl) -> PDL consumer FusedActNvfp4Kernel(use_pdl)
    # Verify both captured programmatic graph edges and 0-ULP output parity vs use_pdl=False.
    mc, ic = 8, 2048
    src = torch.randn((mc, 2 * ic), dtype=torch.bfloat16, device=device, generator=g)
    mid = torch.empty_like(src)
    gs = torch.tensor([1.5], dtype=torch.float32, device=device)
    outs: dict[bool, tuple[torch.Tensor, ...]] = {}
    edge_counts: dict[bool, int] = {}
    for pdl in (False, True):
        act_mid = torch.empty((mc, ic), dtype=torch.bfloat16, device=device)
        fp4_1 = torch.empty((mc, ic // 2), dtype=torch.uint8, device=device)
        sf_1 = torch.empty(
            fused_act_nvfp4_scale_shape(mc, ic), dtype=torch.uint8, device=device
        )
        fp4_2 = torch.empty((mc, ic // 2), dtype=torch.uint8, device=device)
        sf_2 = torch.empty(
            fused_act_nvfp4_scale_shape(mc, ic), dtype=torch.uint8, device=device
        )
        bundle_1 = compile_fused_act_nvfp4(
            max_m=mc,
            intermediate_size=ic,
            activation="silu_and_mul",
            emit_act=True,
            use_pdl=pdl,
            device_ordinal=device.index,
        )
        bundle_2 = compile_fused_act_nvfp4(
            max_m=mc,
            intermediate_size=ic,
            activation="relu2",
            use_pdl=pdl,
            device_ordinal=device.index,
        )
        stream = torch.cuda.Stream(device=device)
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.stream(stream):
            torch.mul(src, 1.25, out=mid)
            launch_fused_act_nvfp4(
                x=mid,
                fp4_out=fp4_1,
                scale_out=sf_1,
                activation="silu_and_mul",
                global_scale=gs,
                act_out=act_mid,
                use_pdl=pdl,
                compiled=bundle_1,
            )
            launch_fused_act_nvfp4(
                x=act_mid,
                fp4_out=fp4_2,
                scale_out=sf_2,
                activation="relu2",
                global_scale=gs,
                use_pdl=pdl,
                compiled=bundle_2,
            )
            with torch.cuda.graph(graph, stream=stream):
                torch.mul(src, 1.25, out=mid)
                launch_fused_act_nvfp4(
                    x=mid,
                    fp4_out=fp4_1,
                    scale_out=sf_1,
                    activation="silu_and_mul",
                    global_scale=gs,
                    act_out=act_mid,
                    use_pdl=pdl,
                    compiled=bundle_1,
                )
                launch_fused_act_nvfp4(
                    x=act_mid,
                    fp4_out=fp4_2,
                    scale_out=sf_2,
                    activation="relu2",
                    global_scale=gs,
                    use_pdl=pdl,
                    compiled=bundle_2,
                )
            graph.instantiate()
            edge_counts[pdl] = _programmatic_edges(graph)
            mid.zero_()
            act_mid.zero_()
            fp4_1.zero_()
            sf_1.fill_(0xFF)
            fp4_2.zero_()
            sf_2.fill_(0xFF)
            graph.replay()
        stream.synchronize()
        outs[pdl] = (fp4_1, sf_1, act_mid, fp4_2, sf_2)
    assert edge_counts[False] == 0
    assert edge_counts[True] >= 2
    for idx in range(len(outs[True])):
        assert torch.equal(outs[True][idx], outs[False][idx])


def test_no_cross_group_moe_imports_cpu() -> None:
    """Quantization kernel and benchmark must not import from b12x.moe.*."""
    import ast
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[4]
    targets = (
        repo_root
        / "flashinfer/experimental/b12x/quantization/nvfp4/_fused_act_nvfp4.py",
        repo_root / "benchmarks/experimental/b12x/bench_fused_act_nvfp4.py",
    )
    offenders: list[str] = []
    for path in targets:
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
                "b12x.moe"
            ):
                offenders.append(f"{path.name}:{node.lineno}:{node.module}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("b12x.moe"):
                        offenders.append(f"{path.name}:{node.lineno}:{alias.name}")
    assert offenders == [], f"Unexpected cross-group imports: {offenders}"


def test_program_cache_registered_lock_attach_and_eviction_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _KERNEL_CACHE/_EXEC_CACHE lifecycle: program_keys, load_programs, evict_planning_artifacts, evict_unretained."""
    import weakref

    from b12x._lib import program_cache
    from b12x._lib.compile_plan import (
        CompiledCuTeProgram,
        DeferredCuTeKernel,
        ProgramKey,
        evict_planning_artifacts,
        load_programs,
        program_keys,
    )
    from b12x._lib.program_cache import evict_unretained, program_cache_snapshot

    prog_key = ProgramKey("cute", "fused_act_nvfp4_eviction_sentinel", "test")
    compiled_prog = CompiledCuTeProgram(lambda *a, **k: None, prog_key)

    bundle = mod._FusedActNvfp4Bundle(
        (compiled_prog,),
        max_m=16,
        intermediate_size=256,
        activation="silu_and_mul",
        w13_layout="w31",
        scale_layout="swizzled_128x4",
        emit_act=False,
        dynamic_global_scale=False,
        per_row_global_scale=False,
        fast_math=False,
        use_pdl=True,
        device_ordinal=99,
    )
    assert program_keys(bundle) == (prog_key,)
    assert bundle.programs == (compiled_prog,)
    assert load_programs(bundle) is bundle

    restored = mod._restore_fused_act_nvfp4_bundle(
        (compiled_prog,),
        bundle.__reduce_ex__(pickle.HIGHEST_PROTOCOL)[1][1],
    )
    assert program_keys(restored) == (prog_key,)
    assert load_programs(restored) is restored

    sentinel_key = ("sentinel", 99)
    scoped_entries = [
        entry
        for entry in program_cache._MAPPING_CACHES
        if entry[0] is mod._EXEC_CACHE or entry[0] is mod._KERNEL_CACHE
    ]
    assert len(scoped_entries) == 2
    with mod._CACHE_LOCK:
        saved_exec = dict(mod._EXEC_CACHE)
        saved_kernel = dict(mod._KERNEL_CACHE)
        mod._EXEC_CACHE.clear()
        mod._KERNEL_CACHE.clear()
        mod._EXEC_CACHE[sentinel_key] = compiled_prog
        mod._KERNEL_CACHE[sentinel_key] = bundle
    monkeypatch.setattr(program_cache, "_CACHES", weakref.WeakSet())
    monkeypatch.setattr(program_cache, "_MAPPING_CACHES", scoped_entries)
    try:
        snap = program_cache_snapshot()
        assert id(mod._EXEC_CACHE) in snap
        assert id(mod._KERNEL_CACHE) in snap
        assert sentinel_key in snap[id(mod._EXEC_CACHE)][1]
        assert sentinel_key in snap[id(mod._KERNEL_CACHE)][1]
        removed = evict_unretained(frozenset())
        assert removed == 2
        with mod._CACHE_LOCK:
            assert sentinel_key not in mod._EXEC_CACHE
            assert sentinel_key not in mod._KERNEL_CACHE
    finally:
        with mod._CACHE_LOCK:
            mod._EXEC_CACHE.clear()
            mod._EXEC_CACHE.update(saved_exec)
            mod._KERNEL_CACHE.clear()
            mod._KERNEL_CACHE.update(saved_kernel)

    # Verify evict_planning_artifacts drops uncompiled DeferredCuTeKernel entries cleanly.
    deferred_key = ProgramKey("cute", "fused_act_nvfp4_deferred_sentinel", "test")
    deferred = DeferredCuTeKernel(deferred_key, lambda: compiled_prog)
    deferred_bundle = mod._FusedActNvfp4Bundle(
        (deferred,),
        max_m=16,
        intermediate_size=256,
        activation="silu_and_mul",
        w13_layout="w31",
        scale_layout="swizzled_128x4",
        emit_act=False,
        dynamic_global_scale=False,
        per_row_global_scale=False,
        fast_math=False,
        use_pdl=True,
        device_ordinal=98,
    )
    with mod._CACHE_LOCK:
        mod._EXEC_CACHE[sentinel_key] = deferred
        mod._KERNEL_CACHE[sentinel_key] = deferred_bundle
    try:
        removed_plan = evict_planning_artifacts([deferred_key])
        assert removed_plan >= 2
        with mod._CACHE_LOCK:
            assert sentinel_key not in mod._EXEC_CACHE
            assert sentinel_key not in mod._KERNEL_CACHE
    finally:
        with mod._CACHE_LOCK:
            mod._EXEC_CACHE.pop(sentinel_key, None)
            mod._KERNEL_CACHE.pop(sentinel_key, None)


def test_w13_layout_matches_b12x_activations_convention_cpu() -> None:
    """Verify w13/w31/up_gate/gate_up semantics match b12x.moe._shared.kernels.activations."""
    from b12x.moe._shared.kernels.activations import normalize_w13_layout

    for raw, expected_gate_first in (
        ("w31", True),
        ("gate_up", True),
        ("GATE_UP", True),
        ("w13", False),
        ("up_gate", False),
        ("UP_GATE", False),
    ):
        k = FusedActNvfp4Kernel(
            intermediate_size=256, activation="silu_and_mul", w13_layout=raw
        )
        assert k.w13_layout == normalize_w13_layout(raw)
        assert k.gate_first is expected_gate_first


def test_is_supported_delegates_to_default_is_supported_cpu() -> None:
    """Verify is_supported() delegates to b12x._lib.gating.default_is_supported and rejects bool."""
    assert is_supported(True) is False
    assert is_supported(False) is False
    with patch.object(mod, "default_is_supported", return_value=True) as mock_fn:
        assert is_supported(0) is True
        mock_fn.assert_called_once_with(device=0)
    with patch.object(mod, "default_is_supported", return_value=False) as mock_fn:
        assert is_supported() is False
        mock_fn.assert_called_once_with(device=None)


def test_compile_resolves_stream_inside_device_context_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify compile_fused_act_nvfp4 resolves current_cuda_stream() inside torch.cuda.device(ordinal)."""
    from contextlib import contextmanager

    active_devices: list[int | None] = []
    seen_device_during_stream: list[int | None] = []

    @contextmanager
    def _fake_device(ordinal: int):
        active_devices.append(ordinal)
        try:
            yield
        finally:
            active_devices.pop()

    def _fake_current_stream():
        seen_device_during_stream.append(active_devices[-1] if active_devices else None)
        return "fake-stream-dev1"

    def _fake_b12x_compile(*args, **kwargs):
        assert args[-1] == "fake-stream-dev1"
        return lambda *a, **k: None

    with mod._CACHE_LOCK:
        saved_exec = dict(mod._EXEC_CACHE)
        saved_kernel = dict(mod._KERNEL_CACHE)
        mod._EXEC_CACHE.clear()
        mod._KERNEL_CACHE.clear()
    try:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "device", _fake_device)
        monkeypatch.setattr(mod, "current_cuda_stream", _fake_current_stream)
        monkeypatch.setattr(mod, "b12x_compile", _fake_b12x_compile)
        compile_fused_act_nvfp4(
            max_m=16,
            intermediate_size=128,
            activation="silu_and_mul",
            device_ordinal=1,
        )
        assert seen_device_during_stream == [1]
    finally:
        with mod._CACHE_LOCK:
            mod._EXEC_CACHE.clear()
            mod._EXEC_CACHE.update(saved_exec)
            mod._KERNEL_CACHE.clear()
            mod._KERNEL_CACHE.update(saved_kernel)


def test_offline_sm120_compile_exec_reuse_and_retention_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify offline SM120 CuTe compilation, dynamic-grid _EXEC_CACHE reuse, and program retention."""
    from cutlass.cutlass_dsl import CuTeDSL

    from b12x._lib import compiler
    from b12x._lib.compile_options import clear_options_cache
    from b12x._lib.compile_plan import program_keys, retain_compiled_programs

    dsl_envar = CuTeDSL._get_dsl().envar
    monkeypatch.setattr(dsl_envar, "arch", "sm_120a")
    monkeypatch.setattr(compiler, "_OFFLINE_CUTE_NO_JIT", True)
    clear_options_cache()

    with mod._CACHE_LOCK:
        saved_exec = dict(mod._EXEC_CACHE)
        saved_kernel = dict(mod._KERNEL_CACHE)
        mod._EXEC_CACHE.clear()
        mod._KERNEL_CACHE.clear()
    try:
        with retain_compiled_programs() as retained_cold:
            b_m1 = compile_fused_act_nvfp4(
                max_m=1,
                intermediate_size=128,
                activation="silu_and_mul",
                w13_layout="w31",
                emit_act=True,
                dynamic_global_scale=False,
                fast_math=False,
                use_pdl=True,
                device_ordinal=0,
            )
        keys = program_keys(b_m1)
        assert len(keys) == 1
        assert keys[0] in program_keys(tuple(retained_cold.owners.values()))

        # Distinct max_m=4096 hits _EXEC_CACHE under kernel_resolution_guard (zero recompile!)
        with retain_compiled_programs() as retained_exec:
            with kernel_resolution_guard("warm_exec_reuse"):
                b_m4096 = compile_fused_act_nvfp4(
                    max_m=4096,
                    intermediate_size=128,
                    activation="silu_and_mul",
                    w13_layout="gate_up",
                    emit_act=True,
                    dynamic_global_scale=False,
                    fast_math=False,
                    use_pdl=True,
                    device_ordinal=0,
                )
        assert b_m4096 is not b_m1
        assert b_m4096._kernels == b_m1._kernels
        assert keys[0] in program_keys(tuple(retained_exec.owners.values()))

        # Dynamic global_scale (exercises cute.arch.shuffle_sync_bfly + SmemAllocator) compiles cleanly.
        b_dyn = compile_fused_act_nvfp4(
            max_m=16,
            intermediate_size=128,
            activation="gelu_and_mul",
            w13_layout="w13",
            emit_act=True,
            dynamic_global_scale=True,
            fast_math=False,
            use_pdl=True,
            device_ordinal=0,
        )
        assert len(program_keys(b_dyn)) == 1
    finally:
        with mod._CACHE_LOCK:
            mod._EXEC_CACHE.clear()
            mod._EXEC_CACHE.update(saved_exec)
            mod._KERNEL_CACHE.clear()
            mod._KERNEL_CACHE.update(saved_kernel)
        clear_options_cache()


def _captured_graph_kernel_grid_dims_x(graph: torch.cuda.CUDAGraph) -> list[int]:
    """Inspect CUDA graph kernel node gridDim.x values via cuda.bindings.driver."""
    import cuda.bindings.driver as cuda

    raw_graph = graph.raw_cuda_graph()
    cu_graph = cuda.CUgraph(raw_graph)
    err, nodes, num_nodes = cuda.cuGraphGetNodes(cu_graph, 0)
    assert err == cuda.CUresult.CUDA_SUCCESS
    if num_nodes == 0:
        return []
    err, nodes, _ = cuda.cuGraphGetNodes(cu_graph, num_nodes)
    assert err == cuda.CUresult.CUDA_SUCCESS
    grids_x: list[int] = []
    for node in nodes:
        err, node_type = cuda.cuGraphNodeGetType(node)
        assert err == cuda.CUresult.CUDA_SUCCESS
        if node_type == cuda.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL:
            err, params = cuda.cuGraphKernelNodeGetParams(node)
            assert err == cuda.CUresult.CUDA_SUCCESS
            grids_x.append(int(params.gridDimX))
    return grids_x


@pytest.mark.parametrize(
    "scale_layout,expected_grid_x",
    [
        ("swizzled_128x4", 128),
        ("linear", 1),
    ],
)
def test_fused_act_nvfp4_dynamic_grid_max_m_4096_m1_gpu(
    scale_layout: str, expected_grid_x: int
) -> None:
    """Launching m=1 against a max_m=4096 bundle must dispatch dynamic grid_x, not 4096."""
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    m, inter = 1, 2048
    g = torch.Generator(device=device).manual_seed(777 + expected_grid_x)
    x = torch.randn((m, 2 * inter), dtype=torch.bfloat16, device=device, generator=g)
    gs = torch.tensor([1.5], dtype=torch.float32, device=device)
    fp4_out = torch.empty((m, inter // 2), dtype=torch.uint8, device=device)
    sf_out = torch.full(
        fused_act_nvfp4_scale_shape(m, inter, scale_layout=scale_layout),
        0xCC,
        dtype=torch.uint8,
        device=device,
    )

    bundle = compile_fused_act_nvfp4(
        max_m=4096,
        intermediate_size=inter,
        activation="silu_and_mul",
        w13_layout="w31",
        scale_layout=scale_layout,
        device_ordinal=device.index,
    )
    stream = torch.cuda.Stream(device=device)
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.stream(stream):
        launch_fused_act_nvfp4(
            x=x,
            fp4_out=fp4_out,
            scale_out=sf_out,
            activation="silu_and_mul",
            w13_layout="w31",
            global_scale=gs,
            scale_layout=scale_layout,
            compiled=bundle,
        )
        with kernel_resolution_guard("dynamic_grid_m1_capture"):
            with torch.cuda.graph(graph, stream=stream):
                launch_fused_act_nvfp4(
                    x=x,
                    fp4_out=fp4_out,
                    scale_out=sf_out,
                    activation="silu_and_mul",
                    w13_layout="w31",
                    global_scale=gs,
                    scale_layout=scale_layout,
                    compiled=bundle,
                )
        fp4_out.zero_()
        sf_out.fill_(0xAA)
        graph.replay()
    stream.synchronize()

    grids_x = _captured_graph_kernel_grid_dims_x(graph)
    assert grids_x == [expected_grid_x], (
        f"Expected gridDimX={[expected_grid_x]}, got {grids_x}"
    )

    _, _, ref_fp4, ref_sf = _ref_fused_act_nvfp4(
        x=x,
        activation="silu_and_mul",
        w13_layout="w31",
        global_scale=gs,
        scale_layout=scale_layout,
    )
    dq_got = _dequant_nvfp4_rows(
        fp4_out, sf_out, m=m, inter=inter, scale_layout=scale_layout
    )
    dq_ref = _dequant_nvfp4_rows(
        ref_fp4, ref_sf, m=m, inter=inter, scale_layout=scale_layout
    )
    cos = float(
        torch.nn.functional.cosine_similarity(
            dq_got.reshape(1, -1), dq_ref.reshape(1, -1)
        ).item()
    )
    assert cos >= 0.9995, f"dynamic grid m=1 {scale_layout}: cos={cos:.6f}"
    assert float((fp4_out == ref_fp4).float().mean().item()) >= 0.995
    assert float((sf_out == ref_sf).float().mean().item()) >= 0.95
