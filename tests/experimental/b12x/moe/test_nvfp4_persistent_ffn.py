"""CPU contract and SM120 GPU parity tests for single-launch persistent NVFP4 MoE FFN."""

from __future__ import annotations

import copy
import pickle
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from b12x._lib.intrinsics.reference import swizzle_block_scale
from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.moe._shared.kernels import nvfp4_persistent_ffn as mod
from b12x.moe._shared.kernels.nvfp4_decode_tc import (
    compile_nvfp4_decode_tc,
    launch_nvfp4_decode_tc,
    nvfp4_decode_tc_scratch_nbytes,
)
from b12x.moe._shared.kernels.nvfp4_persistent_ffn import (
    NVFP4_PERSISTENT_FFN_BARRIER_BYTES,
    NVFP4_PERSISTENT_FFN_MAX_M,
    NVFP4_PERSISTENT_FFN_THREADS,
    Nvfp4PersistentFfnKernel,
    _Nvfp4PersistentFfnBundle,
    compile_nvfp4_persistent_ffn,
    launch_nvfp4_persistent_ffn,
    nvfp4_persistent_ffn_alloc_scratch,
    nvfp4_persistent_ffn_init_scratch,
    nvfp4_persistent_ffn_scratch_layout,
    nvfp4_persistent_ffn_scratch_nbytes,
    nvfp4_persistent_ffn_supported,
)
from ..conftest import require_b12x


# ---------------------------------------------------------------------------
# Independent Pure-PyTorch NVFP4 Pipeline Oracle (models 16-elem FP4+UE4M3 quant)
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
_E2M1_MAX = 6.0
_E4M3_MAX = 448.0


def _quantize_dequant_nvfp4_vec(x_f32: torch.Tensor, gs: float) -> torch.Tensor:
    """Model 16-element NVFP4 E2M1 + UE4M3 block quantization with global scale ``gs``.

    Matches ``quantize_block_fp4``: emits ``nibble * quantized_scale ~= x * gs``,
    so multiplying the resulting dot product by ``w_alpha`` yields the exact
    NVFP4 block-scaled tensor-core product.
    """
    orig_shape = x_f32.shape
    blocks = x_f32.reshape(-1, 16)
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    sf_f32 = (amax * float(gs) / _E2M1_MAX).clamp(max=_E4M3_MAX)
    sf_q = sf_f32.to(torch.float8_e4m3fn).to(torch.float32)

    if float(gs) == 0.0:
        return torch.zeros_like(x_f32)
    inv_scale = torch.where(sf_q > 0.0, float(gs) / sf_q, torch.zeros_like(sf_q))
    scaled = blocks * inv_scale
    sign = torch.where(scaled < 0.0, -1.0, 1.0)
    mag = scaled.abs()
    # Exact IEEE round-to-nearest-even (RNE) E2M1 magnitude thresholds:
    # 0.0(even), 0.5(odd), 1.0(even), 1.5(odd), 2.0(even), 3.0(odd), 4.0(even), 6.0(odd)
    q_mag = torch.zeros_like(mag)
    q_mag = torch.where(mag > 0.25, torch.full_like(mag, 0.5), q_mag)
    q_mag = torch.where(mag >= 0.75, torch.full_like(mag, 1.0), q_mag)
    q_mag = torch.where(mag > 1.25, torch.full_like(mag, 1.5), q_mag)
    q_mag = torch.where(mag >= 1.75, torch.full_like(mag, 2.0), q_mag)
    q_mag = torch.where(mag > 2.5, torch.full_like(mag, 3.0), q_mag)
    q_mag = torch.where(mag >= 3.5, torch.full_like(mag, 4.0), q_mag)
    q_mag = torch.where(mag > 5.0, torch.full_like(mag, 6.0), q_mag)
    q_val = sign * q_mag
    return (q_val * sf_q).reshape(orig_shape)


def _dequant_nvfp4_matrix(
    w_fp4: torch.Tensor,
    w_sf_swizzled: torch.Tensor,
    rows: int,
    cols: int,
) -> torch.Tensor:
    """Dequantize [E, rows, cols//2] NVFP4 + swizzled UE4M3 scales -> [E, rows, cols] FP32."""
    e = int(w_fp4.shape[0])
    device = w_fp4.device
    lut = torch.tensor(_E2M1_LUT, dtype=torch.float32, device=device)
    packed = w_fp4.view(torch.uint8).reshape(e, rows, cols // 2)
    lo = lut[(packed & 0x0F).to(torch.int64)]
    hi = lut[((packed >> 4) & 0x0F).to(torch.int64)]
    vals = torch.stack((lo, hi), dim=-1).reshape(e, rows, cols)

    sf_cols = cols // 16
    logical_u8 = (
        w_sf_swizzled.view(torch.uint8)
        .reshape(e, rows // 128, sf_cols // 4, 32, 4, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .contiguous()
        .reshape(e, rows, sf_cols)
    )
    sf_f32 = logical_u8.view(torch.float8_e4m3fn).to(torch.float32)
    return vals * sf_f32.repeat_interleave(16, dim=-1)


def _make_nvfp4_weights(
    *,
    num_experts: int,
    k: int,
    inter: int,
    activation: str,
    device: torch.device,
    seed: int = 1234,
) -> dict[str, torch.Tensor]:
    """Build deterministic NVFP4 expert weights, scales, and global factors."""
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    w1_rows = inter if activation == "relu2" else 2 * inter

    w1_fp4 = torch.randint(
        0,
        256,
        (num_experts, w1_rows, k // 2),
        dtype=torch.uint8,
        device=device,
        generator=g,
    )
    w2_fp4 = torch.randint(
        0,
        256,
        (num_experts, k, inter // 2),
        dtype=torch.uint8,
        device=device,
        generator=g,
    )

    w1_s_lin = (
        torch.empty((num_experts, w1_rows, k // 16), dtype=torch.float32, device=device)
        .uniform_(0.25, 1.5, generator=g)
        .to(torch.float8_e4m3fn)
    )
    w2_s_lin = (
        torch.empty((num_experts, k, inter // 16), dtype=torch.float32, device=device)
        .uniform_(0.25, 1.5, generator=g)
        .to(torch.float8_e4m3fn)
    )
    w1_s = swizzle_block_scale(w1_s_lin).contiguous()
    w2_s = swizzle_block_scale(w2_s_lin).contiguous()

    inv_sqrt_k = 1.0 / (k**0.5)
    inv_sqrt_i = 1.0 / (inter**0.5)
    a1_gs = torch.empty((num_experts,), dtype=torch.float32, device=device).uniform_(
        0.75, 1.5, generator=g
    )
    a2_gs = torch.empty((num_experts,), dtype=torch.float32, device=device).uniform_(
        0.75, 1.5, generator=g
    )
    w1_alpha = torch.empty((num_experts,), dtype=torch.float32, device=device).uniform_(
        0.5 * inv_sqrt_k, 1.2 * inv_sqrt_k, generator=g
    )
    w2_alpha = torch.empty((num_experts,), dtype=torch.float32, device=device).uniform_(
        0.5 * inv_sqrt_i, 1.2 * inv_sqrt_i, generator=g
    )
    return {
        "w1_fp4": w1_fp4,
        "w1_s": w1_s,
        "w2_fp4": w2_fp4,
        "w2_s": w2_s,
        "w1_alpha": w1_alpha,
        "w2_alpha": w2_alpha,
        "a1_gs": a1_gs,
        "a2_gs": a2_gs,
    }


def _ref_nvfp4_moe_quantized(
    *,
    a: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w1_fp4: torch.Tensor,
    w1_s: torch.Tensor,
    w2_fp4: torch.Tensor,
    w2_s: torch.Tensor,
    w1_alpha: torch.Tensor,
    w2_alpha: torch.Tensor,
    a1_gs: torch.Tensor,
    a2_gs: torch.Tensor,
    inter: int,
    activation: str = "silu",
    w13_layout: str = "w13",
    swiglu_alpha: float | None = None,
    swiglu_beta: float | None = None,
    swiglu_limit: float | None = None,
    swiglu_clamp_after_silu: bool = False,
) -> torch.Tensor:
    """Independent pure-PyTorch NVFP4-quantized MoE oracle (Phase 1 + FC1 + Phase 2 + FC2)."""
    m, k = int(a.shape[0]), int(a.shape[1])
    num_experts = int(w1_fp4.shape[0])
    w1_rows = inter if activation == "relu2" else 2 * inter
    w1_f32 = _dequant_nvfp4_matrix(w1_fp4, w1_s, w1_rows, k)
    w2_f32 = _dequant_nvfp4_matrix(w2_fp4, w2_s, k, inter)
    x_f32 = a.to(torch.float32)
    out = torch.zeros((m, k), dtype=torch.bfloat16, device=a.device)

    for tok in range(m):
        for r in range(int(topk_ids.shape[1])):
            eid = int(topk_ids[tok, r].item())
            wt = float(topk_weights[tok, r].item())
            if eid < 0 or eid >= num_experts or wt == 0.0:
                continue
            a1 = float(a1_gs[eid if a1_gs.numel() > 1 else 0].item())
            a2 = float(a2_gs[eid if a2_gs.numel() > 1 else 0].item())
            g1 = float(w1_alpha[eid].item())
            g2 = float(w2_alpha[eid].item())

            x_q = _quantize_dequant_nvfp4_vec(x_f32[tok], a1)
            proj = (x_q @ w1_f32[eid].T) * g1
            if activation == "relu2":
                act = F.relu(proj).square()
            elif activation == "swigluoai_uninterleave":
                up, gate = (
                    (proj[:inter], proj[inter:])
                    if w13_layout == "w13"
                    else (proj[inter:], proj[:inter])
                )
                a_v = 1.702 if swiglu_alpha is None else float(swiglu_alpha)
                b_v = 1.0 if swiglu_beta is None else float(swiglu_beta)
                lim = 7.0 if swiglu_limit is None else float(swiglu_limit)
                gate = gate.clamp(max=lim)
                up = up.clamp(min=-lim, max=lim)
                act = (gate * torch.sigmoid(a_v * gate)) * (up + b_v)
            else:
                up, gate = (
                    (proj[:inter], proj[inter:])
                    if w13_layout == "w13"
                    else (proj[inter:], proj[:inter])
                )
                eff_lim = (
                    None
                    if (swiglu_limit is None or float(swiglu_limit) >= 1.0e30)
                    else float(swiglu_limit)
                )
                if eff_lim is not None and not swiglu_clamp_after_silu:
                    gate = gate.clamp(max=eff_lim)
                    up = up.clamp(min=-eff_lim, max=eff_lim)
                silu_g = F.silu(gate)
                if eff_lim is not None and swiglu_clamp_after_silu:
                    silu_g = silu_g.clamp(max=eff_lim)
                    up = up.clamp(min=-eff_lim, max=eff_lim)
                act = silu_g * up
            act_bf16 = act.to(torch.bfloat16).to(torch.float32)
            inter_q = _quantize_dequant_nvfp4_vec(act_bf16, a2)
            contrib = ((inter_q @ w2_f32[eid].T) * (g2 * wt)).to(torch.bfloat16)
            out[tok] = (out[tok].to(torch.float32) + contrib.to(torch.float32)).to(
                torch.bfloat16
            )
    return out


def _assert_close_with_magnitude(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    min_cos: float = 0.999,
    rel_max_abs: float = 0.05,
    abs_floor: float = 0.03,
    label: str = "",
) -> None:
    assert torch.isfinite(actual).all(), f"{label}: non-finite values in output"
    a_f = actual.to(torch.float32).reshape(-1)
    e_f = expected.to(torch.float32).reshape(-1)
    ref_rms = float(e_f.pow(2).mean().sqrt().item())
    max_abs = float((a_f - e_f).abs().max().item())
    if ref_rms > 1.0e-6:
        cos = float(F.cosine_similarity(a_f.unsqueeze(0), e_f.unsqueeze(0)).item())
        assert cos >= min_cos, (
            f"{label}: cos={cos:.6f} < {min_cos} (max_abs={max_abs:.5f})"
        )
    ref_max = float(e_f.abs().max().item())
    # Include 2% of ref_max (~2.5 BF16 ULPs) so sparse CSF-exception outlier rows
    # never false-fail on a single BF16 rounding ULP when ref_max >> ref_rms.
    tol = max(rel_max_abs * ref_rms, 0.02 * ref_max, abs_floor)
    assert max_abs <= tol, (
        f"{label}: max_abs={max_abs:.5f} > tol={tol:.5f} "
        f"(ref_rms={ref_rms:.5f}, ref_max={ref_max:.5f})"
    )


# ---------------------------------------------------------------------------
# CPU Contract, Layout, Kernel Geometry, Bundle, Aliasing & Mocked-Dispatch Tests
# ---------------------------------------------------------------------------


def test_persistent_ffn_supported_contract_matrix() -> None:
    for m in (1, 2, 4, 8, 16):
        for k in (256, 512, 768, 2048, 3072, 4096, 16384):
            for inter in (128, 384, 512, 1536):
                assert nvfp4_persistent_ffn_supported(
                    m=m, k=k, inter=inter, top_k=8, num_experts=16, activation="silu"
                )
    assert nvfp4_persistent_ffn_supported(
        m=4,
        k=2048,
        inter=512,
        top_k=8,
        num_experts=16,
        activation="silu",
        w13_layout="w31",
        swiglu_limit=7.0,
        swiglu_clamp_after_silu=True,
    )
    assert nvfp4_persistent_ffn_supported(
        m=4,
        k=2048,
        inter=512,
        top_k=8,
        num_experts=16,
        activation="swigluoai_uninterleave",
        w13_layout="w31",
        swiglu_alpha=1.702,
        swiglu_beta=1.0,
        swiglu_limit=1.0e30,
    )
    assert nvfp4_persistent_ffn_supported(
        m=8,
        k=3072,
        inter=1536,
        top_k=6,
        num_experts=32,
        activation="relu2",
        w13_layout="w13",
    )

    assert not nvfp4_persistent_ffn_supported(m=0, k=2048, inter=512, top_k=8)
    assert not nvfp4_persistent_ffn_supported(
        m=NVFP4_PERSISTENT_FFN_MAX_M + 1, k=2048, inter=512, top_k=8
    )
    assert not nvfp4_persistent_ffn_supported(m=16, k=2048, inter=512, top_k=17)
    assert not nvfp4_persistent_ffn_supported(m=1, k=128, inter=512, top_k=8)
    assert not nvfp4_persistent_ffn_supported(m=1, k=384, inter=512, top_k=8)
    assert not nvfp4_persistent_ffn_supported(m=1, k=16640, inter=512, top_k=8)
    assert not nvfp4_persistent_ffn_supported(m=1, k=2048, inter=64, top_k=8)
    assert not nvfp4_persistent_ffn_supported(m=1, k=2048, inter=192, top_k=8)
    assert not nvfp4_persistent_ffn_supported(
        m=1, k=2048, inter=512, top_k=8, apply_router_weight_on_input=True
    )
    assert not nvfp4_persistent_ffn_supported(
        m=1, k=2048, inter=512, top_k=8, activation="gelu"
    )
    assert not nvfp4_persistent_ffn_supported(
        m=1, k=2048, inter=512, top_k=8, activation="relu2", w13_layout="w31"
    )
    assert not nvfp4_persistent_ffn_supported(
        m=1, k=2048, inter=512, top_k=8, activation="relu2", swiglu_limit=7.0
    )
    assert not nvfp4_persistent_ffn_supported(
        m=1,
        k=2048,
        inter=512,
        top_k=8,
        activation="relu2",
        swiglu_clamp_after_silu=True,
    )
    assert not nvfp4_persistent_ffn_supported(
        m=1,
        k=2048,
        inter=512,
        top_k=8,
        activation="swigluoai_uninterleave",
        swiglu_clamp_after_silu=True,
    )
    assert not nvfp4_persistent_ffn_supported(
        m=1,
        k=2048,
        inter=512,
        top_k=8,
        activation="silu",
        swiglu_clamp_after_silu=1,  # type: ignore[arg-type]
    )
    assert not nvfp4_persistent_ffn_supported(
        m=1,
        k=2048,
        inter=512,
        top_k=8,
        activation="silu",
        swiglu_limit=True,  # type: ignore[arg-type]
    )
    assert not nvfp4_persistent_ffn_supported(
        m=1, k=2048, inter=512, top_k=8, activation="silu", swiglu_limit=float("nan")
    )
    assert not nvfp4_persistent_ffn_supported(
        m=1,
        k=2048,
        inter=512,
        top_k=8,
        activation="swigluoai_uninterleave",
        swiglu_alpha=0.0,
    )


def test_persistent_ffn_activation_param_normalization() -> None:
    assert mod._normalize_persistent_ffn_activation_params(
        activation="silu", swiglu_limit=1.0e30
    ) == ("silu", 1.0, 0.0, None, False)
    assert mod._normalize_persistent_ffn_activation_params(
        activation="swigluoai_uninterleave", swiglu_limit=1.0e30
    ) == ("swigluoai_uninterleave", 1.702, 1.0, 1.0e30, False)
    assert mod._normalize_persistent_ffn_activation_params(
        activation="swigluoai_uninterleave"
    ) == ("swigluoai_uninterleave", 1.702, 1.0, 7.0, False)
    assert mod._normalize_persistent_ffn_activation_params(activation="relu2") == (
        "relu2",
        0.0,
        0.0,
        None,
        False,
    )


def test_oracle_e2m1_rne_midpoints() -> None:
    # With max_abs=6.0 and gs=1.0 -> sf_q=1.0 -> inv_scale=1.0 (exact unscaled E2M1 RNE)
    mids = torch.tensor(
        [
            0.25,
            0.75,
            1.25,
            1.75,
            2.5,
            3.5,
            5.0,
            6.0,
            -0.25,
            -0.75,
            -1.25,
            -1.75,
            -2.5,
            -3.5,
            -5.0,
            -6.0,
        ],
        dtype=torch.float32,
    )
    expected = torch.tensor(
        [
            0.0,
            1.0,
            1.0,
            2.0,
            2.0,
            4.0,
            4.0,
            6.0,
            -0.0,
            -1.0,
            -1.0,
            -2.0,
            -2.0,
            -4.0,
            -4.0,
            -6.0,
        ],
        dtype=torch.float32,
    )
    got = _quantize_dequant_nvfp4_vec(mids, 1.0)
    assert torch.equal(got, expected)


def test_persistent_ffn_scratch_layout_and_barrier_init() -> None:
    layout, total = nvfp4_persistent_ffn_scratch_layout(8, 2048, 512, 8)
    assert total == nvfp4_persistent_ffn_scratch_nbytes(8, 2048, 512, 8)
    assert layout["barrier"] == 0
    names = list(layout.keys())
    assert names == [
        "barrier",
        "u_expert",
        "u_slot",
        "u_count",
        "u_tok",
        "u_wt",
        "u_num",
        "a_fp4",
        "a_sf",
        "inter_fp4",
        "inter_sf",
    ]
    for off in layout.values():
        assert off % 256 == 0
    for prev, nxt in zip(names, names[1:], strict=False):
        assert layout[nxt] > layout[prev]
    assert total > layout["inter_sf"]

    dirty = torch.full((total,), 0xA5, dtype=torch.uint8)
    nvfp4_persistent_ffn_init_scratch(dirty)
    assert int(dirty[:NVFP4_PERSISTENT_FFN_BARRIER_BYTES].sum().item()) == 0
    assert int(dirty[NVFP4_PERSISTENT_FFN_BARRIER_BYTES].item()) == 0xA5

    alloc = nvfp4_persistent_ffn_alloc_scratch(4, 2048, 512, 8, device="cpu")
    assert alloc.nbytes == nvfp4_persistent_ffn_scratch_nbytes(4, 2048, 512, 8)
    assert int(alloc[:NVFP4_PERSISTENT_FFN_BARRIER_BYTES].sum().item()) == 0

    with pytest.raises(ValueError, match="at least"):
        nvfp4_persistent_ffn_init_scratch(torch.empty(128, dtype=torch.uint8))


def test_persistent_ffn_kernel_init_geometry_smem_and_csf() -> None:
    k_small = Nvfp4PersistentFfnKernel(
        m=1, k=256, inter=128, top_k=4, num_experts=8, grid_ctas=48
    )
    assert k_small.threads == NVFP4_PERSISTENT_FFN_THREADS
    assert k_small.active_fc1_warps == 1
    assert k_small.fc1_even_k_steps == 0
    assert k_small.full_v8_steps == 0
    assert k_small.tail_k64 == 2
    assert k_small.smem_bytes() == 1 * 256 * 4

    k_m3 = Nvfp4PersistentFfnKernel(
        m=8,
        k=3072,
        inter=1536,
        top_k=6,
        num_experts=32,
        grid_ctas=188,
        activation="swigluoai_uninterleave",
        csf_inline_scales=True,
    )
    assert k_m3.active_fc1_warps == 8
    assert k_m3.fc1_even_k_steps == 0
    assert k_m3.full_v8_steps == 6
    assert k_m3.tail_k64 == 0
    assert k_m3.smem_bytes() == 5 * 256 * 4 + 8 * 256 * 4 == 13312
    assert k_m3.csf13_rows == 2 * 1536
    assert k_m3.csf2_rows == 3072

    k_relu2 = Nvfp4PersistentFfnKernel(
        m=8,
        k=4096,
        inter=2048,
        top_k=6,
        num_experts=16,
        grid_ctas=188,
        activation="relu2",
        csf_inline_scales=True,
    )
    assert not k_relu2.is_gated
    assert k_relu2.w1_rows == 2048
    assert k_relu2.red_stride == 128
    assert k_relu2.fc1_even_k_steps == 2
    assert k_relu2.smem_bytes() == 5 * 256 * 4 + 8 * 128 * 4 == 9216
    assert k_relu2.csf13_rows == 2048
    assert k_relu2.csf2_rows == 4096

    with pytest.raises(ValueError, match="grid_ctas"):
        Nvfp4PersistentFfnKernel(
            m=1, k=2048, inter=512, top_k=8, num_experts=8, grid_ctas=0
        )


def test_persistent_ffn_bundle_pickle_aliasing_and_launch_validation() -> None:
    bundle = _Nvfp4PersistentFfnBundle(
        ("dummy_kernel",),
        max_m=4,
        k=2048,
        inter=512,
        top_k=8,
        num_experts=8,
        grid_ctas=48,
        activation="swigluoai_uninterleave",
        w13_layout="w31",
        ids_dtype=torch.int32,
        weights_dtype=torch.float32,
        per_expert_a1=True,
        per_expert_a2=False,
        swiglu_alpha=1.702,
        swiglu_beta=1.0,
        swiglu_limit=7.0,
        swiglu_clamp_after_silu=False,
        fast_math=True,
        use_slot_map=False,
        csf_inline_scales=False,
        use_pdl=True,
        device_ordinal=0,
    )
    for rt in (
        pickle.loads(pickle.dumps(bundle)),
        copy.copy(bundle),
        copy.deepcopy(bundle),
    ):
        assert tuple(rt) == ("dummy_kernel",)
        assert rt._metadata() == bundle._metadata()

    k, inter, top_k, num_experts = 2048, 512, 8, 8
    scratch = nvfp4_persistent_ffn_alloc_scratch(4, k, inter, top_k, device="cpu")
    a_t = torch.zeros((2, k), dtype=torch.bfloat16)
    base_kwargs = dict(
        a=a_t,
        topk_ids=torch.zeros((2, top_k), dtype=torch.int32),
        topk_weights=torch.ones((2, top_k), dtype=torch.float32),
        w1_base=torch.zeros((num_experts, 2 * inter, k // 2), dtype=torch.uint8),
        w1s_base=torch.zeros((num_experts, 2 * inter, k // 16), dtype=torch.uint8),
        w2_base=torch.zeros((num_experts, k, inter // 2), dtype=torch.uint8),
        w2s_base=torch.zeros((num_experts, k, inter // 16), dtype=torch.uint8),
        w1_alphas=torch.ones((num_experts,), dtype=torch.float32),
        w2_alphas=torch.ones((num_experts,), dtype=torch.float32),
        a1_gscale=torch.ones((num_experts,), dtype=torch.float32),
        a2_gscale=torch.ones((1,), dtype=torch.float32),
        scratch=scratch,
        output=torch.zeros((2, k), dtype=torch.bfloat16),
        num_experts=num_experts,
        inter=inter,
        activation="swigluoai_uninterleave",
        w13_layout="w31",
        fast_math=True,
        compiled=bundle,
    )

    with pytest.raises(ValueError, match="CUDA tensors"):
        launch_nvfp4_persistent_ffn(**base_kwargs)

    # Destructive aliasing checks (exact & partial overlap)
    with pytest.raises(ValueError, match="output must not overlap input a"):
        launch_nvfp4_persistent_ffn(**{**base_kwargs, "output": a_t})
    shared_ab = torch.zeros((3, k), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="output must not overlap input a"):
        launch_nvfp4_persistent_ffn(
            **{**base_kwargs, "a": shared_ab[:2], "output": shared_ab[1:3]}
        )
    out_in_scratch = scratch[: 2 * k * 2].view(torch.bfloat16).reshape(2, k)
    with pytest.raises(ValueError, match="output and scratch buffers must not overlap"):
        launch_nvfp4_persistent_ffn(**{**base_kwargs, "output": out_in_scratch})
    a_in_scratch = scratch[: 2 * k * 2].view(torch.bfloat16).reshape(2, k)
    with pytest.raises(ValueError, match="scratch must not overlap input a"):
        launch_nvfp4_persistent_ffn(**{**base_kwargs, "a": a_in_scratch})

    with pytest.raises(ValueError, match="activation="):
        launch_nvfp4_persistent_ffn(**{**base_kwargs, "activation": "silu"})
    with pytest.raises(ValueError, match="w13_layout="):
        launch_nvfp4_persistent_ffn(**{**base_kwargs, "w13_layout": "w13"})
    with pytest.raises(ValueError, match="activation parameters"):
        launch_nvfp4_persistent_ffn(**{**base_kwargs, "swiglu_limit": 5.0})
    with pytest.raises(ValueError, match="grid_ctas="):
        launch_nvfp4_persistent_ffn(**{**base_kwargs, "grid_ctas": 64})
    with pytest.raises(ValueError, match="fast_math="):
        launch_nvfp4_persistent_ffn(**{**base_kwargs, "fast_math": False})
    with pytest.raises(ValueError, match="csf_inline_scales="):
        launch_nvfp4_persistent_ffn(**{**base_kwargs, "csf_inline_scales": True})
    with pytest.raises(ValueError, match="max_tokens="):
        launch_nvfp4_persistent_ffn(**{**base_kwargs, "max_tokens": 8})

    scratch[:8].fill_(0x77)
    out0 = torch.empty((0, k), dtype=torch.bfloat16)
    res0 = launch_nvfp4_persistent_ffn(
        **{
            **base_kwargs,
            "a": torch.empty((0, k), dtype=torch.bfloat16),
            "topk_ids": torch.empty((0, top_k), dtype=torch.int32),
            "topk_weights": torch.empty((0, top_k), dtype=torch.float32),
            "output": out0,
        }
    )
    assert res0 is out0
    assert int(scratch[0].item()) == 0x77


def test_persistent_ffn_compile_key_isolation_and_mocked_launch() -> None:
    calls: list[tuple[Nvfp4PersistentFfnKernel, tuple, object]] = []

    def fake_compile(kernel, *args, compile_spec=None):
        calls.append((kernel, args, compile_spec))
        return ("compiled", compile_spec.hash_key)

    mod._COMPILED_CACHE.clear()
    try:
        with (
            patch.object(mod, "b12x_compile", side_effect=fake_compile),
            patch.object(mod, "current_cuda_stream", return_value=object()),
            patch.object(mod, "sm120_consumer_pdl_enabled", return_value=True),
            patch.object(mod, "get_active_sm_count", return_value=188),
            patch.object(mod, "require_min_compute_sms") as mock_req_sms,
        ):
            b_silu = compile_nvfp4_persistent_ffn(
                m=4, k=2048, inter=512, top_k=8, num_experts=16, device_ordinal=0
            )
            b_oai = compile_nvfp4_persistent_ffn(
                m=4,
                k=2048,
                inter=512,
                top_k=8,
                num_experts=16,
                activation="swigluoai_uninterleave",
                device_ordinal=0,
            )
            b_oai_hi = compile_nvfp4_persistent_ffn(
                m=4,
                k=2048,
                inter=512,
                top_k=8,
                num_experts=16,
                activation="swigluoai_uninterleave",
                swiglu_limit=1.0e30,
                device_ordinal=0,
            )
            b_relu2 = compile_nvfp4_persistent_ffn(
                m=4,
                k=2048,
                inter=512,
                top_k=8,
                num_experts=16,
                activation="relu2",
                device_ordinal=0,
            )
            b_csf = compile_nvfp4_persistent_ffn(
                m=4,
                k=2048,
                inter=512,
                top_k=8,
                num_experts=16,
                activation="relu2",
                csf_inline_scales=True,
                grid_ctas=48,
                device_ordinal=0,
            )
            assert (
                compile_nvfp4_persistent_ffn(
                    m=4, k=2048, inter=512, top_k=8, num_experts=16, device_ordinal=0
                )
                is b_silu
            )

        assert len(calls) == 5
        hash_keys = [spec.hash_key for _, _, spec in calls]
        assert len(set(hash_keys)) == 5
        assert all(
            spec.kernel_id == "moe.nvfp4_persistent_ffn.fused" for _, _, spec in calls
        )
        # 27 ptrs + 8 Int64 + 4 Int32 + 1 stream = 40 compile arguments
        assert all(len(args) == 40 for _, args, _ in calls)
        assert mock_req_sms.call_count == 6

        relu2_kernel, relu2_args, _ = calls[3]
        assert relu2_kernel.w1_rows == 512
        assert int(relu2_args[29]) == 512 * (2048 // 2)
        assert int(relu2_args[30]) == 512 * (2048 // 16)
        assert b_oai.swiglu_limit == 7.0
        assert b_oai_hi.swiglu_limit == 1.0e30
        assert b_relu2.activation == "relu2"
        assert b_csf.grid_ctas == 48
    finally:
        mod._COMPILED_CACHE.clear()


# ---------------------------------------------------------------------------
# SM120 GPU Parity, CSF, Slot-Map, Bounds, Multi-Grid & Graph Wraparound Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("m", [1, 2, 4, 8, 16])
@pytest.mark.parametrize(
    ("k", "inter"),
    [
        (256, 128),  # 1 active FC1 warp + tail_k64==2 (full_v8_steps==0)
        (512, 384),  # 2 active FC1 warps + full_v8_steps==1 + tail_k64==2
        (2048, 512),  # 8 active FC1 warps, even K steps
        (3072, 1536),  # 8 active FC1 warps, uneven K steps (12 % 8 != 0)
    ],
)
def test_persistent_ffn_silu_gpu_parity_vs_4launch_and_oracle(
    m: int, k: int, inter: int
) -> None:
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    num_experts = 12
    top_k = 4

    w = _make_nvfp4_weights(
        num_experts=num_experts,
        k=k,
        inter=inter,
        activation="silu",
        device=device,
        seed=100 + m + k,
    )
    g = torch.Generator(device=device)
    g.manual_seed(200 + m + inter)
    a = (
        torch.randn((m, k), dtype=torch.bfloat16, device=device, generator=g) * 0.4
    ).contiguous()
    topk_ids = torch.randint(
        0, num_experts, (m, top_k), dtype=torch.int32, device=device, generator=g
    )
    topk_weights = F.softmax(
        torch.randn((m, top_k), dtype=torch.float32, device=device, generator=g), dim=-1
    ).contiguous()

    scratch_p = nvfp4_persistent_ffn_alloc_scratch(m, k, inter, top_k, device=device)
    out_p = torch.full((m, k), float("nan"), dtype=torch.bfloat16, device=device)
    launch_nvfp4_persistent_ffn(
        a=a,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        w1_base=w["w1_fp4"],
        w1s_base=w["w1_s"],
        w2_base=w["w2_fp4"],
        w2s_base=w["w2_s"],
        w1_alphas=w["w1_alpha"],
        w2_alphas=w["w2_alpha"],
        a1_gscale=w["a1_gs"],
        a2_gscale=w["a2_gs"],
        scratch=scratch_p,
        output=out_p,
        num_experts=num_experts,
        inter=inter,
    )

    scratch_4 = torch.empty(
        nvfp4_decode_tc_scratch_nbytes(m, k, inter, top_k),
        dtype=torch.uint8,
        device=device,
    )
    out_4 = torch.empty((m, k), dtype=torch.bfloat16, device=device)
    launch_nvfp4_decode_tc(
        a=a,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        w1_base=w["w1_fp4"],
        w1s_base=w["w1_s"],
        w2_base=w["w2_fp4"],
        w2s_base=w["w2_s"],
        w1_alphas=w["w1_alpha"],
        w2_alphas=w["w2_alpha"],
        a1_gscale=w["a1_gs"],
        a2_gscale=w["a2_gs"],
        scratch=scratch_4,
        output=out_4,
        num_experts=num_experts,
        inter=inter,
    )

    out_ref = _ref_nvfp4_moe_quantized(
        a=a,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        w1_fp4=w["w1_fp4"],
        w1_s=w["w1_s"],
        w2_fp4=w["w2_fp4"],
        w2_s=w["w2_s"],
        w1_alpha=w["w1_alpha"],
        w2_alpha=w["w2_alpha"],
        a1_gs=w["a1_gs"],
        a2_gs=w["a2_gs"],
        inter=inter,
        activation="silu",
    )

    _assert_close_with_magnitude(
        out_p,
        out_4,
        min_cos=0.9999,
        rel_max_abs=0.02,
        abs_floor=0.02,
        label=f"persistent-vs-4launch(m={m},k={k},inter={inter})",
    )
    _assert_close_with_magnitude(
        out_p,
        out_ref,
        min_cos=0.998,
        rel_max_abs=0.08,
        abs_floor=0.04,
        label=f"persistent-vs-quant-oracle(m={m},k={k},inter={inter})",
    )


@pytest.mark.parametrize(
    (
        "activation",
        "w13_layout",
        "swiglu_alpha",
        "swiglu_beta",
        "swiglu_limit",
        "clamp_after",
    ),
    [
        ("silu", "w31", None, None, 7.0, False),
        ("silu", "w13", None, None, 4.0, True),
        ("swigluoai_uninterleave", "w13", None, None, None, False),
        ("swigluoai_uninterleave", "w31", 1.5, 0.5, 5.0, False),
        ("swigluoai_uninterleave", "w13", 1.702, 1.0, 1.0e30, False),
        ("relu2", "w13", None, None, None, False),
    ],
)
def test_persistent_ffn_activations_expanded_and_csf_exact_parity_gpu(
    activation: str,
    w13_layout: str,
    swiglu_alpha: float | None,
    swiglu_beta: float | None,
    swiglu_limit: float | None,
    clamp_after: bool,
) -> None:
    """Verify tight tolerance-based parity between expanded scales and inline CSF on identical logical weights + oracle.

    Uses inter=384 (csf2_col_groups=6, non-multiple of 4) to exercise cross-page
    FC2 CSF exception decoding as well as tail_k64==2.
    """
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    m, k, inter, top_k, num_experts = 4, 2048, 384, 6, 8
    w = _make_nvfp4_weights(
        num_experts=num_experts,
        k=k,
        inter=inter,
        activation=activation,
        device=device,
        seed=777,
    )
    w1_rows = inter if activation == "relu2" else 2 * inter

    from b12x._lib.quant._csf_prepare import prepare_csf_payload
    from b12x.loader._csf_source import upload_csf_planes
    from .test_nvfp4_csf import compress_fixture
    from .test_nvfp4_decode_tc import _inject_csf_exception_regimes

    w["w1_s"] = _inject_csf_exception_regimes(w["w1_s"], w1_rows, k // 16)
    w["w2_s"] = _inject_csf_exception_regimes(w["w2_s"], k, inter // 16)
    # Dampen alpha under injected 32..256 UE4M3 exception scales so ReLU^2/SiLU
    # stay well inside FP4 E4M3_MAX=448 and BF16 dynamic range.
    alpha_damp = 0.125 if activation == "relu2" else 0.25
    w["w1_alpha"] = w["w1_alpha"] * alpha_damp
    w["w2_alpha"] = w["w2_alpha"] * alpha_damp
    w1s_csf = prepare_csf_payload(
        upload_csf_planes(compress_fixture(w["w1_s"], w1_rows, k // 16).planes, device),
        destination=0,
        rotation=0,
    ).storage
    w2s_csf = prepare_csf_payload(
        upload_csf_planes(compress_fixture(w["w2_s"], k, inter // 16).planes, device),
        destination=0,
        rotation=0,
    ).storage

    g = torch.Generator(device=device)
    g.manual_seed(888)
    a = (
        torch.randn((m, k), dtype=torch.bfloat16, device=device, generator=g) * 0.45
    ).contiguous()
    topk_ids = torch.randint(
        0, num_experts, (m, top_k), dtype=torch.int32, device=device, generator=g
    )
    topk_weights = F.softmax(
        torch.randn((m, top_k), dtype=torch.float32, device=device, generator=g), dim=-1
    ).contiguous()

    scratch_exp = nvfp4_persistent_ffn_alloc_scratch(m, k, inter, top_k, device=device)
    scratch_csf = nvfp4_persistent_ffn_alloc_scratch(m, k, inter, top_k, device=device)
    out_exp = torch.empty((m, k), dtype=torch.bfloat16, device=device)
    out_csf = torch.empty((m, k), dtype=torch.bfloat16, device=device)

    common = dict(
        a=a,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        w1_base=w["w1_fp4"],
        w2_base=w["w2_fp4"],
        w1_alphas=w["w1_alpha"],
        w2_alphas=w["w2_alpha"],
        a1_gscale=w["a1_gs"],
        a2_gscale=w["a2_gs"],
        num_experts=num_experts,
        inter=inter,
        activation=activation,
        w13_layout=w13_layout,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
        swiglu_limit=swiglu_limit,
        swiglu_clamp_after_silu=clamp_after,
    )
    launch_nvfp4_persistent_ffn(
        **common,
        w1s_base=w["w1_s"],
        w2s_base=w["w2_s"],
        scratch=scratch_exp,
        output=out_exp,
        csf_inline_scales=False,
    )
    launch_nvfp4_persistent_ffn(
        **common,
        w1s_base=w1s_csf,
        w2s_base=w2s_csf,
        scratch=scratch_csf,
        output=out_csf,
        csf_inline_scales=True,
    )
    out_ref = _ref_nvfp4_moe_quantized(
        a=a,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        w1_fp4=w["w1_fp4"],
        w1_s=w["w1_s"],
        w2_fp4=w["w2_fp4"],
        w2_s=w["w2_s"],
        w1_alpha=w["w1_alpha"],
        w2_alpha=w["w2_alpha"],
        a1_gs=w["a1_gs"],
        a2_gs=w["a2_gs"],
        inter=inter,
        activation=activation,
        w13_layout=w13_layout,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
        swiglu_limit=swiglu_limit,
        swiglu_clamp_after_silu=clamp_after,
    )

    _assert_close_with_magnitude(
        out_csf,
        out_exp,
        min_cos=0.9999,
        rel_max_abs=0.02,
        abs_floor=0.02,
        label=f"csf-vs-expanded(act={activation},layout={w13_layout})",
    )
    _assert_close_with_magnitude(
        out_exp,
        out_ref,
        min_cos=0.998,
        rel_max_abs=0.08,
        abs_floor=0.04,
        label=f"expanded-vs-quant-oracle(act={activation},layout={w13_layout})",
    )


def test_persistent_ffn_w31_swap_and_fast_math_parity_gpu() -> None:
    """Verify physically swapped w31 weights match canonical w13 and fast_math=True matches."""
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    m, k, inter, top_k, num_experts = 4, 2048, 512, 4, 8
    w = _make_nvfp4_weights(
        num_experts=num_experts,
        k=k,
        inter=inter,
        activation="silu",
        device=device,
        seed=555,
    )
    w1_fp4_swapped = torch.cat(
        (w["w1_fp4"][:, inter:, :], w["w1_fp4"][:, :inter, :]), dim=1
    ).contiguous()
    logical_s = (
        w["w1_s"]
        .view(torch.uint8)
        .reshape(num_experts, (2 * inter) // 128, (k // 16) // 4, 32, 4, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .contiguous()
        .reshape(num_experts, 2 * inter, k // 16)
    )
    logical_s_swapped = torch.cat(
        (logical_s[:, inter:, :], logical_s[:, :inter, :]), dim=1
    ).contiguous()
    w1_s_swapped = swizzle_block_scale(logical_s_swapped).contiguous()

    g = torch.Generator(device=device)
    g.manual_seed(666)
    a = (
        torch.randn((m, k), dtype=torch.bfloat16, device=device, generator=g) * 0.4
    ).contiguous()
    topk_ids = torch.randint(
        0, num_experts, (m, top_k), dtype=torch.int32, device=device, generator=g
    )
    topk_weights = F.softmax(
        torch.randn((m, top_k), dtype=torch.float32, device=device, generator=g), dim=-1
    ).contiguous()

    scratch = nvfp4_persistent_ffn_alloc_scratch(m, k, inter, top_k, device=device)
    out_w13 = torch.empty((m, k), dtype=torch.bfloat16, device=device)
    out_w31 = torch.empty((m, k), dtype=torch.bfloat16, device=device)
    out_fast = torch.empty((m, k), dtype=torch.bfloat16, device=device)

    launch_nvfp4_persistent_ffn(
        a=a,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        w1_base=w["w1_fp4"],
        w1s_base=w["w1_s"],
        w2_base=w["w2_fp4"],
        w2s_base=w["w2_s"],
        w1_alphas=w["w1_alpha"],
        w2_alphas=w["w2_alpha"],
        a1_gscale=w["a1_gs"],
        a2_gscale=w["a2_gs"],
        scratch=scratch,
        output=out_w13,
        num_experts=num_experts,
        inter=inter,
        w13_layout="w13",
    )
    launch_nvfp4_persistent_ffn(
        a=a,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        w1_base=w1_fp4_swapped,
        w1s_base=w1_s_swapped,
        w2_base=w["w2_fp4"],
        w2s_base=w["w2_s"],
        w1_alphas=w["w1_alpha"],
        w2_alphas=w["w2_alpha"],
        a1_gscale=w["a1_gs"],
        a2_gscale=w["a2_gs"],
        scratch=scratch,
        output=out_w31,
        num_experts=num_experts,
        inter=inter,
        w13_layout="w31",
    )
    launch_nvfp4_persistent_ffn(
        a=a,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        w1_base=w["w1_fp4"],
        w1s_base=w["w1_s"],
        w2_base=w["w2_fp4"],
        w2s_base=w["w2_s"],
        w1_alphas=w["w1_alpha"],
        w2_alphas=w["w2_alpha"],
        a1_gscale=w["a1_gs"],
        a2_gscale=w["a2_gs"],
        scratch=scratch,
        output=out_fast,
        num_experts=num_experts,
        inter=inter,
        fast_math=True,
    )
    _assert_close_with_magnitude(
        out_w31,
        out_w13,
        min_cos=0.9999,
        rel_max_abs=0.02,
        abs_floor=0.02,
        label="w31-vs-w13",
    )
    _assert_close_with_magnitude(
        out_fast,
        out_w13,
        min_cos=0.999,
        rel_max_abs=0.05,
        abs_floor=0.03,
        label="fast-math",
    )


def test_persistent_ffn_slot_map_zero_active_oob_and_sub_capacity_gpu() -> None:
    """Verify non-identity slot-map + non-identity active_expert_ids, sub-capacity, zero-active, and OOB bounds."""
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    plan_m, k, inter, top_k, num_experts = 8, 2048, 512, 4, 10
    w = _make_nvfp4_weights(
        num_experts=num_experts,
        k=k,
        inter=inter,
        activation="silu",
        device=device,
        seed=303,
    )

    b_w1 = w["w1_fp4"][0].nbytes
    b_w1s = w["w1_s"][0].nbytes
    b_w2 = w["w2_fp4"][0].nbytes
    b_w2s = w["w2_s"][0].nbytes
    off_w1 = 0
    off_w1s = ((off_w1 + b_w1 + 255) // 256) * 256
    off_w2 = ((off_w1s + b_w1s + 255) // 256) * 256
    off_w2s = ((off_w2 + b_w2 + 255) // 256) * 256
    slab_bytes = ((off_w2s + b_w2s + 4095) // 4096) * 4096
    pool_slots = num_experts + 5
    pool = torch.zeros((pool_slots, slab_bytes), dtype=torch.uint8, device=device)

    # Non-identity active_expert_ids (loc -> eid) AND coprime slot permutation (gcd(2, 15) == 1)
    active_expert_ids = torch.tensor(
        [(num_experts - 1 - loc) for loc in range(num_experts)],
        dtype=torch.int32,
        device=device,
    )
    gather_src_slots = torch.tensor(
        [(loc * 2 + 1) % pool_slots for loc in range(num_experts)],
        dtype=torch.int32,
        device=device,
    )
    assert int(torch.unique(active_expert_ids).numel()) == num_experts
    assert int(torch.unique(gather_src_slots).numel()) == num_experts
    for loc in range(num_experts):
        eid = int(active_expert_ids[loc].item())
        s = int(gather_src_slots[loc].item())
        pool[s, off_w1 : off_w1 + b_w1].copy_(w["w1_fp4"][eid].reshape(-1))
        pool[s, off_w1s : off_w1s + b_w1s].copy_(
            w["w1_s"][eid].view(torch.uint8).reshape(-1)
        )
        pool[s, off_w2 : off_w2 + b_w2].copy_(w["w2_fp4"][eid].reshape(-1))
        pool[s, off_w2s : off_w2s + b_w2s].copy_(
            w["w2_s"][eid].view(torch.uint8).reshape(-1)
        )

    active_count = torch.tensor([num_experts], dtype=torch.int32, device=device)
    bundle = compile_nvfp4_persistent_ffn(
        m=plan_m,
        k=k,
        inter=inter,
        top_k=top_k,
        num_experts=num_experts,
        use_slot_map=True,
        device_ordinal=device.index,
    )
    scratch = nvfp4_persistent_ffn_alloc_scratch(plan_m, k, inter, top_k, device=device)

    rt_m = 3
    g = torch.Generator(device=device)
    g.manual_seed(404)
    a = (
        torch.randn((rt_m, k), dtype=torch.bfloat16, device=device, generator=g) * 0.4
    ).contiguous()
    local_ids = torch.randint(
        0, num_experts, (rt_m, top_k), dtype=torch.int32, device=device, generator=g
    )
    global_ids = active_expert_ids[local_ids.to(torch.int64)].contiguous()
    topk_weights = F.softmax(
        torch.randn((rt_m, top_k), dtype=torch.float32, device=device, generator=g),
        dim=-1,
    ).contiguous()
    out = torch.full((rt_m, k), 9.0, dtype=torch.bfloat16, device=device)

    launch_nvfp4_persistent_ffn(
        a=a,
        topk_ids=local_ids,
        topk_weights=topk_weights,
        w1_base=pool,
        w1s_base=pool,
        w2_base=pool,
        w2s_base=pool,
        w1_alphas=w["w1_alpha"],
        w2_alphas=w["w2_alpha"],
        a1_gscale=w["a1_gs"],
        a2_gscale=w["a2_gs"],
        scratch=scratch,
        output=out,
        num_experts=num_experts,
        inter=inter,
        off_w1=off_w1,
        off_w1s=off_w1s,
        off_w2=off_w2,
        off_w2s=off_w2s,
        w1_expert_stride=slab_bytes,
        w1s_expert_stride=slab_bytes,
        w2_expert_stride=slab_bytes,
        w2s_expert_stride=slab_bytes,
        active_count=active_count,
        active_expert_ids=active_expert_ids,
        gather_src_slots=gather_src_slots,
        compiled=bundle,
    )
    out_4 = torch.empty((rt_m, k), dtype=torch.bfloat16, device=device)
    scratch_4 = torch.empty(
        nvfp4_decode_tc_scratch_nbytes(plan_m, k, inter, top_k),
        dtype=torch.uint8,
        device=device,
    )
    launch_nvfp4_decode_tc(
        a=a,
        topk_ids=global_ids,
        topk_weights=topk_weights,
        w1_base=w["w1_fp4"],
        w1s_base=w["w1_s"],
        w2_base=w["w2_fp4"],
        w2s_base=w["w2_s"],
        w1_alphas=w["w1_alpha"],
        w2_alphas=w["w2_alpha"],
        a1_gscale=w["a1_gs"],
        a2_gscale=w["a2_gs"],
        scratch=scratch_4,
        output=out_4,
        num_experts=num_experts,
        inter=inter,
        max_tokens=plan_m,
    )
    _assert_close_with_magnitude(
        out,
        out_4,
        min_cos=0.9999,
        rel_max_abs=0.02,
        abs_floor=0.02,
        label="slot-map-non-identity-sub-cap",
    )

    # Zero active experts -> output MUST be zeroed cleanly
    active_count.zero_()
    out.fill_(7.0)
    launch_nvfp4_persistent_ffn(
        a=a,
        topk_ids=local_ids,
        topk_weights=topk_weights,
        w1_base=pool,
        w1s_base=pool,
        w2_base=pool,
        w2s_base=pool,
        w1_alphas=w["w1_alpha"],
        w2_alphas=w["w2_alpha"],
        a1_gscale=w["a1_gs"],
        a2_gscale=w["a2_gs"],
        scratch=scratch,
        output=out,
        num_experts=num_experts,
        inter=inter,
        off_w1=off_w1,
        off_w1s=off_w1s,
        off_w2=off_w2,
        off_w2s=off_w2s,
        w1_expert_stride=slab_bytes,
        w1s_expert_stride=slab_bytes,
        w2_expert_stride=slab_bytes,
        w2s_expert_stride=slab_bytes,
        active_count=active_count,
        active_expert_ids=active_expert_ids,
        gather_src_slots=gather_src_slots,
        compiled=bundle,
    )
    assert torch.equal(out, torch.zeros_like(out))

    # Device-side OOB bounds clamping: active_count > len, OOB eid, OOB slot -> zero OOB faults
    active_count.fill_(999)
    oob_eids = active_expert_ids.clone()
    oob_slots = gather_src_slots.clone()
    oob_eids[0] = num_experts + 5
    oob_slots[1] = pool_slots + 9
    oob_local_ids = torch.tensor(
        [[0, 1, num_experts + 3, -1], [0, 1, 2, 2], [1, 0, -2, 99]],
        dtype=torch.int32,
        device=device,
    )
    out.fill_(5.0)
    launch_nvfp4_persistent_ffn(
        a=a,
        topk_ids=oob_local_ids,
        topk_weights=topk_weights,
        w1_base=pool,
        w1s_base=pool,
        w2_base=pool,
        w2s_base=pool,
        w1_alphas=w["w1_alpha"],
        w2_alphas=w["w2_alpha"],
        a1_gscale=w["a1_gs"],
        a2_gscale=w["a2_gs"],
        scratch=scratch,
        output=out,
        num_experts=num_experts,
        inter=inter,
        off_w1=off_w1,
        off_w1s=off_w1s,
        off_w2=off_w2,
        off_w2s=off_w2s,
        w1_expert_stride=slab_bytes,
        w1s_expert_stride=slab_bytes,
        w2_expert_stride=slab_bytes,
        w2s_expert_stride=slab_bytes,
        active_count=active_count,
        active_expert_ids=oob_eids,
        gather_src_slots=oob_slots,
        compiled=bundle,
    )
    assert torch.equal(out[0], torch.zeros_like(out[0]))
    assert torch.equal(out[2], torch.zeros_like(out[2]))
    assert torch.isfinite(out[1]).all() and float(out[1].abs().max().item()) > 0.0


@pytest.mark.parametrize("grid_ctas", [1, 2, None])
def test_persistent_ffn_cuda_graph_multi_replay_and_epoch_wraparound_gpu(
    grid_ctas: int | None,
) -> None:
    """Test 1, 2, and full-SM persistent grids across 5 CUDA Graph replays + 0xFFFFFFFF epoch wraparound."""
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    m, k, inter, top_k, num_experts = 4, 2048, 512, 8, 16
    w = _make_nvfp4_weights(
        num_experts=num_experts,
        k=k,
        inter=inter,
        activation="silu",
        device=device,
        seed=909,
    )

    bundle = compile_nvfp4_persistent_ffn(
        m=m,
        k=k,
        inter=inter,
        top_k=top_k,
        num_experts=num_experts,
        grid_ctas=grid_ctas,
        device_ordinal=device.index,
    )
    bundle_4 = compile_nvfp4_decode_tc(
        m=m,
        k=k,
        inter=inter,
        top_k=top_k,
        num_experts=num_experts,
        device_ordinal=device.index,
    )
    scratch_p = nvfp4_persistent_ffn_alloc_scratch(m, k, inter, top_k, device=device)
    scratch_4 = torch.empty(
        nvfp4_decode_tc_scratch_nbytes(m, k, inter, top_k),
        dtype=torch.uint8,
        device=device,
    )

    a_buf = torch.zeros((m, k), dtype=torch.bfloat16, device=device)
    ids_buf = torch.zeros((m, top_k), dtype=torch.int32, device=device)
    wts_buf = torch.ones((m, top_k), dtype=torch.float32, device=device) / float(top_k)
    out_p = torch.empty((m, k), dtype=torch.bfloat16, device=device)
    out_4 = torch.empty((m, k), dtype=torch.bfloat16, device=device)

    launch_nvfp4_persistent_ffn(
        a=a_buf,
        topk_ids=ids_buf,
        topk_weights=wts_buf,
        w1_base=w["w1_fp4"],
        w1s_base=w["w1_s"],
        w2_base=w["w2_fp4"],
        w2s_base=w["w2_s"],
        w1_alphas=w["w1_alpha"],
        w2_alphas=w["w2_alpha"],
        a1_gscale=w["a1_gs"],
        a2_gscale=w["a2_gs"],
        scratch=scratch_p,
        output=out_p,
        num_experts=num_experts,
        inter=inter,
        compiled=bundle,
    )
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream(device=device)
    with kernel_resolution_guard():
        with torch.cuda.stream(stream):
            with torch.cuda.graph(graph, stream=stream):
                launch_nvfp4_persistent_ffn(
                    a=a_buf,
                    topk_ids=ids_buf,
                    topk_weights=wts_buf,
                    w1_base=w["w1_fp4"],
                    w1s_base=w["w1_s"],
                    w2_base=w["w2_fp4"],
                    w2s_base=w["w2_s"],
                    w1_alphas=w["w1_alpha"],
                    w2_alphas=w["w2_alpha"],
                    a1_gscale=w["a1_gs"],
                    a2_gscale=w["a2_gs"],
                    scratch=scratch_p,
                    output=out_p,
                    num_experts=num_experts,
                    inter=inter,
                    compiled=bundle,
                )
        torch.cuda.synchronize(device)
        # Re-seed epoch to 0xFFFFFFFE strictly after warmup & capture so replay 0 crosses 0xFFFFFFFF -> 0 wraparound.
        scratch_p[:4].view(torch.uint32).fill_(0)
        scratch_p[4:8].view(torch.uint32).fill_(0xFFFFFFFE)
        torch.cuda.synchronize(device)

        for step in range(5):
            g = torch.Generator(device=device)
            g.manual_seed(1000 + step)
            a_buf.copy_(
                torch.randn((m, k), dtype=torch.bfloat16, device=device, generator=g)
                * 0.4
            )
            ids_buf.copy_(
                torch.randint(
                    0,
                    num_experts,
                    (m, top_k),
                    dtype=torch.int32,
                    device=device,
                    generator=g,
                )
            )
            wts_buf.copy_(
                F.softmax(
                    torch.randn(
                        (m, top_k), dtype=torch.float32, device=device, generator=g
                    ),
                    dim=-1,
                )
            )
            out_p.fill_(float("nan"))
            graph.replay()
            launch_nvfp4_decode_tc(
                a=a_buf,
                topk_ids=ids_buf,
                topk_weights=wts_buf,
                w1_base=w["w1_fp4"],
                w1s_base=w["w1_s"],
                w2_base=w["w2_fp4"],
                w2s_base=w["w2_s"],
                w1_alphas=w["w1_alpha"],
                w2_alphas=w["w2_alpha"],
                a1_gscale=w["a1_gs"],
                a2_gscale=w["a2_gs"],
                scratch=scratch_4,
                output=out_4,
                num_experts=num_experts,
                inter=inter,
                compiled=bundle_4,
            )
            torch.cuda.synchronize(device)
            _assert_close_with_magnitude(
                out_p,
                out_4,
                min_cos=0.9999,
                rel_max_abs=0.02,
                abs_floor=0.02,
                label=f"cuda-graph-ctas={bundle.grid_ctas}-step-{step}",
            )

    hdr_count = int(scratch_p[:4].view(torch.uint32).item())
    hdr_epoch = int(scratch_p[4:8].view(torch.uint32).item())
    assert hdr_count == 0, f"expected barrier_count == 0 after replays, got {hdr_count}"
    expected_epoch = (
        (0xFFFFFFFE + 15) & 0xFFFFFFFF if bundle.grid_ctas > 1 else 0xFFFFFFFE
    )
    assert hdr_epoch == expected_epoch, (
        f"expected barrier_epoch == {expected_epoch:#x}, got {hdr_epoch:#x}"
    )


@pytest.mark.parametrize("m", [1, 4])
def test_persistent_ffn_int64_wide_oob_ids_gpu(m: int) -> None:
    """Verify int64 routing IDs outside [0, num_experts) are rejected in 64-bit width before narrowing."""
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    k, inter, top_k, num_experts = 2048, 512, 4, 8
    w = _make_nvfp4_weights(
        num_experts=num_experts,
        k=k,
        inter=inter,
        activation="silu",
        device=device,
        seed=1111,
    )
    g = torch.Generator(device=device)
    g.manual_seed(1212)
    a = (
        torch.randn((m, k), dtype=torch.bfloat16, device=device, generator=g) * 0.4
    ).contiguous()
    # Every ID aliases a valid expert in its low 32 bits (e.g. (1<<32)+1 -> 1) but is OOB in int64!
    wide_oob_ids = torch.tensor(
        [[(1 << 32) + 0, (1 << 32) + 1, -(1 << 32) + 2, (1 << 40) + 3]] * m,
        dtype=torch.int64,
        device=device,
    )
    topk_weights = torch.full((m, top_k), 0.25, dtype=torch.float32, device=device)
    scratch = nvfp4_persistent_ffn_alloc_scratch(m, k, inter, top_k, device=device)
    out = torch.full((m, k), 3.0, dtype=torch.bfloat16, device=device)
    launch_nvfp4_persistent_ffn(
        a=a,
        topk_ids=wide_oob_ids,
        topk_weights=topk_weights,
        w1_base=w["w1_fp4"],
        w1s_base=w["w1_s"],
        w2_base=w["w2_fp4"],
        w2s_base=w["w2_s"],
        w1_alphas=w["w1_alpha"],
        w2_alphas=w["w2_alpha"],
        a1_gscale=w["a1_gs"],
        a2_gscale=w["a2_gs"],
        scratch=scratch,
        output=out,
        num_experts=num_experts,
        inter=inter,
    )
    assert torch.equal(out, torch.zeros_like(out))
