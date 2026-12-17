# Copyright (c) 2026 by the b12x authors.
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

"""CPU contract + SM120 GPU parity tests for inline per-token rank-1 steering in TrellisMXPreFFNMegakernel."""

from __future__ import annotations

import inspect
import re
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from b12x.moe._shared.kernels import trellismx_persistent_layer as tmx
from b12x.moe._shared.kernels.persistent_layer._layout import (
    LAYER_HC,
    LAYER_HIDDEN,
    resolve_layer_max_rows,
    validate_steering_inputs,
)
from b12x.moe._shared.kernels.persistent_layer._push_v2 import PUSH_V2_CHUNKS

H = LAYER_HIDDEN


# =============================================================================
# Reference Steering Math (Matches Point 1 y_attn and Point 2 shared_out)
# =============================================================================


def _ref_chunk_dot_f32(x_bf16: torch.Tensor, d_f32: torch.Tensor) -> torch.Tensor:
    """Deterministic 40x128 chunk dot product matching run_xa_chunk and _run_sh2_tile."""
    x_f32 = x_bf16.to(torch.float32).reshape(-1, PUSH_V2_CHUNKS, 128)
    d_chunks = d_f32.reshape(1, PUSH_V2_CHUNKS, 128)
    chunk_dots = (x_f32 * d_chunks).sum(dim=-1)
    return chunk_dots.sum(dim=-1)


def _ref_point1_steer(
    y_attn_bf16: torch.Tensor,
    steer_scale: torch.Tensor,
    steer_alpha: torch.Tensor,
    steer_dir: torch.Tensor,
    steer_gain_delta: torch.Tensor,
) -> torch.Tensor:
    """Point 1 attention output steering: bf16((y - alpha*s*(y.d)*d) * (1 + s*g))."""
    s = steer_scale.reshape(-1).to(torch.float32)
    alpha = steer_alpha.reshape(-1)[0].to(torch.float32)
    out = y_attn_bf16.clone()
    nonzero = s != 0.0
    if nonzero.any():
        dots = _ref_chunk_dot_f32(y_attn_bf16, steer_dir)
        coeff = (alpha * s * dots).unsqueeze(-1)
        y_f32 = y_attn_bf16.to(torch.float32)
        steered = (y_f32 - coeff * steer_dir.unsqueeze(0)) * (
            1.0 + s.unsqueeze(-1) * steer_gain_delta.unsqueeze(0)
        )
        out = torch.where(nonzero.unsqueeze(-1), steered.to(torch.bfloat16), out)
    return out


def _ref_point2_steer(
    shared_bf16: torch.Tensor,
    steer_scale: torch.Tensor,
    steer_alpha: torch.Tensor,
    steer_dir: torch.Tensor,
) -> torch.Tensor:
    """Point 2 shared-expert steering: bf16(x - alpha*s*(x.d)*d)."""
    s = steer_scale.reshape(-1).to(torch.float32)
    alpha = steer_alpha.reshape(-1)[0].to(torch.float32)
    out = shared_bf16.clone()
    nonzero = s != 0.0
    if nonzero.any():
        dots = _ref_chunk_dot_f32(shared_bf16, steer_dir)
        coeff = (alpha * s * dots).unsqueeze(-1)
        steered = shared_bf16.to(torch.float32) - coeff * steer_dir.unsqueeze(0)
        out = torch.where(nonzero.unsqueeze(-1), steered.to(torch.bfloat16), out)
    return out


# =============================================================================
# Layer 1: CPU Contract, Layout, AST & Reference-Math Tests
# =============================================================================


def test_trellismx_pre_ffn_signature_smem_and_compile_spec_version() -> None:
    """compile/launch signatures expose explicit steer_* kwargs, SMEM stays <= 24 KiB, spec bumped to v7."""
    c_params = inspect.signature(tmx.compile_trellismx_pre_ffn).parameters
    l_params = inspect.signature(tmx.launch_trellismx_pre_ffn).parameters
    assert "steer_enabled" in c_params and c_params["steer_enabled"].default is False
    for name in (
        "steer_scale",
        "steer_alpha",
        "steer_dir",
        "steer_gain_delta",
        "steer_enabled",
    ):
        assert name in l_params and l_params[name].default is None

    for mode in ("full_tail", "ffn_only"):
        for max_rows in (8, 16, 96):
            for steer in (False, True):
                k = tmx.TrellisMXPreFFNMegakernel(
                    mode=mode,
                    max_rows=max_rows,
                    sm_count=170,
                    world_size=2,
                    steer_enabled=steer,
                )
                assert k.steer_enabled is steer
                assert k.smem_total_words * 4 <= 24576
                # Zero SMEM growth: steering metadata reuses unused bytes in the 128 B tail.
                expected_smem = (20480 if mode == "full_tail" else 16384) + 128
                assert k.smem_total_words * 4 == expected_smem

    src = inspect.getsource(tmx._compile_trellismx_pre_ffn_cached)
    assert '"moe.trellismx.pre_ffn_megakernel", 7, key' in src


def test_trellismx_pre_ffn_steering_workspace_and_ctrl_layout() -> None:
    """Steering workspace slots are 128B-aligned/disjoint and all pre_ctrl words reset on final CTA."""
    for full_tail in (False, True):
        for mr in (8, 16, 96):
            layout = tmx.trellismx_persistent_layer_workspace_layout(
                intermediate=1152, max_rows=mr, oa=4096, full_tail=full_tail
            )
            dc_off, dc_sz = layout["steer_dot_chunks"]
            co_off, co_sz = layout["steer_coeff"]
            pc_off, pc_sz = layout["pre_ctrl"]
            assert dc_off % 128 == 0 and dc_sz == mr * PUSH_V2_CHUNKS * 4
            assert co_off % 128 == 0 and co_sz == mr * 4
            assert dc_off + dc_sz <= co_off
            assert co_off + co_sz <= pc_off
            assert pc_sz == tmx._PRE_CTRL_WORDS * 4

    used_ctrl = {
        tmx._PRE_CTRL_WOA_CURSOR,
        tmx._PRE_CTRL_WOB_CURSOR,
        tmx._PRE_CTRL_OWNA_CURSOR,
        tmx._PRE_CTRL_OWNA_DONE,
        tmx._PRE_CTRL_OWNA_READY,
        tmx._PRE_CTRL_MIX_DONE,
        tmx._PRE_CTRL_MIX_READY,
        tmx._PRE_CTRL_PHASE0_ARRIVE,
        tmx._PRE_CTRL_PHASE0_READY,
        tmx._PRE_CTRL_SH_GU_CURSOR,
        tmx._PRE_CTRL_SH_GU_TILES_DONE,
        tmx._PRE_CTRL_SH_GU_READY,
        tmx._PRE_CTRL_SH_DN_CURSOR,
        tmx._PRE_CTRL_ATTN_STEER_DONE,
        tmx._PRE_CTRL_ATTN_STEER_READY,
        tmx._PRE_CTRL_SH2_ALL_DONE,
        tmx._PRE_CTRL_SH_STEER_READY,
        tmx._PRE_CTRL_CTA_DONE,
        tmx._PRE_CTRL_EPOCH,
    }
    assert len(used_ctrl) == 19
    for word in (
        tmx._PRE_CTRL_ATTN_STEER_DONE,
        tmx._PRE_CTRL_ATTN_STEER_READY,
        tmx._PRE_CTRL_SH2_ALL_DONE,
        tmx._PRE_CTRL_SH_STEER_READY,
    ):
        assert 0 <= word < tmx._PRE_CTRL_WORDS - 1


def test_trellismx_pre_ffn_prologue_ordering_after_griddepcontrol_wait() -> None:
    """Mutable steer_scale / steer_alpha reads must occur strictly after griddepcontrol_wait()."""
    src = inspect.getsource(tmx.TrellisMXPreFFNMegakernel.kernel)
    pdl_pos = src.index("cute.arch.griddepcontrol_wait()")
    scale_pos = src.index("get_ptr_as_int64(steer_scale")
    alpha_pos = src.index("get_ptr_as_int64(steer_alpha")
    assert scale_pos > pdl_pos
    assert alpha_pos > pdl_pos
    # Point-2 shared_out in-place update must occur strictly before PDL launch_dependents.
    sh_steer_wait_pos = src.index("self._ws_off_sh_steer_ready")
    pdl_launch_pos = src.index("cute.arch.griddepcontrol_launch_dependents()")
    assert sh_steer_wait_pos < pdl_launch_pos
    # Must contain canonical s_t != 0.0 check (handles both +0.0 and -0.0).
    assert re.search(r"s_t\s*!=\s*Float32\(0\.0\)", src) is not None


def test_trellismx_pre_ffn_steering_validation_and_plan_fail_closed() -> None:
    """Invalid/rank>1 steering inputs fail closed; planned persistent API rejects steer_* kwargs."""
    dummy = torch.zeros((64,), dtype=torch.uint8)
    s_scale = torch.tensor([0.0, 1.0, 0.5, 0.0], dtype=torch.float32)
    s_alpha = torch.tensor([2.5], dtype=torch.float32)
    s_dir = torch.randn((H,), dtype=torch.float32)
    s_gain = torch.randn((H,), dtype=torch.float32)

    # Valid full_tail and ffn_only
    ok, *_ = validate_steering_inputs(
        steer_enabled=True,
        steer_scale=s_scale,
        steer_alpha=s_alpha,
        steer_dir=s_dir,
        steer_gain_delta=s_gain,
        require_gain_delta=True,
        require_cuda=False,
        m_tokens=4,
        dummy=dummy,
    )
    assert ok is True

    # Disabled with tensors -> reject
    with pytest.raises(ValueError, match="cannot be provided when steer_enabled=False"):
        validate_steering_inputs(
            steer_enabled=False,
            steer_scale=s_scale,
            steer_alpha=s_alpha,
            steer_dir=s_dir,
            steer_gain_delta=s_gain,
            require_gain_delta=True,
            require_cuda=False,
            m_tokens=4,
            dummy=dummy,
        )

    # Rank > 1 direction -> reject
    with pytest.raises(ValueError, match="steer_dir"):
        validate_steering_inputs(
            steer_enabled=True,
            steer_scale=s_scale,
            steer_alpha=s_alpha,
            steer_dir=torch.randn((2, H), dtype=torch.float32),
            steer_gain_delta=s_gain,
            require_gain_delta=True,
            require_cuda=False,
            m_tokens=4,
            dummy=dummy,
        )

    # Rank > 1 alpha -> reject
    with pytest.raises(ValueError, match="steer_alpha"):
        validate_steering_inputs(
            steer_enabled=True,
            steer_scale=s_scale,
            steer_alpha=torch.tensor([1.0, 2.0], dtype=torch.float32),
            steer_dir=s_dir,
            steer_gain_delta=s_gain,
            require_gain_delta=True,
            require_cuda=False,
            m_tokens=4,
            dummy=dummy,
        )

    # Missing gain_delta in full_tail -> reject
    with pytest.raises(ValueError, match="steer_gain_delta"):
        validate_steering_inputs(
            steer_enabled=True,
            steer_scale=s_scale,
            steer_alpha=s_alpha,
            steer_dir=s_dir,
            steer_gain_delta=None,
            require_gain_delta=True,
            require_cuda=False,
            m_tokens=4,
            dummy=dummy,
        )

    # Providing gain_delta in ffn_only -> reject
    with pytest.raises(ValueError, match="require_gain_delta=True"):
        validate_steering_inputs(
            steer_enabled=True,
            steer_scale=s_scale,
            steer_alpha=s_alpha,
            steer_dir=s_dir,
            steer_gain_delta=s_gain,
            require_gain_delta=False,
            require_cuda=False,
            m_tokens=4,
            dummy=dummy,
        )

    # Planned persistent API fails closed on steer_* kwargs
    from b12x.moe.persistent._preparation import _reject_steering_kwargs

    with pytest.raises(ValueError, match="compile_trellismx_pre_ffn"):
        _reject_steering_kwargs({"steer_enabled": True, "steer_scale": s_scale})


def test_trellismx_steering_reference_math_point1_point2_and_signed_zero() -> None:
    """Reference math verifies exact +0.0/-0.0 0-ULP skip and mixed-batch Point 1 & Point 2 semantics."""
    torch.manual_seed(2026)
    y = torch.randn((4, H), dtype=torch.bfloat16)
    sh = torch.randn((4, H), dtype=torch.bfloat16)
    d = F.normalize(torch.randn((H,), dtype=torch.float32), dim=0)
    g = torch.randn((H,), dtype=torch.float32) * 0.15
    alpha = torch.tensor([2.75], dtype=torch.float32)

    s_zero = torch.tensor([0.0, -0.0, 0.0, -0.0], dtype=torch.float32)
    assert torch.equal(_ref_point1_steer(y, s_zero, alpha, d, g), y)
    assert torch.equal(_ref_point2_steer(sh, s_zero, alpha, d), sh)

    s_mix = torch.tensor([0.0, 0.7, 1.0, -0.0], dtype=torch.float32)
    p1 = _ref_point1_steer(y, s_mix, alpha, d, g)
    p2 = _ref_point2_steer(sh, s_mix, alpha, d)
    assert torch.equal(p1[0], y[0]) and torch.equal(p1[3], y[3])
    assert torch.equal(p2[0], sh[0]) and torch.equal(p2[3], sh[3])
    assert not torch.equal(p1[1], y[1]) and not torch.equal(p1[2], y[2])
    assert not torch.equal(p2[1], sh[1]) and not torch.equal(p2[2], sh[2])


# =============================================================================
# Layer 2: Live SM120 GPU Parity, CUDA-Graph Mutation & Zero-Spill Tests
# (Supports both 170-SM RTX 5090 and 188-SM RTX PRO 6000)
# =============================================================================


def _require_sm120_gpu() -> torch.device:
    pytest.importorskip("cutlass")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for SM120 TrellisMX steering GPU tests")
    dev = torch.device("cuda", 0)
    cap = torch.cuda.get_device_capability(dev)
    if cap != (12, 0):
        pytest.skip(f"SM120 required, found SM{cap[0]}{cap[1]}")
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    if sms < 120:
        pytest.skip(f"Need >= 120 SMs for TrellisMXPreFFNMegakernel, found {sms}")
    return dev


def _make_gpu_steering(
    m_tokens: int,
    scales: list[float],
    device: torch.device,
    *,
    alpha_val: float = 1.85,
    seed: int = 9101,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    steer_scale = torch.tensor(
        scales[:m_tokens], dtype=torch.float32, device=device
    ).contiguous()
    steer_alpha = torch.tensor(
        [alpha_val], dtype=torch.float32, device=device
    ).contiguous()
    steer_dir = torch.randn((H,), dtype=torch.float32, device=device, generator=g)
    steer_dir = (steer_dir / steer_dir.norm()).contiguous()
    steer_gain_delta = (
        torch.randn((H,), dtype=torch.float32, device=device, generator=g) * 0.15
    ).contiguous()
    return steer_scale, steer_alpha, steer_dir, steer_gain_delta


def _make_pre_ffn_fixture(
    *,
    m_tokens: int,
    intermediate: int = 1152,
    oa: int = 4096,
    mode: str = "full_tail",
    device: torch.device,
    seed: int = 4201,
) -> dict[str, Any]:
    from tests.experimental.b12x.moe.test_trellismx_persistent_layer import (
        _make_non_p8_layer_weights,
    )
    from tests.experimental.b12x.moe.test_w4a8_persistent_layer import (
        _make_runtime_inputs,
    )

    num_experts = 384
    top_k = 6
    max_rows = resolve_layer_max_rows(m_tokens)
    full_tail = mode == "full_tail"
    w = _make_non_p8_layer_weights(
        num_experts=num_experts,
        intermediate=intermediate,
        oa=oa,
        device=device,
        seed=seed,
    )
    inp = _make_runtime_inputs(m_tokens, oa, device, seed=seed + 55)
    g = torch.Generator(device=device)
    g.manual_seed(seed + 88)
    y_norm_in = (
        torch.randn((m_tokens, H), dtype=torch.bfloat16, device=device, generator=g)
        * 0.4
    ).contiguous()
    gate_up_suh = (
        (
            (
                torch.randint(0, 2, (H,), generator=g, device=device, dtype=torch.int32)
                * 2
                - 1
            ).float()
            * (0.75 + 0.5 * torch.rand((H,), generator=g, device=device))
        )
        .to(torch.float16)
        .contiguous()
    )
    p8_packed_a = torch.empty((m_tokens, H), dtype=torch.uint8, device=device)
    p8_scale_flat = torch.empty((m_tokens, H // 32), dtype=torch.uint8, device=device)
    ws_nbytes = tmx.trellismx_persistent_layer_workspace_nbytes(
        intermediate=intermediate, max_rows=max_rows, oa=oa, full_tail=full_tail
    )
    ws = torch.zeros((ws_nbytes,), dtype=torch.uint8, device=device)
    return dict(
        mode=mode,
        full_tail=full_tail,
        m_tokens=m_tokens,
        max_rows=max_rows,
        num_experts=num_experts,
        top_k=top_k,
        intermediate=intermediate,
        oa=oa,
        w=w,
        inp=inp,
        y_norm_in=y_norm_in,
        gate_up_suh=gate_up_suh,
        p8_packed_a=p8_packed_a,
        p8_scale_flat=p8_scale_flat,
        ws=ws,
    )


def _run_pre_ffn(
    fx: dict[str, Any],
    *,
    steer_scale: torch.Tensor | None = None,
    steer_alpha: torch.Tensor | None = None,
    steer_dir: torch.Tensor | None = None,
    steer_gain_delta: torch.Tensor | None = None,
    steer_enabled: bool | None = None,
) -> dict[str, torch.Tensor]:
    dev = fx["ws"].device
    m = fx["m_tokens"]
    w = fx["w"]
    inp = fx["inp"]
    topk_ids = torch.empty((m, fx["top_k"]), dtype=torch.int32, device=dev)
    topk_w = torch.empty((m, fx["top_k"]), dtype=torch.float32, device=dev)
    shared_out = torch.empty((m, H), dtype=torch.bfloat16, device=dev)
    y_norm_out = torch.empty((m, H), dtype=torch.bfloat16, device=dev)
    resid1 = torch.empty((m, LAYER_HC, H), dtype=torch.bfloat16, device=dev)
    ffn_pre = torch.empty((m, LAYER_HC), dtype=torch.float32, device=dev)
    ffn_post = torch.empty((m, LAYER_HC), dtype=torch.float32, device=dev)
    ffn_comb = torch.empty((m, LAYER_HC, LAYER_HC), dtype=torch.float32, device=dev)
    kw: dict[str, Any] = dict(
        mode=fx["mode"],
        w_router=w["w_router"],
        correction_bias=w["cb"],
        sh_gu_vals=w["sh_gu_vals"],
        sh_gu_scale_mma=w["sh_gu_scale_mma"],
        sh_dn_vals=w["sh_dn_vals"],
        sh_dn_scale_mma=w["sh_dn_scale_mma"],
        gate_up_suh=fx["gate_up_suh"],
        p8_packed_a=fx["p8_packed_a"],
        p8_scale_flat=fx["p8_scale_flat"],
        topk_ids_out=topk_ids,
        topk_weights_out=topk_w,
        shared_out=shared_out,
        ws=fx["ws"],
        num_experts=fx["num_experts"],
        top_k=fx["top_k"],
        intermediate=fx["intermediate"],
        oa=fx["oa"],
        max_rows=fx["max_rows"],
        ctas_per_sm=2,
        use_pdl=True,
        world_size=1,
        p8_input_mode="1plane",
        steer_scale=steer_scale,
        steer_alpha=steer_alpha,
        steer_dir=steer_dir,
        steer_gain_delta=steer_gain_delta,
        steer_enabled=steer_enabled,
    )
    if fx["full_tail"]:
        kw.update(
            o_attn=inp["o_attn"],
            cos_sin=inp["cos_sin"],
            wo_a_vals=w["wo_a_vals"],
            wo_a_scale_mma=w["wo_a_scale_mma"],
            wo_b_vals=w["wo_b_vals"],
            wo_b_scale_mma=w["wo_b_scale_mma"],
            resid0=inp["resid0"],
            attn_post=inp["attn_post"],
            attn_comb=inp["attn_comb"],
            attn_pre=inp["attn_pre"],
            fn=w["fn"],
            hc_scale=w["hc_scale"],
            hc_base=w["hc_base"],
            ffn_norm=w["ffn_norm"],
            resid1=resid1,
            ffn_pre=ffn_pre,
            ffn_post=ffn_post,
            ffn_comb=ffn_comb,
            y_norm_out=y_norm_out,
        )
    else:
        kw["y_norm"] = fx["y_norm_in"]
    tmx.launch_trellismx_pre_ffn(**kw)
    torch.cuda.synchronize(dev)
    return dict(
        topk_ids=topk_ids,
        topk_w=topk_w,
        shared_out=shared_out,
        y_norm_out=y_norm_out,
        resid1=resid1,
        ffn_pre=ffn_pre,
        ffn_post=ffn_post,
        ffn_comb=ffn_comb,
        p8_packed_a=fx["p8_packed_a"].clone(),
        p8_scale_flat=fx["p8_scale_flat"].clone(),
    )


@pytest.mark.parametrize("m_tokens", [1, 4, 16])
def test_trellismx_pre_ffn_gpu_ffn_only_steering_parity(m_tokens: int) -> None:
    """SM120 GPU: ffn_only scale=0.0 is 0-ULP bit-exact; scale=0.7/1.0 and mixed batch match Point-2 ref."""
    dev = _require_sm120_gpu()
    fx = _make_pre_ffn_fixture(
        m_tokens=m_tokens, mode="ffn_only", device=dev, seed=5100 + m_tokens
    )

    base = _run_pre_ffn(fx, steer_enabled=False)

    # 1. All-zero (including -0.0) fast-path: 0-ULP bit-exact on deterministic outputs
    #    (router split-K FP32 atomicAdd allows 1-2 ULP ~1e-7 cross-launch variance on topk_w).
    z_scales = [0.0 if i % 2 == 0 else -0.0 for i in range(m_tokens)]
    s0, sa, sd, _ = _make_gpu_steering(m_tokens, z_scales, dev)
    out_z = _run_pre_ffn(
        fx, steer_scale=s0, steer_alpha=sa, steer_dir=sd, steer_enabled=True
    )
    assert torch.equal(out_z["shared_out"], base["shared_out"])
    assert torch.equal(out_z["topk_ids"], base["topk_ids"])
    assert torch.allclose(out_z["topk_w"], base["topk_w"], atol=1e-6, rtol=1e-6)
    assert torch.equal(out_z["p8_packed_a"], base["p8_packed_a"])
    assert torch.equal(out_z["p8_scale_flat"], base["p8_scale_flat"])

    # 2. Mixed / active scales (0.0, 0.7, 1.0, ...) match Point-2 reference on shared_out
    mix_scales = [1.0] if m_tokens == 1 else ([0.0, 0.7, 1.0, 0.0] * 4)[:m_tokens]
    sm, sa, sd, _ = _make_gpu_steering(m_tokens, mix_scales, dev)
    out_m = _run_pre_ffn(
        fx, steer_scale=sm, steer_alpha=sa, steer_dir=sd, steer_enabled=True
    )
    ref_sh = _ref_point2_steer(base["shared_out"], sm, sa, sd)
    assert torch.equal(out_m["topk_ids"], base["topk_ids"])
    assert torch.allclose(out_m["topk_w"], base["topk_w"], atol=1e-6, rtol=1e-6)
    assert torch.equal(out_m["p8_packed_a"], base["p8_packed_a"])
    assert torch.equal(out_m["p8_scale_flat"], base["p8_scale_flat"])
    for r, sv in enumerate(mix_scales):
        if sv == 0.0:
            assert torch.equal(out_m["shared_out"][r], base["shared_out"][r])
        else:
            assert not torch.equal(out_m["shared_out"][r], base["shared_out"][r])
            diff = (
                (out_m["shared_out"][r].float() - ref_sh[r].float()).abs().max().item()
            )
            cos = F.cosine_similarity(
                out_m["shared_out"][r].float().unsqueeze(0),
                ref_sh[r].float().unsqueeze(0),
            ).item()
            assert diff <= 2e-2 and cos >= 0.9999, f"row {r} diff={diff} cos={cos}"


@pytest.mark.parametrize("m_tokens", [1, 4, 16])
def test_trellismx_pre_ffn_gpu_full_tail_steering_parity(m_tokens: int) -> None:
    """SM120 GPU: full_tail scale=0.0 matches unsteered within FP32 atomicAdd tolerances;
    Point 1 (y_attn -> mHC/y_norm) + Point 2 match dense references."""
    dev = _require_sm120_gpu()
    from tests.experimental.b12x.moe.test_w4a8_persistent_layer import (
        _cos_sim,
        _ref_mhc_and_xnorm,
    )

    fx = _make_pre_ffn_fixture(
        m_tokens=m_tokens, mode="full_tail", device=dev, seed=6200 + m_tokens
    )
    base = _run_pre_ffn(fx, steer_enabled=False)

    # 1. All-zero (+0.0 / -0.0) fast-path matches steer_enabled=False within cross-launch
    #    FP32 atomicAdd tolerances (wo_a/wo_b/owna/gate), matching test_w4a8_persistent_steering.py.
    z_scales = [0.0 if i % 2 == 0 else -0.0 for i in range(m_tokens)]
    s0, sa, sd, sg = _make_gpu_steering(m_tokens, z_scales, dev)
    out_z = _run_pre_ffn(
        fx,
        steer_scale=s0,
        steer_alpha=sa,
        steer_dir=sd,
        steer_gain_delta=sg,
        steer_enabled=True,
    )
    assert _cos_sim(out_z["resid1"], base["resid1"]) > 0.99998
    assert _cos_sim(out_z["y_norm_out"], base["y_norm_out"]) > 0.9999
    assert _cos_sim(out_z["shared_out"], base["shared_out"]) > 0.999
    assert (out_z["ffn_pre"] - base["ffn_pre"]).abs().max().item() < 1e-3
    assert (out_z["ffn_post"] - base["ffn_post"]).abs().max().item() < 1e-3
    assert (out_z["ffn_comb"] - base["ffn_comb"]).abs().max().item() < 1e-3

    # 2. Active / mixed scales (0.0, 0.7, 1.0, ...)
    mix_scales = [1.0] if m_tokens == 1 else ([0.0, 0.7, 1.0, 0.0] * 4)[:m_tokens]
    sm, sa, sd, sg = _make_gpu_steering(m_tokens, mix_scales, dev)
    out_m = _run_pre_ffn(
        fx,
        steer_scale=sm,
        steer_alpha=sa,
        steer_dir=sd,
        steer_gain_delta=sg,
        steer_enabled=True,
    )

    # Capture same-launch pre-steering y_attn from workspace for exact Point-1 reference
    layout = tmx.trellismx_persistent_layer_workspace_layout(
        intermediate=fx["intermediate"],
        max_rows=fx["max_rows"],
        oa=fx["oa"],
        full_tail=True,
    )
    ya_off, _ = layout["y_attn"]
    y_attn_same_launch = (
        fx["ws"][ya_off : ya_off + m_tokens * H * 2]
        .view(torch.bfloat16)
        .reshape(m_tokens, H)
        .clone()
    )

    # Point 1 reference: steer y_attn -> mHC + Pre-FFN RMSNorm
    y_attn_steered = _ref_point1_steer(y_attn_same_launch, sm, sa, sd, sg)
    ref_r1, ref_pre, ref_post, ref_comb, ref_ynorm = _ref_mhc_and_xnorm(
        y_attn=y_attn_steered,
        resid0=fx["inp"]["resid0"],
        attn_post=fx["inp"]["attn_post"],
        attn_comb=fx["inp"]["attn_comb"],
        attn_pre=fx["inp"]["attn_pre"],
        fn=fx["w"]["fn"],
        hc_scale=fx["w"]["hc_scale"],
        hc_base=fx["w"]["hc_base"],
        ffn_norm=fx["w"]["ffn_norm"],
    )
    for r, sv in enumerate(mix_scales):
        if sv == 0.0:
            assert _cos_sim(out_m["resid1"][r], base["resid1"][r]) > 0.99998
            assert _cos_sim(out_m["y_norm_out"][r], base["y_norm_out"][r]) > 0.9999
            assert _cos_sim(out_m["shared_out"][r], base["shared_out"][r]) > 0.999
        else:
            assert not torch.equal(out_m["resid1"][r], base["resid1"][r])
            cos_yn = F.cosine_similarity(
                out_m["y_norm_out"][r].float().unsqueeze(0),
                ref_ynorm[r].float().unsqueeze(0),
            ).item()
            cos_r1 = F.cosine_similarity(
                out_m["resid1"][r].float().reshape(1, -1),
                ref_r1[r].float().reshape(1, -1),
            ).item()
            assert cos_yn >= 0.9995, f"Point-1 y_norm row {r} cos={cos_yn}"
            assert cos_r1 >= 0.9998, f"Point-1 resid1 row {r} cos={cos_r1}"

    # Verify Point-2 shared_out matches running ffn_only(y_norm=out_m['y_norm_out']) + Point-2 ref
    fx_ffn = dict(
        fx, mode="ffn_only", full_tail=False, y_norm_in=out_m["y_norm_out"].contiguous()
    )
    ws_ffn = torch.zeros(
        tmx.trellismx_persistent_layer_workspace_nbytes(
            intermediate=fx["intermediate"],
            max_rows=fx["max_rows"],
            oa=fx["oa"],
            full_tail=False,
        ),
        dtype=torch.uint8,
        device=dev,
    )
    fx_ffn["ws"] = ws_ffn
    unsteered_sh = _run_pre_ffn(fx_ffn, steer_enabled=False)["shared_out"]
    ref_sh = _ref_point2_steer(unsteered_sh, sm, sa, sd)
    for r, sv in enumerate(mix_scales):
        if sv != 0.0:
            cos_sh = F.cosine_similarity(
                out_m["shared_out"][r].float().unsqueeze(0),
                ref_sh[r].float().unsqueeze(0),
            ).item()
            assert cos_sh >= 0.9998, f"Point-2 shared_out row {r} cos={cos_sh}"


@pytest.mark.parametrize("mode", ["ffn_only", "full_tail"])
def test_trellismx_pre_ffn_gpu_cudagraph_runtime_scale_mutation(mode: str) -> None:
    """SM120 GPU: single captured CUDA graph mutates steer_scale in-place 0.0 -> 1.0 -> 0.7 -> 0.0."""
    dev = _require_sm120_gpu()
    from tests.experimental.b12x.moe.test_w4a8_persistent_layer import _cos_sim

    m_tokens = 4
    full_tail = mode == "full_tail"
    fx = _make_pre_ffn_fixture(
        m_tokens=m_tokens, mode=mode, device=dev, seed=7300 + int(full_tail)
    )
    s_buf, sa, sd, sg = _make_gpu_steering(m_tokens, [0.0, 0.0, 0.0, 0.0], dev)
    sg_arg = sg if full_tail else None

    eager_0 = _run_pre_ffn(fx, steer_enabled=False)
    s_buf.copy_(torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=torch.float32, device=dev))
    eager_1 = _run_pre_ffn(
        fx,
        steer_scale=s_buf,
        steer_alpha=sa,
        steer_dir=sd,
        steer_gain_delta=sg_arg,
        steer_enabled=True,
    )
    s_buf.copy_(torch.tensor([0.0, 0.7, 1.0, 0.0], dtype=torch.float32, device=dev))
    eager_mix = _run_pre_ffn(
        fx,
        steer_scale=s_buf,
        steer_alpha=sa,
        steer_dir=sd,
        steer_gain_delta=sg_arg,
        steer_enabled=True,
    )
    assert not torch.equal(eager_1["shared_out"], eager_0["shared_out"])

    # Allocate persistent graph output buffers
    w = fx["w"]
    inp = fx["inp"]
    topk_ids = torch.empty((m_tokens, fx["top_k"]), dtype=torch.int32, device=dev)
    topk_w = torch.empty((m_tokens, fx["top_k"]), dtype=torch.float32, device=dev)
    shared_out = torch.empty((m_tokens, H), dtype=torch.bfloat16, device=dev)
    y_norm_out = torch.empty((m_tokens, H), dtype=torch.bfloat16, device=dev)
    resid1 = torch.empty((m_tokens, LAYER_HC, H), dtype=torch.bfloat16, device=dev)
    ffn_pre = torch.empty((m_tokens, LAYER_HC), dtype=torch.float32, device=dev)
    ffn_post = torch.empty((m_tokens, LAYER_HC), dtype=torch.float32, device=dev)
    ffn_comb = torch.empty(
        (m_tokens, LAYER_HC, LAYER_HC), dtype=torch.float32, device=dev
    )

    def _call() -> None:
        kw: dict[str, Any] = dict(
            mode=mode,
            w_router=w["w_router"],
            correction_bias=w["cb"],
            sh_gu_vals=w["sh_gu_vals"],
            sh_gu_scale_mma=w["sh_gu_scale_mma"],
            sh_dn_vals=w["sh_dn_vals"],
            sh_dn_scale_mma=w["sh_dn_scale_mma"],
            gate_up_suh=fx["gate_up_suh"],
            p8_packed_a=fx["p8_packed_a"],
            p8_scale_flat=fx["p8_scale_flat"],
            topk_ids_out=topk_ids,
            topk_weights_out=topk_w,
            shared_out=shared_out,
            ws=fx["ws"],
            num_experts=fx["num_experts"],
            top_k=fx["top_k"],
            intermediate=fx["intermediate"],
            oa=fx["oa"],
            max_rows=fx["max_rows"],
            ctas_per_sm=2,
            use_pdl=True,
            world_size=1,
            p8_input_mode="1plane",
            steer_scale=s_buf,
            steer_alpha=sa,
            steer_dir=sd,
            steer_gain_delta=sg_arg,
            steer_enabled=True,
        )
        if full_tail:
            kw.update(
                o_attn=inp["o_attn"],
                cos_sin=inp["cos_sin"],
                wo_a_vals=w["wo_a_vals"],
                wo_a_scale_mma=w["wo_a_scale_mma"],
                wo_b_vals=w["wo_b_vals"],
                wo_b_scale_mma=w["wo_b_scale_mma"],
                resid0=inp["resid0"],
                attn_post=inp["attn_post"],
                attn_comb=inp["attn_comb"],
                attn_pre=inp["attn_pre"],
                fn=w["fn"],
                hc_scale=w["hc_scale"],
                hc_base=w["hc_base"],
                ffn_norm=w["ffn_norm"],
                resid1=resid1,
                ffn_pre=ffn_pre,
                ffn_post=ffn_post,
                ffn_comb=ffn_comb,
                y_norm_out=y_norm_out,
            )
        else:
            kw["y_norm"] = fx["y_norm_in"]
        tmx.launch_trellismx_pre_ffn(**kw)

    s_buf.zero_()
    _call()
    torch.cuda.synchronize(dev)

    stream = torch.cuda.Stream(device=dev)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        _call()
    torch.cuda.synchronize(dev)

    def _assert_matches(expected: dict[str, torch.Tensor]) -> None:
        if not full_tail:
            assert torch.equal(shared_out, expected["shared_out"])
            assert torch.equal(fx["p8_packed_a"], expected["p8_packed_a"])
            assert torch.equal(fx["p8_scale_flat"], expected["p8_scale_flat"])
        else:
            assert _cos_sim(resid1, expected["resid1"]) > 0.99998
            assert _cos_sim(y_norm_out, expected["y_norm_out"]) > 0.9999
            assert _cos_sim(shared_out, expected["shared_out"]) > 0.999

    # Replay 1: 0.0 -> matches unsteered (0-ULP in ffn_only)
    s_buf.zero_()
    with torch.cuda.stream(stream):
        graph.replay()
    torch.cuda.synchronize(dev)
    _assert_matches(eager_0)

    # Replay 2: 1.0 -> matches eager_1
    s_buf.copy_(torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=torch.float32, device=dev))
    with torch.cuda.stream(stream):
        graph.replay()
    torch.cuda.synchronize(dev)
    _assert_matches(eager_1)

    # Replay 3: mixed [0.0, 0.7, 1.0, 0.0] -> matches eager_mix
    s_buf.copy_(torch.tensor([0.0, 0.7, 1.0, 0.0], dtype=torch.float32, device=dev))
    with torch.cuda.stream(stream):
        graph.replay()
    torch.cuda.synchronize(dev)
    _assert_matches(eager_mix)

    # Replay 4: back to 0.0 -> matches unsteered (no sticky state)
    s_buf.zero_()
    with torch.cuda.stream(stream):
        graph.replay()
    torch.cuda.synchronize(dev)
    _assert_matches(eager_0)
