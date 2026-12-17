"""Numerical parity, CUDA-graph determinism, and sanitizer tests for W4A8PersistentFFNMegakernel."""

from __future__ import annotations

import ctypes

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from b12x._lib.utils.device import get_active_sm_count
from b12x.gemm.blockscaled import pack_weight
from b12x.loader._csf_blocks import export_csf_blocks
from b12x.moe import fused_moe as moe
from b12x.moe._shared.kernels.w4a8_persistent_ffn import (
    PERSISTENT_FFN_HIDDEN,
    PERSISTENT_FFN_INTER,
    PERSISTENT_FFN_WORKSPACE_BYTES,
    W4A8PersistentFFNMegakernel,
    launch_w4a8_persistent_ffn,
    persistent_ffn_workspace_layout,
    persistent_ffn_workspace_nbytes,
)
from b12x.moe._shared.routing import route_topk
from tests.experimental.b12x.conftest import require_b12x

H = PERSISTENT_FFN_HIDDEN
N = PERSISTENT_FFN_INTER
SWIGLU_LIMIT = 10.0
ROUTED_SCALE = 1.5

E2M1_LUT = torch.tensor(
    [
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
    ],
    dtype=torch.float32,
)


def _require_sm120_188sm() -> torch.device:
    device = require_b12x()
    device = torch.device(
        "cuda", torch.cuda.current_device() if device.index is None else device.index
    )
    cap = torch.cuda.get_device_capability(device)
    if cap != (12, 0):
        pytest.skip(f"W4A8PersistentFFNMegakernel requires SM120, got {cap}")
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    if sm_count < 160:
        pytest.skip(f"requires >= 160 SMs for E=384 layout, got {sm_count}")
    return device


def _require_sm12x() -> torch.device:
    device = require_b12x()
    device = torch.device(
        "cuda", torch.cuda.current_device() if device.index is None else device.index
    )
    cap = torch.cuda.get_device_capability(device)
    if cap not in ((12, 0), (12, 1)):
        pytest.skip(f"W4A8PersistentFFNMegakernel requires SM120/SM121, got {cap}")
    return device


def _dequant_mxfp4_2d(
    packed_u8: torch.Tensor, sf_u8: torch.Tensor, lut: torch.Tensor
) -> torch.Tensor:
    lo = (packed_u8 & 0x0F).long()
    hi = ((packed_u8 >> 4) & 0x0F).long()
    rows, half_k = packed_u8.shape
    nibbles = torch.stack((lo, hi), dim=-1).reshape(rows, half_k * 2)
    vals = lut[nibbles].reshape(rows, -1, 32)
    scales = torch.where(
        sf_u8 > 0,
        torch.ldexp(
            torch.ones_like(sf_u8, dtype=torch.float32), sf_u8.to(torch.int32) - 127
        ),
        torch.zeros_like(sf_u8, dtype=torch.float32),
    )
    return (vals * scales.unsqueeze(-1)).reshape(rows, -1)


def _dequant_mxfp8_2d(fp8_t: torch.Tensor, sf_u8: torch.Tensor) -> torch.Tensor:
    rows, cols = fp8_t.shape
    vals = fp8_t.float().reshape(rows, -1, 32)
    scales = torch.where(
        sf_u8 > 0,
        torch.ldexp(
            torch.ones_like(sf_u8, dtype=torch.float32), sf_u8.to(torch.int32) - 127
        ),
        torch.zeros_like(sf_u8, dtype=torch.float32),
    )
    return (vals * scales.unsqueeze(-1)).reshape(rows, cols)


def _quant_dequant_mxfp8(x: torch.Tensor) -> torch.Tensor:
    orig_shape = x.shape
    blk = x.float().reshape(-1, 32)
    amax = blk.abs().amax(dim=-1)
    ratio = amax / 448.0
    bits = ratio.view(torch.int32)
    exp = ((bits + 0x007FFFFF) >> 23) & 0xFF
    exp = torch.where(ratio > 0, exp.clamp(1, 254), torch.zeros_like(exp))
    scale = torch.where(
        exp > 0,
        torch.ldexp(torch.ones_like(ratio), exp - 127),
        torch.zeros_like(ratio),
    )
    inv_scale = torch.where(exp > 0, 1.0 / scale, torch.zeros_like(scale))
    q = (blk * inv_scale.unsqueeze(-1)).to(torch.float8_e4m3fn).float()
    return (q * scale.unsqueeze(-1)).reshape(orig_shape)


def _ref_ffn(
    *,
    top_k: int,
    score_func: str,
    y_norm: torch.Tensor,
    w_router: torch.Tensor,
    cb: torch.Tensor,
    vcb: torch.Tensor | None,
    image_mask: torch.Tensor | None,
    num_valid_tokens: torch.Tensor | None,
    w13_raw: torch.Tensor,
    w13_sf: torch.Tensor,
    w2_raw: torch.Tensor,
    w2_sf: torch.Tensor,
    sh_gu_q: torch.Tensor,
    sh_gu_s: torch.Tensor,
    sh_dn_q: torch.Tensor,
    sh_dn_s: torch.Tensor,
    lut: torch.Tensor,
) -> torch.Tensor:
    m_tokens = int(y_norm.shape[0])
    live_m = m_tokens if num_valid_tokens is None else int(num_valid_tokens.item())
    live_m = max(0, min(m_tokens, live_m))
    out = torch.zeros((m_tokens, H), dtype=torch.float32, device=y_norm.device)
    if live_m == 0:
        return out.to(torch.bfloat16)

    logits = (y_norm[:live_m].float() @ w_router.float().T).contiguous()
    topk_logits = torch.empty(
        (live_m, top_k), dtype=torch.float32, device=y_norm.device
    )
    topk_ids = torch.empty((live_m, top_k), dtype=torch.int32, device=y_norm.device)
    topk_w = torch.empty((live_m, top_k), dtype=torch.float32, device=y_norm.device)
    route_topk(
        logits,
        topk_logits,
        topk_ids,
        topk_w,
        renormalize=True,
        score_func=score_func,
        correction_bias=cb,
        image_correction_bias=vcb if image_mask is not None else None,
        image_mask=image_mask[:live_m].bool().contiguous()
        if image_mask is not None
        else None,
        routed_scaling_factor=ROUTED_SCALE,
    )

    y_q = _quant_dequant_mxfp8(y_norm[:live_m].float())
    inter = int(sh_gu_q.shape[0]) // 2
    for m in range(live_m):
        for s in range(top_k):
            e = int(topk_ids[m, s].item())
            w = float(topk_w[m, s].item())
            w_up = _dequant_mxfp4_2d(w13_raw[e, :inter], w13_sf[e, :inter], lut)
            w_gate = _dequant_mxfp4_2d(w13_raw[e, inter:], w13_sf[e, inter:], lut)
            gv = (y_q[m] @ w_gate.T).clamp(max=SWIGLU_LIMIT)
            uv = (y_q[m] @ w_up.T).clamp(min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT)
            act = _quant_dequant_mxfp8(F.silu(gv) * uv)
            w2 = _dequant_mxfp4_2d(w2_raw[e], w2_sf[e], lut)
            out[m] += ((act @ w2.T) * w).to(torch.bfloat16).float()

    sh_g = _dequant_mxfp8_2d(sh_gu_q[:inter], sh_gu_s[:inter])
    sh_u = _dequant_mxfp8_2d(sh_gu_q[inter:], sh_gu_s[inter:])
    sh_d = _dequant_mxfp8_2d(sh_dn_q, sh_dn_s)
    sgv = (y_q @ sh_g.T).clamp(max=SWIGLU_LIMIT)
    suv = (y_q @ sh_u.T).clamp(min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT)
    sact = _quant_dequant_mxfp8(F.silu(sgv) * suv)
    out[:live_m] += (sact @ sh_d.T).to(torch.bfloat16).float()

    return out.to(torch.bfloat16)


def _make_csf_planes(
    num_experts: int,
    rows: int,
    cols: int,
    seed: int,
    device: torch.device,
    *,
    with_overflow: bool = True,
) -> tuple[moe.CsfBlockPlanes, torch.Tensor]:
    """Generate realistic 1-bit + sparse-exception CSF scale planes & matching dense grid."""
    rng = np.random.default_rng(seed)
    fixed, exceptions, grids = [], [], []
    for e in range(num_experts):
        bases = rng.integers(123, 127, rows, dtype=np.uint8)
        bits = rng.integers(0, 2, (rows, cols), dtype=np.uint8)
        logical = bases[:, None] + bits
        pos_list = [np.arange(0, rows * cols, 211, dtype=np.uint32)]
        if with_overflow and e < 8:
            # Force >32 exceptions in one column group to cover overflow exception path.
            ov_rows = np.arange(0, 40, dtype=np.uint32)
            ov_cols = (ov_rows % 4).astype(np.uint32)
            pos_list.append(ov_rows * cols + ov_cols)
        positions = np.unique(np.concatenate(pos_list)).astype(np.uint32)
        values = rng.integers(121, 128, len(positions), dtype=np.uint32)
        logical.ravel()[positions] = values
        selectors = np.packbits(bits, axis=1, bitorder="little")
        fixed.append(
            torch.from_numpy(
                np.concatenate(
                    (bases.reshape(-1, 16), selectors.reshape(rows // 16, -1)), axis=1
                )
            )
        )
        exceptions.append(torch.from_numpy(positions | (values << 24)))
        grids.append(logical)
    planes = moe.CsfBlockPlanes(
        tuple(
            export_csf_blocks(f, exc, rows=rows, columns=cols, quantization="mxfp4")
            for f, exc in zip(fixed, exceptions, strict=True)
        )
    )
    logical_t = torch.from_numpy(np.stack(grids)).to(device)
    return planes, logical_t


def _make_layer(
    num_experts: int,
    device: torch.device,
    *,
    intermediate: int = N,
    sh_dn_k_align: int = 64,
):
    inter = int(intermediate)
    torch.manual_seed(42 + num_experts + inter * 3 + sh_dn_k_align)
    w13_raw = torch.randint(
        0, 256, (num_experts, 2 * inter, H // 2), dtype=torch.uint8, device=device
    )
    w2_raw = torch.randint(
        0, 256, (num_experts, H, inter // 2), dtype=torch.uint8, device=device
    )
    w13_csf_planes, w13_sf = _make_csf_planes(
        num_experts,
        2 * inter,
        H // 32,
        1000 + num_experts + inter,
        device,
        with_overflow=True,
    )
    w2_csf_planes, w2_sf = _make_csf_planes(
        num_experts,
        H,
        inter // 32,
        2000 + num_experts + inter,
        device,
        with_overflow=True,
    )

    plan = moe.plan_weights(
        source=moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
        activation=moe.ActivationSpec(
            mode="a8",
            nonlinearity="silu",
            io_dtype=torch.bfloat16,
            swiglu_limit=SWIGLU_LIMIT,
        ),
        geometry=moe.MoEGeometry(
            num_experts=num_experts, hidden_size=H, intermediate_size=inter
        ),
    )
    prepared_moe = moe.prepare_weights(
        plan=plan,
        weights=moe.PackedWeights(
            w13=w13_raw.clone(),
            w2=w2_raw.clone(),
            w13_block_scales=w13_sf.view(torch.float8_e8m0fnu).clone(),
            w2_block_scales=w2_sf.view(torch.float8_e8m0fnu).clone(),
            w13_global_scales=torch.ones(
                num_experts, dtype=torch.float32, device=device
            ),
            w2_global_scales=torch.ones(
                num_experts, dtype=torch.float32, device=device
            ),
        ),
    )
    rep = prepared_moe._impl.representation.value
    assert rep.n64_repack == (inter == 576)

    csf_scratch0 = torch.empty_like(prepared_moe._impl.w1_blockscale).view(torch.uint8)
    csf_scratch1 = torch.empty_like(prepared_moe._impl.w2_blockscale).view(torch.uint8)
    prepared_csf = moe.prepare_weights(
        plan=plan,
        weights=moe.Mxfp4CsfWeights(
            w13=w13_raw.clone(),
            w2=w2_raw.clone(),
            w13_scales=w13_csf_planes,
            w2_scales=w2_csf_planes,
            w13_scale_scratch=csf_scratch0,
            w2_scale_scratch=csf_scratch1,
        ),
    )
    csf_dec = prepared_csf._impl.nvfp4_csf
    assert csf_dec is not None

    sh_gu_f = torch.randn((2 * inter, H), dtype=torch.bfloat16, device=device) * 0.05
    sh_gu_q = sh_gu_f.to(torch.float8_e4m3fn)
    sh_gu_s = torch.randint(
        124, 128, (2 * inter, H // 32), dtype=torch.uint8, device=device
    )
    sh_gu_w = pack_weight(sh_gu_q, sh_gu_s, recipe="mxfp8")

    sh_dn_f = torch.randn((H, inter), dtype=torch.bfloat16, device=device) * 0.05
    sh_dn_q = sh_dn_f.to(torch.float8_e4m3fn)
    sh_dn_s = torch.randint(
        124, 128, (H, inter // 32), dtype=torch.uint8, device=device
    )
    sh_dn_w = pack_weight(sh_dn_q, sh_dn_s, recipe="mxfp8", k_alignment=sh_dn_k_align)

    w_router = (
        torch.randn((num_experts, H), dtype=torch.bfloat16, device=device) * 0.05
    ).contiguous()
    cb = torch.randn((num_experts,), dtype=torch.float32, device=device) * 0.1
    vcb = torch.randn((num_experts,), dtype=torch.float32, device=device) * 0.1

    return {
        "intermediate": inter,
        "prepared_moe": prepared_moe,
        "prepared_csf": prepared_csf,
        "rep": rep,
        "csf_w13_sfb": csf_dec.first.scales.storage,
        "csf_w2_sfb": csf_dec.second.scales.storage,
        "sh_gu_w": sh_gu_w,
        "sh_dn_w": sh_dn_w,
        "w_router": w_router,
        "cb": cb,
        "vcb": vcb,
        "w13_raw": w13_raw,
        "w13_sf": w13_sf,
        "w2_raw": w2_raw,
        "w2_sf": w2_sf,
        "sh_gu_q": sh_gu_q,
        "sh_gu_s": sh_gu_s,
        "sh_dn_q": sh_dn_q,
        "sh_dn_s": sh_dn_s,
    }


@pytest.fixture(scope="module")
def mega_fixtures():
    device = _require_sm120_188sm()
    layers = {
        384: _make_layer(384, device, intermediate=576, sh_dn_k_align=64),
        128: _make_layer(128, device, intermediate=576, sh_dn_k_align=64),
    }
    layers_768 = {
        384: _make_layer(384, device, intermediate=768, sh_dn_k_align=64),
        128: _make_layer(128, device, intermediate=768, sh_dn_k_align=64),
    }
    ws = torch.zeros(
        persistent_ffn_workspace_nbytes(576), dtype=torch.uint8, device=device
    )
    ws_768 = torch.zeros(
        persistent_ffn_workspace_nbytes(768), dtype=torch.uint8, device=device
    )
    lut = E2M1_LUT.to(device)
    yield {
        "device": device,
        "layers": layers,
        "layers_768": layers_768,
        "ws": ws,
        "ws_768": ws_768,
        "lut": lut,
    }
    layers.clear()
    layers_768.clear()
    torch.cuda.empty_cache()


def test_workspace_layout_and_validation_contracts():
    layout = persistent_ffn_workspace_layout()
    total = persistent_ffn_workspace_nbytes()
    assert total == PERSISTENT_FFN_WORKSPACE_BYTES
    assert total == layout["total"][1]
    assert total < 4 * 1024 * 1024
    for key in ("y_fp8_b12x", "y_fp8_ptx", "inter_fp8_b12x", "inter_sf", "ctrl"):
        assert layout[key][0] % 128 == 0

    layout_768 = persistent_ffn_workspace_layout(768)
    total_768 = persistent_ffn_workspace_nbytes(768)
    assert total_768 == layout_768["total"][1]
    assert total_768 > total
    assert total_768 < 4 * 1024 * 1024
    for key in ("y_fp8_b12x", "y_fp8_ptx", "inter_fp8_b12x", "inter_sf", "ctrl"):
        assert layout_768[key][0] % 128 == 0

    with pytest.raises(ValueError, match=r"supports \(384, 6\) or \(128, 3\)"):
        W4A8PersistentFFNMegakernel(256, 6, sm_count=188)
    with pytest.raises(ValueError, match="requires hidden=5120"):
        W4A8PersistentFFNMegakernel(384, 6, intermediate=640, sm_count=188)
    with pytest.raises(ValueError, match="ctas_per_sm must be 1 or 2"):
        W4A8PersistentFFNMegakernel(384, 6, ctas_per_sm=3, sm_count=188)
    with pytest.raises(ValueError, match="score_func must be"):
        W4A8PersistentFFNMegakernel(384, 6, score_func="softmax", sm_count=188)
    with pytest.raises(ValueError):
        persistent_ffn_workspace_nbytes(640)


def test_persistent_megakernels_resolve_sm_count_from_active_device(monkeypatch):
    from b12x.moe._shared.kernels.persistent_layer import _layout
    from b12x.moe._shared.kernels.trellismx_persistent_layer import (
        TrellisMXPostFFNMegakernel,
        TrellisMXPreFFNMegakernel,
    )
    from b12x.moe._shared.kernels.w4a8_persistent_layer import (
        W4A8PersistentLayerMegakernel,
    )

    factories = (
        ("ffn", lambda **kw: W4A8PersistentFFNMegakernel(384, 6, **kw)),
        ("layer", lambda **kw: W4A8PersistentLayerMegakernel(**kw)),
        ("trellis_pre", lambda **kw: TrellisMXPreFFNMegakernel(**kw)),
        ("trellis_post", lambda **kw: TrellisMXPostFFNMegakernel(**kw)),
    )

    # 1. Explicit sm_count validation (non-positive & bool) without CUDA.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    for name, build in factories:
        with pytest.raises(ValueError, match="sm_count is required"):
            build()
        for bad in (0, -1):
            with pytest.raises(ValueError, match="sm_count must be positive"):
                build(sm_count=bad)
        with pytest.raises(ValueError, match="sm_count must be an int"):
            build(sm_count=True)

    # 2. Structural checks run before sm_count resolution on W4A8PersistentFFNMegakernel.
    with pytest.raises(ValueError, match=r"supports \(384, 6\) or \(128, 3\)"):
        W4A8PersistentFFNMegakernel(256, 6)

    # 3. Dynamic active-device SM count across non-188-SM SM120 SKUs (170, 110, 84 SMs).
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    for sku_sms in (170, 110, 84):
        monkeypatch.setattr(_layout, "get_active_sm_count", lambda _dev, n=sku_sms: n)
        for name, build in factories:
            k = build(ctas_per_sm=2)
            assert k.sm_count == sku_sms, name
            assert k.grid_ctas == sku_sms * 2, name

    # 3b. Low-SM GPUs (48-SM GB10, 34-SM RTX PRO 2000) pick wave-aligned static Router
    # partitioning + low-SM FC1 split-K on max_rows=8 while undersized or multi-tg grids
    # fall back to cooperative Phase-0/Router dispatch.
    for low_sms in (48, 34):
        monkeypatch.setattr(_layout, "get_active_sm_count", lambda _dev, n=low_sms: n)
        for num_experts, top_k, exp_rsk in ((384, 6, 2), (128, 3, 5)):
            k_low = W4A8PersistentFFNMegakernel(num_experts, top_k, ctas_per_sm=2)
            assert k_low.sm_count == low_sms
            assert k_low.grid_ctas == low_sms * 2
            assert k_low.router_split_k == exp_rsk
            assert k_low.use_static_router_partition is True
            assert k_low.use_cooperative_phase0_router is False
            assert k_low.use_low_sm_fc1_split_k is True
            k_r96 = W4A8PersistentFFNMegakernel(
                num_experts, top_k, max_rows=96, ctas_per_sm=2
            )
            assert k_r96.use_static_router_partition is False
            assert k_r96.use_cooperative_phase0_router is True
            assert k_r96.use_low_sm_fc1_split_k is True
    k_tiny = W4A8PersistentFFNMegakernel(384, 6, ctas_per_sm=2, sm_count=12)
    assert k_tiny.router_split_k == 1
    assert k_tiny.use_static_router_partition is False
    assert k_tiny.use_cooperative_phase0_router is True
    assert k_tiny.use_low_sm_fc1_split_k is True
    k_high = W4A8PersistentFFNMegakernel(384, 6, ctas_per_sm=2, sm_count=188)
    assert k_high.router_split_k == 5
    assert k_high.use_static_router_partition is True
    assert k_high.use_cooperative_phase0_router is False
    assert k_high.use_low_sm_fc1_split_k is False

    # 4. Undersized derived grid (84 SMs * 1 CTA/SM < min_grid) fails closed on pre-FFN.
    monkeypatch.setattr(_layout, "get_active_sm_count", lambda _dev: 84)
    with pytest.raises(ValueError, match="grid_ctas"):
        TrellisMXPreFFNMegakernel(ctas_per_sm=1)


def test_persistent_megakernels_enforce_and_record_min_compute_sms(monkeypatch):
    from contextlib import nullcontext

    from b12x._lib.utils import device as device_utils
    from b12x._lib.utils.device import track_capture_min_compute_sms
    from b12x.moe._shared.kernels import (
        trellismx_persistent_layer as tmx_mod,
        w4a8_persistent_ffn as ffn_mod,
        w4a8_persistent_layer as layer_mod,
    )
    from b12x.moe._shared.kernels.persistent_layer._layout import (
        LAYER_HIDDEN,
        attach_compiled_meta,
    )
    from b12x.moe._shared.kernels.w4a8.weights import W4A8_DEFAULT_WEIGHT_PACK

    active_sms = {"value": 188}
    launched: list[object] = []

    monkeypatch.setattr(device_utils, "_offline_compile_active", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(
        device_utils,
        "_normalize_cuda_device",
        lambda _dev=None: (torch.device("cuda", 0), 0),
    )
    monkeypatch.setattr(
        device_utils,
        "get_active_sm_count",
        lambda _dev=None, stream=None, available_sms=None: (
            int(available_sms) if available_sms is not None else active_sms["value"]
        ),
    )
    monkeypatch.setattr(torch.cuda, "device", lambda _idx: nullcontext())
    for mod in (layer_mod, ffn_mod, tmx_mod):
        monkeypatch.setattr(mod, "current_cuda_stream", lambda: 0)
        monkeypatch.setattr(mod, "resolve_cuda_device_index", lambda _dev=None: 0)
        monkeypatch.setattr(
            mod,
            "run_compiled",
            lambda compiled, args: launched.append((compiled, len(args))),
        )

    class _CompiledHandle:
        pass

    dummy_u8 = torch.empty((128,), dtype=torch.uint8)
    y_norm = torch.empty((1, LAYER_HIDDEN), dtype=torch.bfloat16)
    out = torch.empty((1, LAYER_HIDDEN), dtype=torch.bfloat16)
    w_router = torch.empty((128, LAYER_HIDDEN), dtype=torch.bfloat16)
    sh_gu = torch.empty((1536, LAYER_HIDDEN), dtype=torch.uint8)
    sh_dn = torch.empty((LAYER_HIDDEN, 768), dtype=torch.uint8)
    ws_layer = torch.empty(
        (
            layer_mod.persistent_layer_workspace_nbytes(
                768, 8, oa=3072, full_tail=False
            ),
        ),
        dtype=torch.uint8,
    )
    ws_ffn = torch.empty(
        (ffn_mod.persistent_ffn_workspace_nbytes(768, 8),),
        dtype=torch.uint8,
    )
    ws_tmx = torch.empty(
        (
            tmx_mod.trellismx_persistent_layer_workspace_nbytes(
                1152, 8, full_tail=False
            ),
        ),
        dtype=torch.uint8,
    )
    sh_gu_tmx = torch.empty((2304, LAYER_HIDDEN), dtype=torch.uint8)
    sh_dn_tmx = torch.empty((LAYER_HIDDEN, 1152), dtype=torch.uint8)
    topk_ids = torch.empty((1, 3), dtype=torch.int32)
    topk_w = torch.empty((1, 3), dtype=torch.float32)

    def _make_handles(sm_count: int):
        layer_h = attach_compiled_meta(
            _CompiledHandle(),
            "w4a8_persistent_layer",
            {
                "device_index": 0,
                "mode": "ffn_only",
                "num_experts": 128,
                "top_k": 3,
                "hidden": LAYER_HIDDEN,
                "intermediate": 768,
                "oa": 3072,
                "max_rows": 8,
                "ctas_per_sm": 2,
                "sm_count": sm_count,
                "csf_inline": False,
                "weight_pack": W4A8_DEFAULT_WEIGHT_PACK,
                "world_size": 1,
                "fuse_post_mhc": False,
                "score_func": "sqrtsoftplus",
                "use_pdl": True,
                "two_shot_w0_min": layer_mod.PUSH_V2_TWO_SHOT_W0_MIN_M,
                "two_shot_w1_min": layer_mod.PUSH_V2_TWO_SHOT_W1_MIN_M,
                "inbox_max_rows": 8,
                "steer_enabled": False,
            },
        )
        ffn_h = attach_compiled_meta(
            _CompiledHandle(),
            "w4a8_persistent_ffn",
            {
                "device_index": 0,
                "num_experts": 128,
                "top_k": 3,
                "hidden": LAYER_HIDDEN,
                "intermediate": 768,
                "max_rows": 8,
                "ctas_per_sm": 2,
                "sm_count": sm_count,
                "use_pdl": True,
                "score_func": "sqrtsoftplus",
                "csf_inline": False,
                "weight_pack": W4A8_DEFAULT_WEIGHT_PACK,
                "world_size": 1,
                "fuse_post_mhc": False,
                "two_shot_w1_min": ffn_mod.PUSH_V2_TWO_SHOT_W1_MIN_M,
                "inbox_max_rows": 8,
                "steer_enabled": False,
            },
        )
        pre_h = attach_compiled_meta(
            _CompiledHandle(),
            "trellismx_pre_ffn",
            {
                "device_index": 0,
                "mode": "ffn_only",
                "num_experts": 128,
                "top_k": 3,
                "hidden": LAYER_HIDDEN,
                "intermediate": 1152,
                "oa": 4096,
                "max_rows": 8,
                "ctas_per_sm": 2,
                "sm_count": sm_count,
                "world_size": 1,
                "p8_input_mode": "1plane",
                "score_func": "sqrtsoftplus",
                "use_pdl": True,
                "two_shot_w0_min": tmx_mod.PUSH_V2_TWO_SHOT_W0_MIN_M,
                "inbox_max_rows": 8,
                "steer_enabled": False,
            },
        )
        post_h = attach_compiled_meta(
            _CompiledHandle(),
            "trellismx_post_ffn",
            {
                "device_index": 0,
                "num_experts": 128,
                "top_k": 3,
                "hidden": LAYER_HIDDEN,
                "max_rows": 8,
                "ctas_per_sm": 2,
                "sm_count": sm_count,
                "world_size": 1,
                "fp16_route_output": False,
                "has_shared_out": True,
                "fuse_post_mhc": False,
                "use_pdl": True,
                "inbox_max_rows": 8,
            },
        )
        return layer_h, ffn_h, pre_h, post_h

    def _call_all(sm_count: int, *, explicit_sm_count: int | None = None):
        layer_h, ffn_h, pre_h, post_h = _make_handles(sm_count)
        return (
            (
                "W4A8PersistentLayerMegakernel",
                lambda: layer_mod.launch_w4a8_persistent_layer(
                    mode="ffn_only",
                    y_norm=y_norm,
                    w_router=w_router,
                    correction_bias=dummy_u8,
                    w13_rp=dummy_u8,
                    w13_sfb=dummy_u8,
                    w2_rp=dummy_u8,
                    w2_sfb=dummy_u8,
                    sh_gu_vals=sh_gu,
                    sh_gu_scale_mma=dummy_u8,
                    sh_dn_vals=sh_dn,
                    sh_dn_scale_mma=dummy_u8,
                    ws=ws_layer,
                    combined_out=out,
                    max_rows=8,
                    ctas_per_sm=2,
                    sm_count=explicit_sm_count,
                    compiled=layer_h,
                ),
            ),
            (
                "W4A8PersistentFFNMegakernel",
                lambda: ffn_mod.launch_w4a8_persistent_ffn(
                    y_norm=y_norm,
                    w_router=w_router,
                    correction_bias=dummy_u8,
                    w13_rp=dummy_u8,
                    w13_sfb=dummy_u8,
                    w2_rp=dummy_u8,
                    w2_sfb=dummy_u8,
                    sh_gu_vals=sh_gu,
                    sh_gu_scale_mma=dummy_u8,
                    sh_dn_vals=sh_dn,
                    sh_dn_scale_mma=dummy_u8,
                    workspace=ws_ffn,
                    out=out,
                    top_k=3,
                    routed_scaling_factor=1.0,
                    max_rows=8,
                    ctas_per_sm=2,
                    sm_count=explicit_sm_count,
                    compiled=ffn_h,
                ),
            ),
            (
                "TrellisMXPreFFNMegakernel",
                lambda: tmx_mod.launch_trellismx_pre_ffn(
                    mode="ffn_only",
                    y_norm=y_norm,
                    w_router=w_router,
                    correction_bias=dummy_u8,
                    sh_gu_vals=sh_gu_tmx,
                    sh_gu_scale_mma=dummy_u8,
                    sh_dn_vals=sh_dn_tmx,
                    sh_dn_scale_mma=dummy_u8,
                    gate_up_suh=dummy_u8,
                    p8_packed_a=dummy_u8,
                    p8_scale_flat=dummy_u8,
                    topk_ids_out=topk_ids,
                    topk_weights_out=topk_w,
                    shared_out=out,
                    ws=ws_tmx,
                    max_rows=8,
                    ctas_per_sm=2,
                    sm_count=explicit_sm_count,
                    compiled=pre_h,
                ),
            ),
            (
                "TrellisMXPostFFNMegakernel",
                lambda: tmx_mod.launch_trellismx_post_ffn(
                    routes=dummy_u8,
                    topk_weights=topk_w,
                    topk_ids=topk_ids,
                    shared_out=out,
                    ws=ws_tmx,
                    combined_out=out,
                    num_experts=128,
                    full_tail=False,
                    max_rows=8,
                    ctas_per_sm=2,
                    sm_count=explicit_sm_count,
                    compiled=post_h,
                ),
            ),
        )

    # 1. 188-SM compiled 376-CTA kernels emit min_compute_sms=188 on a 188-SM host.
    active_sms["value"] = 188
    for owner, launch_fn in _call_all(188):
        launched.clear()
        with track_capture_min_compute_sms() as tracker:
            launch_fn()
        assert tracker["min_compute_sms"] == 188, owner
        assert len(launched) == 1, owner

    # 2. The same 188-SM (376-CTA) kernels must fail closed on a 110-SM RTX PRO 5000
    #    before run_compiled is invoked and without recording a graph floor.
    active_sms["value"] = 110
    for owner, launch_fn in _call_all(188):
        launched.clear()
        with track_capture_min_compute_sms() as tracker:
            with pytest.raises(
                ValueError,
                match=rf"{owner} requires 188 co-resident SMs.*exposes 110",
            ):
                launch_fn()
        assert tracker["min_compute_sms"] == 0, owner
        assert launched == [], owner

    # 3. 110-SM compiled 220-CTA kernels run on both 188-SM export hosts and 110-SM GPUs,
    #    recording min_compute_sms=110, and reject 84-SM partitions.
    for host_sms in (188, 110):
        active_sms["value"] = host_sms
        for owner, launch_fn in _call_all(110, explicit_sm_count=110):
            launched.clear()
            with track_capture_min_compute_sms() as tracker:
                launch_fn()
            assert tracker["min_compute_sms"] == 110, (owner, host_sms)
            assert len(launched) == 1, (owner, host_sms)

    active_sms["value"] = 84
    for owner, launch_fn in _call_all(110, explicit_sm_count=110):
        launched.clear()
        with pytest.raises(
            ValueError,
            match=rf"{owner} requires 110 co-resident SMs.*exposes 84",
        ):
            launch_fn()
        assert launched == [], owner

    # 4. launch_w4a8_persistent_layer validates sm_count against compiled metadata.
    active_sms["value"] = 188
    layer_h_188 = _make_handles(188)[0]
    with pytest.raises(ValueError, match="sm_count: compiled=188, launch=110"):
        layer_mod.launch_w4a8_persistent_layer(
            mode="ffn_only",
            y_norm=y_norm,
            w_router=w_router,
            correction_bias=dummy_u8,
            w13_rp=dummy_u8,
            w13_sfb=dummy_u8,
            w2_rp=dummy_u8,
            w2_sfb=dummy_u8,
            sh_gu_vals=sh_gu,
            sh_gu_scale_mma=dummy_u8,
            sh_dn_vals=sh_dn,
            sh_dn_scale_mma=dummy_u8,
            ws=ws_layer,
            combined_out=out,
            max_rows=8,
            ctas_per_sm=2,
            sm_count=110,
            compiled=layer_h_188,
        )

    # 5. require_persistent_min_compute_sms fails closed when metadata and sm_count are both absent.
    with pytest.raises(ValueError, match="missing persistent sm_count metadata"):
        layer_mod.require_persistent_min_compute_sms(
            lambda *args: None,
            "w4a8_persistent_layer",
            device=torch.device("cuda", 0),
            stream=0,
            sm_count=None,
        )


def test_launch_w4a8_persistent_ffn_lazy_sm_count_query(monkeypatch):
    """Avoid driver SM-count queries on precompiled launches and duplicate queries on compile."""
    from b12x.moe._shared.kernels import w4a8_persistent_ffn as ffn_mod

    sm_calls = []
    compile_calls = []
    floor_calls = []
    run_calls = []

    def _fake_active_sms(dev):
        sm_calls.append(dev)
        return 34

    def _fake_compile(*args, **kwargs):
        compile_calls.append((args, kwargs))
        return object()

    def _fake_require_sms(compiled, kind, *, device, stream, sm_count=None, owner=None):
        floor_calls.append((kind, sm_count, owner))
        return 34

    def _fake_run(compiled, call_args):
        run_calls.append((compiled, len(call_args)))

    class _DummyCtx:
        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    monkeypatch.setattr(ffn_mod, "resolve_cuda_device_index", lambda _dev: 0)
    monkeypatch.setattr(ffn_mod, "get_active_sm_count", _fake_active_sms)
    monkeypatch.setattr(ffn_mod, "compile_w4a8_persistent_ffn", _fake_compile)
    monkeypatch.setattr(ffn_mod, "validate_compiled_meta", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        ffn_mod, "require_persistent_min_compute_sms", _fake_require_sms
    )
    monkeypatch.setattr(ffn_mod, "run_compiled", _fake_run)
    monkeypatch.setattr(ffn_mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", lambda _idx: _DummyCtx())

    y_norm = torch.zeros((4, H), dtype=torch.bfloat16)
    out = torch.empty_like(y_norm)
    w_router = torch.zeros((384, H), dtype=torch.bfloat16)
    cb = torch.zeros((384,), dtype=torch.float32)
    dummy = torch.zeros((16,), dtype=torch.uint8)
    sh_gu_vals = torch.zeros((2 * N, H), dtype=torch.uint8)
    sh_dn_vals = torch.zeros((H, N), dtype=torch.uint8)
    ws = torch.zeros(persistent_ffn_workspace_nbytes(N, 8), dtype=torch.uint8)

    common = dict(
        y_norm=y_norm,
        w_router=w_router,
        correction_bias=cb,
        w13_rp=dummy,
        w13_sfb=dummy,
        w2_rp=dummy,
        w2_sfb=dummy,
        sh_gu_vals=sh_gu_vals,
        sh_gu_scale_mma=dummy,
        sh_dn_vals=sh_dn_vals,
        sh_dn_scale_mma=dummy,
        sh_dn_k_stride=N,
        workspace=ws,
        out=out,
        top_k=6,
        routed_scaling_factor=ROUTED_SCALE,
        intermediate=N,
        max_rows=8,
    )

    # 1. Precompiled launch with explicit ctas_per_sm performs zero SM-count queries.
    launch_w4a8_persistent_ffn(**common, ctas_per_sm=2, compiled=object())
    assert sm_calls == []
    assert len(run_calls) == 1
    assert len(floor_calls) == 1

    # 2. Uncompiled dense launch with ctas_per_sm=None queries once and forwards sm_count.
    launch_w4a8_persistent_ffn(**common, ctas_per_sm=None, csf_inline=False)
    assert sm_calls == [0]
    assert len(compile_calls) == 1
    assert compile_calls[0][1]["ctas_per_sm"] == 2
    assert compile_calls[0][1]["sm_count"] == 34
    assert len(floor_calls) == 2


@pytest.mark.parametrize("num_experts,top_k", [(384, 6), (128, 3)])
@pytest.mark.parametrize("csf_inline", [False, True])
@pytest.mark.parametrize("sm_count", [None, 34, 48])
def test_low_sm_cooperative_ffn_parity_and_graph_replay(
    num_experts: int, top_k: int, csf_inline: bool, sm_count: int | None
):
    """Validate low-SM persistent FFN parity and CUDA-graph self-reset without oversubscription."""
    device = _require_sm12x()
    active_sms = get_active_sm_count(device)
    if sm_count is not None and sm_count > active_sms:
        pytest.skip(f"sm_count={sm_count} exceeds active_sms={active_sms} on this GPU")
    layer = _make_layer(num_experts, device, intermediate=576, sh_dn_k_align=64)
    rep = layer["rep"]
    w13_sfb = layer["csf_w13_sfb"] if csf_inline else rep.w13_sfb
    w2_sfb = layer["csf_w2_sfb"] if csf_inline else rep.w2_sfb
    sh_gu = layer["sh_gu_w"]
    sh_dn = layer["sh_dn_w"]
    ws = torch.zeros(
        persistent_ffn_workspace_nbytes(576, 8), dtype=torch.uint8, device=device
    )
    lut = E2M1_LUT.to(device)

    for m_tokens in (1, 3, 4, 7, 8):
        torch.manual_seed(5000 + num_experts + m_tokens * 19 + int(csf_inline))
        y_norm = (
            torch.randn((m_tokens, H), dtype=torch.bfloat16, device=device) * 0.25
        ).contiguous()
        out = torch.empty_like(y_norm)
        launch_w4a8_persistent_ffn(
            y_norm=y_norm,
            w_router=layer["w_router"],
            correction_bias=layer["cb"],
            w13_rp=rep.w13_rp,
            w13_sfb=w13_sfb,
            w2_rp=rep.w2_rp,
            w2_sfb=w2_sfb,
            sh_gu_vals=sh_gu.weight.values,
            sh_gu_scale_mma=sh_gu.weight.scale_mma,
            sh_dn_vals=sh_dn.weight.values,
            sh_dn_scale_mma=sh_dn.weight.scale_mma,
            sh_dn_k_stride=sh_dn.padded_in_features,
            workspace=ws,
            out=out,
            top_k=top_k,
            routed_scaling_factor=ROUTED_SCALE,
            swiglu_limit=SWIGLU_LIMIT,
            intermediate=576,
            max_rows=8,
            ctas_per_sm=2,
            sm_count=sm_count,
            csf_inline=csf_inline,
        )
        torch.cuda.synchronize(device)
        ref = _ref_ffn(
            top_k=top_k,
            score_func="sqrtsoftplus",
            y_norm=y_norm,
            w_router=layer["w_router"],
            cb=layer["cb"],
            vcb=None,
            image_mask=None,
            num_valid_tokens=None,
            w13_raw=layer["w13_raw"],
            w13_sf=layer["w13_sf"],
            w2_raw=layer["w2_raw"],
            w2_sf=layer["w2_sf"],
            sh_gu_q=layer["sh_gu_q"],
            sh_gu_s=layer["sh_gu_s"],
            sh_dn_q=layer["sh_dn_q"],
            sh_dn_s=layer["sh_dn_s"],
            lut=lut,
        )
        cos = float(
            F.cosine_similarity(
                out.float().reshape(1, -1), ref.float().reshape(1, -1)
            ).item()
        )
        assert torch.isfinite(out).all()
        assert cos > 0.999, (
            f"cos too low for E={num_experts} M={m_tokens} sm={sm_count}: {cos}"
        )

    # Verify CUDA-graph self-reset determinism and num_valid_tokens=0 handling.
    y4 = (torch.randn((4, H), dtype=torch.bfloat16, device=device) * 0.25).contiguous()
    out_g = torch.empty_like(y4)
    nv = torch.tensor([4], dtype=torch.int32, device=device)

    def _run_step():
        launch_w4a8_persistent_ffn(
            y_norm=y4,
            w_router=layer["w_router"],
            correction_bias=layer["cb"],
            w13_rp=rep.w13_rp,
            w13_sfb=w13_sfb,
            w2_rp=rep.w2_rp,
            w2_sfb=w2_sfb,
            sh_gu_vals=sh_gu.weight.values,
            sh_gu_scale_mma=sh_gu.weight.scale_mma,
            sh_dn_vals=sh_dn.weight.values,
            sh_dn_scale_mma=sh_dn.weight.scale_mma,
            sh_dn_k_stride=sh_dn.padded_in_features,
            workspace=ws,
            out=out_g,
            top_k=top_k,
            routed_scaling_factor=ROUTED_SCALE,
            swiglu_limit=SWIGLU_LIMIT,
            num_valid_tokens=nv,
            intermediate=576,
            max_rows=8,
            ctas_per_sm=2,
            sm_count=sm_count,
            csf_inline=csf_inline,
        )

    _run_step()
    torch.cuda.synchronize(device)
    eager_ref = out_g.clone()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run_step()
    for _ in range(10):
        out_g.zero_()
        graph.replay()
    torch.cuda.synchronize(device)
    assert torch.equal(out_g, eager_ref)

    nv.fill_(0)
    out_g.fill_(7.0)
    graph.replay()
    torch.cuda.synchronize(device)
    assert (out_g == 0).all()

    nv.fill_(4)
    out_g.zero_()
    graph.replay()
    torch.cuda.synchronize(device)
    assert torch.equal(out_g, eager_ref)


def test_low_sm_true_cooperative_and_csf_splitk_parity():
    """Validate true cooperative Phase-0/Router dispatch (sm_count=12) and inline-CSF sk>1."""
    device = _require_sm12x()
    active_sms = get_active_sm_count(device)
    lut = E2M1_LUT.to(device)

    # 1. True cooperative Phase-0/Router dispatch (E=384, sm_count=12 -> grid=24 CTAs).
    if active_sms >= 12:
        k_coop = W4A8PersistentFFNMegakernel(
            384,
            6,
            intermediate=576,
            max_rows=8,
            ctas_per_sm=2,
            sm_count=12,
            csf_inline=True,
        )
        assert k_coop.use_cooperative_phase0_router is True
        assert k_coop.use_static_router_partition is False
        layer384 = _make_layer(384, device, intermediate=576, sh_dn_k_align=64)
        rep = layer384["rep"]
        sh_gu = layer384["sh_gu_w"]
        sh_dn = layer384["sh_dn_w"]
        ws8 = torch.zeros(
            persistent_ffn_workspace_nbytes(576, 8), dtype=torch.uint8, device=device
        )
        for m_tokens in (1, 4, 8):
            torch.manual_seed(7100 + m_tokens * 13)
            y_norm = (
                torch.randn((m_tokens, H), dtype=torch.bfloat16, device=device) * 0.25
            ).contiguous()
            out_csf = torch.empty_like(y_norm)
            out_dense = torch.empty_like(y_norm)
            for out_t, w13_sf_t, w2_sf_t, is_csf in (
                (out_csf, layer384["csf_w13_sfb"], layer384["csf_w2_sfb"], True),
                (out_dense, rep.w13_sfb, rep.w2_sfb, False),
            ):
                launch_w4a8_persistent_ffn(
                    y_norm=y_norm,
                    w_router=layer384["w_router"],
                    correction_bias=layer384["cb"],
                    w13_rp=rep.w13_rp,
                    w13_sfb=w13_sf_t,
                    w2_rp=rep.w2_rp,
                    w2_sfb=w2_sf_t,
                    sh_gu_vals=sh_gu.weight.values,
                    sh_gu_scale_mma=sh_gu.weight.scale_mma,
                    sh_dn_vals=sh_dn.weight.values,
                    sh_dn_scale_mma=sh_dn.weight.scale_mma,
                    sh_dn_k_stride=sh_dn.padded_in_features,
                    workspace=ws8,
                    out=out_t,
                    top_k=6,
                    routed_scaling_factor=ROUTED_SCALE,
                    swiglu_limit=SWIGLU_LIMIT,
                    intermediate=576,
                    max_rows=8,
                    ctas_per_sm=2,
                    sm_count=12,
                    csf_inline=is_csf,
                )
            torch.cuda.synchronize(device)
            ref = _ref_ffn(
                top_k=6,
                score_func="sqrtsoftplus",
                y_norm=y_norm,
                w_router=layer384["w_router"],
                cb=layer384["cb"],
                vcb=None,
                image_mask=None,
                num_valid_tokens=None,
                w13_raw=layer384["w13_raw"],
                w13_sf=layer384["w13_sf"],
                w2_raw=layer384["w2_raw"],
                w2_sf=layer384["w2_sf"],
                sh_gu_q=layer384["sh_gu_q"],
                sh_gu_s=layer384["sh_gu_s"],
                sh_dn_q=layer384["sh_dn_q"],
                sh_dn_s=layer384["sh_dn_s"],
                lut=lut,
            )
            cos = float(
                F.cosine_similarity(
                    out_csf.float().reshape(1, -1), ref.float().reshape(1, -1)
                ).item()
            )
            assert torch.isfinite(out_csf).all()
            assert cos > 0.999, f"cooperative sm=12 M={m_tokens} cos={cos}"
            assert torch.equal(out_csf, out_dense)
        del layer384, ws8
        torch.cuda.empty_cache()

    # 2. Inline-CSF FC1 split-K (sk=2) on max_rows=16 (E=128, K=3, N=576, M=1, sm=34).
    sm_sk = min(34, active_sms)
    if sm_sk >= 22:
        layer128 = _make_layer(128, device, intermediate=576, sh_dn_k_align=64)
        rep = layer128["rep"]
        sh_gu = layer128["sh_gu_w"]
        sh_dn = layer128["sh_dn_w"]
        ws16 = torch.zeros(
            persistent_ffn_workspace_nbytes(576, 16), dtype=torch.uint8, device=device
        )
        torch.manual_seed(7200)
        y1 = (
            torch.randn((1, H), dtype=torch.bfloat16, device=device) * 0.25
        ).contiguous()
        out_csf = torch.empty_like(y1)
        out_dense = torch.empty_like(y1)
        for out_t, w13_sf_t, w2_sf_t, is_csf in (
            (out_csf, layer128["csf_w13_sfb"], layer128["csf_w2_sfb"], True),
            (out_dense, rep.w13_sfb, rep.w2_sfb, False),
        ):
            launch_w4a8_persistent_ffn(
                y_norm=y1,
                w_router=layer128["w_router"],
                correction_bias=layer128["cb"],
                w13_rp=rep.w13_rp,
                w13_sfb=w13_sf_t,
                w2_rp=rep.w2_rp,
                w2_sfb=w2_sf_t,
                sh_gu_vals=sh_gu.weight.values,
                sh_gu_scale_mma=sh_gu.weight.scale_mma,
                sh_dn_vals=sh_dn.weight.values,
                sh_dn_scale_mma=sh_dn.weight.scale_mma,
                sh_dn_k_stride=sh_dn.padded_in_features,
                workspace=ws16,
                out=out_t,
                top_k=3,
                routed_scaling_factor=ROUTED_SCALE,
                swiglu_limit=SWIGLU_LIMIT,
                intermediate=576,
                max_rows=16,
                ctas_per_sm=2,
                sm_count=sm_sk,
                csf_inline=is_csf,
            )
        torch.cuda.synchronize(device)
        ref = _ref_ffn(
            top_k=3,
            score_func="sqrtsoftplus",
            y_norm=y1,
            w_router=layer128["w_router"],
            cb=layer128["cb"],
            vcb=None,
            image_mask=None,
            num_valid_tokens=None,
            w13_raw=layer128["w13_raw"],
            w13_sf=layer128["w13_sf"],
            w2_raw=layer128["w2_raw"],
            w2_sf=layer128["w2_sf"],
            sh_gu_q=layer128["sh_gu_q"],
            sh_gu_s=layer128["sh_gu_s"],
            sh_dn_q=layer128["sh_dn_q"],
            sh_dn_s=layer128["sh_dn_s"],
            lut=lut,
        )
        cos = float(
            F.cosine_similarity(
                out_csf.float().reshape(1, -1), ref.float().reshape(1, -1)
            ).item()
        )
        assert torch.isfinite(out_csf).all()
        assert cos > 0.999, f"csf split-K max_rows=16 sm={sm_sk} cos={cos}"
        assert torch.equal(out_csf, out_dense)


@pytest.mark.parametrize("intermediate", [576, 768])
@pytest.mark.parametrize("csf_inline", [False, True])
def test_low_sm_canonical_presplit_parity(intermediate: int, csf_inline: bool):
    """Verify bit-exact parity between standard and canonical_presplit on low-SM grids."""
    from b12x.moe._shared.kernels.w4a8.weights import (
        W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
        W4A8_WEIGHT_PACK_STANDARD,
    )

    device = _require_sm12x()
    sm_test = min(34, get_active_sm_count(device))
    num_experts, top_k = 128, 3
    layer = _make_layer(
        num_experts, device, intermediate=intermediate, sh_dn_k_align=64
    )
    plan = moe.plan_weights(
        source=moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
        activation=moe.ActivationSpec(
            mode="a8",
            nonlinearity="silu",
            io_dtype=torch.bfloat16,
            swiglu_limit=SWIGLU_LIMIT,
        ),
        geometry=moe.MoEGeometry(
            num_experts=num_experts, hidden_size=H, intermediate_size=intermediate
        ),
    )
    ones_e = torch.ones(num_experts, dtype=torch.float32, device=device)
    prep_pre = moe.prepare_weights(
        plan=plan,
        weights=moe.PackedWeights(
            w13=layer["w13_raw"].clone(),
            w2=layer["w2_raw"].clone(),
            w13_block_scales=layer["w13_sf"].view(torch.float8_e8m0fnu).clone(),
            w2_block_scales=layer["w2_sf"].view(torch.float8_e8m0fnu).clone(),
            w13_global_scales=ones_e,
            w2_global_scales=ones_e,
        ),
        w4a8_weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
    )
    rep_std = layer["rep"]
    rep_pre = prep_pre._impl.representation.value
    w13_sfb_std = layer["csf_w13_sfb"] if csf_inline else rep_std.w13_sfb
    w2_sfb_std = layer["csf_w2_sfb"] if csf_inline else rep_std.w2_sfb
    w13_sfb_pre = layer["csf_w13_sfb"] if csf_inline else rep_pre.w13_sfb
    w2_sfb_pre = layer["csf_w2_sfb"] if csf_inline else rep_pre.w2_sfb
    sh_gu = layer["sh_gu_w"]
    sh_dn = layer["sh_dn_w"]
    ws = torch.zeros(
        persistent_ffn_workspace_nbytes(intermediate, 8),
        dtype=torch.uint8,
        device=device,
    )

    for m_tokens in (1, 4):
        torch.manual_seed(8100 + intermediate + m_tokens * 7 + int(csf_inline))
        y_norm = (
            torch.randn((m_tokens, H), dtype=torch.bfloat16, device=device) * 0.25
        ).contiguous()
        out_std = torch.empty_like(y_norm)
        out_pre = torch.empty_like(y_norm)
        for out_t, rep_t, w13_sf_t, w2_sf_t, pack in (
            (out_std, rep_std, w13_sfb_std, w2_sfb_std, W4A8_WEIGHT_PACK_STANDARD),
            (
                out_pre,
                rep_pre,
                w13_sfb_pre,
                w2_sfb_pre,
                W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
            ),
        ):
            launch_w4a8_persistent_ffn(
                y_norm=y_norm,
                w_router=layer["w_router"],
                correction_bias=layer["cb"],
                w13_rp=rep_t.w13_rp,
                w13_sfb=w13_sf_t,
                w2_rp=rep_t.w2_rp,
                w2_sfb=w2_sf_t,
                sh_gu_vals=sh_gu.weight.values,
                sh_gu_scale_mma=sh_gu.weight.scale_mma,
                sh_dn_vals=sh_dn.weight.values,
                sh_dn_scale_mma=sh_dn.weight.scale_mma,
                sh_dn_k_stride=sh_dn.padded_in_features,
                workspace=ws,
                out=out_t,
                top_k=top_k,
                routed_scaling_factor=ROUTED_SCALE,
                swiglu_limit=SWIGLU_LIMIT,
                intermediate=intermediate,
                max_rows=8,
                ctas_per_sm=2,
                sm_count=sm_test,
                csf_inline=csf_inline,
                weight_pack=pack,
            )
        torch.cuda.synchronize(device)
        assert out_std.ne(0).any()
        assert torch.equal(out_std, out_pre), (
            f"canonical_presplit mismatch inter={intermediate} csf={csf_inline} M={m_tokens}"
        )


@pytest.mark.parametrize("num_experts,top_k", [(384, 6), (128, 3)])
@pytest.mark.parametrize("cps", [1, 2])
@pytest.mark.parametrize("use_pdl", [False, True])
@pytest.mark.parametrize("m_tokens", [1, 2, 4, 7, 8])
def test_parity_vs_pytorch_ref(
    mega_fixtures, num_experts: int, top_k: int, cps: int, use_pdl: bool, m_tokens: int
):
    device = mega_fixtures["device"]
    layer = mega_fixtures["layers"][num_experts]
    ws = mega_fixtures["ws"]
    lut = mega_fixtures["lut"]
    rep = layer["rep"]
    sh_gu = layer["sh_gu_w"]
    sh_dn = layer["sh_dn_w"]

    torch.manual_seed(1000 + num_experts + m_tokens * 17 + cps * 3 + int(use_pdl))
    y_norm = (
        torch.randn((m_tokens, H), dtype=torch.bfloat16, device=device) * 0.5
    ).contiguous()

    out_cute = torch.full((m_tokens, H), 321.0, dtype=torch.bfloat16, device=device)
    launch_w4a8_persistent_ffn(
        y_norm=y_norm,
        w_router=layer["w_router"],
        correction_bias=layer["cb"],
        w13_rp=rep.w13_rp,
        w13_sfb=rep.w13_sfb,
        w2_rp=rep.w2_rp,
        w2_sfb=rep.w2_sfb,
        sh_gu_vals=sh_gu.weight.values,
        sh_gu_scale_mma=sh_gu.weight.scale_mma,
        sh_dn_vals=sh_dn.weight.values,
        sh_dn_scale_mma=sh_dn.weight.scale_mma,
        sh_dn_k_stride=sh_dn.padded_in_features,
        workspace=ws,
        out=out_cute,
        top_k=top_k,
        routed_scaling_factor=ROUTED_SCALE,
        swiglu_limit=SWIGLU_LIMIT,
        ctas_per_sm=cps,
        use_pdl=use_pdl,
    )
    torch.cuda.synchronize(device)

    ref_torch = _ref_ffn(
        top_k=top_k,
        score_func="sqrtsoftplus",
        y_norm=y_norm,
        w_router=layer["w_router"],
        cb=layer["cb"],
        vcb=None,
        image_mask=None,
        num_valid_tokens=None,
        w13_raw=layer["w13_raw"],
        w13_sf=layer["w13_sf"],
        w2_raw=layer["w2_raw"],
        w2_sf=layer["w2_sf"],
        sh_gu_q=layer["sh_gu_q"],
        sh_gu_s=layer["sh_gu_s"],
        sh_dn_q=layer["sh_dn_q"],
        sh_dn_s=layer["sh_dn_s"],
        lut=lut,
    )
    cos_torch = float(
        F.cosine_similarity(
            out_cute.float().flatten().unsqueeze(0),
            ref_torch.float().flatten().unsqueeze(0),
        ).item()
    )
    assert cos_torch > 0.999, f"cos vs torch ref too low: {cos_torch}"


@pytest.mark.parametrize("num_experts,top_k", [(384, 6), (128, 3)])
@pytest.mark.parametrize("live_m", [0, 3, 7])
def test_vision_bias_image_mask_and_num_valid_tokens(
    mega_fixtures, num_experts: int, top_k: int, live_m: int
):
    device = mega_fixtures["device"]
    layer = mega_fixtures["layers"][num_experts]
    ws = mega_fixtures["ws"]
    lut = mega_fixtures["lut"]
    rep = layer["rep"]
    sh_gu = layer["sh_gu_w"]
    sh_dn = layer["sh_dn_w"]

    m_tokens = 8
    torch.manual_seed(777 + num_experts + live_m)
    y_norm = (
        torch.randn((m_tokens, H), dtype=torch.bfloat16, device=device) * 0.5
    ).contiguous()
    image_mask = torch.tensor(
        [i % 2 for i in range(m_tokens)], dtype=torch.uint8, device=device
    )
    num_valid = torch.tensor([live_m], dtype=torch.int32, device=device)

    out_cute = torch.full((m_tokens, H), 99.0, dtype=torch.bfloat16, device=device)
    launch_w4a8_persistent_ffn(
        y_norm=y_norm,
        w_router=layer["w_router"],
        correction_bias=layer["cb"],
        vision_correction_bias=layer["vcb"],
        image_mask=image_mask,
        num_valid_tokens=num_valid,
        w13_rp=rep.w13_rp,
        w13_sfb=rep.w13_sfb,
        w2_rp=rep.w2_rp,
        w2_sfb=rep.w2_sfb,
        sh_gu_vals=sh_gu.weight.values,
        sh_gu_scale_mma=sh_gu.weight.scale_mma,
        sh_dn_vals=sh_dn.weight.values,
        sh_dn_scale_mma=sh_dn.weight.scale_mma,
        sh_dn_k_stride=sh_dn.padded_in_features,
        workspace=ws,
        out=out_cute,
        top_k=top_k,
        routed_scaling_factor=ROUTED_SCALE,
        swiglu_limit=SWIGLU_LIMIT,
        ctas_per_sm=2,
        use_pdl=True,
    )
    torch.cuda.synchronize(device)

    if live_m < m_tokens:
        assert float(out_cute[live_m:].abs().max().item()) == 0.0

    ref_torch = _ref_ffn(
        top_k=top_k,
        score_func="sqrtsoftplus",
        y_norm=y_norm,
        w_router=layer["w_router"],
        cb=layer["cb"],
        vcb=layer["vcb"],
        image_mask=image_mask,
        num_valid_tokens=num_valid,
        w13_raw=layer["w13_raw"],
        w13_sf=layer["w13_sf"],
        w2_raw=layer["w2_raw"],
        w2_sf=layer["w2_sf"],
        sh_gu_q=layer["sh_gu_q"],
        sh_gu_s=layer["sh_gu_s"],
        sh_dn_q=layer["sh_dn_q"],
        sh_dn_s=layer["sh_dn_s"],
        lut=lut,
    )
    if live_m > 0:
        cos_torch = float(
            F.cosine_similarity(
                out_cute[:live_m].float().flatten().unsqueeze(0),
                ref_torch[:live_m].float().flatten().unsqueeze(0),
            ).item()
        )
        assert cos_torch > 0.999


def test_sigmoid_score_func_and_dynamic_m_sequence(mega_fixtures):
    device = mega_fixtures["device"]
    layer = mega_fixtures["layers"][384]
    ws = mega_fixtures["ws"]
    lut = mega_fixtures["lut"]
    rep = layer["rep"]
    sh_gu = layer["sh_gu_w"]
    sh_dn = layer["sh_dn_w"]

    # Dynamic M sequence reusing one self-resetting workspace with 0 host memset
    for m_tokens in (8, 1, 7, 3, 2, 5, 4, 8):
        torch.manual_seed(5500 + m_tokens)
        y_norm = (
            torch.randn((m_tokens, H), dtype=torch.bfloat16, device=device) * 0.5
        ).contiguous()
        out = torch.empty_like(y_norm)
        launch_w4a8_persistent_ffn(
            y_norm=y_norm,
            w_router=layer["w_router"],
            correction_bias=layer["cb"],
            w13_rp=rep.w13_rp,
            w13_sfb=rep.w13_sfb,
            w2_rp=rep.w2_rp,
            w2_sfb=rep.w2_sfb,
            sh_gu_vals=sh_gu.weight.values,
            sh_gu_scale_mma=sh_gu.weight.scale_mma,
            sh_dn_vals=sh_dn.weight.values,
            sh_dn_scale_mma=sh_dn.weight.scale_mma,
            sh_dn_k_stride=sh_dn.padded_in_features,
            workspace=ws,
            out=out,
            top_k=6,
            routed_scaling_factor=ROUTED_SCALE,
            swiglu_limit=SWIGLU_LIMIT,
            ctas_per_sm=2,
            use_pdl=True,
            score_func="sigmoid",
        )
        torch.cuda.synchronize(device)
        ref = _ref_ffn(
            top_k=6,
            score_func="sigmoid",
            y_norm=y_norm,
            w_router=layer["w_router"],
            cb=layer["cb"],
            vcb=None,
            image_mask=None,
            num_valid_tokens=None,
            w13_raw=layer["w13_raw"],
            w13_sf=layer["w13_sf"],
            w2_raw=layer["w2_raw"],
            w2_sf=layer["w2_sf"],
            sh_gu_q=layer["sh_gu_q"],
            sh_gu_s=layer["sh_gu_s"],
            sh_dn_q=layer["sh_dn_q"],
            sh_dn_s=layer["sh_dn_s"],
            lut=lut,
        )
        cos = float(
            F.cosine_similarity(
                out.float().flatten().unsqueeze(0),
                ref.float().flatten().unsqueeze(0),
            ).item()
        )
        assert cos > 0.999, f"sigmoid dynamic M={m_tokens} cos={cos}"


@pytest.mark.parametrize("num_experts,top_k", [(384, 6), (128, 3)])
@pytest.mark.parametrize("cps", [1, 2])
def test_cuda_graph_50x_replay_bit_exact_self_reset(
    mega_fixtures, num_experts: int, top_k: int, cps: int
):
    device = mega_fixtures["device"]
    layer = mega_fixtures["layers"][num_experts]
    ws = mega_fixtures["ws"]
    rep = layer["rep"]
    sh_gu = layer["sh_gu_w"]
    sh_dn = layer["sh_dn_w"]

    m_tokens = 8
    torch.manual_seed(9000 + num_experts + cps)
    y_norm = (
        torch.randn((m_tokens, H), dtype=torch.bfloat16, device=device) * 0.5
    ).contiguous()
    num_valid = torch.tensor([6], dtype=torch.int32, device=device)
    out = torch.zeros((m_tokens, H), dtype=torch.bfloat16, device=device)

    def _run():
        launch_w4a8_persistent_ffn(
            y_norm=y_norm,
            w_router=layer["w_router"],
            correction_bias=layer["cb"],
            num_valid_tokens=num_valid,
            w13_rp=rep.w13_rp,
            w13_sfb=rep.w13_sfb,
            w2_rp=rep.w2_rp,
            w2_sfb=rep.w2_sfb,
            sh_gu_vals=sh_gu.weight.values,
            sh_gu_scale_mma=sh_gu.weight.scale_mma,
            sh_dn_vals=sh_dn.weight.values,
            sh_dn_scale_mma=sh_dn.weight.scale_mma,
            sh_dn_k_stride=sh_dn.padded_in_features,
            workspace=ws,
            out=out,
            top_k=top_k,
            routed_scaling_factor=ROUTED_SCALE,
            swiglu_limit=SWIGLU_LIMIT,
            ctas_per_sm=cps,
            use_pdl=True,
        )

    _run()
    torch.cuda.synchronize(device)
    ref_eager = out.clone()

    stream = torch.cuda.Stream(device=device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        _run()
    torch.cuda.synchronize(device)

    # 50x back-to-back graph replays with ZERO host memset between replays!
    with torch.cuda.stream(stream):
        for _ in range(50):
            graph.replay()
    torch.cuda.synchronize(device)
    assert torch.equal(out, ref_eager), "bit drift across 50x CUDA-graph replays"

    # Also test mutating num_valid_tokens device buffer without recapturing graph
    num_valid.fill_(3)
    with torch.cuda.stream(stream):
        graph.replay()
    torch.cuda.synchronize(device)
    assert float(out[3:].abs().max().item()) == 0.0
    assert torch.equal(out[:3], ref_eager[:3])


@pytest.mark.parametrize("num_experts,top_k", [(384, 6), (128, 3)])
@pytest.mark.parametrize("cps", [1, 2])
@pytest.mark.parametrize("m_tokens", [1, 4, 8])
def test_csf_inline_bit_exact_vs_dense_and_pytorch(
    mega_fixtures, num_experts: int, top_k: int, cps: int, m_tokens: int
):
    device = mega_fixtures["device"]
    layer = mega_fixtures["layers"][num_experts]
    ws = mega_fixtures["ws"]
    lut = mega_fixtures["lut"]
    rep = layer["rep"]
    sh_gu = layer["sh_gu_w"]
    sh_dn = layer["sh_dn_w"]

    torch.manual_seed(12000 + num_experts + m_tokens * 31 + cps * 7)
    y_norm = (
        torch.randn((m_tokens, H), dtype=torch.bfloat16, device=device) * 0.5
    ).contiguous()

    out_dense = torch.full((m_tokens, H), 123.0, dtype=torch.bfloat16, device=device)
    out_csf = torch.full((m_tokens, H), -123.0, dtype=torch.bfloat16, device=device)
    launch_w4a8_persistent_ffn(
        y_norm=y_norm,
        w_router=layer["w_router"],
        correction_bias=layer["cb"],
        w13_rp=rep.w13_rp,
        w13_sfb=rep.w13_sfb,
        w2_rp=rep.w2_rp,
        w2_sfb=rep.w2_sfb,
        sh_gu_vals=sh_gu.weight.values,
        sh_gu_scale_mma=sh_gu.weight.scale_mma,
        sh_dn_vals=sh_dn.weight.values,
        sh_dn_scale_mma=sh_dn.weight.scale_mma,
        sh_dn_k_stride=sh_dn.padded_in_features,
        workspace=ws,
        out=out_dense,
        top_k=top_k,
        routed_scaling_factor=ROUTED_SCALE,
        swiglu_limit=SWIGLU_LIMIT,
        ctas_per_sm=cps,
        use_pdl=True,
        csf_inline=False,
    )
    launch_w4a8_persistent_ffn(
        y_norm=y_norm,
        w_router=layer["w_router"],
        correction_bias=layer["cb"],
        w13_rp=rep.w13_rp,
        w13_sfb=layer["csf_w13_sfb"],
        w2_rp=rep.w2_rp,
        w2_sfb=layer["csf_w2_sfb"],
        sh_gu_vals=sh_gu.weight.values,
        sh_gu_scale_mma=sh_gu.weight.scale_mma,
        sh_dn_vals=sh_dn.weight.values,
        sh_dn_scale_mma=sh_dn.weight.scale_mma,
        sh_dn_k_stride=sh_dn.padded_in_features,
        workspace=ws,
        out=out_csf,
        top_k=top_k,
        routed_scaling_factor=ROUTED_SCALE,
        swiglu_limit=SWIGLU_LIMIT,
        ctas_per_sm=cps,
        use_pdl=True,
        csf_inline=True,
    )
    torch.cuda.synchronize(device)

    assert torch.equal(out_csf, out_dense), (
        "expected bit-exact parity for csf_inline=True"
    )

    ref_torch = _ref_ffn(
        top_k=top_k,
        score_func="sqrtsoftplus",
        y_norm=y_norm,
        w_router=layer["w_router"],
        cb=layer["cb"],
        vcb=None,
        image_mask=None,
        num_valid_tokens=None,
        w13_raw=layer["w13_raw"],
        w13_sf=layer["w13_sf"],
        w2_raw=layer["w2_raw"],
        w2_sf=layer["w2_sf"],
        sh_gu_q=layer["sh_gu_q"],
        sh_gu_s=layer["sh_gu_s"],
        sh_dn_q=layer["sh_dn_q"],
        sh_dn_s=layer["sh_dn_s"],
        lut=lut,
    )
    cos_torch = float(
        F.cosine_similarity(
            out_csf.float().flatten().unsqueeze(0),
            ref_torch.float().flatten().unsqueeze(0),
        ).item()
    )
    assert cos_torch > 0.999, f"csf_inline cos vs torch ref too low: {cos_torch}"


@pytest.mark.parametrize("num_experts,top_k", [(384, 6), (128, 3)])
@pytest.mark.parametrize("cps", [1, 2])
def test_csf_inline_cuda_graph_50x_replay(
    mega_fixtures, num_experts: int, top_k: int, cps: int
):
    device = mega_fixtures["device"]
    layer = mega_fixtures["layers"][num_experts]
    ws = mega_fixtures["ws"]
    rep = layer["rep"]
    sh_gu = layer["sh_gu_w"]
    sh_dn = layer["sh_dn_w"]

    m_tokens = 8
    torch.manual_seed(19000 + num_experts + cps)
    y_norm = (
        torch.randn((m_tokens, H), dtype=torch.bfloat16, device=device) * 0.5
    ).contiguous()
    num_valid = torch.tensor([5], dtype=torch.int32, device=device)
    out = torch.zeros((m_tokens, H), dtype=torch.bfloat16, device=device)

    def _run():
        launch_w4a8_persistent_ffn(
            y_norm=y_norm,
            w_router=layer["w_router"],
            correction_bias=layer["cb"],
            num_valid_tokens=num_valid,
            w13_rp=rep.w13_rp,
            w13_sfb=layer["csf_w13_sfb"],
            w2_rp=rep.w2_rp,
            w2_sfb=layer["csf_w2_sfb"],
            sh_gu_vals=sh_gu.weight.values,
            sh_gu_scale_mma=sh_gu.weight.scale_mma,
            sh_dn_vals=sh_dn.weight.values,
            sh_dn_scale_mma=sh_dn.weight.scale_mma,
            sh_dn_k_stride=sh_dn.padded_in_features,
            workspace=ws,
            out=out,
            top_k=top_k,
            routed_scaling_factor=ROUTED_SCALE,
            swiglu_limit=SWIGLU_LIMIT,
            ctas_per_sm=cps,
            use_pdl=True,
            csf_inline=True,
        )

    _run()
    torch.cuda.synchronize(device)
    ref_eager = out.clone()

    stream = torch.cuda.Stream(device=device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        _run()
    torch.cuda.synchronize(device)

    with torch.cuda.stream(stream):
        for _ in range(50):
            graph.replay()
    torch.cuda.synchronize(device)
    assert torch.equal(out, ref_eager), (
        "csf_inline bit drift across 50x CUDA-graph replays"
    )

    num_valid.fill_(2)
    with torch.cuda.stream(stream):
        graph.replay()
    torch.cuda.synchronize(device)
    assert float(out[2:].abs().max().item()) == 0.0
    assert torch.equal(out[:2], ref_eager[:2])


@pytest.mark.parametrize("num_experts,top_k", [(384, 6), (128, 3)])
@pytest.mark.parametrize("cps", [1, 2])
@pytest.mark.parametrize("use_pdl", [False, True])
@pytest.mark.parametrize("m_tokens", [1, 2, 4, 7, 8])
def test_tp3_n768_parity_and_csf_bit_exact(
    mega_fixtures, num_experts: int, top_k: int, cps: int, use_pdl: bool, m_tokens: int
):
    device = mega_fixtures["device"]
    layer = mega_fixtures["layers_768"][num_experts]
    ws = mega_fixtures["ws_768"]
    lut = mega_fixtures["lut"]
    rep = layer["rep"]
    sh_gu = layer["sh_gu_w"]
    sh_dn = layer["sh_dn_w"]

    torch.manual_seed(30000 + num_experts + m_tokens * 23 + cps * 5 + int(use_pdl))
    y_norm = (
        torch.randn((m_tokens, H), dtype=torch.bfloat16, device=device) * 0.5
    ).contiguous()

    out_dense = torch.full((m_tokens, H), 321.0, dtype=torch.bfloat16, device=device)
    out_csf = torch.full((m_tokens, H), -321.0, dtype=torch.bfloat16, device=device)
    launch_w4a8_persistent_ffn(
        y_norm=y_norm,
        w_router=layer["w_router"],
        correction_bias=layer["cb"],
        w13_rp=rep.w13_rp,
        w13_sfb=rep.w13_sfb,
        w2_rp=rep.w2_rp,
        w2_sfb=rep.w2_sfb,
        sh_gu_vals=sh_gu.weight.values,
        sh_gu_scale_mma=sh_gu.weight.scale_mma,
        sh_dn_vals=sh_dn.weight.values,
        sh_dn_scale_mma=sh_dn.weight.scale_mma,
        sh_dn_k_stride=sh_dn.padded_in_features,
        workspace=ws,
        out=out_dense,
        top_k=top_k,
        routed_scaling_factor=ROUTED_SCALE,
        swiglu_limit=SWIGLU_LIMIT,
        ctas_per_sm=cps,
        use_pdl=use_pdl,
        csf_inline=False,
    )
    launch_w4a8_persistent_ffn(
        y_norm=y_norm,
        w_router=layer["w_router"],
        correction_bias=layer["cb"],
        w13_rp=rep.w13_rp,
        w13_sfb=layer["csf_w13_sfb"],
        w2_rp=rep.w2_rp,
        w2_sfb=layer["csf_w2_sfb"],
        sh_gu_vals=sh_gu.weight.values,
        sh_gu_scale_mma=sh_gu.weight.scale_mma,
        sh_dn_vals=sh_dn.weight.values,
        sh_dn_scale_mma=sh_dn.weight.scale_mma,
        sh_dn_k_stride=sh_dn.padded_in_features,
        workspace=ws,
        out=out_csf,
        top_k=top_k,
        routed_scaling_factor=ROUTED_SCALE,
        swiglu_limit=SWIGLU_LIMIT,
        ctas_per_sm=cps,
        use_pdl=use_pdl,
        csf_inline=True,
    )
    torch.cuda.synchronize(device)

    assert torch.equal(out_csf, out_dense), (
        "expected bit-exact parity for N=768 csf_inline=True vs dense"
    )

    ref_torch = _ref_ffn(
        top_k=top_k,
        score_func="sqrtsoftplus",
        y_norm=y_norm,
        w_router=layer["w_router"],
        cb=layer["cb"],
        vcb=None,
        image_mask=None,
        num_valid_tokens=None,
        w13_raw=layer["w13_raw"],
        w13_sf=layer["w13_sf"],
        w2_raw=layer["w2_raw"],
        w2_sf=layer["w2_sf"],
        sh_gu_q=layer["sh_gu_q"],
        sh_gu_s=layer["sh_gu_s"],
        sh_dn_q=layer["sh_dn_q"],
        sh_dn_s=layer["sh_dn_s"],
        lut=lut,
    )
    cos_torch = float(
        F.cosine_similarity(
            out_dense.float().flatten().unsqueeze(0),
            ref_torch.float().flatten().unsqueeze(0),
        ).item()
    )
    assert cos_torch > 0.999, f"N=768 cos vs torch ref too low: {cos_torch}"


@pytest.mark.parametrize("num_experts,top_k", [(384, 6), (128, 3)])
@pytest.mark.parametrize("live_m", [0, 3, 7])
def test_tp3_n768_vision_bias_image_mask_and_num_valid_tokens(
    mega_fixtures, num_experts: int, top_k: int, live_m: int
):
    device = mega_fixtures["device"]
    layer = mega_fixtures["layers_768"][num_experts]
    ws = mega_fixtures["ws_768"]
    lut = mega_fixtures["lut"]
    rep = layer["rep"]
    sh_gu = layer["sh_gu_w"]
    sh_dn = layer["sh_dn_w"]

    m_tokens = 8
    torch.manual_seed(37777 + num_experts + live_m)
    y_norm = (
        torch.randn((m_tokens, H), dtype=torch.bfloat16, device=device) * 0.5
    ).contiguous()
    image_mask = torch.tensor(
        [i % 2 for i in range(m_tokens)], dtype=torch.uint8, device=device
    )
    num_valid = torch.tensor([live_m], dtype=torch.int32, device=device)

    out_dense = torch.full((m_tokens, H), 99.0, dtype=torch.bfloat16, device=device)
    out_csf = torch.full((m_tokens, H), -99.0, dtype=torch.bfloat16, device=device)
    launch_w4a8_persistent_ffn(
        y_norm=y_norm,
        w_router=layer["w_router"],
        correction_bias=layer["cb"],
        vision_correction_bias=layer["vcb"],
        image_mask=image_mask,
        num_valid_tokens=num_valid,
        w13_rp=rep.w13_rp,
        w13_sfb=rep.w13_sfb,
        w2_rp=rep.w2_rp,
        w2_sfb=rep.w2_sfb,
        sh_gu_vals=sh_gu.weight.values,
        sh_gu_scale_mma=sh_gu.weight.scale_mma,
        sh_dn_vals=sh_dn.weight.values,
        sh_dn_scale_mma=sh_dn.weight.scale_mma,
        sh_dn_k_stride=sh_dn.padded_in_features,
        workspace=ws,
        out=out_dense,
        top_k=top_k,
        routed_scaling_factor=ROUTED_SCALE,
        swiglu_limit=SWIGLU_LIMIT,
        ctas_per_sm=2,
        use_pdl=True,
        csf_inline=False,
    )
    launch_w4a8_persistent_ffn(
        y_norm=y_norm,
        w_router=layer["w_router"],
        correction_bias=layer["cb"],
        vision_correction_bias=layer["vcb"],
        image_mask=image_mask,
        num_valid_tokens=num_valid,
        w13_rp=rep.w13_rp,
        w13_sfb=layer["csf_w13_sfb"],
        w2_rp=rep.w2_rp,
        w2_sfb=layer["csf_w2_sfb"],
        sh_gu_vals=sh_gu.weight.values,
        sh_gu_scale_mma=sh_gu.weight.scale_mma,
        sh_dn_vals=sh_dn.weight.values,
        sh_dn_scale_mma=sh_dn.weight.scale_mma,
        sh_dn_k_stride=sh_dn.padded_in_features,
        workspace=ws,
        out=out_csf,
        top_k=top_k,
        routed_scaling_factor=ROUTED_SCALE,
        swiglu_limit=SWIGLU_LIMIT,
        ctas_per_sm=2,
        use_pdl=True,
        csf_inline=True,
    )
    torch.cuda.synchronize(device)

    assert torch.equal(out_dense, out_csf)
    if live_m < m_tokens:
        assert float(out_dense[live_m:].abs().max().item()) == 0.0

    ref_torch = _ref_ffn(
        top_k=top_k,
        score_func="sqrtsoftplus",
        y_norm=y_norm,
        w_router=layer["w_router"],
        cb=layer["cb"],
        vcb=layer["vcb"],
        image_mask=image_mask,
        num_valid_tokens=num_valid,
        w13_raw=layer["w13_raw"],
        w13_sf=layer["w13_sf"],
        w2_raw=layer["w2_raw"],
        w2_sf=layer["w2_sf"],
        sh_gu_q=layer["sh_gu_q"],
        sh_gu_s=layer["sh_gu_s"],
        sh_dn_q=layer["sh_dn_q"],
        sh_dn_s=layer["sh_dn_s"],
        lut=lut,
    )
    if live_m > 0:
        cos_torch = float(
            F.cosine_similarity(
                out_dense[:live_m].float().flatten().unsqueeze(0),
                ref_torch[:live_m].float().flatten().unsqueeze(0),
            ).item()
        )
        assert cos_torch > 0.999


def test_tp3_n768_sigmoid_score_func_and_dynamic_m_sequence(mega_fixtures):
    device = mega_fixtures["device"]
    layer = mega_fixtures["layers_768"][384]
    ws = mega_fixtures["ws_768"]
    lut = mega_fixtures["lut"]
    rep = layer["rep"]
    sh_gu = layer["sh_gu_w"]
    sh_dn = layer["sh_dn_w"]

    for m_tokens in (8, 1, 7, 3, 2, 5, 4, 8):
        torch.manual_seed(45500 + m_tokens)
        y_norm = (
            torch.randn((m_tokens, H), dtype=torch.bfloat16, device=device) * 0.5
        ).contiguous()
        out = torch.empty_like(y_norm)
        launch_w4a8_persistent_ffn(
            y_norm=y_norm,
            w_router=layer["w_router"],
            correction_bias=layer["cb"],
            w13_rp=rep.w13_rp,
            w13_sfb=rep.w13_sfb,
            w2_rp=rep.w2_rp,
            w2_sfb=rep.w2_sfb,
            sh_gu_vals=sh_gu.weight.values,
            sh_gu_scale_mma=sh_gu.weight.scale_mma,
            sh_dn_vals=sh_dn.weight.values,
            sh_dn_scale_mma=sh_dn.weight.scale_mma,
            sh_dn_k_stride=sh_dn.padded_in_features,
            workspace=ws,
            out=out,
            top_k=6,
            routed_scaling_factor=ROUTED_SCALE,
            swiglu_limit=SWIGLU_LIMIT,
            ctas_per_sm=2,
            use_pdl=True,
            score_func="sigmoid",
        )
        torch.cuda.synchronize(device)
        ref = _ref_ffn(
            top_k=6,
            score_func="sigmoid",
            y_norm=y_norm,
            w_router=layer["w_router"],
            cb=layer["cb"],
            vcb=None,
            image_mask=None,
            num_valid_tokens=None,
            w13_raw=layer["w13_raw"],
            w13_sf=layer["w13_sf"],
            w2_raw=layer["w2_raw"],
            w2_sf=layer["w2_sf"],
            sh_gu_q=layer["sh_gu_q"],
            sh_gu_s=layer["sh_gu_s"],
            sh_dn_q=layer["sh_dn_q"],
            sh_dn_s=layer["sh_dn_s"],
            lut=lut,
        )
        cos = float(
            F.cosine_similarity(
                out.float().flatten().unsqueeze(0),
                ref.float().flatten().unsqueeze(0),
            ).item()
        )
        assert cos > 0.999, f"N=768 sigmoid dynamic M={m_tokens} cos={cos}"


@pytest.mark.parametrize("num_experts,top_k", [(384, 6), (128, 3)])
@pytest.mark.parametrize("cps", [1, 2])
@pytest.mark.parametrize("csf_inline", [False, True])
def test_tp3_n768_cuda_graph_50x_replay(
    mega_fixtures, num_experts: int, top_k: int, cps: int, csf_inline: bool
):
    device = mega_fixtures["device"]
    layer = mega_fixtures["layers_768"][num_experts]
    ws = mega_fixtures["ws_768"]
    rep = layer["rep"]
    sh_gu = layer["sh_gu_w"]
    sh_dn = layer["sh_dn_w"]

    m_tokens = 8
    torch.manual_seed(59000 + num_experts + cps * 10 + int(csf_inline))
    y_norm = (
        torch.randn((m_tokens, H), dtype=torch.bfloat16, device=device) * 0.5
    ).contiguous()
    num_valid = torch.tensor([6], dtype=torch.int32, device=device)
    out = torch.zeros((m_tokens, H), dtype=torch.bfloat16, device=device)

    def _run():
        launch_w4a8_persistent_ffn(
            y_norm=y_norm,
            w_router=layer["w_router"],
            correction_bias=layer["cb"],
            num_valid_tokens=num_valid,
            w13_rp=rep.w13_rp,
            w13_sfb=layer["csf_w13_sfb"] if csf_inline else rep.w13_sfb,
            w2_rp=rep.w2_rp,
            w2_sfb=layer["csf_w2_sfb"] if csf_inline else rep.w2_sfb,
            sh_gu_vals=sh_gu.weight.values,
            sh_gu_scale_mma=sh_gu.weight.scale_mma,
            sh_dn_vals=sh_dn.weight.values,
            sh_dn_scale_mma=sh_dn.weight.scale_mma,
            sh_dn_k_stride=sh_dn.padded_in_features,
            workspace=ws,
            out=out,
            top_k=top_k,
            routed_scaling_factor=ROUTED_SCALE,
            swiglu_limit=SWIGLU_LIMIT,
            ctas_per_sm=cps,
            use_pdl=True,
            csf_inline=csf_inline,
        )

    _run()
    torch.cuda.synchronize(device)
    ref_eager = out.clone()

    stream = torch.cuda.Stream(device=device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        _run()
    torch.cuda.synchronize(device)

    with torch.cuda.stream(stream):
        for _ in range(50):
            graph.replay()
    torch.cuda.synchronize(device)
    assert torch.equal(out, ref_eager), (
        f"N=768 (csf_inline={csf_inline}) bit drift across 50x CUDA-graph replays"
    )

    num_valid.fill_(3)
    with torch.cuda.stream(stream):
        graph.replay()
    torch.cuda.synchronize(device)
    assert float(out[3:].abs().max().item()) == 0.0
    assert torch.equal(out[:3], ref_eager[:3])


# =============================================================================
# Phase A Expanded Verification: M=1..96, TP=3/4, Draft, skip_pad, Post-mHC, 3-GPU Push-v2
# =============================================================================


def _ref_ffn_with_positions(
    *,
    top_k: int,
    score_func: str,
    y_norm: torch.Tensor,
    w_router: torch.Tensor,
    cb: torch.Tensor,
    positions: torch.Tensor | None,
    w13_raw: torch.Tensor,
    w13_sf: torch.Tensor,
    w2_raw: torch.Tensor,
    w2_sf: torch.Tensor,
    sh_gu_q: torch.Tensor,
    sh_gu_s: torch.Tensor,
    sh_dn_q: torch.Tensor,
    sh_dn_s: torch.Tensor,
    lut: torch.Tensor,
) -> torch.Tensor:
    out = _ref_ffn(
        top_k=top_k,
        score_func=score_func,
        y_norm=y_norm,
        w_router=w_router,
        cb=cb,
        vcb=None,
        image_mask=None,
        num_valid_tokens=None,
        w13_raw=w13_raw,
        w13_sf=w13_sf,
        w2_raw=w2_raw,
        w2_sf=w2_sf,
        sh_gu_q=sh_gu_q,
        sh_gu_s=sh_gu_s,
        sh_dn_q=sh_dn_q,
        sh_dn_s=sh_dn_s,
        lut=lut,
    )
    if positions is not None:
        pad_mask = positions < 0
        if pad_mask.any():
            out = out.clone()
            out[pad_mask] = 0
    return out


def _unswizzle_mxfp8_scale_mma(
    smma_u8: torch.Tensor, m_tokens: int, hidden: int
) -> torch.Tensor:
    """Inverse of b12x MMA swizzled scale layout -> [m_tokens, hidden // 32] uint8."""
    k_tiles = hidden // 128
    m_tiles = (m_tokens + 127) // 128
    raw = smma_u8[: m_tiles * k_tiles * 512].view(m_tiles, k_tiles, 32, 4, 4)
    # mma_r32 = tok & 31, mma_r4 = (tok >> 5) & 3, mma_k4 = group & 3
    grid = raw.permute(0, 3, 2, 1, 4).reshape(m_tiles * 128, k_tiles * 4)
    return grid[:m_tokens].contiguous()


@pytest.mark.parametrize("intermediate", [768, 576])
@pytest.mark.parametrize("num_experts,top_k", [(384, 6), (128, 3)])
@pytest.mark.parametrize("m_tokens", [1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96])
def test_m1_to_m96_tp3_and_tp4_target_and_draft_dense_and_csf(
    mega_fixtures,
    intermediate: int,
    num_experts: int,
    top_k: int,
    m_tokens: int,
):
    device = mega_fixtures["device"]
    layer_map = (
        mega_fixtures["layers_768"] if intermediate == 768 else mega_fixtures["layers"]
    )
    layer = layer_map[num_experts]
    lut = mega_fixtures["lut"]
    rep = layer["rep"]
    sh_gu = layer["sh_gu_w"]
    sh_dn = layer["sh_dn_w"]

    max_rows = 8 if m_tokens <= 8 else (16 if m_tokens <= 16 else 96)
    ws = torch.zeros(
        persistent_ffn_workspace_nbytes(intermediate, max_rows=max_rows),
        dtype=torch.uint8,
        device=device,
    )

    torch.manual_seed(60000 + intermediate * 13 + num_experts * 7 + m_tokens * 3)
    y_norm = (
        torch.randn((m_tokens, H), dtype=torch.bfloat16, device=device) * 0.4
    ).contiguous()

    out_dense = torch.full((m_tokens, H), 17.0, dtype=torch.bfloat16, device=device)
    out_csf = torch.full((m_tokens, H), -17.0, dtype=torch.bfloat16, device=device)
    launch_w4a8_persistent_ffn(
        y_norm=y_norm,
        w_router=layer["w_router"],
        correction_bias=layer["cb"],
        w13_rp=rep.w13_rp,
        w13_sfb=rep.w13_sfb,
        w2_rp=rep.w2_rp,
        w2_sfb=rep.w2_sfb,
        sh_gu_vals=sh_gu.weight.values,
        sh_gu_scale_mma=sh_gu.weight.scale_mma,
        sh_dn_vals=sh_dn.weight.values,
        sh_dn_scale_mma=sh_dn.weight.scale_mma,
        sh_dn_k_stride=sh_dn.padded_in_features,
        workspace=ws,
        out=out_dense,
        top_k=top_k,
        routed_scaling_factor=ROUTED_SCALE,
        swiglu_limit=SWIGLU_LIMIT,
        ctas_per_sm=2,
        use_pdl=True,
        csf_inline=False,
    )
    launch_w4a8_persistent_ffn(
        y_norm=y_norm,
        w_router=layer["w_router"],
        correction_bias=layer["cb"],
        w13_rp=rep.w13_rp,
        w13_sfb=layer["csf_w13_sfb"],
        w2_rp=rep.w2_rp,
        w2_sfb=layer["csf_w2_sfb"],
        sh_gu_vals=sh_gu.weight.values,
        sh_gu_scale_mma=sh_gu.weight.scale_mma,
        sh_dn_vals=sh_dn.weight.values,
        sh_dn_scale_mma=sh_dn.weight.scale_mma,
        sh_dn_k_stride=sh_dn.padded_in_features,
        workspace=ws,
        out=out_csf,
        top_k=top_k,
        routed_scaling_factor=ROUTED_SCALE,
        swiglu_limit=SWIGLU_LIMIT,
        ctas_per_sm=2,
        use_pdl=True,
        csf_inline=True,
    )
    torch.cuda.synchronize(device)

    assert torch.equal(out_csf, out_dense), (
        f"CSF mismatch vs dense for N={intermediate}, E={num_experts}, M={m_tokens}"
    )

    ref_torch = _ref_ffn(
        top_k=top_k,
        score_func="sqrtsoftplus",
        y_norm=y_norm,
        w_router=layer["w_router"],
        cb=layer["cb"],
        vcb=None,
        image_mask=None,
        num_valid_tokens=None,
        w13_raw=layer["w13_raw"],
        w13_sf=layer["w13_sf"],
        w2_raw=layer["w2_raw"],
        w2_sf=layer["w2_sf"],
        sh_gu_q=layer["sh_gu_q"],
        sh_gu_s=layer["sh_gu_s"],
        sh_dn_q=layer["sh_dn_q"],
        sh_dn_s=layer["sh_dn_s"],
        lut=lut,
    )
    cos = float(
        F.cosine_similarity(
            out_csf.float().flatten().unsqueeze(0),
            ref_torch.float().flatten().unsqueeze(0),
        ).item()
    )
    assert cos > 0.999, (
        f"low cosine {cos} for N={intermediate}, E={num_experts}, M={m_tokens}"
    )


@pytest.mark.parametrize("m_tokens", [8, 16, 48])
@pytest.mark.parametrize("pos_dtype", [torch.int64, torch.int32])
@pytest.mark.parametrize("pattern", ["tail", "scattered", "all_pad"])
def test_skip_pad_positions_all_regimes(
    mega_fixtures, m_tokens: int, pos_dtype: torch.dtype, pattern: str
):
    device = mega_fixtures["device"]
    layer = mega_fixtures["layers_768"][384]
    lut = mega_fixtures["lut"]
    rep = layer["rep"]
    sh_gu = layer["sh_gu_w"]
    sh_dn = layer["sh_dn_w"]

    max_rows = 8 if m_tokens <= 8 else (16 if m_tokens <= 16 else 96)
    ws = torch.zeros(
        persistent_ffn_workspace_nbytes(768, max_rows=max_rows),
        dtype=torch.uint8,
        device=device,
    )

    torch.manual_seed(70000 + m_tokens + (1 if pos_dtype == torch.int32 else 0))
    y_norm = (
        torch.randn((m_tokens, H), dtype=torch.bfloat16, device=device) * 0.4
    ).contiguous()
    if pattern == "tail":
        live = max(1, m_tokens // 2)
        pos_list = list(range(live)) + [-1] * (m_tokens - live)
    elif pattern == "scattered":
        pos_list = [i if (i % 3 != 1) else -1 for i in range(m_tokens)]
    else:
        pos_list = [-1] * m_tokens
    positions = torch.tensor(pos_list, dtype=pos_dtype, device=device)

    out_dense = torch.full((m_tokens, H), 55.0, dtype=torch.bfloat16, device=device)
    out_csf = torch.full((m_tokens, H), -55.0, dtype=torch.bfloat16, device=device)
    for out_buf, sfb13, sfb2, csf_flag in (
        (out_dense, rep.w13_sfb, rep.w2_sfb, False),
        (out_csf, layer["csf_w13_sfb"], layer["csf_w2_sfb"], True),
    ):
        launch_w4a8_persistent_ffn(
            y_norm=y_norm,
            w_router=layer["w_router"],
            correction_bias=layer["cb"],
            positions=positions,
            w13_rp=rep.w13_rp,
            w13_sfb=sfb13,
            w2_rp=rep.w2_rp,
            w2_sfb=sfb2,
            sh_gu_vals=sh_gu.weight.values,
            sh_gu_scale_mma=sh_gu.weight.scale_mma,
            sh_dn_vals=sh_dn.weight.values,
            sh_dn_scale_mma=sh_dn.weight.scale_mma,
            sh_dn_k_stride=sh_dn.padded_in_features,
            workspace=ws,
            out=out_buf,
            top_k=6,
            routed_scaling_factor=ROUTED_SCALE,
            swiglu_limit=SWIGLU_LIMIT,
            ctas_per_sm=2,
            use_pdl=True,
            csf_inline=csf_flag,
        )
    torch.cuda.synchronize(device)

    assert torch.equal(out_csf, out_dense)
    pad_mask = positions < 0
    if pad_mask.any():
        assert float(out_csf[pad_mask].abs().max().item()) == 0.0
    if (~pad_mask).any():
        ref = _ref_ffn_with_positions(
            top_k=6,
            score_func="sqrtsoftplus",
            y_norm=y_norm,
            w_router=layer["w_router"],
            cb=layer["cb"],
            positions=positions,
            w13_raw=layer["w13_raw"],
            w13_sf=layer["w13_sf"],
            w2_raw=layer["w2_raw"],
            w2_sf=layer["w2_sf"],
            sh_gu_q=layer["sh_gu_q"],
            sh_gu_s=layer["sh_gu_s"],
            sh_dn_q=layer["sh_dn_q"],
            sh_dn_s=layer["sh_dn_s"],
            lut=lut,
        )
        cos = float(
            F.cosine_similarity(
                out_csf[~pad_mask].float().flatten().unsqueeze(0),
                ref[~pad_mask].float().flatten().unsqueeze(0),
            ).item()
        )
        assert cos > 0.999, f"skip_pad cos={cos} ({m_tokens}, {pattern})"


@pytest.mark.parametrize("m_tokens", [1, 8, 16, 48])
@pytest.mark.parametrize("norm_dtype", [torch.bfloat16, torch.float32])
def test_fused_post_ffn_mhc_and_next_norm_mxfp8(
    mega_fixtures, m_tokens: int, norm_dtype: torch.dtype
):
    from b12x.testing import mhc as mhc_ref

    device = mega_fixtures["device"]
    layer = mega_fixtures["layers_768"][384]
    rep = layer["rep"]
    sh_gu = layer["sh_gu_w"]
    sh_dn = layer["sh_dn_w"]

    max_rows = 8 if m_tokens <= 8 else (16 if m_tokens <= 16 else 96)
    ws = torch.zeros(
        persistent_ffn_workspace_nbytes(768, max_rows=max_rows),
        dtype=torch.uint8,
        device=device,
    )

    torch.manual_seed(80000 + m_tokens + (1 if norm_dtype == torch.float32 else 0))
    y_norm = (
        torch.randn((m_tokens, H), dtype=torch.bfloat16, device=device) * 0.4
    ).contiguous()
    resid1 = (
        torch.randn((m_tokens, 4, H), dtype=torch.bfloat16, device=device) * 0.3
    ).contiguous()
    ffn_post = (
        torch.rand((m_tokens, 4), dtype=torch.float32, device=device) * 1.5 + 0.2
    ).contiguous()
    ffn_comb = torch.softmax(
        torch.randn((m_tokens, 4, 4), dtype=torch.float32, device=device), dim=-1
    ).contiguous()
    ffn_pre = (
        torch.rand((m_tokens, 4), dtype=torch.float32, device=device) * 0.8 + 0.1
    ).contiguous()
    next_norm = (
        torch.randn((H,), dtype=norm_dtype, device=device) * 0.5 + 1.0
    ).contiguous()

    out = torch.empty((m_tokens, H), dtype=torch.bfloat16, device=device)
    next_resid = torch.empty_like(resid1)
    next_norm_out = torch.empty((m_tokens, H), dtype=torch.bfloat16, device=device)
    next_a_vals = torch.empty((m_tokens, H), dtype=torch.float8_e4m3fn, device=device)
    m_tiles = (m_tokens + 127) // 128
    next_a_smma = torch.zeros(
        (m_tiles * (H // 128) * 512,), dtype=torch.uint8, device=device
    )

    post_mhc = {
        "resid1": resid1,
        "ffn_post": ffn_post,
        "ffn_comb": ffn_comb,
        "ffn_pre": ffn_pre,
        "next_norm": next_norm,
        "next_resid": next_resid,
        "next_norm_out": next_norm_out,
        "next_a_vals": next_a_vals,
        "next_a_smma": next_a_smma,
        "norm_eps": 1e-6,
        "next_min_amax": 1e-6,
    }
    launch_w4a8_persistent_ffn(
        y_norm=y_norm,
        w_router=layer["w_router"],
        correction_bias=layer["cb"],
        w13_rp=rep.w13_rp,
        w13_sfb=layer["csf_w13_sfb"],
        w2_rp=rep.w2_rp,
        w2_sfb=layer["csf_w2_sfb"],
        sh_gu_vals=sh_gu.weight.values,
        sh_gu_scale_mma=sh_gu.weight.scale_mma,
        sh_dn_vals=sh_dn.weight.values,
        sh_dn_scale_mma=sh_dn.weight.scale_mma,
        sh_dn_k_stride=sh_dn.padded_in_features,
        workspace=ws,
        out=out,
        top_k=6,
        routed_scaling_factor=ROUTED_SCALE,
        swiglu_limit=SWIGLU_LIMIT,
        ctas_per_sm=2,
        use_pdl=True,
        csf_inline=True,
        post_mhc=post_mhc,
    )
    torch.cuda.synchronize(device)

    ref_resid = mhc_ref.post_reference(out, resid1, ffn_post, ffn_comb)
    ref_y = (ffn_pre.unsqueeze(-1) * ref_resid.float()).sum(dim=1).to(torch.bfloat16)
    inv_rms = torch.rsqrt(ref_y.float().square().mean(dim=-1, keepdim=True) + 1e-6)
    ref_norm_out = (ref_y.float() * inv_rms * next_norm.float()).to(torch.bfloat16)

    cos_resid = float(
        F.cosine_similarity(
            next_resid.float().flatten().unsqueeze(0),
            ref_resid.float().flatten().unsqueeze(0),
        ).item()
    )
    cos_norm = float(
        F.cosine_similarity(
            next_norm_out.float().flatten().unsqueeze(0),
            ref_norm_out.float().flatten().unsqueeze(0),
        ).item()
    )
    assert cos_resid > 0.9999, f"post_mhc next_resid cos={cos_resid}"
    assert cos_norm > 0.9999, f"post_mhc next_norm_out cos={cos_norm}"

    sf_grid = _unswizzle_mxfp8_scale_mma(next_a_smma, m_tokens, H)
    deq_a = _dequant_mxfp8_2d(next_a_vals, sf_grid)
    ref_deq = _quant_dequant_mxfp8(next_norm_out.float())
    cos_fp8 = float(
        F.cosine_similarity(
            deq_a.flatten().unsqueeze(0), ref_deq.flatten().unsqueeze(0)
        ).item()
    )
    assert cos_fp8 > 0.9999, f"post_mhc MXFP8 quant cos={cos_fp8}"


@pytest.mark.parametrize("m_tokens", [16, 64])
def test_m16_and_m64_cuda_graph_50x_replay_csf_and_post_mhc(
    mega_fixtures, m_tokens: int
):
    device = mega_fixtures["device"]
    layer = mega_fixtures["layers_768"][384]
    rep = layer["rep"]
    sh_gu = layer["sh_gu_w"]
    sh_dn = layer["sh_dn_w"]

    max_rows = 16 if m_tokens <= 16 else 96
    ws = torch.zeros(
        persistent_ffn_workspace_nbytes(768, max_rows=max_rows),
        dtype=torch.uint8,
        device=device,
    )

    torch.manual_seed(85000 + m_tokens)
    y_norm = (
        torch.randn((m_tokens, H), dtype=torch.bfloat16, device=device) * 0.4
    ).contiguous()
    positions = torch.arange(m_tokens, dtype=torch.int64, device=device)
    positions[m_tokens - 4 :] = -1
    resid1 = (
        torch.randn((m_tokens, 4, H), dtype=torch.bfloat16, device=device) * 0.3
    ).contiguous()
    ffn_post = (
        torch.rand((m_tokens, 4), dtype=torch.float32, device=device) * 1.5 + 0.2
    ).contiguous()
    ffn_comb = torch.softmax(
        torch.randn((m_tokens, 4, 4), dtype=torch.float32, device=device), dim=-1
    ).contiguous()
    ffn_pre = (
        torch.rand((m_tokens, 4), dtype=torch.float32, device=device) * 0.8 + 0.1
    ).contiguous()
    next_norm = (
        torch.randn((H,), dtype=torch.bfloat16, device=device) * 0.5 + 1.0
    ).contiguous()

    out = torch.zeros((m_tokens, H), dtype=torch.bfloat16, device=device)
    next_resid = torch.zeros_like(resid1)
    next_norm_out = torch.zeros((m_tokens, H), dtype=torch.bfloat16, device=device)
    post_mhc = {
        "resid1": resid1,
        "ffn_post": ffn_post,
        "ffn_comb": ffn_comb,
        "ffn_pre": ffn_pre,
        "next_norm": next_norm,
        "next_resid": next_resid,
        "next_norm_out": next_norm_out,
    }

    def _run():
        launch_w4a8_persistent_ffn(
            y_norm=y_norm,
            w_router=layer["w_router"],
            correction_bias=layer["cb"],
            positions=positions,
            w13_rp=rep.w13_rp,
            w13_sfb=layer["csf_w13_sfb"],
            w2_rp=rep.w2_rp,
            w2_sfb=layer["csf_w2_sfb"],
            sh_gu_vals=sh_gu.weight.values,
            sh_gu_scale_mma=sh_gu.weight.scale_mma,
            sh_dn_vals=sh_dn.weight.values,
            sh_dn_scale_mma=sh_dn.weight.scale_mma,
            sh_dn_k_stride=sh_dn.padded_in_features,
            workspace=ws,
            out=out,
            top_k=6,
            routed_scaling_factor=ROUTED_SCALE,
            swiglu_limit=SWIGLU_LIMIT,
            ctas_per_sm=2,
            use_pdl=True,
            csf_inline=True,
            post_mhc=post_mhc,
        )

    _run()
    torch.cuda.synchronize(device)
    ref_out = out.clone()
    ref_nr = next_resid.clone()
    ref_nn = next_norm_out.clone()

    stream = torch.cuda.Stream(device=device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        _run()
    torch.cuda.synchronize(device)

    with torch.cuda.stream(stream):
        for _ in range(50):
            graph.replay()
    torch.cuda.synchronize(device)
    assert torch.equal(out, ref_out)
    assert torch.equal(next_resid, ref_nr)
    assert torch.equal(next_norm_out, ref_nn)
    assert float(out[m_tokens - 4 :].abs().max().item()) == 0.0


def _enable_p2p_all(num_gpus: int) -> None:
    libcudart = ctypes.CDLL("libcudart.so")
    for src in range(num_gpus):
        torch.cuda.set_device(src)
        torch.zeros(1, device=f"cuda:{src}")
        for dst in range(num_gpus):
            if src == dst:
                continue
            can = ctypes.c_int(0)
            rc = libcudart.cudaDeviceCanAccessPeer(ctypes.byref(can), src, dst)
            assert rc == 0 and can.value == 1, (
                f"P2P not available between {src} and {dst}"
            )
            rc = libcudart.cudaDeviceEnablePeerAccess(dst, 0)
            # 0 = cudaSuccess, 704 = cudaErrorPeerAccessAlreadyEnabled
            assert rc in (0, 704), (
                f"cudaDeviceEnablePeerAccess({src}->{dst}) failed: {rc}"
            )


@pytest.mark.parametrize("num_experts,top_k", [(384, 6), (128, 3)])
@pytest.mark.parametrize("m_tokens", [1, 6, 16, 24, 48, 64, 96])
def test_real_3gpu_tp3_push_v2_allreduce_and_post_mhc(
    num_experts: int, top_k: int, m_tokens: int
):
    from concurrent.futures import ThreadPoolExecutor

    from b12x.moe._shared.kernels.persistent_layer import (
        allocate_push_v2_inbox,
        pack_peer_ptrs_tensor,
    )
    from b12x.testing import mhc as mhc_ref

    if torch.cuda.device_count() < 3:
        pytest.skip("requires 3 SM120 GPUs (e.g. CUDA_VISIBLE_DEVICES=12,13,14)")
    world_size = 3
    for r in range(world_size):
        assert torch.cuda.get_device_capability(r) == (12, 0)

    _enable_p2p_all(world_size)
    max_rows = 8 if m_tokens <= 8 else (16 if m_tokens <= 16 else 96)

    # Build distinct TP=3 shards on each of the 3 GPUs (shared y_norm / router, unique FFN shards!)
    torch.manual_seed(91000 + num_experts + m_tokens)
    y_cpu = (torch.randn((m_tokens, H), dtype=torch.bfloat16) * 0.4).contiguous()
    w_router_cpu = (
        torch.randn((num_experts, H), dtype=torch.bfloat16) * 0.05
    ).contiguous()
    cb_cpu = (torch.randn((num_experts,), dtype=torch.float32) * 0.1).contiguous()
    resid1_cpu = (
        torch.randn((m_tokens, 4, H), dtype=torch.bfloat16) * 0.3
    ).contiguous()
    ffn_post_cpu = (
        torch.rand((m_tokens, 4), dtype=torch.float32) * 1.5 + 0.2
    ).contiguous()
    ffn_comb_cpu = torch.softmax(
        torch.randn((m_tokens, 4, 4), dtype=torch.float32), dim=-1
    ).contiguous()
    ffn_pre_cpu = (
        torch.rand((m_tokens, 4), dtype=torch.float32) * 0.8 + 0.1
    ).contiguous()
    next_norm_cpu = (torch.randn((H,), dtype=torch.bfloat16) * 0.5 + 1.0).contiguous()

    # Reuse one cached per-rank layer set across M values to keep multi-GPU tests fast!
    cache_key = (num_experts, top_k)
    if not hasattr(test_real_3gpu_tp3_push_v2_allreduce_and_post_mhc, "_rank_layers"):
        test_real_3gpu_tp3_push_v2_allreduce_and_post_mhc._rank_layers = {}
    layer_cache = test_real_3gpu_tp3_push_v2_allreduce_and_post_mhc._rank_layers
    if cache_key not in layer_cache:
        rank_layers = []
        for r in range(world_size):
            dev = torch.device("cuda", r)
            with torch.cuda.device(dev):
                # Distinct weight seed per rank!
                layer_r = _make_layer(
                    num_experts, dev, intermediate=768, sh_dn_k_align=64 + r * 0
                )
                # Perturb w2_raw & sh_dn_q per rank so all 3 ranks produce distinct partials!
                if r > 0:
                    torch.manual_seed(99000 + r * 1000 + num_experts)
                    layer_r = _make_layer(
                        num_experts, dev, intermediate=768, sh_dn_k_align=64
                    )
                    # Force distinct shared down weights on each rank
                    sh_dn_f = (
                        torch.randn((H, 768), dtype=torch.bfloat16, device=dev) * 0.05
                    )
                    layer_r["sh_dn_q"] = sh_dn_f.to(torch.float8_e4m3fn)
                    layer_r["sh_dn_w"] = pack_weight(
                        layer_r["sh_dn_q"],
                        layer_r["sh_dn_s"],
                        recipe="mxfp8",
                        k_alignment=64,
                    )
                rank_layers.append(layer_r)
        layer_cache[cache_key] = rank_layers
    rank_layers = layer_cache[cache_key]

    inboxes = [
        allocate_push_v2_inbox(max_rows, world_size=world_size, device=f"cuda:{r}")
        for r in range(world_size)
    ]
    peer_ptrs_per_rank = [
        pack_peer_ptrs_tensor(inboxes, device=f"cuda:{r}") for r in range(world_size)
    ]
    wss = [
        torch.zeros(
            persistent_ffn_workspace_nbytes(768, max_rows=max_rows),
            dtype=torch.uint8,
            device=f"cuda:{r}",
        )
        for r in range(world_size)
    ]

    ys = [y_cpu.to(f"cuda:{r}") for r in range(world_size)]
    wrs = [w_router_cpu.to(f"cuda:{r}") for r in range(world_size)]
    cbs = [cb_cpu.to(f"cuda:{r}") for r in range(world_size)]
    outs = [
        torch.empty((m_tokens, H), dtype=torch.bfloat16, device=f"cuda:{r}")
        for r in range(world_size)
    ]
    next_resids = [
        torch.empty((m_tokens, 4, H), dtype=torch.bfloat16, device=f"cuda:{r}")
        for r in range(world_size)
    ]
    next_norms_out = [
        torch.empty((m_tokens, H), dtype=torch.bfloat16, device=f"cuda:{r}")
        for r in range(world_size)
    ]
    post_mhcs = [
        {
            "resid1": resid1_cpu.to(f"cuda:{r}"),
            "ffn_post": ffn_post_cpu.to(f"cuda:{r}"),
            "ffn_comb": ffn_comb_cpu.to(f"cuda:{r}"),
            "ffn_pre": ffn_pre_cpu.to(f"cuda:{r}"),
            "next_norm": next_norm_cpu.to(f"cuda:{r}"),
            "next_resid": next_resids[r],
            "next_norm_out": next_norms_out[r],
        }
        for r in range(world_size)
    ]

    # Pre-compile on all 3 ranks BEFORE launching concurrent Push-v2 (avoids compile skew!)
    from b12x.moe._shared.kernels.w4a8_persistent_ffn import (
        compile_w4a8_persistent_ffn,
    )

    for r in range(world_size):
        with torch.cuda.device(r):
            compile_w4a8_persistent_ffn(
                r,
                num_experts=num_experts,
                top_k=top_k,
                intermediate=768,
                max_rows=max_rows,
                ctas_per_sm=2,
                use_pdl=True,
                score_func="sqrtsoftplus",
                csf_inline=True,
                world_size=world_size,
                fuse_post_mhc=True,
            )
    for r in range(world_size):
        torch.cuda.synchronize(r)

    streams = [torch.cuda.Stream(device=f"cuda:{r}") for r in range(world_size)]

    def _launch_rank(r: int):
        torch.cuda.set_device(r)
        layer_r = rank_layers[r]
        rep_r = layer_r["rep"]
        with torch.cuda.stream(streams[r]):
            launch_w4a8_persistent_ffn(
                y_norm=ys[r],
                w_router=wrs[r],
                correction_bias=cbs[r],
                w13_rp=rep_r.w13_rp,
                w13_sfb=layer_r["csf_w13_sfb"],
                w2_rp=rep_r.w2_rp,
                w2_sfb=layer_r["csf_w2_sfb"],
                sh_gu_vals=layer_r["sh_gu_w"].weight.values,
                sh_gu_scale_mma=layer_r["sh_gu_w"].weight.scale_mma,
                sh_dn_vals=layer_r["sh_dn_w"].weight.values,
                sh_dn_scale_mma=layer_r["sh_dn_w"].weight.scale_mma,
                sh_dn_k_stride=layer_r["sh_dn_w"].padded_in_features,
                workspace=wss[r],
                out=outs[r],
                top_k=top_k,
                routed_scaling_factor=ROUTED_SCALE,
                swiglu_limit=SWIGLU_LIMIT,
                ctas_per_sm=2,
                use_pdl=True,
                csf_inline=True,
                allreduce_world_size=world_size,
                allreduce_rank=r,
                allreduce_peer_ptrs=peer_ptrs_per_rank[r],
                post_mhc=post_mhcs[r],
            )
        streams[r].synchronize()

    # Run 3 back-to-back epochs (tests epoch=0, 1, 2 ping-pong!)
    with ThreadPoolExecutor(max_workers=world_size) as ex:
        for _ in range(3):
            futs = [ex.submit(_launch_rank, r) for r in range(world_size)]
            for f in futs:
                f.result()

    out0 = outs[0].cpu()
    nr0 = next_resids[0].cpu()
    nn0 = next_norms_out[0].cpu()
    for r in range(1, world_size):
        assert torch.equal(outs[r].cpu(), out0), (
            f"3-GPU Push-v2 rank {r} out != rank 0 (M={m_tokens}, E={num_experts})"
        )
        assert torch.equal(next_resids[r].cpu(), nr0), (
            f"3-GPU Push-v2 rank {r} next_resid != rank 0"
        )
        assert torch.equal(next_norms_out[r].cpu(), nn0), (
            f"3-GPU Push-v2 rank {r} next_norm_out != rank 0"
        )

    # Compare against summed per-rank PyTorch reference
    ref_sum = torch.zeros((m_tokens, H), dtype=torch.float32)
    for r in range(world_size):
        dev = torch.device("cuda", r)
        layer_r = rank_layers[r]
        with torch.cuda.device(dev):
            ref_r = _ref_ffn(
                top_k=top_k,
                score_func="sqrtsoftplus",
                y_norm=ys[r],
                w_router=wrs[r],
                cb=cbs[r],
                vcb=None,
                image_mask=None,
                num_valid_tokens=None,
                w13_raw=layer_r["w13_raw"],
                w13_sf=layer_r["w13_sf"],
                w2_raw=layer_r["w2_raw"],
                w2_sf=layer_r["w2_sf"],
                sh_gu_q=layer_r["sh_gu_q"],
                sh_gu_s=layer_r["sh_gu_s"],
                sh_dn_q=layer_r["sh_dn_q"],
                sh_dn_s=layer_r["sh_dn_s"],
                lut=E2M1_LUT.to(dev),
            )
            torch.cuda.synchronize(dev)
        ref_sum += ref_r.float().cpu()
    ref_bf16 = ref_sum.to(torch.bfloat16)
    cos = float(
        F.cosine_similarity(
            out0.float().flatten().unsqueeze(0),
            ref_bf16.float().flatten().unsqueeze(0),
        ).item()
    )
    assert cos > 0.999, f"3-GPU Push-v2 cos vs PyTorch ref too low: {cos}"

    ref_resid = mhc_ref.post_reference(out0, resid1_cpu, ffn_post_cpu, ffn_comb_cpu)
    cos_nr = float(
        F.cosine_similarity(
            nr0.float().flatten().unsqueeze(0),
            ref_resid.float().flatten().unsqueeze(0),
        ).item()
    )
    assert cos_nr > 0.9999

    # Also test 50x multi-GPU CUDA-graph replays for M=16 (1-shot) and M=64 (2-shot)!
    if num_experts == 384 and m_tokens in (16, 64):
        graphs = [torch.cuda.CUDAGraph() for _ in range(world_size)]
        for r in range(world_size):
            torch.cuda.set_device(r)
            layer_r = rank_layers[r]
            rep_r = layer_r["rep"]
            with torch.cuda.graph(graphs[r], stream=streams[r]):
                launch_w4a8_persistent_ffn(
                    y_norm=ys[r],
                    w_router=wrs[r],
                    correction_bias=cbs[r],
                    w13_rp=rep_r.w13_rp,
                    w13_sfb=layer_r["csf_w13_sfb"],
                    w2_rp=rep_r.w2_rp,
                    w2_sfb=layer_r["csf_w2_sfb"],
                    sh_gu_vals=layer_r["sh_gu_w"].weight.values,
                    sh_gu_scale_mma=layer_r["sh_gu_w"].weight.scale_mma,
                    sh_dn_vals=layer_r["sh_dn_w"].weight.values,
                    sh_dn_scale_mma=layer_r["sh_dn_w"].weight.scale_mma,
                    sh_dn_k_stride=layer_r["sh_dn_w"].padded_in_features,
                    workspace=wss[r],
                    out=outs[r],
                    top_k=top_k,
                    routed_scaling_factor=ROUTED_SCALE,
                    swiglu_limit=SWIGLU_LIMIT,
                    ctas_per_sm=2,
                    use_pdl=True,
                    csf_inline=True,
                    allreduce_world_size=world_size,
                    allreduce_rank=r,
                    allreduce_peer_ptrs=peer_ptrs_per_rank[r],
                    post_mhc=post_mhcs[r],
                )
        for r in range(world_size):
            torch.cuda.synchronize(r)

        def _replay_50(r: int):
            torch.cuda.set_device(r)
            with torch.cuda.stream(streams[r]):
                for _ in range(50):
                    graphs[r].replay()
            streams[r].synchronize()

        with ThreadPoolExecutor(max_workers=world_size) as ex:
            futs = [ex.submit(_replay_50, r) for r in range(world_size)]
            for f in futs:
                f.result()

        for r in range(world_size):
            assert torch.equal(outs[r].cpu(), out0), (
                f"50x 3-GPU CUDA-graph replay drift on rank {r} (M={m_tokens})"
            )
            assert torch.equal(next_resids[r].cpu(), nr0)
            assert torch.equal(next_norms_out[r].cpu(), nn0)
