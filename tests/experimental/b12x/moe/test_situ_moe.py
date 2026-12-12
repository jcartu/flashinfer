# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Correctness, CSF validation, determinism, SMEM admission, and CUDA-graph tests for b12x.moe.situ_moe."""

from __future__ import annotations

import subprocess
import sys

import pytest
import torch

from b12x.moe import situ_moe
from b12x.preparation import PreparationSession, PreparedCall
from b12x.preparation.types import require_prepared

_HAS_SM120 = torch.cuda.is_available() and situ_moe.is_supported()
_requires_sm120 = pytest.mark.skipif(
    not _HAS_SM120,
    reason="b12x.moe.situ_moe requires SM120/SM121 CUDA device with CUTLASS DSL",
)


def _encode_csf_source(scales: torch.Tensor, *, quantization: str = "nvfp4"):
    pytest.importorskip("triton")
    from b12x._lib.quant.csf_encode import encode_csf_source

    return encode_csf_source(scales, quantization=quantization)


def _prepare(plan, device: torch.device) -> None:
    with PreparationSession(device=device, autotune=False) as session:
        session.prepare(
            (
                plan.request(
                    name="test",
                    prepare_call=lambda state: PreparedCall(run=lambda: None),
                ),
            )
        )


def _alloc_aligned_scratch(plan) -> list[torch.Tensor]:
    return [
        torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
        for spec in plan.scratch_specs()
    ]


_FP4_LUT = torch.tensor(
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


def _dequant_nvfp4(
    w_u8: torch.Tensor, s_u8: torch.Tensor, g: torch.Tensor
) -> torch.Tensor:
    """Reference FP32 dequantization of NVFP4 weights ``[E, N, K//2]``."""
    e, n, half_k = w_u8.shape
    lut = _FP4_LUT.to(w_u8.device)
    lo = lut[(w_u8 & 0xF).to(torch.int64)]
    hi = lut[((w_u8 >> 4) & 0xF).to(torch.int64)]
    vals = torch.stack((lo, hi), dim=-1).reshape(e, n, half_k * 2)
    scales = s_u8.view(torch.float8_e4m3fn).to(torch.float32)
    scales = scales.repeat_interleave(16, dim=-1)
    w_gain = (g[:e] / g[e:]).view(e, 1, 1)
    return vals * scales * w_gain


def _dequant_nvfp4_one(
    w_u8_e: torch.Tensor, s_u8_e: torch.Tensor, g_num: torch.Tensor, g_den: torch.Tensor
) -> torch.Tensor:
    """Reference FP32 dequantization of one expert's NVFP4 weight ``[N, K//2]``."""
    n, half_k = w_u8_e.shape
    lut = _FP4_LUT.to(w_u8_e.device)
    lo = lut[(w_u8_e & 0xF).to(torch.int64)]
    hi = lut[((w_u8_e >> 4) & 0xF).to(torch.int64)]
    vals = torch.stack((lo, hi), dim=-1).reshape(n, half_k * 2)
    scales = (
        s_u8_e.view(torch.float8_e4m3fn).to(torch.float32).repeat_interleave(16, dim=-1)
    )
    return vals * scales * (g_num / g_den)


def _dequant_mxfp8(w_u8: torch.Tensor, s_u8: torch.Tensor) -> torch.Tensor:
    """Reference FP32 dequantization of MXFP8 weights ``[E, N, K]``."""
    vals = w_u8.view(torch.float8_e4m3fn).to(torch.float32)
    exp = s_u8.to(torch.int32)
    bits = torch.where(exp == 0, torch.full_like(exp, 0x00400000), exp << 23)
    scales = bits.view(torch.float32).repeat_interleave(32, dim=-1)
    return vals * scales


def _quant_nvfp4_4o6_ref(x: torch.Tensor) -> torch.Tensor:
    """Reference dequantized 4-or-6 MAE NVFP4 activation (for exact reference)."""
    m, k = x.shape
    xf = x.to(torch.float32)
    amax = xf.abs().amax(dim=-1, keepdim=True)
    encode = torch.clamp(1536.0 / amax, max=3.4028234663852886e38)
    decoder = 1.0 / encode
    outer = amax * (1.0 / 1536.0)
    xb = xf.reshape(m, k // 16, 16)
    bmax = xb.abs().amax(dim=-1, keepdim=True)

    lut = _FP4_LUT.to(x.device)

    def _try_scale(div: float):
        raw = torch.clamp(bmax * (encode.unsqueeze(-1) / div), max=448.0)
        sf = raw.to(torch.float8_e4m3fn).to(torch.float32)
        inv = torch.clamp(1.0 / (sf * decoder.unsqueeze(-1)), max=3.4028234663852886e38)
        scaled = xb * inv
        dist = (scaled.unsqueeze(-1) - lut).abs()
        min_dist = dist.amin(dim=-1, keepdim=True)
        is_odd = (torch.arange(16, device=x.device) & 1).to(torch.int32)
        tie_rank = torch.where(dist == min_dist, is_odd, torch.full_like(is_odd, 2))
        idx = tie_rank.argmin(dim=-1)
        rec = lut[idx] * (sf * outer.unsqueeze(-1))
        err = (rec - xb).abs().sum(dim=-1, keepdim=True)
        return rec, err

    r6, e6 = _try_scale(6.0)
    r4, e4 = _try_scale(4.0)
    return torch.where(e4 < e6, r4, r6).reshape(m, k)


def _quant_mxfp8_ref(x: torch.Tensor) -> torch.Tensor:
    m, k = x.shape
    xb = x.to(torch.float32).reshape(m, k // 32, 32)
    raw = xb.abs().amax(dim=-1, keepdim=True) * (1.0 / 448.0)
    minimum = 2.0**-127
    bits = raw.view(torch.int32)
    exp = ((bits + 0x007FFFFF) & 0x7F800000) >> 23
    exp = torch.where(raw <= minimum, torch.zeros_like(exp), torch.clamp(exp, max=254))
    scale = torch.where(
        exp == 0, torch.full_like(raw, minimum), (exp << 23).view(torch.float32)
    )
    inv = torch.where(exp == 0, torch.full_like(raw, 2.0**127), 1.0 / scale)
    q = torch.clamp(xb * inv, -448.0, 448.0).to(torch.float8_e4m3fn).to(torch.float32)
    return (q * scale).reshape(m, k)


def _situ_ref(gate: torch.Tensor, up: torch.Tensor, rw: torch.Tensor) -> torch.Tensor:
    g = gate.to(torch.bfloat16).to(torch.float32)
    u = up.to(torch.bfloat16).to(torch.float32)
    sig = torch.sigmoid(g)
    val = (4.0 * torch.tanh(g / 4.0) * sig) * (25.0 * torch.tanh(u / 25.0))
    return (val * rw).to(torch.bfloat16)


def _reference_situ_moe(
    x: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    w13_f32: torch.Tensor,
    w2_f32: torch.Tensor,
    *,
    is_nvfp4: bool,
) -> torch.Tensor:
    m, h = x.shape
    top_k = ids.shape[1]
    xq = _quant_nvfp4_4o6_ref(x) if is_nvfp4 else _quant_mxfp8_ref(x)
    out = torch.zeros((m, h), dtype=torch.float32, device=x.device)
    for tok in range(m):
        for k in range(top_k):
            e = int(ids[tok, k].item())
            if e < 0:
                continue
            fc1 = xq[tok] @ w13_f32[e].T
            gate = fc1[0::2]
            up = fc1[1::2]
            inter = _situ_ref(gate, up, weights[tok, k])
            iq = (
                _quant_nvfp4_4o6_ref(inter.unsqueeze(0))
                if is_nvfp4
                else _quant_mxfp8_ref(inter.unsqueeze(0))
            )[0]
            fc2 = (iq @ w2_f32[e].T).to(torch.bfloat16).to(torch.float32)
            out[tok] += fc2
    return out.to(torch.bfloat16)


def _reference_situ_moe_grouped_nvfp4(
    x: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor,
    g13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    g2: torch.Tensor,
) -> torch.Tensor:
    """Fast per-expert reference for large geometries (e.g. E=128, H=2304, I=1152)."""
    m, h = x.shape
    e_total = w13.shape[0]
    xq = _quant_nvfp4_4o6_ref(x)
    out = torch.zeros((m, h), dtype=torch.float32, device=x.device)
    flat_ids = ids.reshape(-1)
    flat_w = weights.reshape(-1)
    top_k = ids.shape[1]
    for e in torch.unique(flat_ids[(flat_ids >= 0) & (flat_ids < e_total)]).tolist():
        route_idx = torch.nonzero(flat_ids == e, as_tuple=False).squeeze(-1)
        tok_idx = route_idx // top_k
        w13_e = _dequant_nvfp4_one(w13[e], s13[e], g13[e], g13[e_total + e])
        w2_e = _dequant_nvfp4_one(w2[e], s2[e], g2[e], g2[e_total + e])
        fc1 = xq[tok_idx] @ w13_e.T
        inter = _situ_ref(fc1[:, 0::2], fc1[:, 1::2], flat_w[route_idx].unsqueeze(-1))
        iq = _quant_nvfp4_4o6_ref(inter)
        fc2 = (iq @ w2_e.T).to(torch.bfloat16).to(torch.float32)
        out.index_add_(0, tok_idx, fc2)
    return out.to(torch.bfloat16)


def _reference_situ_moe_grouped_mxfp8(
    x: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
) -> torch.Tensor:
    """Fast per-expert reference for large MXFP8 geometries."""
    m, h = x.shape
    e_total = w13.shape[0]
    xq = _quant_mxfp8_ref(x)
    out = torch.zeros((m, h), dtype=torch.float32, device=x.device)
    flat_ids = ids.reshape(-1)
    flat_w = weights.reshape(-1)
    top_k = ids.shape[1]
    for e in torch.unique(flat_ids[(flat_ids >= 0) & (flat_ids < e_total)]).tolist():
        route_idx = torch.nonzero(flat_ids == e, as_tuple=False).squeeze(-1)
        tok_idx = route_idx // top_k
        w13_e = _dequant_mxfp8(w13[e : e + 1], s13[e : e + 1])[0]
        w2_e = _dequant_mxfp8(w2[e : e + 1], s2[e : e + 1])[0]
        fc1 = xq[tok_idx] @ w13_e.T
        inter = _situ_ref(fc1[:, 0::2], fc1[:, 1::2], flat_w[route_idx].unsqueeze(-1))
        iq = _quant_mxfp8_ref(inter)
        fc2 = (iq @ w2_e.T).to(torch.bfloat16).to(torch.float32)
        out.index_add_(0, tok_idx, fc2)
    return out.to(torch.bfloat16)


def _make_nvfp4_weights(e: int, h: int, inter: int, device: torch.device):
    gen = torch.Generator(device="cpu").manual_seed(1234)
    w13 = torch.randint(
        0, 256, (e, 2 * inter, h // 2), dtype=torch.uint8, generator=gen
    ).to(device)
    w2 = torch.randint(0, 256, (e, h, inter // 2), dtype=torch.uint8, generator=gen).to(
        device
    )
    s13_f = (0.25 + 0.15 * torch.rand((e, 2 * inter, h // 16), generator=gen)).to(
        torch.float8_e4m3fn
    )
    s2_f = (0.25 + 0.15 * torch.rand((e, h, inter // 16), generator=gen)).to(
        torch.float8_e4m3fn
    )
    s13_f[:, ::17, ::19] = torch.tensor(12.0, dtype=torch.float8_e4m3fn)
    s2_f[:, ::13, ::11] = torch.tensor(16.0, dtype=torch.float8_e4m3fn)
    s13 = s13_f.view(torch.uint8).to(device).contiguous()
    s2 = s2_f.view(torch.uint8).to(device).contiguous()
    g13 = torch.cat([torch.full((e,), 0.08), torch.full((e,), 1.0)]).to(device)
    g2 = torch.cat([torch.full((e,), 0.08), torch.full((e,), 1.0)]).to(device)
    return w13, s13, g13, w2, s2, g2


def _make_mxfp8_weights(
    e: int, h: int, inter: int, device: torch.device, *, full_range: bool = False
):
    gen = torch.Generator(device="cpu").manual_seed(5678)
    scale = 200.0 if full_range else 0.5
    s_lo, s_hi = (114, 120) if full_range else (122, 128)
    w13 = (
        (torch.randn((e, 2 * inter, h), generator=gen) * scale)
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
        .to(device)
        .contiguous()
    )
    w2 = (
        (torch.randn((e, h, inter), generator=gen) * scale)
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
        .to(device)
        .contiguous()
    )
    s13 = (
        torch.randint(
            s_lo, s_hi, (e, 2 * inter, h // 32), dtype=torch.uint8, generator=gen
        )
        .to(device)
        .contiguous()
    )
    s2 = (
        torch.randint(s_lo, s_hi, (e, h, inter // 32), dtype=torch.uint8, generator=gen)
        .to(device)
        .contiguous()
    )
    return w13, s13, w2, s2


# ---------------------------------------------------------------------------
# CPU-runnable admission, tuning, dependency-guard, and scale-validation tests
# ---------------------------------------------------------------------------


def test_cpu_smem_admission_defaults_and_audit_space():
    from b12x.moe.situ_moe._tuning import (
        SMEM_LIMIT_BYTES,
        TUNING,
        SituMoeQuery,
        _decode_fits_smem,
        decode_mxfp8_smem_layout,
        default_config,
        quant_nvfp4_smem_bytes,
    )
    from b12x.preparation._efficiency import AutotuneEffort

    # Dense NVFP4 hidden=51200 requires 102,432 B quantizer SMEM (> 99 KiB) -> rejected.
    assert quant_nvfp4_smem_bytes(51200) == 102432 > SMEM_LIMIT_BYTES
    assert not situ_moe.supports(
        weight_format="nvfp4",
        hidden=51200,
        intermediate=128,
        num_experts=1,
        top_k=1,
        max_tokens=16,
        has_csf=False,
    )

    # MXFP8 hidden=24576, intermediate=128, max_tokens=4 shrinks chunk 4 -> 3 (82,944 B <= 99 KiB).
    stride, chunk, smem_bytes = decode_mxfp8_smem_layout(24576, 4)
    assert stride == 27648
    assert chunk == 3
    assert smem_bytes == 3 * 27648 <= SMEM_LIMIT_BYTES
    assert situ_moe.supports(
        weight_format="mxfp8",
        hidden=24576,
        intermediate=128,
        num_experts=4,
        top_k=1,
        max_tokens=4,
    )

    # Decode route packer SMEM overflow (E=9000 -> 4*(R+3E+1) > 99 KiB) disables decode
    # while prefill remains legal because SituPrefillBuildTasksKernel uses 16B constant SMEM.
    q_many_e = SituMoeQuery(
        weight_format="mxfp8",
        hidden=256,
        intermediate=128,
        num_experts=9000,
        top_k=1,
        max_tokens=1,
        sm_count=1,
    )
    assert not _decode_fits_smem(q_many_e)
    cfg_many_e = default_config(q_many_e)
    assert cfg_many_e.use_decode_kernel is False
    TUNING.configure(q_many_e, device=None)

    # NVFP4 CSF decode-only geometry: hidden=256, intermediate=10368, max_tokens=8 ->
    # prefill tiles overflow 99 KiB, so default_config must fall back to decode.
    q_dec_only = SituMoeQuery(
        weight_format="nvfp4",
        hidden=256,
        intermediate=10368,
        num_experts=1,
        top_k=1,
        max_tokens=8,
        has_csf=True,
        sm_count=1,
    )
    cfg_dec_only = default_config(q_dec_only)
    assert cfg_dec_only.use_decode_kernel is True
    assert cfg_dec_only.prefill_tile_m == 0
    assert cfg_dec_only.fused_route_sum is False
    TUNING.configure(q_dec_only, device=None)

    # AUDIT tuning must enumerate strictly one decode configuration per kernel variant.
    q_audit = SituMoeQuery(
        weight_format="nvfp4",
        hidden=512,
        intermediate=256,
        num_experts=16,
        top_k=4,
        max_tokens=4,
        has_csf=True,
        sm_count=1,
        autotune_effort=AutotuneEffort.AUDIT,
    )
    eligible = TUNING.eligible_plan(q_audit, device=None)
    decode_cfgs = [cfg for _, cfg in eligible.candidates if cfg.use_decode_kernel]
    assert len(decode_cfgs) == 1
    assert decode_cfgs[0] == situ_moe.SituMoeConfig(
        use_decode_kernel=True, prefill_tile_m=0, fused_route_sum=False
    )


def test_cpu_csf_and_mxfp8_scale_validation():
    # Reject non-monotonic starts, bad span, out-of-range flat positions, and 24-bit overflow.
    exc = torch.tensor([0x10000001, 0x20000005], dtype=torch.uint32)
    good_starts = torch.tensor([0, 1, 2], dtype=torch.int64)
    sorted_exc, offs = situ_moe.partition_csf_slab_offsets(exc, good_starts, 2, 16, 16)
    assert offs.tolist() == [0, 1, 2]
    assert sorted_exc.numel() == 2

    with pytest.raises(ValueError, match="monotonic"):
        situ_moe.partition_csf_slab_offsets(
            exc, torch.tensor([0, 2, 1], dtype=torch.int64), 2, 16, 16
        )
    with pytest.raises(ValueError, match="span"):
        situ_moe.partition_csf_slab_offsets(
            exc, torch.tensor([0, 1, 3], dtype=torch.int64), 2, 16, 16
        )
    with pytest.raises(ValueError, match="flat position"):
        bad_exc = torch.tensor([0x10000000 | (16 * 16)], dtype=torch.uint32)
        situ_moe.partition_csf_slab_offsets(
            bad_exc, torch.tensor([0, 1], dtype=torch.int64), 1, 16, 16
        )
    with pytest.raises(ValueError, match="even"):
        situ_moe.partition_csf_slab_offsets(
            torch.empty((0,), dtype=torch.uint32),
            torch.zeros((2,), dtype=torch.int64),
            1,
            16,
            15,
        )
    with pytest.raises(ValueError, match="even"):
        situ_moe.PreparedCsfScales(
            fixed=torch.zeros((1, 1, 16 * (1 + 8)), dtype=torch.uint8),
            exceptions=torch.empty((0,), dtype=torch.uint32),
            slab_offsets=torch.zeros((2,), dtype=torch.int32),
            num_experts=1,
            rows=16,
            cols=15,
        )
    with pytest.raises(ValueError, match="24-bit"):
        situ_moe.partition_csf_slab_offsets(
            torch.empty((0,), dtype=torch.uint32),
            torch.zeros((2,), dtype=torch.int64),
            1,
            16384,
            1026,
        )

    # CPU plan() rejects non-CUDA devices cleanly, and bind() rejects non-tensor x with TypeError.
    with pytest.raises(ValueError, match="CUDA device"):
        situ_moe.plan(
            situ_moe.Caps(
                device="cpu",
                weight_format="nvfp4",
                hidden=256,
                intermediate=128,
                num_experts=4,
                top_k=1,
                max_tokens=1,
            )
        )
    with pytest.raises(TypeError, match="torch.Tensor"):
        situ_moe.bind(
            None,  # type: ignore[arg-type]
            x="not_a_tensor",  # type: ignore[arg-type]
            ids=torch.zeros((1, 1), dtype=torch.int32),
            weights=torch.ones((1, 1), dtype=torch.float32),
            w13=torch.empty((1,), dtype=torch.uint8),
            s13=torch.empty((1,), dtype=torch.uint8),
            w2=torch.empty((1,), dtype=torch.uint8),
            s2=torch.empty((1,), dtype=torch.uint8),
            output=torch.empty((1,), dtype=torch.bfloat16),
        )

    # PreparedCsfScales rejects out-of-slab records and bad offsets directly.
    fixed = torch.zeros((1, 2, 16 * (1 + 8)), dtype=torch.uint8)
    # Record belongs to slab 1 (flat = 16*16 = 256) but placed in slab 0's range [0, 1).
    bad_slab_exc = torch.tensor([0x11000000 | (16 * 16)], dtype=torch.uint32)
    with pytest.raises(ValueError, match="outside their assigned 16-row slab"):
        situ_moe.PreparedCsfScales(
            fixed=fixed,
            exceptions=bad_slab_exc,
            slab_offsets=torch.tensor([0, 1, 1], dtype=torch.int32),
            num_experts=1,
            rows=32,
            cols=16,
        )

    # MXFP8 scale preparation accepts finite 0x00..0xFE and rejects reserved 0xFF (NaN).
    good_mx = torch.full((2, 64, 4), 127, dtype=torch.uint8)
    prep_mx = situ_moe.prepare_mxfp8_scale(good_mx, num_experts=2, rows=64, k=128)
    assert prep_mx.scales.dtype == torch.uint8
    if hasattr(torch, "float8_e8m0fnu"):
        prep_fnu = situ_moe.prepare_mxfp8_scale(
            good_mx.view(torch.float8_e8m0fnu), num_experts=2, rows=64, k=128
        )
        assert prep_fnu.scales.dtype == torch.uint8
    bad_mx = good_mx.clone()
    bad_mx[1, 3, 2] = 0xFF
    with pytest.raises(ValueError, match="0xFF"):
        situ_moe.prepare_mxfp8_scale(bad_mx, num_experts=2, rows=64, k=128)


def test_cpu_probe_works_without_cutlass_or_triton():
    script = """
import importlib.metadata
import sys
sys.modules["cutlass"] = None
sys.modules["triton"] = None
_orig_version = importlib.metadata.version
def _no_cutlass(name):
    if name in ("nvidia-cutlass-dsl", "cutlass"):
        raise importlib.metadata.PackageNotFoundError(name)
    return _orig_version(name)
importlib.metadata.version = _no_cutlass
from b12x.moe import situ_moe
assert situ_moe.is_supported() is False
assert situ_moe.supports(
    weight_format="nvfp4", hidden=2304, intermediate=1152,
    num_experts=128, top_k=8, max_tokens=1, has_csf=True,
)
"""
    res = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stdout + res.stderr


# ---------------------------------------------------------------------------
# SM120 / SM121 CUDA correctness, validation, and CUDA-graph tests
# ---------------------------------------------------------------------------


@_requires_sm120
@pytest.mark.parametrize("tokens", [1, 4, 16, 64])
@pytest.mark.parametrize("has_csf", [False, True])
def test_nvfp4_accuracy_and_csf_equivalence(tokens: int, has_csf: bool):
    device = torch.device("cuda")
    e, h, inter, top_k = 16, 512, 256, 4
    w13, s13, g13, w2, s2, g2 = _make_nvfp4_weights(e, h, inter, device)

    gen = torch.Generator(device="cpu").manual_seed(100 + tokens)
    x = (torch.randn((tokens, h), generator=gen) * 0.5).to(torch.bfloat16).to(device)
    ids = (
        torch.stack([torch.randperm(e, generator=gen)[:top_k] for _ in range(tokens)])
        .to(torch.int32)
        .to(device)
    )
    if tokens >= 4:
        ids[-1, -1] = -1  # exercise inactive route masking
    weights = (
        torch.softmax(torch.randn((tokens, top_k), generator=gen), dim=-1)
        .to(torch.float32)
        .to(device)
    )

    caps = situ_moe.Caps(
        device=device,
        weight_format="nvfp4",
        hidden=h,
        intermediate=inter,
        num_experts=e,
        top_k=top_k,
        max_tokens=tokens,
        has_csf=has_csf,
    )
    plan = situ_moe.plan(caps)
    _prepare(plan, device)
    scratch = _alloc_aligned_scratch(plan)
    out = torch.empty_like(x)

    if has_csf:
        prep13 = situ_moe.prepare_csf_scales(
            _encode_csf_source(s13, quantization="nvfp4")
        )
        prep2 = situ_moe.prepare_csf_scales(
            _encode_csf_source(s2, quantization="nvfp4")
        )
        binding = situ_moe.bind(
            plan,
            scratch=scratch,
            x=x,
            ids=ids,
            weights=weights,
            w13=w13,
            s13=prep13,
            w2=w2,
            s2=prep2,
            output=out,
            g13=g13,
            g2=g2,
        )
    else:
        binding = situ_moe.bind(
            plan,
            scratch=scratch,
            x=x,
            ids=ids,
            weights=weights,
            w13=w13,
            s13=s13,
            w2=w2,
            s2=s2,
            output=out,
            g13=g13,
            g2=g2,
        )

    situ_moe.run(binding)
    torch.cuda.synchronize()

    w13_ref = _dequant_nvfp4(w13, s13, g13)
    w2_ref = _dequant_nvfp4(w2, s2, g2)
    ref = _reference_situ_moe(x, ids, weights, w13_ref, w2_ref, is_nvfp4=True)

    cos = torch.nn.functional.cosine_similarity(
        out.float().flatten(), ref.float().flatten(), dim=0
    ).item()
    rel_l2 = (out.float() - ref.float()).norm().item() / max(
        ref.float().norm().item(), 1e-6
    )
    assert cos > 0.999, (
        f"NVFP4 (M={tokens}, csf={has_csf}) cosine={cos:.6f}, rel_l2={rel_l2:.6f}"
    )
    assert rel_l2 < 0.03, f"NVFP4 (M={tokens}, csf={has_csf}) rel_l2={rel_l2:.6f}"

    if has_csf:
        for det in (True, False):
            caps_c = situ_moe.Caps(
                device=device,
                weight_format="nvfp4",
                hidden=h,
                intermediate=inter,
                num_experts=e,
                top_k=top_k,
                max_tokens=tokens,
                has_csf=True,
                deterministic_output=det,
            )
            caps_d = situ_moe.Caps(
                device=device,
                weight_format="nvfp4",
                hidden=h,
                intermediate=inter,
                num_experts=e,
                top_k=top_k,
                max_tokens=tokens,
                has_csf=False,
                deterministic_output=det,
            )
            plan_c, plan_d = situ_moe.plan(caps_c), situ_moe.plan(caps_d)
            _prepare(plan_c, device)
            _prepare(plan_d, device)
            sc_c = _alloc_aligned_scratch(plan_c)
            sc_d = _alloc_aligned_scratch(plan_d)
            out_c, out_d = torch.empty_like(x), torch.empty_like(x)
            situ_moe.run(
                situ_moe.bind(
                    plan_c,
                    scratch=sc_c,
                    x=x,
                    ids=ids,
                    weights=weights,
                    w13=w13,
                    s13=prep13,
                    w2=w2,
                    s2=prep2,
                    output=out_c,
                    g13=g13,
                    g2=g2,
                )
            )
            situ_moe.run(
                situ_moe.bind(
                    plan_d,
                    scratch=sc_d,
                    x=x,
                    ids=ids,
                    weights=weights,
                    w13=w13,
                    s13=s13,
                    w2=w2,
                    s2=s2,
                    output=out_d,
                    g13=g13,
                    g2=g2,
                )
            )
            torch.cuda.synchronize()
            if det:
                assert torch.equal(out_c, out_d), (
                    "Deterministic inline CSF must be bit-exact with dense NVFP4 scales"
                )
            else:
                csf_cos = torch.nn.functional.cosine_similarity(
                    out_c.float().flatten(), out_d.float().flatten(), dim=0
                ).item()
                assert csf_cos > 0.9999, f"Fused CSF vs dense cosine={csf_cos:.6f}"


@_requires_sm120
@pytest.mark.parametrize("tokens", [1, 4, 16, 64])
@pytest.mark.parametrize("full_range", [False, True])
def test_mxfp8_accuracy(tokens: int, full_range: bool):
    device = torch.device("cuda")
    e, h, inter, top_k = 16, 512, 256, 4
    w13, s13, w2, s2 = _make_mxfp8_weights(e, h, inter, device, full_range=full_range)
    prep_s13 = situ_moe.prepare_mxfp8_scale(s13, num_experts=e, rows=2 * inter, k=h)
    prep_s2 = situ_moe.prepare_mxfp8_scale(s2, num_experts=e, rows=h, k=inter)

    gen = torch.Generator(device="cpu").manual_seed(200 + tokens)
    x = (torch.randn((tokens, h), generator=gen) * 0.5).to(torch.bfloat16).to(device)
    ids = (
        torch.stack([torch.randperm(e, generator=gen)[:top_k] for _ in range(tokens)])
        .to(torch.int32)
        .to(device)
    )
    if tokens >= 4:
        ids[0, 1] = -1
    weights = (
        torch.softmax(torch.randn((tokens, top_k), generator=gen), dim=-1)
        .to(torch.float32)
        .to(device)
    )

    caps = situ_moe.Caps(
        device=device,
        weight_format="mxfp8",
        hidden=h,
        intermediate=inter,
        num_experts=e,
        top_k=top_k,
        max_tokens=tokens,
    )
    plan = situ_moe.plan(caps)
    _prepare(plan, device)
    scratch = _alloc_aligned_scratch(plan)
    out = torch.empty_like(x)
    binding = situ_moe.bind(
        plan,
        scratch=scratch,
        x=x,
        ids=ids,
        weights=weights,
        w13=w13,
        s13=prep_s13,
        w2=w2,
        s2=prep_s2,
        output=out,
    )
    situ_moe.run(binding)
    torch.cuda.synchronize()

    w13_ref = _dequant_mxfp8(w13, s13)
    w2_ref = _dequant_mxfp8(w2, s2)
    ref = _reference_situ_moe(x, ids, weights, w13_ref, w2_ref, is_nvfp4=False)

    cos = torch.nn.functional.cosine_similarity(
        out.float().flatten(), ref.float().flatten(), dim=0
    ).item()
    rel_l2 = (out.float() - ref.float()).norm().item() / max(
        ref.float().norm().item(), 1e-6
    )
    assert cos > 0.9995, f"MXFP8 (M={tokens}) cosine={cos:.6f}, rel_l2={rel_l2:.6f}"
    assert rel_l2 < 0.015, f"MXFP8 (M={tokens}) rel_l2={rel_l2:.6f}"


@_requires_sm120
@pytest.mark.parametrize("weight_format,has_csf", [("nvfp4", True), ("mxfp8", False)])
@pytest.mark.parametrize("tile_m", [16, 32, 64, 128])
def test_prefill_all_tiles_and_large_route_packer(
    weight_format: str, has_csf: bool, tile_m: int
):
    """Exercise every eligible prefill tile (BM16/32/64/128) AND the R > 512 route packer."""
    device = torch.device("cuda")
    # tokens=160, top_k=4 -> R=640 > 512 routes (selects route_clear + route_pack + build_tasks).
    e, h, inter, top_k, tokens = 16, 512, 256, 4, 160
    gen = torch.Generator(device="cpu").manual_seed(400 + tile_m)
    x = (torch.randn((tokens, h), generator=gen) * 0.5).to(torch.bfloat16).to(device)
    ids = (
        torch.stack([torch.randperm(e, generator=gen)[:top_k] for _ in range(tokens)])
        .to(torch.int32)
        .to(device)
    )
    ids[-1, -1] = -1
    weights = (
        torch.softmax(torch.randn((tokens, top_k), generator=gen), dim=-1)
        .to(torch.float32)
        .to(device)
    )

    caps = situ_moe.Caps(
        device=device,
        weight_format=weight_format,
        hidden=h,
        intermediate=inter,
        num_experts=e,
        top_k=top_k,
        max_tokens=tokens,
        has_csf=has_csf,
        deterministic_output=(tile_m in (32, 128)),
    )
    override = situ_moe.SituMoeConfig(
        use_decode_kernel=False,
        prefill_tile_m=tile_m,
        fused_route_sum=not caps.deterministic_output,
    )
    plan = situ_moe.plan(caps, override=override)
    _prepare(plan, device)
    state = require_prepared(plan, "moe.situ_moe")
    assert "route_pack" in state.programs
    assert "build_tasks" in state.programs
    scratch = _alloc_aligned_scratch(plan)
    out = torch.empty_like(x)

    if weight_format == "nvfp4":
        w13, s13, g13, w2, s2, g2 = _make_nvfp4_weights(e, h, inter, device)
        prep13 = situ_moe.prepare_csf_scales(
            _encode_csf_source(s13, quantization="nvfp4")
        )
        prep2 = situ_moe.prepare_csf_scales(
            _encode_csf_source(s2, quantization="nvfp4")
        )
        binding = situ_moe.bind(
            plan,
            scratch=scratch,
            x=x,
            ids=ids,
            weights=weights,
            w13=w13,
            s13=prep13,
            w2=w2,
            s2=prep2,
            output=out,
            g13=g13,
            g2=g2,
        )
        situ_moe.run(binding)
        torch.cuda.synchronize()
        ref = _reference_situ_moe_grouped_nvfp4(
            x, ids, weights, w13, s13, g13, w2, s2, g2
        )
    else:
        w13, s13, w2, s2 = _make_mxfp8_weights(e, h, inter, device, full_range=True)
        prep_s13 = situ_moe.prepare_mxfp8_scale(s13, num_experts=e, rows=2 * inter, k=h)
        prep_s2 = situ_moe.prepare_mxfp8_scale(s2, num_experts=e, rows=h, k=inter)
        binding = situ_moe.bind(
            plan,
            scratch=scratch,
            x=x,
            ids=ids,
            weights=weights,
            w13=w13,
            s13=prep_s13,
            w2=w2,
            s2=prep_s2,
            output=out,
        )
        situ_moe.run(binding)
        torch.cuda.synchronize()
        ref = _reference_situ_moe_grouped_mxfp8(x, ids, weights, w13, s13, w2, s2)

    cos = torch.nn.functional.cosine_similarity(
        out.float().flatten(), ref.float().flatten(), dim=0
    ).item()
    assert cos > 0.999, f"{weight_format} BM={tile_m} R=640 cosine={cos:.6f}"


@_requires_sm120
@pytest.mark.parametrize(
    "weight_format,has_csf,tokens,expected_decode,expected_bm",
    [
        ("nvfp4", True, 1, True, 0),
        ("nvfp4", True, 128, False, 16),
        ("nvfp4", True, 2048, False, 128),
        ("mxfp8", False, 1, True, 0),
        ("mxfp8", False, 128, False, 16),
    ],
)
def test_inkling2_mini_geometry(
    weight_format: str,
    has_csf: bool,
    tokens: int,
    expected_decode: bool,
    expected_bm: int,
):
    """Positive accuracy check at the exact Inkling-2-Mini geometry (E=128, H=2304, I=1152, K=8)."""
    device = torch.device("cuda")
    e, h, inter, top_k = 128, 2304, 1152, 8
    gen = torch.Generator(device="cpu").manual_seed(700 + tokens)
    x = (torch.randn((tokens, h), generator=gen) * 0.5).to(torch.bfloat16).to(device)
    ids = torch.randint(0, e, (tokens, top_k), dtype=torch.int32, generator=gen).to(
        device
    )
    weights = (
        torch.softmax(torch.randn((tokens, top_k), generator=gen), dim=-1)
        .to(torch.float32)
        .to(device)
    )

    caps = situ_moe.Caps(
        device=device,
        weight_format=weight_format,
        hidden=h,
        intermediate=inter,
        num_experts=e,
        top_k=top_k,
        max_tokens=tokens,
        has_csf=has_csf,
    )
    plan = situ_moe.plan(caps)
    _prepare(plan, device)
    state = require_prepared(plan, "moe.situ_moe")
    assert state.config.use_decode_kernel is expected_decode
    assert state.config.prefill_tile_m == expected_bm
    scratch = _alloc_aligned_scratch(plan)
    out = torch.empty_like(x)

    if weight_format == "nvfp4":
        w13, s13, g13, w2, s2, g2 = _make_nvfp4_weights(e, h, inter, device)
        prep13 = situ_moe.prepare_csf_scales(
            _encode_csf_source(s13, quantization="nvfp4")
        )
        prep2 = situ_moe.prepare_csf_scales(
            _encode_csf_source(s2, quantization="nvfp4")
        )
        binding = situ_moe.bind(
            plan,
            scratch=scratch,
            x=x,
            ids=ids,
            weights=weights,
            w13=w13,
            s13=prep13,
            w2=w2,
            s2=prep2,
            output=out,
            g13=g13,
            g2=g2,
        )
        situ_moe.run(binding)
        torch.cuda.synchronize()
        # Verify full output for M<=128, or 32 strided rows for M=2048 (fast & exact).
        if tokens <= 128:
            ref = _reference_situ_moe_grouped_nvfp4(
                x, ids, weights, w13, s13, g13, w2, s2, g2
            )
            out_cmp = out
        else:
            sel = torch.arange(0, tokens, tokens // 32, device=device)
            ref = _reference_situ_moe_grouped_nvfp4(
                x[sel], ids[sel], weights[sel], w13, s13, g13, w2, s2, g2
            )
            out_cmp = out[sel]
    else:
        w13, s13, w2, s2 = _make_mxfp8_weights(e, h, inter, device, full_range=True)
        prep_s13 = situ_moe.prepare_mxfp8_scale(s13, num_experts=e, rows=2 * inter, k=h)
        prep_s2 = situ_moe.prepare_mxfp8_scale(s2, num_experts=e, rows=h, k=inter)
        binding = situ_moe.bind(
            plan,
            scratch=scratch,
            x=x,
            ids=ids,
            weights=weights,
            w13=w13,
            s13=prep_s13,
            w2=w2,
            s2=prep_s2,
            output=out,
        )
        situ_moe.run(binding)
        torch.cuda.synchronize()
        ref = _reference_situ_moe_grouped_mxfp8(x, ids, weights, w13, s13, w2, s2)
        out_cmp = out

    cos = torch.nn.functional.cosine_similarity(
        out_cmp.float().flatten(), ref.float().flatten(), dim=0
    ).item()
    assert cos > 0.999, f"Inkling-2-Mini {weight_format} M={tokens} cosine={cos:.6f}"


@_requires_sm120
@pytest.mark.parametrize(
    "num_experts,num_routes,tile_m", [(16, 64, 16), (128, 512, 16), (300, 384, 32)]
)
def test_parallel_small_prefill_task_builder_matches_reference(
    num_experts: int, num_routes: int, tile_m: int
):
    """Verify parallel SituSmallPrefillBuildTasksKernel preserves stable ascending route order."""
    import cutlass
    from b12x._lib.compiler import (
        KernelCompileSpec,
        compile as b12x_compile,
        run_compiled,
    )
    from b12x._lib.utils.device import current_cuda_stream
    from b12x.moe.situ_moe._prefill import SituSmallPrefillBuildTasksKernel
    from b12x.moe.situ_moe._preparation import (
        _COMPILE_VERSION,
        _fake_operand,
        _kernel_operand,
    )

    device = torch.device("cuda")
    max_tasks = (num_routes + tile_m - 1) // tile_m + num_experts
    gen = torch.Generator(device="cpu").manual_seed(123 + num_experts)
    ids = torch.randint(
        -2, num_experts + 2, (num_routes,), dtype=torch.int32, generator=gen
    ).to(device)
    counts = torch.full((num_experts,), -99, dtype=torch.int32, device=device)
    rows = torch.full((num_experts, num_routes), -99, dtype=torch.int32, device=device)
    task_exp = torch.full((max_tasks,), -99, dtype=torch.int32, device=device)
    task_beg = torch.full((max_tasks,), -99, dtype=torch.int32, device=device)

    stream = current_cuda_stream()
    prog = b12x_compile(
        SituSmallPrefillBuildTasksKernel(num_experts, num_routes, tile_m, max_tasks),
        _fake_operand(cutlass.Int32, 1, 4),
        _fake_operand(cutlass.Int32, 1, 4),
        _fake_operand(cutlass.Int32, 2, 4),
        _fake_operand(cutlass.Int32, 1, 4),
        _fake_operand(cutlass.Int32, 1, 4),
        cutlass.Int32(num_routes),
        stream,
        compile_spec=KernelCompileSpec.from_key(
            "moe.situ_moe.test_small_build_tasks",
            _COMPILE_VERSION,
            (num_experts, num_routes, tile_m, max_tasks),
        ),
    )
    run_compiled(
        prog,
        (
            _kernel_operand(ids, cutlass.Int32, 4),
            _kernel_operand(counts, cutlass.Int32, 4),
            _kernel_operand(rows, cutlass.Int32, 4),
            _kernel_operand(task_exp, cutlass.Int32, 4),
            _kernel_operand(task_beg, cutlass.Int32, 4),
            cutlass.Int32(num_routes),
            stream,
        ),
    )
    torch.cuda.synchronize()

    # Exact CPU reference with stable ascending order
    ids_cpu = ids.cpu().tolist()
    ref_rows = [[] for _ in range(num_experts)]
    for r, e in enumerate(ids_cpu):
        if 0 <= e < num_experts:
            ref_rows[e].append(r)
    ref_counts = [len(lst) for lst in ref_rows]
    ref_task_exp = []
    ref_task_beg = []
    for e, lst in enumerate(ref_rows):
        if lst:
            nt = (len(lst) + tile_m - 1) // tile_m
            for t in range(nt):
                ref_task_exp.append(e)
                ref_task_beg.append(t * tile_m)

    assert counts.cpu().tolist() == ref_counts
    rows_cpu = rows.cpu().tolist()
    for e in range(num_experts):
        c = ref_counts[e]
        assert rows_cpu[e][:c] == ref_rows[e]
    ntot = len(ref_task_exp)
    assert task_exp.cpu().tolist()[:ntot] == ref_task_exp
    assert task_beg.cpu().tolist()[:ntot] == ref_task_beg
    assert all(v == -1 for v in task_exp.cpu().tolist()[ntot:])


@_requires_sm120
@pytest.mark.parametrize("tokens", [1, 16, 32])
def test_nvfp4_large_finite_gains_match_unit_gains(tokens: int):
    """Verify g_num = g_den = 2^120 matches g_num = g_den = 1.0 in both decode and prefill."""
    device = torch.device("cuda")
    e, h, inter, top_k = 8, 256, 128, 2
    w13, s13, _, w2, s2, _ = _make_nvfp4_weights(e, h, inter, device)
    g_unit = torch.ones((2 * e,), dtype=torch.float32, device=device)
    g_huge = torch.full((2 * e,), 2.0**120, dtype=torch.float32, device=device)

    gen = torch.Generator(device="cpu").manual_seed(321 + tokens)
    x = (torch.randn((tokens, h), generator=gen) * 0.5).to(torch.bfloat16).to(device)
    ids = (
        torch.stack([torch.randperm(e, generator=gen)[:top_k] for _ in range(tokens)])
        .to(torch.int32)
        .to(device)
    )
    weights = torch.full((tokens, top_k), 0.5, dtype=torch.float32, device=device)

    caps = situ_moe.Caps(
        device=device,
        weight_format="nvfp4",
        hidden=h,
        intermediate=inter,
        num_experts=e,
        top_k=top_k,
        max_tokens=tokens,
        has_csf=False,
        deterministic_output=True,
    )
    plan = situ_moe.plan(caps)
    _prepare(plan, device)
    expected_decode = tokens <= (
        16 if torch.cuda.get_device_capability(device) == (12, 1) else 4
    )
    assert (
        require_prepared(plan, "moe.situ_moe").config.use_decode_kernel
        is expected_decode
    )
    scratch = _alloc_aligned_scratch(plan)
    out_unit = torch.empty_like(x)
    out_huge = torch.empty_like(x)

    situ_moe.run(
        situ_moe.bind(
            plan,
            scratch=scratch,
            x=x,
            ids=ids,
            weights=weights,
            w13=w13,
            s13=s13,
            w2=w2,
            s2=s2,
            output=out_unit,
            g13=g_unit,
            g2=g_unit,
        )
    )
    situ_moe.run(
        situ_moe.bind(
            plan,
            scratch=scratch,
            x=x,
            ids=ids,
            weights=weights,
            w13=w13,
            s13=s13,
            w2=w2,
            s2=s2,
            output=out_huge,
            g13=g_huge,
            g2=g_huge,
        )
    )
    torch.cuda.synchronize()
    assert out_unit.abs().max().item() > 0.0
    assert torch.equal(out_huge, out_unit), (
        "Equal 2^120 gains must match unit gains bit-for-bit"
    )


@_requires_sm120
@pytest.mark.parametrize("tokens", [65535, 65536])
def test_deterministic_route_sum_grid_y_boundary(tokens: int):
    """Verify deterministic_output=True covers both sides of the 65,535 CUDA grid-Y boundary."""
    device = torch.device("cuda")
    e, h, inter, top_k = 1, 128, 64, 1
    w13, s13, w2, s2 = _make_mxfp8_weights(e, h, inter, device)
    prep_s13 = situ_moe.prepare_mxfp8_scale(s13, num_experts=e, rows=2 * inter, k=h)
    prep_s2 = situ_moe.prepare_mxfp8_scale(s2, num_experts=e, rows=h, k=inter)

    gen = torch.Generator(device="cpu").manual_seed(808)
    x = (torch.randn((tokens, h), generator=gen) * 0.5).to(torch.bfloat16).to(device)
    ids = torch.zeros((tokens, top_k), dtype=torch.int32, device=device)
    weights = torch.ones((tokens, top_k), dtype=torch.float32, device=device)

    caps = situ_moe.Caps(
        device=device,
        weight_format="mxfp8",
        hidden=h,
        intermediate=inter,
        num_experts=e,
        top_k=top_k,
        max_tokens=tokens,
        deterministic_output=True,
    )
    plan = situ_moe.plan(caps)
    _prepare(plan, device)
    scratch = _alloc_aligned_scratch(plan)
    out = torch.empty_like(x)
    situ_moe.run(
        situ_moe.bind(
            plan,
            scratch=scratch,
            x=x,
            ids=ids,
            weights=weights,
            w13=w13,
            s13=prep_s13,
            w2=w2,
            s2=prep_s2,
            output=out,
        )
    )
    torch.cuda.synchronize()
    # Check first and last rows against exact reference
    sel = torch.tensor([0, 1, tokens - 2, tokens - 1], device=device)
    ref = _reference_situ_moe_grouped_mxfp8(
        x[sel], ids[sel], weights[sel], w13, s13, w2, s2
    )
    cos = torch.nn.functional.cosine_similarity(
        out[sel].float().flatten(), ref.float().flatten(), dim=0
    ).item()
    assert cos > 0.9995, f"M={tokens} deterministic route_sum cosine={cos:.6f}"


@_requires_sm120
def test_decode_only_fallback_and_mxfp8_chunk_shrink_launch():
    """Verify both SMEM-constrained decode configurations prepare and execute cleanly on SM120."""
    device = torch.device("cuda")

    # 1) NVFP4 CSF decode-only fallback: hidden=256, intermediate=10368, max_tokens=8
    e, h, inter, top_k, tokens = 1, 256, 10368, 1, 8
    w13, s13, g13, w2, s2, g2 = _make_nvfp4_weights(e, h, inter, device)
    prep13 = situ_moe.prepare_csf_scales(_encode_csf_source(s13, quantization="nvfp4"))
    prep2 = situ_moe.prepare_csf_scales(_encode_csf_source(s2, quantization="nvfp4"))
    caps_dec = situ_moe.Caps(
        device=device,
        weight_format="nvfp4",
        hidden=h,
        intermediate=inter,
        num_experts=e,
        top_k=top_k,
        max_tokens=tokens,
        has_csf=True,
    )
    plan_dec = situ_moe.plan(caps_dec)
    _prepare(plan_dec, device)
    assert require_prepared(plan_dec, "moe.situ_moe").config.use_decode_kernel is True
    x = torch.randn((tokens, h), dtype=torch.bfloat16, device=device) * 0.25
    ids = torch.zeros((tokens, top_k), dtype=torch.int32, device=device)
    weights = torch.ones((tokens, top_k), dtype=torch.float32, device=device)
    out = torch.empty_like(x)
    situ_moe.run(
        situ_moe.bind(
            plan_dec,
            scratch=_alloc_aligned_scratch(plan_dec),
            x=x,
            ids=ids,
            weights=weights,
            w13=w13,
            s13=prep13,
            w2=w2,
            s2=prep2,
            output=out,
            g13=g13,
            g2=g2,
        )
    )
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()

    # 2) MXFP8 hidden=24576, intermediate=128, max_tokens=4 (shrinks token_chunk 4 -> 3)
    e2, h2, inter2, top_k2, tokens2 = 1, 24576, 128, 1, 4
    w13_m, s13_m, w2_m, s2_m = _make_mxfp8_weights(e2, h2, inter2, device)
    prep_s13_m = situ_moe.prepare_mxfp8_scale(
        s13_m, num_experts=e2, rows=2 * inter2, k=h2
    )
    prep_s2_m = situ_moe.prepare_mxfp8_scale(s2_m, num_experts=e2, rows=h2, k=inter2)
    caps_mx = situ_moe.Caps(
        device=device,
        weight_format="mxfp8",
        hidden=h2,
        intermediate=inter2,
        num_experts=e2,
        top_k=top_k2,
        max_tokens=tokens2,
    )
    plan_mx = situ_moe.plan(caps_mx)
    _prepare(plan_mx, device)
    assert require_prepared(plan_mx, "moe.situ_moe").config.use_decode_kernel is True
    x2 = torch.randn((tokens2, h2), dtype=torch.bfloat16, device=device) * 0.25
    ids2 = torch.zeros((tokens2, top_k2), dtype=torch.int32, device=device)
    weights2 = torch.ones((tokens2, top_k2), dtype=torch.float32, device=device)
    out2 = torch.empty_like(x2)
    situ_moe.run(
        situ_moe.bind(
            plan_mx,
            scratch=_alloc_aligned_scratch(plan_mx),
            x=x2,
            ids=ids2,
            weights=weights2,
            w13=w13_m,
            s13=prep_s13_m,
            w2=w2_m,
            s2=prep_s2_m,
            output=out2,
        )
    )
    torch.cuda.synchronize()
    ref2 = _reference_situ_moe_grouped_mxfp8(
        x2, ids2, weights2, w13_m, s13_m, w2_m, s2_m
    )
    cos2 = torch.nn.functional.cosine_similarity(
        out2.float().flatten(), ref2.float().flatten(), dim=0
    ).item()
    assert cos2 > 0.9995, f"MXFP8 H=24576 M=4 chunk-shrink cosine={cos2:.6f}"


@_requires_sm120
@pytest.mark.parametrize(
    "weight_format,has_csf,tokens",
    [
        ("nvfp4", True, 4),
        ("nvfp4", True, 8),
        ("nvfp4", True, 64),
        ("mxfp8", False, 4),
        ("mxfp8", False, 8),
        ("mxfp8", False, 64),
    ],
)
def test_cuda_graph_capture_and_bit_exact_replay(
    weight_format: str, has_csf: bool, tokens: int
):
    device = torch.device("cuda")
    e, h, inter, top_k = 16, 512, 256, 4
    gen = torch.Generator(device="cpu").manual_seed(999)
    x = (torch.randn((tokens, h), generator=gen) * 0.5).to(torch.bfloat16).to(device)
    ids = (
        torch.stack([torch.randperm(e, generator=gen)[:top_k] for _ in range(tokens)])
        .to(torch.int32)
        .to(device)
    )
    weights = (
        torch.softmax(torch.randn((tokens, top_k), generator=gen), dim=-1)
        .to(torch.float32)
        .to(device)
    )

    caps = situ_moe.Caps(
        device=device,
        weight_format=weight_format,
        hidden=h,
        intermediate=inter,
        num_experts=e,
        top_k=top_k,
        max_tokens=tokens,
        has_csf=has_csf,
        deterministic_output=True,
    )
    plan = situ_moe.plan(caps)
    _prepare(plan, device)
    expected_decode = tokens <= (
        16
        if weight_format == "nvfp4"
        and torch.cuda.get_device_capability(device) == (12, 1)
        else 4
    )
    assert (
        require_prepared(plan, "moe.situ_moe").config.use_decode_kernel
        is expected_decode
    )
    scratch = _alloc_aligned_scratch(plan)
    out_eager = torch.empty_like(x)
    out_graph = torch.empty_like(x)

    if weight_format == "nvfp4":
        w13, s13, g13, w2, s2, g2 = _make_nvfp4_weights(e, h, inter, device)
        prep13 = situ_moe.prepare_csf_scales(
            _encode_csf_source(s13, quantization="nvfp4")
        )
        prep2 = situ_moe.prepare_csf_scales(
            _encode_csf_source(s2, quantization="nvfp4")
        )
        kw = dict(w13=w13, s13=prep13, w2=w2, s2=prep2, g13=g13, g2=g2)
    else:
        w13, s13, w2, s2 = _make_mxfp8_weights(e, h, inter, device)
        prep_s13 = situ_moe.prepare_mxfp8_scale(s13, num_experts=e, rows=2 * inter, k=h)
        prep_s2 = situ_moe.prepare_mxfp8_scale(s2, num_experts=e, rows=h, k=inter)
        kw = dict(w13=w13, s13=prep_s13, w2=w2, s2=prep_s2)

    b_eager = situ_moe.bind(
        plan, scratch=scratch, x=x, ids=ids, weights=weights, output=out_eager, **kw
    )
    situ_moe.run(b_eager)
    torch.cuda.synchronize()

    # Capture bind() + run() directly inside torch.cuda.graph to verify zero-sync bind().
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        b_warm = situ_moe.bind(
            plan, scratch=scratch, x=x, ids=ids, weights=weights, output=out_graph, **kw
        )
        situ_moe.run(b_warm)
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        b_graph = situ_moe.bind(
            plan, scratch=scratch, x=x, ids=ids, weights=weights, output=out_graph, **kw
        )
        situ_moe.run(b_graph)
    out_graph.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_graph, out_eager), (
        "CUDA graph replay must be bit-exact with eager"
    )

    # Verify live-tensor contract on BOTH cached eager binding and CUDA-graph replay.
    ids.fill_(0)
    x.mul_(0.75)
    situ_moe.run(b_eager)
    out_graph.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_graph, out_eager), (
        "Cached eager binding and CUDA graph replay must both observe in-place updates"
    )


@_requires_sm120
def test_nvfp4_reference_nearest_even_tie_breaking():
    device = torch.device("cuda")
    block = torch.zeros((1, 256), dtype=torch.bfloat16, device=device)
    block[0, 0] = 6.0
    block[0, 1] = 0.75
    block[0, 2] = 1.0
    block[0, 3] = 1.0
    rec = _quant_nvfp4_4o6_ref(block)
    assert abs(rec[0, 1].item() - 1.0) < 1e-4, (
        f"expected 0.75 -> 1.0 (even tie), got {rec[0, 1].item()}"
    )


@_requires_sm120
def test_validation_rejects_invalid_queries_configs_and_bindings():
    device = torch.device("cuda")
    assert not situ_moe.supports(
        weight_format="nvfp4",
        hidden=-256,
        intermediate=128,
        num_experts=1,
        top_k=1,
        max_tokens=1,
    )
    assert not situ_moe.supports(
        weight_format="nvfp4",
        hidden=256,
        intermediate=0,
        num_experts=1,
        top_k=1,
        max_tokens=1,
    )

    # CSF prefill tile SMEM overflow (hidden=12288, intermediate=256, prefill_tile_m=128 -> > 99 KiB).
    big_caps = situ_moe.Caps(
        device=device,
        weight_format="nvfp4",
        hidden=12288,
        intermediate=256,
        num_experts=4,
        top_k=1,
        max_tokens=128,
        has_csf=True,
    )
    with pytest.raises(ValueError, match="99 KiB"):
        plan_bad = situ_moe.plan(
            big_caps,
            override=situ_moe.SituMoeConfig(
                use_decode_kernel=False, prefill_tile_m=128, fused_route_sum=False
            ),
        )
        _prepare(plan_bad, device)
    plan_ok = situ_moe.plan(big_caps)
    assert plan_ok.query.hidden == 12288

    # Bind-time rejections: exceeding max_tokens, missing gains, padded/misaligned operands,
    # bad weight/scale dtypes/devices, misaligned scratch, invalid CSF metadata, and MXFP8 0xFF.
    e, h, inter, top_k = 16, 512, 256, 4
    caps = situ_moe.Caps(
        device=device,
        weight_format="nvfp4",
        hidden=h,
        intermediate=inter,
        num_experts=e,
        top_k=top_k,
        max_tokens=4,
        has_csf=False,
        deterministic_output=True,
    )
    plan = situ_moe.plan(caps)
    _prepare(plan, device)
    spec = plan.scratch_specs()[0]
    assert spec.alignment == 16
    scratch = _alloc_aligned_scratch(plan)
    w13, s13, g13, w2, s2, g2 = _make_nvfp4_weights(e, h, inter, device)
    x = torch.randn((2, h), dtype=torch.bfloat16, device=device)
    out = torch.empty_like(x)
    ids = torch.zeros((2, top_k), dtype=torch.int32, device=device)
    weights = torch.full((2, top_k), 0.25, dtype=torch.float32, device=device)

    # Misaligned scratch (4B offset) rejected at bind time; 16B offset accepted.
    big_arena = torch.empty((spec.nbytes + 32,), dtype=torch.uint8, device=device)
    with pytest.raises(ValueError, match="16-byte aligned"):
        situ_moe.bind(
            plan,
            scratch=[big_arena[4 : 4 + spec.nbytes]],
            x=x,
            ids=ids,
            weights=weights,
            w13=w13,
            s13=s13,
            w2=w2,
            s2=s2,
            output=out,
            g13=g13,
            g2=g2,
        )
    # 16B aligned sub-arena and legitimate byte-equivalent dtypes accepted.
    w13_fp4 = (
        w13.view(torch.float4_e2m1fn_x2) if hasattr(torch, "float4_e2m1fn_x2") else w13
    )
    s13_fp8 = s13.view(torch.float8_e4m3fn)
    b_ok = situ_moe.bind(
        plan,
        scratch=[big_arena[16 : 16 + spec.nbytes]],
        x=x,
        ids=ids,
        weights=weights,
        w13=w13_fp4,
        s13=s13_fp8,
        w2=w2,
        s2=s2,
        output=out,
        g13=g13,
        g2=g2,
    )
    situ_moe.run(b_ok)
    torch.cuda.synchronize()

    # Wrong weight dtype (BF16) and wrong device (CPU) rejected at bind time.
    with pytest.raises(ValueError, match="dtype"):
        w13_bf16 = torch.zeros(w13.shape, dtype=torch.bfloat16, device=device)
        situ_moe.bind(
            plan,
            scratch=scratch,
            x=x,
            ids=ids,
            weights=weights,
            w13=w13_bf16,
            s13=s13,
            w2=w2,
            s2=s2,
            output=out,
            g13=g13,
            g2=g2,
        )
    with pytest.raises(ValueError, match="must be on"):
        situ_moe.bind(
            plan,
            scratch=scratch,
            x=x,
            ids=ids,
            weights=weights,
            w13=w13.cpu(),
            s13=s13,
            w2=w2,
            s2=s2,
            output=out,
            g13=g13,
            g2=g2,
        )
    with pytest.raises(ValueError, match="dtype"):
        situ_moe.bind(
            plan,
            scratch=scratch,
            x=x,
            ids=ids,
            weights=weights,
            w13=w13,
            s13=s13,
            w2=w2,
            s2=s2,
            output=out,
            g13=g13.half(),
            g2=g2,
        )
    with pytest.raises(ValueError, match="max_tokens"):
        x_big = torch.randn((5, h), dtype=torch.bfloat16, device=device)
        situ_moe.bind(
            plan,
            scratch=scratch,
            x=x_big,
            ids=torch.zeros((5, top_k), dtype=torch.int32, device=device),
            weights=torch.ones((5, top_k), dtype=torch.float32, device=device),
            w13=w13,
            s13=s13,
            w2=w2,
            s2=s2,
            output=torch.empty_like(x_big),
            g13=g13,
            g2=g2,
        )
    with pytest.raises(ValueError, match="g13 and g2"):
        situ_moe.bind(
            plan,
            scratch=scratch,
            x=x,
            ids=ids,
            weights=weights,
            w13=w13,
            s13=s13,
            w2=w2,
            s2=s2,
            output=out,
        )
    with pytest.raises(ValueError, match="contiguous"):
        x_pad = torch.randn((2, h + 8), dtype=torch.bfloat16, device=device)[:, :h]
        situ_moe.bind(
            plan,
            scratch=scratch,
            x=x_pad,
            ids=ids,
            weights=weights,
            w13=w13,
            s13=s13,
            w2=w2,
            s2=s2,
            output=out,
            g13=g13,
            g2=g2,
        )
    with pytest.raises(ValueError, match="aligned"):
        x_mis = torch.randn((2 * h + 1,), dtype=torch.bfloat16, device=device)[1:].view(
            2, h
        )
        situ_moe.bind(
            plan,
            scratch=scratch,
            x=x_mis,
            ids=ids,
            weights=weights,
            w13=w13,
            s13=s13,
            w2=w2,
            s2=s2,
            output=out,
            g13=g13,
            g2=g2,
        )
    with pytest.raises(ValueError, match="contiguous"):
        ids_strided = torch.zeros((top_k, 2), dtype=torch.int32, device=device).t()
        situ_moe.bind(
            plan,
            scratch=scratch,
            x=x,
            ids=ids_strided,
            weights=weights,
            w13=w13,
            s13=s13,
            w2=w2,
            s2=s2,
            output=out,
            g13=g13,
            g2=g2,
        )
    with pytest.raises(ValueError, match="w13"):
        situ_moe.bind(
            plan,
            scratch=scratch,
            x=x,
            ids=ids,
            weights=weights,
            w13=w13[: e - 1],
            s13=s13,
            w2=w2,
            s2=s2,
            output=out,
            g13=g13,
            g2=g2,
        )

    # Non-tensor activation/routing/output operands raise TypeError (not AttributeError).
    for bad_kw in (
        dict(x="bad"),
        dict(output="bad"),
        dict(ids="bad"),
        dict(weights="bad"),
    ):
        call_kw = dict(
            scratch=scratch,
            x=x,
            ids=ids,
            weights=weights,
            w13=w13,
            s13=s13,
            w2=w2,
            s2=s2,
            output=out,
            g13=g13,
            g2=g2,
        )
        call_kw.update(bad_kw)
        with pytest.raises(TypeError, match="torch.Tensor"):
            situ_moe.bind(plan, **call_kw)

    # Aliasing output with the scratch arena fails fast.
    out_aliased = scratch[0][: out.numel() * 2].view(torch.bfloat16).view_as(out)
    with pytest.raises(ValueError, match="must not overlap"):
        situ_moe.bind(
            plan,
            scratch=scratch,
            x=x,
            ids=ids,
            weights=weights,
            w13=w13,
            s13=s13,
            w2=w2,
            s2=s2,
            output=out_aliased,
            g13=g13,
            g2=g2,
        )

    # CSF bind requires PreparedCsfScales (load-time validation); malformed metadata rejected at prep time.
    caps_csf = situ_moe.Caps(
        device=device,
        weight_format="nvfp4",
        hidden=h,
        intermediate=inter,
        num_experts=e,
        top_k=top_k,
        max_tokens=4,
        has_csf=True,
        deterministic_output=True,
    )
    plan_csf = situ_moe.plan(caps_csf)
    _prepare(plan_csf, device)
    sc_csf = _alloc_aligned_scratch(plan_csf)
    csf13 = _encode_csf_source(s13, quantization="nvfp4")
    csf2 = _encode_csf_source(s2, quantization="nvfp4")
    prep13 = situ_moe.prepare_csf_scales(csf13)
    prep2 = situ_moe.prepare_csf_scales(csf2)
    with pytest.raises(TypeError, match="PreparedCsfScales"):
        situ_moe.bind(
            plan_csf,
            scratch=sc_csf,
            x=x,
            ids=ids,
            weights=weights,
            w13=w13,
            s13=csf13.components[0],
            w2=w2,
            s2=prep2,
            output=out,
            g13=g13,
            g2=g2,
        )
    with pytest.raises(TypeError, match="PreparedCsfScales"):
        situ_moe.bind(
            plan_csf,
            scratch=sc_csf,
            x=x,
            ids=ids,
            weights=weights,
            w13=w13,
            s13=prep13,
            w2=w2,
            s2=csf2.components[0],
            output=out,
            g13=g13,
            g2=g2,
        )
    exc13, off13 = situ_moe.partition_csf_slab_offsets(
        csf13.components[1], csf13.starts, e, 2 * inter, h // 16
    )
    bad_off13 = off13.clone()
    bad_off13[-1] += 1
    with pytest.raises(ValueError, match="monotonic and span"):
        situ_moe.PreparedCsfScales(
            fixed=csf13.components[0],
            exceptions=exc13,
            slab_offsets=bad_off13,
            num_experts=e,
            rows=2 * inter,
            cols=h // 16,
        )
    bad_exc13 = exc13.clone()
    bad_exc13[0] = ((bad_exc13[0].to(torch.int64) & 0xFF000000) | 0x00FFFFFF).to(
        torch.uint32
    )
    with pytest.raises(ValueError, match="outside their assigned 16-row slab"):
        situ_moe.PreparedCsfScales(
            fixed=csf13.components[0],
            exceptions=bad_exc13,
            slab_offsets=off13,
            num_experts=e,
            rows=2 * inter,
            cols=h // 16,
        )

    # MXFP8 bind requires PreparedMxfp8Scale; prepare_mxfp8_scale rejects 0xFF and accepts float8_e8m0fnu.
    caps_mx = situ_moe.Caps(
        device=device,
        weight_format="mxfp8",
        hidden=h,
        intermediate=inter,
        num_experts=e,
        top_k=top_k,
        max_tokens=4,
    )
    plan_mx = situ_moe.plan(caps_mx)
    _prepare(plan_mx, device)
    sc_mx = _alloc_aligned_scratch(plan_mx)
    w13_m, s13_m, w2_m, s2_m = _make_mxfp8_weights(e, h, inter, device)
    s13_nan = s13_m.clone()
    s13_nan[0, 0, 0] = 0xFF
    with pytest.raises(ValueError, match="0xFF"):
        situ_moe.prepare_mxfp8_scale(s13_nan, num_experts=e, rows=2 * inter, k=h)
    prep_s13_m = situ_moe.prepare_mxfp8_scale(
        s13_m.view(torch.float8_e8m0fnu) if hasattr(torch, "float8_e8m0fnu") else s13_m,
        num_experts=e,
        rows=2 * inter,
        k=h,
    )
    prep_s2_m = situ_moe.prepare_mxfp8_scale(
        s2_m.view(torch.float8_e8m0fnu) if hasattr(torch, "float8_e8m0fnu") else s2_m,
        num_experts=e,
        rows=h,
        k=inter,
    )
    with pytest.raises(TypeError, match="PreparedMxfp8Scale"):
        situ_moe.bind(
            plan_mx,
            scratch=sc_mx,
            x=x,
            ids=ids,
            weights=weights,
            w13=w13_m,
            s13=s13_m,
            w2=w2_m,
            s2=prep_s2_m,
            output=out,
        )
    with pytest.raises(TypeError, match="PreparedMxfp8Scale"):
        situ_moe.bind(
            plan_mx,
            scratch=sc_mx,
            x=x,
            ids=ids,
            weights=weights,
            w13=w13_m,
            s13=prep_s13_m,
            w2=w2_m,
            s2=s2_m,
            output=out,
        )
    # Legitimate float8_e4m3fn weights and prepared float8_e8m0fnu scales pass cleanly.
    b_mx_ok = situ_moe.bind(
        plan_mx,
        scratch=sc_mx,
        x=x,
        ids=ids,
        weights=weights,
        w13=w13_m.view(torch.float8_e4m3fn),
        s13=prep_s13_m,
        w2=w2_m.view(torch.float8_e4m3fn),
        s2=prep_s2_m,
        output=out,
    )
    situ_moe.run(b_mx_ok)
    torch.cuda.synchronize()

    # Load-time scale preparers refuse execution during CUDA graph capture.
    cap_graph = torch.cuda.CUDAGraph()
    with pytest.raises(RuntimeError, match="CUDA graph capture"):
        with torch.cuda.graph(cap_graph):
            situ_moe.prepare_mxfp8_scale(s13_m, num_experts=e, rows=2 * inter, k=h)
    cap_graph2 = torch.cuda.CUDAGraph()
    with pytest.raises(RuntimeError, match="CUDA graph capture"):
        with torch.cuda.graph(cap_graph2):
            situ_moe.prepare_csf_scales(csf13)


@_requires_sm120
def test_smaller_live_decode_batch_and_out_of_range_expert_ids():
    """Verify M < max_tokens decode packing and out-of-range expert ID masking in route_sum."""
    device = torch.device("cuda")
    e, h, inter, top_k = 16, 512, 256, 4
    w13, s13, g13, w2, s2, g2 = _make_nvfp4_weights(e, h, inter, device)
    caps = situ_moe.Caps(
        device=device,
        weight_format="nvfp4",
        hidden=h,
        intermediate=inter,
        num_experts=e,
        top_k=top_k,
        max_tokens=4,
        has_csf=False,
        deterministic_output=True,
    )
    plan = situ_moe.plan(caps)
    _prepare(plan, device)
    scratch = _alloc_aligned_scratch(plan)
    scratch[0].fill_(0xFF)
    x = (torch.randn((1, h), device=device) * 0.5).to(torch.bfloat16)
    ids = torch.tensor([[0, e, -1, 2]], dtype=torch.int32, device=device)
    weights = torch.tensor([[0.5, 0.25, 0.1, 0.5]], dtype=torch.float32, device=device)
    out = torch.empty_like(x)
    binding = situ_moe.bind(
        plan,
        scratch=scratch,
        x=x,
        ids=ids,
        weights=weights,
        w13=w13,
        s13=s13,
        w2=w2,
        s2=s2,
        output=out,
        g13=g13,
        g2=g2,
    )
    situ_moe.run(binding)
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()
    ids_ref = ids.clone()
    ids_ref[ids_ref >= e] = -1
    ref = _reference_situ_moe(
        x,
        ids_ref,
        weights,
        _dequant_nvfp4(w13, s13, g13),
        _dequant_nvfp4(w2, s2, g2),
        is_nvfp4=True,
    )
    cos = torch.nn.functional.cosine_similarity(
        out.float().flatten(), ref.float().flatten(), dim=0
    ).item()
    assert cos > 0.999


@_requires_sm120
def test_mxfp8_decode_zero_weight_extreme_scale_no_nan():
    """Verify 0 * (2^8 * 2^127) does not produce NaN in MXFP8 decode."""
    device = torch.device("cuda")
    e, h, inter, top_k = 4, 256, 128, 2
    w13 = torch.zeros((e, 2 * inter, h), dtype=torch.uint8, device=device)
    w2 = torch.zeros((e, h, inter), dtype=torch.uint8, device=device)
    s13 = situ_moe.prepare_mxfp8_scale(
        torch.full((e, 2 * inter, h // 32), 254, dtype=torch.uint8, device=device),
        num_experts=e,
        rows=2 * inter,
        k=h,
    )
    s2 = situ_moe.prepare_mxfp8_scale(
        torch.full((e, h, inter // 32), 254, dtype=torch.uint8, device=device),
        num_experts=e,
        rows=h,
        k=inter,
    )
    x = torch.full((1, h), 32768.0, dtype=torch.bfloat16, device=device)
    ids = torch.tensor([[0, 1]], dtype=torch.int32, device=device)
    weights = torch.tensor([[0.5, 0.5]], dtype=torch.float32, device=device)
    caps = situ_moe.Caps(
        device=device,
        weight_format="mxfp8",
        hidden=h,
        intermediate=inter,
        num_experts=e,
        top_k=top_k,
        max_tokens=1,
    )
    plan = situ_moe.plan(caps)
    _prepare(plan, device)
    scratch = _alloc_aligned_scratch(plan)
    out = torch.empty_like(x)
    situ_moe.run(
        situ_moe.bind(
            plan,
            scratch=scratch,
            x=x,
            ids=ids,
            weights=weights,
            w13=w13,
            s13=s13,
            w2=w2,
            s2=s2,
            output=out,
        )
    )
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()
    assert out.abs().max().item() == 0.0


def test_cpu_pdl_compile_key_isolation(monkeypatch):
    """Verify PDL compile-key isolation and default BM>=64 gating without requiring CuTe/CUTLASS."""
    import b12x._lib.utils.pdl as pdl_utils
    from b12x.moe.situ_moe._preparation import (
        _COMPILE_VERSION,
        _compile_key,
        _situ_pdl_default,
        _situ_pdl_enabled,
    )
    from b12x.moe.situ_moe._tuning import SituMoeConfig, SituMoeQuery

    assert _COMPILE_VERSION >= 6
    assert _situ_pdl_enabled("cpu") is False
    assert _situ_pdl_enabled(torch.device("cpu")) is False

    q = SituMoeQuery(
        weight_format="nvfp4",
        hidden=2304,
        intermediate=1152,
        num_experts=128,
        top_k=8,
        max_tokens=4,
        has_csf=True,
        sm_count=1,
    )
    cfg_dec = SituMoeConfig(
        use_decode_kernel=True, prefill_tile_m=0, fused_route_sum=False
    )
    cfg_bm16 = SituMoeConfig(
        use_decode_kernel=False, prefill_tile_m=16, fused_route_sum=False
    )
    cfg_bm32 = SituMoeConfig(
        use_decode_kernel=False, prefill_tile_m=32, fused_route_sum=False
    )
    cfg_bm64 = SituMoeConfig(
        use_decode_kernel=False, prefill_tile_m=64, fused_route_sum=False
    )
    cfg_bm128 = SituMoeConfig(
        use_decode_kernel=False, prefill_tile_m=128, fused_route_sum=False
    )

    # Default PDL policy: enabled for decode and prefill BM<=32, off for BM>=64.
    assert _situ_pdl_default(cfg_dec) is True
    assert _situ_pdl_default(cfg_bm16) is True
    assert _situ_pdl_default(cfg_bm32) is True
    assert _situ_pdl_default(cfg_bm64) is False
    assert _situ_pdl_default(cfg_bm128) is False

    monkeypatch.setattr(pdl_utils, "get_sm_version", lambda _dev=None: 120)
    monkeypatch.delenv("B12X_SITU_MOE_PDL", raising=False)
    monkeypatch.delenv("B12X_SM120_CONSUMER_PDL", raising=False)
    assert _situ_pdl_enabled("cuda:0", cfg_dec) is True
    assert _situ_pdl_enabled("cuda:0", cfg_bm16) is True
    assert _situ_pdl_enabled("cuda:0", cfg_bm32) is True
    assert _situ_pdl_enabled("cuda:0", cfg_bm64) is False
    assert _situ_pdl_enabled("cuda:0", cfg_bm128) is False

    monkeypatch.setenv("B12X_SITU_MOE_PDL", "1")
    assert _situ_pdl_enabled("cuda:0", cfg_bm64) is True
    assert _situ_pdl_enabled("cuda:0", cfg_bm128) is True

    monkeypatch.setenv("B12X_SITU_MOE_PDL", "0")
    assert _situ_pdl_enabled("cuda:0", cfg_dec) is False
    assert _situ_pdl_enabled("cuda:0", cfg_bm16) is False

    assert _compile_key(q, cfg_dec, use_pdl=False) != _compile_key(
        q, cfg_dec, use_pdl=True
    )
    assert _compile_key(q, cfg_bm16, use_pdl=False) != _compile_key(
        q, cfg_bm16, use_pdl=True
    )
    assert _compile_key(q, cfg_bm64, use_pdl=False) != _compile_key(
        q, cfg_bm64, use_pdl=True
    )

    # Prove _preparation imports and runs compile-key/PDL helpers when cutlass is absent.
    script = """
import sys
sys.modules["cutlass"] = None
sys.modules["cutlass.cute"] = None
sys.modules["cutlass.cute.runtime"] = None
from b12x.moe.situ_moe._preparation import (
    _COMPILE_VERSION,
    _compile_key,
    _situ_pdl_default,
    _situ_pdl_enabled,
)
from b12x.moe.situ_moe._tuning import SituMoeConfig, SituMoeQuery
assert _COMPILE_VERSION >= 6
assert _situ_pdl_enabled("cpu") is False
q = SituMoeQuery(
    weight_format="nvfp4", hidden=2304, intermediate=1152,
    num_experts=128, top_k=8, max_tokens=4, has_csf=True, sm_count=1,
)
c_dec = SituMoeConfig(use_decode_kernel=True, prefill_tile_m=0, fused_route_sum=False)
c_bm64 = SituMoeConfig(use_decode_kernel=False, prefill_tile_m=64, fused_route_sum=False)
assert _situ_pdl_default(c_dec) is True
assert _situ_pdl_default(c_bm64) is False
assert _compile_key(q, c_dec, use_pdl=False) != _compile_key(q, c_dec, use_pdl=True)
"""
    res = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stdout + res.stderr


def test_cpu_pdl_compile_key_and_kernel_tail_metadata():
    """Verify K-tiling, v4 tail flags, and RouteSum fallback metadata on CPU."""
    pytest.importorskip("cutlass")
    from b12x.moe.situ_moe._decode_mxfp8 import (
        SituDecodeFC1MXFP8Kernel,
        SituDecodeFC2MXFP8Kernel,
    )
    from b12x.moe.situ_moe._decode_nvfp4 import (
        SituDecodeFC1NVFP4Kernel,
        SituDecodeFC2NVFP4Kernel,
    )
    from b12x.moe.situ_moe._prefill import (
        SituPrefillMXFP8Kernel,
        SituPrefillNVFP4Kernel,
    )
    from b12x.moe.situ_moe._quant import (
        SituInputQuantMXFP8Kernel,
        SituInputQuantNVFP4Kernel,
        SituRouteSumKernel,
        SituSmallRoutePackKernel,
    )

    # Multi-CTA K-tiling in SituInputQuantMXFP8Kernel (32 blocks/CTA).
    assert SituInputQuantMXFP8Kernel(32).k_tiles == 1
    assert SituInputQuantMXFP8Kernel(1024).k_tiles == 1
    assert SituInputQuantMXFP8Kernel(1152).k_tiles == 2
    assert (
        SituInputQuantMXFP8Kernel(2304, use_pdl=True, release_dependents=True).k_tiles
        == 3
    )

    # NVFP4 quantizer & small packer accept PDL flags cleanly.
    q_nv = SituInputQuantNVFP4Kernel(2304, use_pdl=True, release_dependents=True)
    assert q_nv.use_pdl is True and q_nv.release_dependents is True
    sp = SituSmallRoutePackKernel(128, 32, use_pdl=True, release_dependents=True)
    assert sp.use_pdl is True and sp.release_dependents is True

    # NVFP4 decode coalesced 128B/64B waves + pre-decoded f32 activation scales + PDL metadata.
    fc1_nv = SituDecodeFC1NVFP4Kernel(
        hidden=2304,
        intermediate=1152,
        num_experts=128,
        top_k=8,
        max_tokens=4,
        has_csf=True,
        use_pdl=True,
        release_dependents=True,
    )
    assert (
        fc1_nv.k_blocks,
        fc1_nv.k_iters,
        fc1_nv.use_pdl,
        fc1_nv.release_dependents,
    ) == (144, 9, True, True)
    fc2_nv = SituDecodeFC2NVFP4Kernel(
        hidden=2304,
        intermediate=1152,
        num_experts=128,
        max_tokens=4,
        has_csf=True,
        use_pdl=True,
        release_dependents=True,
    )
    assert (
        fc2_nv.k_blocks,
        fc2_nv.k_iters,
        fc2_nv.use_pdl,
        fc2_nv.release_dependents,
    ) == (72, 9, True, True)

    # MXFP8 decode v4 full + tail decomposition (H=384 & I=192 exercise tail waves & 16-bit scales).
    fc1_mx_tail = SituDecodeFC1MXFP8Kernel(
        hidden=384, intermediate=192, num_experts=8, top_k=2, max_tokens=4, use_pdl=True
    )
    assert (fc1_mx_tail.k_v4_full, fc1_mx_tail.has_v4_tail) == (1, True)
    fc1_mx_ink = SituDecodeFC1MXFP8Kernel(
        hidden=2304, intermediate=1152, num_experts=128, top_k=8, max_tokens=4
    )
    assert (fc1_mx_ink.k_v4_full, fc1_mx_ink.has_v4_tail) == (9, False)
    fc2_mx_tail = SituDecodeFC2MXFP8Kernel(
        hidden=384, intermediate=192, num_experts=8, max_tokens=4, use_pdl=True
    )
    assert (
        fc2_mx_tail.k_v4_full,
        fc2_mx_tail.has_v4_tail,
        fc2_mx_tail.k_blocks % 4,
    ) == (1, True, 2)
    fc2_mx_ink = SituDecodeFC2MXFP8Kernel(
        hidden=2304, intermediate=1152, num_experts=128, max_tokens=4
    )
    assert (fc2_mx_ink.k_v4_full, fc2_mx_ink.has_v4_tail, fc2_mx_ink.k_blocks % 4) == (
        9,
        False,
        0,
    )

    # SituRouteSumKernel v4 path vs non-multiple-of-8 even fallback.
    assert SituRouteSumKernel(2304, 8, 128, use_pdl=True).use_v4 is True
    assert SituRouteSumKernel(10, 2, 4, use_pdl=False).use_v4 is False

    # Prefill kernels accept PDL flags and support n_frags=1 (tile_m=16, tile_n=64).
    pf_nv = SituPrefillNVFP4Kernel(
        n_dim=2304,
        k_dim=2304,
        num_experts=128,
        top_k=8,
        is_fc1=True,
        has_csf=True,
        tile_m=16,
        tile_n=64,
        use_pdl=True,
        release_dependents=True,
    )
    assert (
        pf_nv.n_frags == 1
        and pf_nv.use_pdl is True
        and pf_nv.release_dependents is True
    )
    pf_mx = SituPrefillMXFP8Kernel(
        n_dim=2304,
        k_dim=2304,
        num_experts=128,
        top_k=8,
        is_fc1=True,
        tile_m=16,
        tile_n=64,
        use_pdl=True,
        release_dependents=True,
    )
    assert (
        pf_mx.n_frags == 1
        and pf_mx.use_pdl is True
        and pf_mx.release_dependents is True
    )


@_requires_sm120
def test_mxfp8_quantizer_vectorized_matches_reference_all_k_tails():
    """Verify multi-CTA 4-lane warp-cooperative MXFP8 quantizer matches FP32 reference across K tails."""
    import cutlass
    from b12x._lib.compiler import (
        KernelCompileSpec,
        compile as b12x_compile,
        run_compiled,
    )
    from b12x._lib.utils.device import current_cuda_stream
    from b12x.moe.situ_moe._preparation import (
        _COMPILE_VERSION,
        _fake_operand,
        _kernel_operand,
    )
    from b12x.moe.situ_moe._quant import SituInputQuantMXFP8Kernel

    device = torch.device("cuda")
    stream = current_cuda_stream()
    for k in (32, 96, 1152, 2304):
        prog = b12x_compile(
            SituInputQuantMXFP8Kernel(k),
            _fake_operand(cutlass.BFloat16, 2, 16),
            _fake_operand(cutlass.Uint8, 2, 16),
            _fake_operand(cutlass.Uint8, 2, 8),
            stream,
            compile_spec=KernelCompileSpec.from_key(
                "moe.situ_moe.test_quant_mxfp8_v4", _COMPILE_VERSION, (k,)
            ),
        )
        for m in (1, 7, 33):
            torch.manual_seed(1000 + k + m)
            x = (
                torch.randn((m, k), dtype=torch.bfloat16, device=device) * 3.0
            ).contiguous()
            x[0, :32] = 0.0  # exercise zero-block UE8M0 exp=0 edge case
            q = torch.empty((m, k), dtype=torch.uint8, device=device)
            s = torch.empty((m, k // 32), dtype=torch.uint8, device=device)
            run_compiled(
                prog,
                (
                    _kernel_operand(x, cutlass.BFloat16, 16),
                    _kernel_operand(q, cutlass.Uint8, 16),
                    _kernel_operand(s, cutlass.Uint8, 8),
                    stream,
                ),
            )
            torch.cuda.synchronize()
            # Verify exact packed q and s bytes against the UE8M0/E4M3 encoding reference,
            # including explicit all-zero block scale byte (0x00) and payload (0x00).
            x_blk = x.float().view(m, k // 32, 32)
            amax = x_blk.abs().amax(dim=-1)
            need_bits = (amax / 448.0).to(torch.float32).view(torch.int32)
            mant = need_bits & 0x7FFFFF
            exp = (need_bits >> 23) & 0xFF
            exp_ceil = torch.where(mant != 0, exp + 1, exp)
            exp_clamped = torch.where(
                amax == 0.0, torch.zeros_like(exp_ceil), exp_ceil.clamp(0, 254)
            ).to(torch.uint8)
            assert torch.equal(s, exp_clamped), (
                f"MXFP8 scale byte mismatch at M={m}, K={k}"
            )
            assert int(s[0, 0].item()) == 0 and torch.all(q[0, :32] == 0)
            scale_f32 = torch.where(
                exp_clamped == 0,
                torch.zeros_like(amax),
                (exp_clamped.to(torch.int32) << 23).view(torch.float32),
            )
            inv = torch.where(
                scale_f32 > 0.0, 1.0 / scale_f32, torch.zeros_like(scale_f32)
            )
            q_ref = (
                (x_blk * inv.unsqueeze(-1))
                .clamp(-448.0, 448.0)
                .to(torch.float8_e4m3fn)
                .view(torch.uint8)
                .view(m, k)
            )
            assert torch.equal(q, q_ref), f"MXFP8 packed q mismatch at M={m}, K={k}"
            deq = _dequant_mxfp8(q.unsqueeze(0), s.unsqueeze(0)).squeeze(0)
            ref = _quant_mxfp8_ref(x)
            assert torch.equal(deq, ref), f"MXFP8 dequant mismatch at M={m}, K={k}"


@_requires_sm120
def test_route_sum_v4_and_tail_matches_reference():
    """Verify vectorized 16B SituRouteSumKernel and hidden % 8 != 0 fallback match FP32 reference."""
    import cutlass
    from b12x._lib.compiler import (
        KernelCompileSpec,
        compile as b12x_compile,
        run_compiled,
    )
    from b12x._lib.utils.device import current_cuda_stream
    from b12x.moe.situ_moe._preparation import (
        _COMPILE_VERSION,
        _fake_operand,
        _kernel_operand,
    )
    from b12x.moe.situ_moe._quant import SituRouteSumKernel

    device = torch.device("cuda")
    stream = current_cuda_stream()
    for hidden, top_k, num_experts in ((2304, 8, 128), (10, 4, 8)):
        m = 5
        torch.manual_seed(2000 + hidden)
        route_out = (
            torch.randn((m * top_k, hidden), dtype=torch.bfloat16, device=device) * 0.5
        ).contiguous()
        ids = torch.randint(
            -1, num_experts + 2, (m * top_k,), dtype=torch.int32, device=device
        ).contiguous()
        out = torch.empty((m, hidden), dtype=torch.bfloat16, device=device)
        prog = b12x_compile(
            SituRouteSumKernel(hidden, top_k, num_experts),
            _fake_operand(cutlass.BFloat16, 2, 16),
            _fake_operand(cutlass.Int32, 1, 4),
            _fake_operand(cutlass.BFloat16, 2, 16),
            stream,
            compile_spec=KernelCompileSpec.from_key(
                "moe.situ_moe.test_route_sum_v4",
                _COMPILE_VERSION,
                (hidden, top_k, num_experts),
            ),
        )
        run_compiled(
            prog,
            (
                _kernel_operand(route_out, cutlass.BFloat16, 16),
                _kernel_operand(ids, cutlass.Int32, 4),
                _kernel_operand(out, cutlass.BFloat16, 16),
                stream,
            ),
        )
        torch.cuda.synchronize()
        valid = ((ids >= 0) & (ids < num_experts)).reshape(m, top_k, 1)
        ref = (
            (route_out.float().reshape(m, top_k, hidden) * valid)
            .sum(dim=1)
            .to(torch.bfloat16)
        )
        assert torch.equal(out, ref), f"RouteSum mismatch at hidden={hidden}"


@_requires_sm120
def test_pdl_on_off_bit_exact_and_decode_tail_shapes(monkeypatch):
    """Verify PDL ON vs OFF is bit-exact across decode tail shapes (NVFP4 & MXFP8) and prefill."""
    device = torch.device("cuda")

    def _run_with_pdl(pdl_flag: str, caps, override, bind_kwargs):
        monkeypatch.setenv("B12X_SITU_MOE_PDL", pdl_flag)
        plan = situ_moe.plan(caps, override=override)
        _prepare(plan, device)
        out = torch.empty_like(bind_kwargs["x"])
        situ_moe.run(
            situ_moe.bind(
                plan,
                scratch=_alloc_aligned_scratch(plan),
                output=out,
                **bind_kwargs,
            )
        )
        torch.cuda.synchronize()
        return out

    # 1) NVFP4 CSF decode compact shape (H=256, I=128, single coalesced 128B/64B wave)
    e, h, inter, top_k, m = 8, 256, 128, 4, 4
    torch.manual_seed(3101)
    w13, s13, g13, w2, s2, g2 = _make_nvfp4_weights(e, h, inter, device)
    prep13 = situ_moe.prepare_csf_scales(_encode_csf_source(s13, quantization="nvfp4"))
    prep2 = situ_moe.prepare_csf_scales(_encode_csf_source(s2, quantization="nvfp4"))
    x = torch.randn((m, h), dtype=torch.bfloat16, device=device) * 0.5
    ids = (
        torch.stack([torch.randperm(e)[:top_k] for _ in range(m)])
        .to(torch.int32)
        .to(device)
    )
    weights = (
        torch.softmax(torch.randn((m, top_k)), dim=-1).to(torch.float32).to(device)
    )
    caps_nv = situ_moe.Caps(
        device=device,
        weight_format="nvfp4",
        hidden=h,
        intermediate=inter,
        num_experts=e,
        top_k=top_k,
        max_tokens=m,
        has_csf=True,
        deterministic_output=True,
    )
    nv_kwargs = dict(
        x=x,
        ids=ids,
        weights=weights,
        w13=w13,
        s13=prep13,
        w2=w2,
        s2=prep2,
        g13=g13,
        g2=g2,
    )
    out_nv_on = _run_with_pdl("1", caps_nv, None, nv_kwargs)
    out_nv_off = _run_with_pdl("0", caps_nv, None, nv_kwargs)
    assert torch.equal(out_nv_on, out_nv_off)
    ref_nv = _reference_situ_moe(
        x,
        ids,
        weights,
        _dequant_nvfp4(w13, s13, g13),
        _dequant_nvfp4(w2, s2, g2),
        is_nvfp4=True,
    )
    assert (
        torch.nn.functional.cosine_similarity(
            out_nv_on.float().flatten(), ref_nv.float().flatten(), dim=0
        ).item()
        > 0.999
    )

    # 2) MXFP8 decode tail shape (H=384 has_v4_tail=True, I=192 has_v4_tail=True & k_blocks % 4 == 2)
    e2, h2, inter2, top_k2, m2 = 8, 384, 192, 4, 4
    torch.manual_seed(3102)
    w13_m, s13_m, w2_m, s2_m = _make_mxfp8_weights(e2, h2, inter2, device)
    prep_s13_m = situ_moe.prepare_mxfp8_scale(
        s13_m, num_experts=e2, rows=2 * inter2, k=h2
    )
    prep_s2_m = situ_moe.prepare_mxfp8_scale(s2_m, num_experts=e2, rows=h2, k=inter2)
    x2 = torch.randn((m2, h2), dtype=torch.bfloat16, device=device) * 0.5
    ids2 = (
        torch.stack([torch.randperm(e2)[:top_k2] for _ in range(m2)])
        .to(torch.int32)
        .to(device)
    )
    weights2 = (
        torch.softmax(torch.randn((m2, top_k2)), dim=-1).to(torch.float32).to(device)
    )
    caps_mx = situ_moe.Caps(
        device=device,
        weight_format="mxfp8",
        hidden=h2,
        intermediate=inter2,
        num_experts=e2,
        top_k=top_k2,
        max_tokens=m2,
        deterministic_output=True,
    )
    mx_kwargs = dict(
        x=x2,
        ids=ids2,
        weights=weights2,
        w13=w13_m,
        s13=prep_s13_m,
        w2=w2_m,
        s2=prep_s2_m,
    )
    out_mx_on = _run_with_pdl("1", caps_mx, None, mx_kwargs)
    out_mx_off = _run_with_pdl("0", caps_mx, None, mx_kwargs)
    assert torch.equal(out_mx_on, out_mx_off)
    ref_mx = _reference_situ_moe(
        x2,
        ids2,
        weights2,
        _dequant_mxfp8(w13_m, s13_m),
        _dequant_mxfp8(w2_m, s2_m),
        is_nvfp4=False,
    )
    assert (
        torch.nn.functional.cosine_similarity(
            out_mx_on.float().flatten(), ref_mx.float().flatten(), dim=0
        ).item()
        > 0.999
    )

    # 3) Prefill deterministic path (tile_m=16, tile_n=64 -> n_frags=1 vectorized 8B FC1 epilogue + PDL)
    caps_pre = situ_moe.Caps(
        device=device,
        weight_format="nvfp4",
        hidden=h,
        intermediate=inter,
        num_experts=e,
        top_k=top_k,
        max_tokens=20,
        has_csf=True,
        deterministic_output=True,
    )
    x3 = torch.randn((20, h), dtype=torch.bfloat16, device=device) * 0.5
    ids3 = (
        torch.stack([torch.randperm(e)[:top_k] for _ in range(20)])
        .to(torch.int32)
        .to(device)
    )
    weights3 = (
        torch.softmax(torch.randn((20, top_k)), dim=-1).to(torch.float32).to(device)
    )
    pre_kwargs = dict(
        x=x3,
        ids=ids3,
        weights=weights3,
        w13=w13,
        s13=prep13,
        w2=w2,
        s2=prep2,
        g13=g13,
        g2=g2,
    )
    override_pre = situ_moe.SituMoeConfig(
        use_decode_kernel=False, prefill_tile_m=16, fused_route_sum=False
    )
    out_pre_on = _run_with_pdl("1", caps_pre, override_pre, pre_kwargs)
    out_pre_off = _run_with_pdl("0", caps_pre, override_pre, pre_kwargs)
    assert torch.equal(out_pre_on, out_pre_off)
    ref_pre = _reference_situ_moe(
        x3,
        ids3,
        weights3,
        _dequant_nvfp4(w13, s13, g13),
        _dequant_nvfp4(w2, s2, g2),
        is_nvfp4=True,
    )
    assert (
        torch.nn.functional.cosine_similarity(
            out_pre_on.float().flatten(), ref_pre.float().flatten(), dim=0
        ).item()
        > 0.999
    )

    # 4) MXFP8 deterministic prefill (tile_m=16, fused_route_sum=False) PDL=1 vs PDL=0 bit-exact.
    caps_pre_mx = situ_moe.Caps(
        device=device,
        weight_format="mxfp8",
        hidden=h2,
        intermediate=inter2,
        num_experts=e,
        top_k=top_k,
        max_tokens=20,
    )
    x4 = torch.randn((20, h2), dtype=torch.bfloat16, device=device) * 0.5
    pre_mx_kwargs = dict(
        x=x4,
        ids=ids3,
        weights=weights3,
        w13=w13_m,
        s13=prep_s13_m,
        w2=w2_m,
        s2=prep_s2_m,
    )
    out_pre_mx_on = _run_with_pdl("1", caps_pre_mx, override_pre, pre_mx_kwargs)
    out_pre_mx_off = _run_with_pdl("0", caps_pre_mx, override_pre, pre_mx_kwargs)
    assert torch.equal(out_pre_mx_on, out_pre_mx_off)
    ref_pre_mx = _reference_situ_moe(
        x4,
        ids3,
        weights3,
        _dequant_mxfp8(w13_m, s13_m),
        _dequant_mxfp8(w2_m, s2_m),
        is_nvfp4=False,
    )
    assert (
        torch.nn.functional.cosine_similarity(
            out_pre_mx_on.float().flatten(), ref_pre_mx.float().flatten(), dim=0
        ).item()
        > 0.999
    )


@_requires_sm120
def test_mxfp8_decode_extreme_scale_cancellation_is_finite():
    """Verify 16B v4 MXFP8 decode preserves 8-element overflow-safe cancellation (no +Inf/-Inf NaN)."""
    device = torch.device("cuda")
    e, h, inter, top_k, m = 2, 128, 64, 1, 1
    caps = situ_moe.Caps(
        device=device,
        weight_format="mxfp8",
        hidden=h,
        intermediate=inter,
        num_experts=e,
        top_k=top_k,
        max_tokens=m,
    )
    plan = situ_moe.plan(caps)
    _prepare(plan, device)
    sc = _alloc_aligned_scratch(plan)

    x = torch.ones((m, h), dtype=torch.bfloat16, device=device)
    ids = torch.zeros((m, top_k), dtype=torch.int32, device=device)
    weights = torch.ones((m, top_k), dtype=torch.float32, device=device)
    # One 32-element block with [+1]*16 + [-1]*16 and UE8M0 weight scale 251 (2^124):
    # scaling 8-element halves yields (+2^127 + +2^127) or exact finite cancellation to 0.0,
    # whereas scaling a 16-element sum first forms (+Inf + -Inf = NaN).
    pos1 = torch.tensor(1.0, dtype=torch.float8_e4m3fn).view(torch.uint8).item()
    neg1 = torch.tensor(-1.0, dtype=torch.float8_e4m3fn).view(torch.uint8).item()
    w13 = torch.zeros((e, 2 * inter, h), dtype=torch.uint8, device=device)
    w13[0, 0, :16] = pos1
    w13[0, 0, 16:32] = neg1
    w13[0, 1, :16] = pos1
    w13[0, 1, 16:32] = neg1
    s13_raw = torch.full((e, 2 * inter, h // 32), 127, dtype=torch.uint8, device=device)
    s13_raw[0, 0, 0] = 251
    s13_raw[0, 1, 0] = 251
    prep_s13 = situ_moe.prepare_mxfp8_scale(s13_raw, num_experts=e, rows=2 * inter, k=h)
    w2 = torch.zeros((e, h, inter), dtype=torch.uint8, device=device)
    w2[0, 0, 0] = pos1
    s2_raw = torch.full((e, h, inter // 32), 127, dtype=torch.uint8, device=device)
    prep_s2 = situ_moe.prepare_mxfp8_scale(s2_raw, num_experts=e, rows=h, k=inter)
    out = torch.empty((m, h), dtype=torch.bfloat16, device=device)
    # Verify bind() rejects scratch aliasing x, ids, weights, or output (PDL safety).
    arena_buf = sc[0]
    x_alias = arena_buf[: m * h * 2].view(torch.bfloat16).view(m, h)
    ids_alias = arena_buf[: m * top_k * 4].view(torch.int32).view(m, top_k)
    wts_alias = arena_buf[: m * top_k * 4].view(torch.float32).view(m, top_k)
    out_alias = arena_buf[: m * h * 2].view(torch.bfloat16).view(m, h)
    for bad_kw in (
        dict(x=x_alias, ids=ids, weights=weights, output=out),
        dict(x=x, ids=ids_alias, weights=weights, output=out),
        dict(x=x, ids=ids, weights=wts_alias, output=out),
        dict(x=x, ids=ids, weights=weights, output=out_alias),
    ):
        with pytest.raises(ValueError, match="overlap"):
            situ_moe.bind(
                plan,
                scratch=sc,
                w13=w13,
                s13=prep_s13,
                w2=w2,
                s2=prep_s2,
                **bad_kw,
            )

    b = situ_moe.bind(
        plan,
        scratch=sc,
        x=x,
        ids=ids,
        weights=weights,
        w13=w13,
        s13=prep_s13,
        w2=w2,
        s2=prep_s2,
        output=out,
    )
    situ_moe.run(b)
    torch.cuda.synchronize()
    assert torch.isfinite(out).all(), (
        f"Non-finite output on extreme UE8M0 cancellation: {out}"
    )
    assert float(out[0, 0].item()) == 0.0

    # 2) Two-block FC2 cross-block cancellation: I=64, [+1]*32 + [-1]*32, both weight scales 251 (2^124).
    # Without 0.25x pre-scale / 4.0x post-reduce, each 32-element block forms +/-2^129 = +/-Inf -> NaN.
    w13_2 = torch.zeros((e, 2 * inter, h), dtype=torch.uint8, device=device)
    w13_2[0, :, 0] = (
        pos1  # non-zero finite SiTU output (~constant > 0 across all 64 channels)
    )
    s13_2 = situ_moe.prepare_mxfp8_scale(
        torch.full((e, 2 * inter, h // 32), 127, dtype=torch.uint8, device=device),
        num_experts=e,
        rows=2 * inter,
        k=h,
    )
    w2_2 = torch.zeros((e, h, inter), dtype=torch.uint8, device=device)
    w2_2[0, 0, :32] = pos1
    w2_2[0, 0, 32:64] = neg1
    s2_2_raw = torch.full((e, h, inter // 32), 127, dtype=torch.uint8, device=device)
    s2_2_raw[0, 0, 0] = 251
    s2_2_raw[0, 0, 1] = 251
    s2_2 = situ_moe.prepare_mxfp8_scale(s2_2_raw, num_experts=e, rows=h, k=inter)
    out2 = torch.empty((m, h), dtype=torch.bfloat16, device=device)
    b2 = situ_moe.bind(
        plan,
        scratch=sc,
        x=x,
        ids=ids,
        weights=weights,
        w13=w13_2,
        s13=s13_2,
        w2=w2_2,
        s2=s2_2,
        output=out2,
    )
    situ_moe.run(b2)
    torch.cuda.synchronize()
    assert torch.isfinite(out2).all(), (
        f"Non-finite output on 2-block FC2 cancellation: {out2}"
    )
    assert float(out2[0, 0].item()) == 0.0


@_requires_sm120
def test_pdl_reused_scratch_changing_inputs_cuda_graph(monkeypatch):
    """Verify PDL coherent producer-consumer edges under repeated CUDA-graph replay with mutated inputs."""
    from b12x._lib.quant.csf_encode import encode_csf_source

    monkeypatch.setenv("B12X_SITU_MOE_PDL", "1")
    device = torch.device("cuda")
    e, h, inter, top_k, m = 8, 256, 128, 2, 4
    for fmt, has_csf in (("nvfp4", True), ("mxfp8", False)):
        caps = situ_moe.Caps(
            device=device,
            weight_format=fmt,
            hidden=h,
            intermediate=inter,
            num_experts=e,
            top_k=top_k,
            max_tokens=m,
            has_csf=has_csf,
        )
        plan = situ_moe.plan(caps)
        _prepare(plan, device)
        sc = _alloc_aligned_scratch(plan)
        x = torch.zeros((m, h), dtype=torch.bfloat16, device=device)
        ids = torch.zeros((m, top_k), dtype=torch.int32, device=device)
        weights = torch.zeros((m, top_k), dtype=torch.float32, device=device)
        out = torch.empty((m, h), dtype=torch.bfloat16, device=device)
        torch.manual_seed(4200 + (1 if fmt == "mxfp8" else 0))
        if fmt == "nvfp4":
            w13, s13, g13, w2, s2, g2 = _make_nvfp4_weights(e, h, inter, device)
            prep13 = situ_moe.prepare_csf_scales(
                encode_csf_source(s13, quantization="nvfp4")
            )
            prep2 = situ_moe.prepare_csf_scales(
                encode_csf_source(s2, quantization="nvfp4")
            )
            bnd = situ_moe.bind(
                plan,
                scratch=sc,
                x=x,
                ids=ids,
                weights=weights,
                w13=w13,
                s13=prep13,
                w2=w2,
                s2=prep2,
                g13=g13,
                g2=g2,
                output=out,
            )
            w13_f, w2_f = _dequant_nvfp4(w13, s13, g13), _dequant_nvfp4(w2, s2, g2)
        else:
            w13, s13, w2, s2 = _make_mxfp8_weights(e, h, inter, device)
            prep13 = situ_moe.prepare_mxfp8_scale(
                s13, num_experts=e, rows=2 * inter, k=h
            )
            prep2 = situ_moe.prepare_mxfp8_scale(s2, num_experts=e, rows=h, k=inter)
            bnd = situ_moe.bind(
                plan,
                scratch=sc,
                x=x,
                ids=ids,
                weights=weights,
                w13=w13,
                s13=prep13,
                w2=w2,
                s2=prep2,
                output=out,
            )
            w13_f, w2_f = _dequant_mxfp8(w13, s13), _dequant_mxfp8(w2, s2)

        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            situ_moe.run(bnd)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            situ_moe.run(bnd)
        torch.cuda.synchronize()

        for step in range(3):
            torch.manual_seed(5000 + step)
            x.copy_(
                torch.randn((m, h), dtype=torch.bfloat16, device=device)
                * (0.3 + 0.2 * step)
            )
            ids.copy_(
                torch.stack([torch.randperm(e)[:top_k] for _ in range(m)])
                .to(torch.int32)
                .to(device)
            )
            weights.copy_(
                torch.softmax(torch.randn((m, top_k)), dim=-1)
                .to(torch.float32)
                .to(device)
            )
            g.replay()
            torch.cuda.synchronize()
            ref = _reference_situ_moe(
                x, ids, weights, w13_f, w2_f, is_nvfp4=(fmt == "nvfp4")
            )
            cos = torch.nn.functional.cosine_similarity(
                out.float().flatten(), ref.float().flatten(), dim=0
            ).item()
            assert cos > 0.995, (
                f"PDL CUDA-graph replay mismatch fmt={fmt} step={step}: cos={cos}"
            )
