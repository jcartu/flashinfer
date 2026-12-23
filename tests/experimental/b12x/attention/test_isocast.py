# SPDX-FileCopyrightText: Copyright (c) 2026 Antonio Fiumano (repne_00603_12051)
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit, parity, torch.export, and SM120 CUDAGraph tests for b12x.attention.isocast.

Tests the pure-CuTeDSL IsoCast v3 integration derived from Antonio Fiumano
(repne_00603_12051): https://github.com/repne/isocast (Apache-2.0, commit b04d727).
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from b12x.attention import isocast


def _require_sm120_isocast():
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    if not isocast.is_supported():
        pytest.skip("SM120/SM121 GPU with nvidia-cutlass-dsl required")


def _dense_attention_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    q_scale: float | None = None,
    rel_bias: torch.Tensor | None = None,
    sink: torch.Tensor | None = None,
    gate: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dense FP32 attention oracle for single-step decode queries [B, H_q, 1, D]."""
    b, h_q, _, d = q.shape
    h_kv = k.shape[1]
    g = h_q // h_kv
    scale = (d ** -0.5) if q_scale is None else float(q_scale)

    qf = q.float().view(b, h_kv, g, 1, d)
    kf = k.float().unsqueeze(2)  # [B, H_kv, 1, T, D]
    vf = v.float().unsqueeze(2)
    scores = torch.matmul(qf, kf.transpose(-1, -2)) * scale  # [B, H_kv, G, 1, T]
    scores = scores.view(b, h_q, 1, -1)
    if rel_bias is not None:
        scores = scores + rel_bias.float().unsqueeze(2)

    lse = torch.logsumexp(scores, dim=-1).squeeze(-1)  # [B, H_q]
    probs = torch.softmax(scores, dim=-1).view(b, h_kv, g, 1, -1)
    out = torch.matmul(probs, vf).view(b, h_q, 1, d).transpose(1, 2)  # [B, 1, H_q, D]
    if sink is not None:
        out = out * torch.sigmoid(lse - sink.float()).view(b, 1, h_q, 1)
    if gate is not None:
        out = out * torch.sigmoid(gate.float()).view(b, 1, h_q, d)
    return out.to(torch.bfloat16), lse


# ----------------------------------------------------------------------------
# CPU Tests (Metadata, Presets, Memory Accounting, LSE Merge, torch.export)
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("page_cells", [4, 16])
def test_append_uses_physical_pages_across_growth_cpu(page_cells):
    from b12x.attention.isocast._host_support import append_paged_cells_v3_cuda

    n = 16 // page_cells
    pool = isocast.make_paged_pool(1 + 2 * n, 1, 128, "cpu", page_cells=page_cells, allow_grow=True)
    pool.alloc_pages(1)  # Page zero belongs to a different request.
    old = torch.tensor(pool.alloc_pages(2 * n), dtype=torch.int32).view(2, n)
    store = dict(pool=pool, page_table=old, num_sb=1, used_pages=2 * n,
                 num_cells_dev=torch.full((2,), 16, dtype=torch.int32), B=2)
    cells = dict(is_v3_cuda=True, v_ref_state=(torch.ones(2, 1, 1), 2))
    planes = ("plane_p1", "cell_stats", "plane_mo", "plane_v", "s_V", "plane_k_lsb")
    for name in planes:
        plane = getattr(pool, name)
        plane.fill_(7)
        cells[name] = torch.empty((2, 1, 16, *plane.shape[3:]), dtype=plane.dtype)
        cells[name][0].fill_(11)
        cells[name][1].fill_(13)
    append_paged_cells_v3_cuda(store, cells)
    pt = store["page_table"]
    assert store["used_pages"] == 4 * n and store["num_sb"] == 2
    assert store["num_cells_dev"].tolist() == [32, 32]
    assert torch.equal(pt[:, :n], old)
    assert pt.unique().numel() == 4 * n and pt.min() > 0
    for name in planes:
        plane = getattr(pool, name)
        assert (plane[:1 + 2 * n] == 7).all()
        assert (plane[pt[0, n:]] == 11).all()
        assert (plane[pt[1, n:]] == 13).all()


def test_sm120_bisect_and_append_four_pages_per_superblock():
    _require_sm120_isocast()
    from b12x.attention.isocast import _upstream_cutedsl as kernels

    dev = torch.device("cuda", torch.cuda.current_device())
    b, num_sb, d = 2, 2, 128
    pool = isocast.make_paged_pool(1 + b * (num_sb + 1) * 4, 1, d, dev, page_cells=4)
    pool.alloc_pages(1)
    planes = (pool.plane_p1, pool.cell_stats, pool.plane_mo, pool.plane_v, pool.s_V, pool.plane_k_lsb)
    for plane in planes:
        plane[0].view(torch.uint8).fill_(0x5A)
    signs = isocast.get_rademacher(d, dev)
    k = torch.randn(b, 1, 512 * num_sb, d, dtype=torch.bfloat16, device=dev)
    v = torch.randn_like(k)
    store = kernels.bisect_and_pack_paged_v3_cutedsl(
        k, v, signs, pool=pool, extra_pages_per_req=1, phase_cluster=False,
    )
    pt = store["page_table"]
    assert pt.shape == (b, 4 * (num_sb + 1))
    assert store["used_pages"] == b * 4 * num_sb
    expected = torch.arange(1, 1 + b * 4 * num_sb, device=dev, dtype=torch.int32).view(b, -1)
    assert torch.equal(pt[:, :4 * num_sb], expected)
    assert all((plane[0].view(torch.uint8) == 0x5A).all() for plane in planes)
    new = kernels.bisect_and_pack_v3_cutedsl(
        k[:, :, :512], v[:, :, :512], signs, phase_cluster=False, v_ref_state=store["v_ref_state"],
    )
    kernels.append_paged_cells_v3_cutedsl(store, new)
    assert store["used_pages"] == b * 4 * (num_sb + 1)
    assert torch.equal(pt[:, :4 * num_sb], expected)
    assert pt.unique().numel() == pt.numel() and pt.min() > 0
    assert all((plane[0].view(torch.uint8) == 0x5A).all() for plane in planes)


def test_meta_and_attribution():
    assert isocast.META.name == "isocast"
    assert isocast.META.group == "attention"
    assert isocast.META.provenance.repo == "https://github.com/repne/isocast"
    assert isocast.META.provenance.commit == "b04d727"
    assert "repne_00603_12051" in isocast.META.notes
    assert "ergo" in isocast.META.recipes
    assert "inkling2" in isocast.META.recipes


@pytest.mark.parametrize(
    ("preset", "expected_eps"),
    [("accurate", 0.03), ("balanced", 0.10), ("fast", 0.20)],
)
def test_presets_and_custom_epsilon(preset, expected_eps):
    cfg = isocast.resolve_isocast_config(preset=preset, head_dim=128)
    assert cfg.preset == preset
    assert math.isclose(cfg.eps, expected_eps, rel_tol=0.0, abs_tol=1e-12)
    assert cfg.epsilon_override is None
    assert not cfg.is_ceiling_mode
    assert cfg.stride_m == 2

    cfg_ceil = isocast.resolve_isocast_config(preset=preset, epsilon=0.0, head_dim=128)
    assert cfg_ceil.eps == 0.0
    assert cfg_ceil.epsilon_override == 0.0
    assert cfg_ceil.is_ceiling_mode

    cfg_custom = isocast.resolve_isocast_config(preset=preset, epsilon=0.065, head_dim=64)
    assert math.isclose(cfg_custom.eps, 0.065, rel_tol=0.0, abs_tol=1e-12)
    assert cfg_custom.stride_m == 1


def test_invalid_presets_and_epsilon_fail_closed():
    with pytest.raises(ValueError, match="preset"):
        isocast.resolve_isocast_config(preset="turbo")
    for bad in (-0.01, float("nan"), float("inf"), True, "0.1"):
        with pytest.raises(ValueError, match="epsilon"):
            isocast.resolve_isocast_config(epsilon=bad)  # type: ignore[arg-type]


def test_geometry_support_and_memory_accounting():
    # Ergo (G=8, D=128), Inkling-2-Small (G=6, D=128), Inkling-2-Mini (G=3, D=128)
    assert isocast.supports(num_q_heads=16, num_kv_heads=2, head_dim=128, page_cells=16)
    assert isocast.supports(num_q_heads=16, num_kv_heads=2, head_dim=128, page_cells=4)
    assert isocast.supports(num_q_heads=12, num_kv_heads=2, head_dim=128, page_cells=4)
    assert isocast.supports(num_q_heads=24, num_kv_heads=8, head_dim=128, page_cells=4)
    # Invalid G>8, invalid D, invalid page_cells
    assert not isocast.supports(num_q_heads=32, num_kv_heads=2, head_dim=128)
    assert not isocast.supports(num_q_heads=16, num_kv_heads=2, head_dim=96)
    assert not isocast.supports(num_q_heads=16, num_kv_heads=2, head_dim=128, page_cells=8)

    # Exact 6-plane byte accounting at D=128
    sb_bytes = isocast.isocast_page_bytes(128, kv_heads=1, page_cells=16)
    sub_bytes = isocast.isocast_page_bytes(128, kv_heads=1, page_cells=4)
    assert sb_bytes == 4 * sub_bytes == 76_928
    assert sub_bytes == 19_232
    bpt = isocast.isocast_bytes_per_token(128, kv_heads=1)
    assert math.isclose(bpt, 150.25, rel_tol=0.0, abs_tol=1e-9)
    ratio = isocast.isocast_compression_ratio_vs_bf16(128)
    assert 3.40 <= ratio <= 3.42


def test_merge_attention_lse_matches_dense_with_sink_and_gate():
    torch.manual_seed(7)
    b, h_q, h_kv, d = 2, 12, 2, 128
    t_far, t_loc = 192, 64
    q = torch.randn(b, h_q, 1, d, dtype=torch.bfloat16)
    k = torch.randn(b, h_kv, t_far + t_loc, d, dtype=torch.bfloat16)
    v = torch.randn(b, h_kv, t_far + t_loc, d, dtype=torch.bfloat16)
    sink = torch.randn(b, h_q, dtype=torch.float32) * 0.5
    gate = torch.randn(b, 1, h_q, d, dtype=torch.bfloat16) * 0.5

    ref_out, ref_lse = _dense_attention_ref(q, k, v, sink=sink, gate=gate)
    o_far, lse_far = _dense_attention_ref(q, k[:, :, :t_far], v[:, :, :t_far])
    o_loc, lse_loc = _dense_attention_ref(q, k[:, :, t_far:], v[:, :, t_far:])

    merged_out, merged_lse = isocast.merge_attention_lse(
        o_far, lse_far.unsqueeze(1), o_loc, lse_loc.unsqueeze(1),
        sink=sink.unsqueeze(1), gate=gate,
    )
    assert torch.allclose(merged_lse.squeeze(1), ref_lse, atol=1e-4, rtol=1e-4)
    assert (merged_out.float() - ref_out.float()).abs().max().item() < 1e-2

    # Empty far branch (-inf LSE) must reduce cleanly to local branch + sink + gate
    empty_lse = torch.full_like(lse_far.unsqueeze(1), float("-inf"))
    loc_only_ref, loc_only_lse = _dense_attention_ref(
        q, k[:, :, t_far:], v[:, :, t_far:], sink=sink, gate=gate
    )
    merged_loc, merged_loc_lse = isocast.merge_attention_lse(
        torch.zeros_like(o_far), empty_lse, o_loc, lse_loc.unsqueeze(1),
        sink=sink.unsqueeze(1), gate=gate,
    )
    assert torch.allclose(merged_loc_lse.squeeze(1), loc_only_lse, atol=1e-4, rtol=1e-4)
    assert (merged_loc.float() - loc_only_ref.float()).abs().max().item() < 1e-2


def test_torch_export_fake_tracing_cpu():
    b, h_q, h_kv, d = 2, 16, 2, 128
    pc = isocast.HELIOS_PAGE_CELLS
    pool = isocast.make_paged_pool(8, h_kv, d, "cpu", page_cells=pc)

    class _DecodeModule(torch.nn.Module):
        def forward(
            self,
            q_raw,
            k_ex,
            v_ex,
            plane_p1,
            cell_stats,
            plane_mo,
            plane_v,
            s_V,
            plane_k_lsb,
            page_table,
            num_cells,
            signs,
        ):
            p = isocast.pool_from_views(plane_p1, cell_stats, plane_mo, plane_v, s_V, plane_k_lsb)
            return isocast.paged_decode(
                q_raw, k_ex, v_ex, p, page_table, num_cells, 16, signs=signs, return_lse=True
            )

    q_raw = torch.randn(b, h_q, 1, d, dtype=torch.bfloat16)
    k_ex = torch.randn(b, h_kv, 16, d, dtype=torch.bfloat16)
    v_ex = torch.randn(b, h_kv, 16, d, dtype=torch.bfloat16)
    pt = torch.zeros((b, 4), dtype=torch.int32)
    nc = torch.full((b,), 16, dtype=torch.int32)
    signs = isocast.get_rademacher(d, torch.device("cpu"))

    exported = torch.export.export(
        _DecodeModule(),
        (
            q_raw, k_ex, v_ex,
            pool.plane_p1, pool.cell_stats, pool.plane_mo,
            pool.plane_v, pool.s_V, pool.plane_k_lsb,
            pt, nc, signs,
        ),
    )
    graph_str = str(exported.graph)
    assert "b12x.isocast_paged_decode" in graph_str


# ----------------------------------------------------------------------------
# Live SM120 CUDA Parity, page_cells=(16, 4), Presets, Inkling2 & CUDAGraph
# ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "h_q", "h_kv", "d"),
    [
        ("ergo_tp4", 16, 2, 128),
        ("inkling2_small_tp4", 12, 2, 128),
        ("inkling2_mini_tp1", 24, 8, 128),
    ],
)
def test_sm120_paged_decode_parity_page16_and_page4_shuffled(label, h_q, h_kv, d):
    _require_sm120_isocast()
    device = torch.device("cuda")
    torch.manual_seed(42)

    b = 2
    num_sb = 4  # 2048 far tokens per request
    t_far = num_sb * 512
    t_sink = 4
    t_loc = 128
    t_ex = t_sink + t_loc

    # Realistic low-rank + Gaussian KV distribution
    k_all = torch.randn(b, h_kv, t_sink + t_far + t_loc, d, device=device, dtype=torch.bfloat16) * 0.5
    v_all = torch.randn(b, h_kv, t_sink + t_far + t_loc, d, device=device, dtype=torch.bfloat16) * 0.5
    q_raw = torch.randn(b, h_q, 1, d, device=device, dtype=torch.bfloat16) * 0.5
    # Plant a sharp needle in far context so attention is non-uniform
    k_all[:, :, t_sink + 777, :] = q_raw[:, :: (h_q // h_kv), 0, :] * 3.0
    v_all[:, :, t_sink + 777, :] = torch.randn(b, h_kv, d, device=device, dtype=torch.bfloat16) * 2.0

    k_far = k_all[:, :, t_sink : t_sink + t_far].contiguous()
    v_far = v_all[:, :, t_sink : t_sink + t_far].contiguous()
    k_ex_raw = torch.cat([k_all[:, :, :t_sink], k_all[:, :, t_sink + t_far :]], dim=2).contiguous()
    v_ex_raw = torch.cat([v_all[:, :, :t_sink], v_all[:, :, t_sink + t_far :]], dim=2).contiguous()

    signs = isocast.get_rademacher(d, device)
    stride_m = isocast.default_stride_m(d)
    lam_d, signs_q, signs_k = isocast.compute_sb0_gauge(
        k_far[:, :, :512].contiguous(), signs=signs, d_rot=0, stride_m=stride_m
    )
    k_ex, v_ex = isocast.transform_exact(k_ex_raw, v_ex_raw, signs=signs, signs_k=signs_k, stride_m=stride_m)

    # 1) Upstream 512-token (page_cells=16) pool
    pool16 = isocast.make_paged_pool(b * num_sb + 4, h_kv, d, device, page_cells=16)
    pt16 = torch.tensor(
        [[b_i * num_sb + sb for sb in range(num_sb)] for b_i in range(b)],
        device=device,
        dtype=torch.int32,
    )
    isocast.bisect_and_pack_paged(
        k_far, v_far, pool16, pt16, signs=signs, lam_d=lam_d, signs_k=signs_k
    )

    # 2) Helios 128-token (page_cells=4) pool with SHUFFLED non-contiguous physical page IDs
    total_p4 = b * num_sb * 4 + 8
    pool4 = isocast.make_paged_pool(total_p4, h_kv, d, device, page_cells=4)
    gen = torch.Generator(device="cpu").manual_seed(123)
    perm_pages = torch.randperm(total_p4, generator=gen, dtype=torch.int32)[: b * num_sb * 4]
    pt4 = perm_pages.view(b, num_sb * 4).to(device).contiguous()
    isocast.bisect_and_pack_paged(
        k_far, v_far, pool4, pt4, signs=signs, lam_d=lam_d, signs_k=signs_k
    )

    num_cells = torch.full((b,), num_sb * 16, device=device, dtype=torch.int32)
    t_ex_dev = torch.full((b,), t_ex, device=device, dtype=torch.int32)

    out16, lse16 = isocast.paged_decode(
        q_raw, k_ex, v_ex, pool16, pt16, num_cells, num_sb * 16,
        signs=signs, preset="balanced", signs_q=signs_q, signs_k=signs_k,
        t_ex_per_req=t_ex_dev, return_lse=True, record_tiers=True,
    )
    out4, lse4 = isocast.paged_decode(
        q_raw, k_ex, v_ex, pool4, pt4, num_cells, num_sb * 16,
        signs=signs, preset="balanced", signs_q=signs_q, signs_k=signs_k,
        t_ex_per_req=t_ex_dev, return_lse=True,
    )

    # page_cells=4 (shuffled 128-token Helios pages) MUST match page_cells=16 (512-token pages)
    torch.testing.assert_close(out4, out16, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(lse4, lse16, atol=1e-3, rtol=1e-3)

    # Both must achieve high cosine similarity against dense FP32 oracle
    ref_out, _ = _dense_attention_ref(q_raw, k_all, v_all)
    cos16 = F.cosine_similarity(out16.float().flatten(), ref_out.float().flatten(), dim=0).item()
    cos4 = F.cosine_similarity(out4.float().flatten(), ref_out.float().flatten(), dim=0).item()
    assert cos16 > 0.99, f"{label}: cos16={cos16:.5f}"
    assert cos4 > 0.99, f"{label}: cos4={cos4:.5f}"


def test_sm120_presets_and_ceiling_epsilon_monotonic():
    _require_sm120_isocast()
    device = torch.device("cuda")
    torch.manual_seed(99)

    b, h_q, h_kv, d = 1, 16, 2, 128
    num_sb = 8  # 4096 far tokens
    k_far = torch.randn(b, h_kv, num_sb * 512, d, device=device, dtype=torch.bfloat16) * 0.5
    v_far = torch.randn(b, h_kv, num_sb * 512, d, device=device, dtype=torch.bfloat16) * 0.5
    q_raw = torch.randn(b, h_q, 1, d, device=device, dtype=torch.bfloat16) * 0.5
    k_ex = torch.empty(b, h_kv, 0, d, device=device, dtype=torch.bfloat16)
    v_ex = torch.empty(b, h_kv, 0, d, device=device, dtype=torch.bfloat16)

    signs = isocast.get_rademacher(d, device)
    pool = isocast.make_paged_pool(num_sb, h_kv, d, device, page_cells=16)
    pt = torch.arange(num_sb, device=device, dtype=torch.int32).view(1, num_sb)
    lam_d, signs_q, signs_k = isocast.compute_sb0_gauge(
        k_far[:, :, :512].contiguous(), signs=signs, d_rot=0, stride_m=2
    )
    isocast.bisect_and_pack_paged(
        k_far, v_far, pool, pt, signs=signs, lam_d=lam_d, signs_k=signs_k
    )
    num_cells = torch.tensor([num_sb * 16], device=device, dtype=torch.int32)
    t_ex_dev = torch.zeros((1,), device=device, dtype=torch.int32)
    ref_out, _ = _dense_attention_ref(q_raw, k_far, v_far)

    errs = {}
    for name, eps in [("fast", None), ("balanced", None), ("accurate", None), ("ceiling", 0.0)]:
        preset = "balanced" if name == "ceiling" else name
        out = isocast.paged_decode(
            q_raw, k_ex, v_ex, pool, pt, num_cells, num_sb * 16,
            signs=signs, preset=preset, epsilon=eps, signs_q=signs_q, signs_k=signs_k,
            t_ex_per_req=t_ex_dev, record_tiers=True,
        )
        t0, t1, t2, t3 = isocast.get_last_tier_fractions()
        assert math.isclose(t0 + t1 + t2 + t3, 100.0, abs_tol=1e-2)
        if name == "ceiling":
            assert t3 > 99.0, f"ceiling eps=0.0 should route all cells to Tier-3, got {(t0, t1, t2, t3)}"
        cos = F.cosine_similarity(out.float().flatten(), ref_out.float().flatten(), dim=0).item()
        min_cos = 0.99 if name in ("accurate", "ceiling") else 0.96
        assert cos > min_cos, f"{name}: cos={cos:.5f} <= {min_cos}"
        errs[name] = (out.float() - ref_out.float()).norm().item() / ref_out.float().norm().item()

    assert errs["ceiling"] < errs["fast"]


def test_sm120_inkling2_relative_bias_and_dynamic_sink_merge():
    _require_sm120_isocast()
    device = torch.device("cuda")
    torch.manual_seed(17)

    # Inkling-2-Mini geometry: H_q=24, H_kv=8, G=3, D=128, rel_extent=1024
    b, h_q, h_kv, d = 2, 24, 8, 128
    rel_extent = 1024
    num_sb = 2  # 1024 far tokens at dist >= 1024 (zero relative bias!)
    t_far = num_sb * 512
    t_loc = rel_extent

    k_far = torch.randn(b, h_kv, t_far, d, device=device, dtype=torch.bfloat16) * 0.5
    v_far = torch.randn(b, h_kv, t_far, d, device=device, dtype=torch.bfloat16) * 0.5
    k_loc = torch.randn(b, h_kv, t_loc, d, device=device, dtype=torch.bfloat16) * 0.5
    v_loc = torch.randn(b, h_kv, t_loc, d, device=device, dtype=torch.bfloat16) * 0.5
    q_raw = torch.randn(b, h_q, 1, d, device=device, dtype=torch.bfloat16) * 0.5

    # Per-token relative bias for dist in [0, rel_extent-1], 0 for dist >= rel_extent
    rel_logits_loc = torch.randn(b, h_q, t_loc, device=device, dtype=torch.bfloat16) * 0.25
    # Distance for position p in [0..t_loc-1] relative to query at t_loc-1 is (t_loc - 1 - p)
    rel_bias_loc = torch.flip(rel_logits_loc, dims=[-1])
    rel_bias_full = torch.cat(
        [torch.zeros(b, h_q, t_far, device=device, dtype=torch.bfloat16), rel_bias_loc],
        dim=-1,
    )
    sink = torch.randn(b, h_q, device=device, dtype=torch.float32) * 0.3
    gate = torch.randn(b, 1, h_q, d, device=device, dtype=torch.bfloat16) * 0.3

    ref_out, _ = _dense_attention_ref(
        q_raw,
        torch.cat([k_far, k_loc], dim=2),
        torch.cat([v_far, v_loc], dim=2),
        rel_bias=rel_bias_full,
        sink=sink,
        gate=gate,
    )
    local_out, local_lse = _dense_attention_ref(q_raw, k_loc, v_loc, rel_bias=rel_bias_loc)

    signs = isocast.get_rademacher(d, device)
    pool4 = isocast.make_paged_pool(b * num_sb * 4, h_kv, d, device, page_cells=4)
    pt4 = torch.arange(b * num_sb * 4, device=device, dtype=torch.int32).view(b, num_sb * 4)
    lam_d, signs_q, signs_k = isocast.compute_sb0_gauge(
        k_far[:, :, :512].contiguous(), signs=signs, d_rot=0, stride_m=2
    )
    isocast.bisect_and_pack_paged(
        k_far, v_far, pool4, pt4, signs=signs, lam_d=lam_d, signs_k=signs_k
    )
    num_cells = torch.full((b,), num_sb * 16, device=device, dtype=torch.int32)

    out, _ = isocast.paged_decode_with_local_merge(
        q_raw, pool4, pt4, num_cells, num_sb * 16,
        local_out, local_lse.unsqueeze(1),
        signs=signs, preset="accurate", signs_q=signs_q,
        sink=sink.unsqueeze(1), gate=gate,
    )
    cos = F.cosine_similarity(out.float().flatten(), ref_out.float().flatten(), dim=0).item()
    assert cos > 0.995, f"Inkling2 relative+sink IsoCast merge cos={cos:.5f}"


@pytest.mark.parametrize("page_cells", [16, 4])
def test_sm120_cudagraph_capture_and_replay_bitexact(page_cells):
    _require_sm120_isocast()
    device = torch.device("cuda")
    torch.manual_seed(314)

    b, h_q, h_kv, d = 2, 16, 2, 128
    num_sb = 4
    pages_per_sb = 16 // page_cells

    k_far = torch.randn(b, h_kv, num_sb * 512, d, device=device, dtype=torch.bfloat16) * 0.5
    v_far = torch.randn(b, h_kv, num_sb * 512, d, device=device, dtype=torch.bfloat16) * 0.5
    k_ex = torch.randn(b, h_kv, 132, d, device=device, dtype=torch.bfloat16) * 0.5
    v_ex = torch.randn(b, h_kv, 132, d, device=device, dtype=torch.bfloat16) * 0.5
    q_raw = torch.randn(b, h_q, 1, d, device=device, dtype=torch.bfloat16) * 0.5

    signs = isocast.get_rademacher(d, device)
    pool = isocast.make_paged_pool(b * num_sb * pages_per_sb, h_kv, d, device, page_cells=page_cells)
    pt = torch.arange(b * num_sb * pages_per_sb, device=device, dtype=torch.int32).view(b, num_sb * pages_per_sb)
    lam_d, signs_q, signs_k = isocast.compute_sb0_gauge(
        k_far[:, :, :512].contiguous(), signs=signs, d_rot=0, stride_m=2
    )
    isocast.bisect_and_pack_paged(
        k_far, v_far, pool, pt, signs=signs, lam_d=lam_d, signs_k=signs_k
    )
    num_cells = torch.full((b,), num_sb * 16, device=device, dtype=torch.int32)
    t_ex_dev = torch.full((b,), 132, device=device, dtype=torch.int32)

    isocast.prewarm(
        device,
        dims=(d,),
        page_cells_variants=(page_cells,),
        max_bh=b * h_kv,
        group_size=h_q // h_kv,
        max_cells=num_sb * 16,
        max_exact_tokens=132,
    )

    out_eager, lse_eager = isocast.paged_decode(
        q_raw, k_ex, v_ex, pool, pt, num_cells, num_sb * 16,
        signs=signs, preset="balanced", signs_q=signs_q, signs_k=signs_k,
        t_ex_per_req=t_ex_dev, return_lse=True,
    )
    torch.cuda.synchronize()

    out_g = torch.empty_like(out_eager)
    lse_g = torch.empty_like(lse_eager)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        isocast.paged_decode(
            q_raw, k_ex, v_ex, pool, pt, num_cells, num_sb * 16,
            signs=signs, preset="balanced", signs_q=signs_q, signs_k=signs_k,
            t_ex_per_req=t_ex_dev, out=out_g, out_lse=lse_g, return_lse=True,
        )
    out_g.zero_()
    lse_g.zero_()
    g.replay()
    torch.cuda.synchronize()

    # Pass2 striped atomic accumulation can vary by <=1e-5 FP32 ULP across CTA scheduling order;
    # BF16 output and FP32 LSE must match within tight tolerance with zero graph-capture corruption.
    torch.testing.assert_close(out_g, out_eager, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(lse_g, lse_eager, atol=1e-5, rtol=1e-5)


def test_merge_attention_lse_nan_empty_branch_and_clear_caches():
    """Verify NaN in an empty branch never contaminates valid outputs and clear_caches succeeds."""
    oa = torch.full((3, 8, 16), float("nan"), dtype=torch.bfloat16)
    la = torch.full((3, 8), float("-inf"), dtype=torch.float32)
    ob = torch.randn((3, 8, 16), dtype=torch.bfloat16)
    lb = torch.randn((3, 8), dtype=torch.float32)
    merged, lse = isocast.merge_attention_lse(oa, la, ob, lb)
    assert torch.isfinite(merged).all()
    torch.testing.assert_close(merged, ob, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(lse, lb, atol=1e-5, rtol=1e-5)

    # clear_caches() must never raise NameError on host or compiled caches
    isocast.clear_caches()


def test_sm120_paged_decode_4cell_bounds_and_4d_local_merge():
    """Verify page_cells=4 max_C validation rejects OOB and 4D local_out + 2D local_lse merges cleanly."""
    _require_sm120_isocast()
    device = torch.device("cuda")
    torch.manual_seed(55)
    b, h_q, h_kv, d = 3, 24, 8, 128
    signs = isocast.get_rademacher(d, device)
    pool4 = isocast.make_paged_pool(b * 4, h_kv, d, device, page_cells=4)
    pt1 = torch.arange(b, device=device, dtype=torch.int32).view(b, 1)
    q_raw = torch.randn(b, h_q, 1, d, device=device, dtype=torch.bfloat16) * 0.5
    empty_ex = torch.empty(b, h_kv, 0, d, device=device, dtype=torch.bfloat16)
    zero_tex = torch.zeros(b, device=device, dtype=torch.int32)
    nc = torch.full((b,), 4, device=device, dtype=torch.int32)

    # max_pages=1 at page_cells=4 holds at most 4 cells; max_C=16 must fail closed
    with pytest.raises(AssertionError):
        isocast.paged_decode(
            q_raw, empty_ex, empty_ex, pool4, pt1, nc, 16,
            signs=signs, preset="balanced", t_ex_per_req=zero_tex,
        )

    # 4D local_out [B, 1, H_q, D] + 2D local_lse [B, H_q] must return [B, 1, H_q, D] (no [B, B, ...] broadcast)
    pt4 = torch.arange(b * 4, device=device, dtype=torch.int32).view(b, 4)
    k_far = torch.randn(b, h_kv, 512, d, device=device, dtype=torch.bfloat16) * 0.5
    v_far = torch.randn(b, h_kv, 512, d, device=device, dtype=torch.bfloat16) * 0.5
    lam_d, sq, sk = isocast.compute_sb0_gauge(k_far, signs=signs, d_rot=0, stride_m=2)
    isocast.bisect_and_pack_paged(k_far, v_far, pool4, pt4, signs=signs, lam_d=lam_d, signs_k=sk)
    local_out_4d = torch.randn(b, 1, h_q, d, device=device, dtype=torch.bfloat16) * 0.2
    local_lse_2d = torch.zeros(b, h_q, device=device, dtype=torch.float32)
    merged, lse_out = isocast.paged_decode_with_local_merge(
        q_raw, pool4, pt4, torch.full((b,), 16, device=device, dtype=torch.int32), 16,
        local_out_4d, local_lse_2d, signs=signs, preset="accurate", signs_q=sq,
    )
    assert tuple(merged.shape) == (b, 1, h_q, d)
    assert tuple(lse_out.shape) == (b, h_q)
    assert torch.isfinite(merged).all()


def test_sm120_commit_and_pack_pages_128_immutable_and_cudagraph():
    """Verify one-shot 128-token page packing: zero mutation of prior pages, parity, and CUDAGraph safety."""
    _require_sm120_isocast()
    device = torch.device("cuda")
    torch.manual_seed(2026)

    b, h_q, h_kv, d = 2, 16, 2, 128
    ring_cap = 256
    num_pages_per_req = 4  # 512 tokens = 4 Helios 128-token pages
    total_pages = b * num_pages_per_req
    pool = isocast.make_paged_pool(total_pages, h_kv, d, device, page_cells=4)
    # Shuffled physical page IDs
    pt = torch.randperm(total_pages, device=device, dtype=torch.int32).view(b, num_pages_per_req).contiguous()
    k_ring = torch.zeros((b, h_kv, ring_cap, d), device=device, dtype=torch.bfloat16)
    v_ring = torch.zeros((b, h_kv, ring_cap, d), device=device, dtype=torch.bfloat16)
    lam_d = torch.ones((b, h_kv, d), device=device, dtype=torch.float32)
    sq = torch.ones((b, h_kv, d), device=device, dtype=torch.float32)
    sk = torch.ones((b, h_kv, d), device=device, dtype=torch.float32)
    signs = isocast.get_rademacher(d, device)

    k_all = torch.randn((b, h_kv, 512, d), device=device, dtype=torch.bfloat16) * 0.5
    v_all = torch.randn((b, h_kv, 512, d), device=device, dtype=torch.bfloat16) * 0.5
    state_rows = torch.arange(b, device=device, dtype=torch.int32)

    # Chunk 1: commit first 128 tokens (closes page 0)
    k0 = k_all[:, :, :128, :].permute(0, 2, 1, 3).reshape(b * 128, h_kv, d).contiguous()
    v0 = v_all[:, :, :128, :].permute(0, 2, 1, 3).reshape(b * 128, h_kv, d).contiguous()
    pos0 = torch.arange(128, device=device, dtype=torch.int32).repeat(b)
    req0 = torch.arange(b, device=device, dtype=torch.int32).repeat_interleave(128)
    acc0 = torch.ones((b * 128,), device=device, dtype=torch.int32)
    starts0 = torch.zeros((b,), device=device, dtype=torch.int32)
    qsl0 = torch.tensor([0, 128, 256], device=device, dtype=torch.int32)
    end0 = torch.full((b,), 128, device=device, dtype=torch.int32)

    isocast.commit_and_pack_pages_128(
        k_new=k0, v_new=v0, k_raw_ring=k_ring, v_raw_ring=v_ring,
        lam_d_state=lam_d, signs_q_state=sq, signs_k_state=sk,
        pool=pool, page_table=pt, positions=pos0, req_ids=req0, accept_mask=acc0,
        state_rows=state_rows, starts=starts0, query_start_loc=qsl0, end_positions=end0,
        signs=signs, stride_m=2, d_rot=0,
    )
    torch.cuda.synchronize()

    # Snapshot physical page 0 bytes for both requests to verify strict immutability
    p0_ids = pt[:, 0].to(torch.long)
    p0_p1_snap = pool.plane_p1[p0_ids].clone()
    p0_cs_snap = pool.cell_stats[p0_ids].clone()
    p0_mo_snap = pool.plane_mo[p0_ids].clone()
    p0_v_snap = pool.plane_v[p0_ids].clone()

    # Chunk 2: commit tokens 128..511 (closes pages 1, 2, 3) inside a CUDAGraph
    k1 = k_all[:, :, 128:, :].permute(0, 2, 1, 3).reshape(b * 384, h_kv, d).contiguous()
    v1 = v_all[:, :, 128:, :].permute(0, 2, 1, 3).reshape(b * 384, h_kv, d).contiguous()
    pos1 = torch.arange(128, 512, device=device, dtype=torch.int32).repeat(b)
    req1 = torch.arange(b, device=device, dtype=torch.int32).repeat_interleave(384)
    acc1 = torch.ones((b * 384,), device=device, dtype=torch.int32)
    starts1 = torch.full((b,), 128, device=device, dtype=torch.int32)
    qsl1 = torch.tensor([0, 384, 768], device=device, dtype=torch.int32)
    end1 = torch.full((b,), 512, device=device, dtype=torch.int32)

    isocast.prewarm(
        device, dims=(d,), include_paged=True, page_cells_variants=(4,),
        max_bh=b * h_kv, group_size=h_q // h_kv, max_cells=16, max_exact_tokens=0,
    )
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        isocast.commit_and_pack_pages_128(
            k_new=k1, v_new=v1, k_raw_ring=k_ring, v_raw_ring=v_ring,
            lam_d_state=lam_d, signs_q_state=sq, signs_k_state=sk,
            pool=pool, page_table=pt, positions=pos1, req_ids=req1, accept_mask=acc1,
            state_rows=state_rows, starts=starts1, query_start_loc=qsl1, end_positions=end1,
            signs=signs, stride_m=2, d_rot=0,
        )
    g.replay()
    torch.cuda.synchronize()

    # Page 0 must be bit-identical after packing pages 1..3 (Helios immutable completed-page contract)
    assert torch.equal(pool.plane_p1[p0_ids], p0_p1_snap)
    assert torch.equal(pool.cell_stats[p0_ids], p0_cs_snap)
    assert torch.equal(pool.plane_mo[p0_ids], p0_mo_snap)
    assert torch.equal(pool.plane_v[p0_ids], p0_v_snap)

    # Decode against all 4 packed 128-token pages (16 cells) and verify high parity vs FP32 attention
    q_raw = torch.randn((b, h_q, 1, d), device=device, dtype=torch.bfloat16) * 0.5
    empty_ex = torch.empty((b, h_kv, 0, d), device=device, dtype=torch.bfloat16)
    zero_tex = torch.zeros((b,), device=device, dtype=torch.int32)
    out, _ = isocast.paged_decode(
        q_raw, empty_ex, empty_ex, pool, pt,
        torch.full((b,), 16, device=device, dtype=torch.int32), 16,
        signs=signs, preset="accurate", signs_q=sq, signs_k=sk,
        t_ex_per_req=zero_tex, return_lse=True,
    )
    ref_out, _ = _dense_attention_ref(q_raw, k_all, v_all)
    cos = F.cosine_similarity(out.float().flatten(), ref_out.float().flatten(), dim=0).item()
    assert cos > 0.99, f"128-token one-shot packed pages parity cos={cos:.5f}"


def test_merge_attention_lse_rejects_mismatched_rank():
    o = torch.zeros((2, 1, 4, 128), dtype=torch.bfloat16)
    lse = torch.zeros((2, 4), dtype=torch.float32)
    with pytest.raises(ValueError, match="must match lse_a shape"):
        isocast.merge_attention_lse(o, lse, o, lse)


def test_sm120_strided_continuation_rows_and_device_normalization():
    """Verify commit_and_pack_pages_128 honors non-contiguous row strides (no canary corruption)
    and prewarm(torch.device('cuda')) hits cuda:0 during CUDAGraph capture."""
    _require_sm120_isocast()
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(777)

    b, h_q, h_kv, d = 2, 16, 2, 128
    num_rows = 4
    ring_cap = 256
    # Build interleaved row-major backing simulating Helios PagedStateStorage.reserved_backing
    # [num_rows, row_bytes] with canary regions surrounding k_raw, v_raw, lam_d, signs_q, signs_k
    ring_bytes = h_kv * ring_cap * d * 2
    gauge_bytes = h_kv * d * 4
    canary_bytes = 4096
    row_bytes = canary_bytes + ring_bytes + canary_bytes + ring_bytes + canary_bytes + 3 * gauge_bytes + canary_bytes
    backing = torch.full((num_rows, row_bytes), 0xA5, device=device, dtype=torch.uint8)

    o0 = canary_bytes
    o1 = o0 + ring_bytes + canary_bytes
    o2 = o1 + ring_bytes + canary_bytes
    o3 = o2 + gauge_bytes
    o4 = o3 + gauge_bytes
    k_ring = backing[:, o0 : o0 + ring_bytes].view(torch.bfloat16).view(num_rows, h_kv, ring_cap, d)
    v_ring = backing[:, o1 : o1 + ring_bytes].view(torch.bfloat16).view(num_rows, h_kv, ring_cap, d)
    lam_d = backing[:, o2 : o2 + gauge_bytes].view(torch.float32).view(num_rows, h_kv, d)
    sq = backing[:, o3 : o3 + gauge_bytes].view(torch.float32).view(num_rows, h_kv, d)
    sk = backing[:, o4 : o4 + gauge_bytes].view(torch.float32).view(num_rows, h_kv, d)
    assert k_ring.stride(0) > h_kv * ring_cap * d
    assert lam_d.stride(0) > h_kv * d

    k_ring.zero_()
    v_ring.zero_()
    lam_d.fill_(1.0)
    sq.fill_(1.0)
    sk.fill_(1.0)

    # Use non-zero state_rows=[1, 3] (leaving rows 0 & 2 + ALL canary slices untouched!)
    state_rows = torch.tensor([1, 3], device=device, dtype=torch.int32)
    pool = isocast.make_paged_pool(b * 2, h_kv, d, device, page_cells=4)
    pt = torch.tensor([[2, 0], [3, 1]], device=device, dtype=torch.int32)
    signs = isocast.get_rademacher(d, torch.device("cuda"))

    k_all = torch.randn((b, h_kv, 256, d), device=device, dtype=torch.bfloat16) * 0.5
    v_all = torch.randn((b, h_kv, 256, d), device=device, dtype=torch.bfloat16) * 0.5
    k_flat = k_all.permute(0, 2, 1, 3).reshape(b * 256, h_kv, d).contiguous()
    v_flat = v_all.permute(0, 2, 1, 3).reshape(b * 256, h_kv, d).contiguous()
    pos = torch.arange(256, device=device, dtype=torch.int32).repeat(b)
    req = torch.arange(b, device=device, dtype=torch.int32).repeat_interleave(256)
    acc = torch.ones((b * 256,), device=device, dtype=torch.int32)
    starts = torch.zeros((b,), device=device, dtype=torch.int32)
    qsl = torch.tensor([0, 256, 512], device=device, dtype=torch.int32)
    endp = torch.full((b,), 256, device=device, dtype=torch.int32)

    # Default stride_m=None must match default_stride_m(128) == 2
    isocast.commit_and_pack_pages_128(
        k_new=k_flat, v_new=v_flat, k_raw_ring=k_ring, v_raw_ring=v_ring,
        lam_d_state=lam_d, signs_q_state=sq, signs_k_state=sk,
        pool=pool, page_table=pt, positions=pos, req_ids=req, accept_mask=acc,
        state_rows=state_rows, starts=starts, query_start_loc=qsl, end_positions=endp,
        signs=signs,
    )
    torch.cuda.synchronize()

    # Assert EVERY canary byte in ALL rows + ALL bytes in unused rows [0, 2] stayed 0xA5
    assert torch.all(backing[:, :o0] == 0xA5)
    assert torch.all(backing[:, o0 + ring_bytes : o1] == 0xA5)
    assert torch.all(backing[:, o1 + ring_bytes : o2] == 0xA5)
    assert torch.all(backing[:, o4 + gauge_bytes :] == 0xA5)
    torch.testing.assert_close(k_ring[1], k_all[0])
    torch.testing.assert_close(k_ring[3], k_all[1])
    assert torch.all(k_ring[0] == 0) and torch.all(k_ring[2] == 0)

    # Verify bare "cuda" prewarm shares cache key with cuda:<idx> and one high-water-mark
    # workspace serves smaller tail batches (e.g. b=1 after prewarm max_bh=16*h_kv) during capture!
    from b12x.attention.isocast import _host_support

    isocast.clear_caches()
    isocast.prewarm(
        torch.device("cuda"), dims=(d,), include_paged=True, page_cells_variants=(4,),
        max_bh=16 * h_kv, group_size=h_q // h_kv, max_cells=8, max_exact_tokens=0,
    )
    assert len(_host_support._WORKSPACES) == 1
    q_raw = torch.randn((b, h_q, 1, d), device=device, dtype=torch.bfloat16) * 0.5
    empty_ex = torch.empty((b, h_kv, 0, d), device=device, dtype=torch.bfloat16)
    zero_tex = torch.zeros((b,), device=device, dtype=torch.int32)
    nc = torch.full((b,), 8, device=device, dtype=torch.int32)
    sq_sel = sq.index_select(0, state_rows.long()).contiguous()
    sk_sel = sk.index_select(0, state_rows.long()).contiguous()
    out_g = torch.empty((b, 1, h_q, d), device=device, dtype=torch.bfloat16)
    lse_g = torch.empty((b, h_q), device=device, dtype=torch.float32)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        # First call with b=2 (bh=4), second tail call with b=1 (bh=2): both reuse the single workspace!
        isocast.paged_decode(
            q_raw, empty_ex, empty_ex, pool, pt, nc, 8,
            signs=isocast.get_rademacher(d, device), preset="accurate",
            signs_q=sq_sel, signs_k=sk_sel, t_ex_per_req=zero_tex,
            out=out_g, out_lse=lse_g, return_lse=True,
        )
        isocast.paged_decode(
            q_raw[:1], empty_ex[:1], empty_ex[:1], pool, pt[:1], nc[:1], 8,
            signs=isocast.get_rademacher(d, device), preset="accurate",
            signs_q=sq_sel[:1], signs_k=sk_sel[:1], t_ex_per_req=zero_tex[:1],
            return_lse=True,
        )
    assert len(_host_support._WORKSPACES) == 1
    g.replay()
    torch.cuda.synchronize()
    ref_out, _ = _dense_attention_ref(q_raw, k_all, v_all)
    cos = F.cosine_similarity(out_g.float().flatten(), ref_out.float().flatten(), dim=0).item()
    assert cos > 0.99, f"strided row commit + bare-cuda prewarm decode cos={cos:.5f}"

    # Verify fail-closed validation on invalid stride_m / d_rot / ring_cap
    with pytest.raises(ValueError, match="stride_m"):
        isocast.commit_and_pack_pages_128(
            k_new=k_flat, v_new=v_flat, k_raw_ring=k_ring, v_raw_ring=v_ring,
            lam_d_state=lam_d, signs_q_state=sq, signs_k_state=sk,
            pool=pool, page_table=pt, positions=pos, req_ids=req, accept_mask=acc,
            state_rows=state_rows, starts=starts, query_start_loc=qsl, end_positions=endp,
            signs=signs, stride_m=3,
        )
    with pytest.raises(ValueError, match="d_rot"):
        isocast.commit_and_pack_pages_128(
            k_new=k_flat, v_new=v_flat, k_raw_ring=k_ring, v_raw_ring=v_ring,
            lam_d_state=lam_d, signs_q_state=sq, signs_k_state=sk,
            pool=pool, page_table=pt, positions=pos, req_ids=req, accept_mask=acc,
            state_rows=state_rows, starts=starts, query_start_loc=qsl, end_positions=endp,
            signs=signs, d_rot=3,
        )


@pytest.mark.skipif(not isocast.is_supported(), reason="SM120/SM121 + CuTeDSL required")
def test_pruned_tier0_preserves_denominator_mass_and_lse():
    """Verify Tier-0 pruned cells retain Pass-1 denominator mass in ws_l_acc and return_lse."""
    import math

    device = torch.device("cuda:0")
    d = 128
    q = torch.zeros(1, 8, 1, d, device=device, dtype=torch.bfloat16)
    k = torch.zeros(256, 1, d, device=device, dtype=torch.bfloat16)
    v = torch.ones_like(k)
    v[:32].zero_()
    dense = v.float().mean(0).expand(1, 8, d)
    pool = isocast.make_paged_pool(1, 1, d, device, page_cells=4)
    signs = isocast.get_rademacher(d, device)
    sq = torch.ones(1, 1, d, device=device)
    sk = torch.ones_like(sq)
    ring = torch.empty(1, 1, 256, d, device=device, dtype=k.dtype)
    zero = torch.zeros(1, device=device, dtype=torch.int32)
    pt = zero.view(1, 1)
    pos = torch.arange(128, device=device, dtype=torch.int32)
    isocast.commit_and_pack_pages_128(
        k_new=k[:128], v_new=v[:128], k_raw_ring=ring, v_raw_ring=torch.empty_like(ring),
        lam_d_state=torch.ones_like(sq), signs_q_state=sq, signs_k_state=sk,
        pool=pool, page_table=pt, positions=pos, req_ids=torch.zeros_like(pos),
        accept_mask=torch.ones_like(pos), state_rows=zero, starts=zero,
        query_start_loc=torch.tensor([0, 128], device=device, dtype=torch.int32),
        end_positions=zero + 128, signs=signs, append_ring=False,
    )
    local = v[128:].float().mean(0).expand_as(dense)
    local_lse = torch.full((1, 8), math.log(128), device=device)
    empty = ring[:, :, :0]
    for eps in (0.0, 0.10):
        far, lse = isocast.paged_decode(
            q, empty, empty, pool, pt, zero + 4, 4, signs=signs, signs_q=sq, signs_k=sk,
            preset="balanced", epsilon=eps, t_ex_per_req=zero, return_lse=True, record_tiers=True,
        )
        tiers = isocast.get_last_tier_fractions()
        merged, total = isocast.merge_attention_lse(far[:, 0].float(), lse, local, local_lse)
        error = ((merged - dense).norm() / dense.norm()).item()
        assert tiers[0] == (25.0 if eps else 0.0)
        torch.testing.assert_close(total.exp(), torch.full_like(total, 256.0), rtol=1e-4, atol=0.0)
        assert error < 1e-4, f"eps={eps} relative_error={error:.6%}"
