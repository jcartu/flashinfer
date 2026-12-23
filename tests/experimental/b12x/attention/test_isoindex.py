# SPDX-FileCopyrightText: Copyright (c) 2026 Antonio Fiumano (repne / repne_00603_12051)
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU and SM120 CUDA verification tests for b12x.attention.isoindex.

Credits: Antonio Fiumano (repne / repne_00603_12051, https://github.com/repne/isoindex).
"""

from __future__ import annotations

import math
import pytest
import torch

from b12x.attention import isoindex


def test_isoindex_meta_and_provenance():
    assert isoindex.META.name == "isoindex"
    assert isoindex.META.group == "attention"
    assert isoindex.META.provenance.repo == "https://github.com/repne/isoindex"
    assert isoindex.META.provenance.commit == "0d1c233"
    assert "Antonio Fiumano" in isoindex.META.notes


def test_presets_and_epsilon_calibration():
    fast = isoindex.resolve_isoindex_config("fast", page_size_groups=16)
    bal = isoindex.resolve_isoindex_config("balanced", page_size_groups=16)
    acc = isoindex.resolve_isoindex_config("accurate", page_size_groups=16)

    assert (fast.lsb_bits, fast.z_param) == (2, 1.0)
    assert (bal.lsb_bits, bal.z_param) == (4, 1.0)
    assert (acc.lsb_bits, acc.z_param) == (4, 1.5)

    assert fast.bytes_per_group == 66
    assert fast.bytes_per_page == 1056
    assert math.isclose(fast.bytes_per_token, 16.5, rel_tol=1e-9)
    assert bal.bytes_per_group == 98
    assert bal.bytes_per_page == 1568
    assert math.isclose(bal.bytes_per_token, 24.5, rel_tol=1e-9)
    assert math.isclose(fast.compression_ratio_vs_bf16, 4096 / 1056, rel_tol=1e-9)
    assert math.isclose(bal.compression_ratio_vs_bf16, 4096 / 1568, rel_tol=1e-9)

    # Custom epsilon monotonicity: smaller epsilon -> larger z_param
    z_loose = isoindex.epsilon_to_z_param(0.20)
    z_std = isoindex.epsilon_to_z_param(0.15865525393145707)
    z_tight = isoindex.epsilon_to_z_param(0.05)
    z_strict = isoindex.epsilon_to_z_param(0.01)
    z_zero = isoindex.epsilon_to_z_param(0.0)

    assert math.isclose(z_std, 1.0, abs_tol=1e-6)
    assert z_loose < z_std < z_tight < z_strict < z_zero
    assert z_zero == isoindex.MAX_Z_PARAM

    custom = isoindex.resolve_isoindex_config("balanced", epsilon=0.05, page_size_groups=16)
    assert custom.lsb_bits == 4
    assert math.isclose(custom.z_param, z_tight, rel_tol=1e-9)
    assert math.isclose(custom.effective_epsilon, 0.05, rel_tol=1e-9)

    with pytest.raises(ValueError):
        isoindex.resolve_isoindex_config("invalid")
    with pytest.raises(ValueError):
        isoindex.epsilon_to_z_param(-0.01)
    with pytest.raises(ValueError):
        isoindex.epsilon_to_z_param(0.5)
    with pytest.raises(ValueError):
        isoindex.epsilon_to_z_param(float("nan"))
    with pytest.raises(TypeError):
        isoindex.epsilon_to_z_param(True)


def test_cache_requirements_page64_and_page128():
    req64_fast = isoindex.cache_requirements(main_page_size=64, preset="fast")
    assert req64_fast.page_size_groups == 16
    assert req64_fast.msb_page_shape == (16, 32)
    assert req64_fast.scale_page_shape == (16,)
    assert req64_fast.lsb_page_shape == (16, 32)
    assert req64_fast.total_page_nbytes == 1056
    assert req64_fast.bf16_selector_page_nbytes == 4096
    assert req64_fast.saved_bytes_per_page == 3040

    req64_bal = isoindex.cache_requirements(main_page_size=64, preset="balanced")
    assert req64_bal.lsb_page_shape == (16, 64)
    assert req64_bal.total_page_nbytes == 1568
    assert req64_bal.saved_bytes_per_page == 2528

    req128_acc = isoindex.cache_requirements(main_page_size=128, preset="accurate")
    assert req128_acc.page_size_groups == 32
    assert req128_acc.msb_page_shape == (32, 32)
    assert req128_acc.lsb_page_shape == (32, 64)
    assert req128_acc.total_page_nbytes == 3136


@pytest.mark.parametrize("entry", ["commit_and_pack", "select_positions", "sparse_attention_e2e", "runner"])
def test_single_axis_paths_reject_mrope_without_writing(entry):
    import inspect

    raw = torch.tensor([[[120, 17, 29]]], dtype=torch.int64)
    before = raw.view(torch.uint8).clone()
    if entry == "runner":
        fn = isoindex.PreparedIsoIndexRunner(
            config=isoindex.resolve_isoindex_config("balanced"), ws=None, gauge=None, softmax_scale=1.0
        )
    else:
        fn = getattr(isoindex, entry)
    # The guard must precede any workspace access or kernel launch.
    args = {name: None for name, p in inspect.signature(fn).parameters.items() if p.default is p.empty}
    args.update(raw_rope_positions=raw, raw_index_key=torch.zeros(1, 128, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="MRoPE.*bridge"):
        fn(**args)
    if entry == "runner":
        with pytest.raises(ValueError, match="QSA bridge inputs"):
            fn(**args, rope_positions=raw[0])
    assert torch.equal(raw.view(torch.uint8), before)


def test_custom_op_torch_export_symint_cpu():
    """Verify b12x::isoindex_select_and_attend traces cleanly under torch.export with dynamic batch."""
    cfg = isoindex.resolve_isoindex_config("balanced", page_size_groups=16)

    class _DummyExportModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.runner = isoindex.PreparedIsoIndexRunner(
                config=cfg,
                ws=None,
                gauge=None,
                softmax_scale=256.0**-0.5,
                apply_norm_rope=False,
            )

        def forward(
            self,
            query,
            index_query,
            raw_index_key,
            main_k_cache,
            main_v_cache,
            k_descale,
            v_descale,
            main_block_table,
            comp_block_table,
            raw_state_slot_ids,
            request_ids,
            query_positions,
            sequence_lengths,
            q_norm_w,
            k_norm_w,
            rope_cos,
            rope_sin,
            isoindex_msb,
            isoindex_scale,
            isoindex_lsb,
            raw_k_ring,
            raw_logical_positions,
            raw_rope_positions,
            output,
            selected_positions,
            partial_output,
            partial_lse,
        ):
            self.runner(
                query=query,
                index_query=index_query,
                raw_index_key=raw_index_key,
                main_k_cache=main_k_cache,
                main_v_cache=main_v_cache,
                k_descale=k_descale,
                v_descale=v_descale,
                main_block_table=main_block_table,
                comp_block_table=comp_block_table,
                raw_state_slot_ids=raw_state_slot_ids,
                request_ids=request_ids,
                query_positions=query_positions,
                sequence_lengths=sequence_lengths,
                q_norm_w=q_norm_w,
                k_norm_w=k_norm_w,
                rope_cos=rope_cos,
                rope_sin=rope_sin,
                isoindex_msb=isoindex_msb,
                isoindex_scale=isoindex_scale,
                isoindex_lsb=isoindex_lsb,
                raw_k_ring=raw_k_ring,
                raw_logical_positions=raw_logical_positions,
                raw_rope_positions=raw_rope_positions,
                output=output,
                selected_positions=selected_positions,
                partial_output=partial_output,
                partial_lse=partial_lse,
            )
            return output

    B, pages = 2, 4
    args = (
        torch.zeros((B, 8, 256), dtype=torch.bfloat16),
        torch.zeros((B, 4, 128), dtype=torch.bfloat16),
        torch.zeros((B, 128), dtype=torch.bfloat16),
        torch.zeros((pages, 64, 2, 256), dtype=torch.float8_e4m3fn),
        torch.zeros((pages, 64, 2, 256), dtype=torch.float8_e4m3fn),
        torch.ones((1,), dtype=torch.float32),
        torch.ones((1,), dtype=torch.float32),
        torch.zeros((B, pages), dtype=torch.int32),
        torch.zeros((B, pages), dtype=torch.int32),
        torch.zeros((B,), dtype=torch.int64),
        torch.zeros((B,), dtype=torch.int64),
        torch.zeros((B,), dtype=torch.int64),
        torch.full((B,), 128, dtype=torch.int32),
        torch.zeros((128,), dtype=torch.float32),
        torch.zeros((128,), dtype=torch.float32),
        torch.ones((256, 32), dtype=torch.float32),
        torch.zeros((256, 32), dtype=torch.float32),
        torch.zeros((pages, 16, 32), dtype=torch.uint8),
        torch.zeros((pages, 16), dtype=torch.float16),
        torch.zeros((pages, 16, 64), dtype=torch.uint8),
        torch.zeros((B, 8, 128), dtype=torch.bfloat16),
        torch.full((B, 8), -1, dtype=torch.int64),
        torch.full((B, 8), -1, dtype=torch.int64),
        torch.zeros((B, 8, 256), dtype=torch.bfloat16),
        torch.full((B, 2051), -1, dtype=torch.int32),
        torch.zeros((B, 8, 8, 256), dtype=torch.float32),
        torch.zeros((B, 8, 8), dtype=torch.float32),
    )
    mod = _DummyExportModule()
    rows_dim = torch.export.Dim("rows", min=1, max=64)
    dynamic_shapes = tuple(
        {0: rows_dim} if i in (0, 1, 2, 7, 8, 9, 10, 11, 12, 20, 21, 22, 23, 24, 25, 26) else None
        for i in range(len(args))
    )
    exported = torch.export.export(mod, args, dynamic_shapes=dynamic_shapes)
    ops = [str(n.target) for n in exported.graph.nodes if n.op == "call_function"]
    assert any("isoindex_select_and_attend" in op for op in ops)


def test_meta_tiny_epsilon_and_calibrated_gauge_cpu(tmp_path):
    """Verify OpMeta contract, ultra-small epsilon stability, and per-layer gauge loading."""
    assert isoindex.META.api_style in ("planned", "oneshot", "stateful")
    assert isinstance(isoindex.META.notes, str)
    assert isoindex.epsilon_to_z_param(1e-20) == isoindex.MAX_Z_PARAM
    assert isoindex.epsilon_to_z_param(1e-300) == isoindex.MAX_Z_PARAM

    pt_path = tmp_path / "gauge.pt"
    eye = torch.eye(64, dtype=torch.float32)
    ones = torch.ones(64, dtype=torch.float32)
    rad = torch.ones(128, dtype=torch.float32)
    payload = {
        "layer.0.mu_k_nope": torch.zeros(64, dtype=torch.float32),
        "layer.0.gq_rope": ones,
        "layer.0.GQ_nope": eye,
        "layer.0.gk_rope": ones,
        "layer.0.GK_nope": eye,
        "layer.0.rad128": rad,
        "layer.7.mu_k_nope": torch.full((64,), 0.25, dtype=torch.float32),
        "layer.7.gq_rope": ones * 2.0,
        "layer.7.GQ_nope": eye,
        "layer.7.gk_rope": ones * 0.5,
        "layer.7.GK_nope": eye,
        "layer.7.rad128": -rad,
    }
    torch.save(payload, pt_path)
    if isoindex.is_supported():
        dev = torch.device("cuda", torch.cuda.current_device())
        g0 = isoindex.load_calibrated_gauge(pt_path, 0, dev)
        g7 = isoindex.load_calibrated_gauge(pt_path, 7, dev)
        assert float(g0.mu_k_nope[0].item()) == 0.0
        assert float(g7.mu_k_nope[0].item()) == pytest.approx(0.25)
        assert float(g7.rad128[0].item()) == -1.0


@pytest.mark.skipif(not isoindex.is_supported(), reason="SM120/SM121 + CuTeDSL required")
@pytest.mark.parametrize("page_size_groups", [16, 32])
@pytest.mark.parametrize(
    "preset,epsilon",
    [
        ("fast", None),
        ("balanced", None),
        ("accurate", None),
        ("balanced", 0.04),
    ],
)
def test_sm120_select_parity_and_cudagraph(page_size_groups: int, preset: str, epsilon: float | None):
    """Verify page_size_groups=16 (Qwen4 page=64) & 32 (page=128) selection recall + CUDAGraph."""
    dev = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(1234)
    cfg = isoindex.resolve_isoindex_config(
        preset=preset,
        epsilon=epsilon,
        page_size_groups=page_size_groups,
    )
    B = 4
    G_tot = 2048  # 8192 tokens -> >512 groups so Pass-1/Filter/Refine/TopK all execute
    num_pages_per_req = G_tot // page_size_groups
    total_pages = B * num_pages_per_req

    # Test zero-copy Helios tensor binding via pool_from_tensors
    req = isoindex.cache_requirements(main_page_size=page_size_groups * 4, config=cfg)
    msb = torch.zeros((total_pages, *req.msb_page_shape), dtype=req.msb_dtype, device=dev)
    scale = torch.zeros((total_pages, *req.scale_page_shape), dtype=req.scale_dtype, device=dev)
    lsb = torch.zeros((total_pages, *req.lsb_page_shape), dtype=req.lsb_dtype, device=dev)
    pool = isoindex.pool_from_tensors(msb, scale, lsb)
    ws = isoindex.allocate_workspace(B, G_tot, cfg, dev)
    gauge = isoindex.build_identity_gauge(dev)

    # Shuffled physical page table to verify non-identity paging on both psg=16 and psg=32
    perm = torch.randperm(total_pages, device=dev, dtype=torch.int32)
    comp_bt = perm.view(B, num_pages_per_req).contiguous()

    k_comp = torch.randn((B, G_tot, 128), device=dev, dtype=torch.bfloat16) * 0.5
    q_in = torch.randn((B, 4, 128), device=dev, dtype=torch.bfloat16) * 0.5
    # Inject strong ground-truth peaks to verify high recall
    for b in range(B):
        peak_idx = torch.arange(b * 37, b * 37 + 64, device=dev) % G_tot
        k_comp[b, peak_idx] = q_in[b].mean(dim=0) * 3.0

    flat_slots = (
        comp_bt.unsqueeze(-1) * page_size_groups
        + torch.arange(page_size_groups, device=dev, dtype=torch.int32)
    ).reshape(-1)
    isoindex.pack_groups(
        pool=pool,
        ws=ws,
        gauge=gauge,
        k_in=k_comp.reshape(-1, 128),
        slot_mapping=flat_slots,
        from_raw=False,
    )

    req_ids = torch.arange(B, device=dev, dtype=torch.int64)
    q_pos = torch.full((B,), G_tot * 4 - 1, device=dev, dtype=torch.int64)
    seq_lens = torch.full((B,), G_tot * 4, device=dev, dtype=torch.int32)

    out_pos = isoindex.select_positions(
        pool=pool,
        ws=ws,
        gauge=gauge,
        index_query=q_in,
        comp_block_table=comp_bt,
        query_positions=q_pos,
        sequence_lengths=seq_lens,
        request_ids=req_ids,
        config=cfg,
        apply_norm_rope=False,
    )
    torch.cuda.synchronize()
    assert tuple(out_pos.shape) == (B, 2051)
    assert out_pos.dtype == torch.int32

    # Exact FP32 reference scores: sum_h ReLU(<q_h, k_g>)
    scores_ref = torch.relu(
        torch.einsum("bhd,bgd->bhg", q_in.float(), k_comp.float())
    ).sum(dim=1)
    topk_ref = torch.topk(scores_ref, 512, dim=-1).indices
    recalls = []
    for b in range(B):
        ref_set = set(topk_ref[b].tolist())
        valid_toks = [p for p in out_pos[b].tolist() if p >= 0]
        got_set = {p // 4 for p in valid_toks}
        recalls.append(len(ref_set & got_set) / 512.0)
    mean_recall = sum(recalls) / len(recalls)
    min_expected = 0.90 if preset == "fast" else 0.95
    assert mean_recall >= min_expected, f"Recall@512={mean_recall:.4f} < {min_expected}"

    # Verify prefill 4-query tiled kernel matches decode selection (same selected token set;
    # parallel CTA atomicAdd makes output order within the 2051-wide slot array nondeterministic)
    prefill_pos = torch.full((B, 2051), -1, device=dev, dtype=torch.int32)
    isoindex.select_positions_prefill(
        pool=pool,
        ws=ws,
        gauge=gauge,
        index_query=q_in,
        comp_block_table=comp_bt,
        query_positions=q_pos,
        sequence_lengths=seq_lens,
        selected_positions_out=prefill_pos,
        request_ids=req_ids,
        config=cfg,
        apply_norm_rope=False,
    )
    torch.cuda.synchronize()
    assert torch.equal(
        prefill_pos.sort(dim=-1).values, out_pos.sort(dim=-1).values
    ), "Prefill quad kernel selected set mismatch vs decode selection"

    # Verify CUDAGraph capture & replay produces identical selected token set
    ref_sorted = out_pos.sort(dim=-1).values.clone()
    out_pos.fill_(-1)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        cg_pos = isoindex.select_positions(
            pool=pool,
            ws=ws,
            gauge=gauge,
            index_query=q_in,
            comp_block_table=comp_bt,
            query_positions=q_pos,
            sequence_lengths=seq_lens,
            request_ids=req_ids,
            config=cfg,
            apply_norm_rope=False,
        )
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(
        cg_pos.sort(dim=-1).values, ref_sorted
    ), "CUDAGraph replay selected set mismatch vs eager selection"


@pytest.mark.skipif(not isoindex.is_supported(), reason="SM120/SM121 + CuTeDSL required")
def test_sm120_prepared_runner_e2e_and_cudagraph():
    """Verify PreparedIsoIndexRunner (custom_op + Helios 3-axis MRoPE + b12x Stage-2) + CUDAGraph."""
    dev = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(777)
    cfg = isoindex.resolve_isoindex_config(preset="balanced", page_size_groups=16)
    req = isoindex.cache_requirements(main_page_size=64, config=cfg)

    B = 2
    num_pages_per_req = 160  # 160 * 64 = 10240 tokens -> 2560 groups (> 512)
    total_pages = B * num_pages_per_req
    q_heads, kv_heads, head_dim = 16, 2, 256
    splits = 8

    msb = torch.zeros((total_pages, *req.msb_page_shape), dtype=req.msb_dtype, device=dev)
    scale = torch.zeros((total_pages, *req.scale_page_shape), dtype=req.scale_dtype, device=dev)
    lsb = torch.zeros((total_pages, *req.lsb_page_shape), dtype=req.lsb_dtype, device=dev)
    pool = isoindex.pool_from_tensors(msb, scale, lsb)
    ws = isoindex.allocate_workspace(B, num_pages_per_req * 16, cfg, dev)
    gauge = isoindex.build_identity_gauge(dev)

    main_k = torch.randn((total_pages, 64, kv_heads, head_dim), device=dev, dtype=torch.bfloat16).to(
        torch.float8_e4m3fn
    )
    main_v = torch.randn((total_pages, 64, kv_heads, head_dim), device=dev, dtype=torch.bfloat16).to(
        torch.float8_e4m3fn
    )
    k_descale = torch.ones((1,), device=dev, dtype=torch.float32)
    v_descale = torch.ones((1,), device=dev, dtype=torch.float32)
    bt = torch.arange(total_pages, device=dev, dtype=torch.int32).view(B, num_pages_per_req).contiguous()

    # Pack pre-compressed groups into the Helios-owned pool
    k_comp = torch.randn((total_pages * 16, 128), device=dev, dtype=torch.bfloat16) * 0.5
    flat_slots = torch.arange(total_pages * 16, device=dev, dtype=torch.int32)
    isoindex.pack_groups(pool=pool, ws=ws, gauge=gauge, k_in=k_comp, slot_mapping=flat_slots, from_raw=False)

    # 3-axis MRoPE raw ring (matches Qwen3.8/Qwen4 QSAState layout)
    max_slots, ring_cap = B + 1, 8
    raw_state_slot_ids = torch.arange(B, device=dev, dtype=torch.int64)
    raw_k_ring = torch.zeros((max_slots, ring_cap, 128), device=dev, dtype=torch.bfloat16)
    raw_logical_pos = torch.full((max_slots, ring_cap), -1, device=dev, dtype=torch.int64)
    raw_rope_pos = torch.full((max_slots, ring_cap, 3), -1, device=dev, dtype=torch.int64)

    query = torch.randn((B, q_heads, head_dim), device=dev, dtype=torch.bfloat16) * 0.5
    index_query = torch.randn((B, 4, 128), device=dev, dtype=torch.bfloat16) * 0.5
    raw_index_key = torch.randn((B, 128), device=dev, dtype=torch.bfloat16) * 0.5
    req_ids = torch.arange(B, device=dev, dtype=torch.int64)
    q_pos = torch.full((B,), num_pages_per_req * 64 - 1, device=dev, dtype=torch.int64)
    seq_lens = torch.full((B,), num_pages_per_req * 64, device=dev, dtype=torch.int32)
    q_norm_w = torch.ones((128,), device=dev, dtype=torch.float32)
    k_norm_w = torch.ones((128,), device=dev, dtype=torch.float32)
    rope_cos = torch.ones((num_pages_per_req * 64 + 16, 32), device=dev, dtype=torch.float32)
    rope_sin = torch.zeros((num_pages_per_req * 64 + 16, 32), device=dev, dtype=torch.float32)

    output = torch.zeros((B, q_heads, head_dim), device=dev, dtype=torch.bfloat16)
    selected_positions = torch.full((B, 2051), -1, device=dev, dtype=torch.int32)
    partial_output = torch.zeros((B, splits, q_heads, head_dim), device=dev, dtype=torch.float32)
    partial_lse = torch.zeros((B, splits, q_heads), device=dev, dtype=torch.float32)

    runner = isoindex.PreparedIsoIndexRunner(
        config=cfg,
        ws=ws,
        gauge=gauge,
        softmax_scale=1.0 / (head_dim ** 0.5),
        apply_norm_rope=True,
        attention_splits=splits,
    )
    kwargs = dict(
        query=query,
        index_query=index_query,
        raw_index_key=raw_index_key,
        main_k_cache=main_k,
        main_v_cache=main_v,
        k_descale=k_descale,
        v_descale=v_descale,
        main_block_table=bt,
        comp_block_table=bt,
        raw_state_slot_ids=raw_state_slot_ids,
        request_ids=req_ids,
        query_positions=q_pos,
        sequence_lengths=seq_lens,
        q_norm_w=q_norm_w,
        k_norm_w=k_norm_w,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        isoindex_msb=msb,
        isoindex_scale=scale,
        isoindex_lsb=lsb,
        raw_k_ring=raw_k_ring,
        raw_logical_positions=raw_logical_pos,
        raw_rope_positions=raw_rope_pos,
        output=output,
        selected_positions=selected_positions,
        partial_output=partial_output,
        partial_lse=partial_lse,
        rope_positions=torch.tensor([[120, 17, 29], [121, 18, 30]], device=dev),
        query_start_loc=torch.arange(B + 1, device=dev, dtype=torch.int64),
        is_prefilling=torch.zeros(B, device=dev, dtype=torch.bool),
        raw_interval_start_positions=torch.full((max_slots,), -1, device=dev, dtype=torch.int64),
    )
    runner(**kwargs)
    torch.cuda.synchronize()
    assert torch.isfinite(output).all()
    assert output.abs().max().item() > 0.0
    # Verify 3-axis MRoPE raw_rope_positions updated in place!
    slot0 = int(q_pos[0].item()) % ring_cap
    assert torch.equal(raw_rope_pos[:B, slot0], kwargs["rope_positions"])

    eager_out = output.clone()
    output.zero_()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        runner(**kwargs)
    g.replay()
    torch.cuda.synchronize()
    assert torch.isfinite(output).all()
    assert torch.allclose(output.float(), eager_out.float(), atol=5e-2, rtol=5e-2)


@pytest.mark.skipif(not isoindex.is_supported(), reason="SM120/SM121 + CuTeDSL required")
def test_sm120_qsa_bridge_prefill_and_inactive_rows():
    """Verify multi-token prefill + 3-axis MRoPE + inactive padded rows (-1) + CUDAGraph."""
    dev = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(999)
    cfg = isoindex.resolve_isoindex_config(preset="accurate", page_size_groups=16)
    req = isoindex.cache_requirements(main_page_size=64, config=cfg)

    T_active = 128
    T_total = 144  # includes 16 inactive padded rows (request_ids == -1)
    max_batch = 2
    num_pages = 8
    q_heads, kv_heads, head_dim = 16, 2, 256

    msb = torch.zeros((num_pages, *req.msb_page_shape), dtype=req.msb_dtype, device=dev)
    scale = torch.zeros((num_pages, *req.scale_page_shape), dtype=req.scale_dtype, device=dev)
    lsb = torch.zeros((num_pages, *req.lsb_page_shape), dtype=req.lsb_dtype, device=dev)
    ws = isoindex.allocate_workspace(32, num_pages * 16, cfg, dev)
    gauge = isoindex.build_identity_gauge(dev)

    main_k = torch.randn((num_pages, 64, kv_heads, head_dim), device=dev, dtype=torch.bfloat16).to(
        torch.float8_e4m3fn
    )
    main_v = torch.randn((num_pages, 64, kv_heads, head_dim), device=dev, dtype=torch.bfloat16).to(
        torch.float8_e4m3fn
    )
    k_descale = torch.ones((1,), device=dev, dtype=torch.float32)
    v_descale = torch.ones((1,), device=dev, dtype=torch.float32)
    bt = torch.full((max_batch, num_pages), -1, device=dev, dtype=torch.int32)
    bt[0, :4] = torch.arange(4, device=dev, dtype=torch.int32)

    raw_state_slot_ids = torch.tensor([0, 1], device=dev, dtype=torch.int64)
    raw_k_ring = torch.zeros((max_batch + 1, 8, 128), device=dev, dtype=torch.bfloat16)
    raw_logical_pos = torch.full((max_batch + 1, 8), -1, device=dev, dtype=torch.int64)
    raw_rope_pos = torch.full((max_batch + 1, 8, 3), -1, device=dev, dtype=torch.int64)
    raw_interval_start = torch.full((max_batch + 1,), -1, device=dev, dtype=torch.int64)

    query = torch.randn((T_total, q_heads, head_dim), device=dev, dtype=torch.bfloat16) * 0.5
    index_query = torch.randn((T_total, 4, 128), device=dev, dtype=torch.bfloat16) * 0.5
    raw_index_key = torch.randn((T_total, 128), device=dev, dtype=torch.bfloat16) * 0.5
    req_ids = torch.full((T_total,), -1, device=dev, dtype=torch.int64)
    req_ids[:T_active] = 0
    q_pos = torch.full((T_total,), -1, device=dev, dtype=torch.int64)
    q_pos[:T_active] = torch.arange(T_active, device=dev, dtype=torch.int64)
    rope_pos = q_pos.clamp_min(0).unsqueeze(-1).expand(T_total, 3).contiguous()
    seq_lens = torch.tensor([T_active, 0], device=dev, dtype=torch.int32)
    query_start_loc = torch.tensor([0, T_active, T_active], device=dev, dtype=torch.int64)
    is_prefilling = torch.tensor([True, False], device=dev, dtype=torch.bool)
    q_norm_w = torch.ones((128,), device=dev, dtype=torch.float32)
    k_norm_w = torch.ones((128,), device=dev, dtype=torch.float32)
    rope_cos = torch.ones((512, 32), device=dev, dtype=torch.float32)
    rope_sin = torch.zeros((512, 32), device=dev, dtype=torch.float32)

    output = torch.zeros((T_total, q_heads, head_dim), device=dev, dtype=torch.bfloat16)
    selected_positions = torch.full((T_total, 2051), -1, device=dev, dtype=torch.int32)
    partial_output = torch.empty((0,), device=dev, dtype=torch.float32)
    partial_lse = torch.empty((0,), device=dev, dtype=torch.float32)

    runner = isoindex.PreparedIsoIndexRunner(
        config=cfg,
        ws=ws,
        gauge=gauge,
        softmax_scale=1.0 / (head_dim ** 0.5),
        use_prefill_quad=True,
    )
    kwargs = dict(
        query=query,
        index_query=index_query,
        raw_index_key=raw_index_key,
        main_k_cache=main_k,
        main_v_cache=main_v,
        k_descale=k_descale,
        v_descale=v_descale,
        main_block_table=bt,
        comp_block_table=bt,
        raw_state_slot_ids=raw_state_slot_ids,
        request_ids=req_ids,
        query_positions=q_pos,
        sequence_lengths=seq_lens,
        q_norm_w=q_norm_w,
        k_norm_w=k_norm_w,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        isoindex_msb=msb,
        isoindex_scale=scale,
        isoindex_lsb=lsb,
        raw_k_ring=raw_k_ring,
        raw_logical_positions=raw_logical_pos,
        raw_rope_positions=raw_rope_pos,
        output=output,
        selected_positions=selected_positions,
        partial_output=partial_output,
        partial_lse=partial_lse,
        rope_positions=rope_pos,
        query_start_loc=query_start_loc,
        is_prefilling=is_prefilling,
        raw_interval_start_positions=raw_interval_start,
    )
    runner(**kwargs)
    torch.cuda.synchronize()
    assert torch.isfinite(output[:T_active]).all()
    assert output[:T_active].abs().max().item() > 0.0
    # Inactive padded rows must all have -1 selected positions
    assert (selected_positions[T_active:] == -1).all()
    # Nonzero scales must be packed into pages 0..1 (128 tokens = 32 groups = 2 pages of 16)
    assert (scale[:2] > 0).all()

    eager_out = output[:T_active].clone()
    output.zero_()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        runner(**kwargs)
    g.replay()
    torch.cuda.synchronize()
    assert torch.allclose(output[:T_active].float(), eager_out.float(), atol=5e-2, rtol=5e-2)


def test_dsa_prep_uses_dedicated_sh_amax_buffer():
    """Verify DSAPrepKernel isolates warp amax reductions in sh_amax rather than aliasing sh_qtmp."""
    import ast
    from pathlib import Path
    from flashinfer.experimental.b12x.attention.isoindex import _upstream_dsa as dsa

    tree = ast.parse(Path(dsa.__file__).read_text(encoding="utf-8"))
    prep = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DSAPrepKernel")
    kernel = next(n for n in prep.body if isinstance(n, ast.FunctionDef) and n.name == "kernel")
    assigns = [ast.unparse(n) for n in ast.walk(kernel) if isinstance(n, ast.Assign)]
    assert any("sh_amax = " in s for s in assigns)
    assert "sh_amax[warp] = am" in assigns
    assert "sh_qtmp[warp] = am" not in assigns


@pytest.mark.skipif(not isoindex.is_supported(), reason="SM120/SM121 + CuTeDSL required")
def test_dsa_signed_gram_h_le_16_additive_vs_cancelling():
    """Verify DSAPrepFinalizeKernel stores unsigned Gram G[i,j] for H<=16 signed weights."""
    import math
    from flashinfer.experimental.b12x.attention.isoindex import _upstream_dsa as dsa
    from flashinfer.experimental.b12x.attention.isoindex import _upstream_qsa as qsa

    device = torch.device("cuda:0")
    H, L = 4, 1024
    n_pages = L // 32
    g = torch.Generator(device=device).manual_seed(2026)
    gauge = isoindex.build_identity_gauge(device=device)
    cfg = isoindex.resolve_isoindex_config(preset="fast", page_size_groups=32)
    pool = isoindex.allocate_pool(n_pages, cfg, device)
    qsa_ws = isoindex.allocate_workspace(1, L, cfg, device)

    q_vec = torch.randn((128,), generator=g, device=device)
    q_vec = (q_vec / q_vec.norm() * 8.0).to(torch.bfloat16)
    q_f = q_vec.float()
    k_raw = torch.randn((L, 128), generator=g, device=device)
    k_raw = k_raw - (k_raw @ q_f)[:, None] * q_f[None, :] / (q_f @ q_f)
    k_bf16 = k_raw.to(torch.bfloat16).contiguous()
    slots = torch.arange(L, device=device, dtype=torch.int32)
    isoindex.pack_groups(pool=pool, ws=qsa_ws, gauge=gauge, k_in=k_bf16, slot_mapping=slots, from_raw=False)

    q = torch.zeros(3, H, 128, device=device, dtype=torch.bfloat16)
    q[0, 0], q[0, 1] = q_vec, -q_vec  # Case A: additive signed variance (matches Case C)
    q[1, 0], q[1, 1] = q_vec, q_vec   # Case B: cancelling signed variance (smallest)
    q[2, 0], q[2, 1] = q_vec, q_vec   # Case C: all-positive additive control
    w = torch.tensor(
        [[1.0, -1.0, 0.0, 0.0], [1.0, -1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]],
        device=device,
        dtype=torch.float32,
    )

    ws = dsa.IsoIndexDSAWorkspace(3, L, H, 1, 512, 2, device)
    pt = torch.arange(n_pages, device=device, dtype=torch.int32).unsqueeze(0).expand(3, -1).contiguous()
    qpos = torch.full((3,), L - 1, device=device, dtype=torch.int64)
    seq_lens = torch.full((3,), L, device=device, dtype=torch.int32)
    dsa.select_positions_dsa_cutedsl(
        pool=pool, ws=ws, gauge=gauge, index_query=q, head_weights=w,
        comp_block_table=pt, query_positions=qpos, sequence_lengths=seq_lens,
        z_param=1.0, signed_weights=True,
    )
    torch.cuda.synchronize(device)

    g_off = 4 * H + 4
    G_mat = ws.q_meta[:, g_off : g_off + H * H].view(3, H, H)
    lu_f16 = ws.lu_scratch[:, :L].contiguous().view(torch.float16).view(3, L, 2).float()
    msig = (0.5 * (lu_f16[:, :, 1] - lu_f16[:, :, 0])).mean(dim=1)
    # Unsigned <q_folded_0, q_folded_1>: Case A negative, Case B positive, Case C positive
    assert G_mat[0, 0, 1].item() < 0 and G_mat[1, 0, 1].item() > 0 and G_mat[2, 0, 1].item() > 0
    # Additive Case A must match additive control Case C; cancelling Case B must be much smaller
    assert abs(msig[0].item() - msig[2].item()) / msig[2].item() < 0.05
    assert msig[0].item() > 1.7 * msig[1].item()

    # Exact analytical FP32 Stein variance parity on random signed weights
    q_r = torch.randn((2, H, 128), generator=g, device=device, dtype=torch.bfloat16)
    w_r = torch.randn((2, H), generator=g, device=device, dtype=torch.float32)
    ws_r = dsa.IsoIndexDSAWorkspace(2, L, H, 1, 512, 2, device)
    dsa.select_positions_dsa_cutedsl(
        pool=pool, ws=ws_r, gauge=gauge, index_query=q_r, head_weights=w_r,
        comp_block_table=pt[:2], query_positions=qpos[:2], sequence_lengths=seq_lens[:2],
        z_param=1.0, signed_weights=True,
    )
    torch.cuda.synchronize(device)
    lu_r = ws_r.lu_scratch[:2, :L].contiguous().view(torch.float16).view(2, L, 2).float()
    sig_r = 0.5 * (lu_r[:, :, 1] - lu_r[:, :, 0])
    # Exact Hadamard-128 transform on k_bf16 * rad128
    h128 = torch.tensor([[1.0]], device=device)
    for _ in range(7):
        h128 = torch.cat([torch.cat([h128, h128], 1), torch.cat([h128, -h128], 1)], 0)
    h128 = h128 * (128.0 ** -0.5)
    kt = (k_bf16.float() * gauge.rad128[None, :]) @ h128
    s2 = kt.pow(2).mean(dim=-1).sqrt().clamp(min=1e-6)
    kn = kt / s2[:, None]
    cb = (kn >= -qsa.COARSE_EDGE).long() + (kn >= 0.0).long() + (kn >= qsa.COARSE_EDGE).long()
    c2 = torch.tensor([-2.5 / qsa.ALPHA_2B, -0.75 / qsa.ALPHA_2B, 0.75 / qsa.ALPHA_2B, 2.5 / qsa.ALPHA_2B], device=device)
    k2b = c2[cb] * s2[:, None]
    e2 = qsa.DERIVED_E2_RATIO * s2
    qf, bh = ws_r.q_folded[:2], ws_r.q_meta[:2, :H]
    qn, sg = ws_r.q_meta[:2, 2 * H : 3 * H], ws_r.q_meta[:2, 3 * H : 4 * H]
    mu_hat = torch.einsum("bhd,gd->bhg", qf, k2b) + bh[:, :, None]
    sig_h = qn[:, :, None] * e2[None, None, :]
    t_h = (mu_hat / sig_h.clamp(min=1e-12)).clamp(-8.0, 8.0)
    Phi_h = torch.special.ndtr(t_h)
    phi_h = torch.exp(-0.5 * t_h * t_h) / math.sqrt(2.0 * math.pi)
    m_h = mu_hat * Phi_h + sig_h * phi_h
    v_h = ((mu_hat**2 + sig_h**2) * Phi_h + mu_hat * sig_h * phi_h - m_h**2).clamp(min=0.0)
    beta_sq = (v_h - (sig_h * Phi_h) ** 2).clamp(min=0.0)
    v_st = torch.einsum("bhg,bhd->bgd", sg[:, :, None] * Phi_h, qf)
    sig_ref = (v_st.pow(2).sum(dim=-1) * (e2[None, :] ** 2) + beta_sq.sum(dim=1)).clamp(min=0.0).sqrt()
    rel_l2 = (sig_r - sig_ref).norm().item() / sig_ref.norm().item()
    assert rel_l2 < 0.025, f"H={H} signed Stein rel_l2={rel_l2:.5f}"
