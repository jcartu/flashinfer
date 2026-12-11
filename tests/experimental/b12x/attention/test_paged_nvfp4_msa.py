# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract and SM120 parity/graph tests for native MSA block-sparse NVFP4 attention.

Covers:
  - ``b12x.attention.paged_nvfp4`` (``msa_block_sparse=True`` prefill/extend + warp-parallel union builder)
  - ``b12x.attention.paged_decode`` (``kv_dtype="nvfp4_4o6k", msa_block_sparse=True`` decode & verify)
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from b12x.attention import paged, paged_decode, paged_kv_write, paged_nvfp4
from b12x.preparation import PreparationSession, PreparedCall
from b12x.preparation.types import require_prepared

requires_sm120 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 12,
    reason="requires SM120+ CUDA GPU",
)


def _dequant_nvfp4_block16(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Exact PyTorch oracle matching SM120 E2M1 * E4M3 -> BF16 dequant."""
    lut = torch.tensor(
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
        device=packed.device,
        dtype=torch.float32,
    )
    lo = lut[(packed & 0xF).long()]
    hi = lut[((packed >> 4) & 0xF).long()]
    vals = torch.stack((lo, hi), dim=-1).reshape(
        *packed.shape[:-1], packed.shape[-1] * 2
    )
    sf = scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=-1)
    return (vals * sf).to(torch.bfloat16)


def _reference_msa_attention(
    q: torch.Tensor,
    k_bf16: torch.Tensor,
    v_bf16: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    q2k_indices: torch.Tensor,
    *,
    softmax_scale: float | None = None,
    block_tokens: int = 128,
) -> torch.Tensor:
    """Exact FP32 set-union causal MSA reference over dequantized paged K/V.

    Mirrors ``PagedNVFP4MsaUnionKernel`` and ``PagedDecodeKernel`` semantics:
    negative, out-of-range, and non-causal block IDs are skipped, duplicate
    block IDs within a row are deduplicated, and rows with zero valid blocks
    emit exact zero.
    """
    _, hq, d = q.shape
    page_size, hkv = int(k_bf16.shape[1]), int(k_bf16.shape[2])
    assert page_size == block_tokens
    gqa = hq // hkv
    scale = float(softmax_scale) if softmax_scale is not None else d**-0.5
    pt_width = int(page_table.shape[1])
    out = torch.zeros_like(q)
    batch = int(cache_seqlens.numel())

    for b in range(batch):
        qs = int(cu_seqlens_q[b].item())
        qe = int(cu_seqlens_q[b + 1].item())
        qlen = qe - qs
        seqlen = int(cache_seqlens[b].item())
        if qlen <= 0 or seqlen <= 0:
            continue
        ctx = seqlen - qlen
        num_pages = min((seqlen + page_size - 1) // page_size, pt_width)
        pids = page_table[b, :num_pages].long()
        k_seq = k_bf16[pids].reshape(num_pages * page_size, hkv, d)[:seqlen].float()
        v_seq = v_bf16[pids].reshape(num_pages * page_size, hkv, d)[:seqlen].float()

        for local in range(qlen):
            q_row = qs + local
            visible = max(min(ctx + local + 1, seqlen), 0)
            for kv_h in range(hkv):
                raw_ids = q2k_indices[kv_h, q_row].detach().cpu().tolist()
                seen: set[int] = set()
                k_chunks: list[torch.Tensor] = []
                v_chunks: list[torch.Tensor] = []
                for bid in raw_ids:
                    bid = int(bid)
                    if bid < 0 or bid >= pt_width or bid in seen:
                        continue
                    b_start = bid * block_tokens
                    b_end = min(b_start + block_tokens, visible)
                    if b_end <= b_start:
                        continue
                    seen.add(bid)
                    k_chunks.append(k_seq[b_start:b_end, kv_h])
                    v_chunks.append(v_seq[b_start:b_end, kv_h])
                h_lo = kv_h * gqa
                h_hi = h_lo + gqa
                if not k_chunks:
                    out[q_row, h_lo:h_hi].zero_()
                    continue
                keys = torch.cat(k_chunks, dim=0)
                vals = torch.cat(v_chunks, dim=0)
                scores = (q[q_row, h_lo:h_hi].float() @ keys.T) * scale
                probs = torch.softmax(scores, dim=-1)
                out[q_row, h_lo:h_hi] = (probs @ vals).to(q.dtype)
    return out


# ---------------------------------------------------------------------------
# CPU-only contract, tuning, compile-key, scratch, bind, and dispatch tests
# ---------------------------------------------------------------------------


def test_paged_nvfp4_msa_query_config_and_supports_contracts():
    from b12x.attention.paged_nvfp4._preparation import (
        _COMPILE_VERSION,
        _compile_key,
        scratch_specs,
    )
    from b12x.attention.paged_nvfp4._tuning import (
        TUNING,
        PagedNVFP4Config,
        PagedNVFP4Query,
        default_config,
        resolve_split_kv_config,
        validate_config,
        validate_query,
    )

    assert TUNING.query_schema_version >= 4
    assert _COMPILE_VERSION >= 11

    # MiniMax-M3 (32/2, 16/1) and GQA=4 (16/4) are supported.
    for hq, hkv in ((32, 2), (16, 1), (16, 4)):
        assert paged_nvfp4.supports(
            num_q_heads=hq,
            num_kv_heads=hkv,
            head_dim_qk=128,
            head_dim_vo=128,
            page_size=128,
            msa_block_sparse=True,
        )

    # Reject incompatible feature combos and q_tokens_per_cta > 32 (group_size 1 or 2).
    for bad_kwargs in (
        dict(num_q_heads=16, num_kv_heads=1, causal=False),
        dict(num_q_heads=16, num_kv_heads=1, window_left=256),
        dict(num_q_heads=16, num_kv_heads=1, has_sinks=True),
        dict(num_q_heads=16, num_kv_heads=1, has_factored_relative_bias=True),
        dict(num_q_heads=2, num_kv_heads=2),  # group_size=1 -> q_tokens_per_cta=128
        dict(num_q_heads=4, num_kv_heads=2),  # group_size=2 -> q_tokens_per_cta=64
        dict(num_q_heads=16, num_kv_heads=1, page_size=64),
        dict(num_q_heads=16, num_kv_heads=1, head_dim_qk=256, head_dim_vo=256),
    ):
        kw = dict(
            head_dim_qk=128, head_dim_vo=128, page_size=128, msa_block_sparse=True
        )
        kw.update(bad_kwargs)
        assert not paged_nvfp4.supports(**kw), f"expected unsupported for {kw}"

    q_dense = PagedNVFP4Query(
        kv_format="nvfp4_4o6k",
        num_q_heads=32,
        num_kv_heads=2,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=128,
        max_batch=2,
        max_q_per_req=128,
        window_left=-1,
        causal=True,
        has_sinks=False,
        msa_block_sparse=False,
    )
    q_msa = PagedNVFP4Query(
        kv_format="nvfp4_4o6k",
        num_q_heads=32,
        num_kv_heads=2,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=128,
        max_batch=2,
        max_q_per_req=128,
        window_left=-1,
        causal=True,
        has_sinks=False,
        msa_block_sparse=True,
    )
    validate_query(q_msa)

    # MSA prefill disables split_kv even on large SM counts and rejects split_kv override.
    assert resolve_split_kv_config(q_msa, sm_count=188) == (False, 0, 0)
    cfg_msa = default_config(q_msa, SimpleNamespace(sm_count=188))
    assert not cfg_msa.split_kv
    validate_config(q_msa, cfg_msa)
    with pytest.raises(ValueError, match="split_kv"):
        validate_config(
            q_msa,
            PagedNVFP4Config(
                stage_rows=32,
                num_stages=4,
                split_kv=True,
                work_slots=32,
                partial_rows_capacity=512,
            ),
        )

    # Compile keys must isolate dense vs MSA programs.
    cfg_dense_nosplit = PagedNVFP4Config(stage_rows=32, num_stages=cfg_msa.num_stages)
    assert _compile_key(q_dense, cfg_dense_nosplit) != _compile_key(q_msa, cfg_msa)

    # Scratch specs carry exact union buffers for MSA and none for dense (no-split).
    assert scratch_specs(q_dense, cfg_dense_nosplit, torch.device("cpu")) == ()
    msa_specs = scratch_specs(q_msa, cfg_msa, torch.device("cpu"))
    names = [s.name for s in msa_specs]
    assert names == [
        "paged_nvfp4.msa_union_blocks",
        "paged_nvfp4.msa_union_masks",
        "paged_nvfp4.msa_union_counts",
    ]
    # group_size=16 -> q_tokens_per_cta=16 -> max_q_tiles_per_req=8, max_union=256.
    assert msa_specs[0].shape == (2, 8, 2, 256)
    assert msa_specs[1].shape == (2, 8, 2, 256)
    assert msa_specs[2].shape == (2, 8, 2)
    assert all(s.dtype == torch.int32 for s in msa_specs)


def test_paged_decode_msa_query_config_and_supports_contracts():
    from b12x.attention.paged_decode._kernel import (
        MSA_SMEM_BYTES,
        SMEM_LIMIT,
        PagedDecodeKernel,
        PagedDecodeMergeKernel,
    )
    from b12x.attention.paged_decode._preparation import _COMPILE_VERSION, _compile_key
    from b12x.attention.paged_decode._tuning import (
        TUNING,
        PagedDecodeConfig,
        PagedDecodeQuery,
        _stage_bytes,
        default_config,
        validate_config,
        validate_query,
    )

    assert TUNING.query_schema_version >= 28
    assert _COMPILE_VERSION >= 8

    for max_q in (1, 4, 8, 16):
        assert paged_decode.supports(
            num_q_heads=32,
            num_kv_heads=2,
            head_dim_qk=128,
            head_dim_vo=128,
            page_size=128,
            kv_dtype="nvfp4_4o6k",
            max_q_per_req=max_q,
            msa_block_sparse=True,
        )

    for bad_kwargs in (
        dict(kv_dtype=torch.bfloat16),
        dict(kv_dtype=torch.float8_e4m3fn),
        dict(window_left=512),
        dict(has_sinks=True),
        dict(has_relative_bias=True),
        dict(causal=False),
        dict(page_size=64),
        dict(head_dim_qk=192, head_dim_vo=128),
        dict(tail_pages_per_request=2),
        dict(max_q_per_req=17),
    ):
        kw = dict(
            num_q_heads=32,
            num_kv_heads=2,
            head_dim_qk=128,
            head_dim_vo=128,
            page_size=128,
            kv_dtype="nvfp4_4o6k",
            max_q_per_req=8,
            msa_block_sparse=True,
        )
        kw.update(bad_kwargs)
        assert not paged_decode.supports(**kw), f"expected unsupported for {kw}"

    q_dense = PagedDecodeQuery(
        kv_dtype="nvfp4_4o6k",
        num_q_heads=32,
        num_kv_heads=2,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=128,
        max_batch=1,
        max_q_per_req=1,
        window_left=-1,
        causal=True,
        has_sinks=False,
        descale_layout="tensor",
        sm_count=188,
        msa_block_sparse=False,
    )
    q_msa = PagedDecodeQuery(
        kv_dtype="nvfp4_4o6k",
        num_q_heads=32,
        num_kv_heads=2,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=128,
        max_batch=1,
        max_q_per_req=1,
        window_left=-1,
        causal=True,
        has_sinks=False,
        descale_layout="tensor",
        sm_count=188,
        msa_block_sparse=True,
    )
    validate_query(q_msa)
    cfg_msa = default_config(q_msa)
    validate_config(q_msa, cfg_msa)
    assert cfg_msa.split_kv is True
    # Capped to max_q_per_req * 32 = 32 instead of 128 on B=1, Hkv=2, SM=188.
    assert cfg_msa.max_splits <= 32
    assert (
        _stage_bytes(q_msa, 16, cfg_msa.num_stages)
        - _stage_bytes(q_dense, 16, cfg_msa.num_stages)
        == MSA_SMEM_BYTES
    )
    assert _stage_bytes(q_msa, 16, cfg_msa.num_stages) + 2048 <= SMEM_LIMIT

    # Unsplit override is also valid.
    cfg_nosplit = PagedDecodeConfig(
        split_kv=False,
        max_splits=1,
        head_splits=1,
        stage_rows=16,
        num_stages=cfg_msa.num_stages,
        min_tiles_per_split=4,
    )
    validate_config(q_msa, cfg_nosplit)
    assert _compile_key(q_dense, cfg_nosplit) != _compile_key(q_msa, cfg_nosplit)

    # Verify kernel construction + SMEM storage annotations.
    fwd = PagedDecodeKernel(
        group_size=16,
        max_q_per_req=8,
        split_kv=True,
        stage_rows=16,
        num_stages=cfg_msa.num_stages,
        num_consumer_warps=8,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=128,
        kv_format="nvfp4_4o6k",
        msa_block_sparse=True,
    )
    smem_cls = fwd._get_shared_storage_cls()
    assert {"msa_blocks", "msa_masks", "msa_count", "payload"} <= set(
        smem_cls._annotations
    )
    assert smem_cls.size_in_bytes() <= SMEM_LIMIT
    merge = PagedDecodeMergeKernel(
        num_q_heads=32,
        max_q_per_req=8,
        stage_rows=16,
        head_dim_vo=128,
        msa_block_sparse=True,
    )
    assert merge.msa_block_sparse is True


def test_paged_nvfp4_and_decode_msa_bind_and_dispatch_cpu(monkeypatch):
    """Verify bind validation and run() launch signatures end-to-end on CPU without a GPU."""
    from contextlib import nullcontext

    from b12x.attention.paged_nvfp4 import _preparation as nv_prep
    from b12x.attention.paged_nvfp4._prefill_kernel import PagedNVFP4MsaUnionKernel
    from b12x.attention.paged_nvfp4._tuning import PagedNVFP4Config, PagedNVFP4Query
    from b12x.attention.paged_decode import _preparation as dec_prep
    from b12x.attention.paged_decode._tuning import PagedDecodeConfig, PagedDecodeQuery

    dev = torch.device("cpu")
    hq, hkv, d, page_size = 16, 1, 128, 128
    batch, q_len, pages = 2, 16, 8
    total_q = batch * q_len

    # Verify union kernel init guards.
    uk = PagedNVFP4MsaUnionKernel(q_tokens_per_cta=16, page_size=128)
    assert uk.max_union_blocks == 256
    with pytest.raises(ValueError, match="q_tokens_per_cta"):
        PagedNVFP4MsaUnionKernel(q_tokens_per_cta=64, page_size=128)

    q = torch.zeros((total_q, hq, d), dtype=torch.bfloat16, device=dev)
    out = torch.empty_like(q)
    k_cache = torch.zeros(
        (pages, page_size, hkv, d // 2), dtype=torch.uint8, device=dev
    )
    k_scales = torch.zeros(
        (pages, page_size, hkv, d // 16), dtype=torch.uint8, device=dev
    )
    v_cache = torch.zeros_like(k_cache)
    v_scales = torch.zeros_like(k_scales)
    page_table = torch.arange(pages, dtype=torch.int32, device=dev).view(
        batch, pages // batch
    )
    cache_seqlens = torch.tensor([256, 256], dtype=torch.int32, device=dev)
    cu_seqlens_q = torch.tensor([0, q_len, total_q], dtype=torch.int32, device=dev)
    q2k_ok = torch.full((hkv, total_q + 4, 16), -1, dtype=torch.int32, device=dev)

    # --- paged_nvfp4 bind & run dispatch ---
    nv_q = PagedNVFP4Query(
        kv_format="nvfp4_4o6k",
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim_qk=d,
        head_dim_vo=d,
        page_size=page_size,
        max_batch=batch,
        max_q_per_req=q_len,
        window_left=-1,
        causal=True,
        has_sinks=False,
        msa_block_sparse=True,
    )
    nv_cfg = PagedNVFP4Config(stage_rows=32, num_stages=4)
    nv_state = nv_prep.PreparedPagedNVFP4(
        query=nv_q,
        config=nv_cfg,
        device=dev,
        programs={"msa_union": "UNION_PROG", "forward": "FWD_PROG"},
        dummy_sinks=torch.zeros((hq,), dtype=torch.float32, device=dev),
        dummy_rel_proj=torch.zeros((1, 16), dtype=torch.bfloat16, device=dev),
    )
    nv_scratch = [
        torch.empty(s.shape, dtype=s.dtype, device=dev)
        for s in nv_state.scratch_specs()
    ]
    base_kw = dict(
        plan=SimpleNamespace(),
        scratch=nv_scratch,
        q=q,
        k_cache=k_cache,
        k_scales=k_scales,
        v_cache=v_cache,
        v_scales=v_scales,
        output=out,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
    )
    with pytest.raises(ValueError, match="requires q2k_indices"):
        nv_state.bind(**base_kw)
    with pytest.raises(ValueError, match="dtype"):
        nv_state.bind(**base_kw, q2k_indices=q2k_ok.to(torch.int64))
    with pytest.raises(ValueError, match="contiguous"):
        nv_state.bind(**base_kw, q2k_indices=q2k_ok[:, ::2, :])
    with pytest.raises(ValueError, match="shape"):
        nv_state.bind(
            **base_kw, q2k_indices=torch.zeros((hkv, total_q, 8), dtype=torch.int32)
        )
    with pytest.raises(ValueError, match="smaller"):
        nv_state.bind(
            **base_kw,
            q2k_indices=torch.zeros((hkv, total_q - 1, 16), dtype=torch.int32),
        )

    nv_binding = nv_state.bind(**base_kw, q2k_indices=q2k_ok)
    assert nv_binding.q2k_indices is q2k_ok
    assert nv_binding.msa_union_blocks is not None
    assert nv_binding.msa_union_masks is not None
    assert nv_binding.msa_union_counts is not None

    # Dense plan rejects q2k_indices.
    nv_dense_state = nv_prep.PreparedPagedNVFP4(
        query=PagedNVFP4Query(
            kv_format="nvfp4_4o6k",
            num_q_heads=hq,
            num_kv_heads=hkv,
            head_dim_qk=d,
            head_dim_vo=d,
            page_size=page_size,
            max_batch=batch,
            max_q_per_req=q_len,
            window_left=-1,
            causal=True,
            has_sinks=False,
            msa_block_sparse=False,
        ),
        config=nv_cfg,
        device=dev,
        programs={"forward": "FWD_PROG"},
        dummy_sinks=nv_state.dummy_sinks,
        dummy_rel_proj=nv_state.dummy_rel_proj,
    )
    with pytest.raises(ValueError, match="only be supplied for MSA"):
        nv_dense_state.bind(**{**base_kw, "scratch": ()}, q2k_indices=q2k_ok)

    # Verify run() launch order and argument counts without touching CUDA.
    calls: list[tuple[str, int]] = []
    monkeypatch.setattr(nv_prep.torch.cuda, "device", lambda _d: nullcontext())
    monkeypatch.setattr(nv_prep, "current_cuda_stream", lambda: "STREAM")
    monkeypatch.setattr(nv_prep, "_kernel_operand", lambda t, dt, al: ("OP", t.shape))
    monkeypatch.setattr(
        nv_prep, "run_compiled", lambda prog, args: calls.append((prog, len(args)))
    )
    nv_state.run(nv_binding)
    # msa_union: 7 operands + max_q + stream = 9
    # forward: 12 operands + partial_lse + 3 union + max_q + work_slots + partial_cap + scale + stream = 21
    assert calls == [("UNION_PROG", 9), ("FWD_PROG", 21)]

    # --- paged_decode bind & run dispatch ---
    dec_q = PagedDecodeQuery(
        kv_dtype="nvfp4_4o6k",
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim_qk=d,
        head_dim_vo=d,
        page_size=page_size,
        max_batch=batch,
        max_q_per_req=8,
        window_left=-1,
        causal=True,
        has_sinks=False,
        descale_layout="tensor",
        sm_count=188,
        msa_block_sparse=True,
    )
    dec_cfg = PagedDecodeConfig(
        split_kv=True,
        max_splits=4,
        head_splits=1,
        stage_rows=16,
        num_stages=8,
        min_tiles_per_split=4,
    )
    dec_state = dec_prep.PreparedPagedDecode(
        query=dec_q,
        config=dec_cfg,
        device=dev,
        programs={"forward": "DEC_FWD", "merge": "DEC_MERGE"},
        dummy_part=(
            torch.zeros((1, hq, 1, d), dtype=torch.float32, device=dev),
            torch.zeros((1, hq, 1), dtype=torch.float32, device=dev),
        ),
        dummy_sinks=torch.zeros((hq,), dtype=torch.float32, device=dev),
        dummy_descale=torch.ones((1,), dtype=torch.float32, device=dev),
    )
    dec_scratch = [
        torch.empty(s.shape, dtype=s.dtype, device=dev)
        for s in dec_prep.scratch_specs(dec_q, dec_cfg, dev)
    ]
    q_dec = torch.zeros((batch * 4, hq, d), dtype=torch.bfloat16, device=dev)
    out_dec = torch.empty_like(q_dec)
    cu_dec = torch.tensor([0, 4, 8], dtype=torch.int32, device=dev)
    q2k_dec = torch.full((hkv, batch * 8, 16), -1, dtype=torch.int32, device=dev)
    dec_kw = dict(
        plan=SimpleNamespace(),
        scratch=dec_scratch,
        q=q_dec,
        k_cache=k_cache,
        k_scales=k_scales,
        v_cache=v_cache,
        v_scales=v_scales,
        output=out_dec,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_dec,
    )
    with pytest.raises(ValueError, match="requires q2k_indices"):
        dec_state.bind(**dec_kw)
    with pytest.raises(ValueError, match="int32"):
        dec_state.bind(**dec_kw, q2k_indices=q2k_dec.to(torch.int64))
    with pytest.raises(ValueError, match="contiguous"):
        dec_state.bind(**dec_kw, q2k_indices=q2k_dec[:, ::2, :])

    dec_binding = dec_state.bind(**dec_kw, q2k_indices=q2k_dec)
    assert dec_binding.q2k_indices is q2k_dec

    dec_calls: list[tuple[str, int]] = []
    monkeypatch.setattr(dec_prep.torch.cuda, "device", lambda _d: nullcontext())
    monkeypatch.setattr(dec_prep, "current_cuda_stream", lambda: "STREAM")
    monkeypatch.setattr(dec_prep, "_kernel_operand", lambda t, dt, al: ("OP", t.shape))
    monkeypatch.setattr(
        dec_prep, "run_compiled", lambda prog, args: dec_calls.append((prog, len(args)))
    )
    dec_state.run(dec_binding)
    # forward: 17 operands + q2k_indices + scale + stream = 20
    # merge: 6 operands + stream = 7
    assert dec_calls == [("DEC_FWD", 20), ("DEC_MERGE", 7)]


def test_reference_msa_attention_cpu_edge_cases():
    """Verify reference oracle handles empty rows, duplicate IDs, OOB/future blocks, and partial pages."""
    torch.manual_seed(7)
    hq, hkv, d, page_size = 16, 1, 128, 128
    k = torch.randn(3, page_size, hkv, d, dtype=torch.bfloat16) * 0.25
    v = torch.randn(3, page_size, hkv, d, dtype=torch.bfloat16) * 0.25
    pt = torch.tensor([[2, 0]], dtype=torch.int32)
    seqlens = torch.tensor([135], dtype=torch.int32)
    cu = torch.tensor([0, 3], dtype=torch.int32)
    q = torch.randn(3, hq, d, dtype=torch.bfloat16) * 0.25
    # Row 0: duplicate block 0 + future/OOB block 10; Row 1: empty (-1); Row 2: blocks 0 and 1.
    q2k = torch.full((hkv, 3, 16), -1, dtype=torch.int32)
    q2k[0, 0, :3] = torch.tensor([0, 0, 10], dtype=torch.int32)
    q2k[0, 2, :2] = torch.tensor([0, 1], dtype=torch.int32)
    out = _reference_msa_attention(q, k, v, pt, seqlens, cu, q2k)
    assert torch.isfinite(out).all()
    assert out[1].count_nonzero() == 0
    # Deduplicated row 0 matches single block 0 exactly.
    q2k_single = q2k.clone()
    q2k_single[0, 0, :] = -1
    q2k_single[0, 0, 0] = 0
    out_single = _reference_msa_attention(q, k, v, pt, seqlens, cu, q2k_single)
    torch.testing.assert_close(out[0], out_single[0], rtol=0, atol=0)


# ---------------------------------------------------------------------------
# SM120 GPU parity, edge-case, and CUDA-graph replay helpers & tests
# ---------------------------------------------------------------------------


def _prepare(decl, device):
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (
                decl.request(
                    name="test",
                    prepare_call=lambda _state: PreparedCall(run=lambda: None),
                ),
            )
        )
    return decl


def _alloc_nvfp4_caches(pages: int, page_size: int, hkv: int, d: int, device):
    k_cache = torch.zeros(
        (pages, page_size, hkv, d // 2), dtype=torch.uint8, device=device
    )
    k_scales = torch.zeros(
        (pages, page_size, hkv, d // 16), dtype=torch.uint8, device=device
    )
    v_cache = torch.zeros_like(k_cache)
    v_scales = torch.zeros_like(k_scales)
    return k_cache, k_scales, v_cache, v_scales


def _populate_nvfp4_kv(
    writer,
    k_cache,
    k_scales,
    v_cache,
    v_scales,
    page_table,
    seq_lens,
    *,
    poison_tails: bool = True,
):
    device = k_cache.device
    page_size, hkv, d = k_cache.shape[1], k_cache.shape[2], k_cache.shape[3] * 2
    if poison_tails:
        # Fill unused tail slots with NaN E4M3 scales (0x7F) to catch tail leaks.
        k_scales.fill_(0x7F)
        v_scales.fill_(0x7F)
    for b, sl in enumerate(seq_lens):
        if sl <= 0:
            continue
        npages = (sl + page_size - 1) // page_size
        pids = page_table[b, :npages].long()
        k_raw = (torch.randn(sl, hkv, d, device=device) * 0.4).to(torch.bfloat16)
        v_raw = (torch.randn(sl, hkv, d, device=device) * 0.4).to(torch.bfloat16)
        pos = torch.arange(sl, dtype=torch.int64, device=device)
        slots = pids[pos // page_size] * page_size + (pos % page_size)
        paged_kv_write.run(
            writer,
            key=k_raw,
            value=v_raw,
            k_cache=k_cache,
            k_scales=k_scales,
            v_cache=v_cache,
            v_scales=v_scales,
            slot_mapping=slots,
        )


def _build_q2k_indices(
    seq_lens: list[int],
    q_lens: list[int],
    hkv: int,
    *,
    device: torch.device,
    capacity: int | None = None,
    inject_edge_cases: bool = True,
) -> torch.Tensor:
    total_q = sum(q_lens)
    cap = max(total_q, capacity or total_q)
    q2k = torch.full((hkv, cap, 16), -1, dtype=torch.int32, device=device)
    row = 0
    for sl, ql in zip(seq_lens, q_lens, strict=True):
        ctx = sl - ql
        for local in range(ql):
            if sl > 0:
                visible = ctx + local + 1
                nblocks = (visible + 127) // 128
                for h in range(hkv):
                    if nblocks <= 16:
                        choices = torch.arange(
                            nblocks, dtype=torch.int32, device=device
                        )
                    else:
                        perm = torch.randperm(nblocks - 1, device=device)[:15]
                        choices = torch.cat((perm, perm.new_tensor([nblocks - 1]))).to(
                            torch.int32
                        )
                    q2k[h, row, : choices.numel()] = choices
                    if inject_edge_cases and row % 17 == 3 and choices.numel() >= 2:
                        # Duplicate + future block + huge OOB block mixed with valid IDs.
                        q2k[h, row, 1] = q2k[h, row, 0]
                        if choices.numel() < 14:
                            q2k[h, row, choices.numel()] = nblocks + 5
                            q2k[h, row, choices.numel() + 1] = 100_000_000
                    if inject_edge_cases and row % 29 == 7:
                        # Explicit empty row (all -1) -> must produce exact zero output.
                        q2k[h, row, :] = -1
            row += 1
    return q2k.contiguous()


@requires_sm120
@torch.no_grad()
@pytest.mark.parametrize(
    "hq,hkv,ctx_lens,q_lens",
    [
        (32, 2, [0], [256]),  # MiniMax-M3 pure prefill
        (32, 2, [4096], [192]),  # MiniMax-M3 chunked extend
        (
            16,
            1,
            [0, 517, 4099, 0],
            [19, 129, 33, 0],
        ),  # packed ragged + inactive + partial tails
        (16, 4, [2048, 300], [65, 37]),  # GQA=4 -> q_tokens_per_cta=32
    ],
)
def test_paged_nvfp4_msa_prefill_parity_and_edge_cases(hq, hkv, ctx_lens, q_lens):
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(4100 + hq * 7 + sum(ctx_lens) + sum(q_lens))
    d, page_size = 128, 128
    batch = len(ctx_lens)
    seq_lens = [c + q for c, q in zip(ctx_lens, q_lens, strict=True)]
    pages_per_req = max(max((s + page_size - 1) // page_size for s in seq_lens), 1)
    total_pages = batch * pages_per_req + 4

    decl = _prepare(
        paged_nvfp4.plan(
            paged_nvfp4.Caps(
                device=device,
                num_q_heads=hq,
                num_kv_heads=hkv,
                head_dim_qk=d,
                head_dim_vo=d,
                page_size=page_size,
                max_batch=batch,
                max_q_per_req=max(q_lens) + 16,
                msa_block_sparse=True,
            )
        ),
        device,
    )
    prepared = require_prepared(decl, "attention.paged_nvfp4", device)
    assert set(prepared.programs.keys()) == {"forward", "msa_union"}
    scratch = [
        torch.empty(s.shape, dtype=s.dtype, device=device)
        for s in prepared.scratch_specs()
    ]
    # Poison scratch before run to verify union builder never reads stale slots.
    for buf in scratch:
        buf.fill_(0x55555555)

    writer = _prepare(
        paged_kv_write.plan(
            paged_kv_write.Caps(
                device=device,
                num_kv_heads=hkv,
                head_dim_k=d,
                head_dim_v=d,
                page_size=page_size,
                kv_dtype="nvfp4_4o6k",
            )
        ),
        device,
    )
    k_cache, k_scales, v_cache, v_scales = _alloc_nvfp4_caches(
        total_pages, page_size, hkv, d, device
    )
    perm_pages = torch.randperm(total_pages, dtype=torch.int32, device=device)
    page_table = (
        perm_pages[: batch * pages_per_req].view(batch, pages_per_req).contiguous()
    )
    _populate_nvfp4_kv(
        writer,
        k_cache,
        k_scales,
        v_cache,
        v_scales,
        page_table,
        seq_lens,
        poison_tails=True,
    )

    total_q = sum(q_lens)
    q = (torch.randn(total_q, hq, d, device=device) * 0.4).to(torch.bfloat16)
    out = torch.full_like(q, float("nan"))
    cache_seqlens = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    cu = [0]
    for ql in q_lens:
        cu.append(cu[-1] + ql)
    cu_seqlens_q = torch.tensor(cu, dtype=torch.int32, device=device)
    q2k = _build_q2k_indices(seq_lens, q_lens, hkv, device=device, capacity=total_q + 8)

    binding = paged_nvfp4.bind(
        decl,
        scratch=scratch,
        q=q,
        k_cache=k_cache,
        k_scales=k_scales,
        v_cache=v_cache,
        v_scales=v_scales,
        output=out,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        q2k_indices=q2k,
    )
    paged_nvfp4.run(binding)
    torch.cuda.synchronize(device)

    k_deq = _dequant_nvfp4_block16(k_cache, k_scales)
    v_deq = _dequant_nvfp4_block16(v_cache, v_scales)
    ref = _reference_msa_attention(
        q, k_deq, v_deq, page_table, cache_seqlens, cu_seqlens_q, q2k
    )
    assert torch.isfinite(out).all()
    # Every empty-selection row must be exact zero.
    for r in range(total_q):
        if (q2k[:, r] < 0).all():
            assert out[r].count_nonzero() == 0
    rel_l2 = (out.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)
    cos = torch.nn.functional.cosine_similarity(
        out.float().flatten(), ref.float().flatten(), dim=0
    )
    assert cos.item() > 0.9990, f"cos={cos.item()}"
    assert rel_l2.item() < 4e-2, f"rel_l2={rel_l2.item()}"


@requires_sm120
@torch.no_grad()
@pytest.mark.parametrize("split_kv", [True, False])
@pytest.mark.parametrize(
    "hq,hkv,ctx_lens,q_lens",
    [
        (32, 2, [4099], [1]),  # MiniMax-M3 single-req decode
        (32, 2, [130, 2049, 4099, 0], [1, 1, 1, 0]),  # batched decode + inactive req
        (32, 2, [130, 2049, 4099], [8, 3, 1]),  # MiniMax-M3 ragged speculative verify
        (16, 1, [300, 4099], [8, 8]),  # TP2 MiniMax-M3 verify
    ],
)
def test_paged_decode_msa_decode_and_verify_parity(split_kv, hq, hkv, ctx_lens, q_lens):
    from b12x.attention.paged_decode._tuning import PagedDecodeConfig

    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(5100 + int(split_kv) * 97 + hq + sum(ctx_lens) + sum(q_lens))
    d, page_size = 128, 128
    batch = len(ctx_lens)
    seq_lens = [c + q for c, q in zip(ctx_lens, q_lens, strict=True)]
    pages_per_req = max(max((s + page_size - 1) // page_size for s in seq_lens), 1)
    total_pages = batch * pages_per_req + 4
    max_q = max(max(q_lens), 1)

    caps = paged_decode.Caps(
        device=device,
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim_qk=d,
        head_dim_vo=d,
        page_size=page_size,
        max_batch=batch,
        max_q_per_req=max_q,
        kv_dtype="nvfp4_4o6k",
        msa_block_sparse=True,
    )
    override = (
        None
        if split_kv
        else PagedDecodeConfig(
            split_kv=False,
            max_splits=1,
            head_splits=1,
            stage_rows=16,
            num_stages=8,
            min_tiles_per_split=4,
        )
    )
    decl = _prepare(paged_decode.plan(caps, override=override), device)
    prepared = require_prepared(decl, "attention.paged_decode", device)
    specs = paged_decode.scratch_specs(prepared.query, prepared.config, device)
    scratch = [torch.empty(s.shape, dtype=s.dtype, device=device) for s in specs]
    # Poison partial buffers with NaN to prove empty/idle splits never leak NaN into merge.
    for buf in scratch:
        buf.fill_(float("nan"))

    k_cache, k_scales, v_cache, v_scales = _alloc_nvfp4_caches(
        total_pages, page_size, hkv, d, device
    )
    perm_pages = torch.randperm(total_pages, dtype=torch.int32, device=device)
    page_table = (
        perm_pages[: batch * pages_per_req].view(batch, pages_per_req).contiguous()
    )
    writer = _prepare(
        paged_kv_write.plan(
            paged_kv_write.Caps(
                device=device,
                num_kv_heads=hkv,
                head_dim_k=d,
                head_dim_v=d,
                page_size=page_size,
                kv_dtype="nvfp4_4o6k",
            )
        ),
        device,
    )
    _populate_nvfp4_kv(
        writer,
        k_cache,
        k_scales,
        v_cache,
        v_scales,
        page_table,
        seq_lens,
        poison_tails=True,
    )

    total_q = sum(q_lens)
    q = (torch.randn(total_q, hq, d, device=device) * 0.4).to(torch.bfloat16)
    sentinel = -3.25
    out = torch.full_like(q, sentinel)
    cache_seqlens = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    cu = [0]
    for ql in q_lens:
        cu.append(cu[-1] + ql)
    cu_seqlens_q = torch.tensor(cu, dtype=torch.int32, device=device)
    q2k = _build_q2k_indices(seq_lens, q_lens, hkv, device=device, capacity=total_q + 4)

    binding = paged_decode.bind(
        decl,
        scratch=scratch,
        q=q,
        k_cache=k_cache,
        k_scales=k_scales,
        v_cache=v_cache,
        v_scales=v_scales,
        output=out,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        q2k_indices=q2k,
    )
    paged_decode.run(binding)
    torch.cuda.synchronize(device)

    k_deq = _dequant_nvfp4_block16(k_cache, k_scales)
    v_deq = _dequant_nvfp4_block16(v_cache, v_scales)
    ref = _reference_msa_attention(
        q, k_deq, v_deq, page_table, cache_seqlens, cu_seqlens_q, q2k
    )
    assert torch.isfinite(out).all()
    for r in range(total_q):
        if (q2k[:, r] < 0).all():
            assert out[r].count_nonzero() == 0
    rel_l2 = (out.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)
    cos = torch.nn.functional.cosine_similarity(
        out.float().flatten(), ref.float().flatten(), dim=0
    )
    assert cos.item() > 0.9999, f"cos={cos.item()}"
    assert rel_l2.item() < 5e-3, f"rel_l2={rel_l2.item()}"

    # Also test all-empty selection across the entire batch (union_count == 0).
    q2k.fill_(-1)
    out.fill_(float("nan"))
    for buf in scratch:
        buf.fill_(float("nan"))
    paged_decode.run(binding)
    torch.cuda.synchronize(device)
    assert torch.isfinite(out).all()
    assert out.count_nonzero() == 0


@requires_sm120
@torch.no_grad()
def test_paged_nvfp4_and_decode_msa_cuda_graph_replay_zero_alloc():
    """Capture both MSA prefill and MSA decode/verify in CUDA graphs and replay with mutating state."""
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(6100)
    hq, hkv, d, page_size = 32, 2, 128, 128
    batch, pages_per_req = 2, 33
    total_pages = batch * pages_per_req

    writer = _prepare(
        paged_kv_write.plan(
            paged_kv_write.Caps(
                device=device,
                num_kv_heads=hkv,
                head_dim_k=d,
                head_dim_v=d,
                page_size=page_size,
                kv_dtype="nvfp4_4o6k",
            )
        ),
        device,
    )
    k_cache, k_scales, v_cache, v_scales = _alloc_nvfp4_caches(
        total_pages, page_size, hkv, d, device
    )
    page_table = torch.arange(total_pages, dtype=torch.int32, device=device).view(
        batch, pages_per_req
    )
    _populate_nvfp4_kv(
        writer,
        k_cache,
        k_scales,
        v_cache,
        v_scales,
        page_table,
        [4099, 2500],
        poison_tails=True,
    )
    k_deq = _dequant_nvfp4_block16(k_cache, k_scales)
    v_deq = _dequant_nvfp4_block16(v_cache, v_scales)

    # 1. Prefill MSA CUDA graph replay across active, partial, and all-empty patterns.
    max_q_pre = 64
    pre_decl = _prepare(
        paged_nvfp4.plan(
            paged_nvfp4.Caps(
                device=device,
                num_q_heads=hq,
                num_kv_heads=hkv,
                head_dim_qk=d,
                head_dim_vo=d,
                page_size=page_size,
                max_batch=batch,
                max_q_per_req=max_q_pre,
                msa_block_sparse=True,
            )
        ),
        device,
    )
    pre_state = require_prepared(pre_decl, "attention.paged_nvfp4", device)
    pre_scratch = [
        torch.empty(s.shape, dtype=s.dtype, device=device)
        for s in pre_state.scratch_specs()
    ]
    q_pre = (torch.randn(batch * max_q_pre, hq, d, device=device) * 0.4).to(
        torch.bfloat16
    )
    out_pre = torch.empty_like(q_pre)
    seqlens_pre = torch.tensor([4099, 2500], dtype=torch.int32, device=device)
    cu_pre = torch.tensor(
        [0, max_q_pre, batch * max_q_pre], dtype=torch.int32, device=device
    )
    q2k_pre = _build_q2k_indices(
        [4099, 2500], [max_q_pre, max_q_pre], hkv, device=device
    )
    pre_binding = paged_nvfp4.bind(
        pre_decl,
        scratch=pre_scratch,
        q=q_pre,
        k_cache=k_cache,
        k_scales=k_scales,
        v_cache=v_cache,
        v_scales=v_scales,
        output=out_pre,
        page_table=page_table,
        cache_seqlens=seqlens_pre,
        cu_seqlens_q=cu_pre,
        q2k_indices=q2k_pre,
    )
    paged_nvfp4.run(pre_binding)
    torch.cuda.synchronize(device)

    pre_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(pre_graph):
        paged_nvfp4.run(pre_binding)

    for seqs, qls, empty_all in (
        ([4099, 2500], [64, 64], False),
        ([1500, 300], [17, 5], False),
        ([4099, 2500], [33, 0], True),
    ):
        seqlens_pre.copy_(torch.tensor(seqs, dtype=torch.int32, device=device))
        cu_pre.copy_(
            torch.tensor([0, qls[0], qls[0] + qls[1]], dtype=torch.int32, device=device)
        )
        if empty_all:
            q2k_pre.fill_(-1)
        else:
            q2k_pre.copy_(
                _build_q2k_indices(
                    seqs, qls, hkv, device=device, capacity=q2k_pre.shape[1]
                )
            )
        for buf in pre_scratch:
            buf.fill_(0x55555555)
        out_pre.fill_(float("nan"))
        alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        pre_graph.replay()
        torch.cuda.synchronize(device)
        assert (
            torch.cuda.memory_stats(device)["allocation.all.allocated"] == alloc_before
        )
        live = sum(qls)
        if empty_all:
            assert out_pre[:live].count_nonzero() == 0
        else:
            ref = _reference_msa_attention(
                q_pre[:live], k_deq, v_deq, page_table, seqlens_pre, cu_pre, q2k_pre
            )
            rel_l2 = (
                out_pre[:live].float() - ref.float()
            ).norm() / ref.float().norm().clamp_min(1e-6)
            assert rel_l2.item() < 4e-2, f"prefill graph replay rel_l2={rel_l2.item()}"
    pre_graph.reset()

    # 2. Decode/verify MSA CUDA graph replay across verify width 8, decode width 1, and all-empty.
    max_q_dec = 8
    dec_decl = _prepare(
        paged_decode.plan(
            paged_decode.Caps(
                device=device,
                num_q_heads=hq,
                num_kv_heads=hkv,
                head_dim_qk=d,
                head_dim_vo=d,
                page_size=page_size,
                max_batch=batch,
                max_q_per_req=max_q_dec,
                kv_dtype="nvfp4_4o6k",
                msa_block_sparse=True,
            )
        ),
        device,
    )
    dec_state = require_prepared(dec_decl, "attention.paged_decode", device)
    dec_specs = paged_decode.scratch_specs(dec_state.query, dec_state.config, device)
    dec_scratch = [
        torch.empty(s.shape, dtype=s.dtype, device=device) for s in dec_specs
    ]
    q_dec = (torch.randn(batch * max_q_dec, hq, d, device=device) * 0.4).to(
        torch.bfloat16
    )
    out_dec = torch.empty_like(q_dec)
    seqlens_dec = torch.tensor([4099, 2500], dtype=torch.int32, device=device)
    cu_dec = torch.tensor(
        [0, max_q_dec, batch * max_q_dec], dtype=torch.int32, device=device
    )
    q2k_dec = _build_q2k_indices(
        [4099, 2500], [max_q_dec, max_q_dec], hkv, device=device
    )
    dec_binding = paged_decode.bind(
        dec_decl,
        scratch=dec_scratch,
        q=q_dec,
        k_cache=k_cache,
        k_scales=k_scales,
        v_cache=v_cache,
        v_scales=v_scales,
        output=out_dec,
        page_table=page_table,
        cache_seqlens=seqlens_dec,
        cu_seqlens_q=cu_dec,
        q2k_indices=q2k_dec,
    )
    paged_decode.run(dec_binding)
    torch.cuda.synchronize(device)

    dec_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(dec_graph):
        paged_decode.run(dec_binding)

    for seqs, qls, empty_all in (
        ([4099, 2500], [8, 8], False),
        ([1500, 129], [1, 1], False),
        ([4099, 2500], [5, 0], True),
    ):
        seqlens_dec.copy_(torch.tensor(seqs, dtype=torch.int32, device=device))
        cu_dec.copy_(
            torch.tensor([0, qls[0], qls[0] + qls[1]], dtype=torch.int32, device=device)
        )
        if empty_all:
            q2k_dec.fill_(-1)
        else:
            q2k_dec.copy_(
                _build_q2k_indices(
                    seqs, qls, hkv, device=device, capacity=q2k_dec.shape[1]
                )
            )
        for buf in dec_scratch:
            buf.fill_(float("nan"))
        out_dec.fill_(float("nan"))
        alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        dec_graph.replay()
        torch.cuda.synchronize(device)
        assert (
            torch.cuda.memory_stats(device)["allocation.all.allocated"] == alloc_before
        )
        live = sum(qls)
        if empty_all:
            assert out_dec[:live].count_nonzero() == 0
        else:
            ref = _reference_msa_attention(
                q_dec[:live], k_deq, v_deq, page_table, seqlens_dec, cu_dec, q2k_dec
            )
            rel_l2 = (
                out_dec[:live].float() - ref.float()
            ).norm() / ref.float().norm().clamp_min(1e-6)
            assert rel_l2.item() < 5e-3, f"decode graph replay rel_l2={rel_l2.item()}"
    dec_graph.reset()


@requires_sm120
@torch.no_grad()
def test_paged_nvfp4_and_decode_msa_match_paged_bf16_reference_kernel():
    """Cross-check NVFP4 MSA prefill & decode directly against b12x.attention.paged BF16 MSA."""
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(7100)
    hq, hkv, d, page_size = 16, 1, 128, 128
    batch, seq_len, q_len = 1, 4096, 64
    pages = (seq_len + page_size - 1) // page_size

    writer = _prepare(
        paged_kv_write.plan(
            paged_kv_write.Caps(
                device=device,
                num_kv_heads=hkv,
                head_dim_k=d,
                head_dim_v=d,
                page_size=page_size,
                kv_dtype="nvfp4_4o6k",
            )
        ),
        device,
    )
    k_cache, k_scales, v_cache, v_scales = _alloc_nvfp4_caches(
        pages, page_size, hkv, d, device
    )
    page_table = torch.arange(pages, dtype=torch.int32, device=device).unsqueeze(0)
    _populate_nvfp4_kv(
        writer,
        k_cache,
        k_scales,
        v_cache,
        v_scales,
        page_table,
        [seq_len],
        poison_tails=False,
    )
    k_bf16 = _dequant_nvfp4_block16(k_cache, k_scales)
    v_bf16 = _dequant_nvfp4_block16(v_cache, v_scales)

    q = (torch.randn(q_len, hq, d, device=device) * 0.4).to(torch.bfloat16)
    cache_seqlens = torch.tensor([seq_len], dtype=torch.int32, device=device)
    cu_seqlens_q = torch.tensor([0, q_len], dtype=torch.int32, device=device)
    q2k = _build_q2k_indices(
        [seq_len], [q_len], hkv, device=device, inject_edge_cases=False
    )

    # Reference via b12x.attention.paged (msa_block_sparse=True, msa_union_tile=True)
    out_paged = torch.empty_like(q)
    cap = paged.extend_graph_capacity(
        device=device,
        q_dtype=q.dtype,
        kv_dtype=torch.bfloat16,
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim_qk=d,
        head_dim_vo=d,
        page_size=page_size,
        batch=batch,
        max_cache_page_count=pages,
        window_left=-1,
        total_q_capacity=q_len,
    )
    p_caps = paged.Caps(
        device=device,
        mode="extend",
        dtype=q.dtype,
        kv_dtype=torch.bfloat16,
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim_qk=d,
        head_dim_vo=d,
        page_size=page_size,
        max_total_q=q_len,
        max_batch=batch,
        max_page_table_width=pages,
        num_cache_pages=pages,
        max_work_items=cap.max_work_items,
        max_partial_rows=getattr(cap, "max_partial_rows", 0),
        use_cuda_graph=True,
        msa_block_sparse=True,
        msa_union_tile=True,
    )
    p_args = dict(
        q=q,
        k_cache=k_bf16,
        v_cache=v_bf16,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        output=out_paged,
        q2k_indices=q2k,
    )
    p_plan = paged.plan(
        p_caps, invocation=paged.invocation_from_tensors(p_caps, **p_args)
    )
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        p_scratch = None

        def _prep_paged(state):
            nonlocal p_scratch
            p_scratch = [
                torch.empty(s.shape, dtype=s.dtype, device=device)
                for s in state.scratch_plan.scratch_specs()
            ]
            b = state.bind(scratch=p_scratch, **p_args)
            return PreparedCall(run=lambda: state.run(b), owners=(p_scratch, b))

        session.prepare(
            (p_plan.request(name="paged.msa.ref", prepare_call=_prep_paged),)
        )
        paged.run(plan=p_plan, binding=paged.bind(p_plan, scratch=p_scratch, **p_args))
        torch.cuda.synchronize(device)

    # Compare paged_nvfp4 MSA prefill against b12x.attention.paged MSA
    nv_decl = _prepare(
        paged_nvfp4.plan(
            paged_nvfp4.Caps(
                device=device,
                num_q_heads=hq,
                num_kv_heads=hkv,
                head_dim_qk=d,
                head_dim_vo=d,
                page_size=page_size,
                max_batch=batch,
                max_q_per_req=q_len,
                msa_block_sparse=True,
            )
        ),
        device,
    )
    nv_state = require_prepared(nv_decl, "attention.paged_nvfp4", device)
    nv_scratch = [
        torch.empty(s.shape, dtype=s.dtype, device=device)
        for s in nv_state.scratch_specs()
    ]
    out_nv = torch.empty_like(q)
    paged_nvfp4.run(
        paged_nvfp4.bind(
            nv_decl,
            scratch=nv_scratch,
            q=q,
            k_cache=k_cache,
            k_scales=k_scales,
            v_cache=v_cache,
            v_scales=v_scales,
            output=out_nv,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            q2k_indices=q2k,
        )
    )
    torch.cuda.synchronize(device)
    rel_l2 = (
        out_nv.float() - out_paged.float()
    ).norm() / out_paged.float().norm().clamp_min(1e-6)
    cos = torch.nn.functional.cosine_similarity(
        out_nv.float().flatten(), out_paged.float().flatten(), dim=0
    )
    assert cos.item() > 0.9990, f"cos vs paged={cos.item()}"
    assert rel_l2.item() < 4e-2, f"rel_l2 vs paged={rel_l2.item()}"

    # Also cross-check paged_decode MSA verify (width=4, distinct per-token selections)
    # directly against b12x.attention.paged BF16 MSA verify!
    v_width = 4
    q_ver = q[:v_width].contiguous()
    cu_ver = torch.tensor([0, v_width], dtype=torch.int32, device=device)
    q2k_ver = q2k[:, :v_width, :].contiguous()
    out_paged_ver = torch.empty_like(q_ver)
    pv_caps = paged.Caps(
        device=device,
        mode="verify",
        dtype=q_ver.dtype,
        kv_dtype=torch.bfloat16,
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim_qk=d,
        head_dim_vo=d,
        page_size=page_size,
        max_total_q=v_width,
        max_batch=batch,
        max_page_table_width=pages,
        num_cache_pages=pages,
        max_work_items=1024,
        max_partial_rows=1024,
        use_cuda_graph=True,
        msa_block_sparse=True,
    )
    pv_args = dict(
        q=q_ver,
        k_cache=k_bf16,
        v_cache=v_bf16,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_ver,
        output=out_paged_ver,
        q2k_indices=q2k_ver,
    )
    pv_inv = dict(paged.invocation_from_tensors(pv_caps, **pv_args), query_len=v_width)
    pv_plan = paged.plan(pv_caps, invocation=pv_inv)
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        pv_scratch = None

        def _prep_pv(state):
            nonlocal pv_scratch
            pv_scratch = [
                torch.empty(s.shape, dtype=s.dtype, device=device)
                for s in state.scratch_plan.scratch_specs()
            ]
            b = state.bind(scratch=pv_scratch, **pv_args)
            return PreparedCall(run=lambda: state.run(b), owners=(pv_scratch, b))

        session.prepare(
            (pv_plan.request(name="paged.msa.ver.ref", prepare_call=_prep_pv),)
        )
        paged.run(
            plan=pv_plan, binding=paged.bind(pv_plan, scratch=pv_scratch, **pv_args)
        )
        torch.cuda.synchronize(device)

    dec_decl = _prepare(
        paged_decode.plan(
            paged_decode.Caps(
                device=device,
                num_q_heads=hq,
                num_kv_heads=hkv,
                head_dim_qk=d,
                head_dim_vo=d,
                page_size=page_size,
                max_batch=batch,
                max_q_per_req=v_width,
                kv_dtype="nvfp4_4o6k",
                msa_block_sparse=True,
            )
        ),
        device,
    )
    dec_st = require_prepared(dec_decl, "attention.paged_decode", device)
    dec_sc = [
        torch.empty(s.shape, dtype=s.dtype, device=device)
        for s in paged_decode.scratch_specs(dec_st.query, dec_st.config, device)
    ]
    out_dec_ver = torch.empty_like(q_ver)
    paged_decode.run(
        paged_decode.bind(
            dec_decl,
            scratch=dec_sc,
            q=q_ver,
            k_cache=k_cache,
            k_scales=k_scales,
            v_cache=v_cache,
            v_scales=v_scales,
            output=out_dec_ver,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_ver,
            q2k_indices=q2k_ver,
        )
    )
    torch.cuda.synchronize(device)
    rel_l2_dec = (
        out_dec_ver.float() - out_paged_ver.float()
    ).norm() / out_paged_ver.float().norm().clamp_min(1e-6)
    cos_dec = torch.nn.functional.cosine_similarity(
        out_dec_ver.float().flatten(), out_paged_ver.float().flatten(), dim=0
    )
    assert cos_dec.item() > 0.9999, f"decode cos vs paged={cos_dec.item()}"
    assert rel_l2_dec.item() < 5e-3, f"decode rel_l2 vs paged={rel_l2_dec.item()}"


@requires_sm120
@torch.no_grad()
@pytest.mark.parametrize("split_kv", [True, False])
@pytest.mark.parametrize(
    "selection,mixed_warp",
    [
        ([1, 0], False),  # pure reverse-order union [1, 0]
        ([1], False),  # pure single-tail-block union [1]
        ([1, 0], True),  # mixed intra-warp rows (row 1=[0], rows 2-3=[1, 0])
    ],
)
def test_paged_decode_msa_reverse_order_and_poisoned_tail_single_block(
    split_kv, selection, mixed_warp
):
    """Regression: seq_len=129 with [1, 0] or [1] must not truncate block 0 or leak NaN tail from block 1."""
    from b12x.attention.paged_decode._tuning import PagedDecodeConfig

    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(8200 + int(split_kv) * 31 + len(selection))
    hq, hkv, d, page_size = (
        16,
        4,
        128,
        128,
    )  # GQA=4: packs multiple tokens into one warp!
    seq_len, q_len = 129, 4
    pages = 2
    caps = paged_decode.Caps(
        device=device,
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim_qk=d,
        head_dim_vo=d,
        page_size=page_size,
        max_batch=1,
        max_q_per_req=q_len,
        kv_dtype="nvfp4_4o6k",
        msa_block_sparse=True,
    )
    override = PagedDecodeConfig(
        split_kv=split_kv,
        max_splits=4 if split_kv else 1,
        head_splits=1,
        stage_rows=16,
        num_stages=8,
        min_tiles_per_split=4,
    )
    decl = _prepare(paged_decode.plan(caps, override=override), device)
    st = require_prepared(decl, "attention.paged_decode", device)
    scratch = [
        torch.empty(s.shape, dtype=s.dtype, device=device)
        for s in paged_decode.scratch_specs(st.query, st.config, device)
    ]
    for buf in scratch:
        buf.fill_(float("nan"))

    writer = _prepare(
        paged_kv_write.plan(
            paged_kv_write.Caps(
                device=device,
                num_kv_heads=hkv,
                head_dim_k=d,
                head_dim_v=d,
                page_size=page_size,
                kv_dtype="nvfp4_4o6k",
            )
        ),
        device,
    )
    k_cache, k_scales, v_cache, v_scales = _alloc_nvfp4_caches(
        pages, page_size, hkv, d, device
    )
    page_table = torch.tensor([[1, 0]], dtype=torch.int32, device=device)
    _populate_nvfp4_kv(
        writer,
        k_cache,
        k_scales,
        v_cache,
        v_scales,
        page_table,
        [seq_len],
        poison_tails=True,
    )
    q = (torch.randn(q_len, hq, d, device=device) * 0.4).to(torch.bfloat16)
    out = torch.full_like(q, float("nan"))
    cache_seqlens = torch.tensor([seq_len], dtype=torch.int32, device=device)
    cu_seqlens_q = torch.tensor([0, q_len], dtype=torch.int32, device=device)
    # All 4 tokens share a single 16-row warp (4 * GQA4 = 16 rows).
    # In pure-ordering cases (mixed_warp=False), rows 0..2 stay empty so row 3
    # determines the exact CTA union ([1, 0] or [1]). In mixed_warp=True, row 1
    # selects block 0 while rows 2..3 select [1, 0], testing warp_any_sel & !warp_all_sel.
    q2k = torch.full((hkv, q_len, 16), -1, dtype=torch.int32, device=device)
    if mixed_warp:
        q2k[:, 1, 0] = 0
        for r in (2, 3):
            for j, bid in enumerate(selection):
                q2k[:, r, j] = bid
    else:
        for j, bid in enumerate(selection):
            q2k[:, 3, j] = bid

    paged_decode.run(
        paged_decode.bind(
            decl,
            scratch=scratch,
            q=q,
            k_cache=k_cache,
            k_scales=k_scales,
            v_cache=v_cache,
            v_scales=v_scales,
            output=out,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            q2k_indices=q2k,
        )
    )
    torch.cuda.synchronize(device)
    ref = _reference_msa_attention(
        q,
        _dequant_nvfp4_block16(k_cache, k_scales),
        _dequant_nvfp4_block16(v_cache, v_scales),
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        q2k,
    )
    assert torch.isfinite(out).all()
    empty_rows = (0,) if mixed_warp else (0, 1, 2)
    active_rows = (1, 2, 3) if mixed_warp else (3,)
    for r in empty_rows:
        assert out[r].count_nonzero() == 0
    for r in active_rows:
        rel = (out[r].float() - ref[r].float()).norm() / ref[
            r
        ].float().norm().clamp_min(1e-6)
        assert rel.item() < 5e-3, f"row {r} rel_l2={rel.item()}"


@requires_sm120
@torch.no_grad()
@pytest.mark.parametrize("split_kv", [True, False])
def test_paged_decode_msa_max_width16_and_full_256_union(split_kv):
    """Exercise max verify width=16 hitting the full 256-entry SMEM union + long ballot loop."""
    from b12x.attention.paged_decode._tuning import PagedDecodeConfig

    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(8300 + int(split_kv))
    hq, hkv, d, page_size = 16, 4, 128, 128
    q_len = 16
    nblocks = 256  # 16 tokens * 16 disjoint blocks = exact 256-slot union cap
    phys_pages = 16  # reuse 16 physical pages across 256 logical page-table entries
    caps = paged_decode.Caps(
        device=device,
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim_qk=d,
        head_dim_vo=d,
        page_size=page_size,
        max_batch=1,
        max_q_per_req=q_len,
        kv_dtype="nvfp4_4o6k",
        msa_block_sparse=True,
    )
    override = PagedDecodeConfig(
        split_kv=split_kv,
        max_splits=8 if split_kv else 1,
        head_splits=1,
        stage_rows=16,
        num_stages=8,
        min_tiles_per_split=4,
    )
    decl = _prepare(paged_decode.plan(caps, override=override), device)
    st = require_prepared(decl, "attention.paged_decode", device)
    scratch = [
        torch.empty(s.shape, dtype=s.dtype, device=device)
        for s in paged_decode.scratch_specs(st.query, st.config, device)
    ]
    for buf in scratch:
        buf.fill_(float("nan"))

    writer = _prepare(
        paged_kv_write.plan(
            paged_kv_write.Caps(
                device=device,
                num_kv_heads=hkv,
                head_dim_k=d,
                head_dim_v=d,
                page_size=page_size,
                kv_dtype="nvfp4_4o6k",
            )
        ),
        device,
    )
    k_cache, k_scales, v_cache, v_scales = _alloc_nvfp4_caches(
        phys_pages, page_size, hkv, d, device
    )
    k_raw = (torch.randn(phys_pages * page_size, hkv, d, device=device) * 0.4).to(
        torch.bfloat16
    )
    v_raw = (torch.randn(phys_pages * page_size, hkv, d, device=device) * 0.4).to(
        torch.bfloat16
    )
    paged_kv_write.run(
        writer,
        key=k_raw,
        value=v_raw,
        k_cache=k_cache,
        k_scales=k_scales,
        v_cache=v_cache,
        v_scales=v_scales,
        slot_mapping=torch.arange(
            phys_pages * page_size, dtype=torch.int64, device=device
        ),
    )
    page_table = (
        (torch.arange(nblocks + 1, dtype=torch.int32, device=device) % phys_pages)
        .unsqueeze(0)
        .contiguous()
    )
    q = (torch.randn(q_len, hq, d, device=device) * 0.4).to(torch.bfloat16)
    out = torch.full_like(q, float("nan"))
    cache_seqlens = torch.tensor(
        [nblocks * page_size + q_len], dtype=torch.int32, device=device
    )
    cu_seqlens_q = torch.tensor([0, q_len], dtype=torch.int32, device=device)
    q2k = (
        torch.arange(nblocks, dtype=torch.int32, device=device)
        .view(1, q_len, 16)
        .expand(hkv, -1, -1)
        .contiguous()
    )

    paged_decode.run(
        paged_decode.bind(
            decl,
            scratch=scratch,
            q=q,
            k_cache=k_cache,
            k_scales=k_scales,
            v_cache=v_cache,
            v_scales=v_scales,
            output=out,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            q2k_indices=q2k,
        )
    )
    torch.cuda.synchronize(device)
    ref = _reference_msa_attention(
        q,
        _dequant_nvfp4_block16(k_cache, k_scales),
        _dequant_nvfp4_block16(v_cache, v_scales),
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        q2k,
    )
    assert torch.isfinite(out).all()
    for r in range(q_len):
        rel = (out[r].float() - ref[r].float()).norm() / ref[
            r
        ].float().norm().clamp_min(1e-6)
        assert rel.item() < 5e-3, f"width16 row {r} rel_l2={rel.item()}"


@requires_sm120
@torch.no_grad()
def test_paged_nvfp4_msa_prefill_full_512_union_and_bit31():
    """Exercise GQA=4 (q_tokens_per_cta=32) hitting the exact 512-block union cap including bit 31."""
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(8400)
    hq, hkv, d, page_size = 16, 4, 128, 128
    q_len = 32
    nblocks = 512  # 32 tokens * 16 disjoint blocks = exact 512-slot union cap
    phys_pages = 16
    decl = _prepare(
        paged_nvfp4.plan(
            paged_nvfp4.Caps(
                device=device,
                num_q_heads=hq,
                num_kv_heads=hkv,
                head_dim_qk=d,
                head_dim_vo=d,
                page_size=page_size,
                max_batch=1,
                max_q_per_req=q_len,
                msa_block_sparse=True,
            )
        ),
        device,
    )
    st = require_prepared(decl, "attention.paged_nvfp4", device)
    scratch = [
        torch.empty(s.shape, dtype=s.dtype, device=device) for s in st.scratch_specs()
    ]
    writer = _prepare(
        paged_kv_write.plan(
            paged_kv_write.Caps(
                device=device,
                num_kv_heads=hkv,
                head_dim_k=d,
                head_dim_v=d,
                page_size=page_size,
                kv_dtype="nvfp4_4o6k",
            )
        ),
        device,
    )
    k_cache, k_scales, v_cache, v_scales = _alloc_nvfp4_caches(
        phys_pages, page_size, hkv, d, device
    )
    k_raw = (torch.randn(phys_pages * page_size, hkv, d, device=device) * 0.4).to(
        torch.bfloat16
    )
    v_raw = (torch.randn(phys_pages * page_size, hkv, d, device=device) * 0.4).to(
        torch.bfloat16
    )
    paged_kv_write.run(
        writer,
        key=k_raw,
        value=v_raw,
        k_cache=k_cache,
        k_scales=k_scales,
        v_cache=v_cache,
        v_scales=v_scales,
        slot_mapping=torch.arange(
            phys_pages * page_size, dtype=torch.int64, device=device
        ),
    )
    page_table = (
        (torch.arange(nblocks + 1, dtype=torch.int32, device=device) % phys_pages)
        .unsqueeze(0)
        .contiguous()
    )
    q = (torch.randn(q_len, hq, d, device=device) * 0.4).to(torch.bfloat16)
    out = torch.full_like(q, float("nan"))
    cache_seqlens = torch.tensor(
        [nblocks * page_size + q_len], dtype=torch.int32, device=device
    )
    cu_seqlens_q = torch.tensor([0, q_len], dtype=torch.int32, device=device)
    q2k = (
        torch.arange(nblocks, dtype=torch.int32, device=device)
        .view(1, q_len, 16)
        .expand(hkv, -1, -1)
        .contiguous()
    )
    binding = paged_nvfp4.bind(
        decl,
        scratch=scratch,
        q=q,
        k_cache=k_cache,
        k_scales=k_scales,
        v_cache=v_cache,
        v_scales=v_scales,
        output=out,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        q2k_indices=q2k,
    )
    paged_nvfp4.run(binding)
    torch.cuda.synchronize(device)
    ref = _reference_msa_attention(
        q,
        _dequant_nvfp4_block16(k_cache, k_scales),
        _dequant_nvfp4_block16(v_cache, v_scales),
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        q2k,
    )
    assert torch.isfinite(out).all()
    for r in (0, 15, 16, 31):
        rel = (out[r].float() - ref[r].float()).norm() / ref[
            r
        ].float().norm().clamp_min(1e-6)
        assert rel.item() < 4e-2, f"512-union row {r} rel_l2={rel.item()}"

    # Reuse same scratch for an empty union -> exact zero.
    q2k.fill_(-1)
    out.fill_(float("nan"))
    paged_nvfp4.run(binding)
    torch.cuda.synchronize(device)
    assert out.count_nonzero() == 0
