#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 benchmark: native MSA block-sparse NVFP4 vs dense NVFP4 and FP8 paged attention.

Measures MiniMax-M3 attention geometry (Hq=32, Hkv=2, D=128, page_size=128,
MSA topk=16) across:
  1. KV cache footprint comparison (FP8 vs NVFP4: -43.75% VRAM / +77.8% capacity).
  2. Prefill / chunked extend latency (paged_nvfp4 MSA vs dense paged_nvfp4 vs FP8 paged MSA).
  3. Decode & speculative verify latency (paged_decode MSA vs dense paged_decode).
"""

from __future__ import annotations

import argparse
import statistics

import torch

from b12x.attention import paged, paged_decode, paged_kv_write, paged_nvfp4
from b12x.preparation import PreparationSession, PreparedCall
from b12x.preparation.types import require_prepared


def kv_bytes_per_token_per_head(fmt: str, head_dim: int = 128) -> int:
    """Return total K+V cache bytes per token per KV head."""
    if fmt == "bf16":
        return 2 * head_dim * 2
    if fmt == "fp8":
        return 2 * head_dim
    if fmt == "nvfp4_4o6k":
        return 2 * (head_dim // 2 + head_dim // 16)
    raise ValueError(f"unsupported format {fmt!r}")


def print_vram_table(num_kv_heads: int = 2, num_layers: int = 62, head_dim: int = 128):
    fp8_b = kv_bytes_per_token_per_head("fp8", head_dim)
    nv4_b = kv_bytes_per_token_per_head("nvfp4_4o6k", head_dim)
    saving = 1.0 - (nv4_b / fp8_b)
    cap_gain = (fp8_b / nv4_b) - 1.0
    print(
        f"\n=== KV Cache Footprint (Hkv={num_kv_heads}, L={num_layers}, D={head_dim}) ==="
    )
    print(
        f"Bytes/tok/head: FP8={fp8_b} B, NVFP4={nv4_b} B "
        f"({-saving * 100:.2f}% VRAM, +{cap_gain * 100:.1f}% token capacity)"
    )
    print(
        f"{'Total Tokens':<16} {'FP8 (GiB)':>12} {'NVFP4 (GiB)':>12} {'Saved (GiB)':>12}"
    )
    for toks in (16_384, 65_536, 262_144, 1_048_576):
        gib = 1024**3
        g_fp8 = toks * num_kv_heads * num_layers * fp8_b / gib
        g_nv4 = toks * num_kv_heads * num_layers * nv4_b / gib
        print(f"{toks:<16,} {g_fp8:>12.2f} {g_nv4:>12.2f} {g_fp8 - g_nv4:>12.2f}")


def _bench_cuda_graph(fn, *, warmup: int = 10, iters: int = 100) -> float:
    res = fn()
    torch.cuda.synchronize()
    if isinstance(res, torch.Tensor):
        assert torch.isfinite(res).all(), "non-finite benchmark output"
    for _ in range(max(warmup - 1, 0)):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    torch.cuda.synchronize()
    times_us: list[float] = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        times_us.append(start.elapsed_time(end) * 1000.0)
    graph.reset()
    return statistics.median(times_us)


def _prepare(decl, device):
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (
                decl.request(
                    name="bench",
                    prepare_call=lambda _st: PreparedCall(run=lambda: None),
                ),
            )
        )
    return decl


def _make_q2k(
    batch: int, seq_len: int, q_len: int, hkv: int, device: torch.device
) -> torch.Tensor:
    total_q = batch * q_len
    q2k = torch.full((hkv, total_q, 16), -1, dtype=torch.int32, device=device)
    nblocks = (seq_len + 127) // 128
    base_blocks = torch.linspace(
        0, max(nblocks - 2, 0), steps=min(15, max(nblocks - 1, 1)), device=device
    ).long()
    for b in range(batch):
        for local in range(q_len):
            row = b * q_len + local
            vis_blocks = ((seq_len - q_len + local) // 128) + 1
            if vis_blocks <= 16:
                ids = torch.arange(vis_blocks, dtype=torch.int32, device=device)
            else:
                sel = base_blocks.clamp(max=vis_blocks - 2).unique()[:15]
                ids = torch.cat((sel, sel.new_tensor([vis_blocks - 1]))).to(torch.int32)
            for h in range(hkv):
                q2k[h, row, : ids.numel()] = ids
    return q2k.contiguous()


@torch.no_grad()
def run_benchmarks(args):
    print_vram_table(num_kv_heads=args.hkv, num_layers=62, head_dim=128)
    if args.dry_run:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required (or pass --dry-run)")

    device = torch.device("cuda", torch.cuda.current_device())
    hq, hkv, d, page_size = args.hq, args.hkv, 128, 128
    torch.manual_seed(42)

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

    print(
        f"\n=== Prefill / Extend (Hq={hq}, Hkv={hkv}, D=128, page=128, MSA topk=16) ==="
    )
    print(
        f"{'Case':<22} {'NV4 Dense (us)':>15} {'NV4 MSA (us)':>14} "
        f"{'FP8 MSA (us)':>14} {'MSA vs Dense':>13}"
    )
    for ctx, q_len in [(4096, 128), (4096, 512), (16384, 512), (32768, 512)]:
        seq_len = ctx + q_len
        pages = (seq_len + page_size - 1) // page_size
        k_nv4 = torch.zeros(
            (pages, page_size, hkv, d // 2), dtype=torch.uint8, device=device
        )
        ks_nv4 = torch.zeros(
            (pages, page_size, hkv, d // 16), dtype=torch.uint8, device=device
        )
        v_nv4 = torch.zeros_like(k_nv4)
        vs_nv4 = torch.zeros_like(ks_nv4)
        k_raw = (torch.randn(seq_len, hkv, d, device=device) * 0.4).to(torch.bfloat16)
        v_raw = (torch.randn(seq_len, hkv, d, device=device) * 0.4).to(torch.bfloat16)
        slots = torch.arange(seq_len, dtype=torch.int64, device=device)
        paged_kv_write.run(
            writer,
            key=k_raw,
            value=v_raw,
            k_cache=k_nv4,
            k_scales=ks_nv4,
            v_cache=v_nv4,
            v_scales=vs_nv4,
            slot_mapping=slots,
        )
        k_fp8 = torch.zeros(
            (pages, page_size, hkv, d), dtype=torch.float8_e4m3fn, device=device
        )
        v_fp8 = torch.zeros_like(k_fp8)
        k_fp8.view(-1, hkv, d)[:seq_len].copy_(k_raw.to(torch.float8_e4m3fn))
        v_fp8.view(-1, hkv, d)[:seq_len].copy_(v_raw.to(torch.float8_e4m3fn))
        fp8_scale = torch.ones(1, dtype=torch.float32, device=device)
        q = (torch.randn(q_len, hq, d, device=device) * 0.4).to(torch.bfloat16)
        out = torch.empty_like(q)
        pt = torch.arange(pages, dtype=torch.int32, device=device).unsqueeze(0)
        seqlens = torch.tensor([seq_len], dtype=torch.int32, device=device)
        cu = torch.tensor([0, q_len], dtype=torch.int32, device=device)
        q2k = _make_q2k(1, seq_len, q_len, hkv, device)

        d_decl = _prepare(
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
                )
            ),
            device,
        )
        d_sc = [
            torch.empty(s.shape, dtype=s.dtype, device=device)
            for s in require_prepared(
                d_decl, "attention.paged_nvfp4", device
            ).scratch_specs()
        ]
        d_bind = paged_nvfp4.bind(
            d_decl,
            scratch=d_sc,
            q=q,
            k_cache=k_nv4,
            k_scales=ks_nv4,
            v_cache=v_nv4,
            v_scales=vs_nv4,
            output=out,
            page_table=pt,
            cache_seqlens=seqlens,
            cu_seqlens_q=cu,
        )
        t_dense = _bench_cuda_graph(lambda: paged_nvfp4.run(d_bind), iters=args.iters)

        m_decl = _prepare(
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
        m_sc = [
            torch.empty(s.shape, dtype=s.dtype, device=device)
            for s in require_prepared(
                m_decl, "attention.paged_nvfp4", device
            ).scratch_specs()
        ]
        m_bind = paged_nvfp4.bind(
            m_decl,
            scratch=m_sc,
            q=q,
            k_cache=k_nv4,
            k_scales=ks_nv4,
            v_cache=v_nv4,
            v_scales=vs_nv4,
            output=out,
            page_table=pt,
            cache_seqlens=seqlens,
            cu_seqlens_q=cu,
            q2k_indices=q2k,
        )
        t_nv4_msa = _bench_cuda_graph(lambda: paged_nvfp4.run(m_bind), iters=args.iters)

        cap = paged.extend_graph_capacity(
            device=device,
            q_dtype=q.dtype,
            kv_dtype=torch.float8_e4m3fn,
            num_q_heads=hq,
            num_kv_heads=hkv,
            head_dim_qk=d,
            head_dim_vo=d,
            page_size=page_size,
            batch=1,
            max_cache_page_count=pages,
            window_left=-1,
            total_q_capacity=q_len,
        )
        p_caps = paged.Caps(
            device=device,
            mode="extend",
            dtype=q.dtype,
            kv_dtype=torch.float8_e4m3fn,
            num_q_heads=hq,
            num_kv_heads=hkv,
            head_dim_qk=d,
            head_dim_vo=d,
            page_size=page_size,
            max_total_q=q_len,
            max_batch=1,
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
            k_cache=k_fp8,
            v_cache=v_fp8,
            page_table=pt,
            cache_seqlens=seqlens,
            cu_seqlens_q=cu,
            output=out,
            q2k_indices=q2k,
            k_descale=fp8_scale,
            v_descale=fp8_scale,
        )
        p_plan = paged.plan(
            p_caps, invocation=paged.invocation_from_tensors(p_caps, **p_args)
        )
        p_sc = None
        with PreparationSession(
            device=device, autotune=False, compile_workers=0
        ) as session:

            def _prep_p(st):
                nonlocal p_sc
                p_sc = [
                    torch.empty(s.shape, dtype=s.dtype, device=device)
                    for s in st.scratch_plan.scratch_specs()
                ]
                b = st.bind(scratch=p_sc, **p_args)
                return PreparedCall(run=lambda: st.run(b), owners=(p_sc, b))

            session.prepare((p_plan.request(name="fp8.msa", prepare_call=_prep_p),))
            p_bind = paged.bind(p_plan, scratch=p_sc, **p_args)
            t_fp8_msa = _bench_cuda_graph(
                lambda: paged.run(plan=p_plan, binding=p_bind), iters=args.iters
            )

        print(
            f"ctx={ctx:<5} q={q_len:<5} {t_dense:>15.2f} {t_nv4_msa:>14.2f} "
            f"{t_fp8_msa:>14.2f} {t_dense / t_nv4_msa:>12.2f}x"
        )

    print(
        f"\n=== Decode & Verify (Hq={hq}, Hkv={hkv}, D=128, page=128, MSA topk=16) ==="
    )
    print(f"{'Case':<26} {'NV4 Dense (us)':>15} {'NV4 MSA (us)':>14} {'Speedup':>10}")
    for batch, ctx, q_len in [
        (1, 16384, 1),
        (8, 16384, 1),
        (16, 16384, 1),
        (1, 32768, 1),
        (1, 16384, 8),
        (4, 16384, 8),
    ]:
        seq_len = ctx + q_len
        pages_per_req = (seq_len + page_size - 1) // page_size
        total_pages = batch * pages_per_req
        k_nv4 = torch.zeros(
            (total_pages, page_size, hkv, d // 2), dtype=torch.uint8, device=device
        )
        ks_nv4 = torch.zeros(
            (total_pages, page_size, hkv, d // 16), dtype=torch.uint8, device=device
        )
        v_nv4 = torch.zeros_like(k_nv4)
        vs_nv4 = torch.zeros_like(ks_nv4)
        k_src = (torch.randn(seq_len, hkv, d, device=device) * 0.4).to(torch.bfloat16)
        v_src = (torch.randn(seq_len, hkv, d, device=device) * 0.4).to(torch.bfloat16)
        for b in range(batch):
            b_slots = torch.arange(
                b * pages_per_req * page_size,
                b * pages_per_req * page_size + seq_len,
                dtype=torch.int64,
                device=device,
            )
            paged_kv_write.run(
                writer,
                key=k_src,
                value=v_src,
                k_cache=k_nv4,
                k_scales=ks_nv4,
                v_cache=v_nv4,
                v_scales=vs_nv4,
                slot_mapping=b_slots,
            )
        pt = torch.arange(total_pages, dtype=torch.int32, device=device).view(
            batch, pages_per_req
        )
        seqlens = torch.full((batch,), seq_len, dtype=torch.int32, device=device)
        cu = torch.arange(0, batch * q_len + 1, q_len, dtype=torch.int32, device=device)
        q = (torch.randn(batch * q_len, hq, d, device=device) * 0.4).to(torch.bfloat16)
        out = torch.empty_like(q)
        q2k = _make_q2k(batch, seq_len, q_len, hkv, device)

        d_decl = _prepare(
            paged_decode.plan(
                paged_decode.Caps(
                    device=device,
                    num_q_heads=hq,
                    num_kv_heads=hkv,
                    head_dim_qk=d,
                    head_dim_vo=d,
                    page_size=page_size,
                    max_batch=batch,
                    max_q_per_req=q_len,
                    kv_dtype="nvfp4_4o6k",
                )
            ),
            device,
        )
        d_st = require_prepared(d_decl, "attention.paged_decode", device)
        d_sc = [
            torch.empty(s.shape, dtype=s.dtype, device=device)
            for s in paged_decode.scratch_specs(d_st.query, d_st.config, device)
        ]
        d_bind = paged_decode.bind(
            d_decl,
            scratch=d_sc,
            q=q,
            k_cache=k_nv4,
            k_scales=ks_nv4,
            v_cache=v_nv4,
            v_scales=vs_nv4,
            output=out,
            page_table=pt,
            cache_seqlens=seqlens,
            cu_seqlens_q=cu,
        )
        t_dense = _bench_cuda_graph(lambda: paged_decode.run(d_bind), iters=args.iters)

        m_decl = _prepare(
            paged_decode.plan(
                paged_decode.Caps(
                    device=device,
                    num_q_heads=hq,
                    num_kv_heads=hkv,
                    head_dim_qk=d,
                    head_dim_vo=d,
                    page_size=page_size,
                    max_batch=batch,
                    max_q_per_req=q_len,
                    kv_dtype="nvfp4_4o6k",
                    msa_block_sparse=True,
                )
            ),
            device,
        )
        m_st = require_prepared(m_decl, "attention.paged_decode", device)
        m_sc = [
            torch.empty(s.shape, dtype=s.dtype, device=device)
            for s in paged_decode.scratch_specs(m_st.query, m_st.config, device)
        ]
        m_bind = paged_decode.bind(
            m_decl,
            scratch=m_sc,
            q=q,
            k_cache=k_nv4,
            k_scales=ks_nv4,
            v_cache=v_nv4,
            v_scales=vs_nv4,
            output=out,
            page_table=pt,
            cache_seqlens=seqlens,
            cu_seqlens_q=cu,
            q2k_indices=q2k,
        )
        t_msa = _bench_cuda_graph(lambda: paged_decode.run(m_bind), iters=args.iters)
        print(
            f"B={batch:<2} ctx={ctx:<5} q={q_len:<2} "
            f"{t_dense:>15.2f} {t_msa:>14.2f} {t_dense / t_msa:>9.2f}x"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hq", type=int, default=32)
    parser.add_argument("--hkv", type=int, default=2)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    run_benchmarks(args)


if __name__ == "__main__":
    main()
