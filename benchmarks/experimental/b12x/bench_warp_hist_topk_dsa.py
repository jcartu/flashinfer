"""SM120 CUDA-graph A/B microbenchmark for fused_radix_topk_page_gather (WARP-HIST-TOPK-DSA).

Compares ``fused_radix_topk_page_gather`` (single-launch and 2-phase split-N) against:
1. Unfused PyTorch GPU tail (``seq_lens``/``NaN``/``-inf`` masking -> ``torch.topk`` ->
   ascending ``torch.sort`` -> physical ``page_table`` gather -> ``-1`` tail padding).
2. In-repo ``b12x.attention.dsa_indexer.tiled_topk.run_row_topk`` (``b12x::row_topk``
   radix selector for ``float32`` and ``K in {512, 1024, 2048}``) + ascending
   ``torch.sort`` + physical ``page_table`` gather tail.

Division of labor vs ``b12x.attention.row_topk`` / ``tiled_topk``:
- ``row_topk`` is a prepared ``float32`` selector for ``K in {512, 1024, 2048}`` returning
  unsorted candidates (and optionally remapping through a dense ``[B, N]`` gather table).
- ``warp_hist_topk_dsa`` adds ``float16``/``bfloat16`` scores, ``K in {128, 256}``, fused
  in-SMEM ascending Bitonic sort, direct ``[num_requests, max_pages]`` page-table gather
  with unmapped-page compaction, and 2-phase split-N scaling up to ``N = 1M``.

Note: default ``use_pdl=None`` resolves to ``False`` (per ``b12x/_lib/utils/pdl.py``);
pass ``--use-pdl`` to benchmark with SM120 PDL enabled. Supports ``--dry-run`` on CPU.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import torch

from b12x.attention.dsa_indexer.tiled_topk import run_row_topk
from b12x.attention.warp_hist_topk_dsa import (
    SUPPORTED_SCORE_DTYPES,
    SUPPORTED_TOPK,
    allocate_warp_hist_topk_outputs,
    allocate_warp_hist_topk_workspace,
    choose_num_splits,
    fused_radix_topk_page_gather,
    warp_hist_topk_dsa_reference,
)


@dataclass
class BenchRow:
    batch: int
    seq_len: int
    topk: int
    splits: int
    unfused_us: float
    row_topk_us: float | None
    fused_us: float
    speedup_pytorch: float
    speedup_row_topk: float | None
    fused_gbps: float


def _unfused_pytorch_topk_page_gather(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_table: torch.Tensor,
    pos_grid: torch.Tensor,
    *,
    topk: int,
    page_size: int,
    out_q2k: torch.Tensor,
    out_counts: torch.Tensor,
) -> None:
    """Realistic unfused multi-launch PyTorch GPU baseline (CUDA-graph capturable)."""
    neg_inf = float("-inf")
    valid = (
        (pos_grid < seq_lens[:, None]) & (~torch.isnan(scores)) & (scores != neg_inf)
    )
    masked = scores.float().masked_fill(~valid, neg_inf)
    valid_counts = valid.sum(dim=1, dtype=torch.int32)
    sel_counts = torch.clamp(valid_counts, max=topk)

    _, top_idx = torch.topk(masked, k=topk, dim=1, largest=True, sorted=False)
    sorted_idx, _ = torch.sort(top_idx.to(torch.int32), dim=1, descending=False)

    k_grid = pos_grid[:, :topk]
    keep = k_grid < sel_counts[:, None]
    safe_idx = sorted_idx.masked_fill(~keep, 0)
    page_col = torch.div(safe_idx, page_size, rounding_mode="floor")
    page_off = safe_idx - page_col * page_size
    phys_page = torch.gather(page_table, 1, page_col.to(torch.int64))
    phys_slot = phys_page * page_size + page_off
    valid_phys = keep & (phys_page >= 0)
    out_q2k.copy_(phys_slot.masked_fill(~valid_phys, -1))
    out_counts.copy_(valid_phys.sum(dim=1, dtype=torch.int32))


def _row_topk_plus_tail(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_table: torch.Tensor,
    *,
    topk: int,
    page_size: int,
    rt_indices: torch.Tensor,
    out_q2k: torch.Tensor,
    out_counts: torch.Tensor,
) -> None:
    """In-repo b12x run_row_topk (indices-only) + ascending sort + page-table gather tail."""
    run_row_topk(
        row_logits=scores,
        lengths=seq_lens,
        topk=topk,
        output_indices=rt_indices,
        write_values=False,
    )
    sortable = torch.where(rt_indices >= 0, rt_indices, 0x7FFFFFFF)
    sorted_idx, _ = torch.sort(sortable, dim=1, descending=False)
    keep = sorted_idx < 0x7FFFFFFF
    safe_idx = sorted_idx.masked_fill(~keep, 0)
    page_col = torch.div(safe_idx, page_size, rounding_mode="floor")
    page_off = safe_idx - page_col * page_size
    phys_page = torch.gather(page_table, 1, page_col.to(torch.int64))
    phys_slot = phys_page * page_size + page_off
    valid_phys = keep & (phys_page >= 0)
    out_q2k.copy_(phys_slot.masked_fill(~valid_phys, -1))
    out_counts.copy_(valid_phys.sum(dim=1, dtype=torch.int32))


def _assert_row_topk_tie_safe_parity(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_table: torch.Tensor,
    *,
    page_size: int,
    rt_indices: torch.Tensor,
    out_rt_q2k: torch.Tensor,
    out_rt_cnt: torch.Tensor,
    out_unfused_cnt: torch.Tensor,
) -> None:
    """Verify run_row_topk parity modulo equal-score boundary tie order."""
    assert torch.equal(out_rt_cnt, out_unfused_cnt), (
        f"row_topk selected_counts mismatch: {out_rt_cnt.tolist()} != {out_unfused_cnt.tolist()}"
    )
    scores_cpu = scores.detach().cpu()
    lens_cpu = seq_lens.detach().cpu()
    pt_cpu = page_table.detach().cpu()
    rt_idx_cpu = rt_indices.detach().cpu()
    rt_q2k_cpu = out_rt_q2k.detach().cpu()
    cnt_cpu = out_unfused_cnt.detach().cpu()

    for r in range(int(scores_cpu.shape[0])):
        c = int(cnt_cpu[r].item())
        n_r = int(lens_cpu[r].item())
        row_idx = rt_idx_cpu[r]
        sel = torch.sort(row_idx[row_idx >= 0]).values
        assert int(sel.numel()) == c, f"row {r}: count {sel.numel()} != {c}"
        if c > 0:
            assert int(sel[-1].item()) < n_r, f"row {r}: index >= seq_len {n_r}"
            if c > 1:
                assert bool((sel[1:] > sel[:-1]).all().item()), (
                    f"row {r}: duplicate logical indices in run_row_topk output"
                )
            rt_vals = torch.sort(
                scores_cpu[r, sel.to(torch.int64)], descending=True
            ).values
            ref_vals = torch.topk(
                scores_cpu[r, :n_r], c, largest=True, sorted=True
            ).values
            assert torch.equal(rt_vals, ref_vals), (
                f"row {r}: run_row_topk score multiset mismatch vs exact topk"
            )
            page_col = torch.div(sel, page_size, rounding_mode="floor")
            page_off = sel - page_col * page_size
            phys_page = pt_cpu[r, page_col.to(torch.int64)]
            expected_q2k = phys_page * page_size + page_off
            assert torch.equal(rt_q2k_cpu[r, :c], expected_q2k), (
                f"row {r}: run_row_topk page-gather mismatch"
            )
        if c < int(rt_q2k_cpu.shape[1]):
            assert bool((rt_q2k_cpu[r, c:] == -1).all().item()), (
                f"row {r}: expected -1 tail padding after {c}"
            )


def _time_cuda_graph(
    fn,
    *,
    warmup: int,
    iters: int,
    repeats: int,
    device: torch.device,
) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            for _ in range(repeats):
                fn()
        torch.cuda.synchronize(device)

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        times_ms: list[float] = []
        for _ in range(iters):
            start.record()
            graph.replay()
            end.record()
            torch.cuda.synchronize(device)
            times_ms.append(start.elapsed_time(end))
        times_ms.sort()
        median_ms = times_ms[len(times_ms) // 2]
        return (median_ms * 1000.0) / float(repeats)
    finally:
        graph.reset()


def _parse_int_list(raw: str, name: str) -> list[int]:
    vals = [int(tok.strip()) for tok in raw.split(",") if tok.strip()]
    if not vals:
        raise ValueError(f"--{name} must contain at least one integer")
    return vals


def _run_dry_run(
    batches: list[int],
    seq_lens_list: list[int],
    topks: list[int],
    page_size: int,
    dtype: str,
) -> None:
    print(
        f"[dry-run] Validating WARP-HIST-TOPK-DSA contracts (dtype={dtype}, page_size={page_size}):"
    )
    g = torch.Generator().manual_seed(1234)
    for b in batches:
        for n in seq_lens_list:
            for k in topks:
                splits = choose_num_splits(b, n)
                has_rt = dtype == "float32" and k in (512, 1024, 2048)
                assert 1 <= splits <= 64
                print(
                    f"  [OK] B={b:2d} N={n:7d} K={k:4d} -> splits={splits:2d} "
                    f"(row_topk_arm={'yes' if has_rt else 'no'})"
                )
    scores = torch.randn((2, 256), generator=g, dtype=torch.float32)
    lens = torch.tensor([256, 100], dtype=torch.int32)
    pt = torch.arange(2 * 4, dtype=torch.int32).reshape(2, 4)
    ref = warp_hist_topk_dsa_reference(
        scores, lens, topk=128, page_table=pt, page_size=64
    )
    assert ref.selected_counts.tolist() == [128, 100]
    tie_scores = torch.tensor([[5.0, 2.0, 2.0, 1.0]], dtype=torch.float32)
    tie_lens = torch.tensor([4], dtype=torch.int32)
    tie_pt = torch.tensor([[3]], dtype=torch.int32)
    _assert_row_topk_tie_safe_parity(
        tie_scores,
        tie_lens,
        tie_pt,
        page_size=64,
        rt_indices=torch.tensor([[2, 0]], dtype=torch.int32),
        out_rt_q2k=torch.tensor([[3 * 64 + 0, 3 * 64 + 2]], dtype=torch.int32),
        out_rt_cnt=torch.tensor([2], dtype=torch.int32),
        out_unfused_cnt=torch.tensor([2], dtype=torch.int32),
    )
    print("[dry-run] CPU reference oracle PASS.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", type=str, default="1,4,16,32")
    parser.add_argument("--seq-lens", type=str, default="16384,65536,262144,1048576")
    parser.add_argument("--topks", type=str, default="512,2048")
    parser.add_argument(
        "--dtype", type=str, default="float32", choices=SUPPORTED_SCORE_DTYPES
    )
    parser.add_argument("--page-size", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--use-pdl", action="store_true")
    parser.add_argument("--skip-row-topk", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    batches = _parse_int_list(args.batches, "batches")
    seq_lens_list = _parse_int_list(args.seq_lens, "seq-lens")
    topks = _parse_int_list(args.topks, "topks")
    for k in topks:
        if k not in SUPPORTED_TOPK:
            raise ValueError(f"topk must be in {SUPPORTED_TOPK}, got {k}")

    if args.dry_run:
        _run_dry_run(batches, seq_lens_list, topks, args.page_size, args.dtype)
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required unless --dry-run is specified")
    device = torch.device("cuda", torch.cuda.current_device())
    torch_dtype = getattr(torch, args.dtype)
    elem_bytes = 4 if torch_dtype == torch.float32 else 2

    configs: list[tuple[int, int, int]] = []
    for n in seq_lens_list:
        for b in batches:
            for k in topks:
                if n >= k:
                    configs.append((b, n, k))

    rows: list[BenchRow] = []
    for b, n, k in configs:
        splits = choose_num_splits(b, n)
        g = torch.Generator(device="cpu").manual_seed(b * 1000003 + n * 31 + k)
        scores = (torch.randn((b, n), generator=g, dtype=torch.float32) * 3.0).to(
            dtype=torch_dtype, device=device
        )
        seq_lens = torch.full((b,), n, dtype=torch.int32, device=device)
        max_pages = (n + args.page_size - 1) // args.page_size
        pt = (
            torch.randperm(b * max_pages, generator=g, dtype=torch.int32)
            .reshape(b, max_pages)
            .to(device)
        )
        pos_grid = (
            torch.arange(n, dtype=torch.int32, device=device)
            .unsqueeze(0)
            .expand(b, n)
            .contiguous()
        )
        out_unfused_q2k = torch.empty((b, k), dtype=torch.int32, device=device)
        out_unfused_cnt = torch.empty((b,), dtype=torch.int32, device=device)
        outs_fused = allocate_warp_hist_topk_outputs(
            b, k, device=device, emit_logical=False, emit_scores=False
        )
        ws = (
            allocate_warp_hist_topk_workspace(b, k, device=device)
            if splits > 1
            else None
        )

        parity_outs = fused_radix_topk_page_gather(
            scores,
            seq_lens,
            topk=k,
            page_table=pt,
            page_size=args.page_size,
            emit_logical=False,
            emit_scores=False,
            outputs=outs_fused,
            workspace=ws,
            num_splits=splits,
            use_pdl=args.use_pdl,
        )
        _unfused_pytorch_topk_page_gather(
            scores,
            seq_lens,
            pt,
            pos_grid,
            topk=k,
            page_size=args.page_size,
            out_q2k=out_unfused_q2k,
            out_counts=out_unfused_cnt,
        )
        torch.cuda.synchronize(device)
        assert torch.equal(parity_outs.selected_counts, out_unfused_cnt)
        if torch_dtype == torch.float32:
            assert torch.equal(parity_outs.q2k_indices, out_unfused_q2k), (
                f"Parity mismatch at B={b}, N={n}, K={k}, S={splits}"
            )

        unfused_us = _time_cuda_graph(
            lambda: _unfused_pytorch_topk_page_gather(
                scores,
                seq_lens,
                pt,
                pos_grid,
                topk=k,
                page_size=args.page_size,
                out_q2k=out_unfused_q2k,
                out_counts=out_unfused_cnt,
            ),
            warmup=args.warmup,
            iters=args.iters,
            repeats=args.repeats,
            device=device,
        )

        row_topk_us: float | None = None
        if (
            not args.skip_row_topk
            and torch_dtype == torch.float32
            and k in (512, 1024, 2048)
        ):
            rt_idx = torch.empty((b, k), dtype=torch.int32, device=device)
            out_rt_q2k = torch.empty((b, k), dtype=torch.int32, device=device)
            out_rt_cnt = torch.empty((b,), dtype=torch.int32, device=device)
            _row_topk_plus_tail(
                scores,
                seq_lens,
                pt,
                topk=k,
                page_size=args.page_size,
                rt_indices=rt_idx,
                out_q2k=out_rt_q2k,
                out_counts=out_rt_cnt,
            )
            torch.cuda.synchronize(device)
            _assert_row_topk_tie_safe_parity(
                scores,
                seq_lens,
                pt,
                page_size=args.page_size,
                rt_indices=rt_idx,
                out_rt_q2k=out_rt_q2k,
                out_rt_cnt=out_rt_cnt,
                out_unfused_cnt=out_unfused_cnt,
            )
            row_topk_us = _time_cuda_graph(
                lambda: _row_topk_plus_tail(
                    scores,
                    seq_lens,
                    pt,
                    topk=k,
                    page_size=args.page_size,
                    rt_indices=rt_idx,
                    out_q2k=out_rt_q2k,
                    out_counts=out_rt_cnt,
                ),
                warmup=args.warmup,
                iters=args.iters,
                repeats=args.repeats,
                device=device,
            )

        fused_us = _time_cuda_graph(
            lambda: fused_radix_topk_page_gather(
                scores,
                seq_lens,
                topk=k,
                page_table=pt,
                page_size=args.page_size,
                emit_logical=False,
                emit_scores=False,
                outputs=outs_fused,
                workspace=ws,
                num_splits=splits,
                use_pdl=args.use_pdl,
            ),
            warmup=args.warmup,
            iters=args.iters,
            repeats=args.repeats,
            device=device,
        )
        bytes_moved = float(2 * b * n * elem_bytes + b * k * 4)
        gbps = (bytes_moved / (fused_us * 1e-6)) / 1e9
        rows.append(
            BenchRow(
                batch=b,
                seq_len=n,
                topk=k,
                splits=splits,
                unfused_us=unfused_us,
                row_topk_us=row_topk_us,
                fused_us=fused_us,
                speedup_pytorch=unfused_us / fused_us,
                speedup_row_topk=(
                    row_topk_us / fused_us if row_topk_us is not None else None
                ),
                fused_gbps=gbps,
            )
        )

    print(
        f"WARP-HIST-TOPK-DSA SM120 CUDA-Graph Benchmark "
        f"(dtype={args.dtype}, page_size={args.page_size}, use_pdl={args.use_pdl}):"
    )
    print(
        f"{'B':>3s} {'N':>8s} {'K':>5s} {'S':>3s} | {'PyTorch (us)':>12s} | "
        f"{'row_topk+tail':>13s} | {'Fused (us)':>10s} | {'vs PT':>7s} | "
        f"{'vs RT':>7s} | {'Eff BW (GB/s)':>13s}"
    )
    print("-" * 104)
    for r in rows:
        rt_s = (
            f"{r.row_topk_us:13.2f}" if r.row_topk_us is not None else f"{'n/a':>13s}"
        )
        sp_rt = (
            f"{r.speedup_row_topk:6.2f}x"
            if r.speedup_row_topk is not None
            else f"{'n/a':>7s}"
        )
        print(
            f"{r.batch:3d} {r.seq_len:8d} {r.topk:5d} {r.splits:3d} | "
            f"{r.unfused_us:12.2f} | {rt_s} | {r.fused_us:10.2f} | "
            f"{r.speedup_pytorch:6.2f}x | {sp_rt} | {r.fused_gbps:13.1f}"
        )


if __name__ == "__main__":
    main()
