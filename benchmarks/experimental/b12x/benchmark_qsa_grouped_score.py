#!/usr/bin/env python3
"""Benchmark request-grouped vs per-row QSA representative scoring.

Times standalone ``launch_score_representatives`` (one row per CTA column)
against ``launch_score_representatives_grouped`` with packed and
fixed-capacity group descriptors. These are isolated scoring launches, not
end-to-end ``qsa.run`` transactions. Each request owns ``--window`` verify
rows at the end of a ``--seq-len`` context. Every variant is a single-launch
CUDA graph replayed back to back (L2 warm) in A-B-B-A rounds; the reported
time is the median per-replay latency across rounds. ``max_diff`` compares
each grouped variant to the per-row reference over the live score prefix.
Without shape flags the script sweeps ``DEFAULT_CASES``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch

from b12x.attention import qsa
from benchmarks.experimental.b12x.common import require_sm120

COMPRESSED_PAGE_SIZE = 16
INDEX_HEAD_DIM = 128


def _graph(fn) -> torch.cuda.CUDAGraph:
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    graph.replay()
    torch.cuda.synchronize()
    return graph


def _replay_us(graph: torch.cuda.CUDAGraph, replays: int) -> float:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000.0 / replays


def _max_diff(ref: torch.Tensor, got: torch.Tensor, merge: torch.Tensor) -> float:
    cols = torch.arange(ref.shape[1], device=ref.device)
    live = cols[None, :] < merge[:, None].to(cols.dtype)
    if not torch.equal(torch.isinf(ref) & live, torch.isinf(got) & live):
        return float("inf")
    finite = live & ~torch.isinf(ref)
    if not bool(finite.any()):
        return 0.0
    return float((ref - got).abs()[finite].max().item())


def run_case(args, device: torch.device) -> dict[str, float]:
    torch.manual_seed(args.seed)
    rows = args.batch * args.window
    groups = args.seq_len // args.ratio
    pages_per_req = -(-groups // COMPRESSED_PAGE_SIZE)
    total_pages = args.batch * pages_per_req
    caps = qsa.Caps(
        device=device,
        max_batch=args.batch,
        max_raw_state_slots=args.batch,
        max_q_rows=rows,
        max_seq_len=args.seq_len,
        num_main_cache_pages=total_pages,
        num_compressed_cache_pages=total_pages,
        main_page_size=COMPRESSED_PAGE_SIZE * args.ratio,
        compressed_page_size=COMPRESSED_PAGE_SIZE,
        index_heads=args.heads,
        index_head_dim=INDEX_HEAD_DIM,
        compress_ratio=args.ratio,
        budget=args.budget,
    )
    dtype = torch.float8_e4m3fn if args.dtype == "fp8" else torch.bfloat16
    q = (torch.randn(rows, args.heads, INDEX_HEAD_DIM, device=device) * 0.25).to(dtype)
    cache = (
        torch.randn(total_pages, COMPRESSED_PAGE_SIZE, INDEX_HEAD_DIM, device=device)
        * 0.25
    ).to(dtype)
    table = torch.arange(total_pages, device=device, dtype=torch.int32).view(
        args.batch, pages_per_req
    )
    req_ids = torch.arange(
        args.batch, device=device, dtype=torch.int32
    ).repeat_interleave(args.window)
    q_pos = (
        args.seq_len - args.window + torch.arange(rows, device=device) % args.window
    ).to(torch.int32)
    seq_lens = torch.full((args.batch,), args.seq_len, device=device, dtype=torch.int32)
    weights = torch.rand(rows, args.heads, device=device) + 0.1
    packed = qsa.build_request_query_groups(
        req_ids, max_group_queries=args.max_group_queries
    )
    fixed = qsa.build_request_query_groups(
        req_ids, max_group_queries=args.max_group_queries, fixed_capacity=True
    )

    common = dict(
        prepared_query=q,
        query_positions=q_pos,
        sequence_lengths=seq_lens,
        compressed_cache=cache,
        compressed_block_table=table,
        group_offset=0,
        group_count=groups,
        caps=caps,
        weights=weights,
        bounded=True,
    )

    def outputs():
        return (
            torch.full((rows, groups), -99.0, device=device),
            torch.empty(rows, device=device, dtype=torch.int32),
            torch.empty(rows, device=device, dtype=torch.int32),
        )

    results = {}
    launches = {}
    ref_scores, ref_counts, ref_merges = outputs()
    launches["ref"] = lambda: qsa.launch_score_representatives(
        request_ids=req_ids,
        scores=ref_scores,
        eligible_counts=ref_counts,
        merge_lengths=ref_merges,
        **common,
    )
    grouped_out = {}
    for name, (g_req, g_start, g_cnt) in (("packed", packed), ("fixed_cap", fixed)):
        scores, counts, merges = grouped_out[name] = outputs()
        launches[name] = (
            lambda g_req=g_req,
            g_start=g_start,
            g_cnt=g_cnt,
            s=scores,
            c=counts,
            m=merges: (
                qsa.launch_score_representatives_grouped(
                    group_request_ids=g_req,
                    group_row_starts=g_start,
                    group_row_counts=g_cnt,
                    scores=s,
                    eligible_counts=c,
                    merge_lengths=m,
                    max_group_queries=args.max_group_queries,
                    **common,
                )
            )
        )
    graphs = {name: _graph(fn) for name, fn in launches.items()}
    for name, (scores, counts, merges) in grouped_out.items():
        if not (torch.equal(counts, ref_counts) and torch.equal(merges, ref_merges)):
            raise SystemExit(f"{name}: eligible/merge metadata mismatch")
        results[f"{name}_max_diff"] = _max_diff(ref_scores, scores, ref_merges)

    samples: dict[str, list[float]] = {name: [] for name in graphs}
    order = list(graphs)
    for _ in range(args.warmup):
        for graph in graphs.values():
            graph.replay()
    for _ in range(args.rounds):
        for name in order + order[::-1]:
            samples[name].append(_replay_us(graphs[name], args.replays))
    for name, values in samples.items():
        results[f"{name}_us"] = statistics.median(values)
    return results


# (batch, seq_len, window, heads, dtype, max_group_queries) swept when no
# shape flag is given.
DEFAULT_CASES = (
    (4, 65536, 8, 4, "bf16", 8),
    (4, 131072, 8, 4, "bf16", 8),
    (4, 131072, 8, 1, "bf16", 8),
    (4, 131072, 4, 4, "bf16", 4),
    (4, 131072, 8, 8, "bf16", 4),
    (4, 131072, 8, 4, "fp8", 8),
    (16, 131072, 8, 4, "bf16", 8),
    (16, 131072, 8, 4, "fp8", 8),
    (32, 131072, 8, 4, "bf16", 8),
)
_SHAPE_FIELDS = ("batch", "seq_len", "window", "heads", "dtype", "max_group_queries")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--seq-len", type=int)
    parser.add_argument("--window", type=int)
    parser.add_argument("--heads", type=int)
    parser.add_argument("--dtype", choices=("bf16", "fp8"))
    parser.add_argument("--max-group-queries", type=int)
    parser.add_argument("--ratio", type=int, default=4)
    parser.add_argument("--budget", type=int, default=2048)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--replays", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    overrides = {
        name: getattr(args, name)
        for name in _SHAPE_FIELDS
        if getattr(args, name) is not None
    }
    cases = (
        [{**dict(zip(_SHAPE_FIELDS, DEFAULT_CASES[1], strict=True)), **overrides}]
        if overrides
        else [dict(zip(_SHAPE_FIELDS, case, strict=True)) for case in DEFAULT_CASES]
    )
    device = require_sm120()
    print(
        f"{torch.cuda.get_device_name(device)} ratio={args.ratio} budget={args.budget}"
    )
    for case in cases:
        vars(args).update(case)
        r = run_case(args, device)
        print(
            f"B={args.batch} L={args.seq_len} W={args.window} H={args.heads} "
            f"{args.dtype} max_group_queries={args.max_group_queries}"
        )
        for name in ("packed", "fixed_cap"):
            print(
                f"  {name:9s} ref={r['ref_us']:.1f} us grouped={r[f'{name}_us']:.1f} us "
                f"speedup={r['ref_us'] / r[f'{name}_us']:.2f}x "
                f"max_diff={r[f'{name}_max_diff']:.2e}"
            )
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
