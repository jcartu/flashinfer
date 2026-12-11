"""SM120 CUDA-Graph A/B microbenchmark for Moonshot #8 (TENSOR-SPEC-FUSE).

Compares a realistic unfused multi-launch PyTorch/CUDA speculative verification
pipeline (sort + top-k/top-p/min-p filter + renorm -> draft lookup + rejection
sampling -> residual/bonus CDF draw -> mid-burst EOS clipping + KV-slot/position
commit) against the single-launch SM120 CuTe-DSL ``TensorSpecFuseKernel`` across
``B=1,4,16,64`` and ``W=2,4,8,16``.

Supports ``--dry-run`` on CPU-only hosts without touching GPUs.
"""

from __future__ import annotations

import argparse
import statistics
import sys

import torch


def _parse_int_list(raw: str) -> list[int]:
    vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not vals:
        raise ValueError(f"expected non-empty comma-separated int list, got {raw!r}")
    return vals


def _unfused_spec_verify_step_gpu(
    *,
    target_logits: torch.Tensor,
    target_ids: torch.Tensor,
    draft_token_ids: torch.Tensor,
    draft_support_ids: torch.Tensor,
    draft_support_probs: torch.Tensor,
    temperatures: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
    top_ks: torch.Tensor,
    u_steps: torch.Tensor,
    u_final: torch.Tensor,
    proposed_kv_slots: torch.Tensor,
    kv_lengths: torch.Tensor,
    generated_tokens: torch.Tensor,
    max_new_tokens: torch.Tensor,
    eos_ids: torch.Tensor,
    next_pending_token: torch.Tensor,
    rng_offsets: torch.Tensor,
    out_emitted: torch.Tensor,
    out_accepted: torch.Tensor,
    out_count: torch.Tensor,
    out_slots: torch.Tensor,
) -> None:
    """Realistic multi-kernel unfused GPU speculative verify+reject+commit baseline.

    Executes the same 5 logical stages as separate CUDA graph nodes with intermediate
    HBM tensors (sort/filter/renorm -> draft lookup & rejection -> residual/bonus draw
    -> EOS & max_new clip -> KV-slot mask & state commit).
    """
    b, w, k = target_logits.shape
    device = target_logits.device
    k_arange = torch.arange(k, device=device, dtype=torch.int32).view(1, 1, k)
    w_arange = torch.arange(w, device=device, dtype=torch.int32).view(1, w)

    # Stage 1: Sort + temperature scale + top-k + softmax + top-p + min-p (HBM round-trip).
    is_greedy = (temperatures == 0.0).view(b, 1, 1)
    safe_t = torch.where(
        is_greedy,
        torch.ones_like(temperatures.view(b, 1, 1)),
        temperatures.view(b, 1, 1),
    )
    scores = target_logits.float() / safe_t
    sorted_scores, order = torch.sort(scores, dim=-1, descending=True, stable=True)
    sorted_ids = torch.gather(target_ids, -1, order)

    k_eff = torch.where(
        temperatures == 0.0,
        torch.ones_like(top_ks),
        torch.where(top_ks > 0, top_ks.clamp(max=k), torch.full_like(top_ks, k)),
    )
    k_piv = torch.gather(
        sorted_scores,
        -1,
        (k_eff - 1).clamp(0, k - 1).view(b, 1, 1).expand(b, w, 1).long(),
    )
    active = torch.where(is_greedy, k_arange == 0, sorted_scores >= k_piv)
    masked_scores = torch.where(
        active, sorted_scores, torch.full_like(sorted_scores, float("-inf"))
    )
    probs = torch.softmax(masked_scores, dim=-1)

    # Top-p & min-p filtering + renorm.
    cdf_p = torch.cumsum(probs, dim=-1)
    before = cdf_p - probs
    tp = top_ps.view(b, 1, 1)
    keep_p = active & ((k_arange == 0) | (before < tp) | (tp >= 1.0))
    probs = torch.where(keep_p, probs, torch.zeros_like(probs))
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-30)

    mp = min_ps.view(b, 1, 1)
    p_max = probs.max(dim=-1, keepdim=True).values
    keep_m = (probs > 0.0) & ((mp <= 0.0) | (probs >= p_max * mp))
    probs = torch.where(keep_m, probs, torch.zeros_like(probs))
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-30)

    # Stage 2: Draft lookup & vectorized prefix rejection sampling.
    d_ids = draft_token_ids.unsqueeze(-1)  # [B, W-1, 1]
    p_x = (probs[:, : w - 1, :] * (sorted_ids[:, : w - 1, :] == d_ids).float()).sum(
        dim=-1
    )
    q_x = (draft_support_probs * (draft_support_ids == d_ids).float()).sum(dim=-1)
    step_ok = (p_x > 0.0) & ((p_x >= q_x) | (u_steps * q_x <= p_x))
    prefix_ok = torch.cumprod(step_ok.to(torch.int32), dim=-1)
    accepted = prefix_ok.sum(dim=-1).to(torch.int32)  # [B]

    # Stage 3: Residual resampling at rejection position or bonus draw at W-1.
    row_idx = torch.arange(b, device=device, dtype=torch.long)
    sample_step = accepted.clamp(max=w - 1).long()
    sel_ids = sorted_ids[row_idx, sample_step]  # [B, K]
    sel_probs = probs[row_idx, sample_step]  # [B, K]

    rej_step = accepted.clamp(max=w - 2).long()
    d_sup_i = draft_support_ids[row_idx, rej_step]  # [B, S_D]
    d_sup_p = draft_support_probs[row_idx, rej_step]  # [B, S_D]
    q_at_t = (
        (sel_ids.unsqueeze(-1) == d_sup_i.unsqueeze(1)).float() * d_sup_p.unsqueeze(1)
    ).sum(dim=-1)
    res = (sel_probs - q_at_t).clamp(min=0.0)
    res_mass = res.sum(dim=-1, keepdim=True)
    is_rej = (accepted < (w - 1)).unsqueeze(-1) & (res_mass > 0.0)
    sample_probs = torch.where(is_rej, res / res_mass.clamp(min=1e-30), sel_probs)

    cdf_s = torch.cumsum(sample_probs, dim=-1)
    hit = (sample_probs > 0.0) & (cdf_s > u_final.unsqueeze(-1))
    hit_idx = torch.where(
        hit,
        k_arange.view(1, k),
        torch.full((1, k), k, device=device, dtype=torch.int32),
    )
    chosen_lane = hit_idx.min(dim=-1).values.clamp(max=k - 1).long()
    chosen_tok = sel_ids[row_idx, chosen_lane]

    # Stage 4: Assemble burst, clip on EOS / max_new_tokens, mask KV slots & commit state.
    emitted = torch.full((b, w), -1, device=device, dtype=torch.int32)
    emitted[:, : w - 1] = draft_token_ids
    emitted[row_idx, sample_step] = chosen_tok
    raw_count = accepted + 1
    rem = torch.where(
        max_new_tokens > 0,
        (max_new_tokens - generated_tokens).clamp(min=0),
        torch.full_like(max_new_tokens, w),
    )
    capped = torch.minimum(raw_count, rem)

    is_eos = (emitted.unsqueeze(-1) == eos_ids.unsqueeze(1)).any(dim=-1) & (
        w_arange < capped.unsqueeze(-1)
    )
    eos_pos = (
        torch.where(
            is_eos,
            w_arange + 1,
            torch.full((b, w), w + 1, device=device, dtype=torch.int32),
        )
        .min(dim=-1)
        .values
    )
    final_count = torch.minimum(capped, eos_pos)

    keep_w = w_arange < final_count.unsqueeze(-1)
    out_emitted.copy_(torch.where(keep_w, emitted, torch.full_like(emitted, -1)))
    out_slots.copy_(
        torch.where(keep_w, proposed_kv_slots, torch.full_like(proposed_kv_slots, -1))
    )
    out_accepted.copy_(torch.minimum(accepted, final_count))
    out_count.copy_(final_count)
    kv_lengths.add_(final_count)
    generated_tokens.add_(final_count)
    last_idx = (final_count - 1).clamp(min=0).long()
    next_pending_token.copy_(
        torch.where(
            final_count > 0,
            out_emitted[row_idx, last_idx],
            torch.full_like(next_pending_token, -1),
        )
    )
    rng_offsets.add_(w + 1)


def _time_graph(
    fn,
    *,
    device: torch.device,
    repeats: int,
    warmup: int,
    iters: int,
) -> float:
    for _ in range(3):
        fn()
    torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(repeats):
            fn()
    torch.cuda.synchronize(device)
    for _ in range(warmup):
        graph.replay()
    torch.cuda.synchronize(device)
    times_us: list[float] = []
    for _ in range(iters):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        graph.replay()
        ev1.record()
        ev1.synchronize()
        times_us.append((ev0.elapsed_time(ev1) * 1000.0) / repeats)
    return float(statistics.median(times_us))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Moonshot #8 TENSOR-SPEC-FUSE SM120 A/B benchmark"
    )
    parser.add_argument("--batches", type=str, default="1,4,16,64")
    parser.add_argument("--widths", type=str, default="2,4,8,16")
    parser.add_argument("--topk", type=int, default=32)
    parser.add_argument("--draft-support", type=int, default=8)
    parser.add_argument(
        "--rng", type=str, default="philox", choices=("philox", "splitmix64")
    )
    parser.add_argument("--repeats", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=80)
    parser.add_argument("--use-pdl", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    batches = _parse_int_list(args.batches)
    widths = _parse_int_list(args.widths)
    if args.repeats < 1 or args.iters < 1 or args.warmup < 0:
        raise ValueError("repeats >= 1, iters >= 1, warmup >= 0 required")
    if not 1 <= args.topk <= 64 or not 1 <= args.draft_support <= args.topk:
        raise ValueError("require 1 <= draft_support <= topk <= 64")
    if any(b < 1 for b in batches):
        raise ValueError(f"all batches must be >= 1, got {batches}")
    if any(not 2 <= w <= 16 for w in widths):
        raise ValueError(f"all speculative widths must be in [2, 16], got {widths}")

    if args.dry_run:
        print(
            f"TENSOR-SPEC-FUSE dry-run ({len(batches) * len(widths)} cases, "
            f"K={args.topk}, S_D={args.draft_support}, rng={args.rng}, "
            f"repeats={args.repeats}, iters={args.iters}, use_pdl={args.use_pdl}):"
        )
        for w in widths:
            for b in batches:
                smem_kb = (w * 64 * 8 + w * 8 + 64 * 28) / 1024.0
                print(
                    f"  - B={b:>2d} W={w:>2d} K={args.topk:>2d} S_D={args.draft_support:>2d} "
                    f"| grid=({b},1,1) block=(64,1,1) smem~{smem_kb:.2f} KiB"
                )
        return 0

    if not torch.cuda.is_available():
        print("ERROR: CUDA device required without --dry-run", file=sys.stderr)
        return 2
    major, minor = torch.cuda.get_device_capability()
    if major < 12:
        print(f"ERROR: SM120+ required, got SM{major}{minor}", file=sys.stderr)
        return 2

    from b12x.sequence.tensor_spec_fuse import (
        allocate_spec_fuse_outputs,
        launch_tensor_spec_fuse,
        rng_uniform_cpu,
        spec_fuse_reference,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    print(
        f"GPU: {props.name} (SM{major}{minor}, {props.multi_processor_count} SMs) | "
        f"K={args.topk} S_D={args.draft_support} rng={args.rng} use_pdl={args.use_pdl}"
    )
    header = " | ".join(
        [
            "B".rjust(4),
            "W".rjust(3),
            "Unfused(us)".rjust(11),
            "SpecFuse(us)".rjust(12),
            "Speedup".rjust(8),
            "Saved(us)".rjust(9),
            "OracleParity".rjust(12),
        ]
    )
    print(header)
    print("-" * len(header))

    vocab_size = 32768
    for w in widths:
        for b in batches:
            gen = torch.Generator(device="cpu").manual_seed(42 + w * 100 + b)
            t_logits = (torch.randn((b, w, args.topk), generator=gen) * 1.5).to(device)
            t_ids_cpu = torch.empty((b, w, args.topk), dtype=torch.int32)
            for row_i in range(b):
                for pos_i in range(w):
                    t_ids_cpu[row_i, pos_i] = torch.randperm(4096, generator=gen)[
                        : args.topk
                    ].to(torch.int32)
            t_ids = t_ids_cpu.to(device)
            d_ids = t_ids[:, : w - 1, 0].clone()
            ds_ids = t_ids[:, : w - 1, : args.draft_support].clone()
            raw_p = torch.rand((b, w - 1, args.draft_support), generator=gen) + 0.1
            ds_probs = (raw_p / raw_p.sum(dim=-1, keepdim=True)).to(device)

            temps = torch.full((b,), 0.8, dtype=torch.float32, device=device)
            top_ps = torch.full((b,), 0.9, dtype=torch.float32, device=device)
            min_ps = torch.full((b,), 0.05, dtype=torch.float32, device=device)
            top_ks = torch.full((b,), args.topk, dtype=torch.int32, device=device)
            seeds = torch.randint(
                1, 1 << 60, (b,), generator=gen, dtype=torch.int64
            ).to(device)
            rng_off_init = torch.arange(b, dtype=torch.int64, device=device) * 19
            offered = torch.full((b,), w - 1, dtype=torch.int32, device=device)
            prop_slots = (
                torch.arange(b * w, dtype=torch.int32, device=device).view(b, w) + 64
            )
            kv_init = torch.full((b,), 128, dtype=torch.int32, device=device)
            gen_init = torch.zeros((b,), dtype=torch.int32, device=device)
            max_new = torch.full((b,), 1000000, dtype=torch.int32, device=device)
            eos_ids = torch.full(
                (b, 2), vocab_size - 1, dtype=torch.int32, device=device
            )
            eos_cnts = torch.full((b,), 2, dtype=torch.int32, device=device)
            pend_init = torch.full((b,), -1, dtype=torch.int32, device=device)

            # 1. Single-step poisoned CUDA-graph parity check vs CPU reference oracle.
            kv_val = kv_init.clone()
            gen_val = gen_init.clone()
            pend_val = pend_init.clone()
            off_val = rng_off_init.clone()
            outs_val = allocate_spec_fuse_outputs(b, w, device=device)

            ref_out, ref_kv, ref_gen, ref_pend, ref_off = spec_fuse_reference(
                target_logits=t_logits,
                target_ids=t_ids,
                draft_token_ids=d_ids,
                draft_support_ids=ds_ids,
                draft_support_probs=ds_probs,
                temperatures=temps,
                top_ps=top_ps,
                min_ps=min_ps,
                top_ks=top_ks,
                seeds=seeds,
                rng_offsets=off_val,
                offered_drafts=offered,
                proposed_kv_slots=prop_slots,
                kv_lengths=kv_val,
                generated_tokens=gen_val,
                max_new_tokens=max_new,
                eos_ids=eos_ids,
                eos_counts=eos_cnts,
                next_pending_token=pend_val,
                vocab_size=vocab_size,
                rng_mode=args.rng,
            )

            def _run_val() -> None:
                launch_tensor_spec_fuse(
                    target_logits=t_logits,
                    target_ids=t_ids,
                    draft_token_ids=d_ids,
                    draft_support_ids=ds_ids,
                    draft_support_probs=ds_probs,
                    temperatures=temps,
                    top_ps=top_ps,
                    min_ps=min_ps,
                    top_ks=top_ks,
                    seeds=seeds,
                    rng_offsets=off_val,
                    offered_drafts=offered,
                    proposed_kv_slots=prop_slots,
                    kv_lengths=kv_val,
                    generated_tokens=gen_val,
                    max_new_tokens=max_new,
                    eos_ids=eos_ids,
                    eos_counts=eos_cnts,
                    next_pending_token=pend_val,
                    vocab_size=vocab_size,
                    outputs=outs_val,
                    rng_mode=args.rng,
                    use_pdl=args.use_pdl,
                )

            # Warmup compile before capturing single-step validation graph.
            _run_val()
            torch.cuda.synchronize(device)
            kv_val.copy_(kv_init)
            gen_val.copy_(gen_init)
            pend_val.copy_(pend_init)
            off_val.copy_(rng_off_init)
            val_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(val_graph):
                _run_val()
            torch.cuda.synchronize(device)

            # Poison all outputs & reset state before single-step replay.
            kv_val.copy_(kv_init)
            gen_val.copy_(gen_init)
            pend_val.copy_(pend_init)
            off_val.copy_(rng_off_init)
            outs_val.emitted_tokens.fill_(-99)
            outs_val.committed_kv_slots.fill_(-99)
            outs_val.accepted_drafts.fill_(-99)
            outs_val.emitted_count.fill_(-99)
            outs_val.bonus_emitted.fill_(-99)
            outs_val.valid.fill_(-99)
            outs_val.status.fill_(-99)
            outs_val.survival.fill_(-99.0)
            torch.cuda.synchronize(device)
            val_graph.replay()
            torch.cuda.synchronize(device)

            surv_ok = bool(
                torch.allclose(
                    outs_val.survival.cpu(), ref_out.survival, atol=1e-5, rtol=1e-5
                )
            )
            parity_ok = bool(
                torch.equal(outs_val.valid.cpu(), ref_out.valid)
                and torch.equal(outs_val.status.cpu(), ref_out.status)
                and torch.equal(outs_val.bonus_emitted.cpu(), ref_out.bonus_emitted)
                and torch.equal(outs_val.emitted_tokens.cpu(), ref_out.emitted_tokens)
                and torch.equal(
                    outs_val.committed_kv_slots.cpu(), ref_out.committed_kv_slots
                )
                and torch.equal(outs_val.accepted_drafts.cpu(), ref_out.accepted_drafts)
                and torch.equal(outs_val.emitted_count.cpu(), ref_out.emitted_count)
                and torch.equal(kv_val.cpu(), ref_kv)
                and torch.equal(gen_val.cpu(), ref_gen)
                and torch.equal(pend_val.cpu(), ref_pend)
                and torch.equal(off_val.cpu(), ref_off)
                and surv_ok
            )

            # 2. Time unfused multi-launch baseline vs single-launch TensorSpecFuseKernel.
            u_steps = torch.tensor(
                [
                    [
                        rng_uniform_cpu(
                            int(seeds[r].item()),
                            int(rng_off_init[r].item()) + d,
                            args.rng,
                        )
                        for d in range(w - 1)
                    ]
                    for r in range(b)
                ],
                dtype=torch.float32,
                device=device,
            )
            u_final = torch.tensor(
                [
                    rng_uniform_cpu(
                        int(seeds[r].item()), int(rng_off_init[r].item()) + w, args.rng
                    )
                    for r in range(b)
                ],
                dtype=torch.float32,
                device=device,
            )
            b_emitted = torch.empty((b, w), dtype=torch.int32, device=device)
            b_accepted = torch.empty((b,), dtype=torch.int32, device=device)
            b_count = torch.empty((b,), dtype=torch.int32, device=device)
            b_slots = torch.empty((b, w), dtype=torch.int32, device=device)
            b_kv = kv_init.clone()
            b_gen = gen_init.clone()
            b_pend = pend_init.clone()
            b_off = rng_off_init.clone()

            unfused_us = _time_graph(
                lambda: _unfused_spec_verify_step_gpu(
                    target_logits=t_logits,
                    target_ids=t_ids,
                    draft_token_ids=d_ids,
                    draft_support_ids=ds_ids,
                    draft_support_probs=ds_probs,
                    temperatures=temps,
                    top_ps=top_ps,
                    min_ps=min_ps,
                    top_ks=top_ks,
                    u_steps=u_steps,
                    u_final=u_final,
                    proposed_kv_slots=prop_slots,
                    kv_lengths=b_kv,
                    generated_tokens=b_gen,
                    max_new_tokens=max_new,
                    eos_ids=eos_ids,
                    next_pending_token=b_pend,
                    rng_offsets=b_off,
                    out_emitted=b_emitted,
                    out_accepted=b_accepted,
                    out_count=b_count,
                    out_slots=b_slots,
                ),
                device=device,
                repeats=args.repeats,
                warmup=args.warmup,
                iters=args.iters,
            )

            f_kv = kv_init.clone()
            f_gen = gen_init.clone()
            f_pend = pend_init.clone()
            f_off = rng_off_init.clone()
            f_outs = allocate_spec_fuse_outputs(b, w, device=device)
            fused_us = _time_graph(
                lambda: launch_tensor_spec_fuse(
                    target_logits=t_logits,
                    target_ids=t_ids,
                    draft_token_ids=d_ids,
                    draft_support_ids=ds_ids,
                    draft_support_probs=ds_probs,
                    temperatures=temps,
                    top_ps=top_ps,
                    min_ps=min_ps,
                    top_ks=top_ks,
                    seeds=seeds,
                    rng_offsets=f_off,
                    offered_drafts=offered,
                    proposed_kv_slots=prop_slots,
                    kv_lengths=f_kv,
                    generated_tokens=f_gen,
                    max_new_tokens=max_new,
                    eos_ids=eos_ids,
                    eos_counts=eos_cnts,
                    next_pending_token=f_pend,
                    vocab_size=vocab_size,
                    outputs=f_outs,
                    rng_mode=args.rng,
                    use_pdl=args.use_pdl,
                ),
                device=device,
                repeats=args.repeats,
                warmup=args.warmup,
                iters=args.iters,
            )

            speedup = unfused_us / max(fused_us, 1e-6)
            saved = unfused_us - fused_us
            print(
                f"{b:>4d} | {w:>3d} | {unfused_us:11.2f} | {fused_us:12.2f} | "
                f"{speedup:7.2f}x | {saved:9.2f} | {'BIT-EXACT' if parity_ok else 'MISMATCH':>12}"
            )
            if not parity_ok:
                print(f"ERROR: parity mismatch at B={b}, W={w}", file=sys.stderr)
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
