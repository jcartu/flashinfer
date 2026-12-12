"""Compare direct and adaptive experimental SM120 paged extend on identical inputs.

Example: python -m benchmarks.experimental.b12x.benchmark_paged_extend_split --cache-mode cold
Use --dry-run for the workload JSON without initializing CUDA. Timing includes
live graph metadata, attention, and any split merge, not preparation or eviction.
"""

import argparse
from dataclasses import replace
import json
import math

import torch

from b12x.attention import paged
from b12x.preparation import PreparationSession, PreparedCall
from b12x.preparation._measurement import capture_benchmark_call
from b12x.testing.benchmark import _nothing, measure_calls


def _scratch(owner):
    (spec,) = owner.scratch_specs()
    return torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)


def _case(rows, tokens, args, eviction):
    device = torch.device("cuda", torch.cuda.current_device())
    pages = math.ceil(tokens / 128)
    geometry = dict(
        device=device,
        num_q_heads=32,
        num_kv_heads=4,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=128,
        kv_dtype=torch.bfloat16,
    )
    capacity = paged.extend_graph_capacity(
        **geometry,
        q_dtype=torch.bfloat16,
        batch=1,
        total_q_capacity=rows,
        max_cache_page_count=pages,
    )
    caps = paged.Caps(
        **geometry,
        mode="extend",
        dtype=torch.bfloat16,
        max_batch=1,
        max_total_q=rows,
        max_page_table_width=pages,
        num_cache_pages=pages,
        max_work_items=capacity.max_work_items,
        max_partial_rows=capacity.max_partial_rows,
        use_cuda_graph=True,
        copy_runtime_metadata=False,
    )
    q = torch.randn(rows, 32, 128, device=device, dtype=caps.dtype)
    k, v = torch.randn(2, pages, 128, 4, 128, device=device, dtype=caps.dtype)
    metadata = dict(
        page_table=torch.randperm(pages, dtype=torch.int32, device=device)[None],
        cu_seqlens_q=torch.tensor([0, rows], device=device, dtype=torch.int32),
        cache_seqlens=torch.tensor([tokens], device=device, dtype=torch.int32),
    )
    inputs = dict(q=q, k_cache=k, v_cache=v, **metadata)
    # Warm the one-split control outside preparation. Keep its result separate
    # so both measured graphs are checked against the same reference.
    direct = paged.plan(replace(caps, max_partial_rows=0))
    direct.prepare_graph_replay_state(
        **metadata,
        active_total_q=rows,
        host_q_lengths=(rows,),
        host_cache_lengths=(tokens,),
    )
    bound = paged.bind(
        direct, **inputs, output=torch.empty_like(q), scratch=_scratch(direct)
    )
    ref, ref_lse = paged.run(binding=bound)
    torch.cuda.synchronize(device)

    def make_call(state):
        storage = _scratch(state.scratch_plan)
        output = torch.empty_like(q)

        def run():
            binding = state.bind(
                **inputs, scratch=storage, output=output, _preparing=False
            )
            return state.run(binding)

        # Install pool resources before the sampler captures bind + run.
        state.bind(**inputs, scratch=storage, output=output)
        return PreparedCall(run=run, produce=_nothing, owners=(storage, output, state))

    def check(call):
        out, lse = call.output
        torch.testing.assert_close(out, ref, atol=0.01, rtol=0.02)
        torch.testing.assert_close(lse, ref_lse, atol=0.003, rtol=0.002)

    invocation = paged.invocation_from_tensors(caps, **inputs, output=ref)
    plans = {
        name: paged.plan(
            caps, invocation=dict(invocation, disable_split_kv=name == "one")
        )
        for name in ("one", "auto")
    }
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            tuple(
                plan.request(name=name, prepare_call=make_call)
                for name, plan in plans.items()
            )
        )
        states = {name: plan.prepared.state for name, plan in plans.items()}
        session.freeze()
        calls = {}
        try:
            for name, state in states.items():
                calls[name] = capture_benchmark_call(make_call(state))
            result = measure_calls(
                calls,
                device=device,
                warmup=args.warmup,
                samples=args.samples,
                rounds=args.rounds,
                eviction=eviction,
                checks=dict.fromkeys(calls, check),
            )
        finally:
            for call in calls.values():
                call.close()
        arms = {}
        for name, state in states.items():
            owner = state.scratch_plan
            plan = owner.plan
            splits = plan.merge_indptr[1]
            if (name == "one" and plan.split_kv) or (
                name == "auto" and capacity.split_kv and splits <= 1
            ):
                raise RuntimeError(f"unexpected {name} schedule: {splits} splits")
            arms[name] = dict(
                num_splits=splits,
                scratch_bytes=owner.layout.nbytes,
                partial_rows=owner.caps.max_partial_rows,
                cta_tile_q=plan.cta_tile_q,
                latency_us=result.latencies_us[name],
                samples_us=result.raw_samples(name),
            )
        return dict(
            arms=arms,
            method=result.method,
            speedup=arms["one"]["latency_us"] / arms["auto"]["latency_us"],
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--q-len", type=int, nargs="+", default=[1, 4, 16, 64])
    parser.add_argument(
        "--kv-len", type=int, nargs="+", default=[1024, 16384, 65536, 131072]
    )
    parser.add_argument("--cache-mode", choices=("warm", "cold"), default="warm")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args(argv)
    if min(
        *args.q_len, *args.kv_len, args.warmup, args.samples, args.rounds
    ) < 1 or max(args.q_len) > min(args.kv_len):
        parser.error("positive sizes and iteration counts with Q <= KV required")
    sweep = 128 << 20 if args.cache_mode == "cold" else 0
    report = dict(
        dry_run=args.dry_run,
        cache_mode=args.cache_mode,
        sweep_bytes=sweep,
        num_splits=[1, "auto"],
        dtype="bfloat16",
        q_heads=32,
        kv_heads=4,
        head_dim=128,
        page_size=128,
        cases=[],
    )
    # The sampler defaults to cold if no eviction callback is supplied.
    eviction = _nothing
    if not args.dry_run:
        if not paged.is_supported() or torch.cuda.get_device_capability() != (12, 0):
            parser.error("requires SM120 and the experimental b12x dependencies")
        torch.manual_seed(918)
        report["gpu"] = torch.cuda.get_device_name()
        if sweep:
            sweep = max(
                sweep, 2 * torch.cuda.get_device_properties(device=None).L2_cache_size
            )
            report["sweep_bytes"] = sweep
            buffer = torch.ones(sweep // 4, device="cuda")
            reduction = torch.empty((), device="cuda")

            def eviction():
                torch.sum(buffer, dim=0, out=reduction)

    for rows in args.q_len:
        for tokens in args.kv_len:
            case = dict(q_len=rows, kv_len=tokens)
            if not args.dry_run:
                case.update(_case(rows, tokens, args, eviction))
            report["cases"].append(case)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
