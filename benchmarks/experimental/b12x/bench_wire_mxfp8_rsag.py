# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""4-GPU SM120 PCIe Gen5 A/B benchmark for Wire-MXFP8 / WHT-MXFP8 RSAG.

Compares three end-to-end TP/SP collective + RMSNorm + MXFP8 quant pipelines
over CUDA Graphs on 4x RTX PRO 6000 Blackwell (SM120):
  1. Baseline (unfused): PCIeTwoShotBF16.reduce_scatter -> FP32 Residual+RMSNorm
     -> PCIeTwoShotBF16.all_gather -> b12x.quantization.mxfp8 (4 launches).
  2. Fused Wire-MXFP8 AG (bit-exact): PCIeWireMxfp8RSAG(rs_wire="bf16")
     (1 launch, 1.94x smaller AG wire, zero post-AG quant kernel).
  3. Fused WHT-MXFP8 RS + MXFP8 AG: PCIeWireMxfp8RSAG(rs_wire="wht_mxfp8")
     (1 launch, 1.94x smaller RS AND AG wire).

Run on 4 GPUs:
    torchrun --standalone --nproc_per_node=4 \
        benchmarks/experimental/b12x/bench_wire_mxfp8_rsag.py
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import timedelta

import torch
import torch.distributed as dist

from b12x._lib.quant.mxfp8_rows import quantize_mxfp8_rows_cute
from b12x.comm.pcie import _twoshot_preparation as twoshot_preparation
from b12x.comm.pcie.pcie_twoshot_bf16 import PCIeTwoShotBF16
from b12x.preparation import CollectiveRequirement, PreparationSession
from b12x.comm.pcie.pcie_wire_mxfp8 import (
    PCIeWireMxfp8RSAG,
    mxfp8_dequantize_reference,
    scale_mma_num_bytes,
)


def _rmsnorm_bf16(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out_norm: torch.Tensor,
    out_res: torch.Tensor,
) -> None:
    xf = x.float() + residual.float()
    out_res.copy_(xf.to(torch.bfloat16))
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    out_norm.copy_((xf * inv_rms * weight.float()).to(torch.bfloat16))


def _prepare_twoshot(
    session: PreparationSession,
    runtime: PCIeTwoShotBF16,
    operation: str,
    payload: torch.Tensor,
    out: torch.Tensor,
):
    query = twoshot_preparation.query_from_runtime(
        runtime,
        surface=f"PCIeTwoShotBF16.{operation}",
        call={"payload": payload, "out": out, "transport": "push"},
    )
    plan = twoshot_preparation.plan(query, runtime=runtime)
    name = f"{operation}-{payload.numel()}"

    def _prime(state):
        return twoshot_preparation.prepared_call(state, payload=payload, out=out)

    session.prepare(
        (
            plan.request(
                name=name,
                collective=CollectiveRequirement(
                    key=name, ranks=tuple(range(dist.get_world_size()))
                ),
                prepare_call=_prime,
            ),
        ),
        coordinator=lambda progress: (
            progress.ready_collectives[0].key if progress.ready_collectives else None
        ),
    )
    return plan


def _time_graph(
    graph: torch.cuda.CUDAGraph, stream: torch.cuda.Stream, warmup: int, iters: int
) -> float:
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            graph.replay()
    torch.cuda.synchronize()
    dist.barrier()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    with torch.cuda.stream(stream):
        start.record(stream)
        for _ in range(iters):
            graph.replay()
        end.record(stream)
    torch.cuda.synchronize()
    return float(start.elapsed_time(end)) * 1000.0 / float(iters)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--rows", type=int, nargs="+", default=[4, 16, 64, 256, 1024, 4096]
    )
    parser.add_argument("--hidden", type=int, nargs="+", default=[4096, 7168])
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--json-out", type=str, default="")
    args = parser.parse_args()

    dist.init_process_group("gloo", timeout=timedelta(seconds=120))
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)

    results = []
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream())

    if rank == 0:
        print(
            "| M | H | Baseline BF16+Quant (us) | Fused MXFP8-AG (us) | Speedup (AG) "
            "| Fused MXFP8-RS+AG (us) | Speedup (MXFP8) | Fused WHT-RS+AG (us) | Speedup (WHT) | CosSim |"
        )
        print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    for hidden in args.hidden:
        max_rows = max(args.rows)
        base_rt = PCIeTwoShotBF16.from_exchange_group(
            exchange_group=dist.group.WORLD,
            device=device,
            max_rows=max_rows,
            row_elems=hidden,
        )
        session = PreparationSession(device=device, autotune=False, compile_workers=1)
        try:
            for rows in args.rows:
                if rows % world_size != 0:
                    continue
                shard_rows = rows // world_size
                groups_k = hidden // 32
                mma_bytes = scale_mma_num_bytes(rows, hidden)

                torch.manual_seed(100 + rank)
                inp = (
                    torch.randn((rows, hidden), device=device, dtype=torch.float32)
                    * 0.5
                ).to(torch.bfloat16)
                res = (
                    torch.randn(
                        (shard_rows, hidden), device=device, dtype=torch.float32
                    )
                    * 0.5
                ).to(torch.bfloat16)
                weight = (
                    torch.randn((hidden,), device=device, dtype=torch.float32) * 0.25
                    + 1.0
                ).to(torch.bfloat16)

                # Preallocated buffers for baseline graph.
                rs_out = torch.empty(
                    (shard_rows, hidden), device=device, dtype=torch.bfloat16
                )
                norm_out = torch.empty(
                    (shard_rows, hidden), device=device, dtype=torch.bfloat16
                )
                res_out = torch.empty(
                    (shard_rows, hidden), device=device, dtype=torch.bfloat16
                )
                ag_bf16 = torch.empty(
                    (rows, hidden), device=device, dtype=torch.bfloat16
                )
                q_val_base = torch.empty(
                    (rows, hidden), device=device, dtype=torch.float8_e4m3fn
                )
                q_sf_base = torch.empty(
                    (rows, groups_k), device=device, dtype=torch.uint8
                )
                q_mma_base = torch.zeros((mma_bytes,), device=device, dtype=torch.uint8)

                rs_plan = _prepare_twoshot(
                    session, base_rt, "reduce_scatter", inp, rs_out
                )
                ag_plan = _prepare_twoshot(
                    session, base_rt, "all_gather", norm_out, ag_bf16
                )

                # Warmup, capture, and time baseline graph.
                with torch.cuda.stream(stream):
                    base_rt.reduce_scatter(inp, plan=rs_plan, out=rs_out)
                    _rmsnorm_bf16(rs_out, res, weight, 1e-6, norm_out, res_out)
                    base_rt.all_gather(norm_out, plan=ag_plan, out=ag_bf16)
                    quantize_mxfp8_rows_cute(ag_bf16, q_val_base, q_sf_base, q_mma_base)
                torch.cuda.synchronize()
                dist.barrier()

                g_base = torch.cuda.CUDAGraph()
                with (
                    session.capture(),
                    base_rt.capture(plan=rs_plan),
                    torch.cuda.graph(g_base, stream=stream),
                ):
                    base_rt.reduce_scatter(inp, plan=rs_plan, out=rs_out)
                    _rmsnorm_bf16(rs_out, res, weight, 1e-6, norm_out, res_out)
                    base_rt.all_gather(norm_out, plan=ag_plan, out=ag_bf16)
                    quantize_mxfp8_rows_cute(ag_bf16, q_val_base, q_sf_base, q_mma_base)
                t_base = _time_graph(g_base, stream, args.warmup, args.iters)

                # Scope one fused IPC runtime per rs_wire so three slabs are not held open concurrently.
                fused_times: dict[str, float] = {}
                fused_deq: dict[str, torch.Tensor] = {}
                for rs_wire in ("bf16", "mxfp8", "wht_mxfp8"):
                    q_val_f = torch.empty_like(q_val_base)
                    q_sf_f = torch.empty_like(q_sf_base)
                    q_mma_f = torch.zeros_like(q_mma_base)
                    res_out_f = torch.empty_like(res_out)
                    fused_rt = PCIeWireMxfp8RSAG(
                        rank=rank,
                        world_size=world_size,
                        max_rows=rows,
                        row_elems=hidden,
                        rs_wire=rs_wire,
                        device=device,
                    )
                    try:
                        with torch.cuda.stream(stream):
                            fused_rt.rs_rmsnorm_mxfp8_ag(
                                inp,
                                weight,
                                residual=res,
                                out_values=q_val_f,
                                out_scale_rows=q_sf_f,
                                out_scale_mma=q_mma_f,
                                residual_out=res_out_f,
                            )
                        torch.cuda.synchronize()
                        dist.barrier()

                        g_fused = torch.cuda.CUDAGraph()
                        with (
                            torch.cuda.graph(g_fused, stream=stream),
                            fused_rt.capture(stream=stream),
                        ):
                            fused_rt.rs_rmsnorm_mxfp8_ag(
                                inp,
                                weight,
                                residual=res,
                                out_values=q_val_f,
                                out_scale_rows=q_sf_f,
                                out_scale_mma=q_mma_f,
                                residual_out=res_out_f,
                            )
                        fused_times[rs_wire] = _time_graph(
                            g_fused, stream, args.warmup, args.iters
                        )
                        fused_deq[rs_wire] = mxfp8_dequantize_reference(q_val_f, q_sf_f)
                    finally:
                        torch.cuda.synchronize()
                        fused_rt.close()

                t_f1 = fused_times["bf16"]
                t_f2 = fused_times["mxfp8"]
                t_f3 = fused_times["wht_mxfp8"]
                deq1 = fused_deq["bf16"]
                deq2 = fused_deq["mxfp8"]
                deq3 = fused_deq["wht_mxfp8"]
                mx_cos = torch.nn.functional.cosine_similarity(
                    deq1.flatten(), deq2.flatten(), dim=0
                ).item()
                wht_cos = torch.nn.functional.cosine_similarity(
                    deq1.flatten(), deq3.flatten(), dim=0
                ).item()

                rec = {
                    "rows": rows,
                    "hidden": hidden,
                    "world_size": world_size,
                    "baseline_us": round(t_base, 2),
                    "fused_mxfp8_ag_us": round(t_f1, 2),
                    "speedup_ag": round(t_base / t_f1, 3),
                    "fused_mxfp8_rsag_us": round(t_f2, 2),
                    "speedup_mxfp8": round(t_base / t_f2, 3),
                    "fused_wht_mxfp8_us": round(t_f3, 2),
                    "speedup_wht": round(t_base / t_f3, 3),
                    "mxfp8_cos_sim": round(mx_cos, 6),
                    "wht_cos_sim": round(wht_cos, 6),
                }
                results.append(rec)
                if rank == 0:
                    print(
                        f"| {rows} | {hidden} | {t_base:.1f} | {t_f1:.1f} | {t_base / t_f1:.2f}x "
                        f"| {t_f2:.1f} | {t_base / t_f2:.2f}x | {t_f3:.1f} | {t_base / t_f3:.2f}x | {mx_cos:.6f}/{wht_cos:.6f} |"
                    )
        finally:
            torch.cuda.synchronize()
            session.close()
            base_rt.close()

    if rank == 0 and args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
