#!/usr/bin/env python3
"""Benchmark single-launch 3D axial RoPE + QK norm against unfused Torch."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for path in (
    ROOT,
    ROOT / "flashinfer" / "experimental",
    ROOT / "flashinfer" / "experimental" / "b12x" / "_compat",
):
    sys.path.insert(0, str(path))

import torch

from benchmarks.experimental.b12x.common import (
    capture_cuda_graph,
    make_l2_flush_fn,
    require_sm120,
    resolve_l2_flush_bytes,
)
from b12x.sequence._fused_3d_axial_rope_qk_norm import run as fused_run
from flashinfer.norm import rmsnorm as fi_rmsnorm
from flashinfer.rope import (
    apply_rope_with_cos_sin_cache_inplace as fi_apply_rope_inplace,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--sequence-length", type=int, default=1024)
    parser.add_argument("--q-heads", type=int, default=30)
    parser.add_argument("--kv-heads", type=int, default=30)
    parser.add_argument("--axes-dims", type=int, nargs=3, default=(32, 48, 48))
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument(
        "--qk-norm", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--weighted", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--fast-math", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument(
        "--incoming-pdl", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument(
        "--release-dependents", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument(
        "--cold-l2", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument("--l2-flush-bytes", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json-out", type=Path)
    return parser


def _make_tables(axes_dims, *, device, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    tables = []
    for axis, width in enumerate(axes_dims):
        positions = 4096 + axis
        angles = (
            torch.rand(positions, width // 2, generator=generator) * 6.283185307179586
        )
        tables.extend((angles.cos().to(device), angles.sin().to(device)))
    return tuple(tables)


def _unfused(x, pos_ids, tables, *, weight, qk_norm, eps, out):
    value = x.float()
    if qk_norm:
        value = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + eps)
        if weight is not None:
            value = value * weight.float()
    start = 0
    for axis in range(3):
        cosine, sine = tables[2 * axis : 2 * axis + 2]
        width = 2 * cosine.shape[1]
        positions = pos_ids[..., axis].long()
        cos = cosine[positions].unsqueeze(2)
        sin = sine[positions].unsqueeze(2)
        a = value[..., start : start + width : 2]
        b = value[..., start + 1 : start + width : 2]
        out[..., start : start + width : 2] = a * cos - b * sin
        out[..., start + 1 : start + width : 2] = a * sin + b * cos
        start += width
    return out


def _emit(payload, destination):
    text = json.dumps(payload, indent=2, sort_keys=True)
    print(text, flush=True)
    if destination is not None:
        destination.write_text(text + "\n", encoding="utf-8")


def _time_graph(graph, *, samples, l2_flush):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples_us = []
    for _ in range(samples):
        if l2_flush is not None:
            l2_flush()
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        samples_us.append(start.elapsed_time(end) * 1000.0)
    return samples_us


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    l2_bytes = resolve_l2_flush_bytes(args.l2_flush_bytes) if args.cold_l2 else 0
    configuration = {
        "batch_size": args.batch_size,
        "sequence_length": args.sequence_length,
        "q_heads": args.q_heads,
        "kv_heads": args.kv_heads,
        "axes_dims": list(args.axes_dims),
        "dtype": args.dtype,
        "eps": args.eps,
        "qk_norm": args.qk_norm,
        "weighted": args.weighted,
        "fast_math": args.fast_math,
        "incoming_pdl": args.incoming_pdl,
        "release_dependents": args.release_dependents,
        "warmup": args.warmup,
        "samples": args.samples,
        "cold_l2": args.cold_l2,
        "l2_flush_bytes": l2_bytes,
        "resolved_l2_flush_bytes": l2_bytes,
        "has_shipping_flashinfer_baseline": args.dtype in ("bf16", "fp16"),
        "dry_run": args.dry_run,
    }
    if args.dry_run:
        _emit(configuration, args.json_out)
        return 0
    require_sm120()
    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) not in ((12, 0), (12, 1)):
        parser.error("requires an assigned SM120 or SM121 device")
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[
        args.dtype
    ]
    axes_dims = tuple(args.axes_dims)
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    q = torch.randn(
        args.batch_size, args.sequence_length, args.q_heads, 128, generator=generator
    ).to(device=device, dtype=dtype)
    k = torch.randn(
        args.batch_size, args.sequence_length, args.kv_heads, 128, generator=generator
    ).to(device=device, dtype=dtype)
    q_weight = k_weight = None
    if args.weighted and args.qk_norm:
        q_weight = torch.randn(128, generator=generator).to(device=device, dtype=dtype)
        k_weight = torch.randn(128, generator=generator).to(device=device, dtype=dtype)
    pos_ids = torch.stack(
        [
            torch.randint(
                0,
                4096 + axis,
                (args.batch_size, args.sequence_length),
                generator=generator,
                dtype=torch.int32,
            )
            for axis in range(3)
        ],
        dim=-1,
    ).to(device)
    tables = _make_tables(axes_dims, device=device, seed=args.seed + 1)
    out_q, out_k = torch.empty_like(q), torch.empty_like(k)
    reference_q, reference_k = torch.empty_like(q), torch.empty_like(k)
    l2_flush = make_l2_flush_fn(args.cold_l2, args.l2_flush_bytes)

    rows = args.batch_size * args.sequence_length
    has_fi_shipping = dtype in (torch.bfloat16, torch.float16)
    fi_q = torch.empty_like(q) if has_fi_shipping else None
    fi_k = torch.empty_like(k) if has_fi_shipping else None
    fi_pre_q = torch.empty_like(q) if has_fi_shipping else None
    fi_pre_k = torch.empty_like(k) if has_fi_shipping else None
    fi_ones = (
        torch.ones(128, device=device, dtype=dtype)
        if (has_fi_shipping and args.qk_norm and q_weight is None)
        else None
    )
    fi_qw = q_weight if q_weight is not None else fi_ones
    fi_kw = k_weight if k_weight is not None else fi_ones
    pos_flat = pos_ids.reshape(rows, 3).long() if has_fi_shipping else None
    row_ids = (
        torch.arange(rows, device=device, dtype=torch.int64)
        if has_fi_shipping
        else None
    )
    cos_sin_buf = (
        torch.empty((rows, 128), device=device, dtype=torch.float32)
        if has_fi_shipping
        else None
    )
    cos_sin_prepacked = (
        torch.cat(
            [
                tables[0][pos_flat[:, 0]],
                tables[2][pos_flat[:, 1]],
                tables[4][pos_flat[:, 2]],
                tables[1][pos_flat[:, 0]],
                tables[3][pos_flat[:, 1]],
                tables[5][pos_flat[:, 2]],
            ],
            dim=-1,
        ).contiguous()
        if has_fi_shipping and pos_flat is not None
        else None
    )

    def unfused():
        _unfused(
            q,
            pos_ids,
            tables,
            weight=q_weight,
            qk_norm=args.qk_norm,
            eps=args.eps,
            out=reference_q,
        )
        _unfused(
            k,
            pos_ids,
            tables,
            weight=k_weight,
            qk_norm=args.qk_norm,
            eps=args.eps,
            out=reference_k,
        )

    def _run_fi_norm(dst_q: torch.Tensor, dst_k: torch.Tensor) -> None:
        if args.qk_norm:
            assert fi_qw is not None and fi_kw is not None
            fi_rmsnorm(
                q.view(rows, args.q_heads, 128),
                fi_qw,
                eps=args.eps,
                out=dst_q.view(rows, args.q_heads, 128),
                enable_pdl=True,
            )
            fi_rmsnorm(
                k.view(rows, args.kv_heads, 128),
                fi_kw,
                eps=args.eps,
                out=dst_k.view(rows, args.kv_heads, 128),
                enable_pdl=True,
            )
        else:
            dst_q.copy_(q)
            dst_k.copy_(k)

    def flashinfer_rmsnorm_gather_rope():
        assert (
            fi_q is not None
            and fi_k is not None
            and pos_flat is not None
            and row_ids is not None
            and cos_sin_buf is not None
        )
        _run_fi_norm(fi_q, fi_k)
        torch.cat(
            [
                tables[0][pos_flat[:, 0]],
                tables[2][pos_flat[:, 1]],
                tables[4][pos_flat[:, 2]],
                tables[1][pos_flat[:, 0]],
                tables[3][pos_flat[:, 1]],
                tables[5][pos_flat[:, 2]],
            ],
            dim=-1,
            out=cos_sin_buf,
        )
        fi_apply_rope_inplace(
            positions=row_ids,
            query=fi_q.view(rows, args.q_heads * 128),
            key=fi_k.view(rows, args.kv_heads * 128),
            head_size=128,
            cos_sin_cache=cos_sin_buf,
            is_neox=False,
        )

    def flashinfer_rmsnorm_rope_prepacked():
        assert (
            fi_pre_q is not None
            and fi_pre_k is not None
            and row_ids is not None
            and cos_sin_prepacked is not None
        )
        _run_fi_norm(fi_pre_q, fi_pre_k)
        fi_apply_rope_inplace(
            positions=row_ids,
            query=fi_pre_q.view(rows, args.q_heads * 128),
            key=fi_pre_k.view(rows, args.kv_heads * 128),
            head_size=128,
            cos_sin_cache=cos_sin_prepacked,
            is_neox=False,
        )

    def fused():
        fused_run(
            q,
            k,
            pos_ids,
            *tables,
            q_weight=q_weight,
            k_weight=k_weight,
            out_q=out_q,
            out_k=out_k,
            qk_norm=args.qk_norm,
            eps=args.eps,
            fast_math=args.fast_math,
            incoming_pdl=args.incoming_pdl,
            release_dependents=args.release_dependents,
        )

    # Compile and allocate every arm before graph capture or any frozen resolution scope.
    unfused()
    if has_fi_shipping:
        flashinfer_rmsnorm_gather_rope()
        flashinfer_rmsnorm_rope_prepacked()
    fused()
    torch.cuda.synchronize(device)
    tolerance = (
        0.025
        if dtype == torch.bfloat16
        else (0.008 if dtype == torch.float16 else 2e-5)
    )
    torch.testing.assert_close(out_q, reference_q, rtol=tolerance, atol=tolerance)
    torch.testing.assert_close(out_k, reference_k, rtol=tolerance, atol=tolerance)
    if has_fi_shipping:
        assert (
            fi_q is not None
            and fi_k is not None
            and fi_pre_q is not None
            and fi_pre_k is not None
        )
        fi_tol = 0.05 if dtype == torch.bfloat16 else 0.02
        torch.testing.assert_close(fi_q, reference_q, rtol=fi_tol, atol=fi_tol)
        torch.testing.assert_close(fi_k, reference_k, rtol=fi_tol, atol=fi_tol)
        torch.testing.assert_close(fi_pre_q, reference_q, rtol=fi_tol, atol=fi_tol)
        torch.testing.assert_close(fi_pre_k, reference_k, rtol=fi_tol, atol=fi_tol)
    arms: list[tuple[str, object]] = [("unfused_torch", unfused)]
    if has_fi_shipping:
        arms.append(("flashinfer_rmsnorm_gather_rope", flashinfer_rmsnorm_gather_rope))
        arms.append(
            ("flashinfer_rmsnorm_rope_prepacked", flashinfer_rmsnorm_rope_prepacked)
        )
    arms.append(("fused_b12x", fused))
    graphs = {}
    for name, operation in arms:
        for _ in range(args.warmup):
            operation()
        torch.cuda.synchronize(device)
        graphs[name] = capture_cuda_graph(operation, warmup=3)
    results = {}
    for name, graph in graphs.items():
        samples_us = _time_graph(graph, samples=args.samples, l2_flush=l2_flush)
        results[name] = {
            "median_us": statistics.median(samples_us),
            "min_us": min(samples_us),
            "samples_us": samples_us,
        }
    for graph in graphs.values():
        graph.reset()
    configuration.update(
        device_name=torch.cuda.get_device_name(device),
        device_ordinal=device.index,
        resolved_l2_flush_bytes=l2_bytes,
        timing="one CUDA graph replay between CUDA events; milliseconds converted once",
        baseline=(
            "shipping flashinfer.norm.rmsnorm (qk_rmsnorm_cute) + "
            "flashinfer.rope.apply_rope_with_cos_sin_cache_inplace (gathered & prepacked) "
            "plus eager Torch FP32 reference; note flashinfer.norm.fused_qk_rmsnorm_rope "
            "implements a distinct across-head [num_heads*head_dim] grid-derived contract"
        ),
    )
    _emit({"configuration": configuration, "results": results}, args.json_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
