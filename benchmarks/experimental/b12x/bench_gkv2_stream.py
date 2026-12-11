#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 benchmark runner for GKV2-STREAM (8-SM Green Context SM-direct KV codec).

Builds the packaged SM120 CUDA binary from ``b12x.gkv2_stream`` into a build
directory keyed by target architecture and forwards arguments to ``gkv2_bench``.

Examples:
  CPU dry-run (no GPU):
    python benchmarks/experimental/b12x/bench_gkv2_stream.py --dry-run

  Single-GPU 8-SM Green Context proof + adversarial odd-tail + wire-exact parity:
    python benchmarks/experimental/b12x/bench_gkv2_stream.py \
      --mode single --gpus 0 --dtype all --slab-mb 64 --codec-sms 8 --iters 20

  4-GPU PCIe P2P contention harness (Node::Copy @ 100 Hz vs CopyEngineGate):
    python benchmarks/experimental/b12x/bench_gkv2_stream.py \
      --mode p2p-contention --gpus 0,1,2,3 --dtype all --slab-mb 64 \
      --codec-sms 8 --p2p-mb 4 --p2p-cadence-hz 100 --duration-sec 3.0 \
      --pace-ns 0,500,1500
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

from b12x.gkv2_stream import run_bench


def parse_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="Build and run GKV2-STREAM SM120 Green Context KV codec benchmark",
        add_help=True,
    )
    parser.add_argument(
        "--arch",
        default="sm_120",
        help="Target CUDA architecture for nvcc (default: sm_120)",
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=None,
        help="Optional persistent directory for the compiled gkv2_bench binary",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force recompilation even if a matching arch binary exists in --build-dir",
    )
    return parser.parse_known_args(argv)


def main(argv: list[str] | None = None) -> int:
    args, forwarded = parse_args(argv)
    if not forwarded:
        forwarded = ["--dry-run"]
    env = dict(os.environ)
    if "--dry-run" in forwarded:
        env["CUDA_VISIBLE_DEVICES"] = ""

    proc = run_bench(
        forwarded,
        out_dir=args.build_dir,
        arch=args.arch,
        rebuild=args.rebuild,
        env=env,
        capture_output=False,
        check=False,
    )
    return int(proc.returncode)


if __name__ == "__main__":
    sys.exit(main())
