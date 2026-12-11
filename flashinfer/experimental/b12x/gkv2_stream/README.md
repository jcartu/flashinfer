<!--
SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
SPDX-License-Identifier: Apache-2.0
-->

# GKV2-STREAM (Experimental SM120 8-SM Green Context KV Codec)

## Status and Scope

`b12x.gkv2_stream` is an experimental, standalone SM120 CUDA C++/PTX lossless KV-cache
streaming codec and contention benchmark. Nothing in core `flashinfer` or `b12x` serving
paths imports this module today.

- **Hardware validation:** Validated on SM120 (`sm_120`, Blackwell RTX PRO 6000) only;
  SM121 (`sm_121`) has not yet been hardware-validated.
- **Build entry point:** `b12x.gkv2_stream` Python helpers (`build_cpu_test`,
  `build_cuda_bench`, `run_cpu_tests`, `run_bench`) and
  `benchmarks/experimental/b12x/bench_gkv2_stream.py` are the single source of truth
  for building and running the CPU suite and CUDA benchmark.

## Known Limitations and Caveats

- **Emulated copy-gate baseline:** Baseline A in the 4-GPU contention harness uses
  `SimpleCopyEngineGate` (`gkv2_gate.hpp`), a host-side wave emulation of external
  copy-engine gating rather than a live production serving runtime.
- **Concurrent PCIe P2P latency tradeoff:** Under simultaneous 4-GPU PCIe P2P traffic,
  even zero-Copy-Engine SM streaming shares PCIe root-complex bandwidth with peer transfers
  and increases concurrent P2P p50 latency relative to an idle bus; use `--pace-ns`
  (bounded to `<= 200000` ns) to trade codec throughput against peer latency.
- **Watchdog polling granularity:** `wait_event_watchdog` yields for 64 polls and then
  sleeps 50 us per poll inside timed loops, making reported single-slab throughput a
  conservative lower bound (within ~1.5% on multi-millisecond slabs).
- **Serving integration prerequisite:** Before integrating `gkv2_green_ctx.hpp` into live
  `b12x` serving, reconcile its standalone `cuDevSmResourceSplit` partitioning and
  process-wide `cuDevicePrimaryCtxRetain` / `cuCtxSetCurrent` handling with
  `b12x._lib.utils.device.{get_active_sm_count,effective_cooperative_sms}`.
