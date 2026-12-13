# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

"""Check how the native IPC slab scales, without a CUDA toolkit or peer GPUs."""

from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.cpu_only
def test_allreduce_scratch_cost_per_payload(tmp_path):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("requires a host C++ compiler")

    # The constants and host layout helpers are plain C++ surrounded by CUDA
    # kernels. Compile them verbatim; exercise the same sizing and pointer
    # arithmetic used by pcie_ipc_workspace_size and pcie_ipc_init.
    root = Path(__file__).resolve().parents[3]
    header = (root / "include/flashinfer/comm/pcie_ipc_all_reduce.cuh").read_text()
    constants = header.index("constexpr int kMaxWorldSize")
    layout = header.index("struct WorkspaceLayout")
    source = (
        "#include <cstddef>\n#include <cstdint>\n#include <cstdio>\n"
        + header[constants : header.index("template <", constants)]
        + header[layout : header.index("template <", layout)]
        + r"""
int main() {
  for (int n = 2; n <= 8; n *= 2) {
    constexpr int64_t elems = 8192 * 6144;
    const auto growth = workspace_size(n, elems, 2, 128) - workspace_size(n, elems / 2, 2, 128);
    // An odd number of packs exercises the padding at the region boundaries.
    const auto slab = compute_workspace_layout(n, 17 * 8, 2, 7);
    auto* storage = new char[n * slab.total_bytes];
    int64_t ptrs[kMaxWorldSize]{};
    for (int i = 0; i < n; ++i) ptrs[i] = reinterpret_cast<int64_t>(storage + i * slab.total_bytes);
    for (int r = 0; r < n; ++r) {
      const auto views = make_peer_views(ptrs, n, r, slab);
      const auto end = ptrs[r] + slab.total_bytes;
      const auto counters = reinterpret_cast<uint64_t>(views.ce_send_counters);
      if (counters != views.ce_flags[r] + slab.ce_flag_bytes ||
          counters + slab.ce_counter_bytes != views.ce_scratch[r] ||
          views.ce_scratch[r] + slab.ce_scratch_bytes != end) return 1;
      for (int i = 0; i < n; ++i) {
        const auto first = ptrs[i] + slab.signal_bytes;
        const auto bank = 2 * n * slab.max_payload_bytes;
        if (views.block[i] < first || views.block[i] + bank != views.ce_flags[i]) return 2;
        if (n == 8 && (views.pack[i] != first || views.pack[i] + bank != views.block[i])) return 3;
      }
    }
    delete[] storage;
    std::printf("%d %lld\n", n, static_cast<long long>(growth));
  }
}
"""
    )
    probe = tmp_path / "ipc_layout"
    subprocess.run(
        [compiler, "-std=c++17", "-x", "c++", "-", "-o", probe],
        input=source,
        text=True,
        check=True,
    )
    result = subprocess.run([probe], capture_output=True, text=True, check=True)
    measured = dict(
        tuple(map(int, line.split())) for line in result.stdout.splitlines()
    )
    # 48 MiB more capacity, with fixed signal/flag overhead subtracted out.
    # Each SM bank is double buffered; only TP8 also needs a raw barrier bank.
    # The base copy-engine ring adds 2*(n-1) shards of 1/n payload each.
    delta = 48 * 1024**2
    assert measured == {
        n: (2 if n == 8 else 1) * 2 * n * delta + 2 * (n - 1) * (delta // n)
        for n in (2, 4, 8)
    }
