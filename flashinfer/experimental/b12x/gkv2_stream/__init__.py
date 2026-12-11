# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GKV2-STREAM: SM120 8-SM Green Context SM-direct mapped-host lossless KV codec.

Packages the standalone CUDA C++/PTX SM120 kernel, 8-SM CUDA Green Context
partitioner, CPU bijection/codec/gate unit suite, and 1-GPU / 4-GPU PCIe P2P
contention harness without introducing any heavy runtime imports at module load.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Sequence

GKV2_STREAM_DIR = Path(__file__).resolve().parent
GKV2_SOURCE_FILES: tuple[str, ...] = (
    "gkv2_format.hpp",
    "gkv2_gate.hpp",
    "gkv2_green_ctx.hpp",
    "gkv2_kernels.cuh",
    "gkv2_cpu_test.cpp",
    "gkv2_bench.cu",
)


def _sanitize_arch(arch: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", arch.strip())
    if not safe:
        raise ValueError(f"invalid CUDA arch: {arch!r}")
    return safe


def _bench_binary_path(out_dir: Path | str, arch: str) -> Path:
    return Path(out_dir) / f"gkv2_bench_{_sanitize_arch(arch)}"


def _bench_build_stamp(arch: str, nvcc_path: str) -> str:
    hasher = hashlib.sha256()
    hasher.update(f"arch={arch}\nnvcc={nvcc_path}\n".encode("utf-8"))
    for name in GKV2_SOURCE_FILES:
        src = GKV2_STREAM_DIR / name
        hasher.update(name.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(src.read_bytes())
        hasher.update(b"\0")
    return hasher.hexdigest()


def find_cxx() -> str | None:
    """Return path to a C++20 compiler (g++ or clang++), or None if unavailable."""
    for cand in (os.environ.get("CXX"), "g++", "clang++"):
        if not cand:
            continue
        found = shutil.which(cand)
        if found:
            return found
    return None


def find_nvcc() -> str | None:
    """Return path to nvcc (checking NVCC env, PATH, and standard CUDA installs)."""
    candidates = (
        os.environ.get("NVCC"),
        "nvcc",
        "/opt/cuda/bin/nvcc",
        "/usr/local/cuda/bin/nvcc",
    )
    for cand in candidates:
        if not cand:
            continue
        found = shutil.which(cand)
        if found:
            return found
        if Path(cand).is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return None


def find_cuobjdump(nvcc_path: str | None = None) -> str | None:
    """Return path to cuobjdump matching nvcc if available."""
    if nvcc_path:
        sibling = Path(nvcc_path).parent / "cuobjdump"
        if sibling.is_file() and os.access(sibling, os.X_OK):
            return str(sibling)
    return shutil.which("cuobjdump")


def build_cpu_test(out_dir: Path | str) -> Path:
    """Compile gkv2_cpu_test into out_dir with strict -Wall -Wextra -Werror."""
    cxx = find_cxx()
    if cxx is None:
        raise FileNotFoundError("no C++20 compiler (g++ or clang++) found")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    binary = out_path / "gkv2_cpu_test"
    cmd = [
        cxx,
        "-O3",
        "-std=c++20",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-I",
        str(GKV2_STREAM_DIR),
        "-o",
        str(binary),
        str(GKV2_STREAM_DIR / "gkv2_cpu_test.cpp"),
        "-lpthread",
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return binary


def build_cuda_bench(
    out_dir: Path | str,
    *,
    arch: str = "sm_120",
    ptxas_verbose: bool = False,
) -> tuple[Path, str]:
    """Compile gkv2_bench.cu into out_dir keyed by arch and return (binary_path, stderr_output)."""
    nvcc = find_nvcc()
    if nvcc is None:
        raise FileNotFoundError("nvcc not found")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    binary = _bench_binary_path(out_path, arch)
    cmd = [
        nvcc,
        "-O3",
        "-std=c++20",
        f"-arch={arch}",
        "--expt-relaxed-constexpr",
        "-Xcompiler",
        "-Wall,-Wextra,-Wno-unused-function",
        "-lineinfo",
        "-I",
        str(GKV2_STREAM_DIR),
    ]
    if ptxas_verbose:
        cmd.append("--ptxas-options=-v")
    cmd.extend(
        [
            "-o",
            str(binary),
            str(GKV2_STREAM_DIR / "gkv2_bench.cu"),
            "-lcuda",
            "-lpthread",
        ]
    )
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    stamp_path = binary.with_suffix(".stamp")
    stamp_path.write_text(_bench_build_stamp(arch, nvcc), encoding="utf-8")
    return binary, proc.stderr


def run_cpu_tests(
    out_dir: Path | str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Build and run gkv2_cpu_test strictly without touching GPUs."""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    cm = (
        contextlib.nullcontext(str(out_dir))
        if out_dir is not None
        else tempfile.TemporaryDirectory(prefix="gkv2_cpu_")
    )
    with cm as work_dir:
        binary = build_cpu_test(work_dir)
        return subprocess.run(
            [str(binary)], check=True, capture_output=True, text=True, env=env
        )


def run_bench(
    bench_args: Sequence[str],
    *,
    out_dir: Path | str | None = None,
    arch: str = "sm_120",
    rebuild: bool = False,
    env: dict[str, str] | None = None,
    capture_output: bool = True,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Build (if needed, keyed by arch and source digest) and execute gkv2_bench."""
    cm = (
        contextlib.nullcontext(str(out_dir))
        if out_dir is not None
        else tempfile.TemporaryDirectory(prefix="gkv2_bench_")
    )
    with cm as work_dir:
        binary = _bench_binary_path(work_dir, arch)
        stamp_path = binary.with_suffix(".stamp")
        nvcc = find_nvcc()
        expected_stamp = _bench_build_stamp(arch, nvcc) if nvcc is not None else None
        cached_ok = (
            not rebuild
            and binary.is_file()
            and stamp_path.is_file()
            and expected_stamp is not None
            and stamp_path.read_text(encoding="utf-8").strip() == expected_stamp
        )
        if not cached_ok:
            binary, _ = build_cuda_bench(work_dir, arch=arch)
        return subprocess.run(
            [str(binary), *bench_args],
            check=check,
            capture_output=capture_output,
            text=True,
            env=env,
        )


__all__ = [
    "GKV2_SOURCE_FILES",
    "GKV2_STREAM_DIR",
    "build_cpu_test",
    "build_cuda_bench",
    "find_cuobjdump",
    "find_cxx",
    "find_nvcc",
    "run_bench",
    "run_cpu_tests",
]
