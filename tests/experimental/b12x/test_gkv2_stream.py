# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU, packaging, SM120 compilation, PTX-contract, and dry-run tests for GKV2-STREAM."""

from __future__ import annotations

import fnmatch
import os
from pathlib import Path
import re
import subprocess
import sys
import tomllib

import pytest

from b12x import gkv2_stream

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_gkv2_stream_source_layout_and_lightweight_import() -> None:
    """Verify packaged sources exist, carry SPDX headers, and stay lightweight on import."""
    for name in (*gkv2_stream.GKV2_SOURCE_FILES, "README.md"):
        path = gkv2_stream.GKV2_STREAM_DIR / name
        assert path.is_file(), f"missing GKV2-STREAM file: {name}"
        text = path.read_text(encoding="utf-8")
        assert "SPDX-License-Identifier: Apache-2.0" in text
        assert "\u2014" not in text and "\u2013" not in text

    # Ensure importing b12x.gkv2_stream in a fresh interpreter does not import torch/cutlass.
    script = """
import sys
import b12x.gkv2_stream
heavy = [m for m in ("torch", "triton", "cutlass") if m in sys.modules]
assert not heavy, f"unexpected heavy imports: {heavy}"
"""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0


def test_gkv2_stream_pyproject_package_data() -> None:
    """Verify pyproject.toml wheel package-data includes all gkv2_stream native sources."""
    pyproject = tomllib.loads(
        (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )
    package_data = pyproject["tool"]["setuptools"]["package-data"]
    key = "flashinfer.experimental.b12x.gkv2_stream"
    assert key in package_data, f"missing {key!r} under [tool.setuptools.package-data]"
    patterns = package_data[key]
    for name in (*gkv2_stream.GKV2_SOURCE_FILES, "README.md"):
        assert any(fnmatch.fnmatch(name, pat) for pat in patterns), (
            f"{name!r} is not matched by pyproject.toml package-data patterns {patterns!r}"
        )


def test_gkv2_stream_find_nvcc_bare_name_and_arch_keyed_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify find_nvcc resolves bare names via PATH and run_bench keys cache on arch/stamp."""
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_nvcc = fake_bin / "my_nvcc"
    fake_nvcc.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_nvcc.chmod(0o755)

    monkeypatch.setenv("NVCC", "my_nvcc")
    monkeypatch.setenv("PATH", f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}")
    assert gkv2_stream.find_nvcc() == str(fake_nvcc)

    p120 = gkv2_stream._bench_binary_path(tmp_path, "sm_120")
    p121 = gkv2_stream._bench_binary_path(tmp_path, "sm_121")
    assert p120 != p121
    assert p120.name == "gkv2_bench_sm_120"
    assert p121.name == "gkv2_bench_sm_121"

    built_arches: list[str] = []

    def fake_build(
        out_dir: Path | str, *, arch: str = "sm_120", ptxas_verbose: bool = False
    ):
        built_arches.append(arch)
        binary = gkv2_stream._bench_binary_path(out_dir, arch)
        binary.write_text(f"#!/bin/sh\necho arch={arch}\n", encoding="utf-8")
        binary.chmod(0o755)
        binary.with_suffix(".stamp").write_text(
            gkv2_stream._bench_build_stamp(arch, str(fake_nvcc)), encoding="utf-8"
        )
        return binary, ""

    monkeypatch.setattr(gkv2_stream, "build_cuda_bench", fake_build)
    build_dir = tmp_path / "cache"
    build_dir.mkdir()

    r1 = gkv2_stream.run_bench(["--dry-run"], out_dir=build_dir, arch="sm_120")
    r2 = gkv2_stream.run_bench(["--dry-run"], out_dir=build_dir, arch="sm_120")
    r3 = gkv2_stream.run_bench(["--dry-run"], out_dir=build_dir, arch="sm_121")
    assert "arch=sm_120" in r1.stdout
    assert "arch=sm_120" in r2.stdout
    assert "arch=sm_121" in r3.stdout
    assert built_arches == ["sm_120", "sm_121"]

    # Mutating the cached stamp must trigger a rebuild even for the same arch.
    (build_dir / "gkv2_bench_sm_120.stamp").write_text("stale", encoding="utf-8")
    gkv2_stream.run_bench(["--dry-run"], out_dir=build_dir, arch="sm_120")
    assert built_arches == ["sm_120", "sm_121", "sm_120"]


def test_gkv2_stream_cpu_bijection_codec_and_gate_suite(tmp_path: Path) -> None:
    """Compile and run the full C++20 CPU bijection, codec, CRC32, and CopyEngineGate suite."""
    if gkv2_stream.find_cxx() is None:
        pytest.skip("C++20 compiler not available")
    proc = gkv2_stream.run_cpu_tests(out_dir=tmp_path)
    assert proc.returncode == 0
    assert "PASS" in proc.stdout or "passed" in proc.stdout.lower()


def test_gkv2_stream_sm120_nvcc_compile_zero_spills_ptx_and_dry_run(
    tmp_path: Path,
) -> None:
    """Compile gkv2_bench.cu for sm_120 (0 spills), verify PTX instructions, and run --dry-run."""
    nvcc = gkv2_stream.find_nvcc()
    if nvcc is None:
        pytest.skip("nvcc not available")

    binary, ptxas_log = gkv2_stream.build_cuda_bench(
        tmp_path, arch="sm_120", ptxas_verbose=True
    )
    assert binary.is_file()

    # Verify zero register spills across all 4 compiled SM120 __global__ kernels.
    spill_matches = re.findall(
        r"(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads", ptxas_log
    )
    assert len(spill_matches) == 4, (
        f"expected 4 __global__ kernel spill entries in SM120 ptxas log, "
        f"got {len(spill_matches)}:\n{ptxas_log}"
    )
    for stores, loads in spill_matches:
        assert int(stores) == 0 and int(loads) == 0, (
            f"unexpected register spills in SM120 ptxas log:\n{ptxas_log}"
        )

    # Verify critical SM120 write-through PCIe streaming & system-fence PTX instructions.
    cuobjdump = gkv2_stream.find_cuobjdump(nvcc)
    assert cuobjdump is not None, f"cuobjdump not found alongside nvcc ({nvcc})"
    dump = subprocess.run(
        [cuobjdump, "--dump-ptx", str(binary)],
        check=True,
        capture_output=True,
        text=True,
    )
    ptx = dump.stdout
    assert "st.global.wt.v4.u32" in ptx
    assert "ld.global.nc.v4.u32" in ptx
    assert "membar.sys" in ptx
    assert "nanosleep.u32" in ptx

    # Run --dry-run strictly with CUDA_VISIBLE_DEVICES="" (zero GPU touch).
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    dry = subprocess.run(
        [str(binary), "--dry-run"],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert "bf16" in dry.stdout.lower()
    assert "fp8" in dry.stdout.lower()
    assert "nvfp4" in dry.stdout.lower()

    # Verify --pace-ns values above kMaxPaceNs (200000 ns) are rejected explicitly.
    bad_pace = subprocess.run(
        [str(binary), "--dry-run", "--pace-ns", "200001"],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert bad_pace.returncode != 0
    assert "exceeds maximum" in bad_pace.stderr


def test_gkv2_stream_bench_wrapper_dry_run(tmp_path: Path) -> None:
    """Verify benchmarks/experimental/b12x/bench_gkv2_stream.py --dry-run runs cleanly on CPU."""
    if gkv2_stream.find_nvcc() is None:
        pytest.skip("nvcc not available")
    bench_script = REPO_ROOT / "benchmarks/experimental/b12x/bench_gkv2_stream.py"
    assert bench_script.is_file()
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [
            sys.executable,
            str(bench_script),
            "--build-dir",
            str(tmp_path),
            "--dry-run",
        ],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0
    assert "bf16" in proc.stdout.lower()
    assert (tmp_path / "gkv2_bench_sm_120").is_file()
