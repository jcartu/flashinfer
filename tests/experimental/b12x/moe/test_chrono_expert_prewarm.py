# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract/AST/PTX/bounds tests and SM120 GPU parity/fault-safety tests for CHRONO-EXPERT."""

from __future__ import annotations

import ast
import inspect
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from b12x.moe import persistent
from b12x.moe._shared.kernels import w4a8_persistent_ffn, w4a8_persistent_layer
from b12x.moe._shared.kernels.persistent_layer import _chrono_prefetch
from b12x.moe._shared.kernels.persistent_layer._chrono_prefetch import (
    CHRONO_DEFAULT_L2_BUDGET_BYTES,
    CHRONO_DEFAULT_TMA_CHUNK_BYTES,
    CHRONO_EVICT_LAST_LINE_BYTES,
    CHRONO_MAX_GRID_CTAS,
    CHRONO_MAX_L2_BUDGET_BYTES,
    CHRONO_MAX_TMA_CHUNK_BYTES,
    compute_chrono_prewarm_plan,
    launch_chrono_expert_l2_prewarm,
    w4a8_expert_w13_stride_bytes,
)
from b12x.moe._shared.kernels.persistent_layer._layout import attach_compiled_meta


def _is_sm120_cuda() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability(0) >= (12, 0)


def test_w4a8_expert_w13_stride_math() -> None:
    # TP4: intermediate=576, hidden=5120 -> 2.8125 MiB per expert (16.875 MiB for 6 experts).
    tp4_stride = w4a8_expert_w13_stride_bytes(576, 5120)
    assert tp4_stride == 2_949_120
    assert tp4_stride % 128 == 0
    assert 6 * tp4_stride < CHRONO_DEFAULT_L2_BUDGET_BYTES
    # TP3: intermediate=768, hidden=5120 -> 3.75 MiB per expert (22.5 MiB for 6 experts).
    tp3_stride = w4a8_expert_w13_stride_bytes(768, 5120)
    assert tp3_stride == 3_932_160
    assert tp3_stride % 128 == 0
    assert 6 * tp3_stride < CHRONO_DEFAULT_L2_BUDGET_BYTES


@pytest.mark.parametrize("mode", ["tma_bulk", "evict_last"])
@pytest.mark.parametrize("max_predicted", [0, 1, 6, 12, 32, 64])
def test_chrono_prewarm_plan_strictly_respects_l2_budget(
    mode: str,
    max_predicted: int,
) -> None:
    stride = w4a8_expert_w13_stride_bytes(576, 5120)
    plan = compute_chrono_prewarm_plan(
        num_experts=384,
        expert_stride_bytes=stride,
        max_predicted_experts=max_predicted,
        l2_budget_bytes=CHRONO_DEFAULT_L2_BUDGET_BYTES,
        mode=mode,
    )
    assert plan.total_prefetch_bytes <= CHRONO_DEFAULT_L2_BUDGET_BYTES
    if max_predicted == 0:
        assert plan.effective_experts == 0
        assert plan.total_chunks == 0
    else:
        assert 1 <= plan.effective_experts <= min(max_predicted, 384)
        assert plan.chunks_per_expert > 0
        assert plan.total_chunks == plan.effective_experts * plan.chunks_per_expert
        expected_chunk = (
            CHRONO_DEFAULT_TMA_CHUNK_BYTES
            if mode == "tma_bulk"
            else CHRONO_EVICT_LAST_LINE_BYTES
        )
        assert plan.chunk_bytes == expected_chunk


def test_chrono_prewarm_plan_clamps_single_oversized_expert_to_budget() -> None:
    stride = 8 << 20  # 8 MiB
    budget = 1 << 20  # 1 MiB
    plan = compute_chrono_prewarm_plan(
        num_experts=16,
        expert_stride_bytes=stride,
        max_predicted_experts=6,
        l2_budget_bytes=budget,
        mode="tma_bulk",
    )
    assert plan.effective_experts == 1
    assert plan.total_prefetch_bytes == budget


def test_chrono_plan_caps_effective_experts_at_num_experts() -> None:
    # Host plan and device chrono_compute_device_geometry must agree when predicted > num_experts.
    plan = compute_chrono_prewarm_plan(
        num_experts=1,
        expert_stride_bytes=4096,
        max_predicted_experts=2,
        l2_budget_bytes=8192,
        mode="tma_bulk",
    )
    assert plan.effective_experts == 1
    assert plan.chunks_per_expert == 1
    assert plan.total_chunks == 1
    assert plan.total_prefetch_bytes == 4096


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_experts": 0, "expert_stride_bytes": 256, "max_predicted_experts": 4},
        {"num_experts": 8, "expert_stride_bytes": 20, "max_predicted_experts": 4},
        {"num_experts": 8, "expert_stride_bytes": 256, "max_predicted_experts": -1},
        {
            "num_experts": 8,
            "expert_stride_bytes": 256,
            "max_predicted_experts": 4,
            "l2_budget_bytes": 0,
        },
        {
            "num_experts": 8,
            "expert_stride_bytes": 256,
            "max_predicted_experts": 4,
            "l2_budget_bytes": CHRONO_MAX_L2_BUDGET_BYTES + 1,
        },
        {
            "num_experts": 8,
            "expert_stride_bytes": 256,
            "max_predicted_experts": 4,
            "mode": "bad_mode",
        },
        {
            "num_experts": 8,
            "expert_stride_bytes": 256,
            "max_predicted_experts": 4,
            "tma_chunk_bytes": 12,
        },
        {
            "num_experts": 8,
            "expert_stride_bytes": 256,
            "max_predicted_experts": 4,
            "tma_chunk_bytes": CHRONO_MAX_TMA_CHUNK_BYTES + 16,
        },
        # evict_last requires 128-byte aligned expert_stride_bytes.
        {
            "num_experts": 8,
            "expert_stride_bytes": 48,
            "max_predicted_experts": 4,
            "mode": "evict_last",
        },
    ],
)
def test_chrono_prewarm_plan_rejects_invalid_inputs(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        compute_chrono_prewarm_plan(**kwargs)


def test_chrono_rejects_unsafe_grid_and_chunk_overflow() -> None:
    w13_cpu = torch.zeros((4, 256), dtype=torch.uint8)
    ids_cpu = torch.tensor([0, 1], dtype=torch.int32)
    # grid_x = 1 << 24 would wrap 32-bit stride_lines; must fail closed on host.
    with pytest.raises(ValueError, match="grid_x"):
        launch_chrono_expert_l2_prewarm(
            w13_cpu, ids_cpu, mode="evict_last", grid_x=1 << 24
        )
    with pytest.raises(ValueError, match="grid_x"):
        launch_chrono_expert_l2_prewarm(
            w13_cpu, ids_cpu, grid_x=CHRONO_MAX_GRID_CTAS + 1
        )
    with pytest.raises(ValueError, match="tma_chunk_bytes"):
        launch_chrono_expert_l2_prewarm(w13_cpu, ids_cpu, tma_chunk_bytes=1 << 32)


def test_chrono_prefetch_one_chunk_call_arity_ast() -> None:
    """Every call site to chrono_prefetch_one_chunk must pass all 8 positional args."""
    src = Path(_chrono_prefetch.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    calls: list[ast.Call] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "chrono_prefetch_one_chunk"
        ):
            calls.append(node)
    # 2 in bubble_drain + 3 in poll_and_reduce (ws 2/3/4) + 1 in poll_s1 + 4 in standalone kernel = 10
    assert len(calls) >= 10, f"expected >= 10 call sites, found {len(calls)}"
    for call in calls:
        assert len(call.args) == 8, (
            f"line {call.lineno}: chrono_prefetch_one_chunk expects 8 positional args, got {len(call.args)}"
        )
        kw_names = {kw.arg for kw in call.keywords}
        assert {"use_tma_bulk", "chunk_bytes"}.issubset(kw_names)


def test_chrono_ptx_intrinsics_and_bounds_safety_contracts() -> None:
    src = Path(_chrono_prefetch.__file__).read_text(encoding="utf-8")
    assert "cp.async.bulk.prefetch.L2.global [$0], $1;" in src
    assert "prefetch.global.L2::256B" not in src
    assert "prefetch_global_l2_evict_last" in src
    assert "eid >= Int32(0) and eid < next_num_experts" in src
    assert "ld_relaxed_gpu_u32(xf_done_ptr) < target_done" in src
    assert "ld_relaxed_gpu_u32(flag_base) >= target_done" in src
    assert "chrono_compute_device_geometry" in src
    # Single-issuer active polling + Int64 cursor arithmetic (zero 32-bit wrap).
    assert "if tid == Int32(0):" in src
    assert "Int64(grid_ctas) * Int64(self._threads)" in src
    assert "Int64(active_xf_chunks) + Int64(bid - start_bid)" in src

    ffn_src = Path(w4a8_persistent_ffn.__file__).read_text(encoding="utf-8")
    assert "push_v2_poll_and_reduce_v4_chrono" in ffn_src
    assert "push_v2_poll_s1_v4_chrono" in ffn_src
    assert "chrono_prefetch_bubble_drain" in ffn_src
    assert "s0, s1, s2, s3, c_cur = push_v2_poll_s1_v4_chrono(" in ffn_src
    assert "prefetch_stride=Int64(self.grid_ctas)" in ffn_src
    ffn_ver = re.search(r'"moe\.w4a8\.persistent_ffn",\s*(\d+),\s*key', ffn_src)
    assert ffn_ver is not None and int(ffn_ver.group(1)) >= 35
    assert "bool(chrono_prewarm)" in ffn_src and "str(chrono_prefetch_mode)" in ffn_src

    layer_src = Path(w4a8_persistent_layer.__file__).read_text(encoding="utf-8")
    layer_ver = re.search(r'"moe\.w4a8\.persistent_layer",\s*(\d+),\s*key', layer_src)
    assert layer_ver is not None and int(layer_ver.group(1)) >= 37
    assert (
        "bool(chrono_prewarm)" in layer_src and "str(chrono_prefetch_mode)" in layer_src
    )
    assert "with torch.cuda.device(combined_out.device):" in layer_src


def test_chrono_public_exports_and_signatures() -> None:
    for name in (
        "CHRONO_DEFAULT_L2_BUDGET_BYTES",
        "CHRONO_PREFETCH_MODES",
        "ChronoPrewarmPlan",
        "compile_chrono_expert_l2_prewarm",
        "compute_chrono_prewarm_plan",
        "launch_chrono_expert_l2_prewarm",
        "w4a8_expert_w13_stride_bytes",
    ):
        assert hasattr(persistent, name), f"missing persistent export {name}"

    for fn in (
        persistent.compile_w4a8_persistent_ffn,
        persistent.compile_w4a8_persistent_layer,
    ):
        sig = inspect.signature(fn)
        assert "chrono_prewarm" in sig.parameters
        assert sig.parameters["chrono_prewarm"].default is False
        assert "chrono_prefetch_mode" in sig.parameters
        assert sig.parameters["chrono_prefetch_mode"].default == "tma_bulk"

    for fn in (
        persistent.launch_w4a8_persistent_ffn,
        persistent.launch_w4a8_persistent_layer,
    ):
        sig = inspect.signature(fn)
        assert "chrono_next_w13_rp" in sig.parameters
        assert sig.parameters["chrono_next_w13_rp"].default is None
        assert "chrono_next_expert_ids" in sig.parameters
        assert sig.parameters["chrono_next_expert_ids"].default is None
        assert "chrono_num_predicted" in sig.parameters
        assert "chrono_prefetch_mode" in sig.parameters


def test_ptxas_assembles_sm120_chrono_prefetch_instructions() -> None:
    ptxas = shutil.which("ptxas") or "/opt/cuda/bin/ptxas"
    if not Path(ptxas).is_file():
        pytest.skip("ptxas not installed on host")
    ptx = """
.version 8.7
.target sm_120
.address_size 64
.visible .entry chrono_probe(.param .u64 p, .param .u32 n) {
    .reg .u64 %rd<2>;
    .reg .u32 %r<2>;
    ld.param.u64 %rd1, [p];
    ld.param.u32 %r1, [n];
    cp.async.bulk.prefetch.L2.global [%rd1], %r1;
    prefetch.global.L2::evict_last [%rd1];
    ret;
}
"""
    with tempfile.TemporaryDirectory() as tmp:
        ptx_path = Path(tmp) / "probe.ptx"
        cubin_path = Path(tmp) / "probe.cubin"
        ptx_path.write_text(ptx, encoding="utf-8")
        proc = subprocess.run(
            [ptxas, "--gpu-name=sm_120", "-o", str(cubin_path), str(ptx_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"ptxas sm_120 failed: {proc.stderr}"


def test_chrono_compiled_meta_validation_standalone_and_fused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compiled handles must validate specialization metadata in both enabled and disabled directions."""

    class _FakeCudaTensor:
        def __init__(
            self, shape: tuple[int, ...], dtype: torch.dtype, ptr: int
        ) -> None:
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype
            self._ptr = ptr
            self.device = torch.device("cuda", 0)
            self.is_cuda = True

        def is_contiguous(self) -> bool:
            return True

        def data_ptr(self) -> int:
            return self._ptr

        def numel(self) -> int:
            n = 1
            for d in self.shape:
                n *= d
            return n

        def element_size(self) -> int:
            return 1 if self.dtype == torch.uint8 else 4

    w13 = _FakeCudaTensor((8, 4096), torch.uint8, 0x10000)
    ids = _FakeCudaTensor((4,), torch.int32, 0x20000)
    fake_prog = SimpleNamespace()
    attach_compiled_meta(
        fake_prog,
        "chrono_expert_l2_prewarm",
        {
            "device_index": 0,
            "mode": "tma_bulk",
            "l2_budget_bytes": CHRONO_DEFAULT_L2_BUDGET_BYTES,
            "tma_chunk_bytes": CHRONO_DEFAULT_TMA_CHUNK_BYTES,
            "has_done_flag": True,
            "threads": 256,
        },
    )
    # Passing a has_done_flag=True handle without a done_flag must fail closed!
    with pytest.raises(ValueError, match="has_done_flag"):
        launch_chrono_expert_l2_prewarm(
            w13,  # type: ignore[arg-type]
            ids,  # type: ignore[arg-type]
            compiled=fake_prog,
        )
    # Passing a mismatched mode handle must fail closed!
    with pytest.raises(ValueError, match="mode"):
        launch_chrono_expert_l2_prewarm(
            w13,  # type: ignore[arg-type]
            ids,  # type: ignore[arg-type]
            mode="evict_last",
            done_flag=ids,  # type: ignore[arg-type]
            compiled=fake_prog,
        )
    # Passing a mismatched threads handle must fail closed!
    with pytest.raises(ValueError, match="threads"):
        launch_chrono_expert_l2_prewarm(
            w13,  # type: ignore[arg-type]
            ids,  # type: ignore[arg-type]
            threads=128,
            done_flag=ids,  # type: ignore[arg-type]
            compiled=fake_prog,
        )

    # Verify both FFN and Layer launchers validate chrono_prewarm=False unconditionally.
    ffn_src = Path(w4a8_persistent_ffn.__file__).read_text(encoding="utf-8")
    assert 'expected_meta["chrono_prewarm"] = bool(chrono_enabled)' in ffn_src
    layer_src = Path(w4a8_persistent_layer.__file__).read_text(encoding="utf-8")
    assert 'expected_meta["chrono_prewarm"] = bool(chrono_enabled)' in layer_src


def test_launch_chrono_prewarm_rejects_partial_or_cpu_inputs() -> None:
    w13_cpu = torch.zeros((4, 256), dtype=torch.uint8)
    ids_cpu = torch.tensor([0, 1], dtype=torch.int32)
    with pytest.raises(ValueError, match="contiguous CUDA tensor"):
        launch_chrono_expert_l2_prewarm(w13_cpu, ids_cpu)

    # Partial chrono arguments in launch_w4a8_persistent_ffn must fail closed.
    dummy_u8 = torch.zeros((16,), dtype=torch.uint8)
    ws_ffn = torch.zeros(
        (persistent.persistent_ffn_workspace_nbytes(768, 8),), dtype=torch.uint8
    )
    with pytest.raises(
        ValueError, match="chrono_next_w13_rp and chrono_next_expert_ids"
    ):
        persistent.launch_w4a8_persistent_ffn(
            y_norm=torch.zeros((1, 5120), dtype=torch.bfloat16),
            w_router=torch.zeros((384, 5120), dtype=torch.bfloat16),
            correction_bias=dummy_u8,
            w13_rp=dummy_u8,
            w13_sfb=dummy_u8,
            w2_rp=dummy_u8,
            w2_sfb=dummy_u8,
            sh_gu_vals=torch.zeros((1536, 5120), dtype=torch.uint8),
            sh_gu_scale_mma=dummy_u8,
            sh_dn_vals=torch.zeros((5120, 768), dtype=torch.uint8),
            sh_dn_scale_mma=dummy_u8,
            workspace=ws_ffn,
            out=torch.zeros((1, 5120), dtype=torch.bfloat16),
            top_k=6,
            routed_scaling_factor=1.0,
            max_rows=8,
            chrono_next_w13_rp=dummy_u8,
        )


@pytest.mark.skipif(not _is_sm120_cuda(), reason="requires SM120 CUDA GPU")
@pytest.mark.parametrize("mode", ["tma_bulk", "evict_last"])
def test_chrono_expert_l2_prewarm_gpu_oob_safe_and_graph_replay(mode: str) -> None:
    """Verify standalone L2 pre-warm handles OOB/negative/INT_MAX IDs, partial chunks, & graphs."""
    device = torch.device("cuda", 0)
    num_experts = 16
    # Use a stride that exercises a partial final 4 KiB TMA chunk (+256 bytes) while staying 128B aligned.
    stride = w4a8_expert_w13_stride_bytes(576, 5120) + 256
    backing = torch.empty(
        (num_experts * stride + 256,), dtype=torch.uint8, device=device
    )
    # Offset view starting at +128 bytes to exercise non-zero view offsets.
    w13_rp = backing[128 : 128 + num_experts * stride].view(num_experts, stride)
    # Include first valid ID (0), last valid ID (15), sentinel -1, num_experts (16), INT32_MAX.
    ids = torch.tensor(
        [0, -1, 5, 16, 2147483647, -999, 15, 3], dtype=torch.int32, device=device
    )
    done_flag = torch.zeros((1,), dtype=torch.int32, device=device)

    plan = launch_chrono_expert_l2_prewarm(
        w13_rp, ids, mode=mode, done_flag=done_flag, target_done=1
    )
    torch.cuda.synchronize()
    assert plan.effective_experts == 8
    assert plan.total_prefetch_bytes <= CHRONO_DEFAULT_L2_BUDGET_BYTES

    # Early-exit path when done_flag >= target_done.
    done_flag.fill_(1)
    launch_chrono_expert_l2_prewarm(
        w13_rp, ids, mode=mode, done_flag=done_flag, target_done=1
    )
    torch.cuda.synchronize()

    # Precompile before CUDA Graph capture & replay (10 iterations).
    done_flag.zero_()
    prog = _chrono_prefetch.compile_chrono_expert_l2_prewarm(
        device=device, mode=mode, has_done_flag=True
    )
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        launch_chrono_expert_l2_prewarm(
            w13_rp, ids, mode=mode, done_flag=done_flag, target_done=1, compiled=prog
        )
    for _ in range(10):
        graph.replay()
    torch.cuda.synchronize()


@pytest.mark.skipif(not _is_sm120_cuda(), reason="requires SM120 CUDA GPU")
@pytest.mark.parametrize("mode", ["tma_bulk", "evict_last"])
def test_w4a8_persistent_ffn_chrono_bit_exact_parity_gpu(mode: str) -> None:
    """Compile & run real W4A8PersistentFFNMegakernel at world_size=1 to verify CHRONO compile/meta plumbing (active prefetch runs in TP>1 tests)."""
    device = torch.device("cuda", 0)
    num_experts = 128
    top_k = 3
    hidden = persistent.PERSISTENT_FFN_HIDDEN
    inter = 576
    max_rows = 8
    m_tokens = 4

    g = torch.Generator(device="cpu").manual_seed(42)
    y_norm = (
        (torch.randn((m_tokens, hidden), generator=g) * 0.25)
        .to(torch.bfloat16)
        .to(device)
    )
    w_router = (
        (torch.randn((num_experts, hidden), generator=g) * 0.1)
        .to(torch.bfloat16)
        .to(device)
    )
    correction_bias = torch.zeros((num_experts,), dtype=torch.float32, device=device)

    w13_stride = w4a8_expert_w13_stride_bytes(inter, hidden)
    w13_rp = torch.randint(
        0, 255, (num_experts, w13_stride), dtype=torch.uint8, device=device
    )
    w13_sfb = torch.full(
        (num_experts, 2 * inter * (hidden // 32)), 127, dtype=torch.uint8, device=device
    )
    w2_rp = torch.randint(
        0, 255, (num_experts, hidden * (inter // 2)), dtype=torch.uint8, device=device
    )
    w2_sfb = torch.full(
        (num_experts, hidden * (inter // 32)), 127, dtype=torch.uint8, device=device
    )
    sh_gu_vals = torch.zeros(
        (2 * inter, hidden), dtype=torch.float8_e4m3fn, device=device
    )
    sh_gu_scale_mma = torch.full(
        ((2 * inter // 128 + 1) * (hidden // 128) * 512,),
        127,
        dtype=torch.uint8,
        device=device,
    )
    sh_dn_vals = torch.zeros((hidden, inter), dtype=torch.float8_e4m3fn, device=device)
    sh_dn_scale_mma = torch.full(
        ((hidden // 128) * ((inter + 127) // 128) * 512,),
        127,
        dtype=torch.uint8,
        device=device,
    )
    ws = torch.zeros(
        (persistent.persistent_ffn_workspace_nbytes(inter, max_rows),),
        dtype=torch.uint8,
        device=device,
    )
    out_base = torch.empty((m_tokens, hidden), dtype=torch.bfloat16, device=device)
    out_chrono = torch.empty((m_tokens, hidden), dtype=torch.bfloat16, device=device)
    next_w13_rp = torch.randint(
        0, 255, (num_experts, w13_stride), dtype=torch.uint8, device=device
    )
    next_ids = torch.tensor([0, 3, -1, 127, 999, 7], dtype=torch.int32, device=device)

    compiled_base = persistent.compile_w4a8_persistent_ffn(
        device,
        num_experts=num_experts,
        top_k=top_k,
        hidden=hidden,
        intermediate=inter,
        max_rows=max_rows,
        ctas_per_sm=2,
        chrono_prewarm=False,
    )
    compiled_chrono = persistent.compile_w4a8_persistent_ffn(
        device,
        num_experts=num_experts,
        top_k=top_k,
        hidden=hidden,
        intermediate=inter,
        max_rows=max_rows,
        ctas_per_sm=2,
        chrono_prewarm=True,
        chrono_prefetch_mode=mode,
    )
    # Cross-handle validation: passing CHRONO handle to disabled call must fail closed.
    with pytest.raises(ValueError, match="chrono_prewarm"):
        persistent.launch_w4a8_persistent_ffn(
            y_norm=y_norm,
            w_router=w_router,
            correction_bias=correction_bias,
            w13_rp=w13_rp,
            w13_sfb=w13_sfb,
            w2_rp=w2_rp,
            w2_sfb=w2_sfb,
            sh_gu_vals=sh_gu_vals,
            sh_gu_scale_mma=sh_gu_scale_mma,
            sh_dn_vals=sh_dn_vals,
            sh_dn_scale_mma=sh_dn_scale_mma,
            workspace=ws,
            out=out_base,
            top_k=top_k,
            routed_scaling_factor=1.0,
            intermediate=inter,
            max_rows=max_rows,
            ctas_per_sm=2,
            compiled=compiled_chrono,
        )

    persistent.launch_w4a8_persistent_ffn(
        y_norm=y_norm,
        w_router=w_router,
        correction_bias=correction_bias,
        w13_rp=w13_rp,
        w13_sfb=w13_sfb,
        w2_rp=w2_rp,
        w2_sfb=w2_sfb,
        sh_gu_vals=sh_gu_vals,
        sh_gu_scale_mma=sh_gu_scale_mma,
        sh_dn_vals=sh_dn_vals,
        sh_dn_scale_mma=sh_dn_scale_mma,
        workspace=ws,
        out=out_base,
        top_k=top_k,
        routed_scaling_factor=1.0,
        intermediate=inter,
        max_rows=max_rows,
        ctas_per_sm=2,
        compiled=compiled_base,
    )
    persistent.launch_w4a8_persistent_ffn(
        y_norm=y_norm,
        w_router=w_router,
        correction_bias=correction_bias,
        w13_rp=w13_rp,
        w13_sfb=w13_sfb,
        w2_rp=w2_rp,
        w2_sfb=w2_sfb,
        sh_gu_vals=sh_gu_vals,
        sh_gu_scale_mma=sh_gu_scale_mma,
        sh_dn_vals=sh_dn_vals,
        sh_dn_scale_mma=sh_dn_scale_mma,
        workspace=ws,
        out=out_chrono,
        top_k=top_k,
        routed_scaling_factor=1.0,
        intermediate=inter,
        max_rows=max_rows,
        ctas_per_sm=2,
        chrono_next_w13_rp=next_w13_rp,
        chrono_next_expert_ids=next_ids,
        chrono_prefetch_mode=mode,
        compiled=compiled_chrono,
    )
    torch.cuda.synchronize()
    assert torch.equal(out_chrono, out_base), (
        f"CHRONO {mode} output differed from baseline"
    )


@pytest.mark.parametrize("mode", ["tma_bulk", "evict_last"])
@pytest.mark.parametrize("grid_ctas", [148, 188])
def test_chrono_active_idle_partition_disjoint_and_complete(
    mode: str,
    grid_ctas: int,
) -> None:
    """Prove mathematically that active J_XF pollers and idle CTAs are 100% disjoint and cover all chunks."""
    active_xf_chunks = 40
    threads = 256
    total_chunks = 25_000 if mode == "evict_last" else 4_500

    active_owned: set[int] = set()
    for chunk_k in range(active_xf_chunks):
        cur = chunk_k
        while cur < total_chunks:
            assert cur not in active_owned
            active_owned.add(cur)
            cur += grid_ctas

    idle_owned: set[int] = set()
    start_bid = 0
    for bid in range(start_bid, grid_ctas):
        idle_slot = active_xf_chunks + (bid - start_bid)
        if idle_slot >= grid_ctas:
            continue
        if mode == "tma_bulk":
            cur = idle_slot
            while cur < total_chunks:
                assert cur not in idle_owned
                idle_owned.add(cur)
                cur += grid_ctas
        else:
            stride_lines = grid_ctas * threads
            for tid in range(threads):
                cur = idle_slot + tid * grid_ctas
                while cur < total_chunks:
                    assert cur not in idle_owned
                    idle_owned.add(cur)
                    cur += stride_lines

    assert active_owned.isdisjoint(idle_owned), (
        f"{mode} grid={grid_ctas}: active and idle overlap on {len(active_owned & idle_owned)} chunks"
    )
    assert (active_owned | idle_owned) == set(range(total_chunks)), (
        f"{mode} grid={grid_ctas}: missing {total_chunks - len(active_owned | idle_owned)} chunks"
    )


def test_chrono_benchmark_helpers_on_cpu() -> None:
    """Verify benchmark uint8->int32 view, zero-alloc sum(out=...), and complement miss generation on CPU."""
    import importlib.util

    bench_path = (
        Path(__file__).resolve().parents[4]
        / "benchmarks/experimental/b12x/bench_chrono_expert_l2_prewarm.py"
    )
    spec = importlib.util.spec_from_file_location("bench_chrono_expert", bench_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Confirm uint8 -> int32 view shape + zero-alloc torch.sum(..., out=...) works cleanly.
    stride = 1024
    w13 = torch.randint(0, 255, (12, stride), dtype=torch.uint8)
    w13_i32 = w13.view(torch.int32)
    assert w13_i32.shape == (12, stride // 4)
    tmp = torch.empty((), dtype=torch.int64)
    sink = torch.zeros((), dtype=torch.int64)
    torch.sum(w13_i32[0], dim=0, dtype=torch.int64, out=tmp)
    sink.add_(tmp)
    assert int(sink.item()) == int(w13_i32[0].to(torch.int64).sum().item())

    # Confirm complement miss generation yields true 0/6 overlap even on small num_experts=12.
    pred0, realized0 = mod.build_lookahead_predictions(
        num_experts=12, actual_ids=[0, 1, 2, 3, 4, 5], requested_hits=0
    )
    assert realized0 == 0
    assert len(pred0) == 6
    assert set(pred0).isdisjoint({0, 1, 2, 3, 4, 5})


def test_chrono_compile_rejects_pre_sm120(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_chrono_prefetch, "resolve_cuda_device_index", lambda dev: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda idx: (8, 9))
    with pytest.raises(RuntimeError, match="SM120"):
        _chrono_prefetch.compile_chrono_expert_l2_prewarm(mode="tma_bulk", device=0)


@pytest.mark.skipif(
    not _is_sm120_cuda()
    or int(__import__("os").environ.get("WORLD_SIZE", "1")) not in (2, 3, 4),
    reason="requires multi-GPU torchrun (WORLD_SIZE in {2,3,4}) on SM120",
)
@pytest.mark.parametrize("mode", ["tma_bulk", "evict_last"])
@pytest.mark.parametrize("m_tokens", [4, 16])
def test_w4a8_persistent_ffn_chrono_push_v2_tp_parity_gpu(
    mode: str,
    m_tokens: int,
) -> None:
    """Multi-GPU SM120 Push-v2 (1-shot & 2-shot) bit-exact parity for active poll + idle bubble drain."""
    import os
    from datetime import timedelta

    import torch.distributed as dist

    from b12x.comm.pcie._cuda_ipc import CudaRTLibrary

    world_size = int(os.environ["WORLD_SIZE"])
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    if not dist.is_initialized():
        dist.init_process_group(backend="gloo", timeout=timedelta(seconds=120))

    num_experts = 128
    top_k = 3
    hidden = persistent.PERSISTENT_FFN_HIDDEN
    inter = 576
    max_rows = 16
    stride_bytes = w4a8_expert_w13_stride_bytes(inter, hidden)

    g = torch.Generator(device="cpu").manual_seed(100 + rank)
    y_norm = (
        (torch.randn((m_tokens, hidden), generator=g) * 0.25)
        .to(torch.bfloat16)
        .to(device)
    )
    w_router = (
        (torch.randn((num_experts, hidden), generator=g) * 0.1)
        .to(torch.bfloat16)
        .to(device)
    )
    correction_bias = torch.zeros((num_experts,), dtype=torch.float32, device=device)
    w13_rp = torch.randint(
        0, 255, (num_experts, stride_bytes), dtype=torch.uint8, device=device
    )
    w13_sfb = torch.full(
        (num_experts, 2 * inter * (hidden // 32)), 127, dtype=torch.uint8, device=device
    )
    w2_rp = torch.randint(
        0, 255, (num_experts, hidden * (inter // 2)), dtype=torch.uint8, device=device
    )
    w2_sfb = torch.full(
        (num_experts, hidden * (inter // 32)), 127, dtype=torch.uint8, device=device
    )
    sh_gu_vals = torch.zeros(
        (2 * inter, hidden), dtype=torch.float8_e4m3fn, device=device
    )
    sh_gu_scale_mma = torch.full(
        ((2 * inter // 128 + 1) * (hidden // 128) * 512,),
        127,
        dtype=torch.uint8,
        device=device,
    )
    sh_dn_vals = torch.zeros((hidden, inter), dtype=torch.float8_e4m3fn, device=device)
    sh_dn_scale_mma = torch.full(
        ((hidden // 128) * ((inter + 127) // 128) * 512,),
        127,
        dtype=torch.uint8,
        device=device,
    )
    ws = torch.zeros(
        (persistent.persistent_ffn_workspace_nbytes(inter, max_rows),),
        dtype=torch.uint8,
        device=device,
    )
    out_base = torch.empty((m_tokens, hidden), dtype=torch.bfloat16, device=device)
    out_chrono = torch.empty((m_tokens, hidden), dtype=torch.bfloat16, device=device)
    next_w13_rp = torch.randint(
        0, 255, (num_experts, stride_bytes), dtype=torch.uint8, device=device
    )
    next_ids = torch.tensor([0, 3, -1, 15, 999, 7], dtype=torch.int32, device=device)

    ipc = CudaRTLibrary()
    ipc.cudaSetDevice(local_rank)
    inbox_bytes = persistent.persistent_layer_inbox_nbytes(
        max_rows, world_size=world_size
    )
    local_ptr = ipc.cudaMalloc(inbox_bytes)
    ipc.cudaMemset(local_ptr, 0, inbox_bytes)
    handles: list[bytes | None] = [None] * world_size
    dist.all_gather_object(handles, ipc.cudaIpcGetMemHandleBytes(local_ptr))
    imported: list[int] = []
    ptrs: list[int] = []
    for r in range(world_size):
        if r == rank:
            ptrs.append(int(local_ptr))
        else:
            h = handles[r]
            assert h is not None
            rp = ipc.cudaIpcOpenMemHandleBytes(h)
            imported.append(rp)
            ptrs.append(int(rp))
    peer_ptrs = persistent.pack_peer_ptrs_tensor(ptrs, device, world_size=world_size)

    try:
        c_base = persistent.compile_w4a8_persistent_ffn(
            device,
            num_experts=num_experts,
            top_k=top_k,
            hidden=hidden,
            intermediate=inter,
            max_rows=max_rows,
            ctas_per_sm=2,
            world_size=world_size,
            two_shot_w1_min=8,
            chrono_prewarm=False,
        )
        c_chrono = persistent.compile_w4a8_persistent_ffn(
            device,
            num_experts=num_experts,
            top_k=top_k,
            hidden=hidden,
            intermediate=inter,
            max_rows=max_rows,
            ctas_per_sm=2,
            world_size=world_size,
            two_shot_w1_min=8,
            chrono_prewarm=True,
            chrono_prefetch_mode=mode,
        )
        dist.barrier()
        persistent.launch_w4a8_persistent_ffn(
            y_norm=y_norm,
            w_router=w_router,
            correction_bias=correction_bias,
            w13_rp=w13_rp,
            w13_sfb=w13_sfb,
            w2_rp=w2_rp,
            w2_sfb=w2_sfb,
            sh_gu_vals=sh_gu_vals,
            sh_gu_scale_mma=sh_gu_scale_mma,
            sh_dn_vals=sh_dn_vals,
            sh_dn_scale_mma=sh_dn_scale_mma,
            workspace=ws,
            out=out_base,
            top_k=top_k,
            routed_scaling_factor=1.0,
            intermediate=inter,
            max_rows=max_rows,
            allreduce_peer_ptrs=peer_ptrs,
            allreduce_rank=rank,
            allreduce_world_size=world_size,
            ctas_per_sm=2,
            two_shot_w1_min=8,
            compiled=c_base,
        )
        torch.cuda.synchronize()
        dist.barrier()
        persistent.launch_w4a8_persistent_ffn(
            y_norm=y_norm,
            w_router=w_router,
            correction_bias=correction_bias,
            w13_rp=w13_rp,
            w13_sfb=w13_sfb,
            w2_rp=w2_rp,
            w2_sfb=w2_sfb,
            sh_gu_vals=sh_gu_vals,
            sh_gu_scale_mma=sh_gu_scale_mma,
            sh_dn_vals=sh_dn_vals,
            sh_dn_scale_mma=sh_dn_scale_mma,
            workspace=ws,
            out=out_chrono,
            top_k=top_k,
            routed_scaling_factor=1.0,
            intermediate=inter,
            max_rows=max_rows,
            allreduce_peer_ptrs=peer_ptrs,
            allreduce_rank=rank,
            allreduce_world_size=world_size,
            ctas_per_sm=2,
            two_shot_w1_min=8,
            chrono_next_w13_rp=next_w13_rp,
            chrono_next_expert_ids=next_ids,
            chrono_prefetch_mode=mode,
            compiled=c_chrono,
        )
        torch.cuda.synchronize()
        assert torch.equal(out_chrono, out_base), (
            f"TP{world_size} rank={rank} m={m_tokens} mode={mode}: CHRONO differed from baseline"
        )
        dist.barrier()
    finally:
        torch.cuda.synchronize()
        dist.barrier()
        for rp in imported:
            ipc.cudaIpcCloseMemHandle(rp)
        dist.barrier()
        ipc.cudaFree(local_ptr)
        dist.barrier()


def test_chrono_gpu_test_api_contracts_on_cpu() -> None:
    """Verify live IPC method names, 0-D tensor rejection, and W4A8 FFN configs on CPU."""
    from b12x.comm.pcie._cuda_ipc import CudaRTLibrary

    assert hasattr(CudaRTLibrary, "cudaIpcGetMemHandleBytes")
    assert hasattr(CudaRTLibrary, "cudaIpcOpenMemHandleBytes")
    for num_e, top_k, max_r in ((128, 3, 8), (128, 3, 16), (384, 6, 8), (384, 6, 16)):
        k = w4a8_persistent_ffn.W4A8PersistentFFNMegakernel(
            num_experts=num_e,
            top_k=top_k,
            hidden=5120,
            intermediate=576,
            max_rows=max_r,
            ctas_per_sm=2,
            sm_count=188,
            world_size=4,
            chrono_prewarm=True,
        )
        assert k.chrono_prewarm is True
        assert persistent.persistent_ffn_workspace_nbytes(576, max_r) > 0


def test_launch_w4a8_persistent_layer_chrono_validation_guards_cpu() -> None:
    """Exercise launch_w4a8_persistent_layer host CHRONO-EXPERT validation guards on CPU."""
    dummy_u8 = torch.zeros((64,), dtype=torch.uint8)
    dummy_bf16 = torch.zeros((1, 5120), dtype=torch.bfloat16)
    dummy_f32 = torch.zeros((1, 4), dtype=torch.float32)
    dummy_hc = torch.zeros((1, 4, 5120), dtype=torch.bfloat16)
    dummy_comb = torch.zeros((1, 4, 4), dtype=torch.float32)
    ws_layer = torch.zeros(
        (
            persistent.persistent_layer_workspace_nbytes(
                768, max_rows=8, oa=4096, full_tail=False
            ),
        ),
        dtype=torch.uint8,
    )
    base_kwargs = dict(
        mode="ffn_only",
        o_attn=None,
        cos_sin=None,
        wo_a_vals=None,
        wo_a_scale_mma=None,
        wo_b_vals=None,
        wo_b_scale_mma=None,
        resid0=None,
        attn_post=None,
        attn_comb=None,
        attn_pre=None,
        fn=None,
        hc_scale=None,
        hc_base=None,
        ffn_norm=None,
        resid1=dummy_hc,
        ffn_pre=dummy_f32,
        ffn_post=dummy_f32,
        ffn_comb=dummy_comb,
        w_router=torch.zeros((128, 5120), dtype=torch.bfloat16),
        correction_bias=torch.zeros((128,), dtype=torch.float32),
        w13_rp=dummy_u8,
        w13_sfb=dummy_u8,
        w2_rp=dummy_u8,
        w2_sfb=dummy_u8,
        sh_gu_vals=torch.zeros((1536, 5120), dtype=torch.uint8),
        sh_gu_scale_mma=dummy_u8,
        sh_dn_vals=torch.zeros((5120, 768), dtype=torch.uint8),
        sh_dn_scale_mma=dummy_u8,
        ws=ws_layer,
        combined_out=dummy_bf16,
        y_norm=dummy_bf16,
        num_experts=128,
        top_k=3,
        intermediate=768,
        max_rows=8,
    )

    with pytest.raises(
        ValueError, match="chrono_next_w13_rp and chrono_next_expert_ids"
    ):
        persistent.launch_w4a8_persistent_layer(
            **base_kwargs,
            chrono_next_w13_rp=torch.zeros((4, 256), dtype=torch.uint8),
        )

    with pytest.raises(ValueError, match="chrono_prefetch_mode"):
        persistent.launch_w4a8_persistent_layer(
            **base_kwargs,
            chrono_next_w13_rp=torch.zeros((4, 256), dtype=torch.uint8),
            chrono_next_expert_ids=torch.tensor([0, 1], dtype=torch.int32),
            chrono_prefetch_mode="invalid_mode",
        )

    with pytest.raises(ValueError, match="chrono_next_w13_rp must be contiguous"):
        persistent.launch_w4a8_persistent_layer(
            **base_kwargs,
            chrono_next_w13_rp=torch.zeros((4, 512), dtype=torch.uint8)[:, ::2],
            chrono_next_expert_ids=torch.tensor([0, 1], dtype=torch.int32),
        )

    with pytest.raises(
        ValueError,
        match="chrono_next_expert_ids must be contiguous 4-byte aligned int32",
    ):
        persistent.launch_w4a8_persistent_layer(
            **base_kwargs,
            chrono_next_w13_rp=torch.zeros((4, 256), dtype=torch.uint8),
            chrono_next_expert_ids=torch.tensor([0, 1], dtype=torch.int64),
        )

    with pytest.raises(ValueError, match="chrono_num_predicted out of bounds"):
        persistent.launch_w4a8_persistent_layer(
            **base_kwargs,
            chrono_next_w13_rp=torch.zeros((4, 256), dtype=torch.uint8),
            chrono_next_expert_ids=torch.tensor([0, 1], dtype=torch.int32),
            chrono_num_predicted=3,
        )

    with pytest.raises(ValueError, match="ndim >= 1"):
        persistent.launch_w4a8_persistent_layer(
            **base_kwargs,
            chrono_next_w13_rp=torch.zeros((), dtype=torch.uint8),
            chrono_next_expert_ids=torch.tensor([0], dtype=torch.int32),
        )

    with pytest.raises(ValueError, match="stride/backing bytes invalid"):
        persistent.launch_w4a8_persistent_layer(
            **base_kwargs,
            chrono_next_w13_rp=torch.zeros((4, 24), dtype=torch.uint8),
            chrono_next_expert_ids=torch.tensor([0, 1], dtype=torch.int32),
        )


@pytest.mark.skipif(not _is_sm120_cuda(), reason="requires SM120 CUDA GPU")
def test_w4a8_persistent_layer_tp2_full_tail_post_mhc_chrono_parity_gpu() -> None:
    """Verify w4a8_persistent_layer full_tail + fuse_post_mhc=True + TP2 Push-v2 CHRONO parity.

    Note: ``mode='full_tail'`` uses concurrent float32 ``red_global_add_v4_f32`` atomics in
    both the attention tail and routed FC2/SH2 accumulators, so separate launches (even
    baseline vs baseline) are non-associative at BF16 rounding boundaries, matching
    ``test_w4a8_persistent_layer.py``. Within each launch, both TP2 ranks MUST remain
    100% bit-exact across all 7 outputs, and CHRONO vs baseline MUST agree within tight
    cosine/L2 bounds matching repeated baseline runs.
    """
    if torch.cuda.device_count() < 2:
        pytest.skip("requires 2 SM120 GPUs")
    for r in range(2):
        if torch.cuda.get_device_capability(r) != (12, 0):
            pytest.skip("requires SM120 on ranks 0 and 1")

    from concurrent.futures import ThreadPoolExecutor

    from b12x.moe._shared.kernels.persistent_layer import (
        LAYER_HC,
        LAYER_HIDDEN,
        LAYER_OAK,
        LAYER_ROPE_HALF,
        allocate_push_v2_inbox,
        pack_peer_ptrs_tensor,
    )
    from tests.experimental.b12x.moe.test_w4a8_persistent_ffn import (
        ROUTED_SCALE,
        SWIGLU_LIMIT,
        _enable_p2p_all,
    )
    from tests.experimental.b12x.moe.test_w4a8_persistent_layer import (
        HC_EPS,
        NORM_EPS,
        _cos_sim,
        _get_2gpu_tp2_layers,
    )

    world_size = 2
    num_experts = 128
    top_k = 3
    inter = 1152
    oa = 4096
    m_tokens = 8
    max_rows = persistent.resolve_layer_max_rows(m_tokens)
    _enable_p2p_all(world_size)
    rank_layers = _get_2gpu_tp2_layers(num_experts, top_k)

    torch.manual_seed(39100)
    num_o_groups = oa // 1024
    o_attns = [
        (torch.randn((m_tokens, num_o_groups * LAYER_OAK), dtype=torch.bfloat16) * 0.4)
        .contiguous()
        .to(f"cuda:{r}")
        for r in range(world_size)
    ]
    angles_cpu = torch.randn((m_tokens, LAYER_ROPE_HALF), dtype=torch.float32) * 2.0
    cos_sin_cpu = torch.cat(
        (torch.cos(angles_cpu), torch.sin(angles_cpu)), dim=-1
    ).contiguous()
    resid0_cpu = (
        torch.randn((m_tokens, LAYER_HC, LAYER_HIDDEN), dtype=torch.bfloat16) * 0.3
    ).contiguous()
    attn_post_cpu = (
        torch.rand((m_tokens, LAYER_HC), dtype=torch.float32) * 1.4 + 0.2
    ).contiguous()
    attn_comb_cpu = torch.softmax(
        torch.randn((m_tokens, LAYER_HC, LAYER_HC), dtype=torch.float32), dim=-1
    ).contiguous()
    attn_pre_cpu = (
        torch.rand((m_tokens, LAYER_HC), dtype=torch.float32) * 0.8 + 0.1
    ).contiguous()

    cos_sins = [cos_sin_cpu.to(f"cuda:{r}") for r in range(world_size)]
    resid0s = [resid0_cpu.to(f"cuda:{r}") for r in range(world_size)]
    attn_posts = [attn_post_cpu.to(f"cuda:{r}") for r in range(world_size)]
    attn_combs = [attn_comb_cpu.to(f"cuda:{r}") for r in range(world_size)]
    attn_pres = [attn_pre_cpu.to(f"cuda:{r}") for r in range(world_size)]

    inboxes = [
        allocate_push_v2_inbox(max_rows, world_size=world_size, device=f"cuda:{r}")
        for r in range(world_size)
    ]
    peer_ptrs_per_rank = [
        pack_peer_ptrs_tensor(inboxes, device=f"cuda:{r}") for r in range(world_size)
    ]
    wss = [
        torch.zeros(
            persistent.persistent_layer_workspace_nbytes(
                inter, max_rows=max_rows, oa=oa, full_tail=True
            ),
            dtype=torch.uint8,
            device=f"cuda:{r}",
        )
        for r in range(world_size)
    ]

    next_w13_per_rank = [
        torch.randint(
            0,
            256,
            (16, w4a8_expert_w13_stride_bytes(inter, LAYER_HIDDEN)),
            dtype=torch.uint8,
            device=f"cuda:{r}",
        )
        for r in range(world_size)
    ]
    next_ids_per_rank = [
        torch.tensor([0, 3, -1, 15, 999, 7], dtype=torch.int32, device=f"cuda:{r}")
        for r in range(world_size)
    ]

    compiled_base = []
    compiled_chrono = []
    for r in range(world_size):
        with torch.cuda.device(r):
            compiled_base.append(
                persistent.compile_w4a8_persistent_layer(
                    mode="full_tail",
                    num_experts=num_experts,
                    top_k=top_k,
                    intermediate=inter,
                    oa=oa,
                    max_rows=max_rows,
                    ctas_per_sm=2,
                    use_pdl=True,
                    score_func="sqrtsoftplus",
                    csf_inline=False,
                    world_size=world_size,
                    fuse_post_mhc=True,
                    chrono_prewarm=False,
                    device=r,
                )
            )
            compiled_chrono.append(
                persistent.compile_w4a8_persistent_layer(
                    mode="full_tail",
                    num_experts=num_experts,
                    top_k=top_k,
                    intermediate=inter,
                    oa=oa,
                    max_rows=max_rows,
                    ctas_per_sm=2,
                    use_pdl=True,
                    score_func="sqrtsoftplus",
                    csf_inline=False,
                    world_size=world_size,
                    fuse_post_mhc=True,
                    chrono_prewarm=True,
                    chrono_prefetch_mode="tma_bulk",
                    device=r,
                )
            )
    for r in range(world_size):
        torch.cuda.synchronize(r)

    streams = [torch.cuda.Stream(device=f"cuda:{r}") for r in range(world_size)]

    def _run_variant(use_chrono: bool) -> dict[str, torch.Tensor]:
        outs = [
            torch.empty(
                (m_tokens, LAYER_HIDDEN), dtype=torch.bfloat16, device=f"cuda:{r}"
            )
            for r in range(world_size)
        ]
        r1s = [
            torch.empty(
                (m_tokens, LAYER_HC, LAYER_HIDDEN),
                dtype=torch.bfloat16,
                device=f"cuda:{r}",
            )
            for r in range(world_size)
        ]
        fps = [
            torch.empty((m_tokens, LAYER_HC), dtype=torch.float32, device=f"cuda:{r}")
            for r in range(world_size)
        ]
        fpos = [
            torch.empty((m_tokens, LAYER_HC), dtype=torch.float32, device=f"cuda:{r}")
            for r in range(world_size)
        ]
        fcs = [
            torch.empty(
                (m_tokens, LAYER_HC, LAYER_HC), dtype=torch.float32, device=f"cuda:{r}"
            )
            for r in range(world_size)
        ]
        next_resids = [
            torch.empty(
                (m_tokens, LAYER_HC, LAYER_HIDDEN),
                dtype=torch.bfloat16,
                device=f"cuda:{r}",
            )
            for r in range(world_size)
        ]
        next_norms_out = [
            torch.empty(
                (m_tokens, LAYER_HIDDEN), dtype=torch.bfloat16, device=f"cuda:{r}"
            )
            for r in range(world_size)
        ]

        def _launch_rank(r: int) -> None:
            lr = rank_layers[r]
            rep_r = lr["rep"]
            with torch.cuda.device(r), torch.cuda.stream(streams[r]):
                persistent.launch_w4a8_persistent_layer(
                    mode="full_tail",
                    o_attn=o_attns[r],
                    cos_sin=cos_sins[r],
                    wo_a_vals=lr["wo_a_vals"],
                    wo_a_scale_mma=lr["wo_a_scale_mma"],
                    wo_b_vals=lr["wo_b_vals"],
                    wo_b_scale_mma=lr["wo_b_scale_mma"],
                    resid0=resid0s[r],
                    attn_post=attn_posts[r],
                    attn_comb=attn_combs[r],
                    attn_pre=attn_pres[r],
                    fn=lr["fn"],
                    hc_scale=lr["hc_scale"],
                    hc_base=lr["hc_base"],
                    ffn_norm=lr["ffn_norm_bf16"],
                    resid1=r1s[r],
                    ffn_pre=fps[r],
                    ffn_post=fpos[r],
                    ffn_comb=fcs[r],
                    w_router=lr["w_router"],
                    correction_bias=lr["cb"],
                    w13_rp=rep_r.w13_rp,
                    w13_sfb=rep_r.w13_sfb,
                    w2_rp=rep_r.w2_rp,
                    w2_sfb=rep_r.w2_sfb,
                    sh_gu_vals=lr["sh_gu_w"].weight.values,
                    sh_gu_scale_mma=lr["sh_gu_w"].weight.scale_mma,
                    sh_dn_vals=lr["sh_dn_w"].weight.values,
                    sh_dn_scale_mma=lr["sh_dn_w"].weight.scale_mma,
                    ws=wss[r],
                    combined_out=outs[r],
                    num_experts=num_experts,
                    top_k=top_k,
                    intermediate=inter,
                    oa=oa,
                    max_rows=max_rows,
                    routed_scaling_factor=ROUTED_SCALE,
                    swiglu_limit=SWIGLU_LIMIT,
                    norm_eps=NORM_EPS,
                    hc_eps=HC_EPS,
                    csf_inline=False,
                    allreduce_peer_ptrs=peer_ptrs_per_rank[r],
                    rank=r,
                    world_size=world_size,
                    pm_next_norm=lr["next_norm"],
                    pm_next_resid=next_resids[r],
                    pm_next_norm_out=next_norms_out[r],
                    chrono_next_w13_rp=next_w13_per_rank[r] if use_chrono else None,
                    chrono_next_expert_ids=next_ids_per_rank[r] if use_chrono else None,
                    chrono_prefetch_mode="tma_bulk",
                    compiled=compiled_chrono[r] if use_chrono else compiled_base[r],
                )
            streams[r].synchronize()

        with ThreadPoolExecutor(max_workers=world_size) as ex:
            futs = [ex.submit(_launch_rank, r) for r in range(world_size)]
            for f in futs:
                f.result()

        per_rank = [
            {
                "combined_out": outs[r].cpu(),
                "resid1": r1s[r].cpu(),
                "ffn_pre": fps[r].cpu(),
                "ffn_post": fpos[r].cpu(),
                "ffn_comb": fcs[r].cpu(),
                "next_resid": next_resids[r].cpu(),
                "next_norm_out": next_norms_out[r].cpu(),
            }
            for r in range(world_size)
        ]
        # Canonical Push-v2 AllReduce + J_PN must be 100% bit-exact across TP2 ranks.
        for k, t0 in per_rank[0].items():
            assert torch.isfinite(t0).all(), (
                f"TP2 full_tail chrono={use_chrono} output {k!r} had non-finite values"
            )
            assert torch.equal(per_rank[1][k], t0), (
                f"TP2 full_tail chrono={use_chrono} rank 1 != rank 0 on {k!r}"
            )
        return per_rank[0]

    # Run 3 consecutive Push-v2 epochs (epoch 0 baseline, epoch 1 baseline, epoch 2 CHRONO)
    # to exercise ping-pong epoch transitions and measure the full_tail atomic rounding floor.
    base_out_1 = _run_variant(False)
    base_out_2 = _run_variant(False)
    chrono_out = _run_variant(True)

    fp32_scalar_keys = {"ffn_pre", "ffn_post", "ffn_comb"}
    for k in base_out_1:
        b1 = base_out_1[k]
        b2 = base_out_2[k]
        ch = chrono_out[k]
        b1_f = b1.float()
        b2_f = b2.float()
        ch_f = ch.float()
        cos_ch = _cos_sim(ch, b1)
        cos_bb = _cos_sim(b2, b1)
        max_abs_ch = (ch_f - b1_f).abs().max().item()
        max_abs_bb = (b2_f - b1_f).abs().max().item()
        denom = b1_f.norm().clamp_min(1e-12).item()
        rel_l2_ch = (ch_f - b1_f).norm().item() / denom
        rel_l2_bb = (b2_f - b1_f).norm().item() / denom
        assert cos_bb > 0.9999, (
            f"TP2 full_tail baseline repeat drift on {k!r}: "
            f"cos={cos_bb:.6f} max_abs={max_abs_bb:.6g} rel_l2={rel_l2_bb:.6g}"
        )
        assert cos_ch > 0.9999, (
            f"TP2 full_tail fuse_post_mhc=True CHRONO {k!r} cos={cos_ch:.6f} "
            f"(max_abs={max_abs_ch:.6g}, rel_l2={rel_l2_ch:.6g}; "
            f"base_repeat cos={cos_bb:.6f}, max_abs={max_abs_bb:.6g}, rel_l2={rel_l2_bb:.6g})"
        )
        assert rel_l2_ch < 1.5e-2, (
            f"TP2 full_tail fuse_post_mhc=True CHRONO {k!r} rel_l2={rel_l2_ch:.6g} "
            f"(max_abs={max_abs_ch:.6g}, cos={cos_ch:.6f}; "
            f"base_repeat max_abs={max_abs_bb:.6g}, rel_l2={rel_l2_bb:.6g})"
        )
        if k in fp32_scalar_keys:
            assert max_abs_ch < 5e-3, (
                f"TP2 full_tail fuse_post_mhc=True CHRONO {k!r} max_abs={max_abs_ch:.6g} "
                f"(base_repeat max_abs={max_abs_bb:.6g})"
            )
