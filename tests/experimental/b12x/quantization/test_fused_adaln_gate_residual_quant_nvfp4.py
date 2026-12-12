# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, offline sm_120a PTX, and SM120 GPU tests for FusedAdaLnGateResidualQuantNvfp4Kernel."""

from __future__ import annotations

from contextlib import nullcontext
import gc
import json
from pathlib import Path
import tempfile
import weakref

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op
import pytest
import torch

from b12x._lib import compile_plan, program_cache
from b12x._lib.compile_plan import (
    CompiledCuTeProgram,
    DeferredCuTeKernel,
    ProgramKey,
    compile_only_launches,
    observe_programs,
    plan_compilations,
    program_keys,
    retain_compiled_programs,
)
from b12x._lib.intrinsics.math import align_up
from b12x._lib.intrinsics.memory import get_ptr_as_int64, ld_global_u32, st_global_u32
from b12x._lib.source_dependencies import SourceDependencies, callable_sources
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr
from b12x.preparation import PreparationSession, PreparedCall
from b12x.quantization import _fused_adaln_gate_residual_quant_nvfp4 as mod
from b12x.quantization import nvfp4
from b12x.quantization._fused_adaln_gate_residual_quant_nvfp4 import (
    FUSED_ADALN_GATE_RESIDUAL_QUANT_NVFP4_COMPILE_ID,
    FusedAdaLnGateResidualQuantNvfp4Kernel,
    PDL_ENV_VAR,
    allocate_outputs,
    cache_size,
    clear_caches,
    compile_fused_adaln_gate_residual_quant_nvfp4,
    fused_adaln_gate_residual_quant_nvfp4,
    is_supported,
    make_compile_args,
    scale_storage_shape,
)
from b12x.quantization._fused_adaln_gate_residual_quant_nvfp4_reference import (
    _quantize_nvfp4_blocks_torch,
    dequantize_nvfp4_reference,
    fused_adaln_gate_residual_quant_nvfp4_reference,
)
from benchmarks.experimental.b12x import (
    bench_fused_adaln_gate_residual_quant_nvfp4 as bench_mod,
)
from ..conftest import require_b12x

# ---------------------------------------------------------------------------
# Module-top-level early-release PDL producer (safe under postponed annotations)
# ---------------------------------------------------------------------------


@dsl_user_op
def _nanosleep_u32(ns: Int32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int32(ns).ir_value(loc=loc, ip=ip)],
        "nanosleep.u32 $0;",
        "r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _producer_input(m, d, step, device):
    # Rotate finite BF16 bit patterns so stale graph input cannot satisfy a later replay.
    indices = torch.arange(m * d, dtype=torch.int32, device=device)
    bits = 0x3800 + (indices + 337 * step) % (m * d)
    return bits.to(torch.int16).view(torch.bfloat16).reshape(m, d)


def test_pdl_input_distinguishes_each_word_and_replay():
    rows = [_producer_input(16, 160, step, "cpu") for step in range(5)]
    for row in rows:
        assert row.is_contiguous() and torch.isfinite(row).all()
        assert row.float().unique().numel() == row.numel()
        assert row.view(torch.int32).numel() == 1280
    for previous, current in zip(rows, rows[1:]):
        assert (previous != current).all()


class _EarlyReleasePdlProducerKernel:
    """Producer releasing PDL dependents BEFORE sleeping and storing distinct words."""

    def __init__(self, *, sleep_steps: int = 6, sleep_ns: int = 1_000_000) -> None:
        self.sleep_steps = int(sleep_steps)
        self.sleep_ns = int(sleep_ns)

    @cute.jit
    def __call__(
        self,
        dst_u32_ptr: cute.Pointer,
        src_u32_ptr: cute.Pointer,
        n_words: Int32,
        stream: cuda.CUstream,
    ) -> None:
        grid_x = (n_words + Int32(255)) // Int32(256)
        dst_t = cute.make_tensor(dst_u32_ptr, cute.make_layout((1,)))
        src_t = cute.make_tensor(src_u32_ptr, cute.make_layout((1,)))
        self.kernel(dst_t, src_t, n_words).launch(
            grid=(grid_x, 1, 1),
            block=(256, 1, 1),
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=False,
        )

    @cute.kernel
    def kernel(
        self,
        dst_u32: cute.Tensor,
        src_u32: cute.Tensor,
        n_words: Int32,
    ) -> None:
        idx = Int32(cute.arch.block_idx()[0]) * Int32(256) + Int32(
            cute.arch.thread_idx()[0]
        )
        # Release consumer early so consumer MUST execute griddepcontrol.wait before loads.
        cute.arch.griddepcontrol_launch_dependents()
        for _ in cutlass.range_constexpr(self.sleep_steps):
            _nanosleep_u32(Int32(self.sleep_ns))
        if idx < n_words:
            val = ld_global_u32(get_ptr_as_int64(src_u32, Int64(idx)))
            st_global_u32(get_ptr_as_int64(dst_u32, Int64(idx)), val)


# ---------------------------------------------------------------------------
# Independent FP64 / layout / PTX helpers
# ---------------------------------------------------------------------------


def _independent_fp64_oracle(
    *,
    residual: torch.Tensor,
    sublayer: torch.Tensor,
    gate: torch.Tensor,
    bias_1d: torch.Tensor | None = None,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    next_scale: torch.Tensor | None = None,
    next_shift: torch.Tensor | None = None,
    norm_mode: str = "layer",
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent double-precision gated-residual + norm + AdaLN pre-quant oracle."""
    m = int(residual.shape[0])
    sub = sublayer.to(torch.float64)
    if bias_1d is not None:
        sub = sub + bias_1d.to(torch.float64).unsqueeze(0)
    gb = int(gate.shape[0])
    g = gate.to(torch.float64).repeat_interleave(m // gb, dim=0)
    h = residual.to(torch.float64) + g * sub
    # The residual is written after FP32 bias, multiply and add. Rounding only
    # the FP64 result can land on the other side of an FP16 midpoint.
    product = (g * sub.float().double()).float()
    res_out = (residual.double() + product.double()).float().to(residual.dtype)
    if norm_mode == "layer":
        mean = h.mean(dim=-1, keepdim=True)
        var = (h - mean).pow(2).mean(dim=-1, keepdim=True)
        y = (h - mean) / torch.sqrt(var + float(eps))
    else:
        msq = h.pow(2).mean(dim=-1, keepdim=True)
        y = h / torch.sqrt(msq + float(eps))
    if weight is not None:
        y = y * weight.to(torch.float64).unsqueeze(0)
    if bias is not None:
        y = y + bias.to(torch.float64).unsqueeze(0)
    if next_scale is not None:
        sb = int(next_scale.shape[0])
        y = y * (1.0 + next_scale.to(torch.float64).repeat_interleave(m // sb, dim=0))
    if next_shift is not None:
        sb = int(next_shift.shape[0])
        y = y + next_shift.to(torch.float64).repeat_interleave(m // sb, dim=0)
    return res_out, y


def _assert_residual_within_1_ulp(actual: torch.Tensor, expected: torch.Tensor) -> None:
    """Allow at most 1 output-dtype ULP for IEEE-754 FMA vs separate mul+add rounding."""
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.isfinite(actual).all().item(), (
        "residual_out contains non-finite values"
    )
    one_ulp = (torch.nextafter(expected, actual) - expected).abs()
    assert ((actual - expected).abs() <= one_ulp).all().item(), (
        f"residual_out differs by >1 ULP (max_abs={float((actual - expected).abs().max().item())})"
    )
    if actual.numel() >= 1024:
        mismatch_frac = float((actual != expected).float().mean().item())
        assert mismatch_frac < 1e-3, (
            f"residual_out 1-ULP tie rate too high: {mismatch_frac:.6f}"
        )


def _assert_no_negative_zero_nibbles(out_fp4: torch.Tensor) -> None:
    u8 = out_fp4.view(torch.uint8)
    assert int(torch.count_nonzero((u8 & 0x0F) == 0x08).item()) == 0
    assert int(torch.count_nonzero(((u8 >> 4) & 0x0F) == 0x08).item()) == 0


def _assert_swizzled_padding_zero(out_scales: torch.Tensor, *, m: int, d: int) -> None:
    u8_flat = out_scales.view(torch.uint8).reshape(-1)
    num_blocks = d // 16
    rows_padded = align_up(m, 128) if m > 0 else 0
    cols_padded = align_up(num_blocks, 4)
    k_tiles = cols_padded // 4
    assert u8_flat.numel() == rows_padded * cols_padded
    for r in range(rows_padded):
        rt = r // 128
        rit = r % 128
        im = rit // 32
        om = rit % 32
        for c in range(cols_padded):
            if r < m and c < num_blocks:
                continue
            kt = c // 4
            ik = c % 4
            idx = (rt * k_tiles + kt) * 512 + om * 16 + im * 4 + ik
            assert int(u8_flat[idx].item()) == 0, (
                f"non-zero padding byte at logical ({r}, {c}), flat {idx}"
            )


def _offline_compile_to_ptx(
    kernel: object,
    compile_args: tuple[object, ...],
    dump_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> str:
    dump_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_120a")
    cute.compile(
        kernel,
        *compile_args,
        cute.runtime.make_fake_stream(),
        options=f"--gpu-arch=sm_120a --keep-ptx --dump-dir={dump_dir}",
        no_jit_engine=True,
    )
    ptx_files = sorted(dump_dir.glob("*.ptx"))
    assert ptx_files, f"no PTX emitted into {dump_dir}"
    return "\n".join(p.read_text(encoding="utf-8") for p in ptx_files)


def _extract_kernel_entry_lines(ptx: str) -> list[str]:
    entries = ptx.split(".visible .entry ")
    assert len(entries) >= 2, "expected at least one .visible .entry in PTX"
    lines: list[str] = []
    for raw in entries[-1].splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith(("//", ".", "{", "}")):
            continue
        lines.append(stripped)
    return lines


def _simulate_anchor_chan_welford_fp32(
    row_f32: torch.Tensor, *, hidden_size: int
) -> tuple[float, float]:
    """Exact Python FP32 mirror of kernel anchor-shifted block-16 Chan Welford."""
    threads = mod._select_cta_threads(hidden_size)
    num_warps = threads // 32
    num_blocks = hidden_size // 16
    vals = row_f32.to(torch.float32).tolist()

    def _f32(v: float) -> float:
        return float(torch.tensor(v, dtype=torch.float32).item())

    def _combine(
        na: int, ma: float, m2a: float, nb: int, mb: float, m2b: float
    ) -> tuple[int, float, float]:
        nab = na + nb
        if nb == 0:
            return nab, ma, m2a
        if na == 0:
            return nab, mb, m2b
        delta = _f32(mb - ma)
        fna, fnb, fnab = _f32(float(na)), _f32(float(nb)), _f32(float(nab))
        out_m = _f32(ma + _f32(delta * _f32(fnb / fnab)))
        out_m2 = _f32(
            _f32(m2a + m2b) + _f32(_f32(delta * delta) * _f32(_f32(fna * fnb) / fnab))
        )
        return nab, out_m, out_m2

    anchor = vals[0]
    t_states: list[tuple[int, float, float]] = []
    for tid in range(threads):
        tn, tm, tm2 = 0, 0.0, 0.0
        blk = tid
        while blk < num_blocks:
            d_blk = [_f32(vals[blk * 16 + e] - anchor) for e in range(16)]
            s = 0.0
            for e in range(16):
                s = _f32(s + d_blk[e])
            bm = _f32(s * 0.0625)
            bm2 = 0.0
            for e in range(16):
                diff = _f32(d_blk[e] - bm)
                bm2 = _f32(bm2 + _f32(diff * diff))
            tn, tm, tm2 = _combine(tn, tm, tm2, 16, bm, bm2)
            blk += threads
        t_states.append((tn, tm, tm2))

    warp_states: list[tuple[int, float, float]] = []
    for w in range(num_warps):
        lanes = list(t_states[w * 32 : (w + 1) * 32])
        for off in (16, 8, 4, 2, 1):
            for lane in range(off):
                lanes[lane] = _combine(*lanes[lane], *lanes[lane + off])
        warp_states.append(lanes[0])

    cur = list(warp_states)
    off = num_warps >> 1
    while off >= 1:
        for i in range(off):
            cur[i] = _combine(*cur[i], *cur[i + off])
        off >>= 1
    tot_n, shifted_mean, tot_m2 = cur[0]
    assert tot_n == hidden_size
    return _f32(anchor + shifted_mean), max(_f32(tot_m2 / float(hidden_size)), 0.0)


# ---------------------------------------------------------------------------
# CPU Contract Tests (portable on both CPU-only and live SM120 GPU hosts)
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_reference_isolated_from_kernel_callable_sources_cpu() -> None:
    """Reference leaf module MUST NOT be imported or exported by kernel module."""
    assert "fused_adaln_gate_residual_quant_nvfp4_reference" not in mod.__all__
    assert "dequantize_nvfp4_reference" not in mod.__all__
    assert not hasattr(mod, "fused_adaln_gate_residual_quant_nvfp4_reference")
    assert not hasattr(mod, "dequantize_nvfp4_reference")

    b12x_root = Path(mod.__file__).resolve().parents[1]
    callable_names = {
        Path(p).name
        for _m, p in callable_sources(FusedAdaLnGateResidualQuantNvfp4Kernel, b12x_root)
    }
    assert "_fused_adaln_gate_residual_quant_nvfp4_reference.py" not in callable_names

    closure_names = {
        Path(p).name
        for _m, p in SourceDependencies(b12x_root).closure(
            "b12x.quantization._fused_adaln_gate_residual_quant_nvfp4",
            Path(mod.__file__).resolve(),
        )
    }
    assert "_fused_adaln_gate_residual_quant_nvfp4_reference.py" not in closure_names


@pytest.mark.cpu_only
def test_is_supported_gating_and_ordinal_validation_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Portable across CPU-only and live SM120 GPU hosts; never raises on bad inputs."""
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: False)
        mp.setattr(torch.cuda, "device_count", lambda: 0)
        mp.setattr(mod, "default_is_supported", lambda *_a, **_kw: False)
        for valid_dev in (None, "cuda", 0, "cuda:0", torch.device("cuda", 0)):
            assert is_supported(valid_dev) is False

    delegated: list[object] = []

    def _spy_default(dev=None):
        delegated.append(dev)
        return True

    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setattr(torch.cuda, "device_count", lambda: 2)
        mp.setattr(mod, "default_is_supported", _spy_default)

        for ok_dev in (
            None,
            "cuda",
            0,
            1,
            "cuda:0",
            "cuda:1",
            torch.device("cuda"),
            torch.device("cuda", 0),
            torch.device("cuda", 1),
        ):
            assert is_supported(ok_dev) is True
        assert len(delegated) == 9

        delegated.clear()
        for bad_dev in (
            True,
            False,
            -1,
            2,
            127,
            128,
            256,
            1024,
            "cpu",
            "mps",
            "",
            "cuda:",
            "cuda:-1",
            "cuda:+0",
            "cuda:00",
            "cuda:01",
            "cuda:0\n",
            "cuda:0 ",
            "cuda: 0",
            "cuda:2",
            "cuda:128",
            "cuda:256",
            "cuda:999999999999",
            "cuda:abc",
            torch.device("cpu"),
            1.5,
            object(),
        ):
            assert is_supported(bad_dev) is False, f"expected False for {bad_dev!r}"
        assert delegated == []


@pytest.mark.cpu_only
def test_pdl_default_env_resolution_and_cold_compile_gate_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify use_pdl=None delegates to sm120_consumer_pdl_enabled and cold gate fails closed."""
    assert FusedAdaLnGateResidualQuantNvfp4Kernel(hidden_size=1536).use_pdl is False
    clear_caches()
    prog_key = ProgramKey(
        "cute", "c" * 64, FUSED_ADALN_GATE_RESIDUAL_QUANT_NVFP4_COMPILE_ID
    )
    seen_specs = []

    def _fake_compile(_kernel, *_args, compile_spec=None, **_kw):
        assert compile_spec is not None and compile_spec.legacy is False
        seen_specs.append(compile_spec)
        if compile_plan.planning() or compile_plan.compile_only_launches_enabled():
            compile_plan.record_program(prog_key)
            return DeferredCuTeKernel(prog_key, ("test", "adaln_nvfp4_pdl"))
        return CompiledCuTeProgram(lambda *_a: None, prog_key)

    with monkeypatch.context() as mp:
        mp.setattr(mod, "b12x_compile", _fake_compile)
        mp.setattr(mod, "current_cuda_stream", lambda: cuda.CUstream(0))
        mp.setattr(mod, "raise_if_kernel_resolution_frozen", lambda *_a, **_kw: None)
        mp.setattr(torch.cuda, "is_available", lambda: False)
        mp.setattr(torch.cuda, "device_count", lambda: 0)
        mp.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        mp.setattr("b12x._lib.utils.pdl.get_sm_version", lambda *_a, **_kw: 120)
        mp.setattr(mod, "default_is_supported", lambda *_a, **_kw: False)
        mp.setattr(torch.cuda, "device", lambda *_a, **_kw: nullcontext())
        mp.delenv("B12X_SM120_CONSUMER_PDL", raising=False)
        mp.delenv(PDL_ENV_VAR, raising=False)

        # Cold-compile gate rejects unsupported device BEFORE compiling.
        mp.setattr(mod, "is_supported", lambda *_a, **_kw: False)
        with pytest.raises(RuntimeError, match="SM120/SM121"):
            compile_fused_adaln_gate_residual_quant_nvfp4(hidden_size=1536, device=0)
        assert seen_specs == []

        # Deferred compile still succeeds without local SM120 hardware.
        with plan_compilations():
            deferred = compile_fused_adaln_gate_residual_quant_nvfp4(
                hidden_size=1536, device=0
            )
            assert isinstance(deferred, DeferredCuTeKernel)

        # On SM120+, use_pdl=None defaults False and honors global + op-specific env vars.
        mp.setattr(mod, "is_supported", lambda *_a, **_kw: True)
        c_default = compile_fused_adaln_gate_residual_quant_nvfp4(
            hidden_size=1536, device=0
        )
        assert c_default.use_pdl is False

        mp.setenv("B12X_SM120_CONSUMER_PDL", "1")
        c_global = compile_fused_adaln_gate_residual_quant_nvfp4(
            hidden_size=1536, device=0
        )
        assert c_global.use_pdl is True

        mp.setenv(PDL_ENV_VAR, "0")
        c_override = compile_fused_adaln_gate_residual_quant_nvfp4(
            hidden_size=1536, device=0
        )
        assert c_override.use_pdl is False
        assert c_default.spec != c_global.spec
        assert c_default.spec == c_override.spec
        assert c_override is c_default
    clear_caches()


@pytest.mark.cpu_only
def test_static_validation_bool_int32_and_device_rejection_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_caches()
    compile_called = False

    def _unexpected_compile(*_a, **_kw):
        nonlocal compile_called
        compile_called = True
        raise AssertionError("b12x_compile must not be reached on invalid arguments")

    monkeypatch.setattr(mod, "b12x_compile", _unexpected_compile)

    for bad_d in (True, False, 0, -16, 15, 24, 40, (1 << 24) + 16, (1 << 31)):
        with pytest.raises(ValueError):
            compile_fused_adaln_gate_residual_quant_nvfp4(
                hidden_size=bad_d, device="cuda:0"
            )
    for bad_mode in ("none", "group", 1, None):
        with pytest.raises(ValueError, match="norm_mode"):
            compile_fused_adaln_gate_residual_quant_nvfp4(
                hidden_size=64,
                norm_mode=bad_mode,
                device="cuda:0",  # type: ignore[arg-type]
            )
    with pytest.raises(ValueError, match="scale_layout"):
        compile_fused_adaln_gate_residual_quant_nvfp4(
            hidden_size=64, scale_layout="tiled", device="cuda:0"
        )
    with pytest.raises(ValueError, match="in_dtype"):
        compile_fused_adaln_gate_residual_quant_nvfp4(
            hidden_size=64, in_dtype=torch.float32, device="cuda:0"
        )
    with pytest.raises(TypeError, match="use_pdl"):
        compile_fused_adaln_gate_residual_quant_nvfp4(
            hidden_size=64,
            use_pdl=1,
            device="cuda:0",  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="fast_math"):
        compile_fused_adaln_gate_residual_quant_nvfp4(
            hidden_size=64,
            fast_math=0,
            device="cuda:0",  # type: ignore[arg-type]
        )

    for bad_dev in (
        True,
        False,
        -1,
        128,
        256,
        "cuda:00",
        "cuda:0\n",
        "cuda:128",
        "cuda:256",
        "cpu",
    ):
        with pytest.raises(ValueError, match="device"):
            compile_fused_adaln_gate_residual_quant_nvfp4(
                hidden_size=64, device=bad_dev
            )

    with pytest.raises(ValueError, match="Int32"):
        scale_storage_shape((1 << 31) - 1, 64, scale_layout="swizzled")
    with pytest.raises(ValueError, match="int"):
        scale_storage_shape(True, 64, scale_layout="linear")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="int"):
        scale_storage_shape(16, False, scale_layout="linear")  # type: ignore[arg-type]

    for bad_eps in (True, False, 0.0, -1e-5, 1e-50, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="eps"):
            fused_adaln_gate_residual_quant_nvfp4_reference(
                residual=torch.ones((2, 16), dtype=torch.bfloat16),
                sublayer=torch.ones((2, 16), dtype=torch.bfloat16),
                gate=torch.ones((2, 16), dtype=torch.bfloat16),
                global_scale=torch.ones((1,), dtype=torch.float32),
                eps=bad_eps,  # type: ignore[arg-type]
            )
    assert compile_called is False


@pytest.mark.cpu_only
def test_aliasing_inplace_input_to_input_and_mixed_dtype_overlaps_cpu() -> None:
    """Verify exact in-place & read-only input aliasing allowed; partial/mixed/output overlaps rejected."""
    m, d = 4, 48
    gs = torch.ones((1,), dtype=torch.float32)

    def _validate(**kw):
        mod._validate_runtime_inputs(
            norm_mode="layer",
            eps=1e-5,
            scale_layout="linear",
            use_pdl=False,
            fast_math=False,
            require_cuda=False,
            **kw,
        )

    res = torch.randn((m, d), dtype=torch.bfloat16)
    sub = torch.randn((m, d), dtype=torch.bfloat16)
    gate = torch.randn((2, d), dtype=torch.bfloat16)
    b1d = torch.randn((d,), dtype=torch.bfloat16)
    w = torch.randn((d,), dtype=torch.bfloat16)
    b = torch.randn((d,), dtype=torch.bfloat16)
    nsc = torch.randn((2, d), dtype=torch.bfloat16)
    nsh = torch.randn((2, d), dtype=torch.bfloat16)
    ro, out_fp4, out_sf = allocate_outputs(m, d, scale_layout="linear", device="cpu")

    # Only the residual can be overwritten by the in-place update.
    _validate(
        residual=res,
        sublayer=sub,
        gate=gate,
        global_scale=gs,
        residual_out=res,
        out_fp4=out_fp4,
        out_scales=out_sf,
        bias_1d=b1d,
        weight=w,
        bias=b,
        next_scale=nsc,
        next_shift=nsh,
    )
    with pytest.raises(ValueError, match="overlap sublayer"):
        _validate(
            residual=res,
            sublayer=sub,
            gate=gate,
            global_scale=gs,
            residual_out=sub,
            out_fp4=out_fp4,
            out_scales=out_sf,
            bias_1d=b1d,
            weight=w,
            bias=b,
            next_scale=nsc,
            next_shift=nsh,
        )

    # 2. Read-only input-to-input aliasing ALLOWED (residual is sublayer, next_scale is next_shift, etc.).
    _validate(
        residual=res,
        sublayer=res,
        gate=nsc,
        global_scale=gs,
        residual_out=ro,
        out_fp4=out_fp4,
        out_scales=out_sf,
        bias_1d=b,
        weight=w,
        bias=b,
        next_scale=nsc,
        next_shift=nsc,
    )
    with pytest.raises(ValueError, match="overlap sublayer"):
        _validate(
            residual=res,
            sublayer=res,
            gate=gate,
            global_scale=gs,
            residual_out=res,
            out_fp4=out_fp4,
            out_scales=out_sf,
            bias_1d=b1d,
            weight=w,
            bias=w,
            next_scale=nsc,
            next_shift=nsc,
        )

    # 3. REAL contiguous mixed-dtype alias (x_f32.view(torch.bfloat16)) overlapping out_fp4 REJECTED.
    backing_f32 = torch.randn((m, d // 2), dtype=torch.float32)
    res_bf16 = backing_f32.view(torch.bfloat16)
    assert res_bf16.is_contiguous() and res_bf16.shape == (m, d)
    assert res_bf16.data_ptr() == backing_f32.data_ptr()
    out_fp4_mixed = (
        backing_f32.view(torch.uint8).reshape(-1)[: m * (d // 2)].view(m, d // 2)
    )
    assert (
        out_fp4_mixed.is_contiguous()
        and out_fp4_mixed.data_ptr() == res_bf16.data_ptr()
    )
    with pytest.raises(ValueError, match="out_fp4.*overlap.*residual"):
        _validate(
            residual=res_bf16,
            sublayer=sub,
            gate=gate,
            global_scale=gs,
            residual_out=ro,
            out_fp4=out_fp4_mixed,
            out_scales=out_sf,
            bias_1d=None,
            weight=None,
            bias=None,
            next_scale=None,
            next_shift=None,
        )

    # 4. Partial contiguous overlap between residual_out and residual REJECTED.
    big_f32 = torch.randn((m, d), dtype=torch.float32)
    res_slice = big_f32.view(torch.bfloat16).reshape(2 * m, d)[:m]
    ro_partial = big_f32.view(torch.bfloat16).reshape(2 * m, d)[1 : m + 1]
    assert res_slice.is_contiguous() and ro_partial.is_contiguous()
    with pytest.raises(ValueError, match="residual_out partially or mixed-dtype"):
        _validate(
            residual=res_slice,
            sublayer=sub,
            gate=gate,
            global_scale=gs,
            residual_out=ro_partial,
            out_fp4=out_fp4,
            out_scales=out_sf,
            bias_1d=None,
            weight=None,
            bias=None,
            next_scale=None,
            next_shift=None,
        )

    # 5. Output-to-parameter overlap (residual_out overlapping gate / bias_1d / weight / next_scale).
    with pytest.raises(ValueError, match="residual_out.*gate"):
        _validate(
            residual=res,
            sublayer=sub,
            gate=ro[:2],
            global_scale=gs,
            residual_out=ro,
            out_fp4=out_fp4,
            out_scales=out_sf,
            bias_1d=None,
            weight=None,
            bias=None,
            next_scale=None,
            next_shift=None,
        )
    with pytest.raises(ValueError, match="residual_out.*bias_1d"):
        _validate(
            residual=res,
            sublayer=sub,
            gate=gate,
            global_scale=gs,
            residual_out=ro,
            out_fp4=out_fp4,
            out_scales=out_sf,
            bias_1d=ro[0],
            weight=None,
            bias=None,
            next_scale=None,
            next_shift=None,
        )

    # 6. Output-to-output overlaps (out_fp4 vs out_scales, residual_out vs out_fp4).
    shared = torch.empty((m * (d // 2),), dtype=torch.uint8)
    with pytest.raises(ValueError, match="out_fp4 and out_scales"):
        _validate(
            residual=res,
            sublayer=sub,
            gate=gate,
            global_scale=gs,
            residual_out=ro,
            out_fp4=shared.view(m, d // 2),
            out_scales=shared[: m * (d // 16)].view(m, d // 16),
            bias_1d=None,
            weight=None,
            bias=None,
            next_scale=None,
            next_shift=None,
        )
    ro_fp4_alias = ro.view(torch.uint8).reshape(-1)[: m * (d // 2)].view(m, d // 2)
    with pytest.raises(ValueError, match="residual_out must not overlap out_fp4"):
        _validate(
            residual=res,
            sublayer=sub,
            gate=gate,
            global_scale=gs,
            residual_out=ro,
            out_fp4=ro_fp4_alias,
            out_scales=out_sf,
            bias_1d=None,
            weight=None,
            bias=None,
            next_scale=None,
            next_shift=None,
        )

    # 7. Scalar global_scale (0-D and 1-D) overlapping outputs REJECTED.
    gs_0d = out_fp4.view(torch.uint8).reshape(-1)[:4].view(torch.float32).reshape(())
    with pytest.raises(ValueError, match="out_fp4.*global_scale"):
        _validate(
            residual=res,
            sublayer=sub,
            gate=gate,
            global_scale=gs_0d,
            residual_out=ro,
            out_fp4=out_fp4,
            out_scales=out_sf,
            bias_1d=None,
            weight=None,
            bias=None,
            next_scale=None,
            next_shift=None,
        )
    gs_1d = out_sf.view(torch.uint8).reshape(-1)[:4].view(torch.float32).reshape((1,))
    with pytest.raises(ValueError, match="out_scales.*global_scale"):
        _validate(
            residual=res,
            sublayer=sub,
            gate=gate,
            global_scale=gs_1d,
            residual_out=ro,
            out_fp4=out_fp4,
            out_scales=out_sf,
            bias_1d=None,
            weight=None,
            bias=None,
            next_scale=None,
            next_shift=None,
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize("scope", [plan_compilations, compile_only_launches])
def test_deferred_modes_return_real_tensors_and_bypass_cache_and_load_cpu(
    monkeypatch: pytest.MonkeyPatch, scope
) -> None:
    """Under plan_compilations() AND compile_only_launches(): no load_programs, no cache, retain carrier, return real tensors."""
    clear_caches()
    load_calls = 0
    compile_calls = 0
    retained_calls: list[object] = []

    def _forbid_load(val):
        nonlocal load_calls
        load_calls += 1
        raise AssertionError("load_programs() must never be called in deferred mode")

    def _spy_retain(carrier):
        retained_calls.append(carrier)
        return compile_plan.retain_program_carriers(carrier)

    def _fake_compile(_kernel, *_args, compile_spec=None, **_kwargs):
        nonlocal compile_calls
        compile_calls += 1
        assert compile_spec is not None and compile_spec.legacy is False
        pk = ProgramKey("cute", f"{compile_calls:064x}", compile_spec.kernel_id)
        return DeferredCuTeKernel(pk, ("deferred", compile_calls))

    with monkeypatch.context() as mp:
        mp.setattr(mod, "b12x_compile", _fake_compile)
        mp.setattr(mod, "load_programs", _forbid_load)
        mp.setattr(mod, "retain_program_carriers", _spy_retain)
        mp.setattr(mod, "_tensor_cuda_device", lambda _t: torch.device("cuda", 0))
        mp.setattr(torch.cuda, "is_available", lambda: False)
        mp.setattr(torch.cuda, "device_count", lambda: 0)
        mp.setattr("b12x._lib.utils.pdl.get_sm_version", lambda *_a, **_kw: 80)

        m, d = 8, 160
        res = torch.randn((m, d), dtype=torch.bfloat16)
        sub = torch.randn((m, d), dtype=torch.bfloat16)
        gate = torch.randn((2, d), dtype=torch.bfloat16)
        gs = torch.tensor([6.0], dtype=torch.float32)
        ro, out_fp4, out_sf = allocate_outputs(
            m, d, scale_layout="swizzled", device="cpu"
        )

        if scope is compile_only_launches:
            # Non-planning compile_only_launches() must still fail closed on unsupported GPUs.
            mp.setattr(mod, "is_supported", lambda *_a, **_kw: False)
            with scope(), pytest.raises(RuntimeError, match="SM120/SM121"):
                fused_adaln_gate_residual_quant_nvfp4(
                    residual=res,
                    sublayer=sub,
                    gate=gate,
                    global_scale=gs,
                    residual_out=ro,
                    out_fp4=out_fp4,
                    out_scales=out_sf,
                    norm_mode="rms",
                    scale_layout="swizzled",
                )
            assert compile_calls == 0
            mp.setattr(mod, "is_supported", lambda *_a, **_kw: True)

        with retain_compiled_programs() as retained_ctx, scope() as observed:
            ret = fused_adaln_gate_residual_quant_nvfp4(
                residual=res,
                sublayer=sub,
                gate=gate,
                global_scale=gs,
                residual_out=ro,
                out_fp4=out_fp4,
                out_scales=out_sf,
                norm_mode="rms",
                scale_layout="swizzled",
            )
            assert isinstance(ret, tuple) and len(ret) == 3
            assert ret[0] is ro and ret[1] is out_fp4 and ret[2] is out_sf
            assert load_calls == 0
            assert cache_size() == 0
            assert compile_calls == 1
            assert len(retained_calls) >= 1
            assert isinstance(retained_calls[0], DeferredCuTeKernel)
            pk = retained_calls[0].__b12x_programs__[0]
            assert pk in observed
            assert pk in program_keys(tuple(retained_ctx.owners.values()))
    clear_caches()


@pytest.mark.cpu_only
def test_cache_pod_deferred_init_dynamic_m_zero_rows_eviction_and_capture_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify POD spec, deferred Kernel init, dynamic M cache size==1, M==0 bypass, isolated eviction, and cold capture."""
    clear_caches()
    prog_key = ProgramKey(
        "cute", "d" * 64, FUSED_ADALN_GATE_RESIDUAL_QUANT_NVFP4_COMPILE_ID
    )
    init_calls = 0
    seen_specs = []
    launched_args = []
    real_init = FusedAdaLnGateResidualQuantNvfp4Kernel.__init__

    def _counting_init(self, *args, **kwargs):
        nonlocal init_calls
        init_calls += 1
        return real_init(self, *args, **kwargs)

    def _fake_compile(_kernel, *_args, compile_spec=None, **_kw):
        seen_specs.append(compile_spec)
        return CompiledCuTeProgram(lambda *_a: None, prog_key)

    with monkeypatch.context() as mp:
        mp.setattr(FusedAdaLnGateResidualQuantNvfp4Kernel, "__init__", _counting_init)
        mp.setattr(mod, "b12x_compile", _fake_compile)
        mp.setattr(mod, "current_cuda_stream", lambda: cuda.CUstream(0))
        mp.setattr(mod, "raise_if_kernel_resolution_frozen", lambda *_a, **_kw: None)
        mp.setattr(
            mod, "run_compiled", lambda raw, args: launched_args.append((raw, args))
        )
        mp.setattr(mod, "_tensor_cuda_device", lambda _t: torch.device("cuda", 0))
        mp.setattr(torch.cuda, "is_available", lambda: False)
        mp.setattr(torch.cuda, "device_count", lambda: 0)
        mp.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        mp.setattr("b12x._lib.utils.pdl.get_sm_version", lambda *_a, **_kw: 120)
        mp.setattr(mod, "is_supported", lambda *_a, **_kw: True)
        mp.setattr(torch.cuda, "device", lambda *_a, **_kw: nullcontext())

        # Isolate global program_cache registries so sibling tests are never affected.
        mod_entries = [
            entry
            for entry in program_cache._MAPPING_CACHES
            if entry[0] is mod._PROGRAM_CACHE
        ]
        assert len(mod_entries) == 1
        mp.setattr(program_cache, "_CACHES", weakref.WeakSet())
        mp.setattr(program_cache, "_MAPPING_CACHES", mod_entries)
        mp.setattr(compile_plan, "_NATIVE_JITS", set())

        # 1. M == 0 early return: zero compiles, zero launches, valid empty outputs.
        gs = torch.tensor([6.0], dtype=torch.float32)
        ro0, fp4_0, sf_0 = fused_adaln_gate_residual_quant_nvfp4(
            residual=torch.empty((0, 1536), dtype=torch.bfloat16),
            sublayer=torch.empty((0, 1536), dtype=torch.bfloat16),
            gate=torch.empty((0, 1536), dtype=torch.bfloat16),
            global_scale=gs,
            norm_mode="layer",
            scale_layout="swizzled",
        )
        assert (
            ro0.shape == (0, 1536) and fp4_0.shape == (0, 768) and sf_0.shape == (0, 96)
        )
        assert cache_size() == 0 and init_calls == 0 and len(launched_args) == 0

        # 2. First compile populates cache once; warm hit skips Kernel.__init__.
        first = compile_fused_adaln_gate_residual_quant_nvfp4(
            hidden_size=1536,
            in_dtype=torch.bfloat16,
            norm_mode="layer",
            gate_dtype=torch.bfloat16,
            scale_layout="swizzled",
            use_pdl=False,
            fast_math=False,
            vec_io=True,
            device=0,
        )
        assert init_calls == 1 and cache_size() == 1
        assert seen_specs[-1].legacy is False

        with observe_programs() as observed, retain_compiled_programs() as retained:
            second = compile_fused_adaln_gate_residual_quant_nvfp4(
                hidden_size=1536,
                in_dtype=torch.bfloat16,
                norm_mode="layer",
                gate_dtype=torch.bfloat16,
                scale_layout="swizzled",
                use_pdl=False,
                fast_math=False,
                vec_io=True,
                device=0,
            )
            assert second is first and init_calls == 1
            assert prog_key in observed
            assert prog_key in program_keys(tuple(retained.owners.values()))

            # 3. Dynamic runtime M (1, 7, 64, 256, 1024) shares ONE cache entry (cache size == 1).
            for m_val, gate_b in ((1, 1), (7, 1), (64, 4), (256, 4)):
                res = torch.randn((m_val, 1536), dtype=torch.bfloat16)
                sub = torch.randn((m_val, 1536), dtype=torch.bfloat16)
                gate = torch.randn((gate_b, 1536), dtype=torch.bfloat16)
                ro, fp4, sf = allocate_outputs(
                    m_val, 1536, scale_layout="swizzled", device="cpu"
                )
                fused_adaln_gate_residual_quant_nvfp4(
                    residual=res,
                    sublayer=sub,
                    gate=gate,
                    global_scale=gs,
                    residual_out=ro,
                    out_fp4=fp4,
                    out_scales=sf,
                    norm_mode="layer",
                    scale_layout="swizzled",
                    use_pdl=False,
                    fast_math=False,
                )
            assert cache_size() == 1 and init_calls == 1 and len(launched_args) == 4

        # 4. Eviction respects retention and removes unretained entries cleanly.
        assert program_cache.evict_unretained({prog_key}) == 0
        assert program_cache.evict_unretained(set()) == 0
        retained.owners.clear()
        del retained
        gc.collect()
        assert program_cache.evict_unretained(set()) >= 1
        assert cache_size() == 0

        # 5. Cold compile miss during CUDA Graph capture fails closed.
        mp.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        with pytest.raises(RuntimeError, match="CUDA Graph capture"):
            compile_fused_adaln_gate_residual_quant_nvfp4(hidden_size=1536, device=0)

        mp.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        mp.setattr(
            cuda,
            "cuStreamIsCapturing",
            lambda _s: (
                cuda.CUresult.CUDA_SUCCESS,
                cuda.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_ACTIVE,
            ),
        )
        with pytest.raises(RuntimeError, match="CUDA Graph capture"):
            compile_fused_adaln_gate_residual_quant_nvfp4(
                hidden_size=1536, device=0, stream=cuda.CUstream(1)
            )
    clear_caches()


@pytest.mark.cpu_only
def test_nvfp4_exact_encoding_midpoints_zero_blocks_and_dc_welford_cpu() -> None:
    """Verify exact NVFP4 bytes (0xF7, ties-to-even, zero blocks) and DC Welford stability."""
    # 1. Unit-normalized +/-1 with global_scale=6 and block scale=1 packs as 0xF7 (not 0xA2).
    unit_row = torch.tensor(
        [[1.0, -1.0] * 8], dtype=torch.float32
    )  # 16 elems = 1 block
    gs6 = torch.tensor([6.0], dtype=torch.float32)
    packed, scales = _quantize_nvfp4_blocks_torch(
        unit_row, gs6, scale_layout="linear", scale_dtype=torch.uint8
    )
    assert int(scales[0, 0].item()) == 0x38  # FP8 E4M3 1.0
    assert torch.equal(packed, torch.full((1, 8), 0xF7, dtype=torch.uint8))
    _assert_no_negative_zero_nibbles(packed)
    dq = dequantize_nvfp4_reference(packed, scales, gs6, scale_layout="linear")
    torch.testing.assert_close(dq, unit_row.to(torch.float64), atol=0.0, rtol=0.0)

    # 2. Exact E2M1 midpoint ties-to-even with global_scale=6, block_max=6 -> value_scale=1.0:
    #    0.25->0.0(0), 0.75->1.0(2), 1.25->1.0(2), 1.75->2.0(4),
    #    2.5->2.0(4), 3.5->4.0(6), 5.0->4.0(6), 6.0->6.0(7), plus negative mirrors.
    mid_vals = torch.tensor(
        [
            [
                0.25,
                0.75,
                1.25,
                1.75,
                2.5,
                3.5,
                5.0,
                6.0,
                -0.25,
                -0.75,
                -1.25,
                -1.75,
                -2.5,
                -3.5,
                -5.0,
                -6.0,
            ]
        ],
        dtype=torch.float32,
    )
    gs1 = torch.tensor([1.0], dtype=torch.float32)
    mp_pack, mp_sf = _quantize_nvfp4_blocks_torch(
        mid_vals, gs1, scale_layout="linear", scale_dtype=torch.uint8
    )
    _assert_no_negative_zero_nibbles(mp_pack)
    mp_dq = dequantize_nvfp4_reference(mp_pack, mp_sf, gs1, scale_layout="linear")
    expected_ties = torch.tensor(
        [
            [
                0.0,
                1.0,
                1.0,
                2.0,
                2.0,
                4.0,
                4.0,
                6.0,
                0.0,
                -1.0,
                -1.0,
                -2.0,
                -2.0,
                -4.0,
                -4.0,
                -6.0,
            ]
        ],
        dtype=torch.float64,
    )
    torch.testing.assert_close(mp_dq, expected_ties, atol=0.0, rtol=0.0)

    # 3. Zero blocks & zero global_scale -> all-zero scales and packed bytes.
    zeros = torch.zeros((3, 48), dtype=torch.bfloat16)
    r0, fp0, sf0 = fused_adaln_gate_residual_quant_nvfp4_reference(
        residual=zeros,
        sublayer=zeros,
        gate=torch.ones((1, 48), dtype=torch.bfloat16),
        global_scale=gs6,
        norm_mode="layer",
        scale_layout="swizzled",
    )
    assert int(fp0.sum().item()) == 0 and int(sf0.view(torch.uint8).sum().item()) == 0
    _assert_swizzled_padding_zero(sf0, m=3, d=48)

    # 4. Anchor-shifted Chan Welford stability under large DC offset (1000.0 + 1e-3 residual).
    gen = torch.Generator(device="cpu").manual_seed(2026)
    for d in (48, 80, 160, 1536):
        row = torch.full((d,), 1000.0, dtype=torch.float32) + (
            torch.randn((d,), generator=gen, dtype=torch.float32) * 1e-3
        )
        ref_mean = float(row.to(torch.float64).mean().item())
        ref_var = float(((row.to(torch.float64) - ref_mean) ** 2).mean().item())
        chan_mean, chan_var = _simulate_anchor_chan_welford_fp32(row, hidden_size=d)
        assert abs(chan_mean - ref_mean) < 1e-4
        assert abs(chan_var - ref_var) / ref_var < 1e-5
        naive_var = float(((row * row).mean() - row.mean() ** 2).item())
        assert abs(naive_var - ref_var) / ref_var >= 0.99

        # Constant row yields exact 0.0 variance.
        c_mean, c_var = _simulate_anchor_chan_welford_fp32(
            torch.full((d,), 7.5, dtype=torch.float32), hidden_size=d
        )
        assert c_mean == 7.5 and c_var == 0.0


@pytest.mark.cpu_only
@pytest.mark.parametrize("norm_mode", ["layer", "rms"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("scale_layout", ["linear", "swizzled"])
@pytest.mark.parametrize("m,d,batch_size", [(1, 48, 1), (7, 80, 1), (8, 160, 4)])
def test_reference_and_benchmark_helpers_cpu(
    norm_mode: str,
    dtype: torch.dtype,
    scale_layout: str,
    m: int,
    d: int,
    batch_size: int,
) -> None:
    """Invoke reference and benchmark unfused helpers directly on CPU vs independent FP64 oracle."""
    gen = torch.Generator(device="cpu").manual_seed(303 + m + d)
    res = torch.randn((m, d), generator=gen, dtype=torch.float32).to(dtype)
    sub = (torch.randn((m, d), generator=gen, dtype=torch.float32) * 0.5).to(dtype)
    gate = (
        0.5 + 0.2 * torch.randn((batch_size, d), generator=gen, dtype=torch.float32)
    ).to(dtype)
    b1d = (0.05 * torch.randn((d,), generator=gen, dtype=torch.float32)).to(dtype)
    w = (1.0 + 0.1 * torch.randn((d,), generator=gen, dtype=torch.float32)).to(dtype)
    b = (0.05 * torch.randn((d,), generator=gen, dtype=torch.float32)).to(dtype)
    nsc = (0.1 * torch.randn((batch_size, d), generator=gen, dtype=torch.float32)).to(
        dtype
    )
    nsh = (0.1 * torch.randn((batch_size, d), generator=gen, dtype=torch.float32)).to(
        dtype
    )
    gs = torch.tensor([6.0], dtype=torch.float32)

    oracle_res, oracle_y = _independent_fp64_oracle(
        residual=res,
        sublayer=sub,
        gate=gate,
        bias_1d=b1d,
        weight=w,
        bias=b,
        next_scale=nsc,
        next_shift=nsh,
        norm_mode=norm_mode,
        eps=1e-5,
    )

    ref_res, ref_fp4, ref_sf = bench_mod._reference(
        residual=res,
        sublayer=sub,
        gate=gate,
        global_scale=gs,
        bias_1d=b1d,
        weight=w,
        bias=b,
        next_scale=nsc,
        next_shift=nsh,
        norm_mode=norm_mode,
        eps=1e-5,
        scale_layout=scale_layout,
    )
    torch.testing.assert_close(ref_res, oracle_res, atol=0.0, rtol=0.0)
    _assert_no_negative_zero_nibbles(ref_fp4)
    if scale_layout == "swizzled":
        _assert_swizzled_padding_zero(ref_sf, m=m, d=d)
    ref_dq = dequantize_nvfp4_reference(ref_fp4, ref_sf, gs, scale_layout=scale_layout)
    rel_l2 = float((ref_dq - oracle_y).norm() / oracle_y.norm().clamp_min(1e-6))
    assert rel_l2 < 0.15

    # Invoke benchmark _unfused directly on CPU.
    eager_res, eager_fp4, eager_sf = bench_mod._unfused(
        residual=res,
        sublayer=sub,
        gate=gate,
        global_scale=gs,
        bias_1d=b1d,
        weight=w,
        bias=b,
        next_scale=nsc,
        next_shift=nsh,
        norm_mode=norm_mode,
        eps=1e-5,
        scale_layout=scale_layout,
    )
    eager_dq = dequantize_nvfp4_reference(
        eager_fp4, eager_sf, gs, scale_layout=scale_layout
    )
    rel_eager = float((eager_dq - oracle_y).norm() / oracle_y.norm().clamp_min(1e-6))
    assert rel_eager < 0.16
    torch.testing.assert_close(eager_res, oracle_res, atol=2e-2, rtol=2e-2)


@pytest.mark.cpu_only
def test_benchmark_unfused_b12x_support_and_dry_run_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify shipping-baseline gating, _unfused_b12x CPU boundary, and --dry-run JSON."""
    from benchmarks.experimental.b12x import common as bench_common

    # Shipping b12x NVFP4 TMA requires BF16, M%128==0, D%128==0, swizzled scales.
    ok_case = bench_mod.BenchCase("ok", 256, 1536, "bf16", "layer", 4)
    assert bench_mod._b12x_unfused_support(ok_case) == (True, None)
    for bad_case in (
        bench_mod.BenchCase("bad_m", 64, 1536, "bf16", "layer", 4),
        bench_mod.BenchCase("bad_d", 256, 80, "bf16", "layer", 4),
        bench_mod.BenchCase("bad_dt", 256, 1536, "fp16", "layer", 4),
        bench_mod.BenchCase(
            "bad_layout", 256, 1536, "bf16", "layer", 4, scale_layout="linear"
        ),
    ):
        ok, reason = bench_mod._b12x_unfused_support(bad_case)
        assert ok is False and reason is not None

    # Exercise _unfused_b12x helper up to the nvfp4.run GPU boundary on CPU.
    class _FakeOutputs:
        def __init__(self, m: int, d: int):
            self.packed_a_storage = torch.zeros((1, m, d // 2), dtype=torch.uint8)
            s_rows, s_cols = scale_storage_shape(m, d, scale_layout="swizzled")
            self.scale_flat = torch.zeros((s_rows * s_cols,), dtype=torch.uint8)

    captured_y: list[torch.Tensor] = []

    def _stub_nvfp4_run(*, plan, x, global_scale, outputs):
        captured_y.append(x)
        fp4_p, sf_p = _quantize_nvfp4_blocks_torch(
            x.float(), global_scale, scale_layout="swizzled", scale_dtype=torch.uint8
        )
        outputs.packed_a_storage[0].copy_(fp4_p)
        outputs.scale_flat.copy_(sf_p.reshape(-1))

    with monkeypatch.context() as mp:
        mp.setattr(bench_mod.nvfp4, "run", _stub_nvfp4_run)
        res = torch.randn((8, 48), dtype=torch.bfloat16)
        sub = torch.randn((8, 48), dtype=torch.bfloat16)
        gate = torch.randn((2, 48), dtype=torch.bfloat16)
        gs = torch.tensor([6.0], dtype=torch.float32)
        outs = _FakeOutputs(8, 48)
        b_res, b_fp4, b_sf = bench_mod._unfused_b12x(
            plan=object(),
            outputs=outs,
            residual=res,
            sublayer=sub,
            gate=gate,
            global_scale=gs,
            norm_mode="rms",
            eps=1e-5,
        )
        assert len(captured_y) == 1 and captured_y[0].dtype == torch.bfloat16
        assert b_res.shape == (8, 48) and b_fp4.shape == (8, 24)
        assert b_sf.numel() == 128 * 4

    # Verify --dry-run (warm & cold L2, nested --json-out parent creation, zero GPU queries).
    def _forbid_gpu(*_a, **_kw):
        raise AssertionError("dry-run must not query CUDA or HardwareInfo")

    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "get_device_properties", _forbid_gpu)
        mp.setattr(torch.cuda, "current_device", _forbid_gpu)
        mp.setattr(bench_common, "get_hardware_info", _forbid_gpu)
        with tempfile.TemporaryDirectory() as tmp:
            warm_json = Path(tmp) / "nested" / "warm" / "out.json"
            bench_mod.main(
                ["--dry-run", "--filter", "tail_", "--json-out", str(warm_json)]
            )
            warm_data = json.loads(warm_json.read_text(encoding="utf-8"))
            assert warm_data["mode"] == "dry_run"
            assert warm_data["cold_l2"] is False
            assert warm_data["l2_flush_bytes"] == 0
            assert warm_data["fast_math"] is False
            assert len(warm_data["cases"]) == 3

            cold_json = Path(tmp) / "nested" / "cold" / "out.json"
            bench_mod.main(
                [
                    "--dry-run",
                    "--cold-l2",
                    "--warmup",
                    "0",
                    "--filter",
                    "dit_m256_d1536",
                    "--json-out",
                    str(cold_json),
                ]
            )
            cold_data = json.loads(cold_json.read_text(encoding="utf-8"))
            assert cold_data["mode"] == "dry_run"
            assert cold_data["cold_l2"] is True
            assert cold_data["l2_flush_bytes"] > 0
            assert cold_data["warmup"] == 0
            assert cold_data["fast_math"] is False


# ---------------------------------------------------------------------------
# Offline sm_120a PTX Compilation & Structural Verification (CPU-only!)
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_pdl_early_release_producer_offline_sm120a_ptx_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Offline sm_120a compile of early-release producer: launch_dependents < nanosleep < st.global."""
    producer = _EarlyReleasePdlProducerKernel(sleep_steps=4, sleep_ns=500_000)
    args = (
        make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
        Int32(64),
    )
    with tempfile.TemporaryDirectory() as tmp:
        ptx = _offline_compile_to_ptx(producer, args, Path(tmp), monkeypatch)
    lines = _extract_kernel_entry_lines(ptx)
    rel_idx = [
        i for i, ln in enumerate(lines) if "griddepcontrol.launch_dependents" in ln
    ]
    sleep_idx = [i for i, ln in enumerate(lines) if "nanosleep.u32" in ln]
    st_idx = [i for i, ln in enumerate(lines) if "st.global" in ln]
    assert rel_idx and sleep_idx and st_idx
    assert rel_idx[0] < sleep_idx[0] < st_idx[0]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "cfg",
    [
        dict(
            hidden_size=48,
            in_dtype="bf16",
            norm_mode="layer",
            gate_dtype="bf16",
            bias_1d_dtype="bf16",
            weight_dtype="bf16",
            bias_dtype="bf16",
            next_scale_dtype="bf16",
            next_shift_dtype="bf16",
            scale_layout="swizzled",
            use_pdl=True,
            fast_math=False,
            vec_io=True,
        ),
        dict(
            hidden_size=80,
            in_dtype="fp16",
            norm_mode="rms",
            gate_dtype="fp16",
            bias_1d_dtype=None,
            weight_dtype="fp32",
            bias_dtype=None,
            next_scale_dtype="fp16",
            next_shift_dtype="fp16",
            scale_layout="linear",
            use_pdl=True,
            fast_math=False,
            vec_io=False,
        ),
        dict(
            hidden_size=160,
            in_dtype="bf16",
            norm_mode="layer",
            gate_dtype="fp32",
            bias_1d_dtype="fp32",
            weight_dtype=None,
            bias_dtype=None,
            next_scale_dtype="bf16",
            next_shift_dtype=None,
            scale_layout="swizzled",
            use_pdl=False,
            fast_math=False,
            vec_io=True,
        ),
        dict(
            hidden_size=1536,
            in_dtype="bf16",
            norm_mode="layer",
            gate_dtype="bf16",
            bias_1d_dtype="bf16",
            weight_dtype=None,
            bias_dtype=None,
            next_scale_dtype="bf16",
            next_shift_dtype="bf16",
            scale_layout="swizzled",
            use_pdl=True,
            fast_math=False,
            vec_io=True,
        ),
        dict(
            hidden_size=3072,
            in_dtype="bf16",
            norm_mode="rms",
            gate_dtype="bf16",
            bias_1d_dtype="bf16",
            weight_dtype="bf16",
            bias_dtype="bf16",
            next_scale_dtype="bf16",
            next_shift_dtype="bf16",
            scale_layout="swizzled",
            use_pdl=True,
            fast_math=True,
            vec_io=True,
        ),
        dict(
            hidden_size=5120,
            in_dtype="fp16",
            norm_mode="layer",
            gate_dtype="fp16",
            bias_1d_dtype="fp16",
            weight_dtype="fp16",
            bias_dtype="fp16",
            next_scale_dtype="fp16",
            next_shift_dtype="fp16",
            scale_layout="swizzled",
            use_pdl=False,
            fast_math=True,
            vec_io=True,
        ),
        # Two-pass large-width fallback (> 8192)
        dict(
            hidden_size=10240,
            in_dtype="bf16",
            norm_mode="layer",
            gate_dtype="bf16",
            bias_1d_dtype="bf16",
            weight_dtype="bf16",
            bias_dtype=None,
            next_scale_dtype="bf16",
            next_shift_dtype="bf16",
            scale_layout="linear",
            use_pdl=True,
            fast_math=False,
            vec_io=True,
        ),
    ],
)
def test_offline_sm120a_compile_ptx_invariants_cpu(
    cfg: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Offline sm_120a PTX verification: e2m1x2, PDL ordering, zero ld.global.nc / ld.global.b16, fast_math."""
    kernel = FusedAdaLnGateResidualQuantNvfp4Kernel(**cfg)
    compile_args = make_compile_args(
        in_dtype=kernel.in_dtype,
        gate_dtype=kernel.gate_dtype,
        bias_1d_dtype=kernel.bias_1d_dtype,
        weight_dtype=kernel.weight_dtype,
        bias_dtype=kernel.bias_dtype,
        next_scale_dtype=kernel.next_scale_dtype,
        next_shift_dtype=kernel.next_shift_dtype,
        vec_io=kernel.vec_io,
    )
    with tempfile.TemporaryDirectory() as tmp:
        ptx = _offline_compile_to_ptx(kernel, compile_args, Path(tmp), monkeypatch)

    # Hardware SM120 NVFP4 conversion instruction MUST be emitted.
    assert "cvt.rn.satfinite.e2m1x2.f32" in ptx
    # Coherent global loads ONLY: zero ld.global.nc AND zero ld.global.b16.
    assert "ld.global.nc" not in ptx
    assert "ld.global.b16" not in ptx

    lines = _extract_kernel_entry_lines(ptx)
    wait_idx = [i for i, ln in enumerate(lines) if "griddepcontrol.wait" in ln]
    rel_idx = [
        i for i, ln in enumerate(lines) if "griddepcontrol.launch_dependents" in ln
    ]
    ld_idx = [i for i, ln in enumerate(lines) if "ld.global" in ln]
    st_idx = [i for i, ln in enumerate(lines) if "st.global" in ln]
    assert ld_idx and st_idx

    if kernel.use_pdl:
        assert wait_idx and rel_idx
        assert wait_idx[0] < ld_idx[0], (
            "griddepcontrol.wait must precede first ld.global"
        )
        assert wait_idx[0] < st_idx[0], (
            "griddepcontrol.wait must precede first st.global"
        )
        assert st_idx[-1] < rel_idx[-1], (
            "griddepcontrol.launch_dependents must follow last st.global"
        )
    else:
        assert not wait_idx
        assert not rel_idx

    if kernel.fast_math:
        assert "rsqrt.approx" in ptx
    else:
        assert "div.rn.f32" in ptx
        assert "sqrt.rn.f32" in ptx
        assert "rsqrt.approx" not in ptx


# ---------------------------------------------------------------------------
# SM120 GPU Hardware Tests (skipped on CPU-only hosts; ready for SM120 window)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "m,d,dtype,norm_mode,scale_layout,batch_size,has_b1d,has_aff,has_adaln,use_pdl,fast_math",
    [
        # Zero rows & tail widths (48, 80, 160)
        (0, 48, torch.bfloat16, "layer", "swizzled", 0, True, True, True, False, False),
        (1, 48, torch.bfloat16, "layer", "swizzled", 1, True, True, True, True, False),
        (7, 80, torch.float16, "rms", "linear", 1, False, True, True, True, False),
        (
            64,
            160,
            torch.bfloat16,
            "layer",
            "swizzled",
            4,
            True,
            False,
            True,
            False,
            False,
        ),
        # Target DiT widths across M, BF16/FP16, RMSNorm/LayerNorm, linear/swizzled, PDL on/off
        (
            64,
            1536,
            torch.bfloat16,
            "layer",
            "swizzled",
            4,
            True,
            False,
            True,
            True,
            False,
        ),
        (
            256,
            2560,
            torch.bfloat16,
            "rms",
            "swizzled",
            4,
            True,
            True,
            True,
            True,
            False,
        ),
        (
            256,
            3072,
            torch.float16,
            "layer",
            "swizzled",
            8,
            True,
            True,
            True,
            False,
            False,
        ),
        (64, 3840, torch.bfloat16, "rms", "linear", 4, False, True, False, True, True),
        (
            64,
            1536,
            torch.bfloat16,
            "layer",
            "swizzled",
            4,
            True,
            True,
            True,
            True,
            True,
        ),
        (
            256,
            4096,
            torch.bfloat16,
            "layer",
            "swizzled",
            8,
            True,
            True,
            True,
            True,
            False,
        ),
        (
            64,
            5120,
            torch.bfloat16,
            "rms",
            "swizzled",
            4,
            True,
            False,
            True,
            False,
            False,
        ),
        # Two-pass large-width fallback (> 8192)
        (
            4,
            10240,
            torch.bfloat16,
            "layer",
            "linear",
            2,
            True,
            True,
            True,
            False,
            False,
        ),
    ],
)
def test_gpu_parity_matrix_and_padding_zeroing(
    m: int,
    d: int,
    dtype: torch.dtype,
    norm_mode: str,
    scale_layout: str,
    batch_size: int,
    has_b1d: bool,
    has_aff: bool,
    has_adaln: bool,
    use_pdl: bool,
    fast_math: bool,
) -> None:
    device = require_b12x()
    torch.manual_seed(123 + m + d)
    res = torch.randn((m, d), dtype=torch.float32, device=device).to(dtype)
    sub = (torch.randn((m, d), dtype=torch.float32, device=device) * 0.5).to(dtype)
    gate = (
        0.5 + 0.25 * torch.randn((batch_size, d), dtype=torch.float32, device=device)
    ).to(dtype)
    b1d = (
        (0.05 * torch.randn((d,), dtype=torch.float32, device=device)).to(dtype)
        if has_b1d
        else None
    )
    w = (
        (1.0 + 0.1 * torch.randn((d,), dtype=torch.float32, device=device)).to(dtype)
        if has_aff
        else None
    )
    b = (
        (0.05 * torch.randn((d,), dtype=torch.float32, device=device)).to(dtype)
        if has_aff
        else None
    )
    nsc = (
        (0.1 * torch.randn((batch_size, d), dtype=torch.float32, device=device)).to(
            dtype
        )
        if has_adaln
        else None
    )
    nsh = (
        (0.1 * torch.randn((batch_size, d), dtype=torch.float32, device=device)).to(
            dtype
        )
        if has_adaln
        else None
    )
    gs = torch.tensor([6.0], dtype=torch.float32, device=device)

    ro, out_fp4, out_sf = allocate_outputs(
        m, d, dtype=dtype, scale_layout=scale_layout, device=device
    )
    ro.fill_(-9.0)
    out_fp4.fill_(0xA5)
    out_sf.view(torch.uint8).fill_(0x5A)

    fused_adaln_gate_residual_quant_nvfp4(
        residual=res,
        sublayer=sub,
        gate=gate,
        global_scale=gs,
        bias_1d=b1d,
        residual_out=ro,
        weight=w,
        bias=b,
        next_scale=nsc,
        next_shift=nsh,
        out_fp4=out_fp4,
        out_scales=out_sf,
        norm_mode=norm_mode,
        eps=1e-5,
        scale_layout=scale_layout,
        use_pdl=use_pdl,
        fast_math=fast_math,
    )
    torch.cuda.synchronize(device)

    ref_res, ref_fp4, ref_sf = fused_adaln_gate_residual_quant_nvfp4_reference(
        residual=res,
        sublayer=sub,
        gate=gate,
        global_scale=gs,
        bias_1d=b1d,
        weight=w,
        bias=b,
        next_scale=nsc,
        next_shift=nsh,
        norm_mode=norm_mode,
        eps=1e-5,
        scale_layout=scale_layout,
    )
    if m == 0:
        assert ro.shape == (0, d) and out_fp4.shape == (0, d // 2)
        return

    _assert_residual_within_1_ulp(ro, ref_res)
    _assert_no_negative_zero_nibbles(out_fp4)
    if scale_layout == "swizzled":
        _assert_swizzled_padding_zero(out_sf.cpu(), m=m, d=d)

    got_dq = dequantize_nvfp4_reference(out_fp4, out_sf, gs, scale_layout=scale_layout)
    ref_dq = dequantize_nvfp4_reference(ref_fp4, ref_sf, gs, scale_layout=scale_layout)
    rel_l2 = float((got_dq - ref_dq).norm() / ref_dq.norm().clamp_min(1e-6))
    assert rel_l2 < (0.015 if not fast_math else 0.03), f"rel_l2={rel_l2}"


def test_gpu_inplace_residual_unaligned_and_dynamic_m_cache_size_one() -> None:
    """Verify exact in-place residual_out, unaligned slice fallback, and cache size == 1."""
    device = require_b12x()
    clear_caches()
    d = 1536
    gs = torch.tensor([6.0], dtype=torch.float32, device=device)

    # 1. Dynamic M sharing ONE cache entry + exact in-place residual_out is residual.
    for m, b in ((1, 1), (7, 1), (64, 4), (256, 4), (1024, 8)):
        res = torch.randn((m, d), dtype=torch.bfloat16, device=device)
        res_orig = res.clone()
        sub = torch.randn((m, d), dtype=torch.bfloat16, device=device) * 0.5
        gate = torch.randn((b, d), dtype=torch.bfloat16, device=device) * 0.5
        _, out_fp4, out_sf = allocate_outputs(
            m, d, scale_layout="swizzled", device=device
        )
        fused_adaln_gate_residual_quant_nvfp4(
            residual=res,
            sublayer=sub,
            gate=gate,
            global_scale=gs,
            residual_out=res,
            out_fp4=out_fp4,
            out_scales=out_sf,
            norm_mode="layer",
            scale_layout="swizzled",
            use_pdl=False,
        )
        torch.cuda.synchronize(device)
        ref_res, ref_fp4, ref_sf = fused_adaln_gate_residual_quant_nvfp4_reference(
            residual=res_orig,
            sublayer=sub,
            gate=gate,
            global_scale=gs,
            norm_mode="layer",
            scale_layout="swizzled",
        )
        _assert_residual_within_1_ulp(res, ref_res)
        got_dq = dequantize_nvfp4_reference(
            out_fp4, out_sf, gs, scale_layout="swizzled"
        )
        ref_dq = dequantize_nvfp4_reference(
            ref_fp4, ref_sf, gs, scale_layout="swizzled"
        )
        assert float((got_dq - ref_dq).norm() / ref_dq.norm().clamp_min(1e-6)) < 0.015
    assert cache_size() == 1

    # 2. Genuine misaligned contiguous slice (2-byte offset -> vec_io=False scalar path).
    m_u, d_u = 4, 48
    buf_r = torch.randn((m_u * d_u + 1,), dtype=torch.bfloat16, device=device)
    buf_s = torch.randn((m_u * d_u + 1,), dtype=torch.bfloat16, device=device)
    res_unaligned = buf_r[1:].view(m_u, d_u)
    sub_unaligned = buf_s[1:].view(m_u, d_u)
    assert (res_unaligned.data_ptr() & 15) != 0
    gate_u = torch.ones((1, d_u), dtype=torch.bfloat16, device=device)
    ro_u, fp4_u, sf_u = allocate_outputs(m_u, d_u, scale_layout="linear", device=device)
    fused_adaln_gate_residual_quant_nvfp4(
        residual=res_unaligned,
        sublayer=sub_unaligned,
        gate=gate_u,
        global_scale=gs,
        residual_out=ro_u,
        out_fp4=fp4_u,
        out_scales=sf_u,
        norm_mode="layer",
        scale_layout="linear",
        use_pdl=False,
    )
    torch.cuda.synchronize(device)
    ref_ro, ref_fp4, ref_sf = fused_adaln_gate_residual_quant_nvfp4_reference(
        residual=res_unaligned,
        sublayer=sub_unaligned,
        gate=gate_u,
        global_scale=gs,
        norm_mode="layer",
        scale_layout="linear",
    )
    _assert_residual_within_1_ulp(ro_u, ref_ro)
    got_dq = dequantize_nvfp4_reference(fp4_u, sf_u, gs, scale_layout="linear")
    ref_dq = dequantize_nvfp4_reference(ref_fp4, ref_sf, gs, scale_layout="linear")
    assert float((got_dq - ref_dq).norm() / ref_dq.norm().clamp_min(1e-6)) < 0.015


def test_gpu_shipping_b12x_nvfp4_tma_wire_format_parity() -> None:
    """Compare wire format against shipping b12x.quantization.nvfp4 TMA (justified BF16 bound)."""
    device = require_b12x()
    m, d = 256, 1536
    torch.manual_seed(77)
    res = torch.randn((m, d), dtype=torch.bfloat16, device=device)
    sub = torch.randn((m, d), dtype=torch.bfloat16, device=device) * 0.5
    gate = torch.randn((4, d), dtype=torch.bfloat16, device=device) * 0.5
    gs = torch.tensor([6.0], dtype=torch.float32, device=device)

    ro, out_fp4, out_sf = allocate_outputs(m, d, scale_layout="swizzled", device=device)
    fused_adaln_gate_residual_quant_nvfp4(
        residual=res,
        sublayer=sub,
        gate=gate,
        global_scale=gs,
        residual_out=ro,
        out_fp4=out_fp4,
        out_scales=out_sf,
        norm_mode="layer",
        eps=1e-5,
        scale_layout="swizzled",
        use_pdl=False,
    )
    torch.cuda.synchronize(device)

    # Unfused BF16-intermediate -> shipping b12x TMA quantizer.
    _, y_bf16 = bench_mod._apply_native_boundary_stage(
        residual=res,
        sublayer=sub,
        gate=gate,
        bias_1d=None,
        weight=None,
        bias=None,
        next_scale=None,
        next_shift=None,
        norm_mode="layer",
        eps=1e-5,
    )
    nv_plan = nvfp4.plan(m, d)
    nv_outs = nvfp4.allocate_outputs(nv_plan, device=device)
    req = nv_plan.request(
        name="tma_parity",
        prepare_call=lambda state: PreparedCall(
            run=lambda: state.run(y_bf16, gs, nv_outs),
            owners=(y_bf16, gs, nv_outs.packed_a_storage, nv_outs.scale_storage),
        ),
    )
    with PreparationSession(
        device=device, autotune=False, reclaim_programs=False
    ) as sess:
        sess.prepare((req,))
        sess.freeze()
        nvfp4.run(plan=nv_plan, x=y_bf16, global_scale=gs, outputs=nv_outs)
        torch.cuda.synchronize(device)

    fused_dq = dequantize_nvfp4_reference(out_fp4, out_sf, gs, scale_layout="swizzled")
    tma_dq = dequantize_nvfp4_reference(
        nv_outs.packed_a_storage.view(m, d // 2),
        nv_outs.scale_flat,
        gs,
        scale_layout="swizzled",
    )
    # E2M1 has 12.5%-33% bin spacing so BF16-intermediate rounding flips occasional
    # boundary elements (~3.3% rel_l2); bound at 0.06 confirms identical MMA wire layout.
    rel_diff = float((fused_dq - tma_dq).norm() / tma_dq.norm().clamp_min(1e-6))
    assert rel_diff < 0.06, f"fused vs shipping TMA rel_diff={rel_diff}"


def test_gpu_pdl_early_release_producer_eager_and_3_graph_replays() -> None:
    """Prove PDL griddepcontrol.wait ordering under early-release producer (eager + 3 graph replays)."""
    device = require_b12x()
    m, d = 16, 160
    n_words = (m * d) // 2  # BF16 pairs per uint32 word

    producer = _EarlyReleasePdlProducerKernel(sleep_steps=6, sleep_ns=1_000_000)
    with torch.cuda.device(device):
        prod_compiled = cute.compile(
            producer,
            make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
            Int32(n_words),
            current_cuda_stream(),
        )
    compile_fused_adaln_gate_residual_quant_nvfp4(
        hidden_size=d,
        in_dtype=torch.bfloat16,
        norm_mode="layer",
        gate_dtype=torch.bfloat16,
        scale_layout="swizzled",
        use_pdl=True,
        fast_math=False,
        device=device,
    )

    res = torch.randn((m, d), dtype=torch.bfloat16, device=device)
    sub_dst = torch.empty((m, d), dtype=torch.bfloat16, device=device)
    sub_src = torch.empty((m, d), dtype=torch.bfloat16, device=device)
    gate = torch.ones((1, d), dtype=torch.bfloat16, device=device)
    gs = torch.tensor([6.0], dtype=torch.float32, device=device)
    ro, out_fp4, out_sf = allocate_outputs(m, d, scale_layout="swizzled", device=device)

    def _fill_distinct(step: int) -> None:
        sub_src.copy_(_producer_input(m, d, step, device))
        # Poison consumer input buffer before launch; missed wait reads -50.0 instead of sub_src.
        sub_dst.fill_(-50.0)
        ro.fill_(-7.0)
        out_fp4.fill_(0xA5)
        out_sf.view(torch.uint8).fill_(0x5A)

    def _run_pair() -> None:
        stream = current_cuda_stream()
        prod_compiled(
            make_ptr(
                Uint32, int(sub_dst.data_ptr()), cute.AddressSpace.gmem, assumed_align=4
            ),
            make_ptr(
                Uint32, int(sub_src.data_ptr()), cute.AddressSpace.gmem, assumed_align=4
            ),
            Int32(n_words),
            stream,
        )
        fused_adaln_gate_residual_quant_nvfp4(
            residual=res,
            sublayer=sub_dst,
            gate=gate,
            global_scale=gs,
            residual_out=ro,
            out_fp4=out_fp4,
            out_scales=out_sf,
            norm_mode="layer",
            scale_layout="swizzled",
            use_pdl=True,
            fast_math=False,
        )

    # 1. Eager launch proof.
    _fill_distinct(0)
    _run_pair()
    torch.cuda.synchronize(device)
    ref_ro, ref_fp4, ref_sf = fused_adaln_gate_residual_quant_nvfp4_reference(
        residual=res, sublayer=sub_src, gate=gate, global_scale=gs, norm_mode="layer"
    )
    _assert_residual_within_1_ulp(ro, ref_ro)
    got_dq = dequantize_nvfp4_reference(out_fp4, out_sf, gs, scale_layout="swizzled")
    ref_dq = dequantize_nvfp4_reference(ref_fp4, ref_sf, gs, scale_layout="swizzled")
    assert float((got_dq - ref_dq).norm() / ref_dq.norm().clamp_min(1e-6)) < 0.015

    # 2. CUDA Graph capture + 3 distinct replays with proper cross-stream sync.
    replay_stream = torch.cuda.Stream(device=device)
    graph = torch.cuda.CUDAGraph()
    _fill_distinct(1)
    replay_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(replay_stream):
        with torch.cuda.graph(graph, stream=replay_stream):
            _run_pair()
    replay_stream.synchronize()

    try:
        for step in (2, 3, 4):
            _fill_distinct(step)
            replay_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(replay_stream):
                graph.replay()
            replay_stream.synchronize()

            ref_ro_s, ref_fp4_s, ref_sf_s = (
                fused_adaln_gate_residual_quant_nvfp4_reference(
                    residual=res,
                    sublayer=sub_src,
                    gate=gate,
                    global_scale=gs,
                    norm_mode="layer",
                )
            )
            _assert_residual_within_1_ulp(ro, ref_ro_s)
            got_dq_s = dequantize_nvfp4_reference(
                out_fp4, out_sf, gs, scale_layout="swizzled"
            )
            ref_dq_s = dequantize_nvfp4_reference(
                ref_fp4_s, ref_sf_s, gs, scale_layout="swizzled"
            )
            assert (
                float((got_dq_s - ref_dq_s).norm() / ref_dq_s.norm().clamp_min(1e-6))
                < 0.015
            )
    finally:
        graph.reset()


@pytest.mark.cpu_only
def test_compile_spec_is_cross_rank_invariant_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Device ordinal must not appear in KernelCompileSpec so multi-GPU ranks share disk cache."""
    clear_caches()
    seen_specs = []
    prog_key = ProgramKey(
        "cute", "e" * 64, FUSED_ADALN_GATE_RESIDUAL_QUANT_NVFP4_COMPILE_ID
    )

    def _fake_compile(_kernel, *_args, compile_spec=None, **_kw):
        seen_specs.append(compile_spec)
        return CompiledCuTeProgram(lambda *_a: None, prog_key)

    with monkeypatch.context() as mp:
        mp.setattr(mod, "b12x_compile", _fake_compile)
        mp.setattr(mod, "current_cuda_stream", lambda: cuda.CUstream(0))
        mp.setattr(mod, "raise_if_kernel_resolution_frozen", lambda *_a, **_kw: None)
        mp.setattr(mod, "is_supported", lambda *_a, **_kw: True)
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setattr(torch.cuda, "device_count", lambda: 4)
        mp.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        mp.setattr("b12x._lib.utils.pdl.get_sm_version", lambda *_a, **_kw: 120)
        mp.setattr(torch.cuda, "device", lambda *_a, **_kw: nullcontext())

        c0 = compile_fused_adaln_gate_residual_quant_nvfp4(
            hidden_size=1536,
            in_dtype=torch.bfloat16,
            norm_mode="layer",
            gate_dtype=torch.bfloat16,
            scale_layout="swizzled",
            use_pdl=False,
            fast_math=False,
            vec_io=True,
            device=torch.device("cuda", 0),
        )
        c3 = compile_fused_adaln_gate_residual_quant_nvfp4(
            hidden_size=1536,
            in_dtype=torch.bfloat16,
            norm_mode="layer",
            gate_dtype=torch.bfloat16,
            scale_layout="swizzled",
            use_pdl=False,
            fast_math=False,
            vec_io=True,
            device=torch.device("cuda", 3),
        )
        assert len(seen_specs) == 2
        assert c0.spec == c3.spec
        assert seen_specs[0] == seen_specs[1]
        assert seen_specs[0].legacy is False
        assert cache_size() == 2
    clear_caches()
