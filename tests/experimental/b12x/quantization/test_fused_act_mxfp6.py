# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, offline SM120a PTX, and SM120 GPU tests for FusedActMxfp6Kernel."""

from __future__ import annotations

from contextlib import nullcontext
import json
from pathlib import Path
import re
from unittest.mock import Mock

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op
import pytest
import torch
import torch.nn.functional as F

from b12x._lib import compile_plan, program_cache
from b12x._lib.compile_plan import DeferredCuTeKernel, ProgramKey, program_keys
from b12x._lib.fp6 import (
    FLOAT6_E2M3_MAX,
    FLOAT6_E3M2_MAX,
    FLOAT8_E4M3_MAX,
    _decode_fp6_e3m2,
    _ue8m0_scale_from_block_max,
    dequant_mxfp6_torch,
    pack_4_fp6_codes,
    pack_fp6_codes_tensor,
    unpack_fp6_packed_tensor,
)
from b12x._lib.intrinsics.memory import ld_global_u32, st_global_u32
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr
from b12x.quantization import _fused_act_mxfp6 as mod
from b12x.quantization._fused_act_mxfp6 import (
    FusedActMxfp6Kernel,
    MXFP6_BLOCK_SIZE,
    MXFP6_E3M2_MAX,
    allocate_fused_act_mxfp6_outputs,
    clear_caches,
    compile_fused_act_mxfp6,
    fused_act_mxfp6,
    is_supported,
    mxfp6_output_shapes,
)
from b12x.quantization._fused_act_mxfp6_reference import (
    dequantize_mxfp6,
    fused_act_mxfp6_reference,
)
from benchmarks.experimental.b12x import bench_fused_act_mxfp6 as bench_mod
from benchmarks.experimental.b12x import common as bench_common


# ---------------------------------------------------------------------------
# Module-level PDL early-release producer kernel (required under annotations)
# ---------------------------------------------------------------------------


@dsl_user_op
def _nanosleep_u32(ns: Uint32, *, loc=None, ip=None) -> None:
    """Emit PTX ``nanosleep.u32`` for bounded (<= 1 ms) delay steps."""
    llvm.inline_asm(
        None,
        [Uint32(ns).ir_value(loc=loc, ip=ip)],
        "nanosleep.u32 $0;",
        "r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class _EarlyReleasePdlProducerKernel:
    """Producer releasing dependents early, sleeping 8 x 1 ms, then writing u32 words."""

    def __init__(self, *, sleep_steps: int = 8, sleep_ns: int = 1_000_000) -> None:
        self.sleep_steps = int(sleep_steps)
        self.sleep_ns = int(sleep_ns)

    @cute.jit
    def __call__(
        self,
        src_ptr: cute.Pointer,
        dst_ptr: cute.Pointer,
        n_u32: Int32,
        stream: cuda.CUstream,
    ) -> None:
        grid_x = (n_u32 + Int32(127)) // Int32(128)
        self.kernel(src_ptr, dst_ptr, n_u32).launch(
            grid=(grid_x, 1, 1),
            block=[128, 1, 1],
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=False,
        )

    @cute.kernel
    def kernel(
        self,
        src_ptr: cute.Pointer,
        dst_ptr: cute.Pointer,
        n_u32: Int32,
    ) -> None:
        cute.arch.griddepcontrol_launch_dependents()
        for _ in cutlass.range_constexpr(self.sleep_steps):
            _nanosleep_u32(Uint32(self.sleep_ns))
        idx = Int32(cute.arch.block_idx()[0]) * Int32(128) + Int32(
            cute.arch.thread_idx()[0]
        )
        if idx < n_u32:
            src_addr = Int64(src_ptr.toint()) + Int64(idx) * Int64(4)
            dst_addr = Int64(dst_ptr.toint()) + Int64(idx) * Int64(4)
            val = ld_global_u32(src_addr)
            st_global_u32(dst_addr, val)


def _require_sm120() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    major, minor = torch.cuda.get_device_capability()
    if major != 12 or minor not in (0, 1):
        pytest.skip(f"SM120/SM121 required, found SM{major}{minor}")
    return torch.device("cuda", torch.cuda.current_device())


def _compiled_stub(program: ProgramKey) -> Mock:
    return Mock(__b12x_programs__=(program,), __b12x_dependencies__=())


def _independent_scalar_e3m2_encode(val: float) -> int:
    """Independent scalar OCP FP6 E3M2 round-to-nearest-even encoder (preserves sign)."""
    neg = (val < 0.0) or (val == 0.0 and str(val).startswith("-"))
    mag = min(abs(val), 28.0)
    grid = [_decode_fp6_e3m2(c) for c in range(32)]
    best_code = 0
    best_dist = float("inf")
    for code, g in enumerate(grid):
        d = abs(g - mag)
        if d < best_dist or (
            d == best_dist and (code & 1) == 0 and (best_code & 1) == 1
        ):
            best_dist = d
            best_code = code
    return (0x20 | best_code) if neg else best_code


def _simulate_4lane_shuffle_pack(codes_32: list[int]) -> bytes:
    """CPU bit-exact mirror of FusedActMxfp6Kernel's 4-lane shuffle packing."""
    assert len(codes_32) == 32
    w_lo = [0] * 4
    w_hi = [0] * 4
    for lane8 in range(4):
        c = codes_32[lane8 * 8 : (lane8 + 1) * 8]
        bits0 = (
            (c[0] & 0x3F)
            | ((c[1] & 0x3F) << 6)
            | ((c[2] & 0x3F) << 12)
            | ((c[3] & 0x3F) << 18)
        )
        bits1 = (
            (c[4] & 0x3F)
            | ((c[5] & 0x3F) << 6)
            | ((c[6] & 0x3F) << 12)
            | ((c[7] & 0x3F) << 18)
        )
        w_lo[lane8] = (bits0 | ((bits1 & 0xFF) << 24)) & 0xFFFFFFFF
        w_hi[lane8] = (bits1 >> 8) & 0xFFFF

    out = bytearray(24)
    for lane8 in range(3):
        next_lo = w_lo[lane8 + 1]
        next_hi = w_hi[lane8 + 1]
        if lane8 == 0:
            word0 = w_lo[0]
            word1 = w_hi[0] | ((next_lo & 0xFFFF) << 16)
        elif lane8 == 1:
            word0 = (w_lo[1] >> 16) | (w_hi[1] << 16)
            word1 = next_lo
        else:
            word0 = w_hi[2] | ((next_lo & 0xFFFF) << 16)
            word1 = (next_lo >> 16) | (next_hi << 16)
        q64 = (word0 & 0xFFFFFFFF) | ((word1 & 0xFFFFFFFF) << 32)
        out[lane8 * 8 : (lane8 + 1) * 8] = q64.to_bytes(8, "little")
    return bytes(out)


def _offline_compile_ptx(kernel_obj, args, dump_dir: Path, monkeypatch) -> str:
    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_120a")
    dump_dir.mkdir(parents=True, exist_ok=True)
    options = f"--gpu-arch=sm_120a --keep-ptx --dump-dir={dump_dir}"
    cute.compile(
        kernel_obj,
        *args,
        cute.runtime.make_fake_stream(),
        options=options,
        no_jit_engine=True,
    )
    ptx_files = sorted(dump_dir.rglob("*.ptx"))
    assert ptx_files, f"No PTX dumped in {dump_dir}"
    return "\n".join(p.read_text(encoding="utf-8") for p in ptx_files)


# ---------------------------------------------------------------------------
# CPU Contract, Math Oracle, Invariant & Offline PTX Tests
# ---------------------------------------------------------------------------


def test_packed_known_answers_oracle_and_mixed_sign_edges_cpu() -> None:
    """Verify exact packed FP6 E3M2 bytes, UE8M0=28.0 vs other types, midpoints, and zero blocks."""
    # 1. Exact 28.0 vs other MX/FP max-representable scale distinctions:
    amax_28 = torch.tensor([28.0], dtype=torch.float32)
    ue_e3m2 = int(_ue8m0_scale_from_block_max(amax_28, FLOAT6_E3M2_MAX).item())
    ue_e2m3 = int(_ue8m0_scale_from_block_max(amax_28, FLOAT6_E2M3_MAX).item())
    ue_e4m3 = int(_ue8m0_scale_from_block_max(amax_28, FLOAT8_E4M3_MAX).item())
    assert MXFP6_E3M2_MAX == FLOAT6_E3M2_MAX == 28.0
    assert ue_e3m2 == 127  # 28.0 / 28.0 = 1.0 -> 2^0 -> UE8M0 = 127
    assert ue_e2m3 == 129  # 28.0 / 7.5 = 3.733 -> ceil(log2) = 2 -> UE8M0 = 129
    assert ue_e4m3 == 123  # 28.0 / 448.0 = 1/16 -> 2^-4 -> UE8M0 = 123
    assert ue_e3m2 != ue_e2m3 and ue_e3m2 != ue_e4m3

    # 2. Exact packed known-answer test with mixed signs, midpoints, and underflow:
    # Use relu2/gelu_tanh? For exact known outputs, use gelu_tanh on large positive
    # values (>= 10.5 -> identity) or silu_and_mul with gate=+20.0 (sigmoid=1.0 -> silu(20)=20)
    # and up = target / 20.0, OR relu2 on sqrt(v) for positive values.
    # For arbitrary mixed-sign exact values, use gelu_and_mul with gate=20.0 (gelu_tanh(20)=20.0 exact!)
    # and up = target / 20.0 (or gate=16.0 -> gelu_tanh(16)=16.0 exact power of 2, so up = target / 16.0
    # is exact in BF16/FP16 for all dyadic rationals!).
    block_targets = [
        28.0,  # +max -> 0x1F (31)
        -28.0,  # -max -> 0x3F (63)
        1.0,  # +1.0 -> 0x0C (12)
        -1.0,  # -1.0 -> 0x2C (44)
        0.03125,  # midpoint(0.0 [0 even], 0.0625 [1 odd]) -> 0x00 (even)
        0.09375,  # midpoint(0.0625 [1 odd], 0.125 [2 even]) -> 0x02 (even)
        1.125,  # midpoint(1.0 [12 even], 1.25 [13 odd]) -> 0x0C (even)
        1.375,  # midpoint(1.25 [13 odd], 1.5 [14 even]) -> 0x0E (even)
        26.0,  # midpoint(24.0 [30 even], 28.0 [31 odd]) -> 0x1E (even)
        -26.0,  # negative midpoint -> 0x3E
        -0.015625,  # negative tiny underflow -> -0.0 (0x20)
        0.0,  # +0.0 -> 0x00
    ] + [0.0] * 20
    gate = torch.full((1, 32), 16.0, dtype=torch.bfloat16)
    up = torch.tensor([v / 16.0 for v in block_targets], dtype=torch.bfloat16).view(
        1, 32
    )
    x_w13 = torch.cat([up, gate], dim=1)  # w13 = [up, gate]

    packed, scales = fused_act_mxfp6_reference(
        x_w13, activation="gelu_and_mul", gate_layout="w13", scale_layout="linear"
    )
    assert scales.shape == (1, 1) and int(scales[0, 0].item()) == 127
    expected_codes = [_independent_scalar_e3m2_encode(v) for v in block_targets]
    assert expected_codes[:4] == [0x1F, 0x3F, 0x0C, 0x2C]
    assert expected_codes[4:12] == [0x00, 0x02, 0x0C, 0x0E, 0x1E, 0x3E, 0x20, 0x00]

    # Hand-check first 3 bytes from pack_4_fp6_codes(0x1F, 0x3F, 0x0C, 0x2C):
    b0, b1, b2 = pack_4_fp6_codes(0x1F, 0x3F, 0x0C, 0x2C)
    assert (b0, b1, b2) == (0xDF, 0xCF, 0xB0)
    assert tuple(int(v) for v in packed[0, :3].tolist()) == (b0, b1, b2)

    # Full 24-byte comparison against independent scalar oracle + unpack roundtrip:
    unpacked = unpack_fp6_packed_tensor(packed, num_fp6=32)[0].tolist()
    assert unpacked == expected_codes

    # 3. Verify vectorized dequantize_mxfp6 matches shipping dequant_mxfp6_torch:
    deq_fast = dequantize_mxfp6(
        packed, scales, intermediate_size=32, scale_layout="linear"
    )
    deq_ship = dequant_mxfp6_torch(
        packed, scales, num_fp6=32, fmt="e3m2", scales_swizzled=False
    )
    torch.testing.assert_close(deq_fast, deq_ship, rtol=0.0, atol=0.0)
    # Negative zero (-0.0) decodes equal to 0.0:
    assert float(deq_fast[0, 10].item()) == 0.0

    # 4. Zero-block convention: all-negative relu2 produces ue8m0 == 0 and zero packed bytes.
    x_neg = torch.full((2, 64), -3.5, dtype=torch.bfloat16)
    p_zero, s_zero = fused_act_mxfp6_reference(
        x_neg, activation="relu2", scale_layout="swizzled"
    )
    assert torch.equal(p_zero, torch.zeros_like(p_zero))
    assert torch.equal(s_zero, torch.zeros_like(s_zero))

    # 5. Verify 4-lane shuffle packing arithmetic across 100 random blocks:
    gen = torch.Generator(device="cpu").manual_seed(42)
    rand_codes = torch.randint(0, 64, (100, 32), generator=gen, dtype=torch.uint8)
    packed_ref = pack_fp6_codes_tensor(rand_codes)
    for row in range(100):
        sim = _simulate_4lane_shuffle_pack(rand_codes[row].tolist())
        assert sim == bytes(packed_ref[row].tolist())


@pytest.mark.parametrize(
    "activation", ["silu_and_mul", "gelu_and_mul", "gelu_tanh", "relu2"]
)
@pytest.mark.parametrize("scale_layout", ["linear", "swizzled"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_reference_all_activations_tails_layouts_and_overflow_cpu(
    activation: str, scale_layout: str, dtype: torch.dtype
) -> None:
    """Exercise all activations, layouts, dtypes, non-power-of-two tails, and extreme clamps."""
    gen = torch.Generator(device="cpu").manual_seed(17)
    for m, width in ((0, 32), (1, 32), (5, 96), (130, 160)):
        in_cols = width * 2 if activation in ("silu_and_mul", "gelu_and_mul") else width
        x = (torch.randn((m, in_cols), generator=gen) * 2.0).to(dtype)
        # Apply nonuniform per-block gains so scale swizzle ordering is non-trivial.
        if m > 0:
            gains = (2.0 ** (torch.arange(in_cols // 32) % 5 - 2)).repeat_interleave(32)
            x = (x.float() * gains.unsqueeze(0)).to(dtype)

        packed, scales = fused_act_mxfp6_reference(
            x, activation=activation, gate_layout="w13", scale_layout=scale_layout
        )
        exp_p, exp_s = mxfp6_output_shapes(m, width, scale_layout=scale_layout)
        assert tuple(packed.shape) == exp_p
        assert tuple(scales.shape) == exp_s
        if m == 0:
            continue

        deq = dequantize_mxfp6(
            packed, scales, intermediate_size=width, scale_layout=scale_layout
        )
        assert torch.isfinite(deq).all()
        if scale_layout == "swizzled":
            # Shipping dequant_mxfp6_torch agrees with our vectorized swizzled dequantizer.
            deq_ship = dequant_mxfp6_torch(
                packed, scales, num_fp6=width, fmt="e3m2", scales_swizzled=True
            )
            torch.testing.assert_close(deq, deq_ship, rtol=0.0, atol=0.0)

    # Verify w13 ([up, gate]) vs w31 ([gate, up]) symmetry on gated activations:
    if activation in ("silu_and_mul", "gelu_and_mul"):
        up = torch.randn((4, 96), generator=gen).to(dtype)
        gate = torch.randn((4, 96), generator=gen).to(dtype)
        p13, s13 = fused_act_mxfp6_reference(
            torch.cat([up, gate], dim=1),
            activation=activation,
            gate_layout="w13",
            scale_layout=scale_layout,
        )
        p31, s31 = fused_act_mxfp6_reference(
            torch.cat([gate, up], dim=1),
            activation=activation,
            gate_layout="w31",
            scale_layout=scale_layout,
        )
        assert torch.equal(p13, p31)
        assert torch.equal(s13, s31)

    # Overflow-safe extreme clamp verification (large BF16/FP16 magnitudes):
    big = 1e18 if dtype is torch.bfloat16 else 65504.0
    if activation == "gelu_tanh":
        x_ext = torch.tensor([[big, -big] + [0.0] * 30], dtype=dtype)
        p_ext, s_ext = fused_act_mxfp6_reference(
            x_ext, activation="gelu_tanh", scale_layout=scale_layout
        )
        deq_ext = dequantize_mxfp6(
            p_ext, s_ext, intermediate_size=32, scale_layout=scale_layout
        )
        assert torch.isfinite(deq_ext).all()
        assert float(deq_ext[0, 0].item()) > 0.0
        assert float(deq_ext[0, 1].item()) == 0.0
    elif activation in ("silu_and_mul", "gelu_and_mul"):
        up_ext = torch.full((1, 32), 1.0, dtype=dtype)
        gate_ext = torch.tensor([[100.0, -big] + [0.0] * 30], dtype=dtype)
        p_ext, s_ext = fused_act_mxfp6_reference(
            torch.cat([up_ext, gate_ext], dim=1),
            activation=activation,
            gate_layout="w13",
            scale_layout=scale_layout,
        )
        deq_ext = dequantize_mxfp6(
            p_ext, s_ext, intermediate_size=32, scale_layout=scale_layout
        )
        assert torch.isfinite(deq_ext).all()
        assert float(deq_ext[0, 1].item()) == 0.0


def test_deferred_planning_and_compile_only_launches_cpu(monkeypatch) -> None:
    """Invariant #1: planning() and compile_only_launches() return DeferredCuTeKernel without load_programs or cache poisoning."""
    clear_caches()
    program = ProgramKey("cute", "test-fused-act-mxfp6-deferred")
    deferred = DeferredCuTeKernel(program, ("test", "fused_act_mxfp6"))
    compile_mock = Mock(return_value=deferred)
    load_mock = Mock(side_effect=AssertionError("load_programs must not be called"))

    monkeypatch.setattr(mod, "b12x_compile", compile_mock)
    monkeypatch.setattr(mod, "load_programs", load_mock)
    monkeypatch.setattr(mod, "is_supported", lambda _d=None: False)
    monkeypatch.setattr(mod, "sm120_consumer_pdl_enabled", lambda *_a, **_kw: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", lambda *_a, **_kw: nullcontext())
    monkeypatch.setattr(
        torch.cuda,
        "is_current_stream_capturing",
        lambda: (_ for _ in ()).throw(AssertionError("capture check must be skipped")),
    )

    try:
        with compile_plan.plan_compilations():
            res_plan = compile_fused_act_mxfp6(
                intermediate_size=2048,
                activation="silu_and_mul",
                scale_layout="swizzled",
                device="cuda:0",
            )
        assert res_plan is deferred
        assert isinstance(res_plan, DeferredCuTeKernel)
        assert len(mod._PROGRAM_CACHE) == 0
        assert load_mock.call_count == 0

        # Under compile_only_launches() without planning(), b12x_compile does not defer,
        # so unsupported devices must fail closed before invoking b12x_compile.
        with compile_plan.compile_only_launches():
            with pytest.raises(RuntimeError, match="not supported"):
                compile_fused_act_mxfp6(
                    intermediate_size=2048,
                    activation="silu_and_mul",
                    scale_layout="swizzled",
                    device="cuda:0",
                )
        assert compile_mock.call_count == 1
        assert len(mod._PROGRAM_CACHE) == 0
        assert load_mock.call_count == 0

        monkeypatch.setattr(mod, "is_supported", lambda _d=None: True)
        with compile_plan.compile_only_launches():
            res_co = compile_fused_act_mxfp6(
                intermediate_size=2048,
                activation="silu_and_mul",
                scale_layout="swizzled",
                device="cuda:0",
            )
        assert res_co is deferred
        assert isinstance(res_co, DeferredCuTeKernel)
        assert len(mod._PROGRAM_CACHE) == 0
        assert load_mock.call_count == 0
        assert compile_mock.call_count == 2
    finally:
        clear_caches()


def test_pure_pod_spec_deferred_init_warm_hit_records_and_eviction_cpu(
    monkeypatch,
) -> None:
    """Invariants #4, #5, #9: POD spec, deferred Kernel init, warm hit recording, dynamic M cache==1, eviction, cold capture."""
    clear_caches()
    for act in ("silu_and_mul", "gelu_and_mul", "gelu_tanh", "relu2"):
        for s_layout in ("linear", "swizzled"):
            for dtype_name in ("bf16", "fp16"):
                spec = mod._build_compile_spec(
                    intermediate_size=4096,
                    activation=act,
                    gate_layout="w13",
                    scale_layout=s_layout,
                    dtype_name=dtype_name,
                    use_pdl=True,
                    fast_math=False,
                )
                assert spec.legacy is False

    init_calls = 0
    orig_init = FusedActMxfp6Kernel.__init__

    def _counting_init(self, *args, **kwargs):
        nonlocal init_calls
        init_calls += 1
        return orig_init(self, *args, **kwargs)

    program = ProgramKey("cute", "test-fused-act-mxfp6-warm")
    stub_1 = _compiled_stub(program)
    stub_2 = _compiled_stub(program)
    compile_mock = Mock(side_effect=(stub_1, stub_2))
    load_mock = Mock(side_effect=lambda x: x)
    recorded: list[ProgramKey] = []
    retained: list[object] = []

    monkeypatch.setattr(FusedActMxfp6Kernel, "__init__", _counting_init)
    monkeypatch.setattr(mod, "b12x_compile", compile_mock)
    monkeypatch.setattr(mod, "load_programs", load_mock)
    monkeypatch.setattr(mod, "is_supported", lambda _d=None: True)
    monkeypatch.setattr(mod, "sm120_consumer_pdl_enabled", lambda *_a, **_kw: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", lambda *_a, **_kw: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(mod, "record_program", lambda p, owner=None: recorded.append(p))
    monkeypatch.setattr(mod, "retain_program_carriers", lambda c: retained.append(c))

    try:
        # Cold compile: constructs Kernel once, calls load_programs, caches.
        h1 = compile_fused_act_mxfp6(
            intermediate_size=2048,
            activation="silu_and_mul",
            scale_layout="linear",
            device="cuda:0",
        )
        assert init_calls == 1
        assert compile_mock.call_count == 1
        assert load_mock.call_count == 1
        assert len(mod._PROGRAM_CACHE) == 1
        assert program_keys(h1) == (program,)

        # Warm hit: skips Kernel init, records program identity, retains carrier.
        recorded.clear()
        retained.clear()
        h2 = compile_fused_act_mxfp6(
            intermediate_size=2048,
            activation="silu_and_mul",
            scale_layout="linear",
            device="cuda:0",
        )
        assert h2 is h1
        assert init_calls == 1
        assert compile_mock.call_count == 1
        assert recorded == [program]
        assert retained == [h1]

        # Static validation still rejects invalid args before _compile_device.
        with pytest.raises(TypeError):
            compile_fused_act_mxfp6(intermediate_size=True, device="cuda:0")
        with pytest.raises(ValueError):
            compile_fused_act_mxfp6(intermediate_size=48, device="cuda:0")
        assert compile_mock.call_count == 1

        # Registered program cache participates in evict_unretained (isolated from global registries):
        with monkeypatch.context() as mp:
            mp.setattr(program_cache, "_CACHES", set())
            mp.setattr(
                program_cache,
                "_MAPPING_CACHES",
                [(mod._PROGRAM_CACHE, (), mod._PROGRAM_CACHE_LOCK)],
            )
            mp.setattr(compile_plan, "_NATIVE_JITS", set())
            program_cache.evict_unretained((program,))
            assert len(mod._PROGRAM_CACHE) == 1
            assert program_cache.evict_unretained(()) >= 1
            assert len(mod._PROGRAM_CACHE) == 0

        # Cold cache miss during CUDA graph capture fails closed.
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        with pytest.raises(RuntimeError, match="CUDA Graph capture"):
            compile_fused_act_mxfp6(
                intermediate_size=2048,
                activation="silu_and_mul",
                scale_layout="linear",
                device="cuda:0",
            )
        assert compile_mock.call_count == 1

        # Re-compile when not capturing, then verify warm hit succeeds during capture.
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        h3 = compile_fused_act_mxfp6(
            intermediate_size=2048,
            activation="silu_and_mul",
            scale_layout="linear",
            device="cuda:0",
        )
        assert compile_mock.call_count == 2
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        assert (
            compile_fused_act_mxfp6(
                intermediate_size=2048,
                activation="silu_and_mul",
                scale_layout="linear",
                device="cuda:0",
            )
            is h3
        )
    finally:
        clear_caches()


def test_dynamic_m_reuses_single_cache_entry_cpu(monkeypatch) -> None:
    """Invariant #5: varying runtime M never recompiles (cache size stays 1)."""
    clear_caches()
    program = ProgramKey("cute", "test-fused-act-mxfp6-dyn-m")
    compile_mock = Mock(return_value=_compiled_stub(program))
    launched_ms: list[int] = []

    monkeypatch.setattr(mod, "b12x_compile", compile_mock)
    monkeypatch.setattr(mod, "load_programs", lambda x: x)
    monkeypatch.setattr(mod, "is_supported", lambda _d=None: True)
    monkeypatch.setattr(mod, "sm120_consumer_pdl_enabled", lambda *_a, **_kw: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(mod, "get_num_sm", lambda _d: 80)
    monkeypatch.setattr(mod, "make_ptr", lambda *a, **k: 0)
    monkeypatch.setattr(torch.cuda, "device", lambda *_a, **_kw: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        mod,
        "run_compiled",
        lambda _prog, args: launched_ms.append(int(args[3])),
    )

    # Simulate CUDA device metadata on CPU tensors via _validate_runtime_tensors bypass?
    # Better: test compile_fused_act_mxfp6 + _compute_grid_x across M in {1..4096}
    # and verify compile_mock is called once for all M.
    try:
        for m in (1, 4, 16, 64, 256, 1024, 4096):
            handle = compile_fused_act_mxfp6(
                intermediate_size=4096,
                activation="silu_and_mul",
                scale_layout="swizzled",
                device="cuda:0",
            )
            gx = mod._compute_grid_x(m, 4096, torch.device("cuda", 0))
            assert gx >= 1
            assert handle.intermediate_size == 4096
        assert compile_mock.call_count == 1
        assert len(mod._PROGRAM_CACHE) == 1
    finally:
        clear_caches()


def test_strict_validation_device_ordinals_and_aliasing_guards_cpu() -> None:
    """Invariant #6: strict int/bool checks, signed int8 device ordinals < 128, int32 limits, and real contiguous mixed-dtype aliases."""
    # Strict int/bool checks:
    for bad_w in (True, False, 0, -32, 16, 48, 32.0, "64"):
        with pytest.raises((TypeError, ValueError)):
            mod.validate_fused_act_mxfp6_config(intermediate_size=bad_w)
    for bad_bool in (0, 1, "true", None):
        with pytest.raises(TypeError):
            mod.validate_fused_act_mxfp6_config(intermediate_size=32, use_pdl=bad_bool)
        with pytest.raises(TypeError):
            mod.validate_fused_act_mxfp6_config(
                intermediate_size=32, fast_math=bad_bool
            )
    with pytest.raises(TypeError):
        mxfp6_output_shapes(True, 32)
    with pytest.raises(ValueError):
        mxfp6_output_shapes(-1, 32)
    # Signed Int32 limit for padded swizzled rows:
    with pytest.raises(ValueError, match="Int32"):
        mxfp6_output_shapes((1 << 31) - 64, 32, scale_layout="swizzled")

    # Device ordinal parsing: reject bool, <0, >=128 (signed int8 wraparound), leading zeros, newlines.
    for bad_dev in (
        True,
        False,
        -1,
        128,
        256,
        "cpu",
        "cuda:",
        "cuda:-1",
        "cuda:+0",
        "cuda:00",
        "cuda:01",
        "cuda:128",
        "cuda:256",
        "cuda:9999999999",
        "cuda:0\n",
        "cuda:0\r",
        " cuda:0",
        "cuda:abc",
        torch.device("cpu"),
    ):
        with pytest.raises(ValueError):
            mod._resolve_cuda_device(bad_dev)

    # Real contiguous mixed-dtype aliasing (NO dead .contiguous() views!):
    m, width = 4, 64
    in_cols = width * 2  # gated: 4 * 128 bf16 = 1024 bytes
    packed_cols = (3 * width) // 4  # 48 bytes/row -> 192 bytes
    backing_f32 = torch.empty((512,), dtype=torch.float32)  # 2048 bytes
    x_alias = backing_f32.view(torch.bfloat16)[: m * in_cols].view(m, in_cols)
    packed_alias = backing_f32.view(torch.uint8)[: m * packed_cols].view(m, packed_cols)
    scale_disjoint = torch.empty((m, width // MXFP6_BLOCK_SIZE), dtype=torch.uint8)
    assert x_alias.is_contiguous() and packed_alias.is_contiguous()
    with pytest.raises(ValueError, match="packed_out must not overlap input x"):
        mod._check_no_aliasing(x_alias, packed_alias, scale_disjoint)

    # Mixed-dtype overlap between x and scale_out (offset by 64 bytes inside backing_f32):
    scale_alias = backing_f32.view(torch.uint8)[64 : 64 + m * (width // 32)].view(
        m, width // 32
    )
    packed_disjoint = torch.empty((m, packed_cols), dtype=torch.uint8)
    assert scale_alias.is_contiguous()
    with pytest.raises(ValueError, match="scale_out must not overlap input x"):
        mod._check_no_aliasing(x_alias, packed_disjoint, scale_alias)

    # Partial overlap between packed_out and scale_out inside one uint8 buffer:
    shared_u8 = torch.empty((512,), dtype=torch.uint8)
    p_part = shared_u8[: m * packed_cols].view(m, packed_cols)
    s_part = shared_u8[16 : 16 + m * (width // 32)].view(m, width // 32)
    x_disjoint = torch.empty((m, in_cols), dtype=torch.bfloat16)
    assert p_part.is_contiguous() and s_part.is_contiguous()
    with pytest.raises(ValueError, match="packed_out and scale_out must not overlap"):
        mod._check_no_aliasing(x_disjoint, p_part, s_part)

    # Disjoint slices of the SAME backing buffer must be accepted!
    p_ok = shared_u8[: m * packed_cols].view(m, packed_cols)
    s_ok = shared_u8[256 : 256 + m * (width // 32)].view(m, width // 32)
    mod._check_no_aliasing(x_disjoint, p_ok, s_ok)

    # Scalar alias safety (0-d scalar tensor span):
    scalar_view = shared_u8[0]
    assert scalar_view.ndim == 0
    span_s = mod._tensor_byte_span(scalar_view)
    span_p = mod._tensor_byte_span(p_ok)
    assert span_s is not None and mod._spans_overlap(span_s, span_p)
    with pytest.raises(ValueError, match="rank-2"):
        fused_act_mxfp6(scalar_view)


def test_is_supported_cpu(monkeypatch) -> None:
    """Invariant #7: is_supported rejects invalid specs without raising and passes on both CPU and SM120 GPU hosts."""
    for bad in (
        True,
        False,
        -1,
        128,
        256,
        "cpu",
        "cuda:",
        "cuda:-1",
        "cuda:01",
        "cuda:128",
        "cuda:256",
        "cuda:0\n",
        "cuda:abc",
        "cuda:9999999999",
        torch.device("cpu"),
        object(),
    ):
        assert is_supported(bad) is False

    # Isolated unavailable-CUDA context (passes on both CPU-only and live SM120 GPU hosts):
    with monkeypatch.context() as m:
        m.setattr(torch.cuda, "is_available", lambda: False)
        m.setattr(torch.cuda, "device_count", lambda: 0)
        m.setattr(mod, "default_is_supported", lambda *_a, **_kw: False)
        assert is_supported() is False
        assert is_supported(0) is False
        assert is_supported("cuda") is False
        assert is_supported("cuda:0") is False
        assert is_supported(torch.device("cuda", 0)) is False

    # Isolated supported-CUDA delegation context:
    seen_targets: list[object] = []
    with monkeypatch.context() as m:
        m.setattr(torch.cuda, "is_available", lambda: True)
        m.setattr(torch.cuda, "device_count", lambda: 2)

        def _fake_default(dev=None, **_kw):
            seen_targets.append(dev)
            return True

        m.setattr(mod, "default_is_supported", _fake_default)
        assert is_supported() is True
        assert is_supported(0) is True
        assert is_supported("cuda:1") is True
        assert is_supported(torch.device("cuda", 1)) is True
        # Out-of-range ordinals and signed-int8 wraparound still return False:
        assert is_supported(2) is False
        assert is_supported("cuda:2") is False
        assert is_supported("cuda:128") is False
        assert is_supported("cuda:256") is False
        assert seen_targets == [
            None,
            torch.device("cuda", 0),
            torch.device("cuda", 1),
            torch.device("cuda", 1),
        ]


def test_offline_sm120a_ptx_and_pdl_producer_compile_cpu(
    tmp_path: Path, monkeypatch
) -> None:
    """Invariants #2, #3, #9: offline sm_120a PTX proves zero ld.global.nc, PDL wait/release order, and producer compile."""
    x_bf16 = make_ptr(cutlass.BFloat16, 16, cute.AddressSpace.gmem, assumed_align=2)
    x_fp16 = make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=2)
    p_u8 = make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=1)
    s_u8 = make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=1)

    # 1. PDL ON, exact math (fast_math=False), gated silu_and_mul, swizzled, BF16:
    ptx_pdl = _offline_compile_ptx(
        FusedActMxfp6Kernel(
            intermediate_size=2048,
            activation="silu_and_mul",
            gate_layout="w13",
            scale_layout="swizzled",
            input_dtype=torch.bfloat16,
            use_pdl=True,
            fast_math=False,
        ),
        (x_bf16, p_u8, s_u8, Int32(1), Int32(1)),
        tmp_path / "pdl_silu",
        monkeypatch,
    )
    assert "ld.global.nc" not in ptx_pdl, "ld.global.nc forbidden under use_pdl=True"
    assert ".local" not in ptx_pdl, "unexpected local stack spill in sm_120a PTX"
    assert "cvt.rn.satfinite.e3m2x2.f32" in ptx_pdl
    wait_pos = ptx_pdl.find("griddepcontrol.wait")
    launch_pos = ptx_pdl.rfind("griddepcontrol.launch_dependents")
    ld_matches = [m.start() for m in re.finditer(r"\bld\.global\b", ptx_pdl)]
    st_matches = [m.start() for m in re.finditer(r"\bst\.global\b", ptx_pdl)]
    assert wait_pos != -1 and launch_pos != -1
    assert ld_matches and st_matches
    assert wait_pos < ld_matches[0], "griddepcontrol.wait must precede first ld.global"
    assert wait_pos < st_matches[0], "griddepcontrol.wait must precede first st.global"
    assert st_matches[-1] < launch_pos, (
        "griddepcontrol.launch_dependents must follow last st.global"
    )

    # 2. PDL OFF, exact math, gated gelu_and_mul w31, linear, FP16:
    ptx_nopdl = _offline_compile_ptx(
        FusedActMxfp6Kernel(
            intermediate_size=4096,
            activation="gelu_and_mul",
            gate_layout="w31",
            scale_layout="linear",
            input_dtype=torch.float16,
            use_pdl=False,
            fast_math=False,
        ),
        (x_fp16, p_u8, s_u8, Int32(1), Int32(1)),
        tmp_path / "nopdl_gelu_mul",
        monkeypatch,
    )
    assert "ld.global.nc" not in ptx_nopdl
    assert "griddepcontrol.wait" not in ptx_nopdl
    assert "griddepcontrol.launch_dependents" not in ptx_nopdl
    assert "cvt.rn.satfinite.e3m2x2.f32" in ptx_nopdl

    # 3. PDL ON, fast_math=True, ungated gelu_tanh, tail width I=96:
    ptx_fast = _offline_compile_ptx(
        FusedActMxfp6Kernel(
            intermediate_size=96,
            activation="gelu_tanh",
            scale_layout="swizzled",
            input_dtype=torch.bfloat16,
            use_pdl=True,
            fast_math=True,
        ),
        (x_bf16, p_u8, s_u8, Int32(1), Int32(1)),
        tmp_path / "pdl_fast_gelu_tail",
        monkeypatch,
    )
    assert "ld.global.nc" not in ptx_fast
    assert ".local" not in ptx_fast, "unexpected local stack spill on tail width"
    assert ptx_fast.find("griddepcontrol.wait") < ptx_fast.rfind(
        "griddepcontrol.launch_dependents"
    )

    # 4. Ungated relu2, FP16, tail width I=32:
    ptx_relu2 = _offline_compile_ptx(
        FusedActMxfp6Kernel(
            intermediate_size=32,
            activation="relu2",
            scale_layout="linear",
            input_dtype=torch.float16,
            use_pdl=False,
            fast_math=False,
        ),
        (x_fp16, p_u8, s_u8, Int32(1), Int32(1)),
        tmp_path / "relu2_tail32",
        monkeypatch,
    )
    assert "ld.global.nc" not in ptx_relu2
    assert ".local" not in ptx_relu2, "unexpected local stack spill on relu2 tail"
    assert "cvt.rn.satfinite.e3m2x2.f32" in ptx_relu2

    # 5. Top-level _EarlyReleasePdlProducerKernel offline sm_120a PTX order check:
    u32_src = make_ptr(cutlass.Uint32, 16, cute.AddressSpace.gmem, assumed_align=4)
    u32_dst = make_ptr(cutlass.Uint32, 16, cute.AddressSpace.gmem, assumed_align=4)
    ptx_prod = _offline_compile_ptx(
        _EarlyReleasePdlProducerKernel(sleep_steps=8, sleep_ns=1_000_000),
        (u32_src, u32_dst, Int32(64)),
        tmp_path / "pdl_producer",
        monkeypatch,
    )
    prod_rel = ptx_prod.find("griddepcontrol.launch_dependents")
    sleep_matches = [m.start() for m in re.finditer(r"nanosleep\.u32", ptx_prod)]
    prod_st = [m.start() for m in re.finditer(r"\bst\.global\.u32\b", ptx_prod)]
    assert prod_rel != -1
    assert len(sleep_matches) >= 4
    assert prod_st
    assert prod_rel < sleep_matches[0] < prod_st[0], (
        "Producer must release dependents BEFORE nanosleep and st.global.u32"
    )


def test_benchmark_helpers_and_dry_run_zero_gpu_queries_cpu(
    monkeypatch, tmp_path: Path
) -> None:
    """Invariant #8: invoke benchmark _reference and _unfused helpers on CPU, verify baseline support, and check dry-run JSON without GPU queries."""
    gen = torch.Generator(device="cpu").manual_seed(99)
    for act in ("silu_and_mul", "gelu_and_mul", "gelu_tanh", "relu2"):
        for dtype in (torch.bfloat16, torch.float16):
            for s_layout in ("linear", "swizzled"):
                m, width = 5, 96
                in_cols = (
                    width * 2 if act in ("silu_and_mul", "gelu_and_mul") else width
                )
                x = (torch.randn((m, in_cols), generator=gen) * 1.5).to(dtype)
                gains = (
                    2.0 ** (torch.arange(in_cols // 32) % 4 - 1)
                ).repeat_interleave(32)
                x = (x.float() * gains.unsqueeze(0)).to(dtype)
                midpoints, mag_codes = bench_mod._build_native_e3m2_tables(
                    dtype, torch.device("cpu")
                )
                ref_p, ref_s = bench_mod._reference_act_mxfp6(
                    x, activation=act, gate_layout="w13", scale_layout=s_layout
                )
                pt_p, pt_s = bench_mod._unfused_pytorch_act_mxfp6(
                    x,
                    activation=act,
                    gate_layout="w13",
                    scale_layout=s_layout,
                    midpoints=midpoints,
                    mag_codes=mag_codes,
                )
                ref_deq = dequantize_mxfp6(
                    ref_p, ref_s, intermediate_size=width, scale_layout=s_layout
                )
                pt_deq = dequantize_mxfp6(
                    pt_p, pt_s, intermediate_size=width, scale_layout=s_layout
                )
                cos = float(
                    F.cosine_similarity(
                        pt_deq.reshape(-1), ref_deq.reshape(-1), dim=0
                    ).item()
                )
                assert cos > 0.995, (
                    f"act={act} dtype={dtype} layout={s_layout} cos={cos}"
                )

    # A midpoint between 5 and 6 rounds to the even magnitude code for 6.
    for dtype in (torch.bfloat16, torch.float16):
        x = torch.full((1, 64), 8.0, dtype=dtype)
        x[:, :32] = 0.6875
        x[:, 0] = 3.0
        midpoints, codes = bench_mod._build_native_e3m2_tables(
            dtype, torch.device("cpu")
        )
        packed, sf = bench_mod._unfused_pytorch_act_mxfp6(
            x,
            activation="gelu_and_mul",
            gate_layout="w13",
            scale_layout="linear",
            midpoints=midpoints,
            mag_codes=codes,
        )
        assert sf.item() == 127
        assert unpack_fp6_packed_tensor(packed, 32)[0, 1].item() == 22

    # Test the shipping arm's native activation and wire views without a CUDA launch.
    from types import SimpleNamespace

    x = torch.tensor([2.0, -3.0, 1.0, 0.0], dtype=torch.bfloat16).repeat(128, 32)
    output = torch.empty((1, 128, 96), dtype=torch.uint8)
    scales = torch.empty((512,), dtype=torch.uint8)
    storage = SimpleNamespace(
        packed_a_storage=output,
        scale_storage=scales,
        packed_a_flat=output.flatten(),
        scale_flat=scales,
    )

    def quantize_cpu(value, gs, packed, sf):
        assert value.dtype == x.dtype and torch.equal(value, torch.relu(x).square())
        assert gs.item() == 1
        # 4 / 0.25 = 16 and 1 / 0.25 = 4. E3M2 codes are 28 and 20.
        packed.view(128, 96)[:] = pack_fp6_codes_tensor(
            torch.tensor([28, 0, 20, 0], dtype=torch.uint8).repeat(128, 32)
        )
        sf.fill_(125)

    wire, sf = bench_mod._unfused_b12x_mxfp6_act_quant(
        x,
        activation="relu2",
        gate_layout="w13",
        tma_launch=quantize_cpu,
        unit_gs=torch.ones(1),
        tma_out=storage,
    )
    expected, expected_sf = fused_act_mxfp6_reference(
        x, activation="relu2", scale_layout="swizzled"
    )
    assert torch.equal(wire, expected) and torch.equal(sf, expected_sf.flatten())

    # Verify honest shipping b12x.quantization.mxfp6 baseline eligibility:
    assert bench_mod.b12x_mxfp6_baseline_support(
        num_tokens=256,
        intermediate_size=2048,
        scale_layout="swizzled",
        input_dtype=torch.bfloat16,
    ) == (True, None)
    for kw in (
        dict(
            num_tokens=16,
            intermediate_size=2048,
            scale_layout="swizzled",
            input_dtype=torch.bfloat16,
        ),
        dict(
            num_tokens=256,
            intermediate_size=96,
            scale_layout="swizzled",
            input_dtype=torch.bfloat16,
        ),
        dict(
            num_tokens=256,
            intermediate_size=2048,
            scale_layout="linear",
            input_dtype=torch.bfloat16,
        ),
        dict(
            num_tokens=256,
            intermediate_size=2048,
            scale_layout="swizzled",
            input_dtype=torch.float16,
        ),
    ):
        ok, reason = bench_mod.b12x_mxfp6_baseline_support(**kw)
        assert ok is False and reason

    # Forbid ANY CUDA/GPU helper query during --dry-run!
    def _forbid_gpu(*_a, **_kw):
        raise AssertionError("GPU query is forbidden during --dry-run")

    with monkeypatch.context() as m:
        m.setattr(torch.cuda, "is_available", _forbid_gpu)
        m.setattr(torch.cuda, "device_count", _forbid_gpu)
        m.setattr(torch.cuda, "current_device", _forbid_gpu)
        m.setattr(torch.cuda, "get_device_properties", _forbid_gpu)
        m.setattr(bench_common, "get_hardware_info", _forbid_gpu)

        warm_json = tmp_path / "nested_warm" / "sub" / "warm.json"
        cold_json = tmp_path / "nested_cold" / "sub" / "cold.json"
        bench_mod.main(
            [
                "--dry-run",
                "--warmup",
                "0",
                "--iters",
                "10",
                "--json-out",
                str(warm_json),
            ]
        )
        bench_mod.main(
            [
                "--dry-run",
                "--cold-l2",
                "--warmup",
                "0",
                "--iters",
                "10",
                "--json-out",
                str(cold_json),
            ]
        )

    assert warm_json.is_file() and cold_json.is_file()
    warm_data = json.loads(warm_json.read_text(encoding="utf-8"))
    cold_data = json.loads(cold_json.read_text(encoding="utf-8"))
    assert warm_data["dry_run"] is True
    assert warm_data["fast_math"] is False
    assert warm_data["cold_l2"] is False
    assert warm_data["l2_flush_bytes"] == 0
    assert cold_data["dry_run"] is True
    assert cold_data["fast_math"] is False
    assert cold_data["cold_l2"] is True
    assert cold_data["l2_flush_bytes"] > 0
    by_name = {row["case"]: row for row in warm_data["cases"]}
    assert by_name["silu_m1_i2048"]["b12x_mxfp6_available"] is False
    assert by_name["tail_m16_i96"]["b12x_mxfp6_available"] is False
    assert by_name["silu_m256_i3072"]["b12x_mxfp6_available"] is True


# ---------------------------------------------------------------------------
# SM120 GPU Parity, Shipping TMA Match, Unaligned, Graph & PDL Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "activation,gate_layout",
    [
        ("silu_and_mul", "w13"),
        ("silu_and_mul", "w31"),
        ("gelu_and_mul", "w13"),
        ("gelu_and_mul", "w31"),
        ("gelu_tanh", "w13"),
        ("relu2", "w13"),
    ],
)
@pytest.mark.parametrize("scale_layout", ["linear", "swizzled"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_gpu_parity_all_activations_layouts_and_tails(
    activation: str, gate_layout: str, scale_layout: str, dtype: torch.dtype
) -> None:
    """SM120 GPU parity across all activations, layouts, dtypes, and tail widths."""
    device = _require_sm120()
    gen = torch.Generator(device="cpu").manual_seed(77)
    for m, width in ((1, 32), (4, 96), (16, 160), (64, 2048), (130, 3072)):
        in_cols = width * 2 if activation in ("silu_and_mul", "gelu_and_mul") else width
        x_cpu = (torch.randn((m, in_cols), generator=gen) * 1.5).to(dtype)
        # Include an all-zero block in row 0 if width >= 64.
        if width >= 64:
            x_cpu[0, :32] = 0.0
            if activation in ("silu_and_mul", "gelu_and_mul"):
                x_cpu[0, width : width + 32] = 0.0
        x = x_cpu.to(device=device)
        packed_out, scale_out = allocate_fused_act_mxfp6_outputs(
            m, width, scale_layout=scale_layout, device=device
        )
        # Pre-poison outputs so swizzled padding rows/cols must be deterministically written.
        packed_out.fill_(0xAA)
        scale_out.fill_(0xAA)

        fused_act_mxfp6(
            x,
            packed_out,
            scale_out,
            activation=activation,
            gate_layout=gate_layout,
            scale_layout=scale_layout,
            use_pdl=False,
            fast_math=False,
        )
        torch.cuda.synchronize(device)

        ref_packed, ref_scales = fused_act_mxfp6_reference(
            x,
            activation=activation,
            gate_layout=gate_layout,
            scale_layout=scale_layout,
        )
        assert torch.equal(scale_out, ref_scales), (
            f"Scale mismatch for {activation}/{gate_layout}/{scale_layout}/{dtype} M={m} I={width}"
        )
        deq_gpu = dequantize_mxfp6(
            packed_out, scale_out, intermediate_size=width, scale_layout=scale_layout
        )
        deq_ref = dequantize_mxfp6(
            ref_packed, ref_scales, intermediate_size=width, scale_layout=scale_layout
        )
        # Exact activation math with fast_math=False matches within 1 ULP on ties:
        torch.testing.assert_close(deq_gpu, deq_ref, rtol=0.26, atol=1e-4)
        cos = float(
            F.cosine_similarity(deq_gpu.reshape(-1), deq_ref.reshape(-1), dim=0).item()
        )
        assert cos > 0.9999


def test_gpu_shipping_b12x_mxfp6_tma_exact_parity() -> None:
    """SM120 GPU: fused relu2 on exact square-root BF16 matches shipping b12x.quantization.mxfp6 TMA."""
    from b12x.quantization.mxfp6 import (
        allocate_bf16_to_fp6_tma_outputs,
        compile_bf16_to_fp6_tma,
    )

    device = _require_sm120()
    m, width = 256, 2048
    gen = torch.Generator(device="cpu").manual_seed(123)
    # Use small integer BF16 inputs so relu2(x) is exact in both FP32 and BF16:
    x = torch.randint(-4, 5, (m, width), generator=gen, dtype=torch.int32).to(
        device=device, dtype=torch.bfloat16
    )
    act_bf16 = F.relu(x).square().contiguous()

    packed_fused, scale_fused = allocate_fused_act_mxfp6_outputs(
        m, width, scale_layout="swizzled", device=device
    )
    fused_act_mxfp6(
        x,
        packed_fused,
        scale_fused,
        activation="relu2",
        scale_layout="swizzled",
        use_pdl=False,
        fast_math=False,
    )

    tma_launch = compile_bf16_to_fp6_tma(m, width, fmt="e3m2", emit="packed")
    tma_out = allocate_bf16_to_fp6_tma_outputs(
        m, width, device=device, emit="packed", zero_init=False
    )
    unit_gs = torch.ones((1,), dtype=torch.float32, device=device)
    tma_launch(act_bf16, unit_gs, tma_out.packed_a_flat, tma_out.scale_flat)
    torch.cuda.synchronize(device)

    assert torch.equal(packed_fused, tma_out.packed_a_storage.squeeze(0))
    assert torch.equal(scale_fused.reshape(-1), tma_out.scale_storage.reshape(-1))


def test_gpu_unaligned_contiguous_inputs_and_outputs() -> None:
    """SM120 GPU: real contiguous unaligned tensors (data_ptr % 16 != 0) match aligned reference."""
    device = _require_sm120()
    m, width = 16, 160
    in_cols = width * 2
    packed_cols = (3 * width) // 4
    _, scale_shape = mxfp6_output_shapes(m, width, scale_layout="swizzled")
    scale_bytes = scale_shape[0] * scale_shape[1]

    gen = torch.Generator(device="cpu").manual_seed(55)
    raw_x = torch.randn((m * in_cols + 3,), generator=gen).to(
        device=device, dtype=torch.bfloat16
    )
    raw_x.mul_(1.25)
    # Slice LAST so storage stays genuinely unaligned (2-byte offset -> % 16 != 0).
    x_unaligned = raw_x[1 : 1 + m * in_cols].view(m, in_cols)
    assert x_unaligned.is_contiguous() and (x_unaligned.data_ptr() % 16) != 0

    raw_p = torch.empty((m * packed_cols + 5,), dtype=torch.uint8, device=device)
    packed_unaligned = raw_p[3 : 3 + m * packed_cols].view(m, packed_cols)
    assert packed_unaligned.is_contiguous() and (packed_unaligned.data_ptr() % 16) != 0

    raw_s = torch.empty((scale_bytes + 7,), dtype=torch.uint8, device=device)
    scale_unaligned = raw_s[1 : 1 + scale_bytes].view(scale_shape)
    assert scale_unaligned.is_contiguous() and (scale_unaligned.data_ptr() % 16) != 0

    fused_act_mxfp6(
        x_unaligned,
        packed_unaligned,
        scale_unaligned,
        activation="silu_and_mul",
        gate_layout="w13",
        scale_layout="swizzled",
    )
    torch.cuda.synchronize(device)

    ref_p, ref_s = fused_act_mxfp6_reference(
        x_unaligned,
        activation="silu_and_mul",
        gate_layout="w13",
        scale_layout="swizzled",
    )
    assert torch.equal(scale_unaligned, ref_s)
    deq_gpu = dequantize_mxfp6(
        packed_unaligned,
        scale_unaligned,
        intermediate_size=width,
        scale_layout="swizzled",
    )
    deq_ref = dequantize_mxfp6(
        ref_p, ref_s, intermediate_size=width, scale_layout="swizzled"
    )
    torch.testing.assert_close(deq_gpu, deq_ref, rtol=0.26, atol=1e-4)


def test_gpu_dynamic_m_cache_size_one_and_side_stream_graph_replays() -> None:
    """SM120 GPU: cache size stays 1 across varying M and side-stream CUDA graph replays stay exact."""
    device = _require_sm120()
    clear_caches()
    width = 2048
    gen = torch.Generator(device="cpu").manual_seed(303)
    for m in (1, 4, 16, 64, 256, 1024, 4096):
        x = (torch.randn((m, width * 2), generator=gen) * 0.75).to(
            device=device, dtype=torch.bfloat16
        )
        p_out, s_out = allocate_fused_act_mxfp6_outputs(
            m, width, scale_layout="swizzled", device=device
        )
        fused_act_mxfp6(
            x,
            p_out,
            s_out,
            activation="silu_and_mul",
            gate_layout="w13",
            scale_layout="swizzled",
            use_pdl=False,
        )
    torch.cuda.synchronize(device)
    assert len(mod._PROGRAM_CACHE) == 1

    # Side-stream CUDA graph capture and 3 replays with changing inputs:
    m = 64
    x_buf = torch.empty((m, width * 2), dtype=torch.bfloat16, device=device)
    p_buf, s_buf = allocate_fused_act_mxfp6_outputs(
        m, width, scale_layout="swizzled", device=device
    )
    handle = compile_fused_act_mxfp6(
        intermediate_size=width,
        activation="silu_and_mul",
        gate_layout="w13",
        scale_layout="swizzled",
        input_dtype=torch.bfloat16,
        use_pdl=True,
        device=device,
    )
    replay_stream = torch.cuda.Stream(device=device)
    replay_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(replay_stream):
        fused_act_mxfp6(
            x_buf,
            p_buf,
            s_buf,
            activation="silu_and_mul",
            gate_layout="w13",
            scale_layout="swizzled",
            use_pdl=True,
            compiled=handle,
        )
    replay_stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph, stream=replay_stream):
            fused_act_mxfp6(
                x_buf,
                p_buf,
                s_buf,
                activation="silu_and_mul",
                gate_layout="w13",
                scale_layout="swizzled",
                use_pdl=True,
                compiled=handle,
            )
        for step in range(3):
            next_x = (torch.randn((m, width * 2), generator=gen) * (0.5 + step)).to(
                device=device, dtype=torch.bfloat16
            )
            x_buf.copy_(next_x)
            p_buf.fill_(0xAA)
            s_buf.fill_(0xAA)
            replay_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(replay_stream):
                graph.replay()
            replay_stream.synchronize()
            ref_p, ref_s = fused_act_mxfp6_reference(
                x_buf,
                activation="silu_and_mul",
                gate_layout="w13",
                scale_layout="swizzled",
            )
            assert torch.equal(s_buf, ref_s)
            deq_g = dequantize_mxfp6(
                p_buf, s_buf, intermediate_size=width, scale_layout="swizzled"
            )
            deq_r = dequantize_mxfp6(
                ref_p, ref_s, intermediate_size=width, scale_layout="swizzled"
            )
            torch.testing.assert_close(deq_g, deq_r, rtol=0.26, atol=1e-4)
    finally:
        graph.reset()


def test_gpu_pdl_early_release_producer_chain() -> None:
    """Invariant #3: SM120 GPU PDL chain (early release -> 8x1ms nanosleep -> st_global_u32 -> consumer), eager + 3 graph replays."""
    device = _require_sm120()
    m, width = 32, 2048
    in_cols = width * 2
    n_u32 = (m * in_cols) // 2  # 2 BF16 elements per u32

    gen = torch.Generator(device="cpu").manual_seed(909)
    src_bf16 = (torch.randn((m, in_cols), generator=gen) * 1.5).to(
        device=device, dtype=torch.bfloat16
    )
    dst_bf16 = torch.full((m, in_cols), -999.0, dtype=torch.bfloat16, device=device)
    p_out, s_out = allocate_fused_act_mxfp6_outputs(
        m, width, scale_layout="swizzled", device=device
    )

    with torch.cuda.device(device):
        producer = cute.compile(
            _EarlyReleasePdlProducerKernel(sleep_steps=8, sleep_ns=1_000_000),
            make_ptr(cutlass.Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(cutlass.Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
            Int32(n_u32),
            current_cuda_stream(),
        )
    consumer = compile_fused_act_mxfp6(
        intermediate_size=width,
        activation="silu_and_mul",
        gate_layout="w13",
        scale_layout="swizzled",
        input_dtype=torch.bfloat16,
        use_pdl=True,
        device=device,
    )

    def _launch_chain() -> None:
        with torch.cuda.device(device):
            producer(
                make_ptr(
                    cutlass.Uint32,
                    src_bf16.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    cutlass.Uint32,
                    dst_bf16.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                Int32(n_u32),
                current_cuda_stream(),
            )
        fused_act_mxfp6(
            dst_bf16,
            p_out,
            s_out,
            activation="silu_and_mul",
            gate_layout="w13",
            scale_layout="swizzled",
            use_pdl=True,
            compiled=consumer,
        )

    # 1. Eager execution check:
    dst_bf16.fill_(-999.0)
    p_out.fill_(0xAA)
    s_out.fill_(0xAA)
    _launch_chain()
    torch.cuda.synchronize(device)

    ref_p, ref_s = fused_act_mxfp6_reference(
        src_bf16,
        activation="silu_and_mul",
        gate_layout="w13",
        scale_layout="swizzled",
    )
    assert torch.equal(s_out, ref_s)
    torch.testing.assert_close(
        dequantize_mxfp6(
            p_out, s_out, intermediate_size=width, scale_layout="swizzled"
        ),
        dequantize_mxfp6(
            ref_p, ref_s, intermediate_size=width, scale_layout="swizzled"
        ),
        rtol=0.26,
        atol=1e-4,
    )

    # 2. CUDA Graph capture + 3 replays on a side stream:
    replay_stream = torch.cuda.Stream(device=device)
    replay_stream.wait_stream(torch.cuda.current_stream(device))
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph, stream=replay_stream):
            _launch_chain()
        for step in range(3):
            next_src = (
                torch.randn((m, in_cols), generator=gen) * (0.8 + 0.4 * step)
            ).to(device=device, dtype=torch.bfloat16)
            src_bf16.copy_(next_src)
            dst_bf16.fill_(-999.0)
            p_out.fill_(0xAA)
            s_out.fill_(0xAA)
            replay_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(replay_stream):
                graph.replay()
            replay_stream.synchronize()

            ref_p, ref_s = fused_act_mxfp6_reference(
                src_bf16,
                activation="silu_and_mul",
                gate_layout="w13",
                scale_layout="swizzled",
            )
            assert torch.equal(s_out, ref_s)
            torch.testing.assert_close(
                dequantize_mxfp6(
                    p_out, s_out, intermediate_size=width, scale_layout="swizzled"
                ),
                dequantize_mxfp6(
                    ref_p, ref_s, intermediate_size=width, scale_layout="swizzled"
                ),
                rtol=0.26,
                atol=1e-4,
            )
    finally:
        graph.reset()


def test_use_pdl_default_and_cold_compile_support_gate_cpu(monkeypatch) -> None:
    """SF1: use_pdl=None delegates to sm120_consumer_pdl_enabled and cold compile gates on is_supported."""
    clear_caches()
    program_off = ProgramKey("cute", "test-fused-act-mxfp6-pdl-off")
    program_on = ProgramKey("cute", "test-fused-act-mxfp6-pdl-on")
    compile_mock = Mock(
        side_effect=(_compiled_stub(program_off), _compiled_stub(program_on))
    )
    pdl_calls: list[tuple[object, object, object]] = []
    pdl_return = {"value": False}

    def _fake_pdl(dev, *, env_var=None, default=False):
        pdl_calls.append((dev, env_var, default))
        return pdl_return["value"]

    monkeypatch.setattr(mod, "b12x_compile", compile_mock)
    monkeypatch.setattr(mod, "load_programs", lambda x: x)
    monkeypatch.setattr(mod, "sm120_consumer_pdl_enabled", _fake_pdl)
    monkeypatch.setattr(mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", lambda *_a, **_kw: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    try:
        # Cold compile fails closed when is_supported(dev) is False.
        monkeypatch.setattr(mod, "is_supported", lambda _d=None: False)
        with pytest.raises(RuntimeError, match="not supported"):
            compile_fused_act_mxfp6(intermediate_size=2048, device="cuda:0")
        assert compile_mock.call_count == 0

        # When supported, use_pdl=None resolves via sm120_consumer_pdl_enabled with B12X_FUSED_ACT_MXFP6_PDL.
        monkeypatch.setattr(mod, "is_supported", lambda _d=None: True)
        h_off = compile_fused_act_mxfp6(intermediate_size=2048, device="cuda:0")
        assert h_off.use_pdl is False
        assert pdl_calls[-1] == (
            torch.device("cuda", 0),
            "B12X_FUSED_ACT_MXFP6_PDL",
            False,
        )

        pdl_return["value"] = True
        h_on = compile_fused_act_mxfp6(intermediate_size=2048, device="cuda:0")
        assert h_on.use_pdl is True
        assert h_on is not h_off

        # Explicit non-bool use_pdl still raises TypeError.
        with pytest.raises(TypeError):
            compile_fused_act_mxfp6(intermediate_size=2048, use_pdl=1, device="cuda:0")  # type: ignore[arg-type]
    finally:
        clear_caches()


def test_reference_module_excluded_from_callable_sources_cpu() -> None:
    """SF2: reference/dequantizer leaf module is excluded from callable_sources(FusedActMxfp6Kernel)."""
    from b12x._lib.source_dependencies import callable_sources

    assert "fused_act_mxfp6_reference" not in mod.__all__
    assert "dequantize_mxfp6" not in mod.__all__
    assert not hasattr(mod, "fused_act_mxfp6_reference")
    assert not hasattr(mod, "dequantize_mxfp6")

    b12x_root = Path(mod.__file__).resolve().parents[1]
    sources = {
        path.name for _m, path in callable_sources(FusedActMxfp6Kernel, b12x_root)
    }
    assert "_fused_act_mxfp6.py" in sources
    assert "_fused_act_mxfp6_reference.py" not in sources


def test_fused_act_mxfp6_deferred_compile_only_returns_tensors_cpu(monkeypatch) -> None:
    """Deferred compile_only_launches() returns (packed_out, scale_out) without invoking run_compiled or load_programs."""
    clear_caches()
    program = ProgramKey("cute", "test-fused-act-mxfp6-deferred-launch")
    deferred = DeferredCuTeKernel(program, ("test", "fused_act_mxfp6"))
    compile_mock = Mock(return_value=deferred)
    load_mock = Mock(side_effect=AssertionError("load_programs must not be called"))
    run_mock = Mock(side_effect=AssertionError("run_compiled must not be called"))
    retained: list[object] = []

    recorded: list[tuple[object, object]] = []

    monkeypatch.setattr(mod, "b12x_compile", compile_mock)
    monkeypatch.setattr(mod, "load_programs", load_mock)
    monkeypatch.setattr(mod, "run_compiled", run_mock)
    monkeypatch.setattr(mod, "is_supported", lambda _d=None: True)
    monkeypatch.setattr(
        mod, "record_program", lambda p, c=None: recorded.append((p, c))
    )
    monkeypatch.setattr(mod, "retain_program_carriers", lambda c: retained.append(c))
    monkeypatch.setattr(mod, "sm120_consumer_pdl_enabled", lambda *_a, **_kw: False)
    monkeypatch.setattr(mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", lambda *_a, **_kw: nullcontext())
    monkeypatch.setattr(
        mod,
        "_validate_runtime_tensors",
        lambda *, x, packed_out, scale_out, **_kw: (
            int(x.shape[0]),
            64,
            torch.device("cuda", 0),
        ),
    )

    x = torch.zeros((4, 128), dtype=torch.bfloat16)
    packed_out = torch.empty((4, 48), dtype=torch.uint8)
    scale_out = torch.empty((4, 2), dtype=torch.uint8)
    compiled_carrier = _compiled_stub(ProgramKey("cute", "test-fused-act-mxfp6-co"))
    try:
        with compile_plan.compile_only_launches():
            out_p, out_s = fused_act_mxfp6(x, packed_out, scale_out)
        assert out_p is packed_out
        assert out_s is scale_out
        assert not isinstance(out_p, DeferredCuTeKernel)
        assert compile_mock.call_count == 1
        assert load_mock.call_count == 0
        assert run_mock.call_count == 0
        assert retained == [deferred]

        # SF1 round-trip: handle = compile_fused_act_mxfp6(...); fused_act_mxfp6(..., compiled=handle)
        # works for both DeferredCuTeKernel under plan_compilations() and unwrapped carrier under compile_only_launches().
        retained.clear()
        recorded.clear()
        with compile_plan.plan_compilations():
            plan_handle = compile_fused_act_mxfp6(intermediate_size=64, device="cuda:0")
            p2, s2 = fused_act_mxfp6(x, packed_out, scale_out, compiled=plan_handle)
        assert plan_handle is deferred
        assert p2 is packed_out and s2 is scale_out
        assert (program, deferred) in recorded
        assert retained.count(deferred) == 2

        retained.clear()
        recorded.clear()
        compile_mock.return_value = compiled_carrier
        with compile_plan.compile_only_launches():
            co_handle = compile_fused_act_mxfp6(intermediate_size=64, device="cuda:0")
            p3, s3 = fused_act_mxfp6(x, packed_out, scale_out, compiled=co_handle)
            with pytest.raises(TypeError, match="compile_fused_act_mxfp6"):
                fused_act_mxfp6(x, packed_out, scale_out, compiled=123)
        assert co_handle is compiled_carrier
        assert p3 is packed_out and s3 is scale_out
        assert (compiled_carrier.__b12x_programs__[0], compiled_carrier) in recorded
        assert retained.count(compiled_carrier) == 2

        # Outside deferred/compile-only scopes, unwrapped carriers must still be rejected.
        with pytest.raises(TypeError, match="compile_fused_act_mxfp6"):
            fused_act_mxfp6(x, packed_out, scale_out, compiled=deferred)
        assert run_mock.call_count == 0
        assert load_mock.call_count == 0
    finally:
        clear_caches()


def test_empty_batch_m0_skips_compile_at_runtime_but_discovers_when_deferred_cpu(
    monkeypatch,
) -> None:
    """SF2: m == 0 skips compilation at runtime (even cold/capturing/unsupported) while preserving deferred discovery."""
    clear_caches()
    program = ProgramKey("cute", "test-fused-act-mxfp6-m0-plan")
    deferred = DeferredCuTeKernel(program, ("test", "fused_act_mxfp6_m0"))
    compile_mock = Mock(return_value=deferred)
    run_mock = Mock(side_effect=AssertionError("run_compiled must not be called"))

    monkeypatch.setattr(mod, "b12x_compile", compile_mock)
    monkeypatch.setattr(mod, "run_compiled", run_mock)
    monkeypatch.setattr(mod, "is_supported", lambda _d=None: False)
    monkeypatch.setattr(mod, "sm120_consumer_pdl_enabled", lambda *_a, **_kw: False)
    monkeypatch.setattr(mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", lambda *_a, **_kw: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(
        mod,
        "_validate_runtime_tensors",
        lambda *, x, packed_out, scale_out, **_kw: (
            int(x.shape[0]),
            64,
            torch.device("cuda", 0),
        ),
    )

    x_empty = torch.empty((0, 128), dtype=torch.bfloat16)
    p_empty = torch.empty((0, 48), dtype=torch.uint8)
    s_empty = torch.empty((0, 2), dtype=torch.uint8)
    try:
        # Runtime m == 0: zero compilation, zero is_supported/capture failure.
        out_p, out_s = fused_act_mxfp6(x_empty, p_empty, s_empty)
        assert out_p is p_empty and out_s is s_empty
        assert compile_mock.call_count == 0

        # Explicit mismatched compiled handle is still rejected even when m == 0.
        bad_handle = mod._CompiledFusedActMxfp6(
            program=deferred,
            device_ordinal=0,
            intermediate_size=128,
            activation="silu_and_mul",
            gate_layout="w13",
            scale_layout="linear",
            input_dtype=torch.bfloat16,
            source_cutlass_dtype=mod.cutlass.BFloat16,
            use_pdl=False,
            fast_math=False,
        )
        with pytest.raises(ValueError, match="does not match"):
            fused_act_mxfp6(x_empty, p_empty, s_empty, compiled=bad_handle)
        assert compile_mock.call_count == 0

        # Under plan_compilations(), m == 0 still discovers/records the kernel.
        with compile_plan.plan_compilations():
            out_p2, out_s2 = fused_act_mxfp6(x_empty, p_empty, s_empty)
        assert out_p2 is p_empty and out_s2 is s_empty
        assert compile_mock.call_count == 1
        assert run_mock.call_count == 0
    finally:
        clear_caches()


def test_partial_output_preallocation_allocates_only_missing_buffer_cpu(
    monkeypatch,
) -> None:
    """SF3: providing one of packed_out or scale_out allocates only the omitted buffer."""
    clear_caches()

    class _FakeCudaTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data: torch.Tensor):
            return torch.Tensor._make_subclass(cls, data, require_grad=False)

        @property
        def device(self) -> torch.device:  # type: ignore[override]
            return torch.device("cuda", 0)

        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

    alloc_calls: list[tuple[tuple[int, ...], torch.dtype, object]] = []
    real_empty = torch.empty

    def _spy_empty(shape, *, dtype=None, device=None, **kwargs):
        shape_tuple = tuple(int(d) for d in shape)
        alloc_calls.append((shape_tuple, dtype, device))
        return _FakeCudaTensor(real_empty(shape_tuple, dtype=dtype))

    monkeypatch.setattr(mod.torch, "empty", _spy_empty)
    monkeypatch.setattr(mod, "sm120_consumer_pdl_enabled", lambda *_a, **_kw: False)

    x_zero = _FakeCudaTensor(real_empty((0, 128), dtype=torch.bfloat16))
    p_given = _FakeCudaTensor(real_empty((0, 48), dtype=torch.uint8))
    s_given = _FakeCudaTensor(real_empty((0, 2), dtype=torch.uint8))
    try:
        # packed_out provided, scale_out omitted -> allocates ONLY scale_out.
        alloc_calls.clear()
        out_p, out_s = fused_act_mxfp6(x_zero, packed_out=p_given, scale_out=None)
        assert out_p is p_given
        assert tuple(out_s.shape) == (0, 2)
        assert alloc_calls == [((0, 2), torch.uint8, torch.device("cuda", 0))]

        # scale_out provided, packed_out omitted -> allocates ONLY packed_out.
        alloc_calls.clear()
        out_p, out_s = fused_act_mxfp6(x_zero, packed_out=None, scale_out=s_given)
        assert out_s is s_given
        assert tuple(out_p.shape) == (0, 48)
        assert alloc_calls == [((0, 48), torch.uint8, torch.device("cuda", 0))]

        # Both omitted -> allocates both packed_out and scale_out.
        alloc_calls.clear()
        out_p, out_s = fused_act_mxfp6(x_zero)
        assert tuple(out_p.shape) == (0, 48)
        assert tuple(out_s.shape) == (0, 2)
        assert alloc_calls == [
            ((0, 48), torch.uint8, torch.device("cuda", 0)),
            ((0, 2), torch.uint8, torch.device("cuda", 0)),
        ]
    finally:
        clear_caches()


def test_frozen_kernel_resolution_fails_before_is_supported_cpu(monkeypatch) -> None:
    """Nit #2: kernel resolution freeze fails before calling is_supported or b12x_compile on cache miss."""
    from b12x._lib.runtime_control import (
        KernelResolutionFrozenError,
        kernel_resolution_guard,
    )

    clear_caches()
    is_supported_mock = Mock(side_effect=AssertionError("is_supported must not run"))
    compile_mock = Mock(side_effect=AssertionError("b12x_compile must not run"))
    monkeypatch.setattr(mod, "is_supported", is_supported_mock)
    monkeypatch.setattr(mod, "b12x_compile", compile_mock)
    monkeypatch.setattr(mod, "sm120_consumer_pdl_enabled", lambda *_a, **_kw: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    try:
        with kernel_resolution_guard("test-frozen"):
            with pytest.raises(KernelResolutionFrozenError, match="frozen"):
                compile_fused_act_mxfp6(intermediate_size=64, device="cuda:0")
        assert is_supported_mock.call_count == 0
        assert compile_mock.call_count == 0
    finally:
        clear_caches()
