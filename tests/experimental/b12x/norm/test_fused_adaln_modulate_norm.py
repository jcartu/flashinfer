# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU, offline-SM120-compile, and SM120 GPU tests for ``b12x.norm._fused_adaln_modulate_norm``."""

from __future__ import annotations

from contextlib import nullcontext

import pytest
import torch
import torch.nn.functional as F

from b12x.norm import _fused_adaln_modulate_norm as mod
from b12x.norm._fused_adaln_modulate_norm import (
    MAX_HIDDEN_SIZE,
    CompiledAdaLnModulateNorm,
    FusedAdaLnModulateNormKernel,
    _check_aliasing,
    clear_caches,
    compile_fused_adaln_modulate_norm,
    fused_adaln_modulate_norm,
    fused_adaln_modulate_norm_pointer_specs,
    is_supported,
    validate_adaln_geometry,
)
from b12x.norm._fused_adaln_modulate_norm_reference import (
    fused_adaln_modulate_norm_reference,
)

DIT_HIDDEN_SIZES = (2560, 3072, 3840, 4096)


def _require_sm12x() -> torch.device:
    if not torch.cuda.is_available() or not is_supported():
        pytest.skip("SM120/SM121 CUDA device required")
    return torch.device("cuda", torch.cuda.current_device())


# ---------------------------------------------------------------------------
# CPU unit tests
# ---------------------------------------------------------------------------


def test_validate_adaln_geometry_and_strict_int_bool_cpu() -> None:
    for d in DIT_HIDDEN_SIZES:
        validate_adaln_geometry(hidden_size=d, norm_type="layernorm")
        validate_adaln_geometry(
            hidden_size=d, norm_type="rmsnorm", gate_activation="tanh"
        )
        k = FusedAdaLnModulateNormKernel(hidden_size=d, norm_type="layernorm")
        assert k.vectorized is True
        assert k.pack_items == 1
        assert k.threads == d // 8
        assert 1 <= k.warps <= 16

    # Tail / non-multiple-of-8 scalar geometry and large geometry
    k_tail = FusedAdaLnModulateNormKernel(
        hidden_size=130, norm_type="rmsnorm", vectorized=False
    )
    assert k_tail.vectorized is False
    assert k_tail.scalar_items >= 1
    assert 1 <= k_tail.warps <= 16

    k_large = FusedAdaLnModulateNormKernel(hidden_size=MAX_HIDDEN_SIZE, vectorized=True)
    assert k_large.threads == 512
    assert k_large.pack_items == 4

    # Strict non-bool int enforcement on hidden_size
    for bad_d in (True, False, 0, -8, 3072.0, "3072", MAX_HIDDEN_SIZE + 8, None):
        with pytest.raises(ValueError, match="hidden_size"):
            validate_adaln_geometry(hidden_size=bad_d)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="hidden_size"):
            FusedAdaLnModulateNormKernel(hidden_size=bad_d)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="hidden_size"):
            compile_fused_adaln_modulate_norm(hidden_size=bad_d, device="cuda:0")  # type: ignore[arg-type]

    # Vectorized requires divisibility by 8
    with pytest.raises(ValueError, match="divisible by 8"):
        validate_adaln_geometry(hidden_size=130, vectorized=True)

    # Invalid norm_type / gate_activation
    for bad_norm in ("batchnorm", "", None, 1):
        with pytest.raises(ValueError, match="norm_type"):
            validate_adaln_geometry(hidden_size=256, norm_type=bad_norm)  # type: ignore[arg-type]
    for bad_act in ("sigmoid", "gelu", "", None, True):
        with pytest.raises(ValueError, match="gate_activation"):
            validate_adaln_geometry(hidden_size=256, gate_activation=bad_act)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="gate_activation"):
            FusedAdaLnModulateNormKernel(
                hidden_size=256,
                has_residual_gate=False,
                gate_activation=bad_act,  # type: ignore[arg-type]
            )

    # Non-bool flags must be rejected
    for flag_name in (
        "has_weight",
        "weight_fp32",
        "has_scale",
        "scale_fp32",
        "has_shift",
        "shift_fp32",
        "has_residual_gate",
        "gate_fp32",
        "vectorized",
        "fast_math",
        "use_pdl",
    ):
        with pytest.raises(ValueError, match=flag_name):
            FusedAdaLnModulateNormKernel(hidden_size=256, **{flag_name: 1})  # type: ignore[arg-type]


def test_is_supported_device_validation_and_delegation_cpu(monkeypatch) -> None:
    calls: list[object] = []

    def fake_default(device=None):
        calls.append(device)
        return True

    monkeypatch.setattr(mod, "default_is_supported", fake_default)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)

    # Malformed, bool, CPU, and out-of-range ordinals (incl. Torch 2.14.1 int8 wrap cuda:256)
    bad_devices: tuple[object, ...] = (
        True,
        False,
        -1,
        2,
        128,
        256,
        99999,
        "cpu",
        "cuda:-1",
        "cuda:2",
        "cuda:128",
        "cuda:256",
        "cuda:abc",
        "cuda:" + "9" * 5000,
        "cuda:",
        "cuda:0:1",
        "cuda:+0",
        "cuda: 0",
        "",
        "mps",
        "bogus",
        torch.device("cpu"),
        torch.device("cuda", 2),
        1.5,
        object(),
    )
    for bad in bad_devices:
        assert is_supported(bad) is False, f"expected False for {bad!r}"
    assert calls == [], f"invalid devices must not reach default_is_supported: {calls}"

    # Valid CUDA targets delegate cleanly to default_is_supported
    for good in (None, "cuda", "cuda:0", "cuda:1", 0, 1, torch.device("cuda", 0)):
        assert is_supported(good) is True, f"expected True for {good!r}"
    assert len(calls) == 7

    # RuntimeError / AcceleratorError from default_is_supported returns False cleanly
    def raising_default(device=None):
        raise RuntimeError("simulated CUDA accelerator error")

    monkeypatch.setattr(mod, "default_is_supported", raising_default)
    assert is_supported("cuda:0") is False


@pytest.mark.parametrize("hidden_size", [64, 130, 2560, 3072, 3840, 4096])
def test_reference_layernorm_and_rmsnorm_dit_variants_cpu(hidden_size: int) -> None:
    torch.manual_seed(100 + hidden_size)
    batch, seq = 2, 5
    x_3d = torch.randn((batch, seq, hidden_size), dtype=torch.bfloat16)
    x_2d = x_3d.reshape(batch * seq, hidden_size)
    weight_bf16 = torch.randn((hidden_size,), dtype=torch.bfloat16) + 1.0
    weight_fp32 = weight_bf16.float()
    residual_3d = torch.randn_like(x_3d) * 0.5
    residual_2d = residual_3d.reshape(batch * seq, hidden_size)

    # Zero-copy mod.chunk(6, dim=-1) slices (non-contiguous outer stride)
    packed_mod = torch.randn((batch, 6 * hidden_size), dtype=torch.bfloat16) * 0.2
    shift, scale, gate, _, _, _ = packed_mod.chunk(6, dim=-1)
    assert not scale.is_contiguous() and scale.stride(-1) == 1

    # 1) FLUX LayerNorm + scale + shift (3D vs flattened 2D with inferred B & explicit tokens_per_batch)
    out_3d = fused_adaln_modulate_norm_reference(
        x_3d, norm_type="layernorm", scale=scale, shift=shift, eps=1e-6
    )
    out_2d_inf = fused_adaln_modulate_norm_reference(
        x_2d, norm_type="layernorm", scale=scale, shift=shift, eps=1e-6
    )
    out_2d_exp = fused_adaln_modulate_norm_reference(
        x_2d,
        norm_type="layernorm",
        scale=scale,
        shift=shift,
        eps=1e-6,
        tokens_per_batch=seq,
    )
    assert torch.equal(out_3d.reshape_as(x_2d), out_2d_inf)
    assert torch.equal(out_2d_inf, out_2d_exp)

    ln_ref = F.layer_norm(x_3d.float(), (hidden_size,), eps=1e-6)
    flux_expected = (
        ln_ref * (1.0 + scale.float().unsqueeze(1)) + shift.float().unsqueeze(1)
    ).to(torch.bfloat16)
    torch.testing.assert_close(out_3d, flux_expected, atol=1e-2, rtol=1e-2)

    # 2) Qwen-Image scale-only LayerNorm (shift=None)
    out_qwen = fused_adaln_modulate_norm_reference(
        x_3d, norm_type="layernorm", scale=scale.float(), shift=None, eps=1e-6
    )
    qwen_expected = (ln_ref * (1.0 + scale.float().unsqueeze(1))).to(torch.bfloat16)
    torch.testing.assert_close(out_qwen, qwen_expected, atol=1e-2, rtol=1e-2)

    # 3) Z-Image pre-norm: affine RMSNorm + scale-only (shift=None)
    out_zpre = fused_adaln_modulate_norm_reference(
        x_3d,
        norm_type="rmsnorm",
        weight=weight_fp32,
        scale=scale.unsqueeze(1),
        shift=None,
        eps=1e-5,
    )
    rms_ref = F.rms_norm(x_3d.float(), (hidden_size,), weight_fp32, eps=1e-5)
    zpre_expected = (rms_ref * (1.0 + scale.float().unsqueeze(1))).to(torch.bfloat16)
    torch.testing.assert_close(out_zpre, zpre_expected, atol=1e-2, rtol=1e-2)

    # 4) Z-Image sandwiched post-norm: affine RMSNorm + residual + tanh(gate) * out
    out_zpost = fused_adaln_modulate_norm_reference(
        x_2d,
        norm_type="rmsnorm",
        weight=weight_bf16,
        scale=None,
        shift=None,
        residual=residual_2d,
        gate=gate,
        gate_activation="tanh",
        eps=1e-5,
        tokens_per_batch=seq,
    )
    rms_bf16_ref = F.rms_norm(
        x_3d.float(), (hidden_size,), weight_bf16.float(), eps=1e-5
    )
    zpost_expected = (
        (residual_3d.float() + torch.tanh(gate.float().unsqueeze(1)) * rms_bf16_ref)
        .to(torch.bfloat16)
        .reshape(batch * seq, hidden_size)
    )
    torch.testing.assert_close(out_zpost, zpost_expected, atol=1e-2, rtol=1e-2)

    # 5) Full combined: LayerNorm + scale + shift + residual + linear gate
    out_comb = fused_adaln_modulate_norm_reference(
        x_3d,
        norm_type="layernorm",
        scale=scale,
        shift=shift,
        residual=residual_3d,
        gate=gate,
        gate_activation="none",
        eps=1e-6,
    )
    comb_expected = (
        residual_3d.float()
        + gate.float().unsqueeze(1)
        * (ln_ref * (1.0 + scale.float().unsqueeze(1)) + shift.float().unsqueeze(1))
    ).to(torch.bfloat16)
    torch.testing.assert_close(out_comb, comb_expected, atol=1e-2, rtol=1e-2)


def test_reference_numerical_extremes_and_empty_batch_cpu() -> None:
    # Large mean, tiny variance -> exact centered two-pass avoids cancellation
    torch.manual_seed(7)
    d = 256
    x = (1000.0 + 0.05 * torch.randn((2, 4, d), dtype=torch.float32)).to(torch.bfloat16)
    out = fused_adaln_modulate_norm_reference(x, norm_type="layernorm", eps=1e-6)
    expected = F.layer_norm(x.float(), (d,), eps=1e-6).to(torch.bfloat16)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, expected, atol=1e-3, rtol=1e-3)

    # All-zero input with positive eps -> exact zeros, finite
    zeros = torch.zeros((4, d), dtype=torch.bfloat16)
    shift = torch.full((1, d), 0.25, dtype=torch.bfloat16)
    out_z = fused_adaln_modulate_norm_reference(
        zeros, norm_type="rmsnorm", shift=shift, eps=1e-6
    )
    assert torch.equal(out_z, torch.full_like(zeros, 0.25))

    # Empty batch (M=0, B=0, S=0)
    empty_2d = torch.empty((0, d), dtype=torch.bfloat16)
    assert fused_adaln_modulate_norm_reference(empty_2d).shape == (0, d)
    empty_3d = torch.empty((2, 0, d), dtype=torch.bfloat16)
    assert fused_adaln_modulate_norm_reference(empty_3d).shape == (2, 0, d)


def test_aliasing_and_input_validation_cpu() -> None:
    d = 64
    storage = torch.zeros((4, 2 * d), dtype=torch.bfloat16)
    x = storage[:, :d]
    out_disjoint = storage[:, d:]
    w = torch.ones((d,), dtype=torch.bfloat16)
    sc = torch.zeros((2, d), dtype=torch.bfloat16)
    sh = torch.zeros((2, d), dtype=torch.bfloat16)
    res = torch.zeros((4, d), dtype=torch.bfloat16)
    gt = torch.zeros((2, d), dtype=torch.bfloat16)

    # Disjoint 2D and 3D column slices and exact in-place aliases (out is x, out is residual) are valid
    _check_aliasing(
        x=x, weight=w, scale=sc, shift=sh, residual=res, gate=gt, out=out_disjoint
    )
    storage_3d = torch.zeros((2, 2, 2 * d), dtype=torch.bfloat16)
    _check_aliasing(
        x=storage_3d[:, :, :d],
        weight=w,
        scale=sc,
        shift=sh,
        residual=None,
        gate=None,
        out=storage_3d[:, :, d:],
    )
    _check_aliasing(x=x, weight=w, scale=sc, shift=sh, residual=res, gate=gt, out=x)
    _check_aliasing(x=x, weight=w, scale=sc, shift=sh, residual=res, gate=gt, out=res)

    # Partial overlap with x or residual must raise ValueError
    flat = torch.zeros((4 * d + 8,), dtype=torch.bfloat16)
    x_a = flat[: 4 * d].view(4, d)
    out_shifted = flat[4 : 4 * d + 4].view(4, d)
    with pytest.raises(ValueError, match="not partially"):
        _check_aliasing(
            x=x_a,
            weight=None,
            scale=None,
            shift=None,
            residual=None,
            gate=None,
            out=out_shifted,
        )
    with pytest.raises(ValueError, match="not partially"):
        _check_aliasing(
            x=x,
            weight=None,
            scale=None,
            shift=None,
            residual=x_a,
            gate=gt,
            out=out_shifted,
        )

    # Any overlap with broadcast parameters (weight, scale, shift, gate) must raise ValueError
    with pytest.raises(ValueError, match="weight"):
        _check_aliasing(
            x=x_a,
            weight=x_a[0],
            scale=None,
            shift=None,
            residual=None,
            gate=None,
            out=x_a,
        )
    with pytest.raises(ValueError, match="scale"):
        _check_aliasing(
            x=x_a,
            weight=None,
            scale=x_a[:2],
            shift=None,
            residual=None,
            gate=None,
            out=x_a,
        )
    with pytest.raises(ValueError, match="shift"):
        _check_aliasing(
            x=x_a,
            weight=None,
            scale=None,
            shift=x_a[:2],
            residual=None,
            gate=None,
            out=x_a,
        )
    with pytest.raises(ValueError, match="gate"):
        _check_aliasing(
            x=x_a,
            weight=None,
            scale=None,
            shift=None,
            residual=res,
            gate=x_a[:2],
            out=x_a,
        )

    # Residual / gate pairing, eps, tokens_per_batch, and batch consistency validation
    with pytest.raises(ValueError, match="together"):
        fused_adaln_modulate_norm_reference(x, residual=res, gate=None)
    with pytest.raises(ValueError, match="together"):
        fused_adaln_modulate_norm_reference(x, residual=None, gate=gt)
    for bad_eps in (-1e-6, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="eps"):
            fused_adaln_modulate_norm_reference(x, eps=bad_eps)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="tokens_per_batch"):
        fused_adaln_modulate_norm_reference(x, tokens_per_batch=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="divisible"):
        fused_adaln_modulate_norm_reference(x, tokens_per_batch=3)
    with pytest.raises(ValueError, match="inconsistent"):
        fused_adaln_modulate_norm_reference(
            torch.zeros((6, d), dtype=torch.bfloat16),
            scale=torch.zeros((2, d), dtype=torch.bfloat16),
            shift=torch.zeros((3, d), dtype=torch.bfloat16),
        )
    with pytest.raises(ValueError, match="CUDA device required"):
        fused_adaln_modulate_norm(x)


def test_program_cache_registration_eviction_and_dynamic_m_reuse_cpu(
    monkeypatch,
) -> None:
    """Verify cache registration, eviction, retention, frozen guard, and dynamic-M cache-size == 1."""
    from b12x._lib.compile_plan import ProgramKey, retain_compiled_programs
    from b12x._lib.program_cache import evict_unretained, program_cache_snapshot
    from b12x._lib.runtime_control import (
        KernelResolutionFrozenError,
        kernel_resolution_guard,
    )

    clear_caches()

    compile_calls: list[object] = []

    class _FakeCompiledProgram:
        def __init__(self, idx: int) -> None:
            self.__b12x_programs__ = (
                ProgramKey("cute", f"adaln_fake_prog_{idx}", "test_adaln"),
            )
            self.__b12x_dependencies__ = ()

    def fake_b12x_compile(entry, *args, **kwargs):
        compile_calls.append((entry, kwargs.get("compile_spec")))
        return _FakeCompiledProgram(len(compile_calls))

    monkeypatch.setattr(mod, "b12x_compile", fake_b12x_compile)
    monkeypatch.setattr(mod, "load_programs", lambda carrier: carrier)
    monkeypatch.setattr(mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", lambda _d: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)

    # 1) Compile once -> verify carrier, snapshot registration, and retention across eviction
    with retain_compiled_programs():
        carrier = compile_fused_adaln_modulate_norm(
            hidden_size=3072,
            norm_type="layernorm",
            has_scale=True,
            has_shift=True,
            use_pdl=False,
            device="cuda:0",
        )
        assert isinstance(carrier, CompiledAdaLnModulateNorm)
        assert len(carrier.__b12x_programs__) == 1
        assert carrier.__b12x_dependencies__ == (carrier.program,)
        snap = program_cache_snapshot()
        assert id(mod._PROGRAM_CACHE) in snap
        assert carrier.key in snap[id(mod._PROGRAM_CACHE)][1]

        # Retained inside retain_compiled_programs() -> must survive evict_unretained(empty)
        evict_unretained(frozenset())
        assert carrier.key in mod._PROGRAM_CACHE

        # Cache hit works even while kernel resolution is frozen
        with kernel_resolution_guard("test-freeze"):
            hit = compile_fused_adaln_modulate_norm(
                hidden_size=3072,
                norm_type="layernorm",
                has_scale=True,
                has_shift=True,
                use_pdl=False,
                device="cuda:0",
            )
            assert hit is carrier
            # Cache miss while frozen MUST raise KernelResolutionFrozenError
            with pytest.raises(KernelResolutionFrozenError):
                compile_fused_adaln_modulate_norm(
                    hidden_size=3840,
                    norm_type="rmsnorm",
                    has_weight=True,
                    has_scale=True,
                    has_shift=False,
                    device="cuda:0",
                )

    # 2) Outside retention scope: evict_unretained({prog}) keeps, evict_unretained(empty) evicts
    prog = carrier.__b12x_programs__[0]
    evict_unretained(frozenset({prog}))
    assert carrier.key in mod._PROGRAM_CACHE
    removed = evict_unretained(frozenset())
    assert removed >= 1
    assert carrier.key not in mod._PROGRAM_CACHE

    # 3) Dynamic runtime grid_x: varying M and (B, S) and eps MUST produce cache-size == 1
    clear_caches()
    compile_calls.clear()
    launched_grids: list[tuple[int, int]] = []

    def fake_run_compiled(_program, args):
        # args[-3] is num_tokens, args[-2] is tokens_per_batch
        launched_grids.append((int(args[-3]), int(args[-2])))

    monkeypatch.setattr(mod, "run_compiled", fake_run_compiled)

    class _FakeCudaTensor:
        """Minimal tensor proxy with device.type == 'cuda' for CPU dispatch testing."""

        def __init__(self, cpu_tensor: torch.Tensor) -> None:
            self._t = cpu_tensor
            self.device = torch.device("cuda", 0)
            self.dtype = cpu_tensor.dtype
            self.shape = cpu_tensor.shape
            self.ndim = cpu_tensor.ndim

        def stride(self, dim=None):
            return self._t.stride() if dim is None else self._t.stride(dim)

        def numel(self) -> int:
            return self._t.numel()

        def element_size(self) -> int:
            return self._t.element_size()

        def data_ptr(self) -> int:
            # Force 16-byte aligned synthetic address
            return (self._t.data_ptr() + 15) & ~15

    # Distinct backing buffers (distinct synthetic aligned addresses) for x, scale, shift, out
    d = 3072
    for m, b, eps_v in (
        (1, 1, 1e-6),
        (256, 1, 1e-6),
        (512, 2, 1e-5),
        (1024, 4, 1e-6),
        (3840, 2, 1e-5),
        (4096, 1, 1e-6),
        (6144, 3, 1e-6),
    ):
        s = m // b
        x_buf = _FakeCudaTensor(torch.empty((b, s, d), dtype=torch.bfloat16))
        sc_buf = _FakeCudaTensor(torch.empty((b, d), dtype=torch.bfloat16))
        sh_buf = _FakeCudaTensor(torch.empty((b, d), dtype=torch.bfloat16))
        out_buf = _FakeCudaTensor(torch.empty((b, s, d), dtype=torch.bfloat16))
        fused_adaln_modulate_norm(
            x_buf,  # type: ignore[arg-type]
            norm_type="layernorm",
            scale=sc_buf,  # type: ignore[arg-type]
            shift=sh_buf,  # type: ignore[arg-type]
            eps=eps_v,
            out=out_buf,  # type: ignore[arg-type]
        )

    assert len(compile_calls) == 1, (
        f"expected 1 compile across M, got {len(compile_calls)}"
    )
    assert len(mod._PROGRAM_CACHE) == 1, (
        f"expected cache size == 1 across varying M, got {len(mod._PROGRAM_CACHE)}"
    )
    assert launched_grids == [
        (1, 1),
        (256, 256),
        (512, 256),
        (1024, 256),
        (3840, 1920),
        (4096, 4096),
        (6144, 2048),
    ]
    clear_caches()


def test_offline_sm120a_cute_compile_cpu(monkeypatch) -> None:
    """Offline SM120a CuTe-DSL compilation across PDL, precision, tail, and large branches."""
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Int64

    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_120a")
    cases = (
        dict(
            hidden_size=3072,
            norm_type="layernorm",
            has_scale=True,
            has_shift=True,
            use_pdl=False,
        ),
        dict(
            hidden_size=3072,
            norm_type="layernorm",
            has_scale=True,
            has_shift=True,
            use_pdl=True,
        ),
        dict(
            hidden_size=4096,
            norm_type="layernorm",
            has_scale=True,
            has_shift=False,
            fast_math=True,
            use_pdl=True,
        ),
        dict(
            hidden_size=3840,
            norm_type="rmsnorm",
            has_weight=True,
            weight_fp32=True,
            has_scale=True,
            scale_fp32=True,
            has_shift=False,
            use_pdl=False,
        ),
        dict(
            hidden_size=3840,
            norm_type="rmsnorm",
            has_weight=True,
            has_scale=False,
            has_shift=False,
            has_residual_gate=True,
            gate_activation="tanh",
            use_pdl=True,
        ),
        dict(
            hidden_size=2560,
            norm_type="layernorm",
            has_scale=True,
            has_shift=True,
            has_residual_gate=True,
            gate_activation="none",
            use_pdl=False,
        ),
        dict(
            hidden_size=130,
            norm_type="layernorm",
            has_weight=True,
            has_scale=True,
            has_shift=True,
            has_residual_gate=True,
            gate_activation="tanh",
            vectorized=False,
            use_pdl=True,
        ),
        dict(
            hidden_size=8192,
            norm_type="rmsnorm",
            has_weight=True,
            has_scale=True,
            has_shift=False,
            vectorized=True,
            use_pdl=False,
        ),
    )

    for cfg in cases:
        entry = FusedAdaLnModulateNormKernel(**cfg)
        ptr_specs = fused_adaln_modulate_norm_pointer_specs(
            has_weight=entry.has_weight,
            weight_fp32=entry.weight_fp32,
            has_scale=entry.has_scale,
            scale_fp32=entry.scale_fp32,
            has_shift=entry.has_shift,
            shift_fp32=entry.shift_fp32,
            has_residual_gate=entry.has_residual_gate,
            gate_fp32=entry.gate_fp32,
            vectorized=entry.vectorized,
        )
        fake_ptrs = tuple(
            cute.runtime.make_ptr(
                dtype, 16, cute.AddressSpace.gmem, assumed_align=align
            )
            for _, dtype, align in ptr_specs
        )
        compiled = cute.compile(
            entry,
            *fake_ptrs,
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Float32(1e-6),
            Int32(1),
            Int32(1),
            cute.runtime.make_fake_stream(),
            options="--gpu-arch=sm_120a",
            no_jit_engine=True,
        )
        assert compiled is not None


# ---------------------------------------------------------------------------
# SM120 / SM121 GPU tests (skipped on CPU-only hosts)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "hidden_size,num_tokens,batch_size,norm_type,has_weight,has_scale,has_shift,has_res_gate,gate_act,mod_dtype",
    [
        # FLUX (D=3072): LayerNorm + scale + shift
        (3072, 256, 1, "layernorm", False, True, True, False, "none", torch.bfloat16),
        (3072, 4096, 2, "layernorm", False, True, True, False, "none", torch.float32),
        # Qwen-Image (D=4096): LayerNorm + scale-only (shift=None)
        (4096, 512, 1, "layernorm", False, True, False, False, "none", torch.bfloat16),
        (4096, 6144, 2, "layernorm", False, True, False, False, "none", torch.float32),
        # Z-Image pre-norm (D=3840): affine RMSNorm + scale-only
        (3840, 1024, 2, "rmsnorm", True, True, False, False, "none", torch.bfloat16),
        (3840, 3840, 1, "rmsnorm", True, True, False, False, "none", torch.float32),
        # Z-Image sandwiched post-norm (D=3840): affine RMSNorm + residual + tanh(gate)
        (3840, 1024, 2, "rmsnorm", True, False, False, True, "tanh", torch.bfloat16),
        (3840, 3840, 2, "rmsnorm", True, False, False, True, "tanh", torch.float32),
        # DiT D=2560 full combined with linear residual gate and tanh residual gate
        (2560, 512, 2, "layernorm", False, True, True, True, "none", torch.bfloat16),
        (2560, 1024, 4, "rmsnorm", True, True, True, True, "tanh", torch.float32),
    ],
)
@torch.no_grad()
def test_dit_shapes_and_modes_parity_gpu(
    hidden_size: int,
    num_tokens: int,
    batch_size: int,
    norm_type: str,
    has_weight: bool,
    has_scale: bool,
    has_shift: bool,
    has_res_gate: bool,
    gate_act: str,
    mod_dtype: torch.dtype,
) -> None:
    device = _require_sm12x()
    seq_len = num_tokens // batch_size
    gen = torch.Generator(device=device).manual_seed(
        2026 + hidden_size + num_tokens + batch_size
    )
    x = torch.randn(
        (batch_size, seq_len, hidden_size),
        dtype=torch.bfloat16,
        device=device,
        generator=gen,
    )
    weight = (
        (
            torch.randn((hidden_size,), dtype=mod_dtype, device=device, generator=gen)
            * 0.2
            + 1.0
        )
        if has_weight
        else None
    )
    packed = (
        torch.randn(
            (batch_size, 3 * hidden_size), dtype=mod_dtype, device=device, generator=gen
        )
        * 0.25
    )
    scale_chunk, shift_chunk, gate_chunk = packed.chunk(3, dim=-1)
    scale = scale_chunk if has_scale else None
    shift = shift_chunk if has_shift else None
    residual = torch.randn_like(x) * 0.5 if has_res_gate else None
    gate = gate_chunk if has_res_gate else None
    out = torch.empty_like(x)

    fused_adaln_modulate_norm(
        x,
        norm_type=norm_type,
        weight=weight,
        scale=scale,
        shift=shift,
        residual=residual,
        gate=gate,
        gate_activation=gate_act,
        eps=1e-6,
        out=out,
    )
    ref = fused_adaln_modulate_norm_reference(
        x,
        norm_type=norm_type,
        weight=weight,
        scale=scale,
        shift=shift,
        residual=residual,
        gate=gate,
        gate_activation=gate_act,
        eps=1e-6,
    )
    torch.cuda.synchronize(device)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=1e-2)

    # Flattened 2D [M, D] view must produce bitwise identical output
    out_2d = torch.empty((num_tokens, hidden_size), dtype=torch.bfloat16, device=device)
    fused_adaln_modulate_norm(
        x.reshape(num_tokens, hidden_size),
        norm_type=norm_type,
        weight=weight,
        scale=scale,
        shift=shift,
        residual=None
        if residual is None
        else residual.reshape(num_tokens, hidden_size),
        gate=gate,
        gate_activation=gate_act,
        eps=1e-6,
        out=out_2d,
        tokens_per_batch=seq_len,
    )
    torch.cuda.synchronize(device)
    assert torch.equal(out_2d, out.reshape(num_tokens, hidden_size))


@torch.no_grad()
def test_dynamic_m_single_cache_entry_gpu() -> None:
    """Verify dynamic runtime grid_x keeps cache size == 1 across varying M and (B, S)."""
    device = _require_sm12x()
    clear_caches()
    d = 3072
    for m, b in (
        (1, 1),
        (256, 1),
        (512, 2),
        (1024, 4),
        (3840, 2),
        (4096, 1),
        (6144, 3),
    ):
        s = m // b
        x = torch.randn((b, s, d), dtype=torch.bfloat16, device=device)
        scale = torch.randn((b, d), dtype=torch.bfloat16, device=device) * 0.2
        shift = torch.randn((b, d), dtype=torch.bfloat16, device=device) * 0.2
        out = torch.empty_like(x)
        fused_adaln_modulate_norm(
            x, norm_type="layernorm", scale=scale, shift=shift, eps=1e-6, out=out
        )
        ref = fused_adaln_modulate_norm_reference(
            x, norm_type="layernorm", scale=scale, shift=shift, eps=1e-6
        )
        torch.cuda.synchronize(device)
        torch.testing.assert_close(out, ref, atol=2e-2, rtol=1e-2)
    assert len(mod._PROGRAM_CACHE) == 1


@torch.no_grad()
def test_inplace_aliasing_and_partial_overlap_gpu() -> None:
    device = _require_sm12x()
    b, s, d = 2, 128, 3840
    x = torch.randn((b, s, d), dtype=torch.bfloat16, device=device)
    w = torch.randn((d,), dtype=torch.bfloat16, device=device) + 1.0
    sc = torch.randn((b, d), dtype=torch.bfloat16, device=device) * 0.2
    res = torch.randn((b, s, d), dtype=torch.bfloat16, device=device) * 0.5
    gt = torch.randn((b, d), dtype=torch.bfloat16, device=device) * 0.3

    # Exact in-place out is x
    ref_x = fused_adaln_modulate_norm_reference(
        x, norm_type="rmsnorm", weight=w, scale=sc, eps=1e-5
    )
    x_inplace = x.clone()
    fused_adaln_modulate_norm(
        x_inplace, norm_type="rmsnorm", weight=w, scale=sc, eps=1e-5, out=x_inplace
    )
    torch.cuda.synchronize(device)
    torch.testing.assert_close(x_inplace, ref_x, atol=2e-2, rtol=1e-2)

    # Exact in-place out is residual
    ref_res = fused_adaln_modulate_norm_reference(
        x,
        norm_type="rmsnorm",
        weight=w,
        residual=res,
        gate=gt,
        gate_activation="tanh",
        eps=1e-5,
    )
    res_inplace = res.clone()
    fused_adaln_modulate_norm(
        x,
        norm_type="rmsnorm",
        weight=w,
        residual=res_inplace,
        gate=gt,
        gate_activation="tanh",
        eps=1e-5,
        out=res_inplace,
    )
    torch.cuda.synchronize(device)
    torch.testing.assert_close(res_inplace, ref_res, atol=2e-2, rtol=1e-2)

    # Partial overlap must raise ValueError before launch
    flat = torch.zeros((4 * d + 8,), dtype=torch.bfloat16, device=device)
    with pytest.raises(ValueError, match="not partially"):
        fused_adaln_modulate_norm(
            flat[: 4 * d].view(4, d),
            out=flat[4 : 4 * d + 4].view(4, d),
        )


@torch.no_grad()
def test_numerical_edge_cases_tail_and_fast_math_gpu() -> None:
    device = _require_sm12x()

    # Large-mean small-variance LayerNorm (tests exact centered two-pass in registers)
    x_shift = (
        1000.0 + 0.05 * torch.randn((4, 3072), dtype=torch.float32, device=device)
    ).to(torch.bfloat16)
    out_shift = fused_adaln_modulate_norm(x_shift, norm_type="layernorm", eps=1e-6)
    ref_shift = fused_adaln_modulate_norm_reference(
        x_shift, norm_type="layernorm", eps=1e-6
    )
    torch.cuda.synchronize(device)
    assert torch.isfinite(out_shift).all()
    torch.testing.assert_close(out_shift, ref_shift, atol=2e-2, rtol=1e-2)

    # Tail scalar fallback: non-multiple-of-8 dims and unaligned base pointer
    for d_tail in (12, 130, 3076):
        xt = torch.randn((2, 16, d_tail), dtype=torch.bfloat16, device=device)
        wt = torch.randn((d_tail,), dtype=torch.bfloat16, device=device) + 1.0
        sct = torch.randn((2, d_tail), dtype=torch.bfloat16, device=device) * 0.2
        sht = torch.randn((2, d_tail), dtype=torch.bfloat16, device=device) * 0.2
        rst = torch.randn_like(xt) * 0.5
        gtt = torch.randn((2, d_tail), dtype=torch.bfloat16, device=device) * 0.3
        ot = fused_adaln_modulate_norm(
            xt,
            norm_type="layernorm",
            weight=wt,
            scale=sct,
            shift=sht,
            residual=rst,
            gate=gtt,
            gate_activation="tanh",
            eps=1e-6,
        )
        rt = fused_adaln_modulate_norm_reference(
            xt,
            norm_type="layernorm",
            weight=wt,
            scale=sct,
            shift=sht,
            residual=rst,
            gate=gtt,
            gate_activation="tanh",
            eps=1e-6,
        )
        torch.cuda.synchronize(device)
        torch.testing.assert_close(ot, rt, atol=2e-2, rtol=1e-2)

    # Unaligned base pointer on D=256 (triggers scalar fallback cleanly)
    unaligned_buf = torch.randn((4, 257), dtype=torch.bfloat16, device=device)
    xu = unaligned_buf[:, 1:]
    ou = torch.empty((4, 256), dtype=torch.bfloat16, device=device)
    fused_adaln_modulate_norm(xu, norm_type="rmsnorm", eps=1e-5, out=ou)
    ru = fused_adaln_modulate_norm_reference(xu, norm_type="rmsnorm", eps=1e-5)
    torch.cuda.synchronize(device)
    torch.testing.assert_close(ou, ru, atol=2e-2, rtol=1e-2)

    # fast_math=True parity
    xf = torch.randn((2, 64, 3840), dtype=torch.bfloat16, device=device)
    rf = torch.randn_like(xf) * 0.5
    gf = torch.randn((2, 3840), dtype=torch.bfloat16, device=device) * 0.4
    of = fused_adaln_modulate_norm(
        xf,
        norm_type="rmsnorm",
        residual=rf,
        gate=gf,
        gate_activation="tanh",
        fast_math=True,
    )
    ref_f = fused_adaln_modulate_norm_reference(
        xf,
        norm_type="rmsnorm",
        residual=rf,
        gate=gf,
        gate_activation="tanh",
    )
    torch.cuda.synchronize(device)
    torch.testing.assert_close(of, ref_f, atol=3e-2, rtol=2e-2)

    # M=0 empty batch is a clean no-op
    empty = torch.empty((0, 3072), dtype=torch.bfloat16, device=device)
    empty_out = torch.empty_like(empty)
    assert fused_adaln_modulate_norm(empty, out=empty_out) is empty_out


@torch.no_grad()
def test_cuda_graph_capture_changed_replay_and_capture_miss_guard_gpu() -> None:
    device = _require_sm12x()
    b, s, d = 2, 256, 3072
    x = torch.randn((b, s, d), dtype=torch.bfloat16, device=device)
    scale = torch.randn((b, d), dtype=torch.bfloat16, device=device) * 0.2
    shift = torch.randn((b, d), dtype=torch.bfloat16, device=device) * 0.2
    residual = torch.randn((b, s, d), dtype=torch.bfloat16, device=device) * 0.5
    gate = torch.randn((b, d), dtype=torch.bfloat16, device=device) * 0.3
    out = torch.empty_like(x)

    # Pre-compile before capture
    compile_fused_adaln_modulate_norm(
        hidden_size=d,
        norm_type="layernorm",
        has_scale=True,
        has_shift=True,
        has_residual_gate=True,
        gate_activation="tanh",
        device=device,
    )
    fused_adaln_modulate_norm(
        x,
        norm_type="layernorm",
        scale=scale,
        shift=shift,
        residual=residual,
        gate=gate,
        gate_activation="tanh",
        eps=1e-6,
        out=out,
    )
    torch.cuda.synchronize(device)

    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph, stream=stream):
            fused_adaln_modulate_norm(
                x,
                norm_type="layernorm",
                scale=scale,
                shift=shift,
                residual=residual,
                gate=gate,
                gate_activation="tanh",
                eps=1e-6,
                out=out,
            )

        # Mutate every input, poison output with NaN, replay with zero allocations
        for step in range(3):
            x.normal_(mean=0.2 * step, std=1.0)
            scale.normal_(mean=0.0, std=0.25)
            shift.normal_(mean=0.0, std=0.25)
            residual.normal_(mean=0.0, std=0.5)
            gate.normal_(mean=0.0, std=0.4)
            out.fill_(float("nan"))
            alloc_before = torch.cuda.memory_allocated(device)
            with torch.cuda.stream(stream):
                graph.replay()
            stream.synchronize()
            assert torch.cuda.memory_allocated(device) == alloc_before
            ref = fused_adaln_modulate_norm_reference(
                x,
                norm_type="layernorm",
                scale=scale,
                shift=shift,
                residual=residual,
                gate=gate,
                gate_activation="tanh",
                eps=1e-6,
            )
            assert torch.isfinite(out).all()
            torch.testing.assert_close(out, ref, atol=2e-2, rtol=1e-2)
    finally:
        graph.reset()

    # Fail-closed capture-time cache miss guard
    clear_caches()
    miss_graph = torch.cuda.CUDAGraph()
    try:
        with pytest.raises(RuntimeError, match="CUDA Graph capture"):
            with torch.cuda.graph(miss_graph, stream=stream):
                fused_adaln_modulate_norm(
                    x,
                    norm_type="layernorm",
                    scale=scale,
                    shift=shift,
                    residual=residual,
                    gate=gate,
                    gate_activation="tanh",
                    eps=1e-6,
                    out=out,
                )
    finally:
        miss_graph.reset()


@torch.no_grad()
def test_pdl_producer_consumer_ordering_gpu() -> None:
    """Verify SM120 PDL wait/launch_dependents ordering against a live producer kernel."""
    import cutlass.cute as cute
    from cutlass import BFloat16, Float32, Int32
    from b12x._lib.compiler import compile as b12x_compile, run_compiled
    from b12x._lib.utils.device import current_cuda_stream
    from b12x._lib.utils.pointers import make_ptr

    device = _require_sm12x()

    class _PdlProducer:
        def __init__(self, width: int) -> None:
            self.width = width

        @cute.jit
        def __call__(self, x, scale, rows, bias, stream):
            self.kernel(x, scale, bias).launch(
                grid=(rows, 1, 1),
                block=(256, 1, 1),
                stream=stream,
                use_pdl=False,
            )

        @cute.kernel
        def kernel(self, x, scale, bias):
            row = Int32(cute.arch.block_idx()[0])
            tid = Int32(cute.arch.thread_idx()[0])
            col = tid
            while col < Int32(self.width):
                idx = row * Int32(self.width) + col
                val = bias + Float32(col % Int32(17)) * Float32(0.05)
                x[idx] = BFloat16(val)
                if row == Int32(0):
                    scale[col] = BFloat16(Float32(0.1) * bias)
                col = col + Int32(256)
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()

    rows, width = 128, 3072
    x = torch.empty((rows, width), dtype=torch.bfloat16, device=device)
    scale = torch.empty((1, width), dtype=torch.bfloat16, device=device)
    out = torch.empty_like(x)

    producer = b12x_compile(
        _PdlProducer(width),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        Int32(rows),
        Float32(1.0),
        current_cuda_stream(),
    )
    compile_fused_adaln_modulate_norm(
        hidden_size=width,
        norm_type="layernorm",
        has_scale=True,
        has_shift=False,
        use_pdl=True,
        device=device,
    )

    for step in range(6):
        x.fill_(-50.0)
        scale.fill_(-50.0)
        out.fill_(float("nan"))
        bias_val = 0.3 + 0.25 * step
        run_compiled(
            producer,
            (
                make_ptr(
                    BFloat16, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                make_ptr(
                    BFloat16, scale.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                Int32(rows),
                Float32(bias_val),
                current_cuda_stream(),
            ),
        )
        fused_adaln_modulate_norm(
            x,
            norm_type="layernorm",
            scale=scale,
            shift=None,
            eps=1e-6,
            out=out,
            use_pdl=True,
        )
        torch.cuda.synchronize(device)
        ref = fused_adaln_modulate_norm_reference(
            x, norm_type="layernorm", scale=scale, shift=None, eps=1e-6
        )
        assert torch.isfinite(out).all()
        torch.testing.assert_close(out, ref, atol=2e-2, rtol=1e-2)


def test_planning_does_not_poison_program_cache_and_compile_only_skips_load_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x._lib.compile_plan import compile_only_launches, plan_compilations

    clear_caches()
    compile_calls: list[bool] = []
    load_calls: list[object] = []

    def _fake_compile(*args, **kwargs):
        is_plan = mod.planning()
        compile_calls.append(is_plan)
        return ("deferred-program" if is_plan else "ready-program", len(compile_calls))

    monkeypatch.setattr(
        mod, "_normalize_cuda_device", lambda dev: torch.device("cuda", 0)
    )
    monkeypatch.setattr(mod.torch.cuda, "device", lambda dev: nullcontext())
    monkeypatch.setattr(mod.torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(mod, "b12x_compile", _fake_compile)
    monkeypatch.setattr(
        mod, "load_programs", lambda carrier: load_calls.append(carrier.program)
    )

    try:
        with plan_compilations():
            planned = compile_fused_adaln_modulate_norm(
                hidden_size=3072,
                norm_type="layernorm",
                has_scale=True,
                has_shift=True,
            )
        assert planned.program == ("deferred-program", 1)
        assert load_calls == []
        assert len(mod._PROGRAM_CACHE) == 0

        ready = compile_fused_adaln_modulate_norm(
            hidden_size=3072,
            norm_type="layernorm",
            has_scale=True,
            has_shift=True,
        )
        assert ready.program == ("ready-program", 2)
        assert load_calls == [("ready-program", 2)]
        assert ready.pointer_specs == fused_adaln_modulate_norm_pointer_specs(
            has_weight=False,
            weight_fp32=False,
            has_scale=True,
            scale_fp32=False,
            has_shift=True,
            shift_fp32=False,
            has_residual_gate=False,
            gate_fp32=False,
            vectorized=True,
        )

        # Subsequent call hits cache with the ready carrier, not the deferred one.
        cached = compile_fused_adaln_modulate_norm(
            hidden_size=3072,
            norm_type="layernorm",
            has_scale=True,
            has_shift=True,
        )
        assert cached is ready
        assert len(compile_calls) == 2

        # compile_only_launches() compiles and caches without calling load_programs().
        clear_caches()
        load_calls.clear()
        with compile_only_launches():
            meta_only = compile_fused_adaln_modulate_norm(
                hidden_size=3840,
                norm_type="rmsnorm",
                has_weight=True,
                has_scale=False,
                has_shift=False,
            )
        assert meta_only.program == ("ready-program", 3)
        assert load_calls == []
        assert len(mod._PROGRAM_CACHE) == 1
    finally:
        clear_caches()
