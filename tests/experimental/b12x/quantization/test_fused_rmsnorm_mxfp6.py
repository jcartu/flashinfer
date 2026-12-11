# SPDX-License-Identifier: Apache-2.0
"""CPU and SM120 GPU tests for FusedRmsNormMxfp6Kernel."""

from __future__ import annotations

import ast
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import Mock
import weakref

import pytest
import torch

from b12x._lib import gating as _gating
from b12x._lib import program_cache
from b12x._lib.compile_plan import (
    DeferredCuTeKernel,
    ProgramKey,
    evict_planning_artifacts,
    observe_programs,
    program_keys,
    retain_compiled_programs,
)
from b12x._lib.fp6 import (
    dequant_mxfp6_torch,
    expand_mxfp6_packed_to_bytes,
    mx_gs_numerator,
    pack_fp6_codes_tensor,
    quantize_grouped_mxfp6_torch,
    unswizzle_mxfp6_scales,
)
from b12x.quantization.mxfp6 import _fused_rmsnorm_mxfp6 as mod
from b12x.quantization.mxfp6._fused_rmsnorm_mxfp6 import (
    FusedRmsNormMxfp6Kernel,
    allocate_fused_rmsnorm_mxfp6_outputs,
    compile_fused_rmsnorm_mxfp6,
    fused_rmsnorm_mxfp6,
    is_supported,
    mxfp6_scale_storage_size,
)
from b12x.quantization.mxfp6._fused_rmsnorm_mxfp6_reference import (
    fused_rmsnorm_mxfp6_reference,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
KERNEL_PATH = (
    REPO_ROOT
    / "flashinfer/experimental/b12x/quantization/mxfp6/_fused_rmsnorm_mxfp6.py"
)

sm120_required = pytest.mark.skipif(
    not is_supported(), reason="requires SM120/SM121 GPU with cutlass-dsl"
)


def _compiled_stub(program: ProgramKey) -> Mock:
    return Mock(__b12x_programs__=(program,), __b12x_dependencies__=())


@contextmanager
def _isolated_exec_cache(monkeypatch):
    """Isolate _EXEC_CACHE in program_cache._MAPPING_CACHES for deterministic CPU tests."""
    entries = [
        entry for entry in program_cache._MAPPING_CACHES if entry[0] is mod._EXEC_CACHE
    ]
    assert len(entries) == 1, "_EXEC_CACHE must be registered once"
    _, mirrors, lock = entries[0]
    assert lock is mod._EXEC_CACHE_LOCK
    guard = lock if lock is not None else nullcontext()
    with guard:
        saved = dict(mod._EXEC_CACHE)
        mod._EXEC_CACHE.clear()
    monkeypatch.setattr(program_cache, "_CACHES", weakref.WeakSet())
    monkeypatch.setattr(program_cache, "_MAPPING_CACHES", entries)
    try:
        yield
    finally:
        with guard:
            mod._EXEC_CACHE.clear()
            mod._EXEC_CACHE.update(saved)


def _active_sf_offsets(m: int, k: int) -> torch.Tensor:
    """Flat swizzled SFA byte offsets for logical rows 0..m-1 and blocks 0..k//32-1."""
    num_blocks = k // 32
    cpd4 = (num_blocks + 3) // 4
    rows = torch.arange(m, dtype=torch.int64)[:, None]
    blks = torch.arange(num_blocks, dtype=torch.int64)[None, :]
    r0 = rows >> 7
    r1 = (rows >> 5) & 3
    r2 = rows & 31
    c0 = blks >> 2
    c1 = blks & 3
    return (((r0 * cpd4 + c0) * 32 + r2) * 4 + r1) * 4 + c1


# =============================================================================
# CPU Tests (always run on CPU-only CI)
# =============================================================================


def test_is_supported_gating_contract(monkeypatch):
    # Rejects bool cleanly without raising or treating True as ordinal 1.
    assert is_supported(True) is False
    assert is_supported(False) is False

    # Rejects negative, non-CUDA, and malformed device descriptors cleanly.
    assert is_supported(-1) is False
    assert is_supported("cpu") is False
    assert is_supported("meta") is False
    assert is_supported("not_a_device") is False

    # Simulate an SM120 GPU host with 2 GPUs and cutlass-dsl present.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(_gating, "has_cutlass_dsl", lambda *_a, **_kw: True)
    monkeypatch.setattr(_gating, "get_compute_capability", lambda *_a, **_kw: (12, 0))

    assert is_supported() is True
    assert is_supported(0) is True
    assert is_supported(1) is True
    assert is_supported("cuda:0") is True
    assert is_supported(torch.device("cuda", 1)) is True

    # Out-of-range ordinals return False cleanly and never raise AcceleratorError.
    assert is_supported(2) is False
    assert is_supported(99) is False
    assert is_supported("cuda:2") is False
    assert is_supported("cuda:256") is False
    assert is_supported(10**100) is False
    assert is_supported(torch.device("cuda", 99)) is False
    assert is_supported(True) is False
    assert is_supported(False) is False

    # SM121 is supported.
    monkeypatch.setattr(_gating, "get_compute_capability", lambda *_a, **_kw: (12, 1))
    assert is_supported(0) is True

    # Non-SM12x architectures return False.
    for cc in ((8, 0), (8, 9), (9, 0), (10, 0)):
        monkeypatch.setattr(
            _gating, "get_compute_capability", lambda *_a, _cc=cc, **_kw: _cc
        )
        assert is_supported(0) is False

    # Missing cutlass-dsl returns False even on SM120.
    monkeypatch.setattr(_gating, "get_compute_capability", lambda *_a, **_kw: (12, 0))
    monkeypatch.setattr(_gating, "has_cutlass_dsl", lambda *_a, **_kw: False)
    assert is_supported(0) is False

    # Simulated driver/runtime AcceleratorError inside default_is_supported returns False.
    def _boom(_dev):
        raise RuntimeError("AcceleratorError: invalid device ordinal")

    monkeypatch.setattr(_gating, "default_is_supported", _boom)
    assert is_supported(0) is False


def test_strict_int_and_bool_validation():
    # Non-bool int checks on constructor.
    with pytest.raises(TypeError, match="not bool"):
        FusedRmsNormMxfp6Kernel(True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="not bool"):
        FusedRmsNormMxfp6Kernel(False)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="int"):
        FusedRmsNormMxfp6Kernel(128.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=">= 32"):
        FusedRmsNormMxfp6Kernel(0)
    with pytest.raises(ValueError, match="multiple of 32"):
        FusedRmsNormMxfp6Kernel(96 + 16)

    # Strict bool checks on flags.
    with pytest.raises(TypeError, match="bool"):
        FusedRmsNormMxfp6Kernel(128, use_pdl=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="bool"):
        FusedRmsNormMxfp6Kernel(128, fast_math=0)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="bool"):
        FusedRmsNormMxfp6Kernel(128, per_row_gs="true")  # type: ignore[arg-type]

    # Invalid format and contradictory flag combinations.
    with pytest.raises(ValueError, match="fmt"):
        FusedRmsNormMxfp6Kernel(128, fmt="e4m3")
    with pytest.raises(ValueError, match="write_residual_out"):
        FusedRmsNormMxfp6Kernel(128, has_residual=False, write_residual_out=True)
    with pytest.raises(ValueError, match="per_row_gs"):
        FusedRmsNormMxfp6Kernel(128, per_row_gs=True, has_global_scale=True)

    # Compiler strict checks.
    with pytest.raises(TypeError, match="not bool"):
        compile_fused_rmsnorm_mxfp6(128, max_m=True, device=0)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="device"):
        compile_fused_rmsnorm_mxfp6(128, device=True)  # type: ignore[arg-type]

    # Allocator strict checks.
    with pytest.raises(TypeError, match="not bool"):
        allocate_fused_rmsnorm_mxfp6_outputs(True, 128, device="cpu")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="not bool"):
        allocate_fused_rmsnorm_mxfp6_outputs(16, False, device="cpu")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="zero_init=False"):
        allocate_fused_rmsnorm_mxfp6_outputs(16, 128, device="cpu", zero_init=False)

    # Valid construction across small, medium, and streaming (>16384) widths.
    k_small = FusedRmsNormMxfp6Kernel(128)
    assert k_small.threads_per_cta == 32 and k_small.cache_in_regs is True
    k_med = FusedRmsNormMxfp6Kernel(7168, fmt="e2m3", has_residual=True)
    assert (
        k_med.threads_per_cta == 256
        and k_med.num_chunks == 4
        and k_med.cache_in_regs is True
    )
    k_huge = FusedRmsNormMxfp6Kernel(20480)
    assert k_huge.threads_per_cta == 256 and k_huge.cache_in_regs is False


def test_exec_cache_reuse_across_distinct_max_m_bundles(monkeypatch):
    program_e3m2 = ProgramKey("cute", "test-fused-rmsnorm-mxfp6-e3m2")
    program_e2m3 = ProgramKey("cute", "test-fused-rmsnorm-mxfp6-e2m3")
    stub_e3m2 = _compiled_stub(program_e3m2)
    stub_e2m3 = _compiled_stub(program_e2m3)
    compile_mock = Mock(side_effect=(stub_e3m2, stub_e2m3))

    monkeypatch.setattr(mod, "b12x_compile", compile_mock)
    monkeypatch.setattr(mod, "make_ptr", lambda *a, **kw: 0)
    monkeypatch.setattr(mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(mod, "raise_if_kernel_resolution_frozen", lambda *a, **kw: None)
    monkeypatch.setattr(torch.cuda, "device", lambda *_a, **_kw: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    with _isolated_exec_cache(monkeypatch):
        b16 = compile_fused_rmsnorm_mxfp6(4096, max_m=16, fmt="e3m2", device=0)
        b256 = compile_fused_rmsnorm_mxfp6(4096, max_m=256, fmt="e3m2", device=0)
        b4096 = compile_fused_rmsnorm_mxfp6(4096, max_m=4096, fmt="e3m2", device=0)

        # Dynamic runtime grid_x: distinct max_m bundles reuse ONE compiled executable.
        assert compile_mock.call_count == 1
        assert len(mod._EXEC_CACHE) == 1
        assert b16.compiled is stub_e3m2
        assert b256.compiled is stub_e3m2
        assert b4096.compiled is stub_e3m2
        assert (b16.max_m, b256.max_m, b4096.max_m) == (16, 256, 4096)

        # Changing fmt creates a distinct executable entry.
        b_e2m3 = compile_fused_rmsnorm_mxfp6(4096, max_m=16, fmt="e2m3", device=0)
        assert compile_mock.call_count == 2
        assert len(mod._EXEC_CACHE) == 2
        assert b_e2m3.compiled is stub_e2m3


def test_program_cache_registration_snapshot_retention_and_eviction(monkeypatch):
    program = ProgramKey("cute", "test-fused-rmsnorm-mxfp6-evict")
    unrelated = ProgramKey("cute", "test-unrelated")
    deferred = DeferredCuTeKernel(program, ("test", "fused_rmsnorm_mxfp6"))
    compiled_1 = _compiled_stub(program)
    compiled_2 = _compiled_stub(program)
    compile_mock = Mock(side_effect=(deferred, compiled_1, compiled_2))

    monkeypatch.setattr(mod, "b12x_compile", compile_mock)
    monkeypatch.setattr(mod, "make_ptr", lambda *a, **kw: 0)
    monkeypatch.setattr(mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(mod, "raise_if_kernel_resolution_frozen", lambda *a, **kw: None)
    monkeypatch.setattr(torch.cuda, "device", lambda *_a, **_kw: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    with _isolated_exec_cache(monkeypatch):
        snap_empty = program_cache.program_cache_snapshot()
        assert id(mod._EXEC_CACHE) in snap_empty
        assert snap_empty[id(mod._EXEC_CACHE)][1] == frozenset()

        # 1. Planning artifact eviction.
        planned = compile_fused_rmsnorm_mxfp6(2048, max_m=16, device=0)
        assert compile_mock.call_count == 1
        assert program_keys(planned) == (program,)
        assert planned.__b12x_dependencies__ == (deferred,)
        assert evict_planning_artifacts((unrelated,)) == 0
        assert evict_planning_artifacts((program,)) == 1
        assert len(mod._EXEC_CACHE) == 0

        # 2. Compiled entry + observer & retention scope preservation.
        with observe_programs() as observed:
            ready = compile_fused_rmsnorm_mxfp6(2048, max_m=16, device=0)
        assert compile_mock.call_count == 2
        assert ready.compiled is compiled_1
        assert observed == {program}
        assert program_keys(ready) == (program,)

        snap_loaded = program_cache.program_cache_snapshot()
        assert len(snap_loaded[id(mod._EXEC_CACHE)][1]) == 1

        # Cache hit inside retain_compiled_programs retains carrier against eviction.
        with retain_compiled_programs():
            with observe_programs() as hit_observed:
                hit = compile_fused_rmsnorm_mxfp6(2048, max_m=128, device=0)
            assert hit.compiled is compiled_1
            assert hit_observed == {program}
            assert program_cache.evict_unretained(()) == 0
            assert len(mod._EXEC_CACHE) == 1

        # Outside retention scope, targeted keep preserves and empty keep evicts.
        assert program_cache.evict_unretained((program,)) == 0
        assert len(mod._EXEC_CACHE) == 1
        assert program_cache.evict_unretained(()) == 1
        assert len(mod._EXEC_CACHE) == 0

        # Next compile rebuilds cleanly.
        rebuilt = compile_fused_rmsnorm_mxfp6(2048, max_m=32, device=0)
        assert compile_mock.call_count == 3
        assert rebuilt.compiled is compiled_2

        # discard_added_programs drops entry added since snap_empty.
        dropped = program_cache.discard_added_programs(snap_empty, owned={program})
        assert dropped == 1
        assert len(mod._EXEC_CACHE) == 0


@pytest.mark.parametrize("fmt", ["e3m2", "e2m3"])
@pytest.mark.parametrize("per_row_gs", [True, False])
@pytest.mark.parametrize("has_residual", [False, True])
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
def test_reference_matches_b12x_fp6_quantizer_and_dequant_cpu(
    fmt, per_row_gs, has_residual, weight_dtype
):
    torch.manual_seed(17)
    m, k = 5, 256
    x = (torch.randn(m, k, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    x[0, 0] = 6.0
    x[m - 1].zero_()  # All-zero row edge case (clamp_min 1e-6).
    residual = (
        (torch.randn(m, k, dtype=torch.float32) * 0.25).to(torch.bfloat16)
        if has_residual
        else None
    )
    if residual is not None:
        residual[m - 1].zero_()
    weight = (torch.randn(k, dtype=torch.float32) * 0.8 + 0.5).to(weight_dtype)
    w_gscale = torch.tensor([0.75], dtype=torch.float32)
    global_scale = None if per_row_gs else torch.tensor([2.0], dtype=torch.float32)

    ref = fused_rmsnorm_mxfp6_reference(
        x,
        weight,
        eps=1e-6,
        fmt=fmt,
        residual=residual,
        per_row_gs=per_row_gs,
        global_scale=global_scale,
        w_gscale=w_gscale,
        pad_rows=True,
    )
    assert ref.codes.shape == (128, k)
    assert ref.scales.numel() == mxfp6_scale_storage_size(m, k)
    assert ref.normed_out is not None and ref.normed_out.shape == (m, k)
    assert ref.alpha_out is not None and ref.alpha_out.shape == (1,)

    # Cross-check against b12x._lib.fp6.quantize_grouped_mxfp6_torch on the
    # normed (and optionally per-row pre-scaled) input.
    if per_row_gs:
        assert ref.inv_gs_out is not None and ref.inv_gs_out.shape == (m,)
        amax_r = ref.normed_out.abs().amax(dim=1, keepdim=True).float()
        gs_r = (mx_gs_numerator(fmt) / amax_r.clamp_min(1e-6).double()).float()
        q_in = (ref.normed_out.float() * gs_r).to(torch.bfloat16).float()
        gs_for_quant = torch.ones((1,), dtype=torch.float32)
        expected_alpha = (1.0 / w_gscale.double()).float()
    else:
        assert ref.inv_gs_out is None
        q_in = ref.normed_out.float()
        gs_for_quant = global_scale
        expected_alpha = (1.0 / (global_scale.double() * w_gscale.double())).float()

    torch.testing.assert_close(ref.alpha_out, expected_alpha, rtol=0.0, atol=0.0)

    packed_ref, sf_view_ref = quantize_grouped_mxfp6_torch(
        q_in.unsqueeze(0),
        torch.tensor([m], dtype=torch.int32),
        gs_for_quant,
        fmt=fmt,
        bf16_round=False,
    )
    bytes_ref = expand_mxfp6_packed_to_bytes(packed_ref[:, :, 0], k)
    sf_rows_ref = unswizzle_mxfp6_scales(sf_view_ref, m, k // 32).view(torch.uint8)
    sf_rows_ours = unswizzle_mxfp6_scales(ref.scales, m, k // 32).view(torch.uint8)

    torch.testing.assert_close(sf_rows_ours, sf_rows_ref, rtol=0.0, atol=0.0)
    # Codes match bit-for-bit on all non-zero elements; signed zero (+0 vs -0)
    # both decode to 0.0.
    mask_zero_ours = (ref.codes[:m] & 0x1F) == 0
    mask_zero_ref = (bytes_ref & 0x1F) == 0
    assert mask_zero_ours.equal(mask_zero_ref)
    mask_nonzero = ~mask_zero_ours
    torch.testing.assert_close(
        ref.codes[:m][mask_nonzero], bytes_ref[mask_nonzero], rtol=0.0, atol=0.0
    )

    # Verify dequantized reconstruction matches quantized normed input closely.
    packed_ours = pack_fp6_codes_tensor(ref.codes[:m])
    deq = dequant_mxfp6_torch(
        packed_ours,
        ref.scales,
        num_fp6=k,
        fmt=fmt,
        global_scale=gs_for_quant,
        scales_swizzled=True,
    )
    if per_row_gs:
        deq = deq * ref.inv_gs_out.float().unsqueeze(1)
    assert torch.isfinite(deq).all()
    cos = torch.nn.functional.cosine_similarity(
        deq[: m - 1].reshape(-1), ref.normed_out[: m - 1].float().reshape(-1), dim=0
    ).item()
    assert cos > 0.99, f"expected high cosine reconstruction, got {cos}"


def test_launcher_input_and_aliasing_validation_cpu():
    # _validate_runtime_tensors rejects CPU tensors and invalid eps cleanly.
    m, k = 4, 128
    x = torch.zeros((m, k), dtype=torch.bfloat16)
    w = torch.ones((k,), dtype=torch.bfloat16)
    out = allocate_fused_rmsnorm_mxfp6_outputs(
        m, k, device="cpu", write_normed_out=True, write_residual_out=True
    )

    with pytest.raises(ValueError, match="finite"):
        mod._validate_runtime_tensors(
            x=x,
            weight=w,
            codes=out.codes,
            scales=out.scales,
            eps=float("nan"),
            hidden_size=k,
            max_m=None,
            has_residual=False,
            write_residual_out=False,
            weight_is_fp32=False,
            write_normed_out=False,
            per_row_gs=True,
            has_global_scale=False,
            has_alpha=False,
            residual=None,
            residual_out=None,
            normed_out=None,
            global_scale=None,
            w_gscale=None,
            alpha_out=None,
            inv_gs_out=out.inv_gs_out,
        )
    with pytest.raises(ValueError, match=">= 0.0"):
        mod._validate_runtime_tensors(
            x=x,
            weight=w,
            codes=out.codes,
            scales=out.scales,
            eps=-1e-6,
            hidden_size=k,
            max_m=None,
            has_residual=False,
            write_residual_out=False,
            weight_is_fp32=False,
            write_normed_out=False,
            per_row_gs=True,
            has_global_scale=False,
            has_alpha=False,
            residual=None,
            residual_out=None,
            normed_out=None,
            global_scale=None,
            w_gscale=None,
            alpha_out=None,
            inv_gs_out=out.inv_gs_out,
        )
    with pytest.raises(ValueError, match="CUDA tensor"):
        fused_rmsnorm_mxfp6(
            x,
            w,
            codes=out.codes,
            scales=out.scales,
            inv_gs_out=out.inv_gs_out,
        )

    # Overlap helpers directly verify partial vs exact aliasing detection.
    buf = torch.zeros((2, m, k), dtype=torch.bfloat16)
    a = buf[0]
    b = buf[1]
    partial = buf.view(-1)[k // 2 : k // 2 + m * k].view(m, k)
    assert not mod._tensors_overlap(a, b)
    assert mod._tensors_overlap(a, partial)
    assert not mod._tensors_exact_alias(a, partial)
    assert mod._tensors_exact_alias(a, buf[0])

    # Exercise full aliasing contract on CPU tensors via _validate_aliasing.
    w_gscale = torch.tensor([0.5], dtype=torch.float32)
    # Exact aliasing of residual_out with residual is allowed.
    mod._validate_aliasing(
        x=a,
        weight=w,
        codes=out.codes,
        scales=out.scales,
        residual=b,
        residual_out=b,
        normed_out=out.normed_out,
        global_scale=None,
        w_gscale=w_gscale,
        alpha_out=out.alpha_out,
        inv_gs_out=out.inv_gs_out,
    )
    # Partial aliasing of residual_out with residual is rejected.
    with pytest.raises(ValueError, match="only exactly"):
        mod._validate_aliasing(
            x=a,
            weight=w,
            codes=out.codes,
            scales=out.scales,
            residual=b,
            residual_out=partial,
            normed_out=None,
            global_scale=None,
            w_gscale=None,
            alpha_out=None,
            inv_gs_out=out.inv_gs_out,
        )
    # Overlapping codes and scales is rejected.
    with pytest.raises(ValueError, match="must not overlap"):
        mod._validate_aliasing(
            x=a,
            weight=w,
            codes=out.codes,
            scales=out.codes.view(-1)[: out.scales.numel()],
            residual=None,
            residual_out=None,
            normed_out=None,
            global_scale=None,
            w_gscale=None,
            alpha_out=None,
            inv_gs_out=out.inv_gs_out,
        )
    # alpha_out aliasing read-only w_gscale is rejected.
    with pytest.raises(ValueError, match="read-only input"):
        mod._validate_aliasing(
            x=a,
            weight=w,
            codes=out.codes,
            scales=out.scales,
            residual=None,
            residual_out=None,
            normed_out=None,
            global_scale=None,
            w_gscale=w_gscale,
            alpha_out=w_gscale,
            inv_gs_out=out.inv_gs_out,
        )
    # Non-aliasable output overlapping input x is rejected.
    with pytest.raises(ValueError, match="must not overlap input"):
        mod._validate_aliasing(
            x=a,
            weight=w,
            codes=a.view(torch.uint8),
            scales=out.scales,
            residual=None,
            residual_out=None,
            normed_out=None,
            global_scale=None,
            w_gscale=None,
            alpha_out=None,
            inv_gs_out=out.inv_gs_out,
        )

    # Verify bool stream rejection on bundle.launch directly.
    dummy_bundle = mod.FusedRmsNormMxfp6Bundle(
        compiled=Mock(),
        hidden_size=k,
        fmt="e3m2",
        has_residual=False,
        write_residual_out=False,
        weight_is_fp32=False,
        write_normed_out=False,
        per_row_gs=True,
        has_global_scale=False,
        has_alpha=False,
        fast_math=False,
        use_pdl=True,
        device_ordinal=0,
        max_m=m,
    )
    with pytest.raises(TypeError, match="stream must not be a bool"):
        dummy_bundle.launch(
            x,
            w,
            codes=out.codes,
            scales=out.scales,
            inv_gs_out=out.inv_gs_out,
            stream=True,  # type: ignore[arg-type]
        )


def test_pdl_wait_and_launch_order_and_no_inline_asm_or_cross_group_imports():
    source = KERNEL_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(KERNEL_PATH))

    # 1. Zero llvm.inline_asm in _fused_rmsnorm_mxfp6.py.
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Attribute) and fn.attr == "inline_asm":
                pytest.fail(f"Unexpected llvm.inline_asm at line {node.lineno}")

    # 2. Zero cross-group imports (must only import b12x._lib.*).
    forbidden_groups = (
        "b12x.moe",
        "b12x.attention",
        "b12x.sequence",
        "b12x.norm",
        "b12x.gemm",
        "b12x.comm",
    )
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                for grp in forbidden_groups:
                    assert not (
                        alias.name == grp or alias.name.startswith(grp + ".")
                    ), f"Cross-group import {alias.name} forbidden"
        elif isinstance(node, ast.ImportFrom) and node.module:
            for grp in forbidden_groups:
                assert not (node.module == grp or node.module.startswith(grp + ".")), (
                    f"Cross-group import {node.module} forbidden"
                )

    # 3. PDL wait at entry and sync_threads -> launch_dependents at epilogue.
    kernel_cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "FusedRmsNormMxfp6Kernel"
    )
    kernel_fn = next(
        n
        for n in kernel_cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "kernel"
    )
    wait_lines: list[int] = []
    launch_dep_lines: list[int] = []
    sync_lines: list[int] = []
    store_lines: list[int] = []
    for node in ast.walk(kernel_fn):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Attribute):
            attr = node.func.attr
            if attr == "griddepcontrol_wait":
                wait_lines.append(node.lineno)
            elif attr == "griddepcontrol_launch_dependents":
                launch_dep_lines.append(node.lineno)
            elif attr == "sync_threads":
                sync_lines.append(node.lineno)
            elif attr.startswith("st_global"):
                store_lines.append(node.lineno)
        elif isinstance(node.func, ast.Name) and node.func.id.startswith("st_global"):
            store_lines.append(node.lineno)

    assert len(wait_lines) == 1
    assert len(launch_dep_lines) == 1
    assert wait_lines[0] < min(store_lines), (
        "griddepcontrol_wait must precede all stores"
    )
    assert max(store_lines) < launch_dep_lines[0], (
        "griddepcontrol_launch_dependents must follow all stores"
    )
    assert any(max(store_lines) < sl < launch_dep_lines[0] for sl in sync_lines), (
        "sync_threads must run between stores and griddepcontrol_launch_dependents"
    )


# =============================================================================
# SM120 GPU Tests (auto-skipped on CPU-only / non-SM12x hosts)
# =============================================================================


@sm120_required
@pytest.mark.parametrize("fmt", ["e3m2", "e2m3"])
@pytest.mark.parametrize("per_row_gs", [True, False])
@pytest.mark.parametrize("has_residual", [False, True])
@pytest.mark.parametrize("m,k", [(1, 128), (5, 512), (16, 4096), (130, 7168)])
def test_gpu_bit_exact_vs_reference(fmt, per_row_gs, has_residual, m, k):
    torch.manual_seed(42 + m + k)
    device = torch.device("cuda", torch.cuda.current_device())
    x = (torch.randn(m, k, device=device) * 0.4).to(torch.bfloat16)
    x[0, k - 1] = 5.5
    if m > 1:
        x[m - 1].zero_()
    residual = (
        (torch.randn(m, k, device=device) * 0.3).to(torch.bfloat16)
        if has_residual
        else None
    )
    if residual is not None and m > 1:
        residual[m - 1].zero_()
    weight = (torch.randn(k, device=device) * 0.7 + 0.5).to(torch.bfloat16)
    w_gscale = torch.tensor([0.5], dtype=torch.float32, device=device)
    global_scale = (
        None if per_row_gs else torch.tensor([1.5], dtype=torch.float32, device=device)
    )

    out = allocate_fused_rmsnorm_mxfp6_outputs(
        m,
        k,
        device=device,
        write_normed_out=True,
        write_residual_out=has_residual,
        per_row_gs=per_row_gs,
        has_alpha=True,
    )
    fused_rmsnorm_mxfp6(
        x,
        weight,
        codes=out.codes,
        scales=out.scales,
        eps=1e-6,
        fmt=fmt,
        residual=residual,
        residual_out=out.residual_out,
        normed_out=out.normed_out,
        per_row_gs=per_row_gs,
        global_scale=global_scale,
        w_gscale=w_gscale,
        alpha_out=out.alpha_out,
        inv_gs_out=out.inv_gs_out,
        fast_math=False,
        use_pdl=True,
    )
    ref = fused_rmsnorm_mxfp6_reference(
        x,
        weight,
        eps=1e-6,
        fmt=fmt,
        residual=residual,
        per_row_gs=per_row_gs,
        global_scale=global_scale,
        w_gscale=w_gscale,
        pad_rows=True,
    )
    torch.testing.assert_close(out.normed_out, ref.normed_out, rtol=0.0, atol=0.0)
    if has_residual:
        torch.testing.assert_close(
            out.residual_out, ref.residual_out, rtol=0.0, atol=0.0
        )
    torch.testing.assert_close(out.codes[:m], ref.codes[:m], rtol=0.0, atol=0.0)
    off = _active_sf_offsets(m, k).to(device).reshape(-1)
    torch.testing.assert_close(
        out.scales.view(-1)[off], ref.scales.view(-1)[off], rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(out.alpha_out, ref.alpha_out, rtol=0.0, atol=0.0)
    if per_row_gs:
        torch.testing.assert_close(out.inv_gs_out, ref.inv_gs_out, rtol=0.0, atol=0.0)


@sm120_required
@pytest.mark.parametrize("fmt", ["e3m2", "e2m3"])
@pytest.mark.parametrize("m", [1, 5, 16, 128, 256])
def test_gpu_bit_exact_vs_b12x_bf16_to_fp6_small_m_and_tma(fmt, m):
    """Verify codes, swizzled UE8M0 scales, alpha, and inv_gs match existing b12x quantizers bit-for-bit."""
    from b12x.quantization.mxfp6 import (
        allocate_bf16_to_fp6_tma_outputs,
        compile_bf16_to_fp6_tma,
    )
    from b12x.quantization.mxfp6.bf16_to_fp6_small_m import (
        SMALL_M_MAX,
        compile_bf16_to_fp6_small_m,
    )
    from b12x.quantization.mxfp6.fp6_row_gs import compile_fp6_row_gs

    torch.manual_seed(99 + m)
    k = 512
    device = torch.device("cuda", torch.cuda.current_device())
    x = (torch.randn(m, k, device=device) * 0.5).to(torch.bfloat16)
    weight = (torch.randn(k, device=device) * 0.6 + 0.4).to(torch.bfloat16)
    w_gscale = torch.tensor([0.5], dtype=torch.float32, device=device)

    out = allocate_fused_rmsnorm_mxfp6_outputs(
        m,
        k,
        device=device,
        write_normed_out=True,
        per_row_gs=True,
        has_alpha=True,
    )
    fused_rmsnorm_mxfp6(
        x,
        weight,
        codes=out.codes,
        scales=out.scales,
        eps=1e-6,
        fmt=fmt,
        normed_out=out.normed_out,
        per_row_gs=True,
        w_gscale=w_gscale,
        alpha_out=out.alpha_out,
        inv_gs_out=out.inv_gs_out,
        fast_math=False,
        use_pdl=True,
    )

    ref_q = allocate_bf16_to_fp6_tma_outputs(m, k, device=device, emit="bytes")
    alpha_ref = torch.empty((1,), dtype=torch.float32, device=device)
    inv_gs_ref = torch.empty((m,), dtype=torch.bfloat16, device=device)
    if m <= SMALL_M_MAX:
        small_launch = compile_bf16_to_fp6_small_m(m, k, fmt=fmt, per_row=True)
        small_launch(
            out.normed_out,
            w_gscale,
            ref_q.packed_a_flat,
            ref_q.scale_flat,
            alpha_ref,
            inv_gs_ref,
        )
    else:
        gs_pr = torch.empty((m,), dtype=torch.float32, device=device)
        compile_fp6_row_gs(m, k, fmt=fmt)(
            out.normed_out, w_gscale, gs_pr, inv_gs_ref, alpha_ref
        )
        compile_bf16_to_fp6_tma(m, k, fmt=fmt, emit="bytes", per_row=True)(
            out.normed_out, gs_pr, ref_q.packed_a_flat, ref_q.scale_flat
        )

    codes_ref = ref_q.packed_a_storage.view(m, k)
    off = _active_sf_offsets(m, k).to(device).reshape(-1)
    torch.testing.assert_close(out.codes[:m], codes_ref[:m], rtol=0.0, atol=0.0)
    torch.testing.assert_close(
        out.scales.view(-1)[off], ref_q.scale_flat[off], rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(out.alpha_out, alpha_ref, rtol=0.0, atol=0.0)
    torch.testing.assert_close(out.inv_gs_out, inv_gs_ref, rtol=0.0, atol=0.0)


@sm120_required
def test_gpu_streaming_large_k_and_fp32_weight():
    """Exercise streaming fallback (K=20480 > 16384) and FP32 affine weight."""
    torch.manual_seed(7)
    m, k = 4, 20480
    device = torch.device("cuda", torch.cuda.current_device())
    x = (torch.randn(m, k, device=device) * 0.3).to(torch.bfloat16)
    res = (torch.randn(m, k, device=device) * 0.2).to(torch.bfloat16)
    weight = (torch.randn(k, device=device) * 0.5 + 0.5).to(torch.float32)
    w_gscale = torch.tensor([0.5], dtype=torch.float32, device=device)

    out = allocate_fused_rmsnorm_mxfp6_outputs(
        m,
        k,
        device=device,
        write_normed_out=True,
        write_residual_out=True,
        per_row_gs=True,
        has_alpha=True,
    )
    fused_rmsnorm_mxfp6(
        x,
        weight,
        codes=out.codes,
        scales=out.scales,
        eps=1e-6,
        fmt="e3m2",
        residual=res,
        residual_out=out.residual_out,
        normed_out=out.normed_out,
        per_row_gs=True,
        w_gscale=w_gscale,
        alpha_out=out.alpha_out,
        inv_gs_out=out.inv_gs_out,
    )
    ref = fused_rmsnorm_mxfp6_reference(
        x,
        weight,
        eps=1e-6,
        fmt="e3m2",
        residual=res,
        per_row_gs=True,
        w_gscale=w_gscale,
    )
    off = _active_sf_offsets(m, k).to(device).reshape(-1)
    torch.testing.assert_close(out.codes[:m], ref.codes[:m], rtol=0.0, atol=0.0)
    torch.testing.assert_close(
        out.scales.view(-1)[off], ref.scales.view(-1)[off], rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(out.normed_out, ref.normed_out, rtol=0.0, atol=0.0)
    torch.testing.assert_close(out.residual_out, ref.residual_out, rtol=0.0, atol=0.0)
    torch.testing.assert_close(out.inv_gs_out, ref.inv_gs_out, rtol=0.0, atol=0.0)


@sm120_required
def test_gpu_in_place_aliasing_and_cuda_graph_replay_mutability():
    torch.manual_seed(123)
    m, k = 16, 4096
    device = torch.device("cuda", torch.cuda.current_device())
    x = (torch.randn(m, k, device=device) * 0.4).to(torch.bfloat16)
    res_orig = (torch.randn(m, k, device=device) * 0.3).to(torch.bfloat16)
    res_inplace = res_orig.clone()
    weight = (torch.randn(k, device=device) * 0.5 + 0.5).to(torch.bfloat16)
    w_gscale = torch.tensor([0.5], dtype=torch.float32, device=device)

    out_ref = fused_rmsnorm_mxfp6_reference(
        x,
        weight,
        eps=1e-6,
        fmt="e3m2",
        residual=res_orig,
        per_row_gs=True,
        w_gscale=w_gscale,
    )
    out = allocate_fused_rmsnorm_mxfp6_outputs(
        m, k, device=device, write_normed_out=True, per_row_gs=True, has_alpha=True
    )
    # Exact in-place residual_out=res_inplace.
    fused_rmsnorm_mxfp6(
        x,
        weight,
        codes=out.codes,
        scales=out.scales,
        eps=1e-6,
        fmt="e3m2",
        residual=res_inplace,
        residual_out=res_inplace,
        normed_out=out.normed_out,
        per_row_gs=True,
        w_gscale=w_gscale,
        alpha_out=out.alpha_out,
        inv_gs_out=out.inv_gs_out,
    )
    torch.testing.assert_close(res_inplace, out_ref.residual_out, rtol=0.0, atol=0.0)
    torch.testing.assert_close(out.codes[:m], out_ref.codes[:m], rtol=0.0, atol=0.0)

    # CUDA graph capture with non-mutating residual_out + replay after input mutation.
    res_graph = res_orig.clone()
    res_out_graph = torch.empty_like(res_graph)
    bundle = compile_fused_rmsnorm_mxfp6(
        k,
        max_m=64,
        fmt="e3m2",
        has_residual=True,
        write_residual_out=True,
        write_normed_out=True,
        per_row_gs=True,
        has_alpha=True,
        use_pdl=True,
        device=device,
    )
    # Warmup eager before capture.
    bundle.launch(
        x,
        weight,
        codes=out.codes,
        scales=out.scales,
        eps=1e-6,
        residual=res_graph,
        residual_out=res_out_graph,
        normed_out=out.normed_out,
        w_gscale=w_gscale,
        alpha_out=out.alpha_out,
        inv_gs_out=out.inv_gs_out,
    )
    torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        bundle.launch(
            x,
            weight,
            codes=out.codes,
            scales=out.scales,
            eps=1e-6,
            residual=res_graph,
            residual_out=res_out_graph,
            normed_out=out.normed_out,
            w_gscale=w_gscale,
            alpha_out=out.alpha_out,
            inv_gs_out=out.inv_gs_out,
        )

    # Mutate input buffers in place and replay the captured graph.
    x_new = (torch.randn(m, k, device=device) * 0.7).to(torch.bfloat16)
    res_new = (torch.randn(m, k, device=device) * 0.2).to(torch.bfloat16)
    x.copy_(x_new)
    res_graph.copy_(res_new)
    w_gscale.fill_(0.25)
    graph.replay()
    torch.cuda.synchronize(device)

    expected = fused_rmsnorm_mxfp6_reference(
        x_new,
        weight,
        eps=1e-6,
        fmt="e3m2",
        residual=res_new,
        per_row_gs=True,
        w_gscale=w_gscale,
    )
    off = _active_sf_offsets(m, k).to(device).reshape(-1)
    torch.testing.assert_close(res_graph, res_new, rtol=0.0, atol=0.0)
    torch.testing.assert_close(res_out_graph, expected.residual_out, rtol=0.0, atol=0.0)
    torch.testing.assert_close(out.codes[:m], expected.codes[:m], rtol=0.0, atol=0.0)
    torch.testing.assert_close(
        out.scales.view(-1)[off], expected.scales.view(-1)[off], rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(out.alpha_out, expected.alpha_out, rtol=0.0, atol=0.0)
    torch.testing.assert_close(out.inv_gs_out, expected.inv_gs_out, rtol=0.0, atol=0.0)


def test_max_rows_int32_cap_and_single_validation_cpu(monkeypatch):
    # Nit #1: _MAX_ROWS + _MAX_GRID_X must not overflow signed Int32.
    assert mod._MAX_ROWS + mod._MAX_GRID_X <= (1 << 31) - 1

    # Sub #2: fused_rmsnorm_mxfp6 validates runtime tensors once via _launch_unchecked.
    validate_calls = 0
    orig_validate = mod._validate_runtime_tensors

    def _spy_validate(**kwargs):
        nonlocal validate_calls
        validate_calls += 1
        return orig_validate(**kwargs)

    class _FakeBundle:
        def __init__(self):
            self.unchecked_calls = 0

        def launch(self, *args, **kwargs):
            raise AssertionError("fused_rmsnorm_mxfp6 should use _launch_unchecked")

        def _launch_unchecked(self, *args, **kwargs):
            self.unchecked_calls += 1

    fake_bundle = _FakeBundle()
    monkeypatch.setattr(mod, "_validate_runtime_tensors", _spy_validate)
    monkeypatch.setattr(
        mod, "compile_fused_rmsnorm_mxfp6", lambda *a, **kw: fake_bundle
    )

    class _FakeCudaTensor(torch.Tensor):
        @property
        def device(self) -> torch.device:
            return torch.device("cuda", 0)

    def _as_cuda(t: torch.Tensor) -> torch.Tensor:
        return torch.Tensor._make_subclass(_FakeCudaTensor, t)

    m, k = 4, 128
    x = _as_cuda(torch.zeros((m, k), dtype=torch.bfloat16))
    w = _as_cuda(torch.ones((k,), dtype=torch.bfloat16))
    codes = _as_cuda(torch.zeros((128, k), dtype=torch.uint8))
    scales = _as_cuda(torch.zeros((mxfp6_scale_storage_size(m, k),), dtype=torch.uint8))
    inv_gs = _as_cuda(torch.zeros((m,), dtype=torch.bfloat16))

    fused_rmsnorm_mxfp6(
        x,
        w,
        codes=codes,
        scales=scales,
        per_row_gs=True,
        inv_gs_out=inv_gs,
    )
    assert validate_calls == 1
    assert fake_bundle.unchecked_calls == 1


@sm120_required
def test_untested_spec_key_modes_gpu():
    """Cover fast_math=True, has_alpha=False, use_pdl=False, write_normed_out=False,
    has_residual=True + write_residual_out=False, and per_row_gs=False + has_global_scale=False."""
    device = torch.device("cuda")
    torch.manual_seed(777)
    m, k = 12, 128
    x = (torch.randn((m, k), device=device) * 0.6).to(torch.bfloat16)
    res = (torch.randn((m, k), device=device) * 0.3).to(torch.bfloat16)
    res_orig = res.clone()
    w = (torch.randn((k,), device=device) * 0.5 + 0.5).to(torch.bfloat16)
    off = _active_sf_offsets(m, k).to(device).reshape(-1)

    # 1. has_residual=True, write_residual_out=False, write_normed_out=False,
    #    has_alpha=False, use_pdl=False, per_row_gs=True
    out1 = allocate_fused_rmsnorm_mxfp6_outputs(
        m,
        k,
        device=device,
        write_normed_out=False,
        write_residual_out=False,
        per_row_gs=True,
        has_alpha=False,
    )
    fused_rmsnorm_mxfp6(
        x,
        w,
        codes=out1.codes,
        scales=out1.scales,
        residual=res,
        residual_out=None,
        normed_out=None,
        per_row_gs=True,
        w_gscale=None,
        alpha_out=None,
        inv_gs_out=out1.inv_gs_out,
        use_pdl=False,
    )
    ref1 = fused_rmsnorm_mxfp6_reference(
        x, w, residual=res, per_row_gs=True, w_gscale=None
    )
    torch.cuda.synchronize(device)
    torch.testing.assert_close(res, res_orig, rtol=0.0, atol=0.0)
    torch.testing.assert_close(out1.codes[:m], ref1.codes[:m], rtol=0.0, atol=0.0)
    torch.testing.assert_close(
        out1.scales.view(-1)[off], ref1.scales.view(-1)[off], rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(out1.inv_gs_out, ref1.inv_gs_out, rtol=0.0, atol=0.0)

    # 2. per_row_gs=False, has_global_scale=False (unit scale 1.0), has_alpha=False
    out2 = allocate_fused_rmsnorm_mxfp6_outputs(
        m,
        k,
        device=device,
        write_normed_out=False,
        write_residual_out=False,
        per_row_gs=False,
        has_alpha=False,
    )
    fused_rmsnorm_mxfp6(
        x,
        w,
        codes=out2.codes,
        scales=out2.scales,
        per_row_gs=False,
        global_scale=None,
        w_gscale=None,
        alpha_out=None,
        use_pdl=False,
    )
    ref2 = fused_rmsnorm_mxfp6_reference(
        x, w, per_row_gs=False, global_scale=None, w_gscale=None
    )
    torch.cuda.synchronize(device)
    torch.testing.assert_close(out2.codes[:m], ref2.codes[:m], rtol=0.0, atol=0.0)
    torch.testing.assert_close(
        out2.scales.view(-1)[off], ref2.scales.view(-1)[off], rtol=0.0, atol=0.0
    )

    # 3. fast_math=True (approximate rsqrt; verify close normed_out & high FP6 parity)
    out3 = allocate_fused_rmsnorm_mxfp6_outputs(
        m,
        k,
        device=device,
        write_normed_out=True,
        write_residual_out=False,
        per_row_gs=True,
        has_alpha=False,
    )
    fused_rmsnorm_mxfp6(
        x,
        w,
        codes=out3.codes,
        scales=out3.scales,
        normed_out=out3.normed_out,
        per_row_gs=True,
        inv_gs_out=out3.inv_gs_out,
        fast_math=True,
        use_pdl=False,
    )
    ref3 = fused_rmsnorm_mxfp6_reference(x, w, per_row_gs=True, w_gscale=None)
    torch.cuda.synchronize(device)
    torch.testing.assert_close(
        out3.normed_out.float(), ref3.normed_out.float(), rtol=1e-2, atol=1e-2
    )
    torch.testing.assert_close(
        out3.inv_gs_out.float(), ref3.inv_gs_out.float(), rtol=1e-2, atol=1e-2
    )
    assert (out3.codes[:m] == ref3.codes[:m]).float().mean().item() >= 0.99


@sm120_required
def test_grid_stride_wrap_above_65535_rows_gpu():
    """Exercise grid-stride wraparound with M=65540 > _MAX_GRID_X=65535 (~4 MiB)."""
    device = torch.device("cuda")
    torch.manual_seed(65540)
    m, k = 65540, 32
    x = (torch.randn((m, k), device=device) * 0.5).to(torch.bfloat16)
    w = (torch.randn((k,), device=device) * 0.5 + 0.5).to(torch.bfloat16)
    out = allocate_fused_rmsnorm_mxfp6_outputs(
        m,
        k,
        device=device,
        write_normed_out=False,
        write_residual_out=False,
        per_row_gs=True,
        has_alpha=False,
    )
    fused_rmsnorm_mxfp6(
        x,
        w,
        codes=out.codes,
        scales=out.scales,
        per_row_gs=True,
        inv_gs_out=out.inv_gs_out,
        use_pdl=True,
    )
    ref = fused_rmsnorm_mxfp6_reference(x, w, per_row_gs=True, w_gscale=None)
    torch.cuda.synchronize(device)
    # Check both early rows and the wrapped rows >= 65535.
    torch.testing.assert_close(out.codes[:m], ref.codes[:m], rtol=0.0, atol=0.0)
    torch.testing.assert_close(out.inv_gs_out, ref.inv_gs_out, rtol=0.0, atol=0.0)
    off = _active_sf_offsets(m, k).to(device).reshape(-1)
    torch.testing.assert_close(
        out.scales.view(-1)[off], ref.scales.view(-1)[off], rtol=0.0, atol=0.0
    )


@sm120_required
def test_nan_and_inf_preservation_gpu():
    """Verify NaN/+Inf/-Inf inputs preserve non-finite residual_out/normed_out
    and never corrupt adjacent finite rows."""
    device = torch.device("cuda")
    torch.manual_seed(999)
    m, k = 4, 64
    x = (torch.randn((m, k), device=device) * 0.5).to(torch.bfloat16)
    res = (torch.randn((m, k), device=device) * 0.25).to(torch.bfloat16)
    w = torch.ones((k,), dtype=torch.bfloat16, device=device)
    x[1, 0] = float("nan")
    x[2, 3] = float("inf")
    res[3, 5] = float("-inf")

    out = allocate_fused_rmsnorm_mxfp6_outputs(
        m,
        k,
        device=device,
        write_normed_out=True,
        write_residual_out=True,
        per_row_gs=True,
        has_alpha=False,
    )
    fused_rmsnorm_mxfp6(
        x,
        w,
        codes=out.codes,
        scales=out.scales,
        residual=res,
        residual_out=out.residual_out,
        normed_out=out.normed_out,
        per_row_gs=True,
        inv_gs_out=out.inv_gs_out,
        use_pdl=False,
    )
    torch.cuda.synchronize(device)

    # Row 0 is completely finite and must match reference bit-for-bit.
    ref0 = fused_rmsnorm_mxfp6_reference(
        x[:1], w, residual=res[:1], per_row_gs=True, w_gscale=None
    )
    torch.testing.assert_close(
        out.residual_out[:1], ref0.residual_out, rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(out.normed_out[:1], ref0.normed_out, rtol=0.0, atol=0.0)
    torch.testing.assert_close(out.codes[:1], ref0.codes[:1], rtol=0.0, atol=0.0)

    # Rows 1..3 must preserve non-finite values in residual_out and normed_out.
    assert torch.isnan(out.residual_out[1, 0]).item()
    assert torch.isposinf(out.residual_out[2, 3]).item()
    assert torch.isneginf(out.residual_out[3, 5]).item()
    assert torch.isnan(out.normed_out[1]).all().item()
    assert torch.isnan(out.normed_out[2, 3]).item()
    assert torch.isnan(out.normed_out[3, 5]).item()
