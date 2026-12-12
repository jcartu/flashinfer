# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, offline sm_120a PTX, and SM120 GPU tests for SageAttention2++ diffusion attention."""

from __future__ import annotations

import json
import re
import warnings
from pathlib import Path

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import pytest
import torch
import torch.nn.functional as F
from cutlass import Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

from b12x._lib import compile_plan, program_cache
from b12x._lib.compile_plan import (
    DeferredCuTeKernel,
    compile_only_launches,
    plan_compilations,
)
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_u32,
    st_global_u32,
)
from b12x._lib.source_dependencies import callable_sources
from b12x.attention import _fused_sage2_diffusion_attn as mod
from b12x.attention._fused_sage2_diffusion_attn import (
    FusedSage2DiffusionAttnKernel,
    SAGE2_PDL_ENV_VAR,
    Sage2Workspace,
    allocate_sage2_workspace,
    cache_size,
    clear_caches,
    compile_fused_sage2_diffusion_attn,
    fused_sage2_diffusion_attn,
    fused_sage2_diffusion_attn_stage1,
    fused_sage2_diffusion_attn_stage2,
    is_supported,
    validate_sage2_spec,
)
from b12x.attention._fused_sage2_diffusion_attn_reference import (
    sage2_diffusion_attn_quantized_reference,
    sdpa_fp32_reference,
)
from benchmarks.experimental.b12x import bench_fused_sage2_diffusion_attn as bench


# ---------------------------------------------------------------------------
# Top-level Early-Release PDL Producer Kernel (stride-1, safe under annotations)
# ---------------------------------------------------------------------------


@dsl_user_op
def _nanosleep_u32(ns: Uint32, *, loc=None, ip=None) -> None:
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
    """Release dependents early, sleep multi-ms, then copy u32 words stride-1."""

    def __init__(self, *, sleep_iters: int = 4, sleep_ns: int = 500_000):
        self.sleep_iters = int(sleep_iters)
        self.sleep_ns = int(sleep_ns)

    @cute.jit
    def __call__(
        self,
        src_ptr: cute.Pointer,
        dst_ptr: cute.Pointer,
        n_words: Int32,
        stream: cuda.CUstream,
    ):
        src_u32 = cute.make_tensor(src_ptr, cute.make_layout((n_words,), stride=(1,)))
        dst_u32 = cute.make_tensor(dst_ptr, cute.make_layout((n_words,), stride=(1,)))
        blocks = (n_words + Int32(255)) // Int32(255 + 1)
        self.kernel(src_u32, dst_u32, n_words).launch(
            grid=(blocks, 1, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=False,
        )

    @cute.kernel
    def kernel(
        self,
        src_u32: cute.Tensor,
        dst_u32: cute.Tensor,
        n_words: Int32,
    ):
        cute.arch.griddepcontrol_launch_dependents()
        for _ in cutlass.range_constexpr(self.sleep_iters):
            _nanosleep_u32(Uint32(self.sleep_ns))
        idx = cute.arch.block_idx()[0] * Int32(256) + cute.arch.thread_idx()[0]
        if idx < n_words:
            val = ld_global_u32(get_ptr_as_int64(src_u32, Int64(idx)))
            st_global_u32(get_ptr_as_int64(dst_u32, Int64(idx)), val)


class _FakeDeviceCtx:
    """Real class replacement for torch.cuda.device (safe on live GPU hosts)."""

    def __init__(self, device=None):
        self.device = device

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False


def _require_b12x() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for experimental b12x tests")
    dev = torch.device("cuda", torch.cuda.current_device())
    if not is_supported(dev):
        pytest.skip("SM120/SM121 CUDA device required")
    return dev


def _cosine_and_rel_l2(actual: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    a = actual.to(torch.float32).reshape(-1)
    r = ref.to(torch.float32).reshape(-1)
    cos = float(F.cosine_similarity(a.unsqueeze(0), r.unsqueeze(0)).item())
    rel = float(((a - r).norm() / r.norm().clamp(min=1e-6)).item())
    return cos, rel


def _make_qkv(
    bsz: int,
    seq_q: int,
    seq_k: int,
    h_q: int,
    h_kv: int,
    head_dim: int,
    *,
    dtype: torch.dtype,
    device: torch.device | str,
    seed: int,
    dc_offset: float = 1.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    q = (torch.randn((bsz, seq_q, h_q, head_dim), generator=gen) * 0.5).to(
        dtype=dtype, device=device
    )
    k_bias = torch.randn((1, 1, h_kv, head_dim), generator=gen) * dc_offset
    v_bias = torch.randn((1, 1, h_kv, head_dim), generator=gen) * (dc_offset * 0.8)
    k = (torch.randn((bsz, seq_k, h_kv, head_dim), generator=gen) * 0.5 + k_bias).to(
        dtype=dtype, device=device
    )
    v = (torch.randn((bsz, seq_k, h_kv, head_dim), generator=gen) * 0.5 + v_bias).to(
        dtype=dtype, device=device
    )
    return q.contiguous(), k.contiguous(), v.contiguous()


# ---------------------------------------------------------------------------
# CPU Contract, Cache, Deferred-Plan, PDL & Offline PTX Tests
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_is_supported_and_device_validation_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: False)
        mp.setattr(torch.cuda, "device_count", lambda: 0)
        mp.setattr(mod, "default_is_supported", lambda *_a, **_kw: False)

        assert is_supported(None) is False
        assert is_supported("cuda:0") is False
        assert is_supported(0) is False
        assert is_supported(True) is False
        assert is_supported(False) is False
        assert is_supported("cpu") is False
        assert is_supported("cuda:-1") is False
        assert is_supported("cuda:abc") is False
        assert is_supported(128) is False
        assert is_supported(-1) is False

    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setattr(torch.cuda, "device_count", lambda: 2)
        mp.setattr(mod, "default_is_supported", lambda *_a, **_kw: True)
        assert is_supported("cuda:0") is True
        assert is_supported(1) is True
        assert is_supported(2) is False
        assert is_supported("cuda:99") is False
        assert is_supported(True) is False


@pytest.mark.cpu_only
def test_static_spec_validation_and_cross_rank_compile_spec_invariance_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_caches()
    with pytest.raises(TypeError, match="head_dim"):
        validate_sage2_spec(head_dim=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="head_dim"):
        validate_sage2_spec(head_dim=96)
    with pytest.raises(ValueError, match="in_dtype"):
        validate_sage2_spec(head_dim=128, in_dtype=torch.float32)
    with pytest.raises(TypeError, match="has_key_valid"):
        validate_sage2_spec(head_dim=128, has_key_valid=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="num_stages"):
        validate_sage2_spec(head_dim=128, num_stages=1)
    with pytest.raises(TypeError, match="use_pdl"):
        validate_sage2_spec(head_dim=128, use_pdl=0)  # type: ignore[arg-type]

    seen_specs: list[mod.KernelCompileSpec] = []

    def _fake_compile(_kernel, *_args, compile_spec=None, **_kw):
        seen_specs.append(compile_spec)
        return object()

    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setattr(torch.cuda, "device_count", lambda: 4)
        mp.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        mp.setattr(mod, "is_supported", lambda *_a, **_kw: True)
        mp.setattr(torch.cuda, "device", _FakeDeviceCtx)
        mp.setattr(mod, "current_cuda_stream", lambda: cute.runtime.make_fake_stream())
        mp.setattr(mod, "b12x_compile", _fake_compile)
        mp.setattr(mod, "attach_programs", lambda *_a, **_kw: None)
        mp.setattr(mod, "load_programs", lambda *_a, **_kw: None)
        mp.setattr(mod, "_record_and_retain", lambda *_a, **_kw: None)

        b0 = compile_fused_sage2_diffusion_attn(
            head_dim=128, in_dtype=torch.bfloat16, use_pdl=False, device="cuda:0"
        )
        b3 = compile_fused_sage2_diffusion_attn(
            head_dim=128, in_dtype=torch.bfloat16, use_pdl=False, device="cuda:3"
        )
        assert b0 is not b3
        assert cache_size() == 2
        # Cross-rank disk-cache invariance: zero device ordinal in KernelCompileSpec.
        for s0, s3 in (
            (b0.stats_spec, b3.stats_spec),
            (b0.quant_spec, b3.quant_spec),
            (b0.attn_spec, b3.attn_spec),
        ):
            assert s0.legacy is False
            assert s0 == s3
            assert s0.hash_key == s3.hash_key
            assert s0.json_key == s3.json_key
            assert "ordinal" not in s0.json_key
            assert "device" not in s0.json_key
    clear_caches()


@pytest.mark.cpu_only
def test_deferred_planning_unmocked_and_compile_only_fail_closed_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_caches()
    load_calls = 0
    retained: list[object] = []

    def _fail_load(*_a, **_kw):
        nonlocal load_calls
        load_calls += 1
        raise AssertionError("load_programs must not run in deferred mode")

    def _fake_compile(kernel, *_args, compile_spec=None, **_kw):
        stub = object.__new__(DeferredCuTeKernel)
        stub.fn = kernel
        stub.compile_spec = compile_spec
        stub.__b12x_programs__ = (compile_spec.hash_key,)
        return stub

    # 1. Unmocked offline plan_compilations(): NO torch.cuda.device / stream mocks needed!
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: False)
        mp.setattr(torch.cuda, "device_count", lambda: 0)
        mp.setattr(mod, "is_supported", lambda *_a, **_kw: False)
        mp.setattr(mod, "b12x_compile", _fake_compile)
        mp.setattr(mod, "load_programs", _fail_load)
        mp.setattr(mod, "retain_program_carriers", lambda c: retained.append(c))

        with plan_compilations():
            bundle = compile_fused_sage2_diffusion_attn(
                head_dim=128, in_dtype=torch.bfloat16, use_pdl=False, device="cuda:0"
            )
            assert isinstance(bundle, mod._CompiledSage2Bundle)
            assert isinstance(bundle.attn_raw, DeferredCuTeKernel)
        assert load_calls == 0
        assert cache_size() == 0
        assert len(retained) == 1

    # 2. Non-planning compile_only_launches() FAILS CLOSED on unsupported devices!
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: False)
        mp.setattr(torch.cuda, "device_count", lambda: 0)
        mp.setattr(mod, "is_supported", lambda *_a, **_kw: False)
        mp.setattr(mod, "b12x_compile", _fake_compile)
        mp.setattr(mod, "load_programs", _fail_load)

        with compile_only_launches():
            with pytest.raises(RuntimeError, match="SM120/SM121"):
                compile_fused_sage2_diffusion_attn(
                    head_dim=128,
                    in_dtype=torch.bfloat16,
                    use_pdl=False,
                    device="cuda:0",
                )

    # 3. compile_only_launches() succeeds when device IS supported and bypasses cache/load.
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: False)
        mp.setattr(torch.cuda, "device_count", lambda: 0)
        mp.setattr(mod, "is_supported", lambda *_a, **_kw: True)
        mp.setattr(mod, "b12x_compile", _fake_compile)
        mp.setattr(mod, "load_programs", _fail_load)
        mp.setattr(mod, "retain_program_carriers", lambda c: retained.append(c))

        with compile_only_launches():
            bundle2 = compile_fused_sage2_diffusion_attn(
                head_dim=64, in_dtype=torch.float16, use_pdl=False, device="cuda:0"
            )
            assert isinstance(bundle2.attn_raw, DeferredCuTeKernel)
        assert load_calls == 0
        assert cache_size() == 0
        assert len(retained) == 2
    clear_caches()


@pytest.mark.cpu_only
def test_pdl_default_and_env_overrides_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_caches()
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setattr(torch.cuda, "device_count", lambda: 1)
        mp.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        mp.setattr("b12x._lib.utils.pdl.get_sm_version", lambda *_a, **_kw: 120)
        mp.setattr(mod, "is_supported", lambda *_a, **_kw: True)
        mp.setattr(torch.cuda, "device", _FakeDeviceCtx)
        mp.setattr(mod, "current_cuda_stream", lambda: cute.runtime.make_fake_stream())
        mp.setattr(mod, "b12x_compile", lambda *_a, **_kw: object())
        mp.setattr(mod, "attach_programs", lambda *_a, **_kw: None)
        mp.setattr(mod, "load_programs", lambda *_a, **_kw: None)
        mp.setattr(mod, "_record_and_retain", lambda *_a, **_kw: None)
        mp.delenv("B12X_SM120_CONSUMER_PDL", raising=False)
        mp.delenv(SAGE2_PDL_ENV_VAR, raising=False)

        b_def = compile_fused_sage2_diffusion_attn(head_dim=128, device="cuda:0")
        assert b_def.use_pdl is False

        mp.setenv("B12X_SM120_CONSUMER_PDL", "1")
        b_glob = compile_fused_sage2_diffusion_attn(head_dim=128, device="cuda:0")
        assert b_glob.use_pdl is True

        mp.setenv(SAGE2_PDL_ENV_VAR, "0")
        b_ovr = compile_fused_sage2_diffusion_attn(head_dim=128, device="cuda:0")
        assert b_ovr.use_pdl is False
        assert b_ovr is b_def
    clear_caches()


@pytest.mark.cpu_only
def test_isolated_program_cache_eviction_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Carrier:
        def __init__(self, key):
            self.__b12x_programs__ = (key,)

    k_keep = compile_plan.ProgramKey("cute", "keep_hash", "sage2_keep")
    k_drop = compile_plan.ProgramKey("cute", "drop_hash", "sage2_drop")
    local_cache: dict[tuple, object] = {}
    local_lock = mod.threading.Lock()
    with monkeypatch.context() as mp:
        mp.setattr(program_cache, "_CACHES", [])
        mp.setattr(program_cache, "_MAPPING_CACHES", [(local_cache, (), local_lock)])
        mp.setattr(compile_plan, "_NATIVE_JITS", {})
        local_cache[("keep",)] = _Carrier(k_keep)
        local_cache[("drop",)] = _Carrier(k_drop)
        program_cache.evict_unretained({k_keep})
        assert list(local_cache.keys()) == [("keep",)]
        program_cache.evict_unretained(set())
        assert len(local_cache) == 0


@pytest.mark.cpu_only
def test_reference_leaf_module_isolated_from_callable_sources_cpu() -> None:
    assert "sdpa_fp32_reference" not in mod.__all__
    assert "sage2_diffusion_attn_quantized_reference" not in mod.__all__
    b12x_root = Path(mod.__file__).resolve().parents[1]
    source_names = {
        Path(p).name
        for _mod_name, p in callable_sources(FusedSage2DiffusionAttnKernel, b12x_root)
    }
    assert "_fused_sage2_diffusion_attn_reference.py" not in source_names


@pytest.mark.cpu_only
def test_reference_oracles_and_benchmark_dry_run_cpu(tmp_path: Path) -> None:
    # 1. Reference parity across D=64/128, GQA, S_q != S_kv, key_valid, large DC offsets.
    for bsz, sq, sk, hq, hkv, d, dtype, use_mask in (
        (1, 48, 48, 2, 2, 128, torch.bfloat16, False),
        (1, 37, 69, 4, 2, 128, torch.bfloat16, True),
        (2, 33, 50, 2, 2, 64, torch.float16, False),
    ):
        q, k, v = _make_qkv(
            bsz, sq, sk, hq, hkv, d, dtype=dtype, device="cpu", seed=101 + sq + d
        )
        kv_mask = None
        if use_mask:
            kv_mask = torch.ones((bsz, sk), dtype=torch.bool)
            kv_mask[:, 13:29] = False
        ref_sdpa = sdpa_fp32_reference(q, k, v, key_valid=kv_mask)
        ref_sage = sage2_diffusion_attn_quantized_reference(q, k, v, key_valid=kv_mask)
        cos, rel = _cosine_and_rel_l2(ref_sage, ref_sdpa)
        assert cos >= 0.999, f"CPU quant ref cosine={cos}"
        assert rel < 0.025, f"CPU quant ref rel_l2={rel}"

    # 2. All-masked key_valid returns finite zeros.
    q, k, v = _make_qkv(1, 16, 32, 2, 2, 64, dtype=torch.bfloat16, device="cpu", seed=9)
    all_false = torch.zeros((1, 32), dtype=torch.bool)
    out_zero = sage2_diffusion_attn_quantized_reference(q, k, v, key_valid=all_false)
    assert torch.equal(out_zero, torch.zeros_like(out_zero))

    # 3. Benchmark helpers + --dry-run JSON creation (auto mkdir).
    c0 = bench.DEFAULT_CASES[0]
    small = bench.BenchCase("small_cpu", 1, 32, 48, 4, 2, 64, "bf16", True, 12, 20)
    inp = bench._make_inputs(small, device=torch.device("cpu"), seed=7)
    r_b = bench._reference(inp["q"], inp["k"], inp["v"], key_valid=inp["key_valid"])
    u_b = bench._unfused_sdpa(
        inp["q_bhsd"],
        inp["k_bhsd"],
        inp["v_bhsd"],
        sdpa_mask=inp["sdpa_mask"],
        enable_gqa=True,
    )
    cos_b, _ = _cosine_and_rel_l2(u_b.permute(0, 2, 1, 3), r_b)
    assert cos_b > 0.9999

    out_json = tmp_path / "nested" / "sage2_dry.json"
    bench.main(
        ["--dry-run", "--cold-l2", "--cases", c0.name, "--json-out", str(out_json)]
    )
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["dry_run"] is True
    assert data["cold_l2"] is True
    assert len(data["cases"]) == 1
    assert data["cases"][0]["name"] == c0.name


@pytest.mark.cpu_only
def test_offline_sm120a_ptx_mma_zero_spills_and_pdl_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Compile all 3 Sage2++ kernels + stride-1 PDL producer to sm_120a PTX."""
    monkeypatch.chdir(tmp_path)
    fake_stream = cute.runtime.make_fake_stream()
    for d, dtype, kv_mask, pdl in (
        (128, "bf16", True, True),
        (64, "fp16", False, False),
    ):
        with warnings.catch_warnings(record=True) as wrec:
            warnings.simplefilter("always")
            k_stats = mod._Sage2KVStatsKernel(
                head_dim=d, in_dtype=dtype, has_key_valid=kv_mask, use_pdl=pdl
            )
            k_quant = mod._Sage2QuantKVKernel(
                head_dim=d, in_dtype=dtype, has_key_valid=kv_mask, use_pdl=pdl
            )
            k_attn = FusedSage2DiffusionAttnKernel(
                head_dim=d,
                in_dtype=dtype,
                has_key_valid=kv_mask,
                num_stages=3,
                use_pdl=pdl,
            )
            c_stats = cute.compile(
                k_stats,
                *mod._make_compile_args_stats(fake_stream),
                options=f"--gpu-arch=sm_120a --keep-ptx --dump-dir={tmp_path}",
            )
            c_quant = cute.compile(
                k_quant,
                *mod._make_compile_args_quant(fake_stream),
                options=f"--gpu-arch=sm_120a --keep-ptx --dump-dir={tmp_path}",
            )
            c_attn = cute.compile(
                k_attn,
                *mod._make_compile_args_attn(fake_stream),
                options=f"--gpu-arch=sm_120a --keep-ptx --dump-dir={tmp_path}",
            )
        dep_warns = [str(w.message) for w in wrec if "SmemAllocator" in str(w.message)]
        assert not dep_warns, f"SmemAllocator deprecation warnings: {dep_warns}"
        for name, comp in (("stats", c_stats), ("quant", c_quant), ("attn", c_attn)):
            ptx = comp.__ptx__
            assert len(re.findall(r"\.local\b", ptx)) == 0, f"{name} spilled to .local"
            if pdl:
                assert len(re.findall(r"ld\.global\.nc\b", ptx)) == 0, (
                    f"{name} emitted ld.global.nc under use_pdl=True"
                )
                w_pos = ptx.find("griddepcontrol.wait")
                l_pos = ptx.find("griddepcontrol.launch_dependents")
                assert w_pos != -1 and l_pos != -1 and w_pos < l_pos
            if name == "attn":
                assert "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32" in ptx
                assert "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16" in ptx
                assert "ldmatrix.sync.aligned.m16n16.x1.trans.shared.b8" in ptx
                assert "ldmatrix.sync.aligned.m8n8.x4.shared.b16" in ptx

    # Verify top-level stride-1 PDL producer compiles cleanly with early release < sleep < store.
    prod = _EarlyReleasePdlProducerKernel()
    u32_p = mod.make_ptr(Uint32, 0, cute.AddressSpace.gmem, assumed_align=4)
    c_prod = cute.compile(
        prod,
        u32_p,
        u32_p,
        Int32(0),
        fake_stream,
        options=f"--gpu-arch=sm_120a --keep-ptx --dump-dir={tmp_path}",
    )
    ppt = c_prod.__ptx__
    r_pos = ppt.find("griddepcontrol.launch_dependents")
    s_pos = ppt.find("nanosleep.u32")
    st_pos = ppt.find("st.global.u32")
    assert r_pos != -1 and s_pos != -1 and st_pos != -1
    assert r_pos < s_pos < st_pos


# ---------------------------------------------------------------------------
# SM120 GPU Correctness, Edge Cases, CUDA-Graph & PDL Chain Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    (
        "bsz",
        "seq_q",
        "seq_k",
        "h_q",
        "h_kv",
        "head_dim",
        "dtype",
        "use_mask",
        "use_pdl",
    ),
    [
        # FLUX-style unmasked D=128 BF16 (exact + non-aligned tail).
        (1, 257, 257, 4, 4, 128, torch.bfloat16, False, False),
        (1, 512, 512, 8, 8, 128, torch.bfloat16, False, True),
        # Z-Image-style trailing key_valid mask D=128 BF16.
        (1, 320, 320, 6, 6, 128, torch.bfloat16, True, False),
        # Qwen-Image-style cross-length S_q != S_kv + prefix mask D=128 BF16.
        (1, 256, 352, 8, 8, 128, torch.bfloat16, True, True),
        # Cosmos3-style GQA 4:1 + cross-length + key_valid D=128 BF16.
        (1, 192, 288, 8, 2, 128, torch.bfloat16, True, False),
        # D=64 BF16 and FP16 (both unmasked and masked).
        (1, 257, 257, 4, 4, 64, torch.bfloat16, False, False),
        (2, 145, 211, 4, 2, 64, torch.float16, True, True),
        # FP16 D=128 batched.
        (2, 160, 160, 4, 4, 128, torch.float16, False, False),
    ],
)
def test_gpu_numerical_parity_shapes_dtypes_gqa_and_masks(
    bsz: int,
    seq_q: int,
    seq_k: int,
    h_q: int,
    h_kv: int,
    head_dim: int,
    dtype: torch.dtype,
    use_mask: bool,
    use_pdl: bool,
) -> None:
    device = _require_b12x()
    q, k, v = _make_qkv(
        bsz,
        seq_q,
        seq_k,
        h_q,
        h_kv,
        head_dim,
        dtype=dtype,
        device=device,
        seed=500 + seq_q + seq_k + head_dim,
        dc_offset=2.0,
    )
    key_valid = None
    if use_mask:
        mask = torch.zeros((bsz, seq_k), dtype=torch.bool, device=device)
        mask[:, : min(47, seq_k)] = True
        if seq_k > 96:
            mask[:, 96:] = True
        key_valid = mask

    out = fused_sage2_diffusion_attn(q, k, v, key_valid=key_valid, use_pdl=use_pdl)
    torch.cuda.synchronize(device)
    assert torch.isfinite(out).all().item()

    ref_sdpa = sdpa_fp32_reference(q, k, v, key_valid=key_valid)
    ref_quant = sage2_diffusion_attn_quantized_reference(q, k, v, key_valid=key_valid)
    cos_sdpa, rel_sdpa = _cosine_and_rel_l2(out, ref_sdpa)
    cos_qref, rel_qref = _cosine_and_rel_l2(out, ref_quant)
    assert cos_sdpa >= 0.999, f"cos_sdpa={cos_sdpa:.6f} < 0.999"
    assert rel_sdpa < 0.025, f"rel_sdpa={rel_sdpa:.6f} >= 0.025"
    assert cos_qref >= 0.9995, f"cos_qref={cos_qref:.6f} < 0.9995"
    assert rel_qref < 0.015, f"rel_qref={rel_qref:.6f} >= 0.015"


def test_gpu_edge_cases_empty_all_masked_zero_inputs_and_aliasing() -> None:
    device = _require_b12x()

    # 1. Empty batch / empty seq_q / empty seq_kv (zero cold compile on empty).
    q0 = torch.empty((0, 32, 4, 128), dtype=torch.bfloat16, device=device)
    k0 = torch.empty((0, 32, 4, 128), dtype=torch.bfloat16, device=device)
    v0 = torch.empty((0, 32, 4, 128), dtype=torch.bfloat16, device=device)
    assert fused_sage2_diffusion_attn(q0, k0, v0).shape == (0, 32, 4, 128)

    q_ek = torch.randn((1, 16, 4, 128), dtype=torch.bfloat16, device=device)
    k_ek = torch.empty((1, 0, 4, 128), dtype=torch.bfloat16, device=device)
    v_ek = torch.empty((1, 0, 4, 128), dtype=torch.bfloat16, device=device)
    out_ek = torch.ones_like(q_ek)
    fused_sage2_diffusion_attn(q_ek, k_ek, v_ek, out=out_ek)
    assert torch.equal(out_ek, torch.zeros_like(out_ek))

    # 2. All-False key_valid returns exact zeros (no NaN / Inf).
    q, k, v = _make_qkv(
        1, 40, 64, 4, 4, 128, dtype=torch.bfloat16, device=device, seed=71
    )
    all_false = torch.zeros((1, 64), dtype=torch.bool, device=device)
    out_m = fused_sage2_diffusion_attn(q, k, v, key_valid=all_false, use_pdl=False)
    torch.cuda.synchronize(device)
    assert torch.equal(out_m, torch.zeros_like(out_m))

    # 3. Zero K and V inputs produce exact finite zeros.
    kz = torch.zeros_like(k)
    vz = torch.zeros_like(v)
    out_z = fused_sage2_diffusion_attn(q, kz, vz, use_pdl=False)
    torch.cuda.synchronize(device)
    assert torch.equal(out_z, torch.zeros_like(out_z))

    # 4. Aliasing guards reject out == q / k / v.
    with pytest.raises(ValueError, match="alias"):
        fused_sage2_diffusion_attn(q, k, v, out=q)
    with pytest.raises(ValueError, match="alias"):
        fused_sage2_diffusion_attn(q, k, v, out=k[:1, :40])


def test_gpu_dynamic_seq_cache_reuse_and_cuda_graph_replay() -> None:
    device = _require_b12x()
    clear_caches()

    # Dynamic S_q / S_kv / B / H all reuse ONE compiled bundle.
    for bsz, sq, sk, hq, hkv in (
        (1, 64, 64, 4, 4),
        (1, 129, 193, 8, 4),
        (2, 257, 257, 4, 4),
    ):
        q, k, v = _make_qkv(
            bsz,
            sq,
            sk,
            hq,
            hkv,
            128,
            dtype=torch.bfloat16,
            device=device,
            seed=800 + sq,
        )
        out = fused_sage2_diffusion_attn(q, k, v, use_pdl=False)
        torch.cuda.synchronize(device)
        ref = sdpa_fp32_reference(q, k, v)
        cos, rel = _cosine_and_rel_l2(out, ref)
        assert cos >= 0.999 and rel < 0.025
    assert cache_size() == 1

    # Side-stream CUDA graph capture and 3 replays with mutated inputs.
    q, k, v = _make_qkv(
        1, 256, 256, 4, 4, 128, dtype=torch.bfloat16, device=device, seed=901
    )
    ws = allocate_sage2_workspace(1, 256, 4, 128, device=device)
    out = torch.empty_like(q)
    fused_sage2_diffusion_attn(q, k, v, out=out, workspace=ws, use_pdl=True)
    torch.cuda.synchronize(device)

    stream = torch.cuda.Stream(device=device)
    g = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(stream):
            with torch.cuda.graph(g, stream=stream):
                fused_sage2_diffusion_attn(q, k, v, out=out, workspace=ws, use_pdl=True)
        for rep in range(3):
            q2, k2, v2 = _make_qkv(
                1,
                256,
                256,
                4,
                4,
                128,
                dtype=torch.bfloat16,
                device=device,
                seed=910 + rep,
            )
            q.copy_(q2)
            k.copy_(k2)
            v.copy_(v2)
            g.replay()
            torch.cuda.synchronize(device)
            ref = sdpa_fp32_reference(q, k, v)
            cos, rel = _cosine_and_rel_l2(out, ref)
            assert cos >= 0.999 and rel < 0.025
    finally:
        g.reset()


def test_gpu_pdl_early_release_producer_chain() -> None:
    """Verify Stage 1 + Stage 2 wait on an early-release PDL producer in eager and graph replays."""
    device = _require_b12x()
    bsz, seq, heads, head_dim = 1, 256, 4, 128
    q, k_src, v = _make_qkv(
        bsz,
        seq,
        seq,
        heads,
        heads,
        head_dim,
        dtype=torch.bfloat16,
        device=device,
        seed=1201,
    )
    k_dst = torch.full_like(k_src, -100.0)
    ws = allocate_sage2_workspace(bsz, seq, heads, head_dim, device=device)
    out = torch.empty_like(q)

    # Pre-compile consumer with use_pdl=True and producer kernel.
    compile_fused_sage2_diffusion_attn(
        head_dim=head_dim, in_dtype=torch.bfloat16, use_pdl=True, device=device
    )
    n_words = k_src.numel() // 2
    prod = _EarlyReleasePdlProducerKernel(sleep_iters=4, sleep_ns=500_000)
    cu_stream = mod.current_cuda_stream()
    prod_fn = cute.compile(
        prod,
        mod.make_ptr(
            Uint32, int(k_src.data_ptr()), cute.AddressSpace.gmem, assumed_align=4
        ),
        mod.make_ptr(
            Uint32, int(k_dst.data_ptr()), cute.AddressSpace.gmem, assumed_align=4
        ),
        Int32(n_words),
        cu_stream,
    )

    def _run_chain(s):
        prod_fn(
            mod.make_ptr(
                Uint32, int(k_src.data_ptr()), cute.AddressSpace.gmem, assumed_align=4
            ),
            mod.make_ptr(
                Uint32, int(k_dst.data_ptr()), cute.AddressSpace.gmem, assumed_align=4
            ),
            Int32(n_words),
            s,
        )
        fused_sage2_diffusion_attn(q, k_dst, v, out=out, workspace=ws, use_pdl=True)

    # Eager run.
    _run_chain(mod.current_cuda_stream())
    torch.cuda.synchronize(device)
    ref = sdpa_fp32_reference(q, k_src, v)
    cos, rel = _cosine_and_rel_l2(out, ref)
    assert cos >= 0.999 and rel < 0.025, f"eager PDL chain cos={cos}, rel={rel}"

    # 3 CUDA-graph replays with fresh non-constant producer inputs each replay.
    stream = torch.cuda.Stream(device=device)
    g = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(stream):
            s_cap = mod.current_cuda_stream()
            with torch.cuda.graph(g, stream=stream):
                _run_chain(s_cap)
        for rep in range(3):
            _, k_new, _ = _make_qkv(
                bsz,
                seq,
                seq,
                heads,
                heads,
                head_dim,
                dtype=torch.bfloat16,
                device=device,
                seed=1300 + rep,
            )
            k_src.copy_(k_new)
            k_dst.fill_(-100.0)
            g.replay()
            torch.cuda.synchronize(device)
            ref_r = sdpa_fp32_reference(q, k_src, v)
            cos_r, rel_r = _cosine_and_rel_l2(out, ref_r)
            assert cos_r >= 0.999 and rel_r < 0.025, (
                f"graph replay {rep} PDL chain cos={cos_r}, rel={rel_r}"
            )
    finally:
        g.reset()


def test_gpu_stage1_and_stage2_split_matches_end_to_end() -> None:
    device = _require_b12x()
    q, k, v = _make_qkv(
        1, 192, 256, 8, 4, 128, dtype=torch.bfloat16, device=device, seed=1501
    )
    mask = torch.ones((1, 256), dtype=torch.bool, device=device)
    mask[:, 64:96] = False

    out_e2e = fused_sage2_diffusion_attn(q, k, v, key_valid=mask, use_pdl=False)
    ws = fused_sage2_diffusion_attn_stage1(k, v, key_valid=mask, use_pdl=False)
    out_split = fused_sage2_diffusion_attn_stage2(
        q, ws, seq_kv=256, has_key_valid=True, use_pdl=False
    )
    torch.cuda.synchronize(device)
    assert torch.equal(out_e2e, out_split)


def test_cpu_stage1_spec_provenance_and_scale_k_align16(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Sub 2 (stage1 spec excludes num_stages), SF1 provenance, SF2 align=16, Nit 1."""
    # 1. Stage 1A/1B KernelCompileSpec keys exclude unused num_stages.
    captured_specs: dict[int, tuple[object, object, object]] = {}
    for ns in (2, 3, 4):

        def fake_compile(kernel, *args, compile_spec=None, **kwargs):
            return object.__new__(DeferredCuTeKernel)

        monkeypatch.setattr(mod, "b12x_compile", fake_compile)
        monkeypatch.setattr(mod, "is_supported", lambda dev=None: True)
        monkeypatch.setattr(mod, "planning", lambda: True)
        monkeypatch.setattr(mod, "_record_and_retain", lambda carrier: None)
        monkeypatch.setattr(mod, "attach_programs", lambda *a, **kw: None)
        bundle = compile_fused_sage2_diffusion_attn(
            head_dim=128,
            in_dtype=torch.bfloat16,
            has_key_valid=False,
            num_stages=ns,
            use_pdl=False,
            device="cuda:0",
        )
        assert "num_stages" not in bundle.stats_spec.json_key
        assert "num_stages" not in bundle.quant_spec.json_key
        assert f'["num_stages",{ns}]' in bundle.attn_spec.json_key.replace(" ", "")
        captured_specs[ns] = (bundle.stats_spec, bundle.quant_spec, bundle.attn_spec)

    assert captured_specs[2][0] == captured_specs[3][0] == captured_specs[4][0]
    assert captured_specs[2][1] == captured_specs[3][1] == captured_specs[4][1]
    assert captured_specs[2][2] != captured_specs[3][2] != captured_specs[4][2]

    # 2. allocate_sage2_workspace zero-initializes tile_valid_mask (no uninitialized reads).
    ws_cpu = allocate_sage2_workspace(2, 100, 4, 128, device="cpu")
    assert torch.equal(ws_cpu.tile_valid_mask, torch.zeros((2, 4), dtype=torch.int32))
    assert ws_cpu.populated_seq_kv is None
    assert ws_cpu.populated_has_key_valid is None

    # 3. SF2: 4-byte-aligned (non-16-byte-aligned) scale_k slice is rejected cleanly by
    # _validate_workspace with ValueError (matching make_ptr(..., assumed_align=16)).
    raw_sk = torch.empty(1 + 2 * 4 * 4, dtype=torch.float32, device="cpu")
    offset = 1 if (int(raw_sk.data_ptr()) % 16) == 0 else 0
    sk_align4 = raw_sk[offset : offset + 2 * 4 * 4].view(2, 4, 4)
    if (int(sk_align4.data_ptr()) % 16) == 0:
        sk_align4 = raw_sk[1 : 1 + 2 * 4 * 4].view(2, 4, 4)
    assert (int(sk_align4.data_ptr()) % 4) == 0
    assert (int(sk_align4.data_ptr()) % 16) != 0
    ws_align4 = Sage2Workspace(
        mu_k=ws_cpu.mu_k,
        mu_v=ws_cpu.mu_v,
        scale_v=ws_cpu.scale_v,
        inv_scale_v=ws_cpu.inv_scale_v,
        k_int8=ws_cpu.k_int8,
        scale_k=sk_align4,
        v_fp8=ws_cpu.v_fp8,
        tile_valid_mask=ws_cpu.tile_valid_mask,
    )
    with pytest.raises(ValueError, match="workspace.scale_k.*16-byte aligned"):
        mod._validate_workspace(
            ws_align4,
            batch_size=2,
            seq_kv=100,
            num_kv_heads=4,
            head_dim=128,
            device=torch.device("cpu"),
        )
    fake_stream = mod.cute.runtime.make_fake_stream()
    assert mod._make_compile_args_quant(fake_stream)[7]._assumed_align == 16
    assert mod._make_compile_args_attn(fake_stream)[2]._assumed_align == 16

    # 4. Nit 1 + SF1: stage2 validates workspace type/ndim and provenance before CUDA check.
    q_cpu = torch.empty((2, 64, 4, 128), dtype=torch.bfloat16, device="cpu")
    with pytest.raises(TypeError, match="Sage2Workspace"):
        fused_sage2_diffusion_attn_stage2(q_cpu, "not-a-workspace", seq_kv=100)  # type: ignore[arg-type]
    bad_ws = Sage2Workspace(
        mu_k=torch.empty((2, 4), dtype=torch.float32, device="cpu"),
        mu_v=ws_cpu.mu_v,
        scale_v=ws_cpu.scale_v,
        inv_scale_v=ws_cpu.inv_scale_v,
        k_int8=ws_cpu.k_int8,
        scale_k=ws_cpu.scale_k,
        v_fp8=ws_cpu.v_fp8,
        tile_valid_mask=ws_cpu.tile_valid_mask,
    )
    with pytest.raises(ValueError, match="workspace.mu_k must be 3D"):
        fused_sage2_diffusion_attn_stage2(q_cpu, bad_ws, seq_kv=100)
    with pytest.raises(ValueError, match="seq_kv must be provided"):
        fused_sage2_diffusion_attn_stage2(q_cpu, ws_cpu)
    ws_cpu.populated_seq_kv = 100
    ws_cpu.populated_has_key_valid = False
    with pytest.raises(
        ValueError, match="populated by stage1 with has_key_valid=False"
    ):
        fused_sage2_diffusion_attn_stage2(q_cpu, ws_cpu, seq_kv=100, has_key_valid=True)
    with pytest.raises(ValueError, match="populated by stage1 for seq_kv=100"):
        fused_sage2_diffusion_attn_stage2(
            q_cpu, ws_cpu, seq_kv=120, has_key_valid=False
        )
    ws_cpu.populated_has_key_valid = True
    with pytest.raises(ValueError, match="populated by stage1 with has_key_valid=True"):
        fused_sage2_diffusion_attn_stage2(
            q_cpu, ws_cpu, seq_kv=100, has_key_valid=False
        )

    # 5. Regression tests for workspace-vs-input aliasing and non-premature provenance stamping.
    from unittest.mock import MagicMock

    k_alias = ws_cpu.k_int8.view(torch.bfloat16)
    with pytest.raises(ValueError, match="workspace.k_int8 must not alias k"):
        mod._check_workspace_aliasing(ws_cpu, inputs=(("k", k_alias),))
    with pytest.raises(ValueError, match="workspace.mu_k must not alias q"):
        mod._check_workspace_aliasing(
            ws_cpu, inputs=(("q", ws_cpu.mu_k.view(torch.bfloat16)),)
        )
    with pytest.raises(
        ValueError, match="workspace.tile_valid_mask must not alias key_valid"
    ):
        mod._check_workspace_aliasing(
            ws_cpu, inputs=(("key_valid", ws_cpu.tile_valid_mask.view(torch.uint8)),)
        )
    with pytest.raises(ValueError, match="out must not alias workspace.v_fp8"):
        mod._check_workspace_aliasing(
            ws_cpu, inputs=(), out=ws_cpu.v_fp8.view(torch.bfloat16)
        )

    def _mock_cuda_tensor(shape, dtype, ptr, elem_size=2):
        t = MagicMock(spec=torch.Tensor)
        t.shape = tuple(shape)
        t.ndim = len(shape)
        t.dtype = dtype
        t.device = torch.device("cuda", 0)
        t.is_contiguous.return_value = True
        n = 1
        for d in shape:
            n *= d
        t.numel.return_value = n
        t.element_size.return_value = elem_size
        t.data_ptr.return_value = ptr
        return t

    def _mock_cuda_ws(b, sk, hkv, d, base_ptr=0x100000):
        nt = (sk + mod.STAGE_ROWS - 1) // mod.STAGE_ROWS if sk > 0 else 0
        sp = nt * mod.STAGE_ROWS
        return Sage2Workspace(
            mu_k=_mock_cuda_tensor((b, hkv, d), torch.float32, base_ptr, 4),
            mu_v=_mock_cuda_tensor((b, hkv, d), torch.float32, base_ptr + 0x10000, 4),
            scale_v=_mock_cuda_tensor(
                (b, hkv, d), torch.float32, base_ptr + 0x20000, 4
            ),
            inv_scale_v=_mock_cuda_tensor(
                (b, hkv, d), torch.float32, base_ptr + 0x30000, 4
            ),
            k_int8=_mock_cuda_tensor(
                (b, hkv, sp, d), torch.int8, base_ptr + 0x40000, 1
            ),
            scale_k=_mock_cuda_tensor(
                (b, hkv, nt), torch.float32, base_ptr + 0x80000, 4
            ),
            v_fp8=_mock_cuda_tensor(
                (b, hkv, sp, d), torch.uint8, base_ptr + 0x90000, 1
            ),
            tile_valid_mask=_mock_cuda_tensor(
                (b, nt), torch.int32, base_ptr + 0xD0000, 4
            ),
        )

    # 5a. Empty seq_q == 0 in fused_sage2_diffusion_attn does NOT allocate workspace or stamp caller workspace.
    q_empty = _mock_cuda_tensor((1, 0, 4, 128), torch.bfloat16, 0x1000)
    k_nonempty = _mock_cuda_tensor((1, 64, 4, 128), torch.bfloat16, 0x20000)
    v_nonempty = _mock_cuda_tensor((1, 64, 4, 128), torch.bfloat16, 0x40000)
    out_empty = _mock_cuda_tensor((1, 0, 4, 128), torch.bfloat16, 0x60000)
    ws_caller = _mock_cuda_ws(1, 64, 4, 128)
    alloc_calls = 0

    def _spy_alloc(*a, **kw):
        nonlocal alloc_calls
        alloc_calls += 1
        raise AssertionError(
            "allocate_sage2_workspace must not be called on empty seq_q"
        )

    with monkeypatch.context() as mp:
        mp.setattr(mod, "planning", lambda: False)
        mp.setattr(mod, "compile_only_launches_enabled", lambda: False)
        mp.setattr(mod, "allocate_sage2_workspace", _spy_alloc)
        res0 = fused_sage2_diffusion_attn(
            q_empty, k_nonempty, v_nonempty, out=out_empty, use_pdl=False
        )
        assert res0 is out_empty and alloc_calls == 0
        res1 = fused_sage2_diffusion_attn(
            q_empty,
            k_nonempty,
            v_nonempty,
            out=out_empty,
            workspace=ws_caller,
            use_pdl=False,
        )
        assert res1 is out_empty
        assert ws_caller.populated_seq_kv is None
        assert ws_caller.populated_has_key_valid is None

    # 5b. Deferred planning() or compile failure in stage1 / e2e does NOT stamp ws.populated_*.
    ws_plan = _mock_cuda_ws(1, 64, 4, 128)
    with monkeypatch.context() as mp:
        mp.setattr(mod, "planning", lambda: True)
        mp.setattr(mod, "is_supported", lambda dev=None: True)
        mp.setattr(
            mod, "b12x_compile", lambda *a, **kw: object.__new__(DeferredCuTeKernel)
        )
        mp.setattr(mod, "_record_and_retain", lambda carrier: None)
        mp.setattr(mod, "attach_programs", lambda *a, **kw: None)
        fused_sage2_diffusion_attn_stage1(
            k_nonempty, v_nonempty, workspace=ws_plan, use_pdl=False
        )
        assert ws_plan.populated_seq_kv is None
        assert ws_plan.populated_has_key_valid is None

    with monkeypatch.context() as mp:
        mp.setattr(mod, "planning", lambda: False)
        mp.setattr(mod, "compile_only_launches_enabled", lambda: False)
        mp.setattr(
            mod,
            "_compile_or_get_cached",
            lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")),
        )
        with pytest.raises(RuntimeError, match="boom"):
            fused_sage2_diffusion_attn_stage1(
                k_nonempty, v_nonempty, workspace=ws_plan, use_pdl=False
            )
        assert ws_plan.populated_seq_kv is None
        assert ws_plan.populated_has_key_valid is None

    # 5c. Non-deferred empty-KV stage1 DOES stamp ws.populated_* cleanly.
    k_empty = _mock_cuda_tensor((1, 0, 4, 128), torch.bfloat16, 0x20000)
    v_empty = _mock_cuda_tensor((1, 0, 4, 128), torch.bfloat16, 0x40000)
    ws_empty = _mock_cuda_ws(1, 0, 4, 128)
    with monkeypatch.context() as mp:
        mp.setattr(mod, "planning", lambda: False)
        mp.setattr(mod, "compile_only_launches_enabled", lambda: False)
        ret = fused_sage2_diffusion_attn_stage1(
            k_empty, v_empty, workspace=ws_empty, use_pdl=False
        )
        assert ret is ws_empty
        assert ws_empty.populated_seq_kv == 0
        assert ws_empty.populated_has_key_valid is False
