"""CPU contracts, offline SM120 PTX verification, and GPU tests for dynamic LoRA slots."""

from __future__ import annotations

import json
import re
import threading
import warnings
import weakref
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import pytest
import torch
from cutlass import BFloat16, Float16, Float32, Int32, Uint32

import b12x._lib.compile_plan as compile_plan
import b12x._lib.program_cache as program_cache
import b12x._lib.utils.pdl as pdl_utils
import b12x.gemm._fused_lora_slot_epilogue as mod
from b12x._lib.compile_plan import (
    ProgramKey,
    compile_only_launches,
    plan_compilations,
)
from b12x._lib.compiler import compile as compile_cute, run_compiled
from b12x._lib.intrinsics.memory import ld_global_u32, st_global_u32
from b12x._lib.program_cache import evict_unretained
from b12x._lib.source_dependencies import callable_sources
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr
from b12x.gemm._fused_lora_slot_epilogue import (
    FusedLoraSlotEpilogueKernel,
    MAX_FEATURES,
    SUPPORTED_RANKS,
    fused_lora_slot_epilogue,
    is_supported,
)
from b12x.gemm._fused_lora_slot_epilogue_reference import (
    fused_lora_slot_epilogue_reference,
)
from benchmarks.experimental.b12x import bench_fused_lora_slot_epilogue as bench


class _EarlyReleasePdlProducerKernel:
    """Module-level stride-1 PDL producer releasing dependents before finishing stores."""

    def __init__(self, n_words: int) -> None:
        self.n_words = n_words

    @cute.jit
    def __call__(
        self,
        src_ptr: cute.Pointer,
        dst_ptr: cute.Pointer,
        stream: cuda.CUstream,
    ):
        self.kernel(src_ptr, dst_ptr).launch(
            grid=(1, 1, 1),
            block=(128, 1, 1),
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(self, src_ptr: cute.Pointer, dst_ptr: cute.Pointer):
        tid = cute.arch.thread_idx()[0]
        src_addr = mod._ptr_to_int64(src_ptr)
        dst_addr = mod._ptr_to_int64(dst_ptr)
        # Release downstream PDL consumer BEFORE writing the payload so the test
        # verifies the consumer's griddepcontrol.wait() prevents reading stale data.
        cute.arch.griddepcontrol_launch_dependents()
        n_iters = (self.n_words + 127) // 128
        for it in cutlass.range(n_iters, unroll=1):
            idx = tid + Int32(it * 128)
            if idx < Int32(self.n_words):
                off = cutlass.Int64(idx) * cutlass.Int64(4)
                val = ld_global_u32(src_addr + off)
                st_global_u32(dst_addr + off, val)


class _FakeCudaTensor:
    """Minimal tensor double for CPU-only contract tests without a CUDA runtime."""

    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        *,
        data_ptr: int = 4096,
        device_index: int = 0,
        contiguous: bool = True,
    ) -> None:
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = dtype
        self.is_cuda = True
        self._data_ptr = data_ptr
        self.device = torch.device("cuda", device_index)
        self._contiguous = contiguous
        stride: list[int] = []
        acc = 1
        for dim in reversed(shape):
            stride.append(acc)
            acc *= max(dim, 1)
        self._stride = tuple(reversed(stride))
        numel = 1
        for dim in shape:
            numel *= dim
        self.nbytes = numel * dtype.itemsize

    def data_ptr(self) -> int:
        return self._data_ptr

    def stride(self) -> tuple[int, ...]:
        return self._stride

    def is_contiguous(self) -> bool:
        return self._contiguous


def _make_fake_inputs(
    rows: int = 4,
    in_features: int = 64,
    out_features: int = 64,
    rank: int = 8,
    num_slots: int = 2,
    dtype: torch.dtype = torch.bfloat16,
    *,
    device_index: int = 0,
    broadcast: bool = True,
):
    slot_len = 1 if broadcast else rows
    base_out = _FakeCudaTensor(
        (rows, out_features), dtype, data_ptr=0x10000, device_index=device_index
    )
    x = _FakeCudaTensor(
        (rows, in_features), dtype, data_ptr=0x20000, device_index=device_index
    )
    lora_a = _FakeCudaTensor(
        (num_slots, rank, in_features),
        dtype,
        data_ptr=0x30000,
        device_index=device_index,
    )
    lora_b = _FakeCudaTensor(
        (num_slots, rank, out_features),
        dtype,
        data_ptr=0x40000,
        device_index=device_index,
    )
    slot_indices = _FakeCudaTensor(
        (slot_len,), torch.int32, data_ptr=0x50000, device_index=device_index
    )
    lora_scales = _FakeCudaTensor(
        (slot_len,), torch.float32, data_ptr=0x60000, device_index=device_index
    )
    out = _FakeCudaTensor(
        (rows, out_features), dtype, data_ptr=0x70000, device_index=device_index
    )
    return base_out, x, lora_a, lora_b, slot_indices, lora_scales, out


def _make_cpu_tensors(
    rows: int = 6,
    in_features: int = 64,
    out_features: int = 48,
    rank: int = 8,
    num_slots: int = 3,
    dtype: torch.dtype = torch.bfloat16,
    *,
    seed: int = 1234,
):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    base_out = (torch.randn(rows, out_features, generator=gen) * 0.5).to(dtype)
    x = (torch.randn(rows, in_features, generator=gen) * 0.5).to(dtype)
    lora_a = (torch.randn(num_slots, rank, in_features, generator=gen) * 0.1).to(dtype)
    lora_b = (torch.randn(num_slots, rank, out_features, generator=gen) * 0.1).to(dtype)
    slot_indices = torch.tensor([0], dtype=torch.int32)
    lora_scales = torch.tensor([1.0], dtype=torch.float32)
    return base_out, x, lora_a, lora_b, slot_indices, lora_scales


# =============================================================================
# 1. CPU Validation, Support Gate, Aliasing, Spec & Deferred Contracts
# =============================================================================


def test_constructor_validation() -> None:
    with pytest.raises(ValueError, match="in_features"):
        FusedLoraSlotEpilogueKernel(0, 64, 8, torch.bfloat16)
    with pytest.raises(ValueError, match="in_features"):
        FusedLoraSlotEpilogueKernel(True, 64, 8, torch.bfloat16)
    with pytest.raises(ValueError, match="in_features"):
        FusedLoraSlotEpilogueKernel(MAX_FEATURES + 1, 64, 8, torch.bfloat16)
    with pytest.raises(ValueError, match="out_features"):
        FusedLoraSlotEpilogueKernel(64, 0, 8, torch.bfloat16)
    with pytest.raises(ValueError, match="out_features"):
        FusedLoraSlotEpilogueKernel(64, False, 8, torch.bfloat16)
    with pytest.raises(ValueError, match="out_features"):
        FusedLoraSlotEpilogueKernel(64, MAX_FEATURES + 1, 8, torch.bfloat16)
    for bad_rank in (0, 2, 12, 128, True):
        with pytest.raises(ValueError, match="rank"):
            FusedLoraSlotEpilogueKernel(64, 64, bad_rank, torch.bfloat16)
    with pytest.raises(TypeError, match="dtype"):
        FusedLoraSlotEpilogueKernel(64, 64, 8, torch.float32)
    with pytest.raises(TypeError, match="use_pdl"):
        FusedLoraSlotEpilogueKernel(64, 64, 8, torch.bfloat16, use_pdl=1)
    with pytest.raises(ValueError, match="device"):
        FusedLoraSlotEpilogueKernel(64, 64, 8, torch.bfloat16, device="cpu")
    with pytest.raises(ValueError, match="canonical ordinal"):
        FusedLoraSlotEpilogueKernel(64, 64, 8, torch.bfloat16, device="cuda:01")
    with pytest.raises(ValueError, match="ordinal"):
        FusedLoraSlotEpilogueKernel(64, 64, 8, torch.bfloat16, device=128)


def test_is_supported_rejects_malformed_devices_cleanly(monkeypatch) -> None:
    monkeypatch.setattr(mod, "default_is_supported", lambda _dev: True)
    assert is_supported("cuda:0") is True
    assert is_supported(0) is True
    assert is_supported(None) is True
    for bad in (True, False, -1, 128, "cpu", "cuda:-1", "cuda:01", "cuda:999", "foo"):
        assert is_supported(bad) is False


def test_use_pdl_none_resolution_env_and_sm(monkeypatch) -> None:
    kernel = FusedLoraSlotEpilogueKernel(64, 64, 8, torch.bfloat16, use_pdl=None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(pdl_utils, "get_sm_version", lambda _dev=None: 120)

    monkeypatch.delenv("B12X_SM120_CONSUMER_PDL", raising=False)
    monkeypatch.delenv(mod._PDL_ENV_VAR, raising=False)
    assert kernel._resolve_use_pdl(0) is False

    monkeypatch.setenv(mod._PDL_ENV_VAR, "1")
    assert kernel._resolve_use_pdl(0) is True

    monkeypatch.setattr(pdl_utils, "get_sm_version", lambda _dev=None: 89)
    assert kernel._resolve_use_pdl(0) is False


def test_aliasing_and_mixed_dtype_overlap_rules() -> None:
    base = torch.zeros(4, 16, dtype=torch.bfloat16)
    x = torch.zeros(4, 16, dtype=torch.bfloat16)
    a = torch.zeros(2, 8, 16, dtype=torch.bfloat16)
    b = torch.zeros(2, 8, 16, dtype=torch.bfloat16)
    slots = torch.zeros(1, dtype=torch.int32)
    scales = torch.ones(1, dtype=torch.float32)
    out = torch.zeros(4, 16, dtype=torch.bfloat16)

    # Exact in-place out is base_out: allowed.
    mod._reject_aliases(
        (
            ("base_out", base),
            ("x", x),
            ("lora_a", a),
            ("lora_b", b),
            ("slot_indices", slots),
            ("lora_scales", scales),
        ),
        base,
    )

    # Read-only input-to-input aliasing (x is base_out, lora_a is lora_b) with distinct out: allowed.
    mod._reject_aliases(
        (
            ("base_out", base),
            ("x", base),
            ("lora_a", a),
            ("lora_b", a),
            ("slot_indices", slots),
            ("lora_scales", scales),
        ),
        out,
    )

    # In-place out is base_out WHILE x also aliases base_out: rejected (read/write race!).
    with pytest.raises(ValueError, match="x and out must not overlap"):
        mod._reject_aliases(
            (
                ("base_out", base),
                ("x", base),
                ("lora_a", a),
                ("lora_b", b),
                ("slot_indices", slots),
                ("lora_scales", scales),
            ),
            base,
        )

    # Mixed-dtype overlap on exact same storage: rejected!
    mixed_view = base.view(torch.float16)
    with pytest.raises(ValueError, match="base_out and out must not overlap"):
        mod._reject_aliases((("base_out", base),), mixed_view)

    # Partial shifted slice overlap: rejected!
    big = torch.zeros(8, 16, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="base_out and out must not overlap"):
        mod._reject_aliases((("base_out", big[0:4]),), big[2:6])

    # Output overlapping lora_a / lora_b / slot_indices / lora_scales: rejected!
    for name, tensor in (
        ("x", x),
        ("lora_a", a),
        ("lora_b", b),
        ("slot_indices", slots),
        ("lora_scales", scales),
    ):
        with pytest.raises(ValueError, match=f"{name} and out must not overlap"):
            mod._reject_aliases(((name, tensor),), tensor)


def test_rows_zero_returns_early_before_compile_or_support_gate(monkeypatch) -> None:
    def _fail(*_args, **_kwargs):
        raise AssertionError("must not compile or query support when rows == 0")

    monkeypatch.setattr(mod, "is_supported", _fail)
    monkeypatch.setattr(FusedLoraSlotEpilogueKernel, "_compile_device", _fail)

    kernel = FusedLoraSlotEpilogueKernel(64, 64, 8, torch.bfloat16, use_pdl=False)
    base_out, x, lora_a, lora_b, slot_indices, lora_scales, out = _make_fake_inputs(
        rows=0, in_features=64, out_features=64, rank=8, broadcast=True
    )
    ret = kernel(base_out, x, lora_a, lora_b, slot_indices, lora_scales, out=out)
    assert ret is out

    # Even with rows == 0, invalid slot_indices length must still raise!
    bad_slots = _FakeCudaTensor((2,), torch.int32, data_ptr=0x50000)
    with pytest.raises(ValueError, match="length 0 or 1"):
        kernel(base_out, x, lora_a, lora_b, bad_slots, lora_scales, out=out)


def test_cold_compile_enforces_sm12x_gate_even_under_compile_only_launches(
    monkeypatch,
) -> None:
    monkeypatch.setattr(mod, "is_supported", lambda _dev=None: False)
    kernel = FusedLoraSlotEpilogueKernel(64, 64, 8, torch.bfloat16, use_pdl=False)
    base_out, x, lora_a, lora_b, slot_indices, lora_scales, out = _make_fake_inputs()

    with compile_only_launches():
        with pytest.raises(RuntimeError, match="SM12x"):
            kernel(base_out, x, lora_a, lora_b, slot_indices, lora_scales, out=out)


def test_compile_spec_is_rank_invariant_and_non_legacy(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setattr(pdl_utils, "get_sm_version", lambda _dev=None: 120)
    kernel = FusedLoraSlotEpilogueKernel(256, 512, 16, torch.bfloat16, use_pdl=False)

    k0 = kernel._key(0, vec_k=8, vec_n=8)
    k3 = kernel._key(3, vec_k=8, vec_n=8)
    assert k0 != k3
    spec0 = mod._compile_spec(k0)
    spec3 = mod._compile_spec(k3)
    assert spec0 == spec3
    assert spec0.legacy is False


def test_deferred_planning_and_compile_only_cache_isolation(monkeypatch) -> None:
    compiled_specs: list[object] = []
    load_calls: list[object] = []

    def _fake_compile_cute(entry, *args, compile_spec=None, **_kwargs):
        compiled_specs.append((entry, compile_spec))
        return SimpleNamespace(
            __b12x_programs__=(
                ProgramKey("cute", f"fake_{len(compiled_specs)}", "lora"),
            )
        )

    def _fail_capture() -> bool:
        raise AssertionError("must skip is_current_stream_capturing in deferred mode")

    with monkeypatch.context() as mp:
        fake_cache: dict[tuple[object, ...], object] = {}
        fake_warm: dict[tuple[object, ...], object] = {}
        mp.setattr(mod, "_PROGRAM_CACHE", fake_cache)
        mp.setattr(mod, "_WARM_CACHE", fake_warm)
        mp.setattr(mod, "compile_cute", _fake_compile_cute)
        mp.setattr(mod, "load_programs", lambda carrier: load_calls.append(carrier))
        mp.setattr(mod, "is_supported", lambda _dev=None: True)
        mp.setattr(torch.cuda, "is_current_stream_capturing", _fail_capture)
        mp.setattr(program_cache, "_CACHES", weakref.WeakSet())
        mp.setattr(
            program_cache, "_MAPPING_CACHES", [(fake_cache, (fake_warm,), mod._LOCK)]
        )
        mp.setattr(compile_plan, "_NATIVE_JITS", set())

        kernel = FusedLoraSlotEpilogueKernel(64, 64, 8, torch.bfloat16, use_pdl=False)
        base_out, x, lora_a, lora_b, slot_indices, lora_scales, out = (
            _make_fake_inputs()
        )
        # Also verify indexless torch.device("cuda") normalizes cleanly to ordinal 0.
        base_out.device = torch.device("cuda")
        for tensor in (x, lora_a, lora_b, slot_indices, lora_scales, out):
            tensor.device = torch.device("cuda")

        # 1. Under plan_compilations: unmocked offline device/stream path works,
        # returns real out tensor, and skips _PROGRAM_CACHE & load_programs.
        with plan_compilations():
            got = kernel(
                base_out, x, lora_a, lora_b, slot_indices, lora_scales, out=out
            )
        assert got is out
        assert len(fake_cache) == 0
        assert len(fake_warm) == 0
        assert len(load_calls) == 0
        assert len(compiled_specs) == 1

        # 2. Under compile_only_launches: same isolation & real tensor return.
        with compile_only_launches():
            got2 = kernel(
                base_out, x, lora_a, lora_b, slot_indices, lora_scales, out=out
            )
        assert got2 is out
        assert len(fake_cache) == 0
        assert len(fake_warm) == 0
        assert len(load_calls) == 0
        assert len(compiled_specs) == 2

        # Isolated eviction check clears fake_cache/fake_warm without touching globals.
        stale_key = ("stale",)
        stale_carrier = SimpleNamespace(
            __b12x_programs__=(ProgramKey("cute", "stale", "lora"),)
        )
        fake_cache[stale_key] = stale_carrier
        fake_warm[stale_key] = stale_carrier
        evict_unretained(frozenset())
        assert len(fake_cache) == 0
        assert len(fake_warm) == 0


def test_resolve_program_releases_lock_and_stream_runs_inside_device_ctx(
    monkeypatch,
) -> None:
    events: list[str] = []
    lock_free_during_compile: list[bool] = []
    in_device_ctx = False

    @contextmanager
    def _fake_device(ordinal: int):
        nonlocal in_device_ctx
        events.append(f"enter:{ordinal}")
        in_device_ctx = True
        try:
            yield
        finally:
            in_device_ctx = False
            events.append(f"exit:{ordinal}")

    def _fake_stream():
        assert in_device_ctx, "current_cuda_stream() must run inside device_ctx"
        events.append("stream")
        return cute.runtime.make_fake_stream()

    def _fake_compile_cute(_entry, *_args, **_kwargs):
        assert in_device_ctx
        acquired = []

        def _probe():
            got = mod._LOCK.acquire(blocking=False)
            if got:
                mod._LOCK.release()
            acquired.append(got)

        t = threading.Thread(target=_probe)
        t.start()
        t.join()
        lock_free_during_compile.append(acquired[0])
        return SimpleNamespace(__b12x_programs__=(ProgramKey("cute", "dcl", "lora"),))

    with monkeypatch.context() as mp:
        fake_cache: dict[tuple[object, ...], object] = {}
        fake_warm: dict[tuple[object, ...], object] = {}
        mp.setattr(mod, "_PROGRAM_CACHE", fake_cache)
        mp.setattr(mod, "_WARM_CACHE", fake_warm)
        mp.setattr(mod, "is_supported", lambda _dev=None: True)
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setattr(torch.cuda, "device", _fake_device)
        mp.setattr(mod, "current_cuda_stream", _fake_stream)
        mp.setattr(mod, "compile_cute", _fake_compile_cute)
        mp.setattr(program_cache, "_CACHES", weakref.WeakSet())
        mp.setattr(
            program_cache, "_MAPPING_CACHES", [(fake_cache, (fake_warm,), mod._LOCK)]
        )
        mp.setattr(compile_plan, "_NATIVE_JITS", set())

        kernel = FusedLoraSlotEpilogueKernel(64, 64, 8, torch.bfloat16, use_pdl=False)
        key = kernel._key(1, vec_k=8, vec_n=8)
        carrier = kernel._resolve_program(key)
        assert kernel._resolve_program(key) is carrier
        assert lock_free_during_compile == [True]
        assert events == ["enter:1", "stream", "exit:1"]


def test_reference_module_not_in_kernel_source_dependencies() -> None:
    b12x_root = Path(mod.__file__).resolve().parents[1]
    assert "_fused_lora_slot_epilogue_reference" not in mod.__dict__
    assert "fused_lora_slot_epilogue_reference" not in mod.__all__
    for target in (FusedLoraSlotEpilogueKernel, mod._LoraSlotKernel):
        deps = callable_sources(target, b12x_root)
        assert all("_fused_lora_slot_epilogue_reference.py" not in str(p) for p in deps)


def test_reference_oracle_disabled_bypass_and_nan_isolation() -> None:
    base_out, x, lora_a, lora_b, _, _ = _make_cpu_tensors(
        rows=5, in_features=32, out_features=24, rank=8, num_slots=2
    )
    # Poison x, lora_a, and lora_b with NaNs for disabled rows/slots.
    x_poison = x.clone()
    x_poison[1] = float("nan")
    x_poison[3] = float("nan")
    a_poison = lora_a.clone()
    a_poison[1] = float("nan")
    b_poison = lora_b.clone()
    b_poison[1] = float("nan")

    slots = torch.tensor([0, -1, 0, 2, 1], dtype=torch.int32)
    scales = torch.tensor([1.0, 1.0, 0.0, 1.0, 0.0], dtype=torch.float32)

    out = fused_lora_slot_epilogue_reference(
        base_out, x_poison, a_poison, b_poison, slots, scales
    )
    # Rows 1 (slot=-1), 2 (scale=0), 3 (slot>=S), 4 (scale=0 with NaN slot 1)
    # must equal base_out bit-for-bit without NaN contamination!
    for r in (1, 2, 3, 4):
        assert torch.equal(out[r], base_out[r])
    # Row 0 is active and finite.
    assert torch.isfinite(out[0]).all()
    assert not torch.equal(out[0], base_out[0])


def test_benchmark_dry_run_and_cold_l2_json(tmp_path: Path) -> None:
    out_json = tmp_path / "nested" / "slot_lora_dry.json"
    res = bench.main(
        [
            "--dry-run",
            "--cold-l2",
            "--warmup",
            "0",
            "--iters",
            "5",
            "--ranks",
            "8",
            "16",
            "--json-out",
            str(out_json),
        ]
    )
    assert res["dry_run"] is True
    assert res["cold_l2"] is True
    assert res["l2_flush_bytes"] > 0
    assert res["warmup"] == 0
    assert out_json.is_file()
    loaded = json.loads(out_json.read_text())
    assert loaded == res


@pytest.mark.skipif(not is_supported(), reason="requires SM12x CUDA GPU")
def test_sm120_benchmark_smoke(tmp_path: Path) -> None:
    out_json = tmp_path / "slot_lora_smoke.json"
    res = bench.main(
        [
            "--rows",
            "2",
            "--shapes",
            "64x64",
            "--ranks",
            "8",
            "--warmup",
            "1",
            "--iters",
            "1",
            "--verify",
            "--json-out",
            str(out_json),
        ]
    )
    assert res["dry_run"] is False
    assert len(res["records"]) == 1
    assert out_json.is_file()


# =============================================================================
# 2. Offline SM120a PTX & Warning Verification (Zero GPU Required)
# =============================================================================


def _compile_offline_ptx(
    tmp_path: Path,
    *,
    in_features: int,
    out_features: int,
    rank: int,
    dtype_name: str,
    use_pdl: bool,
    vec_k: int,
    vec_n: int,
) -> tuple[str, list[warnings.WarningMessage]]:
    dump_dir = (
        tmp_path
        / f"ptx_k{in_features}_n{out_features}_r{rank}_{dtype_name}_pdl{int(use_pdl)}_vk{vec_k}_vn{vec_n}"
    )
    dump_dir.mkdir(parents=True, exist_ok=True)
    entry = mod._LoraSlotKernel(
        in_features=in_features,
        out_features=out_features,
        rank=rank,
        dtype_name=dtype_name,
        use_pdl=use_pdl,
        vec_k=vec_k,
        vec_n=vec_n,
    )
    cute_dtype = BFloat16 if dtype_name == "bfloat16" else Float16
    align_k = 16 if vec_k == 8 else 2
    align_n = 16 if vec_n == 8 else 2
    args = (
        make_ptr(cute_dtype, 16, cutlass.AddressSpace.gmem, assumed_align=align_n),
        make_ptr(cute_dtype, 16, cutlass.AddressSpace.gmem, assumed_align=align_k),
        make_ptr(cute_dtype, 16, cutlass.AddressSpace.gmem, assumed_align=align_k),
        make_ptr(cute_dtype, 16, cutlass.AddressSpace.gmem, assumed_align=align_n),
        make_ptr(Int32, 16, cutlass.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cutlass.AddressSpace.gmem, assumed_align=4),
        make_ptr(cute_dtype, 16, cutlass.AddressSpace.gmem, assumed_align=align_n),
        Int32(1),
        Int32(1),
        Int32(0),
        Int32(0),
        cuda.CUstream(0),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cute.compile(
            entry,
            *args,
            options=f"--gpu-arch=sm_120a --keep-ptx --dump-dir={dump_dir}",
        )
    ptx_files = sorted(dump_dir.glob("*.ptx"))
    assert ptx_files, f"expected PTX dump under {dump_dir}"
    return "\n".join(p.read_text() for p in ptx_files), caught


@pytest.mark.parametrize("rank", SUPPORTED_RANKS)
@pytest.mark.parametrize("use_pdl", (False, True))
def test_offline_sm120_ptx_all_ranks_coherent_and_zero_spill(
    tmp_path: Path, rank: int, use_pdl: bool
) -> None:
    ptx, caught = _compile_offline_ptx(
        tmp_path,
        in_features=4096,
        out_features=4096,
        rank=rank,
        dtype_name="bfloat16",
        use_pdl=use_pdl,
        vec_k=8,
        vec_n=8,
    )
    smem_deprecations = [w for w in caught if "SmemAllocator" in str(w.message)]
    assert not smem_deprecations, (
        f"deprecated SmemAllocator warning: {smem_deprecations}"
    )

    # Strict coherency: zero .nc non-coherent loads and zero ld.global.b16.
    assert "ld.global.nc" not in ptx
    assert "ld.global.b16" not in ptx
    # Zero local memory spilling even at R=64.
    assert ".local " not in ptx
    assert "st.local" not in ptx
    assert "ld.local" not in ptx

    if use_pdl:
        wait_pos = ptx.find("griddepcontrol.wait")
        launch_pos = ptx.find("griddepcontrol.launch_dependents")
        first_ld = re.search(r"\bld\.global\b", ptx)
        first_st = re.search(r"\bst\.global\b", ptx)
        assert wait_pos != -1
        assert launch_pos != -1
        assert first_ld is not None and wait_pos < first_ld.start()
        assert first_st is not None and wait_pos < first_st.start()
        assert wait_pos < launch_pos
    else:
        assert "griddepcontrol" not in ptx


@pytest.mark.parametrize("dtype_name", ("bfloat16", "float16"))
def test_offline_sm120_ptx_scalar_fallback_coherent(
    tmp_path: Path, dtype_name: str
) -> None:
    ptx, caught = _compile_offline_ptx(
        tmp_path,
        in_features=131,
        out_features=99,
        rank=8,
        dtype_name=dtype_name,
        use_pdl=True,
        vec_k=1,
        vec_n=1,
    )
    assert not [w for w in caught if "SmemAllocator" in str(w.message)]
    assert "ld.global.nc" not in ptx
    assert "ld.global.b16" not in ptx
    assert "ld.global.u16" in ptx
    assert "st.global.u16" in ptx
    assert ".local " not in ptx
    wait_pos = ptx.find("griddepcontrol.wait")
    first_ld = re.search(r"\bld\.global\b", ptx)
    assert wait_pos != -1 and first_ld is not None and wait_pos < first_ld.start()


# =============================================================================
# 3. Live SM120 GPU Parity, Zero-Recapture Hot-Swap, PDL Ordering & Cache Tests
# =============================================================================


@pytest.mark.skipif(not is_supported(), reason="requires SM12x CUDA GPU")
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float16))
@pytest.mark.parametrize("rank", SUPPORTED_RANKS)
@pytest.mark.parametrize("use_pdl", (False, True))
def test_sm120_active_parity_aligned_and_broadcast(
    dtype: torch.dtype, rank: int, use_pdl: bool
) -> None:
    device = torch.device("cuda")
    base_out, x, lora_a, lora_b, _, _ = _make_cpu_tensors(
        rows=17, in_features=256, out_features=512, rank=rank, num_slots=4, dtype=dtype
    )
    base_out = base_out.to(device)
    x = x.to(device)
    lora_a = lora_a.to(device)
    lora_b = lora_b.to(device)
    slots = torch.tensor([2], dtype=torch.int32, device=device)
    scales = torch.tensor([0.75], dtype=torch.float32, device=device)

    expected = fused_lora_slot_epilogue_reference(
        base_out, x, lora_a, lora_b, slots, scales
    )
    got_oop = fused_lora_slot_epilogue(
        base_out, x, lora_a, lora_b, slots, scales, use_pdl=use_pdl
    )
    torch.testing.assert_close(got_oop, expected, rtol=2e-2, atol=2e-2)

    inplace_buf = base_out.clone()
    got_ip = fused_lora_slot_epilogue(
        inplace_buf, x, lora_a, lora_b, slots, scales, out=inplace_buf, use_pdl=use_pdl
    )
    assert got_ip is inplace_buf
    torch.testing.assert_close(got_ip, expected, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not is_supported(), reason="requires SM12x CUDA GPU")
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float16))
def test_sm120_unaligned_and_per_row_heterogeneous_batch(dtype: torch.dtype) -> None:
    device = torch.device("cuda")
    rows, in_f, out_f, rank, num_slots = 11, 131, 99, 16, 4
    base_out, x, lora_a, lora_b, _, _ = _make_cpu_tensors(
        rows=rows,
        in_features=in_f,
        out_features=out_f,
        rank=rank,
        num_slots=num_slots,
        dtype=dtype,
        seed=777,
    )
    # Mix active slots, negative disabled slot, out-of-range slot, and zero scale.
    slots = torch.tensor([0, -1, 3, 4, 1, 2, 0, -5, 1, 3, 2], dtype=torch.int32)
    scales = torch.tensor(
        [1.0, 1.0, 0.5, 1.0, 0.0, -0.25, 2.0, 1.0, 0.3, 0.0, 1.5], dtype=torch.float32
    )
    # Poison disabled rows with NaN in x so any unintended read fails loudly.
    x_dev = x.clone()
    for disabled_row in (1, 3, 4, 7, 9):
        x_dev[disabled_row] = float("nan")

    base_dev = base_out.to(device)
    x_dev = x_dev.to(device)
    a_dev = lora_a.to(device)
    b_dev = lora_b.to(device)
    s_dev = slots.to(device)
    sc_dev = scales.to(device)

    expected = fused_lora_slot_epilogue_reference(
        base_dev, x_dev, a_dev, b_dev, s_dev, sc_dev
    )
    got = fused_lora_slot_epilogue(
        base_dev, x_dev, a_dev, b_dev, s_dev, sc_dev, use_pdl=True
    )
    for disabled_row in (1, 3, 4, 7, 9):
        assert torch.equal(got[disabled_row], base_dev[disabled_row])
    torch.testing.assert_close(got, expected, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not is_supported(), reason="requires SM12x CUDA GPU")
def test_sm120_cuda_graph_zero_recapture_dynamic_slot_hotswap() -> None:
    """Capture ONE CUDA graph and hot-swap adapters, disable, and reload weights without recapture."""
    device = torch.device("cuda")
    rows, in_f, out_f, rank, num_slots = 8, 256, 256, 16, 3
    base_orig, x, lora_a, lora_b, _, _ = _make_cpu_tensors(
        rows=rows,
        in_features=in_f,
        out_features=out_f,
        rank=rank,
        num_slots=num_slots,
        dtype=torch.bfloat16,
        seed=4242,
    )
    base_orig = base_orig.to(device)
    base_work = base_orig.clone()
    x_dev = x.to(device)
    a_pool = lora_a.to(device)
    b_pool = lora_b.to(device)
    slot_buf = torch.tensor([0], dtype=torch.int32, device=device)
    scale_buf = torch.tensor([1.0], dtype=torch.float32, device=device)

    kernel = FusedLoraSlotEpilogueKernel(
        in_features=in_f,
        out_features=out_f,
        rank=rank,
        dtype=torch.bfloat16,
        use_pdl=True,
        device=device,
    )
    # Warm up before CUDA graph capture.
    kernel(base_work, x_dev, a_pool, b_pool, slot_buf, scale_buf, out=base_work)
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        kernel(base_work, x_dev, a_pool, b_pool, slot_buf, scale_buf, out=base_work)
    torch.cuda.synchronize(device)

    # Replay 1: Slot 0, scale 1.0
    base_work.copy_(base_orig)
    slot_buf.fill_(0)
    scale_buf.fill_(1.0)
    graph.replay()
    torch.cuda.synchronize(device)
    exp0 = fused_lora_slot_epilogue_reference(
        base_orig, x_dev, a_pool, b_pool, slot_buf, scale_buf
    )
    torch.testing.assert_close(base_work, exp0, rtol=2e-2, atol=2e-2)

    # Replay 2: Hot-switch to Slot 2, scale 0.5 (ZERO graph recapture!)
    base_work.copy_(base_orig)
    slot_buf.fill_(2)
    scale_buf.fill_(0.5)
    graph.replay()
    torch.cuda.synchronize(device)
    exp2 = fused_lora_slot_epilogue_reference(
        base_orig, x_dev, a_pool, b_pool, slot_buf, scale_buf
    )
    torch.testing.assert_close(base_work, exp2, rtol=2e-2, atol=2e-2)

    # Replay 3: Disable via slot=-1 -> bit-exact base_orig preserved
    base_work.copy_(base_orig)
    slot_buf.fill_(-1)
    scale_buf.fill_(1.0)
    graph.replay()
    torch.cuda.synchronize(device)
    assert torch.equal(base_work, base_orig)

    # Replay 4: Disable via scale=0.0 -> bit-exact base_orig preserved
    base_work.copy_(base_orig)
    slot_buf.fill_(1)
    scale_buf.fill_(0.0)
    graph.replay()
    torch.cuda.synchronize(device)
    assert torch.equal(base_work, base_orig)

    # Replay 5: Overwrite Slot 1 weights in-place (live H2D adapter swap) & activate!
    gen_new = torch.Generator(device="cpu").manual_seed(9999)
    new_a = (torch.randn(rank, in_f, generator=gen_new) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    new_b = (torch.randn(rank, out_f, generator=gen_new) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    a_pool[1].copy_(new_a)
    b_pool[1].copy_(new_b)
    base_work.copy_(base_orig)
    slot_buf.fill_(1)
    scale_buf.fill_(1.25)
    graph.replay()
    torch.cuda.synchronize(device)
    exp_swapped = fused_lora_slot_epilogue_reference(
        base_orig, x_dev, a_pool, b_pool, slot_buf, scale_buf
    )
    torch.testing.assert_close(base_work, exp_swapped, rtol=2e-2, atol=2e-2)
    graph.reset()


@pytest.mark.skipif(not is_supported(), reason="requires SM12x CUDA GPU")
def test_sm120_pdl_producer_consumer_ordering() -> None:
    """Verify griddepcontrol.wait() waits for an early-releasing PDL producer."""
    device = torch.device("cuda")
    rows, in_f, out_f, rank = 4, 256, 256, 8
    base_src, x, lora_a, lora_b, _, _ = _make_cpu_tensors(
        rows=rows, in_features=in_f, out_features=out_f, rank=rank, num_slots=2
    )
    base_src = base_src.to(device)
    base_dst = torch.full_like(base_src, -123.0)
    x_dev = x.to(device)
    a_dev = lora_a.to(device)
    b_dev = lora_b.to(device)
    slots = torch.tensor([1], dtype=torch.int32, device=device)
    scales = torch.tensor([0.8], dtype=torch.float32, device=device)

    n_words = base_src.numel() // 2
    producer = _EarlyReleasePdlProducerKernel(n_words)
    compiled_producer = compile_cute(
        producer,
        make_ptr(Uint32, 16, cutlass.AddressSpace.gmem, assumed_align=4),
        make_ptr(Uint32, 16, cutlass.AddressSpace.gmem, assumed_align=4),
        current_cuda_stream(),
    )
    kernel = FusedLoraSlotEpilogueKernel(
        in_features=in_f,
        out_features=out_f,
        rank=rank,
        dtype=torch.bfloat16,
        use_pdl=True,
        device=device,
    )
    out = torch.empty_like(base_dst)
    # Warm consumer before back-to-back PDL launch.
    kernel(base_src, x_dev, a_dev, b_dev, slots, scales, out=out)
    torch.cuda.synchronize(device)

    expected = fused_lora_slot_epilogue_reference(
        base_src, x_dev, a_dev, b_dev, slots, scales
    )
    for _ in range(5):
        base_dst.fill_(-123.0)
        out.zero_()
        run_compiled(
            compiled_producer,
            (
                make_ptr(
                    Uint32,
                    base_src.data_ptr(),
                    cutlass.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    Uint32,
                    base_dst.data_ptr(),
                    cutlass.AddressSpace.gmem,
                    assumed_align=4,
                ),
                current_cuda_stream(),
            ),
        )
        kernel(base_dst, x_dev, a_dev, b_dev, slots, scales, out=out)
        torch.cuda.synchronize(device)
        torch.testing.assert_close(out, expected, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not is_supported(), reason="requires SM12x CUDA GPU")
def test_sm120_single_cache_entry_across_dynamic_m_slots_and_modes(monkeypatch) -> None:
    device = torch.device("cuda")
    fake_cache: dict[tuple[object, ...], object] = {}
    fake_warm: dict[tuple[object, ...], object] = {}
    with monkeypatch.context() as mp:
        mp.setattr(mod, "_PROGRAM_CACHE", fake_cache)
        mp.setattr(mod, "_WARM_CACHE", fake_warm)
        kernel = FusedLoraSlotEpilogueKernel(
            in_features=128,
            out_features=128,
            rank=8,
            dtype=torch.bfloat16,
            use_pdl=False,
            device=device,
        )
        for rows, num_slots, broadcast, in_place in (
            (1, 2, True, True),
            (7, 4, False, False),
            (32, 8, True, False),
            (64, 16, False, True),
        ):
            base_out, x, lora_a, lora_b, _, _ = _make_cpu_tensors(
                rows=rows,
                in_features=128,
                out_features=128,
                rank=8,
                num_slots=num_slots,
            )
            base_out = base_out.to(device)
            x = x.to(device)
            lora_a = lora_a.to(device)
            lora_b = lora_b.to(device)
            slots = (
                torch.tensor([0], dtype=torch.int32, device=device)
                if broadcast
                else torch.zeros(rows, dtype=torch.int32, device=device)
            )
            scales = (
                torch.tensor([1.0], dtype=torch.float32, device=device)
                if broadcast
                else torch.ones(rows, dtype=torch.float32, device=device)
            )
            kernel(
                base_out,
                x,
                lora_a,
                lora_b,
                slots,
                scales,
                out=base_out if in_place else None,
            )
        torch.cuda.synchronize(device)
        assert len(fake_cache) == 1
        assert len(fake_warm) == 1
