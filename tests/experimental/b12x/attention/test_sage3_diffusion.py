# SPDX-License-Identifier: Apache-2.0
"""Numerical, planning and SM12x code generation tests for hybrid diffusion attention."""

import json
from pathlib import Path
import re
import warnings
import weakref

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64
import pytest
import torch
import torch.nn.functional as F

from b12x._lib import compile_plan, compiler, program_cache
from b12x._lib.intrinsics.memory import ld_global_u32, st_global_u32
from b12x._lib.source_dependencies import callable_sources, SourceDependencies
from b12x._lib.utils.device import current_cuda_stream
from b12x.attention import sage3_diffusion as op
from b12x.attention.sage3_diffusion._reference import nvfp4_roundtrip, sage3_reference
from benchmarks.experimental.b12x import bench_sage3_diffusion as bench


class _EarlyReleasePdlProducerKernel:
    """Module-level stride-1 PDL producer releasing dependents before finishing stores."""

    def __init__(self, n_words: int) -> None:
        self.n_words = n_words

    @cute.jit
    def __call__(self, src: Int64, dst: Int64, stream: cuda.CUstream):
        self.kernel(src, dst).launch(
            grid=(1, 1, 1),
            block=(128, 1, 1),
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(self, src: Int64, dst: Int64):
        tid = cute.arch.thread_idx()[0]
        cute.arch.griddepcontrol_launch_dependents()
        n_iters = (self.n_words + 127) // 128
        for it in cutlass.range(n_iters, unroll=1):
            idx = tid + Int32(it * 128)
            if idx < Int32(self.n_words):
                off = Int64(idx) * Int64(4)
                val = ld_global_u32(src + off)
                st_global_u32(dst + off, val)


def _gold(x):
    # Independent arithmetic E4M3 rounding: power-of-two steps, including
    # subnormals. Enumerate even E2M1 codes first to resolve ties.
    blocks = x.unflatten(-1, (-1, 16))
    outer = blocks.abs().amax((-2, -1), keepdim=True) / blocks.new_tensor(2688)
    outer[outer == 0] = 1
    scales = blocks.abs().amax(-1, keepdim=True) / (6 * outer)
    step = 2.0 ** (scales.log2().floor().clamp_min(-6) - 3)
    unit = ((scales / step).round() * step).clamp_max(448) * outer
    levels = blocks.new_tensor([0, 1, 2, 4, 0.5, 1.5, 3, 6])
    # Round the quotient in the requested precision before the E2M1 cast.
    # Rescaling levels before comparison can move a quotient across a tie.
    quotient = blocks.abs() / unit.masked_fill(unit == 0, 1)
    nearest = (quotient.unsqueeze(-1) - levels).abs().argmin(-1)
    return (levels[nearest] * unit * blocks.sign()).flatten(-2)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("dim", [64, 128])
def test_cpu_micro_scaled_attention(dtype, dim):
    q = torch.randn(2, 4, 3, dim).bfloat16().transpose(1, 2)
    k, v = (torch.randn(2, 2, 35, dim).bfloat16().transpose(1, 2) for _ in range(2))
    valid = torch.zeros(2, 35, dtype=torch.bool)
    valid[1, ::2] = True
    k[~valid] = torch.nan
    v[~valid] = torch.nan
    actual = sage3_reference(q, k, v, key_valid=valid, dtype=dtype, softmax_scale=0.13)
    assert torch.count_nonzero(actual[0]) == 0
    keys = k[1, valid[1]].to(dtype)
    keys = _gold(keys - keys.mean(0)).double().repeat_interleave(2, 1)
    values = v[1, valid[1]].double().repeat_interleave(2, 1)
    expected = F.scaled_dot_product_attention(
        _gold(q[1].to(dtype)).double().transpose(0, 1),
        keys.transpose(0, 1),
        values.transpose(0, 1),
        scale=0.13,
    )
    tol = 2e-6 if dtype == torch.float32 else 2e-14
    torch.testing.assert_close(
        actual[1].double(), expected.transpose(0, 1), atol=tol, rtol=tol
    )
    compact = sage3_reference(
        q[1:], k[1:, ::2], v[1:, ::2], dtype=dtype, softmax_scale=0.13
    )
    torch.testing.assert_close(actual[1:], compact, atol=tol, rtol=tol)


def test_roundtrip_ties_subnormals_and_empty_views():
    x = torch.zeros(2, 128, dtype=torch.float64)
    x[0, :8] = torch.tensor([0.25, -0.75, 1.25, -1.75, 2.5, -3.5, 5, 6])
    x[0, 16] = 2688
    x[0, 32] = 6 / 512
    x[0, 48] = 6 / 1024
    x[0, 64] = 6 * 1.0625
    x[0, 80] = 6 * 1.1875
    for dtype in (torch.float32, torch.float64):
        result = nvfp4_roundtrip(x.to(dtype))
        torch.testing.assert_close(result.double(), _gold(x), atol=0, rtol=0)
        assert result[0, :8].tolist() == [0, -1, 1, -2, 2, -4, 4, 6]
        assert result[0, 32] == 6 / 512 and result[0, 48] == 0
    assert nvfp4_roundtrip(x[:0]).shape == (0, 128)

    # A representable BF16 input whose normalized FP32 value is just
    # below 3.5, although the FP64 quotient is exactly halfway.
    x.zero_()
    x[0, 0] = 2.328125
    x[0, 16] = 1.1640625
    x[0, 17] = 2.0625
    assert nvfp4_roundtrip(x)[0, 16] > 1.1640625
    assert nvfp4_roundtrip(x.float())[0, 16] < 1.1640625

    # Exact IEEE division by 2688 differs by 1 ULP from multiply-by-reciprocal.
    x.zero_()
    x[0, 0] = 1.90625
    f32 = x.float()
    expected_outer = f32[0, 0] / f32.new_tensor(2688)
    rcp_outer = f32[0, 0] * f32.new_tensor(1.0 / 2688.0)
    assert expected_outer.item() != rcp_outer.item()
    assert nvfp4_roundtrip(f32)[0, 0].item() == (expected_outer * 448 * 6).item()


@pytest.mark.parametrize("n", [31, 32, 33, 255, 256, 257, 4097])
def test_masked_prefix_and_uniform_scores(n):
    q = torch.zeros(2, 3, 1, 64)
    k = torch.full((2, n, 1, 64), 1e4)
    v = torch.arange(n).view(1, n, 1, 1).expand_as(k)
    mask = torch.zeros(2, n, dtype=torch.uint8)
    mask[1, -min(17, n) :] = 2
    out = sage3_reference(q, k, v, key_valid=mask, bf16_pv=True)
    assert not out[0].count_nonzero()
    torch.testing.assert_close(out[1], torch.full_like(out[1], n - 9))


@pytest.mark.parametrize("b,m,n", [(0, 3, 5), (2, 0, 5), (2, 3, 0)])
def test_empty_before_compile(b, m, n):
    q = torch.empty(b, m, 2, 64, dtype=torch.bfloat16)
    k = torch.empty(b, n, 1, 64, dtype=q.dtype)
    out = torch.full_like(q, 4)
    assert op.sage3_diffusion_attn(q, k, k, out=out) is out
    torch.testing.assert_close(out.double(), sage3_reference(q, k, k), atol=0, rtol=0)


def test_reject_invalid_inputs():
    x = torch.empty(1, 3, 2, 64, dtype=torch.bfloat16)
    for kwargs, match in (
        ({"key_valid": torch.ones(3)}, "key_valid"),
        ({"out": x}, "overlap"),
        ({"softmax_scale": float("inf")}, "finite"),
        ({"use_pdl": 1}, "bool"),
    ):
        with pytest.raises((TypeError, ValueError), match=match):
            op.sage3_diffusion_attn(x, x, x, **kwargs)
    for args in [
        (1, 1, 1, 3, 2, 64),
        (1, 1, 1, 2, 2, 96),
        (1, 1, 2**24 + 1, 1, 1, 64),
        (2**31, 1, 1, 1, 1, 64),
        (1, 2**23, 1, 2, 1, 128),
    ]:
        with pytest.raises(ValueError):
            op._layout(*args)
    with pytest.raises(ValueError, match="CUDA"):
        op.sage3_diffusion_attn(x, x, x)
    with (
        compile_plan.compile_only_launches(),
        pytest.raises(RuntimeError, match="SM120"),
    ):
        op._resolve(torch.device("cpu"), ())


@pytest.mark.parametrize(
    "device",
    [True, 128, "cuda:256", "cuda:00", "cuda:0\n", "cuda:" + "1" * 5000],
    ids=["bool", "overflow", "wrap", "zero", "newline", "huge"],
)
def test_ordinal_cannot_wrap_into_a_different_rank(device, monkeypatch):
    with pytest.raises(ValueError, match="ordinal"):
        op.compile_sage3_diffusion_attn(64, device=device)
    monkeypatch.setattr(op, "default_is_supported", lambda _dev=None: True)
    assert op.is_supported(device) is False
    assert op.is_supported("cpu") is False
    assert op.is_supported("cuda:0") is True


def test_dependency_identity():
    root = Path(op.__file__).resolve().parents[2]
    roots = callable_sources(op.Sage3, root)
    resolver = SourceDependencies(root)
    files = {p.name for name, path in roots for _, p in resolver.closure(name, path)}
    assert {"_kernel.py", "mma.py", "conversion.py", "memory.py"} <= files
    assert "_reference.py" not in files


def test_offline_programs(monkeypatch):
    # Bind the same portable target as a compiler worker, without replacing
    # the compiler, stream, device context, program keys or planning hooks.
    monkeypatch.setattr(compiler, "_DEVICE_ARCH_KEYS", {})
    monkeypatch.setattr(compiler, "_DEVICE_COMPILE_CACHE_CONTEXTS", {})
    monkeypatch.setattr(compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", None)
    monkeypatch.setattr(compiler, "_OFFLINE_CUTE_NO_JIT", False)
    monkeypatch.setattr(program_cache, "_CACHES", weakref.WeakSet())
    monkeypatch.setattr(program_cache, "_MAPPING_CACHES", [])
    monkeypatch.setattr(compile_plan, "_NATIVE_JITS", weakref.WeakSet())
    compiler._configure_offline_compile_target(0, (12, 0), 128)
    local = program_cache.program_cache(op._build)
    monkeypatch.delenv("B12X_SM120_CONSUMER_PDL", raising=False)
    with compile_plan.plan_compilations() as captured:
        raw = op.compile_sage3_diffusion_attn(64, device="cuda:0")
        assert isinstance(raw, compile_plan.DeferredCuTeKernel)
        key = compile_plan.program_keys(raw)
        assert set(key) == captured
        for kwargs in (
            {"head_dim": 128},
            {"has_key_valid": True},
            {"fast_math": True},
            {"use_pdl": True},
            {"vector": False},
        ):
            other = op.compile_sage3_diffusion_attn(
                **{"head_dim": 64, "device": 0, **kwargs}
            )
            assert compile_plan.program_keys(other) != key
        dev = torch.device("cuda:0")
        config = op._specialization(dev, 64, False, True, False, False)
        assert op._resolve(dev, config, raw) is raw
        with pytest.raises(ValueError, match="specialization"):
            op._resolve(dev, config, other)
        # Deferred sage3_diffusion_attn returns a real output tensor without launching.
        q_meta = torch.empty((1, 16, 2, 64), dtype=torch.bfloat16, device="meta")
        k_meta = torch.empty((1, 16, 2, 64), dtype=torch.bfloat16, device="meta")
        out_meta = torch.empty_like(q_meta)
        with monkeypatch.context() as mp_meta:
            mp_meta.setattr(
                op,
                "_resolve",
                lambda _d, _k, _c=None: raw,
            )
            mp_meta.setattr(
                op,
                "run_compiled",
                lambda *_a, **_kw: (_ for _ in ()).throw(
                    AssertionError("must not call run_compiled during planning")
                ),
            )

            # Fake device type == "cuda" via lightweight view wrapper.
            class _FakeCudaMeta:
                def __init__(self, t, ptr):
                    self._t = t
                    self.shape = t.shape
                    self.ndim = t.ndim
                    self.dtype = t.dtype
                    self.device = torch.device("cuda", 0)
                    self.nbytes = t.numel() * t.element_size()
                    self._ptr = ptr

                def numel(self):
                    return self._t.numel()

                def is_contiguous(self):
                    return True

                def data_ptr(self):
                    return self._ptr

            ret_deferred = op.sage3_diffusion_attn(
                _FakeCudaMeta(q_meta, 0x10000),
                _FakeCudaMeta(k_meta, 0x20000),
                _FakeCudaMeta(k_meta, 0x30000),
                out=_FakeCudaMeta(out_meta, 0x40000),
                use_pdl=False,
            )
            assert ret_deferred.data_ptr() == 0x40000
        with compile_plan.retain_compiled_programs() as retained:
            owned = local(dev, config)
            assert local(dev, config) is owned
            assert set(key) <= compile_plan.retained_program_keys()
            program_cache.evict_unretained(set())
            assert local.cache_info().currsize == 1
        del retained
        program_cache.evict_unretained(set())
        assert local.cache_info().currsize == 0
    assert len(captured) == 6


@pytest.mark.skipif(torch.cuda.is_available(), reason="offline multi-ordinal planning")
def test_rank_independent_plan(monkeypatch):
    identities = []
    for index in (0, 3):
        with monkeypatch.context() as mp:
            mp.setattr(compiler, "_DEVICE_ARCH_KEYS", {})
            mp.setattr(compiler, "_DEVICE_COMPILE_CACHE_CONTEXTS", {})
            mp.setattr(compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", None)
            mp.setattr(compiler, "_OFFLINE_CUTE_NO_JIT", False)
            compiler._configure_offline_compile_target(index, (12, 0), 128)
            with compile_plan.plan_compilations() as programs:
                op.compile_sage3_diffusion_attn(
                    128, device=index, has_key_valid=True, use_pdl=True
                )
            identities.append(programs)
    assert identities[0] == identities[1] and len(identities[0]) == 1


MATRIX = [
    (64, False, True, False, False),
    (64, True, False, True, True),
    (128, True, True, True, True),
    (128, False, False, False, False),
]


@pytest.mark.parametrize("key", MATRIX)
def test_sm120a_ptx(tmp_path, key):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        compiled = cute.compile(
            op.Sage3(*key),
            *op._compile_args(cute.runtime.make_fake_stream()),
            no_jit_engine=True,
            options=f"--gpu-arch=sm_120a --keep-ptx --dump-dir={tmp_path}",
        )
    assert not [w for w in caught if "SmemAllocator" in str(w.message)]
    ptx = compiled.__ptx__
    assert ".target sm_120a" in ptx
    assert ".local " not in ptx and "st.local" not in ptx and "ld.local" not in ptx
    assert (
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3"
        in ptx
    )
    assert "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32" in ptx
    assert "cvt.rn.satfinite.e2m1x2.f32" in ptx
    assert "cvt.rn.satfinite.e4m3x2.f32" in ptx
    assert (
        "cp.async.cg.shared.global" in ptx
        and "ldmatrix.sync.aligned.trans.m8n8.x4" in ptx
    )
    assert ("ld.global.v4.u32" in ptx) == key[2]
    assert ("ld.global.u16" in ptx) != key[2]
    assert ("ld.global.u8" in ptx) == key[1]
    entries = re.split(r"\.visible\s+\.entry\s+", ptx)[1:]
    assert len(entries) == 4
    for entry in entries:
        if key[-1]:
            assert "ld.global.nc" not in entry
            first = re.search(r"ld\.global|st\.global|cp\.async\.cg", entry)
            assert (
                0
                <= entry.find("griddepcontrol.wait")
                < first.start()
                < entry.find("griddepcontrol.launch_dependents")
            )
        else:
            assert "griddepcontrol." not in entry


@pytest.mark.parametrize("mode", ["warm", "cold"])
def test_benchmark_json(mode, tmp_path):
    path = tmp_path / "nested" / "bench.json"
    bench.main(
        [
            "--dry-run",
            "--seq-len",
            "257",
            "--mask",
            "--cache-mode",
            mode,
            "--json",
            str(path),
        ]
    )
    data = json.loads(path.read_text())
    assert data["l2_sweep_bytes"] == (128 << 20 if mode == "cold" else 0)
    assert data["arms"] == ["sdpa", "sage3"] and "latency_us" not in data


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_roundtrip_matches_cpu_ieee_div():
    torch.manual_seed(0)
    x = torch.randn(2, 64, 4, 128, dtype=torch.bfloat16).float()
    torch.testing.assert_close(
        nvfp4_roundtrip(x.cuda()).cpu(), nvfp4_roundtrip(x), atol=0, rtol=0
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "dim,m,n,masked,unaligned,fast_math,pdl",
    [
        (64, 1, 31, False, False, False, False),
        (64, 17, 32, True, True, True, True),
        (128, 63, 255, True, False, True, True),
        (128, 64, 256, False, True, False, False),
        (64, 65, 257, True, False, False, False),
        (128, 3, 4097, True, True, True, True),
    ],
)
def test_gpu_attention(dim, m, n, masked, unaligned, fast_math, pdl):
    if not op.is_supported():
        pytest.skip("SM12x required")

    def tensor(rows, heads):
        start = int(unaligned)
        x = torch.randn(
            2 * rows * heads * dim + start, device="cuda", dtype=torch.bfloat16
        )
        return x[start:].view(2, rows, heads, dim)

    q, k, v, out = tensor(m, 4), tensor(n, 2), tensor(n, 2), tensor(m, 4)
    mask = None
    if masked:
        mask = torch.zeros(2, n, dtype=torch.bool, device="cuda")
        mask[1, n // 3 :: 2] = True
        k[~mask] = torch.nan
        v[~mask] = torch.nan
    raw = op.compile_sage3_diffusion_attn(
        dim,
        has_key_valid=masked,
        vector=not unaligned,
        fast_math=fast_math,
        use_pdl=pdl,
    )
    result = op.sage3_diffusion_attn(
        q, k, v, key_valid=mask, out=out, compiled=raw, fast_math=fast_math, use_pdl=pdl
    )
    assert result is out
    if masked:
        assert not out[0].count_nonzero()
    ref = sage3_reference(q, k, v, key_valid=mask, dtype=torch.float32, bf16_pv=True)
    torch.testing.assert_close(out.float(), ref, rtol=0.012, atol=0.004)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_mutated_graph():
    if not op.is_supported():
        pytest.skip("SM12x required")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        q, k, v = torch.randn(3, 1, 71, 2, 128, device="cuda", dtype=torch.bfloat16)
        mask = torch.zeros((1, 71), device="cuda", dtype=torch.uint8)

        def run():
            return op.sage3_diffusion_attn(
                q, k, v, key_valid=mask, use_pdl=True, fast_math=True
            )

        run()
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph, stream=stream):
                out = run()
            for start in (71, 33, 0):
                mask[:, start:] = 2
                q.normal_()
                k.normal_()
                v.normal_()
                graph.replay()
                ref = sage3_reference(
                    q, k, v, key_valid=mask, dtype=torch.float32, bf16_pv=True
                )
                torch.testing.assert_close(out.float(), ref, rtol=0.012, atol=0.004)
        finally:
            graph.reset()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", ["warm", "cold"])
def test_gpu_benchmark_json(tmp_path, mode):
    if not op.is_supported():
        pytest.skip("SM12x required")
    path = tmp_path / "timed.json"
    bench.main(
        [
            "--seq-len",
            "257",
            "--heads",
            "2",
            "--samples",
            "2",
            "--rounds",
            "2",
            "--cache-mode",
            mode,
            "--json",
            str(path),
        ]
    )
    result = json.loads(path.read_text())
    assert all(result["latency_us"][arm] > 0 for arm in ("sdpa", "sage3"))
    assert result["relative_l2"] < 0.4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_pdl_producer_consumer_ordering():
    if not op.is_supported():
        pytest.skip("SM12x required")
    q_src = torch.randn(1, 64, 4, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, 128, 2, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(1, 128, 2, 128, device="cuda", dtype=torch.bfloat16)
    q_dst = torch.full_like(q_src, -77.0)
    n_words = q_src.numel() // 2
    producer = _EarlyReleasePdlProducerKernel(n_words)
    compiled_prod = compiler.compile(
        producer, Int64(0), Int64(0), current_cuda_stream()
    )
    raw = op.compile_sage3_diffusion_attn(128, use_pdl=True)
    ref = sage3_reference(q_src, k, v, dtype=torch.float32, bf16_pv=True)
    # Warm consumer before back-to-back PDL launch.
    op.sage3_diffusion_attn(q_src, k, v, use_pdl=True, compiled=raw)
    torch.cuda.synchronize()
    for _ in range(5):
        q_dst.fill_(-77.0)
        compiler.run_compiled(
            compiled_prod,
            (Int64(q_src.data_ptr()), Int64(q_dst.data_ptr()), current_cuda_stream()),
        )
        out = op.sage3_diffusion_attn(q_dst, k, v, use_pdl=True, compiled=raw)
        torch.cuda.synchronize()
        torch.testing.assert_close(out.float(), ref, rtol=0.012, atol=0.004)
