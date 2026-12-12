"""CPU oracle, offline compiler and device checks for the SM12x sampler."""

from concurrent.futures import ThreadPoolExecutor
import math
import multiprocessing
import os
from pathlib import Path
import re
import subprocess
import sys
from threading import Barrier

import pytest
import torch

from b12x._lib.runtime_control import (
    KernelResolutionFrozenError,
    kernel_resolution_guard,
)
from b12x.sampling import _fused_topk_topp_minp_sampling as sampler
from b12x.sampling._fused_topk_topp_minp_sampling_reference import (
    filtered_distribution,
    fused_topk_topp_minp_sampling_reference as reference,
    philox4x32_10,
    uniform,
)


_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def test_random123_known_answers_and_word_addressing():
    zero = (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)
    ones = (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD)
    assert philox4x32_10((0,) * 4, (0,) * 2) == zero
    assert philox4x32_10((0xFFFFFFFF,) * 4, (0xFFFFFFFF,) * 2) == ones
    for i, word in enumerate(zero):
        assert uniform(0, i, 0) == (word + 0.5) * 2.0**-32
    assert uniform(0, 4, 0) == (0xF8E4CCA4 + 0.5) * 2.0**-32
    assert uniform(0, 0, 1) != uniform(0, 4, 0)
    x = torch.zeros(1, 1024)
    assert [reference(x, seed=0, offset=i).item() for i in range(4)] == [
        word >> 22 for word in zero
    ]


@pytest.mark.parametrize("dtype", _DTYPES)
def test_radix_order_matches_stable_sort(dtype):
    if dtype == torch.float32:
        values = torch.tensor(
            [
                0.0,
                -0.0,
                -math.inf,
                math.inf,
                -1,
                1,
                -1,
                1,
                1e-44,
                -1e-44,
                3.4e38,
                -3.4e38,
            ]
        )
    else:
        # Include every finite half pattern, signed zeros and infinities.
        values = torch.arange(-32768, 32768, dtype=torch.int16).view(dtype).float()
        values = values[~values.isnan()]
    bits = values.view(torch.int32).long() & 0xFFFFFFFF
    keys = sampler._rank_key(bits, torch.arange(values.numel()))
    expected = values.argsort(descending=True, stable=True)
    torch.testing.assert_close(keys.argsort(), expected)


def test_conditioned_nucleus_and_tie_order():
    # Mass ratios after temperature: 1, 1/2, 1/2, 1/4, 1/8. Min-p cuts
    # the last, k cuts the fourth and p reaches its target at the first tie.
    x = torch.full((1, 1025), -torch.inf, dtype=torch.float64)
    x[0, [1024, 29, 7, 2, 0]] = (
        -2 * math.log(2) * torch.tensor([0, 1, 1, 2, 3], dtype=x.dtype)
    )
    expected = torch.zeros_like(x)
    expected[0, 1024] = 2 / 3
    expected[0, 7] = 1 / 3
    params = dict(temperature=2, top_k=3, top_p=0.72, min_p=0.2)
    torch.testing.assert_close(filtered_distribution(x, **params), expected)
    for change in (dict(temperature=1), dict(top_k=0), dict(top_p=1), dict(min_p=0.51)):
        assert not torch.allclose(
            filtered_distribution(x, **(params | change)), expected
        )
    # An inclusive min-p boundary, and top-p hitting an exact prefix sum.
    torch.testing.assert_close(
        filtered_distribution(x, temperature=2, min_p=0.5, top_p=0.75), expected
    )
    assert reference(x, seed=0, **params).item() == 1024
    assert reference(x, seed=0, offset=7, **params).item() == 7


@pytest.mark.parametrize(
    "vocab,k", [(1024, 0), (1025, 33), (4099, 2049), (163840, 163840)]
)
def test_uniform_prefix_and_tail(vocab, k):
    x = torch.zeros(1, vocab)
    x[0, ::2] = -0.0
    n = math.ceil((k or vocab) * 0.5)
    expected = torch.zeros_like(x, dtype=torch.float64)
    expected[:, :n] = 1 / n
    torch.testing.assert_close(filtered_distribution(x, top_k=k, top_p=0.5), expected)
    x[0, -1] = 1
    assert reference(x, seed=17, min_p=1, top_k=k).item() == vocab - 1


@pytest.mark.parametrize("filters", [dict(temperature=0), dict(top_k=1), dict(top_p=0)])
def test_greedy_does_not_rank_scaled_logits(filters):
    x = torch.full((2, 1027), -torch.inf)
    x[0, [1, 1026]] = torch.tensor([3e38, torch.finfo(torch.float32).max])
    x[1, [257, 1026]] = 5
    for seed in (0, 2**64 - 1):
        assert reference(
            x, seed=seed, **(dict(temperature=1e-12) | filters)
        ).tolist() == [1026, 257]


@pytest.mark.parametrize("ordinal", [-1, 128, 256, True, 1.0, "0"])
def test_ordinal_before_device_construction(ordinal):
    with pytest.raises(ValueError, match="ordinal"):
        sampler._resolve_program(ordinal, torch.float32)


@pytest.mark.parametrize(
    "change",
    [
        dict(vocab=1023),
        dict(vocab=163841),
        dict(top_k=-1),
        dict(top_k=1025),
        dict(top_k=True),
        dict(temperature=-1),
        dict(temperature=math.inf),
        dict(min_p=math.nan),
        dict(min_p=1.1),
        dict(top_p=-0.1),
        dict(top_p=1.1),
    ],
)
def test_invalid_filters(change):
    params = dict(vocab=1024, temperature=1, top_k=0, min_p=0, top_p=1)
    with pytest.raises(ValueError):
        sampler._validate_parameters(**(params | change))


def test_buffer_contract():
    data = torch.zeros(12, dtype=torch.int64)
    out = data.view(torch.int32)[7:10]
    for overlapping in (data[:4], data[4:7], data[3:4], data.view(torch.float32)[9:]):
        with pytest.raises(ValueError, match="overlap"):
            sampler._check_overlap(out, 0, data[5:], overlapping)
    sampler._check_overlap(out, data[:3], data[5:])
    assert sampler._rng_input(data[:1], "seed", 3, data.device) == (data.data_ptr(), 0)
    assert sampler._rng_input(data[:3], "offset", 3, data.device) == (
        data.data_ptr(),
        1,
    )
    for value in (
        -1,
        2**64,
        True,
        data[::4],
        data[:2],
        data[:1].float(),
        data[:1].view(1, 1),
    ):
        with pytest.raises(ValueError):
            sampler._rng_input(value, "seed", 3, data.device)
    with pytest.raises(ValueError, match="CUDA"):
        sampler.fused_topk_topp_minp_sampling(torch.empty((2, 1024)), seed=1)


def _compiler_checks():
    # Isolate the process-wide offline compiler target from other tests.
    from b12x._lib import compiler
    from b12x._lib.compile_plan import (
        DeferredCuTeKernel,
        plan_compilations,
        program_keys,
    )
    from b12x._lib.compile_pool import _initialize_worker
    from b12x._lib.source_dependencies import source_dependencies

    compiler._configure_offline_compile_target(0, (12, 0), 128)
    with plan_compilations() as planned:
        first = sampler._resolve_program(0, torch.float16)
        second = sampler._resolve_program(127, torch.float16, False)
        enabled = sampler._resolve_program(0, torch.float16, True)
        other = sampler._resolve_program(0, torch.float32, False)
    assert isinstance(first, DeferredCuTeKernel)
    assert program_keys(first) == program_keys(second)
    assert set(program_keys((first, enabled, other))) == planned
    assert len(planned) == 3
    root = Path(sampler.__file__).resolve().parents[1]
    resolver = source_dependencies(root)
    closure = set()
    for name, path in resolver.callable_sources(
        sampler.FusedTopKTopPMinPSamplingKernel(False)
    ):
        closure.update(dict(resolver.closure(name, path)))
    assert sampler.__name__ in closure and "b12x._lib.intrinsics.memory" in closure
    assert not any(name.endswith("_reference") for name in closure)

    # Exercise the production compile pool's no-JIT worker and real object
    # cache, including racing misses. A plan must not populate the live cache.
    activity = multiprocessing.Array("q", (0, 0))
    _initialize_worker(0, (12, 0), "offline", "SM120", 128, 101376, 102400, activity)
    with kernel_resolution_guard(), pytest.raises(KernelResolutionFrozenError):
        sampler._resolve_program(0, torch.float16)
    barrier = Barrier(4, timeout=30)

    def resolve(_):
        barrier.wait()
        return sampler._resolve_program(0, torch.float16)

    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(resolve, range(4)))
    assert all(program is results[0] for program in results)
    assert not isinstance(results[0], DeferredCuTeKernel)
    assert program_keys(results[0]) == program_keys(first)
    with kernel_resolution_guard():
        assert sampler._resolve_program(0, torch.float16) is results[0]
    with plan_compilations() as warm:
        deferred = sampler._resolve_program(0, torch.float16)
    assert isinstance(deferred, DeferredCuTeKernel)
    assert warm == set(program_keys(first))
    assert not torch.cuda.is_initialized()


def test_offline_planning_and_concurrent_resolution(tmp_path):
    subprocess.run(
        [sys.executable, __file__],
        check=True,
        timeout=60,
        env={
            **os.environ,
            "B12X_COMPILE_CACHE_DIR": str(tmp_path),
            "B12X_COMPILE_DISK_CACHE": "1",
            "B12X_SM120_CONSUMER_PDL": "0",
            "CUDA_VISIBLE_DEVICES": "",
            "CUTE_DSL_ARCH": "sm_120a",
        },
    )


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("use_pdl", [False, True])
def test_offline_ptx(tmp_path, dtype, use_pdl):
    from cutlass import cute

    cute.compile(
        sampler.FusedTopKTopPMinPSamplingKernel(use_pdl),
        *sampler._compile_args(dtype, cute.runtime.make_fake_stream()),
        no_jit_engine=True,
        options=f"--gpu-arch=sm_120a --keep-ptx --dump-dir={tmp_path}",
    )
    (artifact,) = tmp_path.rglob("*.ptx")
    ptx = artifact.read_text()
    assert ptx.count(".entry ") == 1
    assert "ld.global.nc" not in ptx and "ld.global.b16" not in ptx
    assert ("ld.global.f32" if dtype == torch.float32 else "ld.global.u16") in ptx
    assert "ld.global.u64" in ptx and "st.global" in ptx
    if use_pdl:
        assert ptx.index("griddepcontrol.wait") < ptx.index("ld.global")
        end = ptx[
            ptx.rindex("st.global") : ptx.index("griddepcontrol.launch_dependents")
        ]
        assert re.search(r"bar(?:rier)?\.sync", end)
    else:
        assert "griddepcontrol." not in ptx


@pytest.fixture
def cuda_device():
    if torch.version.cuda is None or not sampler.is_supported():
        pytest.skip("requires an SM12x CUDA device")
    return torch.device("cuda")


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("use_pdl", [False, True])
@torch.no_grad()
def test_device_sampling(cuda_device, dtype, use_pdl):
    sample = sampler.fused_topk_topp_minp_sampling
    for vocab, k in ((1024, 0), (1025, 33), (8195, 4097), (163840, 163840)):
        x = torch.randn(5, vocab, device=cuda_device, dtype=dtype)
        x[0].zero_()
        x[1, ::2] = -torch.inf
        x[2, -1] = 30
        x[3, [4, -1]] = 30
        x[4, ::3] = 5
        out = torch.empty(5, dtype=torch.int32, device=cuda_device)
        for params in (
            dict(top_k=k, temperature=0.8, min_p=0.015, top_p=0.75),
            dict(top_k=1),
            dict(temperature=0),
            dict(top_k=k),
            dict(min_p=1),
        ):
            args = dict(seed=2**64 - 1, offset=2**44 + 2, **params)
            assert sample(x, out=out, use_pdl=use_pdl, **args) is out
            torch.testing.assert_close(out, reference(x, **args))


@torch.no_grad()
def test_device_philox_words_and_mixed_sign_ranks(cuda_device):
    sample = sampler.fused_topk_topp_minp_sampling
    x = torch.zeros(1, 1024, device=cuda_device)
    for offset, word in enumerate((0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)):
        assert sample(x, seed=0, offset=offset).item() == word >> 22
    x.fill_(-1)
    x[0, 1023] = 1
    x[0, 1] = -torch.inf
    for params in (dict(top_k=1), dict(top_k=2, top_p=0.5), dict(min_p=0.2)):
        assert sample(x, seed=0, **params).item() == 1023


@torch.no_grad()
def test_graph_updates_and_device_guards(cuda_device):
    sample = sampler.fused_topk_topp_minp_sampling
    x = torch.zeros((4, 1025), device=cuda_device)
    seed = torch.zeros(1, device=cuda_device, dtype=torch.int64)
    offset = torch.arange(4, device=cuda_device, dtype=torch.int64)
    out = torch.empty(4, device=cuda_device, dtype=torch.int32)
    with kernel_resolution_guard():
        assert sample(x[:0], seed=0, out=out[:0]).shape == (0,)
    for buf in (x.view(torch.int32)[0, :4], offset.view(torch.int32)[1:5]):
        with pytest.raises(ValueError, match="overlap"):
            sample(x, seed=seed, offset=offset, out=buf)
    args = dict(seed=seed, offset=offset, top_k=97, min_p=0.1, top_p=0.9)
    sample(x, out=out, **args)
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph), kernel_resolution_guard():
            sample(x, out=out, **args)
        for i in range(3):
            if i == 2:
                x[:, -1] = 100
            graph.replay()
            torch.testing.assert_close(out, reference(x, **args))
            offset.add_(1)
            seed.add_(2**33)
    finally:
        graph.reset()


if __name__ == "__main__":
    _compiler_checks()
