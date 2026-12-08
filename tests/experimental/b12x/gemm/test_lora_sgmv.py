"""Unit, numerical parity, CUDA-graph, PDL, and DEVICE_POOL slab tests for b12x.gemm.lora_sgmv."""

from __future__ import annotations

import pytest
import torch

from b12x._lib.intrinsics.arch import get_sm_version
from b12x._lib.program_cache import PreparationProgramCache
from b12x.gemm import lora_sgmv
from b12x.preparation import PreparationSession, PreparedCall


def _reference_lora_add(
    x: torch.Tensor,
    a_weights: torch.Tensor,
    b_weights: torch.Tensor,
    y_base: torch.Tensor,
    slot_ids: torch.Tensor,
    scales: torch.Tensor,
    *,
    b_layout: str = "nr",
) -> torch.Tensor:
    out = y_base.clone()
    t = x.shape[0]
    num_slots = a_weights.shape[0]
    for i in range(t):
        s = int(slot_ids[i].item())
        sc = float(scales[i].item())
        if s < 0 or s >= num_slots or sc == 0.0:
            continue
        xi = x[i].float()
        h = (xi @ a_weights[s].float().t()).to(torch.bfloat16).float()
        if b_layout == "nr":
            delta = h @ b_weights[s].float().t()
        else:
            delta = h @ b_weights[s].float()
        out[i] = (y_base[i].float() + sc * delta).to(torch.bfloat16)
    return out


def _pack_device_pool(
    a_weights: torch.Tensor,
    b_weights: torch.Tensor,
    *,
    align: int = 256,
) -> tuple[torch.Tensor, int, int, int]:
    """Pack [S, R, K] and [S, ..., ...] into a flat uint8 DEVICE_POOL slab."""
    s = a_weights.shape[0]
    bytes_a = a_weights[0].numel() * 2
    bytes_b = b_weights[0].numel() * 2
    off_a = align
    off_b = ((off_a + bytes_a + align - 1) // align) * align
    slot_stride = ((off_b + bytes_b + 4095) // 4096) * 4096
    pool = torch.zeros((s * slot_stride,), dtype=torch.uint8, device=a_weights.device)
    for idx in range(s):
        base = idx * slot_stride
        pool[base + off_a : base + off_a + bytes_a].copy_(
            a_weights[idx].contiguous().view(torch.uint8).reshape(-1)
        )
        pool[base + off_b : base + off_b + bytes_b].copy_(
            b_weights[idx].contiguous().view(torch.uint8).reshape(-1)
        )
    return pool, slot_stride, off_a, off_b


def test_catalog_and_query_validation():
    from b12x.preparation.catalog import TUNING_COMPONENTS

    regs = [e for e in TUNING_COMPONENTS if e.op_qualname == "gemm.lora_sgmv"]
    assert len(regs) == 1
    assert regs[0].load() is lora_sgmv.TUNING

    q = lora_sgmv.LoraSgmvQuery(
        in_features=256, out_features=512, rank=32, max_tokens=64
    )
    assert q.b_layout == "nr"

    with pytest.raises(ValueError, match="multiple of 8"):
        lora_sgmv.LoraSgmvQuery(in_features=12, out_features=64, rank=16)
    with pytest.raises(ValueError, match="multiple of 8"):
        lora_sgmv.LoraSgmvQuery(in_features=64, out_features=64, rank=12)
    with pytest.raises(ValueError, match="multiple of 8"):
        lora_sgmv.LoraSgmvQuery(in_features=64, out_features=64, rank=256)
    with pytest.raises(ValueError, match="b_layout"):
        lora_sgmv.LoraSgmvQuery(in_features=64, out_features=64, rank=16, b_layout="xy")


def test_unprimed_materialization_retains_cached_lora_programs(monkeypatch):
    from b12x._lib import compile_plan, compiler
    from b12x._lib.program_cache import program_cache
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.gemm.lora_sgmv import _kernels, _preparation as prep
    from b12x.preparation import DetectedDevice

    routes = ("shrink_decode", "expand_decode", "shrink_sgmv", "expand_sgmv")
    keys = {route: compile_plan.ProgramKey("cute", route) for route in routes}

    @program_cache
    def launcher(route):
        deferred = compile_plan.DeferredCuTeKernel(keys[route], route)
        return compile_plan.attach_programs(lambda: deferred(), deferred)

    launches = []
    for route in routes:
        monkeypatch.setattr(
            _kernels, f"compile_{route}", lambda route=route, **_: launcher(route)
        )
    monkeypatch.setattr(prep, "pdl_enabled", lambda ordinal: False)
    monkeypatch.setenv("B12X_COMPILE_MEMORY_CACHE", "0")
    monkeypatch.setattr(
        compiler,
        "_load_cute_compile_from_disk",
        lambda route: lambda: launches.append(route),
    )
    query = prep.LoraSgmvQuery(in_features=64, out_features=64, rank=64, max_tokens=256)
    plan = prep.plan(query, device="cuda:0")
    payload = prep.TUNING.encode_query(query)
    with PreparationProgramCache().activate():
        # Discovery populated the memo outside this plan's ownership scope.
        cached = prep.compile_programs(payload, 0)
        with compile_plan.retain_compiled_programs() as owner:
            state = plan._materialize(None, DetectedDevice(0, None))
        assert state.shrink_decode is cached["shrink_decode"]
    assert not launches
    with kernel_resolution_guard("unprimed serving"):
        for route in routes:
            getattr(state, route)()
    assert launches == list(routes)
    assert set(compile_plan.program_keys(state)) == set(keys.values())
    assert launcher.evict_unretained(compile_plan.retained_program_keys()) == 0
    del owner
    removed = launcher.evict_unretained(compile_plan.retained_program_keys())
    assert removed == len(routes)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("rank", [8, 16, 32, 64, 128])
@pytest.mark.parametrize("num_tokens", [1, 4, 8, 16, 64, 256])
@pytest.mark.parametrize("b_layout", ["nr", "rn"])
@torch.no_grad()
def test_heterogeneous_stacked_parity_and_base_skip(rank, num_tokens, b_layout):
    device = torch.device("cuda")
    rng = torch.Generator(device=device).manual_seed(1000 + rank * 17 + num_tokens)
    k_dim, n_dim, num_slots = 512, 768, 4

    x = (torch.randn((num_tokens, k_dim), device=device, generator=rng) * 0.25).to(
        torch.bfloat16
    )
    a_w = (
        torch.randn((num_slots, rank, k_dim), device=device, generator=rng) * 0.1
    ).to(torch.bfloat16)
    b_shape = (num_slots, n_dim, rank) if b_layout == "nr" else (num_slots, rank, n_dim)
    b_w = (torch.randn(b_shape, device=device, generator=rng) * 0.1).to(torch.bfloat16)
    y_base = (torch.randn((num_tokens, n_dim), device=device, generator=rng) * 0.5).to(
        torch.bfloat16
    )

    # Mix adapters 0..3, base-model skip (-1), OOB slot guard (num_slots), and scale == 0.0
    slot_vals = []
    scale_vals = []
    for i in range(num_tokens):
        mod = i % 7
        if mod == 0:
            slot_vals.append(-1)
            scale_vals.append(1.0)
        elif mod == 1:
            slot_vals.append(1)
            scale_vals.append(0.0)
        elif mod == 6 and num_tokens >= 16:
            slot_vals.append(num_slots)  # out-of-range guard -> must skip safely
            scale_vals.append(1.0)
        else:
            slot_vals.append(i % num_slots)
            scale_vals.append(0.5 + 0.25 * (i % 3))
    slot_ids = torch.tensor(slot_vals, dtype=torch.int32, device=device)
    scales = torch.tensor(scale_vals, dtype=torch.float32, device=device)

    expected = _reference_lora_add(
        x, a_w, b_w, y_base, slot_ids, scales, b_layout=b_layout
    )
    y = y_base.clone()
    intermediate = torch.empty((num_tokens, rank), dtype=torch.float32, device=device)

    lora_sgmv.lora_sgmv_add(
        x, a_w, b_w, y, slot_ids, scales, intermediate=intermediate, b_layout=b_layout
    )
    torch.cuda.synchronize()

    # Skipped tokens (slot < 0, slot >= num_slots, or scale == 0.0) MUST be bit-exact
    skip_mask = (slot_ids < 0) | (slot_ids >= num_slots) | (scales == 0.0)
    if skip_mask.any():
        assert torch.equal(y[skip_mask], y_base[skip_mask])

    torch.testing.assert_close(y.float(), expected.float(), atol=2.5e-2, rtol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("num_tokens", [1, 7, 17, 128, 1024])
@pytest.mark.parametrize("b_layout", ["rn", "nr"])
@torch.no_grad()
def test_device_pool_slab_and_cuda_graph_replay(num_tokens, b_layout):
    device = torch.device("cuda")
    rng = torch.Generator(device=device).manual_seed(4242 + num_tokens)
    k_dim, n_dim, rank, num_slots = 1024, 1536, 32, 4

    x = (torch.randn((num_tokens, k_dim), device=device, generator=rng) * 0.25).to(
        torch.bfloat16
    )
    a_w = (
        torch.randn((num_slots, rank, k_dim), device=device, generator=rng) * 0.08
    ).to(torch.bfloat16)
    b_shape = (num_slots, n_dim, rank) if b_layout == "nr" else (num_slots, rank, n_dim)
    b_w = (torch.randn(b_shape, device=device, generator=rng) * 0.08).to(torch.bfloat16)
    pool, slot_stride, off_a, off_b = _pack_device_pool(a_w, b_w)

    y_base = (torch.randn((num_tokens, n_dim), device=device, generator=rng) * 0.5).to(
        torch.bfloat16
    )
    y = y_base.clone()
    slot_ids = torch.randint(
        -1, num_slots, (num_tokens,), dtype=torch.int32, device=device
    )
    scales = torch.where(
        (torch.arange(num_tokens, device=device) % 5) == 0,
        torch.zeros((num_tokens,), dtype=torch.float32, device=device),
        torch.full((num_tokens,), 0.75, dtype=torch.float32, device=device),
    )

    query = lora_sgmv.query_from_slab_call(
        x, y, rank=rank, max_tokens=num_tokens, b_layout=b_layout
    )
    planned = lora_sgmv.plan(query, device=device)
    (scratch_spec,) = planned.memory_requirements().scratch
    intermediate = torch.empty(
        scratch_spec.shape, dtype=scratch_spec.dtype, device=device
    )

    # Prime decode at T=1, then capture at the full runtime batch.
    with PreparationSession(device=device, compile_workers=1) as sess:
        sess.prepare(
            (
                planned.request(
                    name=f"slab_{num_tokens}_{b_layout}",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run_slab(
                            x[:1],
                            pool,
                            y[:1],
                            slot_ids[:1],
                            scales[:1],
                            num_slots=num_slots,
                            slot_stride_bytes=slot_stride,
                            a_offset_bytes=off_a,
                            b_offset_bytes=off_b,
                            intermediate=intermediate,
                        ),
                        output=y,
                    ),
                ),
            )
        )
        # Capture CUDA graph with zero host sync and zero dynamic allocation
        y.copy_(y_base)
        graph = torch.cuda.CUDAGraph()
        with sess.capture(), torch.cuda.graph(graph):
            lora_sgmv.run_slab(
                x,
                pool,
                y,
                slot_ids,
                scales,
                num_slots=num_slots,
                slot_stride_bytes=slot_stride,
                a_offset_bytes=off_a,
                b_offset_bytes=off_b,
                intermediate=intermediate,
                plan=planned,
            )
        sess.freeze()

        # Replay 1: mixed adapters
        y.copy_(y_base)
        expected1 = _reference_lora_add(
            x, a_w, b_w, y_base, slot_ids, scales, b_layout=b_layout
        )
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(y.float(), expected1.float(), atol=2.5e-2, rtol=2e-2)

        # Replay 2: mutate slot_ids in-place to ALL base-model (-1) -> must be bit-exact y_base
        slot_ids.fill_(-1)
        y.copy_(y_base)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(y, y_base)

        # Replay 3: mutate slot_ids in-place to a single homogeneous adapter (slot 2)
        slot_ids.fill_(2)
        scales.fill_(1.25)
        y.copy_(y_base)
        expected3 = _reference_lora_add(
            x, a_w, b_w, y_base, slot_ids, scales, b_layout=b_layout
        )
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(y.float(), expected3.float(), atol=2.5e-2, rtol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_pdl_toggle_cache_isolation_and_unaligned_4b_fallback(monkeypatch):
    from b12x.gemm.lora_sgmv._preparation import compile_programs

    lora_sgmv.clear_caches()
    device = torch.device("cuda")
    k_dim, n_dim, rank, num_tokens, num_slots = 384, 512, 32, 32, 3
    query = lora_sgmv.LoraSgmvQuery(
        in_features=k_dim, out_features=n_dim, rank=rank, max_tokens=num_tokens
    )
    q_payload = lora_sgmv.TUNING.encode_query(query)
    ordinal = device.index

    try:
        with PreparationProgramCache().activate():
            monkeypatch.setenv("B12X_LORA_SGMV_PDL", "0")
            p0 = compile_programs(q_payload, ordinal)

            monkeypatch.setenv("B12X_LORA_SGMV_PDL", "1")
            p1 = compile_programs(q_payload, ordinal)
            if get_sm_version(device) >= 120:
                assert p1 is not p0
                assert p1["shrink_decode"] is not p0["shrink_decode"]
                assert p1["expand_decode"] is not p0["expand_decode"]
            else:
                assert p1 is p0

            monkeypatch.setenv("B12X_LORA_SGMV_PDL", "0")
            p0_again = compile_programs(q_payload, ordinal)
            assert p0_again is p0

        # Also exercise 4B-aligned (non-16B-aligned) base pointers (+2 bf16 elements)
        rng = torch.Generator(device=device).manual_seed(777)
        x_raw = (
            torch.randn((num_tokens * k_dim + 2,), device=device, generator=rng) * 0.25
        ).to(torch.bfloat16)
        x = x_raw[2:].view(num_tokens, k_dim)
        assert x.data_ptr() % 4 == 0 and x.data_ptr() % 16 != 0
        a_raw = (
            torch.randn((num_slots * rank * k_dim + 2,), device=device, generator=rng)
            * 0.1
        ).to(torch.bfloat16)
        a_w = a_raw[2:].view(num_slots, rank, k_dim)
        b_w = (
            torch.randn((num_slots, n_dim, rank), device=device, generator=rng) * 0.1
        ).to(torch.bfloat16)
        y_base = (
            torch.randn((num_tokens, n_dim), device=device, generator=rng) * 0.3
        ).to(torch.bfloat16)
        slot_ids = torch.randint(
            -1, num_slots, (num_tokens,), dtype=torch.int32, device=device
        )
        scales = torch.full((num_tokens,), 1.0, dtype=torch.float32, device=device)
        expected = _reference_lora_add(
            x, a_w, b_w, y_base, slot_ids, scales, b_layout="nr"
        )

        for pdl_val in ("0", "1"):
            monkeypatch.setenv("B12X_LORA_SGMV_PDL", pdl_val)
            y = y_base.clone()
            inter = torch.empty((num_tokens, rank), dtype=torch.float32, device=device)
            lora_sgmv.lora_sgmv_add(
                x, a_w, b_w, y, slot_ids, scales, intermediate=inter, b_layout="nr"
            )
            torch.cuda.synchronize()
            torch.testing.assert_close(
                y.float(), expected.float(), atol=2.5e-2, rtol=2e-2
            )
    finally:
        lora_sgmv.clear_caches()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_validation_rejects_aliasing_and_capture_alloc():
    device = torch.device("cuda")
    t, k_dim, n_dim, rank, s = 8, 64, 64, 16, 2
    x = torch.randn((t, k_dim), dtype=torch.bfloat16, device=device)
    a_w = torch.randn((s, rank, k_dim), dtype=torch.bfloat16, device=device)
    b_w = torch.randn((s, n_dim, rank), dtype=torch.bfloat16, device=device)
    y = torch.randn((t, n_dim), dtype=torch.bfloat16, device=device)
    slot_ids = torch.zeros((t,), dtype=torch.int32, device=device)
    scales = torch.ones((t,), dtype=torch.float32, device=device)
    inter = torch.empty((t, rank), dtype=torch.float32, device=device)

    with pytest.raises(ValueError, match="must not overlap"):
        lora_sgmv.lora_sgmv_add(x, a_w, b_w, x, slot_ids, scales, intermediate=inter)

    torch.cuda.synchronize(device)
    g = torch.cuda.CUDAGraph()
    with pytest.raises(RuntimeError, match="pre-allocated during CUDA graph capture"):
        with torch.cuda.graph(g):
            lora_sgmv.lora_sgmv_add(
                x, a_w, b_w, y, slot_ids, scales, intermediate=None, b_layout="nr"
            )
    pool = torch.zeros((s * 8192,), device=device, dtype=torch.uint8)
    g2 = torch.cuda.CUDAGraph()
    with pytest.raises(RuntimeError, match="pre-allocated during CUDA graph capture"):
        with torch.cuda.graph(g2):
            lora_sgmv.lora_sgmv_add_slab(
                x,
                pool,
                y,
                slot_ids,
                scales,
                num_slots=s,
                slot_stride_bytes=8192,
                a_offset_bytes=0,
                b_offset_bytes=2048,
                rank=rank,
                b_layout="rn",
                intermediate=None,
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_council_r1_contract_guards_and_dispatch_boundary_consistency():
    device = torch.device("cuda")

    # 1. Unprepared slab API rejects odd N and invalid b_layout
    pool = torch.zeros((4096,), dtype=torch.uint8, device=device)
    slot_ids = torch.zeros((1,), dtype=torch.int32, device=device)
    scales = torch.ones((1,), dtype=torch.float32, device=device)
    inter = torch.zeros((1, 8), dtype=torch.float32, device=device)
    with pytest.raises(ValueError, match="out_features"):
        lora_sgmv.lora_sgmv_add_slab(
            torch.zeros((1, 8), dtype=torch.bfloat16, device=device),
            pool,
            torch.zeros((1, 1), dtype=torch.bfloat16, device=device),
            slot_ids,
            scales,
            num_slots=1,
            slot_stride_bytes=4096,
            a_offset_bytes=0,
            b_offset_bytes=256,
            rank=8,
            b_layout="rn",
            intermediate=inter,
        )
    with pytest.raises(ValueError, match="b_layout"):
        lora_sgmv.lora_sgmv_add(
            torch.zeros((1, 8), dtype=torch.bfloat16, device=device),
            torch.zeros((1, 8, 8), dtype=torch.bfloat16, device=device),
            torch.zeros((1, 8, 8), dtype=torch.bfloat16, device=device),
            torch.zeros((1, 8), dtype=torch.bfloat16, device=device),
            slot_ids,
            scales,
            intermediate=inter,
            b_layout="bad",
        )

    # 2. Standalone expand with use_pdl=True rejects intermediate overlapping scales
    shared_f32 = torch.zeros((8, 8), dtype=torch.float32, device=device)
    with pytest.raises(ValueError, match="use_pdl=True"):
        lora_sgmv.lora_expand_add_sm120(
            shared_f32,
            torch.zeros((1, 8, 8), dtype=torch.bfloat16, device=device),
            torch.zeros((8, 8), dtype=torch.bfloat16, device=device),
            torch.zeros((8,), dtype=torch.int32, device=device),
            shared_f32[0],
            b_layout="nr",
            use_pdl=True,
        )

    # 3. Prepared execution enforces max_tokens and convenience b_layout parity
    q = lora_sgmv.LoraSgmvQuery(
        in_features=64, out_features=64, rank=16, max_tokens=4, b_layout="nr"
    )
    pl = lora_sgmv.plan(q, device=device)
    x4 = torch.zeros((4, 64), dtype=torch.bfloat16, device=device)
    a_w = torch.zeros((1, 16, 64), dtype=torch.bfloat16, device=device)
    b_w = torch.zeros((1, 64, 16), dtype=torch.bfloat16, device=device)
    y4 = torch.zeros((4, 64), dtype=torch.bfloat16, device=device)
    inter8 = torch.zeros((8, 16), dtype=torch.float32, device=device)
    with PreparationSession(device=device, autotune=False, compile_workers=1) as sess:
        sess.prepare(
            (
                pl.request(
                    name="guard",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(
                            x4,
                            a_w,
                            b_w,
                            y4,
                            torch.zeros((4,), dtype=torch.int32, device=device),
                            torch.ones((4,), dtype=torch.float32, device=device),
                            intermediate=inter8[:4],
                        ),
                        output=y4,
                    ),
                ),
            )
        )
        with pytest.raises(ValueError, match="max_tokens"):
            lora_sgmv.run(
                torch.zeros((8, 64), dtype=torch.bfloat16, device=device),
                a_w,
                b_w,
                torch.zeros((8, 64), dtype=torch.bfloat16, device=device),
                torch.zeros((8,), dtype=torch.int32, device=device),
                torch.ones((8,), dtype=torch.float32, device=device),
                intermediate=inter8,
                plan=pl,
            )
        with pytest.raises(ValueError, match="b_layout"):
            lora_sgmv.lora_sgmv_add(
                x4,
                a_w,
                b_w,
                y4,
                torch.zeros((4,), dtype=torch.int32, device=device),
                torch.ones((4,), dtype=torch.float32, device=device),
                intermediate=inter8[:4],
                b_layout="rn",
                plan=pl,
            )

    # 4. Cancellation consistency across T=16 (decode expand) vs T=17 (SGMV expand):
    #    h = (256.0, 257.0, 0...) -> both round 257.0 -> 256.0 in BF16 and produce identical 0.0.
    b_cancel = torch.zeros((1, 8, 8), dtype=torch.bfloat16, device=device)
    b_cancel[0, 0, 0] = 1.0
    b_cancel[0, 0, 1] = -1.0
    h16 = torch.zeros((16, 8), dtype=torch.float32, device=device)
    h16[:, 0] = 256.0
    h16[:, 1] = 257.0
    y16 = torch.zeros((16, 8), dtype=torch.bfloat16, device=device)
    lora_sgmv.lora_expand_add_sm120(
        h16,
        b_cancel,
        y16,
        torch.zeros((16,), dtype=torch.int32, device=device),
        torch.ones((16,), dtype=torch.float32, device=device),
        b_layout="nr",
    )
    h17 = torch.zeros((17, 8), dtype=torch.float32, device=device)
    h17[:, 0] = 256.0
    h17[:, 1] = 257.0
    y17 = torch.zeros((17, 8), dtype=torch.bfloat16, device=device)
    lora_sgmv.lora_expand_add_sm120(
        h17,
        b_cancel,
        y17,
        torch.zeros((17,), dtype=torch.int32, device=device),
        torch.ones((17,), dtype=torch.float32, device=device),
        b_layout="nr",
    )
    torch.cuda.synchronize()
    assert torch.equal(y16[0], y17[0])


def test_is_supported_does_not_import_cutlass_when_unavailable():
    import subprocess
    import sys
    import textwrap

    script = textwrap.dedent(
        """
        import importlib.abc
        import importlib.metadata
        import sys

        orig_version = importlib.metadata.version
        def no_cutlass_version(name):
            if name in ("nvidia-cutlass-dsl", "cutlass"):
                raise importlib.metadata.PackageNotFoundError(name)
            return orig_version(name)
        importlib.metadata.version = no_cutlass_version

        class BlockCutlass(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "cutlass" or fullname.startswith("cutlass."):
                    raise ModuleNotFoundError("cutlass blocked", name=fullname)

        sys.meta_path.insert(0, BlockCutlass())
        from b12x.gemm import lora_sgmv
        assert lora_sgmv.is_supported() is False
        assert "b12x.gemm.lora_sgmv._kernels" not in sys.modules
        """
    )
    res = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert res.returncode == 0, res.stdout + res.stderr


def test_slab_validation_normalizes_index_scalars_against_wraparound():
    class _FixedInt64:
        def __init__(self, v: int):
            self._v = int(v)

        def __index__(self) -> int:
            return self._v

        def __rmul__(self, other):
            return -1

        def __mul__(self, other):
            return -1

    from b12x.gemm.lora_sgmv.api import _validate_slab

    pool = torch.zeros((4096,), dtype=torch.uint8)
    y = torch.zeros((1, 8), dtype=torch.bfloat16)
    inter = torch.zeros((1, 8), dtype=torch.float32)
    with pytest.raises(ValueError, match="smaller than required"):
        _validate_slab(
            pool,
            device=pool.device,
            num_slots=2,
            slot_stride_bytes=_FixedInt64(1 << 61),
            a_offset_bytes=0,
            b_offset_bytes=256,
            k_dim=8,
            n_dim=8,
            rank=8,
            b_layout="rn",
            y=y,
            intermediate=inter,
        )

    class _DivergentInt:
        def __index__(self) -> int:
            return 4096

        def __int__(self) -> int:
            return 1 << 40

    a_ptr, b_ptr, v_slots, v_stride = _validate_slab(
        pool,
        device=pool.device,
        num_slots=1,
        slot_stride_bytes=_DivergentInt(),
        a_offset_bytes=0,
        b_offset_bytes=256,
        k_dim=8,
        n_dim=8,
        rank=8,
        b_layout="rn",
        y=y,
        intermediate=inter,
    )
    assert (a_ptr - pool.data_ptr(), b_ptr - pool.data_ptr(), v_slots, v_stride) == (
        0,
        256,
        1,
        4096,
    )
    with pytest.raises(TypeError, match="not bool"):
        lora_sgmv.run_slab(
            y,
            pool,
            y,
            torch.zeros((1,), dtype=torch.int32),
            torch.ones((1,), dtype=torch.float32),
            num_slots=True,
            slot_stride_bytes=4096,
            a_offset_bytes=0,
            b_offset_bytes=256,
            intermediate=inter,
            plan=None,
        )
    with pytest.raises(TypeError):
        lora_sgmv.run_slab(
            y,
            pool,
            y,
            torch.zeros((1,), dtype=torch.int32),
            torch.ones((1,), dtype=torch.float32),
            num_slots=1,
            slot_stride_bytes=256.5,
            a_offset_bytes=0,
            b_offset_bytes=256,
            intermediate=inter,
            plan=None,
        )

    class _CountingRank:
        def __init__(self) -> None:
            self.calls = 0

        def __index__(self) -> int:
            self.calls += 1
            return 8 if self.calls == 1 else 16

    counting_rank = _CountingRank()
    with pytest.raises(ValueError, match="CUDA"):
        lora_sgmv.lora_sgmv_add_slab(
            y,
            pool,
            y,
            torch.zeros((1,), dtype=torch.int32),
            torch.ones((1,), dtype=torch.float32),
            num_slots=1,
            slot_stride_bytes=4096,
            a_offset_bytes=0,
            b_offset_bytes=256,
            rank=counting_rank,
            intermediate=inter,
        )
    assert counting_rank.calls == 1
    with pytest.raises(TypeError, match="not bool"):
        lora_sgmv.lora_sgmv_add_slab(
            y,
            pool,
            y,
            torch.zeros((1,), dtype=torch.int32),
            torch.ones((1,), dtype=torch.float32),
            num_slots=1,
            slot_stride_bytes=4096,
            a_offset_bytes=0,
            b_offset_bytes=256,
            rank=True,
            intermediate=inter,
        )

    from enum import Enum

    class _StrEnumLayout(str, Enum):
        NR = "nr"

    with pytest.raises(ValueError, match="b_layout"):
        lora_sgmv.LoraSgmvQuery(
            in_features=16, out_features=16, rank=8, b_layout=_StrEnumLayout.NR
        )
    with pytest.raises(ValueError, match="b_layout"):
        lora_sgmv.lora_expand_add_sm120(
            inter,
            torch.zeros((1, 8, 8), dtype=torch.bfloat16),
            y,
            torch.zeros((1,), dtype=torch.int32),
            torch.ones((1,), dtype=torch.float32),
            b_layout=_StrEnumLayout.NR,
        )


def test_direct_entrypoints_reject_cpu_tensors_including_t_zero():
    for t in (0, 2):
        x = torch.zeros((t, 16), dtype=torch.bfloat16)
        a_w = torch.zeros((1, 8, 16), dtype=torch.bfloat16)
        b_w = torch.zeros((1, 16, 8), dtype=torch.bfloat16)
        y = torch.zeros((t, 16), dtype=torch.bfloat16)
        inter = torch.zeros((t, 8), dtype=torch.float32)
        slot_ids = torch.zeros((t,), dtype=torch.int32)
        scales = torch.ones((t,), dtype=torch.float32)
        with pytest.raises(ValueError, match="CUDA"):
            lora_sgmv.lora_shrink_sm120(x, a_w, slot_ids, scales, out=inter)
        with pytest.raises(ValueError, match="CUDA"):
            lora_sgmv.lora_expand_add_sm120(
                inter, b_w, y, slot_ids, scales, b_layout="nr"
            )


def test_unprepared_entrypoints_validate_before_alloc_and_foreign_plan():
    x1d = torch.zeros((16,), dtype=torch.bfloat16)
    y2d = torch.zeros((2, 16), dtype=torch.bfloat16)
    a3d = torch.zeros((1, 8, 16), dtype=torch.bfloat16)
    b3d = torch.zeros((1, 16, 8), dtype=torch.bfloat16)
    pool = torch.zeros((4096,), dtype=torch.uint8)
    slot_ids = torch.zeros((2,), dtype=torch.int32)
    scales = torch.ones((2,), dtype=torch.float32)
    inter = torch.zeros((2, 8), dtype=torch.float32)

    with pytest.raises(ValueError, match="2D"):
        lora_sgmv.lora_sgmv_add(x1d, a3d, b3d, y2d, slot_ids, scales, intermediate=None)
    with pytest.raises(ValueError, match="2D"):
        lora_sgmv.lora_sgmv_add_slab(
            x1d,
            pool,
            y2d,
            slot_ids,
            scales,
            num_slots=1,
            slot_stride_bytes=4096,
            a_offset_bytes=0,
            b_offset_bytes=256,
            rank=8,
            intermediate=None,
        )
    with pytest.raises(ValueError, match="CUDA"):
        lora_sgmv.lora_sgmv_add(y2d, a3d, b3d, y2d, slot_ids, scales, intermediate=None)
    with pytest.raises(ValueError, match="CUDA"):
        lora_sgmv.lora_sgmv_add_slab(
            y2d,
            pool,
            y2d,
            slot_ids,
            scales,
            num_slots=1,
            slot_stride_bytes=4096,
            a_offset_bytes=0,
            b_offset_bytes=256,
            rank=-8,
            intermediate=None,
        )

    from b12x.preparation import FrozenMapping, Plan, make_fixed_contract

    foreign_contract = make_fixed_contract(
        component_id="gemm.foreign_dummy",
        query_type=lora_sgmv.LoraSgmvQuery,
        backend="cute",
    )
    foreign_plan = Plan(
        contract=foreign_contract,
        query=lora_sgmv.LoraSgmvQuery(in_features=16, out_features=16, rank=8),
        invocation=FrozenMapping(),
        override=None,
        _compile_jobs=lambda c, d: (),
        _memory_requirements=lambda c, d: None,
        _materialize=lambda s, d: None,
        _device=torch.device("cuda:0"),
    )
    with pytest.raises(ValueError, match="belongs to gemm.foreign_dummy"):
        lora_sgmv.lora_sgmv_add(
            y2d, a3d, b3d, y2d, slot_ids, scales, intermediate=inter, plan=foreign_plan
        )
    with pytest.raises(ValueError, match="belongs to gemm.foreign_dummy"):
        lora_sgmv.lora_sgmv_add_slab(
            y2d,
            pool,
            y2d,
            slot_ids,
            scales,
            num_slots=1,
            slot_stride_bytes=4096,
            a_offset_bytes=0,
            b_offset_bytes=256,
            rank=8,
            intermediate=inter,
            plan=foreign_plan,
        )


@pytest.mark.skipif(
    not (torch.cuda.is_available() and get_sm_version(0) >= 120),
    reason="requires SM120+ GPU",
)
@pytest.mark.parametrize("b_layout", ["nr", "rn"])
def test_partial_tile_tails_and_sgmv_unaligned_4b_fallback(b_layout: str):
    """Exercise partial M/K/N tails and 4B-unaligned Stage 1 SGMV fallback."""
    torch.manual_seed(99)
    dev = torch.device("cuda:0")
    t, k_dim, n_dim, rank, num_slots = 135, 136, 72, 64, 3
    x_buf = torch.randn((t * k_dim + 4,), device=dev, dtype=torch.bfloat16) * 0.25
    x = x_buf[2 : 2 + t * k_dim].view(t, k_dim)
    assert x.data_ptr() % 16 != 0 and x.data_ptr() % 4 == 0
    a_buf = (
        torch.randn((num_slots * rank * k_dim + 4,), device=dev, dtype=torch.bfloat16)
        * 0.1
    )
    a_w = a_buf[2 : 2 + num_slots * rank * k_dim].view(num_slots, rank, k_dim)
    assert a_w.data_ptr() % 16 != 0 and a_w.data_ptr() % 4 == 0
    b_shape = (num_slots, n_dim, rank) if b_layout == "nr" else (num_slots, rank, n_dim)
    b_w = torch.randn(b_shape, device=dev, dtype=torch.bfloat16) * 0.1
    y_init = torch.randn((t, n_dim), device=dev, dtype=torch.bfloat16) * 0.5
    slot_ids = torch.randint(-1, num_slots, (t,), device=dev, dtype=torch.int32)
    scales = torch.rand((t,), device=dev, dtype=torch.float32) * 1.5
    scales[::19] = 0.0

    y = y_init.clone()
    lora_sgmv.lora_sgmv_add(x, a_w, b_w, y, slot_ids, scales, b_layout=b_layout)
    ref = _reference_lora_add(x, a_w, b_w, y_init, slot_ids, scales, b_layout=b_layout)
    torch.testing.assert_close(y, ref, atol=2.5e-2, rtol=2e-2)
    inactive = (slot_ids < 0) | (slot_ids >= num_slots) | (scales == 0.0)
    assert torch.equal(y[inactive], y_init[inactive])


@pytest.mark.skipif(
    not (torch.cuda.is_available() and get_sm_version(0) >= 120),
    reason="requires SM120+ GPU",
)
def test_zero_tokens_fast_return():
    dev = torch.device("cuda:0")
    x = torch.empty((0, 64), device=dev, dtype=torch.bfloat16)
    y = torch.empty((0, 64), device=dev, dtype=torch.bfloat16)
    a_w = torch.randn((2, 16, 64), device=dev, dtype=torch.bfloat16)
    b_w = torch.randn((2, 64, 16), device=dev, dtype=torch.bfloat16)
    slot_ids = torch.empty((0,), device=dev, dtype=torch.int32)
    scales = torch.empty((0,), device=dev, dtype=torch.float32)
    inter = torch.empty((0, 16), device=dev, dtype=torch.float32)
    pool = torch.zeros((2 * 8192,), device=dev, dtype=torch.uint8)

    assert lora_sgmv.lora_shrink_sm120(x, a_w, slot_ids, scales, out=inter) is inter
    assert (
        lora_sgmv.lora_expand_add_sm120(inter, b_w, y, slot_ids, scales, b_layout="nr")
        is y
    )
    assert lora_sgmv.lora_sgmv_add(x, a_w, b_w, y, slot_ids, scales, b_layout="nr") is y
    assert (
        lora_sgmv.lora_sgmv_add_slab(
            x,
            pool,
            y,
            slot_ids,
            scales,
            num_slots=2,
            slot_stride_bytes=8192,
            a_offset_bytes=0,
            b_offset_bytes=2048,
            rank=16,
            b_layout="rn",
        )
        is y
    )
