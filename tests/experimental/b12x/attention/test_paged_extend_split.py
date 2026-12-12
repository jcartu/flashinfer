"""Single-token and short-prefix extend: host plan, live schedule and reduction."""

from dataclasses import replace
import json
import math

import pytest
import torch

from b12x._lib.scratch import scratch_tensor
from b12x.attention import paged
from b12x.attention.paged import graph_replay
from b12x.attention.paged.planner import create_paged_plan
from b12x.attention.paged.reference import paged_attention_reference
from b12x.attention.paged.schedule import PrefillSchedule, schedule_nbytes


class _FakeDeviceCtx:
    multi_processor_count = 170


@pytest.fixture
def host(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: _FakeDeviceCtx())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (12, 0))


def _caps(rows, pages, *, device="cpu", batch=1, window=-1):
    geometry = dict(
        num_q_heads=8,
        num_kv_heads=2,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=128,
        kv_dtype=torch.bfloat16,
    )
    capacity = paged.extend_graph_capacity(
        device="cuda:0" if device == "cpu" else device,
        q_dtype=torch.bfloat16,
        batch=batch,
        total_q_capacity=rows,
        max_cache_page_count=pages,
        window_left=window,
        **geometry,
    )
    return paged.Caps(
        device=device,
        mode="extend",
        dtype=torch.bfloat16,
        **geometry,
        max_total_q=rows,
        max_batch=batch,
        max_page_table_width=pages,
        num_cache_pages=batch * pages,
        max_work_items=capacity.max_work_items,
        max_partial_rows=capacity.max_partial_rows,
        use_cuda_graph=True,
        copy_runtime_metadata=False,
    )


def _prepare(caps, lengths, caches, **kwargs):
    owner = paged.plan(caps)
    owner.prepare_graph_replay_state(
        page_table=torch.empty(
            (len(lengths), caps.max_page_table_width), dtype=torch.int32
        ),
        cache_seqlens=torch.tensor(caches, dtype=torch.int32),
        cu_seqlens_q=torch.tensor([0, *lengths], dtype=torch.int32).cumsum(
            0, dtype=torch.int32
        ),
        host_q_lengths=tuple(lengths),
        host_cache_lengths=tuple(caches),
        **kwargs,
    )
    return owner


def _live_schedule(monkeypatch, owner, lengths, caches):
    # Execute the actual two Triton metadata passes on host tensors.
    from triton.runtime.interpreter import InterpretedFunction, _patch_lang

    schedule = PrefillSchedule.from_scratch_plan(owner)
    nbytes = schedule_nbytes(owner.caps)
    backing = torch.empty(nbytes + 255, dtype=torch.uint8)
    storage = backing.narrow(0, -backing.data_ptr() % 256, nbytes)
    storage.fill_(0x5A)
    with monkeypatch.context() as patch:
        # zeros is a JIT device function; restore _patch_lang on exit because
        # InterpretedFunction.__call__ otherwise leaks interpreter builtins into
        # triton.language.core and breaks later CUDA Triton compilations.
        tl = graph_replay.tl
        interpreted_zeros = InterpretedFunction(tl.zeros.fn)

        def _safe_zeros(*args, **kwargs):
            scope = _patch_lang(interpreted_zeros.fn)
            try:
                return interpreted_zeros.rewrite()(*args, **kwargs)
            finally:
                scope.restore()

        patch.setattr(tl, "zeros", _safe_zeros)
        for kernel in (
            graph_replay.update_prefill_graph_compact_split_work_metadata_triton,
            graph_replay.update_prefill_graph_row_indptr_triton,
        ):
            patch.setattr(graph_replay, kernel.__name__, InterpretedFunction(kernel.fn))
        schedule.update(
            storage,
            torch.tensor(caches, dtype=torch.int32),
            torch.tensor([0, *lengths]).cumsum(0, dtype=torch.int32),
        )
    return schedule.bind(storage)


@pytest.mark.parametrize("rows", [1, 4, 16, 64])
@pytest.mark.parametrize("tokens", [1024, 16384, 65536, 131072])
def test_split_extend_matrix(host, monkeypatch, rows, tokens):
    caps = _caps(rows, tokens // 128)
    owner = _prepare(caps, [rows], [tokens])
    direct = _prepare(caps, [rows], [tokens], disable_split_kv=True).plan
    plan = owner.plan
    assert plan.mode == direct.mode == "extend"
    assert not direct.split_kv and direct.total_num_partial_rows == 0
    assert direct.kv_chunk_size == tokens
    assert plan.split_kv and plan.cta_tile_q == direct.cta_tile_q
    views = _live_schedule(monkeypatch, owner, [rows], [tokens]).views
    chunks = math.ceil(tokens / plan.kv_chunk_size)
    assert 1 < chunks <= caps.max_work_items
    assert views["kv_chunk_size_ptr"].item() == plan.kv_chunk_size
    assert views["total_num_rows_ptr"].item() == rows
    assert views["block_valid_mask"].tolist() == list(plan.block_valid_mask)
    work = plan.new_batch_size
    assert work == chunks * direct.new_batch_size
    for field in ("request_indices", "qo_tile_indices", "kv_tile_indices"):
        assert views[field][:work].tolist() == list(getattr(plan, field))
    assert (
        views["kv_tile_indices"][:work].tolist()
        == list(range(chunks)) * direct.new_batch_size
    )
    assert (
        views["merge_indptr"].tolist()
        == list(plan.merge_indptr)
        == [i * chunks for i in range(rows + 1)]
    )
    assert views["o_indptr"].tolist() == [0, rows * chunks]
    assert rows * chunks == plan.total_num_partial_rows <= caps.max_partial_rows
    if rows == 1:
        assert caps.max_partial_rows == min(caps.max_work_items, tokens // 128)
    layout = owner.layout
    (spec,) = owner.scratch_specs()
    assert (
        spec.nbytes
        == layout.tmp_lse_offset_bytes + 4 * caps.max_partial_rows * caps.num_q_heads
    )
    assert (
        layout.tmp_output_offset_bytes
        + caps.max_partial_rows * caps.num_q_heads * 128 * 2
        <= layout.tmp_lse_offset_bytes
    )
    # A small numerical projection keeps even the longest CPU gold bounded.
    # Compare per-chunk FP64 base-2 merging with independent dense FP32 GQA.
    gen = torch.Generator().manual_seed(79)
    q = torch.randn(rows, 2, 6, generator=gen)[..., ::2]
    k, v = torch.randn(2, tokens // 128, 128, 1, 3, generator=gen)
    table = torch.randperm(tokens // 128, generator=gen)[None]
    gold, gold_lse = paged_attention_reference(
        q,
        k,
        v,
        table,
        torch.tensor([tokens]),
        torch.tensor([0, rows]),
        query_block_size=8,
    )
    keys, values = [x[table[0]].reshape(tokens, 3).double() for x in (k, v)]
    partials, logs = [], []
    for start in range(0, tokens, views["kv_chunk_size_ptr"].item()):
        end = min(tokens, start + plan.kv_chunk_size)
        logits = q.double() @ keys[start:end].T / math.sqrt(3)
        limit = tokens - rows + torch.arange(rows)
        logits.masked_fill_(torch.arange(start, end) > limit[:, None, None], -torch.inf)
        logs.append(logits.logsumexp(-1) / math.log(2))
        partials.append(logits.softmax(-1) @ values[start:end])
    logs = torch.stack(logs)
    weights = torch.exp2(logs - logs.amax(0))
    merged = (torch.stack(partials) * weights[..., None]).sum(0) / weights.sum(0)[
        ..., None
    ]
    lse = (logs.amax(0) + weights.sum(0).log2()) * math.log(2)
    torch.testing.assert_close(merged.float(), gold, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(lse.float(), gold_lse, atol=2e-6, rtol=1e-6)


def test_ragged_window_and_partial_provenance(host, monkeypatch):
    caps = replace(_caps(17, 513, batch=3, window=511), max_partial_rows=34)
    owner = _prepare(caps, [1, 1, 15], [65537] * 3, window_left=511)
    binding = _live_schedule(monkeypatch, owner, [3, 0, 14], [65537, 0, 0])
    views = binding.views
    start = (65537 - 3 - 511) // 128
    assert views["kv_window_start_tokens"].tolist() == [start * 128, 0, 0]
    chunks = math.ceil((65537 - start * 128) / views["kv_chunk_size_ptr"].item())
    assert views["merge_indptr"].tolist() == [0, chunks, 2 * chunks] + [3 * chunks] * 15
    assert views["o_indptr"].tolist() == [0] + [3 * chunks] * 3
    other = _prepare(
        replace(caps, max_partial_rows=35), [1, 1, 15], [65537] * 3, window_left=511
    )
    with pytest.raises(ValueError, match="geometry"):
        binding.install(other, other)
    for size in (0, 1, 16):
        bounded = _prepare(replace(caps, max_partial_rows=size), [1] * 3, [65537] * 3)
        assert not bounded.plan.split_kv


def test_direct_override_and_bounds(host):
    caps = _caps(1, 1024)
    owner = _prepare(caps, [1], [131072])
    args = (
        owner._plan_q,
        owner._plan_k_cache,
        owner._plan_v_cache,
        torch.empty(1, 1024),
        torch.empty(1),
        torch.empty(2),
    )
    kwargs = dict(mode="extend", host_q_lengths=(1,), host_cache_lengths=(131072,))
    assert not create_paged_plan(*args, **kwargs, force_split_kv=False).split_kv
    assert not _prepare(replace(caps, max_partial_rows=1), [1], [131072]).plan.split_kv
    with pytest.raises(ValueError, match="int32"):
        create_paged_plan(*args, **kwargs, fixed_split_size=1 << 24)
    for field in ("max_total_q", "max_batch", "max_page_table_width"):
        with pytest.raises(ValueError, match="positive"):
            replace(caps, **{field: 0})
    for field in ("max_work_items", "max_partial_rows"):
        with pytest.raises(ValueError, match="int32"):
            replace(caps, **{field: 1 << 31})
    with pytest.raises(ValueError, match="int32"):
        _caps(1, 1 << 24)
    with pytest.raises(ValueError, match="int32"):
        _caps(1 << 28, 8)
    (spec,) = owner.scratch_specs()
    storage = torch.empty(spec.nbytes + 1, dtype=torch.uint8)
    with pytest.raises(ValueError, match="aligned"):
        scratch_tensor(storage[1:], (spec,), owner="extend")
    with pytest.raises(ValueError, match="requires"):
        scratch_tensor(storage[:-2], (spec,), owner="extend")


def test_memory_requirements_pre_kv_pool_and_split_flags(host, monkeypatch):
    import numpy as np
    from b12x.attention.paged import _preparation
    from b12x.attention.paged.api import memory_requirements
    from b12x.preparation import DetectedDevice, DeviceIdentity

    target = DetectedDevice(
        0,
        DeviceIdentity(
            vendor="nvidia",
            compute_capability=(12, 0),
            sm_count=170,
            product_name="SM120",
        ),
    )
    monkeypatch.setattr(_preparation, "detect_device", lambda _device=None: target)

    caps = _caps(1, 1024, device="cuda:0")
    split_mem = memory_requirements(caps, invocation={"window_left": 511})
    direct_mem = memory_requirements(
        caps, invocation={"window_left": 511, "disable_split_kv": True}
    )
    assert direct_mem.scratch[0].nbytes < split_mem.scratch[0].nbytes

    # Pre-KV-pool sizing works with explicit force_split_kv=None and restored caps.config.
    for invocation in (
        {"window_left": 511, "disable_split_kv": True, "force_split_kv": None},
        {"window_left": 511, "force_split_kv": False},
        {"window_left": 511, "force_split_kv": 0},
        {"window_left": 511, "force_split_kv": np.bool_(False)},
    ):
        assert (
            memory_requirements(caps, invocation=invocation).scratch
            == direct_mem.scratch
        )
    resolved_caps, resolved_inv = _preparation._resolve_caps_and_invocation(caps, {})
    default_cfg = _preparation.TUNING.configure(
        _preparation._query_from_caps(resolved_caps, resolved_inv),
        device=target.identity,
    ).default
    restored_caps = _preparation._restore_caps(
        _preparation._caps_payload(caps), default_cfg, 0
    )
    assert restored_caps.config is not None
    assert (
        memory_requirements(restored_caps, invocation={}).scratch == split_mem.scratch
    )

    owner = _prepare(_caps(1, 1024), [1], [131072])
    args = (
        owner._plan_q,
        owner._plan_k_cache,
        owner._plan_v_cache,
        torch.empty(1, 1024),
        torch.empty(1),
        torch.empty(2),
    )
    kwargs = dict(mode="extend", host_q_lengths=(1,), host_cache_lengths=(131072,))
    for truthy in (True, 1, np.bool_(True)):
        with pytest.raises(ValueError, match="cannot both force and disable"):
            memory_requirements(
                caps, invocation={"disable_split_kv": True, "force_split_kv": truthy}
            )
        with pytest.raises(ValueError, match="cannot both force and disable"):
            create_paged_plan(
                *args, **kwargs, disable_split_kv=True, force_split_kv=truthy
            )
    for falsy in (False, 0, np.bool_(False)):
        assert not create_paged_plan(*args, **kwargs, force_split_kv=falsy).split_kv
    with pytest.raises(ValueError, match=r"disabled.*force_split_kv=False"):
        create_paged_plan(*args, **kwargs, force_split_kv=False, fixed_split_size=1)

    # Tiny-wave GQA where total_num_qo_tiles < wave_work_items < 2 * tiles_per_q.
    class _SingleSmCtx:
        multi_processor_count = 1

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: _SingleSmCtx())
    tiny = paged.extend_graph_capacity(
        device="cuda:0",
        q_dtype=torch.bfloat16,
        kv_dtype=torch.bfloat16,
        batch=1,
        total_q_capacity=1,
        num_q_heads=32,
        num_kv_heads=1,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=128,
        max_cache_page_count=8,
        graph_ctas_per_sm=3,
    )
    assert not tiny.split_kv and tiny.max_partial_rows == 0


def test_masked_and_empty_reference():
    cache = torch.ones(1, 128, 1, 3)
    for rows in (0, 3):
        q = torch.zeros(rows, 2, 6)[..., ::2]
        out, lse = paged_attention_reference(
            q,
            cache,
            cache,
            torch.tensor([[0]]),
            torch.tensor([1]),
            torch.tensor([0, rows]),
            attention_sink_bias=torch.tensor([torch.inf, -torch.inf]),
        )
        assert out.shape == q.shape and lse.shape == q.shape[:2]
        assert not out[:-1].any() and not out[:, 0].any()
        assert lse[:, 0].isposinf().all() and lse[:-1, 1].isneginf().all()
        if rows:
            assert out[-1, 1].eq(1).all() and lse[-1, 1] == 0


@pytest.mark.parametrize("mode", ["cold", "warm"])
def test_benchmark_manifest(capsys, mode):
    from benchmarks.experimental.b12x.benchmark_paged_extend_split import main

    main(["--dry-run", "--cache-mode", mode])
    report = json.loads(capsys.readouterr().out)
    assert report["num_splits"] == [1, "auto"]
    assert (
        report["sweep_bytes"] >= 128 << 20
        if mode == "cold"
        else report["sweep_bytes"] == 0
    )
    assert report["cases"] == [
        dict(q_len=q, kv_len=kv)
        for q in (1, 4, 16, 64)
        for kv in (1024, 16384, 65536, 131072)
    ]


def test_singleton_row_lse_leading_dim_and_interpreter_hygiene(host, monkeypatch):
    """Single-row LSE (H, 1) keeps dim 1 leading, and _live_schedule leaks no tl state."""
    import cutlass
    import triton.language as tl
    import triton.language.core as tl_core
    import triton.language.standard as tl_std
    from torch._subclasses.fake_tensor import FakeTensorMode
    from b12x._lib.compile_plan import compile_only_launches
    from b12x.attention.paged._forward import _leading_dim, _to_kernel_tensor

    lse_one = torch.empty((32, 1), dtype=torch.float32)
    lse_four = torch.empty((32, 4), dtype=torch.float32)
    assert _leading_dim(lse_one) == 1
    assert _leading_dim(lse_four) == 1
    assert _leading_dim(torch.empty((4, 32), dtype=torch.float32).transpose(0, 1)) == 0

    real_one = _to_kernel_tensor(lse_one, cutlass.Float32)
    real_four = _to_kernel_tensor(lse_four, cutlass.Float32)
    assert real_one.dynamic_shapes_mask == real_four.dynamic_shapes_mask
    assert real_one.dynamic_strides_mask == real_four.dynamic_strides_mask
    assert real_one.dynamic_strides_mask == (True, False)

    fake_mode = FakeTensorMode()
    with fake_mode, compile_only_launches():
        fake_one = _to_kernel_tensor(
            torch.empty((32, 1), dtype=torch.float32), cutlass.Float32
        )
        fake_four = _to_kernel_tensor(
            torch.empty((32, 4), dtype=torch.float32), cutlass.Float32
        )
    assert fake_one.stride[1] == 1 and fake_four.stride[1] == 1
    assert fake_one.stride[0] != 1 and fake_four.stride[0] != 1

    before = {
        name: dict(vars(module))
        for name, module in (("tl", tl), ("core", tl_core), ("std", tl_std))
    }
    caps = _caps(1, 8)
    owner = _prepare(caps, [1], [1024])
    _live_schedule(monkeypatch, owner, [1], [1024])
    for name, module in (("tl", tl), ("core", tl_core), ("std", tl_std)):
        current = vars(module)
        leaked = [k for k, v in before[name].items() if current.get(k) is not v]
        assert not leaked, f"Triton interpreter leaked {name} attributes: {leaked[:5]}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("rows,tokens,window", [(1, 131072, -1), (17, 65537, 511)])
def test_prepared_extend_replay(tmp_path, rows, tokens, window):
    from b12x.preparation import PreparationSession, PreparedCall
    from b12x.testing.reference.helpers import require_b12x

    require_b12x()
    device = torch.device("cuda")
    pages = math.ceil(tokens / 128)
    caps = _caps(rows, pages, device=device, window=window)
    q = torch.randn(rows, 8, 128, device=device, dtype=torch.bfloat16)
    k, v = torch.randn(2, pages, 128, 2, 128, device=device, dtype=q.dtype)
    table = torch.randperm(pages, device=device, dtype=torch.int32)[None]
    cache = torch.tensor([tokens], dtype=torch.int32, device=device)
    cu = torch.tensor([0, rows], dtype=torch.int32, device=device)
    # A two-byte offset forces the scalar merge, not an aligned fake pointer.
    output = torch.empty(q.numel() + 1, dtype=q.dtype, device=device)[1:].view_as(q)
    args = dict(
        q=q,
        k_cache=k,
        v_cache=v,
        page_table=table,
        cache_seqlens=cache,
        cu_seqlens_q=cu,
        output=output,
    )
    plan = paged.plan(
        caps,
        invocation=dict(
            paged.invocation_from_tensors(caps, **args), window_left=window
        ),
    )

    def prepare(state):
        (spec,) = state.scratch_plan.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        binding = state.bind(scratch=scratch, window_left=window, **args)
        return PreparedCall(run=lambda: state.run(binding), owners=(binding, scratch))

    with PreparationSession(
        device=device, autotune=False, compile_workers=0, cache_dir=str(tmp_path)
    ) as session:
        session.prepare((plan.request(name="extend", prepare_call=prepare),))
        session.freeze()
        assert plan.prepared.state.scratch_plan.plan.split_kv
        (spec,) = plan.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph):
                binding = paged.bind(plan, scratch=scratch, window_left=window, **args)
                out, lse = paged.run(binding=binding)
            for live_rows, length in (
                (rows, tokens),
                (1, 129),
                (1, 128),
                (1, 0),
                (rows, tokens - 1),
            ):
                q.normal_()
                v.neg_()
                table.copy_(table.roll(1, 1))
                cache.fill_(length)
                cu[1] = live_rows
                scratch.fill_(0x5A)
                output.fill_(torch.nan)
                graph.replay()
                gold, gold_lse = paged_attention_reference(
                    q[:live_rows], k, v, table, cache, cu, window_left=window
                )
                torch.testing.assert_close(out[:live_rows], gold, atol=0.02, rtol=0.02)
                torch.testing.assert_close(
                    lse[:live_rows] * math.log(2), gold_lse, atol=2e-3, rtol=2e-3
                )
                assert out[live_rows:].isnan().all()
        finally:
            graph.reset()
