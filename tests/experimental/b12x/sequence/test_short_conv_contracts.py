"""CPU and CUDA contract, bounds, cache-key, and device-scoping tests for short_conv."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from b12x.preparation import PreparationSession, PreparedCall
from b12x.sequence import short_conv
from b12x.sequence.short_conv import _preparation as prep
from b12x.sequence.short_conv._tuning import OPERANDS, ShortConvConfig, ShortConvQuery

from ..conftest import require_b12x


def _cpu_tensors(
    *,
    channels: int = 32,
    kernel_size: int = 4,
    dilation: int = 1,
    max_tokens: int = 4,
    max_seqs: int = 2,
    max_state_slots: int = 4,
    max_speculative_tokens: int = 0,
    weight_dtype: torch.dtype = torch.bfloat16,
    bias_dtype: torch.dtype | None = None,
    device: torch.device | str = "cpu",
):
    state_length = dilation * (kernel_size - 1)
    state_capacity = state_length + max_speculative_tokens
    return {
        "x": torch.zeros((max_tokens, channels), dtype=torch.bfloat16, device=device),
        "conv_weight": torch.ones(
            (channels, kernel_size), dtype=weight_dtype, device=device
        ),
        "query_start_loc": torch.zeros(max_seqs + 1, dtype=torch.int32, device=device),
        "state_slot_ids": torch.zeros(max_seqs, dtype=torch.int64, device=device),
        "state_is_fresh": torch.zeros(max_seqs, dtype=torch.bool, device=device),
        "num_accepted_tokens": torch.ones(max_seqs, dtype=torch.int32, device=device),
        "request_is_prefill": torch.zeros(max_seqs, dtype=torch.bool, device=device),
        "num_seqs": torch.ones((1,), dtype=torch.int32, device=device),
        "num_tokens": torch.ones((1,), dtype=torch.int32, device=device),
        "conv_state": torch.zeros(
            (max_state_slots, channels, state_capacity),
            dtype=torch.bfloat16,
            device=device,
        ),
        "out": torch.zeros((max_tokens, channels), dtype=torch.bfloat16, device=device),
        "gathered_state": torch.zeros(
            (max_seqs, channels, state_length), dtype=torch.bfloat16, device=device
        ),
        "request_ids": torch.zeros(max_tokens, dtype=torch.int32, device=device),
        "conv_bias": None
        if bias_dtype is None
        else torch.zeros(channels, dtype=bias_dtype, device=device),
    }


def test_speculative_decode_rejects_grid_x_overflow_max_seqs():
    with pytest.raises(ValueError, match="grid.x"):
        ShortConvQuery(
            mode="decode",
            channels=32,
            kernel_size=2,
            dilation=1,
            max_tokens=2,
            max_seqs=2**31 - 1,
            max_state_slots=2,
            max_speculative_tokens=1,
        )


def test_cute_compile_key_covers_all_alignments_and_max_state_slots(monkeypatch):
    assert prep._CUTE_SPEC_VERSION == 4

    base_align = tuple(4 if name in prep.SCALAR_COUNTS else 16 for name in OPERANDS)
    x_idx = OPERANDS.index("x")
    out_idx = OPERANDS.index("out")

    q_base = ShortConvQuery(
        mode="decode",
        channels=64,
        kernel_size=4,
        dilation=1,
        max_tokens=4,
        max_seqs=1,
        max_state_slots=8,
        max_speculative_tokens=3,
        input_alignments=base_align,
    )
    unaligned_x = list(base_align)
    unaligned_x[x_idx] = 2
    q_x2 = replace(q_base, input_alignments=tuple(unaligned_x))

    unaligned_out = list(base_align)
    unaligned_out[out_idx] = 2
    q_out2 = replace(q_base, input_alignments=tuple(unaligned_out))

    q_slots = replace(q_base, max_state_slots=16)

    # Absent bias must inherit x's alignment (2), never hardcode 16.
    specs_x2 = dict((name, align) for name, _, align in prep._cute_spec_ptr_specs(q_x2))
    assert specs_x2["x"] == 2
    assert specs_x2["conv_bias"] == 2

    captured = []

    @contextmanager
    def _noop_device(_ord):
        yield

    monkeypatch.setattr(torch.cuda, "device", _noop_device)
    monkeypatch.setattr(prep, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(
        prep,
        "make_ptr",
        lambda dt, addr, space, assumed_align=1: (dt, addr, assumed_align),
    )

    def _fake_compile(kernel, *args, compile_spec):
        captured.append((kernel.max_state_slots, compile_spec))
        return compile_spec

    monkeypatch.setattr(prep, "b12x_compile", _fake_compile)
    cfg = ShortConvConfig(backend="cute", block_c=32, token_block=1, num_warps=0)
    compile_fn = prep.compile_pipeline.__wrapped__

    for query in (q_base, q_x2, q_out2, q_slots):
        compile_fn(prep._compile_query_payload(query), cfg.to_dict(), 0)

    keys = [spec.hash_key for _, spec in captured]
    json_keys = [spec.json_key for _, spec in captured]
    assert len(set(keys)) == 4
    assert len(set(json_keys)) == 4
    assert [slots for slots, _ in captured] == [8, 8, 8, 16]
    assert all(spec.version == 4 for _, spec in captured)


def test_plan_materialize_scopes_cuda_device_and_rejects_missing_ordinal(monkeypatch):
    plan = short_conv.plan(
        short_conv.Caps(
            device="cuda:0",
            mode="decode",
            channels=64,
            kernel_size=4,
            max_tokens=4,
            max_seqs=1,
            max_state_slots=2,
            max_speculative_tokens=3,
        )
    )
    cfg = ShortConvConfig(backend="triton", block_c=64, token_block=1, num_warps=2)

    with pytest.raises(ValueError, match="CUDA device"):
        plan._materialize(SimpleNamespace(config=cfg), SimpleNamespace(ordinal=None))

    events = []

    @contextmanager
    def _track_device(dev):
        events.append(("enter", dev))
        try:
            yield
        finally:
            events.append(("exit", dev))

    monkeypatch.setattr(torch.cuda, "device", _track_device)
    monkeypatch.setattr(
        prep,
        "compile_pipeline",
        lambda payload, cfg_payload, ordinal: (
            events.append(("compile", ordinal)),
            ("prog0",),
        )[1],
    )
    monkeypatch.setattr(
        prep,
        "load_programs",
        lambda programs: events.append(("load", programs)),
    )

    state = plan._materialize(SimpleNamespace(config=cfg), SimpleNamespace(ordinal=1))
    assert state.device == torch.device("cuda", 1)
    assert events == [
        ("enter", torch.device("cuda", 1)),
        ("compile", 1),
        ("load", ("prog0",)),
        ("exit", torch.device("cuda", 1)),
    ]


def test_run_tensors_enforces_metadata_and_alias_contract_on_cpu(monkeypatch):
    tensors = _cpu_tensors(channels=32, kernel_size=4, max_tokens=4, max_seqs=2)
    query = ShortConvQuery(
        mode="prefill",
        channels=32,
        kernel_size=4,
        dilation=1,
        max_tokens=4,
        max_seqs=2,
        max_state_slots=4,
        max_speculative_tokens=0,
        **prep.invocation_from_tensors(**tensors),
    )

    class _NoopLauncher:
        def __getitem__(self, _grid):
            return lambda *args: None

    state = prep.PreparedShortConv(
        query,
        torch.device("cpu"),
        tuple(_NoopLauncher() for _ in range(4)),
        config=ShortConvConfig(
            backend="triton", block_c=32, token_block=1, num_warps=1
        ),
    )

    @contextmanager
    def _noop_device(_dev):
        yield

    monkeypatch.setattr(torch.cuda, "device", _noop_device)
    state.run_tensors(*(tensors[name] for name in OPERANDS))

    # Aliased out == x must be rejected before launch.
    bad_alias = {**tensors, "out": tensors["x"]}
    with pytest.raises(ValueError, match="overlap"):
        state.run_tensors(*(bad_alias[name] for name in OPERANDS))

    # Short out tensor must be rejected.
    bad_short = {**tensors, "out": torch.zeros((3, 32), dtype=torch.bfloat16)}
    with pytest.raises(ValueError, match="shape"):
        state.run_tensors(*(bad_short[name] for name in OPERANDS))

    # Wrong weight dtype must be rejected.
    bad_dtype = {
        **tensors,
        "conv_weight": torch.ones((32, 4), dtype=torch.float32),
    }
    with pytest.raises(TypeError, match="dtype"):
        state.run_tensors(*(bad_dtype[name] for name in OPERANDS))

    # Non-contiguous out must be rejected.
    bad_noncontig = {
        **tensors,
        "out": torch.zeros((4, 64), dtype=torch.bfloat16)[:, :32],
    }
    with pytest.raises(ValueError, match="contiguous"):
        state.run_tensors(*(bad_noncontig[name] for name in OPERANDS))

    # Overlapping scratch views must be rejected.
    raw = torch.zeros(4096, dtype=torch.uint8)
    bad_scratch = {
        **tensors,
        "gathered_state": raw[: 2 * 32 * 3 * 2].view(torch.bfloat16).view(2, 32, 3),
        "request_ids": raw[: 4 * 4].view(torch.int32),
    }
    with pytest.raises(ValueError, match="overlap"):
        state.run_tensors(*(bad_scratch[name] for name in OPERANDS))

    # Undeclared conv_bias must be rejected.
    bad_bias = {**tensors, "conv_bias": torch.zeros(32, dtype=torch.bfloat16)}
    with pytest.raises(ValueError, match="bias"):
        state.run_tensors(*(bad_bias[name] for name in OPERANDS))


def test_pipeline_fake_validates_static_metadata_under_fake_tensor_mode():
    plan = short_conv.plan(
        short_conv.Caps(
            device="cuda:0",
            mode="prefill",
            channels=32,
            kernel_size=4,
            dilation=1,
            max_tokens=4,
            max_seqs=2,
            max_state_slots=4,
            max_speculative_tokens=0,
        )
    )
    assert plan._prepared is None

    with FakeTensorMode():
        fake_t = _cpu_tensors(
            channels=32, kernel_size=4, max_tokens=4, max_seqs=2, device="cuda:0"
        )
        torch.ops.b12x.short_conv(
            *(fake_t[name] for name in OPERANDS),
            plan.handle,
        )
        # Tracing an unprepared plan must stay pure-metadata without triggering lazy prep.
        assert plan._prepared is None

        short_out = {
            **fake_t,
            "out": torch.zeros((3, 32), dtype=torch.bfloat16, device="cuda:0"),
        }
        with pytest.raises(ValueError, match="shape"):
            torch.ops.b12x.short_conv(
                *(short_out[name] for name in OPERANDS),
                plan.handle,
            )

        wrong_w = {
            **fake_t,
            "conv_weight": torch.ones((32, 4), dtype=torch.float32, device="cuda:0"),
        }
        with pytest.raises(TypeError, match="dtype"):
            torch.ops.b12x.short_conv(
                *(wrong_w[name] for name in OPERANDS),
                plan.handle,
            )

        # Wrong-device and CPU fake tensors must be rejected against a cuda:0 plan.
        cpu_fake = _cpu_tensors(
            channels=32, kernel_size=4, max_tokens=4, max_seqs=2, device="cpu"
        )
        with pytest.raises(ValueError, match="cuda:0, got cpu"):
            torch.ops.b12x.short_conv(
                *(cpu_fake[name] for name in OPERANDS),
                plan.handle,
            )

        wrong_cuda = _cpu_tensors(
            channels=32, kernel_size=4, max_tokens=4, max_seqs=2, device="cuda:1"
        )
        with pytest.raises(ValueError, match="cuda:0, got cuda:1"):
            torch.ops.b12x.short_conv(
                *(wrong_cuda[name] for name in OPERANDS),
                plan.handle,
            )

    # All-Meta tensors must trace cleanly without lazy preparation and reject mixed devices.
    meta_t = {
        name: (t.to("meta") if isinstance(t, torch.Tensor) else None)
        for name, t in _cpu_tensors(
            channels=32, kernel_size=4, max_tokens=4, max_seqs=2
        ).items()
    }
    torch.ops.b12x.short_conv(
        *(meta_t[name] for name in OPERANDS),
        plan.handle,
    )
    assert plan._prepared is None

    mixed_meta = {**meta_t, "out": torch.zeros((4, 32), dtype=torch.bfloat16)}
    with pytest.raises(ValueError, match="meta"):
        torch.ops.b12x.short_conv(
            *(mixed_meta[name] for name in OPERANDS),
            plan.handle,
        )

    # Released prepared plans must still fail closed.
    object.__setattr__(plan, "_prepared", SimpleNamespace(closed=True))
    with pytest.raises(RuntimeError, match="released"):
        torch.ops.b12x.short_conv(
            *(meta_t[name] for name in OPERANDS),
            plan.handle,
        )


@contextmanager
def _prepare_cuda_case(
    *,
    mode: str,
    channels: int = 64,
    kernel_size: int = 4,
    dilation: int = 1,
    max_tokens: int = 6,
    max_seqs: int = 2,
    max_state_slots: int = 4,
    max_speculative_tokens: int = 0,
    override: ShortConvConfig | None = None,
    x: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
    conv_state: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    conv_bias: torch.Tensor | None = None,
):
    device = require_b12x()
    state_length = dilation * (kernel_size - 1)
    state_capacity = state_length + max_speculative_tokens
    x = (
        torch.zeros((max_tokens, channels), dtype=torch.bfloat16, device=device)
        if x is None
        else x
    )
    conv_weight = torch.ones(
        (channels, kernel_size), dtype=torch.bfloat16, device=device
    )
    query_start_loc = (
        torch.zeros(max_seqs + 1, dtype=torch.int32, device=device)
        if query_start_loc is None
        else query_start_loc
    )
    state_slot_ids = torch.full((max_seqs,), -1, dtype=torch.int64, device=device)
    state_is_fresh = torch.zeros(max_seqs, dtype=torch.bool, device=device)
    num_accepted_tokens = torch.ones(max_seqs, dtype=torch.int32, device=device)
    request_is_prefill = (
        torch.zeros(max_seqs, dtype=torch.bool, device=device)
        if mode == "mixed"
        else None
    )
    num_seqs = torch.tensor([1], dtype=torch.int32, device=device)
    num_tokens = torch.tensor([1], dtype=torch.int32, device=device)
    conv_state = (
        torch.zeros(
            (max_state_slots, channels, state_capacity),
            dtype=torch.bfloat16,
            device=device,
        )
        if conv_state is None
        else conv_state
    )
    out = (
        torch.zeros((max_tokens, channels), dtype=torch.bfloat16, device=device)
        if out is None
        else out
    )

    caps = short_conv.Caps(
        device=device,
        mode=mode,
        channels=channels,
        kernel_size=kernel_size,
        dilation=dilation,
        max_tokens=max_tokens,
        max_seqs=max_seqs,
        max_state_slots=max_state_slots,
        max_speculative_tokens=max_speculative_tokens,
    )
    args = dict(
        x=x,
        conv_weight=conv_weight,
        query_start_loc=query_start_loc,
        state_slot_ids=state_slot_ids,
        state_is_fresh=state_is_fresh,
        num_accepted_tokens=num_accepted_tokens,
        request_is_prefill=request_is_prefill,
        num_seqs=num_seqs,
        num_tokens=num_tokens,
        conv_state=conv_state,
        out=out,
        conv_bias=conv_bias,
    )
    inv = short_conv.invocation_from_tensors(**args)
    plan = short_conv.plan(caps, invocation=inv, override=override)
    box = []

    def prepare_call(state):
        scratch = {
            s.name: torch.empty(s.shape, dtype=s.dtype, device=s.device)
            for s in plan.scratch_specs()
        }
        binding = state.bind(plan=plan, scratch=scratch, **args)
        box.append(binding)
        return PreparedCall(run=lambda: state.run(binding), output=binding.out)

    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:
        session.prepare((plan.request(name="short_conv", prepare_call=prepare_call),))
        session.freeze()
        yield box[0]


def test_mixed_zero_accepted_matches_plain_decode_on_cuda():
    with _prepare_cuda_case(
        mode="decode", channels=64, kernel_size=4, max_tokens=2, max_seqs=1
    ) as b_dec:
        b_dec.conv_state[0, :, 0] = 1.0
        b_dec.conv_state[0, :, 1] = 2.0
        b_dec.conv_state[0, :, 2] = 3.0
        b_dec.x[0].fill_(4.0)
        b_dec.query_start_loc.copy_(torch.tensor([0, 1], dtype=torch.int32))
        b_dec.state_slot_ids.copy_(torch.tensor([0], dtype=torch.int64))
        b_dec.state_is_fresh.fill_(False)
        b_dec.num_accepted_tokens.fill_(0)
        b_dec.num_seqs.fill_(1)
        b_dec.num_tokens.fill_(1)
        out_dec = short_conv.run(b_dec).clone()
        state_dec = b_dec.conv_state[0].clone()

    with _prepare_cuda_case(
        mode="mixed", channels=64, kernel_size=4, max_tokens=2, max_seqs=1
    ) as b_mix:
        b_mix.conv_state[0, :, 0] = 1.0
        b_mix.conv_state[0, :, 1] = 2.0
        b_mix.conv_state[0, :, 2] = 3.0
        b_mix.x[0].fill_(4.0)
        b_mix.query_start_loc.copy_(torch.tensor([0, 1], dtype=torch.int32))
        b_mix.state_slot_ids.copy_(torch.tensor([0], dtype=torch.int64))
        b_mix.state_is_fresh.fill_(False)
        b_mix.num_accepted_tokens.fill_(0)
        b_mix.request_is_prefill.fill_(False)
        b_mix.num_seqs.fill_(1)
        b_mix.num_tokens.fill_(1)
        out_mix = short_conv.run(b_mix).clone()
        state_mix = b_mix.conv_state[0].clone()

    assert torch.equal(out_dec, out_mix)
    assert torch.equal(state_dec, state_mix)


@pytest.mark.parametrize(
    "override",
    [
        ShortConvConfig(backend="cute", block_c=32, token_block=1, num_warps=0),
        ShortConvConfig(backend="triton", block_c=64, token_block=1, num_warps=2),
    ],
)
def test_speculative_nonpositive_accepted_clamps_to_zero_rollback_on_cuda(override):
    results = []
    for acc_val in (1, 0, -(2**31)):
        with _prepare_cuda_case(
            mode="decode",
            channels=64,
            kernel_size=4,
            max_tokens=4,
            max_seqs=1,
            max_state_slots=2,
            max_speculative_tokens=2,
            override=override,
        ) as b:
            b.conv_state[0, :, 0] = 1.0
            b.conv_state[0, :, 1] = 2.0
            b.conv_state[0, :, 2] = 3.0
            b.conv_state[0, :, 3] = 9.0
            b.conv_state[0, :, 4] = 11.0
            b.x[0].fill_(4.0)
            b.x[1].fill_(5.0)
            b.query_start_loc.copy_(torch.tensor([0, 2], dtype=torch.int32))
            b.state_slot_ids.copy_(torch.tensor([0], dtype=torch.int64))
            b.state_is_fresh.fill_(False)
            b.num_accepted_tokens.fill_(acc_val)
            b.num_seqs.fill_(1)
            b.num_tokens.fill_(2)
            out = short_conv.run(b).clone()
            results.append((out, b.conv_state[0].clone()))

    ref_out, ref_state = results[0]
    for out, state in results[1:]:
        assert torch.equal(out, ref_out)
        assert torch.equal(state, ref_state)


def test_unaligned_x_without_bias_runs_on_cute_backend_on_cuda():
    device = require_b12x()
    channels = 100
    max_tokens = 4
    # Row 1 starts at 200 bytes (8-byte aligned, not 16-byte aligned).
    x_buf = torch.randn((max_tokens + 1, channels), dtype=torch.bfloat16, device=device)
    x_unaligned = x_buf[1 : 1 + max_tokens]
    assert x_unaligned.data_ptr() % 16 != 0
    x_aligned = x_unaligned.clone()
    assert x_aligned.data_ptr() % 16 == 0

    cute_cfg = ShortConvConfig(backend="cute", block_c=32, token_block=1, num_warps=0)
    with _prepare_cuda_case(
        mode="decode",
        channels=channels,
        kernel_size=4,
        max_tokens=max_tokens,
        max_seqs=1,
        max_state_slots=2,
        max_speculative_tokens=3,
        override=cute_cfg,
        x=x_unaligned,
        conv_bias=None,
    ) as b_u:
        b_u.query_start_loc.copy_(torch.tensor([0, 4], dtype=torch.int32))
        b_u.state_slot_ids.copy_(torch.tensor([0], dtype=torch.int64))
        b_u.state_is_fresh.fill_(True)
        b_u.num_accepted_tokens.fill_(1)
        b_u.num_seqs.fill_(1)
        b_u.num_tokens.fill_(4)
        out_u = short_conv.run(b_u).clone()
        state_u = b_u.conv_state.clone()

    with _prepare_cuda_case(
        mode="decode",
        channels=channels,
        kernel_size=4,
        max_tokens=max_tokens,
        max_seqs=1,
        max_state_slots=2,
        max_speculative_tokens=3,
        override=cute_cfg,
        x=x_aligned,
        conv_bias=None,
    ) as b_a:
        b_a.query_start_loc.copy_(torch.tensor([0, 4], dtype=torch.int32))
        b_a.state_slot_ids.copy_(torch.tensor([0], dtype=torch.int64))
        b_a.state_is_fresh.fill_(True)
        b_a.num_accepted_tokens.fill_(1)
        b_a.num_seqs.fill_(1)
        b_a.num_tokens.fill_(4)
        out_a = short_conv.run(b_a).clone()
        state_a = b_a.conv_state.clone()

    assert torch.equal(out_u, out_a)
    assert torch.equal(state_u, state_a)


@pytest.mark.parametrize(
    "mode,spec,override",
    [
        ("decode", 0, None),
        (
            "decode",
            2,
            ShortConvConfig(backend="cute", block_c=32, token_block=1, num_warps=0),
        ),
        (
            "decode",
            2,
            ShortConvConfig(backend="triton", block_c=64, token_block=1, num_warps=2),
        ),
        (
            "prefill",
            0,
            ShortConvConfig(backend="triton", block_c=64, token_block=4, num_warps=2),
        ),
        (
            "mixed",
            2,
            ShortConvConfig(backend="triton", block_c=64, token_block=1, num_warps=2),
        ),
    ],
)
def test_out_of_range_slot_ids_preserve_canary_pool_on_cuda(mode, spec, override):
    device = require_b12x()
    channels = 64
    max_state_slots = 2
    state_cap = 3 + spec
    backing = torch.full(
        (max_state_slots + 2, channels, state_cap),
        7.0,
        dtype=torch.bfloat16,
        device=device,
    )
    conv_state = backing[:max_state_slots]
    with _prepare_cuda_case(
        mode=mode,
        channels=channels,
        kernel_size=4,
        max_tokens=4,
        max_seqs=2,
        max_state_slots=max_state_slots,
        max_speculative_tokens=spec,
        override=override,
        conv_state=conv_state,
    ) as b:
        b.x.fill_(3.0)
        b.out.fill_(5.0)
        b.query_start_loc.copy_(torch.tensor([0, 1, 2], dtype=torch.int32))
        b.state_slot_ids.copy_(
            torch.tensor([max_state_slots, max_state_slots + 1], dtype=torch.int64)
        )
        b.state_is_fresh.fill_(False)
        b.num_accepted_tokens.fill_(1)
        b.num_seqs.fill_(2)
        b.num_tokens.fill_(2)

        out = short_conv.run(b)
        torch.cuda.synchronize()
        assert torch.equal(backing, torch.full_like(backing, 7.0))
        assert torch.equal(out, torch.zeros_like(out))


@pytest.mark.parametrize(
    "override",
    [
        ShortConvConfig(backend="cute", block_c=32, token_block=1, num_warps=0),
        ShortConvConfig(backend="triton", block_c=64, token_block=1, num_warps=2),
    ],
)
@pytest.mark.parametrize(
    "qsl_pair",
    [
        (-2, 1),
        (3, 6),
        (2**31 - 1, -(2**31) + 2),
    ],
)
def test_speculative_negative_num_tokens_and_oob_qsl_preserve_out_canaries_on_cuda(
    override, qsl_pair
):
    device = require_b12x()
    channels = 64
    max_tokens = 4
    out_arena = torch.full(
        (max_tokens + 4, channels), 9.0, dtype=torch.bfloat16, device=device
    )
    out_view = out_arena[2 : 2 + max_tokens]
    with _prepare_cuda_case(
        mode="decode",
        channels=channels,
        kernel_size=4,
        max_tokens=max_tokens,
        max_seqs=1,
        max_state_slots=2,
        max_speculative_tokens=2,
        override=override,
        out=out_view,
    ) as b:
        # 1. Negative num_tokens must not zero prefix canary rows before out_view.
        b.num_seqs.fill_(0)
        b.num_tokens.fill_(-2)
        short_conv.run(b)
        torch.cuda.synchronize()
        assert torch.equal(out_arena[:2], torch.full_like(out_arena[:2], 9.0))
        assert torch.equal(
            out_arena[2 + max_tokens :], torch.full_like(out_arena[:2], 9.0)
        )
        assert torch.equal(out_view, torch.zeros_like(out_view))

        # 2. Out-of-bounds or int32-wrapped query_start_loc must stay inside out_view.
        b.x.fill_(2.0)
        b.conv_state.fill_(7.0)
        b.query_start_loc.copy_(torch.tensor(list(qsl_pair), dtype=torch.int32))
        b.state_slot_ids.copy_(torch.tensor([0], dtype=torch.int64))
        b.state_is_fresh.fill_(True)
        b.num_seqs.fill_(1)
        b.num_tokens.fill_(max_tokens)
        short_conv.run(b)
        torch.cuda.synchronize()
        assert torch.equal(out_arena[:2], torch.full_like(out_arena[:2], 9.0))
        assert torch.equal(
            out_arena[2 + max_tokens :], torch.full_like(out_arena[:2], 9.0)
        )

        # 3. Padded rows past num_tokens must remain deterministically zero even if
        # query_start_loc[num_seqs] exceeds num_tokens.
        b.out.fill_(5.0)
        b.query_start_loc.copy_(torch.tensor([0, 3], dtype=torch.int32))
        b.num_seqs.fill_(1)
        b.num_tokens.fill_(1)
        short_conv.run(b)
        torch.cuda.synchronize()
        assert torch.equal(out_view[1:], torch.zeros_like(out_view[1:]))


@pytest.mark.parametrize(
    "override",
    [
        ShortConvConfig(backend="cute", block_c=32, token_block=1, num_warps=0),
        ShortConvConfig(backend="triton", block_c=64, token_block=1, num_warps=2),
    ],
)
@pytest.mark.parametrize("qsl_vals", ([0, 1, 4], [0, 1, 3]))
def test_speculative_multi_request_respects_num_tokens_padded_zero_on_cuda(
    override, qsl_vals
):
    with _prepare_cuda_case(
        mode="decode",
        channels=64,
        kernel_size=4,
        max_tokens=4,
        max_seqs=2,
        max_state_slots=2,
        max_speculative_tokens=2,
        override=override,
    ) as b:
        b.x.fill_(3.0)
        b.out.fill_(5.0)
        b.query_start_loc.copy_(torch.tensor(list(qsl_vals), dtype=torch.int32))
        b.state_slot_ids.copy_(torch.tensor([0, 1], dtype=torch.int64))
        b.state_is_fresh.fill_(True)
        b.num_accepted_tokens.fill_(1)
        b.num_seqs.fill_(2)
        b.num_tokens.fill_(1)
        short_conv.run(b)
        torch.cuda.synchronize()
        assert torch.equal(b.out[1:], torch.zeros_like(b.out[1:]))


def test_overflow_num_seqs_and_num_tokens_clamped_safely_on_cuda():
    device = require_b12x()
    # Plain decode: num_seqs > max_seqs must clamp binary search safely even with
    # poisoned trailing QSL storage past max_seqs + 1.
    qsl_dec_backing = torch.tensor([0, 1, 999, 1000], dtype=torch.int32, device=device)
    with _prepare_cuda_case(
        mode="decode",
        channels=64,
        kernel_size=4,
        max_tokens=2,
        max_seqs=1,
        query_start_loc=qsl_dec_backing[:2],
    ) as b_ovf:
        b_ovf.x.fill_(1.0)
        b_ovf.state_slot_ids.copy_(torch.tensor([0], dtype=torch.int64))
        b_ovf.state_is_fresh.fill_(True)
        b_ovf.num_tokens.fill_(1)
        b_ovf.num_seqs.fill_(10)
        out_ovf = short_conv.run(b_ovf).clone()
        state_ovf = b_ovf.conv_state.clone()

    with _prepare_cuda_case(
        mode="decode", channels=64, kernel_size=4, max_tokens=2, max_seqs=1
    ) as b_ref:
        b_ref.x.fill_(1.0)
        b_ref.state_slot_ids.copy_(torch.tensor([0], dtype=torch.int64))
        b_ref.state_is_fresh.fill_(True)
        b_ref.num_tokens.fill_(1)
        b_ref.query_start_loc.copy_(torch.tensor([0, 1], dtype=torch.int32))
        b_ref.num_seqs.fill_(1)
        out_ref = short_conv.run(b_ref).clone()
        state_ref = b_ref.conv_state.clone()

    torch.cuda.synchronize()
    assert torch.equal(out_ovf, out_ref)
    assert torch.equal(state_ovf, state_ref)

    # Tiled prefill with max_tokens not divisible by token_block, poisoned trailing
    # QSL entries, and num_seqs/num_tokens > caps must match the in-range reference.
    qsl_pre_backing = torch.tensor(
        [0, 5, 5, 999, 1000], dtype=torch.int32, device=device
    )
    tiled_cfg = ShortConvConfig(
        backend="triton", block_c=64, token_block=4, num_warps=2
    )
    with _prepare_cuda_case(
        mode="prefill",
        channels=64,
        kernel_size=4,
        max_tokens=5,
        max_seqs=2,
        override=tiled_cfg,
        query_start_loc=qsl_pre_backing[:3],
    ) as b_ovf:
        b_ovf.x.fill_(1.0)
        b_ovf.state_slot_ids.copy_(torch.tensor([0, -1], dtype=torch.int64))
        b_ovf.state_is_fresh.fill_(True)
        b_ovf.num_seqs.fill_(10)
        b_ovf.num_tokens.fill_(10)
        out_ovf = short_conv.run(b_ovf).clone()
        state_ovf = b_ovf.conv_state.clone()

    with _prepare_cuda_case(
        mode="prefill",
        channels=64,
        kernel_size=4,
        max_tokens=5,
        max_seqs=2,
        override=tiled_cfg,
    ) as b_ref:
        b_ref.x.fill_(1.0)
        b_ref.state_slot_ids.copy_(torch.tensor([0, -1], dtype=torch.int64))
        b_ref.state_is_fresh.fill_(True)
        b_ref.query_start_loc.copy_(torch.tensor([0, 5, 5], dtype=torch.int32))
        b_ref.num_seqs.fill_(2)
        b_ref.num_tokens.fill_(5)
        out_ref = short_conv.run(b_ref).clone()
        state_ref = b_ref.conv_state.clone()
        torch.cuda.synchronize()
        assert torch.equal(out_ovf, out_ref)
        assert torch.equal(state_ovf, state_ref)

        # Malformed negative query_start or inverted query_end < query_start must
        # not overwrite carried history or read negative gathered-state indices.
        for bad_qsl in ([-3, 2, 2], [2, 1, 1]):
            b_ref.conv_state.fill_(6.0)
            b_ref.query_start_loc.copy_(torch.tensor(bad_qsl, dtype=torch.int32))
            b_ref.state_is_fresh.fill_(False)
            b_ref.num_seqs.fill_(1)
            b_ref.num_tokens.fill_(2)
            short_conv.run(b_ref)
            torch.cuda.synchronize()
            assert torch.equal(b_ref.conv_state, torch.full_like(b_ref.conv_state, 6.0))


def test_run_rejects_aliased_binding_and_short_out_before_state_mutation_on_cuda():
    with _prepare_cuda_case(
        mode="prefill", channels=32, kernel_size=2, max_tokens=2, max_seqs=1
    ) as b:
        b.conv_state.fill_(5.0)
        b.x.fill_(1.0)
        b.query_start_loc.copy_(torch.tensor([0, 1], dtype=torch.int32))
        b.state_slot_ids.copy_(torch.tensor([0], dtype=torch.int64))
        b.state_is_fresh.fill_(True)
        b.num_seqs.fill_(1)
        b.num_tokens.fill_(1)

        with pytest.raises(ValueError, match="overlap"):
            short_conv.run(replace(b, out=b.x))
        assert torch.equal(b.conv_state, torch.full_like(b.conv_state, 5.0))

        short_out = torch.zeros((1, 32), dtype=torch.bfloat16, device=b.out.device)
        with pytest.raises(ValueError, match="shape"):
            short_conv.short_conv_out(
                *(
                    short_out if name == "out" else getattr(b, name)
                    for name in OPERANDS
                ),
                b.plan.handle,
            )
        assert torch.equal(b.conv_state, torch.full_like(b.conv_state, 5.0))


@pytest.mark.parametrize(
    "override",
    [
        ShortConvConfig(backend="cute", block_c=32, token_block=1, num_warps=0),
        ShortConvConfig(backend="triton", block_c=64, token_block=1, num_warps=2),
    ],
)
def test_torch_compile_fullgraph_and_cudagraph_replay_on_cuda(override):
    with _prepare_cuda_case(
        mode="decode",
        channels=64,
        kernel_size=4,
        max_tokens=4,
        max_seqs=1,
        max_state_slots=2,
        max_speculative_tokens=2,
        override=override,
    ) as b:
        b.x.copy_(torch.randn_like(b.x))
        b.conv_state.copy_(torch.randn_like(b.conv_state))
        b.query_start_loc.copy_(torch.tensor([0, 2], dtype=torch.int32))
        b.state_slot_ids.copy_(torch.tensor([0], dtype=torch.int64))
        b.state_is_fresh.fill_(False)
        b.num_accepted_tokens.fill_(0)
        b.num_seqs.fill_(1)
        b.num_tokens.fill_(2)

        saved_state = b.conv_state.clone()
        eager_out_0 = short_conv.run(b).clone()
        eager_state_0 = b.conv_state.clone()

        @torch.compile(fullgraph=True)
        def _compiled_step(
            x,
            conv_weight,
            query_start_loc,
            state_slot_ids,
            state_is_fresh,
            num_accepted_tokens,
            request_is_prefill,
            num_seqs,
            num_tokens,
            conv_state,
            out,
            gathered_state,
            request_ids,
        ):
            torch.ops.b12x.short_conv(
                x,
                conv_weight,
                query_start_loc,
                state_slot_ids,
                state_is_fresh,
                num_accepted_tokens,
                request_is_prefill,
                num_seqs,
                num_tokens,
                conv_state,
                out,
                gathered_state,
                request_ids,
                None,
                b.plan.handle,
            )
            return out

        b.conv_state.copy_(saved_state)
        b.out.zero_()
        compiled_out = _compiled_step(
            b.x,
            b.conv_weight,
            b.query_start_loc,
            b.state_slot_ids,
            b.state_is_fresh,
            b.num_accepted_tokens,
            b.request_is_prefill,
            b.num_seqs,
            b.num_tokens,
            b.conv_state,
            b.out,
            b.gathered_state,
            b.request_ids,
        ).clone()
        assert torch.equal(compiled_out, eager_out_0)
        assert torch.equal(b.conv_state, eager_state_0)

        # Eager reference with rollback=1 (num_accepted_tokens=2).
        b.conv_state.copy_(saved_state)
        b.out.zero_()
        b.num_accepted_tokens.fill_(2)
        eager_out_2 = short_conv.run(b).clone()
        eager_state_2 = b.conv_state.clone()

        # CUDAGraph capture at num_accepted_tokens=0, then replay at 2 (rollback=1).
        b.conv_state.copy_(saved_state)
        b.out.zero_()
        b.num_accepted_tokens.fill_(0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            short_conv.run(b)
        b.conv_state.copy_(saved_state)
        b.out.zero_()
        b.num_accepted_tokens.fill_(2)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(b.out, eager_out_2)
        assert torch.equal(b.conv_state, eager_state_2)
