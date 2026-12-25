"""Contract and chunked-kernel boundary regression tests for sequence.mamba_ssd."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from torch._dynamo.source import ConstantSource
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from b12x.preparation import PreparationSession, PreparedCall
from b12x.sequence import mamba_ssd
from b12x.sequence.mamba_ssd import _preparation as mamba_prep
from b12x.sequence.mamba_ssd._tuning import (
    MambaConfig,
    MambaQuery,
    required_workspace_bytes,
)

from ..conftest import require_b12x


def _make_fake_mamba_operands(
    tokens: int,
    *,
    seqs: int = 1,
    heads: int = 8,
    groups: int = 2,
    head_dim: int = 64,
    dstate: int = 128,
    device: str = "cuda:0",
):
    x = torch.empty((tokens, heads, head_dim), dtype=torch.bfloat16, device=device)
    dt = torch.empty((tokens, heads), dtype=torch.float32, device=device)
    A = torch.empty((heads,), dtype=torch.float32, device=device)
    B = torch.empty((tokens, groups, dstate), dtype=torch.bfloat16, device=device)
    C = torch.empty((tokens, groups, dstate), dtype=torch.bfloat16, device=device)
    D = torch.empty((heads,), dtype=torch.float32, device=device)
    bias = torch.empty((heads,), dtype=torch.float32, device=device)
    state = torch.empty(
        (2 * seqs + 1, heads, head_dim, dstate), dtype=torch.bfloat16, device=device
    )
    cu = torch.empty((seqs + 1,), dtype=torch.int32, device=device)
    src = torch.empty((seqs,), dtype=torch.int64, device=device)
    dst = torch.empty((seqs,), dtype=torch.int64, device=device)
    fresh = torch.empty((seqs,), dtype=torch.bool, device=device)
    num_seqs = torch.empty((1,), dtype=torch.int32, device=device)
    num_tokens = torch.empty((1,), dtype=torch.int32, device=device)
    out = torch.empty_like(x)
    return (
        x,
        dt,
        A,
        B,
        C,
        D,
        bias,
        state,
        cu,
        src,
        dst,
        fresh,
        num_seqs,
        num_tokens,
        out,
    )


def _reference_mamba(args, out):
    x, dt, A, B, C, D, bias, state, cu, src, dst, fresh, ns, nt = args
    result, states = out.clone(), state.clone()
    groups = torch.arange(x.shape[1], device=x.device) // (x.shape[1] // B.shape[1])
    live_seqs = min(int(ns.item()), int(cu.numel()) - 1)
    live_tokens = min(int(nt.item()), int(x.shape[0]))
    for req in range(max(0, live_seqs)):
        lo, hi = int(cu[req].item()), int(cu[req + 1].item())
        s_idx, d_idx = int(src[req].item()), int(dst[req].item())
        if (
            lo < 0
            or hi <= lo
            or hi > live_tokens
            or s_idx < 0
            or s_idx >= state.shape[0]
            or d_idx < 0
            or d_idx >= state.shape[0]
        ):
            continue
        acc = (
            torch.zeros_like(state[0], dtype=torch.float32)
            if bool(fresh[req].item())
            else state[s_idx].float()
        )
        for t in range(lo, hi):
            step = torch.nn.functional.softplus(dt[t].float() + bias.float())
            decay = torch.exp(A * step)
            acc = (
                acc * decay[:, None, None]
                + x[t].float()[:, :, None]
                * (step[:, None] * B[t, groups].float())[:, None, :]
            )
            result[t] = (acc * C[t, groups].float()[:, None, :]).sum(-1) + D.float()[
                :, None
            ] * x[t].float()
        states[d_idx] = acc
    return result, states


def test_plan_materialize_scopes_cuda_device_and_rejects_cpu(monkeypatch):
    events: list[tuple[object, ...]] = []

    @contextmanager
    def spy_cuda_device(target):
        events.append(("enter", target))
        try:
            yield
        finally:
            events.append(("exit", target))

    monkeypatch.setattr(torch.cuda, "device", spy_cuda_device)
    monkeypatch.setattr(
        mamba_prep,
        "compile_pipeline",
        lambda q, cfg, ordinal: events.append(("compile", ordinal)) or "state",
    )
    monkeypatch.setattr(
        mamba_prep,
        "load_programs",
        lambda st: events.append(("load", st)) or st,
    )

    query = MambaQuery(
        heads=8,
        groups=2,
        head_dim=64,
        dstate=128,
        max_tokens=256,
        max_seqs=2,
        max_slots=5,
        x_stride=8 * 64,
        b_stride=2 * 128,
        c_stride=2 * 128,
        dt_stride=8,
        state_stride=8 * 64 * 128,
        state_dtype="bfloat16",
        dt_dtype="float32",
        d_dtype="float32",
        bias_dtype="float32",
        index_dtype="int64",
    )
    declaration = mamba_ssd.plan(query, device=torch.device("cuda", 2))
    selection = SimpleNamespace(config=MambaConfig(16, 8, 128))

    with pytest.raises(RuntimeError, match="requires a CUDA device"):
        declaration._materialize(selection, SimpleNamespace(ordinal=None))
    assert events == []

    state = declaration._materialize(selection, SimpleNamespace(ordinal=2))
    assert state == "state"
    assert events == [
        ("enter", torch.device("cuda", 2)),
        ("compile", 2),
        ("load", "state"),
        ("exit", torch.device("cuda", 2)),
    ]


def test_run_fake_validates_metadata_and_chunked_workspace():
    # Explicitly load the op registration so this test runs standalone in a fresh process.
    import b12x.sequence.mamba_ssd.api as _mamba_api

    del _mamba_api

    # 1. Direct Meta dispatch preserves shape propagation while enforcing layout and workspace.
    meta_short = _make_fake_mamba_operands(32, device="meta")
    assert torch.ops.b12x.mamba_ssd_out(*meta_short, None, 0) is None

    meta_chunked = _make_fake_mamba_operands(256, device="meta")
    meta_req_bytes = required_workspace_bytes(8, 2, 64, 128, 256, 1)
    meta_ws = torch.empty((meta_req_bytes,), dtype=torch.uint8, device="meta")
    assert torch.ops.b12x.mamba_ssd_out(*meta_chunked, meta_ws, 0) is None
    with pytest.raises(ValueError, match="aligned caller-owned CUDA scratch"):
        torch.ops.b12x.mamba_ssd_out(*meta_chunked, None, 0)
    with pytest.raises(ValueError, match="aligned caller-owned CUDA scratch"):
        torch.ops.b12x.mamba_ssd_out(
            *meta_chunked,
            torch.empty((meta_req_bytes - 4,), dtype=torch.uint8, device="meta"),
            0,
        )

    # 2. Concrete CUDA FakeTensor validation.
    with FakeTensorMode():
        short_ops = _make_fake_mamba_operands(32)
        assert torch.ops.b12x.mamba_ssd_out(*short_ops, None, 0) is None

        # Wrong A dtype fails during fake tracing.
        bad_a = list(short_ops)
        bad_a[2] = torch.empty((8,), dtype=torch.bfloat16, device="cuda:0")
        with pytest.raises(TypeError, match="BF16 x/B/C and FP32 A"):
            torch.ops.b12x.mamba_ssd_out(*bad_a, None, 0)

        # Non-contiguous output fails during fake tracing.
        bad_out = list(short_ops)
        bad_out[-1] = torch.empty((32, 8, 65), dtype=torch.bfloat16, device="cuda:0")[
            :, :, :64
        ]
        with pytest.raises(ValueError, match="contiguous BF16"):
            torch.ops.b12x.mamba_ssd_out(*bad_out, None, 0)

        # Mixed CUDA and Meta operands fail device matching.
        mixed_meta = list(short_ops)
        mixed_meta[-1] = torch.empty_like(short_ops[-1], device="meta")
        with pytest.raises(ValueError, match="CUDA or Meta device"):
            torch.ops.b12x.mamba_ssd_out(*mixed_meta, None, 0)

        # Chunked path (>= 128 tokens) validates workspace presence, dtype, and capacity.
        chunked_ops = _make_fake_mamba_operands(256)
        req_bytes = required_workspace_bytes(8, 2, 64, 128, 256, 1)

        valid_ws = torch.empty((req_bytes,), dtype=torch.uint8, device="cuda:0")
        assert torch.ops.b12x.mamba_ssd_out(*chunked_ops, valid_ws, 0) is None

        with pytest.raises(ValueError, match="aligned caller-owned CUDA scratch"):
            torch.ops.b12x.mamba_ssd_out(*chunked_ops, None, 0)

        short_ws = torch.empty((req_bytes - 4,), dtype=torch.uint8, device="cuda:0")
        with pytest.raises(ValueError, match="aligned caller-owned CUDA scratch"):
            torch.ops.b12x.mamba_ssd_out(*chunked_ops, short_ws, 0)

        bad_dtype_ws = torch.empty((req_bytes,), dtype=torch.int8, device="cuda:0")
        with pytest.raises(ValueError, match="aligned caller-owned CUDA scratch"):
            torch.ops.b12x.mamba_ssd_out(*chunked_ops, bad_dtype_ws, 0)

    # 3. Symbolic token dimension (torch.SymInt) passes fake tracing on short and chunked paths.
    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        sym_short = shape_env.create_symintnode(
            shape_env.create_symbol(32, source=ConstantSource("sym_short")),
            hint=32,
        )
        assert isinstance(sym_short, torch.SymInt)
        sym_short_ops = _make_fake_mamba_operands(sym_short)
        assert torch.ops.b12x.mamba_ssd_out(*sym_short_ops, None, 0) is None

        sym_chunked = shape_env.create_symintnode(
            shape_env.create_symbol(256, source=ConstantSource("sym_chunked")),
            hint=256,
        )
        assert isinstance(sym_chunked, torch.SymInt)
        sym_chunked_ops = _make_fake_mamba_operands(sym_chunked)
        sym_req_bytes = required_workspace_bytes(8, 2, 64, 128, sym_chunked, 1)
        sym_ws = torch.empty((sym_req_bytes,), dtype=torch.uint8, device="cuda:0")
        assert torch.ops.b12x.mamba_ssd_out(*sym_chunked_ops, sym_ws, 0) is None
        with pytest.raises(ValueError, match="aligned caller-owned CUDA scratch"):
            torch.ops.b12x.mamba_ssd_out(*sym_chunked_ops, None, 0)


def test_chunked_clamps_num_seqs_to_max_seqs_without_oob_or_nan_state_on_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(20261301)

    tokens = 512
    heads, groups, dim, dstate = 8, 2, 64, 128
    x = torch.randn((tokens, heads, dim), device=device, dtype=torch.bfloat16) * 0.25
    B = (
        torch.randn((tokens, groups, dstate), device=device, dtype=torch.bfloat16)
        * 0.25
    )
    C = (
        torch.randn((tokens, groups, dstate), device=device, dtype=torch.bfloat16)
        * 0.25
    )
    dt = torch.randn((tokens, heads), device=device, dtype=torch.float32) * 0.25
    A = -torch.rand((heads,), device=device, dtype=torch.float32) - 1.0
    D = torch.randn((heads,), device=device, dtype=torch.float32) * 0.25
    bias = torch.randn((heads,), device=device, dtype=torch.float32) - 4.0
    state_init = (
        torch.randn((3, heads, dim, dstate), device=device, dtype=torch.bfloat16) * 0.25
    )

    # Slice metadata from larger zero-filled backing buffers so OOB reads would see zeros.
    cu_backing = torch.zeros((8,), device=device, dtype=torch.int32)
    cu_backing[0], cu_backing[1] = 0, tokens
    cu = cu_backing[:2]
    src_backing = torch.zeros((8,), device=device, dtype=torch.int64)
    src_backing[0] = 1
    src = src_backing[:1]
    dst_backing = torch.zeros((8,), device=device, dtype=torch.int64)
    dst_backing[0] = 2
    dst = dst_backing[:1]
    fresh = torch.zeros((1,), device=device, dtype=torch.bool)
    nt = torch.tensor([tokens], device=device, dtype=torch.int32)

    ns_ok = torch.tensor([1], device=device, dtype=torch.int32)
    ns_over = torch.tensor([4], device=device, dtype=torch.int32)

    state_ok = state_init.clone()
    out_ok = torch.full_like(x, -31.0)
    args_ok = (x, dt, A, B, C, D, bias, state_ok, cu, src, dst, fresh, ns_ok, nt)
    query = mamba_ssd.query_from_call(*args_ok, out=out_ok)
    declaration = mamba_ssd.plan(query, device=device)
    ws_nbytes = declaration.memory_requirements().scratch_nbytes
    workspace = torch.empty((ws_nbytes,), device=device, dtype=torch.uint8)

    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:
        session.prepare(
            (
                declaration.request(
                    name="mamba-clamp",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(*args_ok, out=out_ok, workspace=workspace)
                    ),
                ),
            )
        )
        session.freeze()

        workspace.view(torch.float32).fill_(float("nan"))
        state_ok.copy_(state_init)
        out_ok.fill_(-31.0)
        mamba_ssd.run(*args_ok, out=out_ok, plan=declaration, workspace=workspace)
        torch.cuda.synchronize(device)

        workspace.view(torch.float32).fill_(float("nan"))
        state_over = state_init.clone()
        out_over = torch.full_like(x, -31.0)
        args_over = (
            x,
            dt,
            A,
            B,
            C,
            D,
            bias,
            state_over,
            cu,
            src,
            dst,
            fresh,
            ns_over,
            nt,
        )
        mamba_ssd.run(*args_over, out=out_over, plan=declaration, workspace=workspace)
        torch.cuda.synchronize(device)

    ref_out, ref_state = _reference_mamba(args_ok, out_ok)
    assert torch.isfinite(out_over).all()
    assert torch.isfinite(state_over).all()
    assert not torch.all(out_ok == -31.0)
    torch.testing.assert_close(out_ok, ref_out, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(state_ok[2], ref_state[2], rtol=2e-2, atol=2e-2)
    assert torch.equal(out_over, out_ok)
    assert torch.equal(state_over, state_ok)

    # Also verify num_seqs=0 leaves out and state untouched, and max_seqs=2 clamps num_seqs=5.
    ns_zero = torch.tensor([0], device=device, dtype=torch.int32)
    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:
        session.prepare(
            (
                declaration.request(
                    name="mamba-zero",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(*args_ok, out=out_ok, workspace=workspace)
                    ),
                ),
            )
        )
        session.freeze()
        state_zero = state_init.clone()
        out_zero = torch.full_like(x, -31.0)
        args_zero = (
            x,
            dt,
            A,
            B,
            C,
            D,
            bias,
            state_zero,
            cu,
            src,
            dst,
            fresh,
            ns_zero,
            nt,
        )
        mamba_ssd.run(*args_zero, out=out_zero, plan=declaration, workspace=workspace)
        torch.cuda.synchronize(device)
    assert torch.all(out_zero == -31.0)
    assert torch.equal(state_zero, state_init)

    # Multi-sequence clamping (max_seqs=2 with live num_seqs=5).
    cu2_backing = torch.zeros((8,), device=device, dtype=torch.int32)
    cu2_backing[0], cu2_backing[1], cu2_backing[2] = 0, 192, tokens
    cu2 = cu2_backing[:3]
    src2_backing = torch.zeros((8,), device=device, dtype=torch.int64)
    src2_backing[0], src2_backing[1] = 1, 2
    src2 = src2_backing[:2]
    dst2_backing = torch.zeros((8,), device=device, dtype=torch.int64)
    dst2_backing[0], dst2_backing[1] = 3, 4
    dst2 = dst2_backing[:2]
    fresh2 = torch.zeros((2,), device=device, dtype=torch.bool)
    state2_init = (
        torch.randn((5, heads, dim, dstate), device=device, dtype=torch.bfloat16) * 0.5
    )
    ns2_ok = torch.tensor([2], device=device, dtype=torch.int32)
    ns2_over = torch.tensor([5], device=device, dtype=torch.int32)
    state2_ok = state2_init.clone()
    out2_ok = torch.full_like(x, -31.0)
    args2_ok = (x, dt, A, B, C, D, bias, state2_ok, cu2, src2, dst2, fresh2, ns2_ok, nt)
    decl2 = mamba_ssd.plan(
        mamba_ssd.query_from_call(*args2_ok, out=out2_ok), device=device
    )
    ws2 = torch.empty(
        (decl2.memory_requirements().scratch_nbytes,), device=device, dtype=torch.uint8
    )
    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:
        session.prepare(
            (
                decl2.request(
                    name="mamba-clamp2",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(*args2_ok, out=out2_ok, workspace=ws2)
                    ),
                ),
            )
        )
        session.freeze()
        ws2.view(torch.float32).fill_(float("nan"))
        mamba_ssd.run(*args2_ok, out=out2_ok, plan=decl2, workspace=ws2)
        torch.cuda.synchronize(device)
        ws2.view(torch.float32).fill_(float("nan"))
        state2_over = state2_init.clone()
        out2_over = torch.full_like(x, -31.0)
        args2_over = (
            x,
            dt,
            A,
            B,
            C,
            D,
            bias,
            state2_over,
            cu2,
            src2,
            dst2,
            fresh2,
            ns2_over,
            nt,
        )
        mamba_ssd.run(*args2_over, out=out2_over, plan=decl2, workspace=ws2)
        torch.cuda.synchronize(device)
    assert not torch.all(out2_ok == -31.0)
    assert torch.equal(out2_over, out2_ok)
    assert torch.equal(state2_over, state2_ok)


def test_chunked_rejects_out_of_range_and_negative_sequences_without_noncausal_writes_on_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(20261302)

    heads, groups, dim, dstate = 8, 2, 64, 128

    # Case A & C: single sequence exceeding nt or with negative cu[0] must leave out/state untouched.
    tokens = 256
    x = torch.randn((tokens, heads, dim), device=device, dtype=torch.bfloat16) * 0.25
    B = (
        torch.randn((tokens, groups, dstate), device=device, dtype=torch.bfloat16)
        * 0.25
    )
    C = (
        torch.randn((tokens, groups, dstate), device=device, dtype=torch.bfloat16)
        * 0.25
    )
    dt = torch.randn((tokens, heads), device=device, dtype=torch.float32) * 0.25
    A = -torch.rand((heads,), device=device, dtype=torch.float32) - 1.0
    D = torch.randn((heads,), device=device, dtype=torch.float32) * 0.25
    bias = torch.randn((heads,), device=device, dtype=torch.float32) - 4.0
    state_sentinel = torch.full(
        (3, heads, dim, dstate), 17.0, device=device, dtype=torch.bfloat16
    )
    cu = torch.tensor([0, 256], device=device, dtype=torch.int32)
    src = torch.tensor([1], device=device, dtype=torch.int64)
    dst = torch.tensor([2], device=device, dtype=torch.int64)
    fresh = torch.zeros((1,), device=device, dtype=torch.bool)
    ns = torch.tensor([1], device=device, dtype=torch.int32)
    nt = torch.tensor([200], device=device, dtype=torch.int32)
    out = torch.full_like(x, -31.0)
    state = state_sentinel.clone()
    args = (x, dt, A, B, C, D, bias, state, cu, src, dst, fresh, ns, nt)

    declaration = mamba_ssd.plan(
        mamba_ssd.query_from_call(*args, out=out), device=device
    )
    workspace = torch.empty(
        (declaration.memory_requirements().scratch_nbytes,),
        device=device,
        dtype=torch.uint8,
    )
    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:
        session.prepare(
            (
                declaration.request(
                    name="mamba-bounds",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(*args, out=out, workspace=workspace)
                    ),
                ),
            )
        )
        session.freeze()

        # Sequence [0, 256) with nt=200: carry skips it, so prepare/grouped_cb/output must too.
        workspace.fill_(0xA5)
        scratch_before = workspace.clone()
        out.fill_(-31.0)
        state.copy_(state_sentinel)
        mamba_ssd.run(*args, out=out, plan=declaration, workspace=workspace)
        torch.cuda.synchronize(device)
        assert torch.all(out == -31.0)
        assert torch.all(state == 17.0)
        assert torch.equal(workspace, scratch_before)

        # Negative start [-64, 192) with nt=256: must also leave out, state, and scratch untouched.
        cu.copy_(torch.tensor([-64, 192], device=device, dtype=torch.int32))
        nt.fill_(256)
        workspace.fill_(0x5A)
        scratch_before = workspace.clone()
        out.fill_(-31.0)
        state.copy_(state_sentinel)
        mamba_ssd.run(*args, out=out, plan=declaration, workspace=workspace)
        torch.cuda.synchronize(device)
        assert torch.all(out == -31.0)
        assert torch.all(state == 17.0)
        assert torch.equal(workspace, scratch_before)

    # Case B: mixed batch where seq 0 [0, 160) is valid (<= 300) and seq 1 [160, 420) exceeds nt=300.
    tokens_mix = 512
    x_m = (
        torch.randn((tokens_mix, heads, dim), device=device, dtype=torch.bfloat16)
        * 0.25
    )
    B_m = (
        torch.randn((tokens_mix, groups, dstate), device=device, dtype=torch.bfloat16)
        * 0.25
    )
    C_m = (
        torch.randn((tokens_mix, groups, dstate), device=device, dtype=torch.bfloat16)
        * 0.25
    )
    dt_m = torch.randn((tokens_mix, heads), device=device, dtype=torch.float32) * 0.25
    state_m_init = (
        torch.randn((5, heads, dim, dstate), device=device, dtype=torch.bfloat16) * 0.25
    )
    cu_m = torch.tensor([0, 160, 420], device=device, dtype=torch.int32)
    src_m = torch.tensor([1, 2], device=device, dtype=torch.int64)
    dst_m = torch.tensor([3, 4], device=device, dtype=torch.int64)
    fresh_m = torch.zeros((2,), device=device, dtype=torch.bool)
    ns_m = torch.tensor([2], device=device, dtype=torch.int32)
    nt_m = torch.tensor([300], device=device, dtype=torch.int32)
    out_m = torch.full_like(x_m, -31.0)
    state_m = state_m_init.clone()
    args_m = (
        x_m,
        dt_m,
        A,
        B_m,
        C_m,
        D,
        bias,
        state_m,
        cu_m,
        src_m,
        dst_m,
        fresh_m,
        ns_m,
        nt_m,
    )
    ref_out, ref_state = _reference_mamba(args_m, out_m)

    decl_m = mamba_ssd.plan(
        mamba_ssd.query_from_call(*args_m, out=out_m), device=device
    )
    ws_m = torch.empty(
        (decl_m.memory_requirements().scratch_nbytes,),
        device=device,
        dtype=torch.uint8,
    )
    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:
        session.prepare(
            (
                decl_m.request(
                    name="mamba-mixed-bounds",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(*args_m, out=out_m, workspace=ws_m)
                    ),
                ),
            )
        )
        session.freeze()
        out_m.fill_(-31.0)
        state_m.copy_(state_m_init)
        mamba_ssd.run(*args_m, out=out_m, plan=decl_m, workspace=ws_m)
        torch.cuda.synchronize(device)

    torch.testing.assert_close(out_m[:160], ref_out[:160], rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(state_m[3], ref_state[3], rtol=2e-2, atol=2e-2)
    assert torch.all(out_m[160:] == -31.0)
    assert torch.equal(state_m[4], state_m_init[4])


def test_chunked_torch_compile_fullgraph_matches_eager_on_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(20261303)

    tokens = 256
    heads, groups, dim, dstate = 8, 2, 64, 128
    x = torch.randn((tokens, heads, dim), device=device, dtype=torch.bfloat16) * 0.25
    B = (
        torch.randn((tokens, groups, dstate), device=device, dtype=torch.bfloat16)
        * 0.25
    )
    C = (
        torch.randn((tokens, groups, dstate), device=device, dtype=torch.bfloat16)
        * 0.25
    )
    dt = torch.randn((tokens, heads), device=device, dtype=torch.float32) * 0.25
    A = -torch.rand((heads,), device=device, dtype=torch.float32) - 1.0
    D = torch.randn((heads,), device=device, dtype=torch.float32) * 0.25
    bias = torch.randn((heads,), device=device, dtype=torch.float32) - 4.0
    state_init = (
        torch.randn((3, heads, dim, dstate), device=device, dtype=torch.bfloat16) * 0.25
    )
    cu = torch.tensor([0, tokens], device=device, dtype=torch.int32)
    src = torch.tensor([1], device=device, dtype=torch.int64)
    dst = torch.tensor([2], device=device, dtype=torch.int64)
    fresh = torch.zeros((1,), device=device, dtype=torch.bool)
    ns = torch.tensor([1], device=device, dtype=torch.int32)
    nt = torch.tensor([tokens], device=device, dtype=torch.int32)
    out_eager = torch.full_like(x, -31.0)
    state_eager = state_init.clone()
    args_eager = (
        x,
        dt,
        A,
        B,
        C,
        D,
        bias,
        state_eager,
        cu,
        src,
        dst,
        fresh,
        ns,
        nt,
    )

    declaration = mamba_ssd.plan(
        mamba_ssd.query_from_call(*args_eager, out=out_eager), device=device
    )
    workspace = torch.empty(
        (declaration.memory_requirements().scratch_nbytes,),
        device=device,
        dtype=torch.uint8,
    )

    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:
        session.prepare(
            (
                declaration.request(
                    name="mamba-compile",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(
                            *args_eager, out=out_eager, workspace=workspace
                        )
                    ),
                ),
            )
        )
        session.freeze()

        state_eager.copy_(state_init)
        out_eager.fill_(-31.0)
        mamba_ssd.run(*args_eager, out=out_eager, plan=declaration, workspace=workspace)
        torch.cuda.synchronize(device)

        state_compiled = state_init.clone()
        out_compiled = torch.full_like(x, -31.0)

        def _invoke(s, o):
            return mamba_ssd.run(
                x,
                dt,
                A,
                B,
                C,
                D,
                bias,
                s,
                cu,
                src,
                dst,
                fresh,
                ns,
                nt,
                out=o,
                plan=declaration,
                workspace=workspace,
            )

        compiled = torch.compile(_invoke, fullgraph=True)
        compiled(state_compiled, out_compiled)
        torch.cuda.synchronize(device)

        # Also trace with a symbolic token dimension matching the concrete prepared plan.
        state_sym = state_init.clone()
        out_sym = torch.full_like(x, -31.0)
        x_sym = x.clone()
        dt_sym = dt.clone()
        B_sym = B.clone()
        C_sym = C.clone()
        for t in (x_sym, dt_sym, B_sym, C_sym, out_sym):
            torch._dynamo.mark_dynamic(t, 0)

        def _invoke_sym(x_in, dt_in, b_in, c_in, s, o):
            return mamba_ssd.run(
                x_in,
                dt_in,
                A,
                b_in,
                c_in,
                D,
                bias,
                s,
                cu,
                src,
                dst,
                fresh,
                ns,
                nt,
                out=o,
                plan=declaration,
                workspace=workspace,
            )

        compiled_sym = torch.compile(_invoke_sym, fullgraph=True)
        compiled_sym(x_sym, dt_sym, B_sym, C_sym, state_sym, out_sym)
        torch.cuda.synchronize(device)

    assert not torch.all(out_eager == -31.0)
    assert torch.equal(out_compiled, out_eager)
    assert torch.equal(state_compiled, state_eager)
    assert torch.equal(out_sym, out_eager)
    assert torch.equal(state_sym, state_eager)
