"""GPU verification for distributed 4-segment KDA prefill vs sequential kda_prefill."""

import pytest
import torch

from b12x.preparation import PreparationSession
from b12x.preparation.types import PreparedCall
from b12x.sequence import kda_prefill
from ..conftest import require_b12x


def _affine_scan_4(init_state, A_list, B_list, *, bf16_transfer=False):
    """Exact 4-rank FP32 affine prefix scan: S_{r+1} = S_r @ A_r + B_r (transposed state [H, V, K])."""
    S = init_state.clone()
    incoming = []
    for A_r, B_r in zip(A_list, B_list, strict=True):
        incoming.append(S.clone())
        A = A_r.to(torch.bfloat16).to(torch.float32) if bf16_transfer else A_r
        S = torch.bmm(S, A) + B_r
    return incoming, S


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "live_tokens,fresh,bf16_transfer",
    [
        (4096, True, False),
        (4096, False, False),
        (4096, False, True),
        (1500, False, False),
        (1500, False, True),
        (1024, True, False),
        (3073, False, True),
        (17, False, False),
        (0, False, False),
    ],
)
def test_kda_segment_parallel_matches_sequential(live_tokens, fresh, bf16_transfer):
    require_b12x()
    device = torch.device("cuda:0")
    torch.manual_seed(42 + live_tokens)
    total_tokens = 4096
    world = 4
    seg_tokens = total_tokens // world
    heads = 64
    head_dim = 128

    q = (
        torch.randn(
            (total_tokens, heads, head_dim), dtype=torch.bfloat16, device=device
        )
        * 0.5
    )
    k = (
        torch.randn(
            (total_tokens, heads, head_dim), dtype=torch.bfloat16, device=device
        )
        * 0.5
    )
    v = (
        torch.randn(
            (total_tokens, heads, head_dim), dtype=torch.bfloat16, device=device
        )
        * 0.5
    )
    raw_g = (
        torch.randn(
            (total_tokens, heads, head_dim), dtype=torch.bfloat16, device=device
        )
        * 0.5
    )
    raw_beta = torch.randn((total_tokens, heads), dtype=torch.bfloat16, device=device)
    A_log = torch.randn((heads,), dtype=torch.float32, device=device) * 0.5 - 1.0
    dt_bias = torch.randn((heads, head_dim), dtype=torch.float32, device=device) * 0.2

    init_state = (
        torch.zeros((heads, head_dim, head_dim), dtype=torch.float32, device=device)
        if fresh
        else torch.randn(
            (heads, head_dim, head_dim), dtype=torch.float32, device=device
        )
        * 0.1
    )

    # 1. Sequential reference using standard kda_prefill
    seq_state = torch.zeros(
        (2, heads, head_dim, head_dim), dtype=torch.float32, device=device
    )
    seq_state[1].copy_(init_state)
    seq_out = torch.zeros(
        (total_tokens, heads, head_dim), dtype=torch.bfloat16, device=device
    )
    cu_full = torch.tensor([0, live_tokens], dtype=torch.int32, device=device)
    idx_init = torch.tensor([0 if fresh else 1], dtype=torch.int64, device=device)
    idx_final = torch.tensor([1], dtype=torch.int64, device=device)
    idx_zero = torch.tensor([0], dtype=torch.int64, device=device)
    off_zero = torch.tensor([0], dtype=torch.int32, device=device)
    num_seqs = torch.tensor(
        [1 if live_tokens > 0 else 0], dtype=torch.int32, device=device
    )
    num_toks = torch.tensor([live_tokens], dtype=torch.int32, device=device)

    seq_caps = kda_prefill.Caps(
        device=device,
        max_tokens=total_tokens,
        max_seqs=1,
        max_state_slots=2,
        heads=heads,
        null_state_index=0,
        checkpoint_export=False,
    )
    seq_plan = kda_prefill.plan(
        seq_caps,
        invocation=kda_prefill.invocation_from_tensors(
            A_log=A_log, dt_bias=dt_bias, initial_state_indices=idx_init
        ),
    )

    seg_caps = kda_prefill.Caps(
        device=device,
        max_tokens=seg_tokens,
        max_seqs=1,
        max_state_slots=6,
        heads=heads,
        null_state_index=0,
        checkpoint_export=False,
    )
    seg_plan = kda_prefill.segment_plan(
        seg_caps,
        invocation=kda_prefill.invocation_from_tensors(
            A_log=A_log, dt_bias=dt_bias, initial_state_indices=idx_init
        ),
    )

    session = PreparationSession(device=device, autotune=False)
    noop = lambda state: PreparedCall(run=lambda: None)
    session.prepare(
        (
            seq_plan.request(name="seq", prepare_call=noop),
            seg_plan.request(name="seg", prepare_call=noop),
        )
    )

    seq_scratch = torch.empty(
        seq_plan.memory_requirements().scratch[0].nbytes,
        dtype=torch.uint8,
        device=device,
    )
    seq_binding = kda_prefill.bind(
        seq_plan,
        scratch=seq_scratch,
        q=q,
        k=k,
        v=v,
        raw_g=raw_g,
        raw_beta=raw_beta,
        A_log=A_log,
        dt_bias=dt_bias,
        recurrent_state=seq_state,
        cu_seqlens=cu_full,
        initial_state_indices=idx_init,
        final_state_indices=idx_final,
        checkpoint_state_indices=idx_zero,
        checkpoint_offsets=off_zero,
        num_seqs=num_seqs,
        num_tokens=num_toks,
        output=seq_out,
    )
    kda_prefill.run(seq_binding, lower_bound=-5.0, eps=1e-6)

    # 2. 4-segment distributed parallel execution
    seg_scratch_bytes = seg_plan.memory_requirements().scratch[0].nbytes
    eye = (
        torch.eye(head_dim, dtype=torch.float32, device=device)
        .unsqueeze(0)
        .expand(heads, -1, -1)
        .contiguous()
    )

    scratches, pools, outs, seg_metas = [], [], [], []
    A_list, B_list = [], []
    for r in range(world):
        start = r * seg_tokens
        end = start + seg_tokens
        live_r = max(0, min(seg_tokens, live_tokens - start))
        sc = torch.empty(seg_scratch_bytes, dtype=torch.uint8, device=device)
        pool = torch.zeros(
            (6, heads, head_dim, head_dim), dtype=torch.float32, device=device
        )
        pool[1].copy_(eye)
        out_r = torch.zeros(
            (seg_tokens, heads, head_dim), dtype=torch.bfloat16, device=device
        )
        cu_r = torch.tensor([0, live_r], dtype=torch.int32, device=device)
        ns_r = torch.tensor([1], dtype=torch.int32, device=device)
        nt_r = torch.tensor([live_r], dtype=torch.int32, device=device)
        kda_prefill.segment_summarize(
            seg_plan,
            q=q[start:end],
            k=k[start:end],
            v=v[start:end],
            raw_g=raw_g[start:end],
            raw_beta=raw_beta[start:end],
            A_log=A_log,
            dt_bias=dt_bias,
            cu_seqlens=cu_r,
            checkpoint_state_indices=idx_zero,
            checkpoint_offsets=off_zero,
            num_seqs=ns_r,
            num_tokens=nt_r,
            scratch=sc,
            pool=pool,
            output=out_r,
            lower_bound=-5.0,
            eps=1e-6,
        )
        scratches.append(sc)
        pools.append(pool)
        outs.append(out_r)
        seg_metas.append((start, end, cu_r, ns_r, nt_r))
        A_list.append(pool[2].clone())
        B_list.append(pool[3].clone())

    incoming, final_state = _affine_scan_4(
        init_state, A_list, B_list, bf16_transfer=bf16_transfer
    )

    for r in range(world):
        start, end, cu_r, ns_r, nt_r = seg_metas[r]
        pools[r][4].copy_(incoming[r])
        kda_prefill.segment_finalize(
            seg_plan,
            q=q[start:end],
            k=k[start:end],
            v=v[start:end],
            raw_g=raw_g[start:end],
            raw_beta=raw_beta[start:end],
            A_log=A_log,
            dt_bias=dt_bias,
            cu_seqlens=cu_r,
            checkpoint_state_indices=idx_zero,
            checkpoint_offsets=off_zero,
            num_seqs=ns_r,
            num_tokens=nt_r,
            scratch=scratches[r],
            pool=pools[r],
            output=outs[r],
        )

    par_out = torch.cat(outs, dim=0)
    torch.cuda.synchronize()

    state_diff = (final_state - seq_state[1]).abs().max().item()
    out_diff = (
        (par_out[:live_tokens].float() - seq_out[:live_tokens].float())
        .abs()
        .max()
        .item()
        if live_tokens
        else 0.0
    )
    print(
        f"  [L={live_tokens} fresh={fresh} bf16A={bf16_transfer}] state_max_diff={state_diff:.6f} out_max_diff={out_diff:.6f}"
    )
    assert state_diff < (2e-2 if bf16_transfer else 5e-3), (
        f"state max diff {state_diff}"
    )
    session.close()
    assert out_diff < (3e-2 if bf16_transfer else 2e-2), f"output max diff {out_diff}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_kda_segment_parallel_nonconvergent_multiwindow_and_dropped_qk():
    """Multi-window linear workspace keeps all prepared tiles intact past window 0."""
    require_b12x()
    from b12x.sequence.kda_prefill._tuning import KdaPrefillConfig

    device = torch.device("cuda:0")
    torch.manual_seed(123)
    total_tokens = 2048
    world = 4
    seg_tokens = total_tokens // world
    heads = 16
    head_dim = 128

    q = (
        torch.randn(
            (total_tokens, heads, head_dim), dtype=torch.bfloat16, device=device
        )
        * 0.25
    )
    k = (
        torch.randn(
            (total_tokens, heads, head_dim), dtype=torch.bfloat16, device=device
        )
        * 0.25
    )
    v = (
        torch.randn(
            (total_tokens, heads, head_dim), dtype=torch.bfloat16, device=device
        )
        * 0.25
    )
    # Strongly negative gates keep decay near 1 so transfer and finalize traverse all windows.
    raw_g = torch.full(
        (total_tokens, heads, head_dim), -12.0, dtype=torch.bfloat16, device=device
    )
    raw_beta = (
        torch.randn((total_tokens, heads), dtype=torch.bfloat16, device=device) - 2.0
    )
    A_log = torch.zeros((heads,), dtype=torch.float32, device=device)
    dt_bias = torch.zeros((heads, head_dim), dtype=torch.float32, device=device)
    init_state = (
        torch.randn((heads, head_dim, head_dim), dtype=torch.float32, device=device)
        * 0.1
    )

    seq_state = torch.zeros(
        (2, heads, head_dim, head_dim), dtype=torch.float32, device=device
    )
    seq_state[1].copy_(init_state)
    seq_out = torch.zeros(
        (total_tokens, heads, head_dim), dtype=torch.bfloat16, device=device
    )
    cu_full = torch.tensor([0, total_tokens], dtype=torch.int32, device=device)
    idx_init = torch.tensor([1], dtype=torch.int64, device=device)
    idx_final = torch.tensor([1], dtype=torch.int64, device=device)
    idx_zero = torch.tensor([0], dtype=torch.int64, device=device)
    off_zero = torch.tensor([0], dtype=torch.int32, device=device)
    num_seqs = torch.tensor([1], dtype=torch.int32, device=device)
    num_toks = torch.tensor([total_tokens], dtype=torch.int32, device=device)

    seq_caps = kda_prefill.Caps(
        device=device,
        max_tokens=total_tokens,
        max_seqs=1,
        max_state_slots=2,
        heads=heads,
        null_state_index=0,
        checkpoint_export=False,
    )
    seq_plan = kda_prefill.plan(
        seq_caps,
        invocation=kda_prefill.invocation_from_tensors(
            A_log=A_log, dt_bias=dt_bias, initial_state_indices=idx_init
        ),
    )

    seg_caps = kda_prefill.Caps(
        device=device,
        max_tokens=seg_tokens,
        max_seqs=1,
        max_state_slots=6,
        heads=heads,
        null_state_index=0,
        checkpoint_export=False,
    )
    seg_cfg = KdaPrefillConfig(v_split=64, k_split=1, stages=2, window_tiles=8)
    seg_plan = kda_prefill.segment_plan(
        seg_caps,
        invocation=kda_prefill.invocation_from_tensors(
            A_log=A_log, dt_bias=dt_bias, initial_state_indices=idx_init
        ),
        override=seg_cfg,
    )

    session = PreparationSession(device=device, autotune=False)
    noop = lambda state: PreparedCall(run=lambda: None)
    session.prepare(
        (
            seq_plan.request(name="seq", prepare_call=noop),
            seg_plan.request(name="seg", prepare_call=noop),
        )
    )

    seq_scratch = torch.empty(
        seq_plan.memory_requirements().scratch[0].nbytes,
        dtype=torch.uint8,
        device=device,
    )
    seq_binding = kda_prefill.bind(
        seq_plan,
        scratch=seq_scratch,
        q=q,
        k=k,
        v=v,
        raw_g=raw_g,
        raw_beta=raw_beta,
        A_log=A_log,
        dt_bias=dt_bias,
        recurrent_state=seq_state,
        cu_seqlens=cu_full,
        initial_state_indices=idx_init,
        final_state_indices=idx_final,
        checkpoint_state_indices=idx_zero,
        checkpoint_offsets=off_zero,
        num_seqs=num_seqs,
        num_tokens=num_toks,
        output=seq_out,
    )
    kda_prefill.run(seq_binding, lower_bound=-5.0, eps=1e-6)

    seg_scratch_bytes = seg_plan.memory_requirements().scratch[0].nbytes
    eye = (
        torch.eye(head_dim, dtype=torch.float32, device=device)
        .unsqueeze(0)
        .expand(heads, -1, -1)
        .contiguous()
    )

    scratches, pools, outs, seg_metas, A_list, B_list = [], [], [], [], [], []
    for r in range(world):
        start, end = r * seg_tokens, (r + 1) * seg_tokens
        sc = torch.empty(seg_scratch_bytes, dtype=torch.uint8, device=device)
        pool = torch.zeros(
            (6, heads, head_dim, head_dim), dtype=torch.float32, device=device
        )
        pool[1].copy_(eye)
        out_r = torch.zeros(
            (seg_tokens, heads, head_dim), dtype=torch.bfloat16, device=device
        )
        cu_r = torch.tensor([0, seg_tokens], dtype=torch.int32, device=device)
        ns_r = torch.tensor([1], dtype=torch.int32, device=device)
        nt_r = torch.tensor([seg_tokens], dtype=torch.int32, device=device)
        kda_prefill.segment_summarize(
            seg_plan,
            q=q[start:end],
            k=k[start:end],
            v=v[start:end],
            raw_g=raw_g[start:end],
            raw_beta=raw_beta[start:end],
            A_log=A_log,
            dt_bias=dt_bias,
            cu_seqlens=cu_r,
            checkpoint_state_indices=idx_zero,
            checkpoint_offsets=off_zero,
            num_seqs=ns_r,
            num_tokens=nt_r,
            scratch=sc,
            pool=pool,
            output=out_r,
            lower_bound=-5.0,
            eps=1e-6,
        )
        scratches.append(sc)
        pools.append(pool)
        outs.append(out_r)
        seg_metas.append((start, end, cu_r, ns_r, nt_r))
        A_list.append(pool[2].clone())
        B_list.append(pool[3].clone())

    # Verify transfer matrix did not collapse to zero (traverses all windows).
    assert A_list[0].abs().max().item() > 1e-3

    incoming, final_state = _affine_scan_4(
        init_state, A_list, B_list, bf16_transfer=False
    )
    for r in range(world):
        start, end, cu_r, ns_r, nt_r = seg_metas[r]
        pools[r][4].copy_(incoming[r])
        v_only = v[start:end].contiguous()
        # Pass v_only for q and k to verify finalize relies strictly on prepared linear scratch.
        kda_prefill.segment_finalize(
            seg_plan,
            q=v_only,
            k=v_only,
            v=v_only,
            raw_g=raw_g[start:end],
            raw_beta=raw_beta[start:end],
            A_log=A_log,
            dt_bias=dt_bias,
            cu_seqlens=cu_r,
            checkpoint_state_indices=idx_zero,
            checkpoint_offsets=off_zero,
            num_seqs=ns_r,
            num_tokens=nt_r,
            scratch=scratches[r],
            pool=pools[r],
            output=outs[r],
        )

    par_out = torch.cat(outs, dim=0)
    torch.cuda.synchronize()
    state_diff = (final_state - seq_state[1]).abs().max().item()
    out_diff = (par_out.float() - seq_out.float()).abs().max().item()
    session.close()
    assert state_diff < 5e-3, f"state max diff {state_diff}"
    assert out_diff < 2e-2, f"output max diff {out_diff}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_kda_segment_parallel_cuda_graph_replay():
    """Windowed 2-stream segment_summarize + segment_finalize captures and replays cleanly."""
    require_b12x()
    from b12x.sequence.kda_prefill._tuning import KdaPrefillConfig

    device = torch.device("cuda:0")
    torch.manual_seed(7)
    seg_tokens, heads, head_dim = 1024, 32, 128
    q = (
        torch.randn((seg_tokens, heads, head_dim), dtype=torch.bfloat16, device=device)
        * 0.5
    )
    k = (
        torch.randn((seg_tokens, heads, head_dim), dtype=torch.bfloat16, device=device)
        * 0.5
    )
    v = (
        torch.randn((seg_tokens, heads, head_dim), dtype=torch.bfloat16, device=device)
        * 0.5
    )
    raw_g = (
        torch.randn((seg_tokens, heads, head_dim), dtype=torch.bfloat16, device=device)
        * 0.5
    )
    raw_beta = torch.randn((seg_tokens, heads), dtype=torch.bfloat16, device=device)
    A_log = torch.randn((heads,), dtype=torch.float32, device=device) * 0.5 - 1.0
    dt_bias = torch.randn((heads, head_dim), dtype=torch.float32, device=device) * 0.2
    eye = (
        torch.eye(head_dim, dtype=torch.float32, device=device)
        .unsqueeze(0)
        .expand(heads, -1, -1)
        .contiguous()
    )
    incoming = (
        torch.randn((heads, head_dim, head_dim), dtype=torch.float32, device=device)
        * 0.1
    )
    cu = torch.tensor([0, seg_tokens], dtype=torch.int32, device=device)
    idx_zero = torch.tensor([0], dtype=torch.int64, device=device)
    off_zero = torch.tensor([0], dtype=torch.int32, device=device)
    ns = torch.tensor([1], dtype=torch.int32, device=device)
    nt = torch.tensor([seg_tokens], dtype=torch.int32, device=device)

    caps = kda_prefill.Caps(
        device=device,
        max_tokens=seg_tokens,
        max_seqs=1,
        max_state_slots=6,
        heads=heads,
        null_state_index=0,
        checkpoint_export=False,
    )
    cfg = KdaPrefillConfig(v_split=64, k_split=1, stages=2, window_tiles=16)
    plan = kda_prefill.segment_plan(
        caps,
        invocation=kda_prefill.invocation_from_tensors(
            A_log=A_log, dt_bias=dt_bias, initial_state_indices=idx_zero
        ),
        override=cfg,
    )

    with PreparationSession(device=device, autotune=False) as session:
        session.prepare(
            (
                plan.request(
                    name="seg_cg",
                    prepare_call=lambda st: PreparedCall(run=lambda: None),
                ),
            )
        )
        sc = torch.empty(
            plan.memory_requirements().scratch[0].nbytes,
            dtype=torch.uint8,
            device=device,
        )
        pool_eager = torch.zeros(
            (6, heads, head_dim, head_dim), dtype=torch.float32, device=device
        )
        pool_eager[1].copy_(eye)
        pool_eager[4].copy_(incoming)
        out_eager = torch.zeros(
            (seg_tokens, heads, head_dim), dtype=torch.bfloat16, device=device
        )

        def run_both(pool, out):
            kda_prefill.segment_summarize(
                plan,
                q=q,
                k=k,
                v=v,
                raw_g=raw_g,
                raw_beta=raw_beta,
                A_log=A_log,
                dt_bias=dt_bias,
                cu_seqlens=cu,
                checkpoint_state_indices=idx_zero,
                checkpoint_offsets=off_zero,
                num_seqs=ns,
                num_tokens=nt,
                scratch=sc,
                pool=pool,
                output=out,
                lower_bound=-5.0,
                eps=1e-6,
            )
            kda_prefill.segment_finalize(
                plan,
                q=v,
                k=v,
                v=v,
                raw_g=raw_g,
                raw_beta=raw_beta,
                A_log=A_log,
                dt_bias=dt_bias,
                cu_seqlens=cu,
                checkpoint_state_indices=idx_zero,
                checkpoint_offsets=off_zero,
                num_seqs=ns,
                num_tokens=nt,
                scratch=sc,
                pool=pool,
                output=out,
            )

        run_both(pool_eager, out_eager)
        torch.cuda.synchronize()

        pool_graph = torch.zeros_like(pool_eager)
        pool_graph[1].copy_(eye)
        pool_graph[4].copy_(incoming)
        out_graph = torch.zeros_like(out_eager)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run_both(pool_graph, out_graph)
        pool_graph[2].zero_()
        pool_graph[3].zero_()
        pool_graph[4].copy_(incoming)
        out_graph.zero_()
        graph.replay()
        torch.cuda.synchronize()

        assert torch.equal(out_graph, out_eager)
        assert torch.equal(pool_graph[2], pool_eager[2])
        assert torch.equal(pool_graph[3], pool_eager[3])
        assert torch.equal(pool_graph[4], pool_eager[4])


@pytest.mark.parametrize(
    "max_seqs,max_tokens",
    [
        (1, 256),
        (16, 512),
        (32, 512),
        (33, 512),
        (40, 1024),
        (64, 1024),
        (65, 2048),
        (128, 2048),
        (256, 4096),
    ],
)
def test_kda_segment_default_config_is_member_of_eligible_choices(
    max_seqs: int, max_tokens: int
) -> None:
    """SEGMENT_TUNING.default_config stays inside eligible choices for all max_seqs, including > 32."""
    from dataclasses import replace

    from b12x.sequence.kda_prefill._segment import SEGMENT_TUNING
    from b12x.sequence.kda_prefill._tuning import KdaPrefillQuery

    query = KdaPrefillQuery(
        max_tokens=max_tokens,
        max_seqs=max_seqs,
        max_state_slots=2 + 4 * max_seqs,
        heads=16,
        head_dim=128,
        model_dtype="bfloat16",
        state_dtype="float32",
        qk_l2norm=True,
        null_state_index=0,
        checkpoint_export=False,
        a_log_dtype="float32",
        dt_bias_dtype="float32",
        state_indices_dtype="int64",
    )
    default = SEGMENT_TUNING.default_config(query, None)
    assert default in {config for _, config in SEGMENT_TUNING.choices(query, None)}
    off_choices = [
        config
        for _, config in SEGMENT_TUNING.choices(
            replace(query, autotune_effort="off"), None
        )
    ]
    assert off_choices == [default]


@pytest.mark.parametrize(
    ("heads", "max_seqs", "max_tokens", "expect_full_window"),
    [
        # Recurrent state <= 4 MiB and 32-tile window <= 24 MiB -> keep 32-tile window.
        (16, 1, 2048, False),
        (16, 4, 2048, False),
        (32, 1, 2048, False),
        (32, 2, 2048, False),
        (48, 1, 2048, False),
        # Single 32-tile window > 24 MiB L2 -> full segment window.
        (56, 1, 2048, True),
        (64, 1, 1024, True),
        (64, 1, 2048, True),
        (64, 1, 4096, True),
        # Recurrent state > 4 MiB -> full segment window.
        (64, 2, 2048, True),
        (64, 4, 2048, True),
        (32, 4, 2048, True),
        (16, 8, 2048, True),
        (48, 2, 2048, True),
        (96, 1, 2048, True),
        # SM120 retains the base window above 16 MiB of state or 96 MiB of records.
        (64, 5, 2048, True),
        (223, 1, 2048, True),
        (224, 1, 2048, True),
    ],
)
def test_sm121_kda_segment_default_config_and_choices(
    heads: int,
    max_seqs: int,
    max_tokens: int,
    expect_full_window: bool,
) -> None:
    """SM121 selects v_split=32 and full-segment windows above L2 thresholds without altering non-SM121."""
    from dataclasses import replace

    from b12x.preparation import DeviceIdentity
    from b12x.sequence._shared.delta_prefill.workspace import tiles_capacity
    from b12x.sequence.kda_prefill._segment import SEGMENT_TUNING
    from b12x.sequence.kda_prefill._tuning import KdaPrefillQuery

    sm121 = DeviceIdentity("nvidia", (12, 1), 48, "GB10")
    sm120 = DeviceIdentity("nvidia", (12, 0), 188, "SM120")
    sm103 = DeviceIdentity("nvidia", (10, 3), 148, "SM103")

    query = KdaPrefillQuery(
        max_tokens=max_tokens,
        max_seqs=max_seqs,
        max_state_slots=2 + 4 * max_seqs,
        heads=heads,
        head_dim=128,
        model_dtype="bfloat16",
        state_dtype="float32",
        qk_l2norm=True,
        null_state_index=0,
        checkpoint_export=False,
        a_log_dtype="float32",
        dt_bias_dtype="float32",
        state_indices_dtype="int64",
    )
    full_window = tiles_capacity(max_tokens, max_seqs)
    base_window = min(full_window, max(max_seqs, 32))
    expected_window = full_window if expect_full_window else base_window

    assert SEGMENT_TUNING.candidate_contract_version == 2

    cfg_121 = SEGMENT_TUNING.default_config(query, sm121)
    assert cfg_121.v_split == 32
    assert cfg_121.k_split == 1
    assert cfg_121.stages == 2
    assert cfg_121.window_tiles == expected_window
    SEGMENT_TUNING.validate_config(query, cfg_121, sm121)

    for effort in ("off", "default", "audit"):
        active = replace(query, autotune_effort=effort)
        choices = {cfg for _, cfg in SEGMENT_TUNING.choices(active, sm121)}
        assert cfg_121 in choices
        if effort == "off":
            assert choices == {cfg_121}
        else:
            w_choices = {cfg.window_tiles for cfg in choices}
            v_choices = {cfg.v_split for cfg in choices}
            assert {16, 32, 64, 128} <= v_choices
            for w in (32, 40, 64, full_window):
                if max_seqs <= w <= full_window:
                    assert w in w_choices
            assert choices == {cfg for _, cfg in SEGMENT_TUNING.choices(active, None)}

    # All these segments span more than 32 tiles, even at the smallest capacity.
    none_choices = {cfg for _, cfg in SEGMENT_TUNING.choices(query, None)}
    for other_dev in (sm120, sm103, None):
        cfg_other = SEGMENT_TUNING.default_config(query, other_dev)
        assert cfg_other.v_split == 64
        assert cfg_other.k_split == 1
        assert cfg_other.stages == 2
        assert cfg_other.window_tiles == 32
        SEGMENT_TUNING.validate_config(query, cfg_other, other_dev)
        assert {
            cfg for _, cfg in SEGMENT_TUNING.choices(query, other_dev)
        } == none_choices


def test_sm121_kda_segment_preserves_base_window_above_64_seqs() -> None:
    from dataclasses import replace

    from b12x.preparation import DeviceIdentity
    from b12x.sequence.kda_prefill._segment import SEGMENT_TUNING
    from b12x.sequence.kda_prefill._tuning import KdaPrefillQuery

    sm121 = DeviceIdentity("nvidia", (12, 1), 48, "GB10")
    sm120 = DeviceIdentity("nvidia", (12, 0), 188, "SM120")

    query = KdaPrefillQuery(
        heads=4,
        head_dim=128,
        model_dtype="bfloat16",
        state_dtype="float32",
        max_tokens=2048,
        max_seqs=65,
        max_state_slots=262,
        null_state_index=0,
        qk_l2norm=True,
        checkpoint_export=False,
    )
    default_121 = SEGMENT_TUNING.default_config(query, sm121)
    assert default_121.window_tiles == 193
    SEGMENT_TUNING.validate_config(query, default_121, sm121)

    for effort in ("default", "audit"):
        active = replace(query, autotune_effort=effort)
        choices_121 = {cfg for _, cfg in SEGMENT_TUNING.choices(active, sm121)}
        choices_120 = {cfg for _, cfg in SEGMENT_TUNING.choices(active, sm120)}
        assert choices_121 == choices_120
        assert len(choices_121) == 24
        assert {cfg.window_tiles for cfg in choices_121} == {65, 193}
        assert default_121 in choices_121
        for cfg in choices_121:
            SEGMENT_TUNING.validate_config(active, cfg, sm121)


def test_sm121_kda_segment_default_valid_across_extreme_shapes() -> None:
    """SM121 segment defaults remain valid and selectable across extreme head, batch, and token geometries."""
    from dataclasses import replace

    from b12x.preparation import DeviceIdentity
    from b12x.sequence import kda_prefill
    from b12x.sequence._shared.delta_prefill.workspace import tiles_capacity
    from b12x.sequence.kda_prefill._segment import (
        SEGMENT_TUNING,
        _materialize_segment_layout,
    )
    from b12x.sequence.kda_prefill._tuning import KdaPrefillQuery

    sm121 = DeviceIdentity("nvidia", (12, 1), 48, "GB10")
    sm120 = DeviceIdentity("nvidia", (12, 0), 188, "SM120")

    for heads in (1, 4, 16, 32, 48, 56, 64, 96, 128):
        for max_seqs in (1, 2, 8, 33, 65):
            for max_tokens in (16, 64, 512, 2048, 8192, 65536):
                if max_tokens < max_seqs:
                    continue
                query = KdaPrefillQuery(
                    max_tokens=max_tokens,
                    max_seqs=max_seqs,
                    max_state_slots=2 + 4 * max_seqs,
                    heads=heads,
                    head_dim=128,
                    model_dtype="bfloat16",
                    state_dtype="float32",
                    qk_l2norm=True,
                    null_state_index=0,
                    checkpoint_export=False,
                    a_log_dtype="float32",
                    dt_bias_dtype="float32",
                    state_indices_dtype="int64",
                )
                for dev in (sm121, sm120, None):
                    cfg = SEGMENT_TUNING.default_config(query, dev)
                    SEGMENT_TUNING.validate_config(query, cfg, dev)
                    assert cfg in {c for _, c in SEGMENT_TUNING.choices(query, dev)}
                    off_choices = [
                        c
                        for _, c in SEGMENT_TUNING.choices(
                            replace(query, autotune_effort="off"), dev
                        )
                    ]
                    assert off_choices == [cfg]

                cfg_121 = SEGMENT_TUNING.default_config(query, sm121)
                if cfg_121.window_tiles == tiles_capacity(max_tokens, max_seqs):
                    caps = kda_prefill.Caps(
                        device="cuda:0",
                        max_tokens=max_tokens,
                        max_seqs=max_seqs,
                        max_state_slots=2 + 4 * max_seqs,
                        heads=heads,
                        null_state_index=0,
                        checkpoint_export=False,
                    )
                    layout = _materialize_segment_layout(caps, cfg_121)
                    assert layout.max_windows == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("heads", "max_seqs", "live_tokens", "sm121_window", "full_window_override"),
    [
        (64, 1, 1024, 65, False),
        (32, 1, 777, 32, False),
        (64, 2, 900, 66, False),
        (32, 1, 777, 32, True),
    ],
)
def test_kda_segment_matches_sequential_under_cuda_graph(
    heads: int,
    max_seqs: int,
    live_tokens: int,
    sm121_window: int,
    full_window_override: bool,
) -> None:
    """Compare the default and the full-window candidate with sequential KDA."""
    from b12x.sequence.kda_prefill import KdaPrefillConfig

    device = require_b12x()
    sm121 = torch.cuda.get_device_capability(device) == (12, 1)
    seg_tokens = 1024

    torch.manual_seed(131 + heads + max_seqs + live_tokens)
    head_dim = 128
    q = (
        torch.randn((seg_tokens, heads, head_dim), dtype=torch.bfloat16, device=device)
        * 0.5
    )
    k = (
        torch.randn((seg_tokens, heads, head_dim), dtype=torch.bfloat16, device=device)
        * 0.5
    )
    v = (
        torch.randn((seg_tokens, heads, head_dim), dtype=torch.bfloat16, device=device)
        * 0.5
    )
    raw_g = (
        torch.randn((seg_tokens, heads, head_dim), dtype=torch.bfloat16, device=device)
        * 0.5
    )
    raw_beta = torch.randn((seg_tokens, heads), dtype=torch.bfloat16, device=device)
    A_log = torch.randn((heads,), dtype=torch.float32, device=device) * 0.5 - 1.0
    dt_bias = torch.randn((heads, head_dim), dtype=torch.float32, device=device) * 0.2

    per_seq = live_tokens // max_seqs
    rem = live_tokens % max_seqs
    cu_list = [0]
    for i in range(max_seqs):
        cu_list.append(cu_list[-1] + per_seq + (1 if i < rem else 0))
    cu = torch.tensor(cu_list, dtype=torch.int32, device=device)
    ns = torch.tensor([max_seqs], dtype=torch.int32, device=device)
    nt = torch.tensor([live_tokens], dtype=torch.int32, device=device)
    idx_zero = torch.zeros((max_seqs,), dtype=torch.int64, device=device)
    off_zero = torch.zeros((max_seqs,), dtype=torch.int32, device=device)

    init_states = (
        torch.randn(
            (max_seqs, heads, head_dim, head_dim), dtype=torch.float32, device=device
        )
        * 0.1
    )

    # Sequential reference via standard kda_prefill.
    seq_slots = 1 + max_seqs
    seq_pool = torch.zeros(
        (seq_slots, heads, head_dim, head_dim), dtype=torch.float32, device=device
    )
    seq_pool[1 : 1 + max_seqs].copy_(init_states)
    seq_out = torch.full(
        (seg_tokens, heads, head_dim),
        float("nan"),
        dtype=torch.bfloat16,
        device=device,
    )
    seq_idx = torch.arange(1, 1 + max_seqs, dtype=torch.int64, device=device)
    seq_caps = kda_prefill.Caps(
        device=device,
        max_tokens=seg_tokens,
        max_seqs=max_seqs,
        max_state_slots=seq_slots,
        heads=heads,
        null_state_index=0,
        checkpoint_export=False,
    )
    seq_plan = kda_prefill.plan(
        seq_caps,
        invocation=kda_prefill.invocation_from_tensors(
            A_log=A_log, dt_bias=dt_bias, initial_state_indices=seq_idx
        ),
    )

    seg_slots = 2 + 4 * max_seqs
    seg_caps = kda_prefill.Caps(
        device=device,
        max_tokens=seg_tokens,
        max_seqs=max_seqs,
        max_state_slots=seg_slots,
        heads=heads,
        null_state_index=0,
        checkpoint_export=False,
    )
    override = None
    if full_window_override:
        override = KdaPrefillConfig(
            v_split=16, stages=2, window_tiles=seg_caps.tiles_capacity
        )
    seg_plan = kda_prefill.segment_plan(
        seg_caps,
        invocation=kda_prefill.invocation_from_tensors(
            A_log=A_log, dt_bias=dt_bias, initial_state_indices=idx_zero
        ),
        override=override,
    )
    expected_cfg = override or KdaPrefillConfig(
        v_split=32 if sm121 else 64,
        stages=2,
        window_tiles=sm121_window if sm121 else 32,
    )

    with PreparationSession(device=device, autotune=False) as session:
        session.prepare(
            (
                seq_plan.request(
                    name="seq_ref",
                    prepare_call=lambda st: PreparedCall(run=lambda: None),
                ),
                seg_plan.request(
                    name="segment",
                    prepare_call=lambda st: PreparedCall(run=lambda: None),
                ),
            )
        )
        assert seg_plan.selection.config == expected_cfg

        seq_sc = torch.empty(
            seq_plan.memory_requirements().scratch[0].nbytes,
            dtype=torch.uint8,
            device=device,
        )
        seq_binding = kda_prefill.bind(
            seq_plan,
            q=q,
            k=k,
            v=v,
            raw_g=raw_g,
            raw_beta=raw_beta,
            A_log=A_log,
            dt_bias=dt_bias,
            cu_seqlens=cu,
            initial_state_indices=seq_idx,
            final_state_indices=seq_idx,
            checkpoint_state_indices=idx_zero,
            checkpoint_offsets=off_zero,
            num_seqs=ns,
            num_tokens=nt,
            scratch=seq_sc,
            recurrent_state=seq_pool,
            output=seq_out,
        )
        kda_prefill.run(seq_binding, lower_bound=-5.0, eps=1e-6)

        seg_sc = torch.empty(
            seg_plan.memory_requirements().scratch[0].nbytes,
            dtype=torch.uint8,
            device=device,
        )
        eye = (
            torch.eye(head_dim, dtype=torch.float32, device=device)
            .expand(heads, -1, -1)
            .contiguous()
        )
        out_slot_start = 2 + 2 * max_seqs

        def init_pool() -> torch.Tensor:
            p = torch.full(
                (seg_slots, heads, head_dim, head_dim),
                float("nan"),
                dtype=torch.float32,
                device=device,
            )
            p[0].zero_()
            p[1].copy_(eye)
            p[out_slot_start : out_slot_start + max_seqs].copy_(init_states)
            return p

        def run_segment(pool_buf: torch.Tensor, out_buf: torch.Tensor) -> None:
            kda_prefill.segment_summarize(
                seg_plan,
                q=q,
                k=k,
                v=v,
                raw_g=raw_g,
                raw_beta=raw_beta,
                A_log=A_log,
                dt_bias=dt_bias,
                cu_seqlens=cu,
                checkpoint_state_indices=idx_zero,
                checkpoint_offsets=off_zero,
                num_seqs=ns,
                num_tokens=nt,
                scratch=seg_sc,
                pool=pool_buf,
                output=out_buf,
                lower_bound=-5.0,
                eps=1e-6,
            )
            kda_prefill.segment_finalize(
                seg_plan,
                q=v,
                k=v,
                v=v,
                raw_g=raw_g,
                raw_beta=raw_beta,
                A_log=A_log,
                dt_bias=dt_bias,
                cu_seqlens=cu,
                checkpoint_state_indices=idx_zero,
                checkpoint_offsets=off_zero,
                num_seqs=ns,
                num_tokens=nt,
                scratch=seg_sc,
                pool=pool_buf,
                output=out_buf,
            )

        pool_eager = init_pool()
        out_eager = torch.full(
            (seg_tokens, heads, head_dim),
            float("nan"),
            dtype=torch.bfloat16,
            device=device,
        )
        run_segment(pool_eager, out_eager)
        torch.cuda.synchronize()

        # Verify eager outputs and states against sequential reference (no NaN leaks).
        assert torch.isfinite(out_eager[:live_tokens]).all()
        assert torch.isfinite(pool_eager[2 : 2 + 3 * max_seqs]).all()
        diff_out = (
            out_eager[:live_tokens].float() - seq_out[:live_tokens].float()
        ).abs()
        assert diff_out.max().item() < 5e-2
        diff_state = (
            pool_eager[out_slot_start : out_slot_start + max_seqs]
            - seq_pool[1 : 1 + max_seqs]
        ).abs()
        assert diff_state.max().item() < 1e-2

        # Verify CUDAGraph capture & replay match eager bit-for-bit.
        pool_graph = init_pool()
        out_graph = torch.full_like(out_eager, float("nan"))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run_segment(pool_graph, out_graph)
        pool_graph[2 : 2 + 2 * max_seqs].fill_(float("nan"))
        pool_graph[out_slot_start : out_slot_start + max_seqs].copy_(init_states)
        out_graph.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()

        assert torch.equal(out_graph[:live_tokens], out_eager[:live_tokens])
        assert torch.equal(
            pool_graph[2 : 2 + 3 * max_seqs],
            pool_eager[2 : 2 + 3 * max_seqs],
        )
        graph.reset()
