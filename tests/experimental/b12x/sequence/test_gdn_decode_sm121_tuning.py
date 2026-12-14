"""SM12x default selection, contract reachability, and GPU parity for GDN decode."""

from __future__ import annotations

import gc

import pytest
import torch

from b12x.preparation import DeviceIdentity, PreparationSession, PreparedCall
from b12x.preparation.types import require_prepared
from b12x.sequence import gdn_decode as gdn
from b12x.sequence.gdn_decode._tuning import GdnConfig, GdnQuery, TUNING

from ..conftest import require_b12x

_SM121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
_SM120 = DeviceIdentity("nvidia", (12, 0), 170, "NVIDIA GeForce RTX 5090")
_SM103 = DeviceIdentity("nvidia", (10, 3), 148, "NVIDIA B300")


def _kda_query(
    *,
    heads: int = 64,
    max_seqs: int = 4,
    columns: int = 2,
    state_dtype: str = "float32",
    recover_speculative_state: bool = True,
) -> GdnQuery:
    return GdnQuery(
        gate_activation="sigmoid",
        qk_l2norm=True,
        state_dtype=state_dtype,
        key_heads=heads,
        value_heads=heads,
        max_seqs=max_seqs,
        max_tokens=max_seqs * columns,
        state_index_columns=columns,
        max_state_slots=max_seqs * columns + 2,
        null_state_index=-1,
        recover_speculative_state=recover_speculative_state,
    )


@pytest.mark.parametrize("heads", (4, 8, 16, 32, 64, 128))
@pytest.mark.parametrize("columns", (1, 2))
@pytest.mark.parametrize("max_seqs", (1, 4, 16, 32))
def test_sm121_kda_recovery_defaults_to_block_v16_in_measured_bounds(
    heads: int, columns: int, max_seqs: int
):
    query = _kda_query(heads=heads, max_seqs=max_seqs, columns=columns)
    cfg = TUNING.default_config(query, _SM121)
    assert cfg == GdnConfig(backend="cutedsl", recurrent_block_v=16)
    TUNING.validate_config(query, cfg, _SM121)
    choices = {config for _, config in TUNING.choices(query, _SM121)}
    assert cfg in choices
    assert GdnConfig(backend="cutedsl", recurrent_block_v=32) in choices


@pytest.mark.parametrize(
    "heads, max_seqs, columns",
    [
        (4, 128, 1),
        (4, 128, 2),
        (16, 128, 1),
        (16, 128, 2),
        (32, 128, 1),
        (32, 128, 2),
        (64, 64, 1),
        (64, 64, 2),
        (128, 32, 1),
        (128, 32, 2),
    ],
)
def test_sm121_kda_recovery_upper_corners_default_to_block_v16(
    heads: int, max_seqs: int, columns: int
):
    query = _kda_query(heads=heads, max_seqs=max_seqs, columns=columns)
    assert TUNING.default_config(query, _SM121) == GdnConfig(
        backend="cutedsl", recurrent_block_v=16
    )


@pytest.mark.parametrize(
    "query",
    [
        # Wider verification windows keep block_v=32.
        _kda_query(heads=16, max_seqs=4, columns=3),
        _kda_query(heads=32, max_seqs=4, columns=4),
        _kda_query(heads=64, max_seqs=4, columns=8),
        # Head counts outside [4, 128] keep block_v=32.
        _kda_query(heads=2, max_seqs=4, columns=1),
        _kda_query(heads=2, max_seqs=4, columns=2),
        _kda_query(heads=256, max_seqs=1, columns=1),
        # Sequence count above 128 keeps block_v=32.
        _kda_query(heads=4, max_seqs=129, columns=1),
        _kda_query(heads=16, max_seqs=256, columns=2),
        # max_seqs * value_heads above 4096 keeps block_v=32.
        _kda_query(heads=64, max_seqs=65, columns=1),
        _kda_query(heads=128, max_seqs=33, columns=2),
        # Non-recovery Triton KDA (FP32 and BF16) keeps block_v=32.
        _kda_query(
            heads=64,
            max_seqs=4,
            columns=1,
            state_dtype="float32",
            recover_speculative_state=False,
        ),
        _kda_query(
            heads=64,
            max_seqs=4,
            columns=2,
            state_dtype="bfloat16",
            recover_speculative_state=False,
        ),
        # Grouped-head Qwen GDN keeps block_v=32.
        GdnQuery(
            gate_activation="silu",
            qk_l2norm=True,
            state_dtype="float32",
            key_heads=8,
            value_heads=24,
            max_seqs=4,
            max_tokens=8,
            state_index_columns=2,
            max_state_slots=16,
        ),
    ],
)
def test_sm121_boundary_and_non_target_queries_keep_block_v32(query: GdnQuery):
    cfg = TUNING.default_config(query, _SM121)
    assert cfg.recurrent_block_v == 32
    TUNING.validate_config(query, cfg, _SM121)
    assert cfg in {config for _, config in TUNING.choices(query, _SM121)}


@pytest.mark.parametrize("device", (_SM120, _SM103, None))
@pytest.mark.parametrize(
    "heads,max_seqs", [(4, 4), (16, 2), (16, 4), (32, 4), (64, 4), (128, 4)]
)
@pytest.mark.parametrize("columns", (1, 2))
def test_non_sm121_devices_keep_block_v32_and_preserve_choices(
    device: DeviceIdentity | None, heads: int, max_seqs: int, columns: int
):
    query = _kda_query(heads=heads, max_seqs=max_seqs, columns=columns)
    cfg = TUNING.default_config(query, device)
    assert cfg == GdnConfig(backend="cutedsl", recurrent_block_v=32)
    choices = {config for _, config in TUNING.choices(query, device)}
    assert choices == {
        GdnConfig(backend="cutedsl", recurrent_block_v=16),
        GdnConfig(backend="cutedsl", recurrent_block_v=32),
    }


def test_tuning_contract_version_unchanged():
    assert TUNING.candidate_contract_version == 4


def _make_recovery_case(
    *,
    device: torch.device,
    heads: int,
    max_seqs: int,
    columns: int,
    override: GdnConfig | None,
    seed: int = 123,
):
    gen = torch.Generator(device=device).manual_seed(seed)
    max_tokens = max_seqs * columns
    slots = max_seqs * (columns + 1) + 2
    caps = gdn.Caps(
        device=device,
        max_tokens=max_tokens,
        max_seqs=max_seqs,
        max_state_slots=slots,
        key_heads=heads,
        value_heads=heads,
        state_index_columns=columns,
        state_dtype=torch.float32,
        gate_activation="sigmoid",
        qk_l2norm=True,
        null_state_index=-1,
        recover_speculative_state=True,
    )
    lengths = [columns] * max_seqs
    qsl = torch.tensor(
        [0, *torch.tensor(lengths).cumsum(0).tolist()],
        dtype=torch.int32,
        device=device,
    )

    def randn(shape, dtype, scale):
        return (
            torch.randn(shape, dtype=torch.float32, device=device, generator=gen)
            .mul_(scale)
            .to(dtype)
            .contiguous()
        )

    state_indices = torch.arange(
        max_seqs * columns, dtype=torch.int32, device=device
    ).view(max_seqs, columns)
    args = {
        "mixed_qkv": randn((max_tokens, caps.packed_qkv_width), torch.bfloat16, 0.25),
        "raw_g": randn((max_tokens, heads, 128), torch.bfloat16, 0.25),
        "raw_beta": randn((max_tokens, heads), torch.bfloat16, 0.25),
        "z": randn((max_tokens, heads, 128), torch.bfloat16, 0.25),
        "A_log": randn((heads,), torch.float32, 0.1),
        "dt_bias": randn((heads, 128), torch.float32, 0.1),
        "norm_weight": (1.0 + randn((128,), torch.float32, 0.05)).contiguous(),
        "recurrent_state": randn((slots, heads, 128, 128), torch.float32, 0.1),
        "query_start_loc": qsl,
        "num_accepted_tokens": torch.ones(
            (max_seqs,), dtype=torch.int32, device=device
        ),
        "state_indices": state_indices,
        "num_seqs": torch.tensor([max_seqs], dtype=torch.int32, device=device),
        "num_tokens": torch.tensor([max_tokens], dtype=torch.int32, device=device),
        "output": torch.full(
            (max_tokens, heads, 128), float("nan"), dtype=torch.bfloat16, device=device
        ),
        "correction_cache": torch.full(
            (slots, heads, columns, 128),
            float("nan"),
            dtype=torch.float32,
            device=device,
        ),
        "kg_cache": torch.full(
            (slots, heads, columns, 256),
            float("nan"),
            dtype=torch.bfloat16,
            device=device,
        ),
    }
    inv_args = {
        k: v for k, v in args.items() if k not in ("correction_cache", "kg_cache")
    }
    plan = gdn.plan(
        caps,
        invocation=gdn.invocation_from_tensors(caps, **inv_args),
        override=override,
    )

    def prepare_call(state):
        (spec,) = state.layout.scratch_specs()
        binding = state.bind_kda(
            scratch=torch.empty(spec.shape, dtype=spec.dtype, device=device),
            **args,
        )
        return PreparedCall(
            run=lambda: state.run(binding, lower_bound=-5.0), output=binding.output
        )

    session = PreparationSession(device=device, autotune=False)
    result = session.prepare(
        (
            plan.request(
                name=f"kda-recovery-{heads}-{max_seqs}-{columns}",
                prepare_call=prepare_call,
            ),
        )
    )
    state = require_prepared(plan, "attention.gdn")
    (spec,) = state.layout.scratch_specs()
    scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
    binding = gdn.bind_kda(plan, scratch=scratch, **args)

    src_idx = state_indices[:, 0].contiguous()
    dst_idx = torch.arange(
        max_seqs * columns, max_seqs * (columns + 1), dtype=torch.int32, device=device
    )
    args["recurrent_state"][dst_idx] = float("nan")
    commit_binding = gdn.bind_kda_commit(
        plan,
        scratch=scratch,
        state_base_addrs=torch.tensor(
            [args["recurrent_state"].data_ptr()], dtype=torch.int64, device=device
        ),
        state_block_strides=torch.tensor(
            [args["recurrent_state"].stride(0)], dtype=torch.int64, device=device
        ),
        correction_cache_base_addrs=torch.tensor(
            [args["correction_cache"].data_ptr()], dtype=torch.int64, device=device
        ),
        correction_cache_block_strides=torch.tensor(
            [args["correction_cache"].stride(0)], dtype=torch.int64, device=device
        ),
        kg_cache_base_addrs=torch.tensor(
            [args["kg_cache"].data_ptr()], dtype=torch.int64, device=device
        ),
        kg_cache_block_strides=torch.tensor(
            [args["kg_cache"].stride(0)], dtype=torch.int64, device=device
        ),
        A_log=args["A_log"].unsqueeze(0).contiguous(),
        dt_bias=args["dt_bias"].unsqueeze(0).contiguous(),
        state_indices=src_idx,
        commit_lens=torch.full((max_seqs,), columns, dtype=torch.int32, device=device),
        final_state_indices=dst_idx,
        boundary_state_indices=torch.full(
            (max_seqs,), -1, dtype=torch.int32, device=device
        ),
        boundary_recovery_lens=torch.zeros(
            (max_seqs,), dtype=torch.int32, device=device
        ),
    )
    return session, result, state, binding, commit_binding, args, src_idx, dst_idx


@pytest.mark.parametrize("heads,max_seqs", [(16, 2), (16, 4), (32, 4), (64, 4)])
@pytest.mark.parametrize("columns", (1, 2))
def test_default_kda_recovery_selection_and_cudagraph_parity(
    heads: int, max_seqs: int, columns: int
):
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    # Compare distinct kernels on both architectures, including the 128 CTA grid.
    sm121 = torch.cuda.get_device_capability(device) == (12, 1)
    expected_block_v, other_block_v = (16, 32) if sm121 else (32, 16)

    s_def, r_def, st_def, b_def, c_def, a_def, src_def, dst_def = _make_recovery_case(
        device=device, heads=heads, max_seqs=max_seqs, columns=columns, override=None
    )
    s_ref = r_ref = None
    try:
        s_ref, r_ref, st_ref, b_ref, c_ref, a_ref, src_ref, dst_ref = (
            _make_recovery_case(
                device=device,
                heads=heads,
                max_seqs=max_seqs,
                columns=columns,
                override=GdnConfig(backend="cutedsl", recurrent_block_v=other_block_v),
            )
        )
        assert st_def.layout.recurrent_block_v == expected_block_v
        assert st_ref.layout.recurrent_block_v == other_block_v

        # Compute independent FP32 PyTorch oracle on cloned initial state.
        oracle_state = a_def["recurrent_state"].clone()
        oracle_out = gdn.reference.decode_kda(
            a_def["mixed_qkv"],
            a_def["raw_g"],
            a_def["raw_beta"],
            a_def["z"],
            a_def["A_log"],
            a_def["dt_bias"],
            a_def["norm_weight"],
            oracle_state,
            a_def["query_start_loc"],
            a_def["num_accepted_tokens"],
            a_def["state_indices"],
            a_def["num_seqs"],
            a_def["num_tokens"],
            heads=heads,
            lower_bound=-5.0,
            eps=1e-6,
            qk_l2norm=True,
            null_state_index=-1,
        )
        oracle_final_state = oracle_state[a_def["state_indices"][:, columns - 1]]

        # Warmup and capture both verify (with output norm) and grouped commit in CUDAGraph.
        gdn.run_kda(b_def, lower_bound=-5.0, apply_output_norm=True)
        gdn.run_kda_commit(c_def, lower_bound=-5.0)
        gdn.run_kda(b_ref, lower_bound=-5.0, apply_output_norm=True)
        gdn.run_kda_commit(c_ref, lower_bound=-5.0)
        torch.cuda.synchronize()

        # Re-poison outputs with NaN before CUDAGraph replay to prove every written cell is populated.
        for a, dst in ((a_def, dst_def), (a_ref, dst_ref)):
            a["output"].fill_(float("nan"))
            a["correction_cache"].fill_(float("nan"))
            a["kg_cache"].fill_(float("nan"))
            a["recurrent_state"][dst] = float("nan")

        g_def = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_def):
            gdn.run_kda(b_def, lower_bound=-5.0, apply_output_norm=True)
            gdn.run_kda_commit(c_def, lower_bound=-5.0)

        g_ref = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_ref):
            gdn.run_kda(b_ref, lower_bound=-5.0, apply_output_norm=True)
            gdn.run_kda_commit(c_ref, lower_bound=-5.0)

        g_def.replay()
        g_ref.replay()
        torch.cuda.synchronize()

        assert torch.isfinite(a_def["output"]).all()
        assert torch.isfinite(a_def["recurrent_state"][dst_def]).all()
        # Both block sizes must agree exactly and match the FP32 oracle numerically.
        torch.testing.assert_close(a_def["output"], a_ref["output"], atol=0.0, rtol=0.0)
        torch.testing.assert_close(
            a_def["recurrent_state"][dst_def],
            a_ref["recurrent_state"][dst_ref],
            atol=0.0,
            rtol=0.0,
        )
        torch.testing.assert_close(
            a_def["correction_cache"][src_def],
            a_ref["correction_cache"][src_ref],
            atol=0.0,
            rtol=0.0,
        )
        torch.testing.assert_close(
            a_def["kg_cache"][src_def],
            a_ref["kg_cache"][src_ref],
            atol=0.0,
            rtol=0.0,
        )
        torch.testing.assert_close(a_def["output"], oracle_out, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(
            a_def["recurrent_state"][dst_def],
            oracle_final_state,
            atol=2e-3,
            rtol=2e-3,
        )
    finally:
        if r_ref is not None:
            r_ref.close()
        if s_ref is not None:
            s_ref.close()
        r_def.close()
        s_def.close()
        gc.collect()


def test_default_kda_recovery_wider_window_stays_block_v32():
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    session, result, state, _b, _c, _a, _src, _dst = _make_recovery_case(
        device=device, heads=32, max_seqs=4, columns=4, override=None
    )
    try:
        assert state.layout.recurrent_block_v == 32
    finally:
        result.close()
        session.close()
        gc.collect()
