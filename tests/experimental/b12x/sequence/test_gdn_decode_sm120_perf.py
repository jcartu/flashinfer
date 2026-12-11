"""Targeted tests for SM120 vectorized GDN decode, CuTe gated RMSNorm, and SM120 PDL chaining."""

from __future__ import annotations

import pytest
import torch

from b12x._lib.intrinsics.arch import get_sm_version
from b12x._lib.program_cache import PreparationProgramCache
from b12x.preparation import PreparationSession, PreparedCall
from b12x.sequence import gdn_decode

_CUDA_REQUIRED = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required for GDN decode tests"
)


def _reference_qwen(binding, state_buf: torch.Tensor, *, eps: float = 1.0e-6):
    caps = binding._state.caps
    return gdn_decode.reference.decode(
        binding.mixed_qkv,
        binding.a,
        binding.b,
        binding.z,
        binding.A_log,
        binding.dt_bias,
        binding.norm_weight,
        state_buf,
        binding.query_start_loc,
        binding.num_accepted_tokens,
        binding.state_indices,
        binding.num_seqs,
        binding.num_tokens,
        key_heads=caps.key_heads,
        value_heads=caps.value_heads,
        gate_activation=caps.gate_activation,
        eps=eps,
        qk_l2norm=caps.qk_l2norm,
        null_state_index=caps.null_state_index,
    )


def _make_qwen_tensors(
    *,
    lengths=(1, 1, 1, 1),
    key_heads=4,
    value_heads=8,
    state_dtype=torch.bfloat16,
    norm_weight_dtype=torch.bfloat16,
    gate_activation="silu",
    pad_state_elems=0,
    pad_mixed_elems=0,
    pad_out_elems=0,
    pad_z_elems=0,
    offset_base_elems=0,
    device="cuda",
):
    torch.manual_seed(17)
    max_seqs = len(lengths)
    cols = max(lengths)
    max_tokens = sum(lengths)
    max_slots = max_seqs * (cols + 1) + 2
    width = (2 * key_heads + value_heads) * 128

    off = int(offset_base_elems)
    mixed_raw = (
        torch.randn(
            max_tokens,
            width + pad_mixed_elems + off,
            device=device,
            dtype=torch.bfloat16,
        )
        * 0.25
    )
    mixed_qkv = mixed_raw[:, off : off + width]
    a = (
        torch.randn(max_tokens, value_heads, device=device, dtype=torch.bfloat16) * 0.25
        - 1.0
    )
    b = torch.randn(max_tokens, value_heads, device=device, dtype=torch.bfloat16) * 0.25
    z_raw = (
        torch.randn(
            max_tokens,
            value_heads * 128 + pad_z_elems + off,
            device=device,
            dtype=torch.bfloat16,
        )
        * 0.25
    )
    z = z_raw[:, off : off + value_heads * 128].view(max_tokens, value_heads, 128)
    A_log = torch.randn(value_heads, device=device, dtype=torch.float32) * 0.2 - 1.0
    dt_bias = torch.randn(value_heads, device=device, dtype=torch.bfloat16) * 0.2
    nw_raw = torch.randn(128 + off, device=device, dtype=norm_weight_dtype) * 0.25 + 1.0
    norm_weight = nw_raw[off : off + 128]

    slot_elems = value_heads * 128 * 128
    state_raw = (
        torch.randn(
            max_slots,
            slot_elems + pad_state_elems + off,
            device=device,
            dtype=state_dtype,
        )
        * 0.1
    )
    state = state_raw[:, off : off + slot_elems].view(max_slots, value_heads, 128, 128)

    cu = [0]
    for n in lengths:
        cu.append(cu[-1] + n)
    query_start_loc = torch.tensor(cu, device=device, dtype=torch.int32)
    num_accepted_tokens = torch.ones(max_seqs, device=device, dtype=torch.int32)
    state_indices = torch.arange(
        1, 1 + max_seqs * cols, device=device, dtype=torch.int32
    ).view(max_seqs, cols)
    num_seqs = torch.tensor([max_seqs], device=device, dtype=torch.int32)
    num_tokens = torch.tensor([max_tokens], device=device, dtype=torch.int32)
    out_raw = torch.empty(
        max_tokens,
        value_heads * 128 + pad_out_elems + off,
        device=device,
        dtype=torch.bfloat16,
    )
    out = out_raw[:, off : off + value_heads * 128].view(max_tokens, value_heads, 128)

    caps = gdn_decode.Caps(
        device=out.device,
        max_tokens=max_tokens,
        max_seqs=max_seqs,
        max_state_slots=max_slots,
        key_heads=key_heads,
        value_heads=value_heads,
        state_index_columns=cols,
        state_dtype=state_dtype,
        gate_activation=gate_activation,
        qk_l2norm=True,
        null_state_index=0,
    )
    tensors = dict(
        mixed_qkv=mixed_qkv,
        a=a,
        b=b,
        z=z,
        A_log=A_log,
        dt_bias=dt_bias,
        norm_weight=norm_weight,
        recurrent_state=state,
        query_start_loc=query_start_loc,
        num_accepted_tokens=num_accepted_tokens,
        state_indices=state_indices,
        num_seqs=num_seqs,
        num_tokens=num_tokens,
        output=out,
    )
    return caps, tensors


@_CUDA_REQUIRED
@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("lengths", [(1, 1, 1, 1), (3, 2, 3, 1)])
@pytest.mark.parametrize("norm_weight_dtype", [torch.bfloat16, torch.float32])
def test_qwen_unaligned_strides_and_vector_fallbacks(
    state_dtype, lengths, norm_weight_dtype
):
    # Odd padding breaks 16B/8B stride alignment on state, mixed_qkv, output, and z
    # so every scalar fallback path in _PackedRecurrentQwenKernel and _GatedRmsNormKernel executes.
    caps, tensors = _make_qwen_tensors(
        lengths=lengths,
        state_dtype=state_dtype,
        norm_weight_dtype=norm_weight_dtype,
        gate_activation="silu",
        pad_state_elems=1,
        pad_mixed_elems=1,
        pad_out_elems=1,
        pad_z_elems=1,
        offset_base_elems=1,
    )
    inv = gdn_decode.invocation_from_tensors(caps, **tensors)
    plan = gdn_decode.plan(caps, invocation=inv)
    scratch = torch.empty(
        plan.memory_requirements().scratch_nbytes, dtype=torch.uint8, device="cuda"
    )
    init_state = tensors["recurrent_state"].clone()
    with PreparationSession(
        device=caps.device, autotune=False, compile_workers=1
    ) as session:
        session.prepare(
            (
                plan.request(
                    name="gdn_unaligned",
                    prepare_call=lambda s: PreparedCall(
                        run=lambda: s.run(s.bind(scratch=scratch, **tensors))
                    ),
                ),
            )
        )
        session.freeze()
        tensors["recurrent_state"].copy_(init_state)
        binding = gdn_decode.bind(plan, scratch=scratch, **tensors)
        expected_state = init_state.clone()
        expected_out = _reference_qwen(binding, expected_state)
        gdn_decode.run(binding)
        torch.cuda.synchronize()
        torch.testing.assert_close(binding.output, expected_out, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(
            binding.recurrent_state, expected_state, atol=2e-2, rtol=2e-2
        )


@_CUDA_REQUIRED
def test_qwen_pdl_toggle_cache_isolation_and_zero_live_safety(monkeypatch):
    from b12x.sequence.gdn_decode._cute_kernels import clear_packed_recurrent_qwen_cache
    from b12x.sequence.gdn_decode._preparation import compile_decode
    from b12x.sequence.gdn_decode._tuning import TUNING

    clear_packed_recurrent_qwen_cache()
    try:
        caps, tensors = _make_qwen_tensors(
            lengths=(2, 1, 2, 1), state_dtype=torch.bfloat16, gate_activation="sigmoid"
        )
        inv = gdn_decode.invocation_from_tensors(caps, **tensors)
        plan = gdn_decode.plan(caps, invocation=inv)
        query = plan.query
        config = TUNING.default_config(query, caps.device)
        q_payload = query.to_dict()
        c_payload = TUNING.encode_config(config)
        ordinal = caps.device.index
        scratch = torch.empty(
            plan.memory_requirements().scratch_nbytes, dtype=torch.uint8, device="cuda"
        )
        init_state = tensors["recurrent_state"].clone()

        with PreparationProgramCache().activate():
            monkeypatch.setenv("B12X_GDN_DECODE_PDL", "0")
            p0 = compile_decode(q_payload, c_payload, ordinal)

            monkeypatch.setenv("B12X_GDN_DECODE_PDL", "1")
            p1 = compile_decode(q_payload, c_payload, ordinal)
            if get_sm_version(caps.device) >= 120:
                assert p1["recurrent"] is not p0["recurrent"]
                assert p1["norm"] is not p0["norm"]
            else:
                assert p1["recurrent"] is p0["recurrent"]
                assert p1["norm"] is p0["norm"]

            monkeypatch.setenv("B12X_GDN_DECODE_PDL", "0")
            p0_again = compile_decode(q_payload, c_payload, ordinal)
            assert p0_again is p0
            assert p0_again["recurrent"] is p0["recurrent"]
            assert p0_again["norm"] is p0["norm"]

        # Verify parity & zero-live-token / zero-live-seq deadlock-free execution for both PDL=0 and PDL=1.
        for pdl_val in ("0", "1"):
            monkeypatch.setenv("B12X_GDN_DECODE_PDL", pdl_val)
            with PreparationSession(
                device=caps.device, autotune=False, compile_workers=1
            ) as session:
                session.prepare(
                    (
                        plan.request(
                            name=f"gdn_pdl_{pdl_val}",
                            prepare_call=lambda s: PreparedCall(
                                run=lambda: s.run(s.bind(scratch=scratch, **tensors))
                            ),
                        ),
                    )
                )
                session.freeze()
                tensors["recurrent_state"].copy_(init_state)
                tensors["num_seqs"].fill_(4)
                tensors["num_tokens"].fill_(6)
                binding = gdn_decode.bind(plan, scratch=scratch, **tensors)
                expected_state = init_state.clone()
                expected_out = _reference_qwen(binding, expected_state)
                gdn_decode.run(binding)
                torch.cuda.synchronize()
                torch.testing.assert_close(
                    binding.output, expected_out, atol=2e-2, rtol=2e-2
                )
                torch.testing.assert_close(
                    binding.recurrent_state, expected_state, atol=2e-2, rtol=2e-2
                )
                # Zero or negative live tokens must zero output cleanly without PDL deadlock or OOB.
                for edge_tokens in (0, -1):
                    tensors["num_seqs"].zero_()
                    tensors["num_tokens"].fill_(edge_tokens)
                    tensors["output"].fill_(7.0)
                    gdn_decode.run(binding)
                    torch.cuda.synchronize()
                    assert (tensors["output"] == 0).all()
                # num_tokens exceeding token_capacity must clamp safely to capacity.
                tensors["recurrent_state"].copy_(init_state)
                tensors["num_seqs"].fill_(4)
                tensors["num_tokens"].fill_(64)
                gdn_decode.run(binding)
                torch.cuda.synchronize()
                torch.testing.assert_close(
                    binding.output, expected_out, atol=2e-2, rtol=2e-2
                )
    finally:
        clear_packed_recurrent_qwen_cache()


@_CUDA_REQUIRED
def test_qwen_multi_work_iteration_pdl(monkeypatch):
    # 17 sequences x 24 value heads -> 17 * 24 * 4 = 1632 > _MAX_WORK_CTAS (1536),
    # exercising the work_iteration > 0 CTA barrier path under PDL=1.
    monkeypatch.setenv("B12X_GDN_DECODE_PDL", "1")
    caps, tensors = _make_qwen_tensors(
        lengths=(1,) * 17,
        key_heads=8,
        value_heads=24,
        state_dtype=torch.bfloat16,
        norm_weight_dtype=torch.bfloat16,
        gate_activation="silu",
    )
    inv = gdn_decode.invocation_from_tensors(caps, **tensors)
    plan = gdn_decode.plan(caps, invocation=inv)
    scratch = torch.empty(
        plan.memory_requirements().scratch_nbytes, dtype=torch.uint8, device="cuda"
    )
    init_state = tensors["recurrent_state"].clone()
    with PreparationSession(
        device=caps.device, autotune=False, compile_workers=1
    ) as session:
        session.prepare(
            (
                plan.request(
                    name="gdn_multi_iter_pdl",
                    prepare_call=lambda s: PreparedCall(
                        run=lambda: s.run(s.bind(scratch=scratch, **tensors))
                    ),
                ),
            )
        )
        session.freeze()
        tensors["recurrent_state"].copy_(init_state)
        binding = gdn_decode.bind(plan, scratch=scratch, **tensors)
        expected_state = init_state.clone()
        expected_out = _reference_qwen(binding, expected_state)
        gdn_decode.run(binding)
        torch.cuda.synchronize()
        torch.testing.assert_close(binding.output, expected_out, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(
            binding.recurrent_state, expected_state, atol=2e-2, rtol=2e-2
        )


def test_qwen_compile_specs_exclude_device_index_cpu(monkeypatch):
    import types

    from b12x.sequence.gdn_decode import _cute_kernels

    captured: list[tuple[str, object]] = []

    def fake_b12x_compile(kernel, *args, compile_spec=None, **kwargs):
        captured.append((compile_spec.kernel_id, compile_spec))
        return lambda *a: None

    monkeypatch.setattr(_cute_kernels, "_KERNEL_CACHE", {})
    monkeypatch.setattr(_cute_kernels, "_NORM_TENSOR_CACHE", {})
    monkeypatch.setattr(_cute_kernels, "b12x_compile", fake_b12x_compile)
    monkeypatch.setattr(_cute_kernels, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(_cute_kernels, "attach_programs", lambda fn, *a: fn)

    def _fake_binding(ordinal: int):
        dev = torch.device("cuda", ordinal)
        caps = types.SimpleNamespace(
            key_head_dim=128,
            value_head_dim=128,
            max_seqs=4,
            max_tokens=16,
            state_index_columns=4,
            key_heads=8,
            value_heads=24,
            qk_l2norm=True,
            null_state_index=None,
            gate_activation="sigmoid",
        )
        state = types.SimpleNamespace(
            dtype=torch.bfloat16,
            stride=lambda: (24 * 128 * 128, 128 * 128, 128, 1),
        )
        binding = types.SimpleNamespace(
            _state=types.SimpleNamespace(caps=caps),
            output=types.SimpleNamespace(device=dev),
            recurrent_state=state,
            state_indices=types.SimpleNamespace(dtype=torch.int32),
            A_log=types.SimpleNamespace(dtype=torch.float32),
            dt_bias=types.SimpleNamespace(dtype=torch.float32),
            norm_weight=types.SimpleNamespace(dtype=torch.bfloat16),
        )
        return binding

    monkeypatch.setattr(_cute_kernels, "Binding", types.SimpleNamespace)
    k0, _ = _cute_kernels._compile(_fake_binding(0), use_pdl=True)
    k1, _ = _cute_kernels._compile(_fake_binding(1), use_pdl=True)
    assert k0[0] == 0 and k1[0] == 1 and k0[1:] == k1[1:]

    nk0, _ = _cute_kernels._compile_norm_tensors(
        device_index=0,
        max_tokens=16,
        value_heads=24,
        gate_activation="sigmoid",
        norm_weight_dtype=torch.bfloat16,
        norm_fp32=False,
        use_pdl=True,
    )
    nk1, _ = _cute_kernels._compile_norm_tensors(
        device_index=1,
        max_tokens=16,
        value_heads=24,
        gate_activation="sigmoid",
        norm_weight_dtype=torch.bfloat16,
        norm_fp32=False,
        use_pdl=True,
    )
    assert nk0[0] == 0 and nk1[0] == 1 and nk0[1:] == nk1[1:]

    rec_specs = [
        spec
        for kid, spec in captured
        if kid == "sequence.gdn_decode.packed_recurrent_qwen"
    ]
    norm_specs = [
        spec for kid, spec in captured if kid == "sequence.gdn_decode.gated_rmsnorm"
    ]
    assert len(rec_specs) == 2 and len(norm_specs) == 2
    assert rec_specs[0].hash_key == rec_specs[1].hash_key
    assert rec_specs[0].json_key == rec_specs[1].json_key
    assert norm_specs[0].hash_key == norm_specs[1].hash_key
    assert norm_specs[0].json_key == norm_specs[1].json_key


def test_gdn_decode_meta_and_benchmark_sm120_cases_cpu():
    from benchmarks.experimental.b12x import benchmark_gdn_decode as bench

    assert "CuTeDSL for both recurrence and gated RMSNorm" in gdn_decode.META.notes
    assert "Triton is used only for the gated RMSNorm" not in gdn_decode.META.notes

    assert bench.select_cases("all") == bench.QWEN38_GDN_CASES
    sm120_cases = bench.select_cases("sm120-perf")
    assert len(sm120_cases) == 15
    names = {c.name for c in sm120_cases}
    assert "qk8-v24-spec4-bs16-bf16" in names
    assert "qk8-v24-decode-bs64-bf16" in names
    assert "qk16-v48-decode-bs1-fp32" in names
    assert (
        bench.select_cases("qk8-v24-decode-bs16-bf16")[0].state_dtype == torch.bfloat16
    )
