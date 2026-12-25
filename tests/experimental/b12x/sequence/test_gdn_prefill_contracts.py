"""Regression tests for GDN prefill auxiliary safety, caches, and device scoping."""

from __future__ import annotations

import ast
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from b12x.sequence import gdn_prefill
from b12x.sequence.gdn_prefill import _parallel as par
from b12x.sequence.gdn_prefill import _parallel_kernels as pk
from b12x.sequence.gdn_prefill import _recurrent as rec

_REPO_ROOT = Path(__file__).resolve().parents[4]
_RECURRENT_PATH = (
    _REPO_ROOT
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "sequence"
    / "gdn_prefill"
    / "_recurrent.py"
)


class _FakeCudaTensor:
    """Minimal CPU-side stand-in with a synthetic CUDA device and strides."""

    def __init__(
        self,
        *,
        device: torch.device,
        dtype: torch.dtype,
        strides: tuple[int, ...] = (1,),
        ptr: int = 0x1000,
    ) -> None:
        self.device = device
        self.dtype = dtype
        self._strides = strides
        self._ptr = ptr

    def stride(self, dim: int = 0) -> int:
        return self._strides[dim]

    def data_ptr(self) -> int:
        return self._ptr


def test_clear_caches_clears_parallel_and_recurrent_caches():
    saved_programs = dict(rec._PROGRAMS)
    saved_parallel = dict(pk._CACHE)
    try:
        rec._PROGRAMS[("sentinel",)] = object()
        pk._CACHE[("sentinel",)] = object()
        gdn_prefill.clear_caches()
        assert len(rec._PROGRAMS) == 0
        assert len(pk._CACHE) == 0
    finally:
        rec._PROGRAMS.clear()
        rec._PROGRAMS.update(saved_programs)
        pk._CACHE.clear()
        pk._CACHE.update(saved_parallel)


def test_recurrent_fp32_tail_zeroing_uses_int64_indexing():
    tree = ast.parse(_RECURRENT_PATH.read_text())
    kernel_fn = None
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "_RecurrentPrefill":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "kernel":
                    kernel_fn = item
                    break
    assert kernel_fn is not None

    assigns = {
        target.id: node.value
        for node in kernel_fn.body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    assert "tail" in assigns
    assert "tail_elements" in assigns
    for name in ("tail", "tail_elements"):
        text = ast.unparse(assigns[name])
        assert "Int64" in text, f"{name} must widen to Int64: {text}"
        assert "Int32" not in text, f"{name} must not narrow to Int32: {text}"

    tail_loops = [
        node
        for node in kernel_fn.body
        if isinstance(node, ast.While)
        and isinstance(node.test, ast.Compare)
        and isinstance(node.test.left, ast.Name)
        and node.test.left.id == "tail"
    ]
    assert len(tail_loops) == 1
    loop_src = ast.unparse(tail_loops[0])
    assert "Int64" in loop_src
    assert "tail += Int64(" in loop_src


def test_compile_and_launch_scope_cuda_device_and_key_checkpoint_export(monkeypatch):
    target_device = torch.device("cuda", 1)
    active_devices: list[torch.device] = []
    compile_events: list[tuple[str, torch.device | None, object, object]] = []
    launch_events: list[tuple[str, torch.device | None, tuple]] = []

    @contextmanager
    def fake_cuda_device(dev):
        resolved = torch.device(dev)
        active_devices.append(resolved)
        try:
            yield
        finally:
            active_devices.pop()

    def fake_b12x_compile(kernel, *args, compile_spec=None, **kwargs):
        current = active_devices[-1] if active_devices else None
        spec_name = compile_spec.kernel_id if compile_spec is not None else "unknown"
        compile_events.append((spec_name, current, kernel, compile_spec))

        def _compiled(*call_args):
            launch_events.append(
                (spec_name, active_devices[-1] if active_devices else None, call_args)
            )

        return _compiled

    monkeypatch.setattr(torch.cuda, "device", fake_cuda_device)
    monkeypatch.setattr(rec, "b12x_compile", fake_b12x_compile)
    monkeypatch.setattr(rec, "current_cuda_stream", lambda: "stream-0")
    monkeypatch.setattr(rec, "_pointer", lambda tensor, dtype: ("ptr", dtype))
    monkeypatch.setattr(rec, "_fake", lambda dtype: ("fake", dtype))
    monkeypatch.setattr(rec, "attach_programs", lambda *args: None)
    monkeypatch.setattr(
        rec, "raise_if_kernel_resolution_frozen", lambda *args, **kwargs: None
    )

    monkeypatch.setattr(pk, "b12x_compile", fake_b12x_compile)
    monkeypatch.setattr(pk, "current_cuda_stream", lambda: "stream-0")
    monkeypatch.setattr(pk, "_pointer", lambda tensor, dtype: ("ptr", dtype))
    monkeypatch.setattr(pk, "_fake_pointer", lambda dtype: ("fake", dtype))
    monkeypatch.setattr(pk, "attach_programs", lambda *args: None)
    monkeypatch.setattr(
        pk, "raise_if_kernel_resolution_frozen", lambda *args, **kwargs: None
    )

    def _make_fake_binding(*, checkpoint_export: bool):
        bf16 = _FakeCudaTensor(
            device=target_device, dtype=torch.bfloat16, strides=(128, 1)
        )
        fp32 = _FakeCudaTensor(
            device=target_device, dtype=torch.float32, strides=(16384, 1)
        )
        i32 = _FakeCudaTensor(device=target_device, dtype=torch.int32, strides=(1,))
        inner = SimpleNamespace(
            cu_seqlens=i32,
            initial_state_indices=i32,
            final_state_indices=i32,
            checkpoint_state_indices=i32,
            checkpoint_offsets=i32,
            num_seqs=i32,
            num_tokens=i32,
        )
        parallel = SimpleNamespace(
            _state=SimpleNamespace(
                max_segments=6,
                segment_tokens=256,
                reuse_outputs=True,
            ),
            seq_segments=i32,
            accepted_seqs=i32,
            pool=fp32,
            packed_transfer=bf16,
            transfer_flags=i32,
            local_state=inner,
            transfer=inner,
            output=inner,
        )
        caps = SimpleNamespace(
            device=target_device,
            key_heads=8,
            value_heads=16,
            heads=16,
            max_seqs=4,
            qk_l2norm=True,
            checkpoint_export=checkpoint_export,
            null_state_index=0,
        )
        return SimpleNamespace(
            _state=SimpleNamespace(caps=caps, v_split=32),
            parallel=parallel,
            q=bf16,
            k=bf16,
            v=bf16,
            a=bf16,
            b=bf16,
            raw_g=bf16,
            raw_beta=bf16,
            A_log=fp32,
            dt_bias=bf16,
            recurrent_state=fp32,
            cu_seqlens=i32,
            initial_state_indices=i32,
            final_state_indices=i32,
            checkpoint_state_indices=i32,
            checkpoint_offsets=i32,
            num_seqs=i32,
            num_tokens=i32,
            output=bf16,
            token_capacity=512,
            seq_capacity=2,
        )

    saved_programs = dict(rec._PROGRAMS)
    saved_parallel = dict(pk._CACHE)
    rec._PROGRAMS.clear()
    pk._CACHE.clear()
    try:
        # 1. FP32 recurrent compile + launch device scoping.
        rec_binding = _make_fake_binding(checkpoint_export=True)
        (rec_launch,) = rec.compile_binding(rec_binding)
        assert len(compile_events) == 1
        spec_name, dev, _kernel, spec = compile_events[0]
        assert spec_name == "sequence.gdn_prefill.recurrent_fp32"
        assert dev == target_device
        assert spec.version == 3

        rec_launch(rec_binding, 0.125, 1e-6)
        assert len(launch_events) == 1
        assert launch_events[0][0] == "sequence.gdn_prefill.recurrent_fp32"
        assert launch_events[0][1] == target_device

        # 2. Parallel auxiliary compile + launch scoping and checkpoint_export key separation.
        compile_events.clear()
        launch_events.clear()
        b_false = _make_fake_binding(checkpoint_export=False)
        b_true = _make_fake_binding(checkpoint_export=True)
        aux_false = pk.compile_auxiliary(b_false)
        aux_true = pk.compile_auxiliary(b_true)
        assert aux_false is not aux_true
        assert len(compile_events) == 8

        expected_versions = {
            "sequence.gdn_prefill.partition": 5,
            "sequence.gdn_prefill.pack_transfer": 3,
            "sequence.gdn_prefill.boundaries": 5,
            "sequence.gdn_prefill.commit": 5,
        }
        false_specs = {}
        true_specs = {}
        for idx, (name, dev, kernel, spec) in enumerate(compile_events):
            assert dev == target_device
            assert spec.version == expected_versions[name]
            if idx < 4:
                false_specs[name] = (kernel, spec)
            else:
                true_specs[name] = (kernel, spec)

        assert false_specs["sequence.gdn_prefill.commit"][0].checkpoint_export is False
        assert true_specs["sequence.gdn_prefill.commit"][0].checkpoint_export is True
        for name in expected_versions:
            assert false_specs[name][1].hash_key != true_specs[name][1].hash_key

        aux_true.partition(b_true)
        aux_true.pack_transfer(b_true)
        aux_true.boundaries(b_true)
        aux_true.commit(b_true)
        assert [event[0] for event in launch_events] == [
            "sequence.gdn_prefill.partition",
            "sequence.gdn_prefill.pack_transfer",
            "sequence.gdn_prefill.boundaries",
            "sequence.gdn_prefill.commit",
        ]
        assert all(event[1] == target_device for event in launch_events)
        # Verify bound capacities are forwarded to partition, boundaries, and commit.
        assert launch_events[0][2][-3:-1] == (2, 512)
        assert launch_events[2][2][-2] == 2
        assert launch_events[3][2][-2] == 2

        # 3. _parallel.compile_binding and _parallel.run scope all pipeline stages to binding.output.device.
        stage_compile_devs: list[tuple[str, torch.device | None]] = []
        stage_run_devs: list[tuple[str, torch.device | None]] = []

        def _make_stage(stage_name: str):
            def _fn(*args):
                stage_run_devs.append(
                    (stage_name, active_devices[-1] if active_devices else None)
                )

            return _fn

        from b12x.sequence._shared.delta_prefill import _cute_kernels as shared_dk

        monkeypatch.setattr(
            shared_dk,
            "_compile_prologue",
            lambda b: (
                stage_compile_devs.append(
                    ("prologue", active_devices[-1] if active_devices else None)
                )
                or None,
                _make_stage("prologue"),
            ),
        )
        monkeypatch.setattr(
            shared_dk,
            "_compile_prepare",
            lambda b: (
                stage_compile_devs.append(
                    ("prepare", active_devices[-1] if active_devices else None)
                )
                or None,
                _make_stage("prepare"),
            ),
        )
        monkeypatch.setattr(
            shared_dk,
            "_compile_recurrence",
            lambda b, mode: (
                stage_compile_devs.append(
                    (
                        f"recurrence:{mode}",
                        active_devices[-1] if active_devices else None,
                    )
                )
                or None,
                _make_stage(f"recurrence:{mode}"),
            ),
        )
        programs = par.compile_binding(b_true)
        assert [name for name, _ in stage_compile_devs] == [
            "prologue",
            "prepare",
            "recurrence:2",
            "recurrence:4",
            "recurrence:5",
        ]
        assert all(dev == target_device for _, dev in stage_compile_devs)

        launch_events.clear()
        par.run(b_true, programs=programs, scale=0.125, eps=1e-6)
        assert [name for name, _ in stage_run_devs] == [
            "prologue",
            "prepare",
            "recurrence:2",
            "recurrence:4",
            "recurrence:5",
        ]
        assert all(dev == target_device for _, dev in stage_run_devs)
        assert len(launch_events) == 4
        assert all(event[1] == target_device for event in launch_events)
    finally:
        rec._PROGRAMS.clear()
        rec._PROGRAMS.update(saved_programs)
        pk._CACHE.clear()
        pk._CACHE.update(saved_parallel)


def _chunk_parallel_config(caps: gdn_prefill.Caps):
    from b12x.preparation.device import detect_device
    from b12x.sequence.gdn_prefill._tuning import TUNING as GDN_TUNING

    base_plan = gdn_prefill.plan(caps)
    dev_id = detect_device(0).identity
    choices = [
        cfg
        for _, cfg in GDN_TUNING.choices(base_plan.query, dev_id)
        if cfg.algorithm == "chunk_parallel"
    ]
    assert choices, "Expected at least one legal chunk_parallel configuration"
    return choices[0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_chunk_parallel_checkpoint_disabled_and_oob_offset_preserve_state_on_cuda():
    from b12x.testing.delta_prefill_cases import PrefillCase, make_inputs
    from tests.experimental.b12x.conftest import require_b12x

    require_b12x()

    case = PrefillCase("gdn", 16, 32, (640,))
    inp = make_inputs(case, device="cuda:0")
    base_slots = int(inp["recurrent_state"].shape[0])
    cp_slot = base_slots
    state_init = torch.cat(
        [
            inp["recurrent_state"],
            torch.zeros(
                (1, *inp["recurrent_state"].shape[1:]),
                dtype=torch.float32,
                device="cuda:0",
            ),
        ],
        dim=0,
    )

    def _run_variant(
        *,
        checkpoint_export: bool,
        checkpoint_offset: int,
        sentinel: float,
    ):
        caps = gdn_prefill.Caps(
            device="cuda:0",
            max_tokens=1024,
            max_seqs=1,
            max_state_slots=base_slots + 1,
            key_heads=16,
            value_heads=32,
            checkpoint_export=checkpoint_export,
            null_state_index=0,
        )
        cfg = _chunk_parallel_config(caps)
        plan = gdn_prefill.plan(caps, override=cfg)
        # Fill scratch with 0xFF so untouched FP32 pool slots decode as NaN.
        scratch = torch.full(
            (plan.scratch_specs()[0].nbytes,),
            0xFF,
            dtype=torch.uint8,
            device="cuda:0",
        )
        state = state_init.clone()
        state[cp_slot].fill_(sentinel)
        out = torch.full_like(inp["output"], float("nan"))
        cp_indices = torch.tensor([cp_slot], dtype=torch.int32, device="cuda:0")
        cp_offsets = torch.tensor(
            [checkpoint_offset], dtype=torch.int32, device="cuda:0"
        )
        kw = dict(inp)
        kw["a"] = kw.pop("raw_g")
        kw["b"] = kw.pop("raw_beta")
        kw["recurrent_state"] = state
        kw["output"] = out
        kw["checkpoint_state_indices"] = cp_indices
        kw["checkpoint_offsets"] = cp_offsets
        kw["scratch"] = scratch
        binding = gdn_prefill.bind(plan, **kw)
        gdn_prefill.run(binding)
        torch.cuda.synchronize()
        return out, state

    # 1. checkpoint_export=False must ignore positive checkpoint offsets and leave cp_slot intact.
    out_disabled, state_disabled = _run_variant(
        checkpoint_export=False,
        checkpoint_offset=32,
        sentinel=42.5,
    )
    assert torch.all(state_disabled[cp_slot] == 42.5)

    ref_state_disabled = state_init.clone()
    ref_state_disabled[cp_slot].fill_(42.5)
    ref_out = gdn_prefill.reference.prefill_gdn(
        inp["q"],
        inp["k"],
        inp["v"],
        inp["raw_g"],
        inp["raw_beta"],
        inp["A_log"],
        inp["dt_bias"],
        ref_state_disabled,
        inp["cu_seqlens"],
        inp["initial_state_indices"],
        inp["final_state_indices"],
        torch.tensor([cp_slot], dtype=torch.int32, device="cuda:0"),
        torch.tensor([0], dtype=torch.int32, device="cuda:0"),
        inp["num_seqs"],
        inp["num_tokens"],
        null_state_index=0,
    )
    torch.testing.assert_close(
        out_disabled.float(), ref_out.float(), atol=5e-2, rtol=5e-2
    )
    torch.testing.assert_close(state_disabled, ref_state_disabled, atol=5e-2, rtol=5e-2)

    # 2. checkpoint_export=True with aligned OOB offset (656), unaligned OOB (700), or unaligned in-range (17)
    # must preserve cp_slot instead of copying NaN scratch.
    for bad_offset in (656, 700, 17):
        out_bad, state_bad = _run_variant(
            checkpoint_export=True,
            checkpoint_offset=bad_offset,
            sentinel=-17.25,
        )
        assert torch.all(state_bad[cp_slot] == -17.25)
        torch.testing.assert_close(
            out_bad.float(), ref_out.float(), atol=5e-2, rtol=5e-2
        )

    # 3. checkpoint_export=True with in-bounds offset exports the expected checkpoint state.
    _, state_valid = _run_variant(
        checkpoint_export=True,
        checkpoint_offset=32,
        sentinel=-17.25,
    )
    ref_state_valid = state_init.clone()
    ref_state_valid[cp_slot].fill_(-17.25)
    gdn_prefill.reference.prefill_gdn(
        inp["q"],
        inp["k"],
        inp["v"],
        inp["raw_g"],
        inp["raw_beta"],
        inp["A_log"],
        inp["dt_bias"],
        ref_state_valid,
        inp["cu_seqlens"],
        inp["initial_state_indices"],
        inp["final_state_indices"],
        torch.tensor([cp_slot], dtype=torch.int32, device="cuda:0"),
        torch.tensor([32], dtype=torch.int32, device="cuda:0"),
        inp["num_seqs"],
        inp["num_tokens"],
        null_state_index=0,
    )
    assert torch.isfinite(state_valid[cp_slot]).all()
    assert not torch.all(state_valid[cp_slot] == -17.25)
    torch.testing.assert_close(
        state_valid[cp_slot], ref_state_valid[cp_slot], atol=5e-2, rtol=5e-2
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_chunk_parallel_clamps_device_counts_to_bound_capacities_on_cuda():
    from b12x.testing.delta_prefill_cases import PrefillCase, make_inputs
    from tests.experimental.b12x.conftest import require_b12x

    require_b12x()

    # Plan for a larger capacity than the bound tensors (max_tokens=1024, max_seqs=4).
    case = PrefillCase("gdn", 16, 32, (320, 192))
    inp = make_inputs(case, device="cuda:0")
    # Allocate enough state slots for seq 0 (init/final=1, cp=4) and decoy seq 1 (init=2, final=3, cp=5).
    state_template = torch.zeros(
        (6, 32, 128, 128), dtype=torch.float32, device="cuda:0"
    )
    state_template[1].copy_(inp["recurrent_state"][1])
    state_template[2].copy_(inp["recurrent_state"][2])
    state_template[3].fill_(99.0)
    state_template[5].fill_(-88.0)

    caps = gdn_prefill.Caps(
        device="cuda:0",
        max_tokens=1024,
        max_seqs=4,
        max_state_slots=6,
        key_heads=16,
        value_heads=32,
        checkpoint_export=True,
        null_state_index=0,
    )
    cfg = _chunk_parallel_config(caps)
    plan = gdn_prefill.plan(caps, override=cfg)
    scratch = torch.full(
        (plan.scratch_specs()[0].nbytes,),
        0xFF,
        dtype=torch.uint8,
        device="cuda:0",
    )

    # Backing buffers hold a plausible decoy sequence 1 right past the bound seq_capacity=1 slice.
    cu_backing = torch.tensor([0, 320, 512], dtype=torch.int32, device="cuda:0")
    init_backing = torch.tensor([1, 2], dtype=torch.int32, device="cuda:0")
    final_backing = torch.tensor([1, 3], dtype=torch.int32, device="cuda:0")
    cp_backing = torch.tensor([4, 5], dtype=torch.int32, device="cuda:0")
    off_backing = torch.tensor([32, 32], dtype=torch.int32, device="cuda:0")

    def _run_bound(live_seqs: int, live_tokens: int):
        state = state_template.clone()
        out = torch.full_like(inp["output"], float("nan"))
        binding = gdn_prefill.bind(
            plan,
            scratch=scratch,
            q=inp["q"],
            k=inp["k"],
            v=inp["v"],
            a=inp["raw_g"],
            b=inp["raw_beta"],
            A_log=inp["A_log"],
            dt_bias=inp["dt_bias"],
            recurrent_state=state,
            cu_seqlens=cu_backing[:2],
            initial_state_indices=init_backing[:1],
            final_state_indices=final_backing[:1],
            checkpoint_state_indices=cp_backing[:1],
            checkpoint_offsets=off_backing[:1],
            num_seqs=torch.tensor([live_seqs], dtype=torch.int32, device="cuda:0"),
            num_tokens=torch.tensor([live_tokens], dtype=torch.int32, device="cuda:0"),
            output=out,
        )
        assert binding.seq_capacity == 1
        assert binding.token_capacity == 512
        gdn_prefill.run(binding)
        torch.cuda.synchronize()
        return out, state, binding

    out_clean, state_clean, _ = _run_bound(live_seqs=1, live_tokens=320)
    out_clamped, state_clamped, binding_clamped = _run_bound(
        live_seqs=2, live_tokens=900
    )

    # Oversized device counts must clamp to (seq_capacity=1, token_capacity=512) and never touch decoy slots or tail tokens.
    assert int(binding_clamped.parallel.output.num_tokens.item()) == 512
    assert int(binding_clamped.parallel.accepted_seqs.item()) == 1
    assert torch.all(state_clamped[3] == 99.0)
    assert torch.all(state_clamped[5] == -88.0)
    assert torch.equal(out_clamped[:320], out_clean[:320])
    assert torch.isnan(out_clamped[320:]).all()
    assert torch.equal(state_clamped, state_clean)

    # Valid padded num_tokens > cu[live] must end segment 0 at cu[1]=320, not 512.
    out_padded, state_padded, _ = _run_bound(live_seqs=1, live_tokens=512)
    assert torch.equal(out_padded[:320], out_clean[:320])
    assert torch.isnan(out_padded[320:]).all()
    assert torch.equal(state_padded, state_clean)

    # Zero and negative live counts must be clean no-ops preserving all state and output.
    for bad_seqs, bad_tokens in ((0, 0), (-1, -5)):
        out_noop, state_noop, _ = _run_bound(live_seqs=bad_seqs, live_tokens=bad_tokens)
        assert torch.equal(state_noop, state_template)
        assert torch.isnan(out_noop).all()

    # An out-of-bounds trailing sequence must be skipped without corrupting the valid preceding sequence.
    state_oob_seq = state_template.clone()
    out_oob_seq = torch.full_like(inp["output"], float("nan"))
    binding_oob_seq = gdn_prefill.bind(
        plan,
        scratch=scratch,
        q=inp["q"],
        k=inp["k"],
        v=inp["v"],
        a=inp["raw_g"],
        b=inp["raw_beta"],
        A_log=inp["A_log"],
        dt_bias=inp["dt_bias"],
        recurrent_state=state_oob_seq,
        cu_seqlens=torch.tensor([0, 320, 9999], dtype=torch.int32, device="cuda:0"),
        initial_state_indices=init_backing,
        final_state_indices=final_backing,
        checkpoint_state_indices=cp_backing,
        checkpoint_offsets=off_backing,
        num_seqs=torch.tensor([2], dtype=torch.int32, device="cuda:0"),
        num_tokens=torch.tensor([512], dtype=torch.int32, device="cuda:0"),
        output=out_oob_seq,
    )
    gdn_prefill.run(binding_oob_seq)
    torch.cuda.synchronize()
    assert int(binding_oob_seq.parallel.accepted_seqs.item()) == 1
    assert torch.all(state_oob_seq[3] == 99.0)
    assert torch.all(state_oob_seq[5] == -88.0)
    assert torch.equal(out_oob_seq[:320], out_clean[:320])
    assert torch.isnan(out_oob_seq[320:]).all()
    assert torch.equal(state_oob_seq, state_clean)

    # A malformed middle interval [320, 128) must stop the accepted prefix before a later empty [128, 128) sequence,
    # leaving that trailing empty sequence's final-state slot sentinel untouched.
    state_bad_mid = state_template.clone()
    state_bad_mid[5].fill_(-77.5)
    out_bad_mid = torch.full_like(inp["output"], float("nan"))
    binding_bad_mid = gdn_prefill.bind(
        plan,
        scratch=scratch,
        q=inp["q"],
        k=inp["k"],
        v=inp["v"],
        a=inp["raw_g"],
        b=inp["raw_beta"],
        A_log=inp["A_log"],
        dt_bias=inp["dt_bias"],
        recurrent_state=state_bad_mid,
        cu_seqlens=torch.tensor([0, 320, 128, 128], dtype=torch.int32, device="cuda:0"),
        initial_state_indices=torch.tensor(
            [1, 2, 2], dtype=torch.int32, device="cuda:0"
        ),
        final_state_indices=torch.tensor([1, 3, 5], dtype=torch.int32, device="cuda:0"),
        checkpoint_state_indices=torch.tensor(
            [4, 0, 0], dtype=torch.int32, device="cuda:0"
        ),
        checkpoint_offsets=torch.tensor([32, 0, 0], dtype=torch.int32, device="cuda:0"),
        num_seqs=torch.tensor([3], dtype=torch.int32, device="cuda:0"),
        num_tokens=torch.tensor([320], dtype=torch.int32, device="cuda:0"),
        output=out_bad_mid,
    )
    gdn_prefill.run(binding_bad_mid)
    torch.cuda.synchronize()
    assert int(binding_bad_mid.parallel.accepted_seqs.item()) == 1
    assert torch.all(state_bad_mid[3] == 99.0)
    assert torch.all(state_bad_mid[5] == -77.5)
    assert torch.equal(out_bad_mid[:320], out_clean[:320])
    assert torch.isnan(out_bad_mid[320:]).all()

    # Control: an empty sequence INSIDE the accepted prefix [0, 320, 320] still copies its initial state into its final slot.
    state_empty_ok = state_template.clone()
    out_empty_ok = torch.full_like(inp["output"], float("nan"))
    binding_empty_ok = gdn_prefill.bind(
        plan,
        scratch=scratch,
        q=inp["q"],
        k=inp["k"],
        v=inp["v"],
        a=inp["raw_g"],
        b=inp["raw_beta"],
        A_log=inp["A_log"],
        dt_bias=inp["dt_bias"],
        recurrent_state=state_empty_ok,
        cu_seqlens=torch.tensor([0, 320, 320], dtype=torch.int32, device="cuda:0"),
        initial_state_indices=init_backing,
        final_state_indices=final_backing,
        checkpoint_state_indices=torch.tensor(
            [4, 0], dtype=torch.int32, device="cuda:0"
        ),
        checkpoint_offsets=torch.tensor([32, 0], dtype=torch.int32, device="cuda:0"),
        num_seqs=torch.tensor([2], dtype=torch.int32, device="cuda:0"),
        num_tokens=torch.tensor([320], dtype=torch.int32, device="cuda:0"),
        output=out_empty_ok,
    )
    gdn_prefill.run(binding_empty_ok)
    torch.cuda.synchronize()
    assert int(binding_empty_ok.parallel.accepted_seqs.item()) == 2
    assert torch.equal(state_empty_ok[3], state_template[2])
    assert torch.equal(out_empty_ok[:320], out_clean[:320])
    assert torch.isnan(out_empty_ok[320:]).all()
