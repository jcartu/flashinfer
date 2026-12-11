"""CPU contract and SM120 GPU bit-exact parity tests for warp_hist_topk_dsa."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest
import torch

from b12x.attention.warp_hist_topk_dsa import (
    SUPPORTED_SCORE_DTYPES,
    SUPPORTED_TOPK,
    SplitCoarseHistKernel,
    SplitFilterAndGatherKernel,
    WarpHistTopkDsaSingleKernel,
    _COARSE_BINS,
    _SMEM_EQ_CAP,
    _THREADS,
    _WS_EQ_CAP,
    _check_no_overlap,
    allocate_warp_hist_topk_outputs,
    allocate_warp_hist_topk_workspace,
    choose_num_splits,
    compile_warp_hist_topk_dsa,
    fused_radix_topk_page_gather,
    score_to_order_key_u32_cpu,
    warp_hist_topk_dsa_reference,
)


def _require_sm120() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for SM120 warp_hist_topk_dsa tests")
    major, _ = torch.cuda.get_device_capability()
    if major < 12:
        pytest.skip(f"SM120+ required, got SM{major}x")
    return torch.device("cuda", torch.cuda.current_device())


def _make_page_table(
    num_requests: int,
    max_seq_len: int,
    page_size: int,
    *,
    seed: int = 123,
    device: torch.device | str = "cpu",
    inject_unmapped: bool = False,
) -> torch.Tensor:
    max_pages = max(1, (max_seq_len + page_size - 1) // page_size)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    pool_pages = num_requests * max_pages + 64
    perm = torch.randperm(pool_pages, generator=gen, dtype=torch.int32)
    pt = perm[: num_requests * max_pages].view(num_requests, max_pages).clone()
    if inject_unmapped and max_pages >= 4:
        pt[:, max_pages // 2] = -1
    return pt.to(device)


def _assert_outputs_equal(got, ref) -> None:
    assert torch.equal(got.selected_counts.cpu(), ref.selected_counts)
    assert torch.equal(got.q2k_indices.cpu(), ref.q2k_indices)
    if ref.logical_indices is not None:
        assert got.logical_indices is not None
        assert torch.equal(got.logical_indices.cpu(), ref.logical_indices)
    if ref.scores is not None:
        assert got.scores is not None
        assert torch.equal(
            got.scores.cpu().view(torch.uint32),
            ref.scores.view(torch.uint32),
        )


# =============================================================================
# CPU-Safe Contract, Key-Monotonicity, AST, Aliasing, and Oracle Tests
# =============================================================================


def test_order_preserving_fp32_key_monotonicity_and_specials_cpu() -> None:
    """Verify strict IEEE-754 order preservation, -0.0 == +0.0, and NaN/-inf masking."""
    fmax = torch.finfo(torch.float32).max
    fmin_pos = torch.finfo(torch.float32).tiny
    subnorm = float(torch.tensor(1e-42, dtype=torch.float32).item())

    ordered = [
        -fmax,
        -1e10,
        -1.5,
        -1.0,
        -fmin_pos,
        -subnorm,
        0.0,
        subnorm,
        fmin_pos,
        1.0,
        1.0 + 2.0**-23,
        1.5,
        1e10,
        fmax,
        float("inf"),
    ]
    keys = []
    for v in ordered:
        ok, k = score_to_order_key_u32_cpu(v)
        assert ok, f"expected valid for {v}"
        keys.append(k)
    assert keys == sorted(keys)
    assert len(set(keys)) == len(keys)

    # -0.0 and +0.0 MUST canonicalize to the exact same key so lower index wins!
    ok_neg0, k_neg0 = score_to_order_key_u32_cpu(-0.0)
    ok_pos0, k_pos0 = score_to_order_key_u32_cpu(0.0)
    assert ok_neg0 and ok_pos0 and k_neg0 == k_pos0

    # NaN and -inf MUST be masked invalid.
    for bad in (float("nan"), float("-inf")):
        ok, _ = score_to_order_key_u32_cpu(bad)
        assert not ok


def test_ast_pdl_smem_budget_and_aliasing_cpu() -> None:
    """Verify PDL AST contracts, static SMEM < 48 KiB, constructor bounds, and aliasing."""
    mod_path = Path(inspect.getfile(WarpHistTopkDsaSingleKernel))
    tree = ast.parse(mod_path.read_text(), filename=str(mod_path))

    def _pdl_lines(cls_name: str) -> tuple[list[int], list[int]]:
        waits: list[int] = []
        launches: list[int] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == cls_name:
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == "kernel":
                        for sub in ast.walk(item):
                            if isinstance(sub, ast.Call) and isinstance(
                                sub.func, ast.Attribute
                            ):
                                if sub.func.attr == "griddepcontrol_wait":
                                    waits.append(sub.lineno)
                                elif (
                                    sub.func.attr == "griddepcontrol_launch_dependents"
                                ):
                                    launches.append(sub.lineno)
        return waits, launches

    # Single-launch kernel: entry wait < exit launch_dependents.
    w1, l1 = _pdl_lines("WarpHistTopkDsaSingleKernel")
    assert len(w1) == 1 and len(l1) == 1 and w1[0] < l1[0]
    # Phase 1 (SplitCoarseHistKernel): entry wait only (retires naturally before Phase 2).
    w2, l2 = _pdl_lines("SplitCoarseHistKernel")
    assert len(w2) == 1 and len(l2) == 0
    # Phase 2 (SplitFilterAndGatherKernel): entry wait < exit launch_dependents (waits for Phase 1 ws_hist!).
    w3, l3 = _pdl_lines("SplitFilterAndGatherKernel")
    assert len(w3) == 1 and len(l3) == 1 and w3[0] < l3[0]

    # Static SMEM budget for worst-case K=2048 stays strictly under 48 KiB!
    single_smem_bytes = (
        _COARSE_BINS * 4
        + _THREADS * 4
        + max(SUPPORTED_TOPK) * 4
        + _SMEM_EQ_CAP * 8
        + 16 * 4
    )
    phase1_smem_bytes = _COARSE_BINS * 4
    phase2_smem_bytes = (
        _COARSE_BINS * 4 + _THREADS * 4 + max(SUPPORTED_TOPK) * 4 + 16 * 4
    )
    assert single_smem_bytes < 48 * 1024
    assert phase1_smem_bytes <= 8 * 1024
    assert phase2_smem_bytes < 24 * 1024

    # Constructor & helper bounds.
    with pytest.raises(ValueError, match="topk"):
        WarpHistTopkDsaSingleKernel(topk=300)
    with pytest.raises(ValueError, match="score_dtype"):
        WarpHistTopkDsaSingleKernel(topk=512, score_dtype="int8")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="score_dtype"):
        SplitCoarseHistKernel(score_dtype="float64")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="topk"):
        SplitFilterAndGatherKernel(topk=64)

    assert choose_num_splits(1, 16384) == 1
    assert choose_num_splits(32, 262144) == 1
    assert choose_num_splits(32, 1048576) == 4
    assert choose_num_splits(128, 1048576) == 2
    assert 4 <= choose_num_splits(1, 1048576) <= 32
    assert 2 <= choose_num_splits(4, 262144) <= 32

    # Overlap guard catches output-output and output-input aliasing.
    buf = torch.zeros((64,), dtype=torch.int32)
    a, b, c = buf[:32], buf[16:48], buf[32:64]
    _check_no_overlap((("a", a), ("c", c)), ())
    with pytest.raises(ValueError, match="must not overlap"):
        _check_no_overlap((("a", a), ("b", b)), ())
    with pytest.raises(ValueError, match="must not overlap input"):
        _check_no_overlap((("a", a),), (("b", b),))


def test_reference_oracle_ties_specials_seq_lens_and_page_gather_cpu() -> None:
    """Exercise all reference semantics: ties, -0.0/+0.0, NaN/-inf/+inf, N<K, N=0, unmapped pages."""
    batch, max_n, topk, page_size = 7, 512, 128, 16
    scores = torch.full((batch, max_n), -5.0, dtype=torch.float32)
    seq_lens = torch.tensor([512, 64, 0, 512, 512, 512, 512], dtype=torch.int32)
    pt = _make_page_table(batch, max_n, page_size, seed=77, inject_unmapped=False)

    # Row 0: ALL 512 scores tied at 0.0 with alternating -0.0 and +0.0 -> lowest 128 indices (0..127) win!
    scores[0].fill_(0.0)
    scores[0, 0::2] = -0.0
    # Row 1: N = 64 < K = 128 -> emits all 64 in ascending order + 64 tail -1s.
    scores[1, :64] = torch.linspace(-1.0, 2.0, 64)
    # Row 2: N = 0 -> emits 0 valid, all -1 / -inf.
    # Row 3: all NaN and -inf -> emits 0 valid.
    scores[3, :256] = float("nan")
    scores[3, 256:] = float("-inf")
    # Row 4: +inf at indices 400 and 5, rest finite -> 5 and 400 MUST both be selected!
    scores[4] = torch.linspace(-2.0, 1.0, max_n)
    scores[4, 5] = float("inf")
    scores[4, 400] = float("inf")
    # Row 5: sub-FP16-precision differences (1.0 + i * 2^-23) -> highest 128 indices win!
    scores[5] = 1.0 + torch.arange(max_n, dtype=torch.float32) * (2.0**-23)
    # Row 6: page_table has unmapped (-1) page 0 -> positions 0..15 dropped and compacted cleanly!
    scores[6].fill_(0.0)  # selects 0..127 logically; 0..15 are on page 0 -> dropped!
    pt[6, 0] = -1

    outs = warp_hist_topk_dsa_reference(
        scores,
        seq_lens,
        topk=topk,
        page_table=pt,
        page_size=page_size,
        emit_logical=True,
        emit_scores=True,
    )
    assert outs.logical_indices is not None and outs.scores is not None
    # Row 0: exact 0..127.
    assert outs.selected_counts[0].item() == 128
    assert outs.logical_indices[0].tolist() == list(range(128))
    # Row 1: exact 0..63 + 64 tail -1s.
    assert outs.selected_counts[1].item() == 64
    assert outs.logical_indices[1, :64].tolist() == list(range(64))
    assert outs.q2k_indices[1, 64:].tolist() == [-1] * 64
    assert all(v == float("-inf") for v in outs.scores[1, 64:].tolist())
    # Row 2 & Row 3: 0 emitted.
    assert outs.selected_counts[2].item() == 0
    assert outs.selected_counts[3].item() == 0
    # Row 4: both +inf indices included and sorted ascending.
    assert outs.selected_counts[4].item() == 128
    r4_log = outs.logical_indices[4].tolist()
    assert 5 in r4_log and 400 in r4_log and r4_log == sorted(r4_log)
    # Row 5: exact top 128 despite sub-FP16 ULP spacing!
    assert outs.logical_indices[5].tolist() == list(range(max_n - 128, max_n))
    # Row 6: 16 positions on unmapped page 0 compacted out -> 112 remaining (16..127)!
    assert outs.selected_counts[6].item() == 112
    assert outs.logical_indices[6, :112].tolist() == list(range(16, 128))
    assert outs.q2k_indices[6, 112:].tolist() == [-1] * 16


def test_compile_cache_keys_and_frozen_guard_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify frozen guard blocks cold compiles and cache keys isolate PDL/mode/dtype/topk."""
    import b12x.attention.warp_hist_topk_dsa as mod
    from b12x._lib.runtime_control import (
        KernelResolutionFrozenError,
        kernel_resolution_guard,
    )

    mod._compile_single_cached.cache_clear()
    mod._compile_split_phase1_cached.cache_clear()
    mod._compile_split_phase2_cached.cache_clear()
    seen_specs: list[tuple[str, int, tuple]] = []

    class _DummyRaw:
        __b12x_programs__ = ()

    def _fake_compile(kernel, *args, compile_spec, **kwargs):
        seen_specs.append(
            (compile_spec.kernel_id, compile_spec.version, compile_spec.hash_key)
        )
        return _DummyRaw()

    class _NoopCtx:
        def __enter__(self):
            return None

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(mod, "b12x_compile", _fake_compile)
    monkeypatch.setattr(mod, "current_cuda_stream", lambda: None)
    monkeypatch.setattr(torch.cuda, "device", lambda ordinal: _NoopCtx())

    with kernel_resolution_guard():
        with pytest.raises(KernelResolutionFrozenError):
            compile_warp_hist_topk_dsa(0, 512, split_mode=False, use_pdl=False)
        with pytest.raises(KernelResolutionFrozenError):
            compile_warp_hist_topk_dsa(0, 512, split_mode=True, use_pdl=False)

    # Cold compile during CUDA stream capture must check the TARGET ordinal's device context!
    entered_ordinals: list[int] = []

    class _TrackingCtx:
        def __init__(self, ordinal: int):
            self.ordinal = ordinal

        def __enter__(self):
            entered_ordinals.append(self.ordinal)
            return None

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(torch.cuda, "device", lambda ordinal: _TrackingCtx(ordinal))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="CUDA stream capture"):
        compile_warp_hist_topk_dsa(1, 512, split_mode=False, use_pdl=False)
    assert entered_ordinals == [1]
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    prepared_single = compile_warp_hist_topk_dsa(
        0,
        512,
        score_dtype="float32",
        emit_logical=True,
        split_mode=False,
        use_pdl=False,
    )
    compile_warp_hist_topk_dsa(
        0, 512, score_dtype="float32", emit_logical=True, split_mode=False, use_pdl=True
    )
    compile_warp_hist_topk_dsa(
        0, 2048, score_dtype="float16", split_mode=True, use_pdl=True
    )
    # 2 single + 2 split (phase1 + phase2) = 4 distinct specs.
    assert len(seen_specs) == 4
    assert len({(s[0], s[2]) for s in seen_specs}) == 4

    # PreparedWarpHistTopk.run enforces device/dtype/shape checks and internal _compiled
    # rejects None for compile-time-enabled operands (never passes 0x10!).
    dummy_f32 = torch.zeros((1, 8), dtype=torch.float32)
    dummy_i32 = torch.zeros((1,), dtype=torch.int32)
    with pytest.raises(ValueError, match="does not match prepared cuda:0"):
        prepared_single.run(dummy_f32, dummy_i32)
    with pytest.raises(ValueError, match="out_logical_indices is required"):
        prepared_single._compiled(  # type: ignore[operator]
            dummy_f32,
            dummy_i32,
            dummy_i32,
            None,
            dummy_i32,
            None,
            None,
            dummy_i32,
            batch_size=1,
            max_seq_len=8,
            page_size=64,
            num_requests=1,
            max_pages=1,
        )

    # _require_tensor rejects lazy neg/conj views (e.g., complex.conj().imag).
    neg_view = torch.tensor([1.0 + 2.0j], dtype=torch.complex64).conj().imag
    assert neg_view.is_contiguous() and neg_view.is_neg()
    with pytest.raises(ValueError, match="lazy neg/conj"):
        mod._require_tensor(
            neg_view, "scores", (1,), (torch.float32,), torch.device("cpu")
        )

    mod._compile_single_cached.cache_clear()
    mod._compile_split_phase1_cached.cache_clear()
    mod._compile_split_phase2_cached.cache_clear()


# =============================================================================
# SM120 GPU Bit-Exact Parity, Tie-Breaking, 1M-Context, PDL & CUDA-Graph Tests
# =============================================================================


@torch.inference_mode()
@pytest.mark.parametrize("topk", list(SUPPORTED_TOPK))
@pytest.mark.parametrize("score_dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("num_splits", [1, 8])
def test_gpu_single_and_split_parity_matrix(
    topk: int, score_dtype: torch.dtype, num_splits: int
) -> None:
    """Bit-exact SM120 parity across K={128..2048}, fp32/fp16/bf16, single & split-N."""
    device = _require_sm120()
    batch = 8
    max_n = 16384
    page_size = 64
    gen = torch.Generator(device="cpu").manual_seed(1000 + topk + num_splits)
    scores = (
        (torch.randn((batch, max_n), generator=gen) * 3.0).to(score_dtype).to(device)
    )
    # Variable per-row seq_lens including a row < topk and a non-power-of-two row.
    seq_lens = torch.tensor(
        [max_n, max_n - 137, topk + 17, max(topk // 2, 1), 4097, 8192, 12345, max_n],
        dtype=torch.int32,
        device=device,
    )
    # Exercise request_ids indirection (4 shared requests across 8 query rows).
    num_requests = 4
    request_ids = torch.tensor(
        [0, 0, 1, 1, 2, 2, 3, 3], dtype=torch.int32, device=device
    )
    page_table = _make_page_table(
        num_requests, max_n, page_size, seed=303 + topk, device=device
    )

    ref = warp_hist_topk_dsa_reference(
        scores,
        seq_lens,
        topk=topk,
        page_table=page_table,
        page_size=page_size,
        request_ids=request_ids,
        emit_logical=True,
        emit_scores=True,
    )
    got = fused_radix_topk_page_gather(
        scores,
        seq_lens,
        topk=topk,
        page_table=page_table,
        page_size=page_size,
        request_ids=request_ids,
        emit_logical=True,
        emit_scores=True,
        num_splits=num_splits,
        use_pdl=False,
    )
    torch.cuda.synchronize(device)
    _assert_outputs_equal(got, ref)


@torch.inference_mode()
@pytest.mark.parametrize("num_splits", [1, 8])
def test_gpu_massive_ties_and_near_ties_both_paths(num_splits: int) -> None:
    """Verify exact deterministic lowest-index tie-breaking on buffered & overflow paths."""
    device = _require_sm120()
    batch = 6
    max_n = 32768  # > _WS_EQ_CAP (16384) and > _SMEM_EQ_CAP (3072)
    topk = 2048
    page_size = 64
    scores = torch.full((batch, max_n), -10.0, dtype=torch.float32)

    # Row 0: ALL 32,768 tokens tied at exact 0.0 (alternating -0.0 / +0.0) -> triggers overflow fallback!
    scores[0].fill_(0.0)
    scores[0, 0::2] = -0.0

    # Row 1: 1000 strictly higher tokens + 25,000 exact ties at 1.0 -> overflow tie-break picks
    # ALL 1000 high tokens + lowest 1048 tied tokens!
    scores[1].fill_(1.0)
    high_idx = torch.arange(500, 30500, 30, dtype=torch.long)[:1000]
    scores[1, high_idx] = 5.0

    # Row 2: Buffered tie path (eq_count = 2000 <= _SMEM_EQ_CAP) with 1500 higher tokens
    # + 2000 tied tokens at 2.0 -> tests 3-pass ascending token_idx radix select across all 8 splits!
    scores[2].fill_(-5.0)
    scores[2, 100:1600] = 9.0
    tie_idx = torch.arange(2000, 32000, 15, dtype=torch.long)[:2000]
    scores[2, tie_idx] = 2.0

    # Row 3: Sub-16-bit FP32 near-ties (1.0 + i * 2^-23) -> naive FP16 radix loses precision;
    # our full 32-bit radix MUST pick the exact top 2048 indices!
    scores[3] = 1.0 + torch.arange(max_n, dtype=torch.float32) * (2.0**-23)

    # Row 4: Negative sub-16-bit FP32 near-ties (-2.0 + i * 2^-22) testing negative bit-flip order!
    scores[4] = -2.0 + torch.arange(max_n, dtype=torch.float32) * (2.0**-22)

    # Row 5: Mixed NaN, -inf, +inf, and ties at 0.25.
    scores[5].fill_(0.25)
    scores[5, 0:4000:2] = float("nan")
    scores[5, 1:4000:4] = float("-inf")
    scores[5, 30000] = float("inf")
    scores[5, 17] = float("inf")

    scores = scores.to(device)
    seq_lens = torch.full((batch,), max_n, dtype=torch.int32, device=device)
    page_table = _make_page_table(batch, max_n, page_size, seed=919, device=device)

    ref = warp_hist_topk_dsa_reference(
        scores,
        seq_lens,
        topk=topk,
        page_table=page_table,
        page_size=page_size,
        emit_logical=True,
        emit_scores=True,
    )
    got = fused_radix_topk_page_gather(
        scores,
        seq_lens,
        topk=topk,
        page_table=page_table,
        page_size=page_size,
        emit_logical=True,
        emit_scores=True,
        num_splits=num_splits,
        use_pdl=False,
    )
    torch.cuda.synchronize(device)
    _assert_outputs_equal(got, ref)
    # Explicit semantic sanity checks beyond oracle equality:
    assert got.logical_indices is not None
    assert got.logical_indices[0].cpu().tolist() == list(range(topk))
    assert got.logical_indices[3].cpu().tolist() == list(range(max_n - topk, max_n))
    assert got.logical_indices[4].cpu().tolist() == list(range(max_n - topk, max_n))


@torch.inference_mode()
@pytest.mark.parametrize("num_splits", [1, 4])
def test_gpu_edge_cases_small_empty_nan_neginf_unmapped(num_splits: int) -> None:
    """Verify N=0, N<K, all-NaN/-inf, OOB seq_lens, logical-only, and unmapped pages on SM120."""
    device = _require_sm120()
    batch, max_n, topk, page_size = 6, 4096, 512, 128
    gen = torch.Generator(device="cpu").manual_seed(4242)
    scores = torch.randn((batch, max_n), generator=gen, dtype=torch.float32)
    scores[2].fill_(float("nan"))
    scores[3].fill_(float("-inf"))
    scores[4, :100] = float("nan")
    scores = scores.to(device)
    seq_lens = torch.tensor(
        [0, 113, max_n, max_n, -7, max_n + 500], dtype=torch.int32, device=device
    )
    pt = _make_page_table(
        batch, max_n, page_size, seed=555, device=device, inject_unmapped=True
    )

    # 1. With page_table (containing unmapped -1 pages).
    ref = warp_hist_topk_dsa_reference(
        scores,
        seq_lens,
        topk=topk,
        page_table=pt,
        page_size=page_size,
        emit_scores=True,
    )
    got = fused_radix_topk_page_gather(
        scores,
        seq_lens,
        topk=topk,
        page_table=pt,
        page_size=page_size,
        emit_scores=True,
        num_splits=num_splits,
    )
    torch.cuda.synchronize(device)
    _assert_outputs_equal(got, ref)
    assert got.selected_counts[0].item() == 0
    assert got.selected_counts[2].item() == 0
    assert got.selected_counts[3].item() == 0
    assert got.selected_counts[4].item() == 0

    # 2. Logical-only mode (page_table=None, emit_logical=False, emit_scores=False).
    ref_log = warp_hist_topk_dsa_reference(
        scores,
        seq_lens,
        topk=topk,
        page_table=None,
        emit_logical=False,
        emit_scores=False,
    )
    got_log = fused_radix_topk_page_gather(
        scores,
        seq_lens,
        topk=topk,
        page_table=None,
        emit_logical=False,
        emit_scores=False,
        num_splits=num_splits,
    )
    torch.cuda.synchronize(device)
    _assert_outputs_equal(got_log, ref_log)


@torch.inference_mode()
@pytest.mark.parametrize("score_dtype", [torch.float32, torch.float16])
def test_gpu_1m_context_parity_single_and_split(score_dtype: torch.dtype) -> None:
    """Bit-exact SM120 1M-context (N=1,048,576, K=2048) parity on single & 16-split modes."""
    device = _require_sm120()
    batch, max_n, topk, page_size = 4, 1_048_576, 2048, 64
    gen = torch.Generator(device="cpu").manual_seed(20261211)
    scores = (torch.randn((batch, max_n), generator=gen) * 4.0).to(score_dtype)
    # Row 3: 1M identical zeros (massive-tie stress test at full 1M scale!).
    scores[3].zero_()
    scores = scores.to(device)
    seq_lens = torch.tensor(
        [max_n, max_n - 777, 524_288, max_n], dtype=torch.int32, device=device
    )
    pt = _make_page_table(batch, max_n, page_size, seed=1048576, device=device)

    ref = warp_hist_topk_dsa_reference(
        scores,
        seq_lens,
        topk=topk,
        page_table=pt,
        page_size=page_size,
        emit_logical=True,
    )
    for num_splits in (1, 16):
        got = fused_radix_topk_page_gather(
            scores,
            seq_lens,
            topk=topk,
            page_table=pt,
            page_size=page_size,
            emit_logical=True,
            num_splits=num_splits,
            use_pdl=False,
        )
        torch.cuda.synchronize(device)
        _assert_outputs_equal(got, ref)


@torch.inference_mode()
@pytest.mark.parametrize("num_splits", [1, 8])
def test_gpu_pdl_and_cuda_graph_multi_replay(num_splits: int) -> None:
    """Verify PDL OFF vs ON 0-ULP parity and 5-replay CUDA Graph under frozen guard."""
    from b12x._lib.runtime_control import kernel_resolution_guard

    device = _require_sm120()
    batch, max_n, topk, page_size = 4, 65536, 2048, 64
    gen = torch.Generator(device="cpu").manual_seed(8080 + num_splits)
    scores = torch.randn((batch, max_n), generator=gen, dtype=torch.float32).to(device)
    seq_lens = torch.tensor(
        [max_n, 49152, 32768, 65000], dtype=torch.int32, device=device
    )
    pt = _make_page_table(batch, max_n, page_size, seed=8081, device=device)

    # 1. PDL OFF vs ON bit-exact parity.
    out_off = fused_radix_topk_page_gather(
        scores,
        seq_lens,
        topk=topk,
        page_table=pt,
        page_size=page_size,
        emit_logical=True,
        emit_scores=True,
        num_splits=num_splits,
        use_pdl=False,
    )
    out_on = fused_radix_topk_page_gather(
        scores,
        seq_lens,
        topk=topk,
        page_table=pt,
        page_size=page_size,
        emit_logical=True,
        emit_scores=True,
        num_splits=num_splits,
        use_pdl=True,
    )
    torch.cuda.synchronize(device)
    _assert_outputs_equal(out_on, _cpu_copy(out_off))

    # 2. Capture CUDA Graph (PDL ON) with self-resetting workspace (ZERO cudaMemset)
    #    and replay 5 distinct inputs under kernel_resolution_guard().
    live_scores = scores.clone()
    live_lens = seq_lens.clone()
    outs = allocate_warp_hist_topk_outputs(
        batch, topk, device=device, emit_logical=True, emit_scores=True
    )
    ws = (
        allocate_warp_hist_topk_workspace(batch, topk, device=device)
        if num_splits > 1
        else None
    )

    # Warmup compile before graph capture.
    fused_radix_topk_page_gather(
        live_scores,
        live_lens,
        topk=topk,
        page_table=pt,
        page_size=page_size,
        emit_logical=True,
        emit_scores=True,
        outputs=outs,
        workspace=ws,
        num_splits=num_splits,
        use_pdl=True,
    )
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    try:
        with kernel_resolution_guard():
            with torch.cuda.graph(graph):
                fused_radix_topk_page_gather(
                    live_scores,
                    live_lens,
                    topk=topk,
                    page_table=pt,
                    page_size=page_size,
                    emit_logical=True,
                    emit_scores=True,
                    outputs=outs,
                    workspace=ws,
                    num_splits=num_splits,
                    use_pdl=True,
                )
        torch.cuda.synchronize(device)

        with kernel_resolution_guard():
            for step_i in range(5):
                step_gen = torch.Generator(device="cpu").manual_seed(9000 + step_i)
                new_scores = torch.randn(
                    (batch, max_n), generator=step_gen, dtype=torch.float32
                )
                if step_i == 2:
                    # Replay 2 exercises massive-tie overflow inside the SAME captured graph!
                    new_scores[1].zero_()
                elif step_i == 3:
                    # Replay 3 exercises empty + small seq_lens inside the SAME captured graph!
                    new_scores[0].fill_(float("nan"))
                live_scores.copy_(new_scores.to(device))
                live_lens.copy_(
                    torch.tensor(
                        [
                            max_n - step_i * 1000,
                            65536,
                            1024 if step_i == 3 else 40000,
                            0 if step_i == 4 else 50000,
                        ],
                        dtype=torch.int32,
                        device=device,
                    )
                )
                # Poison ALL outputs before replay to prove every field is freshly written.
                outs.q2k_indices.fill_(-99)
                outs.selected_counts.fill_(-99)
                assert outs.logical_indices is not None and outs.scores is not None
                outs.logical_indices.fill_(-99)
                outs.scores.fill_(-99.0)
                torch.cuda.synchronize(device)

                graph.replay()
                torch.cuda.synchronize(device)

                ref = warp_hist_topk_dsa_reference(
                    live_scores,
                    live_lens,
                    topk=topk,
                    page_table=pt,
                    page_size=page_size,
                    emit_logical=True,
                    emit_scores=True,
                )
                _assert_outputs_equal(outs, ref)
                if ws is not None:
                    # Verify self-resetting workspace left hist and counters strictly zero!
                    assert int(ws.hist.abs().sum().item()) == 0
                    assert int(ws.counters.abs().sum().item()) == 0
    finally:
        graph.reset()


def _cpu_copy(outs):
    from b12x.attention.warp_hist_topk_dsa import WarpHistTopkOutputs

    return WarpHistTopkOutputs(
        q2k_indices=outs.q2k_indices.cpu(),
        selected_counts=outs.selected_counts.cpu(),
        logical_indices=outs.logical_indices.cpu()
        if outs.logical_indices is not None
        else None,
        scores=outs.scores.cpu() if outs.scores is not None else None,
    )


def test_prepared_handle_b12x_dependencies_direct_dispatch_and_capture_guards_cpu(
    monkeypatch,
) -> None:
    """Verify __b12x_dependencies__, direct self._compiled dispatch, and capture fail-closed guards."""
    from b12x._lib.compile_plan import load_programs
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.attention import warp_hist_topk_dsa as mod
    from b12x.attention.warp_hist_topk_dsa import (
        PreparedWarpHistTopk,
        WarpHistTopkOutputs,
        WarpHistTopkWorkspace,
    )

    class _FakeCompiled:
        def __init__(self, tag: str) -> None:
            self.tag = tag
            self.calls: list[tuple] = []

        @property
        def __b12x_dependencies__(self):
            return ()

        @property
        def __b12x_programs__(self):
            return (f"prog:{self.tag}",)

        def __call__(self, *args, **kwargs):
            self.calls.append((args, kwargs))

    c_single = _FakeCompiled("single")
    prep_single = PreparedWarpHistTopk(
        ordinal=0,
        topk=128,
        score_dtype="float32",
        has_page_table=False,
        has_request_ids=False,
        emit_logical=False,
        emit_scores=False,
        split_mode=False,
        use_pdl=False,
        _compiled=c_single,
    )
    assert prep_single.__b12x_dependencies__ == (c_single,)
    load_programs(prep_single)

    c_p1, c_p2 = _FakeCompiled("p1"), _FakeCompiled("p2")
    prep_split = PreparedWarpHistTopk(
        ordinal=0,
        topk=128,
        score_dtype="float32",
        has_page_table=False,
        has_request_ids=False,
        emit_logical=False,
        emit_scores=False,
        split_mode=True,
        use_pdl=False,
        _compiled=(c_p1, c_p2),
    )
    assert prep_split.__b12x_dependencies__ == (c_p1, c_p2)
    load_programs(prep_split)

    def _forbid_compile(*args, **kwargs):
        raise AssertionError(
            "PreparedWarpHistTopk.run() must not re-enter compile_warp_hist_topk_dsa"
        )

    monkeypatch.setattr(mod, "compile_warp_hist_topk_dsa", _forbid_compile)

    class _FakeCudaTensor(torch.Tensor):
        @staticmethod
        def make(shape, dtype):
            return torch.Tensor._make_subclass(
                _FakeCudaTensor, torch.empty(shape, dtype=dtype)
            )

        @property
        def device(self):  # type: ignore[override]
            return torch.device("cuda", 0)

    scores = _FakeCudaTensor.make((2, 65536), torch.float32)
    seq_lens = _FakeCudaTensor.make((2,), torch.int32)
    outs = WarpHistTopkOutputs(
        q2k_indices=_FakeCudaTensor.make((2, 128), torch.int32),
        selected_counts=_FakeCudaTensor.make((2,), torch.int32),
    )
    ws = WarpHistTopkWorkspace(
        hist=_FakeCudaTensor.make((2, 2048), torch.int32),
        gt_idx=_FakeCudaTensor.make((2, 128), torch.int32),
        eq_idx=_FakeCudaTensor.make((2, 16384), torch.int32),
        eq_key=_FakeCudaTensor.make((2, 16384), torch.int32),
        counters=_FakeCudaTensor.make((2, 4), torch.int32),
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    with kernel_resolution_guard():
        prep_single.run(scores, seq_lens, outputs=outs)  # type: ignore[arg-type]
        prep_split.run(scores, seq_lens, outputs=outs, workspace=ws)  # type: ignore[arg-type]
    assert len(c_single.calls) == 1
    assert len(c_p1.calls) == 1 and len(c_p2.calls) == 1

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="outputs must be preallocated"):
        prep_single.run(scores, seq_lens, outputs=None)  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="workspace must be preallocated"):
        prep_split.run(scores, seq_lens, outputs=outs, workspace=None)  # type: ignore[arg-type]
