"""CPU contract and SM120 GPU parity tests for TensorSpecFuseKernel."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest
import torch

from b12x.sequence.tensor_spec_fuse import (
    RNG_MODES,
    SPEC_FUSE_BLOCK_THREADS,
    SPEC_FUSE_MAX_DRAFT_SUPPORT,
    SPEC_FUSE_MAX_EOS,
    SPEC_FUSE_MAX_TOPK,
    SPEC_FUSE_MAX_WIDTH,
    STATUS_ERROR,
    STATUS_FINISHED,
    STATUS_RUNNING,
    TensorSpecFuseKernel,
    _check_no_overlap,
    allocate_spec_fuse_outputs,
    compile_tensor_spec_fuse,
    launch_tensor_spec_fuse,
    philox4x32_10_u32_cpu,
    rng_uniform_cpu,
    spec_fuse_reference,
    splitmix64_u32_cpu,
)


def _require_sm120() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for SM120 TensorSpecFuseKernel tests")
    major, _ = torch.cuda.get_device_capability()
    if major < 12:
        pytest.skip(f"SM120+ required, got SM{major}x")
    return torch.device("cuda", torch.cuda.current_device())


def _make_synthetic_step(
    *,
    batch: int,
    width: int,
    k_target: int,
    s_draft: int = 8,
    max_eos: int = 2,
    vocab_size: int = 32768,
    device: torch.device | str = "cpu",
    logit_dtype: torch.dtype = torch.float32,
    greedy: bool = False,
    has_draft_probs: bool = True,
    seed: int = 202612,
    margin_guard: float = 0.0,
) -> dict[str, torch.Tensor | int | None]:
    gen = torch.Generator(device="cpu").manual_seed(seed)

    # Distinct token IDs per (b, w) in random order to exercise in-SMEM bitonic sort.
    target_ids = torch.empty((batch, width, k_target), dtype=torch.int32)
    target_logits = (
        torch.randn((batch, width, k_target), generator=gen, dtype=torch.float32) * 1.5
    )
    for b in range(batch):
        for w in range(width):
            perm = torch.randperm(min(vocab_size, 4096), generator=gen)[:k_target].to(
                torch.int32
            )
            target_ids[b, w] = perm

    if logit_dtype == torch.bfloat16:
        target_logits = target_logits.to(torch.bfloat16)

    draft_cols = max(width - 1, 1)
    draft_token_ids = torch.zeros((batch, draft_cols), dtype=torch.int32)
    draft_support_ids = torch.full((batch, draft_cols, s_draft), -1, dtype=torch.int32)
    draft_support_probs = torch.zeros((batch, draft_cols, s_draft), dtype=torch.float32)

    # Mix matching top-1 drafts (so full/partial acceptance happens) and mismatched drafts.
    for b in range(batch):
        for d in range(width - 1):
            t_scores = target_logits[b, d].float()
            order = torch.argsort(t_scores, descending=True)
            top_toks = target_ids[b, d][order]
            if b % 4 == 0:
                # High-acceptance row: draft matches target top-1.
                chosen_draft = int(top_toks[0].item())
            elif b % 4 == 1:
                # Partial-acceptance row: matches on early drafts, diverges at d == width // 2.
                chosen_draft = (
                    int(top_toks[0].item())
                    if d < max(1, (width - 1) // 2)
                    else int(top_toks[min(3, k_target - 1)].item())
                )
            elif b % 4 == 2:
                # Zero-acceptance row: draft picks a low-rank or outside-support token.
                chosen_draft = (
                    int(top_toks[-1].item())
                    if not greedy
                    else int((top_toks[0].item() + 17) % vocab_size)
                )
            else:
                chosen_draft = int(top_toks[min(d % 3, k_target - 1)].item())
            draft_token_ids[b, d] = chosen_draft

            if has_draft_probs:
                s_use = min(s_draft, k_target)
                support_t = top_toks[:s_use].clone()
                if chosen_draft not in support_t.tolist():
                    support_t[-1] = chosen_draft
                draft_support_ids[b, d, :s_use] = support_t
                raw = torch.rand((s_use,), generator=gen, dtype=torch.float32) + 0.1
                raw[0] += 1.5
                raw = raw / raw.sum()
                draft_support_probs[b, d, :s_use] = raw

    if greedy:
        temperatures = torch.zeros((batch,), dtype=torch.float32)
        top_ps = torch.ones((batch,), dtype=torch.float32)
        min_ps = torch.zeros((batch,), dtype=torch.float32)
        top_ks = torch.ones((batch,), dtype=torch.int32)
    else:
        temp_choices = torch.tensor([0.6, 0.85, 1.0, 1.2], dtype=torch.float32)
        tp_choices = torch.tensor([1.0, 0.9, 0.75, 0.95], dtype=torch.float32)
        mp_choices = torch.tensor([0.0, 0.05, 0.0, 0.1], dtype=torch.float32)
        tk_choices = torch.tensor(
            [0, min(8, k_target), min(16, k_target), k_target], dtype=torch.int32
        )
        idx = torch.arange(batch) % 4
        temperatures = temp_choices[idx]
        top_ps = tp_choices[idx]
        min_ps = mp_choices[idx]
        top_ks = tk_choices[idx]

    seeds = torch.randint(1, 1 << 60, (batch,), generator=gen, dtype=torch.int64)
    rng_offsets = torch.arange(batch, dtype=torch.int64) * 37
    offered_drafts = torch.full((batch,), max(width - 1, 0), dtype=torch.int32)
    proposed_kv_slots = (
        torch.arange(batch * width, dtype=torch.int32).view(batch, width) + 100
    )
    kv_lengths = torch.arange(batch, dtype=torch.int32) * 10 + 64
    generated_tokens = torch.arange(batch, dtype=torch.int32) * 2
    max_new_tokens = torch.full((batch,), 256, dtype=torch.int32)
    eos_ids = torch.full((batch, max_eos), vocab_size - 1, dtype=torch.int32)
    if max_eos >= 2:
        eos_ids[:, 1] = vocab_size - 2
    eos_counts = torch.full((batch,), max_eos, dtype=torch.int32)
    next_pending_token = torch.full((batch,), -1, dtype=torch.int32)

    dev = torch.device(device)
    payload: dict[str, torch.Tensor | int | None] = dict(
        target_logits=target_logits.to(dev),
        target_ids=target_ids.to(dev),
        draft_token_ids=draft_token_ids.to(dev),
        draft_support_ids=draft_support_ids.to(dev) if has_draft_probs else None,
        draft_support_probs=draft_support_probs.to(dev) if has_draft_probs else None,
        temperatures=temperatures.to(dev),
        top_ps=top_ps.to(dev),
        min_ps=min_ps.to(dev),
        top_ks=top_ks.to(dev),
        seeds=seeds.to(dev),
        rng_offsets=rng_offsets.to(dev),
        offered_drafts=offered_drafts.to(dev),
        proposed_kv_slots=proposed_kv_slots.to(dev),
        kv_lengths=kv_lengths.to(dev),
        generated_tokens=generated_tokens.to(dev),
        max_new_tokens=max_new_tokens.to(dev),
        eos_ids=eos_ids.to(dev),
        eos_counts=eos_counts.to(dev),
        next_pending_token=next_pending_token.to(dev),
        vocab_size=vocab_size,
    )
    _ = margin_guard
    return payload


def _assert_spec_fuse_equal(
    got_out,
    got_kv,
    got_gen,
    got_pend,
    got_off,
    ref_out,
    ref_kv,
    ref_gen,
    ref_pend,
    ref_off,
    *,
    survival_atol: float = 0.0,
) -> None:
    assert torch.equal(got_out.valid.cpu(), ref_out.valid)
    assert torch.equal(got_out.status.cpu(), ref_out.status)
    assert torch.equal(got_out.accepted_drafts.cpu(), ref_out.accepted_drafts)
    assert torch.equal(got_out.emitted_count.cpu(), ref_out.emitted_count)
    assert torch.equal(got_out.bonus_emitted.cpu(), ref_out.bonus_emitted)
    assert torch.equal(got_out.emitted_tokens.cpu(), ref_out.emitted_tokens)
    assert torch.equal(got_out.committed_kv_slots.cpu(), ref_out.committed_kv_slots)
    assert torch.equal(got_kv.cpu(), ref_kv)
    assert torch.equal(got_gen.cpu(), ref_gen)
    assert torch.equal(got_pend.cpu(), ref_pend)
    assert torch.equal(got_off.cpu(), ref_off)
    if survival_atol == 0.0:
        assert torch.equal(
            got_out.survival.cpu().view(torch.uint32),
            ref_out.survival.view(torch.uint32),
        )
    else:
        torch.testing.assert_close(
            got_out.survival.cpu(), ref_out.survival, atol=survival_atol, rtol=1e-5
        )


# =============================================================================
# CPU-Safe Unit, Contract, RNG, and Oracle Tests
# =============================================================================


def test_philox4x32_10_and_splitmix64_cpu_rng_vectors() -> None:
    """Verify exact Philox4x32-10 Salmon-et-al reference vector, SplitMix64, and wraparound."""
    # Standard Philox4x32-10(counter=0, key=0) word 0 == 0x6627E8D5 (Random123 kat_vectors).
    assert philox4x32_10_u32_cpu(0, 0) == 0x6627E8D5
    assert philox4x32_10_u32_cpu(
        0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF
    ) != philox4x32_10_u32_cpu(0xFFFFFFFFFFFFFFFF, 0)

    # SplitMix64 known reference value for seed=0, counter=1 (z0 = 0x9E3779B97F4A7C15).
    z = 0x9E3779B97F4A7C15
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF
    assert splitmix64_u32_cpu(0, 1) == (z >> 32)

    for mode in RNG_MODES:
        seen = set()
        for c in (0, 1, 2, 17, 0xFFFFFFFF, (1 << 63) - 1, -1):
            u = rng_uniform_cpu(0x123456789ABCDEF, c, mode)
            assert 0.0 < u < 1.0
            seen.add(u)
        assert len(seen) == 7


def test_spec_fuse_kernel_ast_pdl_validation_and_aliasing() -> None:
    """Verify PDL AST ordering, SMEM budget, constructor guards, and overlap rejection."""
    mod_path = Path(inspect.getfile(TensorSpecFuseKernel))
    tree = ast.parse(mod_path.read_text(), filename=str(mod_path))
    kernel_fn = None
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "TensorSpecFuseKernel":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "kernel":
                    kernel_fn = item
                    break
    assert kernel_fn is not None

    wait_lines: list[int] = []
    launch_lines: list[int] = []
    for sub in ast.walk(kernel_fn):
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
            if sub.func.attr == "griddepcontrol_wait":
                wait_lines.append(sub.lineno)
            elif sub.func.attr == "griddepcontrol_launch_dependents":
                launch_lines.append(sub.lineno)
    assert len(wait_lines) == 1 and len(launch_lines) == 1
    assert wait_lines[0] < launch_lines[0]

    # Constructor validation bounds.
    with pytest.raises(ValueError, match="width"):
        TensorSpecFuseKernel(width=0, k_target=32, s_draft=4, max_eos=1)
    with pytest.raises(ValueError, match="width"):
        TensorSpecFuseKernel(
            width=SPEC_FUSE_MAX_WIDTH + 1, k_target=32, s_draft=4, max_eos=1
        )
    with pytest.raises(ValueError, match="k_target"):
        TensorSpecFuseKernel(
            width=4, k_target=SPEC_FUSE_MAX_TOPK + 1, s_draft=4, max_eos=1
        )
    with pytest.raises(ValueError, match="s_draft"):
        TensorSpecFuseKernel(
            width=4, k_target=32, s_draft=SPEC_FUSE_MAX_DRAFT_SUPPORT + 1, max_eos=1
        )
    with pytest.raises(ValueError, match="max_eos"):
        TensorSpecFuseKernel(
            width=4, k_target=32, s_draft=4, max_eos=SPEC_FUSE_MAX_EOS + 1
        )
    with pytest.raises(ValueError, match="rng_mode"):
        TensorSpecFuseKernel(width=4, k_target=32, s_draft=4, max_eos=1, rng_mode="bad")  # type: ignore[arg-type]

    # SMEM estimate for worst-case W=16, K=64 stays well below 16 KiB.
    smem_bytes = (
        SPEC_FUSE_MAX_WIDTH * SPEC_FUSE_BLOCK_THREADS * (4 + 4)
        + SPEC_FUSE_MAX_WIDTH * (4 + 4)
        + SPEC_FUSE_BLOCK_THREADS * (4 * 7)
    )
    assert smem_bytes <= 12 * 1024

    # Aliasing detector rejects output-output and output-input overlap.
    buf = torch.zeros((32,), dtype=torch.int32)
    a = buf[:16]
    b = buf[8:24]
    c = buf[16:32]
    _check_no_overlap((("a", a), ("c", c)), ())
    with pytest.raises(ValueError, match="must not overlap"):
        _check_no_overlap((("a", a), ("b", b)), ())
    with pytest.raises(ValueError, match="must not overlap input"):
        _check_no_overlap((("a", a),), (("b", b),))


def test_spec_fuse_reference_greedy_stochastic_eos_and_fail_closed_cpu() -> None:
    """Exercise all reference semantics: greedy ties, residual exclusion, EOS, max_new, errors."""
    # 1. Greedy with exact score tie -> lowest token ID wins, all accepted + bonus.
    step = _make_synthetic_step(
        batch=4, width=4, k_target=16, greedy=True, has_draft_probs=False
    )
    # Row 0: force tie between token 500 and token 100 at pos 0 -> 100 must win.
    step["target_ids"][0, 0, 0] = 500
    step["target_ids"][0, 0, 1] = 100
    step["target_logits"][0, 0].fill_(-10.0)
    step["target_logits"][0, 0, 0] = 3.0
    step["target_logits"][0, 0, 1] = 3.0
    step["draft_token_ids"][0, 0] = 100
    # Force pos 1..3 deterministic matches so row 0 accepts all 3 drafts + bonus.
    for w in range(1, 4):
        step["target_logits"][0, w].fill_(-10.0)
        step["target_ids"][0, w, 0] = 200 + w
        step["target_logits"][0, w, 0] = 5.0
        if w < 3:
            step["draft_token_ids"][0, w] = 200 + w
    # Row 1: mid-burst EOS at accepted draft 1 (emitted[1] == eos_id) -> clips at 2 tokens!
    eos_tok = int(step["eos_ids"][1, 0].item())
    for w in range(4):
        step["target_logits"][1, w].fill_(-10.0)
        tok = eos_tok if w == 1 else (300 + w)
        step["target_ids"][1, w, 0] = tok
        step["target_logits"][1, w, 0] = 5.0
        if w < 3:
            step["draft_token_ids"][1, w] = tok
    # Row 2: max_new_tokens cap leaves rem=1 -> emits 1 token and marks FINISHED.
    step["generated_tokens"][2] = 9
    step["max_new_tokens"][2] = 10
    # Row 3: NaN target logit -> fail-closed STATUS_ERROR, state untouched.
    step["target_logits"][3, 0, 0] = float("nan")
    orig_kv3 = int(step["kv_lengths"][3].item())
    orig_gen3 = int(step["generated_tokens"][3].item())
    orig_off3 = int(step["rng_offsets"][3].item())

    outs, kv_after, gen_after, pend_after, off_after = spec_fuse_reference(**step)
    assert outs.valid.tolist() == [1, 1, 1, 0]
    assert outs.emitted_tokens[0].tolist() == [100, 201, 202, 203]
    assert outs.accepted_drafts[0].item() == 3
    assert outs.bonus_emitted[0].item() == 1
    assert outs.status[0].item() == STATUS_RUNNING
    assert outs.committed_kv_slots[0].tolist() == step["proposed_kv_slots"][0].tolist()

    # Row 1 clipped at EOS position 1 -> slots 2 and 3 masked to -1!
    assert outs.emitted_count[1].item() == 2
    assert outs.emitted_tokens[1].tolist() == [300, eos_tok, -1, -1]
    assert outs.committed_kv_slots[1, 2:].tolist() == [-1, -1]
    assert outs.bonus_emitted[1].item() == 0
    assert outs.status[1].item() == STATUS_FINISHED
    assert pend_after[1].item() == eos_tok

    # Row 2 capped by max_new_tokens -> emits 1, FINISHED.
    assert outs.emitted_count[2].item() == 1
    assert outs.status[2].item() == STATUS_FINISHED
    assert gen_after[2].item() == 10

    # Row 3 fail-closed -> STATUS_ERROR, state untouched.
    assert outs.status[3].item() == STATUS_ERROR
    assert outs.emitted_count[3].item() == 0
    assert outs.emitted_tokens[3].tolist() == [-1, -1, -1, -1]
    assert outs.committed_kv_slots[3].tolist() == [-1, -1, -1, -1]
    assert kv_after[3].item() == orig_kv3
    assert gen_after[3].item() == orig_gen3
    assert off_after[3].item() == orig_off3

    # 2. Residual distribution excludes rejected one-hot draft token.
    step2 = _make_synthetic_step(
        batch=1, width=2, k_target=2, greedy=False, has_draft_probs=False
    )
    step2["temperatures"][0] = 1.0
    step2["top_ps"][0] = 1.0
    step2["min_ps"][0] = 0.0
    step2["top_ks"][0] = 2
    step2["target_ids"][0, 0] = torch.tensor([11, 22], dtype=torch.int32)
    # Token 11 gets ~0.001 prob, token 22 gets ~0.999 prob; draft proposes 11 (one-hot q=1.0).
    step2["target_logits"][0, 0] = torch.tensor([-7.0, 0.0], dtype=torch.float32)
    step2["draft_token_ids"][0, 0] = 11
    outs2, _, _, _, _ = spec_fuse_reference(**step2, rng_mode="splitmix64")
    assert outs2.valid[0].item() == 1
    if outs2.accepted_drafts[0].item() == 0:
        assert outs2.emitted_tokens[0, 0].item() == 22

    # 3. Fail-closed parameter, duplicate target ID, impossible draft q(x)==0,
    #    tiny-temperature stability, extreme FLT_MAX logits, exact top_p boundary,
    #    unnormalized draft rejection, int32 counter overflow, negative KV slot,
    #    and int64 rng_offset wraparound.
    step3 = _make_synthetic_step(
        batch=12, width=4, k_target=8, greedy=False, has_draft_probs=True
    )
    step3["top_ps"][0] = 1.5  # top_p > 1.0 -> STATUS_ERROR
    step3["kv_lengths"][1] = -1  # negative kv_length -> STATUS_ERROR
    step3["generated_tokens"][2] = -2  # negative generated_tokens -> STATUS_ERROR
    # Row 3: duplicate finite target ID -> STATUS_ERROR
    step3["target_ids"][3, 0, 1] = step3["target_ids"][3, 0, 0]
    # Row 4: normalized draft distribution with q(draft_id) == 0 -> STATUS_ERROR
    step3["draft_token_ids"][4, 0] = 30000  # absent from draft_support_ids (< 4096)
    # Row 5: equal finite logits (8.0) with tiny temperature 1e-38 must NOT overflow!
    step3["temperatures"][5] = 1e-38
    step3["top_ps"][5] = 1.0
    step3["min_ps"][5] = 0.0
    step3["top_ks"][5] = 8
    for w in range(4):
        step3["target_logits"][5, w].fill_(-100.0)
        step3["target_logits"][5, w, :2] = 8.0
    # Row 6: exact exclusive top_p=2/3 on p=(2/3, 1/3) must exclude lane 1!
    step3["temperatures"][6] = 1.0
    step3["top_ps"][6] = 2.0 / 3.0
    step3["min_ps"][6] = 0.0
    step3["top_ks"][6] = 8
    step3["offered_drafts"][6] = 0
    for w in range(4):
        step3["target_logits"][6, w].fill_(float("-inf"))
        step3["target_ids"][6, w, 0] = 701
        step3["target_ids"][6, w, 1] = 702
        step3["target_logits"][6, w, 0] = float(torch.log(torch.tensor(2.0)).item())
        step3["target_logits"][6, w, 1] = 0.0
    # Row 7: extreme finite logits [FLT_MAX, -FLT_MAX] with T=FLT_MAX -> FP64 fallback, valid!
    fmax = torch.finfo(torch.float32).max
    step3["temperatures"][7] = fmax
    step3["top_ps"][7] = 1.0
    step3["min_ps"][7] = 0.0
    step3["top_ks"][7] = 8
    step3["offered_drafts"][7] = 0
    for w in range(4):
        step3["target_logits"][7, w].fill_(float("-inf"))
        step3["target_ids"][7, w, 0] = 801
        step3["target_ids"][7, w, 1] = 802
        step3["target_logits"][7, w, 0] = fmax
        step3["target_logits"][7, w, 1] = -fmax
    # Row 8: p=(0.5, 0.5) vs slightly over-unit q=(0.50008, 0.5) within 1e-4 tol ->
    # normalizing q by d_mass ensures residual never falls back to rejected token 901!
    step3["temperatures"][8] = 1.0
    step3["top_ps"][8] = 1.0
    step3["min_ps"][8] = 0.0
    step3["top_ks"][8] = 2
    step3["offered_drafts"][8] = 1
    for w in range(2):
        step3["target_logits"][8, w].fill_(float("-inf"))
        step3["target_ids"][8, w, 0] = 901
        step3["target_ids"][8, w, 1] = 902
        step3["target_logits"][8, w, 0] = 0.0
        step3["target_logits"][8, w, 1] = 0.0
    step3["draft_token_ids"][8, 0] = 901
    step3["draft_support_ids"][8, 0].fill_(-1)
    step3["draft_support_probs"][8, 0].zero_()
    step3["draft_support_ids"][8, 0, 0] = 901
    step3["draft_support_ids"][8, 0, 1] = 902
    step3["draft_support_probs"][8, 0, 0] = 0.50008
    step3["draft_support_probs"][8, 0, 1] = 0.5
    # Pick seed/offset where u_step is very close to 1.0 so draft 901 is rejected (p/q < u_step).
    rej_off = 0
    for cand_off in range(100000):
        if rng_uniform_cpu(12345, cand_off, "philox") > 0.99995:
            rej_off = cand_off
            break
    step3["seeds"][8] = 12345
    step3["rng_offsets"][8] = rej_off
    # Row 9: int32 counter overflow (kv_lengths == INT32_MAX) -> fail-closed STATUS_ERROR!
    step3["kv_lengths"][9] = 0x7FFFFFFF
    step3["offered_drafts"][9] = 0
    # Row 10: negative committed proposed_kv_slots -> fail-closed STATUS_ERROR!
    step3["offered_drafts"][10] = 0
    step3["proposed_kv_slots"][10, 0] = -1
    # Row 11: rng_offsets == INT64_MAX wraps cleanly modulo 2^64 (signed two's complement).
    step3["offered_drafts"][11] = 0
    step3["rng_offsets"][11] = (1 << 63) - 1
    orig_kv9 = int(step3["kv_lengths"][9].item())
    orig_kv10 = int(step3["kv_lengths"][10].item())

    o3, kv3, gen3, _, off3 = spec_fuse_reference(**step3, rng_mode="philox")
    assert o3.valid.tolist() == [0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1]
    assert o3.status.tolist() == [
        STATUS_ERROR,
        STATUS_ERROR,
        STATUS_ERROR,
        STATUS_ERROR,
        STATUS_ERROR,
        STATUS_RUNNING,
        STATUS_RUNNING,
        STATUS_RUNNING,
        STATUS_RUNNING,
        STATUS_ERROR,
        STATUS_ERROR,
        STATUS_RUNNING,
    ]
    # Row 6 must deterministically emit 701 (lane 1 excluded by exact top_p=2/3).
    assert o3.emitted_tokens[6, 0].item() == 701
    # Row 8 rejected 901 -> residual MUST pick 902, never rejected 901!
    assert o3.accepted_drafts[8].item() == 0
    assert o3.emitted_tokens[8, 0].item() == 902
    assert kv3[1].item() == -1 and gen3[2].item() == -2
    assert kv3[9].item() == orig_kv9 and kv3[10].item() == orig_kv10
    # Row 11: INT64_MAX + (4 + 1) wraps to INT64_MIN + 4.
    assert off3[11].item() == -(1 << 63) + 4

    # 4. Duplicate positive-probability draft_support_ids must fail closed (STATUS_ERROR,
    #    matching Stage 1's unique target_ids contract) with all state left untouched.
    step4 = _make_synthetic_step(
        batch=1, width=2, k_target=2, s_draft=64, greedy=False, has_draft_probs=True
    )
    step4["temperatures"][0] = 1.0
    step4["top_ps"][0] = 1.0
    step4["min_ps"][0] = 0.0
    step4["top_ks"][0] = 1
    step4["offered_drafts"][0] = 1
    for w in range(2):
        step4["target_logits"][0, w].fill_(float("-inf"))
        step4["target_ids"][0, w, 0] = 42
        step4["target_logits"][0, w, 0] = 1.0
    step4["draft_token_ids"][0, 0] = 42
    step4["draft_support_ids"][0, 0].fill_(42)
    step4["draft_support_probs"][0, 0].zero_()
    step4["draft_support_probs"][0, 0, 0] = 0.5
    step4["draft_support_probs"][0, 0, 1] = 0.5
    orig_kv4 = int(step4["kv_lengths"][0].item())
    o4, kv4, _, _, _ = spec_fuse_reference(**step4, rng_mode="philox")
    assert o4.valid[0].item() == 0
    assert o4.status[0].item() == STATUS_ERROR
    assert o4.emitted_count[0].item() == 0
    assert kv4[0].item() == orig_kv4


def test_compile_key_isolates_pdl_and_frozen_guard_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify compile_tensor_spec_fuse checks frozen guard and isolates PDL/RNG cache keys."""
    import b12x.sequence.tensor_spec_fuse as mod
    from b12x._lib.runtime_control import (
        KernelResolutionFrozenError,
        kernel_resolution_guard,
    )

    mod._compile_tensor_spec_fuse_cached.cache_clear()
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

    # Frozen guard blocks cold compile.
    with kernel_resolution_guard():
        with pytest.raises(KernelResolutionFrozenError):
            compile_tensor_spec_fuse(0, 4, 32, 8, 2, rng_mode="philox", use_pdl=False)

    # Distinct (use_pdl, rng_mode, width) produce distinct cache keys.
    compile_tensor_spec_fuse(0, 4, 32, 8, 2, rng_mode="philox", use_pdl=False)
    compile_tensor_spec_fuse(0, 4, 32, 8, 2, rng_mode="philox", use_pdl=True)
    compile_tensor_spec_fuse(0, 4, 32, 8, 2, rng_mode="splitmix64", use_pdl=True)
    assert len(seen_specs) == 3
    assert len({spec[2] for spec in seen_specs}) == 3
    mod._compile_tensor_spec_fuse_cached.cache_clear()


# =============================================================================
# SM120 GPU Bit-Exact Parity, Edge Cases, PDL, and CUDA-Graph Tests
# =============================================================================


@torch.inference_mode()
@pytest.mark.parametrize("width", [2, 4, 8, 16])
@pytest.mark.parametrize("batch", [1, 16, 64])
@pytest.mark.parametrize("logit_dtype", [torch.float32, torch.bfloat16])
def test_tensor_spec_fuse_gpu_greedy_bit_exact(
    width: int, batch: int, logit_dtype: torch.dtype
) -> None:
    """Bit-exact 0-ULP GPU parity vs CPU oracle across W=2,4,8,16 and B=1,16,64 (greedy)."""
    device = _require_sm120()
    k_target = 32 if width <= 8 else 64
    step = _make_synthetic_step(
        batch=batch,
        width=width,
        k_target=k_target,
        s_draft=1,
        max_eos=2,
        device=device,
        logit_dtype=logit_dtype,
        greedy=True,
        has_draft_probs=False,
        seed=1000 + width * 100 + batch,
    )
    # Inject an exact score tie on row 0 pos 0 to verify lowest-ID tie-breaking on GPU.
    step["target_ids"][0, 0, 0] = 777
    step["target_ids"][0, 0, 1] = 123
    step["target_logits"][0, 0, 0] = 4.0
    step["target_logits"][0, 0, 1] = 4.0

    ref_out, ref_kv, ref_gen, ref_pend, ref_off = spec_fuse_reference(
        **step, rng_mode="philox"
    )

    got_out = launch_tensor_spec_fuse(**step, rng_mode="philox", use_pdl=False)
    torch.cuda.synchronize(device)
    _assert_spec_fuse_equal(
        got_out,
        step["kv_lengths"],
        step["generated_tokens"],
        step["next_pending_token"],
        step["rng_offsets"],
        ref_out,
        ref_kv,
        ref_gen,
        ref_pend,
        ref_off,
        survival_atol=0.0,
    )


@torch.inference_mode()
@pytest.mark.parametrize("rng_mode", ["philox", "splitmix64"])
@pytest.mark.parametrize("width", [2, 4, 8, 16])
@pytest.mark.parametrize("has_draft_probs", [True, False])
def test_tensor_spec_fuse_gpu_stochastic_parity(
    rng_mode: str, width: int, has_draft_probs: bool
) -> None:
    """Verify stochastic rejection sampling + residual/bonus + top-k/top-p/min-p on SM120."""
    device = _require_sm120()
    step = _make_synthetic_step(
        batch=32,
        width=width,
        k_target=32,
        s_draft=16 if has_draft_probs else 1,
        max_eos=2,
        device=device,
        logit_dtype=torch.float32,
        greedy=False,
        has_draft_probs=has_draft_probs,
        seed=5000 + width * 13 + (1 if rng_mode == "splitmix64" else 0),
    )
    ref_out, ref_kv, ref_gen, ref_pend, ref_off = spec_fuse_reference(
        **step,
        rng_mode=rng_mode,  # type: ignore[arg-type]
    )
    got_out = launch_tensor_spec_fuse(
        **step,
        rng_mode=rng_mode,
        use_pdl=False,  # type: ignore[arg-type]
    )
    torch.cuda.synchronize(device)
    _assert_spec_fuse_equal(
        got_out,
        step["kv_lengths"],
        step["generated_tokens"],
        step["next_pending_token"],
        step["rng_offsets"],
        ref_out,
        ref_kv,
        ref_gen,
        ref_pend,
        ref_off,
        survival_atol=1e-5,
    )


@torch.inference_mode()
def test_tensor_spec_fuse_gpu_eos_max_new_and_fail_closed() -> None:
    """Verify EOS mid-burst/pos-0/bonus, max_new cap, W=1, and fail-closed invalid rows on SM120."""
    device = _require_sm120()
    width = 8
    batch = 10
    step = _make_synthetic_step(
        batch=batch,
        width=width,
        k_target=16,
        s_draft=8,
        max_eos=2,
        device=device,
        greedy=True,
        has_draft_probs=True,
        seed=9090,
    )
    eos0 = int(step["eos_ids"][0, 0].item())
    # Force rows 0..4 to all-accept deterministic chains so we can place EOS precisely.
    for r in range(5):
        for w in range(width):
            step["target_logits"][r, w].fill_(-10.0)
            tok = 1000 + r * 20 + w
            if r == 0 and w == 0:
                tok = eos0  # EOS at position 0
            elif r == 1 and w == 3:
                tok = eos0  # EOS mid-burst at draft 3
            elif r == 2 and w == width - 1:
                tok = eos0  # EOS at bonus slot
            step["target_ids"][r, w, 0] = tok
            step["target_logits"][r, w, 0] = 6.0
            if w < width - 1:
                step["draft_token_ids"][r, w] = tok
                step["draft_support_ids"][r, w, 0] = tok
                step["draft_support_probs"][r, w].zero_()
                step["draft_support_probs"][r, w, 0] = 1.0
    # Row 3: max_new_tokens cap at rem=2.
    step["generated_tokens"][3] = 18
    step["max_new_tokens"][3] = 20
    # Row 4: already at max_new_tokens (rem=0).
    step["generated_tokens"][4] = 20
    step["max_new_tokens"][4] = 20
    # Row 5: offered_drafts = 0 (no drafts, 1 token emitted).
    step["offered_drafts"][5] = 0
    # Row 6: NaN target logit -> STATUS_ERROR.
    step["target_logits"][6, 1, 2] = float("nan")
    # Row 7: +inf target logit -> STATUS_ERROR.
    step["target_logits"][7, 0, 0] = float("inf")
    # Row 8: bad draft prob sum (0.5 != 1.0) -> STATUS_ERROR.
    step["draft_support_probs"][8, 0] *= 0.5
    # Row 9: OOB draft token ID -> STATUS_ERROR.
    step["draft_token_ids"][9, 0] = -5

    ref_out, ref_kv, ref_gen, ref_pend, ref_off = spec_fuse_reference(
        **step, rng_mode="philox"
    )
    got_out = launch_tensor_spec_fuse(**step, rng_mode="philox", use_pdl=False)
    torch.cuda.synchronize(device)
    _assert_spec_fuse_equal(
        got_out,
        step["kv_lengths"],
        step["generated_tokens"],
        step["next_pending_token"],
        step["rng_offsets"],
        ref_out,
        ref_kv,
        ref_gen,
        ref_pend,
        ref_off,
        survival_atol=1e-5,
    )

    # Also check W=1 (non-speculative single-step commit).
    step_w1 = _make_synthetic_step(
        batch=4,
        width=1,
        k_target=16,
        s_draft=1,
        max_eos=1,
        device=device,
        greedy=True,
        has_draft_probs=False,
    )
    r1_out, r1_kv, r1_gen, r1_pend, r1_off = spec_fuse_reference(
        **step_w1, rng_mode="splitmix64"
    )
    g1_out = launch_tensor_spec_fuse(**step_w1, rng_mode="splitmix64", use_pdl=False)
    torch.cuda.synchronize(device)
    _assert_spec_fuse_equal(
        g1_out,
        step_w1["kv_lengths"],
        step_w1["generated_tokens"],
        step_w1["next_pending_token"],
        step_w1["rng_offsets"],
        r1_out,
        r1_kv,
        r1_gen,
        r1_pend,
        r1_off,
        survival_atol=0.0,
    )


@torch.inference_mode()
def test_tensor_spec_fuse_gpu_ties_partial_offered_and_validation() -> None:
    """Verify tie-preserving top-k/top-p, exact top_p=2/3, FLT_MAX FP64 fallback,
    normalized draft residual, 64-equal-logit warp sync, tiny T, partial offered,
    duplicate target IDs, q(x)==0, int32 overflow, and negative committed KV slots."""
    device = _require_sm120()
    width = 8
    batch = 17
    k_target = 64
    step = _make_synthetic_step(
        batch=batch,
        width=width,
        k_target=k_target,
        s_draft=8,
        max_eos=2,
        device=device,
        greedy=False,
        has_draft_probs=True,
        seed=4444,
    )
    # Row 0: exact 4-way logit tie spanning top_k=2 cutoff -> all 4 tied tokens must survive.
    step["temperatures"][0] = 1.0
    step["top_ks"][0] = 2
    step["top_ps"][0] = 1.0
    step["min_ps"][0] = 0.0
    for w in range(width):
        step["target_logits"][0, w].fill_(-20.0)
        step["target_logits"][0, w, :4] = 2.0
    # Row 1: exact 4-way probability tie (0.25 each) at top_p=0.5 -> tie-preserving keeps all 4.
    step["temperatures"][1] = 1.0
    step["top_ks"][1] = k_target
    step["top_ps"][1] = 0.5
    step["min_ps"][1] = 0.0
    for w in range(width):
        step["target_logits"][1, w].fill_(-20.0)
        step["target_logits"][1, w, :4] = 1.0
    # Row 2: 64 equal logits across BOTH warps (warp 0 + warp 1 SMEM barrier stress test).
    step["temperatures"][2] = 1.0
    step["top_ks"][2] = 64
    step["top_ps"][2] = 1.0
    step["min_ps"][2] = 0.0
    step["target_logits"][2].fill_(1.5)
    # Row 3: partial 0 < offered_drafts < W - 1 (offered=3 on W=8) with deterministic matches.
    step["offered_drafts"][3] = 3
    step["temperatures"][3] = 0.0
    for w in range(4):
        step["target_logits"][3, w].fill_(-10.0)
        tok = 2000 + w
        step["target_ids"][3, w, 0] = tok
        step["target_logits"][3, w, 0] = 5.0
        if w < 3:
            step["draft_token_ids"][3, w] = tok
            step["draft_support_ids"][3, w, 0] = tok
            step["draft_support_probs"][3, w].zero_()
            step["draft_support_probs"][3, w, 0] = 1.0
    # Row 4: equal finite logits (8.0) at tiny T=1e-38 must NOT overflow (50/50 distribution).
    step["temperatures"][4] = 1e-38
    step["top_ks"][4] = 64
    step["top_ps"][4] = 1.0
    step["min_ps"][4] = 0.0
    for w in range(width):
        step["target_logits"][4, w].fill_(-100.0)
        step["target_logits"][4, w, :2] = 8.0
    # Row 5: active min_p pruning.
    step["temperatures"][5] = 1.0
    step["top_ks"][5] = k_target
    step["top_ps"][5] = 1.0
    step["min_ps"][5] = 0.2
    # Row 6: exact exclusive top_p=2/3 on p=(2/3, 1/3) excludes lane 1.
    step["temperatures"][6] = 1.0
    step["top_ks"][6] = k_target
    step["top_ps"][6] = 2.0 / 3.0
    step["min_ps"][6] = 0.0
    step["offered_drafts"][6] = 0
    step["target_logits"][6, 0].fill_(float("-inf"))
    step["target_ids"][6, 0, 0] = 701
    step["target_ids"][6, 0, 1] = 702
    step["target_logits"][6, 0, 0] = float(torch.log(torch.tensor(2.0)).item())
    step["target_logits"][6, 0, 1] = 0.0
    # Row 7: extreme [FLT_MAX, -FLT_MAX] with T=FLT_MAX exercises FP64 overflow fallback.
    fmax = torch.finfo(torch.float32).max
    step["temperatures"][7] = fmax
    step["top_ks"][7] = k_target
    step["top_ps"][7] = 1.0
    step["min_ps"][7] = 0.0
    step["offered_drafts"][7] = 0
    step["target_logits"][7, 0].fill_(float("-inf"))
    step["target_ids"][7, 0, 0] = 801
    step["target_ids"][7, 0, 1] = 802
    step["target_logits"][7, 0, 0] = fmax
    step["target_logits"][7, 0, 1] = -fmax
    # Row 8: p=(0.5, 0.5) vs slightly over-unit q=(0.50008, 0.5) -> residual draws 902.
    step["temperatures"][8] = 1.0
    step["top_ks"][8] = 2
    step["top_ps"][8] = 1.0
    step["min_ps"][8] = 0.0
    step["offered_drafts"][8] = 1
    for w in range(2):
        step["target_logits"][8, w].fill_(float("-inf"))
        step["target_ids"][8, w, 0] = 901
        step["target_ids"][8, w, 1] = 902
        step["target_logits"][8, w, 0] = 0.0
        step["target_logits"][8, w, 1] = 0.0
    step["draft_token_ids"][8, 0] = 901
    step["draft_support_ids"][8, 0].fill_(-1)
    step["draft_support_probs"][8, 0].zero_()
    step["draft_support_ids"][8, 0, 0] = 901
    step["draft_support_ids"][8, 0, 1] = 902
    step["draft_support_probs"][8, 0, 0] = 0.50008
    step["draft_support_probs"][8, 0, 1] = 0.5
    rej_off = 0
    for cand_off in range(100000):
        if rng_uniform_cpu(12345, cand_off, "philox") > 0.99995:
            rej_off = cand_off
            break
    step["seeds"][8] = 12345
    step["rng_offsets"][8] = rej_off
    # Rows 9..16: fail-closed invalid params/state (top_p>1, kv<0, gen<0, offered>=W,
    # dup ID, q_x==0, int32 kv overflow, negative committed KV slot).
    step["top_ps"][9] = 1.5
    step["kv_lengths"][10] = -1
    step["generated_tokens"][11] = -3
    step["offered_drafts"][12] = width
    step["target_ids"][13, 0, 1] = step["target_ids"][13, 0, 0]
    step["draft_token_ids"][14, 0] = 30000
    step["kv_lengths"][15] = 0x7FFFFFFF
    step["offered_drafts"][15] = 0
    step["offered_drafts"][16] = 0
    step["proposed_kv_slots"][16, 0] = -1

    ref_out, ref_kv, ref_gen, ref_pend, ref_off = spec_fuse_reference(
        **step, rng_mode="philox"
    )
    got_out = launch_tensor_spec_fuse(**step, rng_mode="philox", use_pdl=False)
    torch.cuda.synchronize(device)
    _assert_spec_fuse_equal(
        got_out,
        step["kv_lengths"],
        step["generated_tokens"],
        step["next_pending_token"],
        step["rng_offsets"],
        ref_out,
        ref_kv,
        ref_gen,
        ref_pend,
        ref_off,
        survival_atol=1e-5,
    )
    assert got_out.valid[:9].tolist() == [1] * 9
    assert got_out.emitted_count[3].item() == 4
    assert got_out.bonus_emitted[3].item() == 1
    assert got_out.committed_kv_slots[3, 4:].tolist() == [-1, -1, -1, -1]
    assert got_out.emitted_tokens[6, 0].item() == 701
    assert got_out.accepted_drafts[8].item() == 0
    assert got_out.emitted_tokens[8, 0].item() == 902
    assert got_out.valid[9:].tolist() == [0] * 8
    assert got_out.status[9:].tolist() == [STATUS_ERROR] * 8

    # Duplicate positive-probability draft_support_ids must fail closed (STATUS_ERROR) on SM120.
    step_dup = _make_synthetic_step(
        batch=1,
        width=2,
        k_target=2,
        s_draft=64,
        device=device,
        greedy=False,
        has_draft_probs=True,
    )
    step_dup["temperatures"][0] = 1.0
    step_dup["top_ps"][0] = 1.0
    step_dup["min_ps"][0] = 0.0
    step_dup["top_ks"][0] = 1
    step_dup["offered_drafts"][0] = 1
    for w in range(2):
        step_dup["target_logits"][0, w].fill_(float("-inf"))
        step_dup["target_ids"][0, w, 0] = 42
        step_dup["target_logits"][0, w, 0] = 1.0
    step_dup["draft_token_ids"][0, 0] = 42
    step_dup["draft_support_ids"][0, 0].fill_(42)
    step_dup["draft_support_probs"][0, 0].zero_()
    step_dup["draft_support_probs"][0, 0, 0] = 0.5
    step_dup["draft_support_probs"][0, 0, 1] = 0.5
    orig_kv_dup = int(step_dup["kv_lengths"][0].item())
    got_dup = launch_tensor_spec_fuse(**step_dup, rng_mode="philox", use_pdl=False)
    torch.cuda.synchronize(device)
    assert got_dup.valid[0].item() == 0
    assert got_dup.status[0].item() == STATUS_ERROR
    assert got_dup.emitted_count[0].item() == 0
    assert step_dup["kv_lengths"][0].item() == orig_kv_dup


@torch.inference_mode()
def test_tensor_spec_fuse_gpu_pdl_and_cuda_graph_multi_replay() -> None:
    """Verify PDL OFF vs ON 0-ULP parity and 5-replay CUDA Graph execution under frozen guard."""
    from b12x._lib.runtime_control import kernel_resolution_guard

    device = _require_sm120()
    batch, width, k_target = 16, 8, 32

    base = _make_synthetic_step(
        batch=batch,
        width=width,
        k_target=k_target,
        s_draft=8,
        max_eos=2,
        device=device,
        greedy=False,
        has_draft_probs=True,
        seed=20261211,
    )
    # 1. PDL OFF vs PDL ON bit-exact parity.
    step_off = {
        k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in base.items()
    }
    step_on = {
        k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in base.items()
    }
    out_off = launch_tensor_spec_fuse(**step_off, rng_mode="philox", use_pdl=False)
    out_on = launch_tensor_spec_fuse(**step_on, rng_mode="philox", use_pdl=True)
    torch.cuda.synchronize(device)
    assert torch.equal(out_on.emitted_tokens, out_off.emitted_tokens)
    assert torch.equal(out_on.accepted_drafts, out_off.accepted_drafts)
    assert torch.equal(out_on.emitted_count, out_off.emitted_count)
    assert torch.equal(out_on.bonus_emitted, out_off.bonus_emitted)
    assert torch.equal(out_on.committed_kv_slots, out_off.committed_kv_slots)
    assert torch.equal(out_on.valid, out_off.valid)
    assert torch.equal(out_on.status, out_off.status)
    assert torch.equal(
        out_on.survival.view(torch.uint32), out_off.survival.view(torch.uint32)
    )
    assert torch.equal(step_on["kv_lengths"], step_off["kv_lengths"])
    assert torch.equal(step_on["generated_tokens"], step_off["generated_tokens"])
    assert torch.equal(step_on["next_pending_token"], step_off["next_pending_token"])
    assert torch.equal(step_on["rng_offsets"], step_off["rng_offsets"])

    # 2. Capture CUDA Graph (PDL ON) and replay 5 steps with zero recompilation,
    #    verifying exact state progression & output parity after EVERY replay.
    live = {
        k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in base.items()
    }
    outs = allocate_spec_fuse_outputs(batch, width, device=device)

    # Warmup compile before capture.
    launch_tensor_spec_fuse(**live, outputs=outs, rng_mode="philox", use_pdl=True)
    torch.cuda.synchronize(device)

    # Reset live state cleanly before capture.
    for key in ("kv_lengths", "generated_tokens", "next_pending_token", "rng_offsets"):
        live[key].copy_(base[key])

    graph = torch.cuda.CUDAGraph()
    with kernel_resolution_guard():
        with torch.cuda.graph(graph):
            launch_tensor_spec_fuse(
                **live, outputs=outs, rng_mode="philox", use_pdl=True
            )
    torch.cuda.synchronize(device)

    # Reset live state again and validate 5 sequential replayed steps against CPU oracle.
    for key in ("kv_lengths", "generated_tokens", "next_pending_token", "rng_offsets"):
        live[key].copy_(base[key])
    ref_state = {
        k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in base.items()
    }

    with kernel_resolution_guard():
        for _ in range(5):
            # Poison outputs before replay to prove every field is freshly written.
            outs.emitted_tokens.fill_(-99)
            outs.committed_kv_slots.fill_(-99)
            outs.accepted_drafts.fill_(-99)
            outs.emitted_count.fill_(-99)
            outs.bonus_emitted.fill_(-99)
            outs.valid.fill_(-99)
            outs.status.fill_(-99)
            outs.survival.fill_(-99.0)
            torch.cuda.synchronize(device)

            graph.replay()
            torch.cuda.synchronize(device)

            r_out, r_kv, r_gen, r_pend, r_off = spec_fuse_reference(
                **ref_state, rng_mode="philox"
            )
            _assert_spec_fuse_equal(
                outs,
                live["kv_lengths"],
                live["generated_tokens"],
                live["next_pending_token"],
                live["rng_offsets"],
                r_out,
                r_kv,
                r_gen,
                r_pend,
                r_off,
                survival_atol=1e-5,
            )
            # Advance reference state to match live in-place progression.
            ref_state["kv_lengths"] = r_kv.to(device)
            ref_state["generated_tokens"] = r_gen.to(device)
            ref_state["next_pending_token"] = r_pend.to(device)
            ref_state["rng_offsets"] = r_off.to(device)
