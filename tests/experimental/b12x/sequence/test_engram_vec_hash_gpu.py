"""Wave 32.3 GPU verification for vectorized Engram XOR-mod hashing."""

from __future__ import annotations

import pytest
import torch
import triton
import triton.language as tl

from b12x.preparation import PreparationSession, PreparedCall
from b12x.sequence import engram
from b12x.sequence.engram._kernels import (
    _HASH_VEC_BLOCK_T,
    _HASH_VEC_NUM_HEADS,
    _HASH_VEC_NUM_WARPS,
    _hash_vec,
)
from b12x.sequence.ple_hash._kernels import _source_token

cuda_required = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)


@triton.jit
def _hash_legacy(
    compressed,
    starts,
    slots,
    history,
    num_tokens,
    request_ids,
    multipliers,
    primes,
    offsets,
    hashes,
    PAD: tl.constexpr,
):
    t, head = tl.program_id(0), tl.program_id(1)
    req = tl.load(request_ids + t)
    live = (t < tl.load(num_tokens)) & (req >= 0)
    start = tl.load(starts + req, live, 0)
    slot = tl.load(slots + req, live, 0)
    blocked = tl.full((), False, tl.int1)
    mixed = tl.full((), 0, tl.int64)
    order = head // 8 + 2
    for lag in tl.static_range(4):
        source = _source_token(
            compressed, history, start, slot, t - start, -lag, -1, live, MAX_ORDER=4
        )
        blocked |= source == -1
        value = tl.where(blocked, PAD, source).to(tl.int64)
        multiplier = tl.load(multipliers + lag)
        mixed ^= tl.where(lag < order, value * multiplier, 0)
    prime = tl.load(primes + head)
    remainder = mixed % prime
    remainder = tl.where(remainder < 0, remainder + prime, remainder)
    result = remainder + tl.load(offsets + head)
    tl.store(hashes + t.to(tl.int64) * 24 + head, tl.where(live, result, -1))


@cuda_required
@pytest.mark.parametrize("total_tokens", [1, 17, 127, 128, 129, 513])
@pytest.mark.parametrize("block_t", [64, _HASH_VEC_BLOCK_T])
def test_engram_hash_vec_bit_exact_with_legacy(total_tokens: int, block_t: int):
    """Vectorized _hash_vec is bit-exact with _hash_legacy across BLOCK_T values."""
    torch.manual_seed(32331 + total_tokens + block_t)
    num_reqs = 5
    live_tokens = max(1, total_tokens - (total_tokens // 7))
    compressed = torch.randint(
        -1, 50000, (total_tokens,), device="cuda", dtype=torch.int64
    )
    starts = torch.linspace(0, max(0, total_tokens - 1), num_reqs, device="cuda").to(
        torch.int32
    )
    slots = torch.arange(num_reqs, device="cuda", dtype=torch.int32)
    history = torch.randint(-1, 50000, (num_reqs, 3), device="cuda", dtype=torch.int64)
    num_tokens = torch.tensor([live_tokens], device="cuda", dtype=torch.int32)
    req_ids = torch.randint(
        -1, num_reqs, (total_tokens,), device="cuda", dtype=torch.int32
    )
    multipliers = torch.tensor(
        [1000003, 1000033, 1000037, 1000039], device="cuda", dtype=torch.int64
    )
    primes = torch.tensor(
        [
            1009,
            1013,
            1019,
            1021,
            1031,
            1033,
            1039,
            1049,
            1051,
            1061,
            1063,
            1069,
            1087,
            1091,
            1093,
            1097,
            1103,
            1109,
            1117,
            1123,
            1129,
            1151,
            1153,
            1163,
        ],
        device="cuda",
        dtype=torch.int64,
    )
    offsets = torch.cumsum(primes, dim=0) - primes

    out_vec = torch.full((total_tokens, 24), -99, device="cuda", dtype=torch.int64)
    out_leg = torch.full((total_tokens, 24), -99, device="cuda", dtype=torch.int64)

    grid_vec = ((total_tokens + block_t - 1) // block_t, 1, 1)
    _hash_vec[grid_vec](
        compressed,
        starts,
        slots,
        history,
        num_tokens,
        req_ids,
        multipliers,
        primes,
        offsets,
        out_vec,
        total_tokens,
        num_reqs,
        PAD=7,
        BLOCK_T=block_t,
        NUM_HEADS=_HASH_VEC_NUM_HEADS,
        num_warps=_HASH_VEC_NUM_WARPS,
    )
    _hash_legacy[(total_tokens, 24)](
        compressed,
        starts,
        slots,
        history,
        num_tokens,
        req_ids,
        multipliers,
        primes,
        offsets,
        out_leg,
        PAD=7,
    )
    assert torch.equal(out_vec, out_leg)


@cuda_required
def test_engram_prepared_plan_int64_nonzero_pad_matches_legacy():
    """Exercise the real prepared Engram plan path with int64 history [num_reqs, 3] and non-zero pad_id."""
    device = torch.device("cuda", 0)
    vocab_size = 64
    compressed_vocab_size = 32
    # Non-zero pad_id at token_map[2] == 13.
    token_map = [(i + 11) % compressed_vocab_size for i in range(vocab_size)]
    assert token_map[2] == 13
    geometry = engram.build_geometry(
        layer_ids=(0,),
        base_table_size=1024,
        compressed_vocab_size=compressed_vocab_size,
    )
    max_tokens, max_seqs, max_requests = 192, 6, 8
    caps = engram.Caps(
        device=device,
        max_tokens=max_tokens,
        max_seqs=max_seqs,
        max_requests=max_requests,
        vocab_size=vocab_size,
        layer_id=0,
        tp_size=1,
        tp_rank=0,
    )
    plan = engram.plan(caps, token_map=token_map, geometry=geometry)

    torch.manual_seed(32399)
    live_tokens = 151
    token_ids = torch.randint(
        0, vocab_size, (max_tokens,), device=device, dtype=torch.int64
    )
    token_mask = torch.rand((max_tokens,), device=device) > 0.1
    query_start_loc = torch.tensor(
        [0, 20, 55, 90, 120, 151, 151], device=device, dtype=torch.int32
    )
    request_slots = torch.tensor([0, 2, 3, 5, 6, 7], device=device, dtype=torch.int32)
    committed_history = torch.randint(
        -1, compressed_vocab_size, (max_requests, 3), device=device, dtype=torch.int64
    )
    num_seqs = torch.tensor([5], device=device, dtype=torch.int32)
    num_tokens = torch.tensor([live_tokens], device=device, dtype=torch.int32)
    hash_ids = torch.full((max_tokens, 24), -99, device=device, dtype=torch.int64)
    scratch = torch.empty((1 << 16,), device=device, dtype=torch.uint8)

    from b12x.sequence.engram._impl import _bind_state

    with PreparationSession(device=device, autotune=False, compile_workers=0) as sess:

        def _prep(state):
            binding = _bind_state(
                state,
                plan=plan,
                token_ids=token_ids,
                token_mask=token_mask,
                query_start_loc=query_start_loc,
                request_slots=request_slots,
                committed_history=committed_history,
                num_seqs=num_seqs,
                num_tokens=num_tokens,
                hash_ids=hash_ids,
                scratch=scratch,
            )
            return PreparedCall(run=lambda: state.run(binding, max_tokens))

        sess.prepare((plan.request(name="engram_hash", prepare_call=_prep),))
        binding = engram.bind(
            plan,
            token_ids=token_ids,
            token_mask=token_mask,
            query_start_loc=query_start_loc,
            request_slots=request_slots,
            committed_history=committed_history,
            num_seqs=num_seqs,
            num_tokens=num_tokens,
            hash_ids=hash_ids,
            scratch=scratch,
        )
        engram.run(binding)

        state = plan.prepared.state
        out_leg = torch.full((max_tokens, 24), -99, device=device, dtype=torch.int64)
        _hash_legacy[(max_tokens, 24)](
            binding.compressed,
            binding.query_start_loc,
            binding.request_slots,
            binding.committed_history,
            binding.num_tokens,
            binding.request_ids,
            state.multipliers,
            state.primes,
            state.offsets,
            out_leg,
            PAD=state.pad_id,
        )
        assert torch.equal(hash_ids, out_leg)
