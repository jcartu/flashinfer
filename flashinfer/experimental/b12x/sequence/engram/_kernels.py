"""Minor GPU metadata and local FP8 gather; no full-table dequantization."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ._impl import _HASH_VEC_BLOCK_T
from ..ple_hash._kernels import _source_token

_HASH_VEC_NUM_HEADS = 24
_HASH_VEC_NUM_WARPS = 4


@triton.jit
def _request_ids_kernel(
    query_start_loc_ptr,
    num_seqs_ptr,
    num_tokens_ptr,
    request_ids_ptr,
    MAX_TOKENS: tl.constexpr,
    MAX_SEQS: tl.constexpr,
):
    token = tl.program_id(0)
    num_tokens = tl.load(num_tokens_ptr).to(tl.int32)
    num_seqs = tl.minimum(tl.maximum(tl.load(num_seqs_ptr).to(tl.int32), 0), MAX_SEQS)
    live = (token < num_tokens) & (token < MAX_TOKENS)

    low = tl.zeros((), tl.int32)
    high = tl.maximum(num_seqs, 1)
    while low + 1 < high:
        middle = low + (high - low) // 2
        start = tl.load(query_start_loc_ptr + middle, mask=live, other=0).to(tl.int32)
        low = tl.where(start <= token, middle, low)
        high = tl.where(start <= token, high, middle)
    has_seq = live & (num_seqs > 0)
    req_start = tl.load(query_start_loc_ptr + low, mask=has_seq, other=0).to(tl.int32)
    req_end = tl.load(query_start_loc_ptr + low + 1, mask=has_seq, other=0).to(tl.int32)
    request = tl.where(
        has_seq & (req_start >= 0) & (token >= req_start) & (token < req_end),
        low,
        -1,
    )
    tl.store(request_ids_ptr + token, request)


@triton.jit
def _compress(ids, token_mask, token_map, num_tokens, compressed, V: tl.constexpr):
    i = tl.program_id(0)
    live = i < tl.load(num_tokens)
    raw = tl.load(ids + i, live, 0).to(tl.int64)
    # Token IDs outside the vocabulary compress to the excluded marker instead
    # of indexing past the token map.
    in_vocab = (raw >= 0) & (raw < V)
    included = tl.load(token_mask + i, live, 0)
    value = tl.load(token_map + raw, live & in_vocab & included, -1)
    tl.store(compressed + i, value)


@triton.jit(do_not_specialize=["total_tokens", "max_requests"])
def _hash_vec(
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
    total_tokens,
    max_requests,
    PAD: tl.constexpr,
    BLOCK_T: tl.constexpr = _HASH_VEC_BLOCK_T,
    NUM_HEADS: tl.constexpr = _HASH_VEC_NUM_HEADS,
    MAX_SEQS: tl.constexpr = None,
):
    """Vectorized BLOCK_T=128 Engram XOR-mod hashing.

    Computes ``mixed_order2``, ``mixed_order3``, ``mixed_order4`` once per token instead of
    24x, reducing 442K 1-thread CTAs (T=18432, 24 heads) to 144 4-warp CTAs.
    """
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    in_bounds = t < total_tokens
    nt = tl.load(num_tokens)
    req = tl.load(request_ids + t, mask=in_bounds, other=-1)
    live = in_bounds & (t < nt) & (req >= 0)
    if MAX_SEQS is not None:
        live = live & (req < MAX_SEQS)
    start = tl.load(starts + req, mask=live, other=0)
    slot = tl.load(slots + req, mask=live, other=-1)
    live = live & (slot >= 0) & (slot < max_requests) & (start >= 0)
    if MAX_SEQS is not None:
        live = live & (start <= t)
    q_rel = t - start

    blocked = tl.full((BLOCK_T,), False, tl.int1)
    m0 = tl.load(multipliers + 0)
    m1 = tl.load(multipliers + 1)
    m2 = tl.load(multipliers + 2)
    m3 = tl.load(multipliers + 3)

    s0 = _source_token(
        compressed, history, start, slot, q_rel, 0, -1, live, MAX_ORDER=4
    )
    blocked = blocked | (s0 == -1)
    v0 = tl.where(blocked, PAD, s0).to(tl.int64)

    s1 = _source_token(
        compressed, history, start, slot, q_rel, -1, -1, live, MAX_ORDER=4
    )
    blocked = blocked | (s1 == -1)
    v1 = tl.where(blocked, PAD, s1).to(tl.int64)

    s2 = _source_token(
        compressed, history, start, slot, q_rel, -2, -1, live, MAX_ORDER=4
    )
    blocked = blocked | (s2 == -1)
    v2 = tl.where(blocked, PAD, s2).to(tl.int64)

    s3 = _source_token(
        compressed, history, start, slot, q_rel, -3, -1, live, MAX_ORDER=4
    )
    blocked = blocked | (s3 == -1)
    v3 = tl.where(blocked, PAD, s3).to(tl.int64)

    mixed_order2 = (v0 * m0) ^ (v1 * m1)
    mixed_order3 = mixed_order2 ^ (v2 * m2)
    mixed_order4 = mixed_order3 ^ (v3 * m3)

    t64 = t.to(tl.int64) * NUM_HEADS
    for h in tl.static_range(NUM_HEADS):
        mixed = mixed_order2 if h < 8 else (mixed_order3 if h < 16 else mixed_order4)
        prime = tl.load(primes + h)
        remainder = mixed % prime
        remainder = tl.where(remainder < 0, remainder + prime, remainder)
        result = remainder + tl.load(offsets + h)
        tl.store(hashes + t64 + h, tl.where(live, result, -1), mask=in_bounds)


@triton.jit(do_not_specialize=["prepared_tokens"])
def _lookup(
    weight,
    scales,
    hashes,
    num_tokens,
    out,
    prepared_tokens,
    T: tl.constexpr,
    ROWS: tl.constexpr,
    START: tl.constexpr,
    END: tl.constexpr,
    COMPACT: tl.constexpr,
    RESIDENT_SCALES: tl.constexpr,
):
    t, head = tl.program_id(0), tl.program_id(1)
    col = tl.arange(0, 256)
    nt = tl.load(num_tokens)
    live = (t < nt) & (t < prepared_tokens) & (nt >= 0) & (nt <= T)
    row = tl.load(hashes + t.to(tl.int64) * 24 + head, live, -1).to(tl.int64)
    local = live & (row >= START) & (row < END) & (row < ROWS)
    if COMPACT:
        local_row = t.to(tl.int64) * 24 + head
    else:
        local_row = tl.where(local, row - tl.full((), START, tl.int64), 0)
    quant = tl.load(weight + local_row * 256 + col.to(tl.int64), local, 0.0).to(
        tl.float32
    )
    scale_row = local_row
    if RESIDENT_SCALES:
        scale_row = tl.where(local, row - tl.full((), START, tl.int64), 0)
    exponent = tl.load(
        scales + scale_row * 8 + (col // 32).to(tl.int64), local, 127
    ).to(tl.uint32)
    # E8M0 byte zero is 2^-127, not floating point zero; 255 is NaN.
    scale = (exponent << 23).to(tl.float32, bitcast=True)
    scale = tl.where(exponent == 0, 2.0**-127, scale)
    scale = tl.where(exponent == 255, float("nan"), scale)
    result = (quant * scale).to(tl.bfloat16)
    tl.store(out + t.to(tl.int64) * 6144 + head * 256 + col, tl.where(local, result, 0))


@torch.library.custom_op(
    "b12x::engram_hash", mutates_args=("hashes", "compressed", "request_ids")
)
def hash_op(
    plan_handle: int,
    ids: torch.Tensor,
    token_mask: torch.Tensor,
    starts: torch.Tensor,
    slots: torch.Tensor,
    history: torch.Tensor,
    num_seqs: torch.Tensor,
    num_tokens: torch.Tensor,
    hashes: torch.Tensor,
    compressed: torch.Tensor,
    request_ids: torch.Tensor,
    prepared_tokens: int,
) -> None:
    from b12x.preparation.types import plan_from_handle, require_prepared
    from ._impl import _validate_hash_op_operands

    state = require_prepared(
        plan_from_handle(plan_handle), "sequence.engram", ids.device
    )
    _validate_hash_op_operands(
        state,
        ids=ids,
        token_mask=token_mask,
        starts=starts,
        slots=slots,
        history=history,
        num_seqs=num_seqs,
        num_tokens=num_tokens,
        hashes=hashes,
        compressed=compressed,
        request_ids=request_ids,
        prepared_tokens=prepared_tokens,
    )
    state.run(
        type(
            "_Binding",
            (),
            {
                "token_ids": ids,
                "token_mask": token_mask,
                "query_start_loc": starts,
                "request_slots": slots,
                "committed_history": history,
                "num_seqs": num_seqs,
                "num_tokens": num_tokens,
                "hash_ids": hashes,
                "compressed": compressed,
                "request_ids": request_ids,
            },
        )(),
        prepared_tokens,
    )


@hash_op.register_fake
def _hash_fake(
    plan_handle,
    ids,
    token_mask,
    starts,
    slots,
    history,
    num_seqs,
    num_tokens,
    hashes,
    compressed,
    request_ids,
    prepared_tokens,
):
    del plan_handle
    from ._impl import _validate_hash_fake_operands

    _validate_hash_fake_operands(
        ids=ids,
        token_mask=token_mask,
        starts=starts,
        slots=slots,
        history=history,
        num_seqs=num_seqs,
        num_tokens=num_tokens,
        hashes=hashes,
        compressed=compressed,
        request_ids=request_ids,
        prepared_tokens=prepared_tokens,
    )
    return None


@torch.library.custom_op("b12x::engram_lookup", mutates_args=("out",))
def lookup_op(
    plan_handle: int,
    weight: torch.Tensor,
    scale_bytes: torch.Tensor,
    hashes: torch.Tensor,
    num_tokens: torch.Tensor,
    out: torch.Tensor,
    prepared_tokens: int,
    clear_tail: bool,
) -> None:
    from b12x.preparation.types import plan_from_handle, require_prepared
    from ._impl import _validate_lookup_op_operands

    state = require_prepared(
        plan_from_handle(plan_handle), "sequence.engram", weight.device
    )
    scale = _validate_lookup_op_operands(
        state,
        weight=weight,
        scale_bytes=scale_bytes,
        hashes=hashes,
        num_tokens=num_tokens,
        out=out,
        prepared_tokens=prepared_tokens,
    )
    state.run_lookup(
        type(
            "_Binding",
            (),
            {
                "weight": weight,
                "scale_bytes": scale,
                "hash_ids": hashes,
                "num_tokens": num_tokens,
                "out": out,
            },
        )(),
        prepared_tokens,
        clear_tail=clear_tail,
    )


@lookup_op.register_fake
def _lookup_fake(
    plan_handle,
    weight,
    scale_bytes,
    hashes,
    num_tokens,
    out,
    prepared_tokens,
    clear_tail,
):
    del plan_handle, clear_tail
    from ._impl import _validate_lookup_fake_operands

    _validate_lookup_fake_operands(
        weight=weight,
        scale_bytes=scale_bytes,
        hashes=hashes,
        num_tokens=num_tokens,
        out=out,
        prepared_tokens=prepared_tokens,
    )
    return None
