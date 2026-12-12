"""Sorting and inverse-CDF reference for the experimental SM12x sampler."""

import torch


_MASK = 2**32 - 1


def philox4x32_10(counter, key):
    """Random123 counter and key words, least significant word first."""
    a, b, c, d = counter
    for r in range(10):
        hi0, lo0 = divmod(0xD2511F53 * a, 2**32)
        hi1, lo1 = divmod(0xCD9E8D57 * c, 2**32)
        a, b, c, d = (
            (hi1 ^ b ^ (key[0] + r * 0x9E3779B9)) & _MASK,
            lo1,
            (hi0 ^ d ^ (key[1] + r * 0xBB67AE85)) & _MASK,
            lo0,
        )
    return a, b, c, d


def uniform(seed, offset, row):
    block, lane = divmod(offset, 4)
    words = philox4x32_10(
        (block & _MASK, block >> 32, row & _MASK, row >> 32),
        (seed & _MASK, seed >> 32),
    )
    return (words[lane] + 0.5) * 2.0**-32


@torch.no_grad()
def filtered_distribution(logits, *, temperature=1.0, min_p=0.0, top_k=0, top_p=1.0):
    """Normalized probabilities in vocabulary order, with stable boundary ties."""
    x = logits.double()
    if temperature == 0 or top_k == 1 or top_p == 0:
        return torch.zeros_like(x).scatter_(1, x.argmax(1, keepdim=True), 1.0)
    scores, ids = x.sort(dim=1, descending=True, stable=True)
    best = scores[:, :1]
    weights = ((scores - best) / x.new_tensor(temperature)).exp()
    weights.masked_fill_(scores == best, 1.0)
    weights.masked_fill_(scores != best if min_p == 1 else weights < min_p, 0.0)
    if top_k:
        weights[:, top_k:] = 0
    if top_p < 1:
        cumulative = weights.cumsum(1)
        weights[:, 1:].masked_fill_(
            cumulative[:, :-1] >= top_p * cumulative[:, -1:], 0.0
        )
    weights /= weights.sum(1, keepdim=True)
    return torch.empty_like(weights).scatter_(1, ids, weights)


def _words(value, rows):
    if isinstance(value, torch.Tensor):
        return [v % 2**64 for v in value.expand(rows).tolist()]
    return [value] * rows


@torch.no_grad()
def fused_topk_topp_minp_sampling_reference(logits, *, seed, offset=0, **filters):
    probabilities = filtered_distribution(logits, **filters)
    rows = logits.shape[0]
    seeds = _words(seed, rows)
    offsets = _words(offset, rows)
    u = probabilities.new_tensor(
        [uniform(seeds[i], offsets[i], i) for i in range(rows)]
    )
    return (probabilities.cumsum(1) < u[:, None]).sum(1, dtype=torch.int32)
