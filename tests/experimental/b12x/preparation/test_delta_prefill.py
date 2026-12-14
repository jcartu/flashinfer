"""GDN/KDA prefill contracts through scoped prepared executions."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from b12x.sequence import gdn_prefill as gdn, kda_prefill as kda
from b12x.testing.delta_prefill_cases import (
    PrefillCase,
    assert_close,
    check_binding,
    make_inputs,
    oracle,
    prepared_binding,
    run_binding,
)


@pytest.mark.parametrize(
    "sms,heads,seqs,tokens,expected",
    [
        # Expected: GDN split, KDA split, stages, window tiles.
        (170, 16, 1, 4095, (64, 64, 3, 167)),
        (170, 16, 1, 4096, (16, 16, 4, 167)),
        (188, 16, 1, 8192, (16, 16, 4, 167)),
        (170, 20, 1, 4096, (16, 16, 4, 134)),
        (170, 22, 1, 4096, (64, 16, 3, 121)),
        (188, 22, 1, 4096, (16, 16, 4, 121)),
        (188, 24, 1, 4096, (16, 16, 3, 111)),
        (170, 32, 1, 4096, (64, 16, 3, 83)),
        (188, 32, 1, 8192, (16, 16, 3, 83)),
        (188, 14, 1, 4096, (64, 64, 3, 191)),
        (188, 34, 1, 4096, (64, 64, 3, 78)),
        (170, 40, 1, 4096, (64, 64, 3, 67)),
        (188, 48, 1, 4096, (64, 64, 3, 55)),
        (188, 188, 1, 4096, (64, 64, 3, 14)),
        (170, 16, 2, 8192, (64, 64, 3, 167)),
        (188, 96, 4, 16384, (64, 64, 3, 27)),
        (148, 16, 1, 4096, (64, 64, 3, 167)),
        (None, 16, 1, 4096, (64, 64, 3, 167)),
        (0, 16, 1, 4096, (64, 64, 3, 167)),
        (True, 16, 1, 4096, (64, 64, 3, 167)),
    ],
)
def test_sm120_sequential_prefill_geometry(sms, heads, seqs, tokens, expected):
    device = SimpleNamespace(compute_capability=(12, 0), sm_count=sms)
    caps = dict(
        device="cuda:0", max_tokens=tokens, max_seqs=seqs, max_state_slots=2 * seqs
    )
    gdn_v, kda_v, stages, window = expected
    for plan, split in (
        (gdn.plan(gdn.Caps(**caps, key_heads=heads // 2, value_heads=heads)), gdn_v),
        (kda.plan(kda.Caps(**caps, heads=heads)), kda_v),
    ):
        selection = plan.contract.configure(plan.query, device=device)
        cfg = selection.default
        assert (cfg.v_split, cfg.stages, cfg.window_tiles) == (split, stages, window)
        assert cfg.k_split == 1
        selection.space.validate(plan.contract.encode_config(cfg))


def _gpu():
    from ..conftest import require_b12x

    return require_b12x()


@pytest.mark.parametrize("recipe", ("gdn", "kda"))
@pytest.mark.parametrize("lengths", ((1,), (17,), (33, 0, 17), (128, 33)))
def test_prepared_prefill_preserves_dynamic_lengths_and_slots(recipe, lengths) -> None:
    key_heads = 1 if recipe == "gdn" else 3
    value_heads = 3 if recipe == "gdn" else 3
    case = PrefillCase(recipe, key_heads, value_heads, lengths)
    tensors = make_inputs(case, device=_gpu(), max_tokens=256, max_seqs=4)
    initial = tensors["recurrent_state"].clone()
    expected, state = oracle(case, tensors)

    with prepared_binding(case, tensors, max_tokens=256, max_seqs=4) as binding:
        run_binding(recipe, binding)
        check_binding(case, binding, expected, state, initial)


@pytest.mark.parametrize("lengths", ((), (0,), (0, 0), (0, 17, 33)))
def test_prepared_prefill_preserves_null_and_checkpoint_slots(lengths) -> None:
    case = PrefillCase("gdn", 1, 3, lengths)
    tensors = make_inputs(case, device=_gpu())
    null = tensors["recurrent_state"].shape[0] - 1
    tensors["recurrent_state"][null].fill_(float("nan"))
    tensors["initial_state_indices"].fill_(null)
    if len(lengths) > 1:
        tensors["initial_state_indices"][1] = tensors["final_state_indices"][1]
    if lengths and lengths[-1] >= 16:
        tensors["checkpoint_offsets"][len(lengths) - 1] = 16
    initial = tensors["recurrent_state"].clone()
    expected, state = oracle(case, tensors, null_state_index=null)

    with prepared_binding(
        case, tensors, checkpoint_export=True, null_state_index=null
    ) as binding:
        gdn.run(binding)
        check_binding(case, binding, expected, state, initial)


def test_prepared_prefill_handles_large_int32_state_offsets() -> None:
    device = _gpu()
    case = PrefillCase("gdn", 1, 3, (17,))
    tensors = make_inputs(case, device=device)
    compact_initial = tensors["recurrent_state"].clone()
    expected, state = oracle(case, tensors)
    elements, stride = 3 * 128 * 128, 3 * 128 * 128 + 128
    high = (1 << 31) // stride + 1
    storage = torch.empty((high + 3) * stride, dtype=torch.float32, device=device)
    pool = torch.as_strided(
        storage, (high + 3, 3, 128, 128), (stride, 128 * 128, 128, 1)
    )
    pool[high].copy_(compact_initial[0])
    pool[high + 1].fill_(float("nan"))
    pool[high + 2].fill_(5)
    tensors["recurrent_state"] = pool
    tensors["initial_state_indices"].fill_(high)
    tensors["final_state_indices"].fill_(high + 1)
    tensors["checkpoint_state_indices"].fill_(high + 2)

    with prepared_binding(case, tensors) as binding:
        gdn.run(binding)
        assert_close("large-slot output", binding.output, expected, ratio=1e-2)
        assert_close("large-slot state", pool[high + 1], state[1], ratio=5e-3)
        torch.testing.assert_close(pool[high], compact_initial[0], rtol=0, atol=0)
        assert torch.all(pool[high + 2] == 5)


def test_prepared_prefill_keeps_strided_inputs_immutable() -> None:
    case = PrefillCase("gdn", 1, 3, (63, 128))
    tensors = make_inputs(case, device=_gpu())
    for name in (
        "initial_state_indices",
        "final_state_indices",
        "checkpoint_state_indices",
    ):
        tensors[name] = tensors[name].to(torch.int64)
    for name in ("raw_g", "raw_beta"):
        shape = (case.tokens, 2, 3) if name == "raw_g" else (case.tokens, 3, 2)
        storage = torch.zeros(shape, dtype=torch.bfloat16, device=tensors[name].device)
        view = storage[:, 0, :] if name == "raw_g" else storage[:, :, 0]
        view.copy_(tensors[name])
        tensors[name] = view
    initial = tensors["recurrent_state"].clone()
    saved = {
        name: value.clone()
        for name, value in tensors.items()
        if name not in ("output", "recurrent_state")
    }
    expected, state = oracle(case, tensors, qk_l2norm=False)

    with prepared_binding(case, tensors, qk_l2norm=False) as binding:
        gdn.run(binding)
        check_binding(case, binding, expected, state, initial)
    for name, value in saved.items():
        torch.testing.assert_close(tensors[name], value, rtol=0, atol=0)
