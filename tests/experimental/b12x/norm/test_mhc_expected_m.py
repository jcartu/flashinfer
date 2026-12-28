"""CPU contract tests for binding.expected_m handling in mHC post_pre execution."""

from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from b12x.norm.mhc import _impl


class _SentinelStop(RuntimeError):
    pass


def _make_stub_state(*, max_tokens: int = 64, hidden_size: int = 256):
    query = SimpleNamespace(
        max_tokens=max_tokens,
        split_k=4,
        block_k=64,
        block_h=128,
        hc_mult=4,
    )
    caps = SimpleNamespace(
        max_tokens=max_tokens,
        hidden_size=hidden_size,
        hc_mult=4,
    )

    class _StubState:
        def __init__(self):
            self.query = query
            self.caps = caps
            self.launchers = {}

        def require(self, *args, **kwargs):
            return None

    return _StubState()


def _make_fake_cuda_inputs(tokens: int = 16, hidden_size: int = 256, hc_mult: int = 4):
    mixes = hc_mult * hc_mult + 2 * hc_mult
    with FakeTensorMode():
        dev = torch.device("cuda", 0)
        x = torch.empty((tokens, hidden_size), dtype=torch.bfloat16, device=dev)
        residual = torch.empty(
            (tokens, hc_mult, hidden_size), dtype=torch.bfloat16, device=dev
        )
        prev_post = torch.empty((tokens, hc_mult), dtype=torch.float32, device=dev)
        prev_comb = torch.empty(
            (tokens, hc_mult, hc_mult), dtype=torch.float32, device=dev
        )
        fn = torch.empty(
            (mixes, hc_mult * hidden_size), dtype=torch.float32, device=dev
        )
        hc_scale = torch.empty((3,), dtype=torch.float32, device=dev)
        hc_base = torch.empty((mixes,), dtype=torch.float32, device=dev)
        partials = torch.empty((tokens, 4, mixes), dtype=torch.float32, device=dev)
        y = torch.empty((tokens, hidden_size), dtype=torch.bfloat16, device=dev)
        post_buf = torch.empty((tokens, hc_mult), dtype=torch.float32, device=dev)
        comb_buf = torch.empty(
            (tokens, hc_mult, hc_mult), dtype=torch.float32, device=dev
        )
        out = torch.empty(
            (tokens, hc_mult, hidden_size), dtype=torch.bfloat16, device=dev
        )
    return (
        x,
        residual,
        prev_post,
        prev_comb,
        fn,
        hc_scale,
        hc_base,
        partials,
        y,
        post_buf,
        comb_buf,
        out,
    )


@pytest.mark.parametrize("expected_m", [None, 16, 32, 64])
def test_post_pre_accepts_valid_binding_expected_m(monkeypatch, expected_m):
    state = _make_stub_state(max_tokens=64, hidden_size=256)
    (
        x,
        residual,
        prev_post,
        prev_comb,
        fn,
        hc_scale,
        hc_base,
        partials,
        y,
        post_buf,
        comb_buf,
        out,
    ) = _make_fake_cuda_inputs(tokens=16, hidden_size=256)
    binding = _impl.B12XMHCBinding(
        state=state,
        plan=None,
        expected_m=expected_m,
        partials=partials,
        y=y,
        post_buffer=post_buf,
        comb_buffer=comb_buf,
        out=out,
        pre_out=None,
    )

    def stop_at_lagged(*args, **kwargs):
        raise _SentinelStop("reached-post-validation")

    monkeypatch.setattr(_impl, "_lagged_mix_views", stop_at_lagged)
    with pytest.raises(_SentinelStop, match="reached-post-validation"):
        _impl._b12x_mhc_post_pre_impl(
            x,
            residual,
            prev_post,
            prev_comb,
            fn,
            hc_scale,
            hc_base,
            rms_eps=1e-6,
            hc_eps=1e-6,
            sinkhorn_iters=20,
            binding=binding,
            _state=state,
        )


@pytest.mark.parametrize(
    ("expected_m", "pattern"),
    [
        (8, "smaller than live tokens"),
        (128, "exceeds MHC scratch capacity"),
        (0, "must be positive"),
    ],
)
def test_post_pre_rejects_out_of_range_binding_expected_m(
    monkeypatch, expected_m, pattern
):
    state = _make_stub_state(max_tokens=64, hidden_size=256)
    (
        x,
        residual,
        prev_post,
        prev_comb,
        fn,
        hc_scale,
        hc_base,
        partials,
        y,
        post_buf,
        comb_buf,
        out,
    ) = _make_fake_cuda_inputs(tokens=16, hidden_size=256)
    binding = _impl.B12XMHCBinding(
        state=state,
        plan=None,
        expected_m=expected_m,
        partials=partials,
        y=y,
        post_buffer=post_buf,
        comb_buffer=comb_buf,
        out=out,
        pre_out=None,
    )

    def fail_if_reached(*args, **kwargs):
        raise AssertionError("should have failed validation before _lagged_mix_views")

    monkeypatch.setattr(_impl, "_lagged_mix_views", fail_if_reached)
    with pytest.raises(ValueError, match=pattern):
        _impl._b12x_mhc_post_pre_impl(
            x,
            residual,
            prev_post,
            prev_comb,
            fn,
            hc_scale,
            hc_base,
            rms_eps=1e-6,
            hc_eps=1e-6,
            sinkhorn_iters=20,
            binding=binding,
            _state=state,
        )
