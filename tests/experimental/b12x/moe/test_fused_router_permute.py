# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU, offline-SM120-compile, and SM120 GPU tests for ``b12x.moe.fused_router_permute``."""

from __future__ import annotations

from contextlib import nullcontext

import pytest
import torch

from b12x.moe.fused_router_permute import (
    FusedMoERouterPermuteKernel,
    MAX_FUSED_TOKENS,
    _check_no_aliasing,
    clear_caches,
    compile_fused_router_permute,
    fused_router_permute,
    fused_router_permute_operands,
    fused_router_permute_reference,
    is_supported,
    validate_router_geometry,
)


def _require_sm12x() -> torch.device:
    if not torch.cuda.is_available() or not is_supported():
        pytest.skip("SM120/SM121 CUDA device required")
    return torch.device("cuda", torch.cuda.current_device())


def _assert_permute_bijection(
    *,
    num_tokens: int,
    num_experts: int,
    top_k: int,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    expert_counts: torch.Tensor,
    expert_offsets: torch.Tensor,
    permuted_token_idx: torch.Tensor,
    unpermute_idx: torch.Tensor,
) -> None:
    """Assert exact histogram, prefix-sum, permute/unpermute bijection, and MoE equivalence."""
    assert expert_counts.shape == (num_experts,)
    assert expert_offsets.shape == (num_experts + 1,)
    assert int(expert_offsets[0].item()) == 0
    assert int(expert_offsets[num_experts].item()) == num_tokens * top_k
    assert torch.equal(expert_offsets[1:] - expert_offsets[:-1], expert_counts)
    assert int(expert_counts.sum().item()) == num_tokens * top_k

    if num_tokens == 0:
        return

    # unpermute_idx must be an exact permutation of [0, M * K).
    flat_unperm = unpermute_idx.reshape(-1)
    assert torch.equal(
        torch.sort(flat_unperm).values,
        torch.arange(num_tokens * top_k, dtype=torch.int32, device=topk_ids.device),
    )

    # Every (t, k) -> pos = unpermute_idx[t, k] must map back to token t inside expert e's slice.
    t_grid = (
        torch.arange(num_tokens, dtype=torch.int32, device=topk_ids.device)[:, None]
        .expand(num_tokens, top_k)
        .reshape(-1)
    )
    e_flat = topk_ids.reshape(-1).long()
    assert torch.equal(permuted_token_idx[flat_unperm.long()], t_grid)
    starts = expert_offsets[e_flat]
    ends = expert_offsets[e_flat + 1]
    assert bool(((flat_unperm >= starts) & (flat_unperm < ends)).all().item())

    # End-to-end MoE gather -> per-expert linear scale -> weighted unpermute equivalence.
    gen = torch.Generator(device="cpu").manual_seed(1337)
    x = torch.randn((num_tokens, 8), dtype=torch.float32, generator=gen).to(
        topk_ids.device
    )
    expert_scale = torch.randn((num_experts, 8), dtype=torch.float32, generator=gen).to(
        topk_ids.device
    )

    # Permuted grouped-expert execution
    x_perm = x[permuted_token_idx.long()]
    # Build expert ID per permuted row from expert_offsets
    e_for_perm = torch.repeat_interleave(
        torch.arange(num_experts, dtype=torch.int64, device=topk_ids.device),
        expert_counts.long(),
    )
    y_perm = x_perm * expert_scale[e_for_perm]
    y_fused = (y_perm[unpermute_idx.long()] * topk_weights.unsqueeze(-1)).sum(dim=1)

    # Direct unpermuted reference MoE execution
    y_direct = (
        x.unsqueeze(1) * expert_scale[topk_ids.long()] * topk_weights.unsqueeze(-1)
    ).sum(dim=1)
    torch.testing.assert_close(y_fused, y_direct, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# CPU unit tests + offline SM120 CuTe-DSL compile tests
# ---------------------------------------------------------------------------


def test_validate_router_geometry_cpu() -> None:
    for e in (64, 128, 256, 384):
        for k in (2, 4, 6, 8):
            validate_router_geometry(num_experts=e, top_k=k, routing_mode="softmax")
            validate_router_geometry(num_experts=e, top_k=k, routing_mode="sigmoid")
            validate_router_geometry(
                num_experts=e,
                top_k=k,
                routing_mode="noaux_tc",
                n_group=8,
                topk_group=4,
            )

    with pytest.raises(ValueError, match="num_experts"):
        validate_router_geometry(num_experts=32, top_k=2, routing_mode="softmax")
    with pytest.raises(ValueError, match="top_k"):
        validate_router_geometry(num_experts=64, top_k=3, routing_mode="softmax")
    with pytest.raises(ValueError, match="routing_mode"):
        validate_router_geometry(num_experts=64, top_k=2, routing_mode="invalid")
    with pytest.raises(ValueError, match="divisible"):
        validate_router_geometry(
            num_experts=64, top_k=2, routing_mode="noaux_tc", n_group=6, topk_group=2
        )
    with pytest.raises(ValueError, match="topk_group"):
        validate_router_geometry(
            num_experts=64, top_k=8, routing_mode="noaux_tc", n_group=16, topk_group=1
        )


@pytest.mark.parametrize("routing_mode", ["softmax", "sigmoid", "noaux_tc"])
@pytest.mark.parametrize("num_experts", [64, 128, 256, 384])
def test_reference_modes_ties_and_empty_batch_cpu(
    routing_mode: str, num_experts: int
) -> None:
    torch.manual_seed(17 + num_experts)
    top_k = 8
    m = 12
    logits = torch.randn((m, num_experts), dtype=torch.float32)
    bias = torch.randn((num_experts,), dtype=torch.float32) * 0.1

    # Row 0: exact all-equal logits & zero bias -> must deterministically pick [0..top_k-1]!
    logits[0].fill_(0.5)
    bias_zero = torch.zeros((num_experts,), dtype=torch.float32)
    ids0, w0, cnt0, off0, perm0, unp0 = fused_router_permute_reference(
        router_logits=logits[:1],
        top_k=top_k,
        routing_mode=routing_mode,
        n_group=8,
        topk_group=4,
        renormalize=True,
        routed_scaling_factor=2.5,
        e_score_correction_bias=bias_zero,
    )
    assert ids0[0].tolist() == list(range(top_k))
    assert float(w0[0].sum().item()) == pytest.approx(2.5, rel=1e-5)
    _assert_permute_bijection(
        num_tokens=1,
        num_experts=num_experts,
        top_k=top_k,
        topk_ids=ids0,
        topk_weights=w0,
        expert_counts=cnt0,
        expert_offsets=off0,
        permuted_token_idx=perm0,
        unpermute_idx=unp0,
    )

    # Full batch with bias
    ids, w, cnt, off, perm, unp = fused_router_permute_reference(
        router_logits=logits,
        top_k=top_k,
        routing_mode=routing_mode,
        n_group=8,
        topk_group=4,
        renormalize=True,
        routed_scaling_factor=1.5,
        e_score_correction_bias=bias,
    )
    _assert_permute_bijection(
        num_tokens=m,
        num_experts=num_experts,
        top_k=top_k,
        topk_ids=ids,
        topk_weights=w,
        expert_counts=cnt,
        expert_offsets=off,
        permuted_token_idx=perm,
        unpermute_idx=unp,
    )

    # Empty batch M=0
    ids_e, w_e, cnt_e, off_e, perm_e, unp_e = fused_router_permute_reference(
        router_logits=logits[:0],
        top_k=top_k,
        routing_mode=routing_mode,
        n_group=8,
        topk_group=4,
    )
    assert ids_e.shape == (0, top_k)
    assert (cnt_e == 0).all()
    assert (off_e == 0).all()
    assert perm_e.shape == (0,)
    assert unp_e.shape == (0, top_k)


def test_aliasing_and_capture_guards_cpu(monkeypatch) -> None:
    import cuda.bindings.driver as cuda_drv

    m, e, k = 8, 64, 4
    logits = torch.randn((m, e), dtype=torch.float32)
    bias = torch.randn((e,), dtype=torch.float32)
    topk_ids = torch.empty((m, k), dtype=torch.int32)
    topk_weights = torch.empty((m, k), dtype=torch.float32)
    counts = torch.empty((e,), dtype=torch.int32)
    offsets = torch.empty((e + 1,), dtype=torch.int32)
    perm = torch.empty((m * k,), dtype=torch.int32)
    unperm = torch.empty((m, k), dtype=torch.int32)

    # Disjoint buffers pass.
    _check_no_aliasing(
        router_logits=logits,
        e_score_correction_bias=bias,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        expert_counts=counts,
        expert_offsets=offsets,
        permuted_token_idx=perm,
        unpermute_idx=unperm,
    )

    # Disjoint 2D column slices sharing one [M+1, 2*K] buffer (including staggered rows) must pass.
    packed_big = torch.empty((m + 1, 2 * k), dtype=torch.int32)
    _check_no_aliasing(
        router_logits=logits,
        e_score_correction_bias=bias,
        topk_ids=packed_big[:-1, :k],
        topk_weights=topk_weights,
        expert_counts=counts,
        expert_offsets=offsets,
        permuted_token_idx=perm,
        unpermute_idx=packed_big[1:, k:],
    )
    packed_2k = torch.empty((m, 2 * k), dtype=torch.int32)
    _check_no_aliasing(
        router_logits=logits,
        e_score_correction_bias=bias,
        topk_ids=packed_2k[:, :k],
        topk_weights=topk_weights,
        expert_counts=counts,
        expert_offsets=offsets,
        permuted_token_idx=perm,
        unpermute_idx=packed_2k[:, k:],
    )

    # 1-element real overlap inside the shared [M, 2*K] buffer must fail.
    with pytest.raises(ValueError, match="must not overlap"):
        _check_no_aliasing(
            router_logits=logits,
            e_score_correction_bias=bias,
            topk_ids=packed_2k[:, :k],
            topk_weights=topk_weights,
            expert_counts=counts,
            expert_offsets=offsets,
            permuted_token_idx=perm,
            unpermute_idx=packed_2k[:, k - 1 : 2 * k - 1],
        )

    # Output overlapping input fails (including interior DLPack storage wrapper).
    dl_overlap = torch.from_dlpack(logits[1:].view(torch.int32))[:m, :k]
    with pytest.raises(ValueError, match="must not overlap input router_logits"):
        _check_no_aliasing(
            router_logits=logits,
            e_score_correction_bias=bias,
            topk_ids=dl_overlap,
            topk_weights=topk_weights,
            expert_counts=counts,
            expert_offsets=offsets,
            permuted_token_idx=perm,
            unpermute_idx=unperm,
        )

    # Output overlapping bias fails.
    with pytest.raises(
        ValueError, match="must not overlap input e_score_correction_bias"
    ):
        _check_no_aliasing(
            router_logits=logits,
            e_score_correction_bias=bias,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            expert_counts=bias.view(torch.int32),
            expert_offsets=offsets,
            permuted_token_idx=perm,
            unpermute_idx=unperm,
        )

    # Distinct outputs overlapping each other fails.
    with pytest.raises(ValueError, match="must not overlap"):
        _check_no_aliasing(
            router_logits=logits,
            e_score_correction_bias=bias,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            expert_counts=offsets[:-1],
            expert_offsets=offsets,
            permuted_token_idx=perm,
            unpermute_idx=unperm,
        )

    # Fail-closed capture cache miss on current stream, explicit active stream, and implicit error.
    clear_caches()
    monkeypatch.setattr(torch.cuda, "device", lambda _dev: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="CUDA Graph capture"):
        compile_fused_router_permute(
            num_experts=256,
            top_k=8,
            routing_mode="noaux_tc",
            device=torch.device("cuda", 0),
        )

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        cuda_drv,
        "cuStreamIsCapturing",
        lambda _s: (
            cuda_drv.CUresult.CUDA_SUCCESS,
            cuda_drv.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_ACTIVE,
        ),
    )
    with pytest.raises(RuntimeError, match="CUDA Graph capture"):
        compile_fused_router_permute(
            num_experts=256,
            top_k=8,
            routing_mode="noaux_tc",
            device=torch.device("cuda", 0),
            stream=cuda_drv.CUstream(1),
        )

    monkeypatch.setattr(
        cuda_drv,
        "cuStreamIsCapturing",
        lambda _s: (
            cuda_drv.CUresult.CUDA_ERROR_STREAM_CAPTURE_IMPLICIT,
            cuda_drv.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_NONE,
        ),
    )
    with pytest.raises(RuntimeError, match="CUDA Graph capture"):
        compile_fused_router_permute(
            num_experts=256,
            top_k=8,
            routing_mode="noaux_tc",
            device=torch.device("cuda", 0),
            stream=cuda_drv.CUstream(0),
        )


def test_offline_sm120_cute_compile_all_modes_and_expert_counts_cpu() -> None:
    """Compile all 4 expert counts, all 3 routing modes, BF16/FP32, and PDL offline for SM120."""
    cuda = pytest.importorskip("cuda.bindings.driver")
    cutlass_cute = pytest.importorskip("cutlass.cute")
    from cutlass import Float32, Int32
    from cutlass.cute.runtime import make_fake_tensor

    for cfg in (
        dict(
            num_experts=64,
            top_k=2,
            routing_mode="softmax",
            n_group=1,
            topk_group=1,
            renormalize=False,
            has_bias=False,
            logits_bf16=True,
            bias_bf16=False,
            use_pdl=False,
        ),
        dict(
            num_experts=128,
            top_k=8,
            routing_mode="softmax",
            n_group=1,
            topk_group=1,
            renormalize=True,
            has_bias=False,
            logits_bf16=False,
            bias_bf16=False,
            use_pdl=True,
        ),
        dict(
            num_experts=256,
            top_k=8,
            routing_mode="noaux_tc",
            n_group=8,
            topk_group=4,
            renormalize=True,
            has_bias=True,
            logits_bf16=False,
            bias_bf16=False,
            use_pdl=True,
        ),
        dict(
            num_experts=384,
            top_k=8,
            routing_mode="sigmoid",
            n_group=1,
            topk_group=1,
            renormalize=True,
            has_bias=True,
            logits_bf16=True,
            bias_bf16=True,
            use_pdl=True,
        ),
        dict(
            num_experts=384,
            top_k=6,
            routing_mode="noaux_tc",
            n_group=8,
            topk_group=4,
            renormalize=True,
            has_bias=True,
            logits_bf16=True,
            bias_bf16=False,
            use_pdl=False,
        ),
    ):
        kernel = FusedMoERouterPermuteKernel(**cfg)
        fake_args = tuple(
            make_fake_tensor(
                dtype,
                tuple(cutlass_cute.sym_int(32) for _ in range(rank)),
                tuple(cutlass_cute.sym_int(64) for _ in range(rank - 1)) + (1,),
                assumed_align=align,
            )
            for _, rank, dtype, align in fused_router_permute_operands(
                logits_bf16=cfg["logits_bf16"],
                has_bias=cfg["has_bias"],
                bias_bf16=cfg["bias_bf16"],
            )
        )
        compiled = cutlass_cute.compile(
            kernel,
            *fake_args,
            Float32(1.0),
            Int32(1),
            cuda.CUstream(0),
            options="--gpu-arch=sm_120a",
        )
        assert compiled is not None


def test_reference_all_neg_inf_nan_and_noaux_forbidden_group_cpu() -> None:
    """Regression: all-(-inf) softmax NaNs pick [0..K-1], and noaux_tc never picks forbidden groups."""
    neg_inf_logits = torch.full((1, 64), float("-inf"), dtype=torch.float32)
    ids, _, cnt, off, perm, unp = fused_router_permute_reference(
        router_logits=neg_inf_logits,
        top_k=4,
        routing_mode="softmax",
    )
    assert ids[0].tolist() == [0, 1, 2, 3]
    _assert_permute_bijection(
        num_tokens=1,
        num_experts=64,
        top_k=4,
        topk_ids=ids,
        topk_weights=torch.zeros((1, 4), dtype=torch.float32),
        expert_counts=cnt,
        expert_offsets=off,
        permuted_token_idx=perm,
        unpermute_idx=unp,
    )

    # E=64, 2 groups, topk_group=1, K=4; only experts 32 & 33 have finite bias.
    logits = torch.zeros((1, 64), dtype=torch.float32)
    bias = torch.full((64,), float("-inf"), dtype=torch.float32)
    bias[32] = 1.0
    bias[33] = 0.5
    ids_g, _, _, _, _, _ = fused_router_permute_reference(
        router_logits=logits,
        top_k=4,
        routing_mode="noaux_tc",
        n_group=2,
        topk_group=1,
        e_score_correction_bias=bias,
    )
    assert ids_g[0].tolist() == [32, 33, 34, 35]
    # Canonicalized -0.0 vs +0.0 must break ties toward lowest ID directly in _stable_topk_lowest_id.
    from b12x.moe.fused_router_permute import _stable_topk_lowest_id

    _, idx_z = _stable_topk_lowest_id(
        torch.tensor([[-0.0, +0.0]], dtype=torch.float32), 1
    )
    assert int(idx_z[0, 0].item()) == 0

    # Non-FP32-representable routed_scaling_factor must be rejected.
    with pytest.raises(ValueError, match="FP32"):
        fused_router_permute(
            router_logits=logits,
            topk_ids=torch.empty((1, 4), dtype=torch.int32),
            topk_weights=torch.empty((1, 4), dtype=torch.float32),
            expert_counts=torch.empty((64,), dtype=torch.int32),
            expert_offsets=torch.empty((65,), dtype=torch.int32),
            permuted_token_idx=torch.empty((4,), dtype=torch.int32),
            unpermute_idx=torch.empty((1, 4), dtype=torch.int32),
            top_k=4,
            routing_mode="softmax",
            routed_scaling_factor=1e40,
        )


# ---------------------------------------------------------------------------
# SM120 GPU parity, tie-breaking, CUDAGraph 5-replay, and PDL tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    (
        "num_experts",
        "top_k",
        "routing_mode",
        "n_group",
        "topk_group",
        "renorm",
        "has_bias",
        "logits_dtype",
    ),
    [
        # DeepSeek-V4.1: E=256, K=8, noaux_tc (8 groups, top 4)
        (256, 8, "noaux_tc", 8, 4, True, True, torch.float32),
        (256, 8, "noaux_tc", 8, 4, True, True, torch.bfloat16),
        # Qwen4: E=128, K=8, softmax
        (128, 8, "softmax", 1, 1, True, False, torch.bfloat16),
        (128, 4, "softmax", 1, 1, False, False, torch.float32),
        # Kimi-3.1: E=384, K=8, sigmoid + bias and noaux_tc (exercises E > 256 prefix-sum!)
        (384, 8, "sigmoid", 1, 1, True, True, torch.bfloat16),
        (384, 8, "noaux_tc", 8, 4, True, True, torch.float32),
        # MiniMax-M3 / smaller MoE: E=64, K=2/6
        (64, 2, "softmax", 1, 1, True, False, torch.float32),
        (64, 6, "sigmoid", 1, 1, False, True, torch.bfloat16),
    ],
)
@pytest.mark.parametrize("num_tokens", [0, 1, 4, 16, 64, 256])
def test_fused_router_permute_parity_gpu(
    num_experts: int,
    top_k: int,
    routing_mode: str,
    n_group: int,
    topk_group: int,
    renorm: bool,
    has_bias: bool,
    logits_dtype: torch.dtype,
    num_tokens: int,
) -> None:
    device = _require_sm12x()
    torch.manual_seed(2026 + num_experts + top_k + num_tokens)
    logits = (
        torch.randn((num_tokens, num_experts), dtype=torch.float32, device=device) * 1.5
    ).to(logits_dtype)
    bias = (
        (torch.randn((num_experts,), dtype=torch.float32, device=device) * 0.25).to(
            logits_dtype
        )
        if has_bias
        else None
    )
    scaling = 2.5 if routing_mode == "noaux_tc" else 1.0

    topk_ids = torch.full((num_tokens, top_k), -9, dtype=torch.int32, device=device)
    topk_weights = torch.full(
        (num_tokens, top_k), -9.0, dtype=torch.float32, device=device
    )
    expert_counts = torch.full((num_experts,), -9, dtype=torch.int32, device=device)
    expert_offsets = torch.full(
        (num_experts + 1,), -9, dtype=torch.int32, device=device
    )
    permuted_token_idx = torch.full(
        (num_tokens * top_k,), -9, dtype=torch.int32, device=device
    )
    unpermute_idx = torch.full(
        (num_tokens, top_k), -9, dtype=torch.int32, device=device
    )

    fused_router_permute(
        router_logits=logits,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        expert_counts=expert_counts,
        expert_offsets=expert_offsets,
        permuted_token_idx=permuted_token_idx,
        unpermute_idx=unpermute_idx,
        top_k=top_k,
        routing_mode=routing_mode,
        n_group=n_group,
        topk_group=topk_group,
        renormalize=renorm,
        routed_scaling_factor=scaling,
        e_score_correction_bias=bias,
    )
    ref_ids, ref_w, ref_cnt, ref_off, _, _ = fused_router_permute_reference(
        router_logits=logits,
        top_k=top_k,
        routing_mode=routing_mode,
        n_group=n_group,
        topk_group=topk_group,
        renormalize=renorm,
        routed_scaling_factor=scaling,
        e_score_correction_bias=bias,
    )
    torch.cuda.synchronize(device)

    assert torch.equal(topk_ids, ref_ids)
    assert torch.equal(expert_counts, ref_cnt)
    assert torch.equal(expert_offsets, ref_off)
    if num_tokens > 0:
        torch.testing.assert_close(topk_weights, ref_w, atol=1e-5, rtol=1e-5)
    _assert_permute_bijection(
        num_tokens=num_tokens,
        num_experts=num_experts,
        top_k=top_k,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        expert_counts=expert_counts,
        expert_offsets=expert_offsets,
        permuted_token_idx=permuted_token_idx,
        unpermute_idx=unpermute_idx,
    )


@pytest.mark.parametrize("routing_mode", ["softmax", "sigmoid", "noaux_tc"])
def test_deterministic_lowest_expert_and_group_tie_breaking_and_max_m512_gpu(
    routing_mode: str,
) -> None:
    """Verify exact lowest-expert-ID and lowest-group-ID tie-breaking plus M=512 capacity."""
    device = _require_sm12x()
    num_experts, top_k, num_tokens = 256, 8, MAX_FUSED_TOKENS
    torch.manual_seed(4242)
    logits = torch.randn((num_tokens, num_experts), dtype=torch.float32, device=device)
    bias = torch.zeros((num_experts,), dtype=torch.float32, device=device)

    # Token 0: all 256 experts tied at 1.0 -> must select [0..7]
    logits[0].fill_(1.0)
    # Token 1: 16 tied experts spread across groups (groups 1, 3, 5, 7 tied -> lowest groups 1,3,5,7 win)
    logits[1].fill_(-10.0)
    for g in (1, 3, 5, 7):
        base = g * 32
        logits[1, base + 5] = 2.0
        logits[1, base + 12] = 2.0
        logits[1, base + 20] = 2.0
    # Token 2: extreme negative/positive logits (numerical stability)
    logits[2].fill_(-80.0)
    logits[2, 250] = 80.0
    logits[2, 10] = 80.0

    topk_ids = torch.empty((num_tokens, top_k), dtype=torch.int32, device=device)
    topk_weights = torch.empty((num_tokens, top_k), dtype=torch.float32, device=device)
    expert_counts = torch.empty((num_experts,), dtype=torch.int32, device=device)
    expert_offsets = torch.empty((num_experts + 1,), dtype=torch.int32, device=device)
    permuted_token_idx = torch.empty(
        (num_tokens * top_k,), dtype=torch.int32, device=device
    )
    unpermute_idx = torch.empty((num_tokens, top_k), dtype=torch.int32, device=device)

    fused_router_permute(
        router_logits=logits,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        expert_counts=expert_counts,
        expert_offsets=expert_offsets,
        permuted_token_idx=permuted_token_idx,
        unpermute_idx=unpermute_idx,
        top_k=top_k,
        routing_mode=routing_mode,
        n_group=8,
        topk_group=4,
        renormalize=True,
        routed_scaling_factor=2.5,
        e_score_correction_bias=bias,
    )
    ref_ids, ref_w, ref_cnt, ref_off, _, _ = fused_router_permute_reference(
        router_logits=logits,
        top_k=top_k,
        routing_mode=routing_mode,
        n_group=8,
        topk_group=4,
        renormalize=True,
        routed_scaling_factor=2.5,
        e_score_correction_bias=bias,
    )
    torch.cuda.synchronize(device)

    assert topk_ids[0].tolist() == list(range(top_k))
    assert torch.equal(topk_ids, ref_ids)
    assert torch.equal(expert_counts, ref_cnt)
    assert torch.equal(expert_offsets, ref_off)
    assert torch.isfinite(topk_weights).all()
    torch.testing.assert_close(topk_weights, ref_w, atol=1e-5, rtol=1e-5)
    _assert_permute_bijection(
        num_tokens=num_tokens,
        num_experts=num_experts,
        top_k=top_k,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        expert_counts=expert_counts,
        expert_offsets=expert_offsets,
        permuted_token_idx=permuted_token_idx,
        unpermute_idx=unpermute_idx,
    )


@pytest.mark.parametrize("use_pdl", [False, True])
def test_cuda_graph_5_replays_gpu(use_pdl: bool) -> None:
    """Verify CUDA-Graph capture + 5 mutated replays with DeepSeek-V4.1 E=256 K=8 noaux_tc."""
    device = _require_sm12x()
    torch.manual_seed(808 + int(use_pdl))
    num_tokens, num_experts, top_k = 32, 256, 8

    logits = torch.randn((num_tokens, num_experts), dtype=torch.bfloat16, device=device)
    bias = torch.randn((num_experts,), dtype=torch.float32, device=device) * 0.2
    topk_ids = torch.empty((num_tokens, top_k), dtype=torch.int32, device=device)
    topk_weights = torch.empty((num_tokens, top_k), dtype=torch.float32, device=device)
    expert_counts = torch.empty((num_experts,), dtype=torch.int32, device=device)
    expert_offsets = torch.empty((num_experts + 1,), dtype=torch.int32, device=device)
    permuted_token_idx = torch.empty(
        (num_tokens * top_k,), dtype=torch.int32, device=device
    )
    unpermute_idx = torch.empty((num_tokens, top_k), dtype=torch.int32, device=device)

    compile_fused_router_permute(
        num_experts=num_experts,
        top_k=top_k,
        routing_mode="noaux_tc",
        n_group=8,
        topk_group=4,
        renormalize=True,
        has_bias=True,
        logits_bf16=True,
        bias_bf16=False,
        use_pdl=use_pdl,
        device=device,
    )

    s = torch.cuda.Stream(device=device)
    s.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(s):
        fused_router_permute(
            router_logits=logits,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            expert_counts=expert_counts,
            expert_offsets=expert_offsets,
            permuted_token_idx=permuted_token_idx,
            unpermute_idx=unpermute_idx,
            top_k=top_k,
            routing_mode="noaux_tc",
            n_group=8,
            topk_group=4,
            renormalize=True,
            routed_scaling_factor=2.5,
            e_score_correction_bias=bias,
            use_pdl=use_pdl,
        )
    s.synchronize()

    g = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g, stream=s):
            fused_router_permute(
                router_logits=logits,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                expert_counts=expert_counts,
                expert_offsets=expert_offsets,
                permuted_token_idx=permuted_token_idx,
                unpermute_idx=unpermute_idx,
                top_k=top_k,
                routing_mode="noaux_tc",
                n_group=8,
                topk_group=4,
                renormalize=True,
                routed_scaling_factor=2.5,
                e_score_correction_bias=bias,
                use_pdl=use_pdl,
            )

        for step in range(5):
            logits.copy_(torch.randn_like(logits))
            bias.copy_(torch.randn_like(bias) * 0.3)
            s.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(s):
                g.replay()
            s.synchronize()

            ref_ids, ref_w, ref_cnt, ref_off, _, _ = fused_router_permute_reference(
                router_logits=logits,
                top_k=top_k,
                routing_mode="noaux_tc",
                n_group=8,
                topk_group=4,
                renormalize=True,
                routed_scaling_factor=2.5,
                e_score_correction_bias=bias,
            )
            torch.cuda.synchronize(device)
            assert torch.equal(topk_ids, ref_ids)
            assert torch.equal(expert_counts, ref_cnt)
            assert torch.equal(expert_offsets, ref_off)
            torch.testing.assert_close(topk_weights, ref_w, atol=1e-5, rtol=1e-5)
            _assert_permute_bijection(
                num_tokens=num_tokens,
                num_experts=num_experts,
                top_k=top_k,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                expert_counts=expert_counts,
                expert_offsets=expert_offsets,
                permuted_token_idx=permuted_token_idx,
                unpermute_idx=unpermute_idx,
            )
    finally:
        g.reset()


def _make_early_release_logit_producer(total: int, delay_iters: int = 256):
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int32

    class _EarlyReleaseLogitProducer:
        def __init__(self, total_elems: int, iters: int):
            self.total = int(total_elems)
            self.delay_iters = int(iters)

        @cute.jit
        def __call__(self, out_buf, seed_val, stream):
            self.kernel(out_buf, seed_val).launch(
                grid=((self.total + 127) // 128, 1, 1),
                block=[128, 1, 1],
                stream=stream,
                use_pdl=False,
            )

        @cute.kernel
        def kernel(self, out_buf, seed_val):
            tid = Int32(cute.arch.thread_idx()[0])
            bid = Int32(cute.arch.block_idx()[0])
            idx = bid * Int32(128) + tid
            cute.arch.griddepcontrol_launch_dependents()
            if idx < Int32(self.total):
                acc = seed_val + Float32((idx * Int32(37)) % Int32(251)) * Float32(0.02)
                for _ in cutlass.range_constexpr(self.delay_iters):
                    acc = acc * Float32(0.999) + Float32(0.0012)
                out_buf[idx] = acc

    return _EarlyReleaseLogitProducer(total, delay_iters)


def test_pdl_early_release_producer_chain_gpu() -> None:
    """Verify PDL ``griddepcontrol_wait`` orders strictly after a producer that releases
    dependents BEFORE issuing its final router logit stores."""
    import cutlass.cute as cute
    from cutlass import Float32
    from cutlass.cute.runtime import from_dlpack

    from b12x._lib.utils.device import current_cuda_stream

    device = _require_sm12x()
    num_tokens, num_experts, top_k = 64, 256, 8

    logits = torch.full(
        (num_tokens, num_experts), -99.0, dtype=torch.float32, device=device
    )
    bias = torch.randn((num_experts,), dtype=torch.float32, device=device) * 0.2
    topk_ids = torch.empty((num_tokens, top_k), dtype=torch.int32, device=device)
    topk_weights = torch.empty((num_tokens, top_k), dtype=torch.float32, device=device)
    expert_counts = torch.empty((num_experts,), dtype=torch.int32, device=device)
    expert_offsets = torch.empty((num_experts + 1,), dtype=torch.int32, device=device)
    permuted_token_idx = torch.empty(
        (num_tokens * top_k,), dtype=torch.int32, device=device
    )
    unpermute_idx = torch.empty((num_tokens, top_k), dtype=torch.int32, device=device)

    producer = cute.compile(
        _make_early_release_logit_producer(num_tokens * num_experts),
        from_dlpack(logits.view(-1), assumed_align=16).mark_layout_dynamic(
            leading_dim=0
        ),
        Float32(0.5),
        current_cuda_stream(),
    )
    compile_fused_router_permute(
        num_experts=num_experts,
        top_k=top_k,
        routing_mode="noaux_tc",
        n_group=8,
        topk_group=4,
        renormalize=True,
        has_bias=True,
        logits_bf16=False,
        bias_bf16=False,
        use_pdl=True,
        device=device,
    )

    for step in range(8):
        logits.fill_(-99.0)
        producer(
            from_dlpack(logits.view(-1), assumed_align=16).mark_layout_dynamic(
                leading_dim=0
            ),
            Float32(0.2 + 0.15 * step),
            current_cuda_stream(),
        )
        fused_router_permute(
            router_logits=logits,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            expert_counts=expert_counts,
            expert_offsets=expert_offsets,
            permuted_token_idx=permuted_token_idx,
            unpermute_idx=unpermute_idx,
            top_k=top_k,
            routing_mode="noaux_tc",
            n_group=8,
            topk_group=4,
            renormalize=True,
            routed_scaling_factor=2.5,
            e_score_correction_bias=bias,
            use_pdl=True,
        )
        ref_ids, ref_w, ref_cnt, ref_off, _, _ = fused_router_permute_reference(
            router_logits=logits,
            top_k=top_k,
            routing_mode="noaux_tc",
            n_group=8,
            topk_group=4,
            renormalize=True,
            routed_scaling_factor=2.5,
            e_score_correction_bias=bias,
        )
        torch.cuda.synchronize(device)
        assert torch.equal(topk_ids, ref_ids)
        assert torch.equal(expert_counts, ref_cnt)
        assert torch.equal(expert_offsets, ref_off)
        torch.testing.assert_close(topk_weights, ref_w, atol=1e-5, rtol=1e-5)
        _assert_permute_bijection(
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            expert_counts=expert_counts,
            expert_offsets=expert_offsets,
            permuted_token_idx=permuted_token_idx,
            unpermute_idx=unpermute_idx,
        )


def test_nan_neg_inf_forbidden_group_and_scaling_overflow_safety_gpu() -> None:
    """SM120 regression: all-(-inf) softmax NaN never goes OOB, noaux_tc respects groups on -inf,
    and sigmoid(-50) * 1e30 divides before multiplying without FP32 overflow."""
    device = _require_sm12x()

    # 1) M=1, E=64, K=4, softmax, all logits -inf -> must produce [0, 1, 2, 3] and valid bijection.
    neg_inf = torch.full((1, 64), float("-inf"), dtype=torch.float32, device=device)
    ids = torch.full((1, 4), -9, dtype=torch.int32, device=device)
    w = torch.empty((1, 4), dtype=torch.float32, device=device)
    cnt = torch.empty((64,), dtype=torch.int32, device=device)
    off = torch.empty((65,), dtype=torch.int32, device=device)
    perm = torch.empty((4,), dtype=torch.int32, device=device)
    unp = torch.empty((1, 4), dtype=torch.int32, device=device)
    fused_router_permute(
        router_logits=neg_inf,
        topk_ids=ids,
        topk_weights=w,
        expert_counts=cnt,
        expert_offsets=off,
        permuted_token_idx=perm,
        unpermute_idx=unp,
        top_k=4,
        routing_mode="softmax",
    )
    torch.cuda.synchronize(device)
    assert ids[0].tolist() == [0, 1, 2, 3]
    _assert_permute_bijection(
        num_tokens=1,
        num_experts=64,
        top_k=4,
        topk_ids=ids,
        topk_weights=torch.zeros_like(w),
        expert_counts=cnt,
        expert_offsets=off,
        permuted_token_idx=perm,
        unpermute_idx=unp,
    )

    # 2) E=64, 2 groups, topk_group=1, K=4, only experts 32 & 33 finite -> must pick [32, 33, 34, 35].
    z_logits = torch.zeros((1, 64), dtype=torch.float32, device=device)
    inf_bias = torch.full((64,), float("-inf"), dtype=torch.float32, device=device)
    inf_bias[32] = 1.0
    inf_bias[33] = 0.5
    fused_router_permute(
        router_logits=z_logits,
        topk_ids=ids,
        topk_weights=w,
        expert_counts=cnt,
        expert_offsets=off,
        permuted_token_idx=perm,
        unpermute_idx=unp,
        top_k=4,
        routing_mode="noaux_tc",
        n_group=2,
        topk_group=1,
        e_score_correction_bias=inf_bias,
    )
    torch.cuda.synchronize(device)
    assert ids[0].tolist() == [32, 33, 34, 35]

    # 3) Sigmoid logits all -50, K=2, routed_scaling_factor=1e30 -> finite ~1.86e28, no FP32 overflow.
    low_logits = torch.full((1, 64), -50.0, dtype=torch.float32, device=device)
    ids2 = torch.empty((1, 2), dtype=torch.int32, device=device)
    w2 = torch.empty((1, 2), dtype=torch.float32, device=device)
    perm2 = torch.empty((2,), dtype=torch.int32, device=device)
    unp2 = torch.empty((1, 2), dtype=torch.int32, device=device)
    fused_router_permute(
        router_logits=low_logits,
        topk_ids=ids2,
        topk_weights=w2,
        expert_counts=cnt,
        expert_offsets=off,
        permuted_token_idx=perm2,
        unpermute_idx=unp2,
        top_k=2,
        routing_mode="sigmoid",
        renormalize=True,
        routed_scaling_factor=1e30,
    )
    ref_ids2, ref_w2, _, _, _, _ = fused_router_permute_reference(
        router_logits=low_logits,
        top_k=2,
        routing_mode="sigmoid",
        renormalize=True,
        routed_scaling_factor=1e30,
    )
    torch.cuda.synchronize(device)
    assert torch.equal(ids2, ref_ids2)
    assert torch.isfinite(w2).all()
    torch.testing.assert_close(w2, ref_w2, rtol=1e-4, atol=0.0)


def test_program_cache_registered_with_b12x_eviction_cpu() -> None:
    """Verify _PROGRAM_CACHE participates in b12x._lib.program_cache snapshot & eviction."""
    from b12x._lib.compile_plan import ProgramKey
    from b12x._lib.program_cache import (
        evict_unretained,
        program_cache_snapshot,
    )
    from b12x.moe import fused_router_permute as mod

    class _FakeCarrier:
        __b12x_programs__ = (
            ProgramKey("cute", "fused_router_permute_eviction_sentinel", "test"),
        )

    sentinel_key = mod.FusedRouterPermuteKey(
        device_ordinal=99,
        num_experts=64,
        top_k=2,
        routing_mode="softmax",
        n_group=1,
        topk_group=1,
        renormalize=True,
        has_bias=False,
        logits_bf16=False,
        bias_bf16=False,
        use_pdl=False,
    )
    sentinel = _FakeCarrier()
    with mod._PROGRAM_CACHE_LOCK:
        mod._PROGRAM_CACHE[sentinel_key] = sentinel
    try:
        snap = program_cache_snapshot()
        assert id(mod._PROGRAM_CACHE) in snap, (
            "_PROGRAM_CACHE must be registered with b12x._lib.program_cache"
        )
        assert sentinel_key in snap[id(mod._PROGRAM_CACHE)][1]
        removed = evict_unretained(frozenset())
        assert removed >= 1
        with mod._PROGRAM_CACHE_LOCK:
            assert sentinel_key not in mod._PROGRAM_CACHE
    finally:
        with mod._PROGRAM_CACHE_LOCK:
            mod._PROGRAM_CACHE.pop(sentinel_key, None)


def test_rejects_bool_and_float_group_and_device_args_cpu() -> None:
    """Verify premature int() coercion is not bypassed for bool/float group or bool device args."""
    logits = torch.randn((2, 64), dtype=torch.float32)
    for bad_val in (True, 2.0):
        with pytest.raises(ValueError):
            FusedMoERouterPermuteKernel(
                num_experts=64,
                top_k=4,
                routing_mode="noaux_tc",
                n_group=bad_val,  # type: ignore[arg-type]
                topk_group=1,
            )
        with pytest.raises(ValueError):
            FusedMoERouterPermuteKernel(
                num_experts=64,
                top_k=4,
                routing_mode="noaux_tc",
                n_group=4,
                topk_group=bad_val,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError):
            compile_fused_router_permute(
                num_experts=64,
                top_k=4,
                routing_mode="noaux_tc",
                n_group=bad_val,  # type: ignore[arg-type]
                topk_group=1,
                device="cuda:0",
            )
        with pytest.raises(ValueError):
            fused_router_permute_reference(
                router_logits=logits,
                top_k=4,
                routing_mode="noaux_tc",
                n_group=bad_val,  # type: ignore[arg-type]
                topk_group=1,
            )
    with pytest.raises(ValueError):
        compile_fused_router_permute(
            num_experts=64,
            top_k=4,
            routing_mode="softmax",
            device=True,  # type: ignore[arg-type]
        )


def test_e384_m512_skewed_high_expert_capacity_gpu() -> None:
    """Exercise (E=384, M=512, K=8) n_chunks=12 prefix-sum at max capacity with high-expert skew."""
    device = _require_sm12x()
    torch.manual_seed(384512)
    num_tokens, num_experts, top_k = 512, 384, 8
    logits = torch.randn((num_tokens, num_experts), dtype=torch.bfloat16, device=device)
    # Strongly bias experts >= 256 so the second half (n_chunks=12) carries heavy traffic.
    logits[:, 256:] += 3.5
    bias = torch.randn((num_experts,), dtype=torch.float32, device=device) * 0.25

    topk_ids = torch.empty((num_tokens, top_k), dtype=torch.int32, device=device)
    topk_weights = torch.empty((num_tokens, top_k), dtype=torch.float32, device=device)
    expert_counts = torch.empty((num_experts,), dtype=torch.int32, device=device)
    expert_offsets = torch.empty((num_experts + 1,), dtype=torch.int32, device=device)
    permuted_token_idx = torch.empty(
        (num_tokens * top_k,), dtype=torch.int32, device=device
    )
    unpermute_idx = torch.empty((num_tokens, top_k), dtype=torch.int32, device=device)

    fused_router_permute(
        router_logits=logits,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        expert_counts=expert_counts,
        expert_offsets=expert_offsets,
        permuted_token_idx=permuted_token_idx,
        unpermute_idx=unpermute_idx,
        top_k=top_k,
        routing_mode="sigmoid",
        renormalize=True,
        routed_scaling_factor=1.0,
        e_score_correction_bias=bias,
    )
    ref_ids, ref_w, ref_cnt, ref_off, _, _ = fused_router_permute_reference(
        router_logits=logits,
        top_k=top_k,
        routing_mode="sigmoid",
        renormalize=True,
        routed_scaling_factor=1.0,
        e_score_correction_bias=bias,
    )
    torch.cuda.synchronize(device)
    assert int(expert_counts[256:].sum().item()) > int(expert_counts[:256].sum().item())
    assert int(expert_offsets[-1].item()) == num_tokens * top_k
    assert torch.equal(topk_ids, ref_ids)
    assert torch.equal(expert_counts, ref_cnt)
    assert torch.equal(expert_offsets, ref_off)
    torch.testing.assert_close(topk_weights, ref_w, atol=1e-5, rtol=1e-5)
    _assert_permute_bijection(
        num_tokens=num_tokens,
        num_experts=num_experts,
        top_k=top_k,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        expert_counts=expert_counts,
        expert_offsets=expert_offsets,
        permuted_token_idx=permuted_token_idx,
        unpermute_idx=unpermute_idx,
    )


def test_strided_2d_column_slice_outputs_gpu() -> None:
    """Exercise non-contiguous 2D column slices (packed_2k[:, :k] / [:, k:]) on GPU."""
    device = _require_sm12x()
    torch.manual_seed(2026)
    num_tokens, num_experts, top_k = 32, 128, 8

    logits_wide = torch.randn(
        (num_tokens, num_experts + 16), dtype=torch.bfloat16, device=device
    )
    logits = logits_wide[:, :num_experts]
    assert not logits.is_contiguous()

    packed_2k = torch.full(
        (num_tokens, 2 * top_k), -77, dtype=torch.int32, device=device
    )
    topk_ids = packed_2k[:, :top_k]
    unpermute_idx = packed_2k[:, top_k:]
    assert not topk_ids.is_contiguous() and not unpermute_idx.is_contiguous()

    weights_wide = torch.empty(
        (num_tokens, 2 * top_k), dtype=torch.float32, device=device
    )
    topk_weights = weights_wide[:, :top_k]
    expert_counts = torch.empty((num_experts,), dtype=torch.int32, device=device)
    expert_offsets = torch.empty((num_experts + 1,), dtype=torch.int32, device=device)
    permuted_token_idx = torch.empty(
        (num_tokens * top_k,), dtype=torch.int32, device=device
    )

    fused_router_permute(
        router_logits=logits,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        expert_counts=expert_counts,
        expert_offsets=expert_offsets,
        permuted_token_idx=permuted_token_idx,
        unpermute_idx=unpermute_idx,
        top_k=top_k,
        routing_mode="softmax",
        renormalize=True,
    )
    ref_ids, ref_w, ref_cnt, ref_off, _, _ = fused_router_permute_reference(
        router_logits=logits,
        top_k=top_k,
        routing_mode="softmax",
        renormalize=True,
    )
    torch.cuda.synchronize(device)
    assert torch.equal(topk_ids, ref_ids)
    assert torch.equal(expert_counts, ref_cnt)
    assert torch.equal(expert_offsets, ref_off)
    torch.testing.assert_close(topk_weights, ref_w, atol=1e-5, rtol=1e-5)
    _assert_permute_bijection(
        num_tokens=num_tokens,
        num_experts=num_experts,
        top_k=top_k,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        expert_counts=expert_counts,
        expert_offsets=expert_offsets,
        permuted_token_idx=permuted_token_idx,
        unpermute_idx=unpermute_idx,
    )
