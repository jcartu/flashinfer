"""SM12x FP8 internal MoE ops against pure-Torch references."""

import math

import pytest
import torch
import torch.nn.functional as F

from flashinfer.cute_dsl import is_cute_dsl_available
from flashinfer.testing.utils import per_block_cast_to_fp8, per_token_cast_to_fp8
from flashinfer.utils import is_sm120a_supported

pytestmark = pytest.mark.skipif(
    not is_cute_dsl_available(), reason="cute_dsl not available"
)


def skip_if_not_sm120():
    if not (torch.cuda.is_available() and is_sm120a_supported(torch.device("cuda"))):
        pytest.skip("requires an SM120a device")


def calc_diff(x, y):
    x, y = x.double(), y.double()
    denom = (x * x + y * y).sum().item()
    return 0.0 if denom == 0 else 1.0 - 2.0 * (x * y).sum().item() / denom


def compute_padded_offset(offset: int, problem_idx: int) -> int:
    return (offset + problem_idx * 3) // 4 * 4


def per_token_cast_to_fp8_for_moe_gemm(x, token_offset):
    """Same MN-major padded-scale repacking as tests/grouped_mm/test_cute_sm120_fp8.py."""
    token_num = x.shape[0]
    num_experts = token_offset.numel() - 1
    x_fp8, sf = per_token_cast_to_fp8(x)
    scale_k = sf.size(1)
    m_padded = compute_padded_offset(token_num, num_experts)
    padded = torch.zeros((scale_k, m_padded), dtype=torch.float32, device=x.device)
    for i in range(num_experts):
        start, end = int(token_offset[i].item()), int(token_offset[i + 1].item())
        if start == end:
            continue
        padded_start = compute_padded_offset(start, i)
        padded[:, padded_start : padded_start + end - start] = sf[start:end].t()
    return x_fp8, padded


def make_inputs(m_per_expert_list, n, k):
    torch.random.manual_seed(0)
    num_experts = len(m_per_expert_list)
    offsets = [0]
    for m_pe in m_per_expert_list:
        offsets.append(offsets[-1] + m_pe)
    total_rows = offsets[-1]
    a = torch.randn((total_rows, k), dtype=torch.bfloat16, device="cuda")
    b = torch.randn(
        (num_experts, n, k), dtype=torch.bfloat16, device="cuda"
    ) / math.sqrt(k)
    m_indptr = torch.tensor(offsets, dtype=torch.int32, device="cuda")

    ref = torch.zeros((total_rows, n), dtype=torch.bfloat16, device="cuda")
    for i in range(num_experts):
        start, end = offsets[i], offsets[i + 1]
        if start < end:
            ref[start:end] = a[start:end] @ b[i].t()

    a_fp8, a_scale = per_token_cast_to_fp8_for_moe_gemm(a, m_indptr)
    b_fp8_list, b_sf_list = [], []
    for i in range(num_experts):
        b_i_fp8, b_i_sf = per_block_cast_to_fp8(b[i])
        b_fp8_list.append(b_i_fp8)
        b_sf_list.append(b_i_sf)
    b_fp8 = torch.stack(b_fp8_list, dim=0)
    b_scale = torch.stack(b_sf_list, dim=0).transpose(-1, -2).contiguous()
    return a_fp8, b_fp8, a_scale, b_scale, m_indptr, ref


def test_cute_dsl_sm12x_moe_gemm_fp8_matches_reference():
    skip_if_not_sm120()
    from flashinfer.fused_moe import cute_dsl_sm12x_moe_gemm_fp8

    a, b, a_scale, b_scale, m_indptr, ref = make_inputs([64, 64, 64, 64], 512, 512)
    out = cute_dsl_sm12x_moe_gemm_fp8(a, a_scale, b, b_scale, m_indptr)
    diff = calc_diff(out.float(), ref.float())
    assert diff < 1e-3, f"calc_diff={diff:.6e}"


def make_gated_inputs(m_per_expert_list, n, k, swiglu_limit=None):
    torch.random.manual_seed(0)
    offsets = [0]
    for count in m_per_expert_list:
        offsets.append(offsets[-1] + count)
    a = torch.randn(offsets[-1], k, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(
        len(m_per_expert_list), 2 * n, k, dtype=torch.bfloat16, device="cuda"
    ) / math.sqrt(k)
    m_indptr = torch.tensor(offsets, dtype=torch.int32, device="cuda")
    ref = torch.zeros(offsets[-1], n, dtype=torch.bfloat16, device="cuda")
    for expert in range(len(m_per_expert_list)):
        start, end = offsets[expert], offsets[expert + 1]
        if start < end:
            gemm1 = a[start:end] @ b[expert].t()
            linear, gate = gemm1[:, :n], gemm1[:, n:]
            if swiglu_limit is not None:
                gate = gate.clamp(max=swiglu_limit)
                linear = linear.clamp(-swiglu_limit, swiglu_limit)
            ref[start:end] = F.silu(gate) * linear
    a_fp8, a_scale = per_token_cast_to_fp8_for_moe_gemm(a, m_indptr)
    b_fp8, b_scale = zip(*(per_block_cast_to_fp8(x) for x in b), strict=True)
    return (
        a_fp8,
        torch.stack(b_fp8),
        a_scale,
        torch.stack(b_scale).transpose(-1, -2).contiguous(),
        m_indptr,
        ref,
    )


def test_cute_dsl_sm12x_fc1_act_fp8_matches_reference():
    skip_if_not_sm120()
    from flashinfer.fused_moe import cute_dsl_sm12x_fc1_act_fp8

    a, b, a_sf, b_sf, offsets, ref = make_gated_inputs([64] * 4, 512, 512)
    out = cute_dsl_sm12x_fc1_act_fp8(a, a_sf, b, b_sf, offsets)
    assert calc_diff(out.float(), ref.float()) < 2e-3


def test_cute_dsl_sm12x_fc1_act_q1_fp8_smoke():
    skip_if_not_sm120()
    from flashinfer.fused_moe import cute_dsl_sm12x_fc1_act_q1_fp8

    a, b, a_sf, b_sf, offsets, _ = make_gated_inputs([64] * 4, 512, 512)
    q, sf = cute_dsl_sm12x_fc1_act_q1_fp8(a, a_sf, b, b_sf, offsets)
    assert (
        q.dtype == torch.float8_e4m3fn
        and not torch.isnan(q.float()).any()
        and sf.numel() > 0
    )


def test_cute_dsl_sm12x_fc1_act_q1_fp8_swiglu_clamp_and_output_reuse():
    skip_if_not_sm120()
    from flashinfer.fused_moe import cute_dsl_sm12x_fc1_act_q1_fp8

    limit = 0.25
    a, b, a_sf, b_sf, offsets, ref = make_gated_inputs(
        [64] * 4, 512, 512, swiglu_limit=limit
    )
    out_q = torch.empty_like(a)
    out_sf = torch.zeros(
        (4, compute_padded_offset(a.shape[0], offsets.numel() - 1)),
        dtype=torch.float32,
        device="cuda",
    )
    q, sf = cute_dsl_sm12x_fc1_act_q1_fp8(
        a,
        a_sf,
        b,
        b_sf,
        offsets,
        swiglu_limit=limit,
        out_q=out_q,
        out_sf=out_sf,
    )
    assert q.data_ptr() == out_q.data_ptr()
    assert sf.data_ptr() == out_sf.data_ptr()
    dequant = torch.empty_like(ref, dtype=torch.float32)
    for expert in range(offsets.numel() - 1):
        start, end = map(int, offsets[expert : expert + 2].tolist())
        padded_start = compute_padded_offset(start, expert)
        scales = sf[:, padded_start : padded_start + end - start].t()
        dequant[start:end] = (
            q[start:end].float().reshape(end - start, -1, 128) * scales[:, :, None]
        ).reshape(end - start, -1)
    assert calc_diff(dequant, ref.float()) < 2e-2


def test_cute_dsl_sm12x_fc2_finalize_fp8_smoke():
    skip_if_not_sm120()
    from flashinfer.fused_moe import cute_dsl_sm12x_fc2_finalize_fp8

    a, b, a_sf, b_sf, offsets, _ = make_inputs([64] * 4, 512, 512)
    rows = a.shape[0]
    tok = torch.randint(0, rows, (rows,), device="cuda", dtype=torch.int32)
    out = cute_dsl_sm12x_fc2_finalize_fp8(
        a, a_sf, b, b_sf, offsets, tok, torch.rand(rows, device="cuda"), rows
    )
    assert out.shape == (rows, 512) and not torch.isnan(out.float()).any()


@pytest.mark.parametrize("tile_m", [32, 64, 128])
@pytest.mark.parametrize(
    "case_name",
    ["single_and_empty", "bm_minus_1", "bm_exact", "bm_plus_1"],
)
@pytest.mark.parametrize("poison_byte", [0x7F, 0xFF], ids=["pos_nan", "neg_nan"])
def test_cute_dsl_sm12x_fc2_finalize_fp8_ignores_nan_poisoned_tail(
    tile_m, case_name, poison_byte
):
    """Padded tail rows containing E4M3FN NaN bytes must not corrupt valid scattered tokens."""
    skip_if_not_sm120()
    from flashinfer.fused_moe import cute_dsl_sm12x_fc2_finalize_fp8

    counts_map = {
        "single_and_empty": [1, 0, 13, 0],
        "bm_minus_1": [tile_m - 1],
        "bm_exact": [tile_m],
        "bm_plus_1": [tile_m + 1],
    }
    counts = counts_map[case_name]
    hidden, inter = 512, 256
    a_valid, b, a_sf, b_sf, offsets, gemm_ref = make_inputs(counts, hidden, inter)
    routed_rows = int(offsets[-1].item())
    tail_rows = tile_m + 32
    total_rows = routed_rows + tail_rows
    num_tokens = routed_rows + 8

    # Permuted unique destination token per routed row validates token addressing and bitwise parity.
    perm = torch.randperm(routed_rows, device="cuda", dtype=torch.int32)
    weights = torch.linspace(0.25, 1.0, routed_rows, device="cuda", dtype=torch.float32)

    a_clean = torch.zeros((total_rows, inter), dtype=torch.float8_e4m3fn, device="cuda")
    a_clean[:routed_rows].copy_(a_valid)

    a_poison = torch.full(
        (total_rows, inter), poison_byte, dtype=torch.uint8, device="cuda"
    ).view(torch.float8_e4m3fn)
    a_poison[:routed_rows].copy_(a_valid)

    # Pad a_sf width to cover the allocated tail (zeroed scales like production sf1.zero_()).
    num_experts = len(counts)
    sf_cols = compute_padded_offset(total_rows, num_experts) + tile_m
    a_sf_padded = torch.zeros(
        (a_sf.shape[0], sf_cols), dtype=torch.float32, device="cuda"
    )
    a_sf_padded[:, : a_sf.shape[1]].copy_(a_sf)

    out_clean = torch.zeros((num_tokens, hidden), dtype=torch.bfloat16, device="cuda")
    out_poison = torch.zeros((num_tokens, hidden), dtype=torch.bfloat16, device="cuda")

    cute_dsl_sm12x_fc2_finalize_fp8(
        a_clean,
        a_sf_padded,
        b,
        b_sf,
        offsets,
        perm,
        weights,
        num_tokens,
        out=out_clean,
        tile=(tile_m, 128, 128),
    )
    cute_dsl_sm12x_fc2_finalize_fp8(
        a_poison,
        a_sf_padded,
        b,
        b_sf,
        offsets,
        perm,
        weights,
        num_tokens,
        out=out_poison,
        tile=(tile_m, 128, 128),
    )
    torch.cuda.synchronize()

    expected = torch.zeros((num_tokens, hidden), dtype=torch.float32, device="cuda")
    expected[perm.long()] = gemm_ref.float() * weights[:, None]

    assert torch.isfinite(out_poison).all()
    assert out_poison[:routed_rows].abs().sum().item() > 0
    assert torch.equal(out_poison.view(torch.uint16), out_clean.view(torch.uint16))
    assert calc_diff(out_poison[:routed_rows].float(), expected[:routed_rows]) < 5e-3
    # Unrouted destination tokens must remain untouched zeros.
    assert bool((out_poison[routed_rows:] == 0).all().item())


def test_cute_dsl_sm12x_fc2_finalize_fp8_valid_nan_still_propagates():
    """Positive control: a NaN inside a valid routed row must still propagate to its destination token."""
    skip_if_not_sm120()
    from flashinfer.fused_moe import cute_dsl_sm12x_fc2_finalize_fp8

    a_valid, b, a_sf, b_sf, offsets, _ = make_inputs([1, 5], 512, 256)
    routed_rows = int(offsets[-1].item())
    a_valid.view(torch.uint8)[0].fill_(0x7F)
    tok = torch.arange(routed_rows, device="cuda", dtype=torch.int32)
    wts = torch.ones(routed_rows, device="cuda", dtype=torch.float32)
    out = torch.zeros((routed_rows, 512), dtype=torch.bfloat16, device="cuda")

    cute_dsl_sm12x_fc2_finalize_fp8(
        a_valid,
        a_sf,
        b,
        b_sf,
        offsets,
        tok,
        wts,
        routed_rows,
        out=out,
        tile=(64, 128, 128),
    )
    torch.cuda.synchronize()
    assert bool(torch.isnan(out[0]).any().item())
    assert bool(torch.isfinite(out[1:]).all().item())


def test_cute_dsl_sm12x_fp8_fc1_to_fc2_pipeline_ignores_nan_poisoned_q1_tail():
    """End-to-end Q0 -> FC1 -> FC2 with unrouted -1 routes and NaN-poisoned q1 matches zeroed q1."""
    skip_if_not_sm120()
    from flashinfer.fused_moe import (
        cute_dsl_sm12x_fc1_act_q1_fp8,
        cute_dsl_sm12x_fc2_finalize_fp8,
    )
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_fp8_fc1_act_q1 import (
        out_sf_shape,
    )
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_fp8_q0_route_triton import (
        fp8_q0_route_triton,
        fp8_q0_route_workspace_shapes,
    )
    from flashinfer.tllm_enums import ActivationType

    torch.manual_seed(0)
    device = torch.device("cuda")
    tokens, hidden, inter, num_experts, top_k = 32, 512, 256, 8, 4
    total_pairs = tokens * top_k

    x = torch.randn((tokens, hidden), device=device, dtype=torch.bfloat16) * 0.25
    w1 = (torch.randn((num_experts, 2 * inter, hidden), device=device) * 0.2).to(
        torch.float8_e4m3fn
    )
    w1_sf = torch.full(
        (num_experts, (2 * inter) // 128, hidden // 128),
        0.125,
        device=device,
        dtype=torch.float32,
    )
    w2 = (torch.randn((num_experts, hidden, inter), device=device) * 0.2).to(
        torch.float8_e4m3fn
    )
    w2_sf = (
        torch.full(
            (num_experts, hidden // 128, inter // 128),
            0.125,
            device=device,
            dtype=torch.float32,
        )
        .transpose(1, 2)
        .contiguous()
    )

    route_idx = torch.randint(
        0, num_experts, (tokens, top_k), device=device, dtype=torch.int32
    )
    route_idx[-8:] = -1  # Unrouted tail rows left unwritten in q1 by FC1
    route_w = torch.full(
        (tokens, top_k), 1.0 / top_k, device=device, dtype=torch.float32
    )

    shape13, shape2 = fp8_q0_route_workspace_shapes(tokens, hidden, top_k, num_experts)
    sf1_shape = tuple(int(d) for d in out_sf_shape(total_pairs, inter, num_experts))

    outs = {}
    for mode in ("zeroed", "poisoned"):
        ws13 = torch.empty(shape13, device=device, dtype=torch.bfloat16)
        ws2 = torch.empty(shape2, device=device, dtype=torch.bfloat16)
        q1 = (
            torch.zeros((total_pairs, inter), device=device, dtype=torch.float8_e4m3fn)
            if mode == "zeroed"
            else torch.full(
                (total_pairs, inter), 0x7F, device=device, dtype=torch.uint8
            ).view(torch.float8_e4m3fn)
        )
        sf1 = torch.zeros(sf1_shape, device=device, dtype=torch.float32)
        out = torch.zeros((tokens, hidden), device=device, dtype=torch.bfloat16)

        offsets, token_map, route_weights, a_q, a_scale = fp8_q0_route_triton(
            x, route_idx, route_w, num_experts, workspace13=ws13, workspace2=ws2
        )
        cute_dsl_sm12x_fc1_act_q1_fp8(
            a_q,
            a_scale,
            w1,
            w1_sf,
            offsets,
            activation=ActivationType.Swiglu,
            swiglu_limit=None,
            out_q=q1,
            out_sf=sf1,
        )
        if mode == "poisoned":
            # Confirm FC1 really left the unrouted tail NaN-poisoned before FC2 executes.
            routed_total = int(offsets[-1].item())
            assert routed_total < total_pairs
            assert bool((q1.view(torch.uint8)[routed_total:] == 0x7F).all().item())
        cute_dsl_sm12x_fc2_finalize_fp8(
            q1, sf1, w2, w2_sf, offsets, token_map, route_weights, tokens, out=out
        )
        torch.cuda.synchronize()
        outs[mode] = out

    assert torch.isfinite(outs["poisoned"]).all()
    assert outs["poisoned"][:-8].abs().sum().item() > 0
    assert calc_diff(outs["poisoned"][:-8].float(), outs["zeroed"][:-8].float()) < 1e-4
    assert bool((outs["poisoned"][-8:] == 0).all().item())
