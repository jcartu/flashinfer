# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Multi-GPU SM120 parity and CUDA-graph tests for PCIeWireMxfp8RSAG.

Launch with:
    torchrun --standalone --nproc_per_node=4 -m pytest -q \
        tests/experimental/b12x/comm/test_wire_mxfp8_rsag_gpu.py
"""

from __future__ import annotations

import math
import os
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

from b12x.comm.pcie.pcie_wire_mxfp8 import (
    PCIeWireMxfp8RSAG,
    mxfp8_dequantize_reference,
    mxfp8_rs_rmsnorm_mxfp8_ag_reference,
    rs_rmsnorm_mxfp8_ag_reference,
    scale_mma_num_bytes,
    swizzle_mxfp8_scales_mma,
    wht_mxfp8_rs_rmsnorm_mxfp8_ag_reference,
)

pytestmark = pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) not in (2, 3, 4, 6, 8)
    or not torch.cuda.is_available(),
    reason="requires multi-GPU torchrun on CUDA",
)


def _init_dist() -> tuple[int, int, torch.device]:
    if not dist.is_initialized():
        dist.init_process_group("gloo", timeout=timedelta(seconds=120))
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    return rank, world_size, device


@pytest.mark.parametrize("rows", [4, 16, 128, 1024])
@pytest.mark.parametrize("row_elems", [4096, 7168])
@pytest.mark.parametrize("has_residual", [False, True])
def test_wire_mxfp8_rsag_bf16_wire_bit_exact_parity(
    rows: int,
    row_elems: int,
    has_residual: bool,
) -> None:
    rank, world_size, device = _init_dist()
    if rows % world_size != 0:
        pytest.skip("rows not divisible by world_size")

    shard_rows = rows // world_size
    # Deterministic per-rank inputs generated identically on every rank so each rank
    # can build the exact reference without extra collective gathers.
    all_inputs = []
    all_residuals = []
    for r in range(world_size):
        g = torch.Generator(device="cpu").manual_seed(1000 + r)
        all_inputs.append(
            (torch.randn((rows, row_elems), generator=g, dtype=torch.float32) * 0.5)
            .to(torch.bfloat16)
            .to(device)
        )
        all_residuals.append(
            (
                torch.randn((shard_rows, row_elems), generator=g, dtype=torch.float32)
                * 0.5
            )
            .to(torch.bfloat16)
            .to(device)
        )
    gw = torch.Generator(device="cpu").manual_seed(777)
    norm_weight = (
        (torch.randn((row_elems,), generator=gw, dtype=torch.float32) * 0.25 + 1.0)
        .to(torch.bfloat16)
        .to(device)
    )

    runtime = PCIeWireMxfp8RSAG(
        rank=rank,
        world_size=world_size,
        max_rows=rows,
        row_elems=row_elems,
        rs_wire="bf16",
        device=device,
    )
    try:
        res_in = all_residuals[rank] if has_residual else None
        res_out = (
            torch.empty((shard_rows, row_elems), dtype=torch.bfloat16, device=device)
            if has_residual
            else None
        )
        out_val, out_sf, out_mma, got_res = runtime.rs_rmsnorm_mxfp8_ag(
            all_inputs[rank],
            norm_weight,
            eps=1e-6,
            residual=res_in,
            residual_out=res_out,
        )
        torch.cuda.synchronize()
        dist.barrier()

        ref_val, ref_sf, ref_mma, ref_res = rs_rmsnorm_mxfp8_ag_reference(
            all_inputs,
            norm_weight,
            eps=1e-6,
            residuals=all_residuals if has_residual else None,
        )
        assert out_sf is not None and out_mma is not None
        # Scale bytes and MMA-swizzled scale bytes must match bit-for-bit.
        assert torch.equal(out_sf, ref_sf)
        assert torch.equal(out_mma, ref_mma)
        # Quantized FP8 E4M3 codes must match reference within <= 1 FP8 ULP
        # (rsqrt.approx.ftz.f32 can flip ~1e-6 of elements sitting on an E4M3
        # midpoint by 1 ULP, which is 12.5% = 0.125 in float32, not 1%).
        got_u8 = out_val.view(torch.uint8).to(torch.int32)
        ref_u8 = ref_val.view(torch.uint8).to(torch.int32)
        got_f = mxfp8_dequantize_reference(out_val, out_sf)
        ref_f = mxfp8_dequantize_reference(ref_val, ref_sf)
        same_sign = (got_u8 & 0x80) == (ref_u8 & 0x80)
        both_zero = (got_f == 0.0) & (ref_f == 0.0)
        ulp_diff = (got_u8 - ref_u8).abs()
        within_1_ulp = both_zero | (same_sign & (ulp_diff <= 1))
        assert bool(within_1_ulp.all().item()), (
            f"max FP8 ULP diff={int(ulp_diff.max().item())}, "
            f"bad_elems={int((~within_1_ulp).sum().item())}/{got_u8.numel()}"
        )
        flip_rate = float(((got_u8 != ref_u8) & ~both_zero).float().mean().item())
        assert flip_rate < 1e-4, f"too many 1-ULP flips: {flip_rate:.6f}"
        cos_bf16 = torch.nn.functional.cosine_similarity(
            got_f.flatten(), ref_f.flatten(), dim=0
        ).item()
        assert cos_bf16 > 0.999999, f"cos_bf16={cos_bf16}"
        if has_residual and got_res is not None:
            assert torch.equal(got_res, ref_res[rank])
        dist.barrier()
    finally:
        runtime.close()


@pytest.mark.parametrize("rs_wire", ["mxfp8", "wht_mxfp8"])
@pytest.mark.parametrize("rows", [16, 256])
@pytest.mark.parametrize("row_elems", [4096, 7168])
def test_wire_mxfp8_rsag_compressed_rs_wire_parity_and_snr(
    rs_wire: str,
    rows: int,
    row_elems: int,
) -> None:
    rank, world_size, device = _init_dist()
    if rows % world_size != 0:
        pytest.skip("rows not divisible by world_size")

    all_inputs = []
    for r in range(world_size):
        g = torch.Generator(device="cpu").manual_seed(2000 + r)
        t = torch.randn((rows, row_elems), generator=g, dtype=torch.float32) * 0.5
        t[:, 0::32] *= 40.0  # Stress 40x channel outliers on both compressed RS modes.
        all_inputs.append(t.to(torch.bfloat16).to(device))
    gw = torch.Generator(device="cpu").manual_seed(888)
    norm_weight = (
        (torch.randn((row_elems,), generator=gw, dtype=torch.float32) * 0.25 + 1.0)
        .to(torch.bfloat16)
        .to(device)
    )

    runtime = PCIeWireMxfp8RSAG(
        rank=rank,
        world_size=world_size,
        max_rows=rows,
        row_elems=row_elems,
        rs_wire=rs_wire,
        device=device,
    )
    try:
        out_val, out_sf, out_mma, _ = runtime.rs_rmsnorm_mxfp8_ag(
            all_inputs[rank], norm_weight, eps=1e-6
        )
        torch.cuda.synchronize()
        dist.barrier()

        ref_fn = (
            mxfp8_rs_rmsnorm_mxfp8_ag_reference
            if rs_wire == "mxfp8"
            else wht_mxfp8_rs_rmsnorm_mxfp8_ag_reference
        )
        ref_q_val, ref_q_sf, _, _ = ref_fn(all_inputs, norm_weight, eps=1e-6)
        ref_bf16_val, ref_bf16_sf, _, _ = rs_rmsnorm_mxfp8_ag_reference(
            all_inputs, norm_weight, eps=1e-6
        )
        assert out_sf is not None and out_mma is not None
        got_f = mxfp8_dequantize_reference(out_val, out_sf)
        ref_q_f = mxfp8_dequantize_reference(ref_q_val, ref_q_sf)
        ref_bf16_f = mxfp8_dequantize_reference(ref_bf16_val, ref_bf16_sf)

        cos_vs_ref = torch.nn.functional.cosine_similarity(
            got_f.flatten(), ref_q_f.flatten(), dim=0
        ).item()
        cos_vs_bf16 = torch.nn.functional.cosine_similarity(
            got_f.flatten(), ref_bf16_f.flatten(), dim=0
        ).item()
        assert cos_vs_ref > 0.9995, f"{rs_wire} kernel drift: cos_vs_ref={cos_vs_ref}"
        assert cos_vs_bf16 > 0.995, (
            f"{rs_wire} vs BF16 drift: cos_vs_bf16={cos_vs_bf16}"
        )
        sig_power = float((ref_bf16_f**2).mean().item())
        err_power = float(((got_f - ref_bf16_f) ** 2).mean().item())
        ref_err_power = float(((ref_q_f - ref_bf16_f) ** 2).mean().item())
        snr_db = 10.0 * math.log10(max(sig_power, 1e-12) / max(err_power, 1e-12))
        ref_snr_db = 10.0 * math.log10(
            max(sig_power, 1e-12) / max(ref_err_power, 1e-12)
        )
        # Under 40x channel outliers, WHT-32 spreads outlier energy across 32 lanes
        # (~31.0-31.2 dB), outperforming unrotated block-32 MXFP8 (~28.0-28.7 dB).
        min_snr_db = 30.0 if rs_wire == "wht_mxfp8" else 27.0
        assert snr_db > min_snr_db, (
            f"{rs_wire} SNR under 40x outliers too low: {snr_db:.2f} dB (min {min_snr_db:.1f} dB)"
        )
        assert abs(snr_db - ref_snr_db) < 0.25, (
            f"{rs_wire} kernel SNR ({snr_db:.2f} dB) drifted from CPU reference ({ref_snr_db:.2f} dB)"
        )
        expected_mma = swizzle_mxfp8_scales_mma(out_sf)
        assert torch.equal(out_mma, expected_mma), (
            f"{rs_wire} out_scale_mma mismatch vs swizzle_mxfp8_scales_mma"
        )
        dist.barrier()
    finally:
        runtime.close()


@pytest.mark.parametrize("rs_wire", ["bf16", "mxfp8", "wht_mxfp8"])
@pytest.mark.parametrize(("first_shard", "second_shard"), [(64, 64), (65, 1)])
def test_wire_mxfp8_rsag_cuda_graph_replay(
    rs_wire: str, first_shard: int, second_shard: int
) -> None:
    # Also alternate a multi-row CTA grid and a single CTA on one allocation.
    rank, world_size, device = _init_dist()
    rows, row_elems = first_shard * world_size, 4096
    rows2 = second_shard * world_size
    groups_k = row_elems // 32
    mma_bytes = scale_mma_num_bytes(rows, row_elems)

    inp1 = torch.empty((rows, row_elems), dtype=torch.bfloat16, device=device)
    inp2 = torch.empty((rows2, row_elems), dtype=torch.bfloat16, device=device)
    gw = torch.Generator(device="cpu").manual_seed(909)
    norm_weight = (
        (torch.randn((row_elems,), generator=gw, dtype=torch.float32) * 0.25 + 1.0)
        .to(torch.bfloat16)
        .to(device)
    )
    out1_val = torch.empty((rows, row_elems), dtype=torch.float8_e4m3fn, device=device)
    out1_sf = torch.empty((rows, groups_k), dtype=torch.uint8, device=device)
    out1_mma = torch.empty((mma_bytes,), dtype=torch.uint8, device=device)
    out2_val = torch.empty((rows2, row_elems), dtype=torch.float8_e4m3fn, device=device)
    out2_sf = torch.empty((rows2, groups_k), dtype=torch.uint8, device=device)
    out2_mma = torch.empty(
        (scale_mma_num_bytes(rows2, row_elems),), dtype=torch.uint8, device=device
    )

    runtime = PCIeWireMxfp8RSAG(
        rank=rank,
        world_size=world_size,
        max_rows=rows,
        row_elems=row_elems,
        rs_wire=rs_wire,
        device=device,
    )
    stream = torch.cuda.Stream(device=device)
    try:
        # Warm up the specialization shared by both graph nodes.
        inp1.fill_(float(rank + 1))
        inp2.fill_(-float(rank + 1))
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            runtime.rs_rmsnorm_mxfp8_ag(
                inp1,
                norm_weight,
                out_values=out1_val,
                out_scale_rows=out1_sf,
                out_scale_mma=out1_mma,
            )
        torch.cuda.synchronize()
        dist.barrier()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream), runtime.capture(stream=stream):
            runtime.rs_rmsnorm_mxfp8_ag(
                inp1,
                norm_weight,
                out_values=out1_val,
                out_scale_rows=out1_sf,
                out_scale_mma=out1_mma,
            )
            runtime.rs_rmsnorm_mxfp8_ag(
                inp2,
                norm_weight,
                out_values=out2_val,
                out_scale_rows=out2_sf,
                out_scale_mma=out2_mma,
            )

        ref_fn = (
            rs_rmsnorm_mxfp8_ag_reference
            if rs_wire == "bf16"
            else (
                mxfp8_rs_rmsnorm_mxfp8_ag_reference
                if rs_wire == "mxfp8"
                else wht_mxfp8_rs_rmsnorm_mxfp8_ag_reference
            )
        )
        for step in range(8):
            all_in1 = []
            all_in2 = []
            for r in range(world_size):
                g1 = torch.Generator(device="cpu").manual_seed(4000 + step * 16 + r)
                g2 = torch.Generator(device="cpu").manual_seed(5000 + step * 16 + r)
                all_in1.append(
                    (torch.randn((rows, row_elems), generator=g1) * 0.5)
                    .to(torch.bfloat16)
                    .to(device)
                )
                all_in2.append(
                    (torch.randn((rows2, row_elems), generator=g2) * 0.5)
                    .to(torch.bfloat16)
                    .to(device)
                )
            inp1.copy_(all_in1[rank])
            inp2.copy_(all_in2[rank])
            out1_val.zero_()
            out1_sf.zero_()
            out1_mma.fill_(0xFF)
            out2_val.zero_()
            out2_sf.zero_()
            out2_mma.fill_(0xFF)
            torch.cuda.synchronize()
            dist.barrier()
            graph.replay()
            torch.cuda.synchronize()

            for node_idx, (all_in, ov, osf, omma) in enumerate(
                [
                    (all_in1, out1_val, out1_sf, out1_mma),
                    (all_in2, out2_val, out2_sf, out2_mma),
                ]
            ):
                ref_v, ref_sf, ref_mma, _ = ref_fn(all_in, norm_weight, eps=1e-6)
                got_f = mxfp8_dequantize_reference(ov, osf)
                ref_f = mxfp8_dequantize_reference(ref_v, ref_sf)
                cos = torch.nn.functional.cosine_similarity(
                    got_f.flatten(), ref_f.flatten(), dim=0
                ).item()
                assert cos > 0.9995, (
                    f"step={step} node={node_idx} rs_wire={rs_wire} cos={cos}"
                )
                if rs_wire == "bf16":
                    assert torch.equal(osf, ref_sf)
                    assert torch.equal(omma, ref_mma)
                else:
                    assert torch.equal(omma, swizzle_mxfp8_scales_mma(osf))
        dist.barrier()
    finally:
        runtime.close()
