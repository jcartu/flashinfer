# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit, math, geometry, and PTX-contract tests for Wire-MXFP8 RSAG."""

from __future__ import annotations

import inspect
import math

import pytest
import torch

from b12x.comm.pcie import _wire_mxfp8_cute
from b12x.comm.pcie.pcie_twoshot import _SIGNAL_BYTES
from b12x.comm.pcie.pcie_wire_mxfp8 import (
    _make_layout,
    mxfp8_dequantize_reference,
    mxfp8_quantize_reference,
    mxfp8_rs_rmsnorm_mxfp8_ag_reference,
    rs_rmsnorm_mxfp8_ag_reference,
    scale_mma_num_bytes,
    swizzle_mxfp8_scales_mma,
    wht32_reference,
    wht_mxfp8_rs_rmsnorm_mxfp8_ag_reference,
    wire_bytes_per_row,
)


@pytest.mark.parametrize("world_size", [2, 3, 4, 6, 8])
@pytest.mark.parametrize("rs_wire", ["bf16", "mxfp8", "wht_mxfp8"])
def test_wire_mxfp8_layout_alignment_and_disjoint_regions(
    world_size: int,
    rs_wire: str,
) -> None:
    max_rows = 512 * world_size if world_size != 6 else 510
    layout = _make_layout(max_rows, 7168, world_size, rs_wire=rs_wire)
    assert layout.signal_bytes == _SIGNAL_BYTES
    assert layout.signal_bytes % 256 == 0
    assert layout.rs_shard_bytes % 256 == 0
    assert layout.ag_offset % 256 == 0
    assert layout.ag_shard_bytes % 256 == 0
    assert layout.ag_sf_offset % 256 == 0
    assert layout.ag_sf_shard_bytes % 256 == 0
    assert layout.slot_bytes % 256 == 0
    assert layout.slab_bytes == layout.signal_bytes + 2 * layout.slot_bytes

    # RS and AG regions must be strictly disjoint within each slot to eliminate
    # Phase-2 peer AG-write vs local RS-read hazards.
    rs_end = (
        layout.rs_sf_offset + world_size * layout.rs_sf_shard_bytes
        if rs_wire in ("mxfp8", "wht_mxfp8")
        else world_size * layout.rs_shard_bytes
    )
    assert rs_end <= layout.ag_offset
    assert layout.ag_offset + world_size * layout.ag_shard_bytes <= layout.ag_sf_offset
    assert (
        layout.ag_sf_offset + world_size * layout.ag_sf_shard_bytes <= layout.slot_bytes
    )

    if rs_wire in ("mxfp8", "wht_mxfp8"):
        bf16_layout = _make_layout(max_rows, 7168, world_size, rs_wire="bf16")
        assert layout.slot_bytes < bf16_layout.slot_bytes


@pytest.mark.parametrize(
    ("max_rows", "row_elems", "world_size", "rs_wire"),
    [
        (0, 4096, 4, "bf16"),
        (10, 4096, 4, "bf16"),
        (16, 100, 4, "bf16"),
        (16, 8320, 4, "bf16"),
        (16, 4096, 5, "bf16"),
        (16, 4096, 4, "fp4_invalid"),
    ],
)
def test_wire_mxfp8_layout_rejects_invalid_contracts(
    max_rows: int,
    row_elems: int,
    world_size: int,
    rs_wire: str,
) -> None:
    with pytest.raises(ValueError):
        _make_layout(max_rows, row_elems, world_size, rs_wire=rs_wire)


@pytest.mark.parametrize("row_elems", [2048, 4096, 7168, 8192])
def test_wire_bytes_compression_ratio(row_elems: int) -> None:
    bf16_b = wire_bytes_per_row(row_elems, wire_format="bf16")
    mxfp8_b = wire_bytes_per_row(row_elems, wire_format="mxfp8")
    ratio = bf16_b / mxfp8_b
    assert math.isclose(ratio, 2.0 / 1.03125, rel_tol=1e-9)
    assert ratio > 1.939


def test_wht32_exact_self_inverse_and_linearity() -> None:
    torch.manual_seed(42)
    x = torch.randn((16, 256), dtype=torch.float32)
    y = torch.randn((16, 256), dtype=torch.float32)
    # Self-inverse up to exact factor 32.
    roundtrip = wht32_reference(wht32_reference(x)) / 32.0
    assert torch.allclose(roundtrip, x, atol=1e-5, rtol=1e-5)
    # Linearity: sum_r H_32(x_r) == H_32(sum_r x_r).
    lhs = wht32_reference(x) + wht32_reference(y)
    rhs = wht32_reference(x + y)
    assert torch.allclose(lhs, rhs, atol=1e-4, rtol=1e-4)


def test_mxfp8_and_wht32_rs_snr_characteristics() -> None:
    """Verify exact SNR regimes: direct MXFP8 preserves 32+ dB under 40x outliers,
    while WHT-32 reduces block crest factor on Gaussian activations."""
    torch.manual_seed(7)
    world_size, rows, cols = 4, 16, 512

    # 1. Gaussian activations: WHT-32 flattens block peak-to-RMS and beats direct MXFP8.
    gauss_inputs = [
        torch.randn((rows, cols), dtype=torch.bfloat16) for _ in range(world_size)
    ]
    exact_g = sum(t.to(torch.float32) for t in gauss_inputs)
    direct_g = gauss_inputs[0].to(torch.float32).clone()
    wht_g = wht32_reference(gauss_inputs[0].to(torch.float32))
    for r in range(1, world_size):
        qd, sfd, _ = mxfp8_quantize_reference(gauss_inputs[r].to(torch.float32))
        direct_g = direct_g + mxfp8_dequantize_reference(qd, sfd)
        qw, sfw, _ = mxfp8_quantize_reference(
            wht32_reference(gauss_inputs[r].to(torch.float32))
        )
        wht_g = wht_g + mxfp8_dequantize_reference(qw, sfw)
    wht_g = wht32_reference(wht_g) / 32.0
    p_g = exact_g.pow(2).mean().item()
    direct_g_snr = 10.0 * math.log10(p_g / (direct_g - exact_g).pow(2).mean().item())
    wht_g_snr = 10.0 * math.log10(p_g / (wht_g - exact_g).pow(2).mean().item())
    assert direct_g_snr > 32.0
    assert wht_g_snr > direct_g_snr

    # 2. 40x channel outliers: E4M3's 4-bit exponent lets direct MXFP8 keep >32 dB even on
    # non-outlier channels, while WHT-32 still preserves >32 dB overall block SNR.
    out_inputs = [t.clone() for t in gauss_inputs]
    for r in range(world_size):
        out_inputs[r][:, 0::32] *= 40.0
    exact_o = sum(t.to(torch.float32) for t in out_inputs)
    direct_o = out_inputs[0].to(torch.float32).clone()
    wht_o = wht32_reference(out_inputs[0].to(torch.float32))
    for r in range(1, world_size):
        qd, sfd, _ = mxfp8_quantize_reference(out_inputs[r].to(torch.float32))
        direct_o = direct_o + mxfp8_dequantize_reference(qd, sfd)
        qw, sfw, _ = mxfp8_quantize_reference(
            wht32_reference(out_inputs[r].to(torch.float32))
        )
        wht_o = wht_o + mxfp8_dequantize_reference(qw, sfw)
    wht_o = wht32_reference(wht_o) / 32.0
    mask = torch.ones((cols,), dtype=torch.bool)
    mask[0::32] = False
    direct_non_out_snr = 10.0 * math.log10(
        exact_o[:, mask].pow(2).mean().item()
        / (direct_o[:, mask] - exact_o[:, mask]).pow(2).mean().item()
    )
    wht_all_snr = 10.0 * math.log10(
        exact_o.pow(2).mean().item() / (wht_o - exact_o).pow(2).mean().item()
    )
    assert direct_non_out_snr > 32.0
    assert wht_all_snr > 32.0


def test_mxfp8_quantize_reference_zero_and_swizzle_invariants() -> None:
    rows, cols = 132, 256
    x = torch.randn((rows, cols), dtype=torch.float32)
    x[0, :32] = 0.0  # All-zero block must map to UE8M0 byte 127 (2^0 = 1.0).
    vals, sf_rows, sf_mma = mxfp8_quantize_reference(x)
    assert vals.shape == (rows, cols)
    assert vals.dtype == torch.float8_e4m3fn
    assert sf_rows.shape == (rows, cols // 32)
    assert sf_rows.dtype == torch.uint8
    assert int(sf_rows[0, 0].item()) == 127
    assert sf_mma.numel() == scale_mma_num_bytes(rows, cols)
    assert torch.equal(sf_mma, swizzle_mxfp8_scales_mma(sf_rows))

    # Verify exact 128x4 swizzle coordinate mapping for spot-checked entries.
    k_tiles = (cols // 32) // 4
    for r in (0, 1, 31, 32, 95, 127, 128, 131):
        for g in (0, 3, 4, 7):
            off = (
                (r % 32) * 16
                + ((r // 32) % 4) * 4
                + (r // 128) * (k_tiles * 512)
                + (g % 4)
                + (g // 4) * 512
            )
            assert int(sf_mma[off].item()) == int(sf_rows[r, g].item())


def test_rs_rmsnorm_mxfp8_ag_references_run_and_agree_closely() -> None:
    torch.manual_seed(123)
    world_size, rows, cols = 4, 16, 256
    rank_inputs = [
        torch.randn((rows, cols), dtype=torch.bfloat16) for _ in range(world_size)
    ]
    residuals = [
        torch.randn((rows // world_size, cols), dtype=torch.bfloat16)
        for _ in range(world_size)
    ]
    weight = torch.randn((cols,), dtype=torch.bfloat16) * 0.25 + 1.0

    v_bf16, sf_bf16, mma_bf16, res_bf16 = rs_rmsnorm_mxfp8_ag_reference(
        rank_inputs, weight, eps=1e-6, residuals=residuals
    )
    v_mx, sf_mx, mma_mx, res_mx = mxfp8_rs_rmsnorm_mxfp8_ag_reference(
        rank_inputs, weight, eps=1e-6, residuals=residuals
    )
    v_wht, sf_wht, mma_wht, res_wht = wht_mxfp8_rs_rmsnorm_mxfp8_ag_reference(
        rank_inputs, weight, eps=1e-6, residuals=residuals
    )
    assert v_bf16.shape == v_mx.shape == v_wht.shape == (rows, cols)
    assert sf_bf16.shape == sf_mx.shape == sf_wht.shape == (rows, cols // 32)
    assert mma_bf16.shape == mma_mx.shape == mma_wht.shape
    assert len(res_bf16) == len(res_mx) == len(res_wht) == world_size

    deq_bf16 = mxfp8_dequantize_reference(v_bf16, sf_bf16)
    deq_mx = mxfp8_dequantize_reference(v_mx, sf_mx)
    deq_wht = mxfp8_dequantize_reference(v_wht, sf_wht)
    cos_mx = torch.nn.functional.cosine_similarity(
        deq_bf16.flatten(), deq_mx.flatten(), dim=0
    ).item()
    cos_wht = torch.nn.functional.cosine_similarity(
        deq_bf16.flatten(), deq_wht.flatten(), dim=0
    ).item()
    assert cos_mx > 0.998
    assert cos_wht > 0.998


def test_wire_mxfp8_cute_ptx_and_protocol_contracts() -> None:
    """Pin system-coherent PTX instructions, 2-barrier separation, and epoch retirement."""
    assert "ld.relaxed.sys.global.u32" in inspect.getsource(
        _wire_mxfp8_cute._ld_relaxed_sys_u32
    )
    kernel_src = inspect.getsource(_wire_mxfp8_cute._WireMxfp8RSAGLaunch.kernel)
    # Graph epoch must retire before Phase 1 push, matching _twoshot_cute contract.
    gen_pos = kernel_src.index("generation = ld_relaxed_gpu_u32(")
    sync_pos = kernel_src.index("sync_threads_after_u32(generation)", gen_pos)
    arrive_pos = kernel_src.index("graph_epoch_arrive_serialized(", sync_pos)
    phase1_pos = kernel_src.index("# Phase 1: Push RS shards", arrive_pos)
    assert gen_pos < sync_pos < arrive_pos < phase1_pos
    # Exactly two full barriers separate RS push -> Reduce/Norm/AG push -> AG receive.
    assert kernel_src.count("self._barrier(signals, local_rank)") == 2

    barrier_src = inspect.getsource(_wire_mxfp8_cute._WireMxfp8RSAGLaunch._barrier)
    assert "_fence_sc_sys()" in barrier_src
    assert "_st_release_sys_u32(" in barrier_src
    assert "_ld_acquire_sys_u32(" in barrier_src
    assert "_fence_acquire_sys()" in barrier_src

    assert "pad_row < padded_rows" in kernel_src


def _make_stub_runtime(
    *, world_size: int = 4, rank: int = 0, max_rows: int = 64, row_elems: int = 128
):
    from b12x.comm.pcie.pcie_wire_mxfp8 import PCIeWireMxfp8RSAG

    rt = object.__new__(PCIeWireMxfp8RSAG)
    rt.rank = rank
    rt.world_size = world_size
    rt.device = torch.device("cpu")
    rt.max_rows = max_rows
    rt.row_elems = row_elems
    rt.rs_wire = "bf16"
    rt.pairwise = False
    rt.threads = 256
    rt.exchange_group = None
    rt._layout = _make_layout(max_rows, row_elems, world_size, rs_wire="bf16")
    rt._closed = False
    rt._capture_context_depth = 0
    rt._capture_stream = None
    rt._device_slot_selection = True
    rt._device_slot_bias = 0
    rt._signal_ptrs = (1000,) * 8
    rt._staging_ptrs = ((2000,) * 8, (4000,) * 8)
    return rt


def test_capture_slot_selection_is_sticky_with_constant_bias() -> None:
    """Eager and captured calls share device_slot_selection=True and bias=0 (no capture-time JIT flip)."""
    rt = _make_stub_runtime()
    ptrs0, bias0 = rt._next_slot(capturing=False)
    assert ptrs0 == rt._staging_ptrs[0] and bias0 == 0
    assert rt._device_slot_selection is True

    # Capture without entering runtime.capture() must fail closed.
    with pytest.raises(RuntimeError, match="runtime.capture"):
        rt._next_slot(capturing=True)

    # Inside runtime.capture(), staging_ptrs[0] and bias=0 stay constant across
    # consecutive captured launches while device-side epoch alternates 0, 1, 0.
    with rt.capture():
        p1, b1 = rt._next_slot(capturing=True)
        p2, b2 = rt._next_slot(capturing=True)
        p3, b3 = rt._next_slot(capturing=True)
        assert p1 == p2 == p3 == rt._staging_ptrs[0]
        assert (b1, b2, b3) == (0, 0, 0)
        assert rt._device_slot_selection is True

    # Subsequent eager calls continue using the same device epoch specialization.
    p4, b4 = rt._next_slot(capturing=False)
    assert p4 == rt._staging_ptrs[0] and b4 == 0
    assert rt._device_slot_selection is True


def test_rs_rmsnorm_mxfp8_ag_rejects_capture_without_context_and_aliases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rt = _make_stub_runtime(world_size=4, rank=0, max_rows=16, row_elems=128)
    rows, cols = 4, 128
    shard_rows = rows // rt.world_size
    groups_k = cols // 32
    inp = torch.zeros((rows, cols), dtype=torch.bfloat16)
    weight = torch.ones((cols,), dtype=torch.bfloat16)
    res = torch.zeros((shard_rows, cols), dtype=torch.bfloat16)
    out_val = torch.zeros((rows, cols), dtype=torch.float8_e4m3fn)
    out_sf = torch.zeros((rows, groups_k), dtype=torch.uint8)
    out_mma = torch.zeros((scale_mma_num_bytes(rows, cols),), dtype=torch.uint8)

    # 1. Capture without runtime.capture() fails closed.
    monkeypatch.setattr(
        "b12x.comm.pcie.pcie_wire_mxfp8._is_current_stream_capturing",
        lambda _dev: True,
    )
    with pytest.raises(RuntimeError, match="runtime.capture"):
        rt.rs_rmsnorm_mxfp8_ag(
            inp,
            weight,
            out_values=out_val,
            out_scale_rows=out_sf,
            out_scale_mma=out_mma,
        )

    # 2. Alias checks: residual_out aliasing norm_weight must be rejected.
    monkeypatch.setattr(
        "b12x.comm.pcie.pcie_wire_mxfp8._is_current_stream_capturing",
        lambda _dev: False,
    )
    with pytest.raises(ValueError, match="must not overlap norm_weight"):
        rt.rs_rmsnorm_mxfp8_ag(
            inp,
            weight,
            residual=res,
            residual_out=weight.view(1, cols),
            out_values=out_val,
            out_scale_rows=out_sf,
            out_scale_mma=out_mma,
        )

    # 3. Alias checks: scale outputs overlapping norm_weight or each other rejected.
    with pytest.raises(ValueError, match="must not overlap norm_weight"):
        rt.rs_rmsnorm_mxfp8_ag(
            inp,
            weight,
            out_values=out_val,
            out_scale_rows=weight.view(torch.uint8)[: rows * groups_k].view(
                rows, groups_k
            ),
            out_scale_mma=out_mma,
        )

    with pytest.raises(ValueError, match="must not overlap out_scale_mma"):
        rt.rs_rmsnorm_mxfp8_ag(
            inp,
            weight,
            out_values=out_val,
            out_scale_rows=out_mma[: rows * groups_k].view(rows, groups_k),
            out_scale_mma=out_mma,
        )

    # 4. Disabled scale outputs must not accept caller buffers.
    with pytest.raises(ValueError, match="out_scale_rows must be None"):
        rt.rs_rmsnorm_mxfp8_ag(
            inp,
            weight,
            out_values=out_val,
            out_scale_rows=out_sf,
            out_scale_mma=out_mma,
            write_scale_rows=False,
        )

    # 5. Full-sized [M, H] residual overlap on a different rank's slice must be rejected.
    full_res = torch.zeros((rows, cols), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="must not overlap residual"):
        rt.rs_rmsnorm_mxfp8_ag(
            inp,
            weight,
            residual=full_res,
            residual_out=full_res[2:3],
            out_values=out_val,
            out_scale_rows=out_sf,
            out_scale_mma=out_mma,
        )

    # 6. Foreign device rejection.
    rt.device = torch.device("meta")
    with pytest.raises(ValueError, match="must reside on meta"):
        rt.rs_rmsnorm_mxfp8_ag(inp, weight)


def test_device_guard_and_scale_pointer_alignment_contract() -> None:
    from b12x.comm.pcie.pcie_wire_mxfp8 import PCIeWireMxfp8RSAG

    method_src = inspect.getsource(PCIeWireMxfp8RSAG.rs_rmsnorm_mxfp8_ag)
    assert "with _device_guard(self.device):" in method_src
    assert "device=self.device" in method_src
    cute_src = inspect.getsource(_wire_mxfp8_cute.launch_wire_mxfp8_rsag)
    assert "assumed_align=4" in cute_src


def test_pcie_wire_mxfp8_runtime_lifecycle_and_helper_signatures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise PCIeWireMxfp8RSAG __init__, eager/capture launch, and strict close on CPU."""
    from contextlib import contextmanager
    import inspect
    from pathlib import Path

    from b12x.comm.pcie import pcie_oneshot as po
    from b12x.comm.pcie import pcie_wire_mxfp8 as pwm

    # Confirm exact imported helper signatures match pcie_oneshot verbatim.
    assert inspect.signature(pwm._require_collective_contract) == inspect.signature(
        po._require_collective_contract
    )
    assert inspect.signature(pwm._require_full_grid_residency) == inspect.signature(
        po._require_full_grid_residency
    )
    assert inspect.signature(pwm._coordinated_close_channels) == inspect.signature(
        po._coordinated_close_channels
    )
    assert inspect.signature(pwm._raise_local_cleanup_errors) == inspect.signature(
        po._raise_local_cleanup_errors
    )

    closed_imports: list[int] = []
    freed_exports: list[int] = []

    class _FakeIpc:
        def __init__(self) -> None:
            self.devices: list[int] = []
            self.fail_unmap = False

        def cudaSetDevice(self, idx: int) -> None:
            self.devices.append(int(idx))

        def cudaIpcCloseMemHandle(self, ptr: int) -> None:
            if self.fail_unmap:
                raise RuntimeError("simulated unmap failure")
            closed_imports.append(int(ptr))

        def cudaFree(self, ptr: int) -> None:
            freed_exports.append(int(ptr))

    fake_ipc = _FakeIpc()
    fake_shared = po._OwnedSharedBuffer(
        local_ptr=0x100000,
        remote_ptrs=(0x200000,),
        peer_ptrs=(0x100000, 0x200000),
    )
    launch_calls: list[dict[str, object]] = []
    residency_calls: list[dict[str, object]] = []
    contract_calls: list[dict[str, object]] = []
    capturing_flag = [False]
    device_guard_active = [False]
    capture_checked_inside_guard: list[bool] = []

    @contextmanager
    def _fake_guard(dev):
        device_guard_active[0] = True
        try:
            yield dev
        finally:
            device_guard_active[0] = False

    def _fake_is_capturing(dev: torch.device) -> bool:
        capture_checked_inside_guard.append(bool(device_guard_active[0]))
        return capturing_flag[0]

    def _fake_residency(
        *, owner: str, required_sms: int, device: torch.device, exchange_group
    ):
        residency_calls.append(
            {
                "owner": owner,
                "required_sms": required_sms,
                "device": device,
                "exchange_group": exchange_group,
            }
        )

    def _fake_contract(*, owner: str, exchange_group, contract: object):
        contract_calls.append(
            {"owner": owner, "exchange_group": exchange_group, "contract": contract}
        )

    def _fake_launch(**kwargs):
        launch_calls.append(kwargs)

    monkeypatch.setattr(pwm, "CudaRTLibrary", lambda: fake_ipc)
    monkeypatch.setattr(pwm, "_device_guard", _fake_guard)
    monkeypatch.setattr(pwm, "_is_current_stream_capturing", _fake_is_capturing)
    monkeypatch.setattr(pwm, "_require_full_grid_residency", _fake_residency)
    monkeypatch.setattr(pwm, "_require_collective_contract", _fake_contract)
    monkeypatch.setattr(
        pwm.PCIeOneshotAllReduce,
        "_allocate_shared_buffer",
        staticmethod(lambda group, nbytes, zero_fill=True, ipc=None: fake_shared),
    )
    monkeypatch.setattr(
        pwm,
        "_finish_collective_runtime_setup",
        lambda **kwargs: None,
    )
    monkeypatch.setattr(pwm, "launch_wire_mxfp8_rsag", _fake_launch)

    # First verify the CUDA __init__ path invokes exact residency & contract signatures.
    sentinel_group = object()
    monkeypatch.setattr(pwm.dist, "get_rank", lambda g: 0)
    monkeypatch.setattr(pwm.dist, "get_world_size", lambda g: 2)
    monkeypatch.setattr(
        pwm,
        "_run_collective_preallocation_setup",
        lambda *, owner, exchange_group, setup: setup(),
    )
    monkeypatch.setattr(pwm, "_cuda_device_index", lambda dev: 0)
    rt_cuda_path = pwm.PCIeWireMxfp8RSAG(
        rank=0,
        world_size=2,
        max_rows=16,
        row_elems=128,
        rs_wire="bf16",
        exchange_group=sentinel_group,
        device=torch.device("cuda", 0),
    )
    assert len(residency_calls) == 1
    assert residency_calls[0]["required_sms"] == pwm.TWOSHOT_REQUIRED_SMS
    assert len(contract_calls) == 1
    assert contract_calls[0]["contract"][0] == 2
    assert contract_calls[0]["contract"][-1] == rt_cuda_path.layout.slab_bytes
    rt_cuda_path._coordinated_close_complete = True

    # Now exercise full CPU eager + capture + strict close lifecycle.
    rt = pwm.PCIeWireMxfp8RSAG(
        rank=0,
        world_size=2,
        max_rows=16,
        row_elems=128,
        rs_wire="bf16",
        exchange_group=None,
        device=torch.device("cpu"),
    )
    assert rt._device_slot_selection is True
    assert rt._device_slot_bias == 0

    inp = torch.zeros((8, 128), dtype=torch.bfloat16)
    norm_w = torch.ones((128,), dtype=torch.bfloat16)
    out_v, out_sf, out_mma, out_res = rt.rs_rmsnorm_mxfp8_ag(inp, norm_w)
    assert out_v.shape == (8, 128)
    assert out_sf is not None and out_sf.shape == (8, 4)
    assert out_mma is not None and out_mma.numel() == pwm.scale_mma_num_bytes(8, 128)
    assert out_res is None
    assert capture_checked_inside_guard == [True]
    assert len(launch_calls) == 1
    assert launch_calls[0]["device_slot_selection"] is True
    assert launch_calls[0]["slot_bias"] == 0
    assert launch_calls[0]["staging_ptrs"] == rt._staging_ptrs[0]

    # Capturing outside runtime.capture() must fail closed.
    capturing_flag[0] = True
    with pytest.raises(RuntimeError, match="runtime.capture"):
        rt.rs_rmsnorm_mxfp8_ag(
            inp,
            norm_w,
            out_values=out_v,
            out_scale_rows=out_sf,
            out_scale_mma=out_mma,
        )

    # Inside runtime.capture(), consecutive launches reuse device_slot_selection=True.
    with rt.capture():
        rt.rs_rmsnorm_mxfp8_ag(
            inp,
            norm_w,
            out_values=out_v,
            out_scale_rows=out_sf,
            out_scale_mma=out_mma,
        )
        rt.rs_rmsnorm_mxfp8_ag(
            inp,
            norm_w,
            out_values=out_v,
            out_scale_rows=out_sf,
            out_scale_mma=out_mma,
        )
    capturing_flag[0] = False
    assert len(launch_calls) == 3
    assert all(c["device_slot_selection"] is True for c in launch_calls)
    assert all(c["slot_bias"] == 0 for c in launch_calls)
    assert all(capture_checked_inside_guard)

    # Verify CUDA __init__ defaults exchange_group=None to dist.group.WORLD when initialized.
    monkeypatch.setattr(pwm.dist, "is_available", lambda: True)
    monkeypatch.setattr(pwm.dist, "is_initialized", lambda: True)
    from types import SimpleNamespace

    monkeypatch.setattr(pwm.dist, "group", SimpleNamespace(WORLD=sentinel_group))
    rt_cuda_default_group = pwm.PCIeWireMxfp8RSAG(
        rank=0,
        world_size=2,
        max_rows=16,
        row_elems=128,
        rs_wire="bf16",
        exchange_group=None,
        device=torch.device("cuda", 0),
    )
    assert rt_cuda_default_group.exchange_group is sentinel_group
    assert len(contract_calls) == 2
    rt_cuda_default_group._coordinated_close_complete = True

    # Strict close failure must mark runtime closed (blocking new launches) while
    # retaining exports and keeping close() retryable.
    fake_ipc.fail_unmap = True
    with pytest.raises(RuntimeError, match="IPC unmap"):
        rt.close()
    assert rt._closed is True
    assert rt._coordinated_close_complete is False
    assert len(rt._owned_buffers) == 1
    assert freed_exports == []
    with pytest.raises(RuntimeError, match="closed"):
        rt.rs_rmsnorm_mxfp8_ag(inp, norm_w)

    # Retrying close after transient unmap failure unmaps imports and frees export cleanly.
    fake_ipc.fail_unmap = False
    rt.close()
    assert rt._closed is True
    assert rt._coordinated_close_complete is True
    assert rt._owned_buffers == []
    assert closed_imports == [0x200000]
    assert freed_exports == [0x100000]
    # Second close is a clean idempotent no-op.
    rt.close()
    assert closed_imports == [0x200000]
    assert freed_exports == [0x100000]


def test_wire_mxfp8_launchers_frozen_guard_sms_and_compile_spec(monkeypatch) -> None:
    """Verify warm @program_cache hits pass under frozen guard, cold misses raise, and device_index keys cache."""
    from pathlib import Path
    import re

    from b12x._lib.runtime_control import (
        KernelResolutionFrozenError,
        kernel_resolution_guard,
    )
    from b12x.comm import pcie as pcie_pkg
    from b12x.comm.pcie import _wire_mxfp8_cute as pwc

    compile_calls: list[object] = []

    def _fake_compile(*args, **kwargs):
        sentinel = object()
        compile_calls.append((sentinel, kwargs.get("compile_spec")))
        return sentinel

    monkeypatch.setattr(pwc, "b12x_compile", _fake_compile)
    monkeypatch.setattr(pwc, "current_cuda_stream", lambda: 0)
    pwc._compiled_wire_mxfp8_rsag.cache_clear()
    try:
        # 1. Cold miss inside frozen resolution guard must raise KernelResolutionFrozenError.
        with kernel_resolution_guard("unit-test"):
            with pytest.raises(KernelResolutionFrozenError):
                pwc.get_wire_mxfp8_rsag_launcher(
                    world_size=4,
                    rank=0,
                    rs_wire="bf16",
                    row_elems=4096,
                    device="cuda:0",
                )
        assert compile_calls == []

        # 2. Unfrozen call warms @program_cache on device 0; warm hit inside frozen guard succeeds!
        dev0_launcher = pwc.get_wire_mxfp8_rsag_launcher(
            world_size=4, rank=0, rs_wire="bf16", row_elems=4096, device="cuda:0"
        )
        assert len(compile_calls) == 1
        with kernel_resolution_guard("unit-test"):
            assert (
                pwc.get_wire_mxfp8_rsag_launcher(
                    world_size=4,
                    rank=0,
                    rs_wire="bf16",
                    row_elems=4096,
                    device="cuda:0",
                )
                is dev0_launcher
            )
            # Cold miss on device 1 must still raise under frozen guard.
            with pytest.raises(KernelResolutionFrozenError):
                pwc.get_wire_mxfp8_rsag_launcher(
                    world_size=4,
                    rank=0,
                    rs_wire="bf16",
                    row_elems=4096,
                    device="cuda:1",
                )

        # 3. Unfrozen call on device 1 creates a distinct per-device @program_cache entry
        # while keeping the disk KernelCompileSpec arch-scoped (identical key).
        dev1_launcher = pwc.get_wire_mxfp8_rsag_launcher(
            world_size=4, rank=0, rs_wire="bf16", row_elems=4096, device="cuda:1"
        )
        assert len(compile_calls) == 2
        assert dev1_launcher is not dev0_launcher
        assert compile_calls[0][1] == compile_calls[1][1]
    finally:
        pwc._compiled_wire_mxfp8_rsag.cache_clear()

    # 4. launch_wire_mxfp8_rsag passes integer grid_x as required_sms to require_min_compute_sms.
    sms_calls: list[tuple[int, object]] = []
    monkeypatch.setattr(
        pwc,
        "require_min_compute_sms",
        lambda required_sms, **kw: sms_calls.append((required_sms, kw.get("owner"))),
    )
    launched: list[int] = []
    monkeypatch.setattr(
        pwc,
        "get_wire_mxfp8_rsag_launcher",
        lambda **kw: lambda *args: launched.append(len(args)),
    )
    pwc.launch_wire_mxfp8_rsag(
        inp_ptr=16,
        residual_ptr=16,
        norm_weight_ptr=16,
        out_values_ptr=16,
        out_scale_rows_ptr=16,
        out_scale_mma_ptr=16,
        residual_out_ptr=16,
        staging_ptrs=(16,) * 8,
        signal_ptrs=(16,) * 8,
        world_size=4,
        rank=0,
        rs_wire="bf16",
        row_elems=4096,
        eps=1e-6,
        rs_shard_bytes=1024,
        rs_sf_offset=0,
        rs_sf_shard_bytes=0,
        ag_offset=4096,
        ag_shard_bytes=512,
        ag_sf_offset=4608,
        ag_sf_shard_bytes=16,
        slot_bytes=8192,
        shard_rows=4,
        grid_x=32,
        stream=0,
    )
    assert sms_calls == [(32, "PCIe wire_mxfp8_rsag")]
    assert len(launched) == 1

    # 5. Verify public META surface and KernelCompileSpec usage.
    assert "WireMxfp8RSAG" in pcie_pkg.META.entry_points
    assert "scale_mma_num_bytes" in pcie_pkg.META.entry_points
    assert "rs_rmsnorm_mxfp8_ag_reference" not in pcie_pkg.META.entry_points
    src = Path(pwc.__file__).read_text()
    assert "KernelCompileSpec.from_key(" in src
    assert "compile_spec=spec" in src
    assert re.search(r"\bspec=spec", src) is None


def test_capture_stream_validation_enforces_device_and_active_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify PCIeWireMxfp8RSAG.capture(stream=...) validates device and active capture stream."""
    from types import SimpleNamespace

    from b12x.comm.pcie import pcie_wire_mxfp8 as pwm

    rt = _make_stub_runtime(world_size=4, rank=0, max_rows=16, row_elems=128)
    wrong_dev_stream = SimpleNamespace(device=torch.device("meta"), cuda_stream=101)
    with pytest.raises(ValueError, match="capture stream must reside on"):
        with rt.capture(stream=wrong_dev_stream):
            pass

    stream_a = SimpleNamespace(device=torch.device("cpu"), cuda_stream=101)
    stream_b = SimpleNamespace(device=torch.device("cpu"), cuda_stream=202)
    monkeypatch.setattr(pwm, "_is_current_stream_capturing", lambda dev: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev: stream_b)

    inp = torch.zeros((4, 128), dtype=torch.bfloat16)
    weight = torch.ones((128,), dtype=torch.bfloat16)
    with rt.capture(stream=stream_a):
        with pytest.raises(RuntimeError, match="stream passed to runtime.capture"):
            rt.rs_rmsnorm_mxfp8_ag(inp, weight)
    assert rt._capture_stream is None


def test_bench_wire_mxfp8_rsag_uses_twoshot_exchange_group_and_plans() -> None:
    """Verify bench_wire_mxfp8_rsag uses PCIeTwoShotBF16.from_exchange_group + prepared plans."""
    from pathlib import Path

    bench_path = (
        Path(__file__).resolve().parents[4]
        / "benchmarks/experimental/b12x/bench_wire_mxfp8_rsag.py"
    )
    src = bench_path.read_text()
    assert "PCIeTwoShotBF16.from_exchange_group(" in src
    assert "PCIeTwoShotBF16(" not in src
    assert "PreparationSession(" in src
    assert "base_rt.reduce_scatter(inp, plan=rs_plan, out=rs_out)" in src
    assert "base_rt.all_gather(norm_out, plan=ag_plan, out=ag_bf16)" in src
    assert "base_rt.capture(stream=" not in src
    assert "base_rt.capture(plan=rs_plan)" in src


def test_wht_mxfp8_outperforms_plain_mxfp8_under_40x_outliers_on_cpu() -> None:
    """Verify WHT-32 rotation improves SNR by >= 2 dB over plain MXFP8 under 40x outliers."""
    import math

    rows, row_elems = 16, 4096
    all_inputs = []
    for r in range(4):
        g = torch.Generator(device="cpu").manual_seed(2000 + r)
        t = torch.randn((rows, row_elems), generator=g, dtype=torch.float32) * 0.5
        t[:, 0::32] *= 40.0
        all_inputs.append(t.to(torch.bfloat16))
    gw = torch.Generator(device="cpu").manual_seed(888)
    nw = (torch.randn((row_elems,), generator=gw, dtype=torch.float32) * 0.25 + 1.0).to(
        torch.bfloat16
    )

    bf_v, bf_s, _, _ = rs_rmsnorm_mxfp8_ag_reference(all_inputs, nw, eps=1e-6)
    bf_f = mxfp8_dequantize_reference(bf_v, bf_s)
    sig_p = float((bf_f**2).mean().item())

    mx_v, mx_s, _, _ = mxfp8_rs_rmsnorm_mxfp8_ag_reference(all_inputs, nw, eps=1e-6)
    mx_f = mxfp8_dequantize_reference(mx_v, mx_s)
    mx_snr = 10.0 * math.log10(sig_p / float(((mx_f - bf_f) ** 2).mean().item()))

    wht_v, wht_s, _, _ = wht_mxfp8_rs_rmsnorm_mxfp8_ag_reference(
        all_inputs, nw, eps=1e-6
    )
    wht_f = mxfp8_dequantize_reference(wht_v, wht_s)
    wht_snr = 10.0 * math.log10(sig_p / float(((wht_f - bf_f) ** 2).mean().item()))

    assert mx_snr > 27.0
    assert wht_snr > 30.0
    assert wht_snr - mx_snr >= 2.0
