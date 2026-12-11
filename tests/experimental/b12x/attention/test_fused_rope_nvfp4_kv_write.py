# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU and SM120 GPU tests for ``b12x.attention.fused_rope_nvfp4_kv``."""

from __future__ import annotations

from contextlib import nullcontext
import math

import pytest
import torch

from b12x.attention.fused_rope_nvfp4_kv import (
    FusedQkNormRopeNvfp4KvWriteKernel,
    _check_no_illegal_aliasing,
    clear_caches,
    compile_fused_rope_nvfp4_kv_write,
    dequantize_nvfp4_paged_kv,
    fused_qk_norm_rope_nvfp4_kv_write,
    fused_qk_norm_rope_nvfp4_kv_write_reference,
    fused_rope_nvfp4_kv_operands,
    is_supported,
    make_rope_inv_freq,
    quantize_nvfp4_block16_reference,
    validate_geometry,
)


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    denom = float(af.norm().item() * bf.norm().item())
    if denom == 0.0:
        return 1.0 if float((af - bf).abs().max().item()) == 0.0 else 0.0
    return float(torch.dot(af, bf).item() / denom)


def _assert_close_with_rms_and_peak(
    actual: torch.Tensor,
    ref: torch.Tensor,
    *,
    min_cos: float = 0.999,
    rms_tol: float = 0.08,
    peak_tol: float = 0.02,
    abs_floor: float = 0.05,
) -> None:
    af = actual.float()
    rf = ref.float()
    assert torch.isfinite(af).all()
    assert _cos(af, rf) >= min_cos
    ref_rms = float(rf.pow(2).mean().sqrt().item())
    ref_max = float(rf.abs().max().item())
    max_abs = float((af - rf).abs().max().item())
    assert max_abs <= max(rms_tol * ref_rms, peak_tol * ref_max, abs_floor)


def _bf16_ulp_diff(a: torch.Tensor, b: torch.Tensor) -> int:
    """Maximum BF16 ULP distance between two finite same-shape BF16 tensors."""
    au = a.to(torch.bfloat16).view(torch.uint16).to(torch.int32)
    bu = b.to(torch.bfloat16).view(torch.uint16).to(torch.int32)
    # Map sign-magnitude BF16 bits to monotonically ordered signed integers.
    ao = torch.where((au & 0x8000) != 0, -(au & 0x7FFF), au)
    bo = torch.where((bu & 0x8000) != 0, -(bu & 0x7FFF), bu)
    return int((ao - bo).abs().max().item())


def _require_sm12x() -> torch.device:
    if not torch.cuda.is_available() or not is_supported():
        pytest.skip("SM120/SM121 CUDA device required")
    return torch.device("cuda", torch.cuda.current_device())


def _unfused_bf16_staged_reference(
    *,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    q_out: torch.Tensor,
    k_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_cache: torch.Tensor,
    v_scales: torch.Tensor,
    slot_mapping: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    q_norm_weight: torch.Tensor | None,
    k_norm_weight: torch.Tensor | None,
    eps: float,
    mscale: float,
    rope_interleaved: bool,
    norm_unit_offset: bool,
    kv_4o6_v: bool,
) -> None:
    """Staged BF16 reference: qk_norm (BF16) -> rope (BF16) -> quantize_nvfp4 -> paged_write."""
    fused_qk_norm_rope_nvfp4_kv_write_reference(
        query=query,
        key=key,
        value=value,
        q_out=q_out,
        k_cache=k_cache,
        k_scales=k_scales,
        v_cache=v_cache,
        v_scales=v_scales,
        slot_mapping=slot_mapping,
        positions=positions,
        inv_freq=inv_freq,
        q_norm_weight=q_norm_weight,
        k_norm_weight=k_norm_weight,
        eps=eps,
        mscale=mscale,
        rope_interleaved=rope_interleaved,
        norm_unit_offset=norm_unit_offset,
        kv_4o6_v=kv_4o6_v,
        unfused_bf16_intermediates=True,
    )


# ---------------------------------------------------------------------------
# CPU unit tests (run cleanly with CUDA_VISIBLE_DEVICES="")
# ---------------------------------------------------------------------------


def test_validate_geometry_accepts_and_rejects_cpu() -> None:
    for head_dim in (128, 256):
        for page_size in (64, 128):
            validate_geometry(
                num_q_heads=32,
                num_kv_heads=8,
                head_dim=head_dim,
                rope_dim=head_dim,
                page_size=page_size,
                rope_interleaved=False,
            )
            validate_geometry(
                num_q_heads=5,
                num_kv_heads=3,
                head_dim=head_dim,
                rope_dim=16,
                page_size=page_size,
                rope_interleaved=False,
            )
            validate_geometry(
                num_q_heads=16,
                num_kv_heads=4,
                head_dim=head_dim,
                rope_dim=head_dim // 2 + 2,
                page_size=page_size,
                rope_interleaved=True,
            )

    with pytest.raises(ValueError, match="head_dim"):
        validate_geometry(
            num_q_heads=8,
            num_kv_heads=2,
            head_dim=64,
            rope_dim=64,
            page_size=64,
            rope_interleaved=False,
        )
    with pytest.raises(ValueError, match="page_size"):
        validate_geometry(
            num_q_heads=8,
            num_kv_heads=2,
            head_dim=128,
            rope_dim=128,
            page_size=32,
            rope_interleaved=False,
        )
    with pytest.raises(ValueError, match="NeoX rope_dim"):
        validate_geometry(
            num_q_heads=8,
            num_kv_heads=2,
            head_dim=128,
            rope_dim=48,
            page_size=64,
            rope_interleaved=False,
        )
    with pytest.raises(ValueError, match="rope_dim"):
        validate_geometry(
            num_q_heads=8,
            num_kv_heads=2,
            head_dim=128,
            rope_dim=130,
            page_size=64,
            rope_interleaved=True,
        )
    # Derived grid.y must respect CUDA 65535 grid.y limit (D=256, Hq=131069, Hkv=1 -> 65537).
    with pytest.raises(ValueError, match="grid.y"):
        validate_geometry(
            num_q_heads=131069,
            num_kv_heads=1,
            head_dim=256,
            rope_dim=256,
            page_size=64,
            rope_interleaved=False,
        )


def test_make_rope_inv_freq_none_ntk_yarn_cpu() -> None:
    inv_none, ms_none = make_rope_inv_freq(128, base=500000.0, scaling_type="none")
    assert inv_none.shape == (64,)
    assert inv_none.dtype == torch.float32
    assert ms_none == pytest.approx(1.0)
    assert torch.all(inv_none[:-1] > inv_none[1:])
    assert float(inv_none[0].item()) == pytest.approx(1.0)

    inv_ntk, ms_ntk = make_rope_inv_freq(
        128, base=10000.0, scaling_type="ntk", factor=4.0
    )
    assert ms_ntk == pytest.approx(1.0)
    inv_base10k, _ = make_rope_inv_freq(128, base=10000.0, scaling_type="none")
    assert torch.all(inv_ntk[1:] < inv_base10k[1:])

    inv_yarn, ms_yarn = make_rope_inv_freq(
        128,
        base=10000.0,
        scaling_type="yarn",
        factor=8.0,
        original_max_position_embeddings=4096,
    )
    assert ms_yarn == pytest.approx(0.1 * math.log(8.0) + 1.0, rel=1e-6)
    # High-frequency end preserves extrapolation; low-frequency end interpolates by 1/factor.
    assert float(inv_yarn[0].item()) == pytest.approx(
        float(inv_base10k[0].item()), rel=1e-5
    )
    assert float(inv_yarn[-1].item()) == pytest.approx(
        float(inv_base10k[-1].item()) / 8.0, rel=1e-5
    )

    # Long original context (65536, D=128, base=10000): upper correction index exceeds 63
    # so bin 63 must remain blended (strictly above pure interpolation, below extrapolation).
    inv_yarn_long, _ = make_rope_inv_freq(
        128,
        base=10000.0,
        scaling_type="yarn",
        factor=4.0,
        original_max_position_embeddings=65536,
    )
    extrap_63 = float(inv_base10k[63].item())
    interp_63 = extrap_63 / 4.0
    val_63 = float(inv_yarn_long[63].item())
    assert interp_63 < val_63 < extrap_63

    with pytest.raises(ValueError, match="scaling_type"):
        make_rope_inv_freq(64, scaling_type="invalid")


def test_kernel_grid_and_operand_table_cpu() -> None:
    k128 = FusedQkNormRopeNvfp4KvWriteKernel(
        num_q_heads=32,
        num_kv_heads=8,
        head_dim=128,
        rope_dim=128,
        page_size=64,
        use_pdl=True,
    )
    assert k128.group_size == 8
    assert k128.heads_per_warp == 4
    assert k128.q_tiles == 8
    assert k128.k_tiles == 2
    assert k128.grid_y == 12
    assert k128.use_pdl is True

    k256 = FusedQkNormRopeNvfp4KvWriteKernel(
        num_q_heads=5,
        num_kv_heads=3,
        head_dim=256,
        rope_dim=192,
        page_size=128,
        rope_interleaved=False,
    )
    assert k256.group_size == 16
    assert k256.heads_per_warp == 2
    assert k256.q_tiles == 3
    assert k256.k_tiles == 2
    assert k256.grid_y == 7
    assert k256.neox_half_blocks == 6

    ops_norm = fused_rope_nvfp4_kv_operands(has_qk_norm=True, norm_weight_bf16=True)
    ops_no_norm = fused_rope_nvfp4_kv_operands(
        has_qk_norm=False, norm_weight_bf16=False
    )
    assert len(ops_norm) == 13
    assert len(ops_no_norm) == 13
    clear_caches()


def test_capture_time_cache_miss_fails_closed_cpu(monkeypatch) -> None:
    """Capture-time compile cache misses must fail closed on current or explicit stream."""
    import cuda.bindings.driver as cuda_drv

    clear_caches()
    monkeypatch.setattr(torch.cuda, "device", lambda _dev: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="CUDA Graph capture"):
        compile_fused_rope_nvfp4_kv_write(
            num_q_heads=32,
            num_kv_heads=8,
            head_dim=128,
            rope_dim=128,
            page_size=64,
            device=torch.device("cuda", 0),
        )

    # Also verify explicit non-current capturing stream fails closed via cuStreamIsCapturing.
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
        compile_fused_rope_nvfp4_kv_write(
            num_q_heads=32,
            num_kv_heads=8,
            head_dim=128,
            rope_dim=128,
            page_size=64,
            device=torch.device("cuda", 0),
            stream=cuda_drv.CUstream(1),
        )

    # Non-success (e.g. CUDA_ERROR_STREAM_CAPTURE_IMPLICIT on legacy stream) must also fail closed.
    monkeypatch.setattr(
        cuda_drv,
        "cuStreamIsCapturing",
        lambda _s: (
            cuda_drv.CUresult.CUDA_ERROR_STREAM_CAPTURE_IMPLICIT,
            cuda_drv.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_NONE,
        ),
    )
    with pytest.raises(RuntimeError, match="CUDA Graph capture"):
        compile_fused_rope_nvfp4_kv_write(
            num_q_heads=32,
            num_kv_heads=8,
            head_dim=128,
            rope_dim=128,
            page_size=64,
            device=torch.device("cuda", 0),
            stream=cuda_drv.CUstream(0),
        )


def test_aliasing_and_layout_guards_cpu() -> None:
    t, hq, hkv, d = 4, 8, 2, 128
    qkv = torch.randn((t, (hq + 2 * hkv) * d), dtype=torch.bfloat16)
    q = qkv[:, : hq * d].view(t, hq, d)
    k = qkv[:, hq * d : (hq + hkv) * d].view(t, hkv, d)
    v = qkv[:, (hq + hkv) * d :].view(t, hkv, d)
    kc = torch.zeros((2, 64, hkv, d // 2), dtype=torch.uint8)
    ks = torch.zeros((2, 64, hkv, d // 16), dtype=torch.uint8)
    vc = torch.zeros((2, 64, hkv, d // 2), dtype=torch.uint8)
    vs = torch.zeros((2, 64, hkv, d // 16), dtype=torch.uint8)

    # Disjoint fused-QKV slices with exact in-place q_out is query must be accepted.
    _check_no_illegal_aliasing(
        query=q,
        key=k,
        value=v,
        q_out=q,
        k_cache=kc,
        k_scales=ks,
        v_cache=vc,
        v_scales=vs,
    )

    # Overlapping k_cache and v_cache must fail.
    with pytest.raises(ValueError, match="must not overlap"):
        _check_no_illegal_aliasing(
            query=q,
            key=k,
            value=v,
            q_out=q,
            k_cache=kc,
            k_scales=ks,
            v_cache=kc,
            v_scales=vs,
        )

    # Partial overlap between q_out and query (offset by 1 token) must fail.
    q_big = torch.randn((t + 1, hq, d), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="identical base pointer"):
        _check_no_illegal_aliasing(
            query=q_big[:-1],
            key=k,
            value=v,
            q_out=q_big[1:],
            k_cache=kc,
            k_scales=ks,
            v_cache=vc,
            v_scales=vs,
        )

    # Interior pointer wrapped as a fresh DLPack storage still overlaps physical memory and must fail.
    q_dlpack_alias = torch.from_dlpack(q_big[1:])
    assert (
        q_dlpack_alias.untyped_storage().data_ptr()
        != q_big[:-1].untyped_storage().data_ptr()
    )
    with pytest.raises(ValueError, match="identical base pointer"):
        _check_no_illegal_aliasing(
            query=q_big[:-1],
            key=k,
            value=v,
            q_out=q_dlpack_alias,
            k_cache=kc,
            k_scales=ks,
            v_cache=vc,
            v_scales=vs,
        )

    # Overlapping writable outputs with live metadata or norm weights must fail.
    pos_alias = qkv.view(torch.int64)[0, :t]
    with pytest.raises(ValueError, match="must not overlap input positions"):
        _check_no_illegal_aliasing(
            query=q,
            key=k,
            value=v,
            q_out=q,
            k_cache=kc,
            k_scales=ks,
            v_cache=vc,
            v_scales=vs,
            positions=pos_alias,
        )
    slot_alias = kc.view(torch.int64).reshape(-1)[:t]
    with pytest.raises(ValueError, match="must not overlap input slot_mapping"):
        _check_no_illegal_aliasing(
            query=q,
            key=k,
            value=v,
            q_out=q,
            k_cache=kc,
            k_scales=ks,
            v_cache=vc,
            v_scales=vs,
            slot_mapping=slot_alias,
        )
    w_alias = qkv[0, :d]
    with pytest.raises(ValueError, match="must not overlap input q_norm_weight"):
        _check_no_illegal_aliasing(
            query=q,
            key=k,
            value=v,
            q_out=q,
            k_cache=kc,
            k_scales=ks,
            v_cache=vc,
            v_scales=vs,
            q_norm_weight=w_alias,
        )


@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("rope_interleaved", [False, True])
@pytest.mark.parametrize("scaling_type", ["none", "ntk", "yarn"])
def test_reference_roundtrip_and_sentinel_safety_cpu(
    head_dim: int, rope_interleaved: bool, scaling_type: str
) -> None:
    torch.manual_seed(42 + head_dim + int(rope_interleaved))
    t, hq, hkv, pages, page_size = 6, 8, 4, 2, 64
    rope_dim = head_dim // 2 if rope_interleaved else head_dim
    q = torch.randn((t, hq, head_dim), dtype=torch.bfloat16)
    k = torch.randn((t, hkv, head_dim), dtype=torch.bfloat16)
    v = torch.randn((t, hkv, head_dim), dtype=torch.bfloat16)
    q_out = torch.empty_like(q)
    k_cache = torch.full(
        (pages, page_size, hkv, head_dim // 2), 0xA5, dtype=torch.uint8
    )
    k_scales = torch.full(
        (pages, page_size, hkv, head_dim // 16), 0x5A, dtype=torch.uint8
    )
    v_cache = torch.full(
        (pages, page_size, hkv, head_dim // 2), 0xC3, dtype=torch.uint8
    )
    v_scales = torch.full(
        (pages, page_size, hkv, head_dim // 16), 0x3C, dtype=torch.uint8
    )
    # Include negative and out-of-capacity padded slots.
    slot_mapping = torch.tensor([0, 65, -1, 127, 128, 12], dtype=torch.int64)
    positions = torch.tensor([0, 17, 99, 4095, 8192, 131072], dtype=torch.int64)
    inv_freq, mscale = make_rope_inv_freq(
        rope_dim,
        base=10000.0,
        scaling_type=scaling_type,
        factor=4.0 if scaling_type != "none" else 1.0,
    )
    qw = torch.randn((head_dim,), dtype=torch.bfloat16) * 0.2 + 1.0
    kw = torch.randn((head_dim,), dtype=torch.bfloat16) * 0.2 + 1.0

    fused_qk_norm_rope_nvfp4_kv_write_reference(
        query=q,
        key=k,
        value=v,
        q_out=q_out,
        k_cache=k_cache,
        k_scales=k_scales,
        v_cache=v_cache,
        v_scales=v_scales,
        slot_mapping=slot_mapping,
        positions=positions,
        inv_freq=inv_freq,
        q_norm_weight=qw,
        k_norm_weight=kw,
        eps=1e-6,
        mscale=mscale,
        rope_interleaved=rope_interleaved,
    )
    assert torch.isfinite(q_out).all()
    # Sentinel check on untouched slot (page 0, offset 1).
    assert (k_cache[0, 1] == 0xA5).all()
    assert (v_cache[0, 1] == 0xC3).all()

    # Check dequantized V matches source V closely.
    v_dq = dequantize_nvfp4_paged_kv(v_cache, v_scales)
    assert _cos(v_dq[0, 0], v[0]) > 0.985
    assert _cos(v_dq[1, 1], v[1]) > 0.985
    assert _cos(v_dq[1, 63], v[3]) > 0.985

    # Check subnormal tiny-block underflow guard and signed -0.0 preservation.
    tiny = torch.full((1, 1, 16), 1e-3, dtype=torch.float32)
    packed_tiny, sf_tiny = quantize_nvfp4_block16_reference(tiny, use_4o6=True)
    assert int(sf_tiny.item()) == 0x01
    assert int(packed_tiny.sum().item()) > 0
    neg_zero = torch.full((1, 1, 16), -0.0, dtype=torch.float32)
    packed_nz, sf_nz = quantize_nvfp4_block16_reference(neg_zero, use_4o6=False)
    assert int(sf_nz.item()) == 0
    assert (packed_nz == 0x88).all()
    # Verify exact 4-win, 6-win, and MAE-tie scale selection on CPU.
    b_4win = torch.tensor([[1.0] * 15 + [4.0]], dtype=torch.float32)
    _, sf_4win = quantize_nvfp4_block16_reference(b_4win, use_4o6=True)
    assert int(sf_4win.item()) == 0x38  # 1.0 (not 4/6 -> 0x35)
    b_6win = torch.linspace(-6.0, 6.0, 16, dtype=torch.float32).unsqueeze(0)
    _, sf_6win = quantize_nvfp4_block16_reference(b_6win, use_4o6=True)
    assert int(sf_6win.item()) == 0x38  # 1.0 (not 6/4 -> 0x3C)
    b_tie = torch.full((1, 16), 6.0, dtype=torch.float32)
    _, sf_tie = quantize_nvfp4_block16_reference(b_tie, use_4o6=True)
    assert int(sf_tie.item()) == 0x38  # tie breaks to 6 (1.0, not 1.5 -> 0x3C)


def test_offline_sm120_cute_compile_all_specializations_cpu() -> None:
    """Compile representative SM120 specializations offline via CuTe-DSL without a GPU."""
    cuda = pytest.importorskip("cuda.bindings.driver")
    cutlass_cute = pytest.importorskip("cutlass.cute")
    from cutlass import Float32, Int32
    from cutlass.cute.runtime import make_fake_tensor

    for cfg in (
        dict(
            num_q_heads=32,
            num_kv_heads=8,
            head_dim=128,
            rope_dim=128,
            page_size=64,
            rope_interleaved=False,
            has_qk_norm=True,
            norm_weight_bf16=True,
            use_pdl=False,
        ),
        dict(
            num_q_heads=13,
            num_kv_heads=5,
            head_dim=256,
            rope_dim=192,
            page_size=128,
            rope_interleaved=False,
            has_qk_norm=True,
            norm_weight_bf16=False,
            norm_unit_offset=True,
            use_pdl=True,
        ),
        dict(
            num_q_heads=16,
            num_kv_heads=4,
            head_dim=128,
            rope_dim=70,
            page_size=64,
            rope_interleaved=True,
            has_qk_norm=False,
            norm_weight_bf16=False,
            kv_4o6_v=True,
            use_pdl=True,
        ),
        dict(
            num_q_heads=8,
            num_kv_heads=2,
            head_dim=128,
            rope_dim=16,
            page_size=64,
            rope_interleaved=False,
            has_qk_norm=True,
            norm_weight_bf16=True,
            use_pdl=False,
        ),
    ):
        kernel = FusedQkNormRopeNvfp4KvWriteKernel(**cfg)
        fake_args = tuple(
            make_fake_tensor(
                dtype,
                tuple(cutlass_cute.sym_int(32) for _ in range(rank)),
                tuple(cutlass_cute.sym_int(64) for _ in range(rank - 1)) + (1,),
                assumed_align=align,
            )
            for _, rank, dtype, align in fused_rope_nvfp4_kv_operands(
                has_qk_norm=cfg["has_qk_norm"],
                norm_weight_bf16=cfg["norm_weight_bf16"],
            )
        )
        compiled = cutlass_cute.compile(
            kernel,
            *fake_args,
            Float32(1e-6),
            Float32(1.0),
            Int32(1),
            cuda.CUstream(0),
            options="--gpu-arch=sm_120a",
        )
        assert compiled is not None


# ---------------------------------------------------------------------------
# SM120 GPU parity, independent paged_kv_write/paged_decode, CUDA-Graph, PDL
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("head_dim", "page_size", "rope_dim", "rope_interleaved", "scaling_type"),
    [
        (128, 64, 128, False, "none"),
        (128, 128, 64, False, "yarn"),
        (128, 64, 128, True, "ntk"),
        (128, 128, 16, False, "none"),
        (128, 64, 70, True, "yarn"),
        (256, 64, 256, False, "none"),
        (256, 128, 192, False, "yarn"),
        (256, 128, 256, True, "ntk"),
    ],
)
@pytest.mark.parametrize("has_qk_norm", [True, False])
def test_fused_rope_nvfp4_kv_write_parity_gpu(
    head_dim: int,
    page_size: int,
    rope_dim: int,
    rope_interleaved: bool,
    scaling_type: str,
    has_qk_norm: bool,
) -> None:
    device = _require_sm12x()
    torch.manual_seed(1001 + head_dim + page_size + rope_dim)
    # Non-power-of-two head counts (Hq=13, Hkv=5) exercise tail-warp masking.
    tokens, hq, hkv, pages = 12, 13, 5, 3
    q = torch.randn((tokens, hq, head_dim), dtype=torch.bfloat16, device=device)
    k = torch.randn((tokens, hkv, head_dim), dtype=torch.bfloat16, device=device)
    v = torch.randn((tokens, hkv, head_dim), dtype=torch.bfloat16, device=device)
    inv_freq, mscale = make_rope_inv_freq(
        rope_dim,
        base=500000.0 if scaling_type == "none" else 10000.0,
        scaling_type=scaling_type,
        factor=4.0 if scaling_type != "none" else 1.0,
        device=device,
    )
    qw = (
        (torch.randn((head_dim,), dtype=torch.bfloat16, device=device) * 0.25 + 1.0)
        if has_qk_norm
        else None
    )
    kw = (
        (torch.randn((head_dim,), dtype=torch.bfloat16, device=device) * 0.25 + 1.0)
        if has_qk_norm
        else None
    )
    slot_mapping = torch.tensor(
        [
            0,
            1,
            page_size - 1,
            page_size,
            page_size + 7,
            -1,
            2 * page_size + 3,
            pages * page_size,
            5,
            19,
            37,
            2 * page_size + page_size - 1,
        ],
        dtype=torch.int64,
        device=device,
    )
    positions = torch.tensor(
        [0, 1, 7, 63, 64, 512, 4096, 8192, 16384, 32768, 65535, 131072],
        dtype=torch.int64,
        device=device,
    )

    q_out = torch.empty_like(q)
    k_cache = torch.full(
        (pages, page_size, hkv, head_dim // 2), 0xA5, dtype=torch.uint8, device=device
    )
    k_scales = torch.full(
        (pages, page_size, hkv, head_dim // 16), 0x5A, dtype=torch.uint8, device=device
    )
    v_cache = torch.full(
        (pages, page_size, hkv, head_dim // 2), 0xC3, dtype=torch.uint8, device=device
    )
    v_scales = torch.full(
        (pages, page_size, hkv, head_dim // 16), 0x3C, dtype=torch.uint8, device=device
    )

    q_ref = torch.empty_like(q)
    k_cache_ref = k_cache.clone()
    k_scales_ref = k_scales.clone()
    v_cache_ref = v_cache.clone()
    v_scales_ref = v_scales.clone()

    q_staged = torch.empty_like(q)
    k_cache_staged = k_cache.clone()
    k_scales_staged = k_scales.clone()
    v_cache_staged = v_cache.clone()
    v_scales_staged = v_scales.clone()

    fused_qk_norm_rope_nvfp4_kv_write(
        query=q,
        key=k,
        value=v,
        q_out=q_out,
        k_cache=k_cache,
        k_scales=k_scales,
        v_cache=v_cache,
        v_scales=v_scales,
        slot_mapping=slot_mapping,
        positions=positions,
        inv_freq=inv_freq,
        q_norm_weight=qw,
        k_norm_weight=kw,
        eps=1e-6,
        mscale=mscale,
        rope_interleaved=rope_interleaved,
    )
    fused_qk_norm_rope_nvfp4_kv_write_reference(
        query=q,
        key=k,
        value=v,
        q_out=q_ref,
        k_cache=k_cache_ref,
        k_scales=k_scales_ref,
        v_cache=v_cache_ref,
        v_scales=v_scales_ref,
        slot_mapping=slot_mapping,
        positions=positions,
        inv_freq=inv_freq,
        q_norm_weight=qw,
        k_norm_weight=kw,
        eps=1e-6,
        mscale=mscale,
        rope_interleaved=rope_interleaved,
    )
    _unfused_bf16_staged_reference(
        query=q,
        key=k,
        value=v,
        q_out=q_staged,
        k_cache=k_cache_staged,
        k_scales=k_scales_staged,
        v_cache=v_cache_staged,
        v_scales=v_scales_staged,
        slot_mapping=slot_mapping,
        positions=positions,
        inv_freq=inv_freq,
        q_norm_weight=qw,
        k_norm_weight=kw,
        eps=1e-6,
        mscale=mscale,
        rope_interleaved=rope_interleaved,
        norm_unit_offset=False,
        kv_4o6_v=False,
    )
    torch.cuda.synchronize(device)

    # Q output: <= 1 BF16 ULP vs fused FP32 reference, tight magnitude vs BF16-staged reference.
    assert torch.isfinite(q_out).all()
    assert _bf16_ulp_diff(q_out, q_ref) <= 1
    assert _cos(q_out, q_ref) >= 0.99999
    _assert_close_with_rms_and_peak(
        q_out, q_staged, min_cos=0.9999, rms_tol=0.05, peak_tol=0.02, abs_floor=0.05
    )

    # V cache & scales: bit-exact match against reference (no RoPE/RMSNorm on V).
    assert torch.equal(v_cache, v_cache_ref)
    assert torch.equal(v_scales, v_scales_ref)

    # K cache & scales: sentinel untouched on unwritten slots + cosine AND magnitude parity.
    valid_mask = (slot_mapping >= 0) & (slot_mapping < pages * page_size)
    written_slots = set(slot_mapping[valid_mask].tolist())
    for s in range(pages * page_size):
        if s not in written_slots:
            p, o = divmod(s, page_size)
            assert torch.equal(k_cache[p, o], k_cache_ref[p, o])
            assert torch.equal(k_scales[p, o], k_scales_ref[p, o])

    k_dq = dequantize_nvfp4_paged_kv(k_cache, k_scales)
    k_dq_ref = dequantize_nvfp4_paged_kv(k_cache_ref, k_scales_ref)
    k_dq_staged = dequantize_nvfp4_paged_kv(k_cache_staged, k_scales_staged)
    for s in written_slots:
        p, o = divmod(s, page_size)
        _assert_close_with_rms_and_peak(
            k_dq[p, o],
            k_dq_ref[p, o],
            min_cos=0.9999,
            rms_tol=0.05,
            peak_tol=0.02,
            abs_floor=0.05,
        )
        # Intermediate BF16 rounding in the unfused baseline shifts boundary elements across
        # adjacent NVFP4 E2M1 levels (e.g. 4.0 <-> 6.0, step <= 2*sf <= 0.333*ref_max); strict
        # fused FP32 parity against k_dq_ref is already verified above at min_cos=0.9999.
        _assert_close_with_rms_and_peak(
            k_dq[p, o],
            k_dq_staged[p, o],
            min_cos=0.996,
            rms_tol=0.12,
            peak_tol=0.35,
            abs_floor=0.5,
        )


def test_byte_exact_vs_paged_kv_write_and_paged_decode_readback_gpu() -> None:
    """Independent oracle: byte-exact match vs ``paged_kv_write`` (4-win, 6-win, tie,
    subnormal, -0.0) plus end-to-end ``paged_decode`` readback parity."""
    from b12x.attention import paged_decode, paged_kv_write
    from b12x.preparation import PreparationSession, PreparedCall

    device = _require_sm12x()
    torch.manual_seed(31415)
    hq, hkv, d, page_size = 16, 8, 128, 128
    seq_len = 32
    pages = 2

    q = (torch.randn((seq_len, hq, d), device=device) * 0.5).to(torch.bfloat16)
    k = (torch.randn((seq_len, hkv, d), device=device) * 0.5).to(torch.bfloat16)
    v = (torch.randn((seq_len, hkv, d), device=device) * 0.5).to(torch.bfloat16)

    # Craft explicit edge-case blocks in token 0, head 0 (partial rope_dim=64 keeps
    # blocks 4..7 outside the rotary prefix so signed -0.0 passes through untouched):
    # Block 0 (0..16): strict 4-wins block ([1]*15 + [4] -> sf_4=1.0 -> 0x38, MAE_4=0 < MAE_6)
    k[0, 0, 0:15] = 1.0
    k[0, 0, 15] = 4.0
    # Block 1 (16..32): strict 6-wins block (linspace(-6, 6, 16) -> sf_6=1.0 -> 0x38, MAE_6 < MAE_4)
    k[0, 0, 16:32] = torch.linspace(-6.0, 6.0, 16, device=device, dtype=torch.bfloat16)
    # Block 2 (32..48): exact MAE tie ([6]*16 -> MAE_4==MAE_6==0, tie breaks to 6 -> sf_6=1.0 -> 0x38, not sf_4=1.5 -> 0x3C)
    k[0, 0, 32:48] = 6.0
    # Block 3 (48..64): subnormal scale block (1e-3 triggers E4M3 0x01 clamp)
    k[0, 0, 48:64] = 1e-3
    # Block 4 (64..80, non-rotated pass-through): signed negative zero (-0.0 -> sf=0x00, nibbles=0x88)
    k[0, 0, 64:80] = -0.0
    v[0, 0, 48:64] = 1e-3
    v[0, 0, 64:80] = -0.0

    slot_mapping = torch.arange(seq_len, dtype=torch.int64, device=device)
    positions = torch.zeros((seq_len,), dtype=torch.int64, device=device)
    inv_freq, _ = make_rope_inv_freq(64, base=500000.0, device=device)

    kc_fused = torch.zeros(
        (pages, page_size, hkv, d // 2), dtype=torch.uint8, device=device
    )
    ks_fused = torch.zeros(
        (pages, page_size, hkv, d // 16), dtype=torch.uint8, device=device
    )
    vc_fused = torch.zeros(
        (pages, page_size, hkv, d // 2), dtype=torch.uint8, device=device
    )
    vs_fused = torch.zeros(
        (pages, page_size, hkv, d // 16), dtype=torch.uint8, device=device
    )
    q_out = torch.empty_like(q)

    kc_ref = torch.zeros_like(kc_fused)
    ks_ref = torch.zeros_like(ks_fused)
    vc_ref = torch.zeros_like(vc_fused)
    vs_ref = torch.zeros_like(vs_fused)

    # 1) Write via our fused kernel (has_qk_norm=False, positions=0 -> exact identity K & Q).
    fused_qk_norm_rope_nvfp4_kv_write(
        query=q,
        key=k,
        value=v,
        q_out=q_out,
        k_cache=kc_fused,
        k_scales=ks_fused,
        v_cache=vc_fused,
        v_scales=vs_fused,
        slot_mapping=slot_mapping,
        positions=positions,
        inv_freq=inv_freq,
        q_norm_weight=None,
        k_norm_weight=None,
        mscale=1.0,
    )

    # 2) Write via independent production b12x.attention.paged_kv_write (nvfp4_4o6k).
    kv_plan = paged_kv_write.plan(
        paged_kv_write.Caps(
            device=device,
            num_kv_heads=hkv,
            head_dim_k=d,
            head_dim_v=d,
            page_size=page_size,
            kv_dtype="nvfp4_4o6k",
        )
    )
    dec_plan = paged_decode.plan(
        paged_decode.Caps(
            device=device,
            num_q_heads=hq,
            num_kv_heads=hkv,
            head_dim_qk=d,
            head_dim_vo=d,
            page_size=page_size,
            max_batch=1,
            max_q_per_req=1,
            kv_dtype="nvfp4_4o6k",
        )
    )
    with PreparationSession(device=device, autotune=False) as session:
        session.prepare(
            (
                kv_plan.request(
                    name="kv_write",
                    prepare_call=lambda state: PreparedCall(run=lambda: None),
                ),
                dec_plan.request(
                    name="paged_decode",
                    prepare_call=lambda state: PreparedCall(run=lambda: None),
                ),
            )
        )

    paged_kv_write.run(
        kv_plan,
        key=k,
        value=v,
        k_cache=kc_ref,
        v_cache=vc_ref,
        slot_mapping=slot_mapping,
        k_scales=ks_ref,
        v_scales=vs_ref,
    )
    torch.cuda.synchronize(device)

    # Independent byte-exact oracle parity against production paged_kv_write!
    assert torch.equal(q_out, q)
    assert torch.equal(kc_fused, kc_ref)
    assert torch.equal(ks_fused, ks_ref)
    assert torch.equal(vc_fused, vc_ref)
    assert torch.equal(vs_fused, vs_ref)
    # Verify exact selected UE4M3 scale bytes on all 5 crafted blocks in token 0, head 0:
    # 0x38 == float8_e4m3fn(1.0), 0x01 == smallest positive subnormal, 0x00 == zero.
    assert int(ks_fused[0, 0, 0, 0].item()) == 0x38  # 4-win ([1]*15 + [4])
    assert int(ks_fused[0, 0, 0, 1].item()) == 0x38  # 6-win (linspace(-6, 6))
    assert (
        int(ks_fused[0, 0, 0, 2].item()) == 0x38
    )  # MAE tie ([6]*16 -> breaks to 6, not 0x3C)
    assert int(ks_fused[0, 0, 0, 3].item()) == 0x01  # subnormal 1e-3 clamp
    assert int(ks_fused[0, 0, 0, 4].item()) == 0x00  # signed -0.0 scale
    assert (kc_fused[0, 0, 0, 32:40] == 0x88).all()  # signed -0.0 nibbles preserved

    # 3) Feed our written cache straight into production paged_decode and verify attention output!
    q_dec = q_out[-1:].contiguous()
    out_dec = torch.empty_like(q_dec)
    scratch = [
        torch.empty(spec.nbytes, dtype=torch.uint8, device=device)
        for spec in dec_plan.scratch_specs()
    ]
    page_table = torch.tensor([[0, 1]], dtype=torch.int32, device=device)
    cache_seqlens = torch.tensor([seq_len], dtype=torch.int32, device=device)
    cu_seqlens_q = torch.tensor([0, 1], dtype=torch.int32, device=device)

    binding = paged_decode.bind(
        dec_plan,
        scratch=scratch,
        q=q_dec,
        k_cache=kc_fused,
        k_scales=ks_fused,
        v_cache=vc_fused,
        v_scales=vs_fused,
        output=out_dec,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
    )
    paged_decode.run(binding)
    torch.cuda.synchronize(device)

    # Independent FP32 GQA oracle over the dequantized cache.
    k_dq = dequantize_nvfp4_paged_kv(kc_fused, ks_fused)[0, :seq_len]  # [S, Hkv, D]
    v_dq = dequantize_nvfp4_paged_kv(vc_fused, vs_fused)[0, :seq_len]  # [S, Hkv, D]
    gqa = hq // hkv
    k_rep = k_dq.repeat_interleave(gqa, dim=1)  # [S, Hq, D]
    v_rep = v_dq.repeat_interleave(gqa, dim=1)  # [S, Hq, D]
    scores = torch.einsum("hd,shd->hs", q_dec[0].float(), k_rep.float()) * (
        1.0 / math.sqrt(d)
    )
    probs = torch.softmax(scores, dim=-1)
    out_oracle = torch.einsum("hs,shd->hd", probs, v_rep.float()).unsqueeze(0)

    _assert_close_with_rms_and_peak(
        out_dec, out_oracle, min_cos=0.999, rms_tol=0.05, peak_tol=0.02, abs_floor=0.05
    )


@pytest.mark.parametrize("head_dim", [128, 256])
def test_fused_qkv_strided_views_inplace_q_fp32_unit_offset_and_4o6v_gpu(
    head_dim: int,
) -> None:
    """Exercise zero-copy fused-QKV slices, in-place q_out, FP32 Gemma norm, and kv_4o6_v."""
    device = _require_sm12x()
    torch.manual_seed(2026 + head_dim)
    tokens, hq, hkv, pages, page_size = 16, 16, 4, 2, 64
    qkv = torch.randn(
        (tokens, (hq + 2 * hkv) * head_dim), dtype=torch.bfloat16, device=device
    )
    qkv_ref = qkv.clone()

    q = qkv[:, : hq * head_dim].view(tokens, hq, head_dim)
    k = qkv[:, hq * head_dim : (hq + hkv) * head_dim].view(tokens, hkv, head_dim)
    v = qkv[:, (hq + hkv) * head_dim :].view(tokens, hkv, head_dim)

    q_ref_in = qkv_ref[:, : hq * head_dim].view(tokens, hq, head_dim)
    k_ref_in = qkv_ref[:, hq * head_dim : (hq + hkv) * head_dim].view(
        tokens, hkv, head_dim
    )
    v_ref_in = qkv_ref[:, (hq + hkv) * head_dim :].view(tokens, hkv, head_dim)
    q_ref_out = torch.empty_like(q_ref_in)

    qw = torch.randn((head_dim,), dtype=torch.float32, device=device) * 0.1
    kw = torch.randn((head_dim,), dtype=torch.float32, device=device) * 0.1
    inv_freq, mscale = make_rope_inv_freq(
        head_dim, base=10000.0, scaling_type="yarn", factor=4.0, device=device
    )
    slot_mapping = torch.arange(tokens, dtype=torch.int64, device=device) * 3
    positions = torch.arange(tokens, dtype=torch.int64, device=device) + 2048

    kc = torch.zeros(
        (pages, page_size, hkv, head_dim // 2), dtype=torch.uint8, device=device
    )
    ks = torch.zeros(
        (pages, page_size, hkv, head_dim // 16),
        dtype=torch.float8_e4m3fn,
        device=device,
    )
    vc = torch.zeros(
        (pages, page_size, hkv, head_dim // 2), dtype=torch.uint8, device=device
    )
    vs = torch.zeros(
        (pages, page_size, hkv, head_dim // 16),
        dtype=torch.float8_e4m3fn,
        device=device,
    )
    kc_ref, ks_ref, vc_ref, vs_ref = kc.clone(), ks.clone(), vc.clone(), vs.clone()

    # In-place q_out is q on a non-contiguous slice of qkv.
    fused_qk_norm_rope_nvfp4_kv_write(
        query=q,
        key=k,
        value=v,
        q_out=q,
        k_cache=kc,
        k_scales=ks,
        v_cache=vc,
        v_scales=vs,
        slot_mapping=slot_mapping,
        positions=positions,
        inv_freq=inv_freq,
        q_norm_weight=qw,
        k_norm_weight=kw,
        eps=1e-6,
        mscale=mscale,
        norm_unit_offset=True,
        kv_4o6_v=True,
    )
    fused_qk_norm_rope_nvfp4_kv_write_reference(
        query=q_ref_in,
        key=k_ref_in,
        value=v_ref_in,
        q_out=q_ref_out,
        k_cache=kc_ref,
        k_scales=ks_ref,
        v_cache=vc_ref,
        v_scales=vs_ref,
        slot_mapping=slot_mapping,
        positions=positions,
        inv_freq=inv_freq,
        q_norm_weight=qw,
        k_norm_weight=kw,
        eps=1e-6,
        mscale=mscale,
        norm_unit_offset=True,
        kv_4o6_v=True,
    )
    torch.cuda.synchronize(device)

    assert _bf16_ulp_diff(q, q_ref_out) <= 1
    assert torch.equal(k, k_ref_in)
    assert torch.equal(v, v_ref_in)
    assert torch.equal(vc, vc_ref)
    assert torch.equal(vs.view(torch.uint8), vs_ref.view(torch.uint8))
    _assert_close_with_rms_and_peak(
        dequantize_nvfp4_paged_kv(kc, ks),
        dequantize_nvfp4_paged_kv(kc_ref, ks_ref),
        min_cos=0.9999,
        rms_tol=0.05,
        peak_tol=0.02,
        abs_floor=0.05,
    )


@pytest.mark.parametrize("use_pdl", [False, True])
def test_cuda_graph_capture_and_speculative_replay_gpu(use_pdl: bool) -> None:
    """Verify CUDA-Graph capture + mutated multi-step speculative (B=4, W=8) replay and PDL."""
    device = _require_sm12x()
    torch.manual_seed(777 + int(use_pdl))
    batch, width = 4, 8
    tokens = batch * width
    hq, hkv, head_dim, pages, page_size = 32, 8, 128, 4, 64

    q = torch.randn((tokens, hq, head_dim), dtype=torch.bfloat16, device=device)
    k = torch.randn((tokens, hkv, head_dim), dtype=torch.bfloat16, device=device)
    v = torch.randn((tokens, hkv, head_dim), dtype=torch.bfloat16, device=device)
    q_out = torch.empty_like(q)
    kc = torch.zeros(
        (pages, page_size, hkv, head_dim // 2), dtype=torch.uint8, device=device
    )
    ks = torch.zeros(
        (pages, page_size, hkv, head_dim // 16), dtype=torch.uint8, device=device
    )
    vc = torch.zeros(
        (pages, page_size, hkv, head_dim // 2), dtype=torch.uint8, device=device
    )
    vs = torch.zeros(
        (pages, page_size, hkv, head_dim // 16), dtype=torch.uint8, device=device
    )
    slot_mapping = torch.arange(tokens, dtype=torch.int64, device=device)
    positions = torch.arange(tokens, dtype=torch.int64, device=device)
    inv_freq, mscale = make_rope_inv_freq(head_dim, base=500000.0, device=device)
    qw = torch.randn((head_dim,), dtype=torch.bfloat16, device=device) * 0.2 + 1.0
    kw = torch.randn((head_dim,), dtype=torch.bfloat16, device=device) * 0.2 + 1.0

    # Pre-compile before capture (zero allocations / zero resolution during capture).
    compile_fused_rope_nvfp4_kv_write(
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim=head_dim,
        rope_dim=head_dim,
        page_size=page_size,
        rope_interleaved=False,
        has_qk_norm=True,
        norm_weight_bf16=True,
        use_pdl=use_pdl,
        device=device,
    )

    # Synchronize capture stream with default stream input initialization before warmup.
    s = torch.cuda.Stream(device=device)
    s.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(s):
        fused_qk_norm_rope_nvfp4_kv_write(
            query=q,
            key=k,
            value=v,
            q_out=q_out,
            k_cache=kc,
            k_scales=ks,
            v_cache=vc,
            v_scales=vs,
            slot_mapping=slot_mapping,
            positions=positions,
            inv_freq=inv_freq,
            q_norm_weight=qw,
            k_norm_weight=kw,
            eps=1e-6,
            mscale=mscale,
            use_pdl=use_pdl,
        )
    s.synchronize()

    g = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g, stream=s):
            fused_qk_norm_rope_nvfp4_kv_write(
                query=q,
                key=k,
                value=v,
                q_out=q_out,
                k_cache=kc,
                k_scales=ks,
                v_cache=vc,
                v_scales=vs,
                slot_mapping=slot_mapping,
                positions=positions,
                inv_freq=inv_freq,
                q_norm_weight=qw,
                k_norm_weight=kw,
                eps=1e-6,
                mscale=mscale,
                use_pdl=use_pdl,
            )

        # Replay 3 times with mutated inputs, positions, and slot mappings (including padded slots).
        for step in range(3):
            q.copy_(torch.randn_like(q))
            k.copy_(torch.randn_like(k))
            v.copy_(torch.randn_like(v))
            new_slots = (
                torch.arange(tokens, dtype=torch.int64, device=device) + step * 48
            )
            new_slots[-1] = -1  # Padded row
            slot_mapping.copy_(new_slots)
            positions.copy_(
                torch.arange(tokens, dtype=torch.int64, device=device)
                + 1000 * (step + 1)
            )
            kc.zero_()
            ks.zero_()
            vc.zero_()
            vs.zero_()

            kc_ref, ks_ref, vc_ref, vs_ref = (
                kc.clone(),
                ks.clone(),
                vc.clone(),
                vs.clone(),
            )
            q_ref = torch.empty_like(q_out)
            s.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(s):
                g.replay()
            s.synchronize()
            fused_qk_norm_rope_nvfp4_kv_write_reference(
                query=q,
                key=k,
                value=v,
                q_out=q_ref,
                k_cache=kc_ref,
                k_scales=ks_ref,
                v_cache=vc_ref,
                v_scales=vs_ref,
                slot_mapping=slot_mapping,
                positions=positions,
                inv_freq=inv_freq,
                q_norm_weight=qw,
                k_norm_weight=kw,
                eps=1e-6,
                mscale=mscale,
            )
            torch.cuda.synchronize(device)

            # Near-zero cancellation of (x*cos - p*sin) at large RoPE positions can differ
            # by 2 BF16 ULPs between PTX and libm trig/FMA; check both <= 2 ULP and tight abs/cos.
            assert _bf16_ulp_diff(q_out, q_ref) <= 2
            assert _cos(q_out, q_ref) >= 0.99999
            torch.testing.assert_close(q_out, q_ref, atol=1e-2, rtol=1e-2)
            if use_pdl:
                q_nopdl = torch.empty_like(q_out)
                kc_np = torch.zeros_like(kc)
                ks_np = torch.zeros_like(ks)
                vc_np = torch.zeros_like(vc)
                vs_np = torch.zeros_like(vs)
                fused_qk_norm_rope_nvfp4_kv_write(
                    query=q,
                    key=k,
                    value=v,
                    q_out=q_nopdl,
                    k_cache=kc_np,
                    k_scales=ks_np,
                    v_cache=vc_np,
                    v_scales=vs_np,
                    slot_mapping=slot_mapping,
                    positions=positions,
                    inv_freq=inv_freq,
                    q_norm_weight=qw,
                    k_norm_weight=kw,
                    eps=1e-6,
                    mscale=mscale,
                    use_pdl=False,
                )
                torch.cuda.synchronize(device)
                assert torch.equal(q_out, q_nopdl)
                assert torch.equal(kc, kc_np) and torch.equal(ks, ks_np)
                assert torch.equal(vc, vc_np) and torch.equal(vs, vs_np)
            assert torch.equal(vc, vc_ref)
            assert torch.equal(vs, vs_ref)
            _assert_close_with_rms_and_peak(
                dequantize_nvfp4_paged_kv(kc, ks),
                dequantize_nvfp4_paged_kv(kc_ref, ks_ref),
                min_cos=0.9999,
                rms_tol=0.05,
                peak_tol=0.02,
                abs_floor=0.05,
            )
    finally:
        g.reset()


def _make_early_release_producer(n_pairs: int, delay_iters: int = 256):
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Int64

    from b12x._lib.intrinsics.conversion import pack_f32x2_to_bf16x2
    from b12x._lib.intrinsics.memory import get_ptr_as_int64, st_global_u32

    class _EarlyReleaseProducer:
        """Signals PDL dependents early, spins briefly, then writes final BF16 pairs."""

        def __init__(self, pairs: int, iters: int):
            self.n_pairs = int(pairs)
            self.delay_iters = int(iters)

        @cute.jit
        def __call__(self, out_buf, seed_val, stream):
            grid_x = (self.n_pairs + 127) // 128
            self.kernel(out_buf, seed_val).launch(
                grid=(grid_x, 1, 1),
                block=[128, 1, 1],
                stream=stream,
                use_pdl=False,
            )

        @cute.kernel
        def kernel(self, out_buf, seed_val):
            tid = Int32(cute.arch.thread_idx()[0])
            bid = Int32(cute.arch.block_idx()[0])
            idx = bid * Int32(128) + tid
            # Release dependent PDL grid BEFORE final stores are visible!
            cute.arch.griddepcontrol_launch_dependents()
            if idx < Int32(self.n_pairs):
                acc = seed_val + Float32(idx % Int32(97)) * Float32(0.01)
                for _ in cutlass.range_constexpr(self.delay_iters):
                    acc = acc * Float32(0.999) + Float32(0.0015)
                addr = get_ptr_as_int64(out_buf, 0) + Int64(idx) * Int64(4)
                st_global_u32(
                    addr,
                    pack_f32x2_to_bf16x2(acc, Float32(-0.5) * acc + Float32(0.25)),
                )

    return _EarlyReleaseProducer(n_pairs, delay_iters)


def test_pdl_early_release_producer_chain_and_decode_b64_gpu() -> None:
    """Verify PDL ``griddepcontrol_wait`` orders strictly after a producer that calls
    ``griddepcontrol_launch_dependents`` BEFORE issuing its final Q/K/V global stores."""
    import cutlass.cute as cute
    from cutlass import Float32
    from cutlass.cute.runtime import from_dlpack

    from b12x._lib.utils.device import current_cuda_stream

    device = _require_sm12x()
    torch.manual_seed(909)
    tokens, hq, hkv, head_dim, pages, page_size = 64, 32, 8, 128, 4, 64

    total_elems = tokens * (hq + 2 * hkv) * head_dim
    qkv_buf = torch.full(
        (tokens, (hq + 2 * hkv) * head_dim), -99.0, dtype=torch.bfloat16, device=device
    )
    q_dyn = qkv_buf[:, : hq * head_dim].view(tokens, hq, head_dim)
    k_dyn = qkv_buf[:, hq * head_dim : (hq + hkv) * head_dim].view(
        tokens, hkv, head_dim
    )
    v_dyn = qkv_buf[:, (hq + hkv) * head_dim :].view(tokens, hkv, head_dim)

    producer = cute.compile(
        _make_early_release_producer(total_elems // 2),
        from_dlpack(qkv_buf.view(-1), assumed_align=16).mark_layout_dynamic(
            leading_dim=0
        ),
        Float32(1.0),
        current_cuda_stream(),
    )

    q_out = torch.empty_like(q_dyn)
    kc = torch.zeros(
        (pages, page_size, hkv, head_dim // 2), dtype=torch.uint8, device=device
    )
    ks = torch.zeros(
        (pages, page_size, hkv, head_dim // 16), dtype=torch.uint8, device=device
    )
    vc = torch.zeros(
        (pages, page_size, hkv, head_dim // 2), dtype=torch.uint8, device=device
    )
    vs = torch.zeros(
        (pages, page_size, hkv, head_dim // 16), dtype=torch.uint8, device=device
    )
    slot_mapping = torch.arange(tokens, dtype=torch.int64, device=device)
    positions = torch.arange(tokens, dtype=torch.int64, device=device) + 4096
    inv_freq, mscale = make_rope_inv_freq(head_dim, base=500000.0, device=device)
    qw = torch.randn((head_dim,), dtype=torch.bfloat16, device=device) * 0.2 + 1.0
    kw = torch.randn((head_dim,), dtype=torch.bfloat16, device=device) * 0.2 + 1.0

    compile_fused_rope_nvfp4_kv_write(
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim=head_dim,
        rope_dim=head_dim,
        page_size=page_size,
        rope_interleaved=False,
        has_qk_norm=True,
        norm_weight_bf16=True,
        use_pdl=True,
        device=device,
    )

    for step in range(8):
        # Poison buffer with sentinel before early-releasing producer overwrites it.
        qkv_buf.fill_(-99.0)
        producer(
            from_dlpack(qkv_buf.view(-1), assumed_align=16).mark_layout_dynamic(
                leading_dim=0
            ),
            Float32(0.5 + 0.1 * step),
            current_cuda_stream(),
        )
        fused_qk_norm_rope_nvfp4_kv_write(
            query=q_dyn,
            key=k_dyn,
            value=v_dyn,
            q_out=q_out,
            k_cache=kc,
            k_scales=ks,
            v_cache=vc,
            v_scales=vs,
            slot_mapping=slot_mapping,
            positions=positions,
            inv_freq=inv_freq,
            q_norm_weight=qw,
            k_norm_weight=kw,
            eps=1e-6,
            mscale=mscale,
            use_pdl=True,
        )
        q_ref = torch.empty_like(q_out)
        kc_ref, ks_ref, vc_ref, vs_ref = (
            torch.zeros_like(kc),
            torch.zeros_like(ks),
            torch.zeros_like(vc),
            torch.zeros_like(vs),
        )
        fused_qk_norm_rope_nvfp4_kv_write_reference(
            query=q_dyn,
            key=k_dyn,
            value=v_dyn,
            q_out=q_ref,
            k_cache=kc_ref,
            k_scales=ks_ref,
            v_cache=vc_ref,
            v_scales=vs_ref,
            slot_mapping=slot_mapping,
            positions=positions,
            inv_freq=inv_freq,
            q_norm_weight=qw,
            k_norm_weight=kw,
            eps=1e-6,
            mscale=mscale,
        )
        torch.cuda.synchronize(device)
        assert _bf16_ulp_diff(q_out, q_ref) <= 4
        assert _cos(q_out, q_ref) >= 0.99999
        torch.testing.assert_close(q_out, q_ref, atol=1e-2, rtol=1e-2)
        assert torch.equal(vc, vc_ref)
        assert torch.equal(vs, vs_ref)
        _assert_close_with_rms_and_peak(
            dequantize_nvfp4_paged_kv(kc, ks),
            dequantize_nvfp4_paged_kv(kc_ref, ks_ref),
            min_cos=0.9999,
            rms_tol=0.05,
            peak_tol=0.02,
            abs_floor=0.05,
        )


def test_program_cache_registered_with_b12x_eviction_cpu() -> None:
    """Verify _PROGRAM_CACHE participates in b12x._lib.program_cache snapshot & eviction."""
    from b12x._lib.compile_plan import ProgramKey
    from b12x._lib.program_cache import evict_unretained, program_cache_snapshot
    from b12x.attention import fused_rope_nvfp4_kv as mod

    class _FakeCarrier:
        __b12x_programs__ = (
            ProgramKey("cute", "fused_rope_nvfp4_kv_eviction_sentinel", "test"),
        )

    sentinel_key = mod.FusedRopeNvfp4KvKey(
        device_ordinal=99,
        num_q_heads=32,
        num_kv_heads=8,
        head_dim=128,
        rope_dim=128,
        page_size=64,
        rope_interleaved=False,
        has_qk_norm=True,
        norm_weight_bf16=True,
        norm_unit_offset=False,
        kv_4o6_v=False,
        use_pdl=False,
    )
    with mod._PROGRAM_CACHE_LOCK:
        mod._PROGRAM_CACHE[sentinel_key] = _FakeCarrier()
    try:
        snap = program_cache_snapshot()
        assert id(mod._PROGRAM_CACHE) in snap
        assert sentinel_key in snap[id(mod._PROGRAM_CACHE)][1]
        removed = evict_unretained(frozenset())
        assert removed >= 1
        with mod._PROGRAM_CACHE_LOCK:
            assert sentinel_key not in mod._PROGRAM_CACHE
    finally:
        with mod._PROGRAM_CACHE_LOCK:
            mod._PROGRAM_CACHE.pop(sentinel_key, None)


def test_e2m1_lut_no_global_cuda_tensor_cache_and_rank4_hybrid_slices_cpu() -> None:
    """Verify _E2M1_LUT_CACHE is removed and _tensors_overlap accepts disjoint rank-4 hybrid KV slices."""
    from b12x.attention import fused_rope_nvfp4_kv as mod

    assert not hasattr(mod, "_E2M1_LUT_CACHE")
    cpu_lut = mod._get_e2m1_lut(torch.device("cpu"))
    assert cpu_lut.device.type == "cpu" and cpu_lut.shape == (8,)

    # Rank-4 packed hybrid KV cache: [pages, 2, page_size, Hkv, D//2] -> kv[:, 0] vs kv[:, 1]
    packed = torch.empty((4, 2, 64, 8, 64), dtype=torch.uint8)
    k_slice = packed[:, 0]
    v_slice = packed[:, 1]
    assert not mod._tensors_overlap(k_slice, v_slice)
    # Overlapping rank-4 slices must still be rejected.
    assert mod._tensors_overlap(packed[:, 0, :32], packed[:, 0, 16:48])
