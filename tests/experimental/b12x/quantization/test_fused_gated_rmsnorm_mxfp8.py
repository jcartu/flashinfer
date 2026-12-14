"""CPU contract, offline SM120 compile, and SM120 GPU parity tests for FusedGatedRmsNormMxfp8Kernel."""

from __future__ import annotations

import ast
import inspect
import struct
from fractions import Fraction
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from b12x._lib.compile_plan import (
    DeferredCuTeKernel,
    ProgramKey,
    load_programs,
    plan_compilations,
    program_keys,
    retain_compiled_programs,
)
from b12x._lib.intrinsics.constants import FLOAT8_E4M3_MAX
from b12x._lib.intrinsics.math import align_up
from b12x._lib.intrinsics.reference import (
    _ue8m0_output_scale_torch,
    pow2_ceil_ue8m0_torch,
)
from b12x._lib.program_cache import _cache_containers
from b12x._lib.runtime_control import (
    KernelResolutionFrozenError,
    kernel_resolution_guard,
)
from b12x.quantization.mxfp8._fused_gated_rmsnorm_mxfp8 import (
    FUSED_GATED_RMSNORM_MXFP8_GATE_ACTIVATIONS,
    FUSED_GATED_RMSNORM_MXFP8_HEAD_DIMS,
    FUSED_GATED_RMSNORM_MXFP8_MAX_M,
    FusedGatedRmsNormMxfp8Kernel,
    _CACHE_LOCK,
    _EXEC_CACHE,
    _KERNEL_CACHE,
    _is_unresolved_deferred_kernel,
    clear_fused_gated_rmsnorm_mxfp8_cache,
    compile_fused_gated_rmsnorm_mxfp8,
    fused_gated_rmsnorm_mxfp8_scale_shape,
    fused_gated_rmsnorm_mxfp8_supported,
    is_supported,
    launch_fused_gated_rmsnorm_mxfp8,
)


def _has_sm120() -> bool:
    return is_supported()


def _current_cuda_device() -> torch.device:
    return torch.device("cuda", torch.cuda.current_device())


def _make_cuda_gen(device: torch.device, seed: int) -> torch.Generator:
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    return g


def _f32_to_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", val))[0]


def _bits_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


def _exact_normal_ue8m0_fraction_oracle(amax_f32: float) -> int:
    """Exact rational-arithmetic UE8M0 ceil oracle for normal amax >= 448 * 2^-126."""
    val = Fraction(amax_f32)
    for sb in range(1, 255):
        cap = Fraction(448, 1) * (Fraction(2, 1) ** (sb - 127))
        if val <= cap:
            return sb
    return 255


def _mxfp8_rows_ue8m0_cpu(amax_f32: float) -> int:
    """Bit-exact host mirror of b12x quantize_mxfp8_rows_cute scale selection."""
    t = torch.tensor([amax_f32], dtype=torch.float32)
    _, sb = pow2_ceil_ue8m0_torch(t * (1.0 / FLOAT8_E4M3_MAX))
    if amax_f32 == 0.0:
        return 0x7F
    return int(sb.item())


def _swizzle_mxfp8_scales_128x4(scale_lin: torch.Tensor) -> torch.Tensor:
    """Convert [M, K//32] uint8 linear scales to SM120 128x4 swizzled [rows_pad, k_tiles*4] with 0x7F padding."""
    m, groups_k = scale_lin.shape
    rows_pad = align_up(m, 128)
    k_tiles = (groups_k + 3) // 4
    cols_pad = k_tiles * 4
    padded = torch.full(
        (rows_pad, cols_pad), 0x7F, dtype=torch.uint8, device=scale_lin.device
    )
    padded[:m, :groups_k] = scale_lin
    return (
        padded.reshape(rows_pad // 128, 4, 32, k_tiles, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .reshape(rows_pad, cols_pad)
    )


def _unswizzle_mxfp8_scales_128x4(
    scale_swz: torch.Tensor, *, m: int, total_k: int
) -> torch.Tensor:
    """Convert swizzled scales back to [rows_pad, k_tiles*4] linear uint8."""
    groups_k = total_k // 32
    k_tiles = (groups_k + 3) // 4
    rows_pad = align_up(m, 128)
    return (
        scale_swz.view(torch.uint8)
        .reshape(rows_pad // 128, k_tiles, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .reshape(rows_pad, k_tiles * 4)
    )


def _dequant_mxfp8(
    q_out: torch.Tensor,
    scale_out: torch.Tensor,
    *,
    m: int,
    total_k: int,
    scale_layout: str,
) -> torch.Tensor:
    groups_k = total_k // 32
    vals = q_out.view(torch.float8_e4m3fn).float().reshape(m, groups_k, 32)
    if scale_layout == "swizzled_128x4":
        sf_lin = _unswizzle_mxfp8_scales_128x4(scale_out, m=m, total_k=total_k)[
            :m, :groups_k
        ]
    else:
        sf_lin = scale_out.view(torch.uint8).reshape(m, groups_k)
    scales = torch.ldexp(
        torch.ones_like(sf_lin, dtype=torch.float32), sf_lin.to(torch.int32) - 127
    )
    return (vals * scales.unsqueeze(-1)).reshape(m, total_k)


def _ref_fused_gated_rmsnorm_mxfp8(
    hidden: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    *,
    num_heads: int,
    head_dim: int,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
    min_amax: float = 0.0,
    gate_activation: str = "silu",
    norm_before_gate: bool = True,
    round_normalized: bool = False,
    scale_layout: str = "swizzled_128x4",
    live_rows: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference FP64 per-head gated RMSNorm + bit-exact MXFP8 quantization oracle."""
    m = hidden.shape[0]
    total_k = num_heads * head_dim
    groups_k = total_k // 32
    h_f32 = hidden.reshape(m, num_heads, head_dim).float()
    g_f32 = gate.reshape(m, num_heads, head_dim).float()

    w_off_f32 = struct.unpack("f", struct.pack("f", float(weight_offset)))[0]
    eps_f32 = struct.unpack("f", struct.pack("f", float(eps)))[0]
    min_amax_f32 = struct.unpack("f", struct.pack("f", float(min_amax)))[0]

    w_f32 = weight.float() + w_off_f32
    if w_f32.ndim == 1 and w_f32.numel() == head_dim:
        w_bcast = w_f32.view(1, 1, head_dim)
    else:
        w_bcast = w_f32.reshape(1, num_heads, head_dim)

    act_g = F.silu(g_f32) if gate_activation == "silu" else torch.sigmoid(g_f32)
    norm_in = h_f32 if norm_before_gate else (h_f32 * act_g)

    mean_sq = norm_in.double().pow(2).mean(dim=-1, keepdim=True) + float(eps_f32)
    inv_rms = torch.where(
        mean_sq == 0.0,
        torch.zeros_like(mean_sq),
        1.0 / torch.sqrt(mean_sq),
    )
    normed = (norm_in.double() * inv_rms).float()
    if round_normalized:
        normed = normed.to(torch.bfloat16).float()
    y = (w_bcast * normed) * act_g if norm_before_gate else (w_bcast * normed)
    normed_bf16 = y.to(torch.bfloat16).reshape(m, total_k).contiguous()

    yf = normed_bf16.float()
    blocks = yf.reshape(m, groups_k, 32)
    abs_b = blocks.abs()
    all_nan = torch.isnan(abs_b).all(dim=-1)
    finite_or_zero = torch.where(torch.isnan(abs_b), torch.zeros_like(abs_b), abs_b)
    blk_amax = torch.where(
        all_nan,
        torch.full(
            (m, groups_k), float("nan"), dtype=torch.float32, device=hidden.device
        ),
        finite_or_zero.amax(dim=-1),
    )
    if min_amax_f32 > 0.0:
        min_t = torch.full_like(blk_amax, min_amax_f32)
        blk_amax = torch.where(
            torch.isnan(blk_amax), min_t, torch.maximum(blk_amax, min_t)
        )

    _, sb = pow2_ceil_ue8m0_torch(blk_amax * (1.0 / FLOAT8_E4M3_MAX))
    sb = torch.where(blk_amax == 0.0, torch.full_like(sb, 0x7F), sb)
    scale_lin = sb.to(torch.uint8).contiguous()

    inv_scale = _ue8m0_output_scale_torch(scale_lin)
    scaled = blocks * inv_scale.unsqueeze(-1)
    q_fp8 = scaled.clamp(min=-FLOAT8_E4M3_MAX, max=FLOAT8_E4M3_MAX)
    q_fp8 = torch.where(torch.isnan(scaled), scaled, q_fp8).to(torch.float8_e4m3fn)
    q_out = q_fp8.reshape(m, total_k).contiguous()

    if live_rows is not None:
        live_clamped = max(0, min(m, int(live_rows)))
        if live_clamped < m:
            normed_bf16[live_clamped:].zero_()
            q_out[live_clamped:].zero_()
            scale_lin[live_clamped:].fill_(0x7F)

    scale_out = (
        _swizzle_mxfp8_scales_128x4(scale_lin)
        if scale_layout == "swizzled_128x4"
        else scale_lin
    )
    return normed_bf16, q_out, scale_out, scale_lin


# ---------------------------------------------------------------------------
# CPU Contract, ULP Oracle, AST PDL Guard, and Offline SM120 Compile Tests
# ---------------------------------------------------------------------------


def test_ue8m0_fp32_ulp_boundaries_and_min_amax_narrowing_cpu():
    """Verify pow2_ceil_ue8m0 across true FP32 bit patterns and FP32 min_amax narrowing."""
    assert _mxfp8_rows_ue8m0_cpu(_bits_to_f32(0x00000000)) == 0x7F
    assert _mxfp8_rows_ue8m0_cpu(_bits_to_f32(0x00000001)) == 0
    assert _mxfp8_rows_ue8m0_cpu(_bits_to_f32(0x00010000)) == 1
    assert _mxfp8_rows_ue8m0_cpu(_bits_to_f32(0x00800000)) == 1
    assert _mxfp8_rows_ue8m0_cpu(_bits_to_f32(0x7F800000)) == 255
    assert _mxfp8_rows_ue8m0_cpu(_bits_to_f32(0x7FC00000)) == 0

    for k in (-126, -10, 0, 1, 10, 100):
        base_bits = _f32_to_bits(448.0 * (2.0**k))
        for delta in (-1, 0, 1):
            val = _bits_to_f32(base_bits + delta)
            assert _mxfp8_rows_ue8m0_cpu(val) == _exact_normal_ue8m0_fraction_oracle(
                val
            )

    # All-NaN block with min_amax=2**-150 narrows to FP32 0.0 -> sb=0 (not 0x7F).
    h_nan = torch.full((1, 64), float("nan"), dtype=torch.bfloat16)
    g_one = torch.ones((1, 64), dtype=torch.bfloat16)
    w_one = torch.ones((64,), dtype=torch.bfloat16)
    _, _, _, nan_sr = _ref_fused_gated_rmsnorm_mxfp8(
        h_nan,
        g_one,
        w_one,
        num_heads=1,
        head_dim=64,
        scale_layout="linear",
        min_amax=2.0**-150,
    )
    assert torch.all(nan_sr == 0)


def test_supported_scale_shape_and_smem_contracts():
    for hd in FUSED_GATED_RMSNORM_MXFP8_HEAD_DIMS:
        for act in FUSED_GATED_RMSNORM_MXFP8_GATE_ACTIVATIONS:
            assert fused_gated_rmsnorm_mxfp8_supported(
                m=16, num_heads=1, head_dim=hd, gate_activation=act
            )
            assert fused_gated_rmsnorm_mxfp8_supported(
                m=128,
                num_heads=32768 // hd,
                head_dim=hd,
                gate_activation=act,
                scale_layout="linear",
                weight_dtype="float32",
            )

    assert not fused_gated_rmsnorm_mxfp8_supported(m=0, num_heads=32, head_dim=128)
    assert not fused_gated_rmsnorm_mxfp8_supported(m=True, num_heads=32, head_dim=128)
    assert not fused_gated_rmsnorm_mxfp8_supported(
        m=FUSED_GATED_RMSNORM_MXFP8_MAX_M + 1, num_heads=32, head_dim=128
    )
    assert not fused_gated_rmsnorm_mxfp8_supported(m=4, num_heads=0, head_dim=128)
    assert not fused_gated_rmsnorm_mxfp8_supported(m=4, num_heads=1, head_dim=32)
    assert not fused_gated_rmsnorm_mxfp8_supported(m=4, num_heads=1, head_dim=1024)
    assert not fused_gated_rmsnorm_mxfp8_supported(m=4, num_heads=65, head_dim=512)
    assert not fused_gated_rmsnorm_mxfp8_supported(
        m=4, num_heads=32, head_dim=128, gate_activation="gelu"
    )
    assert not fused_gated_rmsnorm_mxfp8_supported(
        m=4, num_heads=32, head_dim=128, weight_dtype="float16"
    )

    # Scale shapes including odd H with D=64 (groups_k = 2 -> swizzled cols padded to 4).
    assert fused_gated_rmsnorm_mxfp8_scale_shape(0, 1, 64) == (0, 4)
    assert fused_gated_rmsnorm_mxfp8_scale_shape(1, 1, 64) == (128, 4)
    assert fused_gated_rmsnorm_mxfp8_scale_shape(1, 1, 64, scale_layout="linear") == (
        1,
        2,
    )
    assert fused_gated_rmsnorm_mxfp8_scale_shape(129, 48, 128) == (256, 192)
    assert fused_gated_rmsnorm_mxfp8_scale_shape(129, 8, 512) == (256, 128)

    for nh, hd in (
        (1, 64),
        (3, 64),
        (32, 128),
        (64, 128),
        (16, 256),
        (8, 512),
        (64, 512),
    ):
        k = FusedGatedRmsNormMxfp8Kernel(max_m=128, num_heads=nh, head_dim=hd)
        assert k.smem_bytes() == 0
        assert k.grid_ctas == 128

    k_large = FusedGatedRmsNormMxfp8Kernel(max_m=10000, num_heads=32, head_dim=128)
    assert k_large.grid_ctas == 4096


def test_host_validation_errors_strides_alignment_aliasing_and_zero_m():
    m, nh, hd = 4, 2, 64
    total_k = nh * hd
    h = torch.randn((m, nh, hd), dtype=torch.bfloat16)
    g = torch.randn((m, nh, hd), dtype=torch.bfloat16)
    w = torch.ones((hd,), dtype=torch.bfloat16)
    q = torch.empty((m, total_k), dtype=torch.float8_e4m3fn)
    sf = torch.empty((128, 4), dtype=torch.uint8)
    sr = torch.empty((m, 4), dtype=torch.uint8)

    with pytest.raises(ValueError, match="requires CUDA tensors"):
        launch_fused_gated_rmsnorm_mxfp8(h, g, w, q, sf)

    # Exact in-place normed_out is hidden passes aliasing validation (fails only on CPU device check).
    with pytest.raises(ValueError, match="requires CUDA tensors"):
        launch_fused_gated_rmsnorm_mxfp8(h, g, w, q, sf, normed_out=h)

    # m == 0 early return succeeds without GPU launch.
    launch_fused_gated_rmsnorm_mxfp8(
        torch.empty((0, nh, hd), dtype=torch.bfloat16),
        torch.empty((0, nh, hd), dtype=torch.bfloat16),
        w,
        torch.empty((0, total_k), dtype=torch.float8_e4m3fn),
        torch.empty((0, 4), dtype=torch.uint8),
        normed_out=torch.empty((0, total_k), dtype=torch.bfloat16),
        scale_rows_out=torch.empty((0, 4), dtype=torch.uint8),
    )

    with pytest.raises(ValueError, match="must not have neg"):
        launch_fused_gated_rmsnorm_mxfp8(torch._neg_view(h), g, w, q, sf)

    # Partial overlap between normed_out and hidden is rejected!
    big = torch.randn((m + 2, total_k), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="must not alias input buffer hidden"):
        launch_fused_gated_rmsnorm_mxfp8(
            big[:m],
            g.view(m, total_k),
            w,
            q,
            sf,
            normed_out=big[1 : m + 1],
            head_dim=hd,
        )
    # Aliasing normed_out with gate is rejected!
    with pytest.raises(ValueError, match="must not alias input buffer gate"):
        launch_fused_gated_rmsnorm_mxfp8(h, g, w, q, sf, normed_out=g)
    # Aliasing q_out with scale_out is rejected!
    raw = torch.empty((1024,), dtype=torch.uint8)
    with pytest.raises(ValueError, match="must not alias"):
        launch_fused_gated_rmsnorm_mxfp8(
            h, g, w, raw[: m * total_k].view(m, total_k), raw[:512].view(128, 4)
        )
    # Aliasing scale_rows_out with scale_out is rejected!
    with pytest.raises(ValueError, match="must not alias"):
        launch_fused_gated_rmsnorm_mxfp8(h, g, w, q, sf, scale_rows_out=sf[:m, :4])

    # Misaligned 3D gate row stride and head stride are both rejected!
    raw_g3d_row = torch.randn((m, nh, hd + 2), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="gate row byte stride"):
        launch_fused_gated_rmsnorm_mxfp8(h, raw_g3d_row[:, :, :hd], w, q, sf)
    raw_g3d_head = torch.randn((m, nh, hd + 4), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="gate head byte stride"):
        launch_fused_gated_rmsnorm_mxfp8(h, raw_g3d_head[:, :, :hd], w, q, sf)

    # Non-unit innermost gate stride is rejected!
    with pytest.raises(ValueError, match="innermost stride must be 1"):
        launch_fused_gated_rmsnorm_mxfp8(
            h, torch.randn((m, hd, nh), dtype=torch.bfloat16).transpose(1, 2), w, q, sf
        )

    # Misaligned swizzled scale_out is rejected!
    raw_sf = torch.empty((512 + 4,), dtype=torch.uint8)
    off = 4 if (raw_sf.data_ptr() % 16) == 0 else 0
    with pytest.raises(ValueError, match="16-byte aligned"):
        launch_fused_gated_rmsnorm_mxfp8(
            h, g, w, q, raw_sf[off : off + 512].view(128, 4)
        )

    # Invalid live_rows dtype / shape / negative eps / negative min_amax rejected!
    with pytest.raises(ValueError, match="live_rows must be int32 or int64"):
        launch_fused_gated_rmsnorm_mxfp8(
            h, g, w, q, sf, live_rows=torch.tensor([2], dtype=torch.int16)
        )
    with pytest.raises(ValueError, match="1-element tensor"):
        launch_fused_gated_rmsnorm_mxfp8(
            h, g, w, q, sf, live_rows=torch.tensor([2, 3], dtype=torch.int32)
        )
    with pytest.raises(ValueError, match="eps must be >= 0"):
        launch_fused_gated_rmsnorm_mxfp8(h, g, w, q, sf, eps=-1e-6)
    with pytest.raises(ValueError, match="min_amax must be >= 0"):
        launch_fused_gated_rmsnorm_mxfp8(h, g, w, q, sf, min_amax=-1e-4)
    with pytest.raises(TypeError, match="compiled must be a bundle"):
        launch_fused_gated_rmsnorm_mxfp8(h, g, w, q, sf, compiled="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="scale_rows_out must have shape"):
        launch_fused_gated_rmsnorm_mxfp8(
            h, g, w, q, sf, scale_rows_out=sr[:, :2].contiguous()
        )

    # P2-01: Flattened [H*D] per-head weight inferred cleanly from num_heads or 3D gate.
    h2d = torch.randn((m, total_k), dtype=torch.bfloat16)
    g2d = torch.randn((m, total_k), dtype=torch.bfloat16)
    w_flat = torch.ones((total_k,), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="requires CUDA tensors"):
        launch_fused_gated_rmsnorm_mxfp8(h2d, g2d, w_flat, q, sf, num_heads=nh)
    with pytest.raises(ValueError, match="requires CUDA tensors"):
        launch_fused_gated_rmsnorm_mxfp8(h2d, g, w_flat, q, sf)

    # P2-02: Zero-length weights raise controlled ValueError, never ZeroDivisionError.
    with pytest.raises(ValueError, match="head_dim must be one of"):
        launch_fused_gated_rmsnorm_mxfp8(
            h2d, g2d, torch.empty((0,), dtype=torch.bfloat16), q, sf
        )
    with pytest.raises(ValueError, match="head_dim must be one of"):
        launch_fused_gated_rmsnorm_mxfp8(
            h2d, g2d, torch.empty((nh, 0), dtype=torch.bfloat16), q, sf
        )

    # P2-03: Strict int/bool validation on 3D & 2D paths and constructor/compile/launch.
    with pytest.raises(ValueError, match="num_heads must be a positive int"):
        launch_fused_gated_rmsnorm_mxfp8(h, g, w, q, sf, num_heads=2.9)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="head_dim must be a positive int"):
        launch_fused_gated_rmsnorm_mxfp8(h, g, w, q, sf, head_dim=64.9)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="num_heads must be a positive int"):
        launch_fused_gated_rmsnorm_mxfp8(h, g, w, q, sf, num_heads=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="norm_before_gate must be a bool"):
        launch_fused_gated_rmsnorm_mxfp8(h, g, w, q, sf, norm_before_gate="False")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="use_pdl must be a bool"):
        FusedGatedRmsNormMxfp8Kernel(
            max_m=4,
            num_heads=nh,
            head_dim=hd,
            use_pdl="False",  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="round_normalized must be a bool"):
        compile_fused_gated_rmsnorm_mxfp8(
            max_m=4,
            num_heads=nh,
            head_dim=hd,
            round_normalized="True",  # type: ignore[arg-type]
            device_ordinal=0,
        )

    # P2-04: Physically disjoint output in strided-gate row gap passes aliasing (fails only on CPU device check),
    # while true overlap with an accessed gate row is rejected!
    gap_storage = torch.empty((2, 192), dtype=torch.bfloat16)
    g_strided_gap = gap_storage[:, :64]  # row 0: [0,128), row 1: [384,512)
    q_in_gap = gap_storage[0, 64:128].view(torch.uint8).reshape(2, 64)  # [128, 256)
    h_gap = torch.randn((2, 1, 64), dtype=torch.bfloat16)
    sf_gap = torch.empty((128, 4), dtype=torch.uint8)
    with pytest.raises(ValueError, match="requires CUDA tensors"):
        launch_fused_gated_rmsnorm_mxfp8(h_gap, g_strided_gap, w, q_in_gap, sf_gap)
    q_true_overlap = gap_storage[0, :64].view(torch.uint8).reshape(2, 64)  # [0, 128)
    with pytest.raises(ValueError, match="must not alias input buffer gate"):
        launch_fused_gated_rmsnorm_mxfp8(
            h_gap, g_strided_gap, w, q_true_overlap, sf_gap
        )


def test_no_b12x_moe_import_and_positive_pdl_guard_ordering():
    """Verify zero b12x.moe imports and positive-guard transitive PDL wait/barrier/launch ordering."""
    mod_path = Path(inspect.getsourcefile(FusedGatedRmsNormMxfp8Kernel))  # type: ignore[arg-type]
    src = mod_path.read_text(encoding="utf-8")
    tree = ast.parse(src)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("b12x.moe"), (
                    f"Forbidden cross-group import {alias.name}"
                )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("b12x.moe"), (
                f"Forbidden cross-group import from {mod}"
            )

    kernel_cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "FusedGatedRmsNormMxfp8Kernel"
    )
    methods = {n.name: n for n in kernel_cls.body if isinstance(n, ast.FunctionDef)}
    kernel_fn = methods["kernel"]

    def _call_name(call: ast.Call) -> str:
        if isinstance(call.func, ast.Name):
            return call.func.id
        if isinstance(call.func, ast.Attribute):
            return call.func.attr
        return ""

    # Confirm zero early `return` statements inside kernel().
    assert not any(isinstance(n, ast.Return) for n in ast.walk(kernel_fn))

    # Transitive global-access detection across helper methods.
    direct_global: dict[str, bool] = {}
    self_callees: dict[str, set[str]] = {}
    for name, fn in methods.items():
        touches = False
        callees: set[str] = set()
        for node in ast.walk(fn):
            if isinstance(node, ast.Call):
                cname = _call_name(node)
                if cname.startswith(("ld_global_", "st_global_")):
                    touches = True
                if (
                    isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "self"
                    and node.func.attr in methods
                ):
                    callees.add(node.func.attr)
        direct_global[name] = touches
        self_callees[name] = callees

    helper_touches_global = dict(direct_global)
    changed = True
    while changed:
        changed = False
        for name, callees in self_callees.items():
            if not helper_touches_global[name] and any(
                helper_touches_global[c] for c in callees
            ):
                helper_touches_global[name] = True
                changed = True

    wait_lines: list[int] = []
    launch_lines: list[int] = []
    global_access_lines: list[int] = []
    for node in ast.walk(kernel_fn):
        if isinstance(node, ast.Call):
            cname = _call_name(node)
            if cname == "griddepcontrol_wait":
                wait_lines.append(node.lineno)
            elif cname == "griddepcontrol_launch_dependents":
                launch_lines.append(node.lineno)
            elif cname.startswith(("ld_global_", "st_global_")):
                global_access_lines.append(node.lineno)
            elif (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "self"
                and helper_touches_global.get(node.func.attr, False)
            ):
                global_access_lines.append(node.lineno)

    def _is_positive_use_pdl_guard(test_node: ast.expr) -> bool:
        if (
            isinstance(test_node, ast.Call)
            and _call_name(test_node) == "const_expr"
            and len(test_node.args) == 1
        ):
            arg = test_node.args[0]
            return (
                isinstance(arg, ast.Attribute)
                and isinstance(arg.value, ast.Name)
                and arg.value.id == "self"
                and arg.attr == "use_pdl"
            )
        return False

    assert len(wait_lines) == 1
    assert len(launch_lines) == 1
    assert helper_touches_global["_store_linear_tile_scales"]
    assert global_access_lines

    first_stmt = kernel_fn.body[0]
    assert isinstance(first_stmt, ast.If) and _is_positive_use_pdl_guard(
        first_stmt.test
    )
    assert not first_stmt.orelse
    assert [
        _call_name(n)
        for stmt in first_stmt.body
        for n in ast.walk(stmt)
        if isinstance(n, ast.Call)
    ] == ["griddepcontrol_wait"]

    last_stmt = kernel_fn.body[-1]
    assert isinstance(last_stmt, ast.If) and _is_positive_use_pdl_guard(last_stmt.test)
    assert not last_stmt.orelse
    last_calls = [
        (_call_name(n), n.lineno)
        for stmt in last_stmt.body
        for n in ast.walk(stmt)
        if isinstance(n, ast.Call)
    ]
    sync_lines = [ln for name, ln in last_calls if name == "sync_threads"]
    trig_lines = [
        ln for name, ln in last_calls if name == "griddepcontrol_launch_dependents"
    ]
    assert len(sync_lines) == 1 and len(trig_lines) == 1
    assert wait_lines[0] < min(global_access_lines)
    assert max(global_access_lines) < sync_lines[0] < trig_lines[0] == launch_lines[0]


def test_cache_registration_and_unresolved_deferred_guard_cpu():
    registered = [entries for entries, _, _, _ in _cache_containers()]
    assert any(entries is _KERNEL_CACHE for entries in registered)
    assert any(entries is _EXEC_CACHE for entries in registered)
    assert _CACHE_LOCK is not None

    dummy_key = ProgramKey("cute", "fused_gated_rmsnorm_mxfp8_dummy_guard", "deadbeef")
    deferred = DeferredCuTeKernel(dummy_key, ("dummy",))
    assert _is_unresolved_deferred_kernel(deferred)
    assert not _is_unresolved_deferred_kernel(object())


@pytest.mark.skipif(
    torch.cuda.is_available() and not _has_sm120(),
    reason="Requires CPU-only offline SM120 environment or Blackwell SM120 GPU",
)
def test_offline_sm120_compile_cache_reuse_planning_and_retention():
    """Verify offline SM120 compilation across D=64..512, warm planning, exec reuse, and retention."""
    clear_fused_gated_rmsnorm_mxfp8_cache()

    with retain_compiled_programs() as retained_cold:
        b1 = compile_fused_gated_rmsnorm_mxfp8(
            max_m=1,
            num_heads=32,
            head_dim=128,
            gate_activation="silu",
            norm_before_gate=True,
            per_head_weight=False,
            weight_dtype="bfloat16",
            round_normalized=False,
            scale_layout="swizzled_128x4",
            emit_normed=False,
            emit_scale_rows=False,
            has_live_rows=False,
            fast_math=False,
            use_pdl=True,
            device_ordinal=0,
        )
    keys = program_keys(b1)
    assert len(keys) >= 1
    assert keys[0] in program_keys(tuple(retained_cold.owners.values()))

    with pytest.raises((AttributeError, TypeError)):
        b1.max_m = 64  # type: ignore[misc]

    # Warm bundle hit retains carrier and hits under kernel_resolution_guard.
    with retain_compiled_programs() as retained_warm:
        with kernel_resolution_guard("warm_bundle_hit"):
            b1_again = compile_fused_gated_rmsnorm_mxfp8(
                max_m=1, num_heads=32, head_dim=128, device_ordinal=0
            )
    assert b1_again is b1
    assert keys[0] in program_keys(tuple(retained_warm.owners.values()))

    # Distinct max_m=2 sharing grid_ctas=128 hits _EXEC_CACHE without cold compile!
    with retain_compiled_programs() as retained_exec:
        with kernel_resolution_guard("warm_exec_hit"):
            b2 = compile_fused_gated_rmsnorm_mxfp8(
                max_m=2, num_heads=32, head_dim=128, device_ordinal=0
            )
    assert b2.max_m == 2
    assert b2._kernels[0] is b1._kernels[0]
    assert keys[0] in program_keys(tuple(retained_exec.owners.values()))

    # Warm plan_compilations() WITHOUT retention observes keys on both warm bundle & exec hits!
    with plan_compilations() as planned_bundle_hit:
        b_plan1 = compile_fused_gated_rmsnorm_mxfp8(
            max_m=1, num_heads=32, head_dim=128, device_ordinal=0
        )
    assert b_plan1 is b1
    assert keys[0] in planned_bundle_hit

    with plan_compilations() as planned_exec_hit:
        b_plan3 = compile_fused_gated_rmsnorm_mxfp8(
            max_m=3, num_heads=32, head_dim=128, device_ordinal=0
        )
    assert b_plan3.max_m == 3
    assert b_plan3._kernels[0] is b1._kernels[0]
    assert keys[0] in planned_exec_hit

    # Bound check still rejects m > b2.max_m!
    h3 = torch.randn((3, 32, 128), dtype=torch.bfloat16)
    g3 = torch.randn((3, 32, 128), dtype=torch.bfloat16)
    w3 = torch.ones((128,), dtype=torch.bfloat16)
    q3 = torch.empty((3, 4096), dtype=torch.float8_e4m3fn)
    sf3 = torch.empty((128, 128), dtype=torch.uint8)
    with pytest.raises(ValueError, match="exceeds compiled max_m=2"):
        launch_fused_gated_rmsnorm_mxfp8(h3, g3, w3, q3, sf3, compiled=b2)

    # Dynamic grid_x means max_m=129 and max_m=4096 also hit _EXEC_CACHE without cold compile!
    with retain_compiled_programs() as retained_large:
        with kernel_resolution_guard("warm_dynamic_grid_hit"):
            b129 = compile_fused_gated_rmsnorm_mxfp8(
                max_m=129, num_heads=32, head_dim=128, device_ordinal=0
            )
            b4096 = compile_fused_gated_rmsnorm_mxfp8(
                max_m=4096, num_heads=32, head_dim=128, device_ordinal=0
            )
    assert b129._kernels[0] is b1._kernels[0]
    assert b4096._kernels[0] is b1._kernels[0]
    assert keys[0] in program_keys(tuple(retained_large.owners.values()))

    # A genuinely cold specialization (gate_activation="sigmoid") is rejected under kernel_resolution_guard.
    with kernel_resolution_guard("cold_specialization_miss"):
        with pytest.raises(KernelResolutionFrozenError):
            compile_fused_gated_rmsnorm_mxfp8(
                max_m=129,
                num_heads=32,
                head_dim=128,
                gate_activation="sigmoid",
                device_ordinal=0,
            )

    # Offline SM120 compile coverage across D=64 (odd H), D=256, D=512 (nbg=False, fp32 weight, live_rows i64).
    for kwargs in (
        dict(
            max_m=16,
            num_heads=3,
            head_dim=64,
            gate_activation="sigmoid",
            norm_before_gate=True,
            per_head_weight=True,
            weight_dtype="float32",
            round_normalized=True,
            scale_layout="linear",
            emit_normed=True,
            emit_scale_rows=True,
            has_live_rows=True,
            live_rows_i64=False,
            fast_math=True,
            use_pdl=False,
        ),
        dict(
            max_m=16,
            num_heads=16,
            head_dim=256,
            gate_activation="silu",
            norm_before_gate=False,
            per_head_weight=True,
            weight_dtype="bfloat16",
            round_normalized=False,
            scale_layout="swizzled_128x4",
            emit_normed=False,
            emit_scale_rows=False,
            has_live_rows=False,
            live_rows_i64=False,
            fast_math=False,
            use_pdl=True,
        ),
        dict(
            max_m=16,
            num_heads=65,
            head_dim=64,
            gate_activation="silu",
            norm_before_gate=True,
            per_head_weight=False,
            weight_dtype="bfloat16",
            round_normalized=False,
            scale_layout="swizzled_128x4",
            emit_normed=False,
            emit_scale_rows=True,
            has_live_rows=True,
            live_rows_i64=False,
            fast_math=False,
            use_pdl=True,
        ),
        dict(
            max_m=32,
            num_heads=8,
            head_dim=512,
            gate_activation="silu",
            norm_before_gate=False,
            per_head_weight=False,
            weight_dtype="bfloat16",
            round_normalized=False,
            scale_layout="swizzled_128x4",
            emit_normed=True,
            emit_scale_rows=True,
            has_live_rows=True,
            live_rows_i64=True,
            fast_math=False,
            use_pdl=True,
        ),
    ):
        b = compile_fused_gated_rmsnorm_mxfp8(device_ordinal=0, **kwargs)
        assert len(program_keys(b)) >= 1


# ---------------------------------------------------------------------------
# SM120 GPU Parity, Edge Cases, live_rows, In-Place, PDL, and Graph Tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_sm120(), reason="Requires Blackwell SM120 GPU")
@pytest.mark.parametrize(
    (
        "nh",
        "hd",
        "m",
        "act",
        "nbg",
        "per_head_w",
        "w_dtype",
        "round_norm",
        "layout",
    ),
    [
        (1, 64, 1, "silu", True, False, torch.bfloat16, False, "swizzled_128x4"),
        (3, 64, 31, "sigmoid", True, True, torch.float32, True, "swizzled_128x4"),
        (5, 64, 17, "silu", False, False, torch.bfloat16, False, "linear"),
        (63, 64, 4, "silu", True, False, torch.bfloat16, False, "swizzled_128x4"),
        (65, 64, 4, "sigmoid", False, True, torch.float32, False, "swizzled_128x4"),
        (32, 128, 32, "silu", True, False, torch.bfloat16, False, "swizzled_128x4"),
        (48, 128, 127, "silu", True, True, torch.float32, True, "swizzled_128x4"),
        (64, 128, 128, "sigmoid", True, False, torch.bfloat16, False, "swizzled_128x4"),
        (16, 256, 129, "silu", False, False, torch.bfloat16, True, "swizzled_128x4"),
        (8, 512, 16, "silu", False, False, torch.bfloat16, False, "swizzled_128x4"),
        (8, 512, 7, "sigmoid", True, True, torch.float32, False, "linear"),
        (64, 512, 2, "silu", True, False, torch.bfloat16, False, "swizzled_128x4"),
    ],
)
def test_gpu_parity_all_head_dims_modes_and_layouts(
    nh: int,
    hd: int,
    m: int,
    act: str,
    nbg: bool,
    per_head_w: bool,
    w_dtype: torch.dtype,
    round_norm: bool,
    layout: str,
):
    """Comprehensive parity across D=64..512, odd H, K=4032..32768, M=1..129, both orders & weights."""
    from b12x._lib.quant.mxfp8_rows import quantize_mxfp8_rows_cute

    device = _current_cuda_device()
    total_k = nh * hd
    groups_k = total_k // 32
    gen = _make_cuda_gen(device, 1000 + nh * 17 + hd * 3 + m)

    h = torch.randn((m, nh, hd), dtype=torch.bfloat16, device=device, generator=gen)
    g = torch.randn((m, nh, hd), dtype=torch.bfloat16, device=device, generator=gen)
    w_shape = (nh, hd) if per_head_w else (hd,)
    w = (
        torch.randn(w_shape, dtype=torch.float32, device=device, generator=gen) * 0.5
        + 1.0
    ).to(w_dtype)
    woff = 0.25 if round_norm else 0.0

    ref_norm, ref_q, ref_sf, ref_sr = _ref_fused_gated_rmsnorm_mxfp8(
        h,
        g,
        w,
        num_heads=nh,
        head_dim=hd,
        eps=1e-6,
        weight_offset=woff,
        gate_activation=act,
        norm_before_gate=nbg,
        round_normalized=round_norm,
        scale_layout=layout,
    )

    norm_out = torch.empty((m, total_k), dtype=torch.bfloat16, device=device)
    q_out = torch.full((m, total_k), 0x7F, dtype=torch.uint8, device=device).view(
        torch.float8_e4m3fn
    )
    sf_shape = fused_gated_rmsnorm_mxfp8_scale_shape(m, nh, hd, scale_layout=layout)
    sf_out = torch.full(sf_shape, 0x33, dtype=torch.uint8, device=device)
    sr_out = torch.full((m, groups_k), 0x44, dtype=torch.uint8, device=device)

    launch_fused_gated_rmsnorm_mxfp8(
        h,
        g,
        w,
        q_out,
        sf_out,
        normed_out=norm_out,
        scale_rows_out=sr_out,
        eps=1e-6,
        weight_offset=woff,
        gate_activation=act,
        norm_before_gate=nbg,
        round_normalized=round_norm,
        scale_layout=layout,
        fast_math=False,
        use_pdl=True,
    )

    # 1. Exact byte-for-byte parity vs b12x quantize_mxfp8_rows_cute on kernel's own BF16 norm_out.
    q_staged = torch.empty_like(q_out)
    sr_staged = torch.empty_like(sr_out)
    sf_staged_shape = fused_gated_rmsnorm_mxfp8_scale_shape(
        m, nh, hd, scale_layout="swizzled_128x4"
    )
    sf_staged = torch.full(sf_staged_shape, 0x22, dtype=torch.uint8, device=device)
    quantize_mxfp8_rows_cute(norm_out, q_staged, sr_staged, sf_staged.reshape(-1))
    torch.cuda.synchronize()

    assert torch.equal(sr_out, sr_staged)
    assert torch.equal(q_out.view(torch.uint8), q_staged.view(torch.uint8))
    if layout == "swizzled_128x4":
        assert torch.equal(sf_out, _swizzle_mxfp8_scales_128x4(sr_staged))
        sf_lin_full = _unswizzle_mxfp8_scales_128x4(sf_out, m=m, total_k=total_k)
        sf_staged_live = _unswizzle_mxfp8_scales_128x4(sf_staged, m=m, total_k=total_k)[
            :m, :groups_k
        ]
        assert torch.equal(sf_lin_full[:m, :groups_k], sf_staged_live)
        rows_pad = align_up(m, 128)
        if m < rows_pad:
            assert torch.all(sf_lin_full[m:] == 0x7F)
        if groups_k < sf_lin_full.shape[1]:
            assert torch.all(sf_lin_full[:, groups_k:] == 0x7F)
    else:
        assert torch.equal(sf_out, sr_staged)

    # 2. Numerical parity vs independent FP64 PyTorch reference.
    torch.testing.assert_close(norm_out.float(), ref_norm.float(), rtol=2e-2, atol=2e-2)
    dq_got = _dequant_mxfp8(q_out, sf_out, m=m, total_k=total_k, scale_layout=layout)
    dq_ref = _dequant_mxfp8(ref_q, ref_sf, m=m, total_k=total_k, scale_layout=layout)
    cos = float(
        F.cosine_similarity(dq_got.reshape(1, -1), dq_ref.reshape(1, -1)).item()
    )
    assert cos >= 0.9999


@pytest.mark.skipif(not _has_sm120(), reason="Requires Blackwell SM120 GPU")
def test_gpu_inplace_and_normed_omission_invariance_and_strided_gates():
    """Verify normed_out=None, out-of-place, in-place normed_out is hidden, and 2D/3D strided gates."""
    device = _current_cuda_device()
    m, nh, hd = 13, 16, 128
    total_k = nh * hd
    gen = _make_cuda_gen(device, 3030)

    h_orig = torch.randn(
        (m, nh, hd), dtype=torch.bfloat16, device=device, generator=gen
    )
    # Build a non-contiguous 3D gate slice with extra padded columns per head & per row.
    qkvz_3d = torch.randn(
        (m, nh, hd + 32), dtype=torch.bfloat16, device=device, generator=gen
    )
    g_3d_strided = qkvz_3d[:, :, 16 : 16 + hd]
    assert not g_3d_strided.is_contiguous()
    # Also build a 2D strided slice from a fused [m, 3*total_k] buffer.
    qkvz_2d = torch.randn(
        (m, 3 * total_k), dtype=torch.bfloat16, device=device, generator=gen
    )
    g_2d_strided = qkvz_2d[:, total_k : 2 * total_k]
    assert not g_2d_strided.is_contiguous()

    w = torch.randn((hd,), dtype=torch.bfloat16, device=device, generator=gen)
    sf_shape = fused_gated_rmsnorm_mxfp8_scale_shape(m, nh, hd)

    # 1. Out-of-place vs omitted normed_out vs exact in-place normed_out is hidden (with 3D strided gate).
    norm_oop = torch.empty((m, nh, hd), dtype=torch.bfloat16, device=device)
    q_oop = torch.empty((m, total_k), dtype=torch.float8_e4m3fn, device=device)
    sf_oop = torch.full(sf_shape, 0x33, dtype=torch.uint8, device=device)
    launch_fused_gated_rmsnorm_mxfp8(
        h_orig, g_3d_strided, w, q_oop, sf_oop, normed_out=norm_oop
    )

    q_none = torch.empty_like(q_oop)
    sf_none = torch.full(sf_shape, 0x33, dtype=torch.uint8, device=device)
    launch_fused_gated_rmsnorm_mxfp8(h_orig, g_3d_strided, w, q_none, sf_none)

    h_inplace = h_orig.clone()
    q_inp = torch.empty_like(q_oop)
    sf_inp = torch.full(sf_shape, 0x33, dtype=torch.uint8, device=device)
    launch_fused_gated_rmsnorm_mxfp8(
        h_inplace, g_3d_strided, w, q_inp, sf_inp, normed_out=h_inplace
    )
    torch.cuda.synchronize()

    assert torch.equal(q_oop.view(torch.uint8), q_none.view(torch.uint8))
    assert torch.equal(sf_oop, sf_none)
    assert torch.equal(q_oop.view(torch.uint8), q_inp.view(torch.uint8))
    assert torch.equal(sf_oop, sf_inp)
    assert torch.equal(norm_oop.view(torch.uint16), h_inplace.view(torch.uint16))

    # Independent bitwise parity of 3D strided gate against its contiguous copy!
    norm_3d_ctg = torch.empty_like(norm_oop)
    q_3d_ctg = torch.empty_like(q_oop)
    sf_3d_ctg = torch.empty_like(sf_oop)
    launch_fused_gated_rmsnorm_mxfp8(
        h_orig,
        g_3d_strided.contiguous(),
        w,
        q_3d_ctg,
        sf_3d_ctg,
        normed_out=norm_3d_ctg,
    )
    torch.cuda.synchronize()
    assert torch.equal(norm_oop.view(torch.uint16), norm_3d_ctg.view(torch.uint16))
    assert torch.equal(q_oop.view(torch.uint8), q_3d_ctg.view(torch.uint8))
    assert torch.equal(sf_oop, sf_3d_ctg)

    # 2. 2D strided gate matches contiguous copy bitwise!
    q_2d_str = torch.empty_like(q_oop)
    sf_2d_str = torch.empty_like(sf_oop)
    q_2d_ctg = torch.empty_like(q_oop)
    sf_2d_ctg = torch.empty_like(sf_oop)
    launch_fused_gated_rmsnorm_mxfp8(
        h_orig.view(m, total_k), g_2d_strided, w, q_2d_str, sf_2d_str, head_dim=hd
    )
    launch_fused_gated_rmsnorm_mxfp8(
        h_orig.view(m, total_k),
        g_2d_strided.contiguous(),
        w,
        q_2d_ctg,
        sf_2d_ctg,
        head_dim=hd,
    )
    torch.cuda.synchronize()
    assert torch.equal(q_2d_str.view(torch.uint8), q_2d_ctg.view(torch.uint8))
    assert torch.equal(sf_2d_str, sf_2d_ctg)


@pytest.mark.skipif(not _has_sm120(), reason="Requires Blackwell SM120 GPU")
@pytest.mark.parametrize(
    ("live_dtype", "live_val"),
    [
        (torch.int32, -(1 << 31)),
        (torch.int32, -1),
        (torch.int32, 0),
        (torch.int32, 1),
        (torch.int32, 7),
        (torch.int32, 8),
        (torch.int32, 9),
        (torch.int32, (1 << 31) - 1),
        (torch.int64, -(1 << 63)),
        (torch.int64, -(1 << 32) + 1),
        (torch.int64, -1),
        (torch.int64, 0),
        (torch.int64, 1),
        (torch.int64, 8),
        (torch.int64, (1 << 32) + 1),
        (torch.int64, (1 << 63) - 1),
    ],
)
def test_gpu_live_rows_signed_bounds_dead_nan_bypass_and_min_amax_override(
    live_dtype: torch.dtype, live_val: int
):
    """Verify dead rows bypass NaN/Inf inputs, override min_amax, zero in-place hidden, and emit 0x7F."""
    device = _current_cuda_device()
    m, nh, hd = 8, 4, 128
    total_k = nh * hd
    groups_k = total_k // 32
    gen = _make_cuda_gen(device, (4040 + (live_val + 5) * 13) & 0x7FFFFFFF)

    h = torch.randn((m, nh, hd), dtype=torch.bfloat16, device=device, generator=gen)
    g = torch.randn((m, nh, hd), dtype=torch.bfloat16, device=device, generator=gen)
    w = torch.ones((hd,), dtype=torch.bfloat16, device=device)

    # Plant NaN and Inf in every row >= max(0, live_val) to prove dead rows NEVER read hidden/gate!
    live_clamped = max(0, min(m, live_val))
    if live_clamped < m:
        h[live_clamped:, 0, 0] = float("nan")
        h[live_clamped:, 1, 0] = float("inf")
        g[live_clamped:, 0, 0] = float("-inf")

    live_t = torch.tensor([live_val], dtype=live_dtype, device=device)
    h_inp = h.clone()
    q_out = torch.full((m, total_k), 0x7F, dtype=torch.uint8, device=device).view(
        torch.float8_e4m3fn
    )
    sf_out = torch.full(
        fused_gated_rmsnorm_mxfp8_scale_shape(m, nh, hd),
        0x33,
        dtype=torch.uint8,
        device=device,
    )
    sr_out = torch.full((m, groups_k), 0x44, dtype=torch.uint8, device=device)

    launch_fused_gated_rmsnorm_mxfp8(
        h_inp,
        g,
        w,
        q_out,
        sf_out,
        normed_out=h_inp,
        scale_rows_out=sr_out,
        live_rows=live_t,
        min_amax=1e-4,  # Dead rows MUST still emit 0x7F, overriding min_amax!
    )
    torch.cuda.synchronize()

    sf_lin = _unswizzle_mxfp8_scales_128x4(sf_out, m=m, total_k=total_k)
    if live_clamped < m:
        assert torch.all(h_inp[live_clamped:].view(torch.uint16) == 0)
        assert torch.all(q_out[live_clamped:].view(torch.uint8) == 0)
        assert torch.all(sr_out[live_clamped:] == 0x7F)
        assert torch.all(sf_lin[live_clamped:m, :groups_k] == 0x7F)
    assert torch.all(sf_lin[m:] == 0x7F)

    if live_clamped > 0:
        ref_norm, ref_q, _, ref_sr = _ref_fused_gated_rmsnorm_mxfp8(
            h[:live_clamped],
            g[:live_clamped],
            w,
            num_heads=nh,
            head_dim=hd,
            min_amax=1e-4,
        )
        torch.testing.assert_close(
            h_inp[:live_clamped].reshape(live_clamped, total_k).float(),
            ref_norm.float(),
            rtol=2e-2,
            atol=2e-2,
        )
        assert torch.equal(sr_out[:live_clamped], ref_sr)
        assert torch.equal(
            q_out[:live_clamped].view(torch.uint8), ref_q.view(torch.uint8)
        )


@pytest.mark.skipif(not _has_sm120(), reason="Requires Blackwell SM120 GPU")
def test_gpu_exact_round_normalized_and_weight_cross_matrix():
    """Exact raw BF16 discrimination of round_normalized, norm_before_gate, shared/per-head BF16/FP32 weights, and weight_offset."""
    device = _current_cuda_device()
    m, nh, hd = 2, 2, 64
    total_k = nh * hd

    # 1. Discriminating vector for round_normalized=False (0.3203125) vs True (0.322265625).
    h_disc = torch.tensor(
        [1.0, 2.0] * (total_k // 2), dtype=torch.bfloat16, device=device
    ).view(1, nh, hd)
    g_zero = torch.zeros((1, nh, hd), dtype=torch.bfloat16, device=device)
    w_disc = torch.full((hd,), 1.015625, dtype=torch.bfloat16, device=device)

    for rn, expected_val in ((False, 0.3203125), (True, 0.322265625)):
        n_out = torch.empty((1, total_k), dtype=torch.bfloat16, device=device)
        q_out = torch.empty((1, total_k), dtype=torch.float8_e4m3fn, device=device)
        sf_out = torch.empty((128, 4), dtype=torch.uint8, device=device)
        launch_fused_gated_rmsnorm_mxfp8(
            h_disc,
            g_zero,
            w_disc,
            q_out,
            sf_out,
            normed_out=n_out,
            eps=0.0,
            gate_activation="sigmoid",
            norm_before_gate=True,
            round_normalized=rn,
        )
        torch.cuda.synchronize()
        exp_bits = int(
            torch.tensor([expected_val], dtype=torch.bfloat16).view(torch.uint16).item()
        )
        got_bits = int(n_out[0, 0].view(torch.uint16).item())
        assert got_bits == exp_bits, (
            f"round_normalized={rn}: got {n_out[0, 0].float().item()} (0x{got_bits:04x}) "
            f"!= expected {expected_val} (0x{exp_bits:04x})"
        )

    # 2. All 4 weight combos (shared/per-head x BF16/FP32) + flattened [H*D] + weight_offset + both nbg orders.
    h_pat = (
        torch.tensor([1.0, 2.0] * (total_k // 2), dtype=torch.bfloat16, device=device)
        .repeat(m, 1)
        .view(m, nh, hd)
    )
    g_pat = torch.zeros((m, nh, hd), dtype=torch.bfloat16, device=device)
    for per_head in (False, True):
        for w_dtype in (torch.bfloat16, torch.float32):
            for nbg in (True, False):
                w = (
                    torch.linspace(
                        0.5, 1.5, total_k, dtype=torch.float32, device=device
                    )
                    .to(w_dtype)
                    .view(nh, hd)
                    if per_head
                    else torch.linspace(
                        0.5, 1.5, hd, dtype=torch.float32, device=device
                    ).to(w_dtype)
                )
                ref_n, ref_q, ref_sf, _ = _ref_fused_gated_rmsnorm_mxfp8(
                    h_pat,
                    g_pat,
                    w,
                    num_heads=nh,
                    head_dim=hd,
                    eps=0.0,
                    weight_offset=0.5,
                    gate_activation="sigmoid",
                    norm_before_gate=nbg,
                    round_normalized=False,
                )
                n_out = torch.empty((m, total_k), dtype=torch.bfloat16, device=device)
                q_out = torch.empty(
                    (m, total_k), dtype=torch.float8_e4m3fn, device=device
                )
                sf_out = torch.empty((128, 4), dtype=torch.uint8, device=device)
                if per_head:
                    launch_fused_gated_rmsnorm_mxfp8(
                        h_pat.view(m, total_k),
                        g_pat.view(m, total_k),
                        w.reshape(total_k),
                        q_out,
                        sf_out,
                        normed_out=n_out,
                        num_heads=nh,
                        eps=0.0,
                        weight_offset=0.5,
                        gate_activation="sigmoid",
                        norm_before_gate=nbg,
                    )
                else:
                    launch_fused_gated_rmsnorm_mxfp8(
                        h_pat,
                        g_pat,
                        w,
                        q_out,
                        sf_out,
                        normed_out=n_out,
                        eps=0.0,
                        weight_offset=0.5,
                        gate_activation="sigmoid",
                        norm_before_gate=nbg,
                    )
                torch.cuda.synchronize()
                assert torch.equal(n_out.view(torch.uint16), ref_n.view(torch.uint16))
                assert torch.equal(q_out.view(torch.uint8), ref_q.view(torch.uint8))
                assert torch.equal(sf_out, ref_sf)


@pytest.mark.skipif(not _has_sm120(), reason="Requires Blackwell SM120 GPU")
def test_gpu_deterministic_bf16_subnormals_signed_inf_and_finite_f32_overflow():
    """Verify exact raw BF16 2^-126, min subnormal 2^-133 (0x0001), +Inf, -Inf, and finite-FP32->BF16 overflow."""
    from b12x._lib.quant.mxfp8_rows import quantize_mxfp8_rows_cute

    device = _current_cuda_device()
    nh, hd = 1, 64
    h = torch.ones((1, nh, hd), dtype=torch.bfloat16, device=device)
    g_zero = torch.zeros((1, nh, hd), dtype=torch.bfloat16, device=device)
    g_sat = torch.full((1, nh, hd), 20.0, dtype=torch.bfloat16, device=device)

    cases = [
        ("2^-126", g_zero, 2.0**-125, 0x0080, 1),
        ("min_bf16_subnormal_2^-133", g_zero, 2.0**-132, 0x0001, 1),
        ("+Inf", g_zero, float("inf"), 0x7F80, 255),
        ("-Inf", g_zero, float("-inf"), 0xFF80, 255),
        ("finite_f32_to_bf16_overflow", g_sat, 3.402e38, 0x7F80, 255),
    ]
    for label, g_in, w_val, expected_bf16_bits, expected_sb in cases:
        w = torch.full((hd,), w_val, dtype=torch.float32, device=device)
        n_out = torch.empty((1, hd), dtype=torch.bfloat16, device=device)
        q_fused = torch.empty((1, hd), dtype=torch.float8_e4m3fn, device=device)
        sf_fused = torch.full((128, 4), 0x22, dtype=torch.uint8, device=device)
        sr_fused = torch.empty((1, 2), dtype=torch.uint8, device=device)
        launch_fused_gated_rmsnorm_mxfp8(
            h,
            g_in,
            w,
            q_fused,
            sf_fused,
            normed_out=n_out,
            scale_rows_out=sr_fused,
            eps=0.0,
            gate_activation="sigmoid",
            norm_before_gate=True,
        )
        q_base = torch.empty_like(q_fused)
        sr_base = torch.empty_like(sr_fused)
        sf_base = torch.full((128, 4), 0x22, dtype=torch.uint8, device=device)
        quantize_mxfp8_rows_cute(n_out, q_base, sr_base, sf_base.reshape(-1))
        torch.cuda.synchronize()

        got_bits = int(n_out[0, 0].view(torch.uint16).item())
        assert got_bits == expected_bf16_bits, (
            f"{label}: BF16 bits 0x{got_bits:04x} != 0x{expected_bf16_bits:04x}"
        )
        assert int(sr_fused[0, 0].item()) == expected_sb == int(sr_base[0, 0].item())
        assert torch.equal(q_fused.view(torch.uint8), q_base.view(torch.uint8))
        assert torch.equal(sf_fused, _swizzle_mxfp8_scales_128x4(sr_base))


@pytest.mark.skipif(not _has_sm120(), reason="Requires Blackwell SM120 GPU")
def test_gpu_live_rows_odd_head_partial_pass_linear_2byte_guard():
    """Verify dead-row 2-byte linear scale & scale_rows_out stores on H=65 D=64 partial pass with guard bytes."""
    device = _current_cuda_device()
    m, nh, hd = 4, 65, 64
    total_k = nh * hd
    groups_k = total_k // 32
    gen = _make_cuda_gen(device, 4545)

    h = torch.randn((m, nh, hd), dtype=torch.bfloat16, device=device, generator=gen)
    g = torch.randn((m, nh, hd), dtype=torch.bfloat16, device=device, generator=gen)
    w = torch.ones((hd,), dtype=torch.bfloat16, device=device)
    live_t = torch.tensor([2], dtype=torch.int32, device=device)

    sf_backing = torch.full((m * groups_k + 8,), 0xA5, dtype=torch.uint8, device=device)
    sr_backing = torch.full((m * groups_k + 8,), 0xA5, dtype=torch.uint8, device=device)
    sf_off = 2 if (sf_backing.data_ptr() % 4) == 0 else 0
    sr_off = 2 if (sr_backing.data_ptr() % 4) == 0 else 0
    sf_lin = sf_backing[sf_off : sf_off + m * groups_k].view(m, groups_k)
    sr_lin = sr_backing[sr_off : sr_off + m * groups_k].view(m, groups_k)
    assert (sf_lin.data_ptr() % 2) == 0 and (sf_lin.data_ptr() % 4) == 2

    q_out = torch.full((m, total_k), 0x7F, dtype=torch.uint8, device=device).view(
        torch.float8_e4m3fn
    )
    launch_fused_gated_rmsnorm_mxfp8(
        h,
        g,
        w,
        q_out,
        sf_lin,
        scale_rows_out=sr_lin,
        live_rows=live_t,
        scale_layout="linear",
        min_amax=1e-4,
    )
    torch.cuda.synchronize()

    assert torch.all(sf_backing[:sf_off] == 0xA5)
    assert torch.all(sf_backing[sf_off + m * groups_k :] == 0xA5)
    assert torch.all(sr_backing[:sr_off] == 0xA5)
    assert torch.all(sr_backing[sr_off + m * groups_k :] == 0xA5)
    assert torch.all(q_out[2:].view(torch.uint8) == 0)
    assert torch.all(sf_lin[2:] == 0x7F)
    assert torch.all(sr_lin[2:] == 0x7F)
    assert torch.equal(sf_lin[:2], sr_lin[:2])


@pytest.mark.skipif(not _has_sm120(), reason="Requires Blackwell SM120 GPU")
@pytest.mark.parametrize("norm_before_gate", [True, False])
@pytest.mark.parametrize("min_amax", [0.0, 1e-4])
def test_gpu_exceptional_blocks_eps0_zero_head_mixed_nan_inf_and_staged_parity(
    norm_before_gate: bool, min_amax: float
):
    """Verify eps=0 zero-head, mixed NaN+finite, all-NaN (incl. 2^-150 floor), and +/-Inf vs quantize_mxfp8_rows_cute."""
    from b12x._lib.quant.mxfp8_rows import quantize_mxfp8_rows_cute

    device = _current_cuda_device()
    m, nh, hd = 5, 2, 64
    total_k = nh * hd
    groups_k = total_k // 32

    h = torch.ones((m, nh, hd), dtype=torch.bfloat16, device=device)
    g = torch.ones((m, nh, hd), dtype=torch.bfloat16, device=device)
    w = torch.ones((hd,), dtype=torch.bfloat16, device=device)

    h[0].zero_()
    g[1].fill_(32.0)
    g[1, 0, 5] = float("nan")
    g[2, 0, :32] = float("nan")
    g[3, 0, 0] = float("inf")
    g[4, 0, 0] = float("-inf")

    norm_out = torch.empty((m, total_k), dtype=torch.bfloat16, device=device)
    q_fused = torch.empty((m, total_k), dtype=torch.float8_e4m3fn, device=device)
    sf_shape = fused_gated_rmsnorm_mxfp8_scale_shape(m, nh, hd)
    sf_fused = torch.full(sf_shape, 0x22, dtype=torch.uint8, device=device)
    sr_fused = torch.empty((m, groups_k), dtype=torch.uint8, device=device)

    launch_fused_gated_rmsnorm_mxfp8(
        h,
        g,
        w,
        q_fused,
        sf_fused,
        normed_out=norm_out,
        scale_rows_out=sr_fused,
        eps=0.0,
        min_amax=min_amax,
        gate_activation="silu",
        norm_before_gate=norm_before_gate,
    )

    q_base = torch.empty_like(q_fused)
    sf_base = torch.full(sf_shape, 0x22, dtype=torch.uint8, device=device)
    sr_base = torch.empty_like(sr_fused)
    quantize_mxfp8_rows_cute(
        norm_out, q_base, sr_base, sf_base.reshape(-1), min_amax=min_amax
    )
    torch.cuda.synchronize()

    assert torch.equal(sr_fused, sr_base)
    assert torch.equal(sf_fused, _swizzle_mxfp8_scales_128x4(sr_base))
    sf_base_live = _unswizzle_mxfp8_scales_128x4(sf_base, m=m, total_k=total_k)[
        :m, :groups_k
    ]
    assert torch.equal(sf_base_live, sr_base)
    assert torch.equal(q_fused.view(torch.uint8), q_base.view(torch.uint8))

    assert torch.all(norm_out[0].view(torch.uint16) == 0)
    assert torch.all(q_fused[0].view(torch.uint8) == 0)
    expected_zero_sb = 0x7F if min_amax == 0.0 else _mxfp8_rows_ue8m0_cpu(min_amax)
    assert torch.all(sr_fused[0] == expected_zero_sb)

    if norm_before_gate:
        assert torch.isnan(norm_out[1, 5])
        assert torch.isnan(q_fused[1, 5].float())
        assert int(sr_fused[1, 0].item()) == _mxfp8_rows_ue8m0_cpu(32.0)
        assert torch.isposinf(norm_out[3, 0])
        assert int(sr_fused[3, 0].item()) == 255
    assert torch.isnan(q_fused[2, :32].float()).all()
    expected_nan_sb = 0 if min_amax == 0.0 else _mxfp8_rows_ue8m0_cpu(min_amax)
    assert int(sr_fused[2, 0].item()) == expected_nan_sb
    assert torch.isnan(norm_out[4, 0])
    assert torch.isnan(q_fused[4, 0].float())

    if norm_before_gate and min_amax == 0.0:
        h_nan = torch.full(
            (1, 1, hd), float("nan"), dtype=torch.bfloat16, device=device
        )
        g_one = torch.ones((1, 1, hd), dtype=torch.bfloat16, device=device)
        q_n = torch.empty((1, hd), dtype=torch.float8_e4m3fn, device=device)
        sf_n = torch.empty((1, 2), dtype=torch.uint8, device=device)
        launch_fused_gated_rmsnorm_mxfp8(
            h_nan,
            g_one,
            w,
            q_n,
            sf_n,
            eps=0.0,
            min_amax=2.0**-150,
            scale_layout="linear",
        )
        torch.cuda.synchronize()
        assert torch.all(sf_n == 0)


@pytest.mark.skipif(not _has_sm120(), reason="Requires Blackwell SM120 GPU")
def test_gpu_ue8m0_fp32_ulp_boundaries_via_min_amax():
    """Verify exact FP32 ULP thresholds on device via min_amax on zero heads."""
    from b12x._lib.quant.mxfp8_rows import quantize_mxfp8_rows_cute

    device = _current_cuda_device()
    m, nh, hd = 1, 1, 64
    h = torch.zeros((m, nh, hd), dtype=torch.bfloat16, device=device)
    g = torch.zeros((m, nh, hd), dtype=torch.bfloat16, device=device)
    w = torch.ones((hd,), dtype=torch.bfloat16, device=device)
    norm_zero = torch.zeros((m, hd), dtype=torch.bfloat16, device=device)
    q_fused = torch.empty((m, hd), dtype=torch.float8_e4m3fn, device=device)
    q_base = torch.empty_like(q_fused)
    sf_fused = torch.empty((m, 2), dtype=torch.uint8, device=device)
    sr_base = torch.empty((m, 2), dtype=torch.uint8, device=device)
    sf_base = torch.empty((128, 4), dtype=torch.uint8, device=device)

    probe_bits = [0x00000000, 0x00000001, 0x00010000, 0x00800000, _f32_to_bits(1e-4)]
    for k in (-126, -10, 0, 1, 10):
        base = _f32_to_bits(448.0 * (2.0**k))
        probe_bits.extend([base - 1, base, base + 1])

    for bits in probe_bits:
        val = _bits_to_f32(bits)
        expected_sb = _mxfp8_rows_ue8m0_cpu(val)
        launch_fused_gated_rmsnorm_mxfp8(
            h,
            g,
            w,
            q_fused,
            sf_fused,
            eps=0.0,
            min_amax=val,
            scale_layout="linear",
        )
        torch.cuda.synchronize()
        got = int(sf_fused[0, 0].item())
        assert got == expected_sb, (
            f"bits=0x{bits:08x}: fused={got} expected={expected_sb}"
        )
        if val in (0.0, _bits_to_f32(_f32_to_bits(1e-4))):
            staged_floor = 0.0 if val == 0.0 else 1e-4
            quantize_mxfp8_rows_cute(
                norm_zero, q_base, sr_base, sf_base.reshape(-1), min_amax=staged_floor
            )
            torch.cuda.synchronize()
            assert got == int(sr_base[0, 0].item())


@pytest.mark.skipif(not _has_sm120(), reason="Requires Blackwell SM120 GPU")
@pytest.mark.parametrize("act", FUSED_GATED_RMSNORM_MXFP8_GATE_ACTIVATIONS)
def test_gpu_fast_math_true_parity(act: str):
    """Verify fast_math=True runs accurately and preserves NaN on SM120."""
    device = _current_cuda_device()
    m, nh, hd = 16, 16, 128
    total_k = nh * hd
    gen = _make_cuda_gen(device, 5151 + (act == "sigmoid"))
    h = torch.randn((m, nh, hd), dtype=torch.bfloat16, device=device, generator=gen)
    g = torch.randn((m, nh, hd), dtype=torch.bfloat16, device=device, generator=gen)
    g[0, 0, 3] = float("nan")
    w = torch.ones((hd,), dtype=torch.bfloat16, device=device)

    norm_out = torch.empty((m, total_k), dtype=torch.bfloat16, device=device)
    q_out = torch.empty((m, total_k), dtype=torch.float8_e4m3fn, device=device)
    sf_out = torch.empty(
        fused_gated_rmsnorm_mxfp8_scale_shape(m, nh, hd),
        dtype=torch.uint8,
        device=device,
    )
    launch_fused_gated_rmsnorm_mxfp8(
        h, g, w, q_out, sf_out, normed_out=norm_out, gate_activation=act, fast_math=True
    )
    torch.cuda.synchronize()

    assert torch.isnan(norm_out[0, 3])
    assert torch.isnan(q_out[0, 3].float())
    assert torch.isfinite(norm_out[1:]).all()

    _, ref_q, ref_sf, _ = _ref_fused_gated_rmsnorm_mxfp8(
        h[1:], g[1:], w, num_heads=nh, head_dim=hd, gate_activation=act
    )
    dq_got = _dequant_mxfp8(
        q_out[1:],
        _unswizzle_mxfp8_scales_128x4(sf_out, m=m, total_k=total_k)[
            1:m, : total_k // 32
        ],
        m=m - 1,
        total_k=total_k,
        scale_layout="linear",
    )
    dq_ref = _dequant_mxfp8(
        ref_q, ref_sf, m=m - 1, total_k=total_k, scale_layout="swizzled_128x4"
    )
    cos = float(
        F.cosine_similarity(dq_got.reshape(1, -1), dq_ref.reshape(1, -1)).item()
    )
    assert cos >= 0.9995


@pytest.mark.skipif(not _has_sm120(), reason="Requires Blackwell SM120 GPU")
def test_gpu_grid_stride_m4097_and_6d_canonical_scale():
    """Verify grid-stride loop (rows 0:9 and 4096:4097) + odd-H K-padding + 6D canonical scale view."""
    device = _current_cuda_device()
    m, nh, hd = 4097, 3, 64  # total_k=192 (groups_k=6 -> padK!) + M > 4096 grid-stride
    total_k = nh * hd
    groups_k = total_k // 32
    gen = _make_cuda_gen(device, 6060)

    h = torch.randn((m, nh, hd), dtype=torch.bfloat16, device=device, generator=gen)
    g = torch.randn((m, nh, hd), dtype=torch.bfloat16, device=device, generator=gen)
    w = torch.ones((hd,), dtype=torch.bfloat16, device=device)

    q_out = torch.empty((m, total_k), dtype=torch.float8_e4m3fn, device=device)
    row_tiles = align_up(m, 128) // 128
    k_tiles = (groups_k + 3) // 4
    sf_6d = torch.full(
        (1, row_tiles, k_tiles, 32, 4, 4), 0x11, dtype=torch.uint8, device=device
    )

    launch_fused_gated_rmsnorm_mxfp8(h, g, w, q_out, sf_6d)
    torch.cuda.synchronize()

    sf_lin = _unswizzle_mxfp8_scales_128x4(sf_6d, m=m, total_k=total_k)
    for row_slice in (slice(0, 9), slice(4096, m)):
        _, ref_q, _, ref_sr = _ref_fused_gated_rmsnorm_mxfp8(
            h[row_slice],
            g[row_slice],
            w,
            num_heads=nh,
            head_dim=hd,
            scale_layout="linear",
        )
        assert torch.equal(sf_lin[row_slice, :groups_k], ref_sr)
        assert torch.equal(q_out[row_slice].view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.all(sf_lin[m:] == 0x7F)
    assert torch.all(sf_lin[:, groups_k:] == 0x7F)


@pytest.mark.skipif(not _has_sm120(), reason="Requires Blackwell SM120 GPU")
def test_gpu_pdl_chain_cuda_graph_live_rows_reuse_and_deferred_capture_guards():
    import cutlass.cute as cute
    from cutlass import BFloat16, Int32, Int64
    from b12x._lib.intrinsics.memory import ld_global_v4_u32, st_global_v4_u32
    from b12x._lib.utils.device import current_cuda_stream
    from b12x._lib.utils.pointers import make_ptr

    device = _current_cuda_device()
    m, nh, hd = 16, 32, 128
    total_k = nh * hd
    gen = _make_cuda_gen(device, 7070)

    src_h = torch.randn((m, nh, hd), dtype=torch.bfloat16, device=device, generator=gen)
    gate = torch.randn((m, nh, hd), dtype=torch.bfloat16, device=device, generator=gen)
    weight = torch.ones((hd,), dtype=torch.bfloat16, device=device)
    sf_shape = fused_gated_rmsnorm_mxfp8_scale_shape(m, nh, hd)

    class _EarlyReleaseCopyProducer:
        def __init__(self, n_vec4: int):
            self.n_vec4 = int(n_vec4)

        @cute.jit
        def __call__(self, src_p, dst_p, stream):
            self.kernel(src_p, dst_p).launch(
                grid=((self.n_vec4 + 255) // 256, 1, 1),
                block=(256, 1, 1),
                stream=stream,
                use_pdl=True,
            )

        @cute.kernel
        def kernel(self, src_p, dst_p):
            cute.arch.griddepcontrol_wait()
            tid, _, _ = cute.arch.thread_idx()
            bid, _, _ = cute.arch.block_idx()
            idx = bid * Int32(256) + tid
            cute.arch.griddepcontrol_launch_dependents()
            if idx < Int32(self.n_vec4):
                off = Int64(idx) * Int64(16)
                v0, v1, v2, v3 = ld_global_v4_u32(src_p.toint() + off)
                st_global_v4_u32(dst_p.toint() + off, v0, v1, v2, v3)

    n_vec4 = (m * total_k) // 8
    prod = _EarlyReleaseCopyProducer(n_vec4)
    p_bf16 = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
    with torch.cuda.device(device.index):
        prod_compiled = cute.compile(prod, p_bf16, p_bf16, current_cuda_stream())

    # 1. Serialized use_pdl=False vs real PDL producer->consumer chain.
    h_pdl = torch.full_like(src_h, -99.0)
    q_off = torch.empty((m, total_k), dtype=torch.float8_e4m3fn, device=device)
    sf_off = torch.empty(sf_shape, dtype=torch.uint8, device=device)
    q_on = torch.empty_like(q_off)
    sf_on = torch.empty_like(sf_off)

    launch_fused_gated_rmsnorm_mxfp8(src_h, gate, weight, q_off, sf_off, use_pdl=False)
    bundle = compile_fused_gated_rmsnorm_mxfp8(
        max_m=m,
        num_heads=nh,
        head_dim=hd,
        use_pdl=True,
        device_ordinal=device.index,
    )
    assert len(program_keys(bundle)) >= 1
    with torch.cuda.device(device.index):
        prod_compiled(
            make_ptr(
                BFloat16,
                int(src_h.data_ptr()),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                BFloat16,
                int(h_pdl.data_ptr()),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            current_cuda_stream(),
        )
    launch_fused_gated_rmsnorm_mxfp8(h_pdl, gate, weight, q_on, sf_on, compiled=bundle)
    torch.cuda.synchronize()
    assert torch.equal(q_off.view(torch.uint8), q_on.view(torch.uint8))
    assert torch.equal(sf_off, sf_on)

    # 2. 5-replay CUDA Graph with dynamic device live_rows mutation under kernel_resolution_guard.
    bundle_lr = compile_fused_gated_rmsnorm_mxfp8(
        max_m=m,
        num_heads=nh,
        head_dim=hd,
        has_live_rows=True,
        live_rows_i64=False,
        use_pdl=True,
        device_ordinal=device.index,
    )
    g_h = src_h.clone()
    g_g = gate.clone()
    g_live = torch.tensor([m], dtype=torch.int32, device=device)
    g_q = torch.empty_like(q_off)
    g_sf = torch.empty_like(sf_off)
    u_q = torch.empty_like(q_off)
    u_sf = torch.empty_like(sf_off)

    with kernel_resolution_guard("gated_rmsnorm_mxfp8_graph_replay"):
        launch_fused_gated_rmsnorm_mxfp8(
            g_h, g_g, weight, g_q, g_sf, live_rows=g_live, compiled=bundle_lr
        )
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launch_fused_gated_rmsnorm_mxfp8(
                g_h, g_g, weight, g_q, g_sf, live_rows=g_live, compiled=bundle_lr
            )
        for live_step in (16, 7, 0, 12, 1):
            g_h.copy_(
                torch.randn(
                    (m, nh, hd), dtype=torch.bfloat16, device=device, generator=gen
                )
            )
            g_g.copy_(
                torch.randn(
                    (m, nh, hd), dtype=torch.bfloat16, device=device, generator=gen
                )
            )
            g_live.fill_(live_step)
            g_q.view(torch.uint8).fill_(0x7F)
            g_sf.fill_(0x5A)
            graph.replay()
            launch_fused_gated_rmsnorm_mxfp8(
                g_h, g_g, weight, u_q, u_sf, live_rows=g_live, compiled=bundle_lr
            )
            torch.cuda.synchronize()
            assert torch.equal(g_sf, u_sf)
            assert torch.equal(g_q.view(torch.uint8), u_q.view(torch.uint8))

    # 3. Same-grid exec-cache reuse during capture (m=1 warmed -> m=2 captures cleanly and computes both rows!).
    clear_fused_gated_rmsnorm_mxfp8_cache()
    compile_fused_gated_rmsnorm_mxfp8(
        max_m=1, num_heads=nh, head_dim=hd, use_pdl=True, device_ordinal=device.index
    )
    h2 = torch.empty((2, nh, hd), dtype=torch.bfloat16, device=device)
    g2 = torch.empty((2, nh, hd), dtype=torch.bfloat16, device=device)
    h2[0].fill_(2.0)
    g2[0].fill_(1.5)
    h2[1].fill_(4.0)
    g2[1].fill_(3.5)
    q2 = torch.empty((2, total_k), dtype=torch.float8_e4m3fn, device=device)
    sf2 = torch.empty(
        fused_gated_rmsnorm_mxfp8_scale_shape(2, nh, hd),
        dtype=torch.uint8,
        device=device,
    )
    g_reuse = torch.cuda.CUDAGraph()
    with kernel_resolution_guard("gated_rmsnorm_mxfp8_exec_reuse"):
        with torch.cuda.graph(g_reuse):
            launch_fused_gated_rmsnorm_mxfp8(h2, g2, weight, q2, sf2, use_pdl=True)
    q2.view(torch.uint8).fill_(0x7F)
    sf2.fill_(0x33)
    g_reuse.replay()
    u_q2 = torch.empty_like(q2)
    u_sf2 = torch.empty_like(sf2)
    launch_fused_gated_rmsnorm_mxfp8(h2, g2, weight, u_q2, u_sf2, use_pdl=True)
    torch.cuda.synchronize()
    assert torch.equal(q2.view(torch.uint8), u_q2.view(torch.uint8))
    assert torch.equal(sf2, u_sf2)
    assert not torch.equal(q2[0].view(torch.uint8), q2[1].view(torch.uint8))

    # 4. Real plan_compilations() DeferredCuTeKernel capture contract + real load_programs() materialization.
    clear_fused_gated_rmsnorm_mxfp8_cache()
    with plan_compilations():
        deferred_bundle = compile_fused_gated_rmsnorm_mxfp8(
            max_m=m,
            num_heads=nh,
            head_dim=hd,
            use_pdl=True,
            device_ordinal=device.index,
        )
    assert _is_unresolved_deferred_kernel(deferred_bundle._kernels[0])

    bad_def_graph = torch.cuda.CUDAGraph()
    with pytest.raises(
        RuntimeError, match="cannot lazily resolve a DeferredCuTeKernel"
    ):
        with torch.cuda.graph(bad_def_graph):
            launch_fused_gated_rmsnorm_mxfp8(
                g_h, g_g, weight, g_q, g_sf, compiled=deferred_bundle
            )

    load_programs(deferred_bundle)
    assert not _is_unresolved_deferred_kernel(deferred_bundle._kernels[0])

    d_q = torch.empty_like(g_q)
    d_sf = torch.empty_like(g_sf)
    launch_fused_gated_rmsnorm_mxfp8(
        g_h, g_g, weight, d_q, d_sf, compiled=deferred_bundle
    )
    torch.cuda.synchronize()
    mat_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(mat_graph):
        launch_fused_gated_rmsnorm_mxfp8(
            g_h, g_g, weight, d_q, d_sf, compiled=deferred_bundle
        )
    ref_q_mat = torch.empty_like(d_q)
    ref_sf_mat = torch.empty_like(d_sf)
    launch_fused_gated_rmsnorm_mxfp8(
        g_h, g_g, weight, ref_q_mat, ref_sf_mat, compiled=deferred_bundle
    )
    torch.cuda.synchronize()
    torch.bitwise_not(ref_q_mat.view(torch.uint8), out=d_q.view(torch.uint8))
    torch.bitwise_not(ref_sf_mat, out=d_sf)
    mat_graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(d_q.view(torch.uint8), ref_q_mat.view(torch.uint8))
    assert torch.equal(d_sf, ref_sf_mat)

    # 5. Cold compile rejected during capture.
    clear_fused_gated_rmsnorm_mxfp8_cache()
    bad_graph = torch.cuda.CUDAGraph()
    with pytest.raises(
        RuntimeError, match="cannot cold-compile during CUDA graph capture"
    ):
        with torch.cuda.graph(bad_graph):
            compile_fused_gated_rmsnorm_mxfp8(
                max_m=m,
                num_heads=nh,
                head_dim=hd,
                scale_layout="linear",
                use_pdl=False,
                device_ordinal=device.index,
            )


def test_cpu_dynamic_grid_spec_and_is_supported():
    """Verify dynamic grid_x helper, _EXEC_CACHE sharing across max_m=1..4096, and is_supported()."""
    from unittest.mock import patch

    from b12x._lib.compile_plan import ProgramKey, program_keys
    from b12x.quantization.mxfp8 import _fused_gated_rmsnorm_mxfp8 as mod

    k_swz = FusedGatedRmsNormMxfp8Kernel(
        max_m=4096, num_heads=32, head_dim=128, scale_layout="swizzled_128x4"
    )
    k_lin = FusedGatedRmsNormMxfp8Kernel(
        max_m=4096, num_heads=32, head_dim=128, scale_layout="linear"
    )
    assert k_swz.grid_ctas_for(1) == 128
    assert k_swz.grid_ctas_for(128) == 128
    assert k_swz.grid_ctas_for(5000) == 4096
    assert k_lin.grid_ctas_for(1) == 1
    assert k_lin.grid_ctas_for(16) == 16
    assert k_lin.grid_ctas_for(5000) == 4096

    # is_supported() must reject bool and delegate to default_is_supported().
    assert mod.is_supported(True) is False
    assert mod.is_supported(-1) is False
    assert mod.is_supported(99) is False
    with patch.object(mod, "default_is_supported", return_value=False) as m_sup:
        assert mod.is_supported() is False
        m_sup.assert_called_once_with(device=None)
    with patch.object(mod, "default_is_supported", return_value=True) as m_sup:
        assert mod.is_supported(0) is True
        m_sup.assert_called_once_with(device=torch.device("cuda", 0))

    # Distinct max_m=1 vs max_m=4096 share ONE _EXEC_CACHE compile and omit grid_ctas from spec.
    class _FakeExec:
        __b12x_programs__ = (
            ProgramKey("cute", "fused_gated_rmsnorm_mxfp8_exec_sentinel", "test"),
        )

    captured_specs = []

    def _fake_compile(*args, **kwargs):
        captured_specs.append(kwargs["compile_spec"])
        return _FakeExec()

    clear_fused_gated_rmsnorm_mxfp8_cache()
    try:
        with (
            patch.object(torch.cuda, "is_available", return_value=False),
            patch.object(mod, "b12x_compile", side_effect=_fake_compile),
            patch.object(mod, "_check_blackwell_capability"),
            patch.object(mod, "_forbid_cold_compile_during_capture"),
        ):
            b1 = compile_fused_gated_rmsnorm_mxfp8(
                max_m=1, num_heads=32, head_dim=128, device_ordinal=0
            )
            b4096 = compile_fused_gated_rmsnorm_mxfp8(
                max_m=4096, num_heads=32, head_dim=128, device_ordinal=0
            )
        assert len(captured_specs) == 1
        assert '"grid_ctas"' not in captured_specs[0].json_key
        assert b1.programs[0] is b4096.programs[0]
        assert program_keys(b4096) == _FakeExec.__b12x_programs__
    finally:
        clear_fused_gated_rmsnorm_mxfp8_cache()


def _captured_graph_kernel_grid_dims_x(graph: torch.cuda.CUDAGraph) -> list[int]:
    """Inspect CUDA graph kernel node gridDim.x values via cuda.bindings.driver."""
    import cuda.bindings.driver as cuda

    raw_graph = graph.raw_cuda_graph()
    cu_graph = cuda.CUgraph(raw_graph)
    err, nodes, num_nodes = cuda.cuGraphGetNodes(cu_graph, 0)
    assert err == cuda.CUresult.CUDA_SUCCESS
    if num_nodes == 0:
        return []
    err, nodes, _ = cuda.cuGraphGetNodes(cu_graph, num_nodes)
    assert err == cuda.CUresult.CUDA_SUCCESS
    grids_x: list[int] = []
    for node in nodes:
        err, node_type = cuda.cuGraphNodeGetType(node)
        assert err == cuda.CUresult.CUDA_SUCCESS
        if node_type == cuda.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL:
            err, params = cuda.cuGraphKernelNodeGetParams(node)
            assert err == cuda.CUresult.CUDA_SUCCESS
            grids_x.append(int(params.gridDimX))
    return grids_x


@pytest.mark.skipif(not _has_sm120(), reason="Requires Blackwell SM120 GPU")
@pytest.mark.parametrize(
    "scale_layout,expected_grid_x",
    [
        ("swizzled_128x4", 128),
        ("linear", 1),
    ],
)
def test_gpu_capacity_bundle_max_m_4096_m1_dynamic_grid(
    scale_layout: str, expected_grid_x: int
):
    """Launching m=1 against a max_m=4096 bundle must dispatch dynamic grid_x, not 4096."""
    device = _current_cuda_device()
    m, nh, hd = 1, 32, 128
    total_k = nh * hd
    gen = _make_cuda_gen(device, 9200 + expected_grid_x)

    h = torch.randn((m, nh, hd), dtype=torch.bfloat16, device=device, generator=gen)
    g = torch.randn((m, nh, hd), dtype=torch.bfloat16, device=device, generator=gen)
    w = (
        torch.randn((hd,), dtype=torch.bfloat16, device=device, generator=gen) * 0.2
        + 1.0
    )
    sf_shape = fused_gated_rmsnorm_mxfp8_scale_shape(
        m, nh, hd, scale_layout=scale_layout
    )
    q_out = torch.empty((m, total_k), dtype=torch.float8_e4m3fn, device=device)
    sf_out = torch.full(sf_shape, 0x33, dtype=torch.uint8, device=device)

    bundle = compile_fused_gated_rmsnorm_mxfp8(
        max_m=4096,
        num_heads=nh,
        head_dim=hd,
        scale_layout=scale_layout,
        device_ordinal=device.index,
    )

    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        launch_fused_gated_rmsnorm_mxfp8(
            h, g, w, q_out, sf_out, scale_layout=scale_layout, compiled=bundle
        )
    stream.synchronize()

    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph, stream=stream):
        launch_fused_gated_rmsnorm_mxfp8(
            h, g, w, q_out, sf_out, scale_layout=scale_layout, compiled=bundle
        )

    grids_x = _captured_graph_kernel_grid_dims_x(graph)
    assert grids_x == [expected_grid_x], (
        f"Expected dynamic gridDimX==[{expected_grid_x}] for m=1 on max_m=4096 "
        f"({scale_layout}), got {grids_x}"
    )

    with torch.cuda.stream(stream):
        q_out.view(torch.uint8).fill_(0x7F)
        sf_out.fill_(0x33)
        graph.replay()
    stream.synchronize()

    _, ref_q, ref_sf, _ = _ref_fused_gated_rmsnorm_mxfp8(
        h, g, w, num_heads=nh, head_dim=hd, scale_layout=scale_layout
    )
    assert torch.equal(q_out.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(sf_out, ref_sf)


def test_cpu_launch_forwards_fp64_norm_to_compile(monkeypatch) -> None:
    import b12x.quantization.mxfp8._fused_gated_rmsnorm_mxfp8 as mod

    seen: dict[str, object] = {}

    def _fake_compile(**kwargs):
        seen.update(kwargs)
        raise RuntimeError("sentinel-stop-after-compile")

    monkeypatch.setattr(mod, "_check_blackwell_capability", lambda *_a, **_kw: None)
    monkeypatch.setattr(mod, "compile_fused_gated_rmsnorm_mxfp8", _fake_compile)
    monkeypatch.setattr(mod.torch.cuda, "current_device", lambda: 0)

    if torch.cuda.is_available():
        dev = torch.device("cuda:0")
        h = torch.zeros((2, 2, 64), dtype=torch.bfloat16, device=dev)
        g = torch.zeros((2, 2, 64), dtype=torch.bfloat16, device=dev)
        w = torch.ones((64,), dtype=torch.bfloat16, device=dev)
        q = torch.empty((2, 128), dtype=torch.float8_e4m3fn, device=dev)
        sf = torch.empty((2, 4), dtype=torch.uint8, device=dev)
        with pytest.raises(RuntimeError, match="sentinel-stop-after-compile"):
            launch_fused_gated_rmsnorm_mxfp8(
                h, g, w, q, sf, scale_layout="linear", fp64_norm=True
            )
        assert seen.get("fp64_norm") is True
    else:
        # On CPU-only CI, verify launch_fused_gated_rmsnorm_mxfp8 source forwards fp64_norm=fp64_norm
        # and compile_fused_gated_rmsnorm_mxfp8 accepts and records fp64_norm=True.
        import inspect

        src = inspect.getsource(launch_fused_gated_rmsnorm_mxfp8)
        assert "fp64_norm=fp64_norm" in src
