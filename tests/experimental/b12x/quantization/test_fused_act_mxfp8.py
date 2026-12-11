"""CPU contract, offline SM120 compile, and SM120 GPU parity tests for FusedActMxfp8Kernel."""

from __future__ import annotations

import ast
import inspect
import math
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
from b12x.quantization.mxfp8._fused_act_mxfp8 import (
    FUSED_ACT_MXFP8_ACTIVATIONS,
    FUSED_ACT_MXFP8_MAX_M,
    FusedActMxfp8Kernel,
    _CACHE_LOCK,
    _EXEC_CACHE,
    _KERNEL_CACHE,
    _SWIGLUOAI_DEFAULT_ALPHA,
    _SWIGLUOAI_DEFAULT_BETA,
    _SWIGLUOAI_DEFAULT_LIMIT,
    _is_unresolved_deferred_kernel,
    clear_fused_act_mxfp8_cache,
    compile_fused_act_mxfp8,
    fused_act_mxfp8_input_width,
    fused_act_mxfp8_scale_shape,
    fused_act_mxfp8_supported,
    is_supported,
    launch_fused_act_mxfp8,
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
    scale_swz: torch.Tensor, *, m: int, inter: int
) -> torch.Tensor:
    """Convert swizzled scales back to [rows_pad, k_tiles*4] linear uint8."""
    groups_k = inter // 32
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
    inter: int,
    scale_layout: str,
) -> torch.Tensor:
    groups_k = inter // 32
    vals = q_out.view(torch.float8_e4m3fn).float().reshape(m, groups_k, 32)
    if scale_layout == "swizzled_128x4":
        sf_lin = _unswizzle_mxfp8_scales_128x4(scale_out, m=m, inter=inter)[
            :m, :groups_k
        ]
    else:
        sf_lin = scale_out.view(torch.uint8).reshape(m, groups_k)
    scales = torch.ldexp(
        torch.ones_like(sf_lin, dtype=torch.float32), sf_lin.to(torch.int32) - 127
    )
    return (vals * scales.unsqueeze(-1)).reshape(m, inter)


def _ref_fused_act_mxfp8(
    x: torch.Tensor,
    *,
    activation: str,
    w13_layout: str = "w13",
    scale_layout: str = "swizzled_128x4",
    swiglu_limit: float | None = None,
    swiglu_alpha: float | None = None,
    swiglu_beta: float | None = None,
    min_amax: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """BF16-intermediate activation + block-32 MXFP8 oracle matching quantize_mxfp8_rows_cute."""
    m = x.shape[0]
    if activation in ("silu_and_mul", "gelu_and_mul", "swigluoai"):
        inter = x.shape[1] // 2
        if w13_layout == "w13":
            g = x[:, :inter].float()
            u = x[:, inter:].float()
        else:
            u = x[:, :inter].float()
            g = x[:, inter:].float()
        if activation == "silu_and_mul":
            y = (g * torch.sigmoid(g)) * u
        elif activation == "gelu_and_mul":
            y = F.gelu(g, approximate="tanh") * u
        else:
            lim = (
                _SWIGLUOAI_DEFAULT_LIMIT
                if swiglu_limit is None
                else float(swiglu_limit)
            )
            alpha = (
                _SWIGLUOAI_DEFAULT_ALPHA
                if swiglu_alpha is None
                else float(swiglu_alpha)
            )
            beta = (
                _SWIGLUOAI_DEFAULT_BETA if swiglu_beta is None else float(swiglu_beta)
            )
            gc = torch.where(torch.isnan(g), g, g.clamp(max=lim))
            uc = torch.where(torch.isnan(u), u, u.clamp(min=-lim, max=lim))
            y = (gc * torch.sigmoid(alpha * gc)) * (uc + beta)
    else:
        inter = x.shape[1]
        g = x.float()
        r = torch.where(torch.isnan(g), g, g.clamp(min=0.0))
        y = r * r

    act_bf16 = y.to(torch.bfloat16)
    yf = act_bf16.float()
    groups_k = inter // 32
    blocks = yf.reshape(m, groups_k, 32)
    abs_b = blocks.abs()
    all_nan = torch.isnan(abs_b).all(dim=-1)
    finite_or_zero = torch.where(torch.isnan(abs_b), torch.zeros_like(abs_b), abs_b)
    blk_amax = torch.where(
        all_nan,
        torch.full((m, groups_k), float("nan"), dtype=torch.float32, device=x.device),
        finite_or_zero.amax(dim=-1),
    )
    min_amax_f32 = struct.unpack("f", struct.pack("f", float(min_amax)))[0]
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
    q_out = q_fp8.reshape(m, inter).contiguous()

    scale_out = (
        _swizzle_mxfp8_scales_128x4(scale_lin)
        if scale_layout == "swizzled_128x4"
        else scale_lin
    )
    return act_bf16, q_out, scale_out, scale_lin


# ---------------------------------------------------------------------------
# CPU Contract, True FP32 ULP Oracle, AST, and Offline SM120 Compile Tests
# ---------------------------------------------------------------------------


def test_ue8m0_fp32_ulp_boundaries_cpu():
    """Verify pow2_ceil_ue8m0 contract across true adjacent 32-bit FP32 bit patterns."""
    # Exact special & subnormal bit patterns matching b12x quantize_mxfp8_rows_cute.
    assert _mxfp8_rows_ue8m0_cpu(_bits_to_f32(0x00000000)) == 0x7F
    assert _mxfp8_rows_ue8m0_cpu(_bits_to_f32(0x00000001)) == 0  # min FP32 subnormal
    assert _mxfp8_rows_ue8m0_cpu(_bits_to_f32(0x00010000)) == 1  # 2^-133 (BF16 min sub)
    assert _mxfp8_rows_ue8m0_cpu(_bits_to_f32(0x00800000)) == 1  # 2^-126
    assert _mxfp8_rows_ue8m0_cpu(_bits_to_f32(0x7F800000)) == 255  # +Inf
    assert _mxfp8_rows_ue8m0_cpu(_bits_to_f32(0x7FC00000)) == 0  # qNaN

    # Adjacent FP32 bit patterns around exact normal thresholds 448 * 2^k.
    for k in (-126, -10, 0, 1, 10, 100):
        thresh = 448.0 * (2.0**k)
        base_bits = _f32_to_bits(thresh)
        for delta in (-1, 0, 1):
            bits = base_bits + delta
            val = _bits_to_f32(bits)
            got = _mxfp8_rows_ue8m0_cpu(val)
            exp = _exact_normal_ue8m0_fraction_oracle(val)
            assert got == exp, (
                f"FP32 ULP mismatch at k={k} delta={delta:+d} bits=0x{bits:08x}: "
                f"got={got} expected={exp}"
            )

    # All-NaN block with min_amax=2**-150 narrows to FP32 0.0 and leaves sb=0 (not 0x7F).
    nan_x = torch.full((1, 64), float("nan"), dtype=torch.bfloat16)
    _, _, _, nan_sr = _ref_fused_act_mxfp8(
        nan_x, activation="relu2", scale_layout="linear", min_amax=2.0**-150
    )
    assert torch.all(nan_sr == 0)


def test_supported_width_scale_shape_and_smem_contracts():
    for act in FUSED_ACT_MXFP8_ACTIVATIONS:
        assert fused_act_mxfp8_supported(m=16, intermediate_size=4096, activation=act)
        assert fused_act_mxfp8_supported(
            m=1, intermediate_size=64, activation=act, scale_layout="linear"
        )
        assert fused_act_mxfp8_supported(m=512, intermediate_size=32768, activation=act)
        expected_w = 128 if act != "relu2" else 64
        assert fused_act_mxfp8_input_width(act, 64) == expected_w

    assert not fused_act_mxfp8_supported(m=0, intermediate_size=4096)
    assert not fused_act_mxfp8_supported(m=True, intermediate_size=4096)
    assert not fused_act_mxfp8_supported(
        m=FUSED_ACT_MXFP8_MAX_M + 1, intermediate_size=4096
    )
    assert not fused_act_mxfp8_supported(m=16, intermediate_size=32)
    assert not fused_act_mxfp8_supported(m=16, intermediate_size=96)
    assert not fused_act_mxfp8_supported(m=16, intermediate_size=32832)
    assert not fused_act_mxfp8_supported(
        m=16, intermediate_size=4096, activation="swish"
    )
    assert not fused_act_mxfp8_supported(
        m=16, intermediate_size=4096, activation="silu_and_mul", swiglu_limit=7.0
    )
    assert not fused_act_mxfp8_supported(
        m=16, intermediate_size=4096, activation="swigluoai", swiglu_limit=0.0
    )

    # Scale shapes including I % 128 == 64 (groups_k = 2 -> swizzled cols padded to 4).
    assert fused_act_mxfp8_scale_shape(0, 64) == (0, 4)
    assert fused_act_mxfp8_scale_shape(1, 64) == (128, 4)
    assert fused_act_mxfp8_scale_shape(1, 64, scale_layout="linear") == (1, 2)
    assert fused_act_mxfp8_scale_shape(129, 3072) == (256, 96)
    assert fused_act_mxfp8_scale_shape(129, 6144) == (256, 192)

    for inter in (64, 192, 3072, 6144, 14336, 32768):
        k = FusedActMxfp8Kernel(max_m=128, intermediate_size=inter)
        assert k.smem_bytes() == 0
        assert not hasattr(k, "grid_ctas")

    k_large = FusedActMxfp8Kernel(max_m=10000, intermediate_size=4096)
    assert k_large.max_m == 10000 and k_large.smem_bytes() == 0


def test_host_validation_errors_alignment_aliasing_and_zero_m():
    m, inter = 4, 128
    x = torch.randn((m, 2 * inter), dtype=torch.bfloat16)
    q = torch.empty((m, inter), dtype=torch.float8_e4m3fn)
    sf = torch.empty((128, 4), dtype=torch.uint8)
    act = torch.empty((m, inter), dtype=torch.bfloat16)
    sr = torch.empty((m, 4), dtype=torch.uint8)

    with pytest.raises(ValueError, match="requires CUDA tensors"):
        launch_fused_act_mxfp8(x, q, sf)

    # m == 0 early return succeeds without GPU launch.
    launch_fused_act_mxfp8(
        torch.empty((0, 2 * inter), dtype=torch.bfloat16),
        torch.empty((0, inter), dtype=torch.float8_e4m3fn),
        torch.empty((0, 4), dtype=torch.uint8),
        act_out=torch.empty((0, inter), dtype=torch.bfloat16),
        scale_rows_out=torch.empty((0, 4), dtype=torch.uint8),
    )

    with pytest.raises(ValueError, match="must be contiguous"):
        launch_fused_act_mxfp8(x.transpose(0, 1), q, sf)
    with pytest.raises(ValueError, match="must not have neg"):
        launch_fused_act_mxfp8(torch._neg_view(x), q, sf)
    with pytest.raises(ValueError, match="must not alias"):
        launch_fused_act_mxfp8(x, q, sf, act_out=x.view(-1)[: m * inter].view(m, inter))
    with pytest.raises(ValueError, match="must not alias"):
        raw = torch.empty((1024,), dtype=torch.uint8)
        launch_fused_act_mxfp8(
            x, raw[: m * inter].view(m, inter), raw[:512].view(128, 4)
        )
    with pytest.raises(ValueError, match="must not alias"):
        launch_fused_act_mxfp8(x, q, sf, scale_rows_out=sf[:m, :4])
    with pytest.raises(ValueError, match="16-byte aligned"):
        raw_sf = torch.empty((512 + 4,), dtype=torch.uint8)
        off = 4 if (raw_sf.data_ptr() % 16) == 0 else 0
        launch_fused_act_mxfp8(x, q, raw_sf[off : off + 512].view(128, 4))
    with pytest.raises(ValueError, match="min_amax must be >= 0"):
        launch_fused_act_mxfp8(x, q, sf, min_amax=-1e-4)
    with pytest.raises(ValueError, match="only valid for swigluoai"):
        launch_fused_act_mxfp8(x, q, sf, activation="silu_and_mul", swiglu_limit=7.0)
    with pytest.raises(TypeError, match="compiled must be a bundle"):
        launch_fused_act_mxfp8(x, q, sf, compiled="not_a_bundle")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="act_out must have shape"):
        launch_fused_act_mxfp8(x, q, sf, act_out=act[:, :64].contiguous())
    with pytest.raises(ValueError, match="scale_rows_out must have shape"):
        launch_fused_act_mxfp8(x, q, sf, scale_rows_out=sr[:, :2].contiguous())


def test_no_b12x_moe_import_and_pdl_wait_before_global_access():
    """Verify zero cross-group b12x.moe imports and transitive PDL ordering across helpers."""
    mod_path = Path(inspect.getsourcefile(FusedActMxfp8Kernel))  # type: ignore[arg-type]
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
        if isinstance(n, ast.ClassDef) and n.name == "FusedActMxfp8Kernel"
    )
    methods = {n.name: n for n in kernel_cls.body if isinstance(n, ast.FunctionDef)}
    kernel_fn = methods["kernel"]

    def _call_name(call: ast.Call) -> str:
        if isinstance(call.func, ast.Name):
            return call.func.id
        if isinstance(call.func, ast.Attribute):
            return call.func.attr
        return ""

    # Identify all helper methods in FusedActMxfp8Kernel that touch global memory transitively.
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

    assert len(wait_lines) == 1, f"Expected 1 griddepcontrol_wait, got {wait_lines}"
    assert len(launch_lines) == 1, (
        f"Expected 1 griddepcontrol_launch_dependents, got {launch_lines}"
    )
    assert helper_touches_global["_store_linear_tile_scales"]
    assert global_access_lines, "Expected global memory accesses in kernel"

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

    first_stmt = kernel_fn.body[0]
    assert isinstance(first_stmt, ast.If) and _is_positive_use_pdl_guard(
        first_stmt.test
    )
    assert not first_stmt.orelse
    first_calls = [
        _call_name(n)
        for stmt in first_stmt.body
        for n in ast.walk(stmt)
        if isinstance(n, ast.Call)
    ]
    assert first_calls == ["griddepcontrol_wait"]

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
    assert sync_lines[0] < trig_lines[0]

    assert wait_lines[0] < min(global_access_lines), (
        f"griddepcontrol_wait (L{wait_lines[0]}) must precede all global accesses "
        f"(earliest L{min(global_access_lines)})"
    )
    assert max(global_access_lines) < sync_lines[0] < launch_lines[0], (
        f"sync_threads (L{sync_lines[0]}) and griddepcontrol_launch_dependents (L{launch_lines[0]}) "
        f"must follow all global accesses (latest L{max(global_access_lines)})"
    )


def test_cache_registration_and_unresolved_deferred_guard_cpu():
    registered = [entries for entries, _, _, _ in _cache_containers()]
    assert any(entries is _KERNEL_CACHE for entries in registered)
    assert any(entries is _EXEC_CACHE for entries in registered)
    assert _CACHE_LOCK is not None

    dummy_key = ProgramKey("cute", "fused_act_mxfp8_dummy_guard", "deadbeef")
    deferred = DeferredCuTeKernel(dummy_key, ("dummy",))
    assert _is_unresolved_deferred_kernel(deferred)
    assert not _is_unresolved_deferred_kernel(object())


@pytest.mark.skipif(
    torch.cuda.is_available() and not _has_sm120(),
    reason="Requires CPU-only offline SM120 environment or Blackwell SM120 GPU",
)
def test_offline_sm120_compile_cache_reuse_retention_and_freeze_guard():
    """Verify offline SM120 compilation, warm plan_compilations(), exec-cache reuse, and retention."""
    clear_fused_act_mxfp8_cache()

    with retain_compiled_programs() as retained_cold:
        bundle_m1 = compile_fused_act_mxfp8(
            max_m=1,
            intermediate_size=128,
            activation="silu_and_mul",
            w13_layout="w13",
            scale_layout="swizzled_128x4",
            emit_act=False,
            emit_scale_rows=False,
            fast_math=False,
            use_pdl=True,
            device_ordinal=0,
        )
    keys = program_keys(bundle_m1)
    assert len(keys) >= 1
    assert keys[0] in program_keys(tuple(retained_cold.owners.values()))

    # Frozen bundle rejects mutation.
    with pytest.raises((AttributeError, TypeError)):
        bundle_m1.max_m = 64  # type: ignore[misc]

    # Warm bundle hit retains carrier and hits under kernel_resolution_guard.
    with retain_compiled_programs() as retained_warm:
        with kernel_resolution_guard("warm_bundle_hit"):
            bundle_m1_again = compile_fused_act_mxfp8(
                max_m=1,
                intermediate_size=128,
                activation="silu_and_mul",
                w13_layout="w13",
                scale_layout="swizzled_128x4",
                emit_act=False,
                emit_scale_rows=False,
                fast_math=False,
                use_pdl=True,
                device_ordinal=0,
            )
    assert bundle_m1_again is bundle_m1
    assert keys[0] in program_keys(tuple(retained_warm.owners.values()))

    # Distinct max_m=2 sharing grid_ctas=128 hits _EXEC_CACHE without cold compile!
    with retain_compiled_programs() as retained_exec_hit:
        with kernel_resolution_guard("warm_exec_reuse"):
            bundle_m2 = compile_fused_act_mxfp8(
                max_m=2,
                intermediate_size=128,
                activation="silu_and_mul",
                w13_layout="w13",
                scale_layout="swizzled_128x4",
                emit_act=False,
                emit_scale_rows=False,
                fast_math=False,
                use_pdl=True,
                device_ordinal=0,
            )
    assert bundle_m2.max_m == 2
    assert bundle_m2._kernels[0] is bundle_m1._kernels[0]
    assert keys[0] in program_keys(tuple(retained_exec_hit.owners.values()))

    # Warm plan_compilations() WITHOUT an active retention scope must still observe keys on
    # BOTH a warm _KERNEL_CACHE hit (max_m=1) and a warm _EXEC_CACHE hit (new max_m=3).
    with plan_compilations() as planned_warm_bundle:
        b_plan_hit = compile_fused_act_mxfp8(
            max_m=1,
            intermediate_size=128,
            activation="silu_and_mul",
            w13_layout="w13",
            scale_layout="swizzled_128x4",
            emit_act=False,
            emit_scale_rows=False,
            fast_math=False,
            use_pdl=True,
            device_ordinal=0,
        )
    assert b_plan_hit is bundle_m1
    assert keys[0] in planned_warm_bundle

    with plan_compilations() as planned_warm_exec:
        b_plan_exec = compile_fused_act_mxfp8(
            max_m=3,
            intermediate_size=128,
            activation="silu_and_mul",
            w13_layout="w13",
            scale_layout="swizzled_128x4",
            emit_act=False,
            emit_scale_rows=False,
            fast_math=False,
            use_pdl=True,
            device_ordinal=0,
        )
    assert b_plan_exec.max_m == 3
    assert b_plan_exec._kernels[0] is bundle_m1._kernels[0]
    assert keys[0] in planned_warm_exec

    # Bound check still rejects m > bundle_m2.max_m!
    x3 = torch.randn((3, 256), dtype=torch.bfloat16)
    q3 = torch.empty((3, 128), dtype=torch.float8_e4m3fn)
    sf3 = torch.empty((128, 4), dtype=torch.uint8)
    with pytest.raises(ValueError, match="exceeds compiled max_m=2"):
        launch_fused_act_mxfp8(x3, q3, sf3, compiled=bundle_m2)

    # Dynamic grid_x: max_m=129 and max_m=4096 reuse the EXACT same _EXEC_CACHE executable with zero recompiles!
    with kernel_resolution_guard("dynamic_grid_reuse"):
        bundle_m129 = compile_fused_act_mxfp8(
            max_m=129,
            intermediate_size=128,
            activation="silu_and_mul",
            scale_layout="swizzled_128x4",
            device_ordinal=0,
        )
        bundle_m4096 = compile_fused_act_mxfp8(
            max_m=4096,
            intermediate_size=128,
            activation="silu_and_mul",
            scale_layout="swizzled_128x4",
            device_ordinal=0,
        )
    assert bundle_m129._kernels[0] is bundle_m1._kernels[0]
    assert bundle_m4096._kernels[0] is bundle_m1._kernels[0]

    # A genuinely different static specialization (intermediate_size=256) is rejected under kernel_resolution_guard.
    with kernel_resolution_guard("cold_width_miss"):
        with pytest.raises(KernelResolutionFrozenError):
            compile_fused_act_mxfp8(
                max_m=129,
                intermediate_size=256,
                activation="silu_and_mul",
                scale_layout="swizzled_128x4",
                device_ordinal=0,
            )

    # Exercise remaining activation/layout compile variants offline.
    for kwargs in (
        dict(
            max_m=16,
            intermediate_size=64,
            activation="gelu_and_mul",
            w13_layout="w31",
            scale_layout="linear",
            emit_act=True,
            emit_scale_rows=True,
            fast_math=True,
            use_pdl=False,
        ),
        dict(
            max_m=32,
            intermediate_size=192,
            activation="swigluoai",
            w13_layout="w13",
            scale_layout="swizzled_128x4",
            emit_act=True,
            emit_scale_rows=True,
            fast_math=False,
            use_pdl=True,
        ),
        dict(
            max_m=129,
            intermediate_size=3072,
            activation="relu2",
            w13_layout="w13",
            scale_layout="swizzled_128x4",
            emit_act=False,
            emit_scale_rows=False,
            fast_math=False,
            use_pdl=True,
        ),
    ):
        b = compile_fused_act_mxfp8(device_ordinal=0, **kwargs)
        assert len(program_keys(b)) >= 1


# ---------------------------------------------------------------------------
# SM120 GPU Parity, Edge Cases, Boundary, PDL, and CUDA Graph Tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_sm120(), reason="Requires Blackwell SM120 GPU")
@pytest.mark.parametrize(
    ("activation", "w13_layout", "scale_layout", "m", "inter"),
    [
        ("silu_and_mul", "w13", "swizzled_128x4", 1, 64),
        ("silu_and_mul", "w31", "swizzled_128x4", 16, 192),
        ("silu_and_mul", "w13", "linear", 17, 64),
        ("silu_and_mul", "w13", "swizzled_128x4", 129, 3072),
        ("gelu_and_mul", "w13", "swizzled_128x4", 7, 192),
        ("gelu_and_mul", "w31", "linear", 16, 4096),
        ("swigluoai", "w13", "swizzled_128x4", 13, 3072),
        ("swigluoai", "w31", "linear", 5, 192),
        ("relu2", "w13", "swizzled_128x4", 1, 64),
        ("relu2", "w13", "swizzled_128x4", 131, 4096),
        ("relu2", "w13", "linear", 9, 192),
    ],
)
def test_gpu_parity_all_activations_and_layouts(
    activation: str, w13_layout: str, scale_layout: str, m: int, inter: int
):
    device = _current_cuda_device()
    gen = _make_cuda_gen(device, 1000 + m * 31 + inter)
    in_w = fused_act_mxfp8_input_width(activation, inter)

    x = (
        torch.randn((m, in_w), dtype=torch.bfloat16, device=device, generator=gen) * 2.0
    ).to(torch.bfloat16)
    ref_act, ref_q, ref_sf, ref_sr = _ref_fused_act_mxfp8(
        x, activation=activation, w13_layout=w13_layout, scale_layout=scale_layout
    )

    act_out = torch.empty((m, inter), dtype=torch.bfloat16, device=device)
    q_out = torch.empty((m, inter), dtype=torch.float8_e4m3fn, device=device)
    sf_shape = fused_act_mxfp8_scale_shape(m, inter, scale_layout=scale_layout)
    scale_out = torch.full(sf_shape, 0x33, dtype=torch.uint8, device=device)
    scale_rows_out = torch.full(
        (m, inter // 32), 0x44, dtype=torch.uint8, device=device
    )

    launch_fused_act_mxfp8(
        x,
        q_out,
        scale_out,
        act_out=act_out,
        scale_rows_out=scale_rows_out,
        activation=activation,
        w13_layout=w13_layout,
        scale_layout=scale_layout,
        fast_math=False,
        use_pdl=True,
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(act_out.float(), ref_act.float(), rtol=2e-2, atol=2e-2)
    assert torch.equal(scale_rows_out, ref_sr)
    if scale_layout == "swizzled_128x4":
        assert torch.equal(scale_out, ref_sf)
        sf_lin_full = _unswizzle_mxfp8_scales_128x4(scale_out, m=m, inter=inter)
        rows_pad = align_up(m, 128)
        groups_k = inter // 32
        if m < rows_pad:
            assert torch.all(sf_lin_full[m:] == 0x7F)
        if groups_k < sf_lin_full.shape[1]:
            assert torch.all(sf_lin_full[:, groups_k:] == 0x7F)
    else:
        assert torch.equal(scale_out, ref_sf)

    dq_got = _dequant_mxfp8(
        q_out, scale_out, m=m, inter=inter, scale_layout=scale_layout
    )
    dq_ref = _dequant_mxfp8(ref_q, ref_sf, m=m, inter=inter, scale_layout=scale_layout)
    cos = float(
        F.cosine_similarity(dq_got.reshape(1, -1), dq_ref.reshape(1, -1)).item()
    )
    assert cos >= 0.9999
    fp8_match = float(
        (q_out.view(torch.uint8) == ref_q.view(torch.uint8)).float().mean().item()
    )
    assert fp8_match >= 0.995


@pytest.mark.skipif(not _has_sm120(), reason="Requires Blackwell SM120 GPU")
@pytest.mark.parametrize("activation", FUSED_ACT_MXFP8_ACTIVATIONS)
@pytest.mark.parametrize("min_amax", [0.0, 1e-4])
def test_gpu_parity_against_quantize_mxfp8_rows_cute(activation: str, min_amax: float):
    """Bit-exact parity vs b12x quantize_mxfp8_rows_cute including mixed-NaN, 2^-126, and Inf."""
    from b12x._lib.quant.mxfp8_rows import quantize_mxfp8_rows_cute

    device = _current_cuda_device()
    m, inter = 29, 3072
    in_w = fused_act_mxfp8_input_width(activation, inter)
    gen = _make_cuda_gen(
        device,
        2026 + int(min_amax > 0) * 10 + FUSED_ACT_MXFP8_ACTIVATIONS.index(activation),
    )

    x = torch.randn((m, in_w), dtype=torch.bfloat16, device=device, generator=gen)
    # Row 0: all zeros.
    x[0].zero_()
    # Row 1: tiny magnitudes to exercise min_amax floor.
    x[1].mul_(1e-5)
    # Row 2: mixed NaN + 31 finite values of 32.0 (relu2 -> 1 NaN + 31 values of 1024.0, sb=129).
    x[2].fill_(32.0)
    x[2, 0] = float("nan")
    # Row 3: subnormal output 2^-126 under relu2(2^-63) -> sb=1.
    x[3].fill_(2.0**-63)
    # Row 4: +Inf in block 0 -> sb=255.
    x[4].fill_(2.0)
    x[4, 0] = float("inf")
    # Row 5: all-NaN block 0.
    x[5, :32] = float("nan")

    act_out = torch.empty((m, inter), dtype=torch.bfloat16, device=device)
    q_fused = torch.empty((m, inter), dtype=torch.float8_e4m3fn, device=device)
    sf_shape = fused_act_mxfp8_scale_shape(m, inter, scale_layout="swizzled_128x4")
    sf_fused = torch.full(sf_shape, 0x22, dtype=torch.uint8, device=device)
    sr_fused = torch.empty((m, inter // 32), dtype=torch.uint8, device=device)

    launch_fused_act_mxfp8(
        x,
        q_fused,
        sf_fused,
        act_out=act_out,
        scale_rows_out=sr_fused,
        activation=activation,
        min_amax=min_amax,
        use_pdl=True,
    )

    q_base = torch.empty_like(q_fused)
    sf_base = torch.full(sf_shape, 0x22, dtype=torch.uint8, device=device)
    sr_base = torch.empty_like(sr_fused)
    quantize_mxfp8_rows_cute(
        act_out, q_base, sr_base, sf_base.reshape(-1), min_amax=min_amax
    )
    torch.cuda.synchronize()

    # Exact linear scales + exact swizzled scales (fused fills padded rows [29, 128) with 0x7F;
    # quantize_mxfp8_rows_cute writes only live rows [0, 29)).
    assert torch.equal(sr_fused, sr_base)
    assert torch.equal(sf_fused, _swizzle_mxfp8_scales_128x4(sr_base))
    sf_base_live = _unswizzle_mxfp8_scales_128x4(sf_base, m=m, inter=inter)[
        :m, : inter // 32
    ]
    assert torch.equal(sf_base_live, sr_base)
    assert torch.equal(q_fused.view(torch.uint8), q_base.view(torch.uint8))

    if activation == "relu2":
        # Verify mixed NaN + 31x 1024.0 uses sb=129 (NOT 0x7F saturation!).
        assert int(sr_fused[2, 0].item()) == 129
        assert torch.isnan(q_fused[2, 0].float())
        assert float(q_fused[2, 1].float().item()) == 256.0
        if min_amax == 0.0:
            # Verify relu2(2^-63) = 2^-126 -> sb=1.
            assert int(sr_fused[3, 0].item()) == 1
        assert int(sr_fused[4, 0].item()) == 255


@pytest.mark.skipif(not _has_sm120(), reason="Requires Blackwell SM120 GPU")
def test_gpu_ue8m0_fp32_ulp_boundaries_via_min_amax():
    """Verify exact FP32 ULP thresholds on device via min_amax on zero blocks."""
    from b12x._lib.quant.mxfp8_rows import quantize_mxfp8_rows_cute

    device = _current_cuda_device()
    m, inter = 1, 64
    x = torch.zeros((m, inter), dtype=torch.bfloat16, device=device)
    act_zero = torch.zeros((m, inter), dtype=torch.bfloat16, device=device)
    q_fused = torch.empty((m, inter), dtype=torch.float8_e4m3fn, device=device)
    q_base = torch.empty_like(q_fused)
    sf_fused = torch.empty((m, 2), dtype=torch.uint8, device=device)
    sr_base = torch.empty((m, 2), dtype=torch.uint8, device=device)
    sf_base = torch.empty((128, 4), dtype=torch.uint8, device=device)

    probe_bits = [
        0x00000000,
        0x00000001,
        0x00010000,
        0x00800000,
        _f32_to_bits(1e-4),
    ]
    for k in (-10, 0, 1, 10):
        base = _f32_to_bits(448.0 * (2.0**k))
        probe_bits.extend([base - 1, base, base + 1])

    for bits in probe_bits:
        val = _bits_to_f32(bits)
        expected_sb = _mxfp8_rows_ue8m0_cpu(val)
        launch_fused_act_mxfp8(
            x,
            q_fused,
            sf_fused,
            activation="relu2",
            scale_layout="linear",
            min_amax=val,
        )
        torch.cuda.synchronize()
        got = int(sf_fused[0, 0].item())
        assert got == expected_sb, (
            f"bits=0x{bits:08x}: fused={got} expected={expected_sb}"
        )
        # quantize_mxfp8_rows_cute supports only min_amax in (0.0, 1e-4).
        if val in (0.0, _bits_to_f32(_f32_to_bits(1e-4))):
            staged_floor = 0.0 if val == 0.0 else 1e-4
            quantize_mxfp8_rows_cute(
                act_zero, q_base, sr_base, sf_base.reshape(-1), min_amax=staged_floor
            )
            torch.cuda.synchronize()
            assert got == int(sr_base[0, 0].item())


@pytest.mark.skipif(not _has_sm120(), reason="Requires Blackwell SM120 GPU")
def test_gpu_gelu_negative_tail_signed_zero_raw_bits():
    """Verify GELU gate=-10 preserves -0.0 / +0.0 sign bits in BF16 and E4M3."""
    device = _current_cuda_device()
    m, inter = 1, 64
    x = torch.zeros((m, 2 * inter), dtype=torch.bfloat16, device=device)
    x[0, :inter].fill_(-10.0)
    x[0, inter : inter + 32].fill_(1.0)
    x[0, inter + 32 :].fill_(-1.0)

    act_out = torch.empty((m, inter), dtype=torch.bfloat16, device=device)
    q_out = torch.empty((m, inter), dtype=torch.float8_e4m3fn, device=device)
    sf_out = torch.empty((128, 4), dtype=torch.uint8, device=device)

    launch_fused_act_mxfp8(
        x, q_out, sf_out, act_out=act_out, activation="gelu_and_mul", fast_math=False
    )
    torch.cuda.synchronize()

    ref_act = (
        F.gelu(x[:, :inter].float(), approximate="tanh") * x[:, inter:].float()
    ).to(torch.bfloat16)
    got_bf16_bits = act_out.view(torch.uint16)
    ref_bf16_bits = ref_act.view(torch.uint16)
    assert torch.equal(got_bf16_bits, ref_bf16_bits)
    assert torch.all(got_bf16_bits[0, :32] == 0x8000)
    assert torch.all(got_bf16_bits[0, 32:] == 0x0000)
    got_fp8_bits = q_out.view(torch.uint8)
    assert torch.all(got_fp8_bits[0, :32] == 0x80)
    assert torch.all(got_fp8_bits[0, 32:] == 0x00)


@pytest.mark.skipif(not _has_sm120(), reason="Requires Blackwell SM120 GPU")
def test_gpu_exact_bf16_subnormal_and_finite_f32_to_bf16_overflow():
    """Independently verify exact raw BF16 subnormal preservation and finite-FP32->BF16 overflow."""
    device = _current_cuda_device()
    m, inter = 2, 64
    x = torch.zeros((m, 2 * inter), dtype=torch.bfloat16, device=device)
    # Row 0: g = u = 2^-63 -> silu(2^-63) * 2^-63 = 2^-127 (BF16 subnormal 0x0040, NOT flushed to 0).
    x[0].fill_(2.0**-63)
    # Row 1: g = 0x7F7E (3.3762e38), u = 1.0078125 -> y_f32 = 3.4026e38 (finite FP32) -> BF16 +Inf (0x7F80).
    g_near_max = torch.tensor([0x7F7E], dtype=torch.uint16, device=device).view(
        torch.bfloat16
    )
    x[1, :inter].copy_(g_near_max.expand(inter))
    x[1, inter:].fill_(1.0078125)

    act_out = torch.empty((m, inter), dtype=torch.bfloat16, device=device)
    q_out = torch.empty((m, inter), dtype=torch.float8_e4m3fn, device=device)
    sf_out = torch.empty((128, 4), dtype=torch.uint8, device=device)
    sr_out = torch.empty((m, 2), dtype=torch.uint8, device=device)

    launch_fused_act_mxfp8(
        x,
        q_out,
        sf_out,
        act_out=act_out,
        scale_rows_out=sr_out,
        activation="silu_and_mul",
        fast_math=False,
    )
    torch.cuda.synchronize()

    bits = act_out.view(torch.uint16)
    assert torch.all(bits[0] == 0x0040), (
        f"Expected BF16 subnormal 0x0040, got {bits[0, 0].item():#x}"
    )
    assert torch.all(sr_out[0] == 1)
    assert torch.all(bits[1] == 0x7F80), (
        f"Expected BF16 +Inf 0x7F80, got {bits[1, 0].item():#x}"
    )
    assert torch.all(sr_out[1] == 255)


@pytest.mark.skipif(not _has_sm120(), reason="Requires Blackwell SM120 GPU")
@pytest.mark.parametrize("activation", FUSED_ACT_MXFP8_ACTIVATIONS)
def test_gpu_exceptional_blocks_all_activations(activation: str):
    """Deterministic zero, BF16 overflow, +Inf, -Inf, mixed-NaN, and all-NaN across all 4 activations."""
    from b12x._lib.quant.mxfp8_rows import quantize_mxfp8_rows_cute

    device = _current_cuda_device()
    m, inter = 6, 128
    in_w = fused_act_mxfp8_input_width(activation, inter)
    x = torch.zeros((m, in_w), dtype=torch.bfloat16, device=device)

    # Row 0: all zeros.
    # Row 1: large finite magnitudes overflowing BF16 for silu/gelu/relu2; clamped finite for swigluoai.
    x[1].fill_(1e20)
    # Row 2: +Inf in gate lane 0 + large finite companion (32.0) in lanes 1..31.
    x[2].fill_(32.0)
    x[2, 0] = float("inf")
    # Row 3: -Inf in gate lane 0 + finite (1.0) in remaining lanes.
    x[3].fill_(1.0)
    x[3, 0] = float("-inf")
    # Row 4: mixed NaN in lane 5 + finite (32.0) in remaining lanes.
    x[4].fill_(32.0)
    x[4, 5] = float("nan")
    # Row 5: all-NaN block 0, finite in blocks 1..3.
    x[5].fill_(2.0)
    x[5, :32] = float("nan")

    act_out = torch.empty((m, inter), dtype=torch.bfloat16, device=device)
    q_out = torch.empty((m, inter), dtype=torch.float8_e4m3fn, device=device)
    sf_out = torch.full((128, 4), 0x11, dtype=torch.uint8, device=device)
    sr_out = torch.empty((m, 4), dtype=torch.uint8, device=device)

    launch_fused_act_mxfp8(
        x,
        q_out,
        sf_out,
        act_out=act_out,
        scale_rows_out=sr_out,
        activation=activation,
        fast_math=False,
    )

    q_base = torch.empty_like(q_out)
    sr_base = torch.empty_like(sr_out)
    sf_base = torch.full((128, 4), 0x11, dtype=torch.uint8, device=device)
    quantize_mxfp8_rows_cute(act_out, q_base, sr_base, sf_base.reshape(-1))
    torch.cuda.synchronize()

    # Exact parity with staged quantizer on every exceptional block!
    assert torch.equal(sr_out, sr_base)
    assert torch.equal(sf_out, _swizzle_mxfp8_scales_128x4(sr_base))
    assert torch.equal(q_out.view(torch.uint8), q_base.view(torch.uint8))

    # Row 0: zero -> 0x7F scale, zero payload.
    assert torch.all(sr_out[0] == 0x7F)
    assert int(q_out[0].view(torch.uint8).sum().item()) == 0

    # Row 1: BF16 overflow (+Inf, sb=255) for silu/gelu/relu2; clamped finite for swigluoai.
    if activation == "swigluoai":
        assert torch.isfinite(act_out[1]).all()
        assert int(sr_out[1, 0].item()) < 255
    else:
        assert torch.isposinf(act_out[1]).all()
        assert int(sr_out[1, 0].item()) == 255

    # Row 2: +Inf lane 0 -> +Inf (sb=255) for silu/gelu/relu2; clamped finite for swigluoai.
    if activation == "swigluoai":
        assert torch.isfinite(act_out[2, 0])
    else:
        assert torch.isposinf(act_out[2, 0])
        assert int(sr_out[2, 0].item()) == 255

    # Row 3: -Inf lane 0 -> 0.0 for relu2; NaN for gated activations (silu/gelu/swigluoai).
    if activation == "relu2":
        assert float(act_out[3, 0].float().item()) == 0.0
    else:
        assert torch.isnan(act_out[3, 0])
        assert torch.isnan(q_out[3, 0].float())

    # Row 4: mixed NaN + finite -> NaN preserved at lane 5; finite lanes use finite scale.
    assert torch.isnan(act_out[4, 5])
    assert torch.isnan(q_out[4, 5].float())
    assert torch.isfinite(act_out[4, 0])
    assert int(sr_out[4, 0].item()) != 0x7F

    # Row 5: all-NaN block 0 -> NaN payloads and sb=0 matching quantize_mxfp8_rows_cute.
    assert torch.isnan(act_out[5, :32]).all()
    assert torch.isnan(q_out[5, :32].float()).all()
    assert int(sr_out[5, 0].item()) == 0


@pytest.mark.skipif(not _has_sm120(), reason="Requires Blackwell SM120 GPU")
def test_gpu_custom_swigluoai_clamping_params():
    """Verify custom SwiGLU-OAI limit, alpha, beta clamping on GPU."""
    device = _current_cuda_device()
    m, inter = 4, 128
    x = torch.zeros((m, 2 * inter), dtype=torch.bfloat16, device=device)
    x[0, :inter].fill_(12.0)
    x[0, inter:].fill_(9.0)
    x[1, :inter].fill_(-3.0)
    x[1, inter:].fill_(-10.0)
    x[2].fill_(0.5)
    x[3].fill_(-1.5)

    act_out = torch.empty((m, inter), dtype=torch.bfloat16, device=device)
    q_out = torch.empty((m, inter), dtype=torch.float8_e4m3fn, device=device)
    sf_out = torch.full((128, 4), 0x11, dtype=torch.uint8, device=device)

    launch_fused_act_mxfp8(
        x,
        q_out,
        sf_out,
        act_out=act_out,
        activation="swigluoai",
        swiglu_limit=4.0,
        swiglu_alpha=1.5,
        swiglu_beta=0.5,
    )
    torch.cuda.synchronize()

    ref_act, ref_q, ref_sf, _ = _ref_fused_act_mxfp8(
        x,
        activation="swigluoai",
        swiglu_limit=4.0,
        swiglu_alpha=1.5,
        swiglu_beta=0.5,
    )
    torch.testing.assert_close(act_out.float(), ref_act.float(), rtol=2e-2, atol=2e-2)
    assert torch.equal(sf_out, ref_sf)
    assert torch.equal(q_out.view(torch.uint8), ref_q.view(torch.uint8))


@pytest.mark.skipif(not _has_sm120(), reason="Requires Blackwell SM120 GPU")
@pytest.mark.parametrize("activation", ["silu_and_mul", "gelu_and_mul"])
def test_gpu_fast_math_true_parity(activation: str):
    """Verify fast_math=True executes accurately and preserves NaN on SM120."""
    device = _current_cuda_device()
    m, inter = 16, 1024
    gen = _make_cuda_gen(device, 4242 + (activation == "gelu_and_mul"))
    x = torch.randn((m, 2 * inter), dtype=torch.bfloat16, device=device, generator=gen)
    x[0, 3] = float("nan")

    act_out = torch.empty((m, inter), dtype=torch.bfloat16, device=device)
    q_out = torch.empty((m, inter), dtype=torch.float8_e4m3fn, device=device)
    sf_out = torch.empty(
        fused_act_mxfp8_scale_shape(m, inter), dtype=torch.uint8, device=device
    )

    launch_fused_act_mxfp8(
        x, q_out, sf_out, act_out=act_out, activation=activation, fast_math=True
    )
    torch.cuda.synchronize()

    assert torch.isnan(act_out[0, 3])
    assert torch.isnan(q_out[0, 3].float())
    assert torch.isfinite(act_out[1:]).all()

    _, ref_q, ref_sf, _ = _ref_fused_act_mxfp8(x[1:], activation=activation)
    dq_got = _dequant_mxfp8(
        q_out[1:],
        _unswizzle_mxfp8_scales_128x4(sf_out, m=m, inter=inter)[1:m, : inter // 32],
        m=m - 1,
        inter=inter,
        scale_layout="linear",
    )
    dq_ref = _dequant_mxfp8(
        ref_q, ref_sf, m=m - 1, inter=inter, scale_layout="swizzled_128x4"
    )
    cos = float(
        F.cosine_similarity(dq_got.reshape(1, -1), dq_ref.reshape(1, -1)).item()
    )
    assert cos >= 0.9995


@pytest.mark.skipif(not _has_sm120(), reason="Requires Blackwell SM120 GPU")
def test_gpu_grid_stride_m4105_and_6d_canonical_scale():
    """Tests grid-stride loop (0:9 and 4096:4105) + 6D canonical b12x MMA scale view."""
    device = _current_cuda_device()
    m, inter = 4105, 192  # I % 128 == 64 + M > 4096 grid-stride
    gen = _make_cuda_gen(device, 6060)

    x = torch.randn((m, inter), dtype=torch.bfloat16, device=device, generator=gen)
    q_out = torch.empty((m, inter), dtype=torch.float8_e4m3fn, device=device)
    row_tiles = align_up(m, 128) // 128
    k_tiles = (inter // 32 + 3) // 4
    sf_6d = torch.full(
        (1, row_tiles, k_tiles, 32, 4, 4), 0x11, dtype=torch.uint8, device=device
    )

    launch_fused_act_mxfp8(x, q_out, sf_6d, activation="relu2")
    torch.cuda.synchronize()

    sf_lin = _unswizzle_mxfp8_scales_128x4(sf_6d, m=m, inter=inter)
    for row_slice in (slice(0, 9), slice(4096, m)):
        _, ref_q, _, ref_sr = _ref_fused_act_mxfp8(
            x[row_slice], activation="relu2", scale_layout="linear"
        )
        assert torch.equal(sf_lin[row_slice, : inter // 32], ref_sr)
        assert torch.equal(q_out[row_slice].view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.all(sf_lin[m:] == 0x7F)
    assert torch.all(sf_lin[:, inter // 32 :] == 0x7F)


@pytest.mark.skipif(not _has_sm120(), reason="Requires Blackwell SM120 GPU")
def test_gpu_pdl_chain_cuda_graph_and_deferred_capture_guards():
    import cutlass.cute as cute
    from cutlass import BFloat16, Int32, Int64
    from b12x._lib.intrinsics.memory import ld_global_v4_u32, st_global_v4_u32
    from b12x._lib.utils.device import current_cuda_stream
    from b12x._lib.utils.pointers import make_ptr

    device = _current_cuda_device()
    m, inter = 16, 4096
    gen = _make_cuda_gen(device, 7070)

    src_x = torch.randn(
        (m, 2 * inter), dtype=torch.bfloat16, device=device, generator=gen
    )
    sf_shape = fused_act_mxfp8_scale_shape(m, inter)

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

    n_vec4 = (m * 2 * inter) // 8
    prod = _EarlyReleaseCopyProducer(n_vec4)
    p_bf16 = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
    with torch.cuda.device(device.index):
        prod_compiled = cute.compile(prod, p_bf16, p_bf16, current_cuda_stream())

    # 1. Serialized use_pdl=False vs real PDL producer->consumer chain.
    x_pdl = torch.full_like(src_x, -99.0)
    q_off = torch.empty((m, inter), dtype=torch.float8_e4m3fn, device=device)
    sf_off = torch.empty(sf_shape, dtype=torch.uint8, device=device)
    q_on = torch.empty_like(q_off)
    sf_on = torch.empty_like(sf_off)

    launch_fused_act_mxfp8(src_x, q_off, sf_off, use_pdl=False)
    bundle = compile_fused_act_mxfp8(
        max_m=m, intermediate_size=inter, use_pdl=True, device_ordinal=device.index
    )
    assert len(program_keys(bundle)) >= 1
    with torch.cuda.device(device.index):
        prod_compiled(
            make_ptr(
                BFloat16,
                int(src_x.data_ptr()),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                BFloat16,
                int(x_pdl.data_ptr()),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            current_cuda_stream(),
        )
    launch_fused_act_mxfp8(x_pdl, q_on, sf_on, compiled=bundle)
    torch.cuda.synchronize()
    assert torch.equal(q_off.view(torch.uint8), q_on.view(torch.uint8))
    assert torch.equal(sf_off, sf_on)

    # 2. 5-replay CUDA Graph under kernel_resolution_guard compared bitwise vs uncaptured same-kernel launch.
    g_x = src_x.clone()
    g_q = torch.empty_like(q_off)
    g_sf = torch.empty_like(sf_off)
    u_q = torch.empty_like(q_off)
    u_sf = torch.empty_like(sf_off)
    with kernel_resolution_guard("mxfp8_graph_replay"):
        launch_fused_act_mxfp8(g_x, g_q, g_sf, compiled=bundle)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launch_fused_act_mxfp8(g_x, g_q, g_sf, compiled=bundle)
        for _ in range(5):
            g_x.copy_(
                torch.randn(
                    (m, 2 * inter), dtype=torch.bfloat16, device=device, generator=gen
                )
            )
            g_q.view(torch.uint8).fill_(0x5A)
            g_sf.fill_(0x5A)
            graph.replay()
            launch_fused_act_mxfp8(g_x, u_q, u_sf, compiled=bundle)
            torch.cuda.synchronize()
            assert torch.equal(g_sf, u_sf)
            assert torch.equal(g_q.view(torch.uint8), u_q.view(torch.uint8))

    # 3. Same-grid exec-cache reuse during capture (m=1 warmed -> m=2 captures cleanly and computes both rows!).
    clear_fused_act_mxfp8_cache()
    compile_fused_act_mxfp8(
        max_m=1, intermediate_size=inter, use_pdl=True, device_ordinal=device.index
    )
    x2 = torch.empty((2, 2 * inter), dtype=torch.bfloat16, device=device)
    x2[0].fill_(2.0)
    x2[1].fill_(4.0)
    q2 = torch.empty((2, inter), dtype=torch.float8_e4m3fn, device=device)
    sf2 = torch.empty(
        fused_act_mxfp8_scale_shape(2, inter), dtype=torch.uint8, device=device
    )
    g_reuse = torch.cuda.CUDAGraph()
    with kernel_resolution_guard("mxfp8_exec_cache_reuse_capture"):
        with torch.cuda.graph(g_reuse):
            launch_fused_act_mxfp8(x2, q2, sf2, use_pdl=True)
    q2.view(torch.uint8).fill_(0x7F)
    sf2.fill_(0x33)
    g_reuse.replay()
    u_q2 = torch.empty_like(q2)
    u_sf2 = torch.empty_like(sf2)
    launch_fused_act_mxfp8(x2, u_q2, u_sf2, use_pdl=True)
    torch.cuda.synchronize()
    assert torch.equal(q2.view(torch.uint8), u_q2.view(torch.uint8))
    assert torch.equal(sf2, u_sf2)
    assert not torch.equal(q2[0].view(torch.uint8), q2[1].view(torch.uint8))

    # 4. Real plan_compilations() DeferredCuTeKernel capture contract + real load_programs() materialization.
    clear_fused_act_mxfp8_cache()
    with plan_compilations():
        deferred_bundle = compile_fused_act_mxfp8(
            max_m=m, intermediate_size=inter, use_pdl=True, device_ordinal=device.index
        )
    assert _is_unresolved_deferred_kernel(deferred_bundle._kernels[0])

    bad_def_graph = torch.cuda.CUDAGraph()
    with pytest.raises(
        RuntimeError, match="cannot lazily resolve a DeferredCuTeKernel"
    ):
        with torch.cuda.graph(bad_def_graph):
            launch_fused_act_mxfp8(g_x, g_q, g_sf, compiled=deferred_bundle)

    load_programs(deferred_bundle)
    assert not _is_unresolved_deferred_kernel(deferred_bundle._kernels[0])

    d_q = torch.empty_like(g_q)
    d_sf = torch.empty_like(g_sf)
    launch_fused_act_mxfp8(g_x, d_q, d_sf, compiled=deferred_bundle)
    torch.cuda.synchronize()
    mat_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(mat_graph):
        launch_fused_act_mxfp8(g_x, d_q, d_sf, compiled=deferred_bundle)
    torch.bitwise_not(u_q.view(torch.uint8), out=d_q.view(torch.uint8))
    torch.bitwise_not(u_sf, out=d_sf)
    mat_graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(d_q.view(torch.uint8), u_q.view(torch.uint8))
    assert torch.equal(d_sf, u_sf)

    # 5. Cold compile rejected during capture.
    clear_fused_act_mxfp8_cache()
    bad_graph = torch.cuda.CUDAGraph()
    with pytest.raises(
        RuntimeError, match="cannot cold-compile during CUDA graph capture"
    ):
        with torch.cuda.graph(bad_graph):
            compile_fused_act_mxfp8(
                max_m=m,
                intermediate_size=inter,
                scale_layout="linear",
                use_pdl=False,
                device_ordinal=device.index,
            )


def test_is_supported_delegates_to_default_is_supported_cpu(monkeypatch) -> None:
    """Verify is_supported() routes through default_is_supported (including Cutlass DSL gate)."""
    from b12x.quantization.mxfp8 import _fused_act_mxfp8 as mod

    seen: list[object] = []

    def _fake_default_is_supported(*, device=None) -> bool:
        seen.append(device)
        return False

    monkeypatch.setattr(mod, "default_is_supported", _fake_default_is_supported)
    assert mod.is_supported() is False
    assert mod.is_supported(0) is False
    assert seen == [None, torch.device("cuda", 0)]
    with pytest.raises(ValueError):
        mod.is_supported(True)  # type: ignore[arg-type]


@pytest.mark.skipif(not _has_sm120(), reason="Requires Blackwell SM120 GPU")
@pytest.mark.parametrize("scale_layout", ["swizzled_128x4", "linear"])
def test_gpu_dynamic_grid_m1_reuses_max_m_4096_bundle(scale_layout: str) -> None:
    """Verify m=1 launched against a max_m=4096 bundle executes cleanly with dynamic grid_x."""
    device = _current_cuda_device()
    inter = 3072
    bundle = compile_fused_act_mxfp8(
        max_m=4096,
        intermediate_size=inter,
        activation="silu_and_mul",
        scale_layout=scale_layout,
        emit_act=True,
        use_pdl=True,
        device_ordinal=device.index,
    )
    gen = _make_cuda_gen(device, 4096 + (scale_layout == "linear"))
    x = torch.randn((1, 2 * inter), dtype=torch.bfloat16, device=device, generator=gen)
    q = torch.empty((1, inter), dtype=torch.float8_e4m3fn, device=device)
    sf_shape = fused_act_mxfp8_scale_shape(1, inter, scale_layout=scale_layout)
    sf = torch.full(sf_shape, 0x33, dtype=torch.uint8, device=device)
    act_out = torch.empty((1, inter), dtype=torch.bfloat16, device=device)

    launch_fused_act_mxfp8(
        x, q, sf, act_out=act_out, scale_layout=scale_layout, compiled=bundle
    )
    torch.cuda.synchronize()

    ref_act, ref_q, ref_sf, _ = _ref_fused_act_mxfp8(
        x, activation="silu_and_mul", w13_layout="w13", scale_layout=scale_layout
    )
    torch.testing.assert_close(act_out.float(), ref_act.float(), atol=2e-2, rtol=2e-2)
    assert torch.equal(sf, ref_sf)
    fp8_match = float(
        (q.view(torch.uint8) == ref_q.view(torch.uint8)).float().mean().item()
    )
    assert fp8_match >= 0.995
