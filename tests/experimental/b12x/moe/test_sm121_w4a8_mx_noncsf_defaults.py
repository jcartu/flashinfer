"""CPU contract and SM121 GPU parity tests for non-CSF W4A8-MX SM121 defaults."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from b12x.moe import fused_moe
from b12x.moe.fused_moe._impl import SITU
from b12x.moe.fused_moe._tuning import (
    TUNING,
    MoeDecodeConfig,
    MoeDecodeQuery,
    _default_config,
    validate_moe_decode_config,
)
from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    PreparationSession,
    PreparedCall,
)
from b12x.quantization import mxfp8
from tests.experimental.b12x.conftest import require_b12x

_SM121 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(12, 1),
    sm_count=48,
    product_name="NVIDIA GB10",
)
_SM120 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(12, 0),
    sm_count=188,
    product_name="NVIDIA RTX PRO 6000 Blackwell",
)
_SM103 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(10, 3),
    sm_count=160,
    product_name="NVIDIA B300",
)
_SM89 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(8, 9),
    sm_count=128,
    product_name="NVIDIA RTX 4090",
)

_E2M1_LUT = torch.tensor(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ],
    dtype=torch.float32,
)


def _make_query(
    *,
    num_experts: int = 256,
    hidden_size: int = 7168,
    intermediate_size: int = 1024,
    num_tokens: int = 1024,
    top_k: int = 8,
    quant_mode: str = "w4a8_mx",
    quant_modes: tuple[str, ...] | None = None,
    source_format: str = "fp4_e8m0_k32",
    activation: str = "silu",
    io_dtype: str = "bfloat16",
    prequantized_input: bool = False,
    deterministic_output: bool = False,
    output_layout: str = "token",
    apply_router_weight_on_input: bool = False,
    split_fc1_scales: bool = False,
    collect_activation_amax: bool = False,
    csf_inline_scales: bool = False,
    controls: dict[str, object] | None = None,
    autotune_effort: str = "default",
) -> MoeDecodeQuery:
    return MoeDecodeQuery(
        quant_mode=quant_mode,
        quant_modes=quant_modes or (quant_mode,),
        source_format=source_format,
        activation=activation,
        io_dtype=io_dtype,
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_tokens=num_tokens,
        top_k=top_k,
        routed_rows=num_tokens * top_k,
        route_num_experts=num_experts,
        route_logits_dtype=None,
        apply_router_weight_on_input=apply_router_weight_on_input,
        collect_activation_amax=collect_activation_amax,
        deterministic_output=deterministic_output,
        output_layout=output_layout,
        split_fc1_scales=split_fc1_scales,
        swiglu_limit=None,
        swiglu_alpha=None,
        swiglu_beta=None,
        w13_layout="w13",
        weight_layouts=("qmma_repacked",),
        w4a16_weight_layout=None,
        w4a16_scale_format=None,
        w4a16_block_size_m=None,
        fast_math=True,
        numerical_recipe=None,
        prequantized_input=prequantized_input,
        csf_inline_scales=csf_inline_scales,
        controls=FrozenMapping(controls or {}),
        autotune_effort=autotune_effort,
    )


def _assert_default_valid_and_reachable(
    query: MoeDecodeQuery,
    device: DeviceIdentity,
    *,
    check_default_choices: bool = False,
) -> MoeDecodeConfig:
    TUNING.validate_query(query, device)
    cfg = TUNING.default_config(query, device)
    assert cfg == _default_config(query, device)
    validate_moe_decode_config(query, cfg, device)
    q_off = replace(query, autotune_effort="off")
    plan_off = TUNING.configure(q_off, device=device, search=False)
    assert plan_off.default == cfg
    assert [cand for _, cand in TUNING.choices(q_off, device)] == [cfg]
    if check_default_choices:
        q_def = replace(query, autotune_effort="default")
        plan_def = TUNING.configure(q_def, device=device, search=True)
        assert plan_def.default == cfg
        assert cfg in [cand for _, cand in TUNING.choices(q_def, device)]
    return cfg


@pytest.mark.parametrize(
    ("num_experts", "hidden_size", "intermediate_size", "top_k", "num_tokens"),
    [
        (256, 7168, 1024, 8, 1),
        (256, 7168, 1024, 8, 2),
        (256, 7168, 1024, 8, 4),
        (256, 6144, 1024, 8, 1),
        (256, 6144, 1024, 8, 2),
        (256, 6144, 1024, 8, 4),
        (256, 7168, 2048, 8, 1),
        (256, 7168, 2048, 8, 4),
        (512, 2560, 512, 10, 1),
        (512, 2560, 512, 10, 2),
        (512, 2560, 512, 10, 4),
        (256, 2048, 512, 8, 1),
        (256, 2048, 512, 8, 4),
        (384, 7168, 1024, 8, 2),
        (256, 2048, 256, 8, 1),
        (128, 4096, 352, 8, 2),
        (128, 1024, 512, 8, 1),
    ],
)
@pytest.mark.parametrize("activation", ["silu", SITU])
@pytest.mark.parametrize("deterministic_output", [False, True])
def test_sm121_non_compact_w4a8_mx_decode_promotes_to_m128(
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    num_tokens: int,
    activation: str,
    deterministic_output: bool,
) -> None:
    query = _make_query(
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        num_tokens=num_tokens,
        activation=activation,
        deterministic_output=deterministic_output,
    )
    cfg = _assert_default_valid_and_reachable(query, _SM121)
    assert cfg.backend == "dynamic"
    assert cfg.dynamic_tile_m == 128
    assert cfg.dynamic_route_mode == "grouped"
    assert cfg.route_planner == "internal"
    assert cfg.max_active_clusters is None


@pytest.mark.parametrize(
    ("num_experts", "hidden_size", "intermediate_size", "top_k", "num_tokens"),
    [
        # DSV4.1-TP2 and GLM-5.3 (previously trapped on M32 by E=256/I=1024 override)
        (256, 7168, 1024, 8, 384),
        (256, 7168, 1024, 8, 512),
        (256, 7168, 1024, 8, 1024),
        (256, 7168, 1024, 8, 2048),
        (256, 6144, 1024, 8, 384),
        (256, 6144, 1024, 8, 512),
        (256, 6144, 1024, 8, 1024),
        (256, 6144, 1024, 8, 2048),
        # DSV4.1, Kimi, Qwen3.8, Qwen4-35B, boundaries (I=128, I=352, H=1024, E=64)
        (256, 7168, 2048, 8, 512),
        (256, 7168, 2048, 8, 1024),
        (384, 7168, 1024, 8, 576),
        (384, 7168, 1024, 8, 1024),
        (512, 2560, 512, 10, 640),
        (512, 2560, 512, 10, 1024),
        (256, 2048, 512, 8, 384),
        (256, 2048, 512, 8, 512),
        (128, 2048, 128, 8, 192),
        (128, 4096, 352, 8, 192),
        (128, 1024, 512, 8, 192),
        (64, 4096, 512, 8, 128),
    ],
)
@pytest.mark.parametrize("activation", ["silu", SITU])
@pytest.mark.parametrize("prequantized_input", [False, True])
@pytest.mark.parametrize("deterministic_output", [False, True])
def test_sm121_non_compact_w4a8_mx_prefill_promotes_to_m128(
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    num_tokens: int,
    activation: str,
    prequantized_input: bool,
    deterministic_output: bool,
) -> None:
    query = _make_query(
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        num_tokens=num_tokens,
        activation=activation,
        prequantized_input=prequantized_input,
        deterministic_output=deterministic_output,
    )
    cfg = _assert_default_valid_and_reachable(query, _SM121)
    assert cfg.backend == "dynamic"
    assert cfg.dynamic_tile_m == 128
    assert cfg.dynamic_route_mode == "grouped"
    assert cfg.max_active_clusters is None
    if prequantized_input and not deterministic_output and num_tokens < 4096:
        assert cfg.route_planner == "triton"
    else:
        assert cfg.route_planner == "internal"


@pytest.mark.parametrize(
    ("num_experts", "hidden_size", "intermediate_size", "top_k", "num_tokens"),
    [
        (512, 2560, 320, 10, 512),
        (512, 2560, 320, 10, 768),
        (384, 5120, 576, 6, 512),
        (384, 5120, 576, 6, 768),
        (128, 4096, 320, 8, 160),
        (128, 4096, 320, 8, 192),
    ],
)
@pytest.mark.parametrize("activation", ["silu", SITU])
@pytest.mark.parametrize("prequantized_input", [False, True])
def test_sm121_compact_n64_w4a8_mx_prefill_re8_promotes_to_m128(
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    num_tokens: int,
    activation: str,
    prequantized_input: bool,
) -> None:
    query = _make_query(
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        num_tokens=num_tokens,
        activation=activation,
        prequantized_input=prequantized_input,
    )
    cfg = _assert_default_valid_and_reachable(query, _SM121)
    assert cfg.backend == "dynamic"
    assert cfg.dynamic_tile_m == 128
    assert cfg.dynamic_route_mode == "grouped"
    assert cfg.max_active_clusters is None


@pytest.mark.parametrize(
    ("kwargs", "want_backend", "want_tile_m"),
    [
        # Small I=128 stays on micro at M=1..4 (launch overhead dominates at I=128).
        (
            dict(
                num_experts=128, hidden_size=2048, intermediate_size=128, num_tokens=1
            ),
            "micro",
            None,
        ),
        (
            dict(
                num_experts=128, hidden_size=2048, intermediate_size=128, num_tokens=4
            ),
            "micro",
            None,
        ),
        # Narrow H < 1024 stays on dynamic M16 at M=1..4 (not promoted to M128).
        (
            dict(num_experts=128, hidden_size=768, intermediate_size=512, num_tokens=2),
            "dynamic",
            16,
        ),
        # Compact-N64 decode M <= 64 stays on compact micro.
        (
            dict(
                num_experts=512,
                hidden_size=2560,
                intermediate_size=320,
                top_k=10,
                num_tokens=4,
            ),
            "micro",
            None,
        ),
        (
            dict(
                num_experts=512,
                hidden_size=2560,
                intermediate_size=320,
                top_k=10,
                num_tokens=64,
            ),
            "micro",
            None,
        ),
        # M=5..64 non-compact stays on M16/M32 below r/e=12.
        (
            dict(
                num_experts=256, hidden_size=2048, intermediate_size=512, num_tokens=8
            ),
            "dynamic",
            16,
        ),
        (
            dict(
                num_experts=256, hidden_size=2048, intermediate_size=512, num_tokens=256
            ),
            "dynamic",
            16,
        ),
        (
            dict(
                num_experts=64, hidden_size=4096, intermediate_size=512, num_tokens=96
            ),
            "dynamic",
            16,
        ),
        # Compact-N64 at M <= 128 or r/e < 8 stays on M16 (BF16) / M64 (prequant).
        (
            dict(
                num_experts=128,
                hidden_size=4096,
                intermediate_size=320,
                top_k=8,
                num_tokens=128,
            ),
            "dynamic",
            16,
        ),
        (
            dict(
                num_experts=384,
                hidden_size=5120,
                intermediate_size=576,
                top_k=6,
                num_tokens=384,
            ),
            "dynamic",
            16,
        ),
        (
            dict(
                num_experts=384,
                hidden_size=5120,
                intermediate_size=576,
                top_k=6,
                num_tokens=384,
                prequantized_input=True,
            ),
            "dynamic",
            64,
        ),
        # Prequantized decode M <= 4 stays on M32.
        (
            dict(
                num_experts=256,
                hidden_size=7168,
                intermediate_size=1024,
                num_tokens=2,
                prequantized_input=True,
            ),
            "dynamic",
            32,
        ),
        # CSF paths remain strictly governed by SM121 CSF inline defaults (#457).
        (
            dict(
                num_experts=256,
                hidden_size=7168,
                intermediate_size=1024,
                num_tokens=2,
                csf_inline_scales=True,
            ),
            "micro",
            None,
        ),
        (
            dict(
                num_experts=256,
                hidden_size=7168,
                intermediate_size=1024,
                num_tokens=1024,
                csf_inline_scales=True,
            ),
            "dynamic",
            32,
        ),
        # Auxiliary / excluded modes and explicit controls remain untouched.
        (dict(num_tokens=1024, io_dtype="float16"), "dynamic", 32),
        (dict(num_tokens=1024, output_layout="routes"), "dynamic", 32),
        (dict(num_tokens=1024, apply_router_weight_on_input=True), "dynamic", 32),
        (dict(num_tokens=1024, split_fc1_scales=True), "dynamic", 32),
        (dict(num_tokens=1024, collect_activation_amax=True), "dynamic", 32),
        (
            dict(num_tokens=1024, controls={"dynamic_tile_mn": (32, 128)}),
            "dynamic",
            32,
        ),
        (
            dict(num_tokens=1024, controls={"dynamic_work_source": "ready_queue"}),
            "dynamic",
            32,
        ),
        (
            dict(num_tokens=1024, controls={"dynamic_w4a8_materialized": False}),
            "dynamic",
            32,
        ),
        (
            dict(num_tokens=1024, controls={"dynamic_w4a8_repacked": False}),
            "dynamic",
            32,
        ),
        (
            dict(num_tokens=1024, controls={"dynamic_w4a8_share_input": False}),
            "dynamic",
            32,
        ),
    ],
)
def test_sm121_noncsf_boundaries_and_exclusions(
    kwargs: dict[str, object],
    want_backend: str,
    want_tile_m: int | None,
) -> None:
    query = _make_query(**kwargs)
    cfg = _assert_default_valid_and_reachable(query, _SM121, check_default_choices=True)
    assert cfg.backend == want_backend
    assert cfg.dynamic_tile_m == want_tile_m


@pytest.mark.parametrize("device", [_SM120, _SM103, _SM89, None])
@pytest.mark.parametrize(
    ("kwargs", "want_backend", "want_tile_m"),
    [
        # Decode M=2 stays micro on non-SM121 / device=None.
        (
            dict(
                num_experts=256, hidden_size=7168, intermediate_size=1024, num_tokens=2
            ),
            "micro",
            None,
        ),
        # Non-compact r/e=32 stays M32 and r/e=128 stays M64 on non-SM121 / device=None.
        (
            dict(
                num_experts=256,
                hidden_size=7168,
                intermediate_size=1024,
                num_tokens=1024,
            ),
            "dynamic",
            32,
        ),
        (
            dict(
                num_experts=128,
                hidden_size=4096,
                intermediate_size=768,
                num_tokens=2048,
            ),
            "dynamic",
            64,
        ),
        # Compact-N64 at ten rows per expert crosses the SM120 M128 boundary.
        (
            dict(
                num_experts=512,
                hidden_size=2560,
                intermediate_size=320,
                top_k=10,
                num_tokens=512,
            ),
            "dynamic",
            16,
        ),
        (
            dict(
                num_experts=512,
                hidden_size=2560,
                intermediate_size=320,
                top_k=10,
                num_tokens=512,
                prequantized_input=True,
            ),
            "dynamic",
            64,
        ),
    ],
)
def test_non_sm121_and_deviceless_tile_selection(
    device: DeviceIdentity | None,
    kwargs: dict[str, object],
    want_backend: str,
    want_tile_m: int | None,
) -> None:
    query = _make_query(**kwargs)
    cfg = TUNING.default_config(query, device)
    if device == _SM120 and query.intermediate_size % 128 == 64:
        want_tile_m = 128
    assert cfg.backend == want_backend
    assert cfg.dynamic_tile_m == want_tile_m
    validate_moe_decode_config(query, cfg, device)


@pytest.mark.parametrize("device", [_SM120, _SM103, _SM89])
def test_non_sm121_dsv4_tp2_m2048_stays_m64(device: DeviceIdentity) -> None:
    query = _make_query(
        num_experts=256, hidden_size=7168, intermediate_size=1024, num_tokens=2048
    )
    cfg = TUNING.default_config(query, device)
    assert cfg.backend == "dynamic"
    assert cfg.dynamic_tile_m == 64
    validate_moe_decode_config(query, cfg, device)


@pytest.mark.parametrize(
    "override_kwargs",
    [
        {"io_dtype": "float16"},
        {"split_fc1_scales": True},
        {"collect_activation_amax": True},
        {"controls": {"dynamic_w4a8_materialized": False}},
        {"controls": {"dynamic_w4a8_repacked": False}},
        {"controls": {"dynamic_w4a8_share_input": False}},
    ],
)
def test_sm121_non_dsv4_high_density_exclusions_block_m128_in_both_gates(
    override_kwargs: dict[str, object],
) -> None:
    # Non-DSV4 r/e=64 (>= 36) hits _impl.py:sm121_w4a8_mx_m128_eligible directly;
    # explicit opt-outs must block M128 promotion across both _impl.py and _tuning.py.
    query = _make_query(
        num_experts=128,
        hidden_size=4096,
        intermediate_size=768,
        top_k=8,
        num_tokens=1024,
        **override_kwargs,
    )
    cfg = _assert_default_valid_and_reachable(query, _SM121)
    assert cfg.backend == "dynamic"
    assert cfg.dynamic_tile_m == 64


@pytest.mark.parametrize("num_tokens", [2049, 4096, 8192])
@pytest.mark.parametrize("prequantized_input", [False, True])
def test_sm121_dsv4_tp2_above_2048_preserves_m32(
    num_tokens: int,
    prequantized_input: bool,
) -> None:
    query = _make_query(
        num_experts=256,
        hidden_size=7168,
        intermediate_size=1024,
        top_k=8,
        num_tokens=num_tokens,
        prequantized_input=prequantized_input,
    )
    cfg = _assert_default_valid_and_reachable(query, _SM121)
    assert cfg.backend == "dynamic"
    assert cfg.dynamic_tile_m == 32


def test_sm121_autotuner_retains_competing_micro_and_tiles() -> None:
    # Decode M=2 retains micro and dynamic M16/M32/M64/M128 in TUNING.choices.
    q_dec = _make_query(
        num_experts=256, hidden_size=7168, intermediate_size=1024, num_tokens=2
    )
    def_dec = _assert_default_valid_and_reachable(
        q_dec, _SM121, check_default_choices=True
    )
    choices_dec = [c for _, c in TUNING.choices(q_dec, _SM121)]
    assert def_dec in choices_dec
    assert any(c.backend == "micro" for c in choices_dec)
    assert {c.dynamic_tile_m for c in choices_dec if c.backend == "dynamic"} == {
        16,
        32,
        64,
        128,
    }

    # Prefill DSV4-TP2 M=1024 retains M16/M32/M64/M128.
    q_pre = _make_query(
        num_experts=256, hidden_size=7168, intermediate_size=1024, num_tokens=1024
    )
    choices_pre = [c for _, c in TUNING.choices(q_pre, _SM121)]
    assert {c.dynamic_tile_m for c in choices_pre if c.backend == "dynamic"} == {
        16,
        32,
        64,
        128,
    }

    # Compact-N64 M=512 retains M16/M64/M128.
    q_n64 = _make_query(
        num_experts=512,
        hidden_size=2560,
        intermediate_size=320,
        top_k=10,
        num_tokens=512,
    )
    choices_n64 = [c for _, c in TUNING.choices(q_n64, _SM121)]
    assert {c.dynamic_tile_m for c in choices_n64 if c.backend == "dynamic"} == {
        16,
        64,
        128,
    }


def _dequant_fp4_e8m0(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    lut = _E2M1_LUT.to(packed.device)
    lo = lut[(packed & 0x0F).to(torch.long)]
    hi = lut[((packed >> 4) & 0x0F).to(torch.long)]
    vals = torch.stack((lo, hi), dim=-1).reshape(
        packed.shape[0], packed.shape[1], packed.shape[2] * 2
    )
    sf = torch.pow(2.0, scales.to(torch.float32) - 127.0).repeat_interleave(32, dim=-1)
    return vals * sf


def _fp32_w4a8_reference(
    x: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    m, k = x.shape
    w13_f32 = _dequant_fp4_e8m0(w13, s13)
    w2_f32 = _dequant_fp4_e8m0(w2, s2)
    n = w13_f32.shape[1] // 2
    x_f32 = x.to(torch.float32)
    out = torch.zeros((m, k), dtype=torch.float32, device=x.device)
    for e in range(w13.shape[0]):
        tok_idx, slot_idx = torch.where(topk_ids == e)
        if tok_idx.numel() == 0:
            continue
        xe = x_f32[tok_idx]
        up = xe @ w13_f32[e, :n].t()
        gate = xe @ w13_f32[e, n:].t()
        mid = F.silu(gate) * up
        y = mid @ w2_f32[e].t()
        out.index_add_(0, tok_idx, y * topk_weights[tok_idx, slot_idx].unsqueeze(-1))
    return out


def _require_sm121() -> torch.device:
    device = require_b12x()
    if torch.cuda.get_device_capability(device) != (12, 1):
        pytest.skip("SM121-only GPU parity test")
    return device


def _make_routes(
    m: int, e: int, top_k: int, dist: str, device: torch.device, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if dist == "uniform":
        ids = torch.stack([torch.randperm(e, generator=gen)[:top_k] for _ in range(m)])
    elif dist == "zipf":
        probs = 1.0 / (torch.arange(1, e + 1, dtype=torch.float64) ** 1.1)
        probs /= probs.sum()
        ids = torch.multinomial(
            probs.expand(m, -1), top_k, replacement=False, generator=gen
        )
    elif dist == "partial":
        ids = torch.stack([torch.randperm(e, generator=gen)[:top_k] for _ in range(m)])
        ids[max(1, m // 2) :] = -1
    else:
        raise ValueError(dist)
    weights = torch.softmax(torch.randn((m, top_k), generator=gen), dim=-1).to(
        torch.float32
    )
    return ids.to(device=device, dtype=torch.int32), weights.to(device=device)


@pytest.mark.parametrize(
    (
        "num_experts",
        "hidden_size",
        "intermediate_size",
        "top_k",
        "num_tokens",
        "prequant",
        "base_override",
    ),
    [
        # Non-compact BF16 decode (M=2): default M128 vs baseline micro.
        (
            16,
            1024,
            256,
            4,
            2,
            False,
            MoeDecodeConfig(
                backend="micro", route_planner="internal", max_active_clusters=None
            ),
        ),
        # Non-compact BF16 prefill (r/e=16): default M128 vs baseline M16.
        (
            16,
            1024,
            256,
            4,
            128,
            False,
            MoeDecodeConfig(
                backend="dynamic",
                route_planner="internal",
                max_active_clusters=None,
                dynamic_tile_m=16,
                dynamic_route_mode="grouped",
            ),
        ),
        # Non-compact prequantized MXFP8 prefill (r/e=32): default M128 vs baseline M32.
        (
            16,
            1024,
            256,
            4,
            128,
            True,
            MoeDecodeConfig(
                backend="dynamic",
                route_planner="triton",
                max_active_clusters=None,
                dynamic_tile_m=32,
                dynamic_route_mode="grouped",
            ),
        ),
        # Compact-N64 BF16 prefill (r/e=8.25, M=132 > 128): default M128 vs baseline M16.
        (
            64,
            1024,
            192,
            4,
            132,
            False,
            MoeDecodeConfig(
                backend="dynamic",
                route_planner="internal",
                max_active_clusters=None,
                dynamic_tile_m=16,
                dynamic_route_mode="grouped",
            ),
        ),
    ],
)
def test_sm121_noncsf_w4a8_mx_gpu_parity_and_cudagraph(
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    num_tokens: int,
    prequant: bool,
    base_override: MoeDecodeConfig,
) -> None:
    device = _require_sm121()
    gen = torch.Generator(device="cpu").manual_seed(20261213 + intermediate_size)
    w13 = torch.randint(
        0, 256, (num_experts, 2 * intermediate_size, hidden_size // 2), generator=gen
    ).to(device=device, dtype=torch.uint8)
    w2 = torch.randint(
        0, 256, (num_experts, hidden_size, intermediate_size // 2), generator=gen
    ).to(device=device, dtype=torch.uint8)
    s13 = torch.full(
        (num_experts, 2 * intermediate_size, hidden_size // 32),
        125,
        dtype=torch.uint8,
        device=device,
    )
    s2 = torch.full(
        (num_experts, hidden_size, intermediate_size // 32),
        125,
        dtype=torch.uint8,
        device=device,
    )
    gs = torch.ones((num_experts,), dtype=torch.float32, device=device)

    wp = fused_moe.plan_weights(
        source=fused_moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
        activation=fused_moe.ActivationSpec(
            mode="a8", nonlinearity="silu", io_dtype=torch.bfloat16
        ),
        geometry=fused_moe.MoEGeometry(
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
        ),
    )
    experts = fused_moe.prepare_weights(
        plan=wp,
        weights=fused_moe.PackedWeights(
            w13=w13.clone(),
            w2=w2.clone(),
            w13_block_scales=s13.clone(),
            w2_block_scales=s2.clone(),
            w13_global_scales=gs,
            w2_global_scales=gs,
        ),
    )

    x_bf16 = (torch.randn((num_tokens, hidden_size), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    if prequant:
        shapes = mxfp8.dense_rows_storage_shapes(num_tokens, hidden_size)
        a_vals = torch.empty(shapes[0], dtype=torch.float8_e4m3fn, device=device)
        a_scales = torch.empty(shapes[1], dtype=torch.uint8, device=device)
        smma = torch.empty(shapes[2], dtype=torch.uint8, device=device)
        enc = mxfp8.dense_rows_from_bases(a_vals, a_scales, smma)
        q_plan = mxfp8.plan(
            mxfp8.query_from_call(
                x_bf16, enc.values, enc.scale_rows, enc.scale_mma, min_amax=0.0
            )
        )
        with PreparationSession(device=device, autotune=False, compile_workers=0) as qs:
            qs.prepare(
                (
                    q_plan.request(
                        name="quant",
                        prepare_call=lambda st: PreparedCall(
                            run=lambda: st.run(
                                x_bf16, enc.values, enc.scale_rows, enc.scale_mma
                            )
                        ),
                    ),
                )
            )
        mxfp8.quantize_dense_rows(x_bf16, a_vals, a_scales, smma, plan=q_plan)
        bind_in = {"a": a_vals, "a_scales": a_scales}
    else:
        bind_in = {"a": x_bf16}

    ids_buf, w_buf = _make_routes(num_tokens, num_experts, top_k, "uniform", device, 11)
    cap = fused_moe.ExecutionCapacity(
        max_tokens=num_tokens,
        top_k=top_k,
        input_format="mxfp8" if prequant else "bf16",
    )
    ep_def = fused_moe.plan_execution(experts=experts, capacity=cap)
    ep_base = fused_moe.plan_execution(
        experts=experts, capacity=cap, override=base_override
    )

    out_def = torch.full_like(x_bf16, float("nan"))
    out_base = torch.full_like(x_bf16, float("nan"))
    box: dict[str, tuple] = {}

    def _make_prep(tag: str, out: torch.Tensor):
        def _prep(st):
            sc = tuple(
                torch.full((sp.nbytes,), 0x5A, dtype=torch.uint8, device=device)
                .view(sp.dtype)
                .view(sp.shape)
                if sp.dtype == torch.uint8
                else torch.empty(sp.shape, dtype=sp.dtype, device=device)
                for sp in st.scratch.scratch_specs()
            )
            b = st.bind(
                **bind_in,
                topk_ids=ids_buf,
                topk_weights=w_buf,
                output=out,
                scratch=sc,
                input_scales_static=True,
            )
            box[tag] = (st, b, sc)
            return PreparedCall(run=lambda: st.run(b), output=out, owners=(sc, b))

        return _prep

    with PreparationSession(device=device, autotune=False, compile_workers=4) as sess:
        sess.prepare(
            (
                ep_def.request(name="def", prepare_call=_make_prep("def", out_def)),
                ep_base.request(name="base", prepare_call=_make_prep("base", out_base)),
            )
        )
        sess.freeze()
        st_def, b_def, _ = box["def"]
        st_base, b_base, _ = box["base"]
        assert st_def.config.backend == "dynamic"
        assert st_def.config.dynamic_tile_m == 128
        assert st_def.config.dynamic_route_mode == "grouped"
        assert st_base.config == base_override

        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            st_def.run(b_def)
            st_base.run(b_base)
        stream.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            st_def.run(b_def)
        stream.synchronize()

        for seed_off, dist in enumerate(("uniform", "zipf", "partial")):
            ids, weights = _make_routes(
                num_tokens, num_experts, top_k, dist, device, 100 + seed_off
            )
            ids_buf.copy_(ids)
            w_buf.copy_(weights)
            out_def.fill_(float("nan"))
            out_base.fill_(float("nan"))
            graph.replay()
            st_base.run(b_base)
            torch.cuda.synchronize()
            assert torch.isfinite(out_def).all()
            assert torch.isfinite(out_base).all()
            ref = _fp32_w4a8_reference(x_bf16, w13, s13, w2, s2, ids, weights)
            live = (ids >= 0).any(dim=-1)
            cos_ref = F.cosine_similarity(
                out_def[live].float().flatten(), ref[live].flatten(), dim=0
            ).item()
            cos_base = F.cosine_similarity(
                out_def[live].float().flatten(), out_base[live].float().flatten(), dim=0
            ).item()
            assert cos_ref > 0.99, (dist, cos_ref)
            assert cos_base > 0.995, (dist, cos_base)
            if (~live).any():
                assert (out_def[~live] == 0).all()
