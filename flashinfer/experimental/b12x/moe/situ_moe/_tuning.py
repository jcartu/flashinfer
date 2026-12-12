# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tuning contract, shared-memory admission, and configuration space for SiTU MoE."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields

from b12x.preparation import (
    FrozenMapping,
    Knob,
    ParameterBinding,
    ParameterSpace,
    TuningContract,
)
from b12x.preparation._efficiency import capture_autotune_effort

FORMATS = ("nvfp4", "mxfp8")
DECODE_MAX_TOKENS = 16
DEFAULT_DECODE_MAX_TOKENS = 4
SMEM_LIMIT_BYTES = 99 * 1024
SMALL_BUILD_TASKS_MAX_ROUTES = 512
SMALL_BUILD_TASKS_MAX_EXPERTS = 1024
CSF_MAX_FLAT_ELEMENTS = 1 << 24
_CUDA_MAX_GRID_Y = 65535


def quant_nvfp4_smem_bytes(k_dim: int) -> int:
    """Exact shared-memory footprint of ``SituInputQuantNVFP4Kernel(k_dim)``."""
    warp_max_bytes = 32  # 8 x float32, 16B aligned
    row_bytes = ((int(k_dim) * 2 + 15) // 16) * 16
    return warp_max_bytes + row_bytes


def small_route_pack_smem_bytes(num_experts: int, max_routes: int) -> int:
    """Exact shared-memory footprint of ``SituSmallRoutePackKernel``."""
    return 4 * (int(max_routes) + 3 * int(num_experts) + 1)


def small_prefill_build_tasks_smem_bytes(num_experts: int, max_routes: int) -> int:
    """Exact shared-memory footprint of ``SituSmallPrefillBuildTasksKernel``."""
    return 4 * (int(max_routes) + int(num_experts) + 4)


def prefill_build_tasks_smem_bytes(num_experts: int) -> int:
    """Exact shared-memory footprint of ``SituPrefillBuildTasksKernel``."""
    del num_experts
    return 16  # 4 x int32 warp prefix totals


def use_small_prefill_build_tasks(num_experts: int, max_routes: int) -> bool:
    """Return True when the single-CTA fused prefill route packer is eligible."""
    return (
        int(max_routes) <= SMALL_BUILD_TASKS_MAX_ROUTES
        and int(num_experts) <= SMALL_BUILD_TASKS_MAX_EXPERTS
        and small_prefill_build_tasks_smem_bytes(num_experts, max_routes)
        <= SMEM_LIMIT_BYTES
    )


def decode_nvfp4_smem_layout(k_dim: int, max_tokens: int) -> tuple[int, int, int, int]:
    """Compute ``(scale_padded, act_stride, token_chunk, smem_bytes)`` for NVFP4 decode."""
    k_dim = int(k_dim)
    max_tokens = int(max_tokens)
    k_blocks = k_dim // 16
    scale_padded = ((16 * k_blocks + 15) // 16) * 16
    act_stride = k_dim * 2 + k_blocks * 4
    chunk = min(4, max_tokens)
    while chunk > 1 and scale_padded + chunk * act_stride > SMEM_LIMIT_BYTES:
        chunk -= 1
    smem_bytes = ((scale_padded + chunk * act_stride + 15) // 16) * 16
    return scale_padded, act_stride, chunk, smem_bytes


def decode_mxfp8_smem_layout(k_dim: int, max_tokens: int) -> tuple[int, int, int]:
    """Compute ``(act_stride, token_chunk, smem_bytes)`` for MXFP8 decode."""
    k_dim = int(k_dim)
    max_tokens = int(max_tokens)
    act_q_bytes = k_dim
    act_s_bytes = (k_dim // 32) * 4
    act_stride = ((act_q_bytes + act_s_bytes + 15) // 16) * 16
    chunk = min(4, max_tokens)
    while chunk > 1 and chunk * act_stride > SMEM_LIMIT_BYTES:
        chunk -= 1
    smem_bytes = chunk * act_stride
    return act_stride, chunk, smem_bytes


def prefill_nvfp4_smem_layout(
    k_dim: int, tile_m: int, has_csf: bool, tile_n: int | None = None
) -> dict[str, int]:
    """Shared SMEM layout calculation for ``SituPrefillNVFP4Kernel`` and admission."""
    k_dim = int(k_dim)
    tile_m = int(tile_m)
    if tile_n is None:
        tile_n = 64 if (tile_m in (16, 32) and k_dim % 256 == 0) else 128
    tile_n = int(tile_n)
    tile_k = 256 if tile_n == 64 else 128
    k_bytes = tile_k // 2
    k_sf_bytes = tile_k // 16
    k_blocks = k_dim // 16
    off_routes = 0
    off_stage0 = ((tile_m * 4 + 15) // 16) * 16
    st_off_a = 0
    st_off_b = tile_m * k_bytes
    st_off_sfa = st_off_b + tile_n * k_bytes
    st_off_sfb = st_off_sfa + ((tile_m * k_sf_bytes + 15) // 16) * 16
    stage_end = st_off_sfb + (0 if has_csf else tile_n * k_sf_bytes)
    stage_stride = ((stage_end + 15) // 16) * 16
    off_csf_sfb = off_stage0 + 2 * stage_stride
    csf_bytes = tile_n * k_blocks if has_csf else 0
    smem_bytes = ((off_csf_sfb + csf_bytes + 15) // 16) * 16
    return {
        "tile_n": tile_n,
        "tile_k": tile_k,
        "off_routes": off_routes,
        "off_stage0": off_stage0,
        "st_off_a": st_off_a,
        "st_off_b": st_off_b,
        "st_off_sfa": st_off_sfa,
        "st_off_sfb": st_off_sfb,
        "stage_stride": stage_stride,
        "off_csf_sfb": off_csf_sfb,
        "smem_bytes": smem_bytes,
    }


def prefill_mxfp8_smem_layout(
    k_dim: int, tile_m: int, tile_n: int | None = None
) -> dict[str, int]:
    """Shared SMEM layout calculation for ``SituPrefillMXFP8Kernel`` and admission."""
    k_dim = int(k_dim)
    tile_m = int(tile_m)
    if tile_n is None:
        tile_n = 64 if (tile_m in (16, 32) and k_dim % 128 == 0) else 128
    tile_n = int(tile_n)
    tile_k = 128 if tile_n == 64 else 64
    k_bytes = tile_k
    off_routes = 0
    off_stage0 = ((tile_m * 4 + 15) // 16) * 16
    st_off_a = 0
    st_off_b = tile_m * k_bytes
    st_off_sfa = st_off_b + tile_n * k_bytes
    st_off_sfb = st_off_sfa + ((tile_m * 4 + 15) // 16) * 16
    stage_stride = ((st_off_sfb + tile_n * 4 + 15) // 16) * 16
    smem_bytes = off_stage0 + 2 * stage_stride
    return {
        "tile_n": tile_n,
        "tile_k": tile_k,
        "off_routes": off_routes,
        "off_stage0": off_stage0,
        "st_off_a": st_off_a,
        "st_off_b": st_off_b,
        "st_off_sfa": st_off_sfa,
        "st_off_sfb": st_off_sfb,
        "stage_stride": stage_stride,
        "smem_bytes": smem_bytes,
    }


def _prefill_tile_fits_smem(query: "SituMoeQuery", tile_m: int) -> bool:
    if use_small_prefill_build_tasks(query.num_experts, query.max_routes):
        route_smem = small_prefill_build_tasks_smem_bytes(
            query.num_experts, query.max_routes
        )
    else:
        route_smem = prefill_build_tasks_smem_bytes(query.num_experts)
    if route_smem > SMEM_LIMIT_BYTES:
        return False
    if query.weight_format == "nvfp4":
        fc1_ok = (
            prefill_nvfp4_smem_layout(query.hidden, tile_m, query.has_csf)["smem_bytes"]
            <= SMEM_LIMIT_BYTES
        )
        fc2_ok = (
            prefill_nvfp4_smem_layout(query.intermediate, tile_m, query.has_csf)[
                "smem_bytes"
            ]
            <= SMEM_LIMIT_BYTES
        )
        return fc1_ok and fc2_ok
    fc1_ok = (
        prefill_mxfp8_smem_layout(query.hidden, tile_m)["smem_bytes"]
        <= SMEM_LIMIT_BYTES
    )
    fc2_ok = (
        prefill_mxfp8_smem_layout(query.intermediate, tile_m)["smem_bytes"]
        <= SMEM_LIMIT_BYTES
    )
    return fc1_ok and fc2_ok


def _decode_fits_smem(query: "SituMoeQuery") -> bool:
    if (
        small_route_pack_smem_bytes(query.num_experts, query.max_routes)
        > SMEM_LIMIT_BYTES
    ):
        return False
    if query.weight_format == "nvfp4":
        for k_dim in (query.hidden, query.intermediate):
            _, _, _, smem_bytes = decode_nvfp4_smem_layout(k_dim, query.max_tokens)
            if smem_bytes > SMEM_LIMIT_BYTES:
                return False
        return True
    for k_dim in (query.hidden, query.intermediate):
        _, _, smem_bytes = decode_mxfp8_smem_layout(k_dim, query.max_tokens)
        if smem_bytes > SMEM_LIMIT_BYTES:
            return False
    return True


@dataclass(frozen=True, kw_only=True)
class SituMoeQuery:
    """Geometry and quantization contract for one fused SiTU MoE family."""

    weight_format: str  # "nvfp4" or "mxfp8"
    hidden: int
    intermediate: int
    num_experts: int
    top_k: int
    max_tokens: int
    has_csf: bool = False
    deterministic_output: bool = False
    sm_count: int = 1
    autotune_effort: str = field(default_factory=capture_autotune_effort)

    @property
    def is_decode(self) -> bool:
        return self.max_tokens <= DECODE_MAX_TOKENS

    @property
    def max_routes(self) -> int:
        return self.max_tokens * self.top_k


@dataclass(frozen=True, kw_only=True)
class SituMoeConfig:
    """Kernel launch knobs for SiTU MoE."""

    use_decode_kernel: bool
    prefill_tile_m: int = 0
    fused_route_sum: bool = False

    @classmethod
    def from_config(cls, payload: FrozenMapping) -> "SituMoeConfig":
        expected = {f.name for f in fields(cls)}
        if set(payload) != expected:
            raise ValueError(
                f"situ_moe config fields must be {sorted(expected)}, got {sorted(payload)}"
            )
        return cls(**dict(payload))

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def validate_query(query: SituMoeQuery) -> None:
    if not isinstance(query, SituMoeQuery):
        raise TypeError("query must be SituMoeQuery")
    if query.weight_format not in FORMATS:
        raise ValueError(
            f"weight_format must be one of {FORMATS}, got {query.weight_format!r}"
        )
    if query.has_csf and query.weight_format != "nvfp4":
        raise ValueError("inline CSF scale decoding is only supported for nvfp4")
    if query.num_experts <= 0 or query.top_k <= 0 or query.max_tokens <= 0:
        raise ValueError("num_experts, top_k, and max_tokens must be positive")
    if query.hidden <= 0 or query.intermediate <= 0:
        raise ValueError(
            f"hidden and intermediate must be positive, got hidden={query.hidden}, intermediate={query.intermediate}"
        )
    if query.top_k > query.num_experts:
        raise ValueError("top_k cannot exceed num_experts")
    if query.sm_count <= 0:
        raise ValueError("sm_count must be positive")
    if (query.hidden // 2 + 127) // 128 > _CUDA_MAX_GRID_Y:
        raise ValueError(
            f"hidden={query.hidden} exceeds CUDA grid-Y limit for route reduction"
        )
    if max(2 * query.intermediate, query.hidden) // 64 > _CUDA_MAX_GRID_Y:
        raise ValueError(
            f"hidden={query.hidden}, intermediate={query.intermediate} exceeds CUDA grid-Y limit"
        )
    if query.weight_format == "nvfp4":
        if query.hidden % 256 != 0:
            raise ValueError(
                f"nvfp4 situ_moe requires hidden % 256 == 0, got {query.hidden}"
            )
        if query.intermediate % 128 != 0:
            raise ValueError(
                f"nvfp4 situ_moe requires intermediate % 128 == 0, got {query.intermediate}"
            )
        for name, k_dim in (
            ("hidden", query.hidden),
            ("intermediate", query.intermediate),
        ):
            q_smem = quant_nvfp4_smem_bytes(k_dim)
            if q_smem > SMEM_LIMIT_BYTES:
                raise ValueError(
                    f"nvfp4 input quantizer for {name}={k_dim} requires {q_smem} B shared memory, "
                    f"exceeding SM120 99 KiB limit ({SMEM_LIMIT_BYTES} B)"
                )
        if query.has_csf:
            fc1_scales = (2 * query.intermediate) * (query.hidden // 16)
            fc2_scales = query.hidden * (query.intermediate // 16)
            if fc1_scales > CSF_MAX_FLAT_ELEMENTS or fc2_scales > CSF_MAX_FLAT_ELEMENTS:
                raise ValueError(
                    f"CSF 24-bit scale index limit ({CSF_MAX_FLAT_ELEMENTS}) exceeded for "
                    f"hidden={query.hidden}, intermediate={query.intermediate}"
                )
    else:
        if query.hidden % 128 != 0:
            raise ValueError(
                f"mxfp8 situ_moe requires hidden % 128 == 0, got {query.hidden}"
            )
        if query.intermediate % 64 != 0:
            raise ValueError(
                f"mxfp8 situ_moe requires intermediate % 64 == 0, got {query.intermediate}"
            )
    if not any(_prefill_tile_fits_smem(query, tm) for tm in (16, 32, 64, 128)) and not (
        query.max_tokens <= DECODE_MAX_TOKENS and _decode_fits_smem(query)
    ):
        raise ValueError(
            f"situ_moe geometry (hidden={query.hidden}, intermediate={query.intermediate}, "
            f"num_experts={query.num_experts}, max_tokens={query.max_tokens}, "
            f"has_csf={query.has_csf}) exceeds SM120 99 KiB per-block shared memory limit"
        )


def _is_sm121(device) -> bool:
    if device is None:
        return False
    cap = getattr(device, "compute_capability", None)
    if cap is None:
        cap = getattr(getattr(device, "identity", None), "compute_capability", None)
    return cap == (12, 1)


def default_config(query: SituMoeQuery, device=None) -> SituMoeConfig:
    fitting = [tm for tm in (16, 32, 64, 128) if _prefill_tile_fits_smem(query, tm)]
    can_decode = query.max_tokens <= DECODE_MAX_TOKENS and _decode_fits_smem(query)
    is_sm121 = _is_sm121(device)
    # On SM120, the warp-specialized SIMT decode kernel wins at M <= 4 while
    # Tensor-Core BM=16 wins at M >= 8. On SM121 (48 SMs, 273 GB/s LPDDR5X), NVFP4
    # remains weight-bandwidth bound through M <= 16 across both uniform and skewed
    # routes, avoiding prefill route-pack/build-tasks overhead.
    # Fall back to decode whenever no prefill tile fits SMEM and decode is legal.
    decode_limit = (
        DECODE_MAX_TOKENS
        if is_sm121 and query.weight_format == "nvfp4"
        else DEFAULT_DECODE_MAX_TOKENS
    )
    use_decode = (query.max_tokens <= decode_limit and can_decode) or (
        not fitting and can_decode
    )
    if use_decode:
        return SituMoeConfig(
            use_decode_kernel=True,
            prefill_tile_m=0,
            fused_route_sum=False,
        )
    if is_sm121 and 192 <= query.max_tokens <= 256:
        preferred_m = 32
    else:
        preferred_m = (
            16 if query.max_tokens <= 256 else (128 if query.max_tokens >= 2048 else 64)
        )
    below = [tm for tm in fitting if tm <= preferred_m]
    tile_m = below[-1] if below else fitting[0]
    fused_sum = not query.deterministic_output
    return SituMoeConfig(
        use_decode_kernel=False,
        prefill_tile_m=tile_m,
        fused_route_sum=fused_sum,
    )


def validate_config(query: SituMoeQuery, config: SituMoeConfig, device=None) -> None:
    del device
    if not isinstance(config, SituMoeConfig):
        raise TypeError("config must be SituMoeConfig")
    if config.use_decode_kernel and query.max_tokens > DECODE_MAX_TOKENS:
        raise ValueError(
            f"use_decode_kernel requires max_tokens <= {DECODE_MAX_TOKENS}, got {query.max_tokens}"
        )
    if config.use_decode_kernel and not _decode_fits_smem(query):
        raise ValueError(
            f"decode kernel for hidden={query.hidden}, intermediate={query.intermediate}, "
            f"num_experts={query.num_experts} exceeds SM120 99 KiB shared memory limit"
        )
    if config.use_decode_kernel and config.fused_route_sum:
        raise ValueError("fused_route_sum is only supported on prefill MMA kernels")
    if query.deterministic_output and config.fused_route_sum:
        raise ValueError(
            "fused_route_sum cannot be enabled when deterministic_output=True"
        )
    if config.use_decode_kernel:
        if config.prefill_tile_m not in (0, 16, 32, 64, 128):
            raise ValueError(
                f"decode prefill_tile_m must be 0 (or valid inactive tile), got {config.prefill_tile_m}"
            )
    else:
        if config.prefill_tile_m not in (16, 32, 64, 128):
            raise ValueError(
                f"prefill_tile_m must be 16, 32, 64, or 128, got {config.prefill_tile_m}"
            )
        if (
            (2 * query.intermediate) % 128 != 0
            or query.hidden % 128 != 0
            or query.intermediate % 64 != 0
        ):
            raise ValueError(
                "prefill MMA kernels require hidden % 128 == 0 and intermediate % 64 == 0"
            )
        if not _prefill_tile_fits_smem(query, config.prefill_tile_m):
            raise ValueError(
                f"prefill_tile_m={config.prefill_tile_m} exceeds SM120 99 KiB shared memory "
                f"limit for hidden={query.hidden}, intermediate={query.intermediate}, has_csf={query.has_csf}"
            )


def _validate_query(query, device):
    del device
    validate_query(query)


def _parameters(query: SituMoeQuery, device):
    del device
    can_decode = query.max_tokens <= DECODE_MAX_TOKENS and _decode_fits_smem(query)
    fitting_tiles = tuple(
        tm for tm in (16, 32, 64, 128) if _prefill_tile_fits_smem(query, tm)
    )
    if can_decode and fitting_tiles:
        decode_choices = (True, False)
        tile_m_choices = fitting_tiles
    elif can_decode:
        decode_choices = (True,)
        tile_m_choices = (16,)
    else:
        decode_choices = (False,)
        tile_m_choices = fitting_tiles
    fused_choices = (False,) if query.deterministic_output else (False, True)
    default_prefill_fused = not query.deterministic_output
    return ParameterSpace.create(
        TUNING.knobs,
        values={
            "use_decode_kernel": decode_choices,
            "prefill_tile_m": tile_m_choices,
            "fused_route_sum": fused_choices,
        },
        efficiency_predicates=(
            lambda p: (
                p["use_decode_kernel"]
                or (
                    p["fused_route_sum"] == default_prefill_fused
                    and (
                        query.max_tokens > DECODE_MAX_TOKENS
                        or not fitting_tiles
                        or p["prefill_tile_m"] == fitting_tiles[0]
                    )
                )
            ),
        ),
        autotune_effort=query.autotune_effort,
    )


def _materialize(query: SituMoeQuery, device, choice) -> SituMoeConfig:
    base = default_config(query, device)
    return SituMoeConfig(**{**base.to_dict(), **dict(choice)})


TUNING = TuningContract(
    component_id="moe.situ_moe",
    query_schema_version=2,
    config_schema_version=2,
    query_fields=frozenset(f.name for f in fields(SituMoeQuery)),
    config_fields=frozenset(f.name for f in fields(SituMoeConfig)),
    encode_query=asdict,
    encode_config=asdict,
    decode_config=lambda payload: SituMoeConfig(**dict(payload)),
    validate_query=_validate_query,
    validate_config=validate_config,
    default_config=default_config,
    knobs=(
        Knob(name="use_decode_kernel", values=None, binding=ParameterBinding.COMPILE),
        Knob(
            name="prefill_tile_m",
            values=None,
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"use_decode_kernel": False}),
            otherwise=0,
        ),
        Knob(
            name="fused_route_sum",
            values=None,
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"use_decode_kernel": False}),
            otherwise=False,
        ),
    ),
    candidate_contract_version=4,
    parameters=_parameters,
    materialize=_materialize,
)
