# SPDX-FileCopyrightText: Copyright (c) 2026 Antonio Fiumano (repne_00603_12051)
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""IsoCast v3 presets, configuration resolution, and 6-plane memory accounting.

Upstream algorithm and pure-CuTeDSL SM120 kernels by Antonio Fiumano
(repne_00603_12051): https://github.com/repne/isocast (Apache-2.0, commit b04d727).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

import torch

UPSTREAM_REPO = "https://github.com/repne/isocast"
UPSTREAM_COMMIT = "b04d727"
UPSTREAM_AUTHOR = "Antonio Fiumano (repne_00603_12051)"

PRESET_CHOICES: tuple[str, ...] = ("fast", "balanced", "accurate")
DEFAULT_PRESET: str = "balanced"

# Exact IsoCast v3 paper presets (Martingale Posterior Attention tolerance eps):
#   accurate -> eps = 0.03 (tightest refinement bound, highest Tier-2/3 precision)
#   balanced -> eps = 0.10 (default operating point)
#   fast     -> eps = 0.20 (maximum Tier-0/1 skip rate)
# Custom epsilon = 0.0 activates the dense 4-bit ceiling mode.
PRESET_EPSILON: Mapping[str, float] = {
    "accurate": 0.03,
    "balanced": 0.10,
    "fast": 0.20,
}

# Frozen IsoCast v3 super-block / cell / routing constants (KERNEL_ABI.md).
CELL_SIZE: int = 32
PAGE_CELLS: int = 16
SUPPORTED_PAGE_CELLS: tuple[int, ...] = (4, 16)
PAGE_TOKENS: int = PAGE_CELLS * CELL_SIZE  # 512 tokens per super-block page
HELIOS_PAGE_CELLS: int = 4
HELIOS_PAGE_TOKENS: int = HELIOS_PAGE_CELLS * CELL_SIZE  # 128 tokens per Helios sub-page
SUPPORTED_HEAD_DIMS: tuple[int, ...] = (64, 128, 256)
MAX_GQA_GROUP: int = 8

KAPPA_T2: float = 2.0 * math.sqrt(2.0 * math.log(float(CELL_SIZE)))
MONO_ALPHA: float = 0.50
MONO_EPS_MULT: float = 2.0
DEFAULT_SINK_TOKENS: int = 4
DEFAULT_LOCAL_TOKENS: int = 128
DEFAULT_LAM_V: float = 0.75
DEFAULT_PHASE_CLUSTER: bool = True


def default_stride_m(head_dim: int) -> int:
    """Return the default stride-interleave factor for ``head_dim`` (1 for D=64, D//64 otherwise)."""
    validate_head_dim(head_dim)
    return 1 if head_dim == 64 else head_dim // 64


def validate_head_dim(head_dim: int) -> int:
    if type(head_dim) is not int or head_dim not in SUPPORTED_HEAD_DIMS:
        raise ValueError(
            f"IsoCast requires head_dim in {SUPPORTED_HEAD_DIMS}, got {head_dim!r}"
        )
    return head_dim


def validate_gqa_geometry(num_q_heads: int, num_kv_heads: int, head_dim: int) -> tuple[int, int, int, int]:
    """Validate GQA geometry against IsoCast v3 SM120 kernel constraints."""
    validate_head_dim(head_dim)
    if type(num_q_heads) is not int or num_q_heads <= 0:
        raise ValueError(f"IsoCast requires positive integer num_q_heads, got {num_q_heads!r}")
    if type(num_kv_heads) is not int or num_kv_heads <= 0:
        raise ValueError(f"IsoCast requires positive integer num_kv_heads, got {num_kv_heads!r}")
    if num_q_heads % num_kv_heads != 0:
        raise ValueError(
            f"IsoCast requires num_q_heads ({num_q_heads}) divisible by num_kv_heads ({num_kv_heads})"
        )
    group_size = num_q_heads // num_kv_heads
    if not 1 <= group_size <= MAX_GQA_GROUP:
        raise ValueError(
            f"IsoCast requires G = num_q_heads // num_kv_heads in [1, {MAX_GQA_GROUP}], got {group_size}"
        )
    return num_q_heads, num_kv_heads, group_size, head_dim


def validate_preset(preset: str) -> str:
    if not isinstance(preset, str) or preset not in PRESET_EPSILON:
        raise ValueError(
            f"unsupported IsoCast preset: {preset!r}; expected one of {PRESET_CHOICES}"
        )
    return preset


def validate_epsilon(epsilon: float) -> float:
    if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)):
        raise ValueError(f"IsoCast epsilon must be a finite float >= 0.0, got {epsilon!r}")
    value = float(epsilon)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"IsoCast epsilon must be finite and >= 0.0, got {epsilon!r}")
    return value


@dataclass(frozen=True)
class IsoCastConfig:
    """Resolved IsoCast v3 runtime configuration.

    Compatible with upstream ``cutedsl_v3_paged_decode`` via attributes
    ``eps``, ``kappa_t2``, ``mono_alpha``, and ``mono_eps_mult``.
    """

    preset: str = DEFAULT_PRESET
    eps: float = PRESET_EPSILON[DEFAULT_PRESET]
    epsilon_override: float | None = None
    kappa_t2: float = KAPPA_T2
    mono_alpha: float = MONO_ALPHA
    mono_eps_mult: float = MONO_EPS_MULT
    sink_tokens: int = DEFAULT_SINK_TOKENS
    local_tokens: int = DEFAULT_LOCAL_TOKENS
    lam_v: float = DEFAULT_LAM_V
    phase_cluster: bool = DEFAULT_PHASE_CLUSTER
    stride_m: int = 2

    def __post_init__(self) -> None:
        validate_preset(self.preset)
        validate_epsilon(self.eps)
        if self.epsilon_override is not None:
            validate_epsilon(self.epsilon_override)
        if not math.isfinite(self.kappa_t2) or self.kappa_t2 < 0.0:
            raise ValueError(f"kappa_t2 must be finite and >= 0, got {self.kappa_t2!r}")
        if not math.isfinite(self.mono_alpha) or self.mono_alpha < 0.0:
            raise ValueError(f"mono_alpha must be finite and >= 0, got {self.mono_alpha!r}")
        if not math.isfinite(self.mono_eps_mult) or self.mono_eps_mult < 0.0:
            raise ValueError(f"mono_eps_mult must be finite and >= 0, got {self.mono_eps_mult!r}")
        if type(self.sink_tokens) is not int or self.sink_tokens < 0:
            raise ValueError(f"sink_tokens must be a nonnegative int, got {self.sink_tokens!r}")
        if type(self.local_tokens) is not int or self.local_tokens < 0:
            raise ValueError(f"local_tokens must be a nonnegative int, got {self.local_tokens!r}")
        if type(self.stride_m) is not int or self.stride_m <= 0:
            raise ValueError(f"stride_m must be a positive int, got {self.stride_m!r}")

    @property
    def is_ceiling_mode(self) -> bool:
        """True when eps == 0.0 (dense 4-bit ceiling mode with zero pruning)."""
        return self.eps == 0.0

    @property
    def label(self) -> str:
        if self.epsilon_override is not None:
            return f"eps={self.eps:g}"
        return f"{self.preset}(eps={self.eps:g})"


def resolve_isocast_config(
    *,
    preset: str = DEFAULT_PRESET,
    epsilon: float | None = None,
    head_dim: int = 128,
    sink_tokens: int = DEFAULT_SINK_TOKENS,
    local_tokens: int = DEFAULT_LOCAL_TOKENS,
    lam_v: float = DEFAULT_LAM_V,
    phase_cluster: bool = DEFAULT_PHASE_CLUSTER,
    stride_m: int | None = None,
    kappa_t2: float = KAPPA_T2,
    mono_alpha: float = MONO_ALPHA,
    mono_eps_mult: float = MONO_EPS_MULT,
) -> IsoCastConfig:
    """Resolve an ``IsoCastConfig`` from a named preset and optional custom epsilon."""
    resolved_preset = validate_preset(preset)
    resolved_eps = PRESET_EPSILON[resolved_preset]
    eps_override = None
    if epsilon is not None:
        eps_override = validate_epsilon(epsilon)
        resolved_eps = eps_override
    resolved_stride = default_stride_m(head_dim) if stride_m is None else int(stride_m)
    return IsoCastConfig(
        preset=resolved_preset,
        eps=resolved_eps,
        epsilon_override=eps_override,
        kappa_t2=float(kappa_t2),
        mono_alpha=float(mono_alpha),
        mono_eps_mult=float(mono_eps_mult),
        sink_tokens=int(sink_tokens),
        local_tokens=int(local_tokens),
        lam_v=float(lam_v),
        phase_cluster=bool(phase_cluster),
        stride_m=resolved_stride,
    )


def p1_row_stride_bytes(head_dim: int) -> int:
    """Return the 128-byte-aligned Pass-1 per-cell row stride in bytes."""
    d = validate_head_dim(head_dim)
    return 2 * d + 8 * d + 64 + 64


def validate_page_cells(page_cells: int) -> int:
    if type(page_cells) is not int or page_cells not in SUPPORTED_PAGE_CELLS:
        raise ValueError(
            f"IsoCast requires page_cells in {SUPPORTED_PAGE_CELLS}, got {page_cells!r}"
        )
    return page_cells


def isocast_page_plane_specs(
    head_dim: int,
    kv_heads: int,
    *,
    page_cells: int = PAGE_CELLS,
) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    """Return per-page tensor shapes (excluding leading ``num_pages`` dim) and dtypes for all 6 planes."""
    d = validate_head_dim(head_dim)
    pc = validate_page_cells(page_cells)
    if type(kv_heads) is not int or kv_heads <= 0:
        raise ValueError(f"kv_heads must be a positive int, got {kv_heads!r}")
    p1_stride = p1_row_stride_bytes(d)
    return {
        "plane_p1": ((kv_heads, pc, p1_stride), torch.uint8),
        "cell_stats": ((kv_heads, pc, 4), torch.float16),
        "plane_mo": ((kv_heads, pc, d), torch.bfloat16),
        "plane_v": ((kv_heads, pc, d // 16, 2, 32), torch.int32),
        "s_V": ((kv_heads, pc, 32), torch.float16),
        "plane_k_lsb": ((kv_heads, pc, 2, d // 32, 32), torch.int32),
    }


def isocast_page_plane_nbytes(
    head_dim: int,
    kv_heads: int,
    *,
    page_cells: int = PAGE_CELLS,
) -> dict[str, int]:
    """Return exact byte sizes per physical page for each of the 6 IsoCast planes."""
    specs = isocast_page_plane_specs(head_dim, kv_heads, page_cells=page_cells)
    out: dict[str, int] = {}
    for name, (shape, dtype) in specs.items():
        numel = 1
        for dim in shape:
            numel *= dim
        out[name] = numel * dtype.itemsize
    return out


def isocast_page_bytes(
    head_dim: int,
    kv_heads: int,
    *,
    page_cells: int = PAGE_CELLS,
) -> int:
    """Return total packed bytes per physical IsoCast page across all 6 planes."""
    return sum(isocast_page_plane_nbytes(head_dim, kv_heads, page_cells=page_cells).values())


def isocast_bytes_per_token(head_dim: int, kv_heads: int = 1) -> float:
    """Return effective packed KV bytes per token (150.25 B/tok/kv_head at D=128)."""
    return isocast_page_bytes(head_dim, kv_heads, page_cells=PAGE_CELLS) / float(PAGE_TOKENS)


def isocast_compression_ratio_vs_bf16(head_dim: int) -> float:
    """Return BF16-KV / IsoCast-KV compression ratio (3.409x at D=128)."""
    d = validate_head_dim(head_dim)
    bf16_bytes_per_tok = 2 * d * 2  # K + V in BF16 (2 B/elem)
    return bf16_bytes_per_tok / isocast_bytes_per_token(d, kv_heads=1)


__all__ = [
    "CELL_SIZE",
    "DEFAULT_LAM_V",
    "DEFAULT_LOCAL_TOKENS",
    "DEFAULT_PHASE_CLUSTER",
    "DEFAULT_PRESET",
    "DEFAULT_SINK_TOKENS",
    "HELIOS_PAGE_CELLS",
    "HELIOS_PAGE_TOKENS",
    "IsoCastConfig",
    "KAPPA_T2",
    "MAX_GQA_GROUP",
    "MONO_ALPHA",
    "MONO_EPS_MULT",
    "PAGE_CELLS",
    "PAGE_TOKENS",
    "PRESET_CHOICES",
    "PRESET_EPSILON",
    "SUPPORTED_HEAD_DIMS",
    "SUPPORTED_PAGE_CELLS",
    "UPSTREAM_AUTHOR",
    "UPSTREAM_COMMIT",
    "UPSTREAM_REPO",
    "default_stride_m",
    "isocast_bytes_per_token",
    "isocast_compression_ratio_vs_bf16",
    "isocast_page_bytes",
    "isocast_page_plane_nbytes",
    "isocast_page_plane_specs",
    "p1_row_stride_bytes",
    "resolve_isocast_config",
    "validate_epsilon",
    "validate_gqa_geometry",
    "validate_head_dim",
    "validate_page_cells",
    "validate_preset",
]
