# SPDX-FileCopyrightText: Copyright (c) 2026 Antonio Fiumano (repne / repne_00603_12051)
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Paper presets and epsilon-tolerance calibration for IsoIndex.

Algorithm, Centered Bures gauge, nested bit-plane codecs (2+2b / 2+4b), and
Kink-Corrected Bachelier-Stein screening are credited to Antonio Fiumano
(``repne_00603_12051``, https://github.com/repne/isoindex, Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

PresetName = Literal["fast", "balanced", "accurate"]
ISOINDEX_PRESETS: tuple[PresetName, ...] = ("fast", "balanced", "accurate")

# Standard normal survival tolerance bounds for custom --isoindex-epsilon.
# epsilon = 1 - Phi(z_param) is the one-sided Bachelier-Stein tail tolerance:
# smaller epsilon -> larger z_param -> wider safety margin and higher recall.
MIN_EPSILON: float = 0.0
MAX_EPSILON_EXCLUSIVE: float = 0.5
MAX_Z_PARAM: float = 4.0

# Exact Qwen4 QSA geometry constants from repne/isoindex.
DEFAULT_INDEX_HEAD_DIM: int = 128
DEFAULT_GROUP_SIZE: int = 4
DEFAULT_BUDGET_GROUPS: int = 512
SUPPORTED_PAGE_SIZE_GROUPS: tuple[int, ...] = (16, 32)
SUPPORTED_LSB_BITS: tuple[int, ...] = (2, 4)


@dataclass(frozen=True)
class IsoIndexPresetSpec:
    """Paper operating point mapping a preset name to bit-plane width and safety z."""

    name: PresetName
    lsb_bits: int
    z_param: float
    default_epsilon: float
    description: str


PRESET_SPECS: dict[PresetName, IsoIndexPresetSpec] = {
    "fast": IsoIndexPresetSpec(
        name="fast",
        lsb_bits=2,
        z_param=1.0,
        default_epsilon=0.5 * math.erfc(1.0 / math.sqrt(2.0)),
        description="2+2b bit-plane codec (16.5 B/tok/L, 3.88x vs BF16), z=1.0",
    ),
    "balanced": IsoIndexPresetSpec(
        name="balanced",
        lsb_bits=4,
        z_param=1.0,
        default_epsilon=0.5 * math.erfc(1.0 / math.sqrt(2.0)),
        description="2+4b bit-plane codec (24.5 B/tok/L, 2.61x vs BF16), z=1.0",
    ),
    "accurate": IsoIndexPresetSpec(
        name="accurate",
        lsb_bits=4,
        z_param=1.5,
        default_epsilon=0.5 * math.erfc(1.5 / math.sqrt(2.0)),
        description="2+4b bit-plane codec (24.5 B/tok/L, 2.61x vs BF16), z=1.5",
    ),
}


def _normal_ppf(p: float) -> float:
    """Inverse standard normal CDF Phi^{-1}(p) for p in (0.5, 1.0) via Acklam's rational approximation.

    Max relative error < 1.15e-9 across the entire (0, 1) domain, pure stdlib math.
    """
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    p_low = 0.02425
    p_high = 1.0 - p_low
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p <= p_high:
        q = p - 0.5
        r = q * q
        return (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


def epsilon_to_z_param(epsilon: float) -> float:
    """Convert one-sided screening error tolerance ``epsilon`` in ``[0.0, 0.5)`` to ``z_param``.

    Maps ``epsilon = 1 - Phi(z)`` via ``z = Phi^{-1}(1 - epsilon)``, clamped to
    ``MAX_Z_PARAM`` (4.0) when ``epsilon == 0.0`` (conservative ceiling).
    """
    if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)):
        raise TypeError(f"isoindex epsilon must be a real float, got {type(epsilon).__name__}")
    eps = float(epsilon)
    if not math.isfinite(eps) or eps < MIN_EPSILON or eps >= MAX_EPSILON_EXCLUSIVE:
        raise ValueError(
            f"isoindex epsilon must be finite and in [{MIN_EPSILON}, {MAX_EPSILON_EXCLUSIVE}), got {epsilon!r}"
        )
    if eps == 0.0:
        return MAX_Z_PARAM
    if eps < 0.02425:
        # Compute upper-tail quantile directly from survival probability eps so
        # ultra-small epsilons (e.g. 1e-20) never lose precision in (1.0 - eps).
        z = -_normal_ppf(eps)
    else:
        z = _normal_ppf(1.0 - eps)
    return min(max(z, 0.0), MAX_Z_PARAM)


def z_param_to_epsilon(z_param: float) -> float:
    """Convert a nonnegative screening ``z_param`` back to one-sided tail tolerance ``1 - Phi(z)``."""
    return 0.5 * math.erfc(float(z_param) / math.sqrt(2.0))


@dataclass(frozen=True)
class IsoIndexConfig:
    """Resolved IsoIndex configuration for SM120 QSA/DSA execution."""

    preset: PresetName = "balanced"
    epsilon: float | None = None
    lsb_bits: int = 4
    z_param: float = 1.0
    page_size_groups: int = 16
    budget_groups: int = DEFAULT_BUDGET_GROUPS
    group_size: int = DEFAULT_GROUP_SIZE
    index_head_dim: int = DEFAULT_INDEX_HEAD_DIM

    def __post_init__(self) -> None:
        if self.preset not in PRESET_SPECS:
            raise ValueError(
                f"isoindex preset must be one of {ISOINDEX_PRESETS}, got {self.preset!r}"
            )
        if self.lsb_bits not in SUPPORTED_LSB_BITS:
            raise ValueError(
                f"isoindex lsb_bits must be one of {SUPPORTED_LSB_BITS}, got {self.lsb_bits!r}"
            )
        if self.page_size_groups not in SUPPORTED_PAGE_SIZE_GROUPS:
            raise ValueError(
                f"isoindex page_size_groups must be one of {SUPPORTED_PAGE_SIZE_GROUPS}, "
                f"got {self.page_size_groups!r}"
            )
        if self.group_size != DEFAULT_GROUP_SIZE:
            raise ValueError(f"isoindex group_size must be {DEFAULT_GROUP_SIZE}, got {self.group_size!r}")
        if self.index_head_dim != DEFAULT_INDEX_HEAD_DIM:
            raise ValueError(
                f"isoindex index_head_dim must be {DEFAULT_INDEX_HEAD_DIM}, got {self.index_head_dim!r}"
            )
        if not math.isfinite(self.z_param) or self.z_param < 0.0 or self.z_param > MAX_Z_PARAM:
            raise ValueError(f"isoindex z_param must be in [0.0, {MAX_Z_PARAM}], got {self.z_param!r}")

    @property
    def msb_bytes_per_group(self) -> int:
        return (self.index_head_dim * 2) // 8  # 32 bytes (2 bits/dim)

    @property
    def scale_bytes_per_group(self) -> int:
        return 2  # FP16 s2

    @property
    def lsb_bytes_per_group(self) -> int:
        return (self.index_head_dim * self.lsb_bits) // 8  # 32B (2+2b) or 64B (2+4b)

    @property
    def bytes_per_group(self) -> int:
        return self.msb_bytes_per_group + self.scale_bytes_per_group + self.lsb_bytes_per_group

    @property
    def bytes_per_page(self) -> int:
        return self.page_size_groups * self.bytes_per_group

    @property
    def bytes_per_token(self) -> float:
        return self.bytes_per_group / self.group_size

    @property
    def bf16_bytes_per_page(self) -> int:
        return self.page_size_groups * self.index_head_dim * 2

    @property
    def saved_bytes_per_page(self) -> int:
        return self.bf16_bytes_per_page - self.bytes_per_page

    @property
    def compression_ratio_vs_bf16(self) -> float:
        return self.bf16_bytes_per_page / self.bytes_per_page

    @property
    def effective_epsilon(self) -> float:
        return self.epsilon if self.epsilon is not None else z_param_to_epsilon(self.z_param)


def resolve_isoindex_config(
    preset: str = "balanced",
    *,
    epsilon: float | None = None,
    page_size_groups: int = 16,
    budget_groups: int = DEFAULT_BUDGET_GROUPS,
) -> IsoIndexConfig:
    """Resolve an ``IsoIndexConfig`` from a paper preset and optional custom ``epsilon``."""
    if preset not in PRESET_SPECS:
        raise ValueError(f"isoindex preset must be one of {ISOINDEX_PRESETS}, got {preset!r}")
    spec = PRESET_SPECS[preset]
    z_param = spec.z_param if epsilon is None else epsilon_to_z_param(epsilon)
    return IsoIndexConfig(
        preset=spec.name,
        epsilon=None if epsilon is None else float(epsilon),
        lsb_bits=spec.lsb_bits,
        z_param=z_param,
        page_size_groups=int(page_size_groups),
        budget_groups=int(budget_groups),
    )
