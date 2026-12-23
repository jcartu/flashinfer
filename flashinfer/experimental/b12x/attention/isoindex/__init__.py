# SPDX-FileCopyrightText: Copyright (c) 2026 Antonio Fiumano (repne / repne_00603_12051)
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""IsoIndex: Isotropic Bit-Plane Indexing for Sparse Attention on SM120.

Full credit for the IsoIndex formulation, Centered Bures gauge, nested bit-plane
codecs (2+2b / 2+4b), and pure-CuTeDSL SM120 kernels belongs to Antonio Fiumano
(``repne_00603_12051``, https://github.com/repne/isoindex, Apache-2.0).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..._lib.meta import OpMeta, Provenance, install_lazy_api

META = OpMeta(
    name="isoindex",
    group="attention",
    api_style="stateful",
    entry_points=(
        "DEFAULT_BUDGET_GROUPS",
        "DEFAULT_GROUP_SIZE",
        "DEFAULT_INDEX_HEAD_DIM",
        "ISOINDEX_PRESETS",
        "IsoIndexCacheRequirements",
        "IsoIndexConfig",
        "IsoIndexPresetSpec",
        "MAX_EPSILON_EXCLUSIVE",
        "MAX_Z_PARAM",
        "MIN_EPSILON",
        "PRESET_SPECS",
        "PreparedIsoIndexRunner",
        "PresetName",
        "allocate_pool",
        "allocate_workspace",
        "build_identity_gauge",
        "cache_requirements",
        "clear_caches",
        "commit_and_pack",
        "epsilon_to_z_param",
        "is_supported",
        "load_calibrated_gauge",
        "pack_groups",
        "pool_from_tensors",
        "resolve_isoindex_config",
        "select_positions",
        "select_positions_prefill",
        "sparse_attention_e2e",
        "z_param_to_epsilon",
    ),
    dtypes=("bf16", "fp8_e4m3"),
    recipes=("qwen38", "qwen4"),
    requires=("cutedsl",),
    provenance=Provenance(
        repo="https://github.com/repne/isoindex",
        commit="0d1c233",
        paths=(
            "isoindex_cutedsl.py",
            "isoindex_dsa_cutedsl.py",
        ),
    ),
    test_path="tests/experimental/b12x/attention/test_isoindex.py",
    since="1.4.0",
    notes=(
        "Isotropic bit-plane indexing for SM120 QSA (Qwen4/Qwen3.8) and modular "
        "64-head DSA drop-in. Credits: Antonio Fiumano (repne / repne_00603_12051, "
        "Apache-2.0). Upstream CuTeDSL kernels live in _upstream_qsa.py and "
        "_upstream_dsa.py for 1-file drop-in updates."
    ),
)

if TYPE_CHECKING:
    from .api import (
        DEFAULT_BUDGET_GROUPS,
        DEFAULT_GROUP_SIZE,
        DEFAULT_INDEX_HEAD_DIM,
        ISOINDEX_PRESETS,
        MAX_EPSILON_EXCLUSIVE,
        MAX_Z_PARAM,
        MIN_EPSILON,
        PRESET_SPECS,
        IsoIndexCacheRequirements,
        IsoIndexConfig,
        IsoIndexPresetSpec,
        PreparedIsoIndexRunner,
        PresetName,
        allocate_pool,
        allocate_workspace,
        build_identity_gauge,
        cache_requirements,
        clear_caches,
        commit_and_pack,
        epsilon_to_z_param,
        is_supported,
        load_calibrated_gauge,
        pack_groups,
        pool_from_tensors,
        resolve_isoindex_config,
        select_positions,
        select_positions_prefill,
        sparse_attention_e2e,
        z_param_to_epsilon,
    )

install_lazy_api(globals(), META)
