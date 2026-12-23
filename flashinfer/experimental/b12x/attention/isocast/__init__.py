# SPDX-FileCopyrightText: Copyright (c) 2026 Antonio Fiumano (repne_00603_12051)
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120/SM121 pure-CuTeDSL IsoCast v3 (Martingale Posterior Attention) paged KV engine.

Provides progressive 4-tier compressed paged KV attention (3.41x memory reduction
versus BF16, 1.70x versus FP8 at D=128) with zero CUDA C++ (.cu), NVRTC, or Ninja
build dependencies, exposing named presets (``fast``, ``balanced``, ``accurate``),
custom ``epsilon >= 0.0`` overrides (``0.0`` for dense 4-bit ceiling mode), both
512-token (16-cell) and 128-token (4-cell) physical page addressing, and
``torch.library.custom_op`` wrappers for ``torch.export`` and CUDAGraph capture.

Upstream algorithm and pure-CuTeDSL kernels by Antonio Fiumano
(repne_00603_12051): https://github.com/repne/isocast (Apache-2.0, commit b04d727).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..._lib.meta import OpMeta, Provenance, install_lazy_api

META = OpMeta(
    name="isocast",
    group="attention",
    api_style="oneshot",
    entry_points=(
        "DEFAULT_PRESET",
        "HELIOS_PAGE_CELLS",
        "IsoCastConfig",
        "PAGE_CELLS",
        "PRESET_CHOICES",
        "PRESET_EPSILON",
        "PagedIsoCastPool",
        "bisect_and_pack_paged",
        "clear_caches",
        "commit_and_pack_pages_128",
        "compute_sb0_gauge",
        "default_stride_m",
        "get_last_tier_fractions",
        "get_rademacher",
        "is_supported",
        "isocast_bytes_per_token",
        "isocast_compression_ratio_vs_bf16",
        "isocast_page_bytes",
        "isocast_page_plane_nbytes",
        "isocast_page_plane_specs",
        "make_paged_pool",
        "merge_attention_lse",
        "paged_decode",
        "paged_decode_with_local_merge",
        "pool_from_views",
        "prewarm",
        "resolve_isocast_config",
        "supports",
        "transform_exact",
    ),
    dtypes=("bf16", "isocast_v3"),
    provenance=Provenance(
        repo="https://github.com/repne/isocast",
        commit="b04d727",
        paths=("isocast_cutedsl.py",),
    ),
    test_path="tests/experimental/b12x/attention/test_isocast.py",
    since="1.4.0",
    recipes=("ergo", "inkling2"),
    notes=(
        "Pure-CuTeDSL SM120/SM121 IsoCast v3 (Martingale Posterior Attention) by "
        "Antonio Fiumano (repne_00603_12051). Supports D in (64, 128, 256), G in 1..8, "
        "page_cells in (4, 16), presets fast/balanced/accurate + custom epsilon >= 0.0, "
        "online-softmax LSE merge with per-token dynamic sinks, and CUDAGraph capture."
    ),
)

if TYPE_CHECKING:
    from .api import (  # noqa: F401
        DEFAULT_PRESET,
        HELIOS_PAGE_CELLS,
        IsoCastConfig,
        PAGE_CELLS,
        PRESET_CHOICES,
        PRESET_EPSILON,
        PagedIsoCastPool,
        bisect_and_pack_paged,
        clear_caches,
        commit_and_pack_pages_128,
        compute_sb0_gauge,
        default_stride_m,
        get_last_tier_fractions,
        get_rademacher,
        is_supported,
        isocast_bytes_per_token,
        isocast_compression_ratio_vs_bf16,
        isocast_page_bytes,
        isocast_page_plane_nbytes,
        isocast_page_plane_specs,
        make_paged_pool,
        merge_attention_lse,
        paged_decode,
        paged_decode_with_local_merge,
        pool_from_views,
        prewarm,
        resolve_isocast_config,
        supports,
        transform_exact,
    )

install_lazy_api(globals(), META)
