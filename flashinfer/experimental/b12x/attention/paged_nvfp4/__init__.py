# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 FP8-MMA chunked prefill attention over paged block-16 NVFP4 caches.

Provides ``PagedNVFP4PrefillKernel``: a warp-specialized FP8-MMA chunked
prefill kernel (4-producer/8-consumer for ``D=128``, 4-producer/4-consumer with
``stage_rows=16`` for ``D=256``) with producer-side NVFP4->E4M3 register
dequantization into XOR-swizzled E4M3 shared memory, ``page_size in (64, 128)``,
``kv_format in ("nvfp4_4o6k", "nvfp4_4o6kv")``, row/head sinks, sliding windows,
and factored relative bias.

Paged NVFP4 KV cache writes (``nvfp4_4o6k`` and ``nvfp4_4o6kv``) and split-KV
decode/verify
live in :mod:`b12x.attention.paged_kv_write` and
:mod:`b12x.attention.paged_decode`, sharing the same 4-tensor token-major cache
layout (``[pages, page_size, Hkv, D // 2]`` uint8 +
``[pages, page_size, Hkv, D // 16]`` E4M3 scales). See
``docs/design_docs/b12x_paged_nvfp4_kv_layout.md``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..._lib.meta import OpMeta, Provenance, install_lazy_api

META = OpMeta(
    name="paged_nvfp4",
    group="attention",
    api_style="planned",
    entry_points=(
        "Binding",
        "Caps",
        "PagedNVFP4Config",
        "PagedNVFP4Query",
        "Plan",
        "bind",
        "clear_caches",
        "is_supported",
        "plan",
        "run",
        "supports",
    ),
    dtypes=("nvfp4_4o6k", "nvfp4_4o6kv"),
    provenance=Provenance(
        repo="https://github.com/local-inference-lab/flashinfer",
        commit="local",
        paths=("flashinfer/experimental/b12x/attention/paged_nvfp4/",),
    ),
    test_path="tests/experimental/b12x/attention/test_paged_nvfp4.py",
    since="1.4.0",
    recipes=("dense", "msa_block_sparse"),
    notes=(
        "SM120 CuTe-DSL warp-specialized FP8-MMA chunked prefill attention "
        "(D=128 4P/8C, D=256 4P/4C, page_size in (64, 128)) over paged block-16 "
        "NVFP4 (nvfp4_4o6k and nvfp4_4o6kv) caches with row/head sinks, "
        "factored relative bias, and native MSA block-sparse selection."
    ),
)

if TYPE_CHECKING:
    from .api import (  # noqa: F401
        Binding,
        Caps,
        PagedNVFP4Config,
        PagedNVFP4Query,
        Plan,
        bind,
        clear_caches,
        is_supported,
        plan,
        run,
        supports,
    )

install_lazy_api(globals(), META)
