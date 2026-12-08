"""SM120 CuTe-DSL fused multi-LoRA SGMV/BGMV with PDL chaining.

Two-stage heterogeneous multi-adapter LoRA projection:

1. ``lora_shrink_sm120``: ``h[t, r] = sum_k x[t, k] * A[slot[t], r, k]``
2. ``lora_expand_add_sm120``: ``y[t, n] += scale[t] * sum_r h[t, r] * B[slot[t], ...]``

Tokens with ``slot_ids[t] < 0`` (base model) or ``scales[t] == 0.0`` are
skipped with zero weight loads and bit-exact preservation of ``y[t]``.
Supports both stacked adapter pools (``[S, R, K]`` / ``[S, N, R]`` or
``[S, R, N]``) and flat byte-addressed ``DEVICE_POOL`` slabs, and is fully
CUDA-graph capture and replay safe.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..._lib.meta import OpMeta, Provenance, install_lazy_api

META = OpMeta(
    name="lora_sgmv",
    group="gemm",
    api_style="planned",
    entry_points=(
        "Plan",
        "LoraSgmvQuery",
        "LoraSgmvState",
        "TUNING",
        "plan",
        "query_from_call",
        "query_from_slab_call",
        "run",
        "run_slab",
        "lora_shrink_sm120",
        "lora_expand_add_sm120",
        "lora_sgmv_add",
        "lora_sgmv_add_slab",
        "is_supported",
        "clear_caches",
    ),
    dtypes=("bf16",),
    provenance=Provenance(
        repo="https://github.com/local-inference-lab/flashinfer",
        commit="36048656e1ba94e32ddc4fb8c7d52a1a678da2e2",
        paths=(
            "flashinfer/experimental/b12x/gemm/lora_sgmv/_kernels.py",
            "flashinfer/experimental/b12x/gemm/lora_sgmv/_preparation.py",
            "flashinfer/experimental/b12x/gemm/lora_sgmv/api.py",
        ),
    ),
    test_path="tests/experimental/b12x/gemm/test_lora_sgmv.py",
    since="1.0.2",
)

if TYPE_CHECKING:
    from .api import (  # noqa: F401
        LoraSgmvQuery,
        LoraSgmvState,
        Plan,
        TUNING,
        clear_caches,
        is_supported,
        lora_expand_add_sm120,
        lora_sgmv_add,
        lora_sgmv_add_slab,
        lora_shrink_sm120,
        plan,
        query_from_call,
        query_from_slab_call,
        run,
        run_slab,
    )

install_lazy_api(globals(), META)
