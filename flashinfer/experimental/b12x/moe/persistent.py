"""Public boundary for SM120 CuTe DSL persistent FFN and full-layer megakernels.

Re-exports the supported persistent W4A8 FFN, W4A8 full-layer, and TrellisMX
Pre/Post-FFN persistent layer entry points without exposing private
``b12x.moe._shared.kernels.*`` paths. Submodule imports are deferred until
first attribute lookup so importing ``b12x.moe`` stays lightweight.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

# Lazy re-exports in __getattr__() dispatch exclusively across these modules.
__b12x_source_dependencies__ = (
    "._shared.kernels.persistent_layer._chrono_prefetch",
    "._shared.kernels.trellismx_persistent_layer",
    "._shared.kernels.w4a8_persistent_ffn",
    "._shared.kernels.w4a8_persistent_layer",
)

_EXPORTS: dict[str, tuple[str, str]] = {
    # CHRONO-EXPERT AllReduce-bubble SM120 L2 expert pre-warm
    "CHRONO_DEFAULT_L2_BUDGET_BYTES": (
        "._shared.kernels.persistent_layer._chrono_prefetch",
        "CHRONO_DEFAULT_L2_BUDGET_BYTES",
    ),
    "CHRONO_PREFETCH_MODES": (
        "._shared.kernels.persistent_layer._chrono_prefetch",
        "CHRONO_PREFETCH_MODES",
    ),
    "ChronoPrewarmPlan": (
        "._shared.kernels.persistent_layer._chrono_prefetch",
        "ChronoPrewarmPlan",
    ),
    "compile_chrono_expert_l2_prewarm": (
        "._shared.kernels.persistent_layer._chrono_prefetch",
        "compile_chrono_expert_l2_prewarm",
    ),
    "compute_chrono_prewarm_plan": (
        "._shared.kernels.persistent_layer._chrono_prefetch",
        "compute_chrono_prewarm_plan",
    ),
    "launch_chrono_expert_l2_prewarm": (
        "._shared.kernels.persistent_layer._chrono_prefetch",
        "launch_chrono_expert_l2_prewarm",
    ),
    "w4a8_expert_w13_stride_bytes": (
        "._shared.kernels.persistent_layer._chrono_prefetch",
        "w4a8_expert_w13_stride_bytes",
    ),
    # W4A8 persistent FFN megakernel
    "PERSISTENT_FFN_HIDDEN": (
        "._shared.kernels.w4a8_persistent_ffn",
        "PERSISTENT_FFN_HIDDEN",
    ),
    "PERSISTENT_FFN_MAX_ROWS": (
        "._shared.kernels.w4a8_persistent_ffn",
        "PERSISTENT_FFN_MAX_ROWS",
    ),
    "PERSISTENT_FFN_SUPPORTED_INTERS": (
        "._shared.kernels.w4a8_persistent_ffn",
        "PERSISTENT_FFN_SUPPORTED_INTERS",
    ),
    # Explicit alias of resolve_layer_max_rows for FFN-only callers.
    "resolve_regime_max_rows": (
        "._shared.kernels.w4a8_persistent_layer",
        "resolve_layer_max_rows",
    ),
    "compile_w4a8_persistent_ffn": (
        "._shared.kernels.w4a8_persistent_ffn",
        "compile_w4a8_persistent_ffn",
    ),
    "launch_w4a8_persistent_ffn": (
        "._shared.kernels.w4a8_persistent_ffn",
        "launch_w4a8_persistent_ffn",
    ),
    "persistent_ffn_workspace_nbytes": (
        "._shared.kernels.w4a8_persistent_ffn",
        "persistent_ffn_workspace_nbytes",
    ),
    # W4A8 full-tail persistent layer megakernel
    "LAYER_HIDDEN": (
        "._shared.kernels.w4a8_persistent_layer",
        "LAYER_HIDDEN",
    ),
    "LAYER_MAX_ROWS": (
        "._shared.kernels.w4a8_persistent_layer",
        "LAYER_MAX_ROWS",
    ),
    "LAYER_ROPE_DIM": (
        "._shared.kernels.w4a8_persistent_layer",
        "LAYER_ROPE_DIM",
    ),
    "LAYER_SUPPORTED_INTERS": (
        "._shared.kernels.w4a8_persistent_layer",
        "LAYER_SUPPORTED_INTERS",
    ),
    "LAYER_SUPPORTED_OA": (
        "._shared.kernels.w4a8_persistent_layer",
        "LAYER_SUPPORTED_OA",
    ),
    "PUSH_V2_SUPPORTED_WORLD_SIZES": (
        "._shared.kernels.w4a8_persistent_layer",
        "PUSH_V2_SUPPORTED_WORLD_SIZES",
    ),
    "allocate_persistent_layer_inbox": (
        "._shared.kernels.w4a8_persistent_layer",
        "allocate_persistent_layer_inbox",
    ),
    "compile_w4a8_persistent_layer": (
        "._shared.kernels.w4a8_persistent_layer",
        "compile_w4a8_persistent_layer",
    ),
    "default_oa_for_intermediate": (
        "._shared.kernels.w4a8_persistent_layer",
        "default_oa_for_intermediate",
    ),
    "launch_w4a8_persistent_layer": (
        "._shared.kernels.w4a8_persistent_layer",
        "launch_w4a8_persistent_layer",
    ),
    "pack_peer_ptrs_tensor": (
        "._shared.kernels.w4a8_persistent_layer",
        "pack_peer_ptrs_tensor",
    ),
    "persistent_layer_inbox_nbytes": (
        "._shared.kernels.w4a8_persistent_layer",
        "persistent_layer_inbox_nbytes",
    ),
    "persistent_layer_workspace_nbytes": (
        "._shared.kernels.w4a8_persistent_layer",
        "persistent_layer_workspace_nbytes",
    ),
    "resolve_layer_max_rows": (
        "._shared.kernels.w4a8_persistent_layer",
        "resolve_layer_max_rows",
    ),
    # TrellisMX Pre/Post-FFN persistent layer megakernels
    "TRELLISMX_SUPPORTED_INTERS": (
        "._shared.kernels.trellismx_persistent_layer",
        "TRELLISMX_SUPPORTED_INTERS",
    ),
    "TRELLISMX_SUPPORTED_OA": (
        "._shared.kernels.trellismx_persistent_layer",
        "TRELLISMX_SUPPORTED_OA",
    ),
    "TRELLISMX_SUPPORTED_WORLD_SIZES": (
        "._shared.kernels.trellismx_persistent_layer",
        "TRELLISMX_SUPPORTED_WORLD_SIZES",
    ),
    "compile_trellismx_pre_ffn": (
        "._shared.kernels.trellismx_persistent_layer",
        "compile_trellismx_pre_ffn",
    ),
    "compile_trellismx_post_ffn": (
        "._shared.kernels.trellismx_persistent_layer",
        "compile_trellismx_post_ffn",
    ),
    "default_trellismx_oa_for_intermediate": (
        "._shared.kernels.trellismx_persistent_layer",
        "default_trellismx_oa_for_intermediate",
    ),
    "launch_trellismx_pre_ffn": (
        "._shared.kernels.trellismx_persistent_layer",
        "launch_trellismx_pre_ffn",
    ),
    "launch_trellismx_post_ffn": (
        "._shared.kernels.trellismx_persistent_layer",
        "launch_trellismx_post_ffn",
    ),
    "trellismx_persistent_layer_workspace_nbytes": (
        "._shared.kernels.trellismx_persistent_layer",
        "trellismx_persistent_layer_workspace_nbytes",
    ),
}

if TYPE_CHECKING:
    from ._shared.kernels.persistent_layer._chrono_prefetch import (  # noqa: F401
        CHRONO_DEFAULT_L2_BUDGET_BYTES,
        CHRONO_PREFETCH_MODES,
        ChronoPrewarmPlan,
        compile_chrono_expert_l2_prewarm,
        compute_chrono_prewarm_plan,
        launch_chrono_expert_l2_prewarm,
        w4a8_expert_w13_stride_bytes,
    )
    from ._shared.kernels.trellismx_persistent_layer import (  # noqa: F401
        TRELLISMX_SUPPORTED_INTERS,
        TRELLISMX_SUPPORTED_OA,
        TRELLISMX_SUPPORTED_WORLD_SIZES,
        compile_trellismx_post_ffn,
        compile_trellismx_pre_ffn,
        default_trellismx_oa_for_intermediate,
        launch_trellismx_post_ffn,
        launch_trellismx_pre_ffn,
        trellismx_persistent_layer_workspace_nbytes,
    )
    from ._shared.kernels.w4a8_persistent_ffn import (  # noqa: F401
        PERSISTENT_FFN_HIDDEN,
        PERSISTENT_FFN_MAX_ROWS,
        PERSISTENT_FFN_SUPPORTED_INTERS,
        compile_w4a8_persistent_ffn,
        launch_w4a8_persistent_ffn,
        persistent_ffn_workspace_nbytes,
    )
    from ._shared.kernels.w4a8_persistent_layer import (  # noqa: F401
        LAYER_HIDDEN,
        LAYER_MAX_ROWS,
        LAYER_ROPE_DIM,
        LAYER_SUPPORTED_INTERS,
        LAYER_SUPPORTED_OA,
        PUSH_V2_SUPPORTED_WORLD_SIZES,
        allocate_persistent_layer_inbox,
        compile_w4a8_persistent_layer,
        default_oa_for_intermediate,
        launch_w4a8_persistent_layer,
        pack_peer_ptrs_tensor,
        persistent_layer_inbox_nbytes,
        persistent_layer_workspace_nbytes,
        resolve_layer_max_rows,
        resolve_layer_max_rows as resolve_regime_max_rows,
    )


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_path, attr_name = target
    module = importlib.import_module(module_path, __package__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(_EXPORTS)


__all__ = list(_EXPORTS)
