"""Public planned API for :mod:`b12x.attention.qsa`."""

from __future__ import annotations

from ._contract import (
    _STABLE_TOPK_BLOCK as STABLE_TOPK_BLOCK,
    _run_attention as run_sharded_attention,
    Binding,
    CacheRequirements,
    Caps,
    DraftSelectionPlan,
    DraftSelectionReuse,
    DraftSelectionState,
    LocalSelection,
    attend,
    attend_reuse,
    bind,
    cache_requirements,
    draft_selection_plan,
    invocation_from_descriptors,
    invocation_from_tensors,
    is_supported,
    plan,
    run,
    select,
)
from ._kernels import (
    _prepare_index_query_kernel as prepare_index_query_kernel,
    launch_prepare_index_query,
    launch_score_representatives_tiled,
    launch_stabilize_topk,
    launch_stage_topk_carry,
    launch_topk_groups,
)
from ._score_cute import (
    compile_score_representatives,
    launch_score_representatives,
)
from ._draft_selection import build_anchor_union_selection
from ._score_grouped_cute import (
    QSA_GROUPED_SCORE_MAX_QUERIES,
    build_request_query_groups,
    compile_score_representatives_grouped,
    launch_score_representatives_grouped,
)
from ._sparse_gqa import (
    compile_sparse_paged_gqa,
    launch_sparse_paged_gqa,
)
from ._sparse_gqa_cute_config import split_row_limit
from ._stable_select_cute import (
    compile_stable_selection,
    launch_stable_selection,
)
from ._tuning import QsaConfig, QsaQuery
from b12x.preparation import Plan

__all__ = [
    "CacheRequirements",
    "Caps",
    "DraftSelectionPlan",
    "DraftSelectionReuse",
    "DraftSelectionState",
    "LocalSelection",
    "Plan",
    "Binding",
    "QsaConfig",
    "QsaQuery",
    "STABLE_TOPK_BLOCK",
    "cache_requirements",
    "QSA_GROUPED_SCORE_MAX_QUERIES",
    "build_anchor_union_selection",
    "build_request_query_groups",
    "compile_score_representatives",
    "compile_score_representatives_grouped",
    "compile_sparse_paged_gqa",
    "compile_stable_selection",
    "draft_selection_plan",
    "invocation_from_descriptors",
    "invocation_from_tensors",
    "launch_prepare_index_query",
    "launch_score_representatives",
    "launch_score_representatives_grouped",
    "launch_score_representatives_tiled",
    "launch_sparse_paged_gqa",
    "launch_stabilize_topk",
    "launch_stable_selection",
    "launch_stage_topk_carry",
    "launch_topk_groups",
    "plan",
    "bind",
    "prepare_index_query_kernel",
    "run",
    "run_sharded_attention",
    "select",
    "split_row_limit",
    "attend",
    "attend_reuse",
    "is_supported",
]
