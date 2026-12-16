# Copyright (c) 2026 by the b12x authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared native CuTe DSL building blocks for SM120 persistent FFN and full-tail layer megakernels."""

from ._attn_tail import (
    run_mix_tile,
    run_owna_slice,
    run_woa_tile,
    run_wob_tile,
    run_xa_chunk,
    run_xnorm_and_quant_task,
)
from ._csf import CSF_INLINE_SUPPORTS_BRANCHLESS, make_csf_readers
from ._layout import (
    CTRL_WORDS,
    LAYER_HC,
    LAYER_HDIM,
    LAYER_HIDDEN,
    LAYER_MAX_ROWS,
    LAYER_MIX,
    LAYER_OAK,
    LAYER_ROPE_DIM,
    LAYER_ROPE_HALF,
    LAYER_SUPPORTED_INTERS,
    LAYER_SUPPORTED_MAX_ROWS,
    LAYER_SUPPORTED_MODES,
    LAYER_SUPPORTED_OA,
    default_oa_for_intermediate,
    attach_compiled_meta,
    materialize_default_executor,
    persistent_layer_workspace_layout,
    persistent_layer_workspace_nbytes,
    resolve_cuda_device_index,
    resolve_layer_max_rows,
    validate_compiled_meta,
    validate_full_tail_attn_inputs,
    validate_positions_tensor,
    validate_rank_and_world_size,
    validate_sh_dn_k_stride,
    validate_steering_inputs,
)
from ._push_v2 import (
    PUSH_V2_CHUNK_COLS,
    PUSH_V2_CHUNK_VECS,
    PUSH_V2_CHUNKS,
    PUSH_V2_CTRL_EPOCH_W0_OFF,
    PUSH_V2_CTRL_EPOCH_W1_OFF,
    PUSH_V2_CTRL_TAIL_BYTES,
    PUSH_V2_HIDDEN,
    PUSH_V2_SUPPORTED_WORLD_SIZES,
    PUSH_V2_TWO_SHOT_MIN_M,
    PUSH_V2_TWO_SHOT_W0_MIN_M,
    PUSH_V2_TWO_SHOT_W1_MIN_M,
    allocate_push_v2_inbox,
    finalize_steer_coeffs,
    pack_peer_ptrs_tensor,
    push_v2_inbox_ctrl_offset,
    push_v2_inbox_nbytes,
    push_v2_slot_nbytes,
)

__all__ = [
    "CSF_INLINE_SUPPORTS_BRANCHLESS",
    "CTRL_WORDS",
    "LAYER_HC",
    "LAYER_HDIM",
    "LAYER_HIDDEN",
    "LAYER_MAX_ROWS",
    "LAYER_MIX",
    "LAYER_OAK",
    "LAYER_ROPE_DIM",
    "LAYER_ROPE_HALF",
    "LAYER_SUPPORTED_INTERS",
    "LAYER_SUPPORTED_MAX_ROWS",
    "LAYER_SUPPORTED_MODES",
    "LAYER_SUPPORTED_OA",
    "PUSH_V2_CHUNKS",
    "PUSH_V2_CHUNK_COLS",
    "PUSH_V2_CHUNK_VECS",
    "PUSH_V2_CTRL_EPOCH_W0_OFF",
    "PUSH_V2_CTRL_EPOCH_W1_OFF",
    "PUSH_V2_CTRL_TAIL_BYTES",
    "PUSH_V2_HIDDEN",
    "PUSH_V2_SUPPORTED_WORLD_SIZES",
    "PUSH_V2_TWO_SHOT_MIN_M",
    "PUSH_V2_TWO_SHOT_W0_MIN_M",
    "PUSH_V2_TWO_SHOT_W1_MIN_M",
    "allocate_push_v2_inbox",
    "attach_compiled_meta",
    "default_oa_for_intermediate",
    "finalize_steer_coeffs",
    "make_csf_readers",
    "materialize_default_executor",
    "pack_peer_ptrs_tensor",
    "persistent_layer_workspace_layout",
    "persistent_layer_workspace_nbytes",
    "push_v2_inbox_ctrl_offset",
    "push_v2_inbox_nbytes",
    "push_v2_slot_nbytes",
    "resolve_cuda_device_index",
    "resolve_layer_max_rows",
    "run_mix_tile",
    "run_owna_slice",
    "run_woa_tile",
    "run_wob_tile",
    "run_xa_chunk",
    "run_xnorm_and_quant_task",
    "validate_compiled_meta",
    "validate_full_tail_attn_inputs",
    "validate_positions_tensor",
    "validate_rank_and_world_size",
    "validate_sh_dn_k_stride",
    "validate_steering_inputs",
]
