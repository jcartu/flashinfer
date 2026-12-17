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

"""Prepared lifecycle for SM120/SM121 persistent W4A8 and TrellisMX megakernels."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import torch

from b12x._lib.compile_plan import load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.program_cache import program_cache
from b12x._lib.scratch import scratch_buffer_spec, scratch_tensor
from b12x._lib.utils.device import get_active_sm_count
from b12x.preparation import FrozenMapping, MemoryRequirements, Plan
from b12x.preparation.types import require_prepared

from .._shared.kernels.persistent_layer._layout import materialize_default_executor
from .._shared.kernels.persistent_layer._push_v2 import push_v2_inbox_nbytes
from .._shared.kernels.trellismx_persistent_layer import (
    compile_trellismx_post_ffn,
    compile_trellismx_pre_ffn,
    launch_trellismx_post_ffn,
    launch_trellismx_pre_ffn,
    trellismx_persistent_layer_workspace_nbytes,
)
from .._shared.kernels.w4a8.weights import require_matching_w4a8_weight_pack
from .._shared.kernels.w4a8_persistent_ffn import (
    compile_w4a8_persistent_ffn,
    launch_w4a8_persistent_ffn,
    persistent_ffn_workspace_nbytes,
)
from .._shared.kernels.w4a8_persistent_layer import (
    compile_w4a8_persistent_layer,
    launch_w4a8_persistent_layer,
    persistent_layer_workspace_nbytes,
)
from ._tuning import (
    TUNING,
    PersistentConfig,
    PersistentQuery,
    min_grid_ctas,
    normalize_query,
    validate_config,
)


def workspace_nbytes_for_query(query: PersistentQuery) -> int:
    """Return the required 128-byte aligned workspace size in bytes for ``query``."""
    q = normalize_query(query)
    if q.kind == "w4a8_ffn":
        return int(persistent_ffn_workspace_nbytes(q.intermediate, q.max_rows))
    if q.kind == "w4a8_layer":
        return int(
            persistent_layer_workspace_nbytes(
                intermediate=q.intermediate,
                max_rows=q.max_rows,
                oa=q.oa,
                full_tail=(q.mode == "full_tail"),
            )
        )
    return int(
        trellismx_persistent_layer_workspace_nbytes(
            intermediate=q.intermediate,
            max_rows=q.max_rows,
            oa=q.oa,
            full_tail=(q.mode == "full_tail"),
        )
    )


def inbox_nbytes_for_query(query: PersistentQuery) -> int:
    """Return the Push-v2 peer inbox bytes required per GPU for ``query``."""
    q = normalize_query(query)
    return int(push_v2_inbox_nbytes(q.inbox_max_rows, q.world_size, q.hidden))


def _resolve_device_sm_count(device) -> int:
    identity = getattr(device, "identity", None)
    if identity is not None:
        return int(identity.sm_count)
    ordinal = getattr(device, "ordinal", None)
    if ordinal is not None and torch.cuda.is_available():
        return int(get_active_sm_count(ordinal))
    raise ValueError("device SM count is required to compile persistent megakernels")


@program_cache(scope="preparation")
def compile_persistent(
    query_payload: FrozenMapping,
    config_payload: FrozenMapping,
    sm_count: int,
    ordinal: int,
) -> dict[str, Any]:
    """Compile or fetch the cached persistent megakernel for ``(query, config, sm_count)``."""
    query = normalize_query(PersistentQuery(**dict(query_payload)))
    config = PersistentConfig.from_config(FrozenMapping(config_payload))
    validate_config(query, config)
    sms = int(sm_count)
    required = min_grid_ctas(query)
    if sms <= 0 or sms * config.ctas_per_sm < required:
        raise ValueError(
            f"grid_ctas={sms * config.ctas_per_sm} (sm_count={sms} * "
            f"ctas_per_sm={config.ctas_per_sm}) must be >= {required} "
            f"for kind={query.kind!r}, num_experts={query.num_experts}"
        )
    dev_idx = int(ordinal)

    with torch.cuda.device(dev_idx):
        if query.kind == "w4a8_ffn":
            compiled = compile_w4a8_persistent_ffn(
                dev_idx,
                num_experts=query.num_experts,
                top_k=query.top_k,
                hidden=query.hidden,
                intermediate=query.intermediate,
                max_rows=query.max_rows,
                ctas_per_sm=config.ctas_per_sm,
                sm_count=sms,
                use_pdl=query.use_pdl,
                score_func=query.score_func,
                csf_inline=query.csf_inline,
                world_size=query.world_size,
                fuse_post_mhc=query.fuse_post_mhc,
                two_shot_w1_min=query.two_shot_w1_min,
                inbox_max_rows=query.inbox_max_rows,
                weight_pack=query.weight_pack,
            )
        elif query.kind == "w4a8_layer":
            compiled = compile_w4a8_persistent_layer(
                mode=query.mode,
                num_experts=query.num_experts,
                top_k=query.top_k,
                hidden=query.hidden,
                intermediate=query.intermediate,
                oa=query.oa,
                max_rows=query.max_rows,
                ctas_per_sm=config.ctas_per_sm,
                sm_count=sms,
                use_pdl=query.use_pdl,
                score_func=query.score_func,
                csf_inline=query.csf_inline,
                world_size=query.world_size,
                fuse_post_mhc=query.fuse_post_mhc,
                two_shot_w0_min=query.two_shot_w0_min,
                two_shot_w1_min=query.two_shot_w1_min,
                inbox_max_rows=query.inbox_max_rows,
                weight_pack=query.weight_pack,
                device=dev_idx,
            )
        elif query.kind == "trellismx_pre_ffn":
            compiled = compile_trellismx_pre_ffn(
                mode=query.mode,
                num_experts=query.num_experts,
                top_k=query.top_k,
                hidden=query.hidden,
                intermediate=query.intermediate,
                oa=query.oa,
                max_rows=query.max_rows,
                ctas_per_sm=config.ctas_per_sm,
                sm_count=sms,
                use_pdl=query.use_pdl,
                score_func=query.score_func,
                world_size=query.world_size,
                p8_input_mode=query.p8_input_mode,
                two_shot_w0_min=query.two_shot_w0_min,
                inbox_max_rows=query.inbox_max_rows,
                device=dev_idx,
            )
        else:
            compiled = compile_trellismx_post_ffn(
                num_experts=query.num_experts,
                top_k=query.top_k,
                hidden=query.hidden,
                max_rows=query.max_rows,
                ctas_per_sm=config.ctas_per_sm,
                sm_count=sms,
                use_pdl=query.use_pdl,
                world_size=query.world_size,
                fp16_route_output=query.fp16_route_output,
                has_shared_out=query.has_shared_out,
                fuse_post_mhc=query.fuse_post_mhc,
                inbox_max_rows=query.inbox_max_rows,
                device=dev_idx,
            )
    return {"kernel": compiled}


_UNSUPPORTED_STEER_KWARGS: frozenset[str] = frozenset(
    {
        "steer_enabled",
        "steer_scale",
        "steer_alpha",
        "steer_dir",
        "steer_gain_delta",
    }
)


def _reject_steering_kwargs(kwargs: dict[str, Any]) -> None:
    bad = sorted(k for k in kwargs if k in _UNSUPPORTED_STEER_KWARGS)
    if bad:
        raise ValueError(
            "b12x.moe.persistent plan()/bind()/run() does not yet support inline "
            f"steering kwargs ({', '.join(bad)}); use compile_w4a8_persistent_layer / "
            "launch_w4a8_persistent_layer, compile_w4a8_persistent_ffn / "
            "launch_w4a8_persistent_ffn, or compile_trellismx_pre_ffn / "
            "launch_trellismx_pre_ffn directly"
        )


@dataclass(frozen=True)
class Binding:
    """Bound tensors and scratch workspace for one prepared persistent megakernel."""

    plan: Plan
    workspace: torch.Tensor
    kwargs: MappingProxyType[str, Any]
    _state: _PersistentState


@dataclass(frozen=True)
class _PersistentState:
    """Materialized execution state held on a prepared ``moe.persistent`` Plan."""

    query: PersistentQuery
    config: PersistentConfig
    sm_count: int
    device: torch.device
    compiled: Any
    workspace_nbytes: int

    @property
    def __b12x_dependencies__(self) -> tuple[Any, ...]:
        return (self.compiled,)

    def scratch_specs(self) -> tuple:
        return (
            scratch_buffer_spec(
                "workspace",
                nbytes=self.workspace_nbytes,
                device=self.device,
                alignment=128,
            ),
        )

    def _resolve_workspace(self, workspace) -> torch.Tensor:
        if isinstance(workspace, torch.Tensor):
            if workspace.device != self.device:
                raise ValueError(
                    f"workspace device {workspace.device} does not match prepared device {self.device}"
                )
            if not workspace.is_contiguous():
                raise ValueError("workspace tensor must be contiguous")
            if workspace.data_ptr() % 128 != 0:
                raise ValueError(
                    f"workspace tensor must be 128-byte aligned, got "
                    f"data_ptr={workspace.data_ptr()} (offset {workspace.data_ptr() % 128})"
                )
            if workspace.numel() * workspace.element_size() < self.workspace_nbytes:
                raise ValueError(
                    f"workspace too small: got {workspace.numel() * workspace.element_size()} B, "
                    f"need {self.workspace_nbytes} B"
                )
            return workspace
        return scratch_tensor(workspace, self.scratch_specs(), owner="moe.persistent")

    def bind(self, *, plan: Plan, scratch=(), workspace=None, **kwargs) -> Binding:
        _reject_steering_kwargs(kwargs)
        ws_source = scratch if workspace is None else workspace
        ws = self._resolve_workspace(ws_source)
        return Binding(
            plan=plan,
            workspace=ws,
            kwargs=MappingProxyType(dict(kwargs)),
            _state=self,
        )

    def run_direct(self, *, workspace: torch.Tensor, **kwargs):
        _reject_steering_kwargs(kwargs)
        ws = self._resolve_workspace(workspace)
        q = self.query
        cfg = self.config

        if q.kind == "w4a8_ffn":
            caller_pack = kwargs.pop("weight_pack", None)
            if caller_pack is not None:
                require_matching_w4a8_weight_pack(
                    q.weight_pack,
                    caller_pack,
                    context="moe.persistent(w4a8_ffn)",
                )
            return launch_w4a8_persistent_ffn(
                **kwargs,
                workspace=ws,
                top_k=q.top_k,
                intermediate=q.intermediate,
                max_rows=q.max_rows,
                ctas_per_sm=cfg.ctas_per_sm,
                sm_count=self.sm_count,
                use_pdl=q.use_pdl,
                score_func=q.score_func,
                csf_inline=q.csf_inline,
                allreduce_world_size=q.world_size,
                two_shot_w1_min=q.two_shot_w1_min,
                inbox_max_rows=q.inbox_max_rows,
                weight_pack=q.weight_pack,
                compiled=self.compiled,
            )
        if q.kind == "w4a8_layer":
            caller_pack = kwargs.pop("weight_pack", None)
            if caller_pack is not None:
                require_matching_w4a8_weight_pack(
                    q.weight_pack,
                    caller_pack,
                    context="moe.persistent(w4a8_layer)",
                )
            return launch_w4a8_persistent_layer(
                **kwargs,
                mode=q.mode,
                ws=ws,
                num_experts=q.num_experts,
                top_k=q.top_k,
                intermediate=q.intermediate,
                oa=q.oa,
                max_rows=q.max_rows,
                ctas_per_sm=cfg.ctas_per_sm,
                sm_count=self.sm_count,
                use_pdl=q.use_pdl,
                score_func=q.score_func,
                csf_inline=q.csf_inline,
                world_size=q.world_size,
                two_shot_w0_min=q.two_shot_w0_min,
                two_shot_w1_min=q.two_shot_w1_min,
                inbox_max_rows=q.inbox_max_rows,
                weight_pack=q.weight_pack,
                compiled=self.compiled,
            )
        if q.kind == "trellismx_pre_ffn":
            return launch_trellismx_pre_ffn(
                **kwargs,
                mode=q.mode,
                ws=ws,
                num_experts=q.num_experts,
                top_k=q.top_k,
                intermediate=q.intermediate,
                oa=q.oa,
                max_rows=q.max_rows,
                ctas_per_sm=cfg.ctas_per_sm,
                sm_count=self.sm_count,
                use_pdl=q.use_pdl,
                score_func=q.score_func,
                world_size=q.world_size,
                p8_input_mode=q.p8_input_mode,
                two_shot_w0_min=q.two_shot_w0_min,
                inbox_max_rows=q.inbox_max_rows,
                compiled=self.compiled,
            )
        return launch_trellismx_post_ffn(
            **kwargs,
            ws=ws,
            num_experts=q.num_experts,
            top_k=q.top_k,
            intermediate=q.intermediate,
            oa=q.oa,
            full_tail=(q.mode == "full_tail"),
            max_rows=q.max_rows,
            ctas_per_sm=cfg.ctas_per_sm,
            sm_count=self.sm_count,
            use_pdl=q.use_pdl,
            fp16_route_output=q.fp16_route_output,
            world_size=q.world_size,
            inbox_max_rows=q.inbox_max_rows,
            compiled=self.compiled,
        )

    def run(self, binding: Binding):
        if not isinstance(binding, Binding):
            raise TypeError("binding must be moe.persistent.Binding")
        if binding._state is not self:
            raise ValueError("binding belongs to a different prepared persistent plan")
        return self.run_direct(workspace=binding.workspace, **dict(binding.kwargs))


def describe_p8_persistent_contract(
    experts: object | None,
    tokens: int,
    *,
    config=None,
    p8_plan: Plan | None = None,
) -> dict[str, object] | None:
    """Inspect a TrellisMX P8 persistent-layer contract without compiling.

    Returns a dict with ``supports_prepacked_input``, ``p8_input_mode``,
    ``fp16_route_output``, and ``rp2_stride``, or ``None`` if no active P8
    attachment is present.

    When ``p8_plan`` is provided (a prepared single- or multi-bucket ``moe.decode``
    P8 plan), resolves the exact ``P8LaunchConfig`` selected for ``tokens`` so
    persistent Pre/Post plans match autotuned P8 arms. When ``p8_plan`` is
    omitted, evaluates ``config`` (or the untuned serving spec if ``None``).
    """
    from b12x.moe._shared.p8.plan import (
        arm_capabilities,
        arm_key,
        launch_spec,
        select_arm,
        use_fp16_route_output,
    )
    from b12x.moe.fused_moe.trellismx_p8 import trellismx_p8_attachment

    m = int(tokens)
    if p8_plan is not None:
        if config is not None:
            raise ValueError("pass at most one of config and p8_plan")
        state = require_prepared(p8_plan, "moe.decode")
        if hasattr(state, "for_tokens"):
            state = state.for_tokens(m)
        max_tokens = getattr(state, "max_tokens", None)
        if max_tokens is not None and not 0 < m <= int(max_tokens):
            raise ValueError(
                f"tokens={m} outside prepared P8 plan capacity 1..{int(max_tokens)}"
            )
        entry = getattr(state, "attachment", None)
        if entry is None:
            return None
        if experts is not None:
            state_experts = getattr(state, "experts", None)
            if (
                state_experts is not None
                and experts is not state_experts
                and experts is not getattr(state_experts, "_impl", None)
            ):
                raise ValueError("experts does not match prepared p8_plan")
        resolved_config = getattr(state, "config", None)
    else:
        if experts is None:
            return None
        entry = trellismx_p8_attachment(experts)
        if entry is None:
            return None
        resolved_config = config

    spec = launch_spec(entry.program_spec(), resolved_config)
    materialized, small_m = select_arm(spec, m)
    tile_m = arm_key(spec, materialized, small_m, expected_m=m)[2]
    is_rp2, is_m16_1plane, is_m64_prefill = arm_capabilities(
        spec, small_m=small_m, materialized=materialized, tile_m=tile_m
    )
    fp16_route_output = bool(use_fp16_route_output(spec, materialized, small_m, tile_m))
    supports_prepacked = bool(
        spec.full_coupled
        and spec.deterministic_output
        and (is_rp2 or is_m16_1plane or is_m64_prefill)
    )
    return {
        "supports_prepacked_input": supports_prepacked,
        "p8_input_mode": "rp2" if is_rp2 else "1plane",
        "fp16_route_output": fp16_route_output,
        "rp2_stride": int(spec.rp2_stride) if is_rp2 else 0,
    }


def make_plan(
    query: PersistentQuery,
    *,
    device: torch.device | str | int | None = None,
    invocation=FrozenMapping(),
    override: PersistentConfig | None = None,
) -> Plan:
    """Declare a ``PreparationSession`` Plan for one SM120/SM121 persistent megakernel."""
    normalized = normalize_query(query)
    invocation = FrozenMapping(invocation)
    if invocation:
        raise ValueError("persistent invocation parameters belong in PersistentQuery")
    if override is not None and not isinstance(override, PersistentConfig):
        raise TypeError("override must be PersistentConfig or None")

    encoded_query = FrozenMapping(TUNING.encode_query(normalized))
    ws_nbytes = workspace_nbytes_for_query(normalized)

    def compile_jobs(config: PersistentConfig, detected_device):
        sm_count = _resolve_device_sm_count(detected_device)
        return (
            CompileJob.create(
                "b12x.moe.persistent._preparation:compile_persistent",
                encoded_query,
                FrozenMapping(config.to_dict()),
                sm_count,
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def memory(config: PersistentConfig, detected_device):
        del config
        target = (
            torch.device("cuda", detected_device.ordinal)
            if getattr(detected_device, "ordinal", None) is not None
            else (
                torch.device(device) if device is not None else torch.device("cuda", 0)
            )
        )
        return MemoryRequirements(
            scratch=(
                scratch_buffer_spec(
                    "workspace",
                    nbytes=ws_nbytes,
                    device=target,
                    alignment=128,
                ),
            )
        )

    def materialize(selection, detected_device):
        sm_count = _resolve_device_sm_count(detected_device)
        ordinal = int(detected_device.ordinal)
        programs = compile_persistent(
            encoded_query,
            FrozenMapping(selection.config.to_dict()),
            sm_count,
            ordinal,
        )
        with torch.cuda.device(ordinal):
            load_programs(programs)
            compiled = programs["kernel"]
            if normalized.world_size > 1:
                materialize_default_executor(compiled)
        return _PersistentState(
            query=normalized,
            config=selection.config,
            sm_count=sm_count,
            device=torch.device("cuda", ordinal),
            compiled=compiled,
            workspace_nbytes=ws_nbytes,
        )

    resolved_device = (
        torch.device("cuda", device)
        if isinstance(device, int) and not isinstance(device, bool)
        else (torch.device(device) if device is not None else None)
    )
    return Plan(
        contract=TUNING,
        query=normalized,
        invocation=invocation,
        override=override,
        _compile_jobs=compile_jobs,
        _memory_requirements=memory,
        _materialize=materialize,
        _device=resolved_device,
    )


__all__ = [
    "Binding",
    "compile_persistent",
    "describe_p8_persistent_contract",
    "inbox_nbytes_for_query",
    "make_plan",
    "workspace_nbytes_for_query",
]
