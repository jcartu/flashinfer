# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Torch compiler custom op boundary for prepared SM120 fused MoE combine + residual + RMSNorm."""

from __future__ import annotations

import torch

from b12x.preparation.types import Plan, plan_from_handle, require_prepared

from .._fused_moe_combine_norm import (
    _bump_output_version,
    _check_autograd_contract,
    _check_no_neg_or_conj,
    _check_operand_types,
)
from ._preparation import validate_prepared_operands


def _resolve_fake_plan(plan_handle: int) -> tuple[Plan, torch.device]:
    plan = plan_from_handle(int(plan_handle))
    if not isinstance(plan, Plan):
        raise TypeError(f"moe.combine_norm requires a Plan, got {type(plan).__name__}")
    if plan.component_id != "moe.combine_norm":
        raise ValueError(f"plan belongs to {plan.component_id}, not moe.combine_norm")
    prepared = plan._prepared
    if prepared is not None and prepared.closed:
        raise RuntimeError("moe.combine_norm plan resources have been released")
    if prepared is not None:
        device = prepared.state.device
    elif plan._device is not None:
        device = torch.device(plan._device)
    else:
        raise RuntimeError("moe.combine_norm plan has no target device")
    if device.type != "cuda":
        raise ValueError("moe.combine_norm requires a CUDA device")
    return plan, device


@torch.library.custom_op(
    "b12x::fused_moe_combine_residual_norm",
    mutates_args=("output",),
)
def fused_moe_combine_residual_norm_op(
    plan_handle: int,
    expert_outputs: torch.Tensor,
    unpermute_indices: torch.Tensor,
    expert_weights: torch.Tensor,
    output: torch.Tensor,
    shared_expert: torch.Tensor | None,
    residual: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    eps: float,
) -> None:
    plan = plan_from_handle(plan_handle)
    require_prepared(plan, "moe.combine_norm", expert_outputs.device)._run_validated(
        expert_outputs,
        unpermute_indices,
        expert_weights,
        output,
        shared_expert=shared_expert,
        residual=residual,
        norm_weight=norm_weight,
        eps=eps,
    )


@fused_moe_combine_residual_norm_op.register_fake
def _fused_moe_combine_residual_norm_fake(
    plan_handle: int,
    expert_outputs: torch.Tensor,
    unpermute_indices: torch.Tensor,
    expert_weights: torch.Tensor,
    output: torch.Tensor,
    shared_expert: torch.Tensor | None,
    residual: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    eps: float,
) -> None:
    plan, device = _resolve_fake_plan(plan_handle)
    validate_prepared_operands(
        plan.query,
        device,
        expert_outputs,
        unpermute_indices,
        expert_weights,
        output,
        shared_expert=shared_expert,
        residual=residual,
        norm_weight=norm_weight,
        eps=eps,
        allow_meta=True,
        check_ptr=False,
    )


def _fused_moe_combine_residual_norm_autograd(
    keyset,
    plan_handle: int,
    expert_outputs: torch.Tensor,
    unpermute_indices: torch.Tensor,
    expert_weights: torch.Tensor,
    output: torch.Tensor,
    shared_expert: torch.Tensor | None,
    residual: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    eps: float,
) -> None:
    _check_operand_types(
        expert_outputs=expert_outputs,
        unpermute_indices=unpermute_indices,
        expert_weights=expert_weights,
        output=output,
        shared_expert=shared_expert,
        residual=residual,
        norm_weight=norm_weight,
    )
    _check_autograd_contract(
        output=output,
        inputs=(
            ("expert_outputs", expert_outputs),
            ("unpermute_indices", unpermute_indices),
            ("expert_weights", expert_weights),
            ("shared_expert", shared_expert),
            ("residual", residual),
            ("norm_weight", norm_weight),
        ),
    )
    _check_no_neg_or_conj(
        (
            ("expert_outputs", expert_outputs),
            ("unpermute_indices", unpermute_indices),
            ("expert_weights", expert_weights),
            ("output", output),
            ("shared_expert", shared_expert),
            ("residual", residual),
            ("norm_weight", norm_weight),
        )
    )
    with torch._C._AutoDispatchBelowAutograd():
        torch.ops.b12x.fused_moe_combine_residual_norm.default.redispatch(
            keyset & torch._C._after_autograd_keyset,
            plan_handle,
            expert_outputs,
            unpermute_indices,
            expert_weights,
            output,
            shared_expert,
            residual,
            norm_weight,
            eps,
        )


def _fused_moe_combine_residual_norm_adinplaceorview(
    keyset,
    plan_handle: int,
    expert_outputs: torch.Tensor,
    unpermute_indices: torch.Tensor,
    expert_weights: torch.Tensor,
    output: torch.Tensor,
    shared_expert: torch.Tensor | None,
    residual: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    eps: float,
) -> None:
    # Redispatch before bumping output._version so rejected launches (including
    # under inference_mode, FakeTensorMode, or raw custom-op calls) never mutate
    # output._version.
    torch.ops.b12x.fused_moe_combine_residual_norm.default.redispatch(
        keyset & torch._C._after_ADInplaceOrView_keyset,
        plan_handle,
        expert_outputs,
        unpermute_indices,
        expert_weights,
        output,
        shared_expert,
        residual,
        norm_weight,
        eps,
    )
    _bump_output_version(output)


def _fused_moe_combine_residual_norm_reject_neg_or_conj(
    plan_handle: int,
    expert_outputs: torch.Tensor,
    unpermute_indices: torch.Tensor,
    expert_weights: torch.Tensor,
    output: torch.Tensor,
    shared_expert: torch.Tensor | None,
    residual: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    eps: float,
) -> None:
    del plan_handle, eps
    _check_no_neg_or_conj(
        (
            ("expert_outputs", expert_outputs),
            ("unpermute_indices", unpermute_indices),
            ("expert_weights", expert_weights),
            ("output", output),
            ("shared_expert", shared_expert),
            ("residual", residual),
            ("norm_weight", norm_weight),
        )
    )
    raise ValueError("operands must not have lazy negative or conjugate bits set")


_AUTOGRAD_LIB = torch.library.Library("b12x", "IMPL")
_AUTOGRAD_LIB.impl(
    "fused_moe_combine_residual_norm",
    _fused_moe_combine_residual_norm_autograd,
    "Autograd",
    with_keyset=True,
    allow_override=True,
)
_AUTOGRAD_LIB.impl(
    "fused_moe_combine_residual_norm",
    _fused_moe_combine_residual_norm_adinplaceorview,
    "ADInplaceOrView",
    with_keyset=True,
    allow_override=True,
)
_AUTOGRAD_LIB.impl(
    "fused_moe_combine_residual_norm",
    _fused_moe_combine_residual_norm_reject_neg_or_conj,
    "Negative",
    allow_override=True,
)
_AUTOGRAD_LIB.impl(
    "fused_moe_combine_residual_norm",
    _fused_moe_combine_residual_norm_reject_neg_or_conj,
    "Conjugate",
    allow_override=True,
)
