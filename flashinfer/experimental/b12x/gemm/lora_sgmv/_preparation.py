# SPDX-License-Identifier: Apache-2.0
"""Prepared declarations and caching for SM120 multi-LoRA SGMV/BGMV."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

from b12x._lib.compile_plan import attach_programs, load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.program_cache import program_cache
from b12x._lib.scratch import ScratchBufferSpec
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x.preparation import (
    FrozenMapping,
    MemoryRequirements,
    Plan,
    make_fixed_contract,
)

_PDL_ENV_VAR = "B12X_LORA_SGMV_PDL"
_EXPAND_DECODE_MAX_T = 16
_VALID_B_LAYOUTS = ("nr", "rn")


def use_decode_shrink(num_tokens: int, rank: int) -> bool:
    """Select 128-bit vectorized GEMV vs Tensor-Core SGMV for Stage 1 shrink."""
    return num_tokens <= 64 or num_tokens * rank <= 8192


def use_decode_expand(num_tokens: int) -> bool:
    """Select vectorized decode vs Tensor-Core SGMV for Stage 2 expand-add."""
    return num_tokens <= _EXPAND_DECODE_MAX_T


def pdl_enabled(device_index: int | None) -> bool:
    """Return whether SM120 PDL chaining is enabled for multi-LoRA SGMV."""
    return sm120_consumer_pdl_enabled(device_index, env_var=_PDL_ENV_VAR, default=True)


_MAX_RANK = 128
_MAX_IN_FEATURES = 1 << 24
# Keep grid.y = ceil(out_features / 32) <= 65535 (CUDA grid-y limit)
_MAX_OUT_FEATURES = 65535 * 32
# Keep Int32 token/slot counts and (num_tokens + 15) ceil-div overflow-free
_MAX_TOKENS = 1 << 30
_MAX_SLOTS = 1 << 30
_MAX_SLOT_STRIDE_BYTES = 1 << 62


def validate_geometry(
    *,
    in_features: int,
    out_features: int,
    rank: int,
    b_layout: str,
    max_tokens: int | None = None,
) -> None:
    """Enforce kernel shape, layout, and CUDA launch-grid bounds."""
    for name, val in (
        ("in_features", in_features),
        ("out_features", out_features),
        ("rank", rank),
    ):
        if type(val) is not int or val <= 0:
            raise ValueError(f"lora_sgmv {name} must be a positive int, got {val!r}")
    if in_features % 8 != 0 or in_features > _MAX_IN_FEATURES:
        raise ValueError(
            f"lora_sgmv in_features must be a multiple of 8 in [8, {_MAX_IN_FEATURES}], got {in_features}"
        )
    if out_features % 8 != 0 or out_features > _MAX_OUT_FEATURES:
        raise ValueError(
            f"lora_sgmv out_features must be a multiple of 8 in [8, {_MAX_OUT_FEATURES}], got {out_features}"
        )
    if rank % 8 != 0 or rank > _MAX_RANK:
        raise ValueError(
            f"lora_sgmv rank must be a multiple of 8 in [8, {_MAX_RANK}], got {rank}"
        )
    if type(b_layout) is not str or b_layout not in _VALID_B_LAYOUTS:
        raise ValueError(
            f"lora_sgmv b_layout must be one of {_VALID_B_LAYOUTS}, got {b_layout!r}"
        )
    if max_tokens is not None:
        if type(max_tokens) is not int or not (0 < max_tokens <= _MAX_TOKENS):
            raise ValueError(
                f"lora_sgmv max_tokens must be an int in [1, {_MAX_TOKENS}], got {max_tokens!r}"
            )


@dataclass(frozen=True, kw_only=True)
class LoraSgmvQuery:
    """Static shape contract for prepared SM120 multi-LoRA SGMV/BGMV.

    Pool slot count (``S``) and runtime batch size (``T <= max_tokens``) stay
    outside the compiled kernel specialization so a single prepared plan serves
    any pool capacity and any runtime token count without recompilation.
    """

    in_features: int
    out_features: int
    rank: int
    max_tokens: int = 4096
    b_layout: str = "nr"

    def __post_init__(self) -> None:
        validate_geometry(
            in_features=self.in_features,
            out_features=self.out_features,
            rank=self.rank,
            b_layout=self.b_layout,
            max_tokens=self.max_tokens,
        )


TUNING = make_fixed_contract(
    component_id="gemm.lora_sgmv",
    query_type=LoraSgmvQuery,
    backend="cute",
)


def _pdl_context_key(query_payload, ordinal):
    del query_payload
    return pdl_enabled(ordinal)


@program_cache(scope="preparation", context_key=_pdl_context_key)
def compile_programs(query_payload, ordinal):
    from ._kernels import (
        compile_expand_decode,
        compile_expand_sgmv,
        compile_shrink_decode,
        compile_shrink_sgmv,
    )

    q = LoraSgmvQuery(**dict(query_payload))
    use_pdl = pdl_enabled(ordinal)
    need_shrink_sgmv = not use_decode_shrink(q.max_tokens, q.rank)
    need_expand_sgmv = not use_decode_expand(q.max_tokens)
    return {
        "shrink_decode": compile_shrink_decode(
            k_dim=q.in_features, rank=q.rank, device_index=ordinal, use_pdl=use_pdl
        ),
        "shrink_sgmv": (
            compile_shrink_sgmv(
                k_dim=q.in_features, rank=q.rank, device_index=ordinal, use_pdl=use_pdl
            )
            if need_shrink_sgmv
            else None
        ),
        "expand_decode": compile_expand_decode(
            n_dim=q.out_features,
            rank=q.rank,
            b_layout=q.b_layout,
            device_index=ordinal,
            use_pdl=use_pdl,
        ),
        "expand_sgmv": (
            compile_expand_sgmv(
                n_dim=q.out_features,
                rank=q.rank,
                b_layout=q.b_layout,
                device_index=ordinal,
                use_pdl=use_pdl,
            )
            if need_expand_sgmv
            else None
        ),
    }


@dataclass(frozen=True)
class LoraSgmvState:
    query: LoraSgmvQuery
    device_ordinal: int
    shrink_decode: Callable[..., None]
    shrink_sgmv: Callable[..., None] | None
    expand_decode: Callable[..., None]
    expand_sgmv: Callable[..., None] | None
    use_pdl: bool

    def run(
        self,
        x: torch.Tensor,
        a_weights: torch.Tensor,
        b_weights: torch.Tensor,
        y: torch.Tensor,
        slot_ids: torch.Tensor,
        scales: torch.Tensor,
        *,
        intermediate: torch.Tensor,
    ) -> torch.Tensor:
        from .api import _run_stacked_state

        return _run_stacked_state(
            self,
            x,
            a_weights,
            b_weights,
            y,
            slot_ids,
            scales,
            intermediate=intermediate,
        )

    def run_slab(
        self,
        x: torch.Tensor,
        pool: torch.Tensor,
        y: torch.Tensor,
        slot_ids: torch.Tensor,
        scales: torch.Tensor,
        *,
        num_slots: int,
        slot_stride_bytes: int,
        a_offset_bytes: int,
        b_offset_bytes: int,
        intermediate: torch.Tensor,
    ) -> torch.Tensor:
        from .api import _run_slab_state

        return _run_slab_state(
            self,
            x,
            pool,
            y,
            slot_ids,
            scales,
            num_slots=num_slots,
            slot_stride_bytes=slot_stride_bytes,
            a_offset_bytes=a_offset_bytes,
            b_offset_bytes=b_offset_bytes,
            intermediate=intermediate,
        )


def plan(
    query: LoraSgmvQuery,
    *,
    device: torch.device | str | int,
    invocation=FrozenMapping(),
    override=None,
) -> Plan:
    """Declare a prepared SM120 multi-LoRA SGMV plan without compiling or allocating."""
    if not isinstance(query, LoraSgmvQuery):
        raise TypeError("lora_sgmv.plan requires LoraSgmvQuery")
    invocation = FrozenMapping(invocation)
    if invocation:
        raise ValueError("lora_sgmv inputs are runtime tensors, not plan invocations")
    target = torch.device(device)
    if target.type != "cuda":
        raise ValueError("lora_sgmv requires a CUDA device")
    if target.index is None:
        target = torch.device("cuda", torch.cuda.current_device())

    def memory_requirements(config, detected):
        del config, detected
        return MemoryRequirements(
            scratch=(
                ScratchBufferSpec(
                    name="intermediate",
                    shape=(query.max_tokens, query.rank),
                    dtype=torch.float32,
                    device=target,
                    alignment=256,
                ),
            )
        )

    def materialize(selection, detected):
        del selection
        programs = compile_programs(TUNING.encode_query(query), detected.ordinal)
        load_programs(programs)
        state = LoraSgmvState(
            query=query,
            device_ordinal=int(detected.ordinal),
            shrink_decode=programs["shrink_decode"],
            shrink_sgmv=programs["shrink_sgmv"],
            expand_decode=programs["expand_decode"],
            expand_sgmv=programs["expand_sgmv"],
            use_pdl=pdl_enabled(detected.ordinal),
        )
        return attach_programs(state, programs)

    return Plan(
        contract=TUNING,
        query=query,
        invocation=invocation,
        override=override,
        _compile_jobs=lambda config, detected: (
            CompileJob.create(
                "b12x.gemm.lora_sgmv._preparation:compile_programs",
                TUNING.encode_query(query),
                CompileJob.DEVICE_ORDINAL,
            ),
        ),
        _memory_requirements=memory_requirements,
        _materialize=materialize,
        _device=target,
    )
