"""Fixed native compilation and materialization for MLA compression."""

from __future__ import annotations

import torch

from b12x._lib.program_cache import program_cache
from b12x._lib.utils.pdl import sm120_small_grid_pdl_enabled
from ._tuning import MlaCompressQuery, TUNING
from b12x._lib.compile_plan import load_programs
from b12x._lib.compile_pool import CompileJob
from b12x.preparation import FrozenMapping, MemoryRequirements, Plan
from ._impl import Caps, _State


def _mla_compress_pdl_key(query_payload, device_ordinal):
    q = MlaCompressQuery(**dict(query_payload))
    return (sm120_small_grid_pdl_enabled(device_ordinal, num_tokens=q.max_tokens),)


@program_cache(scope="preparation", context_key=_mla_compress_pdl_key)
def compile_mla_compress(query_payload, device_ordinal):
    from ._cute import compile_compress

    q = MlaCompressQuery(**dict(query_payload))
    return compile_compress(
        q.ratio, q.max_tokens, q.max_requests, q.max_states, device_ordinal
    )


def make_plan(caps: Caps, *, invocation=FrozenMapping(), override=None):
    if not isinstance(caps, Caps):
        raise TypeError("caps must be mla_compress.Caps")
    invocation = FrozenMapping(invocation)
    if invocation:
        raise ValueError("MLA compression has no invocation metadata")
    query = MlaCompressQuery(
        ratio=caps.ratio,
        max_tokens=caps.max_tokens,
        max_requests=caps.max_requests,
        max_states=caps.max_states,
        head_dim=caps.head_dim,
    )

    def jobs(config, device):
        return (
            CompileJob.create(
                "b12x.attention.mla_compress._preparation:compile_mla_compress",
                TUNING.encode_query(query),
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def memory(config, device):
        del config, device
        return MemoryRequirements()

    def materialize(selection, device):
        del selection
        ordinal = device.ordinal
        if ordinal is None:
            raise RuntimeError("MLA compression requires a CUDA device")
        if isinstance(ordinal, bool) or not isinstance(ordinal, int) or ordinal < 0:
            raise ValueError(
                f"MLA compression requires a non-negative integer CUDA ordinal, got {ordinal!r}"
            )
        if ordinal != caps.device.index:
            raise ValueError(
                f"MLA compression plan targets {caps.device}, got CUDA ordinal {ordinal}"
            )
        cuda_device = torch.device("cuda", ordinal)
        with torch.cuda.device(cuda_device):
            compiled = compile_mla_compress(TUNING.encode_query(query), ordinal)
            load_programs(compiled)
        return _State(caps, compiled)

    return Plan(
        contract=TUNING,
        query=query,
        invocation=invocation,
        override=override,
        _compile_jobs=jobs,
        _memory_requirements=memory,
        _materialize=materialize,
        _device=caps.device,
    )
