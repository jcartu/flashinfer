"""CPU coverage for sparse MLA views in a caller-owned byte arena."""

import pytest
import torch

from b12x.attention.sparse_mla._scratch import (
    B12XSparseMLAScratchCaps,
    plan_sparse_mla_scratch,
)


@pytest.mark.parametrize("mode", ["decode", "extend"])
@pytest.mark.parametrize("prefix_bytes", [2, 4])
def test_sparse_mla_scratch_after_scalar(mode, prefix_bytes):
    plan = plan_sparse_mla_scratch(
        B12XSparseMLAScratchCaps(
            device="cpu",
            mode=mode,
            num_q_heads=16,
            max_q_rows=1,
            max_width=512,
            kv_dtype=torch.uint8,
            softmax_scale=576**-0.5,
        )
    )
    (spec,) = plan.scratch_specs()
    # Pack scratch after a BF16 or FP32 scalar using the advertised alignment.
    offset = prefix_bytes + (-prefix_bytes % spec.alignment)
    arena = torch.empty(offset + spec.nbytes, dtype=spec.dtype)
    scratch = plan.bind(
        scratch=arena[offset:],
        q=torch.zeros((1, 16, 576), dtype=torch.bfloat16),
        selected_indices=torch.arange(512, dtype=torch.int32).view(1, -1),
        cache_seqlens_int32=torch.tensor([512], dtype=torch.int32),
        nsa_cache_seqlens_int32=torch.tensor([512], dtype=torch.int32),
    ).scratch

    # Both the split decode and prefill kernels use 16-byte BF16 vectors.
    assert scratch.output_buffer.data_ptr() == arena.data_ptr() + offset
    assert scratch.output_buffer.data_ptr() % 16 == 0
    if mode == "decode":
        assert scratch.tmp_output.data_ptr() % 16 == 0
