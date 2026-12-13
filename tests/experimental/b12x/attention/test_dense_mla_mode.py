"""Dense MLA mode inference from cumulative query lengths."""

import torch

from b12x.attention import dense_mla


def test_infer_mode_single_token_requests():
    assert dense_mla.infer_mode([0, 1, 2]) == "decode"


def test_infer_mode_mixed_query_lengths():
    cu_seqlens_q = torch.tensor([0, 1, 4], dtype=torch.int32)
    assert dense_mla.infer_mode(cu_seqlens_q) == "extend"
