"""CPU checks for relative prefill split-KV scratch admission."""

import pytest
import torch

from b12x.attention.relative_prefill._preparation import scratch_specs
from b12x.attention.relative_prefill._tuning import TUNING, RelativePrefillQuery
from b12x.preparation import MemoryRequirements


@pytest.mark.parametrize(
    "rows, fits_split", [(8128, True), (8129, False), (8192, False)]
)
def test_relative_prefill_split_budget_includes_lse(rows, fits_split):
    # Two FP32 splits of 32 heads fit through 8128 rows including LSE.
    query = RelativePrefillQuery(
        num_q_heads=32,
        num_kv_heads=16,
        head_dim=128,
        page_size=64,
        rel_extent=1024,
        max_batch=1,
        max_total_q=rows,
        sm_count=188,
        autotune_effort="audit",
    )
    configs = [config for _, config in TUNING.choices(query, None)]
    assert TUNING.default_config(query, None) in configs
    for config in configs:
        specs = scratch_specs(query, config, torch.device("cpu"))
        assert MemoryRequirements(scratch=specs).scratch_nbytes <= 256 << 20
    assert any(config.split_kv for config in configs) == fits_split
