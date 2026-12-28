"""CPU contract tests for page_table stride validation in map_indexed_pages."""

import pytest
import torch

from b12x.attention.compressed_sparse_mla import _metadata


def _run_args(monkeypatch, page_table: torch.Tensor, *, rows: int = 4, width: int = 4):
    seen_tensors = []

    def fake_from_dlpack(tensor, assumed_align=4):
        seen_tensors.append(tensor)

        class _Stub:
            def mark_layout_dynamic(self, leading_dim=0):
                return tensor

        return _Stub()

    monkeypatch.setattr(_metadata, "from_dlpack", fake_from_dlpack)
    monkeypatch.setattr(_metadata, "current_cuda_stream", lambda: 0)

    indices = torch.zeros((rows, width), dtype=torch.int32)
    lengths = torch.full((rows,), width, dtype=torch.int32)
    storage = torch.empty((rows * width,), dtype=torch.int32)
    output, args = _metadata._map_indexed_pages_args(
        indices,
        lengths,
        page_table,
        storage,
        page_size=64,
        num_pages=64,
    )
    return output, args, seen_tensors


def test_broadcast_page_table_rejects_non_unit_inner_stride(monkeypatch):
    backing = torch.arange(64, dtype=torch.int32)
    strided_row = backing[::2][:8]
    broadcast_multi = strided_row.unsqueeze(0).expand(4, 8)
    assert broadcast_multi.stride() == (0, 2)
    with pytest.raises(ValueError, match="unit inner stride"):
        _run_args(monkeypatch, broadcast_multi, rows=4)

    broadcast_single = strided_row.unsqueeze(0).as_strided((1, 8), (0, 2))
    assert broadcast_single.stride() == (0, 2)
    with pytest.raises(ValueError, match="unit inner stride"):
        _run_args(monkeypatch, broadcast_single, rows=1)

    non_broadcast_strided = torch.arange(32, dtype=torch.int32).view(4, 8)[:, ::2]
    assert non_broadcast_strided.stride() == (8, 2)
    with pytest.raises(ValueError, match="unit inner stride"):
        _run_args(monkeypatch, non_broadcast_strided, rows=4)


def test_broadcast_and_unit_inner_stride_page_tables_succeed(monkeypatch):
    row = torch.arange(10, 18, dtype=torch.int32)
    broadcast_unit = row.unsqueeze(0).expand(4, 8)
    assert broadcast_unit.stride() == (0, 1)
    _, args, seen = _run_args(monkeypatch, broadcast_unit, rows=4)
    assert torch.equal(seen[2], row)
    assert int(args[9]) == 0

    single_col = torch.arange(16, dtype=torch.int32)[::2][:1].unsqueeze(0).expand(4, 1)
    assert single_col.stride() == (0, 2)
    _, args_1col, seen_1col = _run_args(monkeypatch, single_col, rows=4)
    assert torch.equal(seen_1col[2], torch.tensor([0], dtype=torch.int32))
    assert int(args_1col[9]) == 0

    empty_broadcast = row.unsqueeze(0).expand(0, 8)
    assert empty_broadcast.stride() == (0, 1)
    _, args_empty, seen_empty = _run_args(monkeypatch, empty_broadcast, rows=0)
    assert seen_empty[2].numel() == 0
    assert int(args_empty[9]) == 0

    padded = torch.arange(64, dtype=torch.int32).view(4, 16)[:, :8]
    assert padded.stride() == (16, 1)
    _, args_padded, seen_padded = _run_args(monkeypatch, padded, rows=4)
    assert seen_padded[2].numel() == 3 * 16 + 8
    assert int(args_padded[9]) == 16
