# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Head dimensions and per-CTA value width for paged attention."""

PREFILL_HEAD_DIMS = ((128, 128), (256, 256), (512, 256), (512, 512))
_NVFP4_DECODE_HEAD_DIMS = (*PREFILL_HEAD_DIMS, (192, 128))
_DENSE_HEAD_DIMS = ((256, 256), (192, 128), (128, 128), (64, 64))


def validate_decode_dims(head_dim_qk: int, head_dim_vo: int, packed: bool) -> None:
    dims = _NVFP4_DECODE_HEAD_DIMS if packed else _DENSE_HEAD_DIMS
    if (head_dim_qk, head_dim_vo) not in dims:
        raise ValueError(f"decode requires head dims in {dims}")


def vo_tile_width(head_dim_qk: int, head_dim_vo: int) -> int:
    """Bound the FP32 output fragment without splitting the QK reduction."""
    return 128 if head_dim_qk == 512 else head_dim_vo
