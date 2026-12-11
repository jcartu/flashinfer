# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Host runtime and reference math for single-launch PCIe Wire-MXFP8 RSAG.

Provides :class:`PCIeWireMxfp8RSAG`, a CUDA-IPC collective runtime that fuses
reduce-scatter, optional residual addition, FP32 RMSNorm, block-32 MXFP8+UE8M0
quantization, and MXFP8 all-gather (including fused CUTLASS 128x4 MMA scale
swizzling) into a single CUDA-graph-capturable kernel launch.

Three RS wire modes are supported:
  - ``rs_wire="bf16"`` (default): lossless BF16 wire transport on the RS phase
    (zero wire quantization or rank-cancellation error) with FP32 peer
    accumulation, optional residual add, FP32 RMSNorm, and block-32 MXFP8+UE8M0
    quantization while cutting AG wire traffic by 1.939x and removing 3 kernel
    launches and 3 HBM roundtrips.
  - ``rs_wire="mxfp8"`` (opt-in): direct block-32 MXFP8+UE8M0 RS wire transport
    cutting both RS and AG wire traffic by 1.939x.
  - ``rs_wire="wht_mxfp8"`` (opt-in): applies an in-register 32-point
    Walsh-Hadamard transform (``H_32``) before MXFP8 RS push, sums peers in
    FP32 inside the WHT domain, and inverts once via ``(1/32) * H_32``, cutting
    both RS and AG wire traffic by 1.939x.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Optional, Sequence

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from ._cuda_ipc import CudaRTLibrary
from ._wire_mxfp8_cute import (
    MAX_SMEM_ROW_ELEMS,
    SUPPORTED_RS_WIRES,
    SUPPORTED_WORLD_SIZES,
    _DEFAULT_THREADS,
    launch_wire_mxfp8_rsag,
)
from .pcie_oneshot import (
    IPC_SLAB_ALIGNMENT,
    PCIeOneshotAllReduce,
    _ABANDONED_PCIE_RUNTIME_QUARANTINE,
    _OwnedSharedBuffer,
    _align_up,
    _coordinated_close_channels,
    _cuda_device_index,
    _device_guard,
    _finish_collective_runtime_setup,
    _is_current_stream_capturing,
    _normalize_device,
    _raise_local_cleanup_errors,
    _require_collective_contract,
    _require_full_grid_residency,
    _run_collective_preallocation_setup,
)
from .pcie_twoshot import (
    TWOSHOT_REQUIRED_SMS,
    _MAX_BLOCKS,
    _SIGNAL_BYTES,
    _pad_scalar_peer_ptrs,
)
from .pcie_twoshot_bf16 import _require_disjoint

_FP8_E4M3_MAX = 448.0


def scale_mma_num_bytes(rows: int, row_elems: int) -> int:
    """Return total byte length of the SM120 128x4 swizzled UE8M0 scale buffer."""
    if rows <= 0 or row_elems <= 0 or row_elems % 128 != 0:
        raise ValueError(
            f"scale_mma_num_bytes requires positive rows and row_elems % 128 == 0, got ({rows}, {row_elems})"
        )
    groups_k = row_elems // 32
    k_tiles = (groups_k + 3) // 4
    m_tiles = (rows + 127) // 128
    return m_tiles * k_tiles * 512


def wire_bytes_per_row(row_elems: int, *, wire_format: str) -> int:
    """Exact payload + scale bytes transmitted per row for a wire format."""
    if row_elems <= 0 or row_elems % 128 != 0:
        raise ValueError(
            f"row_elems must be a positive multiple of 128, got {row_elems}"
        )
    if wire_format == "bf16":
        return row_elems * 2
    if wire_format in ("mxfp8", "wht_mxfp8"):
        return row_elems + (row_elems // 32)
    raise ValueError(f"unsupported wire_format {wire_format!r}")


def swizzle_mxfp8_scales_mma(scale_rows: torch.Tensor) -> torch.Tensor:
    """Swizzle row-major UE8M0 scales ``[M, K // 32]`` into CUTLASS 128x4 MMA layout."""
    if scale_rows.ndim != 2 or scale_rows.dtype != torch.uint8:
        raise ValueError("scale_rows must be a 2D uint8 tensor")
    rows, groups_k = scale_rows.shape
    if groups_k % 4 != 0:
        raise ValueError(f"groups_k must be a multiple of 4, got {groups_k}")
    k_tiles = groups_k // 4
    m_tiles = (rows + 127) // 128
    out = torch.zeros(
        (m_tiles * k_tiles * 512,), dtype=torch.uint8, device=scale_rows.device
    )
    row_idx = torch.arange(rows, device=scale_rows.device, dtype=torch.int64)[:, None]
    grp_idx = torch.arange(groups_k, device=scale_rows.device, dtype=torch.int64)[
        None, :
    ]
    row32 = row_idx % 32
    row4 = (row_idx // 32) % 4
    tile_m = row_idx // 128
    k4 = grp_idx % 4
    tile_k = grp_idx // 4
    offsets = row32 * 16 + row4 * 4 + tile_m * (k_tiles * 512) + k4 + tile_k * 512
    out[offsets.reshape(-1)] = scale_rows.reshape(-1)
    return out


def _pow2_ceil_ue8m0_torch(max_scaled: torch.Tensor) -> torch.Tensor:
    """Exact CPU/GPU torch equivalent of ``b12x`` ``pow2_ceil_ue8m0``."""
    x = max_scaled.to(torch.float32)
    # Bit-exact power-of-two ceiling of IEEE-754 float32 magnitude into UE8M0 byte:
    # if mantissa != 0, increment biased exponent by 1; zero maps to 127 (2^0 = 1.0).
    bits = x.view(torch.int32)
    exp_bits = (bits >> 23) & 0xFF
    mant_bits = bits & 0x7FFFFF
    ceiled = exp_bits + (mant_bits != 0).to(torch.int32)
    # Clamp normal finite range [0, 254], zero -> 127 matching mxfp8_rows.py.
    ceiled = torch.clamp(ceiled, 0, 254)
    ceiled = torch.where(x == 0.0, torch.full_like(ceiled, 127), ceiled)
    return ceiled.to(torch.uint8)


def mxfp8_quantize_reference(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference block-32 MXFP8+UE8M0 quantization matching ``b12x._lib.quant.mxfp8_rows``.

    Returns ``(values_fp8, scale_rows_u8, scale_mma_u8)``.
    """
    if x.ndim != 2:
        raise ValueError(f"expected 2D tensor, got shape {tuple(x.shape)}")
    rows, cols = x.shape
    if cols <= 0 or cols % 128 != 0:
        raise ValueError(f"last dim must be a positive multiple of 128, got {cols}")
    xf = x.to(torch.float32).reshape(rows, cols // 32, 32)
    amax = xf.abs().amax(dim=-1)
    scale_rows = _pow2_ceil_ue8m0_torch(amax * (1.0 / _FP8_E4M3_MAX))
    # inv_scale = 2**(127 - scale_byte) matching ue8m0_to_output_scale
    exp_f = (127 - scale_rows.to(torch.int32)).to(torch.float32)
    inv_scale = torch.pow(2.0, exp_f).unsqueeze(-1)
    scaled = torch.clamp(xf * inv_scale, -_FP8_E4M3_MAX, _FP8_E4M3_MAX)
    values = scaled.to(torch.float8_e4m3fn).reshape(rows, cols)
    scale_mma = swizzle_mxfp8_scales_mma(scale_rows)
    return values, scale_rows, scale_mma


def mxfp8_dequantize_reference(
    values: torch.Tensor,
    scale_rows: torch.Tensor,
) -> torch.Tensor:
    """Dequantize block-32 MXFP8 values and UE8M0 row scales back to FP32.

    Byte ``0`` maps to ``0.0`` to match ``b12x._lib.intrinsics.conversion.cvt_e8m0_to_f32``
    exactly; reserved byte ``255`` maps to ``NaN``.
    """
    rows, cols = values.shape
    qf = values.to(torch.float32).reshape(rows, cols // 32, 32)
    sf_i32 = scale_rows.to(torch.int32)
    scale = torch.pow(2.0, (sf_i32 - 127).to(torch.float32))
    scale = torch.where(sf_i32 == 0, torch.zeros_like(scale), scale)
    scale = torch.where(sf_i32 == 255, torch.full_like(scale, float("nan")), scale)
    return (qf * scale.unsqueeze(-1)).reshape(rows, cols)


def wht32_reference(x: torch.Tensor) -> torch.Tensor:
    """Unnormalized 32-point Walsh-Hadamard transform along the last dimension.

    Satisfies ``wht32_reference(wht32_reference(x)) == 32.0 * x``.
    """
    if x.shape[-1] % 32 != 0:
        raise ValueError(f"last dim must divide 32, got {x.shape[-1]}")
    orig_shape = x.shape
    y = x.to(torch.float32).reshape(*orig_shape[:-1], orig_shape[-1] // 32, 32)
    for shift in range(5):
        stride = 1 << shift
        y = y.reshape(*y.shape[:-1], 32 // (2 * stride), 2, stride)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape(
            *orig_shape[:-1], orig_shape[-1] // 32, 32
        )
    return y.reshape(orig_shape)


def rs_rmsnorm_mxfp8_ag_reference(
    rank_inputs: Sequence[torch.Tensor],
    norm_weight: torch.Tensor,
    *,
    eps: float = 1e-6,
    residuals: Optional[Sequence[torch.Tensor]] = None,
    zero_centered: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """Bit-exact FP32 reference for ``rs_wire='bf16'`` fused RS + RMSNorm + MXFP8 AG.

    ``rank_inputs`` is a list of ``W`` tensors of shape ``[M, H]`` (BF16).
    If provided, ``residuals`` is a list of ``W`` shard tensors of shape
    ``[M // W, H]`` (or full ``[M, H]`` tensors).
    Returns ``(values_fp8, scale_rows_u8, scale_mma_u8, residual_outs)``.
    """
    world_size = len(rank_inputs)
    if world_size not in SUPPORTED_WORLD_SIZES:
        raise ValueError(f"unsupported world_size {world_size}")
    rows, cols = rank_inputs[0].shape
    if rows % world_size != 0:
        raise ValueError(f"rows {rows} must divide world_size {world_size}")
    shard_rows = rows // world_size
    w_fp32 = norm_weight.to(torch.float32)
    if zero_centered:
        w_fp32 = w_fp32 + 1.0

    full_normed = torch.empty(
        (rows, cols), dtype=torch.float32, device=rank_inputs[0].device
    )
    residual_outs: list[torch.Tensor] = []
    for owner in range(world_size):
        row_start = owner * shard_rows
        row_end = row_start + shard_rows
        acc = rank_inputs[owner][row_start:row_end].to(torch.float32)
        for peer_index in range(1, world_size):
            src = (owner + peer_index) % world_size
            acc = acc + rank_inputs[src][row_start:row_end].to(torch.float32)
        if residuals is not None:
            res_t = residuals[owner]
            if res_t.shape[0] == rows:
                res_t = res_t[row_start:row_end]
            acc = acc + res_t.to(torch.float32)
        residual_outs.append(acc.to(torch.bfloat16))
        inv_rms = torch.rsqrt(acc.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        full_normed[row_start:row_end] = acc * inv_rms * w_fp32

    values, scale_rows, scale_mma = mxfp8_quantize_reference(full_normed)
    return values, scale_rows, scale_mma, residual_outs


def mxfp8_rs_rmsnorm_mxfp8_ag_reference(
    rank_inputs: Sequence[torch.Tensor],
    norm_weight: torch.Tensor,
    *,
    eps: float = 1e-6,
    residuals: Optional[Sequence[torch.Tensor]] = None,
    zero_centered: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """Reference for ``rs_wire='mxfp8'`` (direct block-32 MXFP8 RS + RMSNorm + MXFP8 AG)."""
    world_size = len(rank_inputs)
    if world_size not in SUPPORTED_WORLD_SIZES:
        raise ValueError(f"unsupported world_size {world_size}")
    rows, cols = rank_inputs[0].shape
    if rows % world_size != 0:
        raise ValueError(f"rows {rows} must divide world_size {world_size}")
    shard_rows = rows // world_size
    w_fp32 = norm_weight.to(torch.float32)
    if zero_centered:
        w_fp32 = w_fp32 + 1.0

    full_normed = torch.empty(
        (rows, cols), dtype=torch.float32, device=rank_inputs[0].device
    )
    residual_outs: list[torch.Tensor] = []
    for owner in range(world_size):
        row_start = owner * shard_rows
        row_end = row_start + shard_rows
        acc = rank_inputs[owner][row_start:row_end].to(torch.float32)
        for peer_index in range(1, world_size):
            src = (owner + peer_index) % world_size
            q_peer, sf_peer, _ = mxfp8_quantize_reference(
                rank_inputs[src][row_start:row_end].to(torch.float32)
            )
            acc = acc + mxfp8_dequantize_reference(q_peer, sf_peer)
        if residuals is not None:
            res_t = residuals[owner]
            if res_t.shape[0] == rows:
                res_t = res_t[row_start:row_end]
            acc = acc + res_t.to(torch.float32)
        residual_outs.append(acc.to(torch.bfloat16))
        inv_rms = torch.rsqrt(acc.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        full_normed[row_start:row_end] = acc * inv_rms * w_fp32

    values, scale_rows, scale_mma = mxfp8_quantize_reference(full_normed)
    return values, scale_rows, scale_mma, residual_outs


def wht_mxfp8_rs_rmsnorm_mxfp8_ag_reference(
    rank_inputs: Sequence[torch.Tensor],
    norm_weight: torch.Tensor,
    *,
    eps: float = 1e-6,
    residuals: Optional[Sequence[torch.Tensor]] = None,
    zero_centered: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """Reference for ``rs_wire='wht_mxfp8'`` (WHT-32 MXFP8 RS + RMSNorm + MXFP8 AG)."""
    world_size = len(rank_inputs)
    if world_size not in SUPPORTED_WORLD_SIZES:
        raise ValueError(f"unsupported world_size {world_size}")
    rows, cols = rank_inputs[0].shape
    if rows % world_size != 0:
        raise ValueError(f"rows {rows} must divide world_size {world_size}")
    shard_rows = rows // world_size
    w_fp32 = norm_weight.to(torch.float32)
    if zero_centered:
        w_fp32 = w_fp32 + 1.0

    full_normed = torch.empty(
        (rows, cols), dtype=torch.float32, device=rank_inputs[0].device
    )
    residual_outs: list[torch.Tensor] = []
    for owner in range(world_size):
        row_start = owner * shard_rows
        row_end = row_start + shard_rows
        acc_wht = wht32_reference(
            rank_inputs[owner][row_start:row_end].to(torch.float32)
        )
        for peer_index in range(1, world_size):
            src = (owner + peer_index) % world_size
            peer_wht = wht32_reference(
                rank_inputs[src][row_start:row_end].to(torch.float32)
            )
            q_peer, sf_peer, _ = mxfp8_quantize_reference(peer_wht)
            acc_wht = acc_wht + mxfp8_dequantize_reference(q_peer, sf_peer)
        acc = wht32_reference(acc_wht) * (1.0 / 32.0)
        if residuals is not None:
            res_t = residuals[owner]
            if res_t.shape[0] == rows:
                res_t = res_t[row_start:row_end]
            acc = acc + res_t.to(torch.float32)
        residual_outs.append(acc.to(torch.bfloat16))
        inv_rms = torch.rsqrt(acc.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        full_normed[row_start:row_end] = acc * inv_rms * w_fp32

    values, scale_rows, scale_mma = mxfp8_quantize_reference(full_normed)
    return values, scale_rows, scale_mma, residual_outs


@dataclass(frozen=True)
class _WireMxfp8Layout:
    signal_bytes: int
    max_shard_rows: int
    rs_shard_bytes: int
    rs_sf_offset: int
    rs_sf_shard_bytes: int
    ag_offset: int
    ag_shard_bytes: int
    ag_sf_offset: int
    ag_sf_shard_bytes: int
    slot_bytes: int
    slab_bytes: int


def _make_layout(
    max_rows: int,
    row_elems: int,
    world_size: int,
    *,
    rs_wire: str = "bf16",
) -> _WireMxfp8Layout:
    if world_size not in SUPPORTED_WORLD_SIZES:
        raise ValueError(
            f"PCIeWireMxfp8RSAG supports world sizes {SUPPORTED_WORLD_SIZES}, got {world_size}"
        )
    if rs_wire not in SUPPORTED_RS_WIRES:
        raise ValueError(
            f"rs_wire must be one of {SUPPORTED_RS_WIRES}, got {rs_wire!r}"
        )
    if max_rows <= 0 or max_rows % world_size != 0:
        raise ValueError(
            f"max_rows must be a positive multiple of world_size ({world_size}), got {max_rows}"
        )
    if row_elems <= 0 or row_elems % 128 != 0 or row_elems > MAX_SMEM_ROW_ELEMS:
        raise ValueError(
            f"row_elems must be a multiple of 128 in [128, {MAX_SMEM_ROW_ELEMS}], got {row_elems}"
        )

    max_shard_rows = max_rows // world_size
    groups_k = row_elems // 32

    # Region 1: RS payload (+ RS scales when rs_wire == "wht_mxfp8").
    rs_row_bytes = row_elems * 2 if rs_wire == "bf16" else row_elems
    rs_shard_bytes = _align_up(max_shard_rows * rs_row_bytes, IPC_SLAB_ALIGNMENT)
    rs_payload_total = world_size * rs_shard_bytes

    if rs_wire in ("mxfp8", "wht_mxfp8"):
        rs_sf_offset = _align_up(rs_payload_total, IPC_SLAB_ALIGNMENT)
        rs_sf_shard_bytes = _align_up(max_shard_rows * groups_k, IPC_SLAB_ALIGNMENT)
        ag_offset = _align_up(
            rs_sf_offset + world_size * rs_sf_shard_bytes, IPC_SLAB_ALIGNMENT
        )
    else:
        rs_sf_offset = 0
        rs_sf_shard_bytes = 0
        ag_offset = _align_up(rs_payload_total, IPC_SLAB_ALIGNMENT)

    # Region 2 (strictly disjoint from Region 1): MXFP8 AG values + UE8M0 scales.
    ag_shard_bytes = _align_up(max_shard_rows * row_elems, IPC_SLAB_ALIGNMENT)
    ag_sf_offset = _align_up(
        ag_offset + world_size * ag_shard_bytes, IPC_SLAB_ALIGNMENT
    )
    ag_sf_shard_bytes = _align_up(max_shard_rows * groups_k, IPC_SLAB_ALIGNMENT)
    slot_bytes = _align_up(
        ag_sf_offset + world_size * ag_sf_shard_bytes, IPC_SLAB_ALIGNMENT
    )
    signal_bytes = _align_up(_SIGNAL_BYTES, IPC_SLAB_ALIGNMENT)

    return _WireMxfp8Layout(
        signal_bytes=signal_bytes,
        max_shard_rows=max_shard_rows,
        rs_shard_bytes=rs_shard_bytes,
        rs_sf_offset=rs_sf_offset,
        rs_sf_shard_bytes=rs_sf_shard_bytes,
        ag_offset=ag_offset,
        ag_shard_bytes=ag_shard_bytes,
        ag_sf_offset=ag_sf_offset,
        ag_sf_shard_bytes=ag_sf_shard_bytes,
        slot_bytes=slot_bytes,
        slab_bytes=signal_bytes + 2 * slot_bytes,
    )


class PCIeWireMxfp8RSAG:
    """Serialized single-launch PCIe RS + RMSNorm + MXFP8 AG collective runtime."""

    def __init__(
        self,
        rank: int,
        world_size: int,
        max_rows: int,
        row_elems: int,
        *,
        rs_wire: str = "bf16",
        exchange_group: Optional[ProcessGroup] = None,
        device: Optional[torch.device | int | str] = None,
        pairwise: bool = False,
        threads: int = _DEFAULT_THREADS,
    ) -> None:
        rank = int(rank)
        world_size = int(world_size)
        if world_size not in SUPPORTED_WORLD_SIZES:
            raise ValueError(
                f"PCIe wire-mxfp8 RSAG supports world sizes {SUPPORTED_WORLD_SIZES}, got {world_size}"
            )
        if rank < 0 or rank >= world_size:
            raise ValueError(f"invalid rank {rank} for world_size {world_size}")
        if threads != _DEFAULT_THREADS:
            raise ValueError(f"threads must be {_DEFAULT_THREADS}, got {threads}")
        if pairwise and world_size != 4:
            raise ValueError("pairwise peer scheduling requires world_size == 4")

        raw_device = (
            torch.device("cuda", torch.cuda.current_device())
            if device is None
            else device
        )
        device_obj = _normalize_device(raw_device)
        if (
            device_obj.type == "cuda"
            and exchange_group is None
            and dist.is_available()
            and dist.is_initialized()
        ):
            exchange_group = dist.group.WORLD
        if exchange_group is not None:
            group_rank = int(dist.get_rank(exchange_group))
            group_world = int(dist.get_world_size(exchange_group))
            if group_rank != rank or group_world != world_size:
                raise ValueError(
                    f"exchange_group (rank={group_rank}, world_size={group_world}) "
                    f"does not match (rank={rank}, world_size={world_size})"
                )
        layout = _make_layout(max_rows, row_elems, world_size, rs_wire=rs_wire)

        self.rank = rank
        self.world_size = world_size
        self.device = device_obj
        self.max_rows = int(max_rows)
        self.row_elems = int(row_elems)
        self.rs_wire = str(rs_wire)
        self.pairwise = bool(pairwise)
        self.threads = int(threads)
        self.exchange_group = exchange_group
        self._layout = layout
        self._ipc: Optional[CudaRTLibrary] = None
        self._closed = False
        self._capture_context_depth = 0
        self._capture_stream: Optional[torch.cuda.Stream] = None
        # Always use device-side 2-slot epoch selection (slot_bias=0) so eager
        # warmup compiles the exact same kernel specialization used during CUDA
        # graph capture and never triggers a capture-time JIT compile.
        self._device_slot_selection = True
        self._device_slot_bias = 0
        self._owned_buffers: list[_OwnedSharedBuffer] = []
        self._signal_ptrs: tuple[int, ...] = ()
        self._staging_ptrs: tuple[tuple[int, ...], tuple[int, ...]] = ((), ())
        self._ipc_imports_closed = False
        self._ipc_exports_freed = False
        self._coordinated_close_complete = False
        self._closed_ipc_import_indices: set[tuple[int, int]] = set()

        if device_obj.type == "cuda":
            _require_full_grid_residency(
                owner="PCIe wire-mxfp8 RSAG",
                required_sms=TWOSHOT_REQUIRED_SMS,
                device=device_obj,
                exchange_group=exchange_group,
            )

            def _preallocate() -> CudaRTLibrary:
                ipc = CudaRTLibrary()
                with _device_guard(device_obj):
                    ipc.cudaSetDevice(_cuda_device_index(device_obj))
                return ipc

            if exchange_group is None:
                self._ipc = _preallocate()
            else:
                self._ipc = _run_collective_preallocation_setup(
                    owner="PCIe wire-mxfp8 RSAG",
                    exchange_group=exchange_group,
                    setup=_preallocate,
                )
        else:
            self._ipc = CudaRTLibrary()

        if device_obj.type == "cuda" and exchange_group is not None:
            _require_collective_contract(
                owner="PCIe wire-mxfp8 RSAG",
                exchange_group=exchange_group,
                contract=(
                    self.world_size,
                    self.max_rows,
                    self.row_elems,
                    self.rs_wire,
                    self.pairwise,
                    self.threads,
                    self._layout.slab_bytes,
                ),
            )
        with torch.inference_mode(False), _device_guard(device_obj):
            if device_obj.type == "cuda":
                assert self._ipc is not None
                self._ipc.cudaSetDevice(_cuda_device_index(device_obj))
            shared = PCIeOneshotAllReduce._allocate_shared_buffer(
                exchange_group,
                layout.slab_bytes,
                zero_fill=True,
                ipc=self._ipc,
            )
            local_error: BaseException | None = None
            try:
                peer_ptrs = list(shared.peer_ptrs)
                signal_ptrs = _pad_scalar_peer_ptrs(
                    peer_ptrs, rank=self.rank, world_size=self.world_size
                )
                staging_ptrs = (
                    _pad_scalar_peer_ptrs(
                        [p + layout.signal_bytes for p in peer_ptrs],
                        rank=self.rank,
                        world_size=self.world_size,
                    ),
                    _pad_scalar_peer_ptrs(
                        [
                            p + layout.signal_bytes + layout.slot_bytes
                            for p in peer_ptrs
                        ],
                        rank=self.rank,
                        world_size=self.world_size,
                    ),
                )
                self._owned_buffers = [shared]
                self._signal_ptrs = signal_ptrs
                self._staging_ptrs = staging_ptrs
            except Exception as exc:
                local_error = exc

            def detach_shared_ownership() -> None:
                self._owned_buffers.clear()

            _finish_collective_runtime_setup(
                owner="PCIe wire-mxfp8 RSAG",
                exchange_group=exchange_group,
                ipc=self._ipc,
                shared=shared,
                local_error=local_error,
                detach_shared_ownership=detach_shared_ownership,
            )

    @property
    def layout(self) -> _WireMxfp8Layout:
        return self._layout

    def wire_bytes_summary(self, rows: int) -> dict[str, float | int | str]:
        """Return exact per-rank wire bytes vs unfused BF16 RSAG for ``rows``."""
        if rows <= 0 or rows % self.world_size != 0:
            raise ValueError(f"rows must be a positive multiple of {self.world_size}")
        shard_rows = rows // self.world_size
        peers = self.world_size - 1
        bf16_phase = (
            peers * shard_rows * wire_bytes_per_row(self.row_elems, wire_format="bf16")
        )
        rs_bytes = (
            peers
            * shard_rows
            * wire_bytes_per_row(self.row_elems, wire_format=self.rs_wire)
        )
        ag_bytes = (
            peers * shard_rows * wire_bytes_per_row(self.row_elems, wire_format="mxfp8")
        )
        baseline_total = 2 * bf16_phase
        fused_total = rs_bytes + ag_bytes
        return {
            "rs_wire": self.rs_wire,
            "baseline_bf16_rs_bytes": bf16_phase,
            "baseline_bf16_ag_bytes": bf16_phase,
            "baseline_total_bytes": baseline_total,
            "fused_rs_bytes": rs_bytes,
            "fused_ag_bytes": ag_bytes,
            "fused_total_bytes": fused_total,
            "ag_compression_ratio": bf16_phase / ag_bytes,
            "total_compression_ratio": baseline_total / fused_total,
        }

    def _next_slot(self, *, capturing: bool) -> tuple[tuple[int, ...], int]:
        if capturing and self._capture_context_depth <= 0:
            raise RuntimeError(
                "PCIeWireMxfp8RSAG capture requires entering runtime.capture()"
            )
        # Device-side epoch selection is always active (slot_bias=0): the kernel
        # alternates slot 0 / slot 1 via graph_epoch_arrive_serialized for both
        # eager and captured invocations with zero capture-time recompilation.
        return self._staging_ptrs[0], self._device_slot_bias

    @contextmanager
    def capture(self, stream: Optional[torch.cuda.Stream] = None):
        """Enable device-side alternating 2-slot selection during CUDA graph capture."""
        if self._closed:
            raise RuntimeError("PCIeWireMxfp8RSAG is closed")
        if self._capture_context_depth > 0:
            raise RuntimeError("nested PCIeWireMxfp8RSAG.capture() is not supported")
        if stream is not None and stream.device != self.device:
            raise ValueError(
                f"capture stream must reside on {self.device}, got {stream.device}"
            )
        self._capture_context_depth = 1
        self._capture_stream = stream
        try:
            yield self
        finally:
            self._capture_context_depth = 0
            self._capture_stream = None

    def _require_device_and_alignment(
        self,
        tensor: torch.Tensor,
        *,
        name: str,
        align_bytes: int,
    ) -> None:
        if tensor.device != self.device:
            raise ValueError(
                f"{name} must reside on {self.device}, got {tensor.device}"
            )
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
        if int(tensor.data_ptr()) % align_bytes != 0:
            raise ValueError(f"{name} must be {align_bytes}-byte aligned")

    def rs_rmsnorm_mxfp8_ag(
        self,
        inp: torch.Tensor,
        norm_weight: torch.Tensor,
        *,
        eps: float = 1e-6,
        residual: Optional[torch.Tensor] = None,
        out_values: Optional[torch.Tensor] = None,
        out_scale_rows: Optional[torch.Tensor] = None,
        out_scale_mma: Optional[torch.Tensor] = None,
        residual_out: Optional[torch.Tensor] = None,
        write_scale_rows: bool = True,
        write_scale_mma: bool = True,
        zero_centered: bool = False,
        grid_x: Optional[int] = None,
        release_dependents: bool = False,
    ) -> tuple[
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        """Run single-launch fused RS + Residual + RMSNorm + MXFP8 AG.

        Preconditions: all ranks in the collective must launch in SPMD order with
        identical ``(rows, grid_x)`` and serialize consecutive calls on the same
        CUDA stream (or ordered via cross-stream events) so the alternating
        2-slot IPC epoch protocol cannot overlap two active collectives.

        Returns ``(out_values, out_scale_rows, out_scale_mma, residual_out)``.
        """
        if self._closed:
            raise RuntimeError("PCIeWireMxfp8RSAG is closed")
        self._require_device_and_alignment(inp, name="inp", align_bytes=16)
        if inp.ndim != 2 or inp.shape[1] != self.row_elems:
            raise ValueError(
                f"inp must have shape [M, {self.row_elems}], got {tuple(inp.shape)}"
            )
        if inp.dtype != torch.bfloat16:
            raise ValueError("inp must be contiguous bfloat16")
        rows = int(inp.shape[0])
        if rows <= 0 or rows > self.max_rows or rows % self.world_size != 0:
            raise ValueError(
                f"rows must be a positive multiple of {self.world_size} <= {self.max_rows}, got {rows}"
            )
        self._require_device_and_alignment(
            norm_weight, name="norm_weight", align_bytes=16
        )
        if (
            norm_weight.shape != (self.row_elems,)
            or norm_weight.dtype != torch.bfloat16
        ):
            raise ValueError(
                f"norm_weight must be contiguous bfloat16 of shape ({self.row_elems},)"
            )
        if not write_scale_rows and not write_scale_mma:
            raise ValueError(
                "at least one of write_scale_rows or write_scale_mma must be True"
            )

        shard_rows = rows // self.world_size
        groups_k = self.row_elems // 32
        with _device_guard(self.device):
            capturing = _is_current_stream_capturing(self.device)
            if capturing and self._capture_stream is not None:
                active_stream = torch.cuda.current_stream(self.device)
                if int(active_stream.cuda_stream) != int(
                    self._capture_stream.cuda_stream
                ):
                    raise RuntimeError(
                        "PCIeWireMxfp8RSAG capture must run on the stream passed to runtime.capture(stream=...)"
                    )
        if capturing and self._capture_context_depth <= 0:
            raise RuntimeError(
                "PCIeWireMxfp8RSAG capture requires entering runtime.capture()"
            )

        has_residual = residual is not None
        supplied_residual = residual
        if has_residual:
            assert residual is not None
            self._require_device_and_alignment(
                residual, name="residual", align_bytes=16
            )
            if residual.dtype != torch.bfloat16:
                raise ValueError("residual must be contiguous bfloat16")
            if residual.shape == (rows, self.row_elems):
                residual = residual[
                    self.rank * shard_rows : (self.rank + 1) * shard_rows
                ]
            elif residual.shape != (shard_rows, self.row_elems):
                raise ValueError(
                    f"residual must have shape ({shard_rows}, {self.row_elems}) or ({rows}, {self.row_elems})"
                )

        if out_values is None:
            if capturing:
                raise RuntimeError(
                    "CUDA graph capture requires preallocated out_values"
                )
            out_values = torch.empty(
                (rows, self.row_elems), dtype=torch.float8_e4m3fn, device=self.device
            )
        else:
            self._require_device_and_alignment(
                out_values, name="out_values", align_bytes=16
            )
            if (
                out_values.shape != (rows, self.row_elems)
                or out_values.dtype != torch.float8_e4m3fn
            ):
                raise ValueError(
                    "out_values must be contiguous float8_e4m3fn of shape [M, H]"
                )

        if write_scale_rows:
            if out_scale_rows is None:
                if capturing:
                    raise RuntimeError(
                        "CUDA graph capture requires preallocated out_scale_rows"
                    )
                out_scale_rows = torch.empty(
                    (rows, groups_k), dtype=torch.uint8, device=self.device
                )
            else:
                self._require_device_and_alignment(
                    out_scale_rows, name="out_scale_rows", align_bytes=4
                )
                if (
                    out_scale_rows.shape != (rows, groups_k)
                    or out_scale_rows.dtype != torch.uint8
                ):
                    raise ValueError(
                        "out_scale_rows must be contiguous uint8 [M, H // 32]"
                    )
        else:
            if out_scale_rows is not None:
                raise ValueError(
                    "out_scale_rows must be None when write_scale_rows is False"
                )

        if write_scale_mma:
            expected_mma = scale_mma_num_bytes(rows, self.row_elems)
            if out_scale_mma is None:
                if capturing:
                    raise RuntimeError(
                        "CUDA graph capture requires preallocated out_scale_mma"
                    )
                out_scale_mma = torch.empty(
                    (expected_mma,), dtype=torch.uint8, device=self.device
                )
            else:
                self._require_device_and_alignment(
                    out_scale_mma, name="out_scale_mma", align_bytes=4
                )
                if (
                    out_scale_mma.numel() < expected_mma
                    or out_scale_mma.dtype != torch.uint8
                ):
                    raise ValueError(
                        f"out_scale_mma must be contiguous uint8 with >= {expected_mma} bytes"
                    )
        else:
            if out_scale_mma is not None:
                raise ValueError(
                    "out_scale_mma must be None when write_scale_mma is False"
                )

        write_residual_out = residual_out is not None
        if write_residual_out:
            assert residual_out is not None
            self._require_device_and_alignment(
                residual_out, name="residual_out", align_bytes=16
            )
            if (
                residual_out.shape != (shard_rows, self.row_elems)
                or residual_out.dtype != torch.bfloat16
            ):
                raise ValueError(
                    f"residual_out must be contiguous bfloat16 of shape ({shard_rows}, {self.row_elems})"
                )

        # Reject overlap between every writable output and every live input
        # (only exact in-place residual_out == residual is safe), and between
        # every pair of distinct writable outputs.
        live_inputs: list[tuple[str, torch.Tensor]] = [
            ("inp", inp),
            ("norm_weight", norm_weight),
        ]
        if has_residual and supplied_residual is not None:
            live_inputs.append(("residual", supplied_residual))
        writable_outputs: list[tuple[str, torch.Tensor]] = [("out_values", out_values)]
        if out_scale_rows is not None:
            writable_outputs.append(("out_scale_rows", out_scale_rows))
        if out_scale_mma is not None:
            writable_outputs.append(("out_scale_mma", out_scale_mma))
        if residual_out is not None:
            writable_outputs.append(("residual_out", residual_out))

        for out_name, out_tensor in writable_outputs:
            for in_name, in_tensor in live_inputs:
                if (
                    out_name == "residual_out"
                    and in_name == "residual"
                    and residual is not None
                    and int(out_tensor.data_ptr()) == int(residual.data_ptr())
                ):
                    continue
                _require_disjoint(out_tensor, in_tensor, source_name=in_name)
        for idx, (name_a, tensor_a) in enumerate(writable_outputs):
            for name_b, tensor_b in writable_outputs[idx + 1 :]:
                _require_disjoint(tensor_a, tensor_b, source_name=name_b)

        requested_blocks = _MAX_BLOCKS if grid_x is None else int(grid_x)
        if requested_blocks <= 0 or requested_blocks > _MAX_BLOCKS:
            raise ValueError(
                f"grid_x must be in [1, {_MAX_BLOCKS}], got {requested_blocks}"
            )
        blocks = min(requested_blocks, max(1, shard_rows))
        staging_ptrs, slot_bias = self._next_slot(capturing=capturing)
        # Non-null fallback pointer for disabled optional outputs/inputs.
        dummy_ptr = int(out_values.data_ptr())
        with _device_guard(self.device):
            launch_wire_mxfp8_rsag(
                inp_ptr=int(inp.data_ptr()),
                residual_ptr=int(residual.data_ptr())
                if has_residual and residual is not None
                else dummy_ptr,
                norm_weight_ptr=int(norm_weight.data_ptr()),
                out_values_ptr=int(out_values.data_ptr()),
                out_scale_rows_ptr=int(out_scale_rows.data_ptr())
                if out_scale_rows is not None
                else dummy_ptr,
                out_scale_mma_ptr=int(out_scale_mma.data_ptr())
                if out_scale_mma is not None
                else dummy_ptr,
                residual_out_ptr=int(residual_out.data_ptr())
                if residual_out is not None
                else dummy_ptr,
                staging_ptrs=staging_ptrs,
                signal_ptrs=self._signal_ptrs,
                world_size=self.world_size,
                rank=self.rank,
                rs_wire=self.rs_wire,
                row_elems=self.row_elems,
                eps=float(eps),
                rs_shard_bytes=self._layout.rs_shard_bytes,
                rs_sf_offset=self._layout.rs_sf_offset,
                rs_sf_shard_bytes=self._layout.rs_sf_shard_bytes,
                ag_offset=self._layout.ag_offset,
                ag_shard_bytes=self._layout.ag_shard_bytes,
                ag_sf_offset=self._layout.ag_sf_offset,
                ag_sf_shard_bytes=self._layout.ag_sf_shard_bytes,
                slot_bytes=self._layout.slot_bytes,
                shard_rows=shard_rows,
                grid_x=blocks,
                has_residual=has_residual,
                write_residual_out=write_residual_out,
                write_scale_rows=write_scale_rows,
                write_scale_mma=write_scale_mma,
                zero_centered=zero_centered,
                device_slot_selection=self._device_slot_selection,
                slot_bias=slot_bias,
                threads=self.threads,
                pairwise=self.pairwise,
                release_dependents=release_dependents,
                device=self.device,
            )
        return out_values, out_scale_rows, out_scale_mma, residual_out

    def _closed_import_indices(self) -> set[tuple[int, int]]:
        return self._closed_ipc_import_indices

    def _all_python_ipc_imports_closed(self, closed: set[tuple[int, int]]) -> bool:
        for buffer_index, shared in enumerate(self._owned_buffers):
            for remote_index in range(len(shared.remote_ptrs)):
                if (buffer_index, remote_index) not in closed:
                    return False
        return True

    def _close_ipc_imports_strict(self) -> None:
        if self._ipc_imports_closed:
            return
        failures: list[tuple[str, Exception]] = []
        closed = self._closed_import_indices()
        if self._ipc is not None:
            for buffer_index, shared in enumerate(self._owned_buffers):
                for remote_index, ptr in enumerate(shared.remote_ptrs):
                    key = (buffer_index, remote_index)
                    if key in closed:
                        continue
                    try:
                        self._ipc.cudaIpcCloseMemHandle(ptr)
                    except Exception as exc:
                        failures.append((f"CUDA IPC import {ptr}", exc))
                    else:
                        closed.add(key)
        elif any(shared.remote_ptrs for shared in self._owned_buffers):
            failures.append(
                (
                    "CUDA IPC imports",
                    RuntimeError("CUDA runtime is unavailable for IPC unmap"),
                )
            )

        if not failures and self._all_python_ipc_imports_closed(closed):
            self._ipc_imports_closed = True
        if failures:
            _raise_local_cleanup_errors(
                "PCIe wire-mxfp8 RSAG", "IPC import close", failures
            )

    def _free_ipc_exports_strict(self) -> None:
        if self._ipc_exports_freed:
            return
        self._close_ipc_imports_strict()
        failures: list[tuple[str, Exception]] = []
        remaining: list[_OwnedSharedBuffer] = []
        if self._ipc is not None:
            for shared in self._owned_buffers:
                try:
                    self._ipc.cudaFree(shared.local_ptr)
                except Exception as exc:
                    remaining.append(shared)
                    failures.append((f"CUDA IPC export {shared.local_ptr}", exc))
        elif self._owned_buffers:
            remaining = list(self._owned_buffers)
            failures.append(
                (
                    "CUDA IPC exports",
                    RuntimeError("CUDA runtime is unavailable for export free"),
                )
            )
        self._owned_buffers = remaining
        if not remaining:
            self._ipc_exports_freed = True
            self._signal_ptrs = ()
            self._staging_ptrs = ((), ())
        if failures:
            _raise_local_cleanup_errors(
                "PCIe wire-mxfp8 RSAG", "IPC export free", failures
            )

    def close(self) -> None:
        """Collectively close imported IPC peer handles and free local slab."""
        if getattr(self, "_coordinated_close_complete", False):
            return
        self._closed = True
        _coordinated_close_channels(
            (self,),
            exchange_group=self.exchange_group,
            device=self.device,
        )
        self._coordinated_close_complete = True

    def __del__(
        self,
        _quarantine: dict[int, object] = _ABANDONED_PCIE_RUNTIME_QUARANTINE,
    ) -> None:
        if getattr(self, "_coordinated_close_complete", False):
            return
        if getattr(self, "_owned_buffers", ()):
            _quarantine[id(self)] = self

    def __enter__(self) -> PCIeWireMxfp8RSAG:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
