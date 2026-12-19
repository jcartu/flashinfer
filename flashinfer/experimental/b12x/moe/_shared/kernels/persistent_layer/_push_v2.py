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

"""Zero-fence Push-v2 PCIe AllReduce and fused Post-FFN mHC + RMSNorm in pure CuTe DSL.

Protocol highlights:
- Zero ``MEMBAR.SYS``: uses system-scope relaxed 128-bit vector loads/stores
  (``st.relaxed.sys.global.v4.u32`` / ``ld.relaxed.sys.global.v4.u32``) with
  ``-0.0`` BF16 (``0x8000``) payload-ready sentinel encoding so ``0x0000``
  marks an empty inbox slot.
- Chunk-major peer inbox layout ``[CHUNKS=40, MAXM, CHUNK_COLS=128]`` gives
  100% contiguous write-combining PCIe bursts per chunk.
- Double-buffered by ``epoch & 1``; receivers clear their own local peer slots
  with L2-bypassing ``st.global.cg.v4.u32`` (``__stcg``) after consuming them.
- Supports ``world_size in (1, 2, 3, 4)``, 1-shot always for ``world_size == 2``
  or ``M <= 16``, and selective 2-shot (owner = ``chunk_k % world_size``) for
  ``world_size >= 3`` and ``M >= 17``.
- Canonical rank summation order ``0, 1, ..., world_size - 1`` in FP32 packed
  once to BF16 guarantees bit-identical outputs across all participating GPUs.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint8, Uint32

from b12x._lib.intrinsics.atomics import (
    ld_shared_f32,
    ld_shared_i32,
)
from b12x._lib.intrinsics.math import align_up, fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    ld_global_nc_u64,
    st_global_u8,
)

from ._intrinsics import (
    bf_round_f32,
    cvt_f32x4_to_e4m3x4,
    ld_global_cg_f32,
    ld_global_cg_v4_f32,
    ld_global_cg_v4_u32,
    ld_global_nc_v4_f32_ro,
    ld_global_nc_v4_u32_ro,
    ld_relaxed_sys_v4_u32,
    pack8_nonzero,
    pack8_poszero,
    pack_bf16x2_rn,
    pow2_ceil_ue8m0_and_inv,
    quad_max_f32,
    rsqrt_approx_f32,
    st_global_cg_f32,
    st_global_cg_v4_u32,
    st_global_v2_u32,
    st_global_v4_u32,
    st_relaxed_sys_v4_u32,
    unpack_bf16x2_fast,
    v4_has_zero_bf16,
)

PUSH_V2_HIDDEN = 5120
PUSH_V2_CHUNKS = 40
PUSH_V2_CHUNK_COLS = 128
PUSH_V2_CHUNK_VECS = 16  # 16 x 8 BF16 = 128 cols
PUSH_V2_TWO_SHOT_MIN_M = 17
# SM120 TP=3 empirically tuned per-exchange 2-shot thresholds (matches Wave 31.5):
# - which=0 (J_XA attention): 2-shot at M >= 16 with direct finish_wob Stage-0 P2P push.
# - which=1 (J_XF MLP): 1-shot for all M <= 96 overlaps cleanly behind R2 chunks!
PUSH_V2_TWO_SHOT_W0_MIN_M = 16
PUSH_V2_TWO_SHOT_W1_MIN_M = 129
PUSH_V2_SUPPORTED_WORLD_SIZES = (1, 2, 3, 4)
# 256-byte inbox-resident control tail stores per-exchange monotonic epochs so
# multiple regimes (max_rows=8/16/96), modes (full_tail/ffn_only), and Target/Draft
# kernels sharing one peer inbox never desynchronize their double-buffer parity.
PUSH_V2_CTRL_TAIL_BYTES = 256
PUSH_V2_CTRL_EPOCH_W0_OFF = 0  # which=0 (Attention J_XA) epoch counter (u32)
PUSH_V2_CTRL_EPOCH_W1_OFF = 4  # which=1 (MLP J_XF) epoch counter (u32)


def push_v2_slot_nbytes(max_rows: int, hidden: int = PUSH_V2_HIDDEN) -> int:
    """Byte size of one chunk-major [CHUNKS, max_rows, 128] BF16 slot."""
    return int(max_rows) * int(hidden) * 2


def push_v2_inbox_ctrl_offset(
    max_rows: int,
    world_size: int,
    hidden: int = PUSH_V2_HIDDEN,
) -> int:
    """Byte offset of the 256-byte inbox-resident Push-v2 epoch control tail."""
    world_size = int(world_size)
    if world_size not in PUSH_V2_SUPPORTED_WORLD_SIZES:
        raise ValueError(
            f"world_size must be in {PUSH_V2_SUPPORTED_WORLD_SIZES}, got {world_size}"
        )
    if world_size == 1:
        return 0
    slot_bytes = push_v2_slot_nbytes(max_rows, hidden)
    total_slots = 4 * world_size + 4
    return align_up(total_slots * slot_bytes, 256)


def push_v2_inbox_nbytes(
    max_rows: int,
    world_size: int,
    hidden: int = PUSH_V2_HIDDEN,
) -> int:
    """Total zero-initialized Push-v2 peer inbox bytes required per GPU.

    Layout per rank (2 exchanges x 2 epochs + 256 B control tail):
      - Stage-0 slots: ``4 * world_size`` slots of ``max_rows * hidden * 2`` B
      - Stage-1 2-shot broadcast slots: ``4`` slots of ``max_rows * hidden * 2`` B
      - Control tail: ``256`` B storing shared ``which=0`` (+0) and ``which=1`` (+4) epochs
    """
    world_size = int(world_size)
    if world_size not in PUSH_V2_SUPPORTED_WORLD_SIZES:
        raise ValueError(
            f"world_size must be in {PUSH_V2_SUPPORTED_WORLD_SIZES}, got {world_size}"
        )
    if world_size == 1:
        return PUSH_V2_CTRL_TAIL_BYTES
    return (
        push_v2_inbox_ctrl_offset(max_rows, world_size, hidden)
        + PUSH_V2_CTRL_TAIL_BYTES
    )


def allocate_push_v2_inbox(
    max_rows: int,
    world_size: int,
    device: torch.device | int,
    hidden: int = PUSH_V2_HIDDEN,
) -> torch.Tensor:
    """Allocate a zero-initialized uint8 Push-v2 peer inbox tensor on ``device``."""
    nbytes = push_v2_inbox_nbytes(max_rows, world_size, hidden)
    return torch.zeros((nbytes,), dtype=torch.uint8, device=device)


def resolve_cuda_device_index(device: torch.device | int | None) -> int:
    """Resolve ``device`` to a CUDA device ordinal, rejecting non-CUDA devices."""
    if device is None:
        return int(torch.cuda.current_device())
    if isinstance(device, bool):
        raise ValueError(f"expected a CUDA device or ordinal, got bool {device!r}")
    if isinstance(device, int):
        if device < 0:
            raise ValueError(f"CUDA device ordinal must be >= 0, got {device}")
        return int(device)
    target = torch.device(device)
    if target.type != "cuda":
        raise ValueError(f"expected a CUDA device, got {target}")
    if target.index is None:
        return int(torch.cuda.current_device())
    return int(target.index)


def _resolve_target_device(device: torch.device | int) -> torch.device:
    return torch.device(f"cuda:{resolve_cuda_device_index(device)}")


def pack_peer_ptrs_tensor(
    peer_ptrs: Sequence[int | torch.Tensor] | torch.Tensor,
    device: torch.device | int,
    *,
    world_size: int | None = None,
) -> torch.Tensor:
    """Pack peer inbox base addresses into a 4-element contiguous int64 CUDA tensor.

    Pre-packed CUDA tensors are returned without allocation or synchronization
    (CUDA-graph safe) after verifying device match, contiguity, and ``numel() >= 4``.
    Non-CUDA inputs are rejected during active CUDA-graph stream capture.
    """
    target_device = _resolve_target_device(device)
    req_world_size: int | None = None
    if world_size is not None:
        req_world_size = int(world_size)
        if not (1 <= req_world_size <= 4):
            raise ValueError(f"world_size must be in 1..4, got {req_world_size}")

    if isinstance(peer_ptrs, torch.Tensor):
        if (
            peer_ptrs.dtype != torch.int64
            or peer_ptrs.ndim != 1
            or peer_ptrs.numel() < 1
        ):
            raise ValueError("peer_ptrs tensor must be non-empty 1D int64")
        if peer_ptrs.is_cuda:
            if peer_ptrs.device != target_device:
                raise ValueError(
                    f"peer_ptrs CUDA tensor is on {peer_ptrs.device}, expected {target_device}"
                )
            if not peer_ptrs.is_contiguous():
                raise ValueError("peer_ptrs CUDA tensor must be contiguous")
            if peer_ptrs.numel() < 4:
                raise ValueError(
                    f"peer_ptrs CUDA tensor must have at least 4 elements (got {peer_ptrs.numel()}); "
                    "pre-pack via pack_peer_ptrs_tensor() outside CUDA-graph capture"
                )
            return peer_ptrs
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "pack_peer_ptrs_tensor cannot copy a non-CUDA peer_ptrs tensor during "
                "CUDA-graph capture; pre-pack with pack_peer_ptrs_tensor() outside capture"
            )
        vals = [int(x) for x in peer_ptrs.tolist()]
    else:
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "pack_peer_ptrs_tensor cannot allocate/copy a sequence peer_ptrs input during "
                "CUDA-graph capture; pre-pack with pack_peer_ptrs_tensor() outside capture"
            )
        vals = [
            int(x.data_ptr()) if isinstance(x, torch.Tensor) else int(x)
            for x in peer_ptrs
        ]

    if len(vals) < 1:
        raise ValueError("peer_ptrs must be non-empty")
    if len(vals) > 4:
        raise ValueError(f"peer_ptrs supports at most 4 ranks, got {len(vals)}")
    if req_world_size is not None and len(vals) not in (req_world_size, 4):
        raise ValueError(
            f"peer_ptrs length ({len(vals)}) must match world_size ({req_world_size}) "
            "or be a 4-element pre-padded table"
        )
    active_ranks = req_world_size if req_world_size is not None else len(vals)
    if any(ptr == 0 for ptr in vals[:active_ranks]):
        raise ValueError("peer_ptrs contains a null (0) pointer in active rank slots")
    while len(vals) < 4:
        vals.append(vals[0])
    return torch.tensor(vals[:4], dtype=torch.int64, device=target_device)


# =============================================================================
# Device Helpers: Addressing & Canonical BF16x8 Accumulation
# =============================================================================


@cute.jit
def load_peer_bases(
    peer_ptrs_addr: Int64,
) -> Tuple[Int64, Int64, Int64, Int64]:
    """Load up to 4 peer inbox base pointers once into scalar Int64 registers."""
    p0 = ld_global_nc_u64(peer_ptrs_addr + Int64(0)).to(Int64)
    p1 = ld_global_nc_u64(peer_ptrs_addr + Int64(8)).to(Int64)
    p2 = ld_global_nc_u64(peer_ptrs_addr + Int64(16)).to(Int64)
    p3 = ld_global_nc_u64(peer_ptrs_addr + Int64(24)).to(Int64)
    return p0, p1, p2, p3


@cute.jit
def select_peer_base(
    r: Int32,
    p0: Int64,
    p1: Int64,
    p2: Int64,
    p3: Int64,
    *,
    world_size: cutlass.Constexpr,
) -> Int64:
    """Branch-minimal selection of rank ``r``'s inbox base pointer."""
    if cutlass.const_expr(world_size == 1):
        return p0
    if cutlass.const_expr(world_size == 2):
        return p0 if r == Int32(0) else p1
    if cutlass.const_expr(world_size == 3):
        out = p2
        if r == Int32(0):
            out = p0
        elif r == Int32(1):
            out = p1
        return out
    out = p3
    if r == Int32(0):
        out = p0
    elif r == Int32(1):
        out = p1
    elif r == Int32(2):
        out = p2
    return out


@cute.jit
def pub_chunk_byte_off(
    tok: Int32, vec: Int32, chunk_k: Int32, max_rows: cutlass.Constexpr
) -> Int64:
    """Chunk-major byte offset: [CHUNKS=40, max_rows, 16 vecs] x 16 bytes."""
    return ((chunk_k * Int32(max_rows) + tok) * Int32(PUSH_V2_CHUNK_VECS) + vec).to(
        Int64
    ) << Int64(4)


@cute.jit
def push_v2_stage0_base_bytes(
    which: cutlass.Constexpr,
    epoch_bit: Int32,
    rank_slot: Int32,
    *,
    world_size: cutlass.Constexpr,
    slot_bytes: cutlass.Constexpr,
) -> Int64:
    slot_idx = (Int32(which * 2) + epoch_bit) * Int32(world_size) + rank_slot
    return slot_idx.to(Int64) * Int64(slot_bytes)


@cute.jit
def push_v2_stage1_base_bytes(
    which: cutlass.Constexpr,
    epoch_bit: Int32,
    *,
    world_size: cutlass.Constexpr,
    slot_bytes: cutlass.Constexpr,
) -> Int64:
    slot_idx = Int32(4 * world_size + which * 2) + epoch_bit
    return slot_idx.to(Int64) * Int64(slot_bytes)


@cute.jit
def sum2_bf16x8_canonical(
    a00: Uint32,
    a01: Uint32,
    a02: Uint32,
    a03: Uint32,
    a10: Uint32,
    a11: Uint32,
    a12: Uint32,
    a13: Uint32,
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """Sum two BF16x8 vectors in canonical rank order (0, 1) in FP32, pack once."""
    x0, x1 = unpack_bf16x2_fast(a00)
    y0, y1 = unpack_bf16x2_fast(a10)
    r0 = pack_bf16x2_rn(x0 + y0, x1 + y1)

    x0, x1 = unpack_bf16x2_fast(a01)
    y0, y1 = unpack_bf16x2_fast(a11)
    r1 = pack_bf16x2_rn(x0 + y0, x1 + y1)

    x0, x1 = unpack_bf16x2_fast(a02)
    y0, y1 = unpack_bf16x2_fast(a12)
    r2 = pack_bf16x2_rn(x0 + y0, x1 + y1)

    x0, x1 = unpack_bf16x2_fast(a03)
    y0, y1 = unpack_bf16x2_fast(a13)
    r3 = pack_bf16x2_rn(x0 + y0, x1 + y1)
    return r0, r1, r2, r3


@cute.jit
def sum3_bf16x8_canonical(
    a00: Uint32,
    a01: Uint32,
    a02: Uint32,
    a03: Uint32,
    a10: Uint32,
    a11: Uint32,
    a12: Uint32,
    a13: Uint32,
    a20: Uint32,
    a21: Uint32,
    a22: Uint32,
    a23: Uint32,
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """Sum three BF16x8 vectors in canonical rank order (0, 1, 2) in FP32, pack once."""
    x0, x1 = unpack_bf16x2_fast(a00)
    y0, y1 = unpack_bf16x2_fast(a10)
    z0, z1 = unpack_bf16x2_fast(a20)
    r0 = pack_bf16x2_rn((x0 + y0) + z0, (x1 + y1) + z1)

    x0, x1 = unpack_bf16x2_fast(a01)
    y0, y1 = unpack_bf16x2_fast(a11)
    z0, z1 = unpack_bf16x2_fast(a21)
    r1 = pack_bf16x2_rn((x0 + y0) + z0, (x1 + y1) + z1)

    x0, x1 = unpack_bf16x2_fast(a02)
    y0, y1 = unpack_bf16x2_fast(a12)
    z0, z1 = unpack_bf16x2_fast(a22)
    r2 = pack_bf16x2_rn((x0 + y0) + z0, (x1 + y1) + z1)

    x0, x1 = unpack_bf16x2_fast(a03)
    y0, y1 = unpack_bf16x2_fast(a13)
    z0, z1 = unpack_bf16x2_fast(a23)
    r3 = pack_bf16x2_rn((x0 + y0) + z0, (x1 + y1) + z1)
    return r0, r1, r2, r3


@cute.jit
def sum4_bf16x8_canonical(
    a00: Uint32,
    a01: Uint32,
    a02: Uint32,
    a03: Uint32,
    a10: Uint32,
    a11: Uint32,
    a12: Uint32,
    a13: Uint32,
    a20: Uint32,
    a21: Uint32,
    a22: Uint32,
    a23: Uint32,
    a30: Uint32,
    a31: Uint32,
    a32: Uint32,
    a33: Uint32,
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """Sum four BF16x8 vectors in canonical rank order (0, 1, 2, 3) in FP32, pack once."""
    x0, x1 = unpack_bf16x2_fast(a00)
    y0, y1 = unpack_bf16x2_fast(a10)
    z0, z1 = unpack_bf16x2_fast(a20)
    w0, w1 = unpack_bf16x2_fast(a30)
    r0 = pack_bf16x2_rn(((x0 + y0) + z0) + w0, ((x1 + y1) + z1) + w1)

    x0, x1 = unpack_bf16x2_fast(a01)
    y0, y1 = unpack_bf16x2_fast(a11)
    z0, z1 = unpack_bf16x2_fast(a21)
    w0, w1 = unpack_bf16x2_fast(a31)
    r1 = pack_bf16x2_rn(((x0 + y0) + z0) + w0, ((x1 + y1) + z1) + w1)

    x0, x1 = unpack_bf16x2_fast(a02)
    y0, y1 = unpack_bf16x2_fast(a12)
    z0, z1 = unpack_bf16x2_fast(a22)
    w0, w1 = unpack_bf16x2_fast(a32)
    r2 = pack_bf16x2_rn(((x0 + y0) + z0) + w0, ((x1 + y1) + z1) + w1)

    x0, x1 = unpack_bf16x2_fast(a03)
    y0, y1 = unpack_bf16x2_fast(a13)
    z0, z1 = unpack_bf16x2_fast(a23)
    w0, w1 = unpack_bf16x2_fast(a33)
    r3 = pack_bf16x2_rn(((x0 + y0) + z0) + w0, ((x1 + y1) + z1) + w1)
    return r0, r1, r2, r3


@cute.jit
def push_v2_send_peers_v4(
    nz0: Uint32,
    nz1: Uint32,
    nz2: Uint32,
    nz3: Uint32,
    rank: Int32,
    p0: Int64,
    p1: Int64,
    p2: Int64,
    p3: Int64,
    slot_plus_poff: Int64,
    *,
    world_size: cutlass.Constexpr,
) -> None:
    """Ring-rotated system-scope push of one nonzero-encoded BF16x8 vector to all peers."""
    if cutlass.const_expr(world_size == 2):
        peer = rank ^ Int32(1)
        tx1 = select_peer_base(peer, p0, p1, p2, p3, world_size=2)
        st_relaxed_sys_v4_u32(tx1 + slot_plus_poff, nz0, nz1, nz2, nz3)
    elif cutlass.const_expr(world_size == 3):
        d1 = (rank + Int32(1)) % Int32(3)
        d2 = (rank + Int32(2)) % Int32(3)
        tx1 = select_peer_base(d1, p0, p1, p2, p3, world_size=3)
        tx2 = select_peer_base(d2, p0, p1, p2, p3, world_size=3)
        st_relaxed_sys_v4_u32(tx1 + slot_plus_poff, nz0, nz1, nz2, nz3)
        st_relaxed_sys_v4_u32(tx2 + slot_plus_poff, nz0, nz1, nz2, nz3)
    elif cutlass.const_expr(world_size == 4):
        d1 = (rank + Int32(1)) & Int32(3)
        d2 = (rank + Int32(2)) & Int32(3)
        d3 = (rank + Int32(3)) & Int32(3)
        tx1 = select_peer_base(d1, p0, p1, p2, p3, world_size=4)
        tx2 = select_peer_base(d2, p0, p1, p2, p3, world_size=4)
        tx3 = select_peer_base(d3, p0, p1, p2, p3, world_size=4)
        st_relaxed_sys_v4_u32(tx1 + slot_plus_poff, nz0, nz1, nz2, nz3)
        st_relaxed_sys_v4_u32(tx2 + slot_plus_poff, nz0, nz1, nz2, nz3)
        st_relaxed_sys_v4_u32(tx3 + slot_plus_poff, nz0, nz1, nz2, nz3)


@cute.jit
def push_v2_poll_and_reduce_v4(
    vs0: Uint32,
    vs1: Uint32,
    vs2: Uint32,
    vs3: Uint32,
    rank: Int32,
    self_base: Int64,
    epoch_base_bytes: Int64,
    poff: Int64,
    *,
    world_size: cutlass.Constexpr,
    slot_bytes: cutlass.Constexpr,
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """Poll peer inbox slots until non-zero, clear them via __stcg, reduce in canonical order."""
    if cutlass.const_expr(world_size == 1):
        return vs0, vs1, vs2, vs3

    if cutlass.const_expr(world_size == 2):
        peer = rank ^ Int32(1)
        ptr0 = self_base + epoch_base_bytes + peer.to(Int64) * Int64(slot_bytes) + poff
        v00, v01, v02, v03 = ld_relaxed_sys_v4_u32(ptr0)
        while v4_has_zero_bf16(v00, v01, v02, v03) != Uint32(0):
            v00, v01, v02, v03 = ld_relaxed_sys_v4_u32(ptr0)
        st_global_cg_v4_u32(ptr0, Uint32(0), Uint32(0), Uint32(0), Uint32(0))

        # Canonical order (rank 0, rank 1)
        a00, a01, a02, a03 = v00, v01, v02, v03
        a10, a11, a12, a13 = vs0, vs1, vs2, vs3
        if rank == Int32(0):
            a00, a01, a02, a03 = vs0, vs1, vs2, vs3
            a10, a11, a12, a13 = v00, v01, v02, v03
        return sum2_bf16x8_canonical(a00, a01, a02, a03, a10, a11, a12, a13)

    if cutlass.const_expr(world_size == 3):
        r0 = Int32(1) if rank == Int32(0) else Int32(0)
        r1 = Int32(1) if rank == Int32(2) else Int32(2)
        ptr0 = self_base + epoch_base_bytes + r0.to(Int64) * Int64(slot_bytes) + poff
        ptr1 = self_base + epoch_base_bytes + r1.to(Int64) * Int64(slot_bytes) + poff
        v00, v01, v02, v03 = ld_relaxed_sys_v4_u32(ptr0)
        v10, v11, v12, v13 = ld_relaxed_sys_v4_u32(ptr1)
        z0 = v4_has_zero_bf16(v00, v01, v02, v03)
        z1 = v4_has_zero_bf16(v10, v11, v12, v13)
        while (z0 | z1) != Uint32(0):
            if z0 != Uint32(0):
                v00, v01, v02, v03 = ld_relaxed_sys_v4_u32(ptr0)
                z0 = v4_has_zero_bf16(v00, v01, v02, v03)
            if z1 != Uint32(0):
                v10, v11, v12, v13 = ld_relaxed_sys_v4_u32(ptr1)
                z1 = v4_has_zero_bf16(v10, v11, v12, v13)
        st_global_cg_v4_u32(ptr0, Uint32(0), Uint32(0), Uint32(0), Uint32(0))
        st_global_cg_v4_u32(ptr1, Uint32(0), Uint32(0), Uint32(0), Uint32(0))

        # Canonical order (rank 0, rank 1, rank 2)
        a00, a01, a02, a03 = v00, v01, v02, v03
        a10, a11, a12, a13 = v10, v11, v12, v13
        a20, a21, a22, a23 = v10, v11, v12, v13
        if rank == Int32(0):
            a00, a01, a02, a03 = vs0, vs1, vs2, vs3
            a10, a11, a12, a13 = v00, v01, v02, v03
            a20, a21, a22, a23 = v10, v11, v12, v13
        elif rank == Int32(1):
            a00, a01, a02, a03 = v00, v01, v02, v03
            a10, a11, a12, a13 = vs0, vs1, vs2, vs3
            a20, a21, a22, a23 = v10, v11, v12, v13
        else:
            a00, a01, a02, a03 = v00, v01, v02, v03
            a10, a11, a12, a13 = v10, v11, v12, v13
            a20, a21, a22, a23 = vs0, vs1, vs2, vs3
        return sum3_bf16x8_canonical(
            a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23
        )

    # world_size == 4
    r0 = Int32(1) if rank == Int32(0) else Int32(0)
    r1 = Int32(2) if rank <= Int32(1) else Int32(1)
    r2 = Int32(2) if rank == Int32(3) else Int32(3)
    ptr0 = self_base + epoch_base_bytes + r0.to(Int64) * Int64(slot_bytes) + poff
    ptr1 = self_base + epoch_base_bytes + r1.to(Int64) * Int64(slot_bytes) + poff
    ptr2 = self_base + epoch_base_bytes + r2.to(Int64) * Int64(slot_bytes) + poff
    v00, v01, v02, v03 = ld_relaxed_sys_v4_u32(ptr0)
    v10, v11, v12, v13 = ld_relaxed_sys_v4_u32(ptr1)
    v20, v21, v22, v23 = ld_relaxed_sys_v4_u32(ptr2)
    z0 = v4_has_zero_bf16(v00, v01, v02, v03)
    z1 = v4_has_zero_bf16(v10, v11, v12, v13)
    z2 = v4_has_zero_bf16(v20, v21, v22, v23)
    while (z0 | z1 | z2) != Uint32(0):
        if z0 != Uint32(0):
            v00, v01, v02, v03 = ld_relaxed_sys_v4_u32(ptr0)
            z0 = v4_has_zero_bf16(v00, v01, v02, v03)
        if z1 != Uint32(0):
            v10, v11, v12, v13 = ld_relaxed_sys_v4_u32(ptr1)
            z1 = v4_has_zero_bf16(v10, v11, v12, v13)
        if z2 != Uint32(0):
            v20, v21, v22, v23 = ld_relaxed_sys_v4_u32(ptr2)
            z2 = v4_has_zero_bf16(v20, v21, v22, v23)
    st_global_cg_v4_u32(ptr0, Uint32(0), Uint32(0), Uint32(0), Uint32(0))
    st_global_cg_v4_u32(ptr1, Uint32(0), Uint32(0), Uint32(0), Uint32(0))
    st_global_cg_v4_u32(ptr2, Uint32(0), Uint32(0), Uint32(0), Uint32(0))

    a00, a01, a02, a03 = v00, v01, v02, v03
    a10, a11, a12, a13 = v10, v11, v12, v13
    a20, a21, a22, a23 = v20, v21, v22, v23
    a30, a31, a32, a33 = vs0, vs1, vs2, vs3
    if rank == Int32(0):
        a00, a01, a02, a03 = vs0, vs1, vs2, vs3
        a10, a11, a12, a13 = v00, v01, v02, v03
        a20, a21, a22, a23 = v10, v11, v12, v13
        a30, a31, a32, a33 = v20, v21, v22, v23
    elif rank == Int32(1):
        a00, a01, a02, a03 = v00, v01, v02, v03
        a10, a11, a12, a13 = vs0, vs1, vs2, vs3
        a20, a21, a22, a23 = v10, v11, v12, v13
        a30, a31, a32, a33 = v20, v21, v22, v23
    elif rank == Int32(2):
        a00, a01, a02, a03 = v00, v01, v02, v03
        a10, a11, a12, a13 = v10, v11, v12, v13
        a20, a21, a22, a23 = vs0, vs1, vs2, vs3
        a30, a31, a32, a33 = v20, v21, v22, v23
    return sum4_bf16x8_canonical(
        a00,
        a01,
        a02,
        a03,
        a10,
        a11,
        a12,
        a13,
        a20,
        a21,
        a22,
        a23,
        a30,
        a31,
        a32,
        a33,
    )


@cute.jit
def push_v2_poll_s1_v4(
    s1_ptr: Int64,
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """Poll 2-shot stage-1 broadcast slot, clear with __stcg, canonicalize -0.0 -> +0.0."""
    v0, v1, v2, v3 = ld_relaxed_sys_v4_u32(s1_ptr)
    while v4_has_zero_bf16(v0, v1, v2, v3) != Uint32(0):
        v0, v1, v2, v3 = ld_relaxed_sys_v4_u32(s1_ptr)
    st_global_cg_v4_u32(s1_ptr, Uint32(0), Uint32(0), Uint32(0), Uint32(0))
    return pack8_poszero(v0, v1, v2, v3)


# =============================================================================
# Fused Post-FFN mHC (`posty_finish`) & Post-Norm (`J_PN`)
# =============================================================================


@cute.jit
def _mhc_post_step_pair(
    u0: Uint32,
    u1: Uint32,
    u2: Uint32,
    u3: Uint32,
    ux: Uint32,
    p0: Float32,
    p1: Float32,
    p2: Float32,
    p3: Float32,
    pr0: Float32,
    pr1: Float32,
    pr2: Float32,
    pr3: Float32,
    c00: Float32,
    c01: Float32,
    c02: Float32,
    c03: Float32,
    c10: Float32,
    c11: Float32,
    c12: Float32,
    c13: Float32,
    c20: Float32,
    c21: Float32,
    c22: Float32,
    c23: Float32,
    c30: Float32,
    c31: Float32,
    c32: Float32,
    c33: Float32,
) -> Tuple[Uint32, Uint32, Uint32, Uint32, Uint32, Float32]:
    """Apply mHC post_reference + pre contraction on 2 BF16 columns."""
    r0l, r0h = unpack_bf16x2_fast(u0)
    r1l, r1h = unpack_bf16x2_fast(u1)
    r2l, r2h = unpack_bf16x2_fast(u2)
    r3l, r3h = unpack_bf16x2_fast(u3)
    xl, xh = unpack_bf16x2_fast(ux)

    n0l = bf_round_f32(p0 * xl + c00 * r0l + c10 * r1l + c20 * r2l + c30 * r3l)
    n0h = bf_round_f32(p0 * xh + c00 * r0h + c10 * r1h + c20 * r2h + c30 * r3h)
    n1l = bf_round_f32(p1 * xl + c01 * r0l + c11 * r1l + c21 * r2l + c31 * r3l)
    n1h = bf_round_f32(p1 * xh + c01 * r0h + c11 * r1h + c21 * r2h + c31 * r3h)
    n2l = bf_round_f32(p2 * xl + c02 * r0l + c12 * r1l + c22 * r2l + c32 * r3l)
    n2h = bf_round_f32(p2 * xh + c02 * r0h + c12 * r1h + c22 * r2h + c32 * r3h)
    n3l = bf_round_f32(p3 * xl + c03 * r0l + c13 * r1l + c23 * r2l + c33 * r3l)
    n3h = bf_round_f32(p3 * xh + c03 * r0h + c13 * r1h + c23 * r2h + c33 * r3h)

    o0 = pack_bf16x2_rn(n0l, n0h)
    o1 = pack_bf16x2_rn(n1l, n1h)
    o2 = pack_bf16x2_rn(n2l, n2h)
    o3 = pack_bf16x2_rn(n3l, n3h)

    yl = bf_round_f32(pr0 * n0l + pr1 * n1l + pr2 * n2l + pr3 * n3l)
    yh = bf_round_f32(pr0 * n0h + pr1 * n1h + pr2 * n2h + pr3 * n3h)
    oy = pack_bf16x2_rn(yl, yh)
    sq = yl * yl + yh * yh
    return o0, o1, o2, o3, oy, sq


@cute.jit
def apply_post_mhc_v4(
    tok: Int32,
    col0: Int32,
    xw0: Uint32,
    xw1: Uint32,
    xw2: Uint32,
    xw3: Uint32,
    resid1_base: Int64,
    ffn_post_base: Int64,
    ffn_comb_base: Int64,
    ffn_pre_base: Int64,
    next_resid_base: Int64,
    next_norm_out_base: Int64,
) -> Float32:
    """Fused Post-FFN mHC update for 8 BF16 columns, returning partial sum(y^2)."""
    res_byte = (tok.to(Int64) * Int64(4 * PUSH_V2_HIDDEN) + col0.to(Int64)) << Int64(1)
    h_bytes = Int64(PUSH_V2_HIDDEN * 2)

    r00, r01, r02, r03 = ld_global_cg_v4_u32(resid1_base + res_byte)
    r10, r11, r12, r13 = ld_global_cg_v4_u32(resid1_base + res_byte + h_bytes)
    r20, r21, r22, r23 = ld_global_cg_v4_u32(
        resid1_base + res_byte + Int64(2) * h_bytes
    )
    r30, r31, r32, r33 = ld_global_cg_v4_u32(
        resid1_base + res_byte + Int64(3) * h_bytes
    )

    p0, p1, p2, p3 = ld_global_cg_v4_f32(ffn_post_base + (tok.to(Int64) << Int64(4)))
    pr0, pr1, pr2, pr3 = ld_global_cg_v4_f32(ffn_pre_base + (tok.to(Int64) << Int64(4)))
    cb = ffn_comb_base + (tok.to(Int64) << Int64(6))
    c00, c01, c02, c03 = ld_global_cg_v4_f32(cb + Int64(0))
    c10, c11, c12, c13 = ld_global_cg_v4_f32(cb + Int64(16))
    c20, c21, c22, c23 = ld_global_cg_v4_f32(cb + Int64(32))
    c30, c31, c32, c33 = ld_global_cg_v4_f32(cb + Int64(48))

    o00, o10, o20, o30, y0, s0 = _mhc_post_step_pair(
        r00,
        r10,
        r20,
        r30,
        xw0,
        p0,
        p1,
        p2,
        p3,
        pr0,
        pr1,
        pr2,
        pr3,
        c00,
        c01,
        c02,
        c03,
        c10,
        c11,
        c12,
        c13,
        c20,
        c21,
        c22,
        c23,
        c30,
        c31,
        c32,
        c33,
    )
    o01, o11, o21, o31, y1, s1 = _mhc_post_step_pair(
        r01,
        r11,
        r21,
        r31,
        xw1,
        p0,
        p1,
        p2,
        p3,
        pr0,
        pr1,
        pr2,
        pr3,
        c00,
        c01,
        c02,
        c03,
        c10,
        c11,
        c12,
        c13,
        c20,
        c21,
        c22,
        c23,
        c30,
        c31,
        c32,
        c33,
    )
    o02, o12, o22, o32, y2, s2 = _mhc_post_step_pair(
        r02,
        r12,
        r22,
        r32,
        xw2,
        p0,
        p1,
        p2,
        p3,
        pr0,
        pr1,
        pr2,
        pr3,
        c00,
        c01,
        c02,
        c03,
        c10,
        c11,
        c12,
        c13,
        c20,
        c21,
        c22,
        c23,
        c30,
        c31,
        c32,
        c33,
    )
    o03, o13, o23, o33, y3, s3 = _mhc_post_step_pair(
        r03,
        r13,
        r23,
        r33,
        xw3,
        p0,
        p1,
        p2,
        p3,
        pr0,
        pr1,
        pr2,
        pr3,
        c00,
        c01,
        c02,
        c03,
        c10,
        c11,
        c12,
        c13,
        c20,
        c21,
        c22,
        c23,
        c30,
        c31,
        c32,
        c33,
    )

    st_global_v4_u32(next_resid_base + res_byte, o00, o01, o02, o03)
    st_global_v4_u32(next_resid_base + res_byte + h_bytes, o10, o11, o12, o13)
    st_global_v4_u32(
        next_resid_base + res_byte + Int64(2) * h_bytes, o20, o21, o22, o23
    )
    st_global_v4_u32(
        next_resid_base + res_byte + Int64(3) * h_bytes, o30, o31, o32, o33
    )

    y_byte = (tok.to(Int64) * Int64(PUSH_V2_HIDDEN) + col0.to(Int64)) << Int64(1)
    st_global_cg_v4_u32(next_norm_out_base + y_byte, y0, y1, y2, y3)
    return (s0 + s1) + (s2 + s3)


@cute.jit
def reduce_and_store_chunk_ysq(
    tok: Int32,
    chunk_k: Int32,
    vec: Int32,
    active: Int32,
    sq_y: Float32,
    ysq_base: Int64,
) -> None:
    """16-lane subwarp reduction of chunk y^2 sum -> ysq[tok, chunk_k]."""
    s = sq_y
    s = s + cute.arch.shuffle_sync_bfly(s, offset=1)
    s = s + cute.arch.shuffle_sync_bfly(s, offset=2)
    s = s + cute.arch.shuffle_sync_bfly(s, offset=4)
    s = s + cute.arch.shuffle_sync_bfly(s, offset=8)
    if active != Int32(0) and vec == Int32(0):
        off = (tok * Int32(PUSH_V2_CHUNKS) + chunk_k).to(Int64) << Int64(2)
        st_global_cg_f32(ysq_base + off, s)


@cute.jit
def finalize_steer_coeffs(
    m_live: Int32,
    tid: Int32,
    num_threads: cutlass.Constexpr,
    smem_steer_alpha: Int32,
    smem_tok_steered: Int32,
    steer_dot_chunks_base: Int64,
    steer_scale_base: Int64,
    steer_coeff_base: Int64,
    num_chunks: cutlass.Constexpr = PUSH_V2_CHUNKS,
) -> None:
    """Reduce FP32 partials to steer_coeff[tok] = (s_t * alpha) * c_t.

    Uses 16-lane subwarp butterfly reduction inside a CTA-uniform loop so all 32
    lanes of every warp stay strictly convergent for shuffle_sync_bfly(0xFFFFFFFF).
    """
    sub = tid >> Int32(4)
    vec = tid & Int32(15)
    sub_stride = num_threads >> 4
    alpha = ld_shared_f32(smem_steer_alpha)

    tok0 = Int32(0)
    while tok0 < m_live:
        tok = tok0 + sub
        active = Int32(1) if tok < m_live else Int32(0)
        steered = Int32(0)
        if active != Int32(0):
            word = ld_shared_i32(smem_tok_steered + ((tok >> Int32(5)) << Int32(2))).to(
                Uint32
            )
            if ((word >> (tok & Int32(31)).to(Uint32)) & Uint32(1)) != Uint32(0):
                steered = Int32(1)
        tot = Float32(0.0)
        if steered != Int32(0):
            row_ptr = steer_dot_chunks_base + (
                (tok * Int32(num_chunks)).to(Int64) << Int64(2)
            )
            for group in cutlass.range_constexpr(num_chunks // 16):
                k = vec + Int32(group * 16)
                tot = tot + ld_global_cg_f32(row_ptr + (k.to(Int64) << Int64(2)))
            if cutlass.const_expr(num_chunks % 16 != 0):
                if vec < Int32(num_chunks % 16):
                    k_tail = vec + Int32(num_chunks // 16 * 16)
                    tot = tot + ld_global_cg_f32(
                        row_ptr + (k_tail.to(Int64) << Int64(2))
                    )
        tot = tot + cute.arch.shuffle_sync_bfly(tot, offset=1)
        tot = tot + cute.arch.shuffle_sync_bfly(tot, offset=2)
        tot = tot + cute.arch.shuffle_sync_bfly(tot, offset=4)
        tot = tot + cute.arch.shuffle_sync_bfly(tot, offset=8)
        if steered != Int32(0) and vec == Int32(0):
            s_t = ld_global_cg_f32(steer_scale_base + (tok.to(Int64) << Int64(2)))
            st_global_cg_f32(
                steer_coeff_base + (tok.to(Int64) << Int64(2)),
                (s_t * alpha) * tot,
            )
        tok0 = tok0 + Int32(sub_stride)


@cute.jit
def run_post_norm_chunk(
    chunk_k: Int32,
    tok_start: Int32,
    tok_end: Int32,
    tid: Int32,
    num_threads: cutlass.Constexpr,
    ysq_base: Int64,
    next_norm_base: Int64,
    next_norm_out_base: Int64,
    next_a_vals_base: Int64,
    next_a_smma_base: Int64,
    norm_eps: Float32,
    next_min_amax: Float32,
    next_norm_is_bf16: Int32,
    emit_mxfp8: Int32,
    mma_tile_m_stride: Int32,
) -> None:
    """Execute J_PN RMSNorm (+ optional MXFP8 dense emission) for one 128-col chunk."""
    sub = tid >> Int32(4)
    vec = tid & Int32(15)
    sub_stride = num_threads >> 4
    col0 = chunk_k * Int32(PUSH_V2_CHUNK_COLS) + (vec << Int32(3))
    group = (chunk_k * Int32(PUSH_V2_CHUNK_VECS) + vec) >> Int32(2)
    mma_k4 = group & Int32(3)
    mma_tk = group >> Int32(2)

    # Warp-uniform guard: dead warps skip norm weight loads & ysq reads completely!
    warp_tok0 = (tid >> Int32(5)) << Int32(1)
    if tok_start + warp_tok0 < tok_end:
        # Load 8 norm weights once per chunk (coalesced across 16 lanes)
        w0 = Float32(0.0)
        w1 = Float32(0.0)
        w2 = Float32(0.0)
        w3 = Float32(0.0)
        w4 = Float32(0.0)
        w5 = Float32(0.0)
        w6 = Float32(0.0)
        w7 = Float32(0.0)
        if next_norm_is_bf16 != Int32(0):
            wu0, wu1, wu2, wu3 = ld_global_nc_v4_u32_ro(
                next_norm_base + (col0.to(Int64) << Int64(1))
            )
            w0, w1 = unpack_bf16x2_fast(wu0)
            w2, w3 = unpack_bf16x2_fast(wu1)
            w4, w5 = unpack_bf16x2_fast(wu2)
            w6, w7 = unpack_bf16x2_fast(wu3)
        else:
            wp = next_norm_base + (col0.to(Int64) << Int64(2))
            w0, w1, w2, w3 = ld_global_nc_v4_f32_ro(wp)
            w4, w5, w6, w7 = ld_global_nc_v4_f32_ro(wp + Int64(16))

        tok0 = tok_start
        while tok0 + warp_tok0 < tok_end:
            tok = tok0 + sub
            active = Int32(1) if tok < tok_end else Int32(0)
            safe_tok = tok if active != Int32(0) else Int32(0)
            sq_row = ysq_base + (safe_tok * Int32(PUSH_V2_CHUNKS)).to(Int64) * Int64(4)
            tot = ld_global_cg_f32(
                sq_row + (vec.to(Int64) << Int64(2))
            ) + ld_global_cg_f32(sq_row + ((vec + Int32(16)).to(Int64) << Int64(2)))
            if vec < Int32(8):
                tot = tot + ld_global_cg_f32(
                    sq_row + ((vec + Int32(32)).to(Int64) << Int64(2))
                )
            tot = tot + cute.arch.shuffle_sync_bfly(tot, offset=1)
            tot = tot + cute.arch.shuffle_sync_bfly(tot, offset=2)
            tot = tot + cute.arch.shuffle_sync_bfly(tot, offset=4)
            tot = tot + cute.arch.shuffle_sync_bfly(tot, offset=8)
            inv = rsqrt_approx_f32(
                tot * Float32(1.0 / float(PUSH_V2_HIDDEN)) + norm_eps
            )

            y0 = Uint32(0)
            y1 = Uint32(0)
            y2 = Uint32(0)
            y3 = Uint32(0)
            max_abs = Float32(0.0)
            if active != Int32(0):
                y_byte = (
                    tok.to(Int64) * Int64(PUSH_V2_HIDDEN) + col0.to(Int64)
                ) << Int64(1)
                r0, r1, r2, r3 = ld_global_cg_v4_u32(next_norm_out_base + y_byte)
                f0, f1 = unpack_bf16x2_fast(r0)
                f2, f3 = unpack_bf16x2_fast(r1)
                f4, f5 = unpack_bf16x2_fast(r2)
                f6, f7 = unpack_bf16x2_fast(r3)
                y0 = pack_bf16x2_rn((f0 * inv) * w0, (f1 * inv) * w1)
                y1 = pack_bf16x2_rn((f2 * inv) * w2, (f3 * inv) * w3)
                y2 = pack_bf16x2_rn((f4 * inv) * w4, (f5 * inv) * w5)
                y3 = pack_bf16x2_rn((f6 * inv) * w6, (f7 * inv) * w7)
                st_global_v4_u32(next_norm_out_base + y_byte, y0, y1, y2, y3)

                if emit_mxfp8 != Int32(0):
                    q0, q1 = unpack_bf16x2_fast(y0)
                    q2, q3 = unpack_bf16x2_fast(y1)
                    q4, q5 = unpack_bf16x2_fast(y2)
                    q6, q7 = unpack_bf16x2_fast(y3)
                    max_abs = fmax_f32(fabs_f32(q0), fabs_f32(q1))
                    max_abs = fmax_f32(max_abs, fmax_f32(fabs_f32(q2), fabs_f32(q3)))
                    max_abs = fmax_f32(max_abs, fmax_f32(fabs_f32(q4), fabs_f32(q5)))
                    max_abs = fmax_f32(max_abs, fmax_f32(fabs_f32(q6), fabs_f32(q7)))

            if emit_mxfp8 != Int32(0):
                max_abs = quad_max_f32(max_abs)
                if active != Int32(0):
                    if next_min_amax > Float32(0.0):
                        max_abs = fmax_f32(max_abs, next_min_amax)
                    sf_byte, inv_sc = pow2_ceil_ue8m0_and_inv(
                        max_abs * Float32(1.0 / 448.0)
                    )
                    if max_abs == Float32(0.0):
                        sf_byte = Uint32(127)
                        inv_sc = Float32(1.0)
                    q0, q1 = unpack_bf16x2_fast(y0)
                    q2, q3 = unpack_bf16x2_fast(y1)
                    q4, q5 = unpack_bf16x2_fast(y2)
                    q6, q7 = unpack_bf16x2_fast(y3)
                    w_lo = cvt_f32x4_to_e4m3x4(
                        q0 * inv_sc, q1 * inv_sc, q2 * inv_sc, q3 * inv_sc
                    )
                    w_hi = cvt_f32x4_to_e4m3x4(
                        q4 * inv_sc, q5 * inv_sc, q6 * inv_sc, q7 * inv_sc
                    )
                    a_off = tok.to(Int64) * Int64(PUSH_V2_HIDDEN) + col0.to(Int64)
                    st_global_v2_u32(next_a_vals_base + a_off, w_lo, w_hi)
                    if (vec & Int32(3)) == Int32(0):
                        mma_r32 = tok & Int32(31)
                        mma_r4 = (tok >> Int32(5)) & Int32(3)
                        mma_tm = tok >> Int32(7)
                        smma_off = (
                            mma_r32.to(Int64) * Int64(16)
                            + mma_r4.to(Int64) * Int64(4)
                            + mma_tm.to(Int64) * mma_tile_m_stride.to(Int64)
                            + mma_k4.to(Int64)
                            + mma_tk.to(Int64) * Int64(512)
                        )
                        st_global_u8(next_a_smma_base + smma_off, Uint8(sf_byte))
            tok0 = tok0 + Int32(sub_stride)
