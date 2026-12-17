"""CUDA tests for fused Lamport-sentinel ClusterMhcAllReducePostYNorm.

Includes:
1. True single-GPU multi-rank Lamport buffer simulation (runs on 1x SM120 GPU such as
   RTX 5090): pre-populates peer ranks' sentinel-encoded shards using the exact
   ``st.relaxed.sys.global.v4.u32`` wire protocol, executes ``ClusterMhcAllReducePostYNorm``
   live on GPU, and asserts 0-ULP bit-exact parity against both:
   - standalone ``OneshotAllReduce`` (``remote_push_full``) + ``ClusterMhcPostYNorm``, and
   - canonical rank-order FP32 summation rounded to BF16 + ``ClusterMhcPostYNorm``,
   covering M in {1, 2, 4, 7, 8, 9, 12, 16, 24, 32}, H in {4096, 5120}, world_size in
   {2, 4, 8}, with/without input_addend, BF16/FP32 norm weights, MXFP8 prequant,
   SM120 PDL ``release_dependents``, adversarial -0.0/+0.0/extreme-exponent inputs,
   Lamport slot zero-clear & epoch verification, and 50-iter zero-alloc CUDA-graph replay.
2. Live multi-GPU ``B12X_RUN_PCIE_ONESHOT_TEST=1`` verification over a real
   ``PCIeOneshotAllReducePool`` channel (for 4-GPU SM120 PCIe hosts).
"""

from __future__ import annotations

import contextlib
import ctypes
import inspect
import os
import socket
from contextlib import ExitStack
from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from cutlass import BFloat16, Int32, Int64, Uint32

from b12x._lib.compile_plan import (
    ProgramKey,
    load_programs,
    observe_programs,
    program_keys,
)
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.intrinsics.memory import ld_global_v4_u32
from b12x._lib.program_cache import program_cache
from b12x._lib.quant.mxfp8_rows import quantize_mxfp8_rows_cute
from b12x._lib.utils.device import cuda_stream_from_int_or_current, current_cuda_stream
from b12x._lib.utils.pointers import make_ptr
from b12x.comm.pcie._cute_intrinsics import (
    add_bf16x2,
    st_relaxed_sys_global_v4_u32,
)
from b12x.comm.pcie._oneshot_cute import (
    _LAMPORT_GRAPH_ARRIVED_OFFSET,
    _LAMPORT_GRAPH_EPOCH_OFFSET,
    _LAMPORT_TRANSPORTS,
    _MAX_RANKS,
    _PLAIN_GRAPH_ARRIVED_OFFSET,
    _PLAIN_GRAPH_EPOCH_OFFSET,
    get_oneshot_launcher,
)
from b12x.comm.pcie.pcie_oneshot import PCIeOneshotAllReducePool, _CuTeOneshotBackend
import b12x.norm.mhc._split_lagged as _split_lagged_mod
from b12x.norm.mhc._split_lagged import (
    CLUSTER_AR_MHC_MAX_TOKENS,
    CLUSTER_AR_MHC_ONESHOT_MAX_TOKENS,
    _encode_bf16_sentinel_word,
    _safe_cluster_allreduce_size,
    cluster_allreduce_cluster_size,
    cluster_allreduce_transport,
    compile_cluster_allreduce_post_y_norm,
    compile_cluster_post_y_norm,
    oneshot_channel_sentinel_params,
    split_lagged_cluster_size,
    supports_cluster_allreduce_post_y_norm,
)


def _sm120_required():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    major, _ = torch.cuda.get_device_capability()
    if major < 12:
        pytest.skip("SM120+ required for ClusterMhcAllReducePostYNorm")


class _PeerSentinelPushKernel:
    """Test helper that publishes peer rank ``src_rank``'s sentinel packs into rank 0's slot."""

    def __init__(self, has_addend: bool):
        self.has_addend = bool(has_addend)

    @cute.jit
    def __call__(
        self,
        dst_ptr: cute.Pointer,
        x_ptr: cute.Pointer,
        addend_ptr: cute.Pointer,
        size_packs: Int32,
        stream: cuda.CUstream,
    ):
        threads = 256
        blocks = (size_packs + Int32(threads - 1)) // Int32(threads)
        self.kernel(dst_ptr, x_ptr, addend_ptr, size_packs).launch(
            grid=(blocks, 1, 1),
            block=(threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        dst_ptr: cute.Pointer,
        x_ptr: cute.Pointer,
        addend_ptr: cute.Pointer,
        size_packs: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        idx = Int32(bidx) * Int32(256) + Int32(tidx)
        if idx < size_packs:
            off = Int64(idx) * Int64(16)
            words = ld_global_v4_u32(Int64(x_ptr.toint()) + off)
            if cutlass.const_expr(self.has_addend):
                extra = ld_global_v4_u32(Int64(addend_ptr.toint()) + off)
                e0 = _encode_bf16_sentinel_word(add_bf16x2(words[0], extra[0]))
                e1 = _encode_bf16_sentinel_word(add_bf16x2(words[1], extra[1]))
                e2 = _encode_bf16_sentinel_word(add_bf16x2(words[2], extra[2]))
                e3 = _encode_bf16_sentinel_word(add_bf16x2(words[3], extra[3]))
            else:
                e0 = _encode_bf16_sentinel_word(words[0])
                e1 = _encode_bf16_sentinel_word(words[1])
                e2 = _encode_bf16_sentinel_word(words[2])
                e3 = _encode_bf16_sentinel_word(words[3])
            st_relaxed_sys_global_v4_u32(Int64(dst_ptr.toint()) + off, e0, e1, e2, e3)


@program_cache
def _compile_peer_sentinel_push(ordinal: int, has_addend: bool):
    fake = (
        make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
    )
    with torch.cuda.device(ordinal):
        raw = b12x_compile(
            _PeerSentinelPushKernel(has_addend),
            *fake,
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "test.mhc.peer_sentinel_push", 1, (bool(has_addend),)
            ),
        )

    def run(
        dst_addr: int, x: torch.Tensor, addend: torch.Tensor | None = None, stream=None
    ):
        size_packs = (x.numel() * x.element_size()) // 16
        add_t = addend if (has_addend and addend is not None) else x
        stream_int = stream.cuda_stream if hasattr(stream, "cuda_stream") else stream
        run_compiled(
            raw,
            (
                make_ptr(
                    Uint32, int(dst_addr), cute.AddressSpace.gmem, assumed_align=16
                ),
                make_ptr(
                    BFloat16, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                make_ptr(
                    BFloat16, add_t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                Int32(size_packs),
                cuda_stream_from_int_or_current(stream_int),
            ),
        )

    return run


class _SimulatedLamportRing:
    """Single-GPU multi-rank Lamport buffer harness matching PCIeOneshotAllReduce layout."""

    def __init__(
        self,
        *,
        world_size: int,
        shard_packs: int,
        region_packs: int,
        device: torch.device,
    ):
        self.world_size = int(world_size)
        self.shard_packs = int(shard_packs)
        self.region_packs = int(region_packs)
        self.device = device
        # Two ping-pong slots; each rank has [region_packs + world_size * shard_packs] x 16B.
        slot_packs_per_rank = self.region_packs + self.world_size * self.shard_packs
        self.slots = [
            [
                torch.zeros(slot_packs_per_rank * 4, dtype=torch.int32, device=device)
                for _ in range(self.world_size)
            ]
            for _ in range(2)
        ]
        # Pointer table: 2 * _MAX_RANKS uint64 entries (slot 0 then slot 1).
        peer_ptrs = [0] * (2 * _MAX_RANKS)
        for s in range(2):
            for r in range(self.world_size):
                peer_ptrs[s * _MAX_RANKS + r] = self.slots[s][r].data_ptr()
        self.peer_table = torch.tensor(peer_ptrs, dtype=torch.int64, device=device)

        # Signal buffers (256 KiB each, matching _CuTeOneshotBackend.meta_size()).
        signal_bytes = _CuTeOneshotBackend.meta_size()
        self.signals = [
            torch.zeros(signal_bytes, dtype=torch.uint8, device=device)
            for _ in range(self.world_size)
        ]
        sig_ptrs = [0] * _MAX_RANKS
        for r in range(self.world_size):
            sig_ptrs[r] = self.signals[r].data_ptr()
        self.signal_table = torch.tensor(sig_ptrs, dtype=torch.int64, device=device)

    @property
    def peer_table_address(self) -> int:
        return int(self.peer_table.data_ptr())

    @property
    def signal_table_address(self) -> int:
        return int(self.signal_table.data_ptr())

    def slot_table_address(self, slot: int) -> int:
        return int(self.peer_table.data_ptr()) + (slot & 1) * _MAX_RANKS * 8

    def shard_address(self, slot: int, dst_rank: int, src_rank: int) -> int:
        base = self.slots[slot & 1][dst_rank].data_ptr()
        return base + (self.region_packs + src_rank * self.shard_packs) * 16

    def reset_signals(self) -> None:
        for s in self.signals:
            s.zero_()

    def reset_slots(self) -> None:
        for slot_bufs in self.slots:
            for buf in slot_bufs:
                buf.zero_()

    def epoch_and_arrived(self, rank: int) -> tuple[int, int]:
        sig = self.signals[rank]
        epoch = int(
            sig[_LAMPORT_GRAPH_EPOCH_OFFSET : _LAMPORT_GRAPH_EPOCH_OFFSET + 4]
            .view(torch.int32)
            .item()
        )
        arrived = int(
            sig[_LAMPORT_GRAPH_ARRIVED_OFFSET : _LAMPORT_GRAPH_ARRIVED_OFFSET + 4]
            .view(torch.int32)
            .item()
        )
        return epoch, arrived

    def plain_epoch_and_arrived(self, rank: int) -> tuple[int, int]:
        sig = self.signals[rank]
        epoch = int(
            sig[_PLAIN_GRAPH_EPOCH_OFFSET : _PLAIN_GRAPH_EPOCH_OFFSET + 4]
            .view(torch.int32)
            .item()
        )
        arrived = int(
            sig[_PLAIN_GRAPH_ARRIVED_OFFSET : _PLAIN_GRAPH_ARRIVED_OFFSET + 4]
            .view(torch.int32)
            .item()
        )
        return epoch, arrived

    def populate_remote_peers(
        self,
        *,
        slot: int,
        target_rank: int,
        peer_xs: list[torch.Tensor],
        peer_addends: list[torch.Tensor] | None = None,
        stream=None,
    ) -> None:
        push = _compile_peer_sentinel_push(
            int(self.device.index or 0), peer_addends is not None
        )
        for src in range(self.world_size):
            if src == target_rank:
                continue
            dst_addr = self.shard_address(slot, target_rank, src)
            add = None if peer_addends is None else peer_addends[src]
            push(dst_addr, peer_xs[src], add, stream=stream)

    def populate_rsag_remote_peers(
        self,
        *,
        slot: int,
        target_rank: int,
        peer_xs: list[torch.Tensor],
        peer_addends: list[torch.Tensor] | None = None,
        cluster_size: int | None = None,
        stream=None,
    ) -> torch.Tensor:
        """Populate target_rank's Lamport slot for 2-hop RS+AG simulation.

        For packs owned by target_rank (Hop 1 RS), writes every peer's raw sentinel pack.
        For packs owned by peer != target_rank (Hop 2 AG), writes peer's reduced sentinel pack.
        Returns the canonical BF16 sum tensor (sentinel-encoded for bit-exact comparison).
        """
        tokens, hidden = peer_xs[0].shape
        packs = hidden // 8
        cs = (
            cluster_allreduce_cluster_size(tokens)
            if cluster_size is None
            else int(cluster_size)
        )
        packs_per_cta = packs // cs
        threads = ((packs_per_cta + 31) // 32) * 32
        num_warps = threads // 32
        dev = self.device

        # Compute warp-uniform owner[row, pack] matching ClusterMhcAllReducePostYNorm (rsag).
        rows_idx = torch.arange(tokens, device=dev, dtype=torch.int64)[:, None]
        pack_idx = torch.arange(packs, device=dev, dtype=torch.int64)[None, :]
        c_rank = pack_idx // packs_per_cta
        tid = pack_idx % packs_per_cta
        warp = tid // 32
        owner = (
            rows_idx + c_rank * num_warps + warp
        ) % self.world_size  # [tokens, packs]

        reduced_bf16 = _canonical_bf16_sum(peer_xs, peer_addends)
        # Sentinel-encode +0.0 -> -0.0 on reduced_bf16 (matching Hop-2 AG wire format).
        rbits = reduced_bf16.view(torch.uint16)
        reduced_enc_u16 = torch.where(
            rbits == 0,
            torch.tensor(0x8000, dtype=torch.uint16, device=dev),
            rbits,
        )
        reduced_enc_i32 = reduced_enc_u16.view(torch.int32).reshape(tokens, packs, 4)

        slot_buf = self.slots[slot & 1][target_rank]
        for src in range(self.world_size):
            if src == target_rank:
                continue
            raw_term = (
                peer_xs[src]
                if peer_addends is None
                else (peer_xs[src] + peer_addends[src])
            )
            sbits = raw_term.view(torch.uint16)
            src_enc_u16 = torch.where(
                sbits == 0,
                torch.tensor(0x8000, dtype=torch.uint16, device=dev),
                sbits,
            )
            src_enc_i32 = src_enc_u16.view(torch.int32).reshape(tokens, packs, 4)

            is_self_owned = (owner == target_rank).unsqueeze(-1)
            is_src_owned = (owner == src).unsqueeze(-1)
            zeros_i32 = torch.zeros_like(src_enc_i32)
            # In target_rank's shard `src`:
            # - where owner == target_rank: peer `src` pushed its raw partial (Hop 1 RS)
            # - where owner == src: owner `src` broadcast the reduced result (Hop 2 AG)
            # - otherwise: untouched (must remain 0!)
            shard_val = torch.where(
                is_self_owned,
                src_enc_i32,
                torch.where(is_src_owned, reduced_enc_i32, zeros_i32),
            )
            start_i32 = (self.region_packs + src * self.shard_packs) * 4
            end_i32 = start_i32 + tokens * packs * 4
            slot_buf[start_i32:end_i32].copy_(shard_val.reshape(-1))
        return reduced_enc_u16.view(torch.bfloat16)


def _canonical_bf16_sum(
    peer_xs: list[torch.Tensor],
    peer_addends: list[torch.Tensor] | None = None,
) -> torch.Tensor:
    """Exact canonical rank-order FP32 sum rounded to BF16 matching sentinel encoding."""
    acc = None
    for r, x in enumerate(peer_xs):
        term = x if peer_addends is None else (x + peer_addends[r])
        # Match Lamport sentinel encoding: +0.0 (0x0000) -> -0.0 (0x8000) before FP32 unpack.
        bits = term.view(torch.uint16)
        encoded = torch.where(
            bits == 0, torch.tensor(0x8000, dtype=torch.uint16, device=x.device), bits
        )
        f32 = encoded.view(torch.bfloat16).float()
        acc = f32 if acc is None else (acc + f32)
    return acc.to(torch.bfloat16)


def _make_mhc_tensors(
    tokens: int,
    hidden: int,
    world_size: int,
    norm_dtype: torch.dtype,
    device: torch.device,
    seed: int,
):
    torch.manual_seed(seed)
    peer_xs = [
        (
            torch.randn(tokens, hidden, dtype=torch.bfloat16, device=device) * 0.5
        ).contiguous()
        for _ in range(world_size)
    ]
    peer_addends = [
        (
            torch.randn(tokens, hidden, dtype=torch.bfloat16, device=device) * 0.25
        ).contiguous()
        for _ in range(world_size)
    ]
    residual = (
        torch.randn(tokens, 4, hidden, dtype=torch.bfloat16, device=device) * 0.5
    ).contiguous()
    prev_post = torch.rand(tokens, 4, dtype=torch.float32, device=device).contiguous()
    prev_comb = torch.softmax(
        torch.randn(tokens, 4, 4, dtype=torch.float32, device=device), dim=-1
    ).contiguous()
    incoming = torch.softmax(
        torch.randn(tokens, 4, dtype=torch.float32, device=device), dim=-1
    ).contiguous()
    norm_weight = (
        torch.randn(hidden, dtype=norm_dtype, device=device) * 0.2 + 1.0
    ).contiguous()
    return peer_xs, peer_addends, residual, prev_post, prev_comb, incoming, norm_weight


@pytest.mark.parametrize("hidden", [4096, 5120, 7168])
@pytest.mark.parametrize(
    "tokens", [1, 2, 4, 7, 8, 9, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512, 4096]
)
@pytest.mark.parametrize("world_size", [2, 4, 8])
@pytest.mark.parametrize("has_addend", [False, True])
def test_cluster_allreduce_post_y_norm_bit_exact_simulation(
    hidden: int, tokens: int, world_size: int, has_addend: bool
):
    _sm120_required()
    if hidden == 7168 and not (world_size == 4 and tokens == 512 and not has_addend):
        pytest.skip("spot coverage for H=7168")
    if tokens > 256 and not (
        (hidden == 5120 and world_size == 4 and (not has_addend or tokens == 512))
        or (hidden == 7168 and world_size == 4 and tokens == 512 and not has_addend)
    ):
        pytest.skip("high-token parity covered on H=5120/7168 TP4")
    # Keep full matrix on DeepSeek-V4.1 (H=5120, TP4) and representative coverage on H=4096 / TP2 / TP8.
    if hidden == 4096 and (
        tokens not in (1, 4, 8, 16, 32, 64, 128, 256) or world_size == 8
    ):
        pytest.skip("reduced matrix for H=4096")
    if world_size == 8 and (
        hidden != 5120 or tokens not in (1, 8, 16, 32, 64, 128, 256)
    ):
        pytest.skip("reduced matrix for TP8")
    if world_size == 2 and tokens not in (1, 2, 4, 8, 16, 32, 64, 128, 256):
        pytest.skip("reduced matrix for TP2")

    device = torch.device("cuda", torch.cuda.current_device())
    ordinal = int(device.index or 0)
    assert CLUSTER_AR_MHC_MAX_TOKENS == 4096
    assert _split_lagged_mod._CLUSTER_AR_MHC_MAX_ROW_BLOCKS == 128
    assert CLUSTER_AR_MHC_ONESHOT_MAX_TOKENS == 1
    required_sms = max(
        36,
        min(tokens, _split_lagged_mod._CLUSTER_AR_MHC_MAX_ROW_BLOCKS)
        * cluster_allreduce_cluster_size(tokens),
    )
    visible_sms = _split_lagged_mod._available_sm_count(device)
    req_bytes = max(8 * 1024 * 1024, tokens * hidden * 2)
    if visible_sms is not None and visible_sms < required_sms:
        assert not supports_cluster_allreduce_post_y_norm(
            device,
            tokens,
            hidden,
            torch.bfloat16,
            world_size,
            eager_buffer_bytes=req_bytes,
        )
        pytest.skip(
            f"requires >= {required_sms} SMs for full-grid Lamport co-residency, "
            f"device has {visible_sms}"
        )
    assert supports_cluster_allreduce_post_y_norm(
        device,
        tokens,
        hidden,
        torch.bfloat16,
        world_size,
        eager_buffer_bytes=req_bytes,
    )
    assert not supports_cluster_allreduce_post_y_norm(
        device,
        CLUSTER_AR_MHC_MAX_TOKENS + 1,
        hidden,
        torch.bfloat16,
        world_size,
        eager_buffer_bytes=(CLUSTER_AR_MHC_MAX_TOKENS + 1) * hidden * 2,
    )

    transport = cluster_allreduce_transport(tokens, world_size)
    norm_dtype = (
        torch.float32
        if (hidden == 5120 and tokens in (7, 16, 64) and world_size == 4)
        else torch.bfloat16
    )
    emit_mxfp8 = True
    release_dependents = tokens in (1, 8, 16, 32, 64, 128, 192, 256)

    peer_xs, peer_addends, residual, prev_post, prev_comb, incoming, norm_weight = (
        _make_mhc_tensors(
            tokens,
            hidden,
            world_size,
            norm_dtype,
            device,
            seed=2026 + hidden + tokens * 17 + world_size,
        )
    )
    addends = peer_addends if has_addend else None

    shard_packs = tokens * (hidden // 8) + 64
    region_packs = 128
    ring_fused = _SimulatedLamportRing(
        world_size=world_size,
        shard_packs=shard_packs,
        region_packs=region_packs,
        device=device,
    )

    # Compile fused kernel (rank 0) and standalone ClusterMhcPostYNorm.
    fused_runner = compile_cluster_allreduce_post_y_norm(
        ordinal,
        hidden,
        world_size,
        0,
        1e-20,
        norm_dtype,
        emit_mxfp8=emit_mxfp8,
        has_addend=has_addend,
        device_slot_selection=True,
        slot_bias=0,
        release_dependents=release_dependents,
        transport="auto",
    )
    post_y_runner = compile_cluster_post_y_norm(
        ordinal,
        hidden,
        False,
        1e-20,
        norm_dtype,
        cluster_size=cluster_allreduce_cluster_size(tokens),
        emit_mxfp8=emit_mxfp8,
    )
    load_programs(fused_runner)
    load_programs(post_y_runner)

    ring_ref = None
    if transport == "oneshot":
        ring_ref = _SimulatedLamportRing(
            world_size=world_size,
            shard_packs=shard_packs,
            region_packs=region_packs,
            device=device,
        )
        ar_launcher = get_oneshot_launcher(
            "bfloat16",
            world_size,
            0,
            True,
            True,
            0,
            "remote_push_full",
            256,
            ordinal,
            has_addend=has_addend,
        )
        ring_fused.populate_remote_peers(
            slot=0, target_rank=0, peer_xs=peer_xs, peer_addends=addends
        )
        ring_ref.populate_remote_peers(
            slot=0, target_rank=0, peer_xs=peer_xs, peer_addends=addends
        )
        ar_out = torch.empty_like(peer_xs[0])
        ar_kwargs = {"addend_address": peer_addends[0].data_ptr()} if has_addend else {}
        ar_launcher(
            ring_ref.peer_table_address,
            ring_ref.signal_table_address,
            peer_xs[0].data_ptr(),
            ar_out.data_ptr(),
            tokens * (hidden // 8),
            region_packs,
            shard_packs,
            0,
            0,
            0,
            0,
            16,
            **ar_kwargs,
        )
    else:
        ar_out = ring_fused.populate_rsag_remote_peers(
            slot=0, target_rank=0, peer_xs=peer_xs, peer_addends=addends
        )

    out_ref = torch.empty_like(residual)
    y_ref = torch.empty_like(peer_xs[0])
    av_ref = torch.empty((tokens, hidden), dtype=torch.uint8, device=device)
    as_ref = torch.empty((tokens, hidden // 32), dtype=torch.uint8, device=device)
    post_y_runner(
        ar_out,
        residual,
        prev_post,
        prev_comb,
        incoming,
        norm_weight,
        out_ref,
        y_ref,
        a_values=av_ref,
        a_scales=as_ref,
    )

    # Path 2 (Fused): ClusterMhcAllReducePostYNorm.
    out_fused = torch.empty_like(residual)
    y_fused = torch.empty_like(peer_xs[0])
    av_fused = torch.empty((tokens, hidden), dtype=torch.uint8, device=device)
    as_fused = torch.empty((tokens, hidden // 32), dtype=torch.uint8, device=device)
    fused_runner(
        ring_fused.peer_table_address,
        ring_fused.signal_table_address,
        peer_xs[0],
        residual,
        prev_post,
        prev_comb,
        incoming,
        norm_weight,
        out_fused,
        y_fused,
        shard_packs=shard_packs,
        payload_ready_region_packs=region_packs,
        input_addend=peer_addends[0] if has_addend else None,
        a_values=av_fused,
        a_scales=as_fused,
    )
    torch.cuda.synchronize()

    # 1. Exact 0-ULP bit-for-bit equality on ALL outputs (raw uint16 / uint8 bits!).
    assert torch.equal(out_fused.view(torch.uint16), out_ref.view(torch.uint16))
    assert torch.equal(y_fused.view(torch.uint16), y_ref.view(torch.uint16))
    assert torch.equal(av_fused, av_ref)
    assert torch.equal(as_fused, as_ref)

    # 2. Verify Lamport slots on rank 0 were completely zero-cleared and peers received exact packs!
    assert int(ring_fused.slots[0][0].any().item()) == 0
    if ring_ref is not None:
        assert torch.equal(ring_fused.slots[0][0], ring_ref.slots[0][0])
        for peer in range(1, world_size):
            assert torch.equal(ring_fused.slots[0][peer], ring_ref.slots[0][peer])
        assert ring_ref.epoch_and_arrived(0) == (1, 0)
    else:
        # In RS+AG, rank 0 must have written its own partial for peer-owned warps and
        # its reduced result for rank-0-owned warps into every peer's shard 0.
        for peer in range(1, world_size):
            start_i32 = (region_packs + 0 * shard_packs) * 4
            end_i32 = start_i32 + tokens * (hidden // 8) * 4
            assert int(ring_fused.slots[0][peer][start_i32:end_i32].any().item()) != 0

    # 3. Verify Lamport epoch advanced identically (epoch == 1, arrived == 0)
    #    and plain tagged epoch remained untouched.
    assert ring_fused.epoch_and_arrived(0) == (1, 0)
    assert ring_fused.plain_epoch_and_arrived(0) == (0, 0)

    # 4. Also verify non-zero rank (e.g. rank = world_size - 1) produces identical canonical 0-ULP output!
    if world_size == 4 and tokens in (1, 8, 16, 32, 48, 64, 128) and hidden == 5120:
        r_test = world_size - 1
        ring_r = _SimulatedLamportRing(
            world_size=world_size,
            shard_packs=shard_packs,
            region_packs=region_packs,
            device=device,
        )
        if transport == "oneshot":
            ring_r.populate_remote_peers(
                slot=0, target_rank=r_test, peer_xs=peer_xs, peer_addends=addends
            )
        else:
            ring_r.populate_rsag_remote_peers(
                slot=0, target_rank=r_test, peer_xs=peer_xs, peer_addends=addends
            )
        fused_r = compile_cluster_allreduce_post_y_norm(
            ordinal,
            hidden,
            world_size,
            r_test,
            1e-20,
            norm_dtype,
            emit_mxfp8=emit_mxfp8,
            has_addend=has_addend,
            device_slot_selection=True,
            slot_bias=0,
            release_dependents=release_dependents,
            transport="auto",
        )
        load_programs(fused_r)
        out_r = torch.empty_like(residual)
        y_r = torch.empty_like(peer_xs[0])
        av_r = torch.empty_like(av_fused)
        as_r = torch.empty_like(as_fused)
        fused_r(
            ring_r.peer_table_address,
            ring_r.signal_table_address,
            peer_xs[r_test],
            residual,
            prev_post,
            prev_comb,
            incoming,
            norm_weight,
            out_r,
            y_r,
            shard_packs=shard_packs,
            payload_ready_region_packs=region_packs,
            input_addend=peer_addends[r_test] if has_addend else None,
            a_values=av_r,
            a_scales=as_r,
        )
        torch.cuda.synchronize()
        # Because summation is in canonical rank order 0..W-1, rank W-1 matches rank 0 bit-for-bit!
        assert torch.equal(out_r.view(torch.uint16), out_fused.view(torch.uint16))
        assert torch.equal(y_r.view(torch.uint16), y_fused.view(torch.uint16))
        assert torch.equal(av_r, av_fused)
        assert torch.equal(as_r, as_fused)
        assert int(ring_r.slots[0][r_test].any().item()) == 0
        assert ring_r.epoch_and_arrived(r_test) == (1, 0)


def test_cluster_allreduce_sizing_and_transport_policy():
    """Verify AllReduce cluster sizing (4/1) and RSAG cutoff (M>=2) leave non-AR sizing at 8/4/1."""
    assert CLUSTER_AR_MHC_ONESHOT_MAX_TOKENS == 1
    for m in (1, 2, 3, 4):
        assert cluster_allreduce_cluster_size(m) == 4
        assert split_lagged_cluster_size(m) == 8
    for m in (5, 8, 16):
        assert cluster_allreduce_cluster_size(m) == 1
        assert split_lagged_cluster_size(m) == 8
    for m in (17, 32, 41):
        assert cluster_allreduce_cluster_size(m) == 1
        assert split_lagged_cluster_size(m) == 4
    for m in (42, 48, 64):
        assert cluster_allreduce_cluster_size(m) == 1
        assert split_lagged_cluster_size(m) == 2
    for m in (65, 128):
        assert cluster_allreduce_cluster_size(m) == 1
        assert split_lagged_cluster_size(m) == 1

    for ws in (2, 3, 4, 6, 8):
        assert cluster_allreduce_transport(1, ws) == "oneshot"
    for m in (2, 4, 8, 16, 32, 64, 128):
        assert cluster_allreduce_transport(m, 2) == "oneshot"
        for ws in (3, 4, 6, 8):
            assert cluster_allreduce_transport(m, ws) == "rsag"


def test_supports_cluster_allreduce_post_y_norm_lamport_coresidency(monkeypatch):
    """Verify full-grid CTA co-residency check rejects oversubscribed cluster grids."""
    sm_holder = {"count": 188}
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (12, 0))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev=None: SimpleNamespace(multi_processor_count=sm_holder["count"]),
    )
    monkeypatch.setattr(
        _split_lagged_mod, "_stream_green_ctx_sm_count", lambda *_args, **_kwargs: None
    )
    dev = torch.device("cuda", 0)

    # On 188-SM RTX PRO 6000: M=48 with cluster_size=4 launches 192 > 188 CTAs -> rejected.
    assert not supports_cluster_allreduce_post_y_norm(
        dev, 48, 5120, torch.bfloat16, 4, cluster_size=4
    )
    # M=48 with cluster_size=1 (and default 5-arg call) launches 48 <= 188 CTAs -> accepted.
    assert supports_cluster_allreduce_post_y_norm(
        dev, 48, 5120, torch.bfloat16, 4, cluster_size=1
    )
    assert supports_cluster_allreduce_post_y_norm(dev, 48, 5120, torch.bfloat16, 4)
    assert not supports_cluster_allreduce_post_y_norm(
        dev, 16, 5120, torch.bfloat16, 4, cluster_size=3
    )
    # Non-portable hardware cluster sizes (>8 or non-power-of-two) must be rejected.
    for bad_cs in (5, 10, 16):
        assert not supports_cluster_allreduce_post_y_norm(
            dev, 1, 5120, torch.bfloat16, 4, cluster_size=bad_cs
        )
    # TP2 and TP8 obey the same co-residency bound.
    for ws in (2, 8):
        assert supports_cluster_allreduce_post_y_norm(dev, 48, 5120, torch.bfloat16, ws)
        assert not supports_cluster_allreduce_post_y_norm(
            dev, 48, 5120, torch.bfloat16, ws, cluster_size=4
        )

    # Default 5-arg call fails closed at PCIeOneshotAllReduce's default 8 MiB eager buffer
    # (585 at H=7168, 819 at H=5120, 1024 at H=4096); explicit eager_buffer_bytes / shard_packs
    # unlocks up to 4096 tokens across both 188-SM RTX PRO 6000 and 170-SM RTX 5090.
    for sms in (188, 170):
        sm_holder["count"] = sms
        for m in (1, 2, 3, 4, 5, 16, 32, 48, 64, 128, 192, 256, 512, 819):
            assert supports_cluster_allreduce_post_y_norm(
                dev, m, 5120, torch.bfloat16, 4
            )
        for m in (820, 2048, 4096):
            assert not supports_cluster_allreduce_post_y_norm(
                dev, m, 5120, torch.bfloat16, 4
            )
        assert supports_cluster_allreduce_post_y_norm(dev, 585, 7168, torch.bfloat16, 4)
        assert not supports_cluster_allreduce_post_y_norm(
            dev, 586, 7168, torch.bfloat16, 4
        )
        assert supports_cluster_allreduce_post_y_norm(
            dev, 1024, 4096, torch.bfloat16, 4
        )
        assert not supports_cluster_allreduce_post_y_norm(
            dev, 1025, 4096, torch.bfloat16, 4
        )
        assert not supports_cluster_allreduce_post_y_norm(
            dev,
            4097,
            5120,
            torch.bfloat16,
            4,
            eager_buffer_bytes=4097 * 5120 * 2,
        )
        # Explicit eager_buffer_bytes / shard_packs checks fail closed past declared capacity.
        default_8mib = 8 * 1024 * 1024
        assert supports_cluster_allreduce_post_y_norm(
            dev, 512, 5120, torch.bfloat16, 4, eager_buffer_bytes=default_8mib
        )
        assert not supports_cluster_allreduce_post_y_norm(
            dev, 4096, 5120, torch.bfloat16, 4, eager_buffer_bytes=default_8mib
        )
        assert supports_cluster_allreduce_post_y_norm(
            dev,
            4096,
            5120,
            torch.bfloat16,
            4,
            eager_buffer_bytes=4096 * 5120 * 2,
        )
        assert not supports_cluster_allreduce_post_y_norm(
            dev, 4096, 5120, torch.bfloat16, 4, shard_packs=4096 * (5120 // 8) - 1
        )
        assert supports_cluster_allreduce_post_y_norm(
            dev, 4096, 5120, torch.bfloat16, 4, shard_packs=4096 * (5120 // 8)
        )

    # Under a 120-SM partition: M=32 cs=4 (128 > 120) and M>=128 cs=1 (128 > 120) are rejected.
    sm_holder["count"] = 120
    assert not supports_cluster_allreduce_post_y_norm(
        dev, 32, 5120, torch.bfloat16, 4, cluster_size=4
    )
    assert supports_cluster_allreduce_post_y_norm(
        dev, 32, 5120, torch.bfloat16, 4, cluster_size=1
    )
    for m in (128, 192, 256):
        assert not supports_cluster_allreduce_post_y_norm(
            dev, m, 5120, torch.bfloat16, 4
        )
    assert supports_cluster_allreduce_post_y_norm(dev, 120, 5120, torch.bfloat16, 4)


def test_safe_cluster_allreduce_size_clamp():
    """Verify rank-uniform cluster-size capping is SM-independent and validates co-residency."""
    # M >= 5 deterministically caps to cs=1 regardless of local SM count (188, 176, 170, 120, or None).
    for sms in (256, 188, 176, 170, 120, None):
        assert _safe_cluster_allreduce_size(48, 4, sms) == 1
        assert _safe_cluster_allreduce_size(32, 4, sms) == 1
        assert _safe_cluster_allreduce_size(16, 8, sms) == 1
        assert _safe_cluster_allreduce_size(32, 8, sms) == 1
    # M <= 4 deterministically caps cs=8 -> cs=4 and preserves legal cs <= 4 across all SM counts >= 16.
    for sms in (188, 120, 48, None):
        assert _safe_cluster_allreduce_size(4, 8, sms) == 4
        assert _safe_cluster_allreduce_size(4, 4, sms) == 4
        assert _safe_cluster_allreduce_size(4, 2, sms) == 2
        assert _safe_cluster_allreduce_size(5, 2, sms) == 1
        assert _safe_cluster_allreduce_size(1, 8, sms) == 4
        assert _safe_cluster_allreduce_size(1, 1, sms) == 1

    assert _safe_cluster_allreduce_size(192, 4, 188) == 1
    assert _safe_cluster_allreduce_size(256, 4, 128) == 1
    with pytest.raises(ValueError, match="<= available SM count"):
        _safe_cluster_allreduce_size(128, 1, 120)
    with pytest.raises(ValueError, match="<= available SM count"):
        _safe_cluster_allreduce_size(192, 4, 120)
    with pytest.raises(ValueError, match="<= available SM count"):
        _safe_cluster_allreduce_size(4, 4, 12)
    with pytest.raises(ValueError, match="cluster_size must be >= 1"):
        _safe_cluster_allreduce_size(4, 0, 188)
    for bad_cs in (3, 5, 10, 16):
        with pytest.raises(ValueError, match="is not legal"):
            _safe_cluster_allreduce_size(4, bad_cs, 188)


@pytest.mark.parametrize(
    "tokens,hidden,emit_rows,min_amax",
    [
        (1, 5120, None, 0.0),
        (4, 7168, True, 1e-4),
        (128, 4096, False, 0.0),
        (129, 5120, True, 0.0),
    ],
)
def test_cluster_dense_mxfp8_matches_row_quantizer(tokens, hidden, emit_rows, min_amax):
    """Compare active bytes and poisoned MMA padding on both post-update paths."""
    _sm120_required()
    device = torch.device("cuda", torch.cuda.current_device())
    world_size = 4
    if not supports_cluster_allreduce_post_y_norm(
        device, tokens, hidden, torch.bfloat16, world_size
    ):
        pytest.skip("insufficient SMs for full-grid Lamport co-residency")
    xs, _, residual, post, comb, incoming, weight = _make_mhc_tensors(
        tokens, hidden, world_size, torch.bfloat16, device, seed=42
    )
    weight[:32].zero_()
    out = torch.empty_like(residual)
    y = torch.empty_like(xs[0])
    values = torch.empty_like(y, dtype=torch.uint8)
    scales = torch.empty((tokens, hidden // 32), device=device, dtype=torch.uint8)
    size = ((tokens + 127) // 128) * (hidden // 128) * 512
    mma = torch.empty(size + 16, device=device, dtype=torch.uint8)
    ref_values, ref_scales = torch.empty_like(values), torch.empty_like(scales)
    ref_mma = torch.empty_like(mma[:size])
    opts = dict(emit_mxfp8_dense=True, emit_scale_rows=emit_rows, min_amax=min_amax)
    local = compile_cluster_post_y_norm(
        device.index,
        hidden,
        False,
        1e-20,
        weight.dtype,
        cluster_size=split_lagged_cluster_size(tokens),
        **opts,
    )
    fused = compile_cluster_allreduce_post_y_norm(
        device.index, hidden, world_size, 0, 1e-20, weight.dtype, **opts
    )
    load_programs(local)
    load_programs(fused)
    packs = tokens * (hidden // 8)
    ring = _SimulatedLamportRing(
        world_size=world_size, shard_packs=packs, region_packs=64, device=device
    )
    if cluster_allreduce_transport(tokens, world_size) == "rsag":
        ring.populate_rsag_remote_peers(slot=0, target_rank=0, peer_xs=xs)
    else:
        ring.populate_remote_peers(slot=0, target_rank=0, peer_xs=xs)
    inputs = (xs[0], residual, post, comb, incoming, weight, out, y)
    for runner, args, kwargs in (
        (local, inputs, {}),
        (
            fused,
            (ring.peer_table_address, ring.signal_table_address, *inputs),
            dict(shard_packs=packs, payload_ready_region_packs=64),
        ),
    ):
        mma.fill_(19)
        values.fill_(19)
        scales.fill_(19)
        runner(
            *args,
            **kwargs,
            a_values=values,
            a_scales=scales if emit_rows else None,
            a_scales_mma=mma[:size],
        )
        quantize_mxfp8_rows_cute(
            y, ref_values, ref_scales, ref_mma, expected_m=tokens, min_amax=min_amax
        )
        assert torch.equal(values, ref_values)
        if emit_rows:
            assert torch.equal(scales, ref_scales)
        assert torch.equal(mma[:size], ref_mma)
        assert torch.all(mma[size:] == 19)


class _StubCompiled:
    def __init__(self, cs: int, transport: str):
        self.cluster_size = cs
        self.transport = transport
        self.__b12x_programs__ = (ProgramKey("cute", f"stub:{cs}:{transport}"),)


def _make_cpu_call_args(tokens: int, hidden: int = 5120):
    x = torch.empty((tokens, hidden), dtype=torch.bfloat16)
    residual = torch.empty((tokens, 4, hidden), dtype=torch.bfloat16)
    prev_post = torch.empty((tokens, 4), dtype=torch.float32)
    prev_comb = torch.empty((tokens, 4, 4), dtype=torch.float32)
    incoming = torch.empty((tokens, 4), dtype=torch.float32)
    norm_weight = torch.empty((hidden,), dtype=torch.bfloat16)
    out = torch.empty_like(residual)
    y = torch.empty_like(x)
    return (x, residual, prev_post, prev_comb, incoming, norm_weight, out, y)


def test_cluster_dense_mxfp8_rejects_missing_or_short_outputs(monkeypatch):
    """Reject missing payloads and truncated final MMA tiles before launch."""
    monkeypatch.setattr(torch.cuda, "device", lambda _ord: contextlib.nullcontext())
    monkeypatch.setattr(_split_lagged_mod, "current_cuda_stream", lambda: None)
    monkeypatch.setattr(
        _split_lagged_mod,
        "b12x_compile",
        lambda k, *args, **kw: _StubCompiled(k.cluster_size, "oneshot"),
    )
    tokens, hidden = 129, 4096
    inputs = _make_cpu_call_args(tokens, hidden)
    values = torch.empty(tokens, hidden, dtype=torch.uint8)
    scales = torch.empty(tokens, hidden // 32, dtype=torch.uint8)
    mma = torch.empty(2 * (hidden // 128) * 512 + 16, dtype=torch.uint8)
    for compile_fn, params, prefix, kwargs in (
        (compile_cluster_post_y_norm, (False,), (), {}),
        (
            compile_cluster_allreduce_post_y_norm,
            (4, 0),
            (16, 32),
            dict(shard_packs=tokens * (hidden // 8)),
        ),
    ):
        compile_fn.cache_clear()
        try:
            run = compile_fn(
                0,
                hidden,
                *params,
                1e-20,
                torch.bfloat16,
                cluster_size=1,
                emit_mxfp8_dense=True,
                emit_scale_rows=True,
                use_pdl=False,
            )
            with pytest.raises(ValueError, match="a_values"):
                run(*prefix, *inputs, **kwargs)
            with pytest.raises(ValueError, match="a_scales to be allocated"):
                run(*prefix, *inputs, **kwargs, a_values=values)
            with pytest.raises(ValueError, match="a_scales_mma to be allocated"):
                run(*prefix, *inputs, **kwargs, a_values=values, a_scales=scales)
            for av, sf, am, error in (
                (values[:-1], scales, mma, "a_values requires"),
                (values, scales[:-1], mma, "a_scales requires"),
                (values, scales, mma[:-17], "32768"),
                (values, scales, mma[1:], "aligned"),
                (values, scales, mma.expand(2, -1), "dense MMA storage"),
            ):
                with pytest.raises(ValueError, match=error):
                    run(
                        *prefix,
                        *inputs,
                        **kwargs,
                        a_values=av,
                        a_scales=sf,
                        a_scales_mma=am,
                    )
        finally:
            compile_fn.cache_clear()


def test_compile_cluster_allreduce_post_y_norm_clamps_oversubscribed_caller(
    monkeypatch,
):
    """Verify unmodified callers passing cluster_size=4 compile and dispatch cs=1 at M=48."""
    compiled_specs: list[tuple[int, str]] = []
    dispatched: list[tuple[int, str, int]] = []
    clamp_calls: list[tuple[int, int, int | None]] = []
    sm_holder = {"count": 188}
    real_clamp = _safe_cluster_allreduce_size

    def tracking_clamp(tokens, requested_cs, sm_count, *, hidden=5120):
        clamp_calls.append((int(tokens), int(requested_cs), sm_count))
        return real_clamp(tokens, requested_cs, sm_count, hidden=hidden)

    def fake_compile(kernel, *_args, **_kwargs):
        spec = (kernel.cluster_size, kernel.transport)
        compiled_specs.append(spec)
        return _StubCompiled(kernel.cluster_size, kernel.transport)

    def fake_run_compiled(raw, args):
        tokens_arg = int(args[-2])
        dispatched.append((raw.cluster_size, raw.transport, tokens_arg))

    compile_cluster_allreduce_post_y_norm.cache_clear()
    try:
        monkeypatch.setattr(torch.cuda, "device", lambda _ord: contextlib.nullcontext())
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda _dev=None: SimpleNamespace(multi_processor_count=sm_holder["count"]),
        )
        monkeypatch.setattr(
            _split_lagged_mod,
            "_stream_green_ctx_sm_count",
            lambda *_args, **_kwargs: None,
        )
        monkeypatch.setattr(_split_lagged_mod, "current_cuda_stream", lambda: None)
        monkeypatch.setattr(
            _split_lagged_mod, "cuda_stream_from_int_or_current", lambda _s: None
        )
        monkeypatch.setattr(_split_lagged_mod, "b12x_compile", fake_compile)
        monkeypatch.setattr(_split_lagged_mod, "run_compiled", fake_run_compiled)
        monkeypatch.setattr(
            _split_lagged_mod, "_safe_cluster_allreduce_size", tracking_clamp
        )

        # Callers reusing split_lagged_cluster_size pass cluster_size=4, transport="rsag"
        # identically for M=32 and M=48 on a 188-SM RTX PRO 6000.
        runner = compile_cluster_allreduce_post_y_norm(
            0,
            5120,
            4,
            0,
            1e-20,
            torch.bfloat16,
            cluster_size=4,
            transport="rsag",
        )
        assert compiled_specs == [(4, "rsag"), (1, "rsag")]
        assert {pk.key for pk in program_keys(runner)} == {
            "stub:4:rsag",
            "stub:1:rsag",
        }

        # Same cached runner keeps cs=4 for M<=4 and deterministically caps M>=5 to cs=1
        # identically across all ranks regardless of local SM count.
        runner(16, 32, *_make_cpu_call_args(4), shard_packs=4 * 640)
        runner(16, 32, *_make_cpu_call_args(32), shard_packs=32 * 640)
        runner(16, 32, *_make_cpu_call_args(48), shard_packs=48 * 640)
        assert dispatched == [(4, "rsag", 4), (1, "rsag", 32), (1, "rsag", 48)]
        assert (48, 4, 188) in clamp_calls

        # Also verify cluster_size=8 with transport="auto" on a 120-SM green context:
        # M=1 caps 8 -> 4, M=16 and M=32 cap 8 -> 1 (identical to a 188-SM peer).
        compiled_specs.clear()
        dispatched.clear()
        sm_holder["count"] = 120
        compile_cluster_allreduce_post_y_norm.cache_clear()
        runner_c8 = compile_cluster_allreduce_post_y_norm(
            0,
            5120,
            4,
            0,
            1e-20,
            torch.bfloat16,
            cluster_size=8,
            transport="auto",
        )
        assert compiled_specs == [(4, "oneshot"), (4, "rsag"), (1, "rsag")]
        runner_c8(16, 32, *_make_cpu_call_args(1), shard_packs=640)
        runner_c8(16, 32, *_make_cpu_call_args(16), shard_packs=16 * 640)
        runner_c8(16, 32, *_make_cpu_call_args(32), shard_packs=32 * 640)
        assert dispatched == [(4, "oneshot", 1), (1, "rsag", 16), (1, "rsag", 32)]
        with pytest.raises(ValueError, match="<= available SM count"):
            runner_c8(16, 32, *_make_cpu_call_args(128), shard_packs=128 * 640)

        # Verify explicit cluster_size=2 compiles only reachable (2, oneshot), (2, rsag), (1, rsag).
        compiled_specs.clear()
        dispatched.clear()
        compile_cluster_allreduce_post_y_norm.cache_clear()
        runner_c2 = compile_cluster_allreduce_post_y_norm(
            0,
            5120,
            4,
            0,
            1e-20,
            torch.bfloat16,
            cluster_size=2,
            transport="auto",
        )
        assert compiled_specs == [(2, "oneshot"), (2, "rsag"), (1, "rsag")]
        runner_c2(16, 32, *_make_cpu_call_args(1), shard_packs=640)
        runner_c2(16, 32, *_make_cpu_call_args(4), shard_packs=4 * 640)
        runner_c2(16, 32, *_make_cpu_call_args(5), shard_packs=5 * 640)
        assert dispatched == [(2, "oneshot", 1), (2, "rsag", 4), (1, "rsag", 5)]

        # Illegal non-portable cluster_size=16 fails closed at compile time.
        with pytest.raises(ValueError, match="is not legal"):
            compile_cluster_allreduce_post_y_norm(
                0,
                5120,
                4,
                0,
                1e-20,
                torch.bfloat16,
                cluster_size=16,
                transport="auto",
            )
    finally:
        compile_cluster_allreduce_post_y_norm.cache_clear()


def test_compile_cluster_allreduce_post_y_norm_no_unreachable_cs8(monkeypatch):
    """Verify legacy cluster_size=8 callers never compile unreachable cs=8 cubins or plans."""
    compiled_specs: list[tuple[int, str]] = []
    dispatched: list[tuple[int, str, int]] = []

    def fake_compile(kernel, *_args, **_kwargs):
        spec = (kernel.cluster_size, kernel.transport)
        compiled_specs.append(spec)
        return _StubCompiled(kernel.cluster_size, kernel.transport)

    def fake_run_compiled(raw, args):
        dispatched.append((raw.cluster_size, raw.transport, int(args[-2])))

    compile_cluster_allreduce_post_y_norm.cache_clear()
    try:
        monkeypatch.setattr(torch.cuda, "device", lambda _ord: contextlib.nullcontext())
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda _dev=None: SimpleNamespace(multi_processor_count=188),
        )
        monkeypatch.setattr(
            _split_lagged_mod,
            "_stream_green_ctx_sm_count",
            lambda *_args, **_kwargs: None,
        )
        monkeypatch.setattr(_split_lagged_mod, "current_cuda_stream", lambda: None)
        monkeypatch.setattr(
            _split_lagged_mod, "cuda_stream_from_int_or_current", lambda _s: None
        )
        monkeypatch.setattr(_split_lagged_mod, "b12x_compile", fake_compile)
        monkeypatch.setattr(_split_lagged_mod, "run_compiled", fake_run_compiled)

        expected_by_mode = {
            (4, "auto"): [(4, "oneshot"), (4, "rsag"), (1, "rsag")],
            (4, "oneshot"): [(4, "oneshot"), (1, "oneshot")],
            (4, "rsag"): [(4, "rsag"), (1, "rsag")],
            (2, "auto"): [(4, "oneshot"), (1, "oneshot")],
        }
        for hidden in (4096, 5120, 7168):
            for (ws, transport), expected in expected_by_mode.items():
                compiled_specs.clear()
                compile_cluster_allreduce_post_y_norm.cache_clear()
                runner = compile_cluster_allreduce_post_y_norm(
                    0,
                    hidden,
                    ws,
                    0,
                    1e-20,
                    torch.bfloat16,
                    cluster_size=8,
                    transport=transport,
                )
                assert compiled_specs == expected
                assert all(cs != 8 for cs, _ in compiled_specs)
                assert {pk.key for pk in program_keys(runner)} == {
                    f"stub:{cs}:{t}" for cs, t in expected
                }

        # Verify runtime dispatch across all regimes (including 129..256 multi-row)
        # and verify capture SM floor is capped at _CLUSTER_AR_MHC_MAX_ROW_BLOCKS (128).
        from b12x._lib.utils.device import track_capture_min_compute_sms

        compile_cluster_allreduce_post_y_norm.cache_clear()
        runner = compile_cluster_allreduce_post_y_norm(
            0, 5120, 4, 0, 1e-20, torch.bfloat16, cluster_size=8, transport="auto"
        )
        with track_capture_min_compute_sms() as min_sms:
            for m in (1, 2, 4, 5, 48, 128, 192, 256):
                runner(16, 32, *_make_cpu_call_args(m), shard_packs=m * 640)
        assert dispatched == [
            (4, "oneshot", 1),
            (4, "rsag", 2),
            (4, "rsag", 4),
            (1, "rsag", 5),
            (1, "rsag", 48),
            (1, "rsag", 128),
            (1, "rsag", 192),
            (1, "rsag", 256),
        ]
        assert min_sms["min_compute_sms"] == 128
        with pytest.raises(ValueError, match="<= available SM count"):
            runner(
                16,
                32,
                *_make_cpu_call_args(256),
                shard_packs=256 * 640,
                available_sms=120,
            )
    finally:
        compile_cluster_allreduce_post_y_norm.cache_clear()


def test_green_context_and_available_sms_sm_guard(monkeypatch):
    """Verify runtime green-context SM queries and available_sms are never frozen in @program_cache."""
    from b12x._lib import compiler as _b12x_compiler

    normal_stream = SimpleNamespace(cuda_stream=0x1001)
    green_120_stream = SimpleNamespace(cuda_stream=0x2002)
    error_stream = SimpleNamespace(cuda_stream=0x3003)
    null_stream = SimpleNamespace(cuda_stream=0)
    active_stream = {"cur": normal_stream}
    dispatched: list[tuple[int, str, int]] = []
    driver_queries: list[int] = []

    def fake_cu_stream_get_green_ctx(cu_stream):
        raw = int(cu_stream)
        driver_queries.append(raw)
        if raw == 0x2002:
            return (cuda.CUresult.CUDA_SUCCESS, 0xBEEF)
        if raw == 0x3003:
            return (cuda.CUresult.CUDA_ERROR_INVALID_VALUE, None)
        # Non-green stream returns CUDA_SUCCESS with null CUgreenCtx handle (0x0).
        return (cuda.CUresult.CUDA_SUCCESS, 0)

    def fake_cu_green_ctx_get_dev_resource(green_ctx, res_type):
        assert int(green_ctx) == 0xBEEF
        assert res_type == cuda.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM
        return (
            cuda.CUresult.CUDA_SUCCESS,
            SimpleNamespace(sm=SimpleNamespace(smCount=120)),
        )

    def fake_compile(kernel, *_args, **_kwargs):
        return _StubCompiled(kernel.cluster_size, kernel.transport)

    def fake_run_compiled(raw, args):
        dispatched.append((raw.cluster_size, raw.transport, int(args[-2])))

    dev = torch.device("cuda", 0)
    compile_cluster_allreduce_post_y_norm.cache_clear()
    try:
        monkeypatch.setattr(torch.cuda, "device", lambda _ord: contextlib.nullcontext())
        monkeypatch.setattr(
            torch.cuda, "get_device_capability", lambda _dev=None: (12, 0)
        )
        # Physical device always reports 188 SMs even when running under a 120-SM green context.
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda _dev=None: SimpleNamespace(multi_processor_count=188),
        )
        monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
        monkeypatch.setattr(
            torch.cuda, "current_stream", lambda _dev=None: active_stream["cur"]
        )
        monkeypatch.setattr(
            _split_lagged_mod,
            "current_cuda_stream",
            lambda: cuda.CUstream(active_stream["cur"].cuda_stream),
        )
        monkeypatch.setattr(
            _split_lagged_mod,
            "cuda_stream_from_int_or_current",
            lambda s: cuda.CUstream(
                active_stream["cur"].cuda_stream if s is None else int(s)
            ),
        )
        monkeypatch.setattr(
            _split_lagged_mod.cuda,
            "cuStreamGetGreenCtx",
            fake_cu_stream_get_green_ctx,
            raising=False,
        )
        monkeypatch.setattr(
            _split_lagged_mod.cuda,
            "cuGreenCtxGetDevResource",
            fake_cu_green_ctx_get_dev_resource,
            raising=False,
        )
        monkeypatch.setattr(
            _split_lagged_mod.cuda,
            "cuCtxGetCurrent",
            lambda: (cuda.CUresult.CUDA_SUCCESS, 0),
            raising=False,
        )
        monkeypatch.setattr(_split_lagged_mod, "b12x_compile", fake_compile)
        monkeypatch.setattr(_split_lagged_mod, "run_compiled", fake_run_compiled)

        # 1. supports_cluster_allreduce_post_y_norm respects available_sms=120 override.
        assert supports_cluster_allreduce_post_y_norm(dev, 128, 5120, torch.bfloat16, 4)
        assert not supports_cluster_allreduce_post_y_norm(
            dev, 128, 5120, torch.bfloat16, 4, available_sms=120
        )
        assert supports_cluster_allreduce_post_y_norm(
            dev, 120, 5120, torch.bfloat16, 4, available_sms=120
        )
        assert not supports_cluster_allreduce_post_y_norm(
            dev, 48, 5120, torch.bfloat16, 4, cluster_size=4, available_sms=120
        )
        assert supports_cluster_allreduce_post_y_norm(
            dev, 48, 5120, torch.bfloat16, 4, available_sms=120
        )

        # 2. supports_cluster_allreduce_post_y_norm queries green-context SMs from stream / current_stream.
        assert not supports_cluster_allreduce_post_y_norm(
            dev, 128, 5120, torch.bfloat16, 4, stream=green_120_stream
        )
        assert supports_cluster_allreduce_post_y_norm(
            dev, 120, 5120, torch.bfloat16, 4, stream=green_120_stream
        )
        # Driver error gracefully falls back to physical 188 SMs.
        assert supports_cluster_allreduce_post_y_norm(
            dev, 128, 5120, torch.bfloat16, 4, stream=error_stream
        )
        active_stream["cur"] = green_120_stream
        assert not supports_cluster_allreduce_post_y_norm(
            dev, 128, 5120, torch.bfloat16, 4
        )
        assert supports_cluster_allreduce_post_y_norm(dev, 120, 5120, torch.bfloat16, 4)

        # 2b. Null stream (0) and offline compile workers never invoke CUDA driver green-ctx queries.
        driver_queries.clear()
        assert supports_cluster_allreduce_post_y_norm(
            dev, 128, 5120, torch.bfloat16, 4, stream=null_stream
        )
        assert driver_queries == []
        monkeypatch.setattr(_b12x_compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", 0)
        assert supports_cluster_allreduce_post_y_norm(
            dev, 128, 5120, torch.bfloat16, 4, stream=green_120_stream
        )
        assert driver_queries == []
        monkeypatch.setattr(_b12x_compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", None)

        # 3. Compile ONE cached runner while on the 188-SM normal stream (must NOT freeze 188 SMs!).
        active_stream["cur"] = normal_stream
        runner = compile_cluster_allreduce_post_y_norm(
            0, 5120, 4, 0, 1e-20, torch.bfloat16, cluster_size=4, transport="rsag"
        )
        # Same cached runner allows M=128 and M=256 on 188-SM normal stream.
        runner(16, 32, *_make_cpu_call_args(128), shard_packs=128 * 640)
        assert dispatched[-1] == (1, "rsag", 128)
        runner(16, 32, *_make_cpu_call_args(256), shard_packs=256 * 640)
        assert dispatched[-1] == (1, "rsag", 256)

        # Same cached runner (NO cache_clear!) rejects M=128/256 on 120-SM green stream and clamps M=48 -> cs=1.
        with pytest.raises(ValueError, match="<= available SM count"):
            runner(
                16,
                32,
                *_make_cpu_call_args(128),
                shard_packs=128 * 640,
                stream=green_120_stream,
            )
        with pytest.raises(ValueError, match="<= available SM count"):
            runner(
                16,
                32,
                *_make_cpu_call_args(256),
                shard_packs=256 * 640,
                stream=green_120_stream,
            )
        runner(
            16,
            32,
            *_make_cpu_call_args(48),
            shard_packs=48 * 640,
            stream=green_120_stream,
        )
        assert dispatched[-1] == (1, "rsag", 48)
        runner(
            16,
            32,
            *_make_cpu_call_args(120),
            shard_packs=120 * 640,
            stream=green_120_stream,
        )
        assert dispatched[-1] == (1, "rsag", 120)

        # Also works via current stream switch without passing stream explicitly.
        active_stream["cur"] = green_120_stream
        with pytest.raises(ValueError, match="<= available SM count"):
            runner(16, 32, *_make_cpu_call_args(128), shard_packs=128 * 640)
        runner(16, 32, *_make_cpu_call_args(48), shard_packs=48 * 640)
        assert dispatched[-1] == (1, "rsag", 48)

        # Explicit available_sms override on normal stream also enforces co-residency and clamps M=48 -> cs=1.
        active_stream["cur"] = normal_stream
        with pytest.raises(ValueError, match="<= available SM count"):
            runner(
                16,
                32,
                *_make_cpu_call_args(128),
                shard_packs=128 * 640,
                available_sms=120,
            )
        runner(
            16,
            32,
            *_make_cpu_call_args(48),
            shard_packs=48 * 640,
            available_sms=120,
        )
        assert dispatched[-1] == (1, "rsag", 48)

        # Back on 188-SM normal stream, M=128 succeeds again on the same cached runner.
        runner(16, 32, *_make_cpu_call_args(128), shard_packs=128 * 640)
        assert dispatched[-1] == (1, "rsag", 128)
    finally:
        compile_cluster_allreduce_post_y_norm.cache_clear()


def test_cluster_allreduce_post_y_norm_live_green_context_sm_guard():
    """Verify real CUDA Green Context SM queries on SM120 are not frozen by @program_cache."""
    _sm120_required()
    if not hasattr(cuda, "cuStreamGetGreenCtx") or not hasattr(
        cuda, "cuGreenCtxGetDevResource"
    ):
        pytest.skip("CUDA Green Context driver API unavailable")
    device = torch.device("cuda", torch.cuda.current_device())
    phys_sms = int(torch.cuda.get_device_properties(device).multi_processor_count)
    if phys_sms < 136:
        pytest.skip(
            f"need >= 136 physical SMs to split a 120-SM green context, got {phys_sms}"
        )

    from flashinfer.green_ctx import split_device_green_ctx_by_sm_count

    streams, resources = split_device_green_ctx_by_sm_count(device, [120])
    green_stream = streams[0]
    green_sms = int(resources[0].sm.smCount)
    assert 48 <= green_sms < 128

    # Default stream sees full physical SMs (M=128 supported); green stream sees green_sms (< 128).
    assert supports_cluster_allreduce_post_y_norm(device, 128, 5120, torch.bfloat16, 4)
    assert not supports_cluster_allreduce_post_y_norm(
        device, 128, 5120, torch.bfloat16, 4, stream=green_stream
    )
    assert supports_cluster_allreduce_post_y_norm(
        device, green_sms, 5120, torch.bfloat16, 4, stream=green_stream
    )
    with torch.cuda.stream(green_stream):
        assert not supports_cluster_allreduce_post_y_norm(
            device, 128, 5120, torch.bfloat16, 4
        )
        assert supports_cluster_allreduce_post_y_norm(
            device, green_sms, 5120, torch.bfloat16, 4
        )

    ordinal = int(device.index or 0)
    hidden, world_size = 5120, 4
    # Compile on the default (full-SM) stream, then invoke the SAME cached runner on green_stream.
    runner_c4 = compile_cluster_allreduce_post_y_norm(
        ordinal,
        hidden,
        world_size,
        0,
        1e-20,
        torch.bfloat16,
        cluster_size=4,
        emit_mxfp8=True,
        has_addend=True,
        device_slot_selection=True,
        slot_bias=0,
        transport="rsag",
    )
    runner_c1 = compile_cluster_allreduce_post_y_norm(
        ordinal,
        hidden,
        world_size,
        0,
        1e-20,
        torch.bfloat16,
        cluster_size=1,
        emit_mxfp8=True,
        has_addend=True,
        device_slot_selection=True,
        slot_bias=0,
        transport="rsag",
    )
    load_programs(runner_c4)
    load_programs(runner_c1)

    # M=128 (> green_sms) must be rejected on green_stream even though runner_c4 was cached on 188 SMs.
    m128_xs, m128_adds, m128_res, m128_pp, m128_pc, m128_in, m128_nw = (
        _make_mhc_tensors(128, hidden, world_size, torch.bfloat16, device, seed=120128)
    )
    m128_out = torch.empty_like(m128_res)
    m128_y = torch.empty_like(m128_xs[0])
    with pytest.raises(ValueError, match="<= available SM count"):
        runner_c4(
            16,
            32,
            m128_xs[0],
            m128_res,
            m128_pp,
            m128_pc,
            m128_in,
            m128_nw,
            m128_out,
            m128_y,
            shard_packs=128 * (hidden // 8),
            input_addend=m128_adds[0],
            stream=green_stream,
        )
    with torch.cuda.stream(green_stream):
        with pytest.raises(ValueError, match="<= available SM count"):
            runner_c4(
                16,
                32,
                m128_xs[0],
                m128_res,
                m128_pp,
                m128_pc,
                m128_in,
                m128_nw,
                m128_out,
                m128_y,
                shard_packs=128 * (hidden // 8),
                input_addend=m128_adds[0],
            )

    # M=48 with explicit cluster_size=4 clamps to cs=1 (48 <= green_sms) and executes bit-exact on green_stream.
    tokens = 48
    shard_packs = tokens * (hidden // 8) + 64
    region_packs = 128
    peer_xs, peer_addends, residual, prev_post, prev_comb, incoming, norm_weight = (
        _make_mhc_tensors(
            tokens, hidden, world_size, torch.bfloat16, device, seed=12048
        )
    )
    ring = _SimulatedLamportRing(
        world_size=world_size,
        shard_packs=shard_packs,
        region_packs=region_packs,
        device=device,
    )
    ar_out = ring.populate_rsag_remote_peers(
        slot=0,
        target_rank=0,
        peer_xs=peer_xs,
        peer_addends=peer_addends,
        cluster_size=1,
    )
    post_y_runner = compile_cluster_post_y_norm(
        ordinal,
        hidden,
        False,
        1e-20,
        torch.bfloat16,
        cluster_size=1,
        emit_mxfp8=True,
    )
    load_programs(post_y_runner)

    out_fused = torch.empty_like(residual)
    y_fused = torch.empty_like(peer_xs[0])
    av_fused = torch.empty((tokens, hidden), dtype=torch.uint8, device=device)
    as_fused = torch.empty((tokens, hidden // 32), dtype=torch.uint8, device=device)
    torch.cuda.synchronize(device)
    with observe_programs() as observed:
        runner_c4(
            ring.peer_table_address,
            ring.signal_table_address,
            peer_xs[0],
            residual,
            prev_post,
            prev_comb,
            incoming,
            norm_weight,
            out_fused,
            y_fused,
            shard_packs=shard_packs,
            payload_ready_region_packs=region_packs,
            input_addend=peer_addends[0],
            a_values=av_fused,
            a_scales=as_fused,
            stream=green_stream,
        )
    green_stream.synchronize()
    assert observed == set(program_keys(runner_c1))

    out_ref = torch.empty_like(residual)
    y_ref = torch.empty_like(peer_xs[0])
    av_ref = torch.empty_like(av_fused)
    as_ref = torch.empty_like(as_fused)
    post_y_runner(
        ar_out,
        residual,
        prev_post,
        prev_comb,
        incoming,
        norm_weight,
        out_ref,
        y_ref,
        a_values=av_ref,
        a_scales=as_ref,
    )
    torch.cuda.synchronize(device)
    assert torch.equal(out_fused.view(torch.uint16), out_ref.view(torch.uint16))
    assert torch.equal(y_fused.view(torch.uint16), y_ref.view(torch.uint16))
    assert torch.equal(av_fused, av_ref)
    assert torch.equal(as_fused, as_ref)
    assert ring.epoch_and_arrived(0) == (1, 0)


def test_cluster_allreduce_post_y_norm_explicit_c4_m48_gpu_clamp():
    """Verify explicit cluster_size=4 at M=48 executes cs=1 on SM120 GPUs with >=48 SMs."""
    _sm120_required()
    device = torch.device("cuda", torch.cuda.current_device())
    sm_count = int(torch.cuda.get_device_properties(device).multi_processor_count)
    if sm_count < 48:
        pytest.skip(f"device has {sm_count} < 48 SMs; M=48 requires >= 48 SMs")
    ordinal = int(device.index or 0)
    tokens, hidden, world_size = 48, 5120, 4
    shard_packs = tokens * (hidden // 8) + 64
    region_packs = 128

    peer_xs, peer_addends, residual, prev_post, prev_comb, incoming, norm_weight = (
        _make_mhc_tensors(
            tokens, hidden, world_size, torch.bfloat16, device, seed=48192
        )
    )
    ring = _SimulatedLamportRing(
        world_size=world_size,
        shard_packs=shard_packs,
        region_packs=region_packs,
        device=device,
    )
    ar_out = ring.populate_rsag_remote_peers(
        slot=0,
        target_rank=0,
        peer_xs=peer_xs,
        peer_addends=peer_addends,
        cluster_size=1,
    )

    runner_c4 = compile_cluster_allreduce_post_y_norm(
        ordinal,
        hidden,
        world_size,
        0,
        1e-20,
        torch.bfloat16,
        cluster_size=4,
        emit_mxfp8=True,
        has_addend=True,
        device_slot_selection=True,
        slot_bias=0,
        transport="rsag",
    )
    runner_c1 = compile_cluster_allreduce_post_y_norm(
        ordinal,
        hidden,
        world_size,
        0,
        1e-20,
        torch.bfloat16,
        cluster_size=1,
        emit_mxfp8=True,
        has_addend=True,
        device_slot_selection=True,
        slot_bias=0,
        transport="rsag",
    )
    post_y_runner = compile_cluster_post_y_norm(
        ordinal,
        hidden,
        False,
        1e-20,
        torch.bfloat16,
        cluster_size=1,
        emit_mxfp8=True,
    )
    load_programs(runner_c4)
    load_programs(runner_c1)
    load_programs(post_y_runner)

    out_fused = torch.empty_like(residual)
    y_fused = torch.empty_like(peer_xs[0])
    av_fused = torch.empty((tokens, hidden), dtype=torch.uint8, device=device)
    as_fused = torch.empty((tokens, hidden // 32), dtype=torch.uint8, device=device)
    with observe_programs() as observed:
        runner_c4(
            ring.peer_table_address,
            ring.signal_table_address,
            peer_xs[0],
            residual,
            prev_post,
            prev_comb,
            incoming,
            norm_weight,
            out_fused,
            y_fused,
            shard_packs=shard_packs,
            payload_ready_region_packs=region_packs,
            input_addend=peer_addends[0],
            a_values=av_fused,
            a_scales=as_fused,
        )
    torch.cuda.synchronize()
    assert observed == set(program_keys(runner_c1))

    out_ref = torch.empty_like(residual)
    y_ref = torch.empty_like(peer_xs[0])
    av_ref = torch.empty_like(av_fused)
    as_ref = torch.empty_like(as_fused)
    post_y_runner(
        ar_out,
        residual,
        prev_post,
        prev_comb,
        incoming,
        norm_weight,
        out_ref,
        y_ref,
        a_values=av_ref,
        a_scales=as_ref,
    )
    torch.cuda.synchronize()
    assert torch.equal(out_fused.view(torch.uint16), out_ref.view(torch.uint16))
    assert torch.equal(y_fused.view(torch.uint16), y_ref.view(torch.uint16))
    assert torch.equal(av_fused, av_ref)
    assert torch.equal(as_fused, as_ref)
    assert ring.epoch_and_arrived(0) == (1, 0)


@pytest.mark.parametrize(
    ("tokens", "transport_mode"),
    [(4, "oneshot"), (4, "auto"), (8, "auto")],
)
@pytest.mark.parametrize("has_addend", [False, True])
def test_cluster_allreduce_post_y_norm_adversarial_zero_and_exponents(
    tokens: int, transport_mode: str, has_addend: bool
):
    """Test +0.0, -0.0, subnormals, extreme finite exponents, and mixed cancellation across oneshot & rsag."""
    _sm120_required()
    device = torch.device("cuda", torch.cuda.current_device())
    ordinal = int(device.index or 0)
    hidden, world_size = 5120, 4
    transport = (
        cluster_allreduce_transport(tokens, world_size)
        if transport_mode == "auto"
        else transport_mode
    )

    # Construct adversarial BF16 bit patterns covering +0.0 (0x0000), -0.0 (0x8000),
    # smallest subnormal (0x0001 / 0x8001), tiny normal (0x0080), cancellation pairs,
    # and large exponents (e.g. ~1e18 so squares don't overflow FP32).
    special_bits = torch.tensor(
        [
            0x0000,  # +0.0
            0x8000,  # -0.0
            0x0001,  # +subnormal
            0x8001,  # -subnormal
            0x0080,  # +min normal
            0x3F80,  # +1.0
            0xBF80,  # -1.0
            0x5500,  # large positive (~2^43, sum-of-squares stays finite in FP32)
            0xD500,  # large negative (~-2^43)
            0x3C00,  # +0.0078125
            0xBC00,  # -0.0078125
            0x42C8,  # +100.0
        ],
        dtype=torch.int32,
        device=device,
    )
    total = tokens * hidden
    idx = torch.arange(total, device=device)
    peer_xs = []
    for r in range(world_size):
        # Row 0: ALL +0.0 across all ranks (exercises pure sentinel encoding on every lane!).
        # Row 1: ALL -0.0 across all ranks.
        # Row 2: mix of +0.0 on some ranks and -0.0 on others.
        # Row 3: exact cancellation (+1.0, -1.0, +0.0, -0.0).
        # Rows 4..7: rotating special bit patterns across ranks.
        bits = (
            special_bits[(idx + r * 3) % special_bits.numel()]
            .reshape(tokens, hidden)
            .to(torch.uint16)
            .clone()
        )
        bits[0].fill_(0x0000)
        bits[1].fill_(0x8000)
        bits[2].fill_(0x0000 if (r % 2 == 0) else 0x8000)
        bits[3].fill_([0x3F80, 0xBF80, 0x0000, 0x8000][r])
        peer_xs.append(bits.view(torch.bfloat16).contiguous())

    peer_addends = None
    if has_addend:
        peer_addends = []
        for r in range(world_size):
            abits = (
                special_bits[(idx + r * 5 + 1) % special_bits.numel()]
                .reshape(tokens, hidden)
                .to(torch.uint16)
                .clone()
            )
            abits[0].fill_(0x0000)
            abits[1].fill_(0x8000)
            abits[2].fill_(0x0000)
            abits[3].fill_(0x8000 if r % 2 == 0 else 0x0000)
            peer_addends.append(abits.view(torch.bfloat16).contiguous())

    _, _, residual, prev_post, prev_comb, incoming, norm_weight = _make_mhc_tensors(
        tokens, hidden, world_size, torch.bfloat16, device, seed=999
    )
    # Also zero out row 0 of residual to verify +0.0 / -0.0 through RMSNorm + MXFP8 zero-block scale=127.
    residual[0].zero_()

    shard_packs = tokens * (hidden // 8)
    region_packs = 64
    ring_fused = _SimulatedLamportRing(
        world_size=world_size,
        shard_packs=shard_packs,
        region_packs=region_packs,
        device=device,
    )

    fused_runner = compile_cluster_allreduce_post_y_norm(
        ordinal,
        hidden,
        world_size,
        0,
        1e-20,
        torch.bfloat16,
        emit_mxfp8=True,
        has_addend=has_addend,
        device_slot_selection=True,
        slot_bias=0,
        transport=transport_mode,
    )
    post_y_runner = compile_cluster_post_y_norm(
        ordinal,
        hidden,
        False,
        1e-20,
        torch.bfloat16,
        cluster_size=cluster_allreduce_cluster_size(tokens),
        emit_mxfp8=True,
    )
    load_programs(fused_runner)
    load_programs(post_y_runner)

    if transport == "oneshot":
        ring_ref = _SimulatedLamportRing(
            world_size=world_size,
            shard_packs=shard_packs,
            region_packs=region_packs,
            device=device,
        )
        ring_fused.populate_remote_peers(
            slot=0, target_rank=0, peer_xs=peer_xs, peer_addends=peer_addends
        )
        ring_ref.populate_remote_peers(
            slot=0, target_rank=0, peer_xs=peer_xs, peer_addends=peer_addends
        )
        ar_launcher = get_oneshot_launcher(
            "bfloat16",
            world_size,
            0,
            True,
            True,
            0,
            "remote_push_full",
            256,
            ordinal,
            has_addend=has_addend,
        )
        ar_out = torch.empty_like(peer_xs[0])
        ar_kwargs = {"addend_address": peer_addends[0].data_ptr()} if has_addend else {}
        ar_launcher(
            ring_ref.peer_table_address,
            ring_ref.signal_table_address,
            peer_xs[0].data_ptr(),
            ar_out.data_ptr(),
            tokens * (hidden // 8),
            region_packs,
            shard_packs,
            0,
            0,
            0,
            0,
            16,
            **ar_kwargs,
        )
    else:
        ar_out = ring_fused.populate_rsag_remote_peers(
            slot=0, target_rank=0, peer_xs=peer_xs, peer_addends=peer_addends
        )
    out_ref, y_ref = torch.empty_like(residual), torch.empty_like(peer_xs[0])
    av_ref = torch.empty((tokens, hidden), dtype=torch.uint8, device=device)
    as_ref = torch.empty((tokens, hidden // 32), dtype=torch.uint8, device=device)
    post_y_runner(
        ar_out,
        residual,
        prev_post,
        prev_comb,
        incoming,
        norm_weight,
        out_ref,
        y_ref,
        av_ref,
        as_ref,
    )

    out_fused, y_fused = torch.empty_like(residual), torch.empty_like(peer_xs[0])
    av_fused = torch.empty_like(av_ref)
    as_fused = torch.empty_like(as_ref)
    fused_runner(
        ring_fused.peer_table_address,
        ring_fused.signal_table_address,
        peer_xs[0],
        residual,
        prev_post,
        prev_comb,
        incoming,
        norm_weight,
        out_fused,
        y_fused,
        shard_packs=shard_packs,
        payload_ready_region_packs=region_packs,
        input_addend=peer_addends[0] if has_addend else None,
        a_values=av_fused,
        a_scales=as_fused,
    )
    torch.cuda.synchronize()

    assert torch.equal(out_fused.view(torch.uint16), out_ref.view(torch.uint16))
    assert torch.equal(y_fused.view(torch.uint16), y_ref.view(torch.uint16))
    assert torch.equal(av_fused, av_ref)
    assert torch.equal(as_fused, as_ref)
    assert int(ring_fused.slots[0][0].any().item()) == 0

    # Also cross-check MXFP8 output directly against quantize_mxfp8_rows_cute.
    # (On all-zero blocks, ClusterMhcPostYNorm sets UE8M0 scale_byte=127 while
    # quantize_mxfp8_rows_cute leaves 0; both decode to exact 0.0, and as_fused == as_ref above.)
    av_q = torch.empty_like(av_fused)
    as_q = torch.empty_like(as_fused)
    am_q = torch.empty(
        ((tokens + 127) // 128 * ((hidden + 127) // 128) * 512,),
        dtype=torch.uint8,
        device=device,
    )
    quantize_mxfp8_rows_cute(y_fused, av_q, as_q, am_q, expected_m=tokens)
    torch.cuda.synchronize()
    assert torch.equal(av_fused, av_q)
    assert torch.equal(as_fused[1:], as_q[1:])
    assert torch.all(as_fused[0] == 127)


@pytest.mark.parametrize("tokens", [1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256])
def test_cluster_allreduce_post_y_norm_50_iter_zero_alloc_cuda_graph(tokens: int):
    """Verify 50-iteration zero-allocation CUDA-graph replay alternating ping-pong slots."""
    _sm120_required()
    device = torch.device("cuda", torch.cuda.current_device())
    ordinal = int(device.index or 0)
    hidden, world_size = 5120, 4
    required_sms = max(
        36,
        min(tokens, _split_lagged_mod._CLUSTER_AR_MHC_MAX_ROW_BLOCKS)
        * cluster_allreduce_cluster_size(tokens),
    )
    visible_sms = _split_lagged_mod._available_sm_count(device)
    if visible_sms is not None and visible_sms < required_sms:
        assert not supports_cluster_allreduce_post_y_norm(
            device, tokens, hidden, torch.bfloat16, world_size
        )
        pytest.skip(
            f"requires >= {required_sms} SMs for full-grid Lamport co-residency, "
            f"device has {visible_sms}"
        )
    transport = cluster_allreduce_transport(tokens, world_size)

    shard_packs = tokens * (hidden // 8)
    region_packs = 64
    ring = _SimulatedLamportRing(
        world_size=world_size,
        shard_packs=shard_packs,
        region_packs=region_packs,
        device=device,
    )

    fused_runner = compile_cluster_allreduce_post_y_norm(
        ordinal,
        hidden,
        world_size,
        0,
        1e-20,
        torch.bfloat16,
        emit_mxfp8=True,
        has_addend=True,
        device_slot_selection=True,
        slot_bias=0,
        release_dependents=True,
        transport="auto",
    )
    post_y_runner = compile_cluster_post_y_norm(
        ordinal,
        hidden,
        False,
        1e-20,
        torch.bfloat16,
        cluster_size=cluster_allreduce_cluster_size(tokens),
        emit_mxfp8=True,
    )
    load_programs(fused_runner)
    load_programs(post_y_runner)
    # Pre-compile peer push helper before graph capture.
    _compile_peer_sentinel_push(ordinal, True)

    peer_xs, peer_addends, residual, prev_post, prev_comb, incoming, norm_weight = (
        _make_mhc_tensors(
            tokens, hidden, world_size, torch.bfloat16, device, seed=555 + tokens
        )
    )
    out = torch.empty_like(residual)
    y = torch.empty_like(peer_xs[0])
    a_values = torch.empty((tokens, hidden), dtype=torch.uint8, device=device)
    a_scales = torch.empty((tokens, hidden // 32), dtype=torch.uint8, device=device)

    # Pre-stage immutable RS+AG peer slot template so CUDA graph replay uses pure zero-alloc copy_.
    rsag_template = None
    if transport == "rsag":
        ring.populate_rsag_remote_peers(
            slot=0, target_rank=0, peer_xs=peer_xs, peer_addends=peer_addends
        )
        rsag_template = ring.slots[0][0].clone()
        ring.slots[0][0].zero_()

    stream = torch.cuda.Stream(device=device)
    # Capture a 2-step ping-pong graph: step 0 uses slot 0, step 1 uses slot 1!
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        # Iteration A (slot 0)
        if transport == "oneshot":
            ring.populate_remote_peers(
                slot=0,
                target_rank=0,
                peer_xs=peer_xs,
                peer_addends=peer_addends,
                stream=stream,
            )
        else:
            ring.slots[0][0].copy_(rsag_template)
        fused_runner(
            ring.peer_table_address,
            ring.signal_table_address,
            peer_xs[0],
            residual,
            prev_post,
            prev_comb,
            incoming,
            norm_weight,
            out,
            y,
            shard_packs=shard_packs,
            payload_ready_region_packs=region_packs,
            input_addend=peer_addends[0],
            a_values=a_values,
            a_scales=a_scales,
            stream=stream,
        )
        # Iteration B (slot 1)
        if transport == "oneshot":
            ring.populate_remote_peers(
                slot=1,
                target_rank=0,
                peer_xs=peer_xs,
                peer_addends=peer_addends,
                stream=stream,
            )
        else:
            ring.slots[1][0].copy_(rsag_template)
        fused_runner(
            ring.peer_table_address,
            ring.signal_table_address,
            peer_xs[0],
            residual,
            prev_post,
            prev_comb,
            incoming,
            norm_weight,
            out,
            y,
            shard_packs=shard_packs,
            payload_ready_region_packs=region_packs,
            input_addend=peer_addends[0],
            a_values=a_values,
            a_scales=a_scales,
            stream=stream,
        )

    torch.cuda.synchronize()
    # Warm 1 replay and record expected allocation counter.
    with torch.cuda.stream(stream):
        graph.replay()
    torch.cuda.synchronize()
    allocated_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]

    # 25 replays x 2 steps/replay = 50 fused iterations!
    for it in range(25):
        if it in (0, 12, 24):
            new_xs, new_adds, new_res, new_pp, new_pc, new_in, _ = _make_mhc_tensors(
                tokens,
                hidden,
                world_size,
                torch.bfloat16,
                device,
                seed=7000 + tokens * 100 + it,
            )
            for r in range(world_size):
                peer_xs[r].copy_(new_xs[r])
                peer_addends[r].copy_(new_adds[r])
            residual.copy_(new_res)
            prev_post.copy_(new_pp)
            prev_comb.copy_(new_pc)
            incoming.copy_(new_in)
            if transport == "rsag":
                ring.populate_rsag_remote_peers(
                    slot=0, target_rank=0, peer_xs=peer_xs, peer_addends=peer_addends
                )
                rsag_template.copy_(ring.slots[0][0])
                ring.slots[0][0].zero_()
            torch.cuda.synchronize()

        allocated_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        with torch.cuda.stream(stream):
            graph.replay()
        torch.cuda.synchronize()
        assert (
            torch.cuda.memory_stats(device)["allocation.all.allocated"]
            == allocated_before
        )

        if it in (0, 12, 24):
            expected_reduced = _canonical_bf16_sum(peer_xs, peer_addends)
            if transport == "rsag":
                ebits = expected_reduced.view(torch.uint16)
                expected_reduced = torch.where(
                    ebits == 0,
                    torch.tensor(0x8000, dtype=torch.uint16, device=device),
                    ebits,
                ).view(torch.bfloat16)
            out_ref = torch.empty_like(residual)
            y_ref = torch.empty_like(peer_xs[0])
            av_ref = torch.empty_like(a_values)
            as_ref = torch.empty_like(a_scales)
            post_y_runner(
                expected_reduced,
                residual,
                prev_post,
                prev_comb,
                incoming,
                norm_weight,
                out_ref,
                y_ref,
                a_values=av_ref,
                a_scales=as_ref,
            )
            torch.cuda.synchronize()
            assert torch.equal(out.view(torch.uint16), out_ref.view(torch.uint16))
            assert torch.equal(y.view(torch.uint16), y_ref.view(torch.uint16))
            assert torch.equal(a_values, av_ref)
            assert torch.equal(a_scales, as_ref)

    # 1 warmup + 25 replays = 26 x 2 = 52 Lamport epochs advanced, arrived == 0,
    # plain tagged epoch untouched, and slots cleared.
    assert ring.epoch_and_arrived(0) == (52, 0)
    assert ring.plain_epoch_and_arrived(0) == (0, 0)
    assert int(ring.slots[0][0].any().item()) == 0
    assert int(ring.slots[1][0].any().item()) == 0


def test_cluster_allreduce_post_y_norm_zero_register_spills():
    """Verify 0 register spills (LMEM == 0) and launchable max_threads for reachable cs in {4, 2, 1}."""
    _sm120_required()
    import glob
    import re
    import cuda.bindings.driver as cu
    from b12x._lib import compiler as _b12x_compiler
    from b12x._lib.compile_plan import program_keys

    ordinal = int(torch.cuda.current_device())
    cache_dir = (
        str(_b12x_compiler._disk_cache_root())
        if hasattr(_b12x_compiler, "_disk_cache_root")
        else os.path.expanduser("~/.cache/b12x")
    )
    for hidden in (4096, 5120, 7168):
        for cs, transport in (
            (4, "oneshot"),
            (4, "rsag"),
            (2, "oneshot"),
            (2, "rsag"),
            (1, "rsag"),
            (1, "oneshot"),
        ):
            threads = (((hidden // 8) // cs) + 31) // 32 * 32
            runner = compile_cluster_allreduce_post_y_norm(
                ordinal,
                hidden,
                4,
                0,
                1e-20,
                torch.bfloat16,
                cluster_size=cs,
                emit_mxfp8=True,
                has_addend=True,
                device_slot_selection=True,
                slot_bias=0,
                release_dependents=True,
                transport=transport,
            )
            load_programs(runner)
            inspected = 0
            for pk in program_keys(runner):
                for obj_path in glob.glob(
                    os.path.join(cache_dir, "**", f"*{pk.key}*.o"), recursive=True
                ):
                    data = open(obj_path, "rb").read()
                    pos = data.find(b"\x50\xed\x55\xba")
                    if pos < 0:
                        continue
                    err, mod = cu.cuModuleLoadData(data[pos:])
                    assert err == cu.CUresult.CUDA_SUCCESS
                    try:
                        for nm in sorted(
                            set(re.findall(rb"[A-Za-z_][A-Za-z0-9_$]{6,200}", data))
                        ):
                            e2, fn = cu.cuModuleGetFunction(mod, nm)
                            if e2 == cu.CUresult.CUDA_SUCCESS:
                                _, lmem = cu.cuFuncGetAttribute(
                                    cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
                                    fn,
                                )
                                _, maxt = cu.cuFuncGetAttribute(
                                    cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                                    fn,
                                )
                                assert lmem == 0, (
                                    f"H={hidden} cs={cs} {transport} spilled {lmem}B"
                                )
                                assert maxt >= threads, (
                                    f"H={hidden} cs={cs} {transport} maxt={maxt} < {threads}"
                                )
                                inspected += 1
                                break
                    finally:
                        cu.cuModuleUnload(mod)
            assert inspected > 0, (
                f"no compiled cubin inspected for H={hidden} cs={cs} {transport}"
            )


# ---------------------------------------------------------------------------
# Live Multi-GPU PCIeOneshotAllReducePool Verification
# ---------------------------------------------------------------------------


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _multi_gpu_worker(
    rank: int,
    world_size: int,
    port: int,
    hidden: int,
    tokens: int,
    cluster_size: int | None = None,
):
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        backend="nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        world_size=world_size,
        rank=rank,
        timeout=timedelta(seconds=120),
    )
    pool = None
    try:
        max_bytes = max(2 * 1024 * 1024, tokens * hidden * 2)
        pool = PCIeOneshotAllReducePool.from_process_group(
            process_group=dist.group.WORLD,
            device=device,
            max_input_bytes=max_bytes,
            max_size=max_bytes,
        )
        channel_id = f"fused-mhc:{hidden}:{tokens}:{cluster_size}"
        pool.prepare_channels((channel_id,))

        # Replicate shared mHC state across ranks; per-rank x and input_addend differ.
        torch.manual_seed(4242 + hidden + tokens)
        all_xs = [
            (
                torch.randn(tokens, hidden, dtype=torch.bfloat16, device=device) * 0.5
            ).contiguous()
            for _ in range(world_size)
        ]
        all_addends = [
            (
                torch.randn(tokens, hidden, dtype=torch.bfloat16, device=device) * 0.25
            ).contiguous()
            for _ in range(world_size)
        ]
        residual = (
            torch.randn(tokens, 4, hidden, dtype=torch.bfloat16, device=device) * 0.5
        ).contiguous()
        prev_post = torch.rand(
            tokens, 4, dtype=torch.float32, device=device
        ).contiguous()
        prev_comb = torch.softmax(
            torch.randn(tokens, 4, 4, dtype=torch.float32, device=device), dim=-1
        ).contiguous()
        incoming = torch.softmax(
            torch.randn(tokens, 4, dtype=torch.float32, device=device), dim=-1
        ).contiguous()
        norm_weight = (
            torch.randn(hidden, dtype=torch.bfloat16, device=device) * 0.2 + 1.0
        ).contiguous()

        x = all_xs[rank].clone()
        addend = all_addends[rank].clone()
        out = torch.empty_like(residual)
        y = torch.empty_like(x)
        a_values = torch.empty((tokens, hidden), dtype=torch.uint8, device=device)
        a_scales = torch.empty((tokens, hidden // 32), dtype=torch.uint8, device=device)

        fused_runner = compile_cluster_allreduce_post_y_norm(
            rank,
            hidden,
            world_size,
            rank,
            1e-20,
            torch.bfloat16,
            cluster_size=cluster_size,
            emit_mxfp8=True,
            has_addend=True,
            device_slot_selection=True,
            slot_bias=0,
            release_dependents=True,
        )
        post_y_runner = compile_cluster_post_y_norm(
            rank,
            hidden,
            False,
            1e-20,
            torch.bfloat16,
            cluster_size=cluster_allreduce_cluster_size(tokens),
            emit_mxfp8=True,
        )
        load_programs(fused_runner)
        load_programs(post_y_runner)

        graph = torch.cuda.CUDAGraph()
        with pool.capture(channel_id=channel_id) as channel:
            with torch.cuda.graph(graph):
                peer_tbl, sig_tbl, shard_packs, region_packs, dev_sel, bias = (
                    oneshot_channel_sentinel_params(channel, capturing=True)
                )
                assert dev_sel is True and bias == 0
                fused_runner(
                    peer_tbl,
                    sig_tbl,
                    x,
                    residual,
                    prev_post,
                    prev_comb,
                    incoming,
                    norm_weight,
                    out,
                    y,
                    shard_packs=shard_packs,
                    payload_ready_region_packs=region_packs,
                    input_addend=addend,
                    a_values=a_values,
                    a_scales=a_scales,
                )

        dist.barrier()
        for _ in range(10):
            graph.replay()
        torch.cuda.synchronize(device)

        expected_reduced = _canonical_bf16_sum(all_xs, all_addends)
        if cluster_allreduce_transport(tokens, world_size) == "rsag":
            ebits = expected_reduced.view(torch.uint16)
            expected_reduced = torch.where(
                ebits == 0,
                torch.tensor(0x8000, dtype=torch.uint16, device=device),
                ebits,
            ).view(torch.bfloat16)
        out_ref = torch.empty_like(residual)
        y_ref = torch.empty_like(x)
        av_ref = torch.empty_like(a_values)
        as_ref = torch.empty_like(a_scales)
        post_y_runner(
            expected_reduced,
            residual,
            prev_post,
            prev_comb,
            incoming,
            norm_weight,
            out_ref,
            y_ref,
            a_values=av_ref,
            a_scales=as_ref,
        )
        torch.cuda.synchronize(device)
        assert torch.equal(out.view(torch.uint16), out_ref.view(torch.uint16))
        assert torch.equal(y.view(torch.uint16), y_ref.view(torch.uint16))
        assert torch.equal(a_values, av_ref)
        assert torch.equal(a_scales, as_ref)
    finally:
        if pool is not None:
            pool.close()
        dist.destroy_process_group()


@pytest.mark.skipif(
    os.getenv("B12X_RUN_PCIE_ONESHOT_TEST") != "1",
    reason="set B12X_RUN_PCIE_ONESHOT_TEST=1 on a multi-GPU SM120 host to run live multi-rank PCIe test",
)
@pytest.mark.parametrize("hidden", [4096, 5120])
@pytest.mark.parametrize("tokens", [1, 2, 4, 8, 16, 24, 48, 64, 128, 192, 256])
def test_cluster_allreduce_post_y_norm_live_multi_gpu(hidden: int, tokens: int):
    _sm120_required()
    world_size = torch.cuda.device_count()
    if world_size not in (2, 4, 8):
        pytest.skip(f"requires 2, 4, or 8 GPUs, found {world_size}")
    port = _free_port()
    mp.spawn(
        _multi_gpu_worker,
        args=(world_size, port, hidden, tokens),
        nprocs=world_size,
        join=True,
    )


@pytest.mark.skipif(
    os.getenv("B12X_RUN_PCIE_ONESHOT_TEST") != "1",
    reason="set B12X_RUN_PCIE_ONESHOT_TEST=1 on a multi-GPU SM120 host to run live multi-rank PCIe test",
)
def test_cluster_allreduce_post_y_norm_live_multi_gpu_c4_m48_clamp():
    """Verify unmodified cluster_size=4 caller at M=48 clamps to cs=1 live across 4 GPUs (B6_W8)."""
    _sm120_required()
    world_size = torch.cuda.device_count()
    if world_size not in (2, 4, 8):
        pytest.skip(f"requires 2, 4, or 8 GPUs, found {world_size}")
    port = _free_port()
    mp.spawn(
        _multi_gpu_worker,
        args=(world_size, port, 5120, 48, 4),
        nprocs=world_size,
        join=True,
    )


def test_cluster_allreduce_post_y_norm_orders_cluster_and_cta_sync_before_pdl_release():
    """PDL launch_dependents must follow cluster_wait() and sync_threads()."""
    src = inspect.getsource(_split_lagged_mod.ClusterMhcAllReducePostYNorm.kernel)
    cluster_wait_idx = src.rindex("cute.arch.cluster_wait()")
    sync_idx = src.rindex("cute.arch.sync_threads()")
    pdl_idx = src.rindex("cute.arch.griddepcontrol_launch_dependents()")
    assert cluster_wait_idx < sync_idx < pdl_idx


def test_cluster_allreduce_post_y_norm_uses_lamport_graph_epoch_offsets():
    """ClusterMhcAllReducePostYNorm must share _LAMPORT_GRAPH_* counters with OneshotLaunch."""
    src = inspect.getsource(_split_lagged_mod.ClusterMhcAllReducePostYNorm.kernel)
    assert "_LAMPORT_GRAPH_EPOCH_OFFSET" in src
    assert "_LAMPORT_GRAPH_ARRIVED_OFFSET" in src
    assert "_PLAIN_GRAPH_EPOCH_OFFSET" not in src
    assert "_PLAIN_GRAPH_ARRIVED_OFFSET" not in src
    assert _LAMPORT_GRAPH_EPOCH_OFFSET == _PLAIN_GRAPH_EPOCH_OFFSET + 8
    assert _LAMPORT_GRAPH_ARRIVED_OFFSET == _LAMPORT_GRAPH_EPOCH_OFFSET + 4


def test_cluster_allreduce_post_y_norm_interleaved_oneshot_lamport_epoch_single_gpu():
    """Verify OneshotLaunch + ClusterMhcAllReducePostYNorm share one Lamport slot epoch in graph replay."""
    _sm120_required()
    device = torch.device("cuda", torch.cuda.current_device())
    ordinal = int(device.index or 0)
    tokens, hidden, world_size = 1, 5120, 4
    shard_packs = tokens * (hidden // 8) + 64
    region_packs = 128

    ring = _SimulatedLamportRing(
        world_size=world_size,
        shard_packs=shard_packs,
        region_packs=region_packs,
        device=device,
    )
    ar_launcher = get_oneshot_launcher(
        "bfloat16",
        world_size,
        0,
        True,
        True,
        0,
        "remote_push_full",
        256,
        ordinal,
        has_addend=False,
    )
    fused_runner = compile_cluster_allreduce_post_y_norm(
        ordinal,
        hidden,
        world_size,
        0,
        1e-20,
        torch.bfloat16,
        emit_mxfp8=True,
        has_addend=True,
        device_slot_selection=True,
        slot_bias=0,
        release_dependents=True,
        transport="auto",
    )
    post_y_runner = compile_cluster_post_y_norm(
        ordinal,
        hidden,
        False,
        1e-20,
        torch.bfloat16,
        cluster_size=cluster_allreduce_cluster_size(tokens),
        emit_mxfp8=True,
    )
    load_programs(fused_runner)
    load_programs(post_y_runner)
    _compile_peer_sentinel_push(ordinal, False)
    _compile_peer_sentinel_push(ordinal, True)

    ar_xs, _, _, _, _, _, _ = _make_mhc_tensors(
        tokens, hidden, world_size, torch.bfloat16, device, seed=8101
    )
    mhc_xs, mhc_adds, residual, prev_post, prev_comb, incoming, norm_weight = (
        _make_mhc_tensors(tokens, hidden, world_size, torch.bfloat16, device, seed=8102)
    )
    ar_out = torch.empty_like(ar_xs[0])
    out = torch.empty_like(residual)
    y = torch.empty_like(mhc_xs[0])
    a_values = torch.empty((tokens, hidden), dtype=torch.uint8, device=device)
    a_scales = torch.empty((tokens, hidden // 32), dtype=torch.uint8, device=device)

    stream = torch.cuda.Stream(device=device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        # Op 1 (epoch 0 -> 1): OneshotLaunch consumes slot 0 and advances _LAMPORT_GRAPH_EPOCH_OFFSET.
        ring.populate_remote_peers(slot=0, target_rank=0, peer_xs=ar_xs, stream=stream)
        ar_launcher(
            ring.peer_table_address,
            ring.signal_table_address,
            ar_xs[0].data_ptr(),
            ar_out.data_ptr(),
            tokens * (hidden // 8),
            region_packs,
            shard_packs,
            0,
            0,
            0,
            0,
            16,
        )
        # Op 2 (epoch 1 -> 2): ClusterMhcAllReducePostYNorm must read _LAMPORT_GRAPH_EPOCH_OFFSET == 1
        # and consume slot 1 (slot 0 was just zeroed by Op 1).
        ring.populate_remote_peers(
            slot=1,
            target_rank=0,
            peer_xs=mhc_xs,
            peer_addends=mhc_adds,
            stream=stream,
        )
        fused_runner(
            ring.peer_table_address,
            ring.signal_table_address,
            mhc_xs[0],
            residual,
            prev_post,
            prev_comb,
            incoming,
            norm_weight,
            out,
            y,
            shard_packs=shard_packs,
            payload_ready_region_packs=region_packs,
            input_addend=mhc_adds[0],
            a_values=a_values,
            a_scales=a_scales,
            stream=stream,
        )

    torch.cuda.synchronize(device)
    assert ring.epoch_and_arrived(0) == (0, 0)
    assert ring.plain_epoch_and_arrived(0) == (0, 0)

    replays = 32
    for _ in range(replays):
        with torch.cuda.stream(stream):
            graph.replay()
    torch.cuda.synchronize(device)

    expected_ar = _canonical_bf16_sum(ar_xs)
    torch.testing.assert_close(ar_out, expected_ar, rtol=0, atol=0)
    expected_mhc = _canonical_bf16_sum(mhc_xs, mhc_adds)
    out_ref = torch.empty_like(residual)
    y_ref = torch.empty_like(mhc_xs[0])
    av_ref = torch.empty_like(a_values)
    as_ref = torch.empty_like(a_scales)
    post_y_runner(
        expected_mhc,
        residual,
        prev_post,
        prev_comb,
        incoming,
        norm_weight,
        out_ref,
        y_ref,
        a_values=av_ref,
        a_scales=as_ref,
    )
    torch.cuda.synchronize(device)
    assert torch.equal(out.view(torch.uint16), out_ref.view(torch.uint16))
    assert torch.equal(y.view(torch.uint16), y_ref.view(torch.uint16))
    assert torch.equal(a_values, av_ref)
    assert torch.equal(a_scales, as_ref)
    assert ring.epoch_and_arrived(0) == (replays * 2, 0)
    assert ring.plain_epoch_and_arrived(0) == (0, 0)
    assert int(ring.slots[0][0].any().item()) == 0
    assert int(ring.slots[1][0].any().item()) == 0


def _read_channel_u32(channel, source: int, stream: torch.cuda.Stream) -> int:
    value = ctypes.c_uint32()
    channel._ipc.cudaMemcpyAsync(
        ctypes.addressof(value),
        source,
        ctypes.sizeof(value),
        int(stream.cuda_stream),
    )
    stream.synchronize()
    return int(value.value)


def _prepare_lamport_oneshot_plan(prepared: ExitStack, channel, inp, out):
    from b12x.comm.pcie._oneshot_preparation import (
        _prepare_plain_call,
        plan as oneshot_plan,
        query_from_runtime,
    )
    from b12x.preparation import (
        CollectiveRequirement,
        FrozenMapping,
        PreparationSession,
    )

    surface = "OneshotAllReduce.all_reduce"
    query = query_from_runtime(channel, surface=surface, call={"inp": inp})
    if query.call["transport"] not in _LAMPORT_TRANSPORTS:
        query = replace(
            query,
            call=FrozenMapping({**query.call, "transport": "remote_push_full"}),
        )
    assert query.call["transport"] in _LAMPORT_TRANSPORTS
    declaration = oneshot_plan(query, runtime=channel)
    collective = CollectiveRequirement(
        key=surface, ranks=tuple(range(channel.world_size))
    )
    session = prepared.enter_context(
        PreparationSession(device=inp.device, autotune=False)
    )
    request = declaration.request(
        name=surface,
        collective=collective,
        prepare_call=lambda state: _prepare_plain_call(state, inp=inp, out=out),
    )
    result = session.prepare(
        (request,),
        coordinator=lambda progress: (
            collective.key if progress.ready_collectives else None
        ),
    )
    prepared.enter_context(result)
    return declaration


def _multi_gpu_interleaved_oneshot_worker(
    rank: int,
    world_size: int,
    port: int,
    hidden: int,
    tokens: int,
    replays: int = 64,
):
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        backend="nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        world_size=world_size,
        rank=rank,
        timeout=timedelta(seconds=120),
    )
    pool = None
    prepared = ExitStack()
    graph = torch.cuda.CUDAGraph()
    try:
        max_bytes = max(2 * 1024 * 1024, tokens * hidden * 2)
        pool = PCIeOneshotAllReducePool.from_process_group(
            process_group=dist.group.WORLD,
            device=device,
            max_input_bytes=max_bytes,
            max_size=max_bytes,
        )
        channel_id = f"interleaved-mhc-oneshot:{hidden}:{tokens}"
        pool.prepare_channels((channel_id,))

        stream = torch.cuda.Stream(device=device)
        ar_x1 = torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device)
        ar_out1 = torch.empty_like(ar_x1)
        ar_x2 = torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device)
        ar_out2 = torch.empty_like(ar_x2)

        (
            all_mhc_xs,
            all_mhc_adds,
            residual,
            prev_post,
            prev_comb,
            incoming,
            norm_weight,
        ) = _make_mhc_tensors(
            tokens, hidden, world_size, torch.bfloat16, device, seed=9100 + tokens
        )
        mhc_x = all_mhc_xs[rank].clone()
        mhc_add = all_mhc_adds[rank].clone()
        out = torch.empty_like(residual)
        y = torch.empty_like(mhc_x)
        a_values = torch.empty((tokens, hidden), dtype=torch.uint8, device=device)
        a_scales = torch.empty((tokens, hidden // 32), dtype=torch.uint8, device=device)

        post_y_runner = compile_cluster_post_y_norm(
            rank,
            hidden,
            False,
            1e-20,
            torch.bfloat16,
            cluster_size=cluster_allreduce_cluster_size(tokens),
            emit_mxfp8=True,
        )
        load_programs(post_y_runner)

        # Interleave OneshotLaunch -> ClusterMhcAllReducePostYNorm -> OneshotLaunch on
        # the exact same PCIeOneshotAllReduce channel inside a single captured CUDA graph.
        # 3 Lamport ops per replay exercises both slot transitions (0->1->0 and 1->0->1)
        # across consecutive replays and immediately deadlocks if the two kernels track
        # different graph epoch counters.
        with pool.capture(stream, channel_id=channel_id) as channel:
            with torch.cuda.stream(stream):
                ar_plan = _prepare_lamport_oneshot_plan(
                    prepared, channel, ar_x1, ar_out1
                )
            stream.synchronize()
            expected_bias = int(channel._ext._state(channel._ptr).eager_slot) & 1
            fused_runner = compile_cluster_allreduce_post_y_norm(
                rank,
                hidden,
                world_size,
                rank,
                1e-20,
                torch.bfloat16,
                emit_mxfp8=True,
                has_addend=True,
                device_slot_selection=True,
                slot_bias=expected_bias,
                release_dependents=True,
            )
            load_programs(fused_runner)
            with torch.cuda.graph(graph, stream=stream):
                channel.all_reduce(ar_x1, plan=ar_plan, out=ar_out1)
                peer_tbl, sig_tbl, shard_packs, region_packs, dev_sel, bias = (
                    oneshot_channel_sentinel_params(channel, capturing=True)
                )
                assert dev_sel is True and bias == expected_bias
                fused_runner(
                    peer_tbl,
                    sig_tbl,
                    mhc_x,
                    residual,
                    prev_post,
                    prev_comb,
                    incoming,
                    norm_weight,
                    out,
                    y,
                    shard_packs=shard_packs,
                    payload_ready_region_packs=region_packs,
                    input_addend=mhc_add,
                    a_values=a_values,
                    a_scales=a_scales,
                    stream=stream,
                )
                channel.all_reduce(ar_x2, plan=ar_plan, out=ar_out2)

        stream.synchronize()
        sig_base = channel.signal_ptrs[rank]
        assert (
            _read_channel_u32(channel, sig_base + _LAMPORT_GRAPH_EPOCH_OFFSET, stream)
            == 0
        )
        assert (
            _read_channel_u32(channel, sig_base + _LAMPORT_GRAPH_ARRIVED_OFFSET, stream)
            == 0
        )
        assert (
            _read_channel_u32(channel, sig_base + _PLAIN_GRAPH_EPOCH_OFFSET, stream)
            == 0
        )
        assert (
            _read_channel_u32(channel, sig_base + _PLAIN_GRAPH_ARRIVED_OFFSET, stream)
            == 0
        )

        check_iters = {0, 1, 2, 15, 31, 47, replays - 1}
        ops_per_replay = 3
        prev_epoch = 0
        dist.barrier()
        for it in range(replays):
            if it in check_iters:
                seed_base = 12000 + tokens * 100 + it * 7
                all_ar1, _, _, _, _, _, _ = _make_mhc_tensors(
                    tokens, hidden, world_size, torch.bfloat16, device, seed=seed_base
                )
                all_ar2, _, _, _, _, _, _ = _make_mhc_tensors(
                    tokens,
                    hidden,
                    world_size,
                    torch.bfloat16,
                    device,
                    seed=seed_base + 1,
                )
                (
                    all_mhc_xs,
                    all_mhc_adds,
                    new_res,
                    new_pp,
                    new_pc,
                    new_in,
                    _,
                ) = _make_mhc_tensors(
                    tokens,
                    hidden,
                    world_size,
                    torch.bfloat16,
                    device,
                    seed=seed_base + 2,
                )
                ar_x1.copy_(all_ar1[rank])
                ar_x2.copy_(all_ar2[rank])
                mhc_x.copy_(all_mhc_xs[rank])
                mhc_add.copy_(all_mhc_adds[rank])
                residual.copy_(new_res)
                prev_post.copy_(new_pp)
                prev_comb.copy_(new_pc)
                incoming.copy_(new_in)
                ar_out1.zero_()
                ar_out2.zero_()
                out.zero_()
                y.zero_()
                torch.cuda.synchronize(device)
                dist.barrier()

            with torch.cuda.stream(stream):
                if it % world_size == rank:
                    torch.cuda._sleep(500_000)
                graph.replay()

            if it in check_iters:
                stream.synchronize()
                lamport_epoch = _read_channel_u32(
                    channel, sig_base + _LAMPORT_GRAPH_EPOCH_OFFSET, stream
                )
                lamport_arrived = _read_channel_u32(
                    channel, sig_base + _LAMPORT_GRAPH_ARRIVED_OFFSET, stream
                )
                plain_epoch = _read_channel_u32(
                    channel, sig_base + _PLAIN_GRAPH_EPOCH_OFFSET, stream
                )
                plain_arrived = _read_channel_u32(
                    channel, sig_base + _PLAIN_GRAPH_ARRIVED_OFFSET, stream
                )
                assert lamport_epoch == (it + 1) * ops_per_replay
                assert lamport_epoch > prev_epoch
                prev_epoch = lamport_epoch
                assert lamport_arrived == 0
                assert plain_epoch == 0
                assert plain_arrived == 0

                expected_ar1 = _canonical_bf16_sum(all_ar1)
                expected_ar2 = _canonical_bf16_sum(all_ar2)
                torch.testing.assert_close(ar_out1, expected_ar1, rtol=0, atol=0)
                torch.testing.assert_close(ar_out2, expected_ar2, rtol=0, atol=0)

                expected_mhc = _canonical_bf16_sum(all_mhc_xs, all_mhc_adds)
                if cluster_allreduce_transport(tokens, world_size) == "rsag":
                    ebits = expected_mhc.view(torch.uint16)
                    expected_mhc = torch.where(
                        ebits == 0,
                        torch.tensor(0x8000, dtype=torch.uint16, device=device),
                        ebits,
                    ).view(torch.bfloat16)
                out_ref = torch.empty_like(residual)
                y_ref = torch.empty_like(mhc_x)
                av_ref = torch.empty_like(a_values)
                as_ref = torch.empty_like(a_scales)
                post_y_runner(
                    expected_mhc,
                    residual,
                    prev_post,
                    prev_comb,
                    incoming,
                    norm_weight,
                    out_ref,
                    y_ref,
                    a_values=av_ref,
                    a_scales=as_ref,
                )
                torch.cuda.synchronize(device)
                assert torch.equal(out.view(torch.uint16), out_ref.view(torch.uint16))
                assert torch.equal(y.view(torch.uint16), y_ref.view(torch.uint16))
                assert torch.equal(a_values, av_ref)
                assert torch.equal(a_scales, as_ref)
                dist.barrier()

        stream.synchronize()
        assert (
            _read_channel_u32(channel, sig_base + _LAMPORT_GRAPH_EPOCH_OFFSET, stream)
            == replays * ops_per_replay
        )
        assert (
            _read_channel_u32(channel, sig_base + _LAMPORT_GRAPH_ARRIVED_OFFSET, stream)
            == 0
        )
        assert (
            _read_channel_u32(channel, sig_base + _PLAIN_GRAPH_EPOCH_OFFSET, stream)
            == 0
        )
        assert (
            _read_channel_u32(channel, sig_base + _PLAIN_GRAPH_ARRIVED_OFFSET, stream)
            == 0
        )
    finally:
        graph.reset()
        prepared.close()
        if pool is not None:
            pool.close()
        dist.destroy_process_group()


@pytest.mark.skipif(
    os.getenv("B12X_RUN_PCIE_ONESHOT_TEST") != "1",
    reason="set B12X_RUN_PCIE_ONESHOT_TEST=1 on a multi-GPU SM120 host to run live multi-rank PCIe test",
)
@pytest.mark.parametrize("tokens", [1, 8])
def test_cluster_allreduce_post_y_norm_interleaved_oneshot_live_multi_gpu(tokens: int):
    """Live multi-GPU CUDA-graph replay interleaving OneshotLaunch and ClusterMhcAllReducePostYNorm."""
    _sm120_required()
    world_size = torch.cuda.device_count()
    if world_size not in (2, 4, 8):
        pytest.skip(f"requires 2, 4, or 8 GPUs, found {world_size}")
    port = _free_port()
    mp.spawn(
        _multi_gpu_interleaved_oneshot_worker,
        args=(world_size, port, 5120, tokens, 64),
        nprocs=world_size,
        join=True,
    )
