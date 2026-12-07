"""CPU contract and protocol-simulation tests for PCIe gather optimizations."""

from __future__ import annotations

import inspect
import pytest


def test_all_gather_heads_uses_all_warps_staggered_push_and_cg_receive() -> None:
    from b12x.comm.pcie import _dcp_a2a_cute as kernels

    src = inspect.getsource(kernels._AllGatherHeadsLaunch.gather)
    assert "sync_threads_after_u32(generation)" in src
    multi_rank = src.split("        else:\n", maxsplit=1)[1]
    write_phase, read_phase = multi_rank.split("block_pair_barrier(", maxsplit=1)
    # world_size > 2 branch must iterate local_tiles (not batch * tiles_per_rank * world_size)
    # so 512-thread CTAs do not leave 75%-93.75% of warps idle on 512-byte rows.
    assert "local_tiles = batch * tiles_per_rank" in write_phase
    assert "source_rank == Int32(self._rank)" not in write_phase
    assert "peer = (self._rank + peer_offset) % self._world_size" in write_phase
    assert "own_output_pack" in write_phase
    # Receive phase reads peer staging with L1-bypass cg loads and no dynamic rank mux.
    assert "ld_global_cg_v4_u32(" in read_phase
    assert "for source in cutlass.range_constexpr" not in read_phase
    assert "local_input" not in read_phase

    compile_src = inspect.getsource(kernels._get_compiled_all_gather_heads)
    assert '"comm.pcie.dcp_a2a.all_gather_heads",' in compile_src
    assert "\n            17,\n" in compile_src


@pytest.mark.parametrize("world", [4, 8, 9, 10, 12, 16])
@pytest.mark.parametrize("threads", [32, 64, 128, 256, 512])
@pytest.mark.parametrize("gdim", [1, 8, 16, 64])
@pytest.mark.parametrize(
    "batch,local_packs", [(2048, 32), (1, 1), (1, 32), (7, 17), (17, 33), (17, 48)]
)
def test_all_gather_heads_cta_ownership_and_staggered_matching(
    world: int, threads: int, gdim: int, batch: int, local_packs: int
) -> None:
    """Verify exact CTA-to-CTA ownership, 100% warp activity, and 1-to-1 peer matching."""
    warps_per_block = threads // 32
    tiles_per_rank = (local_packs + 31) // 32
    local_tiles = batch * tiles_per_rank
    warp_stride = gdim * warps_per_block

    # Every CTA b owns the exact same set of local_tiles on every rank.
    cta_tiles: list[set[int]] = [set() for _ in range(gdim)]
    active_warps = 0
    for b in range(gdim):
        for w_local in range(warps_per_block):
            w = b * warps_per_block + w_local
            tiles = list(range(w, local_tiles, warp_stride))
            if tiles:
                active_warps += 1
            cta_tiles[b].update(tiles)

    # Full partition of [0, local_tiles) with zero overlap between CTAs.
    union = set().union(*cta_tiles)
    assert union == set(range(local_tiles))
    assert sum(len(s) for s in cta_tiles) == local_tiles
    # At 512-byte rows (batch=2048, local_packs=32), every warp in every CTA is active.
    if local_tiles >= gdim * warps_per_block:
        assert active_warps == gdim * warps_per_block

    # Staggered peer order forms a 1-to-1 conflict-free permutation at every step,
    # and independent sender->receiver staging index mappings agree on every (row, pack).
    for peer_offset in range(1, world):
        targets = [(rank + peer_offset) % world for rank in range(world)]
        assert len(set(targets)) == world
        assert all(targets[rank] != rank for rank in range(world))
    for b in range(gdim):
        for tile in cta_tiles[b]:
            row = tile // tiles_per_rank
            tile_in_row = tile % tiles_per_rank
            for lane in (0, min(31, max(0, local_packs - 1))):
                pack = tile_in_row * 32 + lane
                if pack < local_packs:
                    for sender in range(world):
                        for receiver in range(world):
                            if sender == receiver:
                                continue
                            peers = world - 1
                            # Sender-side write index into staging[receiver]:
                            # peer = (sender + send_offset) % world == receiver
                            send_offset = (receiver - sender) % world
                            assert 1 <= send_offset < world
                            assert (sender + send_offset) % world == receiver
                            send_incoming = sender if sender < receiver else sender - 1
                            send_staged_pack = (
                                row * peers + send_incoming
                            ) * local_packs + pack
                            # Receiver-side read index from own_stage:
                            # source = (receiver + recv_offset) % world == sender
                            recv_offset = (sender - receiver) % world
                            assert 1 <= recv_offset < world
                            recv_source = (receiver + recv_offset) % world
                            assert recv_source == sender
                            recv_incoming = (
                                recv_source
                                if recv_source < receiver
                                else recv_source - 1
                            )
                            recv_staged_pack = (
                                row * peers + recv_incoming
                            ) * local_packs + pack
                            assert send_staged_pack == recv_staged_pack


def test_phased_gather_inlines_own_shard_and_uses_cg_receive() -> None:
    from b12x.comm.pcie import _phased_gather_cute as phased
    from b12x.comm.pcie import _runtime_gather_cute as runtime_gather

    src = inspect.getsource(phased.PhasedGather.phased)
    assert "sync_threads_after_u32(generation)" in src
    assert "if cutlass.const_expr(phase == 1):" in src
    assert "own_output_pack" in src
    assert "ld_global_cg_v4_u32(" in src
    assert "if source_rank == Int32(peer):" not in src

    compile_src = inspect.getsource(runtime_gather.compile_selected_gather)
    assert '"comm.pcie.selected_gather",' in compile_src
    assert "\n            25,\n" in compile_src


def test_varlen_ring_kernel_has_zero_byte_fast_path_and_active_cta_scaling() -> None:
    from b12x.comm.pcie import _ring_gather_cute as ring

    src = inspect.getsource(ring.VarlenRingGather.gather)
    assert "sync_threads_after_u32(generation)" in src
    assert "if maximum > Int64(0):" in src
    assert "active_blocks = cutlass.min(" in src
    assert "if Int64(block) < active_blocks:" in src
    assert "stride_packs = active_blocks * Int64(128)" in src
    assert "ld_global_cg_v4_u32(" in src
    assert "Uint32(active_blocks)" in src
    # Count validation must still run unconditionally before the zero-byte fast path.
    assert src.index("_invalid_count()") < src.index("if maximum > Int64(0):")

    compile_src = inspect.getsource(ring.compile_varlen_ring)
    assert '"comm.pcie.varlen_ring", 3,' in compile_src


@pytest.mark.parametrize(
    "maximum,expected_blocks",
    [
        (0, 0),
        (16, 1),
        (528, 1),
        (2112, 1),  # GLM-5.3 end=5 window 0
        (4096, 1),
        (4112, 2),
        (8192, 2),
        (8448, 3),  # GLM-5.3 end=64 window 0
        (28672, 7),
        (28688, 8),
        (65536 * 528, 8),
    ],
)
def test_varlen_ring_active_block_scaling(maximum: int, expected_blocks: int) -> None:
    from b12x.comm.pcie import _ring_gather_cute as ring

    src = inspect.getsource(ring.VarlenRingGather.gather)
    assert "(maximum + Int64(4095)) // Int64(4096)" in src
    active = 0 if maximum == 0 else min(8, (maximum + 4095) // 4096)
    assert active == expected_blocks


@pytest.mark.parametrize("world", [2, 4])
def test_varlen_ring_multi_step_simulation_with_empty_and_wrap(world: int) -> None:
    """Byte-layout and active-CTA coverage oracle for VarlenRingGather across empty windows, multi-chunk, and uint32 wrap."""
    bank_packs = 1024  # 16 KiB bank
    capacity = 4096 * 16  # 64 KiB row capacity

    # Per-rank persistent device state starting right before uint32 wrap.
    epochs = [0xFFFFFFFD] * world
    staging = [
        [bytearray(bank_packs * 16), bytearray(bank_packs * 16)] for _ in range(world)
    ]
    own_next = [[0xFFFFFFFD] * 8 for _ in range(world)]
    own_prev = [[0xFFFFFFFD] * 8 for _ in range(world)]

    patterns = [
        [0] * world,  # empty slab windows (e.g. windows 1..3 at end=5/64)
        [0] * world,  # consecutive empty windows
        ([2112, 528, 0, 0])[:world],  # GLM-5.3 end=5 (1 active CTA)
        ([8448] * world),  # GLM-5.3 end=64 (3 active CTAs)
        ([bank_packs * 16 - 16, bank_packs * 16, bank_packs * 16 + 16, capacity])[
            :world
        ],
        [0] * world,
        [16 * (r + 1) for r in range(world)],
        [capacity] * world,
    ]

    for step_idx, counts in enumerate(patterns):
        # Validate counts and compute replicated maximum.
        for c in counts:
            assert 0 <= c <= capacity and c % 16 == 0
        maximum = max(counts)

        # Initialize per-rank output buffers with sentinel 0xA5 and unique rank payloads.
        outputs = []
        payloads = []
        for rank in range(world):
            row_data = bytes(
                ((i + rank * 37 + step_idx * 13) % 251) for i in range(capacity)
            )
            payloads.append(row_data)
            buf = [bytearray(b"\xa5" * capacity) for _ in range(world)]
            buf[rank][:] = row_data
            outputs.append(buf)

        if maximum == 0:
            # Zero-byte fast path: epoch and per-block counters must remain untouched.
            assert len(set(epochs)) == 1
            for rank in range(world):
                for peer in range(world):
                    if peer == rank:
                        assert bytes(outputs[rank][peer]) == payloads[rank]
                    else:
                        assert bytes(outputs[rank][peer]) == b"\xa5" * capacity
            continue

        active_blocks = min(8, (maximum + 4095) // 4096)
        stride_packs = active_blocks * 128
        chunks = (maximum + bank_packs * 16 - 1) // (bank_packs * 16)
        assert chunks >= 1
        assert len(set(epochs)) == 1
        bank = epochs[0] % 2

        for chunk in range(chunks):
            base = chunk * bank_packs
            for phase in range(world - 1):
                # Send phase across all ranks and active blocks.
                for rank in range(world):
                    nxt = (rank + 1) % world
                    sending = (rank - phase) % world
                    send_packs = counts[sending] // 16
                    for block in range(active_blocks):
                        for tid in range(128):
                            pack = block * 128 + tid
                            while pack < bank_packs and base + pack < send_packs:
                                src_off = (base + pack) * 16
                                dst_off = pack * 16
                                staging[nxt][bank][dst_off : dst_off + 16] = outputs[
                                    rank
                                ][sending][src_off : src_off + 16]
                                pack += stride_packs
                # Ready sync: advance per-block counters in uint32 arithmetic.
                for rank in range(world):
                    for block in range(active_blocks):
                        own_next[rank][block] = (own_next[rank][block] + 1) & 0xFFFFFFFF
                        own_prev[rank][block] = (own_prev[rank][block] + 1) & 0xFFFFFFFF
                # All active blocks agree on counters across all ranks.
                for block in range(active_blocks):
                    assert len({own_next[r][block] for r in range(world)}) == 1
                    assert len({own_prev[r][block] for r in range(world)}) == 1
                # Receive phase across all ranks and active blocks.
                for rank in range(world):
                    receiving = (rank - phase - 1) % world
                    recv_packs = counts[receiving] // 16
                    for block in range(active_blocks):
                        for tid in range(128):
                            pack = block * 128 + tid
                            while pack < bank_packs and base + pack < recv_packs:
                                src_off = pack * 16
                                dst_off = (base + pack) * 16
                                outputs[rank][receiving][dst_off : dst_off + 16] = (
                                    staging[rank][bank][src_off : src_off + 16]
                                )
                                pack += stride_packs

        # Retire epoch across all ranks.
        for rank in range(world):
            epochs[rank] = (epochs[rank] + 1) & 0xFFFFFFFF

        # Verify bit-exact output and untouched tails beyond counts[peer].
        for rank in range(world):
            for peer in range(world):
                c = counts[peer]
                assert bytes(outputs[rank][peer][:c]) == payloads[peer][:c]
                if peer == rank:
                    assert bytes(outputs[rank][peer][c:]) == payloads[rank][c:]
                else:
                    assert bytes(outputs[rank][peer][c:]) == b"\xa5" * (capacity - c)

    # Confirm uint32 epoch wrapped past 0xFFFFFFFF -> 0 cleanly.
    assert epochs == [2] * world


def test_all_gather_heads_rejects_overlapping_input_and_output() -> None:
    from types import SimpleNamespace
    import torch
    from b12x.comm.pcie.pcie_dcp_a2a import PCIeDCPA2A

    owner = object.__new__(PCIeDCPA2A)
    owner.device = torch.device("cpu")
    owner.world_size = 4
    owner.rank = 1
    owner.max_batch_size = 4
    owner.heads_per_rank = 1
    owner.total_heads = 4
    owner.query_head_dim = 256
    owner._output_capacity_elems = 4 * 4 * 256
    owner._closed = False
    owner._check_stream = lambda: None
    state = SimpleNamespace(query=SimpleNamespace(call={"has_gate": False}))

    out = torch.zeros((2, 4, 256), dtype=torch.bfloat16)
    aliased_input = out.view(-1)[: 2 * 1 * 256].view(2, 1, 256)
    assert aliased_input.is_contiguous()
    with pytest.raises(ValueError, match="requires disjoint input and output"):
        owner._all_gather_heads_on_device(
            aliased_input,
            out,
            state=state,
            threads=32,
            block_limit=1,
        )
