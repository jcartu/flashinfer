"""CPU tests for dense rotated remote_push_rsag, single-encode publish, and rotated simple/LL push."""

from __future__ import annotations

import ast
import functools
import inspect
import struct
import textwrap

import pytest
import torch


def _dense_rsag_partition(rank: int, size_packs: int, world_size: int):
    part = size_packs // world_size
    own_start = rank * part
    own_end = size_packs if rank == world_size - 1 else (rank + 1) * part
    own_len = own_end - own_start
    remote_packs = size_packs - own_len
    return own_start, own_end, own_len, remote_packs


def _dense_slot_pack(r_idx: int, own_end: int, size_packs: int) -> int:
    slot_pack = own_end + r_idx
    if slot_pack >= size_packs:
        slot_pack -= size_packs
    return slot_pack


def _encode_bf16_u16(bits: int) -> int:
    return bits | (0x8000 if bits == 0 else 0)


def _bf16_u16_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits << 16))[0]


def _f32_to_bf16_u16(val: float) -> int:
    t = torch.tensor([val], dtype=torch.float32).to(torch.bfloat16)
    return int(t.view(torch.uint16).item())


def _add_bf16_u16(a_bits: int, b_bits: int) -> int:
    return _f32_to_bf16_u16(_bf16_u16_to_f32(a_bits) + _bf16_u16_to_f32(b_bits))


@functools.lru_cache(maxsize=1)
def _compile_real_pack_owner():
    """Compile the actual `_OneshotLaunch._pack_owner` method body for CPU ints."""
    from b12x.comm.pcie import _oneshot_cute as oneshot

    src = textwrap.dedent(inspect.getsource(oneshot._OneshotLaunch._pack_owner))
    tree = ast.parse(src)
    fn_def = tree.body[0]
    assert isinstance(fn_def, ast.FunctionDef)
    fn_def.decorator_list = []

    class _CpuCutlass:
        @staticmethod
        def const_expr(value):
            return value

        @staticmethod
        def range_constexpr(*args):
            return range(*args)

        @staticmethod
        def min(a, b):
            return min(a, b)

    ns = {"Int32": int, "cutlass": _CpuCutlass}
    exec(
        compile(ast.Module(body=[fn_def], type_ignores=[]), "<_pack_owner>", "exec"), ns
    )
    return ns["_pack_owner"]


def _real_pack_owner(index: int, size_packs: int, world_size: int) -> int:
    """Evaluate the actual `_OneshotLaunch._pack_owner` method body on CPU ints."""

    class _DummySelf:
        def __init__(self, ws: int) -> None:
            self._world_size = ws

    fn = _compile_real_pack_owner()
    return int(fn(_DummySelf(world_size), int(index), int(size_packs)))


@pytest.mark.parametrize("world_size", (2, 3, 4, 6, 8, 10))
@pytest.mark.parametrize(
    "size_packs",
    (0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 15, 16, 17, 37, 256, 1025, 4096),
)
def test_dense_rsag_partition_matches_real_pack_owner(
    world_size: int, size_packs: int
) -> None:
    """Dense RSAG covers every pack once and matches `_OneshotLaunch._pack_owner` exactly."""
    global_owned: list[int] = []
    for rank in range(world_size):
        own_start, own_end, own_len, remote_packs = _dense_rsag_partition(
            rank, size_packs, world_size
        )
        assert own_len + remote_packs == size_packs

        own_packs = [own_start + i for i in range(own_len)]
        expected_own = [
            p
            for p in range(size_packs)
            if _real_pack_owner(p, size_packs, world_size) == rank
        ]
        assert own_packs == expected_own
        global_owned.extend(own_packs)

        remote_seen = [
            _dense_slot_pack(r_idx, own_end, size_packs)
            for r_idx in range(remote_packs)
        ]
        assert len(set(remote_seen)) == remote_packs
        assert set(remote_seen) == set(range(size_packs)) - set(own_packs)
        for p in remote_seen:
            owner = _real_pack_owner(p, size_packs, world_size)
            assert owner != rank
            assert 0 <= owner < world_size
    assert sorted(global_owned) == list(range(size_packs))


@pytest.mark.parametrize("world_size", (2, 3, 4, 6, 8, 10))
def test_rotated_peer_and_arrival_matched_receive_orders(world_size: int) -> None:
    """Every rotated publish step is a 1-to-1 permutation and receive order matches sender steps."""
    for peer_index in range(1, world_size):
        targets = [(rank + peer_index) % world_size for rank in range(world_size)]
        assert sorted(targets) == list(range(world_size))
        for rank, target in enumerate(targets):
            assert target != rank
            assert (target - peer_index) % world_size == rank


@pytest.mark.parametrize("world_size", (2, 3, 4, 6, 8, 10))
@pytest.mark.parametrize("size_packs", (1, 3, 4, 5, 11, 25))
@pytest.mark.parametrize("alias_mode", ("out_of_place", "alias_input", "alias_addend"))
def test_dense_rsag_protocol_simulation_with_aliasing_and_per_thread_ownership(
    world_size: int, size_packs: int, alias_mode: str
) -> None:
    """Simulate dense RSAG across all rank counts, alias modes (input & addend), and thread strides."""
    stride = 7  # Intentionally non-power-of-two multi-wave stride
    gen = torch.Generator().manual_seed(1000 + world_size * 97 + size_packs * 13)
    raw_inputs = []
    raw_addends = []
    for r in range(world_size):
        t = torch.randn((size_packs, 8), generator=gen, dtype=torch.bfloat16)
        t[0, 0] = 0.0
        t[-1, 7] = -0.0
        raw_inputs.append(t.view(torch.uint16).tolist())
        a = torch.randn((size_packs, 8), generator=gen, dtype=torch.bfloat16)
        a[0, 0] = 0.0
        a[-1, 7] = -0.0
        raw_addends.append(a.view(torch.uint16).tolist())

    has_addend = alias_mode == "alias_addend"
    inputs = [[list(p) for p in raw_inputs[r]] for r in range(world_size)]
    addends = [[list(p) for p in raw_addends[r]] for r in range(world_size)]
    if alias_mode == "alias_input":
        outputs = inputs
    elif alias_mode == "alias_addend":
        outputs = addends
    else:
        outputs = [[[0xBEEF] * 8 for _ in range(size_packs)] for _ in range(world_size)]

    # staging[dst][src][pack] = 8 bf16 u16 words (0 = empty)
    staging = [
        [[[0] * 8 for _ in range(size_packs)] for _ in range(world_size)]
        for _ in range(world_size)
    ]
    # Track exact publishing thread id and publish-complete flag per (rank, pack)
    # so out-of-order thread scheduling detects any write-before-read alias hazard.
    published_by_tid = [[-1] * size_packs for _ in range(world_size)]
    overwritten = [[False] * size_packs for _ in range(world_size)]

    def load_pack(rank: int, pack: int) -> list[int]:
        assert not overwritten[rank][pack], (
            f"alias hazard: rank {rank} pack {pack} read after overwrite"
        )
        if has_addend:
            return [
                _add_bf16_u16(x, y)
                for x, y in zip(inputs[rank][pack], addends[rank][pack])
            ]
        return list(inputs[rank][pack])

    # Simulate Phase 1 -> Phase 2 -> Phase 3 per-rank/per-thread work, verifying
    # per-thread publisher/gatherer ownership and alias safety across non-power-of-two strides.
    partitions = [
        _dense_rsag_partition(rank, size_packs, world_size)
        for rank in range(world_size)
    ]
    # Phase 1 per-thread work
    for rank in range(world_size):
        _, own_end, _, remote_packs = partitions[rank]
        for tid in range(stride):
            idx = tid
            while idx < remote_packs:
                slot_pack = _dense_slot_pack(idx, own_end, size_packs)
                owner = _real_pack_owner(slot_pack, size_packs, world_size)
                assert owner != rank
                words = load_pack(rank, slot_pack)
                staging[owner][rank][slot_pack] = [_encode_bf16_u16(b) for b in words]
                published_by_tid[rank][slot_pack] = tid
                idx += stride

    # Phase 2 per-thread work (touches ONLY own shard, disjoint from Phase 1/3 packs)
    for rank in range(world_size):
        own_start, _, own_len, _ = partitions[rank]
        for tid in range(stride):
            idx = tid
            while idx < own_len:
                pack_idx = own_start + idx
                assert published_by_tid[rank][pack_idx] == -1
                self_words = load_pack(rank, pack_idx)
                encoded_self = [_encode_bf16_u16(b) for b in self_words]
                incoming_by_rank: dict[int, list[int]] = {rank: encoded_self}
                for peer_idx in range(1, world_size):
                    peer = (rank + peer_idx) % world_size
                    incoming = staging[rank][peer][pack_idx]
                    assert all(b != 0 for b in incoming)
                    incoming_by_rank[peer] = list(incoming)
                    staging[rank][peer][pack_idx] = [0] * 8
                acc = [_bf16_u16_to_f32(b) for b in incoming_by_rank[0]]
                for source_rank in range(1, world_size):
                    acc = [
                        a + _bf16_u16_to_f32(b)
                        for a, b in zip(acc, incoming_by_rank[source_rank])
                    ]
                result = [_f32_to_bf16_u16(v) for v in acc]
                outputs[rank][pack_idx] = list(result)
                overwritten[rank][pack_idx] = True
                encoded = [_encode_bf16_u16(b) for b in result]
                for peer_idx in range(1, world_size):
                    target = (rank + peer_idx) % world_size
                    staging[target][rank][pack_idx] = list(encoded)
                idx += stride

    # Phase 3 per-thread work: assert gatherer thread == publisher thread for every remote pack
    for rank in range(world_size):
        _, own_end, _, remote_packs = partitions[rank]
        for tid in range(stride):
            idx = tid
            while idx < remote_packs:
                slot_pack = _dense_slot_pack(idx, own_end, size_packs)
                assert published_by_tid[rank][slot_pack] == tid
                owner = _real_pack_owner(slot_pack, size_packs, world_size)
                gathered = staging[rank][owner][slot_pack]
                assert all(b != 0 for b in gathered)
                outputs[rank][slot_pack] = list(gathered)
                overwritten[rank][slot_pack] = True
                staging[rank][owner][slot_pack] = [0] * 8
                idx += stride

    for dst in range(world_size):
        for src in range(world_size):
            for p in range(size_packs):
                assert staging[dst][src][p] == [0] * 8

    for p in range(size_packs):
        owner = _real_pack_owner(p, size_packs, world_size)
        ref_loaded = [
            [_add_bf16_u16(x, y) for x, y in zip(raw_inputs[r][p], raw_addends[r][p])]
            if has_addend
            else list(raw_inputs[r][p])
            for r in range(world_size)
        ]
        ref_acc = [_bf16_u16_to_f32(_encode_bf16_u16(b)) for b in ref_loaded[0]]
        for source_rank in range(1, world_size):
            ref_acc = [
                a + _bf16_u16_to_f32(_encode_bf16_u16(b))
                for a, b in zip(ref_acc, ref_loaded[source_rank])
            ]
        ref_bf16 = [_f32_to_bf16_u16(v) for v in ref_acc]
        ref_encoded = [_encode_bf16_u16(b) for b in ref_bf16]
        for rank in range(world_size):
            expected = ref_bf16 if rank == owner else ref_encoded
            assert outputs[rank][p] == expected


def test_oneshot_cute_ast_invariants_and_compile_spec_version() -> None:
    """Verify compile-spec version >= 13 and AST-level RSAG/rotated/ascending-receive invariants."""
    from b12x.comm.pcie import _oneshot_cute as oneshot

    module_src = inspect.getsource(oneshot)
    module_ast = ast.parse(module_src)
    spec_versions: list[int] = []
    for node in ast.walk(module_ast):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "from_key"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "KernelCompileSpec"
            and len(node.args) >= 2
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == "comm.pcie.oneshot"
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, int)
        ):
            spec_versions.append(node.args[1].value)
    assert len(spec_versions) == 1, (
        f"expected 1 comm.pcie.oneshot spec, got {spec_versions}"
    )
    assert spec_versions[0] >= 13

    # Parse actual kernel AST to verify Phase 1 (publish_idx) and Phase 3 (gather_idx)
    # compute the identical `slot_pack` mapping and stride update.
    kernel_src = textwrap.dedent(inspect.getsource(oneshot._OneshotLaunch.kernel))
    kernel_ast = ast.parse(kernel_src)
    while_loops = [node for node in ast.walk(kernel_ast) if isinstance(node, ast.While)]

    def _find_loop(iter_var: str) -> ast.While:
        matches = [
            loop
            for loop in while_loops
            if isinstance(loop.test, ast.Compare)
            and isinstance(loop.test.left, ast.Name)
            and loop.test.left.id == iter_var
        ]
        assert len(matches) == 1, f"expected 1 loop on {iter_var}, found {len(matches)}"
        return matches[0]

    pub_loop = _find_loop("publish_idx")
    red_loop = _find_loop("reduce_idx")
    gat_loop = _find_loop("gather_idx")

    # Normalize loop variable name (`publish_idx` / `gather_idx` -> `idx`) and compare AST
    # of the first two statements (`slot_pack = own_end + idx; if slot_pack >= size64: ...`)
    # plus the final stride increment (`idx += stride64`).
    def _norm_dump(stmts, var_name: str) -> str:
        text = "\n".join(ast.unparse(s) for s in stmts)
        return text.replace(var_name, "idx")

    assert _norm_dump(pub_loop.body[:2], "publish_idx") == _norm_dump(
        gat_loop.body[:2], "gather_idx"
    )
    assert _norm_dump(pub_loop.body[-1:], "publish_idx") == _norm_dump(
        gat_loop.body[-1:], "gather_idx"
    )
    assert ast.unparse(red_loop.test) == "reduce_idx < own_len"

    # Verify `_encode_bf16_words` helper exists and is invoked in both remote_push_full & RSAG.
    encode_calls = [
        node
        for node in ast.walk(kernel_ast)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "_encode_bf16_words"
    ]
    assert len(encode_calls) == 2

    # Verify rotated publish, arrival-matched flag waits, and ascending rank-order receive in AST.
    assigns = [
        ast.unparse(node)
        for node in ast.walk(kernel_ast)
        if isinstance(node, ast.Assign)
    ]
    assert "destination = (self._rank + peer_index) % self._world_size" in assigns
    assert "source = (self._rank - peer_index) % self._world_size" in assigns
    ascending_receive_loops = [
        node
        for node in ast.walk(kernel_ast)
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and node.target.id == "source"
        and ast.unparse(node.iter) == "cutlass.range_constexpr(self._world_size)"
    ]
    assert len(ascending_receive_loops) >= 1
