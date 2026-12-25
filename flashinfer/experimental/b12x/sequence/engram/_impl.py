"""Prepared native Engram hashing and FP8 lookup bindings."""

from __future__ import annotations
import operator
from dataclasses import dataclass
import torch
from b12x._lib.scratch import ScratchBufferSpec, scratch_buffer_spec, scratch_tensor
from b12x._lib.scratch_layout import (
    SCRATCH_ALIGN_BYTES,
    align_up,
    materialize_scratch_view,
)
from b12x.sequence.ple_hash._contracts import _require_tensor
from b12x.preparation import Plan
from b12x.preparation.types import require_prepared
from .geometry import Geometry

_HASH_VEC_BLOCK_T = 128


def _device(value):
    d = torch.device(value)
    return (
        torch.device("cuda", torch.cuda.current_device())
        if d.type == "cuda" and d.index is None
        else d
    )


@dataclass(frozen=True, kw_only=True)
class Caps:
    device: torch.device | str
    max_tokens: int
    max_seqs: int
    max_requests: int
    vocab_size: int = 129280
    layer_id: int = 1
    tp_size: int = 8
    tp_rank: int = 0

    def __post_init__(self):
        object.__setattr__(self, "device", _device(self.device))
        if self.device.type != "cuda" or any(
            type(getattr(self, n)) is not int or getattr(self, n) <= 0
            for n in ("max_tokens", "max_seqs", "max_requests", "vocab_size", "tp_size")
        ):
            raise ValueError("Engram requires positive CUDA capacities")
        if (
            not 0 <= self.tp_rank < self.tp_size
            or self.max_tokens >= 2**31
            or self.max_seqs >= 2**31
            or self.max_requests >= 2**31
        ):
            raise ValueError("invalid Engram rank or int32 capacity")


@dataclass(frozen=True)
class _State:
    caps: Caps
    geometry: Geometry | None
    token_map: torch.Tensor | None
    multipliers: torch.Tensor | None
    primes: torch.Tensor | None
    offsets: torch.Tensor | None
    pad_id: int
    table_rows: int
    shard_start: int
    shard_end: int
    shard_rows: int
    operation: str
    compact_rows: bool
    _scratch_specs: tuple[ScratchBufferSpec, ...]
    programs: tuple
    resident_scales: bool = False

    def scratch_specs(self):
        return self._scratch_specs

    @property
    def weight_shape(self):
        return (self.shard_rows, 256)

    @property
    def scale_shape(self):
        return (self.shard_rows, 8)

    def run(self, binding, prepared):
        if self.operation != "hash":
            raise ValueError("lookup plan cannot run Engram hash")
        prepared = operator.index(prepared)
        if not 0 <= prepared <= self.caps.max_tokens:
            raise ValueError("token count exceeds capacity")
        compress, requests, hashes = self.programs
        if prepared:
            with torch.cuda.device(self.caps.device):
                compress[(prepared, 1, 1)](
                    binding.token_ids,
                    binding.token_mask,
                    self.token_map,
                    binding.num_tokens,
                    binding.compressed,
                    self.caps.vocab_size,
                )
                requests[(prepared, 1, 1)](
                    binding.query_start_loc,
                    binding.num_seqs,
                    binding.num_tokens,
                    binding.request_ids,
                    self.caps.max_tokens,
                    self.caps.max_seqs,
                )
                hash_blocks = (prepared + _HASH_VEC_BLOCK_T - 1) // _HASH_VEC_BLOCK_T
                hashes[(hash_blocks, 1, 1)](
                    binding.compressed,
                    binding.query_start_loc,
                    binding.request_slots,
                    binding.committed_history,
                    binding.num_tokens,
                    binding.request_ids,
                    self.multipliers,
                    self.primes,
                    self.offsets,
                    binding.hash_ids,
                    prepared,
                    self.caps.max_requests,
                )
        return binding.hash_ids

    def run_lookup(self, binding, prepared, *, clear_tail):
        if self.operation != "lookup":
            raise ValueError("hash plan cannot run Engram lookup")
        prepared = operator.index(prepared)
        if not 0 <= prepared <= self.caps.max_tokens:
            raise ValueError("token count exceeds capacity")
        with torch.cuda.device(self.caps.device):
            if prepared:
                self.programs[0][(prepared, 24, 1)](
                    binding.weight,
                    binding.scale_bytes,
                    binding.hash_ids,
                    binding.num_tokens,
                    binding.out,
                    prepared,
                )
            if clear_tail and prepared < self.caps.max_tokens:
                binding.out[prepared:].zero_()
        return binding.out


@dataclass(frozen=True)
class Binding:
    _state: _State
    token_ids: torch.Tensor
    token_mask: torch.Tensor
    query_start_loc: torch.Tensor
    request_slots: torch.Tensor
    committed_history: torch.Tensor
    num_seqs: torch.Tensor
    num_tokens: torch.Tensor
    hash_ids: torch.Tensor
    compressed: torch.Tensor
    request_ids: torch.Tensor
    scratch: torch.Tensor
    plan: Plan


@dataclass(frozen=True)
class LookupBinding:
    _state: _State
    weight: torch.Tensor
    scale_bytes: torch.Tensor
    hash_ids: torch.Tensor
    num_tokens: torch.Tensor
    out: torch.Tensor
    plan: Plan
    disk_table: object | None = None


_ENGRAM_POINTER_ALIGNMENT = 16


def _need(n, x, shape, dtype, device):
    _require_tensor(n, x, shape=shape, dtype=dtype, device=device)
    if x.numel() and int(x.data_ptr()) % _ENGRAM_POINTER_ALIGNMENT != 0:
        raise ValueError(
            f"{n} must be {_ENGRAM_POINTER_ALIGNMENT}-byte aligned; "
            f"got {int(x.data_ptr())}"
        )


def _byte_span(tensor: torch.Tensor) -> tuple[int, int] | None:
    if not tensor.numel():
        return None
    start = int(tensor.data_ptr())
    return start, start + int(tensor.numel()) * int(tensor.element_size())


def _require_disjoint_operands(
    *,
    mutable: tuple[tuple[str, torch.Tensor], ...],
    read_only: tuple[tuple[str, torch.Tensor], ...],
) -> None:
    mut_spans = [
        (name, span)
        for name, tensor in mutable
        if (span := _byte_span(tensor)) is not None
    ]
    ro_spans = [
        (name, span)
        for name, tensor in read_only
        if (span := _byte_span(tensor)) is not None
    ]
    for index, (left_name, (left_start, left_end)) in enumerate(mut_spans):
        for right_name, (right_start, right_end) in mut_spans[index + 1 :]:
            if left_start < right_end and right_start < left_end:
                raise ValueError(
                    f"mutable buffers {left_name} and {right_name} must not overlap"
                )
        for right_name, (right_start, right_end) in ro_spans:
            if left_start < right_end and right_start < left_end:
                raise ValueError(
                    f"mutable buffer {left_name} must not overlap read-only "
                    f"tensor {right_name}"
                )


def _lookup_operand_shapes(p: _State):
    if p.compact_rows:
        weight_shape = (p.caps.max_tokens * 24, 256)
        scale_shape = (
            p.scale_shape if p.resident_scales else (p.caps.max_tokens * 24, 8)
        )
        return weight_shape, scale_shape
    return p.weight_shape, p.scale_shape


def _validate_hash_op_operands(
    p: _State,
    *,
    ids,
    token_mask,
    starts,
    slots,
    history,
    num_seqs,
    num_tokens,
    hashes,
    compressed,
    request_ids,
    prepared_tokens,
):
    if p.operation != "hash":
        raise ValueError("lookup plan cannot run Engram hash")
    prepared = operator.index(prepared_tokens)
    if not 0 <= prepared <= p.caps.max_tokens:
        raise ValueError("token count exceeds capacity")
    c = p.caps
    tensors = (
        ("token_ids", ids, (c.max_tokens,), torch.int64),
        ("token_mask", token_mask, (c.max_tokens,), torch.bool),
        ("query_start_loc", starts, (c.max_seqs + 1,), torch.int32),
        ("request_slots", slots, (c.max_seqs,), torch.int32),
        ("committed_history", history, (c.max_requests, 3), torch.int64),
        ("num_seqs", num_seqs, (1,), torch.int32),
        ("num_tokens", num_tokens, (1,), torch.int32),
        ("hash_ids", hashes, (c.max_tokens, 24), torch.int64),
        ("compressed", compressed, (c.max_tokens,), torch.int64),
        ("request_ids", request_ids, (c.max_tokens,), torch.int32),
    )
    for n, x, shape, dtype in tensors:
        _need(n, x, shape, dtype, c.device)
    _require_disjoint_operands(
        mutable=(
            ("hash_ids", hashes),
            ("compressed", compressed),
            ("request_ids", request_ids),
        ),
        read_only=(
            ("token_ids", ids),
            ("token_mask", token_mask),
            ("query_start_loc", starts),
            ("request_slots", slots),
            ("committed_history", history),
            ("num_seqs", num_seqs),
            ("num_tokens", num_tokens),
            ("token_map", p.token_map),
            ("multipliers", p.multipliers),
            ("primes", p.primes),
            ("offsets", p.offsets),
        ),
    )


def _validate_lookup_op_operands(
    p: _State,
    *,
    weight,
    scale_bytes,
    hashes,
    num_tokens,
    out,
    prepared_tokens,
):
    if p.operation != "lookup":
        raise ValueError("hash plan cannot run Engram lookup")
    prepared = operator.index(prepared_tokens)
    if not 0 <= prepared <= p.caps.max_tokens:
        raise ValueError("token count exceeds capacity")
    if scale_bytes.dtype not in (torch.uint8, torch.float8_e8m0fnu):
        raise TypeError("scales must be E8M0 bytes or float8_e8m0fnu")
    scale = scale_bytes.view(torch.uint8)
    weight_shape, scale_shape = _lookup_operand_shapes(p)
    c = p.caps
    _need("weight", weight, weight_shape, torch.float8_e4m3fn, c.device)
    _need("scales", scale, scale_shape, torch.uint8, c.device)
    _need("hash_ids", hashes, (c.max_tokens, 24), torch.int64, c.device)
    _need("num_tokens", num_tokens, (1,), torch.int32, c.device)
    _need("out", out, (c.max_tokens, 6144), torch.bfloat16, c.device)
    _require_disjoint_operands(
        mutable=(("out", out),),
        read_only=(
            ("weight", weight),
            ("scales", scale),
            ("hash_ids", hashes),
            ("num_tokens", num_tokens),
        ),
    )
    return scale


def _validate_fake_tensor(name, tensor, *, shape, dtype, device):
    if tuple(tensor.shape) != shape:
        raise ValueError(f"{name} must have shape {shape}, got {tuple(tensor.shape)}")
    if tensor.dtype != dtype:
        raise TypeError(f"{name} must have dtype {dtype}, got {tensor.dtype}")
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def _validate_hash_fake_operands(
    *,
    ids,
    token_mask,
    starts,
    slots,
    history,
    num_seqs,
    num_tokens,
    hashes,
    compressed,
    request_ids,
    prepared_tokens,
):
    device = ids.device
    if device.type not in ("cuda", "meta"):
        raise ValueError("Engram operands must share a CUDA or Meta device")
    if ids.ndim != 1 or starts.ndim != 1 or history.ndim != 2:
        raise ValueError("invalid Engram hash operand ranks")
    max_tokens = ids.shape[0]
    max_seqs = starts.shape[0] - 1
    max_requests = history.shape[0]
    if max_tokens <= 0 or max_seqs <= 0 or max_requests <= 0 or history.shape[1] != 3:
        raise ValueError("invalid Engram hash operand shapes")
    if prepared_tokens < 0 or prepared_tokens > max_tokens:
        raise ValueError("token count exceeds capacity")
    for name, tensor, shape, dtype in (
        ("token_ids", ids, (max_tokens,), torch.int64),
        ("token_mask", token_mask, (max_tokens,), torch.bool),
        ("query_start_loc", starts, (max_seqs + 1,), torch.int32),
        ("request_slots", slots, (max_seqs,), torch.int32),
        ("committed_history", history, (max_requests, 3), torch.int64),
        ("num_seqs", num_seqs, (1,), torch.int32),
        ("num_tokens", num_tokens, (1,), torch.int32),
        ("hash_ids", hashes, (max_tokens, 24), torch.int64),
        ("compressed", compressed, (max_tokens,), torch.int64),
        ("request_ids", request_ids, (max_tokens,), torch.int32),
    ):
        _validate_fake_tensor(name, tensor, shape=shape, dtype=dtype, device=device)


def _validate_lookup_fake_operands(
    *,
    weight,
    scale_bytes,
    hashes,
    num_tokens,
    out,
    prepared_tokens,
):
    device = weight.device
    if device.type not in ("cuda", "meta"):
        raise ValueError("Engram operands must share a CUDA or Meta device")
    if weight.ndim != 2 or scale_bytes.ndim != 2 or hashes.ndim != 2:
        raise ValueError("invalid Engram lookup operand ranks")
    if weight.shape[1] != 256 or scale_bytes.shape[1] != 8:
        raise ValueError("invalid Engram lookup weight or scale row width")
    max_tokens = hashes.shape[0]
    if max_tokens <= 0 or weight.shape[0] <= 0 or scale_bytes.shape[0] <= 0:
        raise ValueError("invalid Engram lookup capacities")
    if prepared_tokens < 0 or prepared_tokens > max_tokens:
        raise ValueError("token count exceeds capacity")
    if scale_bytes.dtype not in (torch.uint8, torch.float8_e8m0fnu):
        raise TypeError("scales must be E8M0 bytes or float8_e8m0fnu")
    _validate_fake_tensor(
        "weight",
        weight,
        shape=tuple(weight.shape),
        dtype=torch.float8_e4m3fn,
        device=device,
    )
    _validate_fake_tensor(
        "scales",
        scale_bytes,
        shape=tuple(scale_bytes.shape),
        dtype=scale_bytes.dtype,
        device=device,
    )
    _validate_fake_tensor(
        "hash_ids", hashes, shape=(max_tokens, 24), dtype=torch.int64, device=device
    )
    _validate_fake_tensor(
        "num_tokens", num_tokens, shape=(1,), dtype=torch.int32, device=device
    )
    _validate_fake_tensor(
        "out", out, shape=(max_tokens, 6144), dtype=torch.bfloat16, device=device
    )


def _bind_state(
    p: _State,
    *,
    scratch,
    token_ids,
    token_mask,
    query_start_loc,
    request_slots,
    committed_history,
    num_seqs,
    num_tokens,
    hash_ids,
    plan: Plan | None = None,
):
    c = p.caps
    tensors = (
        ("token_ids", token_ids, (c.max_tokens,), torch.int64),
        ("token_mask", token_mask, (c.max_tokens,), torch.bool),
        ("query_start_loc", query_start_loc, (c.max_seqs + 1,), torch.int32),
        ("request_slots", request_slots, (c.max_seqs,), torch.int32),
        ("committed_history", committed_history, (c.max_requests, 3), torch.int64),
        ("num_seqs", num_seqs, (1,), torch.int32),
        ("num_tokens", num_tokens, (1,), torch.int32),
        ("hash_ids", hash_ids, (c.max_tokens, 24), torch.int64),
    )
    for n, x, shape, dtype in tensors:
        _need(n, x, shape, dtype, c.device)
    storage = scratch_tensor(scratch, p.scratch_specs(), owner="Engram")
    compressed, _ = materialize_scratch_view(
        storage, offset_bytes=0, shape=(c.max_tokens,), dtype=torch.int64
    )
    req = align_up(c.max_tokens * 8, SCRATCH_ALIGN_BYTES)
    request_ids, _ = materialize_scratch_view(
        storage, offset_bytes=req, shape=(c.max_tokens,), dtype=torch.int32
    )
    _require_disjoint_operands(
        mutable=(("scratch", storage), ("hash_ids", hash_ids)),
        read_only=tuple(
            (name, value) for name, value, *_ in tensors if name != "hash_ids"
        )
        + (
            ("token_map", p.token_map),
            ("multipliers", p.multipliers),
            ("primes", p.primes),
            ("offsets", p.offsets),
        ),
    )
    return Binding(
        p,
        token_ids,
        token_mask,
        query_start_loc,
        request_slots,
        committed_history,
        num_seqs,
        num_tokens,
        hash_ids,
        compressed,
        request_ids,
        storage,
        plan,
    )


def bind(plan: Plan, **kwargs):
    p = require_prepared(plan, "sequence.engram")
    if not isinstance(p, _State) or p.operation != "hash":
        raise TypeError("plan does not own hash Engram")
    return _bind_state(p, plan=plan, **kwargs)


def _bind_lookup_state(
    p: _State,
    *,
    weight=None,
    scales=None,
    hash_ids,
    num_tokens,
    out,
    disk_table=None,
    plan: Plan | None = None,
):
    c = p.caps
    if disk_table is not None:
        from ._disk import DiskTable

        if not isinstance(disk_table, DiskTable) or disk_table.state is not p:
            raise ValueError("disk table must own this prepared Engram state")
        if weight is not None or scales is not None:
            raise ValueError("disk lookup owns its staged weight and scale planes")
        if not p.compact_rows or p.resident_scales != disk_table.resident_scales:
            raise ValueError("disk layouts differ from preparation")
        disk_table.require_complete()
        weight, scales = disk_table.weight, disk_table.scale_bytes
    else:
        if p.compact_rows:
            raise ValueError("compact lookup requires a disk table")
        if weight is None or scales is None:
            raise ValueError("resident lookup requires weight and scales")
    weight_shape, scale_shape = _lookup_operand_shapes(p)
    if scales.dtype not in (torch.uint8, torch.float8_e8m0fnu):
        raise TypeError("scales must be E8M0 bytes or float8_e8m0fnu")
    scale = scales.view(torch.uint8)
    _need("weight", weight, weight_shape, torch.float8_e4m3fn, c.device)
    _need("scales", scale, scale_shape, torch.uint8, c.device)
    _need("hash_ids", hash_ids, (c.max_tokens, 24), torch.int64, c.device)
    _need("num_tokens", num_tokens, (1,), torch.int32, c.device)
    _need("out", out, (c.max_tokens, 6144), torch.bfloat16, c.device)
    _require_disjoint_operands(
        mutable=(("out", out),),
        read_only=(
            ("weight", weight),
            ("scales", scales),
            ("hash_ids", hash_ids),
            ("num_tokens", num_tokens),
        ),
    )
    if disk_table is not None:
        disk_table.freeze()
    return LookupBinding(p, weight, scale, hash_ids, num_tokens, out, plan, disk_table)


def bind_lookup(plan: Plan, **kwargs):
    p = require_prepared(plan, "sequence.engram")
    if not isinstance(p, _State) or p.operation != "lookup":
        raise TypeError("plan does not own lookup Engram")
    return _bind_lookup_state(p, plan=plan, **kwargs)


def run(binding, token_count=None):
    if not isinstance(binding, Binding):
        raise TypeError("hash run requires an Engram hash binding")
    prepared = (
        binding.token_ids.shape[0]
        if token_count is None
        else operator.index(token_count)
    )
    if not 0 <= prepared <= binding.token_ids.shape[0]:
        raise ValueError("token count exceeds capacity")
    from ._kernels import hash_op

    hash_op(
        binding.plan.handle,
        binding.token_ids,
        binding.token_mask,
        binding.query_start_loc,
        binding.request_slots,
        binding.committed_history,
        binding.num_seqs,
        binding.num_tokens,
        binding.hash_ids,
        binding.compressed,
        binding.request_ids,
        prepared,
    )
    return binding.hash_ids


def run_lookup(binding, token_count=None, *, clear_tail=True):
    if not isinstance(binding, LookupBinding):
        raise TypeError("lookup run requires an Engram lookup binding")
    prepared = (
        binding.hash_ids.shape[0]
        if token_count is None
        else operator.index(token_count)
    )
    if not 0 <= prepared <= binding.hash_ids.shape[0]:
        raise ValueError("token count exceeds capacity")
    from ._kernels import lookup_op

    if binding.disk_table is None:
        lookup_op(
            binding.plan.handle,
            binding.weight,
            binding.scale_bytes,
            binding.hash_ids,
            binding.num_tokens,
            binding.out,
            prepared,
            clear_tail,
        )
    else:
        table = binding.disk_table
        table._require_open()
        with table._cache.transaction():
            table._cache.read_rows(binding.hash_ids, prepared * 24)
            lookup_op(
                binding.plan.handle,
                binding.weight,
                binding.scale_bytes,
                binding.hash_ids,
                binding.num_tokens,
                binding.out,
                prepared,
                clear_tail,
            )
    return binding.out


_READ_POOL = None


def run_lookups(bindings, token_counts, *, clear_tail=True):
    """Run several lookups; disk tables read their rows concurrently.

    Each disk table owns an io_uring reader and its read releases the GIL, so the
    host reads for different tables overlap instead of running back to back.
    If any disk table appears more than once in ``bindings``, the entire batch
    (including any other distinct tables in that call) falls back to sequential
    ``run_lookup`` calls. Stream order and results match calling run_lookup for
    each binding in turn.
    """
    global _READ_POOL
    bindings = tuple(bindings)
    counts = tuple(operator.index(n) for n in token_counts)
    if len(bindings) != len(counts):
        raise ValueError("one token count per lookup binding")
    for b, n in zip(bindings, counts):
        if not isinstance(b, LookupBinding):
            raise TypeError("lookup run requires an Engram lookup binding")
        if not 0 <= n <= b.hash_ids.shape[0]:
            raise ValueError("token count exceeds capacity")
    disk = [i for i, b in enumerate(bindings) if b.disk_table is not None]
    if len(disk) < 2 or len({id(bindings[i].disk_table) for i in disk}) < len(disk):
        return tuple(
            run_lookup(b, n, clear_tail=clear_tail) for b, n in zip(bindings, counts)
        )
    from concurrent.futures import Future, ThreadPoolExecutor
    from contextlib import ExitStack
    from ._kernels import lookup_op

    def _read_into(future: Future, cache, count: int) -> None:
        if not future.set_running_or_notify_cancel():
            return
        try:
            cache._read_staged(count)
        except BaseException as exc:
            future.set_exception(exc)
        else:
            future.set_result(None)

    if _READ_POOL is None:
        _READ_POOL = ThreadPoolExecutor(
            max_workers=3, thread_name_prefix="b12x-engram-read"
        )
    with ExitStack() as stack:
        caches = {}
        # Acquire distinct table transactions in canonical address order to avoid ABBA deadlocks.
        for i in sorted(disk, key=lambda idx: id(bindings[idx].disk_table)):
            bindings[i].disk_table._require_open()
            caches[i] = stack.enter_context(bindings[i].disk_table._cache.transaction())
        for i in disk:
            caches[i]._stage_ids(bindings[i].hash_ids, counts[i] * 24)
        futures: list[Future] = []
        errors: list[BaseException] = []
        deferred_interrupt: BaseException | None = None
        body_ok = False
        try:
            for i in disk[1:]:
                future: Future = Future()
                futures.append(future)
                _READ_POOL.submit(_read_into, future, caches[i], counts[i] * 24)
            caches[disk[0]]._read_staged(counts[disk[0]] * 24)
            body_ok = True
        finally:
            while True:
                try:
                    for idx in range(len(futures)):
                        f = futures[idx]
                        if f is None:
                            continue
                        if (
                            not body_ok or deferred_interrupt is not None
                        ) and f.cancel():
                            futures[idx] = None
                            continue
                        err = f.exception()
                        futures[idx] = None
                        if err is not None:
                            errors.append(err)
                    break
                except BaseException as exc:
                    if deferred_interrupt is None:
                        deferred_interrupt = exc
            if deferred_interrupt is not None:
                raise deferred_interrupt
        for error in errors:
            raise error
        for b, n in zip(bindings, counts):
            lookup_op(
                b.plan.handle,
                b.weight,
                b.scale_bytes,
                b.hash_ids,
                b.num_tokens,
                b.out,
                n,
                clear_tail,
            )
    return tuple(b.out for b in bindings)
