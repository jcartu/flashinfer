"""Prepared-only binding for native CSA1/CSA2 compression."""

from __future__ import annotations
from dataclasses import dataclass
import torch
from b12x.preparation import Plan
from b12x.preparation.types import plan_from_handle, require_prepared
from b12x.sequence.ple_hash._contracts import _require_mutation_alias_contract

SUPPORTS_STRIDED_VG = True


def supports_strided_vg() -> bool:
    """Return True when ``mla_compress`` accepts 2D row-strided ``values`` and ``gates`` views."""
    return SUPPORTS_STRIDED_VG


try:
    from ._cute import (
        _CompiledCompressPair,
        _compile_compress_no_commit,
    )
except ImportError:  # pragma: no cover - CPU-only environments without cutlass DSL
    _HAS_CUTE_NO_COMMIT = False

    class _CompiledCompressPair:  # type: ignore[no-redef]
        pass
else:
    _HAS_CUTE_NO_COMMIT = True


def _device(device):
    result = torch.device(device)
    return (
        torch.device("cuda", torch.cuda.current_device())
        if result.type == "cuda" and result.index is None
        else result
    )


@dataclass(frozen=True, kw_only=True)
class Caps:
    device: torch.device | str
    max_tokens: int
    max_requests: int
    max_states: int
    ratio: int
    head_dim: int = 512

    def __post_init__(self):
        for field_name in (
            "max_tokens",
            "max_requests",
            "max_states",
            "ratio",
            "head_dim",
        ):
            if type(getattr(self, field_name)) is not int:
                raise TypeError(f"{field_name} must be an int")
        object.__setattr__(self, "device", _device(self.device))
        if self.device.type != "cuda":
            raise ValueError("MLA compression requires CUDA")
        if self.ratio not in (1, 2) or self.head_dim != 512:
            raise ValueError("CSA compression supports ratio 1/2 and head_dim 512")
        if min(self.max_tokens, self.max_requests, self.max_states) <= 0:
            raise ValueError("compression capacities must be positive")
        if (
            max(self.max_tokens, self.max_requests) >= 2**31
            or self.max_states > (2**63 - 1) // 512
        ):
            raise ValueError("compression capacity exceeds native index range")


@dataclass(frozen=True)
class _State:
    caps: Caps
    compiled: object

    @property
    def __b12x_dependencies__(self):
        return (self.compiled,)

    def __post_init__(self):
        if isinstance(self.compiled, _CompiledCompressPair):
            from b12x._lib.compile_plan import (
                compile_only_launches_enabled,
                planning,
            )

            if not planning() and not compile_only_launches_enabled():
                self.compiled.resolve()

    def bind(self, **kwargs) -> "Binding":
        """Private binding hook used before a state is published."""
        return _bind_state(self, **kwargs)

    def run(self, binding: "Binding", *, skip_commit: bool = False):
        """Private launch hook used by mandatory preparation callbacks."""
        if binding._state is not self:
            raise ValueError("MLA compression binding belongs to another state")
        if skip_commit and self.caps.ratio != 2:
            raise ValueError(
                f"MLA compression skip_commit requires ratio=2, got ratio={self.caps.ratio}"
            )
        use_skip_commit = bool(skip_commit) and self.caps.ratio == 2
        if isinstance(self.compiled, _CompiledCompressPair):
            from cutlass import Int32
            from b12x._lib.compiler import run_compiled
            from b12x._lib.utils.device import current_cuda_stream

            target = self.compiled.no_commit if use_skip_commit else self.compiled.full
            with torch.cuda.device(self.caps.device):
                run_compiled(
                    target,
                    (
                        *binding._pointers,
                        Int32(binding.val_row_stride),
                        Int32(binding.gate_row_stride),
                        current_cuda_stream(),
                    ),
                )
        elif use_skip_commit:
            if not _HAS_CUTE_NO_COMMIT:
                raise RuntimeError("MLA compression skip_commit requires CuTe DSL")
            from cutlass import Int32
            from b12x._lib.compiler import run_compiled
            from b12x._lib.utils.device import current_cuda_stream

            c = self.caps
            compiled_nc = _compile_compress_no_commit(
                c.ratio, c.max_tokens, c.max_requests, c.max_states, c.device.index
            )
            with torch.cuda.device(c.device):
                run_compiled(
                    compiled_nc,
                    (
                        *binding._pointers,
                        Int32(binding.val_row_stride),
                        Int32(binding.gate_row_stride),
                        current_cuda_stream(),
                    ),
                )
        else:
            from ._cute import launch

            launch(binding)
        return binding.out, binding.emitted, binding.emitted_slots


@dataclass(frozen=True)
class Binding:
    _state: _State
    values: torch.Tensor
    gates: torch.Tensor | None
    weight: torch.Tensor
    query_start_loc: torch.Tensor
    positions: torch.Tensor
    state_ids: torch.Tensor
    destination_slots: torch.Tensor
    live_counts: torch.Tensor
    pending_values: torch.Tensor | None
    pending_gates: torch.Tensor | None
    pending_position: torch.Tensor | None
    out: torch.Tensor
    emitted: torch.Tensor
    emitted_slots: torch.Tensor
    _pointers: tuple
    plan: Plan | None
    val_row_stride: int = 512
    gate_row_stride: int = 512


def _need(name, tensor, shape, dtype, device):
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a tensor")
    if (
        tuple(tensor.shape) != shape
        or tensor.dtype != dtype
        or tensor.device != device
        or not tensor.is_contiguous()
    ):
        raise ValueError(f"invalid {name} tensor contract")


def _need_2d_row_strided(name, tensor, shape, dtype, device):
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a tensor")
    rows, cols = shape
    if (
        tuple(tensor.shape) != shape
        or tensor.dtype != dtype
        or tensor.device != device
        or tensor.ndim != 2
        or int(tensor.stride(1)) != 1
        or int(tensor.stride(0)) < 0
        or (rows > 1 and int(tensor.stride(0)) < cols)
        or int(tensor.stride(0)) >= 2**31
    ):
        raise ValueError(f"invalid {name} tensor contract")


def _bind_state(
    state: _State,
    *,
    values,
    gates=None,
    weight,
    query_start_loc,
    positions,
    state_ids,
    destination_slots,
    live_counts,
    out,
    emitted,
    emitted_slots,
    pending_values=None,
    pending_gates=None,
    pending_position=None,
    plan: Plan | None = None,
    skip_commit: bool = False,
):
    c = state.caps
    _need_2d_row_strided(
        "values",
        values,
        (c.max_tokens, 512),
        torch.float32 if c.ratio == 2 else torch.bfloat16,
        c.device,
    )
    _need("weight", weight, (512,), torch.float32, c.device)
    _need(
        "query_start_loc", query_start_loc, (c.max_requests + 1,), torch.int32, c.device
    )
    _need("positions", positions, (c.max_requests,), torch.int64, c.device)
    _need("state_ids", state_ids, (c.max_requests,), torch.int64, c.device)
    _need(
        "destination_slots", destination_slots, (c.max_tokens,), torch.int64, c.device
    )
    _need("live_counts", live_counts, (2,), torch.int32, c.device)
    _need("out", out, (c.max_tokens, 512), torch.bfloat16, c.device)
    _need("emitted", emitted, (c.max_tokens,), torch.bool, c.device)
    _need("emitted_slots", emitted_slots, (c.max_tokens,), torch.int64, c.device)
    if c.ratio == 2:
        _need_2d_row_strided(
            "gates", gates, (c.max_tokens, 512), torch.float32, c.device
        )
        _need(
            "pending_values",
            pending_values,
            (c.max_states, 512),
            torch.float32,
            c.device,
        )
        _need(
            "pending_gates", pending_gates, (c.max_states, 512), torch.float32, c.device
        )
        _need(
            "pending_position", pending_position, (c.max_states,), torch.int64, c.device
        )
    else:
        if any(
            value is not None
            for value in (gates, pending_values, pending_gates, pending_position)
        ):
            raise ValueError("ratio 1 does not consume gates or pending state")
        gates = pending_values = pending_gates = pending_position = None
    mutable = (("out", out), ("emitted", emitted), ("emitted_slots", emitted_slots))
    read_only = (
        ("values", values),
        ("gates", gates if gates is not None else values),
        ("weight", weight),
        ("query_start_loc", query_start_loc),
        ("positions", positions),
        ("state_ids", state_ids),
        ("destination_slots", destination_slots),
        ("live_counts", live_counts),
    )
    if c.ratio == 2:
        pending_entries = (
            ("pending_values", pending_values),
            ("pending_gates", pending_gates),
            ("pending_position", pending_position),
        )
        if skip_commit:
            read_only += pending_entries
        else:
            mutable += pending_entries
    _require_mutation_alias_contract(
        mutable=mutable,
        read_only=read_only,
    )
    if c.ratio == 2 and skip_commit:
        _require_no_shared_storage(
            mutable=mutable,
            pending=pending_entries,
        )
    from ._cute import pointers

    tensors = (
        values,
        gates if gates is not None else values,
        weight,
        query_start_loc,
        positions,
        state_ids,
        destination_slots,
        live_counts,
        pending_values if pending_values is not None else values,
        pending_gates if pending_gates is not None else values,
        pending_position if pending_position is not None else state_ids,
        out,
        emitted,
        emitted_slots,
    )
    val_row_stride = int(values.stride(0)) if c.max_tokens > 1 else 512
    gate_row_stride = (
        int(gates.stride(0))
        if (gates is not None and c.max_tokens > 1)
        else val_row_stride
    )
    return Binding(
        state,
        values,
        gates,
        weight,
        query_start_loc,
        positions,
        state_ids,
        destination_slots,
        live_counts,
        pending_values,
        pending_gates,
        pending_position,
        out,
        emitted,
        emitted_slots,
        pointers(tensors),
        plan,
        val_row_stride,
        gate_row_stride,
    )


def bind(plan: Plan, **kwargs):
    """Bind caller buffers to a prepared MLA compression plan.

    Active request ``state_ids`` in a ratio-2 call must be unique across
    concurrent requests in a batch when committing pending state.
    """
    state = require_prepared(plan, "attention.mla_compress")
    if not isinstance(state, _State):
        raise TypeError("plan does not own MLA compression")
    return state.bind(plan=plan, **kwargs)


def _validate_fake_plan(plan_handle: int, *, expected_ratio: int) -> Plan | None:
    if isinstance(plan_handle, torch.SymInt):
        return None
    plan = plan_from_handle(plan_handle)
    if not isinstance(plan, Plan) or plan.component_id != "attention.mla_compress":
        raise ValueError("MLA compression requires an attention.mla_compress Plan")
    if plan._prepared is not None and plan._prepared.closed:
        raise RuntimeError("MLA compression plan has been closed")
    if plan.query.ratio != expected_ratio:
        raise ValueError(
            f"MLA compression plan ratio {plan.query.ratio} does not match expected ratio {expected_ratio}"
        )
    if plan._device is not None and torch.device(plan._device).type != "cuda":
        raise ValueError("MLA compression requires CUDA")
    return plan


def _check_same_dim(name: str, actual: int, expected: int) -> None:
    if type(actual) is int and type(expected) is int:
        if actual != expected:
            raise ValueError(f"invalid {name} tensor contract")
    else:
        torch._check(actual == expected)


def _check_fake_tensor(
    name: str,
    tensor: torch.Tensor,
    *,
    shape: tuple[int | None, ...],
    dtype: torch.dtype,
    device: torch.device,
    row_strided_2d: bool = False,
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a tensor")
    if tensor.ndim != len(shape) or tensor.dtype != dtype or tensor.device != device:
        raise ValueError(f"invalid {name} tensor contract")
    for dim, expected in zip(tensor.shape, shape, strict=True):
        if expected is None:
            if type(dim) is int:
                if dim <= 0:
                    raise ValueError(f"invalid {name} tensor contract")
            else:
                torch._check(dim >= 1)
        elif type(dim) is int:
            if dim != expected:
                raise ValueError(f"invalid {name} tensor contract")
        else:
            torch._check(dim == expected)
    if row_strided_2d:
        rows = shape[0] if shape[0] is not None else tensor.shape[0]
        cols = shape[1]
        assert cols is not None
        s0, s1 = tensor.stride(0), tensor.stride(1)
        if type(s1) is int:
            if s1 != 1:
                raise ValueError(f"invalid {name} tensor contract")
        else:
            torch._check(s1 == 1)
        if type(s0) is int:
            if s0 < 0 or s0 >= 2**31:
                raise ValueError(f"invalid {name} tensor contract")
            if type(rows) is int:
                if rows > 1 and s0 < cols:
                    raise ValueError(f"invalid {name} tensor contract")
            elif s0 < cols:
                torch._check(rows <= 1)
        else:
            torch._check(s0 >= 0)
            torch._check(s0 < 2**31)
            if type(rows) is int:
                if rows > 1:
                    torch._check(s0 >= cols)
            else:
                torch._check((rows == 1) | (s0 >= cols))
    else:
        if all(type(d) is int for d in tensor.shape) and all(
            type(s) is int for s in tensor.stride()
        ):
            if not tensor.is_contiguous():
                raise ValueError(f"invalid {name} tensor contract")
        else:
            expected_stride: int | None = 1
            for dim, expected_dim, stride in reversed(
                list(zip(tensor.shape, shape, tensor.stride(), strict=True))
            ):
                eff_dim = expected_dim if expected_dim is not None else dim
                if type(eff_dim) is int and eff_dim == 1:
                    continue
                if expected_stride is not None:
                    if type(stride) is int:
                        if type(eff_dim) is int:
                            if stride != expected_stride:
                                raise ValueError(f"invalid {name} tensor contract")
                        elif stride != expected_stride:
                            torch._check(eff_dim == 1)
                    elif type(eff_dim) is int:
                        torch._check(stride == expected_stride)
                    else:
                        torch._check((eff_dim == 1) | (stride == expected_stride))
                expected_stride = (
                    expected_stride * eff_dim
                    if expected_stride is not None and type(eff_dim) is int
                    else None
                )


def _require_no_shared_storage(
    *,
    mutable: tuple[tuple[str, torch.Tensor], ...],
    pending: tuple[tuple[str, torch.Tensor], ...],
) -> None:
    mut_storages = tuple(
        (name, tensor.untyped_storage()._cdata) for name, tensor in mutable
    )
    for p_name, p_tensor in pending:
        p_sid = p_tensor.untyped_storage()._cdata
        for m_name, m_sid in mut_storages:
            if p_sid == m_sid:
                raise ValueError(
                    f"mutable buffer {m_name} must not share storage with "
                    f"read-only pending tensor {p_name}"
                )


def _fake_byte_interval(tensor: torch.Tensor):
    storage_id = tensor.untyped_storage()._cdata
    elem_size = tensor.element_size()
    start = tensor.storage_offset() * elem_size
    max_offset = 0
    for size, stride in zip(tensor.shape, tensor.stride(), strict=True):
        max_offset = max_offset + (size - 1) * stride
    end = start + (max_offset + 1) * elem_size
    return storage_id, start, end


def _check_fake_interval_disjoint(
    left_name: str,
    left_interval: tuple,
    right_name: str,
    right_interval: tuple,
    *,
    both_mutable: bool,
) -> None:
    l_sid, l_start, l_end = left_interval
    r_sid, r_start, r_end = right_interval
    if l_sid != r_sid:
        return
    msg = (
        f"mutable buffers {left_name} and {right_name} must not overlap"
        if both_mutable
        else f"mutable buffer {left_name} must not overlap read-only tensor {right_name}"
    )
    c1 = l_end <= r_start
    c2 = r_end <= l_start
    if (type(c1) is bool and c1) or (type(c2) is bool and c2):
        return
    if type(c1) is bool and type(c2) is bool:
        raise ValueError(msg)
    if type(c1) is bool:
        torch._check(c2)
    elif type(c2) is bool:
        torch._check(c1)
    else:
        torch._check(c1 | c2)


def _require_fake_mutation_alias_contract(
    *,
    mutable: tuple[tuple[str, torch.Tensor], ...],
    read_only: tuple[tuple[str, torch.Tensor], ...],
) -> None:
    mut_intervals = tuple(
        (name, _fake_byte_interval(tensor)) for name, tensor in mutable
    )
    ro_intervals = tuple(
        (name, _fake_byte_interval(tensor)) for name, tensor in read_only
    )
    for index, (left_name, left_interval) in enumerate(mut_intervals):
        for right_name, right_interval in mut_intervals[index + 1 :]:
            _check_fake_interval_disjoint(
                left_name,
                left_interval,
                right_name,
                right_interval,
                both_mutable=True,
            )
        for right_name, right_interval in ro_intervals:
            _check_fake_interval_disjoint(
                left_name,
                left_interval,
                right_name,
                right_interval,
                both_mutable=False,
            )


def _validate_fake_operands(
    plan: Plan | None,
    *,
    ratio: int,
    skip_commit: bool = False,
    values: torch.Tensor,
    weight: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    state_ids: torch.Tensor,
    destination_slots: torch.Tensor,
    live_counts: torch.Tensor,
    out: torch.Tensor,
    emitted: torch.Tensor,
    emitted_slots: torch.Tensor,
    gates: torch.Tensor | None = None,
    pending_values: torch.Tensor | None = None,
    pending_gates: torch.Tensor | None = None,
    pending_position: torch.Tensor | None = None,
) -> None:
    if not isinstance(values, torch.Tensor):
        raise TypeError("values must be a tensor")
    device = values.device
    if device.type not in ("cuda", "meta"):
        raise ValueError(f"MLA compression requires CUDA or Meta, got {device!r}")
    if (
        plan is not None
        and device.type != "meta"
        and plan._device is not None
        and device != torch.device(plan._device)
    ):
        raise ValueError(
            f"MLA compression operands must be on {plan._device}, got {device}"
        )

    max_tokens = plan.query.max_tokens if plan is not None else None
    max_requests = plan.query.max_requests if plan is not None else None
    max_states = plan.query.max_states if plan is not None else None
    _check_fake_tensor(
        "values",
        values,
        shape=(max_tokens, 512),
        dtype=torch.float32 if ratio == 2 else torch.bfloat16,
        device=device,
        row_strided_2d=True,
    )
    _check_fake_tensor(
        "weight", weight, shape=(512,), dtype=torch.float32, device=device
    )
    _check_fake_tensor(
        "query_start_loc",
        query_start_loc,
        shape=(max_requests + 1 if max_requests is not None else None,),
        dtype=torch.int32,
        device=device,
    )
    _check_fake_tensor(
        "positions",
        positions,
        shape=(max_requests,),
        dtype=torch.int64,
        device=device,
    )
    _check_fake_tensor(
        "state_ids",
        state_ids,
        shape=(max_requests,),
        dtype=torch.int64,
        device=device,
    )
    _check_fake_tensor(
        "destination_slots",
        destination_slots,
        shape=(max_tokens,),
        dtype=torch.int64,
        device=device,
    )
    _check_fake_tensor(
        "live_counts", live_counts, shape=(2,), dtype=torch.int32, device=device
    )
    _check_fake_tensor(
        "out", out, shape=(max_tokens, 512), dtype=torch.bfloat16, device=device
    )
    _check_fake_tensor(
        "emitted", emitted, shape=(max_tokens,), dtype=torch.bool, device=device
    )
    _check_fake_tensor(
        "emitted_slots",
        emitted_slots,
        shape=(max_tokens,),
        dtype=torch.int64,
        device=device,
    )
    if plan is None:
        tok_dim = values.shape[0]
        req_dim = positions.shape[0]
        _check_same_dim("query_start_loc", query_start_loc.shape[0], req_dim + 1)
        _check_same_dim("state_ids", state_ids.shape[0], req_dim)
        _check_same_dim("destination_slots", destination_slots.shape[0], tok_dim)
        _check_same_dim("out", out.shape[0], tok_dim)
        _check_same_dim("emitted", emitted.shape[0], tok_dim)
        _check_same_dim("emitted_slots", emitted_slots.shape[0], tok_dim)
    if ratio == 2:
        _check_fake_tensor(
            "gates",
            gates,
            shape=(max_tokens, 512),
            dtype=torch.float32,
            device=device,
            row_strided_2d=True,
        )
        _check_fake_tensor(
            "pending_values",
            pending_values,
            shape=(max_states, 512),
            dtype=torch.float32,
            device=device,
        )
        _check_fake_tensor(
            "pending_gates",
            pending_gates,
            shape=(max_states, 512),
            dtype=torch.float32,
            device=device,
        )
        _check_fake_tensor(
            "pending_position",
            pending_position,
            shape=(max_states,),
            dtype=torch.int64,
            device=device,
        )
        if plan is None:
            _check_same_dim("gates", gates.shape[0], values.shape[0])
            state_dim = pending_values.shape[0]
            _check_same_dim("pending_gates", pending_gates.shape[0], state_dim)
            _check_same_dim("pending_position", pending_position.shape[0], state_dim)

    mutable: tuple[tuple[str, torch.Tensor], ...] = (
        ("out", out),
        ("emitted", emitted),
        ("emitted_slots", emitted_slots),
    )
    read_only: tuple[tuple[str, torch.Tensor], ...] = (
        ("values", values),
        ("weight", weight),
        ("query_start_loc", query_start_loc),
        ("positions", positions),
        ("state_ids", state_ids),
        ("destination_slots", destination_slots),
        ("live_counts", live_counts),
    )
    if ratio == 2:
        assert gates is not None
        assert pending_values is not None
        assert pending_gates is not None
        assert pending_position is not None
        read_only += (("gates", gates),)
        pending_entries = (
            ("pending_values", pending_values),
            ("pending_gates", pending_gates),
            ("pending_position", pending_position),
        )
        if skip_commit:
            read_only += pending_entries
        else:
            mutable += pending_entries
    _require_fake_mutation_alias_contract(mutable=mutable, read_only=read_only)
    if ratio == 2 and skip_commit:
        _require_no_shared_storage(mutable=mutable, pending=pending_entries)


@torch.library.custom_op(
    "b12x::mla_compress_ratio1",
    mutates_args=("out", "emitted", "emitted_slots"),
)
def _run_ratio1(
    plan_handle: int,
    values: torch.Tensor,
    weight: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    state_ids: torch.Tensor,
    destination_slots: torch.Tensor,
    live_counts: torch.Tensor,
    out: torch.Tensor,
    emitted: torch.Tensor,
    emitted_slots: torch.Tensor,
) -> None:
    binding = bind(
        plan_from_handle(plan_handle),
        values=values,
        weight=weight,
        query_start_loc=query_start_loc,
        positions=positions,
        state_ids=state_ids,
        destination_slots=destination_slots,
        live_counts=live_counts,
        out=out,
        emitted=emitted,
        emitted_slots=emitted_slots,
    )
    binding._state.run(binding)


@torch.library.register_fake("b12x::mla_compress_ratio1")
def _run_ratio1_fake(
    plan_handle: int,
    values: torch.Tensor,
    weight: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    state_ids: torch.Tensor,
    destination_slots: torch.Tensor,
    live_counts: torch.Tensor,
    out: torch.Tensor,
    emitted: torch.Tensor,
    emitted_slots: torch.Tensor,
) -> None:
    plan = _validate_fake_plan(plan_handle, expected_ratio=1)
    _validate_fake_operands(
        plan,
        ratio=1,
        values=values,
        weight=weight,
        query_start_loc=query_start_loc,
        positions=positions,
        state_ids=state_ids,
        destination_slots=destination_slots,
        live_counts=live_counts,
        out=out,
        emitted=emitted,
        emitted_slots=emitted_slots,
    )
    return None


@torch.library.custom_op(
    "b12x::mla_compress_ratio2",
    mutates_args=(
        "out",
        "emitted",
        "emitted_slots",
        "pending_values",
        "pending_gates",
        "pending_position",
    ),
)
def _run_ratio2(
    plan_handle: int,
    values: torch.Tensor,
    gates: torch.Tensor,
    weight: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    state_ids: torch.Tensor,
    destination_slots: torch.Tensor,
    live_counts: torch.Tensor,
    pending_values: torch.Tensor,
    pending_gates: torch.Tensor,
    pending_position: torch.Tensor,
    out: torch.Tensor,
    emitted: torch.Tensor,
    emitted_slots: torch.Tensor,
    skip_commit: bool = False,
) -> None:
    if skip_commit:
        raise ValueError(
            "b12x::mla_compress_ratio2 mutates pending state; use "
            "b12x::mla_compress_ratio2_no_commit or mla_compress.run(..., skip_commit=True)"
        )
    binding = bind(
        plan_from_handle(plan_handle),
        values=values,
        gates=gates,
        weight=weight,
        query_start_loc=query_start_loc,
        positions=positions,
        state_ids=state_ids,
        destination_slots=destination_slots,
        live_counts=live_counts,
        pending_values=pending_values,
        pending_gates=pending_gates,
        pending_position=pending_position,
        out=out,
        emitted=emitted,
        emitted_slots=emitted_slots,
        skip_commit=False,
    )
    binding._state.run(binding, skip_commit=False)


@torch.library.register_fake("b12x::mla_compress_ratio2")
def _run_ratio2_fake(
    plan_handle: int,
    values: torch.Tensor,
    gates: torch.Tensor,
    weight: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    state_ids: torch.Tensor,
    destination_slots: torch.Tensor,
    live_counts: torch.Tensor,
    pending_values: torch.Tensor,
    pending_gates: torch.Tensor,
    pending_position: torch.Tensor,
    out: torch.Tensor,
    emitted: torch.Tensor,
    emitted_slots: torch.Tensor,
    skip_commit: bool = False,
) -> None:
    if skip_commit:
        raise ValueError(
            "b12x::mla_compress_ratio2 mutates pending state; use "
            "b12x::mla_compress_ratio2_no_commit or mla_compress.run(..., skip_commit=True)"
        )
    plan = _validate_fake_plan(plan_handle, expected_ratio=2)
    _validate_fake_operands(
        plan,
        ratio=2,
        values=values,
        gates=gates,
        weight=weight,
        query_start_loc=query_start_loc,
        positions=positions,
        state_ids=state_ids,
        destination_slots=destination_slots,
        live_counts=live_counts,
        pending_values=pending_values,
        pending_gates=pending_gates,
        pending_position=pending_position,
        out=out,
        emitted=emitted,
        emitted_slots=emitted_slots,
    )
    return None


@torch.library.custom_op(
    "b12x::mla_compress_ratio2_no_commit",
    mutates_args=("out", "emitted", "emitted_slots"),
)
def _run_ratio2_no_commit(
    plan_handle: int,
    values: torch.Tensor,
    gates: torch.Tensor,
    weight: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    state_ids: torch.Tensor,
    destination_slots: torch.Tensor,
    live_counts: torch.Tensor,
    pending_values: torch.Tensor,
    pending_gates: torch.Tensor,
    pending_position: torch.Tensor,
    out: torch.Tensor,
    emitted: torch.Tensor,
    emitted_slots: torch.Tensor,
) -> None:
    binding = bind(
        plan_from_handle(plan_handle),
        values=values,
        gates=gates,
        weight=weight,
        query_start_loc=query_start_loc,
        positions=positions,
        state_ids=state_ids,
        destination_slots=destination_slots,
        live_counts=live_counts,
        pending_values=pending_values,
        pending_gates=pending_gates,
        pending_position=pending_position,
        out=out,
        emitted=emitted,
        emitted_slots=emitted_slots,
        skip_commit=True,
    )
    binding._state.run(binding, skip_commit=True)


@torch.library.register_fake("b12x::mla_compress_ratio2_no_commit")
def _run_ratio2_no_commit_fake(
    plan_handle: int,
    values: torch.Tensor,
    gates: torch.Tensor,
    weight: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    state_ids: torch.Tensor,
    destination_slots: torch.Tensor,
    live_counts: torch.Tensor,
    pending_values: torch.Tensor,
    pending_gates: torch.Tensor,
    pending_position: torch.Tensor,
    out: torch.Tensor,
    emitted: torch.Tensor,
    emitted_slots: torch.Tensor,
) -> None:
    plan = _validate_fake_plan(plan_handle, expected_ratio=2)
    _validate_fake_operands(
        plan,
        ratio=2,
        skip_commit=True,
        values=values,
        gates=gates,
        weight=weight,
        query_start_loc=query_start_loc,
        positions=positions,
        state_ids=state_ids,
        destination_slots=destination_slots,
        live_counts=live_counts,
        pending_values=pending_values,
        pending_gates=pending_gates,
        pending_position=pending_position,
        out=out,
        emitted=emitted,
        emitted_slots=emitted_slots,
    )
    return None


def run(binding: Binding, *, skip_commit: bool = False):
    """Execute a prepared MLA compression binding.

    When ``skip_commit=True`` on a ratio-2 binding, pending state tensors are
    dispatched through ``b12x::mla_compress_ratio2_no_commit`` so they are
    read-only and are not marked mutated by the operator. Their autograd
    version counters are not incremented provided they do not share a PyTorch
    version counter with a mutable output tensor (for example after
    ``Tensor.set_()`` storage rebinding). Active request ``state_ids`` must be
    unique across concurrent requests when committing pending state.
    """
    if not isinstance(binding, Binding):
        raise TypeError("run requires an MLA compression Binding")
    plan = binding.plan
    if plan is None:
        raise TypeError("public MLA compression run requires a prepared Plan")
    # Validate the plan inside the opaque operator; its private members must
    # never be inspected by Dynamo while tracing this Python facade.
    if binding.gates is None:
        if skip_commit:
            raise ValueError("MLA compression skip_commit requires ratio=2")
        _run_ratio1(
            plan.handle,
            binding.values,
            binding.weight,
            binding.query_start_loc,
            binding.positions,
            binding.state_ids,
            binding.destination_slots,
            binding.live_counts,
            binding.out,
            binding.emitted,
            binding.emitted_slots,
        )
    else:
        if (
            binding.gates is None
            or binding.pending_values is None
            or binding.pending_gates is None
            or binding.pending_position is None
        ):
            raise ValueError(
                "ratio 2 MLA compression binding requires gate and pending-state tensors"
            )
        if bool(skip_commit):
            _run_ratio2_no_commit(
                plan.handle,
                binding.values,
                binding.gates,
                binding.weight,
                binding.query_start_loc,
                binding.positions,
                binding.state_ids,
                binding.destination_slots,
                binding.live_counts,
                binding.pending_values,
                binding.pending_gates,
                binding.pending_position,
                binding.out,
                binding.emitted,
                binding.emitted_slots,
            )
        else:
            _run_ratio2(
                plan.handle,
                binding.values,
                binding.gates,
                binding.weight,
                binding.query_start_loc,
                binding.positions,
                binding.state_ids,
                binding.destination_slots,
                binding.live_counts,
                binding.pending_values,
                binding.pending_gates,
                binding.pending_position,
                binding.out,
                binding.emitted,
                binding.emitted_slots,
                skip_commit=False,
            )
    return binding.out, binding.emitted, binding.emitted_slots
