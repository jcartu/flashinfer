"""Addressing, layout and padding contracts for pooled sparse MLA selection."""

import re

import pytest
import torch
import triton

from b12x.attention.sparse_mla.pooled_selection import (
    _expand_pooled_topk_to_physical_slots_kernel,
    _validate_pooled_selection_args,
    expand_pooled_topk_to_physical_slots,
    plan_pooled_selection,
)
from b12x.preparation import PreparationSession, PreparedCall

from ..conftest import require_b12x


_GEOMETRY = dict(pool_size=4, block_size=8, block_stride_rows=16, num_cache_blocks=8)
_CUDA_ERROR = "^pooled selection requires CUDA tensors$"


def _buffers(rows=2, device="cpu"):
    return dict(
        pool_indices=torch.empty((rows, 2), dtype=torch.int32, device=device),
        last_token_positions=torch.empty(rows, dtype=torch.int64, device=device),
        request_ids=torch.empty(rows, dtype=torch.int32, device=device),
        block_table=torch.empty((2, 3), dtype=torch.int32, device=device),
        output=torch.empty((rows, 11), dtype=torch.int32, device=device),
        active_counts=torch.empty(rows, dtype=torch.int32, device=device),
    )


@pytest.mark.parametrize(
    "name",
    [
        "pool_indices",
        "last_token_positions",
        "request_ids",
        "block_table",
        "output",
        "active_counts",
    ],
)
def test_rejects_non_unit_inner_stride(name):
    args = _buffers()
    tensor = args[name]
    args[name] = torch.empty((*tensor.shape, 2), dtype=tensor.dtype)[..., 0]
    reason = "unit inner stride" if name == "block_table" else "contiguous"
    with pytest.raises(ValueError, match=reason):
        expand_pooled_topk_to_physical_slots(**args, **_GEOMETRY)


def test_rejects_broadcast_counts():
    args = _buffers()
    args["active_counts"] = torch.empty(1, dtype=torch.int32).expand(2)
    with pytest.raises(ValueError, match="active_counts.*contiguous"):
        expand_pooled_topk_to_physical_slots(**args, **_GEOMETRY)


@pytest.mark.parametrize("name", _GEOMETRY)
@pytest.mark.parametrize("value", [True, 4.0])
def test_rejects_non_integer_geometry(name, value):
    with pytest.raises(ValueError, match="integers"):
        expand_pooled_topk_to_physical_slots(**_buffers(), **{**_GEOMETRY, name: value})


@pytest.mark.parametrize("stride", [True, 1.0])
def test_plan_rejects_non_integer_block_stride(stride):
    with pytest.raises(ValueError, match="block geometry"):
        plan_pooled_selection(
            device="cuda:0",
            max_rows=2,
            page_size=1,
            max_page_table_width=3,
            num_cache_blocks=8,
            block_stride_rows=stride,
        )


@pytest.mark.parametrize("destination", ["output", "active_counts"])
@pytest.mark.parametrize(
    "source", ["pool_indices", "last_token_positions", "request_ids", "block_table"]
)
def test_rejects_output_overlapping_last_four_input_bytes(destination, source):
    args = _buffers()
    src, dst = args[source], args[destination]
    words = src.nbytes // 4
    arena = torch.empty(words + dst.numel() - 1, dtype=torch.int32)
    args[source] = arena[:words].view(src.dtype).view_as(src)
    args[destination] = arena[words - 1 :].view_as(dst)
    with pytest.raises(ValueError, match=f"overlap {source}"):
        expand_pooled_topk_to_physical_slots(**args, **_GEOMETRY)


def test_rejects_overlapping_outputs():
    args = _buffers()
    args["active_counts"] = args["output"][1, :2]
    with pytest.raises(ValueError, match="output and active_counts must not overlap"):
        expand_pooled_topk_to_physical_slots(**args, **_GEOMETRY)


def test_adjacent_outputs_fit_in_padded_table_until_a_write_crosses_rows():
    args = _buffers()
    arena = torch.empty(30, dtype=torch.int32)
    args["block_table"] = arena.as_strided((2, 3), (27, 1))
    args["output"] = arena[3:25].view(2, 11)
    args["active_counts"] = arena[25:27]
    with pytest.raises(ValueError, match=_CUDA_ERROR):
        expand_pooled_topk_to_physical_slots(**args, **_GEOMETRY)
    args["active_counts"] = arena[26:28]
    with pytest.raises(ValueError, match="overlap block_table"):
        expand_pooled_topk_to_physical_slots(**args, **_GEOMETRY)
    args["output"] = torch.empty_like(args["output"])
    args["active_counts"] = arena[2:4]
    for table in (args["block_table"], arena[:3].expand(2, -1)):
        args["block_table"] = table
        with pytest.raises(ValueError, match="overlap block_table"):
            expand_pooled_topk_to_physical_slots(**args, **_GEOMETRY)


@pytest.mark.parametrize("rows", [0, 2])
def test_cpu_requires_cuda_even_with_empty_rows_or_broadcast_table(rows):
    args = _buffers(rows)
    args["block_table"] = args["block_table"][:1].expand(2, -1)
    with pytest.raises(ValueError, match=_CUDA_ERROR):
        expand_pooled_topk_to_physical_slots(**args, **_GEOMETRY)


def test_meta_row_grid_boundary():
    rows = 2**31 - 1
    assert _validate_pooled_selection_args(**_buffers(rows, "meta"), **_GEOMETRY) == (
        rows,
        2,
        11,
    )
    with pytest.raises(ValueError, match="int32 launch grid"):
        _validate_pooled_selection_args(**_buffers(rows + 1, "meta"), **_GEOMETRY)


def test_fake_cuda_validation_does_not_require_storage(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

    def fail(tensor):
        pytest.fail("read a fake data pointer")

    monkeypatch.setattr(FakeTensor, "data_ptr", fail)
    with FakeTensorMode():
        args = _buffers(device="cuda:0")
        assert _validate_pooled_selection_args(**args, **_GEOMETRY) == (2, 2, 11)


def test_sm120_ttir_uses_wide_row_offsets_with_i32_strides():
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    signature = dict(
        pool_indices="*i32",
        last_token_positions="*i64",
        request_ids="*i32",
        block_table="*i32",
        output="*i32",
        active_counts="*i32",
        pool_stride="i32",
        block_table_stride="i32",
        output_stride="i32",
        num_requests="i32",
        max_num_blocks="i32",
        num_cache_blocks="i32",
    )
    source = ASTSource(
        fn=_expand_pooled_topk_to_physical_slots_kernel,
        signature=signature,
        constexprs=dict(
            HISTORY_TOKENS=2048,
            OUTPUT_WIDTH=2051,
            POOL_SIZE=4,
            BLOCK_SIZE=64,
            BLOCK_STRIDE_ROWS=64,
            BLOCK_COLS=128,
        ),
    )
    ttir = triton.compile(source, target=GPUTarget("cuda", 120, 32)).asm["ttir"]
    params = re.findall(r"(%\w+): (?:!tt\.ptr|i32)", ttir)
    args = dict(zip(signature, params, strict=True))

    def result(pattern):
        match = re.search(rf"(%\w+) = {pattern}", ttir)
        assert match, pattern
        return match[1]

    pid = result(r"tt.get_program_id x")
    row = result(rf"arith.ext[su]i {pid} : i32 to i64")
    for base, stride in (("pool_indices", "pool_stride"), ("output", "output_stride")):
        wide = result(rf"arith.extsi {args[stride]} : i32 to i64")
        offset = result(rf"arith.muli (?:{row}, {wide}|{wide}, {row})\b.* : i64")
        assert re.search(rf"tt.addptr {args[base]}, {offset} : !tt.ptr<i32>, i64", ttir)
    bt_wide = result(rf"arith.extsi {args['block_table_stride']} : i32 to i64")
    assert re.search(rf"arith.muli .*?{bt_wide}.* : i64", ttir)
    assert re.search(rf"tt.addptr {args['block_table']}, .* : !tt.ptr<i32>, i64", ttir)


def _mixed_rows(device):
    requests = torch.tensor(
        [0, -1, -7, 2, 102, 0, 1, 0, 1], dtype=torch.int32, device=device
    )
    positions = torch.tensor(
        [9, 9, 9, 9, 9, -1, -2, -100, 8], dtype=torch.int64, device=device
    )
    rows = requests.numel()
    pools = torch.tensor([[1, 0]], dtype=torch.int32, device=device).repeat(rows, 1)
    # Guard rows contain valid page IDs so an unmasked read gives a wrong slot.
    table = torch.full((110, 5), 7, dtype=torch.int32, device=device)[7:9, :3]
    table.copy_(torch.tensor([[3, 1, 4], [5, 2, 6]], dtype=torch.int32, device=device))
    output = torch.full((rows, 11), 37, dtype=torch.int32, device=device)
    counts = torch.full_like(requests, 37)
    return pools, positions, requests, table, output, counts


def _assert_mixed_rows(output, counts):
    expected = torch.full_like(output, -1, device="cpu")
    expected[0, :10] = torch.tensor([52, 53, 54, 55, 48, 49, 50, 51, 16, 17])
    expected[-1, :9] = torch.tensor([84, 85, 86, 87, 80, 81, 82, 83, 32])
    assert torch.equal(output.cpu(), expected)
    assert counts.cpu().tolist() == [10, 0, 0, 0, 0, 0, 0, 0, 9]


def test_interpreted_kernel_masks_invalid_rows():
    from triton.runtime.interpreter import InterpretedFunction

    args = _mixed_rows("cpu")
    pools, _, _, table, output, counts = args
    kernel = InterpretedFunction(_expand_pooled_topk_to_physical_slots_kernel.fn)
    kernel[(pools.shape[0], 1)](
        *args,
        pools.stride(0),
        table.stride(0),
        output.stride(0),
        table.shape[0],
        table.shape[1],
        8,
        HISTORY_TOKENS=8,
        OUTPUT_WIDTH=11,
        POOL_SIZE=4,
        BLOCK_SIZE=8,
        BLOCK_STRIDE_ROWS=16,
        BLOCK_COLS=128,
    )
    _assert_mixed_rows(output, counts)


@pytest.fixture(params=["eager", "planned"])
def cuda_selection(request):
    device = require_b12x()
    args = _mixed_rows(device)
    if request.param == "eager":
        yield args, None
        return
    plan = plan_pooled_selection(
        device=device,
        max_rows=args[0].shape[0],
        page_size=8,
        max_page_table_width=3,
        num_cache_blocks=8,
        pool_size=4,
        pool_topk=2,
        block_stride_rows=16,
    )
    job = plan.request(
        name="pooled selection",
        prepare_call=lambda state: PreparedCall(
            run=lambda: state.run(*args, **_GEOMETRY)
        ),
    )
    with PreparationSession(
        device=device, autotune=False, prime=False, compile_workers=0
    ) as session:
        with session.prepare((job,)):
            yield args, plan


@torch.inference_mode()
def test_cuda_invalid_rows_and_padded_table(cuda_selection):
    args, plan = cuda_selection
    expand_pooled_topk_to_physical_slots(*args, **_GEOMETRY, plan=plan)
    torch.cuda.synchronize(args[0].device)
    _assert_mixed_rows(*args[-2:])


@torch.inference_mode()
def test_cuda_rejects_unsafe_outputs_before_writing(cuda_selection):
    args, plan = cuda_selection
    *inputs, output, counts = args
    n, rows = output.numel(), counts.numel()
    sentinel = 0x5A5A5A5A
    arena = torch.full(
        (2 * (n + rows),), sentinel, dtype=torch.int32, device=output.device
    )
    dense = arena[:n].view_as(output)
    for slots, active, reason in (
        (dense, arena[1 : 1 + rows], "overlap"),
        (arena[: 2 * n : 2].view_as(output), arena[-rows:], "contiguous"),
        (dense, arena[2 * n :: 2], "contiguous"),
    ):
        with pytest.raises(ValueError, match=reason):
            expand_pooled_topk_to_physical_slots(
                *inputs, slots, active, **_GEOMETRY, plan=plan
            )
        if plan is not None:
            with pytest.raises(ValueError, match=reason):
                plan.prepared.state.run(*inputs, slots, active, **_GEOMETRY)
    assert torch.all(arena == sentinel).item()
