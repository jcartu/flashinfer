"""Allocation-free logical-to-physical V4.1 indexed-cache mapping."""

from __future__ import annotations

from typing import Tuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compiler import KernelCompileSpec, launch
from b12x._lib.intrinsics.memory import get_ptr_as_int64
from b12x._lib.utils.device import current_cuda_stream


def _pow2_shift(value: int) -> int:
    v = int(value)
    if v > 0 and (v & (v - 1)) == 0:
        return v.bit_length() - 1
    return -1


@dsl_user_op
def _ld_global_v4_i32(
    base_ptr: Int64, *, loc=None, ip=None
) -> Tuple[Int32, Int32, Int32, Int32]:
    """Coherent 128-bit (4 x int32) global load."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.s32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Int32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), result, [2], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), result, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _st_global_v4_i32(
    base_ptr: Int64,
    v0: Int32,
    v1: Int32,
    v2: Int32,
    v3: Int32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Coherent 128-bit (4 x int32) global store."""
    llvm.inline_asm(
        None,
        [
            Int64(base_ptr).ir_value(loc=loc, ip=ip),
            Int32(v0).ir_value(loc=loc, ip=ip),
            Int32(v1).ir_value(loc=loc, ip=ip),
            Int32(v2).ir_value(loc=loc, ip=ip),
            Int32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.s32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class _FastMapIndexedPagesKernel:
    """2D-grid (row, col_vec), power-of-2 page shift, and int4 (LDG.128/STG.128) mapper.

    Eliminates all 3x 64-bit software divides (``linear // width``, ``logical // page_size``,
    ``logical % page_size``) and amortizes ``lengths[row]`` and ``request_ids[row]`` across
    4 consecutive columns per thread.
    """

    def __init__(self, page_shift: int = -1):
        self.page_shift = int(page_shift)

    @cute.jit
    def _map_one(
        self,
        logical_i32: Int32,
        column: Int64,
        row_len: Int64,
        row_ok: cutlass.Boolean,
        row_table_base: Int64,
        table_width: Int64,
        page_table: cute.Tensor,
        page_size: Int64,
        num_pages: Int64,
    ) -> Int32:
        physical = Int32(-1)
        logical = Int64(logical_i32)
        if (column < row_len) & (logical >= Int64(0)) & row_ok:
            if cutlass.const_expr(self.page_shift >= 0):
                page = logical >> Int64(self.page_shift)
                rem = logical & Int64((1 << self.page_shift) - 1)
            else:
                page = logical // page_size
                rem = logical - page * page_size
            if page < table_width:
                pid = Int64(page_table[row_table_base + page])
                if (pid >= Int64(0)) & (pid < num_pages):
                    if cutlass.const_expr(self.page_shift >= 0):
                        slot = (pid << Int64(self.page_shift)) | rem
                    else:
                        slot = pid * page_size + rem
                    if slot <= Int64(2147483647):
                        physical = Int32(slot)
        return physical

    @cute.kernel
    def kernel(
        self,
        indices: cute.Tensor,
        lengths: cute.Tensor,
        page_table: cute.Tensor,
        request_ids: cute.Tensor,
        output: cute.Tensor,
        rows: Int32,
        width: Int32,
        table_rows: Int32,
        table_width: Int32,
        table_stride: Int64,
        page_size: Int64,
        num_pages: Int64,
        use_request_ids: Int32,
    ):
        bx, by, _ = cute.arch.block_idx()
        tx, _, _ = cute.arch.thread_idx()
        row = Int64(bx)
        col0 = (Int64(by) * Int64(128) + Int64(tx)) << Int64(2)
        width64 = Int64(width)
        if (row < Int64(rows)) & (col0 < width64):
            row_len = Int64(lengths[row])
            table_row = row
            if use_request_ids != Int32(0):
                table_row = Int64(request_ids[row])
            row_ok = (table_row >= Int64(0)) & (table_row < Int64(table_rows))
            row_table_base = table_row * table_stride
            table_width64 = Int64(table_width)
            base_idx = row * width64 + col0
            in_ptr = get_ptr_as_int64(indices, base_idx)
            out_ptr = get_ptr_as_int64(output, base_idx)
            can_vec4 = (
                (col0 + Int64(3) < width64)
                & ((in_ptr & Int64(15)) == Int64(0))
                & ((out_ptr & Int64(15)) == Int64(0))
            )
            if can_vec4:
                if (col0 >= row_len) | (not row_ok):
                    _st_global_v4_i32(
                        out_ptr, Int32(-1), Int32(-1), Int32(-1), Int32(-1)
                    )
                else:
                    l0, l1, l2, l3 = _ld_global_v4_i32(in_ptr)
                    p0 = self._map_one(
                        l0,
                        col0,
                        row_len,
                        row_ok,
                        row_table_base,
                        table_width64,
                        page_table,
                        page_size,
                        num_pages,
                    )
                    p1 = self._map_one(
                        l1,
                        col0 + Int64(1),
                        row_len,
                        row_ok,
                        row_table_base,
                        table_width64,
                        page_table,
                        page_size,
                        num_pages,
                    )
                    p2 = self._map_one(
                        l2,
                        col0 + Int64(2),
                        row_len,
                        row_ok,
                        row_table_base,
                        table_width64,
                        page_table,
                        page_size,
                        num_pages,
                    )
                    p3 = self._map_one(
                        l3,
                        col0 + Int64(3),
                        row_len,
                        row_ok,
                        row_table_base,
                        table_width64,
                        page_table,
                        page_size,
                        num_pages,
                    )
                    _st_global_v4_i32(out_ptr, p0, p1, p2, p3)
            else:
                for k in cutlass.range_constexpr(4):
                    col = col0 + Int64(k)
                    if col < width64:
                        output[base_idx + Int64(k)] = self._map_one(
                            indices[base_idx + Int64(k)],
                            col,
                            row_len,
                            row_ok,
                            row_table_base,
                            table_width64,
                            page_table,
                            page_size,
                            num_pages,
                        )

    @cute.jit
    def __call__(
        self,
        indices: cute.Tensor,
        lengths: cute.Tensor,
        page_table: cute.Tensor,
        request_ids: cute.Tensor,
        output: cute.Tensor,
        rows: Int32,
        width: Int32,
        table_rows: Int32,
        table_width: Int32,
        table_stride: Int64,
        page_size: Int64,
        num_pages: Int64,
        use_request_ids: Int32,
        stream: cuda.CUstream,
    ):
        width_vecs = (Int64(width) + Int64(3)) >> Int64(2)
        grid_y = (width_vecs + Int64(127)) >> Int64(7)
        self.kernel(
            indices,
            lengths,
            page_table,
            request_ids,
            output,
            rows,
            width,
            table_rows,
            table_width,
            table_stride,
            page_size,
            num_pages,
            use_request_ids,
        ).launch(
            grid=(Int64(rows), grid_y, 1),
            block=(128, 1, 1),
            stream=stream,
        )


def _map_indexed_pages_args(
    indices: torch.Tensor,
    lengths: torch.Tensor,
    page_table: torch.Tensor,
    storage: torch.Tensor,
    *,
    page_size: int,
    num_pages: int,
    request_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, tuple[object, ...]]:
    rows, width = map(int, indices.shape)
    if storage.numel() < rows * width:
        raise ValueError("prepared indexed mapping storage is too small")
    if page_table.ndim != 2 or page_table.dtype != torch.int32:
        raise ValueError(
            f"page_table must be rank-2 int32, got shape={tuple(page_table.shape)} dtype={page_table.dtype}"
        )
    if request_ids is not None:
        if request_ids.shape != (rows,):
            raise ValueError(
                f"request_ids must have shape ({rows},), got {tuple(request_ids.shape)}"
            )
        if request_ids.dtype != torch.int32:
            raise TypeError(
                f"request_ids must have dtype torch.int32, got {request_ids.dtype}"
            )
        if not request_ids.is_contiguous():
            raise ValueError("request_ids must be contiguous")
        if request_ids.device != indices.device:
            raise ValueError("request_ids must be on the same device as indices")
        request_ids_tensor = request_ids
        use_request_ids = Int32(1)
    else:
        if int(page_table.shape[0]) != rows:
            raise ValueError(
                f"page_table rows {int(page_table.shape[0])} do not match indices rows {rows}"
            )
        request_ids_tensor = lengths
        use_request_ids = Int32(0)

    output = storage.as_strided((rows, width), (width, 1))
    if page_table.stride(0) == 0 and (
        page_table.stride(1) == 1 or page_table.shape[1] <= 1
    ):
        span = int(page_table.shape[1]) if page_table.shape[0] > 0 else 0
        table_flat = page_table.as_strided((span,), (1,))
    elif page_table.is_contiguous():
        table_flat = page_table.view(-1)
    elif page_table.stride(1) == 1 and page_table.stride(0) >= page_table.shape[1]:
        span = (
            (int(page_table.shape[0]) - 1) * int(page_table.stride(0))
            + int(page_table.shape[1])
            if page_table.shape[0] > 0 and page_table.shape[1] > 0
            else 0
        )
        table_flat = page_table.as_strided((span,), (1,))
    else:
        raise ValueError("page_table must be contiguous or have unit inner stride")

    def tensor_arg(tensor: torch.Tensor):
        if hasattr(tensor, "fake_mode"):
            from cutlass.cute.runtime import make_fake_tensor

            return make_fake_tensor(
                Int32,
                (cute.sym_int(32),),
                (1,),
                assumed_align=4,
            )
        return from_dlpack(tensor, assumed_align=4).mark_layout_dynamic(leading_dim=0)

    tensors = (
        indices.view(-1),
        lengths,
        table_flat,
        request_ids_tensor,
        output.view(-1),
    )
    args = tuple(tensor_arg(tensor) for tensor in tensors) + (
        Int32(rows),
        Int32(width),
        Int32(page_table.shape[0]),
        Int32(page_table.shape[1]),
        Int64(page_table.stride(0)),
        Int64(page_size),
        Int64(num_pages),
        use_request_ids,
        current_cuda_stream(),
    )
    return output, args


def map_indexed_pages(
    indices: torch.Tensor,
    lengths: torch.Tensor,
    page_table: torch.Tensor,
    storage: torch.Tensor,
    *,
    page_size: int,
    num_pages: int,
    request_ids: torch.Tensor | None = None,
    launcher: object | None = None,
) -> torch.Tensor:
    """Map logical indexed slots into prepared storage; invalid entries are -1."""
    output, args = _map_indexed_pages_args(
        indices,
        lengths,
        page_table,
        storage,
        page_size=page_size,
        num_pages=num_pages,
        request_ids=request_ids,
    )
    if output.numel() == 0:
        return output
    if launcher is None:
        page_shift = _pow2_shift(page_size)
        spec = KernelCompileSpec.from_key(
            "attention.compressed_sparse_mla.map_indexed_pages",
            3,
            (1, page_shift),
        )
        launch(
            _FastMapIndexedPagesKernel(page_shift=page_shift),
            compile_args=args,
            runtime_args=args,
            compile_spec=spec,
        )
    else:
        from b12x._lib.compiler import run_compiled

        run_compiled(launcher, args)
    return output
