"""CPU contract tests for int64 address widening in SM12x Q0 route Triton kernels."""

from __future__ import annotations

import ast
import pathlib

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_FP8_ROUTE_PATH = (
    _ROOT
    / "flashinfer"
    / "fused_moe"
    / "cute_dsl"
    / "blackwell_sm12x"
    / "moe_fp8_q0_route_triton.py"
)
_MXFP8_ROUTE_PATH = (
    _ROOT
    / "flashinfer"
    / "fused_moe"
    / "cute_dsl"
    / "blackwell_sm12x"
    / "moe_mxfp8_q0_route_triton.py"
)


def _find_func(path: pathlib.Path, name: str) -> ast.FunctionDef:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"Function {name!r} not found in {path}")


def _collect_int64_vars(func: ast.FunctionDef) -> set[str]:
    widened: set[str] = set()
    assigns: list[tuple[str, ast.AST]] = []
    for node in ast.walk(func):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            assigns.append((node.targets[0].id, node.value))
    changed = True
    while changed:
        changed = False
        for target, value in assigns:
            if target in widened:
                continue
            rhs = ast.unparse(value)
            if ".to(tl.int64)" in rhs or (
                isinstance(value, ast.BinOp) and bool(_names_in(value) & widened)
            ):
                widened.add(target)
                changed = True
    return widened


def _names_in(expr: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(expr) if isinstance(n, ast.Name)}


def _ptr_accesses(func: ast.FunctionDef) -> list[tuple[str, ast.AST]]:
    accesses: list[tuple[str, ast.AST]] = []
    for node in ast.walk(func):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "tl"
            and node.func.attr in ("load", "store")
            and node.args
        ):
            accesses.append((node.func.attr, node.args[0]))
    return accesses


def test_sm12x_q0_route_direct_kernels_widen_indices_to_int64() -> None:
    """Direct Q0 route kernels must widen row/column/scale indices to tl.int64 and use them in pointer math."""
    fp8_fn = _find_func(_FP8_ROUTE_PATH, "_fp8_q0_route_direct_kernel")
    fp8_widened = _collect_int64_vars(fp8_fn)
    assert {
        "token_idx",
        "cols64",
        "scale_blocks64",
        "pair_idx",
        "routed_row",
        "scale_row",
    }.issubset(fp8_widened)

    fp8_accesses = _ptr_accesses(fp8_fn)
    seen_fp8_ptrs: set[str] = set()
    for _op, ptr_expr in fp8_accesses:
        names = _names_in(ptr_expr)
        if "x" in names:
            seen_fp8_ptrs.add("x")
            assert {"token_idx", "cols64"}.issubset(names)
            assert "cols" not in names
        elif "q_out" in names:
            seen_fp8_ptrs.add("q_out")
            assert {"routed_row", "cols64"}.issubset(names)
            assert "cols" not in names
        elif "scale_out" in names:
            seen_fp8_ptrs.add("scale_out")
            assert {"scale_blocks64", "scale_row"}.issubset(names)
            assert "scale_blocks" not in names
        elif "dst_rows" in names:
            seen_fp8_ptrs.add("dst_rows")
            assert "pair_idx" in names
        elif "scale_dst_rows" in names:
            seen_fp8_ptrs.add("scale_dst_rows")
            assert "pair_idx" in names
    assert seen_fp8_ptrs == {
        "x",
        "q_out",
        "scale_out",
        "dst_rows",
        "scale_dst_rows",
    }

    mxfp8_fn = _find_func(_MXFP8_ROUTE_PATH, "_mxfp8_q0_route_direct_kernel")
    mxfp8_widened = _collect_int64_vars(mxfp8_fn)
    assert {
        "token_idx",
        "cols64",
        "scale_block0",
        "scale_block1",
        "pair_idx",
        "routed_row",
        "scale_row",
    }.issubset(mxfp8_widened)

    mxfp8_accesses = _ptr_accesses(mxfp8_fn)
    seen_mxfp8_ptrs: set[str] = set()
    for _op, ptr_expr in mxfp8_accesses:
        names = _names_in(ptr_expr)
        if "x" in names:
            seen_mxfp8_ptrs.add("x")
            assert {"token_idx", "cols64"}.issubset(names)
            assert "cols" not in names
        elif "q_out" in names:
            seen_mxfp8_ptrs.add("q_out")
            assert {"routed_row", "cols64"}.issubset(names)
            assert "cols" not in names
        elif "scale_out" in names:
            seen_mxfp8_ptrs.add("scale_out")
            assert "scale_row" in names
            assert ("scale_block0" in names) or ("scale_block1" in names)
        elif "dst_rows" in names:
            seen_mxfp8_ptrs.add("dst_rows")
            assert "pair_idx" in names
        elif "scale_dst_rows" in names:
            seen_mxfp8_ptrs.add("scale_dst_rows")
            assert "pair_idx" in names
    assert seen_mxfp8_ptrs == {
        "x",
        "q_out",
        "scale_out",
        "dst_rows",
        "scale_dst_rows",
    }
