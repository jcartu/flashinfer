"""CPU AST contract tests for SM12x MoE FC2 scatter epilogue row predication."""

from __future__ import annotations

import ast
import pathlib

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SM12X_DIR = _ROOT / "flashinfer" / "fused_moe" / "cute_dsl" / "blackwell_sm12x"
_EPILOGUE_PATH = _SM12X_DIR / "_moe_utils" / "moe_epilogue.py"
_FC2_FINALIZE_PATHS = (
    _SM12X_DIR / "moe_fp8_fc2_finalize.py",
    _SM12X_DIR / "moe_mxfp8_mxfp4_fc2_finalize.py",
)


def _find_func(tree: ast.Module, name: str) -> ast.FunctionDef:
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"Function {name!r} not found in {_EPILOGUE_PATH}")


def _check_true_branch_dominance(
    stmts: list[ast.stmt],
    guard_expr: str,
    target_names: set[str],
    *,
    under_guard: bool = False,
) -> int:
    """Walk statements tracking dominance strictly through `If.body` (never `orelse`)."""
    hits = 0
    for stmt in stmts:
        if isinstance(stmt, ast.If):
            is_guard = ast.unparse(stmt.test) == guard_expr
            hits += _check_true_branch_dominance(
                stmt.body, guard_expr, target_names, under_guard=under_guard or is_guard
            )
            # `orelse` is NOT dominated by the true branch of `guard_expr`.
            hits += _check_true_branch_dominance(
                stmt.orelse, guard_expr, target_names, under_guard=under_guard
            )
        elif isinstance(stmt, (ast.For, ast.While, ast.With)):
            hits += _check_true_branch_dominance(
                stmt.body, guard_expr, target_names, under_guard=under_guard
            )
            if hasattr(stmt, "orelse"):
                hits += _check_true_branch_dominance(
                    stmt.orelse, guard_expr, target_names, under_guard=under_guard
                )
        else:
            for node in ast.walk(stmt):
                if isinstance(node, ast.Name) and node.id in target_names:
                    assert under_guard, (
                        f"Access to {node.id!r} at line {stmt.lineno} is not dominated by `if {guard_expr}:`"
                    )
                    hits += 1
    return hits


def test_sm12x_moe_scatter_predicates_padded_rows() -> None:
    """Verify stage_scatter_meta and smem_to_gmem_scatter strictly guard padded rows on < m_valid."""
    tree = ast.parse(
        _EPILOGUE_PATH.read_text(encoding="utf-8"), filename=str(_EPILOGUE_PATH)
    )

    stage_fn = _find_func(tree, "stage_scatter_meta")
    stage_hits = _check_true_branch_dominance(
        stage_fn.body, "slot < m_valid", {"sTok", "sWt", "gTok", "gWt"}
    )
    assert stage_hits == 4
    stage_src = ast.unparse(stage_fn)
    assert "safe =" not in stage_src and "keep =" not in stage_src

    scatter_fn = _find_func(tree, "smem_to_gmem_scatter")
    scatter_hits = _check_true_branch_dominance(
        scatter_fn.body, "local < m_valid", {"sTok", "sWt", "emit_scatter"}
    )
    assert scatter_hits >= 3

    # store_wg_scatter must have no early returns and keep exact barrier/stage/scatter/arrive ordering.
    store_fn = _find_func(tree, "store_wg_scatter")
    assert not any(isinstance(n, ast.Return) for n in ast.walk(store_fn))
    direct_calls = [
        ast.unparse(stmt.value.func)
        for stmt in store_fn.body
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
    ]
    assert direct_calls == [
        "cute.arch.barrier",
        "rmem_to_smem",
        "stage_scatter_meta",
        "cute.arch.barrier",
        "smem_to_gmem_scatter",
        "cute.arch.barrier",
        "cute.arch.mbarrier_arrive",
    ]


def test_sm12x_moe_fc2_finalize_exports_predicated_scatter_capability() -> None:
    """Verify both SM12x FC2 finalize public modules export SUPPORTS_PREDICATED_FC2_SCATTER = True."""
    for path in _FC2_FINALIZE_PATHS:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        found_true = False
        for stmt in tree.body:
            if isinstance(stmt, ast.Assign):
                if any(
                    isinstance(t, ast.Name)
                    and t.id == "SUPPORTS_PREDICATED_FC2_SCATTER"
                    for t in stmt.targets
                ):
                    assert (
                        isinstance(stmt.value, ast.Constant)
                        and stmt.value.value is True
                    ), f"Expected literal True in {path}"
                    found_true = True
        assert found_true, f"SUPPORTS_PREDICATED_FC2_SCATTER = True missing in {path}"
