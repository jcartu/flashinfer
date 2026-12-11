"""Check compiler memo registration without importing torch or CuTe."""

import ast
from pathlib import Path


def _functools_cache_bindings(tree: ast.Module) -> tuple[set[str], set[str]]:
    """Return `(module_aliases, decorator_names)` imported from `functools`."""
    module_aliases: set[str] = set()
    decorator_names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "functools":
                    module_aliases.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module == "functools":
            for alias in node.names:
                if alias.name in {"cache", "lru_cache"}:
                    decorator_names.add(alias.asname or alias.name)
    return module_aliases, decorator_names


def _is_functools_cache_decorator(
    dec: ast.expr, module_aliases: set[str], decorator_names: set[str]
) -> bool:
    target = dec.func if isinstance(dec, ast.Call) else dec
    if isinstance(target, ast.Name):
        return target.id in decorator_names
    if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name):
        return target.value.id in module_aliases and target.attr in {
            "cache",
            "lru_cache",
        }
    return False


def test_no_unregistered_functools_cache_on_cute_compilers():
    """CuTe compile memos in b12x must use program_cache, not functools.cache/lru_cache."""
    root = Path(__file__).resolve().parents[4] / "flashinfer/experimental/b12x"
    offenders = []
    for path in sorted(root.rglob("*.py")):
        src = path.read_text()
        tree = ast.parse(src)
        module_aliases, decorator_names = _functools_cache_bindings(tree)
        if not module_aliases and not decorator_names:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if not any(
                _is_functools_cache_decorator(dec, module_aliases, decorator_names)
                for dec in node.decorator_list
            ):
                continue
            calls = set()
            for call in ast.walk(node):
                if not isinstance(call, ast.Call):
                    continue
                if isinstance(call.func, ast.Name):
                    calls.add(call.func.id)
                elif isinstance(call.func, ast.Attribute):
                    if isinstance(call.func.value, ast.Name):
                        calls.add(f"{call.func.value.id}.{call.func.attr}")
                    calls.add(call.func.attr)
            if calls & {
                "compile_cute",
                "b12x_compile",
                "cute.compile",
                "KernelCompileSpec",
            } or (
                "_compile" in calls and ("b12x_compile" in src or "compile_cute" in src)
            ):
                offenders.append(f"{path.relative_to(root)}:{node.lineno}:{node.name}")
    assert offenders == [], (
        f"Unregistered functools cache on CuTe compilers: {offenders}"
    )
