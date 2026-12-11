"""Full-width INT64 expert-ID bounds checks across b12x W4A16/EXL3 MoE and calibration.

Includes:
- CPU-only Triton TTIR SSA verification for calibration and W4A16 route-packing
  kernels (ensuring signed 64-bit bounds checks execute before any i64->i32
  truncation).
- CPU behavioral verification for EP MoE int64->int32 route-ID sanitization.
- CPU AST regression guards (with negative controls) covering dynamic, W4A16
  fused/GEMM, EXL3 W2A16, micro Trellis FC2, calibration, and EP MoE paths.
- SM120 captured CUDA-graph replay tests covering negative, >2^31-1, 2^32+1,
  -2^33, i64::MIN, and i64::MAX expert IDs across route packing, top-k sum
  reductions, direct TC-decode, calibration (including INT64 expert_map), and
  EP MoE replay.
"""

from __future__ import annotations

import ast
from pathlib import Path
import re
from types import SimpleNamespace

import pytest
import torch

from ..conftest import require_b12x

REPO_ROOT = Path(__file__).resolve().parents[4]
MOE_ROOT = REPO_ROOT / "flashinfer/experimental/b12x/moe"

# Comprehensive INT64 poison set spanning negative values, values above i32::MAX,
# values that alias small valid expert IDs modulo 2^32, -2^33, i64::MIN, and
# i64::MAX.
INT64_POISON_IDS: tuple[int, ...] = (
    -1,
    -(1 << 31) - 1,  # below i32::MIN
    -(1 << 32) + 1,  # negative; narrows to +1 in int32
    -(1 << 33),  # -2**33; narrows to 0 in int32
    -(1 << 33) + 1,  # -2**33 + 1; narrows to +1 in int32
    -(1 << 63),  # i64::MIN; narrows to 0 in int32
    (1 << 31) - 1,  # i32::MAX (out of range for small num_experts)
    1 << 31,  # > 2**31 - 1; narrows to i32::MIN
    (1 << 31) + 1,  # > 2**31 - 1
    1 << 32,  # 2**32; narrows to 0 in int32
    (1 << 32) + 1,  # 2**32 + 1; narrows to +1 in int32
    (1 << 32) + 2,  # 2**32 + 2; narrows to +2 in int32
    (1 << 62) + 1,  # high positive; narrows to +1 in int32
    (1 << 63) - 1,  # i64::MAX; narrows to -1 in int32
)


def _poison_id_tensor(
    shape: tuple[int, int],
    *,
    num_experts: int,
    valid_expert: int = 1,
    device: torch.device,
) -> torch.Tensor:
    """Fill ``shape`` with INT64 poison IDs except route (0, 0) = ``valid_expert``."""
    poison = (*INT64_POISON_IDS, num_experts, num_experts + (1 << 32))
    out = torch.empty(shape, dtype=torch.int64, device=device)
    flat = out.view(-1)
    for i in range(flat.numel()):
        flat[i] = poison[i % len(poison)]
    out[0, 0] = valid_expert
    return out


# ---------------------------------------------------------------------------
# Triton TTIR SSA verifier helpers (CPU-only)
# ---------------------------------------------------------------------------


_TTIR_ASSIGN_RE = re.compile(r"^\s*(%[A-Za-z0-9_]+)\s*=\s*(.+)$")


def _verify_ttir_i64_loads_bounded_before_trunc(
    ttir: str, *, pointer_params: tuple[str, ...]
) -> list[str]:
    """Verify every i64 ``tt.load`` derived from ``pointer_params`` is signed-64
    bounds-checked (``arith.cmpi sge`` and ``arith.cmpi slt`` on ``i64``) before
    any ``arith.trunci ... to ...i32``.
    """
    ptr_ssa: set[str] = {f"%{p}" for p in pointer_params}
    load_ssa: set[str] = set()
    defs: dict[str, str] = {}
    uses: dict[str, list[tuple[str, str]]] = {}

    for line in ttir.splitlines():
        m = _TTIR_ASSIGN_RE.match(line)
        if not m:
            continue
        lhs, rhs = m.group(1), m.group(2)
        defs[lhs] = rhs
        if rhs.startswith(("tt.splat ", "tt.addptr ")):
            if any(re.search(rf"{re.escape(p)}\b", rhs) for p in ptr_ssa):
                ptr_ssa.add(lhs)
        elif rhs.startswith("tt.load ") and "ptr<i64>" in rhs:
            if any(re.search(rf"{re.escape(p)}\b", rhs) for p in ptr_ssa):
                load_ssa.add(lhs)
        for tok in re.findall(r"%[A-Za-z0-9_]+", rhs):
            uses.setdefault(tok, []).append((lhs, rhs))

    violations: list[str] = []
    if not load_ssa:
        violations.append(f"found no i64 tt.load derived from {pointer_params}")
        return violations

    for val in sorted(load_ssa):
        val_uses = uses.get(val, [])
        has_sge_i64 = any(
            rhs.startswith("arith.cmpi sge,") and "i64" in rhs for _, rhs in val_uses
        )
        has_slt_i64 = any(
            rhs.startswith("arith.cmpi slt,") and "i64" in rhs for _, rhs in val_uses
        )
        direct_trunc = [
            rhs
            for _, rhs in val_uses
            if rhs.startswith("arith.trunci ") and "to" in rhs
        ]
        if direct_trunc:
            violations.append(
                f"{val} truncated directly before bounds check: {direct_trunc[0]}"
            )
        if not (has_sge_i64 and has_slt_i64):
            violations.append(
                f"{val} missing full-width i64 [sge, slt] checks "
                f"(sge={has_sge_i64}, slt={has_slt_i64})"
            )
    return violations


# ---------------------------------------------------------------------------
# AST structural guard helpers (CPU-only)
# ---------------------------------------------------------------------------


def _call_attr_name(node: ast.Call) -> str | None:
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    if isinstance(node.func, ast.Name):
        return node.func.id
    return None


def _is_to_int32_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    if (
        isinstance(node.func, ast.Attribute)
        and node.func.attr == "to"
        and len(node.args) == 1
    ):
        arg = node.args[0]
        if isinstance(arg, ast.Name) and arg.id == "Int32":
            return True
        if (
            isinstance(arg, ast.Attribute)
            and isinstance(arg.value, ast.Name)
            and arg.value.id in ("tl", "torch", "cutlass")
            and arg.attr in ("int32", "Int32")
        ):
            return True
    return False


def _is_int32_ctor_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call) or len(node.args) != 1:
        return False
    if isinstance(node.func, ast.Name) and node.func.id == "Int32":
        return True
    return (
        isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "cutlass"
        and node.func.attr == "Int32"
    )


def _subscript_base_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
        return node.value.id
    return None


def _find_function(tree: ast.AST, qualname: str) -> ast.FunctionDef:
    parts = qualname.split(".")
    cur: ast.AST = tree
    for part in parts[:-1]:
        matches = [
            n
            for n in getattr(cur, "body", ())
            if isinstance(n, ast.ClassDef) and n.name == part
        ]
        assert matches, f"class {part!r} not found while resolving {qualname!r}"
        cur = matches[0]
    fn_matches = [
        n
        for n in getattr(cur, "body", ())
        if isinstance(n, ast.FunctionDef) and n.name == parts[-1]
    ]
    assert fn_matches, f"function {qualname!r} not found"
    return fn_matches[0]


def _check_route_expert_id_ast(source: str) -> list[str]:
    tree = ast.parse(source)
    fn = _find_function(tree, "route_expert_id")
    violations: list[str] = []
    calls_local_expert_id = False
    for node in ast.walk(fn):
        if isinstance(node, ast.Call) and _call_attr_name(node) == "local_expert_id":
            calls_local_expert_id = True
        if _is_to_int32_call(node):
            assert isinstance(node, ast.Call)
            assert isinstance(node.func, ast.Attribute)
            if (
                isinstance(node.func.value, ast.Name)
                and node.func.value.id == "raw_expert"
            ):
                violations.append(
                    f"line {node.lineno}: raw_expert.to(Int32) narrows before bounds check"
                )
        if _is_int32_ctor_call(node):
            assert isinstance(node, ast.Call)
            if (
                node.args
                and isinstance(node.args[0], ast.Name)
                and node.args[0].id == "raw_expert"
            ):
                violations.append(
                    f"line {node.lineno}: Int32(raw_expert) narrows before bounds check"
                )
        if isinstance(node, ast.If):
            test_src = ast.unparse(node.test)
            if "raw_form" in test_src and any(
                isinstance(stmt, ast.Return)
                and stmt.value is not None
                and ast.unparse(stmt.value) == "raw_expert"
                for stmt in node.body
            ):
                if "isinstance(raw_expert, Int32)" not in test_src:
                    violations.append(
                        f"line {node.lineno}: raw_form early return must require isinstance(raw_expert, Int32)"
                    )
    if not calls_local_expert_id:
        violations.append("route_expert_id does not delegate to local_expert_id")
    return violations


def _check_calibration_ast(source: str) -> list[str]:
    tree = ast.parse(source)
    violations: list[str] = []
    for node in ast.walk(tree):
        if not _is_to_int32_call(node):
            continue
        assert isinstance(node, ast.Call)
        assert isinstance(node.func, ast.Attribute)
        inner = node.func.value
        if isinstance(inner, ast.Call) and _call_attr_name(inner) == "load":
            if inner.args:
                arg_src = ast.unparse(inner.args[0])
                if "topk_ids" in arg_src or "expert_map" in arg_src:
                    violations.append(
                        f"line {node.lineno}: tl.load({arg_src}).to(tl.int32) narrows "
                        "before 64-bit bounds check"
                    )
    return violations


def _check_direct_expert_narrowing_ast(
    source: str,
    *,
    function_names: tuple[str, ...],
    forbidden_bases: frozenset[str],
    require_local_expert_id: bool = True,
) -> list[str]:
    tree = ast.parse(source)
    violations: list[str] = []
    for qualname in function_names:
        fn = _find_function(tree, qualname)
        uses_helper = False
        for node in ast.walk(fn):
            if (
                isinstance(node, ast.Call)
                and _call_attr_name(node) == "local_expert_id"
            ):
                uses_helper = True
            if _is_to_int32_call(node):
                assert isinstance(node, ast.Call)
                assert isinstance(node.func, ast.Attribute)
                base = _subscript_base_name(node.func.value)
                if base in forbidden_bases:
                    violations.append(
                        f"{qualname} line {node.lineno}: {base}[...].to(Int32) narrows "
                        "before bounds check"
                    )
            if _is_int32_ctor_call(node):
                assert isinstance(node, ast.Call)
                base = _subscript_base_name(node.args[0])
                if base in forbidden_bases:
                    violations.append(
                        f"{qualname} line {node.lineno}: Int32({base}[...]) narrows "
                        "before bounds check"
                    )
        if require_local_expert_id and not uses_helper:
            violations.append(f"{qualname}: missing local_expert_id validation")
    return violations


def _check_fused_direct_route_ast(source: str) -> list[str]:
    """Check W4A16FusedMoeKernel methods for pre-bounds Int32 narrowing."""
    violations = _check_direct_expert_narrowing_ast(
        source,
        function_names=(
            "W4A16FusedMoeKernel._emit_expert_map_tile",
            "W4A16FusedMoeKernel._sum_iq2_xs_routes",
        ),
        forbidden_bases=frozenset(
            {
                "global_topk_ids_i32_flat",
                "expert_map_i32_flat",
                "topk_ids",
                "expert_map",
            }
        ),
    )
    tree = ast.parse(source)
    for qualname in (
        "W4A16FusedMoeKernel._run_input_rotation",
        "W4A16FusedMoeKernel._run_input_rotation_intermediate_hadamard",
        "W4A16FusedMoeKernel._run_activation_intermediate_hadamard",
        "W4A16FusedMoeKernel._run_activation_compact",
    ):
        fn = _find_function(tree, qualname)
        uses_helper = any(
            isinstance(n, ast.Call) and _call_attr_name(n) == "local_expert_id"
            for n in ast.walk(fn)
        )
        if not uses_helper:
            violations.append(f"{qualname}: missing local_expert_id validation")
        for node in ast.walk(fn):
            if _is_to_int32_call(node):
                assert isinstance(node, ast.Call)
                assert isinstance(node.func, ast.Attribute)
                base = _subscript_base_name(node.func.value)
                if base in ("expert_map_flat", "block_expert_ids"):
                    violations.append(
                        f"{qualname} line {node.lineno}: {base}[...].to(Int32) narrows "
                        "before bounds check"
                    )
            if isinstance(node, ast.If) and "direct_topk_routes" in ast.unparse(
                node.test
            ):
                for stmt in node.body:
                    for sub in ast.walk(stmt):
                        if _is_to_int32_call(sub):
                            assert isinstance(sub, ast.Call)
                            assert isinstance(sub.func, ast.Attribute)
                            base = _subscript_base_name(sub.func.value)
                            if base == "packed_route_indices":
                                violations.append(
                                    f"{qualname} line {sub.lineno}: direct_topk_routes "
                                    "narrows packed_route_indices to Int32 before "
                                    "bounds check"
                                )
    return violations


def _check_gemm_direct_route_ast(source: str) -> list[str]:
    return _check_direct_expert_narrowing_ast(
        source,
        function_names=(
            "W4A16GemmKernel._run_persistent_gemm",
            "W4A16GemmKernel._run_persistent_gemm_general",
        ),
        forbidden_bases=frozenset({"packed_route_indices", "block_expert_ids"}),
    )


def _check_exl3_w2a16_ast(source: str) -> list[str]:
    tree = ast.parse(source)
    violations: list[str] = []
    for qualname in (
        "Exl3W2A16DecodeFC1Kernel16W.kernel",
        "Exl3ActHadF16Kernel.kernel",
        "Exl3W2A16DecodeFC2Kernel16W.kernel",
        "Exl3W2A16PrefillFC1Kernel16W.kernel",
        "Exl3W2A16PrefillFC2Kernel16W.kernel",
    ):
        fn = _find_function(tree, qualname)
        uses_helper = False
        for node in ast.walk(fn):
            if (
                isinstance(node, ast.Call)
                and _call_attr_name(node) == "local_expert_id"
            ):
                uses_helper = True
            if _is_to_int32_call(node):
                assert isinstance(node, ast.Call)
                assert isinstance(node.func, ast.Attribute)
                if isinstance(node.func.value, ast.Subscript):
                    base = _subscript_base_name(node.func.value)
                    idx_src = ast.unparse(node.func.value.slice)
                    if base in ("topk_ids_flat", "block_expert_ids") or (
                        base == "packed_route_indices" and idx_src == "m_tile"
                    ):
                        violations.append(
                            f"{qualname} line {node.lineno}: {base}[{idx_src}].to(Int32) "
                            "narrows before bounds check"
                        )
        if not uses_helper:
            violations.append(f"{qualname}: missing local_expert_id validation")
    return violations


def _check_micro_trellis_fc2_ast(source: str) -> list[str]:
    tree = ast.parse(source)
    fn = _find_function(tree, "MoEMicroKernelBackend._run_fc2_trellis")
    violations: list[str] = []
    calls_fc2_route = False
    for node in ast.walk(fn):
        if _is_int32_ctor_call(node) or _is_to_int32_call(node):
            assert isinstance(node, ast.Call)
            target = (
                node.args[0] if _is_int32_ctor_call(node) else node.func.value  # type: ignore[union-attr]
            )
            if _subscript_base_name(target) == "topk_ids":
                violations.append(
                    f"line {node.lineno}: topk_ids narrowed to Int32 before bounds check"
                )
        if isinstance(node, ast.Call) and _call_attr_name(node) == "_fc2_route":
            calls_fc2_route = True
    if not calls_fc2_route:
        violations.append(
            "_run_fc2_trellis must delegate route validation to self._fc2_route"
        )
    return violations


def _check_ep_moe_copy_ast(source: str) -> list[str]:
    tree = ast.parse(source)
    fn = _find_function(tree, "_run_bound_ep_moe")
    violations: list[str] = []
    calls_sanitizer = False
    for node in ast.walk(fn):
        if (
            isinstance(node, ast.Call)
            and _call_attr_name(node) == "sanitize_route_ids_i64_to_i32"
        ):
            calls_sanitizer = True
        if isinstance(node, ast.Call) and _call_attr_name(node) == "where":
            violations.append(
                f"line {node.lineno}: torch.where allocates temporary GPU buffers during EP replay"
            )
        if isinstance(node, ast.Call) and _call_attr_name(node) == "copy_":
            violations.append(
                f"line {node.lineno}: copy_() must be replaced by zero-alloc sanitize_route_ids_i64_to_i32"
            )
    if not calls_sanitizer:
        violations.append(
            "_run_bound_ep_moe missing zero-alloc sanitize_route_ids_i64_to_i32 call"
        )
    return violations


# ---------------------------------------------------------------------------
# CPU-only unit, TTIR, behavioral, and AST tests
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_int64_poison_values_wrap_in_int32_but_fail_int64_bounds() -> None:
    """Confirm the poison corpus specifically triggers int32 wraparound aliasing."""
    num_experts = 4
    ids = torch.tensor(INT64_POISON_IDS, dtype=torch.int64)
    valid_i64 = (ids >= 0) & (ids < num_experts)
    assert not bool(valid_i64.any())

    narrowed = ids.to(torch.int32)
    aliased_i32 = (narrowed >= 0) & (narrowed < num_experts)
    # Specifically verify 2**32 + 1, -2**33, -2**33 + 1, i64::MIN alias in int32.
    aliased_values = ids[aliased_i32].tolist()
    assert (1 << 32) + 1 in aliased_values
    assert -(1 << 33) in aliased_values
    assert -(1 << 33) + 1 in aliased_values
    assert -(1 << 63) in aliased_values
    # Confirm > 2^31 - 1 and i64::MAX are present and rejected in 64-bit.
    assert (1 << 31) in INT64_POISON_IDS
    assert (1 << 63) - 1 in INT64_POISON_IDS


@pytest.mark.cpu_only
def test_triton_kernels_compare_int64_before_int32_truncation() -> None:
    """Compile all calibration and W4A16 route-pack Triton kernels to SM120 TTIR
    on CPU and prove every i64 topk_ids/expert_map load is range-checked in i64
    before any i64->i32 truncation."""
    triton = pytest.importorskip("triton")
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    import b12x.moe._shared.kernels.w4a16.route_pack as route_pack
    import b12x.moe.calibration as calibration

    target = GPUTarget("cuda", 120, 32)
    cases = [
        (
            "calibration._route_stats_kernel",
            calibration._route_stats_kernel,
            {
                "topk_ids": "*i64",
                "topk_weights": "*fp32",
                "is_padding": "*i1",
                "enabled": "*i32",
                "tokens_routed": "*i64",
                "gate_sum": "*fp64",
                "gate_sq_sum": "*fp64",
            },
            {
                "num_tokens": 4,
                "topk": 2,
                "num_experts": 4,
                "collect_routing": True,
                "BLOCK_TOPK": 2,
            },
            ("topk_ids",),
        ),
        (
            "calibration._input_moment_kernel",
            calibration._input_moment_kernel,
            {
                "x": "*bf16",
                "topk_ids": "*i64",
                "topk_weights": "*fp32",
                "is_padding": "*i1",
                "enabled": "*i32",
                "epoch": "*i64",
                "square_sum": "*fp32",
                "weight_sum": "*fp64",
                "count": "*i64",
            },
            {
                "num_tokens": 4,
                "topk": 2,
                "width": 4,
                "expert_begin": 1,
                "expert_end": 3,
                "sample_rate": 1,
                "BLOCK": 128,
            },
            ("topk_ids",),
        ),
        (
            "calibration._input_sample_meta_kernel",
            calibration._input_sample_meta_kernel,
            {
                "topk_ids": "*i64",
                "topk_weights": "*fp32",
                "is_padding": "*i1",
                "enabled": "*i32",
                "epoch": "*i64",
                "cursor": "*i64",
                "dropped": "*i64",
                "slots": "*i32",
                "sample_weight": "*fp32",
                "sample_observation": "*i64",
                "sample_experts": "*i32",
                "sample_gates": "*fp32",
                "sample_split": "*i8",
            },
            {
                "num_tokens": 4,
                "topk": 2,
                "num_experts": 4,
                "capacity": 16,
                "sample_rate": 1,
                "validation_modulus": 2,
            },
            ("topk_ids",),
        ),
        (
            "calibration._unscale_route_rows_kernel",
            calibration._unscale_route_rows_kernel,
            {
                "values": "*fp32",
                "topk_ids": "*i64",
                "expert_map": "*i64",
                "scales": "*fp32",
            },
            {
                "num_routes": 4,
                "num_experts": 4,
                "scale_rows": 2,
                "width": 4,
                "scale_stride": 4,
                "scale_offset": 0,
                "BLOCK": 128,
            },
            ("topk_ids", "expert_map"),
        ),
        (
            "calibration._mid_moment_kernel",
            calibration._mid_moment_kernel,
            {
                "source": "*fp32",
                "topk_ids": "*i64",
                "topk_weights": "*fp32",
                "expert_map": "*i64",
                "is_padding": "*i1",
                "enabled": "*i32",
                "epoch": "*i64",
                "square_sum": "*fp32",
                "weight_sum": "*fp64",
                "count": "*i64",
            },
            {
                "num_tokens": 4,
                "topk": 2,
                "num_experts": 4,
                "width": 4,
                "source_stride": 4,
                "sample_rate": 1,
                "has_expert_map": True,
                "BLOCK": 128,
            },
            ("topk_ids", "expert_map"),
        ),
        (
            "calibration._mid_sample_meta_kernel",
            calibration._mid_sample_meta_kernel,
            {
                "topk_ids": "*i64",
                "topk_weights": "*fp32",
                "expert_map": "*i64",
                "is_padding": "*i1",
                "enabled": "*i32",
                "epoch": "*i64",
                "cursor": "*i64",
                "dropped": "*i64",
                "slots": "*i32",
                "sample_weight": "*fp32",
                "sample_observation": "*i64",
                "sample_expert": "*i32",
                "sample_split": "*i8",
            },
            {
                "num_routes": 8,
                "topk": 2,
                "num_experts": 4,
                "capacity": 16,
                "sample_rate": 1,
                "validation_modulus": 2,
                "has_expert_map": True,
            },
            ("topk_ids", "expert_map"),
        ),
        (
            "route_pack._pack_topk_routes_sorted_kernel",
            route_pack._pack_topk_routes_sorted_kernel,
            {
                "topk_ids": "*i64",
                "expert_map": "*i64",
                "packed_route_indices": "*i32",
                "block_expert_ids": "*i32",
                "packed_route_count": "*i32",
                "expert_offsets": "*i32",
                "expert_counts": "*i32",
                "live_numel": "i32",
            },
            {
                "NUMEL_CAPACITY": 16,
                "BLOCK_SIZE": 16,
                "NUM_EXPERTS": 8,
                "MAX_PACKED_ROUTES": 64,
                "MAX_ROUTE_BLOCKS": 4,
                "HAS_EXPERT_MAP": True,
                "BLOCK_E": 8,
                "BLOCK_T": 256,
                "BLOCK_ROUTE_INIT": 64,
                "BLOCK_M": 4,
                "SEARCH_STEPS": 4,
                "COUNTS_ALIAS_PACKED": False,
            },
            ("topk_ids", "expert_map"),
        ),
        (
            "route_pack._w4a16_route_count_kernel",
            route_pack._w4a16_route_count_kernel,
            {
                "topk_ids": "*i64",
                "expert_map": "*i64",
                "counts": "*i32",
                "live_numel": "i32",
            },
            {"NUM_EXPERTS": 8, "HAS_EXPERT_MAP": True, "BLOCK_T": 1024},
            ("topk_ids", "expert_map"),
        ),
        (
            "route_pack._pack_topk_routes_small_prefix_kernel",
            route_pack._pack_topk_routes_small_prefix_kernel,
            {
                "topk_ids": "*i64",
                "expert_map": "*i64",
                "packed_route_indices": "*i32",
                "block_expert_ids": "*i32",
                "packed_route_count": "*i32",
                "expert_offsets": "*i32",
                "expert_counts": "*i32",
                "live_numel": "i32",
            },
            {
                "NUMEL_CAPACITY": 256,
                "BLOCK_SIZE": 16,
                "NUM_EXPERTS": 8,
                "MAX_PACKED_ROUTES": 512,
                "MAX_ROUTE_BLOCKS": 32,
                "HAS_EXPERT_MAP": True,
                "BLOCK_E": 8,
                "BLOCK_T": 256,
                "BLOCK_ROUTE_INIT": 512,
                "BLOCK_M": 32,
                "SEARCH_STEPS": 4,
                "COUNTS_ALIAS_PACKED": False,
            },
            ("topk_ids", "expert_map"),
        ),
        (
            "route_pack._pack_topk_routes_sort_kernel",
            route_pack._pack_topk_routes_sort_kernel,
            {
                "topk_ids": "*i64",
                "expert_map": "*i64",
                "packed_route_indices": "*i32",
                "expert_offsets": "*i32",
                "live_numel": "i32",
            },
            {"NUM_EXPERTS": 8, "HAS_EXPERT_MAP": True, "BLOCK_T": 256},
            ("topk_ids", "expert_map"),
        ),
    ]

    all_violations: list[str] = []
    for name, fn, sig, constexprs, ptr_params in cases:
        compiled = triton.compile(
            ASTSource(fn=fn, signature=sig, constexprs=constexprs),
            target=target,
        )
        violations = _verify_ttir_i64_loads_bounded_before_trunc(
            compiled.asm["ttir"], pointer_params=ptr_params
        )
        all_violations.extend(f"{name}: {v}" for v in violations)

    assert not all_violations, "\n".join(all_violations)


@pytest.mark.cpu_only
def test_triton_ttir_guard_catches_pre_bounds_narrowing() -> None:
    """Negative control: TTIR guard must reject narrowing to int32 before range checks."""
    triton = pytest.importorskip("triton")
    import triton.language as tl
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    @triton.jit
    def _buggy_narrow_first(topk_ids, out, E: tl.constexpr):
        offs = tl.arange(0, 16)
        eid = tl.load(topk_ids + offs).to(tl.int32)
        valid = (eid >= 0) & (eid < E)
        tl.store(out + offs, tl.where(valid, eid, -1))

    compiled = triton.compile(
        ASTSource(
            fn=_buggy_narrow_first,
            signature={"topk_ids": "*i64", "out": "*i32"},
            constexprs={"E": 4},
        ),
        target=GPUTarget("cuda", 120, 32),
    )
    violations = _verify_ttir_i64_loads_bounded_before_trunc(
        compiled.asm["ttir"], pointer_params=("topk_ids",)
    )
    assert violations, "TTIR guard failed to catch pre-bounds-check i64->i32 truncation"


@pytest.mark.cpu_only
def test_sanitize_route_ids_triton_kernel_ttir_checks_int64_before_trunc() -> None:
    """SM120 TTIR of _sanitize_route_ids_i64_to_i32_kernel must bounds-check i64 before trunci."""
    triton = pytest.importorskip("triton")
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from b12x.moe._shared.kernels.w4a16.route_pack import (
        _sanitize_route_ids_i64_to_i32_kernel,
    )

    compiled = triton.compile(
        ASTSource(
            fn=_sanitize_route_ids_i64_to_i32_kernel,
            signature={
                "src_ptr": "*i64",
                "dst_ptr": "*i32",
                "numel": "i32",
                "id_limit": "i32",
            },
            constexprs={"BLOCK_SIZE": 256},
        ),
        target=GPUTarget("cuda", 120, 32),
    )
    violations = _verify_ttir_i64_loads_bounded_before_trunc(
        compiled.asm["ttir"], pointer_params=("src_ptr",)
    )
    assert not violations, "\n".join(violations)


@pytest.mark.cpu_only
def test_ep_moe_route_ids_i32_sanitizes_int64_before_narrowing_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_run_bound_ep_moe must validate INT64 IDs before copying into route_ids_i32."""
    import b12x.moe._shared.kernels.w4a16.kernel.execution as w4a16_exec
    import b12x.moe.ep_moe._impl as ep_impl

    global_e = 4
    expert_map = ep_impl.prepare_ep_expert_map(
        torch.tensor([0, -1, 1, -1], dtype=torch.int32),
        local_num_experts=2,
        global_num_experts=global_e,
    )
    m, topk = 8, 2
    topk_ids = _poison_id_tensor(
        (m, topk), num_experts=global_e, valid_expert=2, device=torch.device("cpu")
    )
    topk_ids[1, 0] = 0
    topk_ids[2, 1] = 3
    route_ids_i32 = torch.full((m * topk,), 99, dtype=torch.int32)
    dummy = torch.zeros((m, 16), dtype=torch.bfloat16)
    dummy_i32 = torch.zeros((16,), dtype=torch.int32)
    dummy_f32 = torch.zeros((m, topk), dtype=torch.float32)

    captured: list[torch.Tensor] = []

    monkeypatch.setattr(
        ep_impl, "_prepared_payload_for_runtime", lambda *args, **kwargs: object()
    )

    def _fake_run_w4a16_moe(_a, _prepared, _weights, ids, **_kwargs):
        captured.append(ids.clone())
        return dummy

    monkeypatch.setattr(w4a16_exec, "run_w4a16_moe", _fake_run_w4a16_moe)

    experts_stub = SimpleNamespace(
        source_format="modelopt_nvfp4",
        activation="silu",
        w13_layout="w13",
    )
    binding = ep_impl.EPMoEFP4Binding(
        a=dummy,
        experts=experts_stub,
        topk_weights=dummy_f32,
        topk_ids=topk_ids,
        expert_map=expert_map,
        output=dummy,
        max_tokens=m,
        num_topk=topk,
        apply_router_weight_on_input=False,
        fast_math=True,
        swiglu_limit=None,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        intermediate_cache13=dummy,
        intermediate_cache2=dummy,
        fc1_c_tmp=dummy_f32,
        fc2_c_tmp=dummy_f32,
        packed_route_indices=dummy_i32,
        block_expert_ids=dummy_i32,
        packed_route_count=dummy_i32,
        expert_offsets=dummy_i32,
        expert_counts=dummy_i32,
        fused_launch=object(),
        route_ids_i32=route_ids_i32,
    )

    ep_impl._run_bound_ep_moe(binding)
    assert len(captured) == 1
    first = captured[0]
    assert first.dtype == torch.int32
    expected = torch.full((m, topk), -1, dtype=torch.int32)
    expected[0, 0] = 2
    expected[1, 0] = 0
    expected[2, 1] = 3
    torch.testing.assert_close(first, expected, atol=0, rtol=0)

    # Simulate captured CUDA-graph replay: mutate topk_ids in-place with new poison.
    topk_ids.copy_(
        _poison_id_tensor(
            (m, topk), num_experts=global_e, valid_expert=0, device=torch.device("cpu")
        )
    )
    ep_impl._run_bound_ep_moe(binding)
    assert len(captured) == 2
    expected2 = torch.full((m, topk), -1, dtype=torch.int32)
    expected2[0, 0] = 0
    torch.testing.assert_close(captured[1], expected2, atol=0, rtol=0)


@pytest.mark.cpu_only
def test_b12x_moe_kernels_check_int64_before_int32_narrowing_ast() -> None:
    """AST guard across dynamic, calibration, W4A16 fused/GEMM, EXL3 W2A16,
    micro Trellis FC2, and EP MoE paths."""
    checks = [
        (
            "dynamic/kernel.py",
            _check_route_expert_id_ast(
                (MOE_ROOT / "_shared/kernels/dynamic/kernel.py").read_text()
            ),
        ),
        (
            "calibration.py",
            _check_calibration_ast((MOE_ROOT / "calibration.py").read_text()),
        ),
        (
            "w4a16/kernel/fused.py",
            _check_fused_direct_route_ast(
                (MOE_ROOT / "_shared/kernels/w4a16/kernel/fused.py").read_text()
            ),
        ),
        (
            "w4a16/kernel/gemm.py",
            _check_gemm_direct_route_ast(
                (MOE_ROOT / "_shared/kernels/w4a16/kernel/gemm.py").read_text()
            ),
        ),
        (
            "exl3_w2a16_moe.py",
            _check_exl3_w2a16_ast(
                (MOE_ROOT / "_shared/kernels/exl3_w2a16_moe.py").read_text()
            ),
        ),
        (
            "micro/kernel.py",
            _check_micro_trellis_fc2_ast(
                (MOE_ROOT / "_shared/kernels/micro/kernel.py").read_text()
            ),
        ),
        (
            "ep_moe/_impl.py",
            _check_ep_moe_copy_ast((MOE_ROOT / "ep_moe/_impl.py").read_text()),
        ),
    ]
    violations = [f"{label}: {msg}" for label, errs in checks for msg in errs]
    assert not violations, "\n".join(violations)


@pytest.mark.cpu_only
def test_ast_guards_catch_pre_bounds_int32_narrowing_negative_controls() -> None:
    """Every AST guard must reject the exact pre-bounds-check narrowing regression."""
    bad_dynamic = """
def route_expert_id(raw_expert, num_experts, raw_form=False):
    if cutlass.const_expr(raw_form):
        return raw_expert.to(Int32)
    return local_expert_id(raw_expert, num_experts)
"""
    assert _check_route_expert_id_ast(bad_dynamic)

    bad_cal = """
def _unscale_route_rows_kernel(topk_ids, expert_map, route, live):
    local_expert = tl.load(expert_map + expert, mask=live, other=-1).to(tl.int32)
    live &= local_expert >= 0
"""
    assert _check_calibration_ast(bad_cal)

    bad_fused = """
class W4A16FusedMoeKernel:
    def _emit_expert_map_tile(self):
        global_expert = global_topk_ids_i32_flat[route_block_idx].to(Int32)
    def _sum_iq2_xs_routes(self):
        expert = topk_ids[route].to(Int32)
    def _run_input_rotation(self):
        if cutlass.const_expr(self.direct_topk_routes):
            expert = packed_route_indices[route_pos].to(Int32)
    def _run_input_rotation_intermediate_hadamard(self):
        if cutlass.const_expr(self.direct_topk_routes):
            expert = packed_route_indices[route_pos].to(Int32)
    def _run_activation_intermediate_hadamard(self):
        if cutlass.const_expr(self.direct_topk_routes):
            expert = packed_route_indices[route_pos].to(Int32)
    def _run_activation_compact(self):
        if cutlass.const_expr(self.direct_topk_routes):
            expert = packed_route_indices[route_pos].to(Int32)
"""
    assert len(_check_fused_direct_route_ast(bad_fused)) >= 6

    bad_gemm = """
class W4A16GemmKernel:
    def _run_persistent_gemm(self):
        expert_idx = packed_route_indices[route_block_idx].to(Int32)
    def _run_persistent_gemm_general(self):
        expert_idx = block_expert_ids[route_block_idx].to(Int32)
"""
    assert len(_check_gemm_direct_route_ast(bad_gemm)) >= 2

    bad_exl3 = """
class Exl3W2A16DecodeFC1Kernel16W:
    def kernel(self):
        expert_idx = packed_route_indices[m_tile].to(Int32)
class Exl3ActHadF16Kernel:
    def kernel(self):
        expert_idx = topk_ids_flat[route_id].to(Int32)
class Exl3W2A16DecodeFC2Kernel16W:
    def kernel(self):
        expert_idx = packed_route_indices[m_tile].to(Int32)
class Exl3W2A16PrefillFC1Kernel16W:
    def kernel(self):
        expert_idx = block_expert_ids[m_tile].to(Int32)
class Exl3W2A16PrefillFC2Kernel16W:
    def kernel(self):
        expert_idx = block_expert_ids[m_tile].to(Int32)
"""
    assert len(_check_exl3_w2a16_ast(bad_exl3)) >= 5

    bad_micro = """
class MoEMicroKernelBackend:
    def _run_fc2_trellis(self):
        eid = Int32(topk_ids[eid_addr])
"""
    assert _check_micro_trellis_fc2_ast(bad_micro)

    bad_ep = """
def _run_bound_ep_moe(binding):
    topk_ids.copy_(binding.topk_ids)
"""
    assert _check_ep_moe_copy_ast(bad_ep)

    bad_ep_where = """
def _run_bound_ep_moe(binding):
    valid = (binding.topk_ids >= 0) & (binding.topk_ids < 4)
    topk_ids.copy_(torch.where(valid, binding.topk_ids, -1))
"""
    assert _check_ep_moe_copy_ast(bad_ep_where)

    bad_dynamic_ctor = """
def route_expert_id(raw_expert, num_experts, raw_form=False):
    if cutlass.const_expr(raw_form and isinstance(raw_expert, Int32)):
        return Int32(raw_expert)
    return local_expert_id(raw_expert, num_experts)
"""
    assert _check_route_expert_id_ast(bad_dynamic_ctor)

    bad_dynamic_raw_form = """
def route_expert_id(raw_expert, num_experts, raw_form=False):
    if cutlass.const_expr(raw_form):
        return raw_expert
    return local_expert_id(raw_expert, num_experts)
"""
    assert _check_route_expert_id_ast(bad_dynamic_raw_form)


# ---------------------------------------------------------------------------
# SM120 captured CUDA-graph replay parity & memcheck tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_tokens", [4, 200, 1024])
@pytest.mark.parametrize("mapped", [False, True])
def test_w4a16_route_pack_int64_poison_captured_replay(
    n_tokens: int, mapped: bool
) -> None:
    """W4A16 route packing (sorted, small_prefix, parallel) must reject all INT64
    poison IDs during captured CUDA-graph replay."""
    dev = require_b12x()
    from b12x.moe._shared.kernels.w4a16.host import route_pack_capacity
    from b12x.moe._shared.kernels.w4a16.route_pack import pack_topk_routes_by_expert

    topk, block_size, num_experts = 4, 16, 8
    numel = n_tokens * topk
    _, max_packed, max_blocks = route_pack_capacity(
        numel, block_size, num_experts, topk=topk
    )
    topk_ids = torch.zeros((n_tokens, topk), dtype=torch.int64, device=dev)
    expert_map = (
        torch.arange(num_experts, dtype=torch.int32, device=dev) if mapped else None
    )
    pri = torch.empty((max_packed,), dtype=torch.int32, device=dev)
    beid = torch.empty((max_blocks,), dtype=torch.int32, device=dev)
    prc = torch.empty((1,), dtype=torch.int32, device=dev)
    offsets = torch.empty((num_experts + 1,), dtype=torch.int32, device=dev)
    counts = torch.empty((num_experts,), dtype=torch.int32, device=dev)

    def _run() -> None:
        pack_topk_routes_by_expert(
            topk_ids,
            block_size,
            num_experts,
            expert_map=expert_map,
            packed_route_indices=pri,
            block_expert_ids=beid,
            packed_route_count=prc,
            expert_offsets=offsets,
            expert_counts=counts,
        )

    _run()
    torch.cuda.synchronize(dev)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run()
    torch.cuda.synchronize(dev)

    topk_ids.copy_(
        _poison_id_tensor(
            (n_tokens, topk), num_experts=num_experts, valid_expert=1, device=dev
        )
    )
    graph.replay()
    torch.cuda.synchronize(dev)

    live = int(prc.item())
    assert live == block_size
    valid_routes = pri[:live][pri[:live] < numel].cpu().tolist()
    assert valid_routes == [0]
    assert int(beid[0].item()) == 1


@pytest.mark.parametrize(
    ("mode", "mapped"),
    [
        ("vec8", False),
        ("vec8", True),
        ("scalar_fp32", False),
        ("scalar_fp32", True),
        ("full_rotation", False),
        ("full_rotation", True),
        ("intermediate_hadamard", False),
        ("intermediate_hadamard", True),
        ("intermediate_hadamard_broadcast", False),
        ("intermediate_hadamard_broadcast", True),
    ],
)
def test_w4a16_topk_sum_int64_poison_captured_replay(mode: str, mapped: bool) -> None:
    """All five W4A16TopKSumKernel reduction paths must reject full INT64 poison IDs."""
    dev = require_b12x()
    from b12x.moe._shared.kernels.w4a16.kernel.sum_launch import (
        _w4a16_topk_sum_launch_flat,
        compile_w4a16_topk_sum,
    )

    m, topk, num_experts = 4, 4, 4
    hidden_size = 512
    full_rotation = mode in (
        "full_rotation",
        "intermediate_hadamard",
        "intermediate_hadamard_broadcast",
    )
    intermediate_hadamard = mode in (
        "intermediate_hadamard",
        "intermediate_hadamard_broadcast",
    )
    broadcast_svh = mode == "intermediate_hadamard_broadcast"
    float32_output = mode == "scalar_fp32"
    element_dtype = "fp16" if full_rotation else "bf16"
    in_dtype = torch.float16 if full_rotation else torch.bfloat16
    out_dtype = torch.float32 if (full_rotation or float32_output) else in_dtype

    fc2_out = torch.zeros((m * topk, hidden_size), dtype=in_dtype, device=dev)
    for r in range(m * topk):
        fc2_out[r].fill_(float(r + 1))
    topk_weights = torch.ones((m, topk), dtype=torch.float32, device=dev)
    topk_ids = torch.zeros((m, topk), dtype=torch.int64, device=dev)
    expert_map = (
        torch.arange(num_experts, dtype=torch.int32, device=dev) if mapped else None
    )
    svh_table = (
        torch.ones(
            (hidden_size,) if broadcast_svh else (num_experts, hidden_size),
            dtype=torch.float16,
            device=dev,
        )
        if full_rotation
        else None
    )
    out_actual = torch.empty((m, hidden_size), dtype=out_dtype, device=dev)
    out_ref = torch.empty((m, hidden_size), dtype=out_dtype, device=dev)

    launcher = compile_w4a16_topk_sum(
        m=m,
        topk=topk,
        hidden_size=hidden_size,
        element_dtype=element_dtype,
        full_rotation=full_rotation,
        intermediate_hadamard=intermediate_hadamard,
        num_experts=num_experts,
        route_num_experts=num_experts if mapped else 0,
        route_ids_dtype=torch.int64,
        use_expert_map=mapped,
        broadcast_svh=broadcast_svh,
        float32_output=float32_output,
        apply_topk_weights=not full_rotation,
    )

    def _launch(ids: torch.Tensor, dst: torch.Tensor) -> None:
        _w4a16_topk_sum_launch_flat(
            fc2_out=fc2_out,
            output=dst,
            m=m,
            topk=topk,
            hidden_size=hidden_size,
            element_dtype=element_dtype,
            stream_int=torch.cuda.current_stream(dev).cuda_stream,
            full_rotation=full_rotation,
            intermediate_hadamard=intermediate_hadamard,
            num_experts=num_experts,
            topk_weights=topk_weights,
            route_expert_ids=ids,
            expert_map=expert_map,
            svh_table=svh_table,
            launcher=launcher,
        )

    ref_ids = torch.full((m, topk), -1, dtype=torch.int64, device=dev)
    ref_ids[0, 0] = 1
    _launch(ref_ids, out_ref)
    _launch(topk_ids, out_actual)
    torch.cuda.synchronize(dev)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _launch(topk_ids, out_actual)
    torch.cuda.synchronize(dev)

    topk_ids.copy_(
        _poison_id_tensor(
            (m, topk), num_experts=num_experts, valid_expert=1, device=dev
        )
    )
    out_actual.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize(dev)

    torch.testing.assert_close(out_actual, out_ref, atol=0, rtol=0)
    assert torch.all(out_actual[1:] == 0)


def test_w4a16_direct_tc_decode_int64_poison_captured_replay() -> None:
    """W4A16 direct TC-decode must reject all INT64 poison IDs on graph replay."""
    dev = require_b12x()
    from b12x.moe._shared.kernels.w4a16.kernel.execution import run_w4a16_moe
    from b12x.moe._shared.kernels.w4a16.prepare import (
        make_w4a16_packed_buffers as make_w4a16_buffers,
        prepare_w4a16_packed_weights,
    )

    torch.manual_seed(20261211)
    m, topk, experts = 4, 4, 4
    hidden_size, intermediate_size = 256, 128

    w13 = torch.randint(
        1,
        255,
        (experts, 2 * intermediate_size, hidden_size // 2),
        dtype=torch.uint8,
        device=dev,
    )
    w2 = torch.randint(
        1,
        255,
        (experts, hidden_size, intermediate_size // 2),
        dtype=torch.uint8,
        device=dev,
    )
    w13_scale = torch.full(
        (experts, 2 * intermediate_size, hidden_size // 32),
        127,
        dtype=torch.uint8,
        device=dev,
    )
    w2_scale = torch.full(
        (experts, hidden_size, intermediate_size // 32),
        127,
        dtype=torch.uint8,
        device=dev,
    )
    w13_gscale = torch.ones(experts, dtype=torch.float32, device=dev)
    w2_gscale = torch.ones(experts, dtype=torch.float32, device=dev)
    prepared = prepare_w4a16_packed_weights(
        w13,
        w13_scale,
        w13_gscale,
        w2,
        w2_scale,
        w2_gscale,
        activation="silu",
        params_dtype=torch.bfloat16,
        source_format="fp4_e8m0_k32",
    )
    buffers = make_w4a16_buffers(
        prepared, m=m, topk=topk, dtype=torch.bfloat16, device=dev
    )
    x = torch.randn((m, hidden_size), dtype=torch.bfloat16, device=dev) * 0.5
    topk_weights = torch.full((m, topk), 0.75, dtype=torch.float32, device=dev)
    topk_ids = torch.zeros((m, topk), dtype=torch.int64, device=dev)
    ref_ids = torch.full((m, topk), -1, dtype=torch.int64, device=dev)
    ref_ids[0, 0] = 1

    def _run(ids: torch.Tensor) -> torch.Tensor:
        return run_w4a16_moe(
            x,
            prepared,
            topk_weights,
            ids,
            activation="silu",
            route_mode="direct",
            intermediate_cache13=buffers.intermediate_cache13,
            intermediate_cache2=buffers.intermediate_cache2,
            output=buffers.output,
            fc1_c_tmp=buffers.fc1_c_tmp,
            fc2_c_tmp=buffers.fc2_c_tmp,
            packed_route_indices=buffers.packed_route_indices,
            block_expert_ids=buffers.block_expert_ids,
            packed_route_count=buffers.packed_route_count,
            expert_offsets=buffers.expert_offsets,
            expert_counts=buffers.expert_counts,
        )

    ref_out = _run(ref_ids).clone()
    _run(topk_ids)
    torch.cuda.synchronize(dev)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run(topk_ids)
    torch.cuda.synchronize(dev)

    topk_ids.copy_(
        _poison_id_tensor((m, topk), num_experts=experts, valid_expert=1, device=dev)
    )
    buffers.output.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize(dev)

    torch.testing.assert_close(buffers.output, ref_out, atol=0, rtol=0)
    assert torch.all(buffers.output[1:] == 0)


def test_calibration_int64_topk_ids_and_expert_map_captured_replay() -> None:
    """Calibration kernels must validate BOTH INT64 topk_ids and INT64 expert_map
    in full 64-bit signed arithmetic under captured CUDA-graph replay."""
    dev = require_b12x()
    from b12x.moe.calibration import (
        MidBuffers,
        RouteInputBuffers,
        collect_mid,
        collect_route_input,
        unscale_route_rows_,
    )

    def _z(*shape: int, dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(shape, dtype=dtype, device=dev)

    m, topk, num_experts = 4, 4, 4
    x = torch.arange(m * 4, dtype=torch.bfloat16, device=dev).reshape(m, 4) + 1
    topk_ids = torch.zeros((m, topk), dtype=torch.int64, device=dev)
    topk_weights = torch.full((m, topk), 0.5, dtype=torch.float32, device=dev)
    padding = torch.zeros(m, dtype=torch.bool, device=dev)
    # Expert 0 -> local 0; experts 1,2,3 -> INT64 poison that would alias 0/1 in int32.
    expert_map = torch.tensor(
        [0, (1 << 32) + 0, -(1 << 33) + 1, (1 << 63) - 1],
        dtype=torch.int64,
        device=dev,
    )
    scales = torch.full((2, 4), 2.0, dtype=torch.float32, device=dev)
    route_vals = torch.full((m * topk, 4), 8.0, dtype=torch.float32, device=dev)

    route_buf = RouteInputBuffers(
        enabled=torch.ones(1, dtype=torch.int32, device=dev),
        epoch_counter=_z(1, dtype=torch.int64),
        epoch=_z(1, dtype=torch.int64),
        tokens_routed=_z(num_experts, dtype=torch.int64),
        gate_sum=_z(num_experts, dtype=torch.float64),
        gate_sq_sum=_z(num_experts, dtype=torch.float64),
        input_sq_sum=_z(num_experts, 4, dtype=torch.float32),
        input_weight_sum=_z(num_experts, dtype=torch.float64),
        input_count=_z(num_experts, dtype=torch.int64),
        sample_cursor=_z(1, dtype=torch.int64),
        sample_dropped=_z(1, dtype=torch.int64),
        sample_slots=torch.full((m,), -1, dtype=torch.int32, device=dev),
        sample_values=_z(16, 4, dtype=torch.bfloat16),
        sample_weight=_z(16, dtype=torch.float32),
        sample_observation=_z(16, dtype=torch.int64),
        sample_experts=torch.full((16, topk), -9, dtype=torch.int32, device=dev),
        sample_gates=_z(16, topk, dtype=torch.float32),
        sample_split=_z(16, dtype=torch.int8),
    )
    mid_buf = MidBuffers(
        enabled=torch.ones(1, dtype=torch.int32, device=dev),
        epoch=route_buf.epoch,
        mid_sq_sum=_z(num_experts, 4, dtype=torch.float32),
        mid_weight_sum=_z(num_experts, dtype=torch.float64),
        mid_count=_z(num_experts, dtype=torch.int64),
        sample_cursor=_z(1, dtype=torch.int64),
        sample_dropped=_z(1, dtype=torch.int64),
        sample_slots=torch.full((m * topk,), -1, dtype=torch.int32, device=dev),
        sample_values=_z(16, 4, dtype=torch.float32),
        sample_weight=_z(16, dtype=torch.float32),
        sample_observation=_z(16, dtype=torch.int64),
        sample_expert=torch.full((16,), -9, dtype=torch.int32, device=dev),
        sample_split=_z(16, dtype=torch.int8),
    )

    def _launch() -> None:
        collect_route_input(
            x,
            topk_weights,
            topk_ids,
            padding,
            route_buf,
            num_experts=num_experts,
            expert_begin=0,
            expert_end=num_experts,
            moment_sample_rate=1,
            hessian_sample_rate=1,
            validation_modulus=16,
            collect_routing=True,
        )
        collect_mid(
            route_vals,
            topk_weights,
            topk_ids,
            expert_map,
            padding,
            mid_buf,
            num_experts=num_experts,
            width=4,
            source_stride=4,
            moment_sample_rate=1,
            hessian_sample_rate=1,
            validation_modulus=16,
        )
        unscale_route_rows_(
            route_vals,
            topk_ids,
            expert_map,
            scales,
            num_experts=num_experts,
            scale_stride=4,
        )

    _launch()
    torch.cuda.synchronize(dev)
    for t in (
        route_buf.epoch_counter,
        route_buf.epoch,
        route_buf.tokens_routed,
        route_buf.gate_sum,
        route_buf.gate_sq_sum,
        route_buf.input_sq_sum,
        route_buf.input_weight_sum,
        route_buf.input_count,
        route_buf.sample_cursor,
        route_buf.sample_dropped,
        mid_buf.mid_sq_sum,
        mid_buf.mid_weight_sum,
        mid_buf.mid_count,
        mid_buf.sample_cursor,
        mid_buf.sample_dropped,
    ):
        t.zero_()
    route_buf.sample_experts.fill_(-9)
    mid_buf.sample_expert.fill_(-9)
    route_vals.fill_(8.0)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _launch()
    torch.cuda.synchronize(dev)

    # Route (0, 0) -> global 0 (mapped to local 0).
    # Route (0, 1) -> global 1 (mapped to poison (1<<32)+0 -> must be rejected).
    # Route (0, 2) -> global 2 (mapped to poison -(1<<33)+1 -> must be rejected).
    # All other routes -> INT64 poison IDs directly in topk_ids.
    poisoned = _poison_id_tensor(
        (m, topk), num_experts=num_experts, valid_expert=0, device=dev
    )
    poisoned[0, 1] = 1
    poisoned[0, 2] = 2
    topk_ids.copy_(poisoned)
    route_vals.fill_(8.0)
    graph.replay()
    torch.cuda.synchronize(dev)

    assert route_buf.tokens_routed.cpu().tolist() == [1, 1, 1, 0]
    assert route_buf.input_count.cpu().tolist() == [1, 1, 1, 0]
    assert mid_buf.mid_count.cpu().tolist() == [1, 0, 0, 0]
    assert int(mid_buf.sample_cursor.item()) == 1
    assert int(mid_buf.sample_expert[0].item()) == 0
    assert torch.all(route_vals[0] == 4.0)
    assert torch.all(route_vals[1:] == 8.0)

    # A global ID can be in range while its mapped row is absent on this shard.
    expert_map[1] = scales.shape[0]
    route_vals.fill_(8.0)
    graph.replay()
    torch.cuda.synchronize(dev)
    assert torch.all(route_vals[0] == 4.0)
    assert torch.all(route_vals[1:] == 8.0)


def test_ep_moe_int64_poison_captured_replay() -> None:
    """EP MoE captured CUDA-graph replay must sanitize INT64 poison IDs in 64-bit
    before narrowing into the route_ids_i32 workspace."""
    dev = require_b12x()
    from b12x.moe import ep_moe
    from b12x.preparation import PreparedCall, PreparationSession

    from .test_fused_moe import make_modelopt_weights, prepare_experts

    torch.manual_seed(20261212)
    global_e, hidden_size, intermediate_size = 4, 128, 128
    # Use direct-route small-M geometry (m <= _TC_DECODE_MAX_M=8 and m * topk <= global_e)
    # so EP MoE exercises the prepared route_ids_i32 workspace and zero-alloc Triton sanitizer.
    m, topk = 2, 2
    a = (torch.randn(m, hidden_size, device=dev) * 0.25).to(torch.bfloat16)
    dev = a.device
    weights = make_modelopt_weights(
        experts=global_e, hidden_size=hidden_size, intermediate_size=intermediate_size
    )
    global_ids = torch.tensor([0, 2])
    experts = prepare_experts(a, weights, global_ids)
    experts = getattr(experts, "_impl", experts)
    expert_map = torch.tensor([0, -1, 1, -1], dtype=torch.int32, device=dev)
    prepared_map = ep_moe.prepare_expert_map(
        expert_map,
        local_num_experts=experts.num_experts,
        global_num_experts=global_e,
        device=dev,
    )
    topk_ids = torch.full((m, topk), -1, dtype=torch.int64, device=dev)
    topk_ids[0, 0] = 2
    topk_weights = torch.full((m, topk), 0.5, dtype=torch.float32, device=dev)
    output = torch.empty_like(a)

    caps = ep_moe.Caps(
        max_tokens=m,
        num_topk=topk,
        global_num_experts=global_e,
        device=dev,
        weight_plan=experts.plan,
    )
    declaration = ep_moe.plan(
        caps,
        expert_map=prepared_map,
        invocation=ep_moe.invocation_from_tensors(
            a=a,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            output=output,
            expert_map=prepared_map,
        ),
    )
    scratch: dict[str, torch.Tensor] = {}

    def _prepare_call(state):
        spec = state.layout.scratch_specs()[0]
        scratch["value"] = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
        bound = state.bind(
            scratch=scratch["value"],
            a=a,
            experts=experts,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            output=output,
        )
        return PreparedCall(run=lambda: state.run(bound))

    session = PreparationSession(device=dev, autotune=False, compile_workers=2)
    session.prepare(
        (
            declaration.request(
                name=f"ep-int64-poison-{prepared_map.tensor.data_ptr()}",
                prepare_call=_prepare_call,
            ),
        )
    )
    binding = ep_moe.bind(
        declaration,
        scratch=scratch["value"],
        a=a,
        experts=experts,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        output=output,
    )

    assert binding.route_ids_i32 is not None
    assert binding.route_id_sanitize_launch is not None

    ref_out = binding.run().clone()
    torch.cuda.synchronize(dev)

    # Verify zero dynamic GPU allocations during warm direct-route EP execution.
    alloc_before = torch.cuda.memory_stats(dev)["allocation.all.allocated"]
    binding.run()
    torch.cuda.synchronize(dev)
    alloc_after_eager = torch.cuda.memory_stats(dev)["allocation.all.allocated"]
    assert alloc_after_eager == alloc_before, (
        f"Expected 0 dynamic GPU allocations during warm EP run, got "
        f"{alloc_after_eager - alloc_before}"
    )

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        binding.run()
    torch.cuda.synchronize(dev)

    topk_ids.copy_(
        _poison_id_tensor((m, topk), num_experts=global_e, valid_expert=2, device=dev)
    )
    output.fill_(float("nan"))
    alloc_before_replay = torch.cuda.memory_stats(dev)["allocation.all.allocated"]
    graph.replay()
    torch.cuda.synchronize(dev)
    alloc_after_replay = torch.cuda.memory_stats(dev)["allocation.all.allocated"]
    assert alloc_after_replay == alloc_before_replay, (
        f"Expected 0 dynamic GPU allocations during EP graph replay, got "
        f"{alloc_after_replay - alloc_before_replay}"
    )

    torch.testing.assert_close(output, ref_out, atol=0, rtol=0)
    assert torch.all(output[1:] == 0)
