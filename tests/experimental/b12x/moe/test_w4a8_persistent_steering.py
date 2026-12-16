"""CPU/AST contract tests, reference-math checks, and SM120 GPU parity / CUDA-graph
tests for optional inline per-token rank-1 steering in W4A8 persistent megakernels.

Keep top-level imports free of ``cutlass`` / CUDA-only modules so the host-only
AST, layout, signature, validation, and deterministic chunk-reduction math tests
run cleanly in CPU-only environments (including macOS).
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[4]
KERNELS_DIR = REPO_ROOT / "flashinfer/experimental/b12x/moe/_shared/kernels"
PL_DIR = KERNELS_DIR / "persistent_layer"

LAYOUT_PY = PL_DIR / "_layout.py"
PUSH_V2_PY = PL_DIR / "_push_v2.py"
ATTN_TAIL_PY = PL_DIR / "_attn_tail.py"
PL_INIT_PY = PL_DIR / "__init__.py"
FFN_PY = KERNELS_DIR / "w4a8_persistent_ffn.py"
LAYER_PY = KERNELS_DIR / "w4a8_persistent_layer.py"
PERSISTENT_PREP_PY = (
    REPO_ROOT / "flashinfer/experimental/b12x/moe/persistent/_preparation.py"
)

H = 5120
CHUNKS = 40
CHUNK_COLS = 128


def _parse_file(path: Path) -> tuple[str, ast.Module]:
    src = path.read_text(encoding="utf-8")
    return src, ast.parse(src, filename=str(path))


def _find_func(
    tree: ast.Module, name: str, class_name: str | None = None
) -> ast.FunctionDef:
    if class_name is None:
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == name:
                return node
    else:
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == class_name:
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == name:
                        return item
    raise AssertionError(
        f"Function {class_name + '.' if class_name else ''}{name} not found"
    )


def _extract_kwonly_defaults(fn: ast.FunctionDef) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for arg, default in zip(fn.args.kwonlyargs, fn.args.kw_defaults, strict=True):
        out[arg.arg] = None if default is None else ast.unparse(default)
    return out


def _load_validate_steering_inputs():
    """Compile and execute ``validate_steering_inputs`` directly from ``_layout.py`` without importing cutlass."""
    _, tree = _parse_file(LAYOUT_PY)
    fn_node = _find_func(tree, "validate_steering_inputs")
    mod = ast.Module(body=[fn_node], type_ignores=[])
    ast.fix_missing_locations(mod)
    ns: dict[str, Any] = {
        "torch": torch,
        "Dict": dict,
        "Tuple": tuple,
        "LAYER_HIDDEN": H,
    }
    exec(compile(mod, str(LAYOUT_PY), "exec"), ns)
    return ns["validate_steering_inputs"]


def _load_layout_builders():
    """Execute pure-Python workspace layout builders directly from ``_layout.py`` and ``w4a8_persistent_ffn.py``."""
    _, lay_tree = _parse_file(LAYOUT_PY)
    _, ffn_tree = _parse_file(FFN_PY)

    def _align_up(x: int, align: int) -> int:
        return ((x + align - 1) // align) * align

    import functools
    from types import MappingProxyType

    lay_fn = _find_func(lay_tree, "_persistent_layer_workspace_layout_cached")
    lay_mod = ast.Module(body=[lay_fn], type_ignores=[])
    ast.fix_missing_locations(lay_mod)
    lay_ns: dict[str, Any] = {
        "functools": functools,
        "Mapping": dict,
        "Dict": dict,
        "Tuple": tuple,
        "MappingProxyType": MappingProxyType,
        "align_up": _align_up,
        "LAYER_HIDDEN": H,
        "LAYER_HIDDEN_K128": H // 128,
        "LAYER_HIDDEN_K32": H // 32,
        "LAYER_MIX_STRIDE": 32,
        "LAYER_MAX_WOB_KPARTS": 6,
        "LAYER_INTER_SF_ROW_STRIDE": 128,
        "LAYER_SH_GU_SPLIT_K": 4,
        "PUSH_V2_CHUNKS": CHUNKS,
        "CTRL_WORDS": 36,
        "aligned_workspace_layout_oa": lambda inter, oa: 3072 if (inter == 768 and oa < 3072) else oa,
    }
    exec(compile(lay_mod, str(LAYOUT_PY), "exec"), lay_ns)

    ffn_fn = _find_func(ffn_tree, "_build_workspace_layout")
    ffn_mod = ast.Module(body=[ffn_fn], type_ignores=[])
    ast.fix_missing_locations(ffn_mod)
    ffn_ns: dict[str, Any] = {
        "align_up": _align_up,
        "PERSISTENT_FFN_INTER": 576,
        "PERSISTENT_FFN_SUPPORTED_INTERS": (576, 768, 1152),
        "PERSISTENT_FFN_SUPPORTED_MAX_ROWS": (8, 16, 96),
        "PERSISTENT_FFN_MAX_TOPK": 6,
        "PERSISTENT_FFN_MAX_EXPERTS": 384,
        "PERSISTENT_FFN_SH_GU_SPLIT_K": 4,
        "PERSISTENT_FFN_HIDDEN": H,
        "PERSISTENT_FFN_HIDDEN_K128": H // 128,
        "PERSISTENT_FFN_FC2_OUT_TILES": CHUNKS,
        "_INTER_SF_ROW_STRIDE": 128,
        "_CTRL_WORDS": 24,
    }
    exec(compile(ffn_mod, str(FFN_PY), "exec"), ffn_ns)
    return lay_ns["_persistent_layer_workspace_layout_cached"], ffn_ns[
        "_build_workspace_layout"
    ]


def _bf16_ulp_diff(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Signed-magnitude ordered BF16 ULP distance between two BF16 tensors."""
    assert a.dtype == torch.bfloat16 and b.dtype == torch.bfloat16
    ua = a.view(torch.uint16).to(torch.int32)
    ub = b.view(torch.uint16).to(torch.int32)
    oa = torch.where((ua & 0x8000) != 0, 0x8000 - (ua & 0x7FFF), ua + 0x8000)
    ob = torch.where((ub & 0x8000) != 0, 0x8000 - (ub & 0x7FFF), ub + 0x8000)
    return (oa - ob).abs()


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(
        torch.nn.functional.cosine_similarity(
            a.float().flatten().unsqueeze(0),
            b.float().flatten().unsqueeze(0),
        ).item()
    )


def _combine_shared_and_route_slot_order(
    shared_bf16: torch.Tensor, route_bf16: torch.Tensor
) -> torch.Tensor:
    """Sum shared_out + route_out in deterministic kernel slot order (0..top_k-1)."""
    acc = shared_bf16.to(torch.float32)
    for k_i in range(route_bf16.shape[1]):
        acc = acc + route_bf16[:, k_i, :].to(torch.float32)
    return acc.to(torch.bfloat16)


def _sim_kernel_chunked_dot(x_bf16: torch.Tensor, d_f32: torch.Tensor) -> torch.Tensor:
    """Bit-accurate simulation of the kernel's 40x128 deterministic FP32 dot reduction.

    Matches:
      1. 16 lanes per subwarp, each summing 8 cols as
         ``((x0*d0 + x1*d1) + (x2*d2 + x3*d3)) + ((x4*d4 + x5*d5) + (x6*d6 + x7*d7))``
      2. 16-lane butterfly sum (offsets 1, 2, 4, 8) -> ``steer_dot_chunks[tok, chunk_k]``
      3. ``finalize_steer_coeffs``: lane ``v in 0..15`` sums ``chunks[v] + chunks[v+16]``
         (+ ``chunks[v+32]`` for ``v < 8``), then 16-lane butterfly (offsets 1, 2, 4, 8).
    """
    m = x_bf16.shape[0]
    xf = x_bf16.to(torch.float32).reshape(m, CHUNKS, 16, 8)
    df = d_f32.to(torch.float32).reshape(1, CHUNKS, 16, 8)
    p = xf * df
    lane_sum = ((p[..., 0] + p[..., 1]) + (p[..., 2] + p[..., 3])) + (
        (p[..., 4] + p[..., 5]) + (p[..., 6] + p[..., 7])
    )  # [m, 40, 16]
    # 16-lane butterfly reduction (offsets 1, 2, 4, 8)
    s = lane_sum
    for step in (1, 2, 4, 8):
        idx = torch.arange(16, device=s.device) ^ step
        s = s + s[:, :, idx]
    chunks = s[:, :, 0]  # [m, 40]

    # 40-chunk reduction in finalize_steer_coeffs
    v = chunks[:, :16] + chunks[:, 16:32]
    v = v.clone()
    v[:, :8] = v[:, :8] + chunks[:, 32:40]
    for step in (1, 2, 4, 8):
        idx = torch.arange(16, device=v.device) ^ step
        v = v + v[:, idx]
    return v[:, 0]


def _ref_steer_point1(
    y_attn_bf16: torch.Tensor,
    steer_scale: torch.Tensor,
    steer_alpha: torch.Tensor,
    steer_dir: torch.Tensor,
    steer_gain_delta: torch.Tensor,
    *,
    use_chunked_dot: bool = False,
) -> torch.Tensor:
    """Reference Point-1 (attention output y_attn) steering matching hyperflare-recipes."""
    s = steer_scale.reshape(-1).to(torch.float32)
    alpha = steer_alpha.reshape(()).to(torch.float32)
    d = steer_dir.to(torch.float32)
    g = steer_gain_delta.to(torch.float32)
    out = y_attn_bf16.clone()
    active = s != 0.0
    if not bool(active.any().item()):
        return out
    y_act = y_attn_bf16[active]
    s_act = s[active]
    if use_chunked_dot:
        c = _sim_kernel_chunked_dot(y_act, d)
    else:
        c = (y_act.to(torch.float32) * d.unsqueeze(0)).sum(dim=-1)
    coeff = (s_act * alpha) * c
    y_steered = (
        (y_act.to(torch.float32) - coeff.unsqueeze(-1) * d.unsqueeze(0))
        * (1.0 + s_act.unsqueeze(-1) * g.unsqueeze(0))
    ).to(torch.bfloat16)
    out[active] = y_steered
    return out


def _ref_steer_point2(
    shared_out_bf16: torch.Tensor,
    steer_scale: torch.Tensor,
    steer_alpha: torch.Tensor,
    steer_dir: torch.Tensor,
    *,
    use_chunked_dot: bool = False,
) -> torch.Tensor:
    """Reference Point-2 (shared expert ONLY) steering matching hyperflare-recipes."""
    s = steer_scale.reshape(-1).to(torch.float32)
    alpha = steer_alpha.reshape(()).to(torch.float32)
    d = steer_dir.to(torch.float32)
    out = shared_out_bf16.clone()
    active = s != 0.0
    if not bool(active.any().item()):
        return out
    sh_act = shared_out_bf16[active]
    s_act = s[active]
    if use_chunked_dot:
        c = _sim_kernel_chunked_dot(sh_act, d)
    else:
        c = (sh_act.to(torch.float32) * d.unsqueeze(0)).sum(dim=-1)
    coeff = (s_act * alpha) * c
    sh_steered = (sh_act.to(torch.float32) - coeff.unsqueeze(-1) * d.unsqueeze(0)).to(
        torch.bfloat16
    )
    out[active] = sh_steered
    return out


# =============================================================================
# 1. Host-only AST, SMEM, CTRL_WORDS, Workspace, Signature & DCE Contract Tests
# =============================================================================


def test_steering_ast_prologue_dce_warp_convergence_and_abi_cpu() -> None:
    """Verify PR #479 mutable-prologue ordering, const_expr DCE, warp-convergent shuffles,
    SMEM metadata layout (0 B growth, <= 24 KiB/CTA), CTRL_WORDS reuse, and PR #2 ABI signatures."""
    for path in (LAYOUT_PY, PUSH_V2_PY, ATTN_TAIL_PY, PL_INIT_PY, FFN_PY, LAYER_PY):
        _parse_file(path)

    layer_src, layer_tree = _parse_file(LAYER_PY)
    ffn_src, ffn_tree = _parse_file(FFN_PY)
    _, lay_tree = _parse_file(LAYOUT_PY)
    _, attn_tree = _parse_file(ATTN_TAIL_PY)
    _, push_tree = _parse_file(PUSH_V2_PY)

    # 1. PR #479 mutable-prologue ordering: steer_scale & steer_alpha reads and SMEM writes
    #    must stay strictly AFTER griddepcontrol_wait() and BEFORE sync_threads().
    for name, src, tree, cls_name in (
        (
            "W4A8PersistentLayerMegakernel",
            layer_src,
            layer_tree,
            "W4A8PersistentLayerMegakernel",
        ),
        (
            "W4A8PersistentFFNMegakernel",
            ffn_src,
            ffn_tree,
            "W4A8PersistentFFNMegakernel",
        ),
    ):
        kfn = _find_func(tree, "kernel", cls_name)
        ksrc = ast.get_source_segment(src, kfn)
        assert ksrc is not None
        wait_pos = ksrc.index("cute.arch.griddepcontrol_wait()")
        sync_pos = ksrc.index("cute.arch.sync_threads()", wait_pos)
        assert ksrc.index("load_peer_bases(pp_base)") < wait_pos, name
        for sym in (
            "PUSH_V2_CTRL_EPOCH_W1_OFF",
            "self._ws_off_epoch",
            "get_ptr_as_int64(num_valid_tokens",
            "get_ptr_as_int64(positions",
            "get_ptr_as_int64(steer_scale",
            "get_ptr_as_int64(steer_alpha",
            "st_shared_i32(smem_mlive, tight_live)",
            "st_shared_i32(smem_any_steered, any_st)",
            "st_shared_f32(smem_steer_alpha, s_alpha)",
            "st_shared_i32(smem_tok_steered + Int32(0)",
        ):
            pos = ksrc.index(sym)
            assert wait_pos < pos < sync_pos, (
                f"{name}: {sym} must lie between griddepcontrol_wait() and sync_threads()"
            )
        if cls_name == "W4A8PersistentLayerMegakernel":
            w0_pos = ksrc.index("PUSH_V2_CTRL_EPOCH_W0_OFF")
            assert wait_pos < w0_pos < sync_pos

    # 2. Exact Follow-up PR 2 public callable signatures (no **kwargs).
    for fn_node, required_defaults, forbidden in (
        (
            _find_func(layer_tree, "compile_w4a8_persistent_layer"),
            {"steer_enabled": "False"},
            {"steer_scale", "steer_alpha", "steer_dir", "steer_gain_delta"},
        ),
        (
            _find_func(layer_tree, "launch_w4a8_persistent_layer"),
            {
                "steer_scale": "None",
                "steer_alpha": "None",
                "steer_dir": "None",
                "steer_gain_delta": "None",
                "steer_enabled": "None",
            },
            set(),
        ),
        (
            _find_func(ffn_tree, "compile_w4a8_persistent_ffn"),
            {"steer_enabled": "False"},
            {"steer_scale", "steer_alpha", "steer_dir", "steer_gain_delta"},
        ),
        (
            _find_func(ffn_tree, "launch_w4a8_persistent_ffn"),
            {
                "steer_scale": "None",
                "steer_alpha": "None",
                "steer_dir": "None",
                "steer_enabled": "None",
            },
            {"steer_gain_delta"},
        ),
        (
            _find_func(layer_tree, "__init__", "W4A8PersistentLayerMegakernel"),
            {"steer_enabled": "False"},
            set(),
        ),
        (
            _find_func(ffn_tree, "__init__", "W4A8PersistentFFNMegakernel"),
            {"steer_enabled": "False"},
            set(),
        ),
    ):
        assert fn_node.args.kwarg is None, f"{fn_node.name} must not use **kwargs"
        kw_defaults = _extract_kwonly_defaults(fn_node)
        for param, default_str in required_defaults.items():
            assert param in kw_defaults, f"{fn_node.name} missing parameter {param}"
            assert kw_defaults[param] == default_str, (
                f"{fn_node.name}.{param}: expected default {default_str}, got {kw_defaults[param]}"
            )
        for param in forbidden:
            assert param not in kw_defaults, (
                f"{fn_node.name} must not accept unexpected param {param}"
            )

    # 3. KernelCompileSpec version bumps & cache-key / compiled-meta inclusion (AST-checked).
    def _find_compile_spec_version(tree: ast.Module, spec_name: str) -> int:
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "KernelCompileSpec"
                and node.func.attr == "from_key"
                and len(node.args) >= 2
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value == spec_name
                and isinstance(node.args[1], ast.Constant)
                and isinstance(node.args[1].value, int)
            ):
                return node.args[1].value
        raise AssertionError(
            f"KernelCompileSpec.from_key({spec_name!r}, ...) not found"
        )

    def _has_dict_entry(tree: ast.AST, key_str: str, value_src: str) -> bool:
        for node in ast.walk(tree):
            if isinstance(node, ast.Dict):
                for k, v in zip(node.keys, node.values, strict=True):
                    if (
                        isinstance(k, ast.Constant)
                        and k.value == key_str
                        and ast.unparse(v) == value_src
                    ):
                        return True
        return False

    assert _find_compile_spec_version(ffn_tree, "moe.w4a8.persistent_ffn") >= 36
    assert _find_compile_spec_version(layer_tree, "moe.w4a8.persistent_layer") >= 38
    assert _has_dict_entry(ffn_tree, "steer_enabled", "bool(steer_enabled)")
    assert _has_dict_entry(layer_tree, "steer_enabled", "bool(steer_enabled)")
    assert _has_dict_entry(ffn_tree, "steer_enabled", "bool(resolved_steer_enabled)")
    assert _has_dict_entry(layer_tree, "steer_enabled", "bool(resolved_steer_enabled)")

    # Verify steer_gain_delta uses 4-byte alignment (matching 32-bit scalar loads) and
    # both launch wrappers enforce require_cuda=True on validate_steering_inputs.
    compile_layer_cached = _find_func(
        layer_tree, "_compile_w4a8_persistent_layer_cached"
    )
    gain_ptr_assigns = [
        ast.unparse(node.value)
        for node in ast.walk(compile_layer_cached)
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and ast.unparse(node.targets[0]) == "ptrs[48]"
    ]
    assert gain_ptr_assigns == ["dummy(4)"]
    launch_layer_fn = _find_func(layer_tree, "launch_w4a8_persistent_layer")
    launch_gain_ptrs = [
        ast.unparse(node)
        for node in ast.walk(launch_layer_fn)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_tensor_ptr"
        and len(node.args) >= 1
        and ast.unparse(node.args[0]) == "steer_gain_delta_t"
    ]
    assert launch_gain_ptrs == ["_tensor_ptr(steer_gain_delta_t, 4)"]
    for launch_fn in (
        launch_layer_fn,
        _find_func(ffn_tree, "launch_w4a8_persistent_ffn"),
    ):
        val_calls = [
            node
            for node in ast.walk(launch_fn)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "validate_steering_inputs"
        ]
        assert len(val_calls) == 1
        kw_map = {kw.arg: ast.unparse(kw.value) for kw in val_calls[0].keywords}
        assert kw_map.get("require_cuda") == "True", launch_fn.name

    # 4. SMEM metadata offsets: strictly disjoint inside [union..union+128), 0 B SMEM growth.
    #    Both Layer and FFN share W4A8PersistentFFNMegakernel._init_smem_meta_offsets.
    expected_smem_offsets = {
        "_smem_flag_off": 0,
        "_smem_task0_off": 4,
        "_smem_epoch_off": 8,
        "_smem_mlive_off": 12,
        "_smem_epoch_w1_off": 16,
        "_smem_batch_end_off": 20,
        "_smem_fc1_ready_off": 24,
        "_smem_tok_valid_off": 32,
        "_smem_task_p0_off": 48,
        "_smem_task_rt_off": 52,
        "_smem_task_sh1_off": 56,
        "_smem_task_fc1_off": 60,
        "_smem_task_sh2_off": 64,
        "_smem_task_fc2_off": 68,
        "_smem_any_steered_off": 72,
        "_smem_steer_alpha_off": 76,
        "_smem_tok_steered_off": 80,
        "_smem_meta_end": 128,
    }
    meta_fn = _find_func(ffn_tree, "_init_smem_meta_offsets", "W4A8PersistentFFNMegakernel")
    assigned: dict[str, int] = {}
    for node in ast.walk(meta_fn):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Attribute)
            and isinstance(node.targets[0].value, ast.Name)
            and node.targets[0].value.id == "self"
            and node.targets[0].attr in expected_smem_offsets
        ):
            val = node.value
            assert (
                isinstance(val, ast.BinOp)
                and isinstance(val.op, ast.Add)
                and isinstance(val.right, ast.Constant)
                and isinstance(val.right.value, int)
            )
            assigned[node.targets[0].attr] = val.right.value
    assert assigned == expected_smem_offsets, f"_init_smem_meta_offsets: {assigned}"

    # Verify byte intervals inside the 128 B SMEM metadata block are pairwise disjoint.
    intervals = [
        ("flag", 0, 4),
        ("task0", 4, 8),
        ("epoch", 8, 12),
        ("mlive", 12, 16),
        ("epoch_w1", 16, 20),
        ("batch_end", 20, 24),
        ("fc1_ready", 24, 28),
        ("tok_valid", 32, 44),
        ("task_p0", 48, 52),
        ("task_rt", 52, 56),
        ("task_sh1", 56, 60),
        ("task_fc1", 60, 64),
        ("task_sh2", 64, 68),
        ("task_fc2", 68, 72),
        ("any_steered", 72, 76),
        ("steer_alpha", 76, 80),
        ("tok_steered", 80, 92),
    ]
    for i in range(len(intervals)):
        n1, s1, e1 = intervals[i]
        assert 0 <= s1 < e1 <= 128 and s1 % 4 == 0
        for j in range(i + 1, len(intervals)):
            n2, s2, e2 = intervals[j]
            assert e1 <= s2 or e2 <= s1, f"SMEM overlap between {n1} and {n2}"

    # Verify worst-case SMEM total <= 24576 B (2 CTAs/SM in 48 KiB SMEM carve-out).
    for union_bytes in (4096, 8192, 16384, 20480):
        for inter in (576, 768, 1152):
            inter_k128_ceil = (inter + 127) // 128
            meta_end = union_bytes + 128
            csf_total = meta_end + 768 + max(2048, inter_k128_ceil * 256)
            assert meta_end % 128 == 0
            assert csf_total <= 24576

    # 5. CTRL_WORDS reuse: zero extra CTRL_WORDS, all steering slots < CTRL_WORDS - 1 (reset on exit).
    ctrl_consts: dict[str, int] = {}
    for node in lay_tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id.startswith("CTRL_")
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, int)
        ):
            ctrl_consts[node.targets[0].id] = node.value.value
    assert ctrl_consts["CTRL_WORDS"] == 36
    assert ctrl_consts["CTRL_EPOCH"] == 35
    assert ctrl_consts["CTRL_ATTN_STEER_DONE"] == 6
    assert ctrl_consts["CTRL_ATTN_STEER_READY"] == 7
    assert ctrl_consts["CTRL_FC1_ALL_DONE"] == 10
    assert ctrl_consts["CTRL_SH_STEER_READY"] == 31
    non_size = {k: v for k, v in ctrl_consts.items() if k != "CTRL_WORDS"}
    assert len(set(non_size.values())) == len(non_size), (
        f"Duplicate CTRL_* word index: {non_size}"
    )
    for k in ("CTRL_ATTN_STEER_DONE", "CTRL_ATTN_STEER_READY", "CTRL_SH_STEER_READY"):
        assert 0 <= ctrl_consts[k] < ctrl_consts["CTRL_WORDS"] - 1

    # FFN standalone _CTRL_WORDS == 24 and _ws_off_sh_steer_ready == ctrl + 19*4 (< 23*4),
    # with no dead _ws_off_attn_steer_* sentinels on W4A8PersistentFFNMegakernel.
    ffn_ctrl_words_vals = [
        node.value.value
        for node in ffn_tree.body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "_CTRL_WORDS"
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, int)
    ]
    assert ffn_ctrl_words_vals == [24]
    ffn_init = _find_func(ffn_tree, "__init__", "W4A8PersistentFFNMegakernel")
    ffn_ctrl_slots: dict[str, int] = {}
    ffn_assigned_attrs: set[str] = set()
    for node in ast.walk(ffn_init):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Attribute)
            and isinstance(node.targets[0].value, ast.Name)
            and node.targets[0].value.id == "self"
        ):
            attr = node.targets[0].attr
            ffn_assigned_attrs.add(attr)
            val = node.value
            if (
                isinstance(val, ast.BinOp)
                and isinstance(val.op, ast.Add)
                and ast.unparse(val.left) == "self._ws_off_ctrl"
                and isinstance(val.right, ast.BinOp)
                and isinstance(val.right.op, ast.Mult)
                and isinstance(val.right.left, ast.Constant)
                and isinstance(val.right.left.value, int)
                and isinstance(val.right.right, ast.Constant)
                and val.right.right.value == 4
            ):
                ffn_ctrl_slots[attr] = val.right.left.value
    assert ffn_ctrl_slots["_ws_off_sh_steer_ready"] == 19
    assert 0 <= ffn_ctrl_slots["_ws_off_sh_steer_ready"] < ffn_ctrl_words_vals[0] - 1
    assert len(set(ffn_ctrl_slots.values())) == len(ffn_ctrl_slots)
    assert "_ws_off_attn_steer_done" not in ffn_assigned_attrs
    assert "_ws_off_attn_steer_ready" not in ffn_assigned_attrs

    # 6. Compile-time DCE: every steering block inside device functions is guarded by const_expr,
    #    and run_owna_slice delegates both (>=4 and <4) paths to _apply_point1_steer.
    for fn_node, expected_guard in (
        (_find_func(attn_tree, "run_xa_chunk"), "cutlass.const_expr(steer_enabled)"),
        (
            _find_func(attn_tree, "_apply_point1_steer"),
            "cutlass.const_expr(steer_enabled)",
        ),
        (_find_func(attn_tree, "run_owna_slice"), "cutlass.const_expr(steer_enabled)"),
        (
            _find_func(
                ffn_tree, "_run_shared_down_tile", "W4A8PersistentFFNMegakernel"
            ),
            "cutlass.const_expr(self.steer_enabled)",
        ),
        (
            _find_func(ffn_tree, "_sum_local_chunk_vec", "W4A8PersistentFFNMegakernel"),
            "cutlass.const_expr(self.steer_enabled)",
        ),
        (
            _find_func(ffn_tree, "_run_xf_chunk", "W4A8PersistentFFNMegakernel"),
            "cutlass.const_expr(self.steer_enabled)",
        ),
    ):
        guards = [
            ast.unparse(node.test)
            for node in ast.walk(fn_node)
            if isinstance(node, ast.If)
        ]
        assert expected_guard in guards, (
            f"{fn_node.name} missing compile-time DCE guard {expected_guard}"
        )
    owna_point1_calls = [
        node
        for node in ast.walk(_find_func(attn_tree, "run_owna_slice"))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_apply_point1_steer"
    ]
    assert len(owna_point1_calls) == 2

    # 7. Warp-convergence AST check: every shuffle_sync_bfly in steering reductions sits
    #    outside per-thread `if active` / `if steered` branches (counted strictly within
    #    the steering subtree rather than across unrelated code in the enclosing function).
    def _assert_bfly_not_under_divergent_if(
        fn_node: ast.FunctionDef, steering_guard: str | None = None
    ) -> None:
        if steering_guard is None:
            roots: list[ast.AST] = [fn_node]
        else:
            roots = [
                node
                for node in ast.walk(fn_node)
                if isinstance(node, ast.If) and ast.unparse(node.test) == steering_guard
            ]
            assert roots, f"{fn_node.name}: missing steering guard {steering_guard}"

        bfly_count = 0

        def _walk(node: ast.AST, in_divergent: bool) -> None:
            nonlocal bfly_count
            if isinstance(node, ast.If):
                test_s = ast.unparse(node.test)
                div = in_divergent or any(
                    tok in test_s
                    for tok in ("active", "steered", "vec", "lane", "tok <")
                )
                # CTA-uniform `smem_any_steered` / `any_steered` / `smem_flag` / `const_expr` are NOT divergent.
                if (
                    "smem_any_steered" in test_s
                    or "any_steered" in test_s
                    or "smem_flag" in test_s
                    or "const_expr" in test_s
                ):
                    div = in_divergent
                for child in node.body:
                    _walk(child, div)
                for child in node.orelse:
                    _walk(child, div)
                return
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "shuffle_sync_bfly"
            ):
                bfly_count += 1
                assert not in_divergent, (
                    f"{fn_node.name}: shuffle_sync_bfly found inside divergent branch!"
                )
            for child in ast.iter_child_nodes(node):
                _walk(child, in_divergent)

        for root in roots:
            _walk(root, False)
        assert bfly_count == 4, (
            f"{fn_node.name}: expected 4 butterfly shuffle stages (1,2,4,8), got {bfly_count}"
        )

    _assert_bfly_not_under_divergent_if(_find_func(push_tree, "finalize_steer_coeffs"))
    _assert_bfly_not_under_divergent_if(
        _find_func(attn_tree, "run_xa_chunk"),
        steering_guard="cutlass.const_expr(steer_enabled)",
    )
    _assert_bfly_not_under_divergent_if(
        _find_func(ffn_tree, "_run_shared_down_tile", "W4A8PersistentFFNMegakernel"),
        steering_guard="cutlass.const_expr(self.steer_enabled)",
    )

    # 8. Backward compatibility of run_xa_chunk / run_owna_slice for trellismx_persistent_layer.py.
    for fn_name in ("run_xa_chunk", "run_owna_slice"):
        fn_node = _find_func(attn_tree, fn_name)
        kw_defaults = _extract_kwonly_defaults(fn_node)
        assert kw_defaults["steer_enabled"] == "False"
        for k, v in kw_defaults.items():
            if "steer" in k or k == "smem_flag":
                assert v is not None, f"{fn_name}.{k} must have a default value"


def test_workspace_layout_steer_buffers_disjoint_and_aligned_cpu() -> None:
    """Verify steer_dot_chunks and steer_coeff are 128B-aligned, strictly disjoint,
    and add ~1.4/2.6/15.4 KiB across max_rows in {8, 16, 96}."""
    layer_layout_fn, ffn_layout_fn = _load_layout_builders()

    for inter in (576, 768, 1152):
        for mr in (8, 16, 96):
            ffn_lay = ffn_layout_fn(inter, mr)
            assert ffn_lay["steer_dot_chunks"][1] == mr * CHUNKS * 4
            assert ffn_lay["steer_coeff"][1] == mr * 4
            assert ffn_lay["steer_dot_chunks"][0] % 128 == 0
            assert ffn_lay["steer_coeff"][0] % 128 == 0
            _assert_layout_disjoint(ffn_lay)

            oa = {576: 2048, 768: 3072, 1152: 4096}[inter]
            for full_tail in (False, True):
                lay = layer_layout_fn(inter, mr, oa, full_tail)
                assert lay["steer_dot_chunks"][1] == mr * CHUNKS * 4
                assert lay["steer_coeff"][1] == mr * 4
                assert lay["steer_dot_chunks"][0] % 128 == 0
                assert lay["steer_coeff"][0] % 128 == 0
                _assert_layout_disjoint(lay)


def _assert_layout_disjoint(layout: dict[str, tuple[int, int]]) -> None:
    total = layout["total"][1]
    assert total % 128 == 0
    active = [
        (name, off, off + sz)
        for name, (off, sz) in layout.items()
        if name != "total" and sz > 0
    ]
    active.sort(key=lambda item: item[1])
    for idx, (name, start, end) in enumerate(active):
        assert 0 <= start < end <= total, f"{name} [{start}, {end}) out of [0, {total})"
        if idx + 1 < len(active):
            nxt_name, nxt_start, _ = active[idx + 1]
            assert end <= nxt_start, (
                f"Workspace overlap: {name} [{start}, {end}) overlaps {nxt_name} at {nxt_start}"
            )


def test_validate_steering_inputs_contracts_cpu() -> None:
    """Verify validate_steering_inputs handles disabled, inferred, explicit, padded, and invalid inputs."""
    validate = _load_validate_steering_inputs()
    dummy = torch.empty((16,), dtype=torch.uint8)
    s_1d = torch.zeros((8,), dtype=torch.float32)
    s_2d = torch.zeros((8, 1), dtype=torch.float32)
    s_pad = torch.zeros((16,), dtype=torch.float32)
    alpha_1 = torch.tensor([1.0], dtype=torch.float32)
    alpha_0 = torch.tensor(1.0, dtype=torch.float32)
    d_vec = torch.zeros((H,), dtype=torch.float32)
    g_vec = torch.zeros((H,), dtype=torch.float32)

    # Disabled (None or explicit False)
    for flag in (None, False):
        en, a, b, c, d = validate(
            steer_enabled=flag,
            steer_scale=None,
            steer_alpha=None,
            steer_dir=None,
            steer_gain_delta=None,
            require_gain_delta=True,
            m_tokens=8,
            dummy=dummy,
        )
        assert en is False
        assert a is dummy and b is dummy and c is dummy and d is dummy

    # Enabled via inference (steer_enabled=None) and explicit True, both (M,) and (M, 1) and padded
    for flag in (None, True):
        for scale_t in (s_1d, s_2d, s_pad):
            for alpha_t in (alpha_1, alpha_0):
                en, a, b, c, g = validate(
                    steer_enabled=flag,
                    steer_scale=scale_t,
                    steer_alpha=alpha_t,
                    steer_dir=d_vec,
                    steer_gain_delta=g_vec,
                    require_gain_delta=True,
                    m_tokens=8,
                    dummy=dummy,
                )
                assert en is True
                assert a is scale_t and b is alpha_t and c is d_vec and g is g_vec

    # 4-byte-aligned (non-16-byte-aligned) slice is accepted for steer_gain_delta
    # (32-bit scalar loads) and rejected for steer_dir (128-bit float4 loads).
    buf = torch.zeros((H + 4,), dtype=torch.float32)
    off4 = next(i for i in range(4) if (buf[i : i + H].data_ptr() % 16) != 0)
    g_align4 = buf[off4 : off4 + H]
    assert g_align4.data_ptr() % 4 == 0 and g_align4.data_ptr() % 16 != 0
    en, a, b, c, g = validate(
        steer_enabled=True,
        steer_scale=s_1d,
        steer_alpha=alpha_1,
        steer_dir=d_vec,
        steer_gain_delta=g_align4,
        require_gain_delta=True,
        m_tokens=8,
        dummy=dummy,
    )
    assert en is True and g is g_align4
    with pytest.raises(ValueError, match="16-byte aligned"):
        validate(
            steer_enabled=True,
            steer_scale=s_1d,
            steer_alpha=alpha_1,
            steer_dir=g_align4,
            require_gain_delta=False,
            m_tokens=8,
            dummy=dummy,
        )

    # ffn_only mode (require_gain_delta=False): gain_delta may be omitted -> dummy,
    # and passing steer_gain_delta is explicitly rejected instead of silently ignored.
    en, a, b, c, g = validate(
        steer_enabled=True,
        steer_scale=s_1d,
        steer_alpha=alpha_1,
        steer_dir=d_vec,
        steer_gain_delta=None,
        require_gain_delta=False,
        m_tokens=8,
        dummy=dummy,
    )
    assert en is True and g is dummy
    with pytest.raises(
        ValueError,
        match="steer_gain_delta is only supported when require_gain_delta=True",
    ):
        validate(
            steer_enabled=True,
            steer_scale=s_1d,
            steer_alpha=alpha_1,
            steer_dir=d_vec,
            steer_gain_delta=g_vec,
            require_gain_delta=False,
            m_tokens=8,
            dummy=dummy,
        )

    # Device mismatch (meta vs cpu) and require_cuda=True on CPU tensors
    meta_kwargs = {
        "steer_scale": torch.empty((8,), dtype=torch.float32, device="meta"),
        "steer_alpha": torch.empty((1,), dtype=torch.float32, device="meta"),
        "steer_dir": torch.empty((H,), dtype=torch.float32, device="meta"),
        "steer_gain_delta": torch.empty((H,), dtype=torch.float32, device="meta"),
    }
    base_kwargs = {
        "steer_scale": s_1d,
        "steer_alpha": alpha_1,
        "steer_dir": d_vec,
        "steer_gain_delta": g_vec,
    }
    for bad_name, bad_tensor in meta_kwargs.items():
        kw = dict(base_kwargs)
        kw[bad_name] = bad_tensor
        with pytest.raises(ValueError, match=f"{bad_name} must be on device cpu"):
            validate(
                steer_enabled=True,
                require_gain_delta=True,
                m_tokens=8,
                dummy=dummy,
                **kw,
            )
    with pytest.raises(ValueError, match="must be a CUDA tensor"):
        validate(
            steer_enabled=True,
            require_gain_delta=True,
            require_cuda=True,
            m_tokens=8,
            dummy=dummy,
            **base_kwargs,
        )

    # Fail-closed checks
    with pytest.raises(ValueError, match="cannot be provided when steer_enabled=False"):
        validate(
            steer_enabled=False,
            steer_scale=s_1d,
            steer_alpha=alpha_1,
            steer_dir=d_vec,
            steer_gain_delta=g_vec,
            require_gain_delta=True,
            m_tokens=8,
            dummy=dummy,
        )
    with pytest.raises(ValueError, match="inline steering requires tensors"):
        validate(
            steer_enabled=True,
            steer_scale=s_1d,
            steer_alpha=alpha_1,
            steer_dir=d_vec,
            steer_gain_delta=None,
            require_gain_delta=True,
            m_tokens=8,
            dummy=dummy,
        )
    with pytest.raises(ValueError, match="inline steering requires tensors"):
        validate(
            steer_enabled=None,
            steer_scale=s_1d,
            steer_alpha=None,
            steer_dir=None,
            steer_gain_delta=None,
            require_gain_delta=False,
            m_tokens=8,
            dummy=dummy,
        )
    with pytest.raises(ValueError, match="steer_scale"):
        validate(
            steer_enabled=True,
            steer_scale=torch.zeros((8,), dtype=torch.bfloat16),
            steer_alpha=alpha_1,
            steer_dir=d_vec,
            require_gain_delta=False,
            m_tokens=8,
            dummy=dummy,
        )
    with pytest.raises(ValueError, match="steer_scale"):
        validate(
            steer_enabled=True,
            steer_scale=torch.zeros((4,), dtype=torch.float32),
            steer_alpha=alpha_1,
            steer_dir=d_vec,
            require_gain_delta=False,
            m_tokens=8,
            dummy=dummy,
        )
    with pytest.raises(ValueError, match="steer_alpha"):
        validate(
            steer_enabled=True,
            steer_scale=s_1d,
            steer_alpha=torch.zeros((2,), dtype=torch.float32),
            steer_dir=d_vec,
            require_gain_delta=False,
            m_tokens=8,
            dummy=dummy,
        )
    with pytest.raises(ValueError, match="steer_dir"):
        validate(
            steer_enabled=True,
            steer_scale=s_1d,
            steer_alpha=alpha_1,
            steer_dir=torch.zeros((H - 1,), dtype=torch.float32),
            require_gain_delta=False,
            m_tokens=8,
            dummy=dummy,
        )
    with pytest.raises(ValueError, match="steer_gain_delta"):
        validate(
            steer_enabled=True,
            steer_scale=s_1d,
            steer_alpha=alpha_1,
            steer_dir=d_vec,
            steer_gain_delta=torch.zeros((H,), dtype=torch.bfloat16),
            require_gain_delta=True,
            m_tokens=8,
            dummy=dummy,
        )


def test_persistent_plan_rejects_steering_kwargs_early_cpu() -> None:
    """Verify planned b12x.moe.persistent bind() and run_direct() fail closed early
    on any steer_* kwarg rather than failing late inside validate_compiled_meta."""
    _, prep_tree = _parse_file(PERSISTENT_PREP_PY)
    unsupported_assign = next(
        node
        for node in prep_tree.body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "_UNSUPPORTED_STEER_KWARGS"
    )
    reject_fn = _find_func(prep_tree, "_reject_steering_kwargs")
    bind_fn = _find_func(prep_tree, "bind", "_PersistentState")
    run_direct_fn = _find_func(prep_tree, "run_direct", "_PersistentState")

    # Strip type annotations on extracted functions so exec works without importing cutlass/b12x.
    stub_cls = ast.ClassDef(
        name="_StubState",
        bases=[],
        keywords=[],
        body=[bind_fn, run_direct_fn],
        decorator_list=[],
    )
    mod = ast.Module(body=[unsupported_assign, reject_fn, stub_cls], type_ignores=[])
    ast.fix_missing_locations(mod)

    called: list[str] = []

    def _forbidden_launch(*_args, **_kwargs):
        called.append("launch")
        raise AssertionError(
            "launch_* must not be reached when steer_* kwargs are passed"
        )

    ns: dict[str, Any] = {
        "Any": Any,
        "Plan": object,
        "Binding": dict,
        "MappingProxyType": dict,
        "torch": torch,
        "launch_w4a8_persistent_ffn": _forbidden_launch,
        "launch_w4a8_persistent_layer": _forbidden_launch,
        "launch_trellismx_pre_ffn": _forbidden_launch,
        "launch_trellismx_post_ffn": _forbidden_launch,
    }
    exec(compile(mod, str(PERSISTENT_PREP_PY), "exec"), ns)

    class _Harness(ns["_StubState"]):
        def _resolve_workspace(self, workspace):
            called.append("resolve_workspace")
            return workspace

    state = _Harness()
    ws = torch.zeros(256, dtype=torch.uint8)
    for key in (
        "steer_enabled",
        "steer_scale",
        "steer_alpha",
        "steer_dir",
        "steer_gain_delta",
    ):
        with pytest.raises(
            ValueError,
            match="plan\\(\\)/bind\\(\\)/run\\(\\) does not yet support inline steering kwargs",
        ):
            state.bind(plan=object(), workspace=ws, **{key: None})
        with pytest.raises(
            ValueError,
            match="plan\\(\\)/bind\\(\\)/run\\(\\) does not yet support inline steering kwargs",
        ):
            state.run_direct(workspace=ws, **{key: None})
    assert called == []


@pytest.mark.parametrize("m_live", [1, 3, 7, 8, 9, 16, 17, 96])
def test_deterministic_40x128_chunked_steering_math_cpu(m_live: int) -> None:
    """Verify exact 40x128 deterministic chunked reduction vs components/steering.py math
    across odd/even batch sizes, +0.0/-0.0 zero identity, mixed scales, and TP linearity."""
    g = torch.Generator().manual_seed(2026 + m_live)
    y_attn = (torch.randn((m_live, H), generator=g) * 0.7).to(torch.bfloat16)
    shared_out = (torch.randn((m_live, H), generator=g) * 0.5).to(torch.bfloat16)
    routed_out = (torch.randn((m_live, H), generator=g) * 0.5).to(torch.bfloat16)

    d = torch.randn((H,), generator=g, dtype=torch.float32)
    d = d / d.norm()
    gain_delta = torch.randn((H,), generator=g, dtype=torch.float32) * 0.15
    alpha = torch.tensor([0.85], dtype=torch.float32)

    # Mixed scale pattern covering +0.0, -0.0, 0.5, 1.0, -0.75
    pattern = [0.0, -0.0, 0.5, 1.0, -0.75, 0.0, 1.0, 0.25]
    scales = torch.tensor(
        [pattern[i % len(pattern)] for i in range(m_live)], dtype=torch.float32
    )
    zero_mask = scales == 0.0

    # Point 1: attention output y_attn
    y_ref = _ref_steer_point1(
        y_attn, scales, alpha, d, gain_delta, use_chunked_dot=False
    )
    y_kern = _ref_steer_point1(
        y_attn, scales, alpha, d, gain_delta, use_chunked_dot=True
    )
    if bool(zero_mask.any().item()):
        # Canonical zero identity (+0.0 and -0.0): 0 ULP bit-identical!
        assert torch.equal(
            y_kern[zero_mask].view(torch.uint16), y_attn[zero_mask].view(torch.uint16)
        )
    assert int(_bf16_ulp_diff(y_kern, y_ref).max().item()) <= 1

    # Point 2: shared_out ONLY (routed_out untouched)
    sh_ref = _ref_steer_point2(shared_out, scales, alpha, d, use_chunked_dot=False)
    sh_kern = _ref_steer_point2(shared_out, scales, alpha, d, use_chunked_dot=True)
    if bool(zero_mask.any().item()):
        assert torch.equal(
            sh_kern[zero_mask].view(torch.uint16),
            shared_out[zero_mask].view(torch.uint16),
        )
    assert int(_bf16_ulp_diff(sh_kern, sh_ref).max().item()) <= 1

    # Combined FFN output: routed_out must remain completely unsteered
    comb_kern = (sh_kern.float() + routed_out.float()).to(torch.bfloat16)
    comb_ref = (sh_ref.float() + routed_out.float()).to(torch.bfloat16)
    if bool(zero_mask.any().item()):
        comb_unsteered = (shared_out.float() + routed_out.float()).to(torch.bfloat16)
        assert torch.equal(
            comb_kern[zero_mask].view(torch.uint16),
            comb_unsteered[zero_mask].view(torch.uint16),
        )
    assert int(_bf16_ulp_diff(comb_kern, comb_ref).max().item()) <= 1

    # TP=4 linearity verification for Point 2: sum_r f(shared_r) ~= f(sum_r shared_r)
    if m_live == 8:
        shards = [
            (torch.randn((m_live, H), generator=g) * 0.25).to(torch.bfloat16)
            for _ in range(4)
        ]
        global_sh = (
            ((shards[0].float() + shards[1].float()) + shards[2].float())
            + shards[3].float()
        ).to(torch.bfloat16)
        steered_shards = [
            _ref_steer_point2(sh, scales, alpha, d, use_chunked_dot=True)
            for sh in shards
        ]
        sum_steered = (
            (
                (steered_shards[0].float() + steered_shards[1].float())
                + steered_shards[2].float()
            )
            + steered_shards[3].float()
        ).to(torch.bfloat16)
        steered_global = _ref_steer_point2(
            global_sh, scales, alpha, d, use_chunked_dot=True
        )
        # Zero rows remain bit-identical across TP shards; active rows match closely.
        assert torch.equal(
            sum_steered[zero_mask].view(torch.uint16),
            global_sh[zero_mask].view(torch.uint16),
        )
        cos = float(
            torch.nn.functional.cosine_similarity(
                sum_steered.float().flatten().unsqueeze(0),
                steered_global.float().flatten().unsqueeze(0),
            ).item()
        )
        assert cos > 0.9999


def test_live_kernel_instantiation_smem_and_ctrl_cpu() -> None:
    """When cutlass is installed, instantiate both megakernel classes across all configs
    and assert SMEM budget (<= 24 KiB/CTA), 0 B SMEM delta, and CTRL_WORDS bounds."""
    pytest.importorskip("cutlass")
    from b12x.moe._shared.kernels import w4a8_persistent_ffn as ffn_mod
    from b12x.moe._shared.kernels.persistent_layer._layout import (
        CTRL_ATTN_STEER_DONE,
        CTRL_ATTN_STEER_READY,
        CTRL_SH_STEER_READY,
        CTRL_WORDS,
    )
    from b12x.moe._shared.kernels.w4a8_persistent_ffn import (
        W4A8PersistentFFNMegakernel,
    )
    from b12x.moe._shared.kernels.w4a8_persistent_layer import (
        W4A8PersistentLayerMegakernel,
    )

    for inter in (576, 768, 1152):
        for max_rows in (8, 16, 96):
            for csf_inline in (False, True):
                ffn_off = W4A8PersistentFFNMegakernel(
                    384,
                    6,
                    intermediate=inter,
                    max_rows=max_rows,
                    sm_count=188,
                    csf_inline=csf_inline,
                    steer_enabled=False,
                )
                ffn_on = W4A8PersistentFFNMegakernel(
                    384,
                    6,
                    intermediate=inter,
                    max_rows=max_rows,
                    sm_count=188,
                    csf_inline=csf_inline,
                    steer_enabled=True,
                )
                assert ffn_on.smem_total_words == ffn_off.smem_total_words
                assert ffn_on.smem_total_words * 4 <= 24576
                assert (
                    ffn_on._ws_off_ctrl
                    <= ffn_on._ws_off_sh_steer_ready
                    < ffn_on._ws_off_ctrl + (ffn_mod._CTRL_WORDS - 1) * 4
                )

                for mode in ("full_tail", "ffn_only"):
                    lay_off = W4A8PersistentLayerMegakernel(
                        mode=mode,
                        num_experts=384,
                        top_k=6,
                        intermediate=inter,
                        max_rows=max_rows,
                        sm_count=188,
                        csf_inline=csf_inline,
                        steer_enabled=False,
                    )
                    lay_on = W4A8PersistentLayerMegakernel(
                        mode=mode,
                        num_experts=384,
                        top_k=6,
                        intermediate=inter,
                        max_rows=max_rows,
                        sm_count=188,
                        csf_inline=csf_inline,
                        steer_enabled=True,
                    )
                    assert lay_on.smem_total_words == lay_off.smem_total_words
                    assert lay_on.smem_total_words * 4 <= 24576
                    for idx, attr in (
                        (CTRL_ATTN_STEER_DONE, "_ws_off_attn_steer_done"),
                        (CTRL_ATTN_STEER_READY, "_ws_off_attn_steer_ready"),
                        (CTRL_SH_STEER_READY, "_ws_off_sh_steer_ready"),
                    ):
                        assert 0 <= idx < CTRL_WORDS - 1
                        assert getattr(lay_on, attr) == lay_on._ws_off_ctrl + idx * 4


def test_persistent_state_rejects_steering_kwargs_live_cpu() -> None:
    """When cutlass is installed, instantiate the real b12x.moe.persistent._PersistentState
    and verify bind() and run_direct() fail early on every steer_* kwarg."""
    pytest.importorskip("cutlass")
    from b12x.moe.persistent import PersistentConfig, PersistentQuery
    from b12x.moe.persistent._preparation import _PersistentState

    buf = torch.zeros(1024, dtype=torch.uint8)
    align_off = (-buf.data_ptr()) % 128
    ws = buf[align_off : align_off + 256]

    for kind in ("w4a8_layer", "w4a8_ffn"):
        query = PersistentQuery(
            kind=kind,
            num_experts=384,
            top_k=6,
            intermediate=576,
            max_rows=8,
            mode="ffn_only",
        )
        state = _PersistentState(
            query=query,
            config=PersistentConfig(backend="cutedsl", ctas_per_sm=2),
            sm_count=188,
            device=torch.device("cpu"),
            compiled=object(),
            workspace_nbytes=256,
        )
        for key in (
            "steer_enabled",
            "steer_scale",
            "steer_alpha",
            "steer_dir",
            "steer_gain_delta",
        ):
            with pytest.raises(
                ValueError,
                match="does not yet support inline steering kwargs",
            ):
                state.bind(plan=object(), workspace=ws, **{key: True})
            with pytest.raises(
                ValueError,
                match="does not yet support inline steering kwargs",
            ):
                state.run_direct(workspace=ws, **{key: True})


# =============================================================================
# 2. SM120 GPU Parity, Zero-ULP Identity, Mixed 4v4, and CUDA-Graph Tests
# =============================================================================


def _require_sm120_steering_env():
    pytest.importorskip("cutlass")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for SM120 steering GPU tests")
    from tests.experimental.b12x.moe.test_w4a8_persistent_ffn import (
        _require_sm120_188sm,
    )

    return _require_sm120_188sm()


def _make_steering_tensors(
    m_tokens: int,
    scales_list: list[float],
    device: torch.device,
    *,
    alpha_val: float = 0.85,
    seed: int = 7777,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    steer_scale = torch.tensor(
        scales_list[:m_tokens], dtype=torch.float32, device=device
    )
    steer_alpha = torch.tensor([alpha_val], dtype=torch.float32, device=device)
    steer_dir = torch.randn((H,), dtype=torch.float32, device=device, generator=g)
    steer_dir = (steer_dir / steer_dir.norm()).contiguous()
    steer_gain_delta = (
        torch.randn((H,), dtype=torch.float32, device=device, generator=g) * 0.15
    ).contiguous()
    return steer_scale, steer_alpha, steer_dir, steer_gain_delta


@pytest.mark.parametrize("mode", ["full_tail", "ffn_only"])
@pytest.mark.parametrize("intermediate", [768, 576])
def test_w4a8_persistent_layer_steering_parity_and_4v4_gpu(
    mode: str, intermediate: int
) -> None:
    """Verify steer_enabled=False parity, steer_enabled=True all-zero fast-path,
    and 4v4 mixed-scale batch for both full_tail (Point 1 + Point 2) and ffn_only
    (Point 2 shared-only). Deterministic ffn_only checks bit-exact torch.equal;
    full_tail uses test_w4a8_persistent_layer.py's FP32 atomicAdd tolerances."""
    device = _require_sm120_steering_env()
    from b12x.moe._shared.kernels.persistent_layer import (
        LAYER_HC,
        persistent_layer_workspace_layout,
        persistent_layer_workspace_nbytes,
        resolve_layer_max_rows,
    )
    from b12x.moe._shared.kernels.w4a8_persistent_layer import (
        launch_w4a8_persistent_layer,
    )
    from tests.experimental.b12x.moe.test_w4a8_persistent_ffn import (
        E2M1_LUT,
        ROUTED_SCALE,
        SWIGLU_LIMIT,
        _dequant_mxfp8_2d,
        _quant_dequant_mxfp8,
        _ref_ffn,
    )
    from tests.experimental.b12x.moe.test_w4a8_persistent_layer import (
        HC_EPS,
        NORM_EPS,
        _get_bundle,
        _make_runtime_inputs,
        _ref_mhc_and_xnorm,
    )

    m_tokens = 8
    top_k = 6
    max_rows = resolve_layer_max_rows(m_tokens)
    b = _get_bundle(384, intermediate, device)
    oa = b["oa"]
    rep = b["rep"]
    full_tail = mode == "full_tail"
    ws_layout = persistent_layer_workspace_layout(
        intermediate=intermediate, max_rows=max_rows, oa=oa, full_tail=full_tail
    )
    ws = torch.zeros(
        persistent_layer_workspace_nbytes(
            intermediate, max_rows=max_rows, oa=oa, full_tail=full_tail
        ),
        dtype=torch.uint8,
        device=device,
    )

    inp = _make_runtime_inputs(m_tokens, oa, device, seed=13000 + intermediate)
    y_norm_ext = (
        torch.randn((m_tokens, H), dtype=torch.bfloat16, device=device) * 0.4
    ).contiguous()

    def _run_layer(
        *,
        steer_scale: torch.Tensor | None = None,
        steer_alpha: torch.Tensor | None = None,
        steer_dir: torch.Tensor | None = None,
        steer_gain_delta: torch.Tensor | None = None,
        steer_enabled: bool | None = None,
        routed_scale: float = ROUTED_SCALE,
    ):
        out = torch.empty((m_tokens, H), dtype=torch.bfloat16, device=device)
        r1 = torch.empty((m_tokens, LAYER_HC, H), dtype=torch.bfloat16, device=device)
        fp = torch.empty((m_tokens, LAYER_HC), dtype=torch.float32, device=device)
        fpo = torch.empty((m_tokens, LAYER_HC), dtype=torch.float32, device=device)
        fc = torch.empty(
            (m_tokens, LAYER_HC, LAYER_HC), dtype=torch.float32, device=device
        )
        kw: dict[str, Any] = dict(
            mode=mode,
            w_router=b["w_router"],
            correction_bias=b["cb"],
            w13_rp=rep.w13_rp,
            w13_sfb=b["csf_w13_sfb"],
            w2_rp=rep.w2_rp,
            w2_sfb=b["csf_w2_sfb"],
            sh_gu_vals=b["sh_gu_w"].weight.values,
            sh_gu_scale_mma=b["sh_gu_w"].weight.scale_mma,
            sh_dn_vals=b["sh_dn_w"].weight.values,
            sh_dn_scale_mma=b["sh_dn_w"].weight.scale_mma,
            ws=ws,
            combined_out=out,
            num_experts=384,
            top_k=6,
            intermediate=intermediate,
            oa=oa,
            max_rows=max_rows,
            routed_scaling_factor=routed_scale,
            swiglu_limit=SWIGLU_LIMIT,
            norm_eps=NORM_EPS,
            hc_eps=HC_EPS,
            csf_inline=True,
            steer_scale=steer_scale,
            steer_alpha=steer_alpha,
            steer_dir=steer_dir,
            steer_gain_delta=steer_gain_delta if full_tail else None,
            steer_enabled=steer_enabled,
        )
        if full_tail:
            kw.update(
                o_attn=inp["o_attn"],
                cos_sin=inp["cos_sin"],
                wo_a_vals=b["wo_a_vals"],
                wo_a_scale_mma=b["wo_a_scale_mma"],
                wo_b_vals=b["wo_b_vals"],
                wo_b_scale_mma=b["wo_b_scale_mma"],
                resid0=inp["resid0"],
                attn_post=inp["attn_post"],
                attn_comb=inp["attn_comb"],
                attn_pre=inp["attn_pre"],
                fn=b["fn"],
                hc_scale=b["hc_scale"],
                hc_base=b["hc_base"],
                ffn_norm=b["ffn_norm_bf16"],
                resid1=r1,
                ffn_pre=fp,
                ffn_post=fpo,
                ffn_comb=fc,
            )
        else:
            kw["y_norm"] = y_norm_ext
        launch_w4a8_persistent_layer(**kw)
        torch.cuda.synchronize(device)
        return out, r1, fp, fpo, fc

    # 1. Baseline unsteered (steer_enabled=False)
    out_base, r1_base, fp_base, fpo_base, fc_base = _run_layer(steer_enabled=False)
    sh_off, sh_sz = ws_layout["shared_out"]
    shared_base = (
        ws[sh_off : sh_off + sh_sz]
        .view(torch.bfloat16)
        .reshape(max_rows, H)[:m_tokens]
        .clone()
    )
    route_base: torch.Tensor | None = None
    if not full_tail:
        ro_off, _ = ws_layout["route_out"]
        route_base = (
            ws[ro_off : ro_off + m_tokens * top_k * H * 2]
            .view(torch.bfloat16)
            .reshape(m_tokens, top_k, H)
            .clone()
        )

    # 2. steer_enabled=True with all-zero (+0.0 and -0.0) scales
    s_zero, alpha, d_vec, g_vec = _make_steering_tensors(
        m_tokens, [0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0], device
    )
    out_z, r1_z, fp_z, fpo_z, fc_z = _run_layer(
        steer_scale=s_zero,
        steer_alpha=alpha,
        steer_dir=d_vec,
        steer_gain_delta=g_vec,
        steer_enabled=True,
    )
    if full_tail:
        # Cross-launch full_tail tolerances matching test_w4a8_persistent_layer.py:420-436
        # (wo_a/wo_b/gate/fc2 use non-deterministic FP32 atomicAdd across CTAs).
        assert _cos_sim(r1_z, r1_base) > 0.99999
        assert (fp_z - fp_base).abs().max().item() < 1e-3
        assert (fpo_z - fpo_base).abs().max().item() < 1e-3
        assert (fc_z - fc_base).abs().max().item() < 1e-3
        assert _cos_sim(out_z, out_base) > 0.999
        row_cos_z = sorted(_cos_sim(out_z[i], out_base[i]) for i in range(m_tokens))
        assert row_cos_z[len(row_cos_z) // 2] > 0.9999
    else:
        assert torch.equal(out_z.view(torch.uint16), out_base.view(torch.uint16))

    # 3. 4v4 mixed-scale batch: rows 0..3 are 0.0/-0.0, rows 4..7 are 1.0 (steered!)
    s_4v4, alpha, d_vec, g_vec = _make_steering_tensors(
        m_tokens, [0.0, -0.0, 0.0, -0.0, 1.0, 1.0, 1.0, 1.0], device
    )
    out_mix, r1_mix, fp_mix, fpo_mix, fc_mix = _run_layer(
        steer_scale=s_4v4,
        steer_alpha=alpha,
        steer_dir=d_vec,
        steer_gain_delta=g_vec,
        steer_enabled=True,
    )
    if full_tail:
        # Unsteered rows (0..3): cross-launch full_tail tolerances matching layer parity suite.
        assert _cos_sim(r1_mix[:4], r1_base[:4]) > 0.99999
        assert (fp_mix[:4] - fp_base[:4]).abs().max().item() < 1e-3
        assert (fpo_mix[:4] - fpo_base[:4]).abs().max().item() < 1e-3
        assert (fc_mix[:4] - fc_base[:4]).abs().max().item() < 1e-3
        assert _cos_sim(out_mix[:4], out_base[:4]) > 0.999
        row_cos_unsteered = sorted(_cos_sim(out_mix[i], out_base[i]) for i in range(4))
        assert row_cos_unsteered[len(row_cos_unsteered) // 2] > 0.9999

        # Point 1 steered rows (4..7): compare against same-launch ws["y_attn"].
        ya_off, ya_sz = ws_layout["y_attn"]
        y_attn_mix = (
            ws[ya_off : ya_off + ya_sz]
            .view(torch.bfloat16)
            .reshape(max_rows, H)[:m_tokens]
            .clone()
        )
        y_attn_steered = _ref_steer_point1(
            y_attn_mix, s_4v4, alpha, d_vec, g_vec, use_chunked_dot=True
        )
        r1_ref, fp_ref, fpo_ref, fc_ref, y_norm_ref = _ref_mhc_and_xnorm(
            y_attn=y_attn_steered,
            resid0=inp["resid0"],
            attn_post=inp["attn_post"],
            attn_comb=inp["attn_comb"],
            attn_pre=inp["attn_pre"],
            fn=b["fn"],
            hc_scale=b["hc_scale"],
            hc_base=b["hc_base"],
            ffn_norm=b["ffn_norm_bf16"],
        )
        assert _cos_sim(r1_mix[4:], r1_ref[4:]) > 0.9998
        assert (fp_mix[4:] - fp_ref[4:]).abs().max().item() < 2e-3
        assert (fpo_mix[4:] - fpo_ref[4:]).abs().max().item() < 2e-3
        assert (fc_mix[4:] - fc_ref[4:]).abs().max().item() < 2e-3
        assert not torch.equal(
            r1_mix[4:].view(torch.uint16), r1_base[4:].view(torch.uint16)
        )

        # Point 2 numerical check on out_mix[4:]: full FFN reference with shared-only steering.
        out_ffn_unsteered_ref = _ref_ffn(
            top_k=top_k,
            score_func="sqrtsoftplus",
            y_norm=y_norm_ref,
            w_router=b["w_router"],
            cb=b["cb"],
            vcb=None,
            image_mask=None,
            num_valid_tokens=None,
            w13_raw=b["w13_raw"],
            w13_sf=b["w13_sf"],
            w2_raw=b["w2_raw"],
            w2_sf=b["w2_sf"],
            sh_gu_q=b["sh_gu_q"],
            sh_gu_s=b["sh_gu_s"],
            sh_dn_q=b["sh_dn_q"],
            sh_dn_s=b["sh_dn_s"],
            lut=E2M1_LUT.to(device),
        )
        y_q_ref = _quant_dequant_mxfp8(y_norm_ref.float())
        sh_g = _dequant_mxfp8_2d(
            b["sh_gu_q"][:intermediate], b["sh_gu_s"][:intermediate]
        )
        sh_u = _dequant_mxfp8_2d(
            b["sh_gu_q"][intermediate:], b["sh_gu_s"][intermediate:]
        )
        sh_d = _dequant_mxfp8_2d(b["sh_dn_q"], b["sh_dn_s"])
        sact_ref = _quant_dequant_mxfp8(
            torch.nn.functional.silu((y_q_ref @ sh_g.T).clamp(max=SWIGLU_LIMIT))
            * (y_q_ref @ sh_u.T).clamp(min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT)
        )
        sh_ref = (sact_ref @ sh_d.T).to(torch.bfloat16)
        sh_steered_ref = _ref_steer_point2(
            sh_ref, s_4v4, alpha, d_vec, use_chunked_dot=True
        )
        out_ref_steered = (
            out_ffn_unsteered_ref.float() - sh_ref.float() + sh_steered_ref.float()
        ).to(torch.bfloat16)
        assert _cos_sim(out_mix[4:], out_ref_steered[4:]) > 0.998
        assert not torch.equal(
            out_mix[4:].view(torch.uint16), out_base[4:].view(torch.uint16)
        )

        # Direct same-launch Point-2 check in full_tail (routed_scale=0.0 isolates shared_out).
        out_sh_mix, *_ = _run_layer(
            steer_scale=s_4v4,
            steer_alpha=alpha,
            steer_dir=d_vec,
            steer_gain_delta=g_vec,
            steer_enabled=True,
            routed_scale=0.0,
        )
        shared_sh_mix = (
            ws[sh_off : sh_off + sh_sz]
            .view(torch.bfloat16)
            .reshape(max_rows, H)[:m_tokens]
            .clone()
        )
        sh_only_ref = _ref_steer_point2(
            shared_sh_mix, s_4v4, alpha, d_vec, use_chunked_dot=True
        )
        assert torch.equal(out_sh_mix[:4], shared_sh_mix[:4])
        assert int(_bf16_ulp_diff(out_sh_mix[4:], sh_only_ref[4:]).max().item()) <= 1
    else:
        # ffn_only is deterministic: 0 ULP bit-identical on 0.0/-0.0 rows, and exact
        # slot-order summation over ws["route_out"] paired with chunked Point-2 dot!
        assert route_base is not None
        assert torch.equal(
            out_mix[:4].view(torch.uint16), out_base[:4].view(torch.uint16)
        )
        sh_steered = _ref_steer_point2(
            shared_base, s_4v4, alpha, d_vec, use_chunked_dot=True
        )
        out_ref = _combine_shared_and_route_slot_order(sh_steered, route_base)
        assert int(_bf16_ulp_diff(out_mix[4:], out_ref[4:]).max().item()) <= 1
        assert not torch.equal(
            out_mix[4:].view(torch.uint16), out_base[4:].view(torch.uint16)
        )

        # Also isolate shared-only with routed_scaling_factor=0.0 -> <= 1 BF16 ULP direct check
        out_sh_base, *_ = _run_layer(steer_enabled=False, routed_scale=0.0)
        out_sh_mix, *_ = _run_layer(
            steer_scale=s_4v4,
            steer_alpha=alpha,
            steer_dir=d_vec,
            steer_enabled=True,
            routed_scale=0.0,
        )
        sh_only_ref = _ref_steer_point2(
            out_sh_base, s_4v4, alpha, d_vec, use_chunked_dot=True
        )
        assert torch.equal(
            out_sh_mix[:4].view(torch.uint16), out_sh_base[:4].view(torch.uint16)
        )
        assert int(_bf16_ulp_diff(out_sh_mix[4:], sh_only_ref[4:]).max().item()) <= 1


def test_w4a8_persistent_ffn_steering_parity_and_4v4_gpu() -> None:
    """Verify standalone W4A8PersistentFFNMegakernel (launch_w4a8_persistent_ffn)
    matches 0-ULP zero identity and <= 1 BF16 ULP Point-2 shared-only steering."""
    device = _require_sm120_steering_env()
    from b12x.moe._shared.kernels.w4a8_persistent_ffn import (
        launch_w4a8_persistent_ffn,
        persistent_ffn_workspace_layout,
        persistent_ffn_workspace_nbytes,
    )
    from tests.experimental.b12x.moe.test_w4a8_persistent_ffn import (
        ROUTED_SCALE,
        SWIGLU_LIMIT,
        _make_layer,
    )

    m_tokens = 8
    intermediate = 768
    layer = _make_layer(384, device, intermediate=intermediate, sh_dn_k_align=64)
    rep = layer["rep"]
    sh_gu = layer["sh_gu_w"]
    sh_dn = layer["sh_dn_w"]
    ws_layout = persistent_ffn_workspace_layout(intermediate, max_rows=8)
    ws = torch.zeros(
        persistent_ffn_workspace_nbytes(intermediate, max_rows=8),
        dtype=torch.uint8,
        device=device,
    )
    torch.manual_seed(9191)
    y_norm = (
        torch.randn((m_tokens, H), dtype=torch.bfloat16, device=device) * 0.4
    ).contiguous()

    def _run_ffn(**extra):
        out = torch.empty((m_tokens, H), dtype=torch.bfloat16, device=device)
        launch_w4a8_persistent_ffn(
            y_norm=y_norm,
            w_router=layer["w_router"],
            correction_bias=layer["cb"],
            w13_rp=rep.w13_rp,
            w13_sfb=rep.w13_sfb,
            w2_rp=rep.w2_rp,
            w2_sfb=rep.w2_sfb,
            sh_gu_vals=sh_gu.weight.values,
            sh_gu_scale_mma=sh_gu.weight.scale_mma,
            sh_dn_vals=sh_dn.weight.values,
            sh_dn_scale_mma=sh_dn.weight.scale_mma,
            sh_dn_k_stride=sh_dn.padded_in_features,
            workspace=ws,
            out=out,
            top_k=6,
            routed_scaling_factor=ROUTED_SCALE,
            swiglu_limit=SWIGLU_LIMIT,
            max_rows=8,
            **extra,
        )
        torch.cuda.synchronize(device)
        return out

    out_base = _run_ffn(steer_enabled=False)
    sh_off, sh_sz = ws_layout["shared_out"]
    shared_base = (
        ws[sh_off : sh_off + sh_sz]
        .view(torch.bfloat16)
        .reshape(8, H)[:m_tokens]
        .clone()
    )
    ro_off, _ = ws_layout["route_out"]
    route_base = (
        ws[ro_off : ro_off + m_tokens * 6 * H * 2]
        .view(torch.bfloat16)
        .reshape(m_tokens, 6, H)
        .clone()
    )

    s_zero, alpha, d_vec, _ = _make_steering_tensors(
        m_tokens, [0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0], device
    )
    out_z = _run_ffn(
        steer_scale=s_zero, steer_alpha=alpha, steer_dir=d_vec, steer_enabled=True
    )
    assert torch.equal(out_z.view(torch.uint16), out_base.view(torch.uint16))

    s_4v4, alpha, d_vec, _ = _make_steering_tensors(
        m_tokens, [0.0, -0.0, 0.0, -0.0, 1.0, 1.0, 1.0, 1.0], device
    )
    out_mix = _run_ffn(
        steer_scale=s_4v4, steer_alpha=alpha, steer_dir=d_vec, steer_enabled=True
    )
    assert torch.equal(out_mix[:4].view(torch.uint16), out_base[:4].view(torch.uint16))
    sh_steered = _ref_steer_point2(
        shared_base, s_4v4, alpha, d_vec, use_chunked_dot=True
    )
    out_ref = _combine_shared_and_route_slot_order(sh_steered, route_base)
    assert int(_bf16_ulp_diff(out_mix[4:], out_ref[4:]).max().item()) <= 1


@pytest.mark.parametrize("mode", ["full_tail", "ffn_only"])
def test_w4a8_persistent_layer_steering_cuda_graph_inplace_scale_mutation_gpu(
    mode: str,
) -> None:
    """Capture a CUDA graph with steer_enabled=True and mutate steer_scale in place across
    replays: all-0.0 -> 4v4 mixed -> all-0.0 -> all-1.0, verifying bit-exact eager parity."""
    device = _require_sm120_steering_env()
    from b12x.moe._shared.kernels.persistent_layer import (
        LAYER_HC,
        persistent_layer_workspace_nbytes,
        resolve_layer_max_rows,
    )
    from b12x.moe._shared.kernels.w4a8_persistent_layer import (
        launch_w4a8_persistent_layer,
    )
    from tests.experimental.b12x.moe.test_w4a8_persistent_ffn import (
        ROUTED_SCALE,
        SWIGLU_LIMIT,
    )
    from tests.experimental.b12x.moe.test_w4a8_persistent_layer import (
        HC_EPS,
        NORM_EPS,
        _get_bundle,
        _make_runtime_inputs,
    )

    m_tokens = 8
    intermediate = 768
    max_rows = resolve_layer_max_rows(m_tokens)
    full_tail = mode == "full_tail"
    b = _get_bundle(384, intermediate, device)
    oa = b["oa"]
    rep = b["rep"]
    inp = _make_runtime_inputs(m_tokens, oa, device, seed=17000 + int(full_tail))
    y_norm_ext = (
        torch.randn((m_tokens, H), dtype=torch.bfloat16, device=device) * 0.4
    ).contiguous()

    ws = torch.zeros(
        persistent_layer_workspace_nbytes(
            intermediate, max_rows=max_rows, oa=oa, full_tail=full_tail
        ),
        dtype=torch.uint8,
        device=device,
    )
    out = torch.empty((m_tokens, H), dtype=torch.bfloat16, device=device)
    r1 = torch.empty((m_tokens, LAYER_HC, H), dtype=torch.bfloat16, device=device)
    fp = torch.empty((m_tokens, LAYER_HC), dtype=torch.float32, device=device)
    fpo = torch.empty((m_tokens, LAYER_HC), dtype=torch.float32, device=device)
    fc = torch.empty((m_tokens, LAYER_HC, LAYER_HC), dtype=torch.float32, device=device)

    steer_scale, steer_alpha, steer_dir, steer_gain_delta = _make_steering_tensors(
        m_tokens, [0.0] * m_tokens, device, seed=18000
    )

    def _launch():
        kw: dict[str, Any] = dict(
            mode=mode,
            w_router=b["w_router"],
            correction_bias=b["cb"],
            w13_rp=rep.w13_rp,
            w13_sfb=b["csf_w13_sfb"],
            w2_rp=rep.w2_rp,
            w2_sfb=b["csf_w2_sfb"],
            sh_gu_vals=b["sh_gu_w"].weight.values,
            sh_gu_scale_mma=b["sh_gu_w"].weight.scale_mma,
            sh_dn_vals=b["sh_dn_w"].weight.values,
            sh_dn_scale_mma=b["sh_dn_w"].weight.scale_mma,
            ws=ws,
            combined_out=out,
            num_experts=384,
            top_k=6,
            intermediate=intermediate,
            oa=oa,
            max_rows=max_rows,
            routed_scaling_factor=ROUTED_SCALE,
            swiglu_limit=SWIGLU_LIMIT,
            norm_eps=NORM_EPS,
            hc_eps=HC_EPS,
            csf_inline=True,
            steer_scale=steer_scale,
            steer_alpha=steer_alpha,
            steer_dir=steer_dir,
            steer_gain_delta=steer_gain_delta if full_tail else None,
            steer_enabled=True,
        )
        if full_tail:
            kw.update(
                o_attn=inp["o_attn"],
                cos_sin=inp["cos_sin"],
                wo_a_vals=b["wo_a_vals"],
                wo_a_scale_mma=b["wo_a_scale_mma"],
                wo_b_vals=b["wo_b_vals"],
                wo_b_scale_mma=b["wo_b_scale_mma"],
                resid0=inp["resid0"],
                attn_post=inp["attn_post"],
                attn_comb=inp["attn_comb"],
                attn_pre=inp["attn_pre"],
                fn=b["fn"],
                hc_scale=b["hc_scale"],
                hc_base=b["hc_base"],
                ffn_norm=b["ffn_norm_bf16"],
                resid1=r1,
                ffn_pre=fp,
                ffn_post=fpo,
                ffn_comb=fc,
            )
        else:
            kw["y_norm"] = y_norm_ext
        launch_w4a8_persistent_layer(**kw)

    # Eager references for 0.0, 4v4 mixed, and all-1.0
    s_zero = torch.tensor([0.0] * m_tokens, dtype=torch.float32, device=device)
    s_4v4 = torch.tensor(
        [0.0, -0.0, 0.0, -0.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float32, device=device
    )
    s_ones = torch.tensor([1.0] * m_tokens, dtype=torch.float32, device=device)

    steer_scale.copy_(s_zero)
    _launch()
    torch.cuda.synchronize(device)
    ref_zero = out.clone()
    ref_r1_zero = r1.clone()

    steer_scale.copy_(s_4v4)
    _launch()
    torch.cuda.synchronize(device)
    ref_4v4 = out.clone()
    ref_r1_4v4 = r1.clone()

    steer_scale.copy_(s_ones)
    _launch()
    torch.cuda.synchronize(device)
    ref_ones = out.clone()
    ref_r1_ones = r1.clone()

    assert not torch.equal(
        ref_4v4[4:].view(torch.uint16), ref_zero[4:].view(torch.uint16)
    )
    assert not torch.equal(ref_ones.view(torch.uint16), ref_zero.view(torch.uint16))

    # Warmup & capture CUDA graph with steer_scale = 0.0
    steer_scale.copy_(s_zero)
    _launch()
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _launch()

    # Replay sequence: 0.0 -> 4v4 -> 0.0 -> 1.0 (in-place mutation, zero recapture)
    for target_scale, expected_out, expected_r1 in (
        (s_zero, ref_zero, ref_r1_zero),
        (s_4v4, ref_4v4, ref_r1_4v4),
        (s_zero, ref_zero, ref_r1_zero),
        (s_ones, ref_ones, ref_r1_ones),
    ):
        steer_scale.copy_(target_scale)
        graph.replay()
        torch.cuda.synchronize(device)
        if full_tail:
            # Matches test_w4a8_persistent_layer.py:919-923 (1-ULP FP32 atomicAdd rounding).
            assert _cos_sim(r1, expected_r1) > 0.99998
            assert _cos_sim(out, expected_out) > 0.9999
        else:
            assert torch.equal(out.view(torch.uint16), expected_out.view(torch.uint16))


@pytest.mark.parametrize("case", ["m_live_zero", "odd_m3", "r96_96bit_mask"])
def test_w4a8_persistent_layer_steering_edge_cases_gpu(case: str) -> None:
    """Exercise m_live==0 (all positions < 0), odd m_live=3, and max_rows=96 (all 3 words
    of the 96-bit smem_tok_steered mask across multi-TG full_tail + dynamic cursors)."""
    device = _require_sm120_steering_env()
    from b12x.moe._shared.kernels.persistent_layer import (
        LAYER_HC,
        persistent_layer_workspace_layout,
        persistent_layer_workspace_nbytes,
        resolve_layer_max_rows,
    )
    from b12x.moe._shared.kernels.w4a8_persistent_layer import (
        launch_w4a8_persistent_layer,
    )
    from b12x.testing import mhc as mhc_ref
    from tests.experimental.b12x.moe.test_w4a8_persistent_ffn import (
        ROUTED_SCALE,
        SWIGLU_LIMIT,
    )
    from tests.experimental.b12x.moe.test_w4a8_persistent_layer import (
        HC_EPS,
        NORM_EPS,
        _get_bundle,
        _make_runtime_inputs,
    )

    intermediate = 768
    b = _get_bundle(384, intermediate, device)
    oa = b["oa"]
    rep = b["rep"]

    if case == "m_live_zero":
        m_tokens = 8
        pos = torch.full((m_tokens,), -1, dtype=torch.int64, device=device)
        scales_list = [1.0] * m_tokens
    elif case == "odd_m3":
        m_tokens = 3
        pos = None
        scales_list = [0.0, 1.0, -0.0]
    else:
        m_tokens = 96
        pos = None
        scales_list = [0.0] * m_tokens
        for idx in (0, 31, 32, 63, 64, 95):
            scales_list[idx] = 1.0

    max_rows = resolve_layer_max_rows(m_tokens)
    ws_layout = persistent_layer_workspace_layout(
        intermediate=intermediate, max_rows=max_rows, oa=oa, full_tail=True
    )
    inp = _make_runtime_inputs(m_tokens, oa, device, seed=21000 + m_tokens)
    ws = torch.zeros(
        persistent_layer_workspace_nbytes(
            intermediate, max_rows=max_rows, oa=oa, full_tail=True
        ),
        dtype=torch.uint8,
        device=device,
    )

    def _run(steer_enabled: bool, s_t=None, a_t=None, d_t=None, g_t=None):
        out = torch.empty((m_tokens, H), dtype=torch.bfloat16, device=device)
        r1 = torch.empty((m_tokens, LAYER_HC, H), dtype=torch.bfloat16, device=device)
        fp = torch.empty((m_tokens, LAYER_HC), dtype=torch.float32, device=device)
        fpo = torch.empty((m_tokens, LAYER_HC), dtype=torch.float32, device=device)
        fc = torch.empty(
            (m_tokens, LAYER_HC, LAYER_HC), dtype=torch.float32, device=device
        )
        launch_w4a8_persistent_layer(
            mode="full_tail",
            o_attn=inp["o_attn"],
            cos_sin=inp["cos_sin"],
            wo_a_vals=b["wo_a_vals"],
            wo_a_scale_mma=b["wo_a_scale_mma"],
            wo_b_vals=b["wo_b_vals"],
            wo_b_scale_mma=b["wo_b_scale_mma"],
            resid0=inp["resid0"],
            attn_post=inp["attn_post"],
            attn_comb=inp["attn_comb"],
            attn_pre=inp["attn_pre"],
            fn=b["fn"],
            hc_scale=b["hc_scale"],
            hc_base=b["hc_base"],
            ffn_norm=b["ffn_norm_bf16"],
            resid1=r1,
            ffn_pre=fp,
            ffn_post=fpo,
            ffn_comb=fc,
            w_router=b["w_router"],
            correction_bias=b["cb"],
            positions=pos,
            w13_rp=rep.w13_rp,
            w13_sfb=b["csf_w13_sfb"],
            w2_rp=rep.w2_rp,
            w2_sfb=b["csf_w2_sfb"],
            sh_gu_vals=b["sh_gu_w"].weight.values,
            sh_gu_scale_mma=b["sh_gu_w"].weight.scale_mma,
            sh_dn_vals=b["sh_dn_w"].weight.values,
            sh_dn_scale_mma=b["sh_dn_w"].weight.scale_mma,
            ws=ws,
            combined_out=out,
            num_experts=384,
            top_k=6,
            intermediate=intermediate,
            oa=oa,
            max_rows=max_rows,
            routed_scaling_factor=ROUTED_SCALE,
            swiglu_limit=SWIGLU_LIMIT,
            norm_eps=NORM_EPS,
            hc_eps=HC_EPS,
            csf_inline=True,
            steer_scale=s_t,
            steer_alpha=a_t,
            steer_dir=d_t,
            steer_gain_delta=g_t,
            steer_enabled=steer_enabled,
        )
        torch.cuda.synchronize(device)
        return out, r1

    out_base, r1_base = _run(steer_enabled=False)
    s_t, a_t, d_t, g_t = _make_steering_tensors(
        m_tokens, scales_list, device, seed=22000 + m_tokens
    )
    out_st, r1_st = _run(steer_enabled=True, s_t=s_t, a_t=a_t, d_t=d_t, g_t=g_t)

    if case == "m_live_zero":
        # Deterministic zero outputs when all positions < 0.
        assert torch.equal(out_st.view(torch.uint16), out_base.view(torch.uint16))
        assert torch.equal(r1_st.view(torch.uint16), r1_base.view(torch.uint16))
    else:
        zero_idx = [i for i, v in enumerate(scales_list) if v == 0.0]
        nonzero_idx = [i for i, v in enumerate(scales_list) if v != 0.0]
        # full_tail cross-launch tolerances matching test_w4a8_persistent_layer.py:420-436.
        assert _cos_sim(r1_st[zero_idx], r1_base[zero_idx]) > 0.99999
        assert _cos_sim(out_st[zero_idx], out_base[zero_idx]) > 0.999
        row_cos_z = sorted(_cos_sim(out_st[i], out_base[i]) for i in zero_idx)
        assert row_cos_z[len(row_cos_z) // 2] > 0.9999

        ya_off, ya_sz = ws_layout["y_attn"]
        y_attn_st = (
            ws[ya_off : ya_off + ya_sz]
            .view(torch.bfloat16)
            .reshape(max_rows, H)[:m_tokens]
            .clone()
        )
        y_attn_steered = _ref_steer_point1(
            y_attn_st, s_t, a_t, d_t, g_t, use_chunked_dot=True
        )
        r1_ref = mhc_ref.post_reference(
            y_attn_steered, inp["resid0"], inp["attn_post"], inp["attn_comb"]
        )
        assert _cos_sim(r1_st[nonzero_idx], r1_ref[nonzero_idx]) > 0.9998
        for idx in nonzero_idx:
            assert not torch.equal(
                r1_st[idx].view(torch.uint16), r1_base[idx].view(torch.uint16)
            )
