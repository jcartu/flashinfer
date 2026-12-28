"""Contract and GPU parity tests for 3D grid launch in non-recovery KDA Triton decode."""

from __future__ import annotations

import ast
import pathlib

import pytest

_GDN_DIR = (
    pathlib.Path(__file__).resolve().parents[4]
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "sequence"
    / "gdn_decode"
)
_KERNELS_PATH = _GDN_DIR / "_kernels.py"
_PREP_PATH = _GDN_DIR / "_preparation.py"


def _find_func(
    tree: ast.AST, name: str, *, class_name: str | None = None
) -> ast.FunctionDef:
    container: ast.AST = tree
    if class_name is not None:
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == class_name:
                container = node
                break
        else:
            raise AssertionError(f"Class {class_name!r} not found")
    for node in getattr(container, "body", ()):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"Function {name!r} not found in {class_name or tree}")


def test_kda_triton_decode_3d_grid_contract() -> None:
    """Pure-CPU AST check that non-recovery KDA Triton decode maps (tiles, heads, n)."""
    k_tree = ast.parse(
        _KERNELS_PATH.read_text(encoding="utf-8"), filename=str(_KERNELS_PATH)
    )
    k_fn = _find_func(k_tree, "_packed_sequential_kda_decode_kernel")
    pid_map: dict[str, str] = {}
    for stmt in k_fn.body:
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and isinstance(stmt.value, ast.Call)
            and ast.unparse(stmt.value).startswith("tl.program_id(")
        ):
            pid_map[stmt.targets[0].id] = ast.unparse(stmt.value)
    assert pid_map == {
        "value_tile": "tl.program_id(0)",
        "value_head": "tl.program_id(1)",
        "request": "tl.program_id(2)",
    }

    p_tree = ast.parse(_PREP_PATH.read_text(encoding="utf-8"), filename=str(_PREP_PATH))

    warmup_grids: list[tuple[str, ...]] = []
    for node in ast.walk(p_tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "warmup"
            and ast.unparse(node.func.value).endswith(
                "_packed_sequential_kda_decode_kernel"
            )
        ):
            kw = {k.arg: k.value for k in node.keywords}
            grid_node = kw.get("grid")
            assert isinstance(grid_node, ast.Tuple)
            warmup_grids.append(tuple(ast.unparse(e) for e in grid_node.elts))
    assert warmup_grids == [
        ("triton.cdiv(128, config.recurrent_block_v)", "caps.value_heads", "n")
    ]

    run_fn = _find_func(p_tree, "run_tensors", class_name="_GdnState")
    launch_grids: list[tuple[str, ...]] = []
    for node in ast.walk(run_fn):
        if (
            isinstance(node, ast.Subscript)
            and ast.unparse(node.value) == "self.recurrent"
        ):
            assert isinstance(node.slice, ast.Tuple)
            launch_grids.append(tuple(ast.unparse(e) for e in node.slice.elts))
    assert launch_grids == [("self._value_tiles", "q.value_heads", "n")]


def _require_sm12x_gpu():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    major, _minor = torch.cuda.get_device_capability()
    if major < 12:
        pytest.skip(f"SM12x required, got SM{major}")
    return torch


def test_kda_triton_decode_3d_grid_exceeds_grid_y_65535_limit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Execute non-recovery KDA Triton decode with capacity * heads > 65535 on SM12x."""
    torch = _require_sm12x_gpu()
    import b12x._lib.compiler as b12x_comp
    from b12x.preparation import PreparationSession, PreparedCall
    from b12x.preparation.types import require_prepared
    from b12x.sequence import gdn_decode as gdn
    from b12x.sequence.gdn_decode import reference as gdn_ref

    device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_device(device)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))
    b12x_comp.clear_compile_cache()

    heads = 32
    window = 2
    active_seqs = 2
    large_capacity = 2049  # 2049 * 32 = 65568 > CUDA 65535 gridDim.y limit
    slots = active_seqs + 3  # slot 0 = null, slots 1..2 active, slots 3..4 untouched
    tokens = active_seqs * window

    torch.manual_seed(2026)
    mixed_qkv = (
        torch.randn((tokens, 3 * heads * 128), dtype=torch.bfloat16, device=device)
        * 0.2
    )
    raw_g = torch.randn((tokens, heads, 128), dtype=torch.bfloat16, device=device) * 0.2
    raw_beta = torch.randn((tokens, heads), dtype=torch.bfloat16, device=device) * 0.2
    z = torch.randn((tokens, heads, 128), dtype=torch.bfloat16, device=device) * 0.2
    a_log = torch.randn((heads,), dtype=torch.float32, device=device) * 0.2
    dt_bias = torch.randn((heads, 128), dtype=torch.float32, device=device) * 0.1
    norm_w = (
        1.0 + torch.randn((128,), dtype=torch.float32, device=device) * 0.05
    ).contiguous()
    state_init = (
        torch.randn((slots, heads, 128, 128), dtype=torch.float32, device=device) * 0.1
    )

    def _run_for_capacity(capacity: int, sub_cache: pathlib.Path, *, tail_live: bool):
        if tail_live:
            # Place the two active sequences at the highest request indices
            # (capacity - 2 = active slots 1 -> 2, capacity - 1 = null slot 0)
            # with empty preceding sequences so program_id(2) == capacity - 1 runs live.
            qsl = torch.zeros((capacity + 1,), dtype=torch.int32, device=device)
            qsl[capacity - 1] = window
            qsl[capacity] = tokens
            state_idx = torch.zeros(
                (capacity, window), dtype=torch.int32, device=device
            )
            state_idx[capacity - 2, 0] = 1
            state_idx[capacity - 2, 1] = 2
            live_count = capacity
        else:
            qsl = torch.full((capacity + 1,), tokens, dtype=torch.int32, device=device)
            qsl[0] = 0
            qsl[1] = window
            qsl[2] = tokens
            state_idx = torch.zeros(
                (capacity, window), dtype=torch.int32, device=device
            )
            state_idx[0, 0] = 1
            state_idx[0, 1] = 2
            live_count = active_seqs
        accepted = torch.ones((capacity,), dtype=torch.int32, device=device)
        num_seqs = torch.tensor([live_count], dtype=torch.int32, device=device)
        num_tokens = torch.tensor([tokens], dtype=torch.int32, device=device)
        out = torch.full(
            (tokens, heads, 128), float("nan"), dtype=torch.bfloat16, device=device
        )
        state = state_init.clone()

        caps = gdn.Caps(
            device=device,
            max_tokens=tokens,
            max_seqs=capacity,
            max_state_slots=slots,
            key_heads=heads,
            value_heads=heads,
            state_dtype=torch.float32,
            gate_activation="sigmoid",
            state_index_columns=window,
            null_state_index=0,
            recover_speculative_state=False,
        )
        inv = gdn.invocation_from_tensors(
            caps,
            mixed_qkv=mixed_qkv,
            raw_g=raw_g,
            raw_beta=raw_beta,
            z=z,
            A_log=a_log,
            dt_bias=dt_bias,
            norm_weight=norm_w,
            recurrent_state=state,
            query_start_loc=qsl,
            state_indices=state_idx,
            num_accepted_tokens=accepted,
            num_seqs=num_seqs,
            num_tokens=num_tokens,
            output=out,
        )
        decl = gdn.plan(caps, invocation=inv)
        with PreparationSession(
            device=device, autotune=False, compile_workers=0, cache_dir=sub_cache
        ) as sess:
            sess.prepare(
                (
                    decl.request(
                        name="kda_triton_3d",
                        prepare_call=lambda _s: PreparedCall(
                            run=lambda: None, output=out
                        ),
                    ),
                )
            )
            prepared_state = require_prepared(decl, "attention.gdn", device)
            (spec,) = prepared_state.layout.scratch_specs()
            binding = gdn.bind_kda(
                decl,
                scratch=torch.empty(spec.shape, dtype=spec.dtype, device=device),
                mixed_qkv=mixed_qkv,
                raw_g=raw_g,
                raw_beta=raw_beta,
                z=z,
                A_log=a_log,
                dt_bias=dt_bias,
                norm_weight=norm_w,
                recurrent_state=state,
                query_start_loc=qsl,
                state_indices=state_idx,
                num_accepted_tokens=accepted,
                num_seqs=num_seqs,
                num_tokens=num_tokens,
                output=out,
            )
            state.copy_(state_init)
            out.fill_(float("nan"))
            gdn.run_kda(binding, lower_bound=-5.0)
            torch.cuda.synchronize()
            eager_out = out.clone()
            eager_state = state.clone()

            # Verify CUDA graph capture and replay at this capacity.
            g = torch.cuda.CUDAGraph()
            state.copy_(state_init)
            out.fill_(float("nan"))
            with torch.cuda.graph(g):
                gdn.run_kda(binding, lower_bound=-5.0)
            state.copy_(state_init)
            out.fill_(float("nan"))
            g.replay()
            torch.cuda.synchronize()
            assert torch.equal(out, eager_out)
            assert torch.equal(state, eager_state)
            return eager_out, eager_state

    try:
        out_small, st_small = _run_for_capacity(
            active_seqs, cache_dir / "small", tail_live=False
        )
        out_large, st_large = _run_for_capacity(
            large_capacity, cache_dir / "large_head", tail_live=False
        )
        out_tail, st_tail = _run_for_capacity(
            large_capacity, cache_dir / "large_tail", tail_live=True
        )
        for cand_out, cand_st in ((out_large, st_large), (out_tail, st_tail)):
            assert torch.isfinite(cand_out).all()
            assert cand_out[:window].abs().sum().item() > 0
            assert (cand_out[window:] == 0).all()
            assert torch.equal(cand_out, out_small)
            assert torch.equal(cand_st, st_small)
            # Inactive slots (0, 3, 4) must remain completely untouched.
            assert torch.equal(cand_st[0], state_init[0])
            assert torch.equal(cand_st[3:], state_init[3:])
            # Active destination slots (1, 2) must be updated.
            assert not torch.equal(cand_st[1], state_init[1])
            assert not torch.equal(cand_st[2], state_init[2])

        # Numerical check against reference decode_kda for both output and post-state.
        ref_state = state_init.clone()
        ref_qsl = torch.tensor([0, window, tokens], dtype=torch.int32, device=device)
        ref_idx = torch.tensor([[1, 2], [0, 0]], dtype=torch.int32, device=device)
        ref_acc = torch.tensor([1, 1], dtype=torch.int32, device=device)
        ref_out = gdn_ref.decode_kda(
            mixed_qkv=mixed_qkv,
            raw_g=raw_g,
            raw_beta=raw_beta,
            z=z,
            A_log=a_log,
            dt_bias=dt_bias,
            norm_weight=norm_w,
            recurrent_state=ref_state,
            query_start_loc=ref_qsl,
            num_accepted_tokens=ref_acc,
            state_indices=ref_idx,
            num_seqs=torch.tensor([active_seqs], dtype=torch.int32, device=device),
            num_tokens=torch.tensor([tokens], dtype=torch.int32, device=device),
            heads=heads,
            null_state_index=0,
            lower_bound=-5.0,
        )
        assert torch.allclose(out_tail.float(), ref_out.float(), atol=2e-2, rtol=2e-2)
        assert torch.allclose(st_tail, ref_state, atol=2e-2, rtol=2e-2)
    finally:
        b12x_comp.clear_compile_cache()
