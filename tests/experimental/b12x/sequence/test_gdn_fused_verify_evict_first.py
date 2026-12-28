"""Contract, SASS, and GPU parity tests for L2::evict_first recurrent-state reads
in _FusedVerify (KDA) and _ScalarGdnFusedVerify (equal-head scalar-GDN).
"""

from __future__ import annotations

import ast
import pathlib
import subprocess

import pytest

_KERNEL_PATH = (
    pathlib.Path(__file__).resolve().parents[4]
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "sequence"
    / "gdn_decode"
    / "_fused_verify.py"
)
_RECOVERY_PATH = (
    pathlib.Path(__file__).resolve().parents[4]
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "sequence"
    / "gdn_decode"
    / "_recovery.py"
)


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
    raise AssertionError(f"Function {name!r} not found in {class_name or _KERNEL_PATH}")


def _called_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            if isinstance(sub.func, ast.Name):
                names.add(sub.func.id)
            elif isinstance(sub.func, ast.Attribute):
                names.add(sub.func.attr)
    return names


def test_gdn_fused_verify_evict_first_source_contract() -> None:
    """Pure-CPU AST check (collectible without cutlass/triton/cuda)."""
    src = _KERNEL_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(_KERNEL_PATH))

    f32_src = (
        ast.get_source_segment(src, _find_func(tree, "_ld_global_nc_l2_hint_f32")) or ""
    )
    assert "ld.global.nc.L2::cache_hint.f32" in f32_src
    assert "has_side_effects=True" in f32_src

    kda_kernel = _find_func(tree, "kernel", class_name="_FusedVerify")
    kda_calls = _called_names(kda_kernel)
    assert "create_l2_evict_first_policy" in kda_calls
    assert "_ld_global_nc_l2_hint_f32" in kda_calls

    sgdn_kernel = _find_func(tree, "kernel", class_name="_ScalarGdnFusedVerify")
    sgdn_calls = _called_names(sgdn_kernel)
    assert "create_l2_evict_first_policy" in sgdn_calls
    assert "ld_global_nc_l2_hint_v4_u32" in sgdn_calls
    assert "ld_global_nc_v4_u32" not in sgdn_calls

    # Compile-spec versions bumped to v5 at all compile sites (3D grid mapping).
    spec_versions: dict[str, list[int]] = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "from_key"
            and len(node.args) >= 2
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, int)
        ):
            spec_versions.setdefault(node.args[0].value, []).append(node.args[1].value)
    assert spec_versions.get("sequence.gdn_decode.scalar_gdn_fused_verify") == [5, 5]
    assert spec_versions.get("sequence.gdn_decode.kda_fused_verify") == [5, 5]
    assert spec_versions.get("sequence.gdn_decode.scalar_gdn_fused_verify_v") == [5, 5]


def test_gdn_fused_verify_3d_grid_avoids_grid_y_overflow() -> None:
    """Pure-CPU AST check that fused verify and KDA recovery verify map (tiles, heads, capacity)."""
    fv_tree = ast.parse(
        _KERNEL_PATH.read_text(encoding="utf-8"), filename=str(_KERNEL_PATH)
    )
    rec_tree = ast.parse(
        _RECOVERY_PATH.read_text(encoding="utf-8"), filename=str(_RECOVERY_PATH)
    )

    for (
        tree,
        cls_name,
        expected_xs,
        expected_y,
        expected_clusters,
        expected_unpack,
    ) in (
        (
            fv_tree,
            "_FusedVerify",
            ("self.tiles",),
            "self.heads",
            (("self.tiles", "1", "1"),),
            ("tile", "head", "request"),
        ),
        (
            fv_tree,
            "_ScalarGdnFusedVerify",
            ("self.tiles",),
            "self.key_heads",
            (("self.tiles", "1", "1"),),
            ("tile", "key_head", "request"),
        ),
        (
            fv_tree,
            "_ScalarGdnVRecurrenceNormPdl",
            ("self.tiles", "1"),
            "Int32(self.value_heads)",
            (("self.tiles", "1", "1"), None),
            ("tile_x", "head_x", "request_x"),
        ),
        (
            rec_tree,
            "_Verify",
            ("128 // self.block_v",),
            "self.heads",
            (None,),
            ("tile", "head", "request"),
        ),
    ):
        call_fn = _find_func(tree, "__call__", class_name=cls_name)
        launch_calls: list[ast.Call] = [
            node
            for node in ast.walk(call_fn)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "launch"
        ]
        assert len(launch_calls) == len(expected_xs), (
            f"Expected {len(expected_xs)} .launch() sites in {cls_name}.__call__, got {len(launch_calls)}"
        )
        got_xs: list[str] = []
        for launch_call, expected_cluster in zip(
            launch_calls, expected_clusters, strict=True
        ):
            kw_map = {kw.arg: kw.value for kw in launch_call.keywords}
            grid_tuple = kw_map.get("grid")
            assert isinstance(grid_tuple, ast.Tuple) and len(grid_tuple.elts) == 3
            got_xs.append(ast.unparse(grid_tuple.elts[0]))
            assert ast.unparse(grid_tuple.elts[1]) == expected_y
            assert ast.unparse(grid_tuple.elts[2]) == "capacity"
            if expected_cluster is None:
                assert "cluster" not in kw_map
            else:
                cluster_tuple = kw_map.get("cluster")
                assert (
                    isinstance(cluster_tuple, ast.Tuple)
                    and len(cluster_tuple.elts) == 3
                )
                assert (
                    tuple(ast.unparse(e) for e in cluster_tuple.elts)
                    == expected_cluster
                )
        assert tuple(got_xs) == expected_xs, (
            f"{cls_name} grid.x mismatch: {got_xs} != {expected_xs}"
        )

        kernel_fn = _find_func(tree, "kernel", class_name=cls_name)
        block_idx_assigns = [
            stmt
            for stmt in kernel_fn.body
            if isinstance(stmt, ast.Assign)
            and isinstance(stmt.value, ast.Call)
            and ast.unparse(stmt.value) == "cute.arch.block_idx()"
        ]
        assert len(block_idx_assigns) == 1
        targets = block_idx_assigns[0].targets[0]
        assert isinstance(targets, ast.Tuple) and len(targets.elts) == 3
        got_unpack = tuple(ast.unparse(e) for e in targets.elts)
        assert got_unpack == expected_unpack, (
            f"{cls_name} must unpack {expected_unpack}, got {got_unpack}"
        )

    rec_specs: dict[str, list[int]] = {}
    for node in ast.walk(rec_tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "from_key"
            and len(node.args) >= 2
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, int)
        ):
            rec_specs.setdefault(node.args[0].value, []).append(node.args[1].value)
    assert rec_specs.get("sequence.gdn_decode.kda_verify_records") == [4]


def _require_sm12x_gpu():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    major, _minor = torch.cuda.get_device_capability()
    if major < 12:
        pytest.skip(f"SM12x required, got SM{major}")
    return torch


def test_scalar_gdn_and_kda_fused_verify_sass_zero_spill_and_graph(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Verify STACK:0, L2 cache-policy SASS, and CUDA-graph parity on both
    _ScalarGdnFusedVerify (equal-head scalar-GDN) and _FusedVerify (KDA).
    """
    torch = _require_sm12x_gpu()
    from types import SimpleNamespace

    import b12x._lib.compiler as b12x_comp
    from b12x.preparation import PreparationSession, PreparedCall
    from b12x.sequence import gdn_decode as gdn, short_conv
    from b12x.sequence.gdn_decode import _fused_verify as fv
    from b12x.sequence.gdn_decode._tuning import GdnQuery
    from tests.experimental.b12x.test_sm120_decode_pdl import (
        _extract_em_cuda_cubins,
        _find_cuobjdump,
    )

    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not found")

    device = torch.device("cuda", torch.cuda.current_device())
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))
    b12x_comp.clear_compile_cache()
    fv._compile_fused_verify.cache_clear()
    try:
        # 1. Equal-head scalar-GDN (_ScalarGdnFusedVerify)
        B, H, W = 4, 8, 4
        slots, tokens = B + 2, B * W
        channels = 3 * H * 128
        torch.manual_seed(101)
        conv_in = (
            torch.randn((tokens, channels), dtype=torch.bfloat16, device=device) * 0.2
        )
        conv_w = torch.randn((channels, 4), dtype=torch.bfloat16, device=device) * 0.2
        conv_state_init = (
            torch.randn(
                (slots, channels, 3 + W - 1), dtype=torch.bfloat16, device=device
            )
            * 0.2
        )
        conv_state = conv_state_init.clone()
        qsl = torch.arange(0, tokens + 1, W, dtype=torch.int32, device=device)
        slot_ids = torch.arange(1, B + 1, dtype=torch.int64, device=device)
        is_fresh = torch.zeros((B,), dtype=torch.bool, device=device)
        accepted = torch.ones((B,), dtype=torch.int32, device=device)
        num_seqs = torch.tensor([B], dtype=torch.int32, device=device)
        num_tokens = torch.tensor([tokens], dtype=torch.int32, device=device)
        conv_out = torch.empty_like(conv_in)

        conv_caps = short_conv.Caps(
            device=device,
            mode="decode",
            channels=channels,
            kernel_size=4,
            dilation=1,
            max_tokens=tokens,
            max_seqs=B,
            max_state_slots=slots,
            max_speculative_tokens=W - 1,
            round_before_silu=True,
        )
        conv_plan = short_conv.plan(
            conv_caps,
            invocation=short_conv.invocation_from_tensors(
                x=conv_in,
                conv_weight=conv_w,
                conv_state=conv_state,
                out=conv_out,
                query_start_loc=qsl,
                state_slot_ids=slot_ids,
                state_is_fresh=is_fresh,
                num_accepted_tokens=accepted,
                num_seqs=num_seqs,
                num_tokens=num_tokens,
            ),
        )
        conv = SimpleNamespace(
            plan=conv_plan,
            x=conv_in,
            conv_weight=conv_w,
            conv_bias=None,
            conv_state=conv_state,
            out=conv_out,
            query_start_loc=qsl,
            state_slot_ids=slot_ids,
            state_is_fresh=is_fresh,
            num_accepted_tokens=accepted,
            num_seqs=num_seqs,
            num_tokens=num_tokens,
        )
        a_t = torch.randn((tokens, H), dtype=torch.bfloat16, device=device) * 0.2
        b_t = torch.randn((tokens, H), dtype=torch.bfloat16, device=device) * 0.2
        state = (
            torch.randn((slots, H, 128, 128), dtype=torch.float32, device=device) * 0.1
        )
        state_indices = (
            torch.arange(1, B + 1, dtype=torch.int64, device=device)
            .unsqueeze(1)
            .repeat(1, W)
            .contiguous()
        )
        a_log = torch.randn((H,), dtype=torch.float32, device=device) * 0.2
        dt_bias = torch.randn((H,), dtype=torch.float32, device=device) * 0.2
        norm_w = torch.randn((128,), dtype=torch.bfloat16, device=device) * 0.5 + 1.0
        z_t = torch.randn((tokens, H, 128), dtype=torch.bfloat16, device=device) * 0.2
        out = torch.full(
            (tokens, H, 128), float("nan"), dtype=torch.bfloat16, device=device
        )
        query = GdnQuery(
            gate_activation="silu",
            qk_l2norm=True,
            state_dtype="float32",
            key_heads=H,
            value_heads=H,
            max_seqs=B,
            max_tokens=tokens,
            state_index_columns=W,
            max_state_slots=slots,
            null_state_index=0,
            a_log_dtype="float32",
            dt_bias_dtype="float32",
            norm_weight_dtype="bfloat16",
            state_indices_dtype="int64",
            decay_mode="scalar_gdn",
        )
        assert not fv._use_parallel_scalar_gdn(query)
        binding = SimpleNamespace(
            plan=SimpleNamespace(query=query),
            a=a_t,
            g=a_t,
            b=b_t,
            A_log=a_log,
            dt_bias=dt_bias,
            recurrent_state=state,
            query_start_loc=qsl,
            state_indices=state_indices,
            num_accepted_tokens=accepted,
            num_seqs=num_seqs,
            num_tokens=num_tokens,
            z=z_t,
            output=out,
            norm_weight=norm_w,
            delta_cache=torch.zeros(
                (slots, H, W, 128), dtype=torch.float32, device=device
            ),
            keys_cache=torch.zeros(
                (slots, H, W, 128), dtype=torch.float32, device=device
            ),
            decay_cache=torch.zeros((slots, H, W), dtype=torch.float32, device=device),
            q_norm_scratch=torch.zeros(
                (B, H, W, 128), dtype=torch.float32, device=device
            ),
        )
        fp = fv.plan_kda_fused_verify(
            query,
            conv_plan,
            conv_weight=conv_w,
            norm_weight=norm_w,
            conv_state=conv_state,
            decay_mode="scalar_gdn",
            round_normalized=True,
            record_width=W,
        )
        with PreparationSession(
            device=device, autotune=False, compile_workers=0, cache_dir=cache_dir / "s"
        ) as sess:
            sess.prepare(
                (
                    fp.request(
                        name="sgdn_fv",
                        prepare_call=lambda _s: PreparedCall(
                            run=lambda: None, output=out
                        ),
                    ),
                )
            )
            prep = fv.prepare_kda_fused_verify(
                binding, conv, plan=fp, decay_mode="scalar_gdn", round_normalized=True
            )
            conv_state.copy_(conv_state_init)
            out.fill_(float("nan"))
            fv.run_kda_fused_verify(prep, scale=128**-0.5, eps=1e-6)
            torch.cuda.synchronize()
            assert torch.isfinite(out).all() and out.abs().sum().item() > 0
            eager_out = out.clone()
            eager_cs = conv_state.clone()

            g = torch.cuda.CUDAGraph()
            conv_state.copy_(conv_state_init)
            out.fill_(float("nan"))
            with torch.cuda.graph(g):
                fv.run_kda_fused_verify(prep, scale=128**-0.5, eps=1e-6)
            conv_state.copy_(conv_state_init)
            out.fill_(float("nan"))
            g.replay()
            torch.cuda.synchronize()
            assert torch.equal(out, eager_out)
            assert torch.equal(conv_state, eager_cs)

        # 2. KDA (_FusedVerify)
        mixed_qkv = torch.empty_like(conv_in)
        raw_g = torch.randn((tokens, H, 128), dtype=torch.bfloat16, device=device) * 0.2
        dt_bias_kda = torch.randn((H, 128), dtype=torch.float32, device=device) * 0.1
        norm_w_f32 = (
            1.0 + torch.randn((128,), dtype=torch.float32, device=device) * 0.05
        ).contiguous()
        state_idx_i32 = (
            torch.arange(1, B + 1, dtype=torch.int32, device=device)
            .unsqueeze(1)
            .repeat(1, W)
            .contiguous()
        )
        out_kda = torch.full(
            (tokens, H, 128), float("nan"), dtype=torch.bfloat16, device=device
        )
        gdn_caps = gdn.Caps(
            device=device,
            max_tokens=tokens,
            max_seqs=B,
            max_state_slots=slots,
            key_heads=H,
            value_heads=H,
            state_dtype=torch.float32,
            gate_activation="sigmoid",
            state_index_columns=W,
            null_state_index=0,
            recover_speculative_state=True,
        )
        gdn_args = dict(
            mixed_qkv=mixed_qkv,
            raw_g=raw_g,
            raw_beta=b_t,
            z=z_t,
            A_log=a_log,
            dt_bias=dt_bias_kda,
            norm_weight=norm_w_f32,
            recurrent_state=state,
            query_start_loc=qsl,
            state_indices=state_idx_i32,
            num_accepted_tokens=accepted,
            num_seqs=num_seqs,
            num_tokens=num_tokens,
            output=out_kda,
            correction_cache=torch.empty(
                (slots, H, W, 128), dtype=torch.float32, device=device
            ),
            kg_cache=torch.empty(
                (slots, H, W, 256), dtype=torch.bfloat16, device=device
            ),
        )
        conv_args = dict(
            x=conv_in,
            conv_weight=conv_w,
            conv_state=conv_state,
            out=mixed_qkv,
            query_start_loc=qsl,
            state_slot_ids=slot_ids,
            state_is_fresh=is_fresh,
            num_accepted_tokens=accepted,
            num_seqs=num_seqs,
            num_tokens=num_tokens,
        )
        gdn_plan = gdn.plan(
            gdn_caps, invocation=gdn.invocation_from_tensors(gdn_caps, **gdn_args)
        )
        c_plan2 = short_conv.plan(
            conv_caps, invocation=short_conv.invocation_from_tensors(**conv_args)
        )
        with PreparationSession(
            device=device, autotune=False, compile_workers=0, cache_dir=cache_dir / "k"
        ) as sess:

            def _gpc(st):
                (sp,) = st.layout.scratch_specs()
                gdn_args["scratch"] = torch.empty(
                    sp.shape, dtype=sp.dtype, device=sp.device
                )
                b = st.bind_kda(**gdn_args)
                return PreparedCall(run=lambda: st.run(b), output=out_kda)

            def _cpc(st):
                conv_args["scratch"] = {
                    sp.name: torch.empty(sp.shape, dtype=sp.dtype, device=sp.device)
                    for sp in c_plan2.scratch_specs()
                }
                b = st.bind(plan=c_plan2, **conv_args)
                return PreparedCall(run=lambda: st.run(b), output=mixed_qkv)

            with sess.prepare(
                (
                    gdn_plan.request(name="g", prepare_call=_gpc),
                    c_plan2.request(name="c", prepare_call=_cpc),
                )
            ):
                gb = gdn.bind_kda(gdn_plan, **gdn_args)
                cb = short_conv.bind(c_plan2, **conv_args)
                kda_prep = fv.prepare_kda_fused_verify(gb, cb)
                conv_state.copy_(conv_state_init)
                out_kda.fill_(float("nan"))
                fv.run_kda_fused_verify(kda_prep)
                torch.cuda.synchronize()
                assert torch.isfinite(out_kda).all() and out_kda.abs().sum().item() > 0
                eager_kda = out_kda.clone()
                eager_cs2 = conv_state.clone()

                g2 = torch.cuda.CUDAGraph()
                conv_state.copy_(conv_state_init)
                out_kda.fill_(float("nan"))
                with torch.cuda.graph(g2):
                    fv.run_kda_fused_verify(kda_prep)
                conv_state.copy_(conv_state_init)
                out_kda.fill_(float("nan"))
                g2.replay()
                torch.cuda.synchronize()
                assert torch.equal(out_kda, eager_kda)
                assert torch.equal(conv_state, eager_cs2)

        # Verify STACK:0 and LDG.E.CONSTANT in compiled fused-verify cubins.
        objs = sorted(cache_dir.rglob("*.o"))
        assert len(objs) >= 2
        evict_cubins = 0
        for obj in objs:
            for idx, cubin in enumerate(_extract_em_cuda_cubins(obj)):
                cubin_path = tmp_path / f"{obj.stem}_{idx}.cubin"
                cubin_path.write_bytes(cubin)
                res = subprocess.check_output(
                    [cuobjdump, "--dump-resource-usage", str(cubin_path)], text=True
                )
                assert "STACK:0" in res, f"Unexpected stack spill in {obj.name}:\n{res}"
                sass = subprocess.check_output(
                    [cuobjdump, "--dump-sass", str(cubin_path)], text=True
                )
                if "LDG.E.CONSTANT" in sass and "desc[UR" in sass:
                    evict_cubins += 1
        assert evict_cubins >= 2
    finally:
        fv._compile_fused_verify.cache_clear()
        b12x_comp.clear_compile_cache()


def test_fused_verify_3d_grid_exceeds_grid_y_65535_limit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Execute _ScalarGdnFusedVerify with capacity * heads > 65535 on SM12x and verify parity."""
    torch = _require_sm12x_gpu()
    from types import SimpleNamespace

    import b12x._lib.compiler as b12x_comp
    from b12x.preparation import PreparationSession, PreparedCall
    from b12x.sequence import short_conv
    from b12x.sequence.gdn_decode import _fused_verify as fv
    from b12x.sequence.gdn_decode._tuning import GdnQuery

    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(17)
    H = 32
    D = 128
    W = 2
    channels = 3 * H * D
    slots = 4
    active_seqs = 2
    tokens = active_seqs * W
    large_capacity = 2049  # 2049 * 32 = 65568 > CUDA 65535 gridDim.y limit

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))
    fv._compile_fused_verify.cache_clear()
    b12x_comp.clear_compile_cache()

    conv_in = torch.randn((tokens, channels), dtype=torch.bfloat16, device=device) * 0.2
    conv_w = torch.randn((channels, 4), dtype=torch.bfloat16, device=device) * 0.2
    conv_state_init = (
        torch.randn((slots, channels, 3 + W - 1), dtype=torch.bfloat16, device=device)
        * 0.2
    )
    state_init = torch.randn((slots, H, D, D), dtype=torch.float32, device=device) * 0.1
    a_t = torch.randn((tokens, H), dtype=torch.bfloat16, device=device) * 0.2
    b_t = torch.randn((tokens, H), dtype=torch.bfloat16, device=device) * 0.2
    z_t = torch.randn((tokens, H, D), dtype=torch.bfloat16, device=device) * 0.2
    a_log = torch.linspace(-2.0, -0.5, H, dtype=torch.float32, device=device)
    dt_bias = torch.linspace(-0.2, 0.2, H, dtype=torch.float32, device=device)
    norm_w = torch.randn((D,), dtype=torch.bfloat16, device=device) * 0.5 + 1.0

    def _run_for_capacity(capacity: int, sub_cache: pathlib.Path):
        qsl = torch.full((capacity + 1,), tokens, dtype=torch.int32, device=device)
        qsl[0] = 0
        qsl[1] = W
        qsl[2] = tokens
        slot_ids = torch.zeros((capacity,), dtype=torch.int64, device=device)
        slot_ids[0] = 1
        slot_ids[1] = 2
        is_fresh = torch.zeros((capacity,), dtype=torch.bool, device=device)
        accepted = torch.zeros((capacity,), dtype=torch.int32, device=device)
        accepted[0] = 1
        accepted[1] = 1
        state_indices = torch.zeros((capacity, W), dtype=torch.int64, device=device)
        state_indices[0] = 1
        state_indices[1] = 2
        num_seqs = torch.tensor([active_seqs], dtype=torch.int32, device=device)
        num_tokens = torch.tensor([tokens], dtype=torch.int32, device=device)
        conv_out = torch.empty_like(conv_in)
        conv_state = conv_state_init.clone()
        state = state_init.clone()
        out = torch.full(
            (tokens, H, D), float("nan"), dtype=torch.bfloat16, device=device
        )

        conv_caps = short_conv.Caps(
            device=device,
            mode="decode",
            channels=channels,
            kernel_size=4,
            dilation=1,
            max_tokens=tokens,
            max_seqs=capacity,
            max_state_slots=slots,
            max_speculative_tokens=W - 1,
            round_before_silu=True,
        )
        conv_plan = short_conv.plan(
            conv_caps,
            invocation=short_conv.invocation_from_tensors(
                x=conv_in,
                conv_weight=conv_w,
                conv_state=conv_state,
                out=conv_out,
                query_start_loc=qsl,
                state_slot_ids=slot_ids,
                state_is_fresh=is_fresh,
                num_accepted_tokens=accepted,
                num_seqs=num_seqs,
                num_tokens=num_tokens,
            ),
        )
        conv = SimpleNamespace(
            plan=conv_plan,
            x=conv_in,
            conv_weight=conv_w,
            conv_bias=None,
            conv_state=conv_state,
            out=conv_out,
            query_start_loc=qsl,
            state_slot_ids=slot_ids,
            state_is_fresh=is_fresh,
            num_accepted_tokens=accepted,
            num_seqs=num_seqs,
            num_tokens=num_tokens,
        )
        query = GdnQuery(
            gate_activation="silu",
            qk_l2norm=True,
            state_dtype="float32",
            key_heads=H,
            value_heads=H,
            max_seqs=capacity,
            max_tokens=tokens,
            state_index_columns=W,
            max_state_slots=slots,
            null_state_index=0,
            a_log_dtype="float32",
            dt_bias_dtype="float32",
            norm_weight_dtype="bfloat16",
            state_indices_dtype="int64",
            decay_mode="scalar_gdn",
        )
        binding = SimpleNamespace(
            plan=SimpleNamespace(query=query),
            a=a_t,
            g=a_t,
            b=b_t,
            A_log=a_log,
            dt_bias=dt_bias,
            recurrent_state=state,
            query_start_loc=qsl,
            state_indices=state_indices,
            num_accepted_tokens=accepted,
            num_seqs=num_seqs,
            num_tokens=num_tokens,
            z=z_t,
            output=out,
            norm_weight=norm_w,
            delta_cache=torch.zeros(
                (slots, H, W, D), dtype=torch.float32, device=device
            ),
            keys_cache=torch.zeros(
                (slots, H, W, D), dtype=torch.float32, device=device
            ),
            decay_cache=torch.zeros((slots, H, W), dtype=torch.float32, device=device),
            q_norm_scratch=torch.zeros(
                (capacity, H, W, D), dtype=torch.float32, device=device
            ),
        )
        fp = fv.plan_kda_fused_verify(
            query,
            conv_plan,
            conv_weight=conv_w,
            norm_weight=norm_w,
            conv_state=conv_state,
            decay_mode="scalar_gdn",
            round_normalized=True,
            record_width=W,
        )
        with PreparationSession(
            device=device, autotune=False, compile_workers=0, cache_dir=sub_cache
        ) as sess:
            sess.prepare(
                (
                    fp.request(
                        name="sgdn_fv",
                        prepare_call=lambda _s: PreparedCall(
                            run=lambda: None, output=out
                        ),
                    ),
                )
            )
            prep = fv.prepare_kda_fused_verify(
                binding, conv, plan=fp, decay_mode="scalar_gdn", round_normalized=True
            )
            conv_state.copy_(conv_state_init)
            state.copy_(state_init)
            out.fill_(float("nan"))
            fv.run_kda_fused_verify(prep, scale=D**-0.5, eps=1e-6)
            torch.cuda.synchronize()
            return out.clone(), conv_state.clone(), state.clone()

    try:
        out_small, cs_small, st_small = _run_for_capacity(
            active_seqs, cache_dir / "small"
        )
        out_large, cs_large, st_large = _run_for_capacity(
            large_capacity, cache_dir / "large"
        )
        assert torch.isfinite(out_large).all()
        assert torch.equal(out_large, out_small)
        assert torch.equal(cs_large, cs_small)
        assert torch.equal(st_large, st_small)
    finally:
        fv._compile_fused_verify.cache_clear()
        b12x_comp.clear_compile_cache()
