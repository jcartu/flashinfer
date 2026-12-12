"""Offline SM120 planning, portable program identity and real extend PTX."""

import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys


# rows, KV tokens, window, direct-only, output alignment
CASES = (
    (1, 131072, -1, True, 16),
    (1, 131072, -1, False, 16),
    (17, 65537, 511, False, 2),
)


def _worker(directory, ordinal):
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode
    from b12x._lib import compile_pool

    # Resolve Torch's per-device FakeTensor initialization while CUDA is
    # still hidden, before the worker advertises its synthetic target.
    device = torch.device("cuda", ordinal)
    mode = FakeTensorMode()
    mode.fake_tensor_converter.from_meta_and_device(
        mode, torch.empty(0, device="meta"), device
    )
    compile_pool._initialize_worker(
        ordinal,
        (12, 0),
        f"offline-{ordinal}",
        "SM120",
        170,
        101376,
        102400,
        multiprocessing.Array("q", 2),
    )
    import triton
    from b12x._lib import compiler
    from b12x._lib.compile_plan import (
        evict_planning_artifacts,
        plan_compilations,
        program_keys,
    )
    from b12x._lib.program_cache import PreparationProgramCache
    from b12x._lib.source_dependencies import callable_sources, source_dependencies
    from b12x.attention import paged
    from b12x.attention.paged.api import memory_requirements
    from b12x.preparation import detect_device
    from b12x.preparation.types import plan_memory_requirements

    target = detect_device(device)
    records = []
    for index, (rows, tokens, window, direct, alignment) in enumerate(CASES):
        pages = (tokens + 127) // 128
        geometry = dict(
            device=device,
            num_q_heads=8,
            num_kv_heads=2,
            head_dim_qk=128,
            head_dim_vo=128,
            page_size=128,
            kv_dtype=torch.bfloat16,
        )
        capacity = paged.extend_graph_capacity(
            **geometry,
            q_dtype=torch.bfloat16,
            batch=1,
            total_q_capacity=rows,
            max_cache_page_count=pages,
            window_left=window,
        )
        caps = paged.Caps(
            **geometry,
            mode="extend",
            dtype=torch.bfloat16,
            max_batch=1,
            max_total_q=rows,
            max_work_items=capacity.max_work_items,
            max_partial_rows=capacity.max_partial_rows,
            max_page_table_width=pages,
            num_cache_pages=pages,
            use_cuda_graph=True,
            copy_runtime_metadata=False,
        )

        def desc(shape, dtype="int32", align=16):
            return dict(
                shape=shape,
                strides=torch.empty(shape, device="meta").stride(),
                dtype=dtype,
                alignment=align,
            )

        kv = desc((pages, 128, 2, 128), "bfloat16")
        operands = dict(
            q=desc((rows, 8, 128), "bfloat16"),
            k_cache=kv,
            v_cache=kv,
            output=desc((rows, 8, 128), "bfloat16", alignment),
            page_table=desc((1, pages)),
            cache_seqlens=desc((1,)),
            cu_seqlens_q=desc((2,)),
        )
        invocation = dict(
            paged.invocation_from_descriptors(caps, operands=operands),
            window_left=window,
            disable_split_kv=direct,
        )
        plan = paged.plan(caps, invocation=invocation)
        config = plan.contract.configure(
            plan.query, device=target.identity, override=None
        ).default
        memory = plan_memory_requirements(plan, config, target)
        assert (
            memory.scratch == memory_requirements(caps, invocation=invocation).scratch
        )
        (job,) = plan._compile_jobs(config, target)
        scope = PreparationProgramCache()
        with scope.activate(), plan_compilations() as observed:
            carriers = job.invoke()
            assert job.invoke() is carriers
        (launcher,) = carriers.values()
        assert observed == set(program_keys(carriers))
        assert launcher.forward_kernel.split_kv is not direct
        assert set(launcher.metadata) == (
            {"prefill_compact"} if direct else {"prefill_compact_split", "prefill_rows"}
        )
        assert (launcher.merge is None) == direct
        if not direct:
            assert launcher.merge_kernel.vector_output == (alignment >= 8)
        for entry in (launcher.forward_kernel, launcher.merge_kernel):
            if entry is not None:
                root = compiler._PACKAGE_ROOT
                sources = callable_sources(entry, root)
                closure = source_dependencies(root)
                assert sources and not any(
                    path.name.endswith("reference.py")
                    for source in sources
                    for _, path in closure.closure(*source)
                )
        records.append(
            dict(
                case=CASES[index],
                scratch_bytes=memory.scratch[0].nbytes,
                programs=sorted((p.name, p.key) for p in observed),
            )
        )
        assert evict_planning_artifacts(observed) > 0
        assert scope.clear() == 0
        if ordinal != 0:
            continue
        # Keep planning untouched. For lowering only, ask the actual worker
        # compiler to save PTX alongside the normal no-JIT object export.
        dump = directory / str(index)
        dump.mkdir()
        original = compiler._call_cute_compile

        def save_ptx(compile_callable, func, args, kwargs, **context):
            options = f"--keep-ptx --gpu-arch=sm_120a --dump-dir={dump}"
            return original(
                compile_callable,
                func,
                args,
                dict(kwargs, options=options, no_jit_engine=True),
                **context,
            )

        compiler._call_cute_compile = save_ptx
        try:
            with scope.activate():
                lowered = job.invoke()
            assert set(program_keys(lowered)) == observed
            (actual,) = lowered.values()
            for kernel in actual.metadata.values():
                assert isinstance(kernel, triton.compiler.CompiledKernel)
                assert "st.global" in kernel.asm["ptx"]
        finally:
            compiler._call_cute_compile = original
            scope.clear()
        ptx = [path.read_text() for path in dump.glob("*.ptx")]
        assert any("mma.sync" in text and "ex2.approx" in text for text in ptx)
        assert all(".target sm_120" in text and "st.global" in text for text in ptx)
        assert any(
            "mma.sync" not in text and "lg2.approx" in text and "ex2.approx" in text
            for text in ptx
        ) == (not direct)
    assert records[0]["scratch_bytes"] < records[1]["scratch_bytes"]
    # Pre-KV-pool memory_requirements without operands matches direct scratch sizing.
    direct_caps = paged.Caps(
        device=device,
        num_q_heads=8,
        num_kv_heads=2,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=128,
        kv_dtype=torch.bfloat16,
        mode="extend",
        dtype=torch.bfloat16,
        max_batch=1,
        max_total_q=4,
        max_work_items=340,
        max_partial_rows=16,
        max_page_table_width=1024,
        num_cache_pages=1024,
        use_cuda_graph=True,
        copy_runtime_metadata=False,
    )
    direct_pre_pool = memory_requirements(
        direct_caps,
        invocation={
            "window_left": -1,
            "disable_split_kv": True,
            "force_split_kv": None,
        },
    )
    split_pre_pool = memory_requirements(direct_caps, invocation={"window_left": -1})
    assert direct_pre_pool.scratch[0].nbytes < split_pre_pool.scratch[0].nbytes

    # Direct-mode BF16 extend must fail closed on misaligned or non-contiguous output.
    def _direct_compile(out_strides, out_align):
        def _d(shape, dtype="int32", align=16, strides=None):
            return dict(
                shape=shape,
                strides=(
                    torch.empty(shape, device="meta").stride()
                    if strides is None
                    else strides
                ),
                dtype=dtype,
                alignment=align,
            )

        kv = _d((1024, 128, 2, 128), "bfloat16")
        bad_operands = dict(
            q=_d((4, 8, 128), "bfloat16"),
            k_cache=kv,
            v_cache=kv,
            output=_d((4, 8, 128), "bfloat16", align=out_align, strides=out_strides),
            page_table=_d((1, 1024)),
            cache_seqlens=_d((1,)),
            cu_seqlens_q=_d((2,)),
        )
        inv = dict(
            paged.invocation_from_descriptors(direct_caps, operands=bad_operands),
            window_left=-1,
            disable_split_kv=True,
        )
        bad_plan = paged.plan(direct_caps, invocation=inv)
        cfg = bad_plan.contract.configure(
            bad_plan.query, device=target.identity, override=None
        ).default
        (bad_job,) = bad_plan._compile_jobs(cfg, target)
        bad_scope = PreparationProgramCache()
        with bad_scope.activate(), plan_compilations():
            bad_job.invoke()

    try:
        _direct_compile((8 * 128, 128, 1), 2)
    except ValueError as exc:
        assert "extend output requires 16-byte aligned rows" in str(exc)
    else:
        raise AssertionError("expected misaligned direct extend output to fail")

    try:
        _direct_compile((8 * 136, 136, 1), 16)
    except ValueError as exc:
        assert "direct extend bfloat16 output must be contiguous" in str(exc)
    else:
        raise AssertionError("expected non-contiguous direct extend output to fail")

    assert not torch.cuda.is_initialized()
    (directory / "programs.json").write_text(json.dumps(records, indent=2))


def test_extend_offline_ptx(tmp_path):
    results = []
    for ordinal in (0, 3):
        directory = tmp_path / f"rank{ordinal}"
        directory.mkdir()
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="",
            CUTE_DSL_ARCH="sm_120a",
            B12X_COMPILE_CACHE_DIR=str(directory / "programs"),
            TRITON_CACHE_DIR=str(directory / "triton"),
            CUTE_DSL_CACHE_DIR=str(directory / "cute"),
        )
        subprocess.run(
            [sys.executable, __file__, str(directory), str(ordinal)],
            env=env,
            check=True,
        )
        results.append(json.loads((directory / "programs.json").read_text()))
    assert results[0] == results[1]


if __name__ == "__main__":
    _worker(Path(sys.argv[1]), int(sys.argv[2]))
