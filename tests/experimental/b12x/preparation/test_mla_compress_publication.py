from .test_compile_pool_fake_indexing import _run_offline_worker


def test_single_worker_publishes_mla_compress_after_discovery():
    _run_offline_worker(
        """
        import os
        from tempfile import TemporaryDirectory

        from b12x._lib.compile_plan import compiled_program_available
        from b12x._lib.compile_pool import CompileJob, CompilePool

        initialize_worker()
        job = CompileJob.create(
            "b12x.attention.mla_compress._preparation:compile_mla_compress",
            dict(max_tokens=2560, max_states=1, max_requests=1, ratio=1, head_dim=512),
            CompileJob.DEVICE_ORDINAL,
        )
        with TemporaryDirectory() as cache:
            os.environ["B12X_COMPILE_CACHE_DIR"] = cache
            with CompilePool(device_ordinal=0, compute_capability=(12, 1),
                             device_uuid="synthetic", product_name="GB10", sm_count=48,
                             max_shared_memory_per_block=232448,
                             max_shared_memory_per_multiprocessor=232448, workers=1) as pool:
                pool.compile([job])
                programs = tuple(pool.programs)
                assert programs and all(compiled_program_available(p) for p in programs), (
                    "described MLA compression program was not published", programs
                )
        assert not torch.cuda.is_initialized()
        """
    )
