"""Contract and GB10 CUDA checks for SM121 compressed sparse MLA single-pass decode."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from b12x.attention import compressed_sparse_mla as mla
from b12x.attention._shared.mla.compressed_api import (
    _should_use_sm121_single_pass_decode,
)
from b12x.attention._shared.mla.compressed_reference import (
    compressed_sparse_mla_reference,
    pack_compressed_sparse_mla_kv_cache_reference,
    pack_deepseek_v41_cache_reference,
)
from b12x.attention.compressed_sparse_mla._tuning import (
    SparseMlaConfig,
    TUNING,
    _single_pass,
    _sm121_decode_single_pass_supported,
    contract_for_query,
)
from b12x.preparation import DeviceIdentity, PreparationSession, PreparedCall
from b12x.preparation._efficiency import AutotuneEffort
from b12x.preparation.device import detect_device

from tests.experimental.b12x.conftest import require_b12x

SM121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
SM120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000")
SM103 = DeviceIdentity("nvidia", (10, 3), 148, "B300")


def _decode_query(
    *,
    heads: int,
    rows: int,
    swa_width: int = 128,
    indexed_width: int = 512,
    cache_format: str = "deepseek_v41",
    compute_mode: str = "auto",
    effort: AutotuneEffort = AutotuneEffort.DEFAULT,
):
    q = torch.empty((rows, heads, 512), dtype=torch.bfloat16)
    swa_stride = 64 * (528 if cache_format == "deepseek_v41" else 584)
    idx_stride = 64 * (288 if cache_format == "deepseek_v41" else 584)
    swa = torch.empty((2, swa_stride), dtype=torch.uint8)
    idx = torch.empty((8, idx_stride), dtype=torch.uint8) if indexed_width > 0 else None
    caps = mla.Caps(
        device="cpu",
        num_q_heads=heads,
        max_q_rows=rows,
        max_width=swa_width + indexed_width,
        swa_width=swa_width,
        indexed_width=indexed_width,
        swa_page_size=64,
        indexed_page_size=64 if indexed_width > 0 else None,
        max_page_table_width=8
        if (indexed_width > 0 and cache_format == "deepseek_v41")
        else 0,
        cache_format=cache_format,
        mode="decode",
        compute_mode=compute_mode,
    )
    inv = mla.invocation_from_tensors(
        q=q, swa_k_cache=swa, indexed_k_cache=idx, out=torch.empty_like(q)
    )
    plan = mla.plan(caps, invocation=inv)
    return replace(plan.query, autotune_effort=effort)


@pytest.mark.parametrize(
    ("cache_format", "heads", "rows", "swa_width", "indexed_width", "expected"),
    [
        # DeepSeek-V4.1 dual-cache: row_heads >= 512 across all widths for single-partition heads.
        ("deepseek_v41", 64, 4, 128, 512, False),
        ("deepseek_v41", 64, 8, 128, 512, True),
        ("deepseek_v41", 64, 16, 128, 2048, True),
        ("deepseek_v41", 128, 2, 128, 512, False),
        ("deepseek_v41", 128, 4, 128, 512, True),
        ("deepseek_v41", 128, 8, 128, 2048, True),
        ("deepseek_v41", 32, 8, 128, 512, False),
        ("deepseek_v41", 32, 16, 128, 512, True),
        ("deepseek_v41", 32, 16, 128, 2048, True),
        ("deepseek_v41", 16, 16, 128, 512, False),
        ("deepseek_v41", 16, 32, 128, 512, True),
        ("deepseek_v41", 16, 32, 128, 2048, True),
        # Multi-partition head counts stay on split decode by default (reachable via autotuner).
        ("deepseek_v41", 24, 32, 128, 512, False),
        ("deepseek_v41", 48, 32, 128, 512, False),
        ("deepseek_v41", 8, 64, 128, 512, False),
        # Zero SWA width stays on split decode.
        ("deepseek_v41", 64, 32, 0, 2048, False),
        # SWA-only V4.1: row_heads >= 1024 (plus legacy H=32 R>=16 chunks<=10).
        ("deepseek_v41", 64, 8, 512, 0, False),
        ("deepseek_v41", 64, 16, 512, 0, True),
        ("deepseek_v41", 64, 16, 128, 0, True),
        ("deepseek_v41", 32, 16, 128, 0, True),
        # DeepSeek-V4 (584 B/tok FP8): row_heads >= 1024 (plus legacy H=32 R>=16 chunks<=10).
        ("deepseek_v4", 64, 8, 128, 2048, False),
        ("deepseek_v4", 64, 16, 128, 512, True),
        ("deepseek_v4", 64, 16, 128, 2048, True),
        ("deepseek_v4", 128, 8, 128, 2048, True),
        ("deepseek_v4", 32, 16, 128, 512, True),
        ("deepseek_v4", 32, 16, 128, 2048, False),
        ("deepseek_v4", 32, 32, 128, 2048, True),
        # Non-exact DSV4 SWA width stays on split decode to avoid runtime pad() allocation.
        ("deepseek_v4", 64, 32, 256, 512, False),
    ],
)
def test_sm121_single_pass_decode_heuristic_boundaries(
    cache_format: str,
    heads: int,
    rows: int,
    swa_width: int,
    indexed_width: int,
    expected: bool,
) -> None:
    query = _decode_query(
        heads=heads,
        rows=rows,
        swa_width=swa_width,
        indexed_width=indexed_width,
        cache_format=cache_format,
    )
    assert _single_pass(query, SM121) is expected
    assert _single_pass(query, SM120) is False
    assert _single_pass(query, SM103) is False
    assert _single_pass(query, None) is False
    assert (
        _should_use_sm121_single_pass_decode(
            rows=rows,
            heads=heads,
            swa_width=swa_width,
            indexed_width=indexed_width,
            swa_page_size=64,
            indexed_page_size=64 if indexed_width > 0 else None,
            compute_capability=(12, 1),
            cache_format=cache_format,
        )
        is expected
    )

    cfg = TUNING.configure(query, device=SM121).default
    assert cfg.single_pass is expected
    if expected:
        assert (cfg.max_chunks_per_row, cfg.split_chunk_size) == (1, 1)
        assert cfg.v41_heads_per_block == 16


@pytest.mark.parametrize("cache_format", ["deepseek_v4", "deepseek_v41"])
@pytest.mark.parametrize(
    "heads,rows", [(8, 64), (16, 32), (24, 32), (48, 16), (64, 4), (64, 16), (128, 8)]
)
def test_sm121_autotuner_races_both_single_pass_and_split_decode(
    cache_format: str, heads: int, rows: int
) -> None:
    query = _decode_query(
        heads=heads,
        rows=rows,
        swa_width=128,
        indexed_width=512,
        cache_format=cache_format,
    )
    assert _sm121_decode_single_pass_supported(query, SM121) is True
    assert _sm121_decode_single_pass_supported(query, SM120) is False

    contract = contract_for_query(query)
    previous = set()
    for effort in AutotuneEffort:
        q_eff = replace(query, autotune_effort=effort)
        configs = {cfg for _, cfg in contract.choices(q_eff, SM121)}
        default = contract.default_config(q_eff, SM121)
        assert default in configs
        assert previous <= configs
        for cfg in configs:
            contract.validate_config(q_eff, cfg, SM121)
        if effort is AutotuneEffort.OFF:
            assert configs == {default}
        else:
            assert {cfg.single_pass for cfg in configs} == {False, True}
        previous = configs

    # Non-SM121 remains strictly split-only on decode and rejects single_pass=True.
    sm120_configs = {cfg for _, cfg in contract.choices(query, SM120)}
    assert {cfg.single_pass for cfg in sm120_configs} == {False}
    sp_cfg = SparseMlaConfig(
        max_chunks_per_row=1,
        split_chunk_size=1,
        single_pass=True,
        v41_compute_mode="bf16" if cache_format == "deepseek_v41" else "fp8",
        v41_heads_per_block=16,
    )
    assert contract.configure(query, device=SM121, override=sp_cfg).pinned == sp_cfg
    with pytest.raises(ValueError, match="does not match the declared query"):
        contract.validate_config(query, sp_cfg, SM120)
    with pytest.raises(ValueError, match="does not match the declared query"):
        contract.validate_config(query, sp_cfg, None)

    # Pinning split decode on an SM121 single-pass default succeeds too.
    split_cfg = next(cfg for cfg in previous if not cfg.single_pass)
    assert (
        contract.configure(query, device=SM121, override=split_cfg).pinned == split_cfg
    )

    # Invalid single-pass geometry is still rejected.
    with pytest.raises(ValueError, match="no split workspace"):
        contract.validate_config(
            query, replace(sp_cfg, max_chunks_per_row=10, split_chunk_size=64), SM121
        )


@pytest.mark.parametrize("swa_width", [2051, 2112])
def test_dsv4_rejects_glm_only_swa_widths_for_sm121_single_pass(swa_width: int) -> None:
    """GLM-only exact widths (2051, 2112) must not select or race single-pass on DSV4."""
    for cache_format in ("deepseek_v4", None):
        assert (
            _should_use_sm121_single_pass_decode(
                rows=32,
                heads=64,
                swa_width=swa_width,
                indexed_width=512,
                swa_page_size=64,
                indexed_page_size=64,
                compute_capability=(12, 1),
                cache_format=cache_format,
            )
            is False
        )
    query = _decode_query(
        heads=64,
        rows=32,
        swa_width=swa_width,
        indexed_width=512,
        cache_format="deepseek_v4",
    )
    assert _sm121_decode_single_pass_supported(query, SM121) is False
    assert _single_pass(query, SM121) is False
    assert TUNING.default_config(query, SM121).single_pass is False
    assert {cfg.single_pass for _, cfg in TUNING.choices(query, SM121)} == {False}
    sp_cfg = SparseMlaConfig(
        max_chunks_per_row=1,
        split_chunk_size=1,
        single_pass=True,
        v41_compute_mode="fp8",
        v41_heads_per_block=16,
    )
    with pytest.raises(ValueError, match="does not match the declared query"):
        TUNING.validate_config(query, sp_cfg, SM121)


def test_compile_compressed_sparse_mla_resolves_device_for_bf16_single_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """compile_compressed_sparse_mla validates compute_mode=bf16 against the target device."""
    from types import SimpleNamespace

    from b12x.attention.compressed_sparse_mla import _preparation as prep_mod
    from b12x.preparation import device as device_mod

    query = _decode_query(
        heads=64,
        rows=16,
        swa_width=128,
        indexed_width=512,
        cache_format="deepseek_v41",
    )
    query = replace(query, compute_mode="bf16")
    sp_cfg = SparseMlaConfig(
        max_chunks_per_row=1,
        split_chunk_size=1,
        single_pass=True,
        v41_compute_mode="bf16",
        v41_heads_per_block=16,
    )
    fake_launch = (SimpleNamespace(__b12x_programs__=("fake",)),)
    monkeypatch.setattr(prep_mod, "_lower_launch", lambda q, c, o: fake_launch)
    monkeypatch.setattr(prep_mod, "_lower_indexed_mapper", lambda q, c, o: None)

    monkeypatch.setattr(
        device_mod,
        "detect_device",
        lambda _dev=None: SimpleNamespace(identity=SM121),
    )
    programs = prep_mod.compile_compressed_sparse_mla.__wrapped__(
        TUNING.encode_query(query),
        TUNING.encode_config(sp_cfg),
        0,
    )
    assert programs.launch is fake_launch

    monkeypatch.setattr(
        device_mod,
        "detect_device",
        lambda _dev=None: SimpleNamespace(identity=SM120),
    )
    with pytest.raises(ValueError, match="does not match the declared query"):
        prep_mod.compile_compressed_sparse_mla.__wrapped__(
            TUNING.encode_query(query),
            TUNING.encode_config(sp_cfg),
            0,
        )


def _prepare_and_bind(session, plan, bind_args, run_args, output):
    def prepare_call(state):
        (spec,) = state.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=output.device)
        trial_out = torch.empty_like(output)
        binding = state.bind_for_preparation(scratch=scratch, **bind_args)
        return PreparedCall(
            run=lambda: state.run(binding, **run_args, out=trial_out),
            output=trial_out,
            owners=(scratch, binding),
        )

    session.prepare(
        (plan.request(name="sm121-single-pass", prepare_call=prepare_call),)
    )
    (spec,) = plan.scratch_specs()
    scratch = torch.empty(spec.shape, dtype=spec.dtype, device=output.device)
    return mla.bind(plan, scratch=scratch, **bind_args), scratch


@pytest.mark.parametrize(
    (
        "cache_format",
        "heads",
        "rows",
        "swa_width",
        "indexed_width",
        "use_sink",
        "return_lse",
        "compute_mode",
    ),
    [
        ("deepseek_v41", 64, 16, 128, 512, True, True, "auto"),
        ("deepseek_v41", 64, 16, 128, 512, False, False, "bf16"),
        ("deepseek_v41", 64, 16, 128, 2048, False, True, "auto"),
        ("deepseek_v41", 128, 8, 128, 512, False, False, "auto"),
        ("deepseek_v4", 64, 16, 128, 512, False, True, "auto"),
    ],
)
@torch.inference_mode()
def test_sm121_single_pass_decode_parity_override_and_cudagraph(
    cache_format: str,
    heads: int,
    rows: int,
    swa_width: int,
    indexed_width: int,
    use_sink: bool,
    return_lse: bool,
    compute_mode: str,
) -> None:
    device = require_b12x()
    identity = detect_device(device).identity
    if identity.compute_capability != (12, 1):
        pytest.skip("SM121 single-pass decode default test requires SM121 GPU")

    page_size = 64
    num_swa_pages = max(4, swa_width // page_size + 2)
    num_idx_pages = max(4, indexed_width // page_size + 2)
    gen = torch.Generator(device=device).manual_seed(20261212 + heads + rows)

    if cache_format == "deepseek_v41":
        gs = torch.linspace(0.05, 0.5, 32, device=device).repeat_interleave(16)
        swa_kv = (
            torch.randn((num_swa_pages * page_size, 512), device=device, generator=gen)
            * gs
        ).bfloat16()
        swa_packed = pack_deepseek_v41_cache_reference(
            swa_kv, page_size=page_size, cache_kind="swa"
        )
        swa_cache = torch.zeros(
            (num_swa_pages + 1, swa_packed.shape[1]), device=device, dtype=torch.uint8
        )
        swa_cache[1:].copy_(swa_packed)

        idx_kv = (
            torch.randn((num_idx_pages * page_size, 512), device=device, generator=gen)
            * gs.flip(0)
        ).bfloat16()
        idx_packed = pack_deepseek_v41_cache_reference(
            idx_kv, page_size=page_size, cache_kind="indexed"
        )
        idx_cache = torch.zeros(
            (num_idx_pages + 1, idx_packed.shape[1]), device=device, dtype=torch.uint8
        )
        idx_cache[1:].copy_(idx_packed)
        page_table = (
            torch.arange(1, num_idx_pages + 1, device=device, dtype=torch.int32)
            .unsqueeze(0)
            .expand(rows, -1)
            .contiguous()
        )
    else:
        swa_kv = (
            torch.randn((num_swa_pages * page_size, 448), device=device, generator=gen)
            * 0.2
        ).bfloat16()
        swa_kr = (
            torch.randn((num_swa_pages * page_size, 64), device=device, generator=gen)
            * 0.1
        ).bfloat16()
        swa_packed = pack_compressed_sparse_mla_kv_cache_reference(
            swa_kv, swa_kr, page_size=page_size
        )
        swa_cache = torch.zeros(
            (num_swa_pages + 1, swa_packed.shape[1]),
            device=device,
            dtype=swa_packed.dtype,
        )
        swa_cache[1:].copy_(swa_packed)

        idx_kv = (
            torch.randn((num_idx_pages * page_size, 448), device=device, generator=gen)
            * 0.2
        ).bfloat16()
        idx_kr = (
            torch.randn((num_idx_pages * page_size, 64), device=device, generator=gen)
            * 0.1
        ).bfloat16()
        idx_packed = pack_compressed_sparse_mla_kv_cache_reference(
            idx_kv, idx_kr, page_size=page_size
        )
        idx_cache = torch.zeros(
            (num_idx_pages + 1, idx_packed.shape[1]),
            device=device,
            dtype=idx_packed.dtype,
        )
        idx_cache[1:].copy_(idx_packed)
        page_table = None

    q = (
        torch.randn(
            (rows, heads, 512), dtype=torch.bfloat16, device=device, generator=gen
        )
        * 0.15
    ).contiguous()
    swa_indices = (
        (torch.arange(swa_width, device=device, dtype=torch.int32) + page_size)
        .repeat(rows, 1)
        .contiguous()
    )
    swa_lengths = torch.full((rows,), swa_width, dtype=torch.int32, device=device)
    swa_lengths[0] = 0
    swa_lengths[1] = 65
    idx_offset = 0 if cache_format == "deepseek_v41" else page_size
    idx_indices = (
        (torch.arange(indexed_width, device=device, dtype=torch.int32) + idx_offset)
        .repeat(rows, 1)
        .contiguous()
    )
    idx_lengths = torch.full((rows,), indexed_width, dtype=torch.int32, device=device)
    idx_lengths[0] = 0
    idx_lengths[1] = 65
    attn_sink = (
        torch.linspace(-1.0, 0.5, heads, device=device, dtype=torch.float32)
        if use_sink
        else None
    )

    out_sp = torch.full_like(q, float("nan"))
    out_graph = torch.full_like(q, float("nan"))
    caps = mla.Caps(
        device=device,
        num_q_heads=heads,
        max_q_rows=rows,
        max_width=swa_width + indexed_width,
        swa_width=swa_width,
        indexed_width=indexed_width,
        swa_page_size=page_size,
        indexed_page_size=page_size,
        max_page_table_width=num_idx_pages if cache_format == "deepseek_v41" else 0,
        cache_format=cache_format,
        mode="decode",
        use_cuda_graph=True,
        compute_mode=compute_mode,
    )
    inv = mla.invocation_from_tensors(
        q=q,
        swa_k_cache=swa_cache,
        indexed_k_cache=idx_cache,
        attn_sink=attn_sink,
        out=out_sp,
        return_lse=return_lse,
    )
    plan = mla.plan(caps, invocation=inv)
    bind_args = dict(
        q=q,
        swa_indices=swa_indices,
        swa_lengths=swa_lengths,
        indexed_indices=idx_indices,
        indexed_lengths=idx_lengths,
        indexed_page_table=page_table,
    )
    run_args = dict(
        swa_k_cache=swa_cache,
        indexed_k_cache=idx_cache,
        sm_scale=512**-0.5,
        attn_sink=attn_sink,
        return_lse=return_lse,
    )
    with PreparationSession(device=device, autotune=False, cache_dir=None) as session:
        binding, _scratch = _prepare_and_bind(
            session, plan, bind_args, run_args, out_sp
        )
        assert plan.selection.config.single_pass is True

        res_eager = mla.run(binding=binding, **run_args, out=out_sp)
        torch.cuda.synchronize()
        lse_eager = res_eager[1].clone() if return_lse else None

        # Compare against explicit split-decode override on the exact same inputs.
        split_cfg = next(
            cfg
            for _, cfg in TUNING.choices(plan.query, identity)
            if not cfg.single_pass
            and cfg.v41_compute_mode == plan.selection.config.v41_compute_mode
        )
        out_split = torch.full_like(q, float("nan"))
        split_plan = mla.plan(caps, invocation=inv, override=split_cfg)
        split_binding, _split_scratch = _prepare_and_bind(
            session, split_plan, bind_args, run_args, out_split
        )
        assert split_plan.selection.config.single_pass is False
        res_split = mla.run(binding=split_binding, **run_args, out=out_split)
        torch.cuda.synchronize()
        assert (out_sp - out_split).abs().max().item() < 2e-2
        assert torch.equal(out_sp[0], torch.zeros_like(out_sp[0]))
        if return_lse:
            torch.testing.assert_close(lse_eager, res_split[1], atol=1e-2, rtol=1e-3)

        # Reference parity on active rows.
        ref_extra_indices = (
            idx_indices + page_size if cache_format == "deepseek_v41" else idx_indices
        )
        ref_out = compressed_sparse_mla_reference(
            q=q,
            swa_k_cache=swa_cache,
            swa_indices=swa_indices,
            swa_topk_lengths=swa_lengths,
            sm_scale=512**-0.5,
            swa_page_size=page_size,
            extra_k_cache=idx_cache,
            extra_indices=ref_extra_indices,
            extra_topk_lengths=idx_lengths,
            extra_page_size=page_size,
            attn_sink=attn_sink,
            cache_format=cache_format,
        )
        assert (out_sp.float() - ref_out.float()).abs().max().item() < 5e-2

        # Bitwise CUDAGraph replay with live-mutated q and sequence lengths.
        g = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(g):
                mla.run(binding=binding, **run_args, out=out_graph)
            q.mul_(0.8)
            swa_lengths[2] = 0
            idx_lengths[2] = 0
            g.replay()
            res_mut = mla.run(binding=binding, **run_args, out=out_sp)
            torch.cuda.synchronize()
            del res_mut
            assert torch.equal(out_graph, out_sp)
        finally:
            g.reset()
