"""SM121 (GB10) MoE router defaults, torch reachability, and GPU graph replay parity."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.gemm import bf16_gemv
from b12x.gemm.bf16_gemv._tuning import TUNING, GemvConfig, GemvQuery
from b12x.preparation import DeviceIdentity, PreparationSession, PreparedCall
from b12x.preparation.device import detect_device
from b12x.testing.reference.helpers import require_b12x

SM121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
SM120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
SM120_LOW = DeviceIdentity("nvidia", (12, 0), 48, "SM120-48SM")
SM103 = DeviceIdentity("nvidia", (10, 3), 160, "SM103")


def _q(
    *,
    max_rows: int,
    in_features: int,
    out_features: int,
    output_dtype: str = "float32",
    bias_dtype: str | None = None,
    effort: str = "default",
) -> GemvQuery:
    return GemvQuery(
        source_dtype="bfloat16",
        weight_dtype="bfloat16",
        max_rows=max_rows,
        in_features=in_features,
        out_features=out_features,
        source_contiguous=True,
        source_aligned=True,
        weight_contiguous=True,
        weight_aligned=True,
        output_dtype=output_dtype,
        output_contiguous=True,
        output_aligned=True,
        bias_dtype=bias_dtype,
        autotune_effort=effort,
    )


@pytest.mark.parametrize("n,expected_sk", [(32, 8), (384, 4), (512, 4)])
@pytest.mark.parametrize("out_dtype", ["float32", "bfloat16"])
def test_sm121_k5120_routers_use_tc_at_m5_to_m8_and_keep_simt_for_m1_to_m4(
    n: int, expected_sk: int, out_dtype: str
) -> None:
    expected_simt_rows = 2 if n == 32 else 4
    for m in (1, 2, 4):
        q = _q(max_rows=m, in_features=5120, out_features=n, output_dtype=out_dtype)
        cfg = TUNING.default_config(q, SM121)
        assert cfg == GemvConfig(
            backend="simt", rows_per_tile=expected_simt_rows, block_threads=128
        )
    for m in (5, 6, 7, 8):
        q = _q(max_rows=m, in_features=5120, out_features=n, output_dtype=out_dtype)
        cfg = TUNING.default_config(q, SM121)
        assert cfg == GemvConfig(backend="tc", split_k=expected_sk)
        TUNING.validate_config(q, cfg, SM121)
        assert {
            c for _, c in TUNING.choices(replace(q, autotune_effort="off"), SM121)
        } == {cfg}
        for level in ("default", "audit"):
            choices = {
                c for _, c in TUNING.choices(replace(q, autotune_effort=level), SM121)
            }
            assert cfg in choices
        # Low-SM SM120 (48 SMs) and device=None preserve SIMT on K=5120 routers.
        for other in (SM120_LOW, None):
            assert TUNING.default_config(q, other).backend == "simt"


@pytest.mark.parametrize(
    "n,k,out_dtype,expected_sk",
    [
        (32, 4096, "float32", 8),
        (32, 5120, "float32", 8),
        (64, 4096, "float32", 4),
        (64, 4096, "bfloat16", 4),
        (128, 2048, "float32", 4),
        (128, 2560, "float32", 4),
        (128, 3072, "float32", 4),
        (128, 4096, "float32", 4),
        (128, 4096, "bfloat16", 4),
        (160, 4096, "float32", 4),
        (256, 2048, "float32", 4),
        (256, 2560, "float32", 4),
        (256, 4096, "float32", 4),
        (256, 4096, "bfloat16", 4),
        (256, 7168, "float32", 4),
    ],
)
@pytest.mark.parametrize("m", [17, 24, 32, 48])
def test_sm121_narrow_routers_m17_to_m48_default_to_tc_with_torch_unpruned(
    n: int, k: int, out_dtype: str, expected_sk: int, m: int
) -> None:
    q = _q(max_rows=m, in_features=k, out_features=n, output_dtype=out_dtype)
    cfg = TUNING.default_config(q, SM121)
    assert cfg == GemvConfig(backend="tc", split_k=expected_sk)
    TUNING.validate_config(q, cfg, SM121)
    assert {c for _, c in TUNING.choices(replace(q, autotune_effort="off"), SM121)} == {
        cfg
    }
    for level in ("default", "audit"):
        choices = {
            c for _, c in TUNING.choices(replace(q, autotune_effort=level), SM121)
        }
        assert cfg in choices
        assert GemvConfig(backend="torch") in choices

    # Low-SM SM120 (48 SMs) and device=None stay on torch (unchanged).
    for other in (SM120_LOW, None):
        assert TUNING.default_config(q, other) == GemvConfig(backend="torch")


@pytest.mark.parametrize(
    "m,n,k,out_dtype",
    [
        # Small K < 4096 at N < 128 stays torch
        (32, 32, 2048, "float32"),
        (32, 64, 2048, "float32"),
        # Short K < 2048 at N >= 128 stays torch
        (32, 128, 1024, "float32"),
        (32, 256, 1536, "bfloat16"),
        # Wider N > 256 at M=17..48 stays torch
        (32, 384, 5120, "float32"),
        (32, 512, 4096, "float32"),
        # Rows above M=48 stay torch
        (49, 128, 4096, "float32"),
        (64, 256, 4096, "float32"),
        (64, 256, 7168, "float32"),
    ],
)
def test_sm121_narrow_router_out_of_scope_boundaries_keep_torch(
    m: int, n: int, k: int, out_dtype: str
) -> None:
    q = _q(max_rows=m, in_features=k, out_features=n, output_dtype=out_dtype)
    assert TUNING.default_config(q, SM121) == GemvConfig(backend="torch")


@pytest.mark.parametrize("n", [32, 64, 128, 160, 256, 384, 512])
@pytest.mark.parametrize("k", [2048, 4096, 5120])
def test_sm121_router_integer_row_sweep_stays_legal_and_reachable(
    n: int, k: int
) -> None:
    for m in (1, 4, 5, 6, 8, 9, 16, 17, 24, 32, 48, 49, 64):
        q = _q(max_rows=m, in_features=k, out_features=n, output_dtype="float32")
        default = TUNING.default_config(q, SM121)
        TUNING.validate_config(q, default, SM121)
        choices = {c for _, c in TUNING.choices(q, SM121)}
        assert default in choices
        assert {
            c for _, c in TUNING.choices(replace(q, autotune_effort="off"), SM121)
        } == {default}


@pytest.mark.parametrize(
    "m,n,k,out_dtype,expected_sk",
    [
        (6, 32, 5120, "float32", 8),
        (6, 384, 5120, "float32", 4),
        (8, 384, 5120, "bfloat16", 4),
        (8, 512, 5120, "float32", 4),
        (17, 128, 2048, "float32", 4),
        (32, 128, 4096, "float32", 4),
        (32, 256, 2560, "float32", 4),
        (32, 256, 7168, "float32", 4),
        (48, 64, 4096, "bfloat16", 4),
        (48, 256, 4096, "bfloat16", 4),
    ],
)
def test_sm121_router_default_cuda_graph_replay_parity(
    m: int, n: int, k: int, out_dtype: str, expected_sk: int
) -> None:
    device = require_b12x()
    if detect_device(device).identity.compute_capability != (12, 1):
        pytest.skip("requires SM121")

    torch.manual_seed(121)
    dt = torch.float32 if out_dtype == "float32" else torch.bfloat16
    source = (
        torch.randn((m, k), device=device, dtype=torch.bfloat16) * 0.25
    ).contiguous()
    weight = (
        torch.randn((n, k), device=device, dtype=torch.bfloat16) * 0.25
    ).contiguous()
    out = torch.full((m, n), float("nan"), device=device, dtype=dt)

    query = bf16_gemv.query_from_call(source, weight, out=out)
    plan = bf16_gemv.plan(query)

    def prepare_call(state):
        return PreparedCall(run=lambda: state.run(source, weight, out=out))

    with PreparationSession(
        device=device, autotune=False, compile_workers=2
    ) as session:
        session.prepare((plan.request(name="router", prepare_call=prepare_call),))
        session.freeze()
        assert plan.selection.config == GemvConfig(backend="tc", split_k=expected_sk)

        expected = (source.float() @ weight.float().T).to(dt)
        with kernel_resolution_guard("SM121 bf16_gemv router replay"):
            bf16_gemv.mm(source, weight, out=out, plan=plan)
            assert torch.isfinite(out).all() and torch.count_nonzero(out) > 0
            rtol, atol = (2e-2, 2e-2) if dt == torch.bfloat16 else (1e-2, 1e-2)
            torch.testing.assert_close(
                out.float(), expected.float(), rtol=rtol, atol=atol
            )

            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):
                    bf16_gemv.mm(source, weight, out=out, plan=plan)
                source.neg_()
                out.fill_(float("nan"))
                allocated = torch.cuda.memory_allocated(device)
                graph.replay()
                torch.cuda.synchronize(device)
                assert torch.cuda.memory_allocated(device) == allocated
                assert torch.isfinite(out).all() and torch.count_nonzero(out) > 0
                torch.testing.assert_close(
                    out.float(), (-expected.float()), rtol=rtol, atol=atol
                )
            finally:
                graph.reset()
