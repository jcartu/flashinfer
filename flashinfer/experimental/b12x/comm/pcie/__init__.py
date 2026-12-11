"""PCIe collectives for SM12x multi-GPU boxes (no NVLink).

Caller-owned runtimes retain CUDA-IPC handles and mapped peer buffers.
``query_from_runtime`` and ``plan`` declare work for an established channel;
``PreparationSession`` prepares the plan required by mathematical methods.
``AllReduce.plan`` declares eligible native transports for joint group tuning.
DCP head gathers and LSE reduce-scatter tune their launch geometry. Equivalent
shape/dtype/layout declarations share a selection regardless of request name.
The benchmark operands and arithmetic checks live in this package; preparation
coordinators exchange readiness and per-rank timing contributions. See README.md.
Pools select only channels provisioned before preparation.

Fused one-shot reduction supports up to 64 contiguous rows on qualified TP4
BF16 payload-ready channels, and up to 36 rows on other transports with independently
declared input, residual, normalization weight, and output dtypes (FP16, BF16,
or FP32). Declare the actual ``residual``, ``weight``, and ``out`` tensors with
``AllReduce.plan(inp, operation="all_reduce_fused_add_rms_norm", ...)``.
``zero_centered=True`` applies ``1 + weight``. ``reduction_dtype`` optionally
rounds the FP32 collective sum before adding the residual. Both arithmetic
options must match between planning and execution. ``residual_out=residual``
updates the residual in place; normalized output requires separate storage.
For FP32 residuals and BF16 normalized output, use an FP32 residual tensor and
BF16 ``out`` at both calls. These options specialize the existing one-shot
kernel; DMA and hierarchical collectives do not provide this operation.

- ``AllReduce``: peer-safe world-size dispatch. TP2-TP8 use the all-peer
  oneshot path; TP9/TP10/TP12/TP16 use bounded-degree islands of up to four GPUs.
- ``OneshotAllReduce``: low-level one-shot all-reduce
  (+ ``all_reduce_fused_add_rms_norm``).
- ``DmaAllReduce``: CE-copy ring reduce-scatter + all-gather for prefill
  sizes, preserving explicitly configured transport crossovers.
- ``PCIeTwoShotBF16``: single-rounding BF16 reduce-scatter, all-gather, and
  all-reduce with FP32 accumulation followed by one BF16 rounding.
- ``TwoShotReduceScatter``: two-shot sequence-parallel collectives with
  per-token FP8-e4m3 transport.
- ``DcpAllToAll``: DCP attention exchange with fused LSE reduce-scatter.
- ``DcpTopKOwnerExchange``: exact DCP candidate owner staging.
- ``VocabParallelArgmax``: TP8/TP12/TP16 fused BF16 add and exact global
  greedy argmax.

Every device kernel is authored in Python with CuTe DSL. Host-side CUDA
Runtime/Driver calls are also made from Python; this package contains no
repo-authored C++ or CUDA source and never invokes a native extension build.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..._lib.meta import OpMeta, Provenance, install_lazy_api

META = OpMeta(
    name="pcie",
    group="comm",
    api_style="planned",
    entry_points=(
        "Plan",
        "PcieConfig",
        "PcieQuery",
        "CollectiveConfig",
        "CollectiveQuery",
        "plan",
        "query_from_runtime",
        "AllReduce",
        "OneshotAllReduce",
        "OneshotAllReducePool",
        "DmaAllReduce",
        "supports_segmented_all_gather",
        "PCIeTwoShotBF16",
        "WireMxfp8RSAG",
        "scale_mma_num_bytes",
        "TwoShotReduceScatter",
        "DcpAllToAll",
        "DcpAllToAllPool",
        "DCP_GATHER_PULL_SUPPORTS_RANK_MAJOR_OUT",
        "DcpTopKOwnerExchange",
        "VocabParallelArgmax",
        "kimi_topk16",
        "parse_oneshot_max_size",
        "lse_reduce_scatter_reference",
        "owner_stage_reference",
        "CudaRTLibrary",
        "ISLAND_WIDE_MAX_BLOCKS",
        "allocate_shared_buffer",
        "channel_has_eager_ptrs",
        "dma_query_from_metadata",
        "get_tp8_ro_mix7168_launcher",
        "get_tp8_ro_norm3584_launcher",
        "get_tp8_ro_resnorm7168_launcher",
        "oneshot_grouped_inputs",
        "oneshot_has_eager_tables",
        "oneshot_prepare_fused_call",
        "owner_collective",
        "owner_plan",
        "owner_prepared_call",
        "owner_query_from_runtime",
        "run_island_mix7168",
        "run_island_norm3584",
        "run_island_resnorm7168",
        "supports_island_fused_rows",
        "twoshot_prepared_call",
        "is_supported",
    ),
    dtypes=("bf16", "fp32", "fp8_e4m3", "int32", "int64"),
    requires=("multi_gpu",),
    provenance=Provenance(
        repo="https://github.com/lukealonso/b12x",
        commit="6627d342",
        paths=("b12x/distributed/",),
    ),
    test_path="tests/experimental/b12x/comm/test_pcie.py",
    since="0.7.0",
    notes="Python/CuTe DSL collectives with Python CUDA Runtime/Driver control.",
)

if TYPE_CHECKING:  # static analysis only; runtime resolution is lazy
    from .api import (  # noqa: F401
        Plan,
        PcieConfig,
        PcieQuery,
        CollectiveConfig,
        CollectiveQuery,
        plan,
        query_from_runtime,
        AllReduce,
        DcpAllToAll,
        DcpAllToAllPool,
        DCP_GATHER_PULL_SUPPORTS_RANK_MAJOR_OUT,
        DcpTopKOwnerExchange,
        DmaAllReduce,
        supports_segmented_all_gather,
        OneshotAllReduce,
        OneshotAllReducePool,
        PCIeTwoShotBF16,
        WireMxfp8RSAG,
        scale_mma_num_bytes,
        TwoShotReduceScatter,
        VocabParallelArgmax,
        is_supported,
        kimi_topk16,
        lse_reduce_scatter_reference,
        owner_stage_reference,
        parse_oneshot_max_size,
    )

install_lazy_api(globals(), META)
