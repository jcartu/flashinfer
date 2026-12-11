"""Public surface for comm.pcie (docs in the op ``__init__``)."""

from __future__ import annotations

from ..._lib.gating import is_b12x
from .pcie_allreduce import (
    PCIeAllReduce as AllReduce,
)
from .pcie_dcp_a2a import (
    PCIeDCPA2A as DcpAllToAll,
)
from .pcie_dcp_a2a import (
    PCIeDCPA2APool as DcpAllToAllPool,
)
from .pcie_dcp_a2a import (
    DCP_GATHER_PULL_SUPPORTS_RANK_MAJOR_OUT,
    kimi_topk16,
    lse_reduce_scatter_reference,
)
from .pcie_dcp_topk import (
    PCIeDCPTopKOwnerExchange as DcpTopKOwnerExchange,
    owner_stage_reference,
)
from .pcie_dma import (
    PCIeDmaAllReduce as DmaAllReduce,
    supports_segmented_all_gather,
)
from .pcie_oneshot import (
    PCIeOneshotAllReduce as OneshotAllReduce,
)
from .pcie_oneshot import (
    PCIeOneshotAllReducePool as OneshotAllReducePool,
)
from .pcie_oneshot import (
    parse_pcie_oneshot_max_size as parse_oneshot_max_size,
)
from .pcie_twoshot_bf16 import PCIeTwoShotBF16
from .pcie_wire_mxfp8 import (
    PCIeWireMxfp8RSAG as WireMxfp8RSAG,
    scale_mma_num_bytes,
)
from .pcie_twoshot import (
    PCIeTwoShotSP as TwoShotReduceScatter,
)
from .pcie_vocab_argmax import (
    PCIeVocabParallelArgmax as VocabParallelArgmax,
)
from ._preparation import plan, query_from_runtime
from ._tuning import PcieConfig, PcieQuery
from ._collective_tuning import CollectiveConfig, CollectiveQuery
from ._cuda_ipc import CudaRTLibrary
from ._dma_preparation import query_from_metadata as dma_query_from_metadata
from ._oneshot_preparation import (
    _grouped_inputs as oneshot_grouped_inputs,
    _prepare_fused_call as oneshot_prepare_fused_call,
    _state as _oneshot_state,
)
from ._owner_preparation import (
    collective as owner_collective,
    plan as owner_plan,
    prepared_call as owner_prepared_call,
    query_from_runtime as owner_query_from_runtime,
)
from ._row_reductions import (
    ISLAND_WIDE_MAX_BLOCKS,
    get_tp8_ro_mix7168_launcher,
    get_tp8_ro_norm3584_launcher,
    get_tp8_ro_resnorm7168_launcher,
    run_island_mix7168,
    run_island_norm3584,
    run_island_resnorm7168,
    supports_island_fused_rows,
)
from ._twoshot_preparation import prepared_call as twoshot_prepared_call
from b12x.preparation import Plan


def oneshot_has_eager_tables(channel) -> bool:
    """Return True when a oneshot channel has eager pointer tables provisioned."""
    return bool(getattr(_oneshot_state(channel), "eager_tables", None))


def channel_has_eager_ptrs(channel) -> bool:
    """Return True when a oneshot channel exposes eager peer pointers."""
    return getattr(channel, "_eager_ptrs", None) is not None


def allocate_shared_buffer(
    exchange_group, nbytes: int, *, zero_fill: bool = True, ipc=None
):
    """Allocate a symmetric IPC-shared byte buffer across ``exchange_group``."""
    return OneshotAllReduce._allocate_shared_buffer(
        exchange_group, nbytes, zero_fill=zero_fill, ipc=ipc
    )


def is_supported(device=None) -> bool:
    """True on SM120/SM121 with >= 2 visible CUDA devices.

    Device programs are compiled and primed by PreparationSession before use;
    no repo-authored C++/CUDA extension or runtime nvcc build is involved.
    """
    import torch

    return is_b12x(device) and torch.cuda.device_count() >= 2


__all__ = [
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
]
