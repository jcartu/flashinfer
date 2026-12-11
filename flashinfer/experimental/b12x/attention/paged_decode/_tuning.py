"""Configuration contract for paged decode/verify attention."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields

from b12x.preparation import (
    FrozenMapping,
    Knob,
    ParameterBinding,
    ParameterSpace,
    TuningContract,
)
from b12x.preparation._efficiency import (
    capture_autotune_effort,
)

from .._shared.nvfp4 import is_nvfp4_kv_format, kv_stage_sizes
from ._kernel import (
    MSA_BLOCK_TOKENS,
    MSA_DECODE_MAX_Q,
    MSA_SMEM_BYTES,
    MSA_TOPK,
    SMEM_LIMIT,
    default_max_splits,
)

HEAD_DIMS = ((256, 256), (192, 128), (128, 128), (64, 64))
NVFP4_HEAD_DIMS = ((256, 256), (192, 128), (128, 128))
KV_DTYPES = ("bfloat16", "float8_e4m3fn", "nvfp4_4o6k", "nvfp4_4o6kv")
PAGE_SIZES = (64, 128)
MAX_Q_PER_REQ = 16
MAX_SPLITS = 128
DESCALE_LAYOUTS = ("tensor", "request", "head")
SINK_LAYOUTS = ("head", "row")


def _consumer_warps(query):
    if query.head_dim_vo == 256:
        return 4
    if is_nvfp4_kv_format(query.kv_dtype):
        rows = query.group_size * query.max_q_per_req
        return 4 if (rows + 15) // 16 <= 4 else 8
    return 8


@dataclass(frozen=True, kw_only=True)
class PagedDecodeQuery:
    """Geometry and masking contract of one layer family."""

    kv_dtype: str
    num_q_heads: int
    num_kv_heads: int
    head_dim_qk: int
    head_dim_vo: int
    page_size: int
    max_batch: int
    max_q_per_req: int
    window_left: int
    causal: bool
    has_sinks: bool
    descale_layout: str
    sm_count: int
    caller_owned_placeholders: bool = False
    has_relative_bias: bool = False
    sink_layout: str = "head"
    tail_pages_per_request: int = 0
    msa_block_sparse: bool = False
    autotune_effort: str = field(default_factory=capture_autotune_effort)

    @property
    def group_size(self) -> int:
        return self.num_q_heads // self.num_kv_heads

    @property
    def max_total_q(self) -> int:
        return self.max_batch * self.max_q_per_req


@dataclass(frozen=True, kw_only=True)
class PagedDecodeConfig:
    """Kernel knobs: split-KV partition and CTA organization."""

    split_kv: bool
    max_splits: int
    head_splits: int
    stage_rows: int
    num_stages: int
    min_tiles_per_split: int

    @classmethod
    def from_config(cls, payload: FrozenMapping) -> "PagedDecodeConfig":
        expected = {f.name for f in fields(cls)}
        if set(payload) != expected:
            raise ValueError(
                f"paged_decode config fields must be {sorted(expected)}, got {sorted(payload)}"
            )
        return cls(**dict(payload))

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def validate_query(query: PagedDecodeQuery) -> None:
    if not isinstance(query, PagedDecodeQuery):
        raise TypeError("paged_decode query must be PagedDecodeQuery")
    if query.kv_dtype not in KV_DTYPES:
        raise ValueError(f"KV dtype must be one of {KV_DTYPES}, got {query.kv_dtype!r}")
    if (query.head_dim_qk, query.head_dim_vo) not in HEAD_DIMS:
        raise ValueError(f"head dims must be one of {HEAD_DIMS}")
    if query.page_size not in PAGE_SIZES:
        raise ValueError(f"page size must be one of {PAGE_SIZES}")
    if (
        query.num_kv_heads <= 0
        or query.num_q_heads <= 0
        or query.num_q_heads % query.num_kv_heads
    ):
        raise ValueError("query heads must be a positive multiple of KV heads")
    if not 1 <= query.max_q_per_req <= MAX_Q_PER_REQ:
        raise ValueError(f"max_q_per_req must be in [1, {MAX_Q_PER_REQ}]")
    if query.max_batch <= 0 or query.sm_count <= 0:
        raise ValueError("max_batch and sm_count must be positive")
    if (
        type(query.tail_pages_per_request) is not int
        or query.tail_pages_per_request < 0
    ):
        raise ValueError("tail_pages_per_request must be a nonnegative integer")
    if (
        query.tail_pages_per_request
        and query.tail_pages_per_request * query.page_size
        < query.page_size - 1 + query.max_q_per_req
    ):
        raise ValueError(
            "private tail pages must cover a partial page and every query row"
        )
    if query.window_left < -1:
        raise ValueError("window_left must be -1 (none) or nonnegative")
    if query.sink_layout not in SINK_LAYOUTS:
        raise ValueError(f"sink_layout must be one of {SINK_LAYOUTS}")
    if query.sink_layout == "row" and not query.has_sinks:
        raise ValueError("a per-row sink layout requires has_sinks")
    if query.descale_layout not in DESCALE_LAYOUTS:
        raise ValueError(f"descale_layout must be one of {DESCALE_LAYOUTS}")
    if is_nvfp4_kv_format(query.kv_dtype):
        if (query.head_dim_qk, query.head_dim_vo) not in NVFP4_HEAD_DIMS:
            raise ValueError(f"NVFP4 decode requires head dims in {NVFP4_HEAD_DIMS}")
        if not query.causal:
            raise ValueError("NVFP4 decode currently supports causal=True only")
        if query.descale_layout != "tensor":
            raise ValueError(
                "NVFP4 decode uses block-16 scales, not FP8 descale_layout"
            )
    if query.msa_block_sparse:
        if query.kv_dtype != "nvfp4_4o6k":
            raise ValueError(
                "paged_decode msa_block_sparse currently supports kv_dtype='nvfp4_4o6k' only"
            )
        if (query.head_dim_qk, query.head_dim_vo) != (128, 128):
            raise ValueError("msa_block_sparse requires head_dim=(128, 128)")
        if query.page_size != MSA_BLOCK_TOKENS:
            raise ValueError(
                f"msa_block_sparse requires page_size={MSA_BLOCK_TOKENS}"
            )
        if query.window_left != -1:
            raise ValueError("msa_block_sparse does not support window_left >= 0")
        if query.has_sinks:
            raise ValueError("msa_block_sparse does not support attention sinks")
        if query.has_relative_bias:
            raise ValueError(
                "msa_block_sparse does not support relative attention bias"
            )
        if query.tail_pages_per_request != 0:
            raise ValueError("msa_block_sparse does not support private tail pages")
        if query.max_q_per_req > MSA_DECODE_MAX_Q:
            raise ValueError(
                f"msa_block_sparse requires max_q_per_req <= {MSA_DECODE_MAX_Q}, got {query.max_q_per_req}"
            )
    if not any(_rows_fit(query, hs) for hs in _head_split_choices(query)):
        raise ValueError("no head split fits the query rows into one CTA")


def _head_split_choices(query: PagedDecodeQuery) -> tuple[int, ...]:
    return tuple(hs for hs in (1, 2, 4, 8, 16) if query.group_size % hs == 0)


def _rows_fit(query: PagedDecodeQuery, head_splits: int) -> bool:
    rows = (query.group_size // head_splits) * query.max_q_per_req
    return (rows + 15) // 16 <= _consumer_warps(query)


def _stage_bytes(query: PagedDecodeQuery, stage_rows: int, num_stages: int) -> int:
    """Shared payload: the K/V stage ring, reused afterwards by the combine."""
    if is_nvfp4_kv_format(query.kv_dtype):
        *_, per_stage = kv_stage_sizes(stage_rows, query.head_dim_qk, query.head_dim_vo)
        ring = num_stages * per_stage
    else:
        plane = stage_rows * 128  # one 128-byte TMA plane row per token
        if query.kv_dtype == "float8_e4m3fn":
            planes = (query.head_dim_qk + 127) // 128 + (query.head_dim_vo + 127) // 128
        else:
            planes = (query.head_dim_qk + query.head_dim_vo) // 64
        ring = planes * num_stages * plane
    combine = (
        _consumer_warps(query) * (query.head_dim_vo // 16) * 8 * 32
        + 2 * _consumer_warps(query) * 2 * 32
    ) * 4
    extra = MSA_SMEM_BYTES if query.msa_block_sparse else 0
    return max(ring, combine) + extra


def _split_budget(query: PagedDecodeQuery, head_splits: int) -> int:
    if is_nvfp4_kv_format(query.kv_dtype):
        ncw = _consumer_warps(query)
        per_cta = _stage_bytes(query, 16, 12 if ncw == 4 else 16)
        ctas_per_sm = 2 if (ncw == 4 and 2 * (per_cta + 2048) <= SMEM_LIMIT) else 1
        target_ctas = query.sm_count * ctas_per_sm
        budget = default_max_splits(
            query.max_batch,
            query.num_kv_heads,
            target_ctas,
            MAX_SPLITS,
            head_splits=head_splits,
        )
        if query.msa_block_sparse:
            max_useful = query.max_q_per_req * (MSA_TOPK * MSA_BLOCK_TOKENS // 64)
            return max(1, min(budget, max_useful))
        return budget
    return default_max_splits(
        query.max_batch,
        query.num_kv_heads,
        query.sm_count,
        MAX_SPLITS,
        head_splits=head_splits if query.head_dim_vo == 256 else 1,
    )


def _is_sm121(device) -> bool:
    if device is None:
        return False
    cap = getattr(device, "compute_capability", None)
    if cap is None:
        cap = getattr(getattr(device, "identity", None), "compute_capability", None)
    return cap == (12, 1)


def default_config(query: PagedDecodeQuery, device=None) -> PagedDecodeConfig:
    """Measured defaults on SM120 (188 SMs) and SM121 (GB10, 48 SMs).

    Full-context layers and low-occupancy sliding-window layers
    (window_left >= 1024 and max_batch * num_kv_heads <= 8) split the KV range
    across CTAs on both architectures.  On SM120, non-split sliding-window
    layers slice the GQA group across CTAs (head_splits=4) to fill 188 SMs, and
    non-causal drafter layers pick head_splits=4/2 at low/high batch sizes.
    On SM121 (48 SMs, 24 MiB L2, LPDDR5x), head_splits > 1 rereads each KV head
    from DRAM and thrashes L2, so those two branches request head_splits=1 and
    rely on the hs_choices clamp below when a larger slice is required to fit.
    SM121 also keeps bounded non-causal drafters with at least four KV-head
    CTAs and bounded per-CTA work (0 <= window_left <= 1023,
    head_dim_qk <= 128, head_dim_vo <= 128, group_size * max_q_per_req <= 64,
    and max_batch * num_kv_heads >= 4) as well as single-split budgets
    (max_splits <= 1) unsplit to eliminate partial buffers and merge launches.
    """
    hs_choices = [hs for hs in _head_split_choices(query) if _rows_fit(query, hs)]
    is_sm121 = _is_sm121(device)
    if not query.causal:
        if (
            is_sm121
            and 0 <= query.window_left <= 1023
            and query.head_dim_qk <= 128
            and query.head_dim_vo <= 128
            and query.group_size * query.max_q_per_req <= 64
            and query.max_batch * query.num_kv_heads >= 4
        ):
            split, hs = False, 1
        elif query.max_batch <= 2:
            split, hs = True, 1 if is_sm121 else 4
        elif query.max_batch <= 12:
            split, hs = True, 1
        else:
            split, hs = False, 1 if is_sm121 else 2
    elif query.window_left < 0 or (
        query.window_left >= 1024 and query.max_batch * query.num_kv_heads <= 8
    ):
        split, hs = True, 1
    else:
        split, hs = False, 1 if is_sm121 else 4
    if hs not in hs_choices:
        hs = min(hs_choices, key=lambda value: abs(value - hs))
    # FP8 and NVFP4 stages are smaller, so the ring runs deeper.
    if is_nvfp4_kv_format(query.kv_dtype):
        stages = 12 if _consumer_warps(query) == 4 else 16
    elif query.kv_dtype == "float8_e4m3fn":
        stages = 16 if query.head_dim_qk <= 128 else 12
    else:
        stages = 9
    while stages > 2 and _stage_bytes(query, 16, stages) + 2048 > SMEM_LIMIT:
        stages -= 1
    splits = _split_budget(query, hs) if split else 1
    if is_sm121 and split and splits <= 1:
        split = False
    return PagedDecodeConfig(
        split_kv=split,
        max_splits=splits,
        head_splits=hs,
        stage_rows=16,
        num_stages=stages,
        min_tiles_per_split=4,
    )


def validate_config(
    query: PagedDecodeQuery, config: PagedDecodeConfig, device=None
) -> None:
    if not isinstance(config, PagedDecodeConfig):
        raise TypeError("paged_decode config must be PagedDecodeConfig")
    if config.head_splits not in _head_split_choices(query) or not _rows_fit(
        query, config.head_splits
    ):
        raise ValueError(
            f"head_splits={config.head_splits} does not fit the query rows"
        )
    if config.stage_rows not in (16, 32) or query.page_size % config.stage_rows:
        raise ValueError("stage_rows must be 16 or 32 and divide the page size")
    if config.num_stages < 2 or (
        _stage_bytes(query, config.stage_rows, config.num_stages) + 2048 > SMEM_LIMIT
    ):
        raise ValueError("stage ring does not fit shared memory")
    if config.min_tiles_per_split < 1:
        raise ValueError("min_tiles_per_split must be positive")
    if config.split_kv:
        if not 1 <= config.max_splits <= MAX_SPLITS:
            raise ValueError(f"max_splits must be in [1, {MAX_SPLITS}]")
    elif config.max_splits != 1:
        raise ValueError("unsplit configs use max_splits=1")


def _validate_query(query, device):
    validate_query(query)


def _parameters(query, device):
    base = default_config(query, device)
    # Short synthetic contexts favor head slices and unsplit plans that regress
    # at long context; keep default effort at the calibrated default while
    # audit exposes all legal head_splits and split_kv choices.
    return ParameterSpace.create(
        TUNING.knobs,
        values={
            "head_splits": _head_split_choices(query),
            "split_kv": (False, True),
        },
        predicates=(lambda p: _rows_fit(query, p["head_splits"]),),
        efficiency_predicates=(
            lambda p: p["head_splits"] == base.head_splits,
            lambda p: p["split_kv"] == base.split_kv,
        ),
        autotune_effort=query.autotune_effort,
    )


def _materialize(query, device, choice):
    base = default_config(query, device)
    config = {**base.to_dict(), **dict(choice)}
    config["max_splits"] = (
        _split_budget(query, config["head_splits"]) if config["split_kv"] else 1
    )
    return PagedDecodeConfig(**config)


TUNING = TuningContract(
    component_id="attention.paged_decode",
    query_schema_version=29,
    config_schema_version=22,
    query_fields=frozenset(field.name for field in fields(PagedDecodeQuery)),
    config_fields=frozenset(field.name for field in fields(PagedDecodeConfig)),
    encode_query=asdict,
    encode_config=asdict,
    decode_config=lambda payload: PagedDecodeConfig(**dict(payload)),
    validate_query=_validate_query,
    validate_config=validate_config,
    default_config=default_config,
    knobs=(
        Knob(name="head_splits", values=None, binding=ParameterBinding.COMPILE),
        Knob(name="split_kv", values=(False, True), binding=ParameterBinding.COMPILE),
    ),
    candidate_contract_version=9,
    parameters=_parameters,
    materialize=_materialize,
)
