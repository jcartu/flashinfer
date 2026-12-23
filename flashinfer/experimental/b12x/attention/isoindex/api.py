# SPDX-FileCopyrightText: Copyright (c) 2026 Antonio Fiumano (repne / repne_00603_12051)
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Public b12x API for IsoIndex (Isotropic Bit-Plane Indexing for Sparse Attention).

Full credit for the IsoIndex formulation, Centered Bures gauge, nested bit-plane
codecs (2+2b / 2+4b), and pure-CuTeDSL SM120 kernels belongs to Antonio Fiumano
(``repne_00603_12051``, https://github.com/repne/isoindex, Apache-2.0).

This module provides a thin, modular b12x integration layer over the drop-in
upstream CuTeDSL modules (``_upstream_qsa.py`` and ``_upstream_dsa.py``) with:
  - Paper presets (``fast``, ``balanced``, ``accurate``) + custom ``epsilon`` tolerance.
  - Zero-copy ``IsoIndexPool.from_tensors(...)`` binding for Helios KV page pools
    at both ``page_size_groups=16`` (Qwen3.8/Qwen4 ``main_page_size=64``) and
    ``page_size_groups=32`` (``main_page_size=128``).
  - ``torch.library.custom_op`` + ``register_fake`` entry points for ``torch.export``,
    SymInt tracing, and CUDAGraph capture/replay.
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
from pathlib import Path
from typing import Any
import weakref

import torch

from .presets import (
    DEFAULT_BUDGET_GROUPS,
    DEFAULT_GROUP_SIZE,
    DEFAULT_INDEX_HEAD_DIM,
    ISOINDEX_PRESETS,
    MAX_EPSILON_EXCLUSIVE,
    MAX_Z_PARAM,
    MIN_EPSILON,
    PRESET_SPECS,
    IsoIndexConfig,
    IsoIndexPresetSpec,
    PresetName,
    epsilon_to_z_param,
    resolve_isoindex_config,
    z_param_to_epsilon,
)

# Lazily import _upstream_qsa / _upstream_dsa only when GPU kernels or gauge objects
# are constructed so CPU-only config/CLI/preset inspection works without CuTeDSL.
_OP_CONTEXTS: weakref.WeakValueDictionary[int, Any] = weakref.WeakValueDictionary()
_OP_HANDLES = itertools.count()


def _qsa_mod():
    from . import _upstream_qsa

    return _upstream_qsa


def _dsa_mod():
    from . import _upstream_dsa

    return _upstream_dsa


@dataclass(frozen=True)
class IsoIndexCacheRequirements:
    """Page-pool storage contract for IsoIndex compressed selector pages."""

    main_page_size: int
    page_size_groups: int
    lsb_bits: int
    msb_page_shape: tuple[int, int]
    scale_page_shape: tuple[int,]
    lsb_page_shape: tuple[int, int]
    msb_dtype: torch.dtype
    scale_dtype: torch.dtype
    lsb_dtype: torch.dtype
    msb_page_nbytes: int
    scale_page_nbytes: int
    lsb_page_nbytes: int
    total_page_nbytes: int
    bf16_selector_page_nbytes: int
    saved_bytes_per_page: int
    bytes_per_token: float
    compression_ratio_vs_bf16: float


def cache_requirements(
    *,
    main_page_size: int = 64,
    config: IsoIndexConfig | None = None,
    preset: str = "balanced",
    epsilon: float | None = None,
) -> IsoIndexCacheRequirements:
    """Compute exact Helios/b12x KV page shapes and byte budgets for IsoIndex."""
    if int(main_page_size) <= 0 or int(main_page_size) % DEFAULT_GROUP_SIZE != 0:
        raise ValueError(
            f"main_page_size must be a positive multiple of {DEFAULT_GROUP_SIZE}, got {main_page_size}"
        )
    psg = int(main_page_size) // DEFAULT_GROUP_SIZE
    cfg = (
        config
        if config is not None
        else resolve_isoindex_config(preset=preset, epsilon=epsilon, page_size_groups=psg)
    )
    if cfg.page_size_groups != psg:
        raise ValueError(
            f"config.page_size_groups ({cfg.page_size_groups}) != main_page_size // 4 ({psg})"
        )
    msb_cols = cfg.msb_bytes_per_group  # 32
    lsb_cols = cfg.lsb_bytes_per_group  # 32 (2+2b) or 64 (2+4b)
    msb_nbytes = psg * msb_cols
    scale_nbytes = psg * cfg.scale_bytes_per_group
    lsb_nbytes = psg * lsb_cols
    total_nbytes = msb_nbytes + scale_nbytes + lsb_nbytes
    bf16_nbytes = cfg.bf16_bytes_per_page
    return IsoIndexCacheRequirements(
        main_page_size=int(main_page_size),
        page_size_groups=psg,
        lsb_bits=cfg.lsb_bits,
        msb_page_shape=(psg, msb_cols),
        scale_page_shape=(psg,),
        lsb_page_shape=(psg, lsb_cols),
        msb_dtype=torch.uint8,
        scale_dtype=torch.float16,
        lsb_dtype=torch.uint8,
        msb_page_nbytes=msb_nbytes,
        scale_page_nbytes=scale_nbytes,
        lsb_page_nbytes=lsb_nbytes,
        total_page_nbytes=total_nbytes,
        bf16_selector_page_nbytes=bf16_nbytes,
        saved_bytes_per_page=bf16_nbytes - total_nbytes,
        bytes_per_token=total_nbytes / int(main_page_size),
        compression_ratio_vs_bf16=bf16_nbytes / total_nbytes,
    )


def is_supported(device: torch.device | int | None = None) -> bool:
    """Return True if the target CUDA device supports SM120/SM121 IsoIndex CuTeDSL kernels."""
    if not torch.cuda.is_available():
        return False
    try:
        import cutlass.cute  # noqa: F401
    except Exception:
        return False
    dev = torch.device(device) if device is not None else torch.device("cuda", torch.cuda.current_device())
    if dev.type != "cuda":
        return False
    major, minor = torch.cuda.get_device_capability(dev)
    return major == 12 and minor in (0, 1)


def build_identity_gauge(
    device: torch.device | str,
    *,
    seed: int = 20260401,
):
    """Build a zero-calibration isotropic identity Bures + Rademacher + FWHT-128 gauge.

    Uses identity RoPE/NoPE Bures maps and zero NoPE mean with a deterministic
    Rademacher sign vector ``rad128`` so ``--isoindex`` works out of the box
    without an external calibration artifact. Supply a per-layer calibrated
    Centered Bures gauge via :func:`load_calibrated_gauge` for the full
    Centered Bures recall gain.
    """
    mod = _qsa_mod()
    dev = torch.device(device)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    rad = torch.where(
        torch.randint(0, 2, (DEFAULT_INDEX_HEAD_DIM,), generator=gen, dtype=torch.int32) == 0,
        torch.tensor(-1.0, dtype=torch.float32),
        torch.tensor(1.0, dtype=torch.float32),
    ).to(dev)
    eye64 = torch.eye(64, dtype=torch.float32, device=dev)
    ones64 = torch.ones(64, dtype=torch.float32, device=dev)
    zeros64 = torch.zeros(64, dtype=torch.float32, device=dev)
    return mod.IsoIndexGauge(
        mu_k_nope=zeros64,
        gq_rope=ones64.clone(),
        GQ_nope=eye64.clone(),
        gk_rope=ones64.clone(),
        GK_nope=eye64.clone(),
        rad128=rad,
    )


def load_calibrated_gauge(
    path: str | Path,
    layer_idx: int,
    device: torch.device | str,
):
    """Load a calibrated per-layer Centered Bures gauge from a safetensors or .pt file.

    Supports keys prefixed by ``layer.{layer_idx}.`` (or flat keys for single-layer files):
    ``mu_k_nope``, ``gq_rope``, ``GQ_nope``, ``gk_rope``, ``GK_nope``, ``rad128``.
    """
    mod = _qsa_mod()
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"isoindex gauge file not found: {p}")
    dev = torch.device(device)
    if p.suffix == ".safetensors":
        from safetensors.torch import load_file

        raw = load_file(str(p), device="cpu")
    else:
        raw = torch.load(str(p), map_location="cpu", weights_only=True)
    if not isinstance(raw, dict):
        raise ValueError(f"isoindex gauge file {p} must contain a tensor mapping")

    prefix = f"layer.{int(layer_idx)}."
    fields = ("mu_k_nope", "gq_rope", "GQ_nope", "gk_rope", "GK_nope", "rad128")
    loaded = {}
    for name in fields:
        if prefix + name in raw:
            t = raw[prefix + name]
        elif name in raw:
            t = raw[name]
        else:
            raise KeyError(
                f"isoindex gauge file {p} missing required tensor {prefix + name!r} (or {name!r})"
            )
        loaded[name] = t.to(device=dev, dtype=torch.float32).contiguous()
    return mod.IsoIndexGauge(**loaded)


def allocate_pool(
    num_pages: int,
    config: IsoIndexConfig,
    device: torch.device | str,
):
    """Allocate a fresh ``IsoIndexPagedPool`` matching ``config``."""
    mod = _qsa_mod()
    return mod.IsoIndexPagedPool(
        num_pages=int(num_pages),
        lsb_bits=config.lsb_bits,
        device=torch.device(device),
        page_size_groups=config.page_size_groups,
    )


def pool_from_tensors(
    msb_u8: torch.Tensor,
    scale_s2: torch.Tensor,
    lsb_u8: torch.Tensor,
):
    """Zero-copy ``IsoIndexPagedPool`` view bound onto caller-owned Helios KV page tensors."""
    mod = _qsa_mod()
    return mod.IsoIndexPagedPool.from_tensors(msb_u8, scale_s2, lsb_u8)


def allocate_workspace(
    max_batch: int,
    max_groups: int,
    config: IsoIndexConfig,
    device: torch.device | str,
    *,
    max_batch_groups: int | None = None,
    allocate_selected_positions: bool = True,
):
    """Allocate a reusable, CUDAGraph-safe ``IsoIndexWorkspace`` for ``config``."""
    mod = _qsa_mod()
    return mod.IsoIndexWorkspace(
        max_batch=int(max_batch),
        max_groups=int(max_groups),
        lsb_bits=config.lsb_bits,
        device=torch.device(device),
        max_batch_groups=max_batch_groups,
        allocate_selected_positions=bool(allocate_selected_positions),
    )


def clear_caches() -> None:
    """Clear compiled CuTeDSL kernel caches for IsoIndex without forcing imports."""
    import sys

    qsa_mod = sys.modules.get(f"{__package__}._upstream_qsa")
    if qsa_mod is not None:
        cache = getattr(qsa_mod, "_COMPILED_CACHE", None)
        if isinstance(cache, dict):
            cache.clear()
    dsa_mod = sys.modules.get(f"{__package__}._upstream_dsa")
    if dsa_mod is not None:
        for attr in ("_COMPILED_CACHE", "_DSA_CACHE", "_DSA_COMPILED_CACHE"):
            cache = getattr(dsa_mod, attr, None)
            if isinstance(cache, dict):
                cache.clear()


def pack_groups(
    *,
    pool,
    ws,
    gauge,
    k_in: torch.Tensor,
    slot_mapping: torch.Tensor,
    from_raw: bool = True,
    group_pos: torch.Tensor | None = None,
    k_norm_w: torch.Tensor | None = None,
    rope_cos: torch.Tensor | None = None,
    rope_sin: torch.Tensor | None = None,
    rms_eps: float = 1e-6,
) -> None:
    """Pack raw ``[n_groups, 4, 128]`` or pre-compressed ``[n_groups, 128]`` BF16 keys into ``pool``."""
    _qsa_mod().pack_groups_cutedsl(
        pool=pool,
        ws=ws,
        gauge=gauge,
        k_in=k_in,
        slot_mapping=slot_mapping,
        from_raw=from_raw,
        group_pos=group_pos,
        k_norm_w=k_norm_w,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        rms_eps=rms_eps,
    )


def commit_and_pack(
    *,
    pool,
    ws,
    gauge,
    raw_index_key: torch.Tensor,
    request_ids: torch.Tensor,
    query_positions: torch.Tensor,
    raw_state_slot_ids: torch.Tensor,
    raw_k_ring: torch.Tensor,
    raw_logical_positions: torch.Tensor,
    raw_rope_positions: torch.Tensor,
    comp_block_table: torch.Tensor,
    k_norm_w: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    rms_eps: float = 1e-6,
) -> None:
    """Commit incoming raw index keys into ``raw_k_ring`` and pack closing 4-token groups into ``pool``."""
    is_mrope_3d = raw_rope_positions.ndim == 3 and raw_rope_positions.shape[2] == 3
    rope_pos = raw_rope_positions[..., 0].contiguous() if is_mrope_3d else raw_rope_positions
    _qsa_mod().commit_and_pack_cutedsl(
        pool=pool,
        ws=ws,
        gauge=gauge,
        raw_index_key=raw_index_key,
        request_ids=request_ids,
        query_positions=query_positions,
        raw_state_slot_ids=raw_state_slot_ids,
        raw_k_ring=raw_k_ring,
        raw_logical_positions=raw_logical_positions,
        raw_rope_positions=rope_pos,
        comp_block_table=comp_block_table,
        k_norm_w=k_norm_w,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        rms_eps=rms_eps,
    )
    if is_mrope_3d:
        raw_rope_positions.copy_(rope_pos.unsqueeze(-1).expand_as(raw_rope_positions))


def select_positions(
    *,
    pool,
    ws,
    gauge,
    index_query: torch.Tensor,
    comp_block_table: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    request_ids: torch.Tensor | None = None,
    config: IsoIndexConfig | None = None,
    z_param: float | None = None,
    raw_index_key: torch.Tensor | None = None,
    raw_state_slot_ids: torch.Tensor | None = None,
    raw_k_ring: torch.Tensor | None = None,
    raw_logical_positions: torch.Tensor | None = None,
    raw_rope_positions: torch.Tensor | None = None,
    k_norm_w: torch.Tensor | None = None,
    apply_norm_rope: bool = False,
    q_norm_w: torch.Tensor | None = None,
    rope_cos: torch.Tensor | None = None,
    rope_sin: torch.Tensor | None = None,
    rms_eps: float = 1e-6,
    ctas_p1: int | None = None,
    ctas_flt: int | None = None,
    ctas_ref: int | None = None,
) -> torch.Tensor:
    """Run IsoIndex Stage-1 Top-512 group selection (decode / verification)."""
    z = float(z_param) if z_param is not None else (config.z_param if config is not None else 1.0)
    is_mrope_3d = (
        raw_rope_positions is not None
        and raw_rope_positions.ndim == 3
        and raw_rope_positions.shape[2] == 3
    )
    rope_pos = raw_rope_positions[..., 0].contiguous() if is_mrope_3d else raw_rope_positions
    out = _qsa_mod().select_positions_cutedsl(
        pool=pool,
        ws=ws,
        gauge=gauge,
        index_query=index_query,
        comp_block_table=comp_block_table,
        query_positions=query_positions,
        sequence_lengths=sequence_lengths,
        request_ids=request_ids,
        raw_index_key=raw_index_key,
        raw_state_slot_ids=raw_state_slot_ids,
        raw_k_ring=raw_k_ring,
        raw_logical_positions=raw_logical_positions,
        raw_rope_positions=rope_pos,
        k_norm_w=k_norm_w,
        z_param=z,
        apply_norm_rope=apply_norm_rope,
        q_norm_w=q_norm_w,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        rms_eps=rms_eps,
        ctas_p1=ctas_p1,
        ctas_flt=ctas_flt,
        ctas_ref=ctas_ref,
    )
    if is_mrope_3d and raw_index_key is not None:
        raw_rope_positions.copy_(rope_pos.unsqueeze(-1).expand_as(raw_rope_positions))
    return out


def select_positions_prefill(
    *,
    pool,
    ws,
    gauge,
    index_query: torch.Tensor,
    comp_block_table: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    selected_positions_out: torch.Tensor,
    request_ids: torch.Tensor | None = None,
    config: IsoIndexConfig | None = None,
    z_param: float | None = None,
    apply_norm_rope: bool = False,
    q_norm_w: torch.Tensor | None = None,
    rope_cos: torch.Tensor | None = None,
    rope_sin: torch.Tensor | None = None,
    rms_eps: float = 1e-6,
    q_blk: int | None = None,
    cur_max_groups: int | None = None,
) -> torch.Tensor:
    """Run IsoIndex Stage-1 Top-512 group selection (4-query tiled prefill)."""
    z = float(z_param) if z_param is not None else (config.z_param if config is not None else 1.0)
    return _qsa_mod().select_positions_prefill_cutedsl(
        pool=pool,
        ws=ws,
        gauge=gauge,
        index_query=index_query,
        comp_block_table=comp_block_table,
        query_positions=query_positions,
        sequence_lengths=sequence_lengths,
        selected_positions_out=selected_positions_out,
        request_ids=request_ids,
        z_param=z,
        apply_norm_rope=apply_norm_rope,
        q_norm_w=q_norm_w,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        rms_eps=rms_eps,
        q_blk=q_blk,
        cur_max_groups=cur_max_groups,
    )


def sparse_attention_e2e(
    *,
    pool,
    ws,
    gauge,
    query: torch.Tensor,
    index_query: torch.Tensor,
    main_k_cache: torch.Tensor,
    main_v_cache: torch.Tensor,
    main_block_table: torch.Tensor,
    comp_block_table: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    request_ids: torch.Tensor,
    output: torch.Tensor,
    partial_output: torch.Tensor,
    partial_lse: torch.Tensor,
    softmax_scale: float,
    config: IsoIndexConfig | None = None,
    z_param: float | None = None,
    k_descale: torch.Tensor | None = None,
    v_descale: torch.Tensor | None = None,
    main_k_scales: torch.Tensor | None = None,
    main_v_scales: torch.Tensor | None = None,
    raw_index_key: torch.Tensor | None = None,
    raw_state_slot_ids: torch.Tensor | None = None,
    raw_k_ring: torch.Tensor | None = None,
    raw_logical_positions: torch.Tensor | None = None,
    raw_rope_positions: torch.Tensor | None = None,
    k_norm_w: torch.Tensor | None = None,
    apply_norm_rope: bool = False,
    q_norm_w: torch.Tensor | None = None,
    rope_cos: torch.Tensor | None = None,
    rope_sin: torch.Tensor | None = None,
    rms_eps: float = 1e-6,
    attention_splits: int = 8,
    direct: bool = False,
    ctas_p1: int | None = None,
    ctas_flt: int | None = None,
    ctas_ref: int | None = None,
) -> torch.Tensor:
    """Run IsoIndex Stage-1 selection + b12x Stage-2 sparse paged GQA end-to-end."""
    z = float(z_param) if z_param is not None else (config.z_param if config is not None else 1.0)
    is_mrope_3d = (
        raw_rope_positions is not None
        and raw_rope_positions.ndim == 3
        and raw_rope_positions.shape[2] == 3
    )
    rope_pos = raw_rope_positions[..., 0].contiguous() if is_mrope_3d else raw_rope_positions
    out = _qsa_mod().run_isoindex_qsa_e2e(
        pool=pool,
        ws=ws,
        gauge=gauge,
        query=query,
        index_query=index_query,
        main_k_cache=main_k_cache,
        main_v_cache=main_v_cache,
        main_block_table=main_block_table,
        comp_block_table=comp_block_table,
        request_ids=request_ids,
        query_positions=query_positions,
        sequence_lengths=sequence_lengths,
        output=output,
        partial_output=partial_output,
        partial_lse=partial_lse,
        main_k_scales=main_k_scales,
        main_v_scales=main_v_scales,
        k_descale=k_descale,
        v_descale=v_descale,
        raw_index_key=raw_index_key,
        raw_state_slot_ids=raw_state_slot_ids,
        raw_k_ring=raw_k_ring,
        raw_logical_positions=raw_logical_positions,
        raw_rope_positions=rope_pos,
        k_norm_w=k_norm_w,
        softmax_scale=softmax_scale,
        attention_splits=attention_splits,
        direct=bool(direct),
        z_param=z,
        apply_norm_rope=apply_norm_rope,
        q_norm_w=q_norm_w,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        rms_eps=rms_eps,
        ctas_p1=ctas_p1,
        ctas_flt=ctas_flt,
        ctas_ref=ctas_ref,
    )
    if is_mrope_3d and raw_index_key is not None:
        raw_rope_positions.copy_(rope_pos.unsqueeze(-1).expand_as(raw_rope_positions))
    return out


# ---------------------------------------------------------------------------
# torch.export / SymInt / CUDAGraph opaque custom_op bridge
# ---------------------------------------------------------------------------


@torch.library.custom_op(
    "b12x::isoindex_select_and_attend",
    mutates_args=("writes",),
)
def _isoindex_select_and_attend(
    reads: list[torch.Tensor],
    writes: list[torch.Tensor],
    handle: int,
) -> None:
    _OP_CONTEXTS[handle]._run(reads, writes)


@_isoindex_select_and_attend.register_fake
def _fake_isoindex_select_and_attend(
    reads: list[torch.Tensor],
    writes: list[torch.Tensor],
    handle: int,
) -> None:
    return None


class PreparedIsoIndexRunner:
    """Opaque ``torch.export`` & CUDAGraph-safe IsoIndex Stage-1 + Stage-2 QSA runner.

    Binds static workspace, gauge, and preset/epsilon config at preparation time
    and routes dynamic reads/writes through ``b12x::isoindex_select_and_attend``
    so ``torch.export``, ``torch.compile``, and CUDA graph capture preserve exact
    in-place cache and output buffer mutations.
    """

    def __init__(
        self,
        *,
        config: IsoIndexConfig,
        ws,
        gauge,
        softmax_scale: float,
        apply_norm_rope: bool = True,
        rms_eps: float = 1e-6,
        attention_splits: int = 8,
        direct: bool | None = None,
        use_prefill_quad: bool = False,
        selection_only: bool = False,
        cache_only: bool = False,
        position_axes: int = 3,
        mrope_sections: tuple[int, int, int] = (11, 11, 10),
        mrope_interleaved: bool = True,
        selected_forward_fp8: bool = False,
    ) -> None:
        self.config = config
        self.ws = ws
        self.gauge = gauge
        self.softmax_scale = float(softmax_scale)
        self.apply_norm_rope = bool(apply_norm_rope)
        self.rms_eps = float(rms_eps)
        self.attention_splits = int(attention_splits)
        self.direct = direct
        self.use_prefill_quad = bool(use_prefill_quad)
        self.selection_only = bool(selection_only)
        self.cache_only = bool(cache_only)
        self.position_axes = int(position_axes)
        self.mrope_sections = tuple(int(v) for v in mrope_sections)
        self.mrope_interleaved = bool(mrope_interleaved)
        self.selected_forward_fp8 = bool(selected_forward_fp8)
        import inspect
        from .. import qsa

        launch_params = inspect.signature(qsa.launch_sparse_paged_gqa).parameters
        self._launch_sparse_has_direct = "direct" in launch_params
        self._launch_sparse_has_selected_fp8 = "selected_forward_fp8" in launch_params
        self.handle = next(_OP_HANDLES)
        _OP_CONTEXTS[self.handle] = self

    def __call__(
        self,
        *,
        query: torch.Tensor,
        index_query: torch.Tensor,
        raw_index_key: torch.Tensor,
        main_k_cache: torch.Tensor,
        main_v_cache: torch.Tensor,
        k_descale: torch.Tensor,
        v_descale: torch.Tensor,
        main_block_table: torch.Tensor,
        comp_block_table: torch.Tensor,
        raw_state_slot_ids: torch.Tensor,
        request_ids: torch.Tensor,
        query_positions: torch.Tensor,
        sequence_lengths: torch.Tensor,
        q_norm_w: torch.Tensor,
        k_norm_w: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        isoindex_msb: torch.Tensor,
        isoindex_scale: torch.Tensor,
        isoindex_lsb: torch.Tensor,
        raw_k_ring: torch.Tensor,
        raw_logical_positions: torch.Tensor,
        raw_rope_positions: torch.Tensor,
        output: torch.Tensor,
        selected_positions: torch.Tensor,
        partial_output: torch.Tensor,
        partial_lse: torch.Tensor,
        rope_positions: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
        is_prefilling: torch.Tensor | None = None,
        raw_interval_start_positions: torch.Tensor | None = None,
    ) -> None:
        reads = [
            query,
            index_query,
            raw_index_key,
            main_k_cache,
            main_v_cache,
            k_descale,
            v_descale,
            main_block_table,
            comp_block_table,
            raw_state_slot_ids,
            request_ids,
            query_positions,
            sequence_lengths,
            q_norm_w,
            k_norm_w,
            rope_cos,
            rope_sin,
        ]
        writes = [
            isoindex_msb,
            isoindex_scale,
            isoindex_lsb,
            raw_k_ring,
            raw_logical_positions,
            raw_rope_positions,
            output,
            selected_positions,
            partial_output,
            partial_lse,
        ]
        if (
            rope_positions is not None
            and query_start_loc is not None
            and is_prefilling is not None
            and raw_interval_start_positions is not None
        ):
            reads.extend((rope_positions, query_start_loc, is_prefilling))
            writes.append(raw_interval_start_positions)
        _isoindex_select_and_attend(reads, writes, self.handle)

    def _run(self, reads: list[torch.Tensor], writes: list[torch.Tensor]) -> None:
        has_qsa_bridge = len(reads) == 20 and len(writes) == 11
        (
            query,
            index_query,
            raw_index_key,
            main_k_cache,
            main_v_cache,
            k_descale,
            v_descale,
            main_block_table,
            comp_block_table,
            raw_state_slot_ids,
            request_ids,
            query_positions,
            sequence_lengths,
            q_norm_w,
            k_norm_w,
            rope_cos,
            rope_sin,
        ) = reads[:17]
        (
            isoindex_msb,
            isoindex_scale,
            isoindex_lsb,
            raw_k_ring,
            raw_logical_positions,
            raw_rope_positions,
            output,
            selected_positions,
            partial_output,
            partial_lse,
        ) = writes[:10]

        pool = pool_from_tensors(isoindex_msb, isoindex_scale, isoindex_lsb)
        rows = int(index_query.shape[0])

        # Clamp inactive padded CUDA-graph rows (request_ids == -1) so upstream IsoIndex
        # kernels never read sequence_lengths[-1] while outputting -1 selected positions.
        active_mask = request_ids >= 0
        safe_req_ids = request_ids.clamp_min(0)
        safe_q_pos = torch.where(active_mask, query_positions, -1)

        if has_qsa_bridge:
            rope_positions, query_start_loc, is_prefilling = reads[17:20]
            raw_interval_start_positions = writes[10]
            from types import SimpleNamespace
            from ..qsa._kernels import launch_commit_raw_ring, launch_prepare_index_query
            from ._bridge import launch_extract_completed_groups

            bridge_caps = SimpleNamespace(
                max_batch=int(sequence_lengths.shape[0]),
                index_heads=4,
                index_head_dim=128,
                index_rotary_dim=64,
                compress_ratio=4,
                raw_ring_capacity=int(raw_k_ring.shape[1]),
                compressed_page_size=self.config.page_size_groups,
                position_axes=self.position_axes,
                mrope_sections=self.mrope_sections,
                mrope_interleaved=self.mrope_interleaved,
                rms_norm_eps=self.rms_eps,
            )
            tmp_k_comp = torch.empty((rows, 128), dtype=torch.bfloat16, device=raw_index_key.device)
            tmp_slot_mapping = torch.empty((rows,), dtype=torch.int32, device=raw_index_key.device)
            launch_extract_completed_groups(
                raw_index_key=raw_index_key,
                query_positions=query_positions,
                rope_positions=rope_positions,
                request_ids=request_ids,
                query_start_loc=query_start_loc,
                raw_state_slot_ids=raw_state_slot_ids,
                raw_k_ring=raw_k_ring,
                raw_rope_positions=raw_rope_positions,
                key_norm_weight=k_norm_w,
                rope_cos=rope_cos,
                rope_sin=rope_sin,
                compressed_block_table=comp_block_table,
                out_k_comp=tmp_k_comp,
                out_slot_mapping=tmp_slot_mapping,
                page_size_groups=self.config.page_size_groups,
                rms_norm_eps=self.rms_eps,
                position_axes=self.position_axes,
                mrope_sections=self.mrope_sections,
                mrope_interleaved=self.mrope_interleaved,
            )
            pack_groups(
                pool=pool,
                ws=self.ws,
                gauge=self.gauge,
                k_in=tmp_k_comp,
                slot_mapping=tmp_slot_mapping,
                from_raw=False,
                rms_eps=self.rms_eps,
            )
            launch_commit_raw_ring(
                raw_index_key=raw_index_key,
                query_positions=query_positions,
                rope_positions=rope_positions,
                request_ids=request_ids,
                query_start_loc=query_start_loc,
                sequence_lengths=sequence_lengths,
                is_prefilling=is_prefilling,
                raw_state_slot_ids=raw_state_slot_ids,
                raw_k_ring=raw_k_ring,
                raw_logical_positions=raw_logical_positions,
                raw_rope_positions=raw_rope_positions,
                raw_interval_start_positions=raw_interval_start_positions,
                caps=bridge_caps,
            )
            if self.cache_only:
                return
            prepared_q = torch.empty((rows, 4, 128), dtype=torch.bfloat16, device=index_query.device)
            launch_prepare_index_query(
                index_query=index_query,
                request_ids=request_ids,
                norm_weight=q_norm_w,
                rope_positions=rope_positions,
                rope_cos=rope_cos,
                rope_sin=rope_sin,
                prepared_query=prepared_q,
                caps=bridge_caps,
            )
            needs_sliced_select = (
                self.use_prefill_quad
                or rows > self.ws.max_batch
                or rows * self.ws.max_groups > self.ws.max_batch_groups
            )
            if needs_sliced_select:
                select_positions_prefill(
                    pool=pool,
                    ws=self.ws,
                    gauge=self.gauge,
                    index_query=prepared_q,
                    comp_block_table=comp_block_table,
                    query_positions=safe_q_pos,
                    sequence_lengths=sequence_lengths,
                    selected_positions_out=selected_positions,
                    request_ids=safe_req_ids,
                    config=self.config,
                    apply_norm_rope=False,
                    rms_eps=self.rms_eps,
                )
            else:
                sel_pos = select_positions(
                    pool=pool,
                    ws=self.ws,
                    gauge=self.gauge,
                    index_query=prepared_q,
                    comp_block_table=comp_block_table,
                    query_positions=safe_q_pos,
                    sequence_lengths=sequence_lengths,
                    request_ids=safe_req_ids,
                    config=self.config,
                    apply_norm_rope=False,
                    rms_eps=self.rms_eps,
                )
                selected_positions.copy_(sel_pos)
        else:
            if self.use_prefill_quad or rows > int(sequence_lengths.shape[0]):
                raise ValueError(
                    "multi-token prefill/verify requires the QSA bridge inputs "
                    "(rope_positions, query_start_loc, is_prefilling, raw_interval_start_positions)"
                )
            if not (request_ids.is_cuda and torch.cuda.is_current_stream_capturing()):
                active_ids = request_ids[active_mask]
                if active_ids.numel() > 1 and int(torch.unique(active_ids).numel()) != int(active_ids.numel()):
                    raise ValueError(
                        "duplicate active request_ids require the QSA bridge inputs "
                        "(rope_positions, query_start_loc, is_prefilling, raw_interval_start_positions)"
                    )
            if self.cache_only:
                commit_and_pack(
                    pool=pool,
                    ws=self.ws,
                    gauge=self.gauge,
                    raw_index_key=raw_index_key,
                    request_ids=request_ids,
                    query_positions=query_positions,
                    raw_state_slot_ids=raw_state_slot_ids,
                    raw_k_ring=raw_k_ring,
                    raw_logical_positions=raw_logical_positions,
                    raw_rope_positions=raw_rope_positions,
                    comp_block_table=comp_block_table,
                    k_norm_w=k_norm_w,
                    rope_cos=rope_cos,
                    rope_sin=rope_sin,
                    rms_eps=self.rms_eps,
                )
                return

            needs_sliced_select = (
                rows > self.ws.max_batch
                or rows * self.ws.max_groups > self.ws.max_batch_groups
            )
            if needs_sliced_select:
                commit_and_pack(
                    pool=pool,
                    ws=self.ws,
                    gauge=self.gauge,
                    raw_index_key=raw_index_key,
                    request_ids=request_ids,
                    query_positions=query_positions,
                    raw_state_slot_ids=raw_state_slot_ids,
                    raw_k_ring=raw_k_ring,
                    raw_logical_positions=raw_logical_positions,
                    raw_rope_positions=raw_rope_positions,
                    comp_block_table=comp_block_table,
                    k_norm_w=k_norm_w,
                    rope_cos=rope_cos,
                    rope_sin=rope_sin,
                    rms_eps=self.rms_eps,
                )
                select_positions_prefill(
                    pool=pool,
                    ws=self.ws,
                    gauge=self.gauge,
                    index_query=index_query,
                    comp_block_table=comp_block_table,
                    query_positions=safe_q_pos,
                    sequence_lengths=sequence_lengths,
                    selected_positions_out=selected_positions,
                    request_ids=safe_req_ids,
                    config=self.config,
                    apply_norm_rope=self.apply_norm_rope,
                    q_norm_w=q_norm_w,
                    rope_cos=rope_cos,
                    rope_sin=rope_sin,
                    rms_eps=self.rms_eps,
                )
            else:
                sel_pos = select_positions(
                    pool=pool,
                    ws=self.ws,
                    gauge=self.gauge,
                    index_query=index_query,
                    comp_block_table=comp_block_table,
                    query_positions=safe_q_pos,
                    sequence_lengths=sequence_lengths,
                    request_ids=safe_req_ids,
                    config=self.config,
                    raw_index_key=raw_index_key,
                    raw_state_slot_ids=raw_state_slot_ids,
                    raw_k_ring=raw_k_ring,
                    raw_logical_positions=raw_logical_positions,
                    raw_rope_positions=raw_rope_positions,
                    k_norm_w=k_norm_w,
                    apply_norm_rope=self.apply_norm_rope,
                    q_norm_w=q_norm_w,
                    rope_cos=rope_cos,
                    rope_sin=rope_sin,
                    rms_eps=self.rms_eps,
                )
                selected_positions.copy_(sel_pos)

        if self.selection_only:
            return

        from .. import qsa
        from ..qsa._sparse_gqa_cute_config import split_row_limit

        kv_heads = int(main_k_cache.shape[2])
        use_direct = (
            rows > split_row_limit(kv_heads) if self.direct is None else bool(self.direct)
        )
        splits = 1 if use_direct else self.attention_splits
        extra: dict[str, object] = {}
        if self._launch_sparse_has_direct:
            extra["direct"] = use_direct
        if self._launch_sparse_has_selected_fp8:
            extra["selected_forward_fp8"] = self.selected_forward_fp8
        qsa.launch_sparse_paged_gqa(
            query=query,
            key_cache=main_k_cache,
            value_cache=main_v_cache,
            k_descale=k_descale,
            v_descale=v_descale,
            block_table=main_block_table,
            request_ids=request_ids,
            selected_positions=selected_positions,
            query_positions=query_positions,
            output=output,
            output_lse=None,
            partial_output=None if use_direct else partial_output,
            partial_lse=None if use_direct else partial_lse,
            softmax_scale=self.softmax_scale,
            block_n=16,
            splits=splits,
            **extra,
        )


__all__ = [
    "DEFAULT_BUDGET_GROUPS",
    "DEFAULT_GROUP_SIZE",
    "DEFAULT_INDEX_HEAD_DIM",
    "ISOINDEX_PRESETS",
    "IsoIndexCacheRequirements",
    "IsoIndexConfig",
    "IsoIndexPresetSpec",
    "MAX_EPSILON_EXCLUSIVE",
    "MAX_Z_PARAM",
    "MIN_EPSILON",
    "PRESET_SPECS",
    "PreparedIsoIndexRunner",
    "PresetName",
    "allocate_pool",
    "allocate_workspace",
    "build_identity_gauge",
    "cache_requirements",
    "clear_caches",
    "commit_and_pack",
    "epsilon_to_z_param",
    "is_supported",
    "load_calibrated_gauge",
    "pack_groups",
    "pool_from_tensors",
    "resolve_isoindex_config",
    "select_positions",
    "select_positions_prefill",
    "sparse_attention_e2e",
    "z_param_to_epsilon",
]
