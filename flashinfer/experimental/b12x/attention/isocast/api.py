# SPDX-FileCopyrightText: Copyright (c) 2026 Antonio Fiumano (repne_00603_12051)
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Public API and torch.export / CUDAGraph custom-op wrappers for b12x IsoCast v3.

``commit_and_pack_pages_128`` implements IsoCast v3 page-local: four contiguous
32-token cells per 128-token page, a Page-0 key-only gauge and page-local ``v_ref``.
``bisect_and_pack_paged`` retains upstream 512-token PCA bisection and cumulative
``v_ref`` even when its output spans four physical pages.

Pure-CuTeDSL SM120/SM121 Martingale Posterior Attention engine integrated from
Antonio Fiumano (repne_00603_12051): https://github.com/repne/isocast
(Apache-2.0, commit b04d727).
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from ..._lib.gating import default_is_supported
from . import META
from ._host_support import (
    PagedIsoCastPool as _BasePagedIsoCastPool,
    _get_bisect_ax_raw,
    clear_host_caches,
    get_bisect_axis,
    get_rademacher,
    prewarm_workspaces,
)
from .presets import (
    DEFAULT_PRESET,
    HELIOS_PAGE_CELLS,
    IsoCastConfig,
    PAGE_CELLS,
    PRESET_CHOICES,
    PRESET_EPSILON,
    default_stride_m,
    isocast_bytes_per_token,
    isocast_compression_ratio_vs_bf16,
    isocast_page_bytes,
    isocast_page_plane_nbytes,
    isocast_page_plane_specs,
    resolve_isocast_config,
    validate_gqa_geometry,
    validate_page_cells,
)

_UPSTREAM_MOD = None


def _upstream():
    global _UPSTREAM_MOD
    if _UPSTREAM_MOD is None:
        from . import _upstream_cutedsl as mod

        _UPSTREAM_MOD = mod
    return _UPSTREAM_MOD


def is_supported(device=None) -> bool:
    """Return True if the target CUDA device supports SM120/SM121 pure-CuTeDSL IsoCast."""
    if not default_is_supported(device, requires=META.requires):
        return False
    try:
        import cutlass.cute  # noqa: F401
    except Exception:
        return False
    return True


def supports(
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    page_cells: int = PAGE_CELLS,
    device=None,
) -> bool:
    """Return True if geometry and device satisfy IsoCast v3 SM120 constraints."""
    try:
        validate_gqa_geometry(int(num_q_heads), int(num_kv_heads), int(head_dim))
        validate_page_cells(int(page_cells))
    except (TypeError, ValueError):
        return False
    if device is not None:
        return is_supported(device)
    return True


def make_paged_pool(
    num_pages: int,
    num_kv_heads: int,
    head_dim: int,
    device: torch.device | str,
    *,
    allow_grow: bool = False,
    page_cells: int = PAGE_CELLS,
) -> _BasePagedIsoCastPool:
    """Allocate a 6-plane ``PagedIsoCastPool`` (512-token or 128-token pages)."""
    dev = torch.device(device)
    if dev.type == "cuda":
        return _upstream().PagedIsoCastPool(
            num_pages=int(num_pages),
            H_kv=int(num_kv_heads),
            D=int(head_dim),
            device=dev,
            allow_grow=bool(allow_grow),
            page_cells=int(page_cells),
        )
    return _BasePagedIsoCastPool(
        num_pages=int(num_pages),
        H_kv=int(num_kv_heads),
        D=int(head_dim),
        device=dev,
        allow_grow=bool(allow_grow),
        page_cells=int(page_cells),
    )


def pool_from_views(
    plane_p1: torch.Tensor,
    cell_stats: torch.Tensor,
    plane_mo: torch.Tensor,
    plane_v: torch.Tensor,
    s_V: torch.Tensor,
    plane_k_lsb: torch.Tensor,
) -> _BasePagedIsoCastPool:
    """Wrap 6 caller-owned contiguous page-plane tensors into a zero-copy pool view."""
    if plane_p1.device.type == "cuda":
        return _upstream().PagedIsoCastPool.from_views(
            plane_p1, cell_stats, plane_mo, plane_v, s_V, plane_k_lsb
        )
    return _BasePagedIsoCastPool.from_views(
        plane_p1, cell_stats, plane_mo, plane_v, s_V, plane_k_lsb
    )


# ----------------------------------------------------------------------------
# Exact Online-Softmax LSE Merge + Per-Token Dynamic Sink / Gate Epilogue
# ----------------------------------------------------------------------------


def merge_attention_lse(
    o_a: torch.Tensor,
    lse_a: torch.Tensor,
    o_b: torch.Tensor,
    lse_b: torch.Tensor,
    *,
    sink: Optional[torch.Tensor] = None,
    gate: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 online-softmax merge of two attention outputs with optional sink and gate.

    Parameters
    ----------
    o_a, o_b:
        Attention outputs of matching shape ``(..., H_q, D)`` (BF16/FP16/FP32).
    lse_a, lse_b:
        Natural-log sum-exp tensors of shape ``(..., H_q)`` in FP32. Empty branches
        may pass ``-inf`` (or ``<= -1e20``) and are handled without NaN.
    sink:
        Optional per-head or per-token-and-head attention sink logit broadcastable to
        ``lse_a.shape``. Applies exact ``sigmoid(lse_total - sink)`` scaling.
    gate:
        Optional output gate tensor broadcastable to ``o_a.shape``. Applies
        ``sigmoid(gate)`` elementwise before casting back to ``o_a.dtype``.
    """
    if o_a.shape != o_b.shape:
        raise ValueError(f"o_a shape {tuple(o_a.shape)} != o_b shape {tuple(o_b.shape)}")
    if lse_a.shape != lse_b.shape:
        raise ValueError(f"lse_a shape {tuple(lse_a.shape)} != lse_b shape {tuple(lse_b.shape)}")
    if o_a.ndim != lse_a.ndim + 1 or o_a.shape[:-1] != lse_a.shape:
        raise ValueError(
            f"o_a shape {tuple(o_a.shape)} must match lse_a shape {tuple(lse_a.shape)} plus head_dim"
        )

    la = lse_a.float()
    lb = lse_b.float()
    valid_a = torch.isfinite(la) & (la > -1.0e20)
    valid_b = torch.isfinite(lb) & (lb > -1.0e20)
    both_empty = ~(valid_a | valid_b)

    la_safe = torch.where(valid_a, la, torch.full_like(la, -1.0e30))
    lb_safe = torch.where(valid_b, lb, torch.full_like(lb, -1.0e30))
    m = torch.maximum(la_safe, lb_safe)
    wa = torch.where(valid_a, torch.exp(la_safe - m), torch.zeros_like(la))
    wb = torch.where(valid_b, torch.exp(lb_safe - m), torch.zeros_like(lb))
    denom = wa + wb
    inv_denom = torch.where(denom > 0.0, 1.0 / denom.clamp_min(1.0e-38), torch.zeros_like(denom))

    # Zero out invalid/empty branches BEFORE multiply so NaN * 0.0 never contaminates valid outputs
    oa_safe = torch.where(valid_a.unsqueeze(-1), o_a.float(), torch.zeros((), dtype=torch.float32, device=o_a.device))
    ob_safe = torch.where(valid_b.unsqueeze(-1), o_b.float(), torch.zeros((), dtype=torch.float32, device=o_b.device))
    merged = (
        oa_safe * (wa * inv_denom).unsqueeze(-1)
        + ob_safe * (wb * inv_denom).unsqueeze(-1)
    )
    lse_total = torch.where(
        both_empty,
        torch.full_like(m, float("-inf")),
        m + torch.log(denom.clamp_min(1.0e-38)),
    )

    if sink is not None:
        s_val = sink.float()
        sink_scale = torch.where(
            both_empty,
            torch.zeros_like(lse_total),
            torch.sigmoid(lse_total - s_val),
        )
        merged = merged * sink_scale.unsqueeze(-1)

    if gate is not None:
        merged = merged * torch.sigmoid(gate.float())

    return merged.to(o_a.dtype), lse_total


# ----------------------------------------------------------------------------
# torch.library.custom_op + register_fake (torch.export / SymInt / CUDAGraph)
# ----------------------------------------------------------------------------


@torch.library.custom_op("b12x::isocast_paged_decode", mutates_args=("k_ex", "v_ex", "out", "out_lse"))
def _isocast_paged_decode_op(
    q_raw: torch.Tensor,
    k_ex: torch.Tensor,
    v_ex: torch.Tensor,
    plane_p1: torch.Tensor,
    cell_stats: torch.Tensor,
    plane_mo: torch.Tensor,
    plane_v: torch.Tensor,
    s_V: torch.Tensor,
    plane_k_lsb: torch.Tensor,
    page_table: torch.Tensor,
    num_cells_per_req: torch.Tensor,
    max_cells: int,
    signs: torch.Tensor,
    out: torch.Tensor,
    out_lse: torch.Tensor,
    eps: float,
    kappa_t2: float,
    mono_alpha: float,
    mono_eps_mult: float,
    stride_m: int,
    q_scale: float,
    t_ex_per_req: Optional[torch.Tensor] = None,
    k_ex_slot_ids: Optional[torch.Tensor] = None,
    signs_q: Optional[torch.Tensor] = None,
    signs_k: Optional[torch.Tensor] = None,
    omega_rms: Optional[torch.Tensor] = None,
    k_new_raw: Optional[torch.Tensor] = None,
    v_new_raw: Optional[torch.Tensor] = None,
    record_tiers: bool = False,
) -> None:
    pool = _upstream().PagedIsoCastPool.from_views(
        plane_p1, cell_stats, plane_mo, plane_v, s_V, plane_k_lsb
    )
    cfg = IsoCastConfig(
        eps=float(eps),
        kappa_t2=float(kappa_t2),
        mono_alpha=float(mono_alpha),
        mono_eps_mult=float(mono_eps_mult),
        stride_m=int(stride_m),
    )
    t_ex_tensor = (
        t_ex_per_req
        if t_ex_per_req is not None
        else torch.full((int(q_raw.shape[0]),), int(k_ex.shape[2]), device=q_raw.device, dtype=torch.int32)
    )
    _upstream().cutedsl_v3_paged_decode(
        q_raw=q_raw,
        k_ex=k_ex,
        v_ex=v_ex,
        pool=pool,
        page_table=page_table,
        num_cells_per_req=num_cells_per_req,
        t_ex_per_req=t_ex_tensor,
        max_C=int(max_cells),
        signs=signs,
        cfg=cfg,
        signs_q=signs_q,
        signs_k=signs_k,
        omega_rms=omega_rms,
        stride_m=int(stride_m),
        q_scale=float(q_scale),
        k_new_raw=k_new_raw,
        v_new_raw=v_new_raw,
        k_ex_slot_ids=k_ex_slot_ids,
        out_buf=out,
        out_lse_buf=out_lse,
        return_lse=True,
        record_tiers=bool(record_tiers),
    )


@_isocast_paged_decode_op.register_fake
def _isocast_paged_decode_fake(
    q_raw: torch.Tensor,
    k_ex: torch.Tensor,
    v_ex: torch.Tensor,
    plane_p1: torch.Tensor,
    cell_stats: torch.Tensor,
    plane_mo: torch.Tensor,
    plane_v: torch.Tensor,
    s_V: torch.Tensor,
    plane_k_lsb: torch.Tensor,
    page_table: torch.Tensor,
    num_cells_per_req: torch.Tensor,
    max_cells: int,
    signs: torch.Tensor,
    out: torch.Tensor,
    out_lse: torch.Tensor,
    eps: float,
    kappa_t2: float,
    mono_alpha: float,
    mono_eps_mult: float,
    stride_m: int,
    q_scale: float,
    t_ex_per_req: Optional[torch.Tensor] = None,
    k_ex_slot_ids: Optional[torch.Tensor] = None,
    signs_q: Optional[torch.Tensor] = None,
    signs_k: Optional[torch.Tensor] = None,
    omega_rms: Optional[torch.Tensor] = None,
    k_new_raw: Optional[torch.Tensor] = None,
    v_new_raw: Optional[torch.Tensor] = None,
    record_tiers: bool = False,
) -> None:
    torch._check(q_raw.ndim == 4, lambda: "q_raw must be 4D [B, H_q, 1, D]")
    torch._check(out.ndim == 4, lambda: "out must be 4D [B, 1, H_q, D]")
    torch._check(out_lse.ndim == 2, lambda: "out_lse must be 2D [B, H_q]")
    return None


@torch.library.custom_op(
    "b12x::isocast_bisect_pack_paged",
    mutates_args=("plane_p1", "cell_stats", "plane_mo", "plane_v", "s_V", "plane_k_lsb", "out_vref_sum"),
)
def _isocast_bisect_pack_paged_op(
    k_far_raw: torch.Tensor,
    v_far_raw: torch.Tensor,
    signs: torch.Tensor,
    plane_p1: torch.Tensor,
    cell_stats: torch.Tensor,
    plane_mo: torch.Tensor,
    plane_v: torch.Tensor,
    s_V: torch.Tensor,
    plane_k_lsb: torch.Tensor,
    page_table: torch.Tensor,
    page_off: int,
    prev_vref_sum: torch.Tensor,
    prev_sb_cnt: int,
    out_vref_sum: torch.Tensor,
    lam_v: float,
    phase_cluster: bool,
    stride_m: int,
    lam_d: Optional[torch.Tensor] = None,
    signs_k: Optional[torch.Tensor] = None,
    w_d: Optional[torch.Tensor] = None,
) -> None:
    pool = _upstream().PagedIsoCastPool.from_views(
        plane_p1, cell_stats, plane_mo, plane_v, s_V, plane_k_lsb
    )
    _upstream().bisect_and_pack_v3_cutedsl(
        k_far_raw=k_far_raw,
        v_far_raw=v_far_raw,
        signs=signs,
        lam_d=lam_d,
        signs_k=signs_k,
        w_d=w_d,
        lam_v=float(lam_v),
        phase_cluster=bool(phase_cluster),
        stride_m=int(stride_m),
        v_ref_state=(prev_vref_sum, int(prev_sb_cnt)),
        pool=pool,
        page_table=page_table,
        page_off=int(page_off),
        out_sum_buf=out_vref_sum,
    )


@_isocast_bisect_pack_paged_op.register_fake
def _isocast_bisect_pack_paged_fake(
    k_far_raw: torch.Tensor,
    v_far_raw: torch.Tensor,
    signs: torch.Tensor,
    plane_p1: torch.Tensor,
    cell_stats: torch.Tensor,
    plane_mo: torch.Tensor,
    plane_v: torch.Tensor,
    s_V: torch.Tensor,
    plane_k_lsb: torch.Tensor,
    page_table: torch.Tensor,
    page_off: int,
    prev_vref_sum: torch.Tensor,
    prev_sb_cnt: int,
    out_vref_sum: torch.Tensor,
    lam_v: float,
    phase_cluster: bool,
    stride_m: int,
    lam_d: Optional[torch.Tensor] = None,
    signs_k: Optional[torch.Tensor] = None,
    w_d: Optional[torch.Tensor] = None,
) -> None:
    torch._check(k_far_raw.ndim == 4 and v_far_raw.ndim == 4, lambda: "k_far_raw/v_far_raw must be 4D")
    return None


@torch.library.custom_op("b12x::isocast_compute_sb0_gauge", mutates_args=("lam_d", "signs_q", "signs_k"))
def _isocast_compute_sb0_gauge_op(
    k_sb0: torch.Tensor,
    signs: torch.Tensor,
    lam_d: torch.Tensor,
    signs_q: torch.Tensor,
    signs_k: torch.Tensor,
    q_sb0: Optional[torch.Tensor] = None,
    d_rot: int = -1,
    stride_m: int = 1,
) -> None:
    dr = None if int(d_rot) < 0 else int(d_rot)
    res_lam, res_sq, res_sk = _upstream().compute_sb0_gauge_v3_cutedsl(
        k_sb0=k_sb0,
        signs=signs,
        q_sb0=q_sb0,
        d_rot=dr,
        stride_m=int(stride_m),
    )
    lam_d.copy_(res_lam)
    signs_q.copy_(res_sq)
    signs_k.copy_(res_sk)


@_isocast_compute_sb0_gauge_op.register_fake
def _isocast_compute_sb0_gauge_fake(
    k_sb0: torch.Tensor,
    signs: torch.Tensor,
    lam_d: torch.Tensor,
    signs_q: torch.Tensor,
    signs_k: torch.Tensor,
    q_sb0: Optional[torch.Tensor] = None,
    d_rot: int = -1,
    stride_m: int = 1,
) -> None:
    torch._check(k_sb0.ndim == 4, lambda: "k_sb0 must be 4D [B, H_kv, 512, D]")
    return None


@torch.library.custom_op(
    "b12x::isocast_transform_exact",
    mutates_args=("k_out", "v_out", "k_raw_out", "v_raw_out"),
)
def _isocast_transform_exact_op(
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    signs: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    stride_m: int,
    signs_k: Optional[torch.Tensor] = None,
    out_tok_off: int = 0,
    k_raw_out: Optional[torch.Tensor] = None,
    v_raw_out: Optional[torch.Tensor] = None,
    raw_tok_off: int = 0,
) -> None:
    _upstream().transform_exact_v3_cutedsl(
        k_in=k_in,
        v_in=v_in,
        signs=signs,
        signs_k=signs_k,
        k_out=k_out,
        v_out=v_out,
        out_tok_off=int(out_tok_off),
        stride_m=int(stride_m),
        k_raw_out=k_raw_out,
        v_raw_out=v_raw_out,
        raw_tok_off=int(raw_tok_off),
    )


@_isocast_transform_exact_op.register_fake
def _isocast_transform_exact_fake(
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    signs: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    stride_m: int,
    signs_k: Optional[torch.Tensor] = None,
    out_tok_off: int = 0,
    k_raw_out: Optional[torch.Tensor] = None,
    v_raw_out: Optional[torch.Tensor] = None,
    raw_tok_off: int = 0,
) -> None:
    torch._check(k_in.ndim == 4 and v_in.ndim == 4, lambda: "k_in/v_in must be 4D")
    return None


_PAGE128_MOD = None


def _page128():
    global _PAGE128_MOD
    if _PAGE128_MOD is None:
        from . import _page_pack_128

        _PAGE128_MOD = _page_pack_128
    return _PAGE128_MOD


@torch.library.custom_op(
    "b12x::isocast_commit_and_pack_pages_128",
    mutates_args=(
        "k_raw_ring",
        "v_raw_ring",
        "lam_d_state",
        "signs_q_state",
        "signs_k_state",
        "plane_p1",
        "cell_stats",
        "plane_mo",
        "plane_v",
        "s_V",
        "plane_k_lsb",
    ),
)
def _isocast_commit_and_pack_pages_128_op(
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    k_raw_ring: torch.Tensor,
    v_raw_ring: torch.Tensor,
    lam_d_state: torch.Tensor,
    signs_q_state: torch.Tensor,
    signs_k_state: torch.Tensor,
    plane_p1: torch.Tensor,
    cell_stats: torch.Tensor,
    plane_mo: torch.Tensor,
    plane_v: torch.Tensor,
    s_V: torch.Tensor,
    plane_k_lsb: torch.Tensor,
    page_table: torch.Tensor,
    positions: torch.Tensor,
    req_ids: torch.Tensor,
    accept_mask: torch.Tensor,
    state_rows: torch.Tensor,
    starts: torch.Tensor,
    query_start_loc: torch.Tensor,
    end_positions: torch.Tensor,
    signs: torch.Tensor,
    stride_m: int = 1,
    d_rot: int = 0,
    pack_pages: bool = True,
    append_ring: bool = True,
) -> None:
    pool = _upstream().PagedIsoCastPool.from_views(
        plane_p1, cell_stats, plane_mo, plane_v, s_V, plane_k_lsb
    )
    _page128().commit_and_pack_pages_128_cutedsl(
        k_new=k_new,
        v_new=v_new,
        k_raw_ring=k_raw_ring,
        v_raw_ring=v_raw_ring,
        lam_d_state=lam_d_state,
        signs_q_state=signs_q_state,
        signs_k_state=signs_k_state,
        pool=pool,
        page_table=page_table,
        positions=positions,
        req_ids=req_ids,
        accept_mask=accept_mask,
        state_rows=state_rows,
        starts=starts,
        query_start_loc=query_start_loc,
        end_positions=end_positions,
        signs=signs,
        stride_m=int(stride_m),
        d_rot=int(d_rot),
        pack_pages=bool(pack_pages),
        append_ring=bool(append_ring),
    )


@_isocast_commit_and_pack_pages_128_op.register_fake
def _isocast_commit_and_pack_pages_128_fake(
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    k_raw_ring: torch.Tensor,
    v_raw_ring: torch.Tensor,
    lam_d_state: torch.Tensor,
    signs_q_state: torch.Tensor,
    signs_k_state: torch.Tensor,
    plane_p1: torch.Tensor,
    cell_stats: torch.Tensor,
    plane_mo: torch.Tensor,
    plane_v: torch.Tensor,
    s_V: torch.Tensor,
    plane_k_lsb: torch.Tensor,
    page_table: torch.Tensor,
    positions: torch.Tensor,
    req_ids: torch.Tensor,
    accept_mask: torch.Tensor,
    state_rows: torch.Tensor,
    starts: torch.Tensor,
    query_start_loc: torch.Tensor,
    end_positions: torch.Tensor,
    signs: torch.Tensor,
    stride_m: int = 1,
    d_rot: int = 0,
    pack_pages: bool = True,
    append_ring: bool = True,
) -> None:
    torch._check(k_new.ndim == 3 and v_new.ndim == 3, lambda: "k_new/v_new must be 3D [T, H_kv, D]")
    return None


def commit_and_pack_pages_128(
    *,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    k_raw_ring: torch.Tensor,
    v_raw_ring: torch.Tensor,
    lam_d_state: torch.Tensor,
    signs_q_state: torch.Tensor,
    signs_k_state: torch.Tensor,
    pool: _BasePagedIsoCastPool,
    page_table: torch.Tensor,
    positions: torch.Tensor,
    req_ids: torch.Tensor,
    accept_mask: torch.Tensor,
    state_rows: torch.Tensor,
    starts: torch.Tensor,
    query_start_loc: torch.Tensor,
    end_positions: torch.Tensor,
    signs: torch.Tensor,
    stride_m: Optional[int] = None,
    d_rot: int = 0,
    pack_pages: bool = True,
    append_ring: bool = True,
) -> None:
    """Zero-host-sync GPU commit of accepted K/V tokens + one-shot 128-token Helios page pack."""
    sm = default_stride_m(int(k_new.shape[-1])) if stride_m is None else int(stride_m)
    _isocast_commit_and_pack_pages_128_op(
        k_new,
        v_new,
        k_raw_ring,
        v_raw_ring,
        lam_d_state,
        signs_q_state,
        signs_k_state,
        pool.plane_p1,
        pool.cell_stats,
        pool.plane_mo,
        pool.plane_v,
        pool.s_V,
        pool.plane_k_lsb,
        page_table,
        positions,
        req_ids,
        accept_mask,
        state_rows,
        starts,
        query_start_loc,
        end_positions,
        signs,
        stride_m=sm,
        d_rot=int(d_rot),
        pack_pages=bool(pack_pages),
        append_ring=bool(append_ring),
    )


# ----------------------------------------------------------------------------
# High-Level Functional Entry Points
# ----------------------------------------------------------------------------


def compute_sb0_gauge(
    k_sb0: torch.Tensor,
    signs: Optional[torch.Tensor] = None,
    *,
    q_sb0: Optional[torch.Tensor] = None,
    d_rot: Optional[int] = None,
    stride_m: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute SB0 Cauchy-Schwarz dual gauge ``(lam_d, signs_q, signs_k)`` in pure CuTeDSL."""
    d = int(k_sb0.shape[-1])
    if signs is None:
        signs = get_rademacher(d, k_sb0.device)
    sm = default_stride_m(d) if stride_m is None else int(stride_m)
    b, h_kv = int(k_sb0.shape[0]), int(k_sb0.shape[1])
    lam_d = torch.empty((b, h_kv, d), device=k_sb0.device, dtype=torch.float32)
    signs_q = torch.empty((b, h_kv, d), device=k_sb0.device, dtype=torch.float32)
    signs_k = torch.empty((b, h_kv, d), device=k_sb0.device, dtype=torch.float32)
    _isocast_compute_sb0_gauge_op(
        k_sb0,
        signs,
        lam_d,
        signs_q,
        signs_k,
        q_sb0=q_sb0,
        d_rot=-1 if d_rot is None else int(d_rot),
        stride_m=sm,
    )
    return lam_d, signs_q, signs_k


def transform_exact(
    k_raw: torch.Tensor,
    v_raw: torch.Tensor,
    signs: Optional[torch.Tensor] = None,
    *,
    signs_k: Optional[torch.Tensor] = None,
    stride_m: Optional[int] = None,
    k_out: Optional[torch.Tensor] = None,
    v_out: Optional[torch.Tensor] = None,
    out_tok_off: int = 0,
    k_raw_out: Optional[torch.Tensor] = None,
    v_raw_out: Optional[torch.Tensor] = None,
    raw_tok_off: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Transform exact sink/local BF16 K/V rows into IsoCast rotated space."""
    d = int(k_raw.shape[-1])
    if signs is None:
        signs = get_rademacher(d, k_raw.device)
    sm = default_stride_m(d) if stride_m is None else int(stride_m)
    if k_out is None:
        k_out = torch.empty_like(k_raw)
    if v_out is None:
        v_out = torch.empty_like(v_raw)
    _isocast_transform_exact_op(
        k_raw,
        v_raw,
        signs,
        k_out,
        v_out,
        stride_m=sm,
        signs_k=signs_k,
        out_tok_off=int(out_tok_off),
        k_raw_out=k_raw_out,
        v_raw_out=v_raw_out,
        raw_tok_off=int(raw_tok_off),
    )
    return k_out, v_out


def bisect_and_pack_paged(
    k_far_raw: torch.Tensor,
    v_far_raw: torch.Tensor,
    pool: _BasePagedIsoCastPool,
    page_table: torch.Tensor,
    *,
    page_off: int = 0,
    signs: Optional[torch.Tensor] = None,
    lam_d: Optional[torch.Tensor] = None,
    signs_k: Optional[torch.Tensor] = None,
    w_d: Optional[torch.Tensor] = None,
    v_ref_state: Optional[Tuple[torch.Tensor, int]] = None,
    config: Optional[IsoCastConfig] = None,
    preset: str = DEFAULT_PRESET,
    epsilon: Optional[float] = None,
) -> Tuple[torch.Tensor, int]:
    """Fused PCA-bisect + pack BF16 512-token super-blocks directly into ``pool``."""
    b, h_kv, far_span, d = (int(x) for x in k_far_raw.shape)
    cfg = config if config is not None else resolve_isocast_config(preset=preset, epsilon=epsilon, head_dim=d)
    if signs is None:
        signs = get_rademacher(d, k_far_raw.device)
    if v_ref_state is None:
        prev_sum = torch.zeros((b, h_kv, 1), device=k_far_raw.device, dtype=torch.float32)
        prev_cnt = 0
    else:
        prev_sum = v_ref_state[0].to(device=k_far_raw.device, dtype=torch.float32).contiguous()
        prev_cnt = int(v_ref_state[1])
    out_sum = torch.empty((b, h_kv, 1), device=k_far_raw.device, dtype=torch.float32)
    _isocast_bisect_pack_paged_op(
        k_far_raw,
        v_far_raw,
        signs,
        pool.plane_p1,
        pool.cell_stats,
        pool.plane_mo,
        pool.plane_v,
        pool.s_V,
        pool.plane_k_lsb,
        page_table,
        int(page_off),
        prev_sum,
        prev_cnt,
        out_sum,
        lam_v=float(cfg.lam_v),
        phase_cluster=bool(cfg.phase_cluster and w_d is not None),
        stride_m=int(cfg.stride_m),
        lam_d=lam_d,
        signs_k=signs_k,
        w_d=w_d,
    )
    return out_sum, prev_cnt + (far_span // 512)


def paged_decode(
    q_raw: torch.Tensor,
    k_ex: torch.Tensor,
    v_ex: torch.Tensor,
    pool: _BasePagedIsoCastPool,
    page_table: torch.Tensor,
    num_cells_per_req: torch.Tensor,
    max_cells: int,
    *,
    signs: Optional[torch.Tensor] = None,
    config: Optional[IsoCastConfig] = None,
    preset: str = DEFAULT_PRESET,
    epsilon: Optional[float] = None,
    signs_q: Optional[torch.Tensor] = None,
    signs_k: Optional[torch.Tensor] = None,
    omega_rms: Optional[torch.Tensor] = None,
    q_scale: Optional[float] = None,
    k_new_raw: Optional[torch.Tensor] = None,
    v_new_raw: Optional[torch.Tensor] = None,
    t_ex_per_req: Optional[torch.Tensor] = None,
    k_ex_slot_ids: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    out_lse: Optional[torch.Tensor] = None,
    return_lse: bool = False,
    record_tiers: bool = False,
):
    """Run SM120 pure-CuTeDSL IsoCast v3 paged decode (``T_q == 1``)."""
    b, h_q, _, d = (int(x) for x in q_raw.shape)
    validate_gqa_geometry(h_q, pool.H_kv, d)
    cfg = config if config is not None else resolve_isocast_config(preset=preset, epsilon=epsilon, head_dim=d)
    if signs is None:
        signs = get_rademacher(d, q_raw.device)
    q_sc = float(q_scale) if q_scale is not None else (d ** -0.5)
    out_buf = out if out is not None else torch.empty((b, 1, h_q, d), device=q_raw.device, dtype=torch.bfloat16)
    lse_buf = out_lse if out_lse is not None else torch.empty((b, h_q), device=q_raw.device, dtype=torch.float32)

    _isocast_paged_decode_op(
        q_raw,
        k_ex,
        v_ex,
        pool.plane_p1,
        pool.cell_stats,
        pool.plane_mo,
        pool.plane_v,
        pool.s_V,
        pool.plane_k_lsb,
        page_table,
        num_cells_per_req,
        int(max_cells),
        signs,
        out_buf,
        lse_buf,
        eps=float(cfg.eps),
        kappa_t2=float(cfg.kappa_t2),
        mono_alpha=float(cfg.mono_alpha),
        mono_eps_mult=float(cfg.mono_eps_mult),
        stride_m=int(cfg.stride_m),
        q_scale=q_sc,
        t_ex_per_req=t_ex_per_req,
        k_ex_slot_ids=k_ex_slot_ids,
        signs_q=signs_q,
        signs_k=signs_k,
        omega_rms=omega_rms,
        k_new_raw=k_new_raw,
        v_new_raw=v_new_raw,
        record_tiers=bool(record_tiers),
    )
    return (out_buf, lse_buf) if return_lse else out_buf


def paged_decode_with_local_merge(
    q_raw: torch.Tensor,
    pool: _BasePagedIsoCastPool,
    page_table: torch.Tensor,
    num_cells_per_req: torch.Tensor,
    max_cells: int,
    local_out: torch.Tensor,
    local_lse: torch.Tensor,
    *,
    signs: Optional[torch.Tensor] = None,
    config: Optional[IsoCastConfig] = None,
    preset: str = DEFAULT_PRESET,
    epsilon: Optional[float] = None,
    signs_q: Optional[torch.Tensor] = None,
    omega_rms: Optional[torch.Tensor] = None,
    q_scale: Optional[float] = None,
    sink: Optional[torch.Tensor] = None,
    gate: Optional[torch.Tensor] = None,
    record_tiers: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run IsoCast far paged decode and merge exactly with caller's local attention.

    Designed for architectures with bounded-distance relative position biases
    (such as Inkling 2 with ``rel_extent = 1024`` and per-token dynamic ``sink``):
    far packed super-blocks (``dist >= rel_extent``) have zero relative bias and
    are evaluated by pure-CuTeDSL IsoCast with ``return_lse=True``, then merged
    exactly with the caller's exact relative-biased local window ``(local_out, local_lse)``
    and scaled by ``sigmoid(lse_total - sink)`` and ``sigmoid(gate)``.
    """
    b, h_q, _, d = (int(x) for x in q_raw.shape)
    dev = q_raw.device
    empty_ex = torch.empty((b, pool.H_kv, 0, d), device=dev, dtype=torch.bfloat16)
    zero_tex = torch.zeros((b,), device=dev, dtype=torch.int32)
    far_out, far_lse = paged_decode(
        q_raw=q_raw,
        k_ex=empty_ex,
        v_ex=empty_ex,
        pool=pool,
        page_table=page_table,
        num_cells_per_req=num_cells_per_req,
        max_cells=max_cells,
        signs=signs,
        config=config,
        preset=preset,
        epsilon=epsilon,
        signs_q=signs_q,
        omega_rms=omega_rms,
        q_scale=q_scale,
        t_ex_per_req=zero_tex,
        return_lse=True,
        record_tiers=record_tiers,
    )
    # Normalize to 3D [B, H_q, D] and 2D [B, H_q] before merge_attention_lse to prevent
    # unintended broadcasting when local_out is 4D [B, 1, H_q, D] and local_lse is 2D [B, H_q].
    loc_is_4d = local_out.ndim == 4
    lse_is_3d = local_lse.ndim == 3
    if loc_is_4d:
        if int(local_out.shape[1]) != 1:
            raise ValueError(f"4D local_out must have shape [B, 1, H_q, D], got {tuple(local_out.shape)}")
        loc_o_3d = local_out.squeeze(1)
    else:
        loc_o_3d = local_out
    if lse_is_3d:
        if int(local_lse.shape[1]) != 1:
            raise ValueError(f"3D local_lse must have shape [B, 1, H_q], got {tuple(local_lse.shape)}")
        loc_l_2d = local_lse.squeeze(1)
    else:
        loc_l_2d = local_lse
    sink_2d = sink.squeeze(1) if (sink is not None and sink.ndim == 3 and int(sink.shape[1]) == 1) else sink
    gate_3d = gate.squeeze(1) if (gate is not None and gate.ndim == 4 and int(gate.shape[1]) == 1) else gate

    far_o_3d = far_out.squeeze(1)  # [B, H_q, D]
    # Mask requests with 0 far cells to -inf LSE so merge_attention_lse uses local_out exactly.
    has_far = (num_cells_per_req > 0).view(b, 1)
    far_l_2d = torch.where(has_far, far_lse, torch.full_like(far_lse, float("-inf")))
    merged_3d, total_lse_2d = merge_attention_lse(
        far_o_3d, far_l_2d, loc_o_3d, loc_l_2d, sink=sink_2d, gate=gate_3d
    )
    out_res = merged_3d.unsqueeze(1) if loc_is_4d else merged_3d
    lse_res = total_lse_2d.unsqueeze(1) if lse_is_3d else total_lse_2d
    return out_res, lse_res


def get_last_tier_fractions() -> Tuple[float, float, float, float]:
    """Return ``(t0, t1, t2, t3)`` cell tier fractions from the last ``record_tiers=True`` call."""
    return _upstream().get_last_tier_fractions()


def prewarm(
    device: torch.device | str,
    *,
    dims: Tuple[int, ...] = (128,),
    include_paged: bool = True,
    page_cells_variants: Tuple[int, ...] = (PAGE_CELLS, HELIOS_PAGE_CELLS),
    max_bh: Optional[int] = None,
    group_size: Optional[int] = None,
    max_cells: int = 512,
    max_exact_tokens: int = 132,
) -> None:
    """Precompile CuTeDSL kernels and optionally prewarm workspaces before CUDAGraph capture."""
    dev = torch.device(device)
    for d in dims:
        get_rademacher(int(d), dev)
        get_bisect_axis(int(d), dev)
        get_bisect_axis(2 * int(d), dev)
        for lam_v in (0.0, 0.25):
            for phase_cluster in (False, True):
                for use_stride in (False, True):
                    _get_bisect_ax_raw(int(d), lam_v, phase_cluster, use_stride, dev)
    _upstream().prewarm_cutedsl_kernels(
        dev,
        dims=dims,
        include_paged=include_paged,
        page_cells_variants=page_cells_variants,
    )
    if include_paged and HELIOS_PAGE_CELLS in page_cells_variants:
        _page128().prewarm_page_pack_128_kernels(dev, dims=dims)
    if max_bh is not None and group_size is not None:
        for d in dims:
            prewarm_workspaces(
                dev,
                max_bh=int(max_bh),
                group_size=int(group_size),
                head_dim=int(d),
                max_cells=int(max_cells),
                max_exact_tokens=int(max_exact_tokens),
            )


def clear_caches() -> None:
    """Clear compiled CuTeDSL kernels and host-side workspace caches."""
    if _UPSTREAM_MOD is not None:
        _UPSTREAM_MOD.clear_compiled_caches()
    if _PAGE128_MOD is not None:
        _PAGE128_MOD.clear_page128_caches()
    clear_host_caches()


__all__ = [
    "DEFAULT_PRESET",
    "HELIOS_PAGE_CELLS",
    "IsoCastConfig",
    "PAGE_CELLS",
    "PRESET_CHOICES",
    "PRESET_EPSILON",
    "PagedIsoCastPool",
    "bisect_and_pack_paged",
    "clear_caches",
    "commit_and_pack_pages_128",
    "compute_sb0_gauge",
    "default_stride_m",
    "get_last_tier_fractions",
    "get_rademacher",
    "is_supported",
    "isocast_bytes_per_token",
    "isocast_compression_ratio_vs_bf16",
    "isocast_page_bytes",
    "isocast_page_plane_nbytes",
    "isocast_page_plane_specs",
    "make_paged_pool",
    "merge_attention_lse",
    "paged_decode",
    "paged_decode_with_local_merge",
    "pool_from_views",
    "prewarm",
    "resolve_isocast_config",
    "supports",
    "transform_exact",
]

PagedIsoCastPool = _BasePagedIsoCastPool
