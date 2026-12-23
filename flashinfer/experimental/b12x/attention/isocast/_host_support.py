# SPDX-FileCopyrightText: Copyright (c) 2026 Antonio Fiumano (repne_00603_12051)
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-PyTorch host support utilities for IsoCast v3 pure-CuTeDSL kernels.

Provides the 6-plane ``PagedIsoCastPool``, split-KV wave selector, CUDAGraph-safe
workspace caches, deterministic Rademacher/Hadamard/PCA bisection axis helpers,
and alignment checks with zero CUDA C++ (.cu), NVRTC, or Ninja dependencies.

Derived from upstream IsoCast by Antonio Fiumano (repne_00603_12051):
https://github.com/repne/isocast (Apache-2.0, commit b04d727).
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from .presets import (
    CELL_SIZE,
    PAGE_CELLS,
    PAGE_TOKENS,
    SUPPORTED_HEAD_DIMS,
    SUPPORTED_PAGE_CELLS,
    p1_row_stride_bytes,
    validate_page_cells,
)

_HADAMARD_BLOCK = 64

_RADEMACHER_CACHE: dict[tuple[int, torch.device], torch.Tensor] = {}
_BISECT_AXIS_CACHE: dict[tuple[int, torch.device], torch.Tensor] = {}
_W_RAD_H64_CACHE: dict[tuple[int, torch.device, torch.dtype], torch.Tensor] = {}
_BISECT_AX_RAW_CACHE: dict[tuple[int, bool, bool, bool, torch.device], torch.Tensor] = {}
_PACK_WORKSPACES: dict[tuple[int, int], dict] = {}
_WORKSPACES: dict[tuple[int, int, int, int], dict] = {}
_RETIRED_WORKSPACES: list[dict] = []
_DEV_NUM_SMS: dict[int, int] = {}

_LAST_TIER_TENSOR: Optional[torch.Tensor] = None
_LAST_TOTAL_CELLS: int = 0
_LAST_TOTAL_CELLS_TENSOR: Optional[torch.Tensor] = None


def clear_host_caches() -> None:
    """Clear cached host-side workspaces and precomputed transform tables."""
    global _LAST_TIER_TENSOR, _LAST_TOTAL_CELLS, _LAST_TOTAL_CELLS_TENSOR
    _RADEMACHER_CACHE.clear()
    _BISECT_AXIS_CACHE.clear()
    _W_RAD_H64_CACHE.clear()
    _BISECT_AX_RAW_CACHE.clear()
    _PACK_WORKSPACES.clear()
    _WORKSPACES.clear()
    _RETIRED_WORKSPACES.clear()
    _DEV_NUM_SMS.clear()
    _LAST_TIER_TENSOR = None
    _LAST_TOTAL_CELLS = 0
    _LAST_TOTAL_CELLS_TENSOR = None


# ----------------------------------------------------------------------------
# Deterministic Rademacher-H_64 & PCA Bisection Helpers
# ----------------------------------------------------------------------------


def _normalize_device(device: torch.device | str) -> torch.device:
    """Resolve bare ``cuda`` to ``cuda:<current_device>`` so prewarm & capture share cache keys."""
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return dev


def get_rademacher(d: int, device: torch.device) -> torch.Tensor:
    """Deterministic +/-1 Rademacher sign vector matching upstream seed=1337."""
    dev = _normalize_device(device)
    key = (int(d), dev)
    signs = _RADEMACHER_CACHE.get(key)
    if signs is None:
        if dev.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "b12x.attention.isocast cold Rademacher cache miss during CUDA graph capture; "
                "call b12x.attention.isocast.prewarm() before capture"
            )
        gen = torch.Generator(device="cpu").manual_seed(1337)
        signs = (
            torch.randint(0, 2, (int(d),), generator=gen, dtype=torch.float32) * 2.0 - 1.0
        ).to(dev)
        _RADEMACHER_CACHE[key] = signs
    return signs


def get_w_rad(d: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Cached orthogonal block-diagonal Rademacher-H_64 matrix."""
    dev = _normalize_device(device)
    key = (int(d), dev, dtype)
    mat = _W_RAD_H64_CACHE.get(key)
    if mat is None:
        if dev.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "b12x.attention.isocast cold W_rad cache miss during CUDA graph capture; "
                "call b12x.attention.isocast.prewarm() before capture"
            )
        blk = _HADAMARD_BLOCK if d % _HADAMARD_BLOCK == 0 else d
        h_mat = torch.ones((1, 1), dtype=torch.float32, device=dev)
        while h_mat.shape[0] < blk:
            h_mat = torch.cat(
                [torch.cat([h_mat, h_mat], dim=1), torch.cat([h_mat, -h_mat], dim=1)],
                dim=0,
            )
        h_mat = h_mat * (1.0 / math.sqrt(blk))
        signs = get_rademacher(d, dev)
        w_mat = torch.zeros((d, d), dtype=torch.float32, device=dev)
        for bi in range(d // blk):
            sl = slice(bi * blk, (bi + 1) * blk)
            w_mat[sl, sl] = signs[sl, None] * h_mat
        mat = w_mat.to(dtype).contiguous()
        _W_RAD_H64_CACHE[key] = mat
    return mat


def stride_interleave(x: torch.Tensor) -> torch.Tensor:
    """Fixed orthogonal stride-M permutation (M = D/64): index j -> (j % M)*64 + (j // M)."""
    d = x.shape[-1]
    m = d // 64
    if m <= 1:
        return x
    return x.reshape(*x.shape[:-1], 64, m).transpose(-1, -2).reshape(x.shape)


def inv_stride_interleave(x: torch.Tensor) -> torch.Tensor:
    """Exact inverse of stride_interleave."""
    d = x.shape[-1]
    m = d // 64
    if m <= 1:
        return x
    return x.reshape(*x.shape[:-1], m, 64).transpose(-1, -2).reshape(x.shape)


def _rot_inv(x: torch.Tensor, use_stride: bool) -> torch.Tensor:
    d = x.shape[-1]
    y = torch.matmul(x.float(), get_w_rad(d, x.device, torch.float32).transpose(0, 1))
    return inv_stride_interleave(y) if use_stride else y


def get_bisect_axis(d: int, device: torch.device) -> torch.Tensor:
    """Deterministic unit PCA initialization axis matching upstream seed=11."""
    dev = _normalize_device(device)
    key = (int(d), dev)
    ax = _BISECT_AXIS_CACHE.get(key)
    if ax is None:
        if dev.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "b12x.attention.isocast cold bisect-axis cache miss during CUDA graph capture; "
                "call b12x.attention.isocast.prewarm() before capture"
            )
        gen = torch.Generator(device="cpu").manual_seed(11)
        ax = F.normalize(torch.randn(int(d), 1, generator=gen, dtype=torch.float32), dim=-2).to(dev)
        _BISECT_AXIS_CACHE[key] = ax
    return ax


def _get_bisect_ax_raw(
    D: int,
    lam_v: float,
    phase_cluster: bool,
    use_stride: bool,
    device: torch.device,
) -> torch.Tensor:
    dev = _normalize_device(device)
    key = (int(D), lam_v > 0.0, bool(phase_cluster), bool(use_stride), dev)
    ax = _BISECT_AX_RAW_CACHE.get(key)
    if ax is None:
        if dev.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "b12x.attention.isocast cold bisect-axis-raw cache miss during CUDA graph capture; "
                "call b12x.attention.isocast.prewarm() before capture"
            )
        df = (2 * D) if lam_v > 0.0 else D
        base = get_bisect_axis(df, dev).squeeze(-1).float().contiguous()
        ax_k = base[:D] if phase_cluster else _rot_inv(base[:D].view(1, 1, 1, D), use_stride).reshape(D)
        if lam_v > 0.0:
            ax_v = _rot_inv(base[D:].view(1, 1, 1, D), use_stride).reshape(D)
            ax = torch.cat([ax_k, ax_v], dim=0).float().contiguous()
        else:
            ax = ax_k.float().contiguous()
        _BISECT_AX_RAW_CACHE[key] = ax
    return ax


# ----------------------------------------------------------------------------
# CUDAGraph-Safe Workspaces & Split Selection
# ----------------------------------------------------------------------------


def _get_pack_workspace(device: torch.device, B: int, H_kv: int, num_sb: int) -> dict:
    """High-water-mark per-(device, stream) scratchpads for bisect_and_pack.

    Fails closed on cold workspace misses during CUDA graph capture so replay never
    references transient graph-pool scratchpads.
    """
    dev = _normalize_device(device)
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
    need_sb = int(B) * int(H_kv) * int(num_sb)
    need_c = need_sb * PAGE_CELLS
    need_bh = int(B) * int(H_kv)
    key = (dev_idx, stream_ptr)
    ws = _PACK_WORKSPACES.get(key)
    capturing = dev.type == "cuda" and torch.cuda.is_current_stream_capturing()
    if (ws is None or ws["cap_sb"] < need_sb or ws["cap_bh"] < need_bh) and capturing:
        default_stream_ptr = int(torch.cuda.default_stream(dev).cuda_stream)
        if default_stream_ptr != stream_ptr:
            ws = _PACK_WORKSPACES.get((dev_idx, default_stream_ptr))
    if ws is None or ws["cap_sb"] < need_sb or ws["cap_bh"] < need_bh:
        if capturing:
            raise RuntimeError(
                "b12x.attention.isocast cold pack workspace miss during CUDA graph capture; "
                "prewarm the workspace before capture"
            )
        cap_sb = max(need_sb, ws["cap_sb"] if ws is not None else 0)
        cap_c = cap_sb * PAGE_CELLS
        cap_bh = max(need_bh, ws["cap_bh"] if ws is not None else 0)
        fresh = {
            "cap_sb": cap_sb,
            "cap_bh": cap_bh,
            "perm_raw": torch.empty((cap_sb * PAGE_TOKENS,), device=dev, dtype=torch.uint16),
            "stats_raw": torch.empty((cap_c * 3,), device=dev, dtype=torch.float32),
            "vtot_raw": torch.empty((cap_c,), device=dev, dtype=torch.float32),
            "zero_bh": torch.zeros((cap_bh,), device=dev, dtype=torch.float32),
        }
        if ws is not None:
            _RETIRED_WORKSPACES.append(ws)
        _PACK_WORKSPACES[key] = fresh
        ws = fresh
    return {
        "perm_buf": ws["perm_raw"][: need_sb * PAGE_TOKENS].view(B, H_kv, num_sb, PAGE_TOKENS),
        "raw_stats": ws["stats_raw"][: need_c * 3].view(B, H_kv, num_sb * PAGE_CELLS, 3),
        "v_tot2": ws["vtot_raw"][:need_c].view(B, H_kv, num_sb * PAGE_CELLS),
        "zero_bh": ws["zero_bh"][:need_bh],
    }


def _get_num_sms(device: torch.device) -> int:
    dev = _normalize_device(device)
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    n = _DEV_NUM_SMS.get(dev_idx)
    if n is None:
        n = int(torch.cuda.get_device_properties(dev_idx).multi_processor_count)
        _DEV_NUM_SMS[dev_idx] = n
    return n


def _select_splits(
    BH: int,
    C: int,
    T_ex: int,
    D: int = 128,
    num_sms: int = 188,
) -> Tuple[int, int, int, int]:
    """Return (M1, M_far, ex_start_split, K_loc) for SM wave-balanced split-KV."""
    ctas_per_sm = 4 if D == 256 else 5
    wave_ctas = num_sms * ctas_per_sm
    max_far = max(1, (C + 3) // 4)
    min_far = 1 if BH >= num_sms else (4 if BH >= (num_sms * 2) // 3 else 8)
    m_far = min(max_far, max(min_far, wave_ctas // max(1, BH)))
    m_far = min(m_far, num_sms)

    if T_ex > 0:
        k_loc_want = min(64, max(1, (T_ex + 7) // 8))
        budget_k = min(384 - m_far, (wave_ctas // max(1, BH)) - m_far)
        if budget_k >= 1:
            k_loc_dec = min(k_loc_want, budget_k)
            return m_far + k_loc_dec, m_far, m_far, k_loc_dec
        k_loc_fb = max(1, (T_ex + 7) // 8) if BH <= 16 else max(1, (T_ex + 15) // 16)
        k_loc = min(max(m_far, min(64, wave_ctas // max(1, BH))), k_loc_fb)
        m1 = max(m_far, k_loc)
        return m1, m_far, m1 - k_loc, k_loc
    return m_far, m_far, m_far, 0


def _get_workspace(
    device: torch.device,
    BH: int,
    G: int,
    D: int,
    C: int,
    M_splits: int,
    K_loc: int,
) -> dict:
    dev = _normalize_device(device)
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
    key = (dev_idx, stream_ptr, int(G), int(D))
    ws = _WORKSPACES.get(key)
    capturing = dev.type == "cuda" and torch.cuda.is_current_stream_capturing()
    need_alloc = (
        ws is None
        or ws["BH_cap"] < int(BH)
        or ws["C_cap"] < C
        or ws["M_cap"] < M_splits
        or ws["K_cap"] < K_loc
    )
    if need_alloc and capturing:
        default_stream_ptr = int(torch.cuda.default_stream(dev).cuda_stream)
        if default_stream_ptr != stream_ptr:
            ws_def = _WORKSPACES.get((dev_idx, default_stream_ptr, int(G), int(D)))
            if (
                ws_def is not None
                and ws_def["BH_cap"] >= int(BH)
                and ws_def["C_cap"] >= C
                and ws_def["M_cap"] >= M_splits
                and ws_def["K_cap"] >= K_loc
            ):
                ws = ws_def
                need_alloc = False
    if need_alloc:
        if capturing:
            raise RuntimeError(
                "b12x.attention.isocast cold decode workspace miss during CUDA graph capture; "
                "call b12x.attention.isocast.prewarm() with sufficient max_bh/max_cells/max_exact_tokens"
            )
        bh_need = 1 << (max(1, int(BH)) - 1).bit_length()
        bh_cap = max(bh_need, (ws["BH_cap"] if ws else 0))
        c_cap = max(int(C), (ws["C_cap"] if ws else 0), 512)
        m_cap = max(int(M_splits), (ws["M_cap"] if ws else 0), 256)
        k_cap = max(int(K_loc), (ws["K_cap"] if ws else 0), 64)
        fresh = {
            "BH_cap": bh_cap,
            "C_cap": c_cap,
            "M_cap": m_cap,
            "K_cap": k_cap,
            "q_g": torch.empty((bh_cap, 8, D), device=dev, dtype=torch.float16),
            "q_norm": torch.empty((bh_cap, 8), device=dev, dtype=torch.float32),
            "m_chunk": torch.empty((bh_cap, G, m_cap), device=dev, dtype=torch.float32),
            "l_chunk": torch.empty((bh_cap, G, m_cap), device=dev, dtype=torch.float32),
            "u_chunk": torch.empty((bh_cap, G, m_cap), device=dev, dtype=torch.float32),
            "m_ex": torch.empty((bh_cap, k_cap, G), device=dev, dtype=torch.float32),
            "l_ex": torch.empty((bh_cap, k_cap, G), device=dev, dtype=torch.float32),
            "o_ex": torch.empty((bh_cap, k_cap, G, D), device=dev, dtype=torch.float32),
            "meta": torch.empty((bh_cap, c_cap, G, 4), device=dev, dtype=torch.float32),
            "q_u8": torch.empty((bh_cap, c_cap, G, 32), device=dev, dtype=torch.uint8),
            "head_stats": torch.empty((bh_cap, 8, 4), device=dev, dtype=torch.float32),
            "head_om": torch.empty((bh_cap, 8), device=dev, dtype=torch.float32),
            "l_acc": torch.empty((bh_cap, 16, G), device=dev, dtype=torch.float32),
            "o_acc": torch.empty((bh_cap, 16, G, D), device=dev, dtype=torch.float32),
            "tier_cnt": torch.zeros((4,), device=dev, dtype=torch.int64),
        }
        if ws is not None:
            _RETIRED_WORKSPACES.append(ws)
        _WORKSPACES[key] = fresh
        ws = fresh
    return ws


def prewarm_workspaces(
    device: torch.device,
    *,
    max_bh: int,
    group_size: int,
    head_dim: int,
    max_cells: int,
    max_exact_tokens: int = 132,
    max_pack_sb: int = 8,
) -> None:
    """Preallocate decode and pack workspaces outside CUDAGraph capture."""
    dev = torch.device(device)
    num_sms = _get_num_sms(dev)
    c_ws = max(1, int(max_cells))
    m_splits, _, _, k_loc = _select_splits(max_bh, c_ws, max_exact_tokens, head_dim, num_sms=num_sms)
    _get_workspace(dev, max_bh, group_size, head_dim, c_ws, m_splits, k_loc)
    _get_pack_workspace(dev, 1, max_bh, max_pack_sb)


def _tensor_byte_span(
    t: torch.Tensor, B: int, H_kv: int, T_ex: int, D: int, tok_off: int = 0
) -> Tuple[int, int]:
    esz = t.element_size()
    base = t.data_ptr() + tok_off * t.stride(2) * esz
    max_off = (
        (B - 1) * t.stride(0)
        + (H_kv - 1) * t.stride(1)
        + (T_ex - 1) * t.stride(2)
        + (D - 1) * t.stride(3)
    ) * esz
    return (base, base + max_off + esz)


def _assert_disjoint_slices(
    a: torch.Tensor,
    a_off: int,
    b: torch.Tensor,
    b_off: int,
    B: int,
    H_kv: int,
    T_ex: int,
    D: int,
    label: str,
) -> None:
    if a.untyped_storage().data_ptr() != b.untyped_storage().data_ptr():
        return
    a_lo, a_hi = _tensor_byte_span(a, B, H_kv, T_ex, D, a_off)
    b_lo, b_hi = _tensor_byte_span(b, B, H_kv, T_ex, D, b_off)
    if a_hi <= b_lo or b_hi <= a_lo:
        return
    esz = a.element_size()
    for bi in range(B):
        for hi in range(H_kv):
            p_a = a.data_ptr() + (bi * a.stride(0) + hi * a.stride(1) + a_off * a.stride(2)) * esz
            e_a = p_a + ((T_ex - 1) * a.stride(2) + D) * esz
            p_b = b.data_ptr() + (bi * b.stride(0) + hi * b.stride(1) + b_off * b.stride(2)) * esz
            e_b = p_b + ((T_ex - 1) * b.stride(2) + D) * esz
            if not (e_a <= p_b or e_b <= p_a):
                raise AssertionError(
                    f"transform_exact: overlapping memory between {label} at (b={bi}, h={hi}): "
                    f"[{p_a:#x}, {e_a:#x}) vs [{p_b:#x}, {e_b:#x})"
                )


def concat_cells_v3_cuda(old_c: dict, new_c: dict) -> dict:
    return {
        "is_v3_cuda": True,
        "plane_p1": torch.cat([old_c["plane_p1"], new_c["plane_p1"]], dim=2),
        "cell_stats": torch.cat([old_c["cell_stats"], new_c["cell_stats"]], dim=2),
        "plane_mo": torch.cat([old_c["plane_mo"], new_c["plane_mo"]], dim=2),
        "plane_v": torch.cat([old_c["plane_v"], new_c["plane_v"]], dim=2),
        "s_V": torch.cat([old_c["s_V"], new_c["s_V"]], dim=2),
        "plane_k_lsb": torch.cat([old_c["plane_k_lsb"], new_c["plane_k_lsb"]], dim=2),
        "v_ref_state": new_c["v_ref_state"],
    }


# ----------------------------------------------------------------------------
# 6-Plane PagedIsoCastPool (Pure PyTorch Memory Container)
# ----------------------------------------------------------------------------


class PagedIsoCastPool:
    """128B-aligned 6-plane physical KV page pool for IsoCast v3.

    Supports ``page_cells=16`` (512 tokens per super-block page, upstream default)
    and ``page_cells=4`` (128 tokens per Helios sub-page, 4 pages per super-block).
    """

    PAGE_CELLS = PAGE_CELLS
    PAGE_TOKENS = PAGE_TOKENS

    def __init__(
        self,
        num_pages: int,
        H_kv: int,
        D: int,
        device: torch.device,
        allow_grow: bool = True,
        page_cells: int = PAGE_CELLS,
    ):
        pc = validate_page_cells(int(page_cells))
        if D not in SUPPORTED_HEAD_DIMS or num_pages <= 0 or H_kv <= 0:
            raise ValueError(
                f"PagedIsoCastPool requires num_pages>0, H_kv>0, D in {SUPPORTED_HEAD_DIMS}; "
                f"got ({num_pages}, {H_kv}, {D})"
            )
        self.num_pages = int(num_pages)
        self.H_kv = int(H_kv)
        self.D = int(D)
        self.page_cells = pc
        self.page_tokens = pc * CELL_SIZE
        self.device = torch.device(device)
        self.allow_grow = bool(allow_grow)
        p1_stride = p1_row_stride_bytes(self.D)
        self.plane_p1 = torch.empty((self.num_pages, self.H_kv, pc, p1_stride), device=self.device, dtype=torch.uint8)
        self.cell_stats = torch.empty((self.num_pages, self.H_kv, pc, 4), device=self.device, dtype=torch.float16)
        self.plane_mo = torch.empty((self.num_pages, self.H_kv, pc, self.D), device=self.device, dtype=torch.bfloat16)
        self.plane_v = torch.empty((self.num_pages, self.H_kv, pc, self.D // 16, 2, 32), device=self.device, dtype=torch.int32)
        self.s_V = torch.empty((self.num_pages, self.H_kv, pc, 32), device=self.device, dtype=torch.float16)
        self.plane_k_lsb = torch.empty((self.num_pages, self.H_kv, pc, 2, self.D // 32, 32), device=self.device, dtype=torch.int32)
        self._free = list(range(self.num_pages - 1, -1, -1))
        self._free_set = set(self._free)
        self._generation = 0

    @classmethod
    def from_views(
        cls,
        plane_p1: torch.Tensor,
        cell_stats: torch.Tensor,
        plane_mo: torch.Tensor,
        plane_v: torch.Tensor,
        s_V: torch.Tensor,
        plane_k_lsb: torch.Tensor,
    ) -> "PagedIsoCastPool":
        """Zero-copy static PagedIsoCastPool backed by caller-owned page plane tensors."""
        num_pages = int(plane_p1.shape[0])
        H_kv = int(plane_p1.shape[1])
        pc = validate_page_cells(int(plane_p1.shape[2]))
        D = int(plane_mo.shape[3])
        dev = plane_p1.device
        p1_stride = p1_row_stride_bytes(D)
        if num_pages <= 0 or H_kv <= 0 or D not in SUPPORTED_HEAD_DIMS:
            raise ValueError(f"Invalid IsoCast pool view dims {(num_pages, H_kv, pc, D)}")
        expected = (
            ("plane_p1", plane_p1, (num_pages, H_kv, pc, p1_stride), torch.uint8),
            ("cell_stats", cell_stats, (num_pages, H_kv, pc, 4), torch.float16),
            ("plane_mo", plane_mo, (num_pages, H_kv, pc, D), torch.bfloat16),
            ("plane_v", plane_v, (num_pages, H_kv, pc, D // 16, 2, 32), torch.int32),
            ("s_V", s_V, (num_pages, H_kv, pc, 32), torch.float16),
            ("plane_k_lsb", plane_k_lsb, (num_pages, H_kv, pc, 2, D // 32, 32), torch.int32),
        )
        for name, t, shp, dt in expected:
            if t.device != dev or t.dtype != dt or tuple(t.shape) != shp or not t.is_contiguous():
                raise ValueError(
                    f"IsoCast view mismatch for {name}: expected {(shp, dt, dev)} contiguous, "
                    f"got {(tuple(t.shape), t.dtype, t.device, t.is_contiguous())}"
                )
        obj = cls.__new__(cls)
        obj.num_pages = num_pages
        obj.H_kv = H_kv
        obj.D = D
        obj.page_cells = pc
        obj.page_tokens = pc * CELL_SIZE
        obj.device = dev
        obj.allow_grow = False
        obj.plane_p1 = plane_p1
        obj.cell_stats = cell_stats
        obj.plane_mo = plane_mo
        obj.plane_v = plane_v
        obj.s_V = s_V
        obj.plane_k_lsb = plane_k_lsb
        obj._free = list(range(num_pages - 1, -1, -1))
        obj._free_set = set(obj._free)
        obj._generation = 0
        return obj

    def slice_view(self, start_page: int, num_pages: int) -> "PagedIsoCastPool":
        start_page = int(start_page)
        num_pages = int(num_pages)
        end_page = start_page + num_pages
        if num_pages <= 0 or start_page < 0 or end_page > self.num_pages:
            raise ValueError(
                f"Invalid slice_view({start_page}, {num_pages}) for pool with {self.num_pages} pages"
            )
        return type(self).from_views(
            self.plane_p1[start_page:end_page],
            self.cell_stats[start_page:end_page],
            self.plane_mo[start_page:end_page],
            self.plane_v[start_page:end_page],
            self.s_V[start_page:end_page],
            self.plane_k_lsb[start_page:end_page],
        )

    def nbytes(self) -> int:
        return sum(
            t.numel() * t.element_size()
            for t in (self.plane_p1, self.cell_stats, self.plane_mo, self.plane_v, self.s_V, self.plane_k_lsb)
        )

    def bytes_per_page(self) -> int:
        return self.nbytes() // self.num_pages

    def active_nbytes(self, num_used_pages: int) -> int:
        return int(num_used_pages) * self.bytes_per_page()

    @torch.no_grad()
    def grow(self, new_num_pages: int) -> None:
        if not self.allow_grow:
            raise RuntimeError(
                f"Static PagedIsoCastPool (allow_grow=False, num_pages={self.num_pages}) cannot grow to {new_num_pages}"
            )
        new_num_pages = int(new_num_pages)
        if new_num_pages <= self.num_pages:
            raise ValueError(f"grow requires new_num_pages > {self.num_pages}, got {new_num_pages}")
        old_n = self.num_pages
        attrs = ("plane_p1", "cell_stats", "plane_mo", "plane_v", "s_V", "plane_k_lsb")
        new_tensors = {}
        for attr in attrs:
            old_t = getattr(self, attr)
            new_t = torch.empty((new_num_pages, *old_t.shape[1:]), device=self.device, dtype=old_t.dtype)
            new_t[:old_n].copy_(old_t)
            new_tensors[attr] = new_t
        for attr, new_t in new_tensors.items():
            setattr(self, attr, new_t)
        added = list(range(new_num_pages - 1, old_n - 1, -1))
        self._free.extend(added)
        self._free_set.update(added)
        self.num_pages = new_num_pages
        self._generation += 1

    def alloc_pages(self, n: int) -> list[int]:
        n = int(n)
        if n < 0:
            raise ValueError(f"alloc_pages requires n >= 0, got {n}")
        if n > len(self._free):
            raise RuntimeError(f"PagedIsoCastPool OOM: requested {n} pages, only {len(self._free)} free")
        out = [self._free.pop() for _ in range(n)]
        self._free_set.difference_update(out)
        return out

    def free_pages(self, page_ids) -> None:
        to_free = []
        seen = set()
        for pid in page_ids:
            p = int(pid)
            if not 0 <= p < self.num_pages:
                raise ValueError(f"Invalid page_id {p} (num_pages={self.num_pages})")
            if p in self._free_set or p in seen:
                raise ValueError(f"Double-free of physical page_id {p}")
            seen.add(p)
            to_free.append(p)
        self._free.extend(to_free)
        self._free_set.update(to_free)

    @torch.no_grad()
    def write_packed_cells(self, cells: dict, page_ids, batch_idx: int = 0) -> None:
        if not cells.get("is_v3_cuda") or cells.get("is_v3_paged"):
            raise ValueError("write_packed_cells requires contiguous IsoCast v3 packed cells")
        C = int(cells["plane_p1"].shape[2])
        pc = self.page_cells
        if C % pc != 0:
            raise ValueError(f"Expected cell count divisible by {pc}, got {C}")
        num_pages_needed = C // pc
        if len(page_ids) != num_pages_needed:
            raise ValueError(f"Expected {num_pages_needed} page_ids, got {len(page_ids)}")
        if num_pages_needed == 0:
            return
        seen = set()
        pids_int = []
        for pid in page_ids:
            p = int(pid)
            if not 0 <= p < self.num_pages or p in seen:
                raise ValueError(f"Invalid or duplicate target page_id {p}")
            seen.add(p)
            pids_int.append(p)
        h, d = self.H_kv, self.D
        p0 = pids_int[0]
        if all(pids_int[i] == p0 + i for i in range(num_pages_needed)):
            sl = slice(p0, p0 + num_pages_needed)
            self.plane_p1[sl].copy_(cells["plane_p1"][batch_idx].view(h, num_pages_needed, pc, -1).transpose(0, 1))
            self.cell_stats[sl].copy_(cells["cell_stats"][batch_idx].view(h, num_pages_needed, pc, 4).transpose(0, 1))
            self.plane_mo[sl].copy_(cells["plane_mo"][batch_idx].view(h, num_pages_needed, pc, d).transpose(0, 1))
            self.plane_v[sl].copy_(cells["plane_v"][batch_idx].view(h, num_pages_needed, pc, d // 16, 2, 32).transpose(0, 1))
            self.s_V[sl].copy_(cells["s_V"][batch_idx].view(h, num_pages_needed, pc, 32).transpose(0, 1))
            self.plane_k_lsb[sl].copy_(cells["plane_k_lsb"][batch_idx].view(h, num_pages_needed, pc, 2, d // 32, 32).transpose(0, 1))
            return
        idx = torch.tensor(pids_int, device=self.device, dtype=torch.long)
        self.plane_p1[idx] = cells["plane_p1"][batch_idx].view(h, num_pages_needed, pc, -1).transpose(0, 1)
        self.cell_stats[idx] = cells["cell_stats"][batch_idx].view(h, num_pages_needed, pc, 4).transpose(0, 1)
        self.plane_mo[idx] = cells["plane_mo"][batch_idx].view(h, num_pages_needed, pc, d).transpose(0, 1)
        self.plane_v[idx] = cells["plane_v"][batch_idx].view(h, num_pages_needed, pc, d // 16, 2, 32).transpose(0, 1)
        self.s_V[idx] = cells["s_V"][batch_idx].view(h, num_pages_needed, pc, 32).transpose(0, 1)
        self.plane_k_lsb[idx] = cells["plane_k_lsb"][batch_idx].view(h, num_pages_needed, pc, 2, d // 32, 32).transpose(0, 1)


@torch.no_grad()
def init_paged_cells_v3_cuda(initial_cells: dict, extra_pages_per_req: int = 4) -> dict:
    """Wrap contiguous packed IsoCast v3 cells into a PagedIsoCastPool."""
    if not initial_cells.get("is_v3_cuda") or initial_cells.get("is_v3_paged"):
        raise ValueError("init_paged_cells requires contiguous IsoCast v3 cells")
    p1 = initial_cells["plane_p1"]
    B, H_kv, C = int(p1.shape[0]), int(p1.shape[1]), int(p1.shape[2])
    D = int(initial_cells["plane_mo"].shape[3])
    num_sb = C // 16
    extra = max(1, int(extra_pages_per_req))
    cap_per_req = num_sb + extra
    device = p1.device

    pool = PagedIsoCastPool(num_pages=B * cap_per_req, H_kv=H_kv, D=D, device=device)
    page_table = torch.zeros((B, cap_per_req), device=device, dtype=torch.int32)
    for b in range(B):
        if num_sb > 0:
            pids = pool.alloc_pages(num_sb)
            pool.write_packed_cells(initial_cells, pids, batch_idx=b)
            p0 = pids[0]
            if all(pids[i] == p0 + i for i in range(num_sb)):
                page_table[b, :num_sb] = torch.arange(p0, p0 + num_sb, device=device, dtype=torch.int32)
            else:
                page_table[b, :num_sb] = torch.tensor(pids, device=device, dtype=torch.int32)
    return {
        "is_v3_cuda": True,
        "is_v3_paged": True,
        "pool": pool,
        "page_table": page_table,
        "num_cells_dev": torch.full((B,), C, device=device, dtype=torch.int32),
        "B": B,
        "num_sb": num_sb,
        "used_pages": B * num_sb,
        "v_ref_state": initial_cells["v_ref_state"],
    }


@torch.no_grad()
def append_paged_cells_v3_cuda(store: dict, new_cells: dict) -> dict:
    """Append newly closed super-blocks into PagedIsoCastPool in amortized O(1)."""
    p1 = new_cells["plane_p1"]
    B, _, C_new = int(p1.shape[0]), int(p1.shape[1]), int(p1.shape[2])
    if B != store["B"] or C_new % 16:
        raise ValueError("append requires a whole number of 16-cell super-blocks for every request")
    add_sb = C_new // 16
    if add_sb == 0:
        return store
    pool: PagedIsoCastPool = store["pool"]
    old_sb = int(store["num_sb"])
    new_sb = old_sb + add_sb
    pages_per_sb = 16 // pool.page_cells
    old_pages = old_sb * pages_per_sb
    add_pages = add_sb * pages_per_sb
    new_pages = new_sb * pages_per_sb
    if B * add_pages > len(pool._free):
        pool.grow(max(pool.num_pages * 2, pool.num_pages + B * add_pages))
    pt = store["page_table"]
    if new_pages > pt.shape[1]:
        new_cap = max(pt.shape[1] * 2, new_pages)
        new_pt = torch.zeros((B, new_cap), device=pool.device, dtype=torch.int32)
        new_pt[:, :old_pages].copy_(pt[:, :old_pages])
        pt = new_pt
        store["page_table"] = pt
    for b in range(B):
        pids = pool.alloc_pages(add_pages)
        pool.write_packed_cells(new_cells, pids, batch_idx=b)
        dst = pt[b, old_pages:new_pages]
        p0 = pids[0]
        if add_pages == 1:
            dst.fill_(p0)
        elif all(pid == p0 + i for i, pid in enumerate(pids)):
            torch.arange(p0, p0 + add_pages, out=dst)
        else:
            dst.copy_(torch.tensor(pids, device=pool.device, dtype=torch.int32))
    store["num_sb"] = new_sb
    store["used_pages"] = B * new_pages
    store["num_cells_dev"].fill_(new_sb * 16)
    store["v_ref_state"] = new_cells["v_ref_state"]
    return store
