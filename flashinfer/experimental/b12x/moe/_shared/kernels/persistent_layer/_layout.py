"""Workspace layout, regime selection, and constants for the full-tail persistent layer megakernel."""

from __future__ import annotations

import functools
import threading
from types import MappingProxyType
from typing import Any, Dict, Mapping, Sequence, Tuple
import warnings

import torch

from b12x._lib.compile_plan import CompiledCuTeProgram, DeferredCuTeKernel, planning
from b12x._lib.utils.device import get_active_sm_count, require_min_compute_sms

from ._push_v2 import (
    PUSH_V2_CHUNKS,
    PUSH_V2_HIDDEN,
    PUSH_V2_SUPPORTED_WORLD_SIZES,
    align_up,
    resolve_cuda_device_index,
)

_EXECUTOR_MATERIALIZE_LOCK = threading.Lock()
_COMPILED_META_ATTR = "_b12x_persistent_compile_meta"


def attach_compiled_meta(compiled: Any, kind: str, meta: Mapping[str, Any]) -> Any:
    """Attach compile-time specialization metadata to ``compiled`` for launch checks."""
    payload = {"kind": str(kind), **meta}
    # External handles may omit the opt-in flag. Native programs must declare
    # it explicitly: a pre-steering binary has a different launch ABI.
    if kind == "trellismx_pre_ffn" and not isinstance(
        compiled, (CompiledCuTeProgram, DeferredCuTeKernel)
    ):
        payload.setdefault("steer_enabled", False)
    setattr(compiled, _COMPILED_META_ATTR, MappingProxyType(payload))
    return compiled


def validate_compiled_meta(
    compiled: Any,
    kind: str,
    expected: Mapping[str, Any],
) -> None:
    """Reject caller-provided ``compiled`` handles whose specialization conflicts with launch args."""
    meta = (
        compiled.__dict__.get(_COMPILED_META_ATTR)
        if hasattr(compiled, "__dict__")
        else getattr(compiled, _COMPILED_META_ATTR, None)
    )
    if meta is None:
        if isinstance(compiled, (CompiledCuTeProgram, DeferredCuTeKernel)):
            raise ValueError(
                f"compiled handle for {kind!r} is missing persistent specialization "
                "metadata; compile via the matching compile_* helper"
            )
        return
    if meta.get("kind") != str(kind):
        raise ValueError(
            f"compiled handle kind mismatch: expected {kind!r}, got {meta.get('kind')!r}"
        )
    mismatches = [
        f"{k}: compiled={meta.get(k, '<missing>')!r}, launch={v!r}"
        for k, v in expected.items()
        if k not in meta or meta[k] != v
    ]
    if mismatches:
        raise ValueError(
            f"compiled handle for {kind!r} does not match launch parameters: "
            + ", ".join(mismatches)
        )


_ALLOWED_SH_DN_K_STRIDES: Dict[int, Tuple[int, ...]] = {
    576: (576, 640),
    768: (768, 896),
    1152: (1152, 1280),
    2304: (2304, 2432),
}


def materialize_default_executor(compiled: Any) -> None:
    """Eagerly materialize CUDA module on the active device for multi-GPU launches.

    Prevents lazy ``cuModuleLoadData`` context serialization behind an already-spinning
    peer Push-v2 kernel. Unwraps and materializes resolved ``DeferredCuTeKernel`` handles
    outside ``planning()``, remaining a no-op during ``planning()`` or when ``_resolved``
    is ``None``, and staying resilient across DSL versions where ``_default_executor`` or
    ``.to(None)`` may differ.
    """
    if planning():
        return
    if isinstance(compiled, DeferredCuTeKernel):
        compiled = getattr(compiled, "_resolved", None)
        if compiled is None:
            return
    if not hasattr(compiled, "to"):
        return
    inner = getattr(compiled, "_executable", compiled)
    if getattr(inner, "_default_executor", None) is not None:
        return
    with _EXECUTOR_MATERIALIZE_LOCK:
        if getattr(inner, "_default_executor", None) is None:
            try:
                inner._default_executor = inner.to(None)
            except Exception as exc:
                warnings.warn(
                    f"failed to eagerly materialize default CuTe executor: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )


def validate_full_tail_attn_inputs(
    o_attn: torch.Tensor,
    cos_sin: torch.Tensor,
    m_tokens: int,
    oa_dim: int,
    o_stride: int | None = None,
) -> int:
    """Validate ``o_attn`` and ``cos_sin`` for ``mode='full_tail'`` and return ``o_stride``."""
    num_o_groups = oa_dim // 1024
    expected_o_cols = num_o_groups * LAYER_OAK
    if o_attn.dtype != torch.bfloat16 or o_attn.ndim != 2:
        raise ValueError(
            f"o_attn must be 2D bfloat16, got shape={tuple(o_attn.shape)} dtype={o_attn.dtype}"
        )
    if o_attn.stride(1) != 1:
        raise ValueError(
            f"o_attn must be row-major with stride(1)==1, got strides={tuple(o_attn.stride())}"
        )
    if o_attn.shape[0] < m_tokens or o_attn.shape[1] < expected_o_cols:
        raise ValueError(
            f"o_attn must have shape >= ({m_tokens}, {expected_o_cols}), got {tuple(o_attn.shape)}"
        )
    o_stride_val = int(o_attn.stride(0)) if o_stride is None else int(o_stride)
    if o_stride_val < expected_o_cols:
        raise ValueError(f"o_stride must be >= {expected_o_cols}, got {o_stride_val}")
    if (
        cos_sin.dtype != torch.float32
        or tuple(cos_sin.shape[:2]) != (m_tokens, LAYER_ROPE_DIM)
        or not cos_sin.is_contiguous()
    ):
        raise ValueError(
            f"cos_sin must be contiguous float32 ({m_tokens}, {LAYER_ROPE_DIM}), "
            f"got shape={tuple(cos_sin.shape)} dtype={cos_sin.dtype} "
            f"contiguous={cos_sin.is_contiguous()}"
        )
    return o_stride_val


def validate_rank_and_world_size(
    rank: int,
    world_size: int,
    *,
    supported_world_sizes: Sequence[int] = PUSH_V2_SUPPORTED_WORLD_SIZES,
    rank_name: str = "rank",
    world_size_name: str = "world_size",
) -> Tuple[int, int]:
    """Validate Push-v2 ``world_size`` and ``0 <= rank < world_size``."""
    ws = int(world_size)
    if ws not in supported_world_sizes:
        raise ValueError(
            f"{world_size_name} must be in {tuple(supported_world_sizes)}, got {ws}"
        )
    r = int(rank)
    if not (0 <= r < ws):
        raise ValueError(f"{rank_name} must be in 0..{ws - 1}, got {r}")
    return r, ws


def validate_positions_tensor(
    positions: torch.Tensor | None,
    m_tokens: int,
    dummy: torch.Tensor,
) -> Tuple[int, torch.Tensor]:
    """Validate optional ``positions`` padding mask and return ``(mode, tensor)``."""
    if positions is None:
        return 0, dummy
    if (
        positions.ndim != 1
        or positions.shape[0] < m_tokens
        or not positions.is_contiguous()
    ):
        raise ValueError(
            f"positions must be a contiguous 1D tensor of length >= {m_tokens}, "
            f"got shape={tuple(positions.shape)} contiguous={positions.is_contiguous()}"
        )
    if positions.dtype == torch.int64:
        return 1, positions
    if positions.dtype == torch.int32:
        return 2, positions
    raise ValueError(f"positions must be int64 or int32, got {positions.dtype}")


def validate_sh_dn_k_stride(
    intermediate: int,
    sh_dn_vals: torch.Tensor,
    sh_dn_k_stride: int | None = None,
) -> int:
    """Resolve and validate ``sh_dn_k_stride`` against supported padded K layouts."""
    if sh_dn_vals.ndim != 2 or sh_dn_vals.stride(1) != 1:
        raise ValueError(
            f"sh_dn_vals must be a row-major 2D tensor with stride(1)==1, "
            f"got shape={tuple(sh_dn_vals.shape)} strides={tuple(sh_dn_vals.stride())}"
        )
    resolved_stride = (
        int(sh_dn_vals.stride(0)) if sh_dn_k_stride is None else int(sh_dn_k_stride)
    )
    allowed = _ALLOWED_SH_DN_K_STRIDES.get(int(intermediate))
    if allowed is None:
        raise ValueError(
            f"unsupported intermediate={intermediate} for sh_dn_k_stride validation"
        )
    if resolved_stride not in allowed:
        raise ValueError(
            f"sh_dn_k_stride must be in {allowed} for intermediate={intermediate}, "
            f"got {resolved_stride}"
        )
    return resolved_stride


def validate_steering_inputs(
    *,
    steer_enabled: bool | None,
    steer_scale: torch.Tensor | None,
    steer_alpha: torch.Tensor | None,
    steer_dir: torch.Tensor | None,
    steer_gain_delta: torch.Tensor | None = None,
    require_gain_delta: bool = False,
    require_cuda: bool = False,
    m_tokens: int,
    dummy: torch.Tensor,
) -> Tuple[bool, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Validate optional inline per-token rank-1 steering tensors.

    Returns ``(resolved_steer_enabled, steer_scale_t, steer_alpha_t, steer_dir_t, steer_gain_delta_t)``.
    When steering is disabled, returns ``dummy`` for all four pointer slots.
    """
    any_provided = any(
        t is not None for t in (steer_scale, steer_alpha, steer_dir, steer_gain_delta)
    )
    if steer_enabled is None:
        resolved = any_provided
    else:
        if not isinstance(steer_enabled, bool):
            raise ValueError(
                f"steer_enabled must be a bool or None, got {type(steer_enabled).__name__}"
            )
        resolved = steer_enabled
        if not resolved and any_provided:
            raise ValueError(
                "steering tensors cannot be provided when steer_enabled=False"
            )

    if not resolved:
        return False, dummy, dummy, dummy, dummy

    if not require_gain_delta and steer_gain_delta is not None:
        raise ValueError(
            "steer_gain_delta is only supported when require_gain_delta=True (mode='full_tail')"
        )

    required: Dict[str, torch.Tensor | None] = {
        "steer_scale": steer_scale,
        "steer_alpha": steer_alpha,
        "steer_dir": steer_dir,
    }
    if require_gain_delta:
        required["steer_gain_delta"] = steer_gain_delta
    missing = [k for k, v in required.items() if v is None]
    if missing:
        raise ValueError(f"inline steering requires tensors: {missing}")

    assert steer_scale is not None and steer_alpha is not None and steer_dir is not None

    for name, tensor in (
        ("steer_scale", steer_scale),
        ("steer_alpha", steer_alpha),
        ("steer_dir", steer_dir),
        ("steer_gain_delta", steer_gain_delta),
    ):
        if tensor is None:
            continue
        if require_cuda and not tensor.is_cuda:
            raise ValueError(f"{name} must be a CUDA tensor, got {tensor.device}")
        if tensor.device != dummy.device:
            raise ValueError(
                f"{name} must be on device {dummy.device}, got {tensor.device}"
            )

    scale_shape_ok = (steer_scale.ndim == 1 and steer_scale.shape[0] >= m_tokens) or (
        steer_scale.ndim == 2
        and steer_scale.shape[0] >= m_tokens
        and steer_scale.shape[1] == 1
    )
    if (
        steer_scale.dtype != torch.float32
        or not scale_shape_ok
        or not steer_scale.is_contiguous()
    ):
        raise ValueError(
            f"steer_scale must be contiguous float32 ({m_tokens},) or ({m_tokens}, 1) "
            f"(with rows >= {m_tokens}), got shape={tuple(steer_scale.shape)} "
            f"dtype={steer_scale.dtype} contiguous={steer_scale.is_contiguous()}"
        )
    if steer_scale.data_ptr() % 4 != 0:
        raise ValueError("steer_scale data pointer must be 4-byte aligned")

    if (
        steer_alpha.dtype != torch.float32
        or steer_alpha.ndim > 1
        or steer_alpha.numel() != 1
        or not steer_alpha.is_contiguous()
    ):
        raise ValueError(
            f"steer_alpha must be contiguous float32 of shape (1,) or (), "
            f"got shape={tuple(steer_alpha.shape)} dtype={steer_alpha.dtype} "
            f"contiguous={steer_alpha.is_contiguous()}"
        )
    if steer_alpha.data_ptr() % 4 != 0:
        raise ValueError("steer_alpha data pointer must be 4-byte aligned")

    if (
        steer_dir.dtype != torch.float32
        or tuple(steer_dir.shape) != (LAYER_HIDDEN,)
        or not steer_dir.is_contiguous()
    ):
        raise ValueError(
            f"steer_dir must be contiguous float32 ({LAYER_HIDDEN},), "
            f"got shape={tuple(steer_dir.shape)} dtype={steer_dir.dtype} "
            f"contiguous={steer_dir.is_contiguous()}"
        )
    if steer_dir.data_ptr() % 16 != 0:
        raise ValueError("steer_dir data pointer must be 16-byte aligned")

    if steer_gain_delta is not None:
        if (
            steer_gain_delta.dtype != torch.float32
            or tuple(steer_gain_delta.shape) != (LAYER_HIDDEN,)
            or not steer_gain_delta.is_contiguous()
        ):
            raise ValueError(
                f"steer_gain_delta must be contiguous float32 ({LAYER_HIDDEN},), "
                f"got shape={tuple(steer_gain_delta.shape)} dtype={steer_gain_delta.dtype} "
                f"contiguous={steer_gain_delta.is_contiguous()}"
            )
        if steer_gain_delta.data_ptr() % 4 != 0:
            raise ValueError("steer_gain_delta data pointer must be 4-byte aligned")
        gain_delta_t = steer_gain_delta
    else:
        gain_delta_t = dummy

    return True, steer_scale, steer_alpha, steer_dir, gain_delta_t


# Architectural dimensions (DeepSeek 4.1 / DSpark)
LAYER_HIDDEN = 5120
LAYER_HIDDEN_K128 = LAYER_HIDDEN // 128  # 40
LAYER_HIDDEN_K32 = LAYER_HIDDEN // 32  # 160
LAYER_OAK = 4096  # 8 heads * 512 per grouped wo_a block
LAYER_OAK_K128 = LAYER_OAK // 128  # 32
LAYER_HDIM = 512
LAYER_ROPE_DIM = 64
LAYER_ROPE_HALF = 32
LAYER_HC = 4
LAYER_MIX = 24
LAYER_MIX_STRIDE = 32  # padded to 32 floats for coalesced float4 loads
LAYER_SINKHORN_ITERS = 20

LAYER_SUPPORTED_INTERS = (576, 768, 1152)
LAYER_SUPPORTED_OA = (
    2048,
    3072,
    4096,
    8192,
)  # TP=4 (2048), TP=3 (3072), TP=2 (4096), TP=1 (8192)
LAYER_SUPPORTED_MAX_ROWS = (8, 16, 96)
LAYER_SUPPORTED_MODES = ("full_tail", "ffn_only")
LAYER_MAX_ROWS = 96

LAYER_THREADS = 256
LAYER_WARPS = 8
LAYER_FC2_OUT_TILES = LAYER_HIDDEN // 128  # 40
LAYER_SH_GU_SPLIT_K = 4
LAYER_INTER_SF_ROW_STRIDE = 128
LAYER_WOA_UNEVEN_PARTS = 7  # (5, 5, 5, 5, 4, 4, 4) K128 stages = 32 stages
LAYER_WOA_EVEN_PARTS = 8  # 8 * 4 K128 stages = 32 stages
LAYER_MAX_WOB_KPARTS = 6

# Control word indices inside the 32-word (128 B) control block.
# Words 0..30 are cleared by the final CTA on kernel exit; word 31 (`epoch`) increments by +1.
CTRL_WOA_CURSOR = 0
CTRL_WOB_CURSOR = 1
CTRL_OWNA_CURSOR = 2
CTRL_OWNA_DONE = 3
CTRL_OWNA_READY = 4
CTRL_MIX_CURSOR = 5
CTRL_RS_DONE = 6
CTRL_RS_READY = 7
CTRL_MIX_DONE = 8
CTRL_MIX_READY = 9
CTRL_FC1_ALL_DONE = 10
CTRL_XNORM_DONE = 11
CTRL_P0_CURSOR = 12
CTRL_PHASE0_ARRIVE = 13
CTRL_PHASE0_READY = 14
CTRL_ROUTER_CURSOR = 15
CTRL_ROUTE_TGS_DONE = 16
CTRL_ROUTE_READY = 17
CTRL_NUM_GROUPS = 18
CTRL_FC1_SPLIT_K = 19
CTRL_TOTAL_FC1_TASKS = 20
CTRL_SH_GU_CURSOR = 21
CTRL_SH_GU_TILES_DONE = 22
CTRL_SH_GU_READY = 23
CTRL_SH_DN_CURSOR = 24
CTRL_SH2_ALL_DONE = 25
CTRL_FC1_CURSOR = 26
CTRL_FC2_CURSOR = 27
CTRL_XF_ALL_DONE = 28
CTRL_PN_CURSOR = 29
CTRL_CTA_DONE_COUNT = 30
CTRL_EPOCH = 31
CTRL_WORDS = 32


def resolve_layer_max_rows(m_tokens: int) -> int:
    """Select tiered regime max_rows bucket (8, 16, or 96) for M in 1..96."""
    m = int(m_tokens)
    if m <= 8:
        return 8
    if m <= 16:
        return 16
    if m <= LAYER_MAX_ROWS:
        return 96
    raise ValueError(f"m_tokens={m} exceeds LAYER_MAX_ROWS={LAYER_MAX_ROWS}")


def static_router_min_grid(num_experts: int) -> int:
    """Minimum grid CTA count required for the disjoint static router/Phase-0 partition."""
    return 160 if int(num_experts) == 384 else 120


def default_oa_for_intermediate(intermediate: int) -> int:
    """Return canonical attention-output projection dim OA for TP=2 (1152->4096), TP=3 (768->3072), or TP=4 (576->2048)."""
    inter = int(intermediate)
    if inter == 1152:
        return 4096
    if inter == 768:
        return 3072
    if inter == 576:
        return 2048
    raise ValueError(
        f"intermediate must be in {LAYER_SUPPORTED_INTERS}, got {intermediate}"
    )


def aligned_workspace_layout_oa(inter: int, oa_dim: int) -> int:
    """Align workspace ``oa`` slot sizing for rotated TP=3 (``inter=768``) layers.

    When TP=3 (``inter=768``) rotates unpadded attention heads across layers,
    ``oa=2048`` and ``oa=3072`` layers share one Inductor memory pool (pool0) /
    shared forward workspace without inter-layer memsets. Aligning the oa-sized
    slots to ``max(oa_dim, 3072)`` keeps every self-clearing accumulator and
    atomic counter at identical byte offsets across rotated layers at 0 bytes
    extra workspace VRAM.
    """
    return 3072 if (inter == 768 and oa_dim < 3072) else oa_dim


@functools.lru_cache(maxsize=None)
def _persistent_layer_workspace_layout_cached(
    inter: int,
    mr: int,
    oa_dim: int,
    full_tail: bool,
) -> Mapping[str, Tuple[int, int]]:
    tg_size = 8 if mr == 8 else 16
    max_tgs = 1 if mr <= 16 else (mr + tg_size - 1) // tg_size
    dense_tg_size = 8 if mr == 8 else (16 if mr == 16 else 32)
    max_dense_tgs = 1 if mr <= 16 else (mr + dense_tg_size - 1) // dense_tg_size
    span = 8 if mr == 8 else 16
    max_experts = 384
    max_topk = 6
    max_routes = mr * max_topk
    max_entries = min(max_routes, max_experts + max_routes // span)
    router_n_blocks = max_experts // 16  # 24
    router_max_split_k = 10 if mr <= 16 else 5
    inter_half_tiles = inter // 64
    inter_k128_ceil = (inter + 127) // 128
    if inter == 576:
        max_fc1_partial_slots = 512 if mr == 8 else 1152
    elif inter == 768:
        max_fc1_partial_slots = 640 if mr == 8 else 1152
    else:
        max_fc1_partial_slots = 960 if mr == 8 else 1728
    layout_oa = aligned_workspace_layout_oa(inter, oa_dim)
    oa_blocks = layout_oa // 64
    oa_k128 = layout_oa // 128

    layout: Dict[str, Tuple[int, int]] = {}
    off = 0

    def alloc(name: str, nbytes: int) -> None:
        nonlocal off
        off = align_up(off, 128)
        layout[name] = (off, nbytes)
        off += nbytes

    # -------------------------------------------------------------------------
    # Attention-tail buffers (only non-trivial when full_tail=True)
    # -------------------------------------------------------------------------
    if full_tail:
        alloc("zacc", mr * layout_oa * 4)
        alloc("z_fp8_ptx", mr * oa_k128 * 32 * 4)
        alloc("z_sf_u32", mr * oa_k128 * 4)
        alloc("y_wob_acc", mr * LAYER_HIDDEN * 4)
        alloc("y_wob_local", mr * LAYER_HIDDEN * 2)
        alloc("y_attn", mr * LAYER_HIDDEN * 2)
        alloc("xc", mr * LAYER_HIDDEN * 2)
        alloc("mixp", mr * LAYER_HIDDEN_K32 * LAYER_MIX_STRIDE * 4)
        alloc("rs", mr * 4)
        alloc("y_norm_bf16", mr * LAYER_HIDDEN * 2)
        alloc("woa_arrive", oa_blocks * max_dense_tgs * 4)
        alloc("woa_group_ready", max_dense_tgs * LAYER_MAX_WOB_KPARTS * 4)
        alloc("wob_arrive", (LAYER_HIDDEN // 64) * max_dense_tgs * 4)
        alloc("wob_chunk_done", PUSH_V2_CHUNKS * 4)
        alloc("xa_chunk_done", PUSH_V2_CHUNKS * 4)
    else:
        for name in (
            "zacc",
            "z_fp8_ptx",
            "z_sf_u32",
            "y_wob_acc",
            "y_wob_local",
            "y_attn",
            "xc",
            "mixp",
            "rs",
            "y_norm_bf16",
            "woa_arrive",
            "woa_group_ready",
            "wob_arrive",
            "wob_chunk_done",
            "xa_chunk_done",
        ):
            layout[name] = (0, 0)

    # -------------------------------------------------------------------------
    # FFN buffers (shared between full_tail and ffn_only)
    # -------------------------------------------------------------------------
    alloc("y_fp8_b12x", mr * LAYER_HIDDEN_K128 * 32 * 4)
    alloc("y_fp8_ptx", mr * LAYER_HIDDEN_K128 * 32 * 4)
    alloc("y_sf_u32", mr * LAYER_HIDDEN_K128 * 4)
    alloc(
        "router_partials",
        max_tgs * router_n_blocks * router_max_split_k * tg_size * 16 * 4,
    )
    alloc("router_logits", mr * max_experts * 4)
    alloc("router_arrive", (router_n_blocks * max_tgs + max_tgs + 2) * 4)
    alloc("topk_w", max_routes * 4)
    alloc("ecount", max_experts * 4)
    alloc("table_routes", max_experts * mr * 4)
    alloc("entry_expert", max_entries * 4)
    alloc("entry_chunk", max_entries * 4)
    alloc("entry_fc1_ready", max_entries * 4)
    alloc("fc1_partials", max_fc1_partial_slots * 2 * span * 64 * 4)
    alloc("fc1_tile_arrive", max_entries * inter_half_tiles * 4)
    alloc("expert_nt_done", max_entries * 4)
    alloc("inter_fp8_b12x", max_routes * inter_k128_ceil * 32 * 4)
    alloc("inter_sf", max_routes * LAYER_INTER_SF_ROW_STRIDE)
    alloc(
        "sh_gu_partials",
        max_tgs * inter_half_tiles * LAYER_SH_GU_SPLIT_K * 2 * tg_size * 64 * 4,
    )
    alloc("sh_gu_arrive", max_tgs * inter_half_tiles * 4)
    alloc("sh_inter_fp8_ptx", mr * inter_k128_ceil * 32 * 4)
    alloc("sh_inter_sf", mr * LAYER_INTER_SF_ROW_STRIDE)
    alloc("route_out", max_routes * LAYER_HIDDEN * 2)
    alloc("shared_out", mr * LAYER_HIDDEN * 2)
    alloc("r2_chunk_done", PUSH_V2_CHUNKS * 4)
    alloc("sh2_chunk_done", PUSH_V2_CHUNKS * 4)
    alloc("ysq", mr * PUSH_V2_CHUNKS * 4)
    alloc("ctrl", CTRL_WORDS * 4)

    layout["total"] = (0, align_up(off, 128))
    return MappingProxyType(layout)


def _resolve_layer_layout_args(
    intermediate: int,
    max_rows: int,
    oa: int | None,
    full_tail: bool,
) -> Tuple[int, int, int, bool]:
    inter = int(intermediate)
    mr = int(max_rows)
    if inter not in LAYER_SUPPORTED_INTERS:
        raise ValueError(
            f"intermediate must be in {LAYER_SUPPORTED_INTERS}, got {intermediate}"
        )
    if mr not in LAYER_SUPPORTED_MAX_ROWS:
        raise ValueError(
            f"max_rows must be in {LAYER_SUPPORTED_MAX_ROWS}, got {max_rows}"
        )
    oa_dim = default_oa_for_intermediate(inter) if oa is None else int(oa)
    if oa_dim not in LAYER_SUPPORTED_OA:
        raise ValueError(f"oa must be in {LAYER_SUPPORTED_OA}, got {oa_dim}")
    return inter, mr, oa_dim, bool(full_tail)


def persistent_layer_workspace_layout(
    intermediate: int = 768,
    max_rows: int = 96,
    *,
    oa: int | None = None,
    full_tail: bool = True,
) -> Dict[str, Tuple[int, int]]:
    """Return 128-byte aligned byte offsets and sizes for all persistent-layer workspace buffers."""
    args = _resolve_layer_layout_args(intermediate, max_rows, oa, full_tail)
    return dict(_persistent_layer_workspace_layout_cached(*args))


def resolve_persistent_sm_count(sm_count: int | None) -> int:
    """Resolve persistent megakernel SM count from explicit arg or active CUDA device."""
    if sm_count is None:
        if not torch.cuda.is_available():
            raise ValueError("sm_count is required when no CUDA device is available")
        resolved = int(get_active_sm_count(torch.cuda.current_device()))
    else:
        if isinstance(sm_count, bool):
            raise ValueError(f"sm_count must be an int, got {type(sm_count).__name__}")
        resolved = int(sm_count)
    if resolved <= 0:
        raise ValueError(f"sm_count must be positive, got {resolved}")
    return resolved


def require_persistent_min_compute_sms(
    compiled: Any,
    kind: str,
    *,
    device: torch.device | int | str | None,
    stream: object | None,
    sm_count: int | None = None,
    owner: str | None = None,
) -> int:
    """Enforce active SM co-residency and record ``min_compute_sms`` for persistent megakernels.

    Persistent W4A8 and TrellisMX megakernels launch ``sm_count * ctas_per_sm``
    non-cooperative CTAs with ``min_blocks_per_mp=ctas_per_sm`` and software
    all-CTA spin-wait barriers. Every launched CTA must be simultaneously
    resident on the active SM partition, so launching requires at least
    ``sm_count`` compute SMs.
    """
    meta = (
        compiled.__dict__.get(_COMPILED_META_ATTR)
        if hasattr(compiled, "__dict__")
        else getattr(compiled, _COMPILED_META_ATTR, None)
    )
    if meta is not None and "sm_count" in meta:
        required_sms = resolve_persistent_sm_count(meta["sm_count"])
    elif sm_count is not None:
        required_sms = resolve_persistent_sm_count(sm_count)
    else:
        raise ValueError(
            f"compiled handle for {kind!r} is missing persistent sm_count metadata; "
            "pass sm_count explicitly or compile via the matching compile_* helper"
        )
    require_min_compute_sms(
        required_sms,
        device=device,
        stream=stream,
        owner=owner or kind,
    )
    return required_sms


def persistent_layer_workspace_nbytes(
    intermediate: int = 768,
    max_rows: int = 96,
    *,
    oa: int | None = None,
    full_tail: bool = True,
) -> int:
    """Return total persistent-layer workspace size in bytes (128-byte aligned)."""
    args = _resolve_layer_layout_args(intermediate, max_rows, oa, full_tail)
    return _persistent_layer_workspace_layout_cached(*args)["total"][1]
