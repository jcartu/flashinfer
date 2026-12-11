# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-launch SM120 CuTe-DSL fusion of MoE Top-K routing, exact per-expert
histogram, exclusive prefix-sum offsets, and permuted token/slot scattering.

Collapses 5+ sequential router / topk / zero / histogram / cumsum / scatter
launches into a single 1-CTA (256-thread, 8-warp) SM120 kernel with zero global
atomics, zero caller workspace buffers, zero host syncs, CUDA-Graph safety, and
optional SM120 Programmatic Dependent Launch (PDL) overlap:

  1. Gate activation & Top-K selection per token (1 warp per token, 8 tokens in
     parallel across 8 warps):
       - ``"softmax"``: numerically stable FP32 softmax + optional correction bias.
       - ``"sigmoid"``: FP32 sigmoid + optional correction bias.
       - ``"noaux_tc"``: DeepSeek-V3/V4/V4.1 group-limited sigmoid routing
         (top-2 sum per group across ``n_group`` groups -> top ``topk_group``
         groups -> global ``top_k``) with unbiased weight gather, optional
         renormalization, and ``routed_scaling_factor``.
     All comparisons break ties deterministically in favor of the lowest expert
     (and lowest group) ID.
  2. Exact per-expert token histogram in shared memory (zero global atomics).
  3. Warp-hierarchical exclusive prefix-sum producing ``expert_counts [E]`` and
     ``expert_offsets [E + 1]`` (``expert_offsets[E] == M * top_k``).
  4. Parallel SMEM-cursor scatter producing ``permuted_token_idx [M * top_k]``
     and ``unpermute_idx [M, top_k]`` forming an exact inverse bijection
     (``permuted_token_idx[unpermute_idx[t, k]] == t`` with
     ``expert_offsets[e] <= unpermute_idx[t, k] < expert_offsets[e + 1]``).
     Within a multi-token expert bucket, slot assignment order is atomic-assigned
     while the bijection with ``unpermute_idx`` is always exact.

Supported geometry:
  - ``num_experts in (64, 128, 256, 384)``
  - ``top_k in (2, 4, 6, 8)``
  - ``1 <= num_tokens <= 512`` in one CTA launch (``M == 0`` zeroes counts/offsets directly)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import threading

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Uint32, const_expr
from cutlass.cute.runtime import from_dlpack, make_fake_tensor
import torch

from b12x._lib.compile_plan import load_programs
from b12x._lib.compiler import KernelCompileSpec, run_compiled
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.gating import default_is_supported
from b12x._lib.intrinsics.atomics import atomic_add_shared_i32, red_add_shared_i32
from b12x._lib.intrinsics.math import div_rn_f32, fmax_f32
from b12x._lib.intrinsics.memory import shared_ptr_to_u32
from b12x._lib.intrinsics.reduction import warp_reduce
from b12x._lib.program_cache import (
    register_program_cache,
    retain_program_carriers,
)
from b12x._lib.utils.device import current_cuda_stream

FUSED_ROUTER_PERMUTE_COMPILE_ID = "moe.fused_router_permute"
FUSED_ROUTER_PERMUTE_COMPILE_VERSION = 1
FUSED_ROUTER_THREADS = 256
FUSED_ROUTER_WARPS = 8
MAX_FUSED_TOKENS = 512
SUPPORTED_NUM_EXPERTS = (64, 128, 256, 384)
SUPPORTED_TOP_K = (2, 4, 6, 8)
SUPPORTED_ROUTING_MODES = ("softmax", "sigmoid", "noaux_tc")
_NEG_INF = -3.4028234e38


def _fadd(a, b):
    return a + b


def _fmax(a, b):
    return fmax_f32(a, b)


def validate_router_geometry(
    *,
    num_experts: int,
    top_k: int,
    routing_mode: str,
    n_group: int = 1,
    topk_group: int = 1,
) -> None:
    """Validate static MoE router + permute geometry."""
    if type(num_experts) is not int or num_experts not in SUPPORTED_NUM_EXPERTS:
        raise ValueError(
            f"num_experts must be one of {SUPPORTED_NUM_EXPERTS}, got {num_experts!r}"
        )
    if type(top_k) is not int or top_k not in SUPPORTED_TOP_K:
        raise ValueError(f"top_k must be one of {SUPPORTED_TOP_K}, got {top_k!r}")
    if routing_mode not in SUPPORTED_ROUTING_MODES:
        raise ValueError(
            f"routing_mode must be one of {SUPPORTED_ROUTING_MODES}, got {routing_mode!r}"
        )
    if routing_mode == "noaux_tc":
        if type(n_group) is not int or not (1 <= n_group <= 32):
            raise ValueError(
                f"noaux_tc n_group must be an integer in [1, 32], got {n_group!r}"
            )
        if num_experts % n_group != 0:
            raise ValueError(
                f"num_experts ({num_experts}) must be divisible by n_group ({n_group})"
            )
        if type(topk_group) is not int or not (1 <= topk_group <= n_group):
            raise ValueError(
                f"noaux_tc topk_group must be in [1, {n_group}], got {topk_group!r}"
            )
        group_size = num_experts // n_group
        if topk_group * group_size < top_k:
            raise ValueError(
                f"topk_group * (num_experts // n_group) = {topk_group * group_size} "
                f"must be >= top_k ({top_k})"
            )


class FusedMoERouterPermuteKernel:
    """Single-CTA (256-thread) SM120 CuTe-DSL fused MoE router + histogram + prefix-sum + permute."""

    def __init__(
        self,
        *,
        num_experts: int,
        top_k: int,
        routing_mode: str = "noaux_tc",
        n_group: int = 8,
        topk_group: int = 4,
        renormalize: bool = True,
        has_bias: bool = True,
        logits_bf16: bool = False,
        bias_bf16: bool = False,
        use_pdl: bool = False,
    ):
        eff_n_group = n_group if routing_mode == "noaux_tc" else 1
        eff_topk_group = topk_group if routing_mode == "noaux_tc" else 1
        validate_router_geometry(
            num_experts=num_experts,
            top_k=top_k,
            routing_mode=routing_mode,
            n_group=eff_n_group,
            topk_group=eff_topk_group,
        )
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.routing_mode = str(routing_mode)
        self.n_group = eff_n_group
        self.topk_group = eff_topk_group
        self.group_size = self.num_experts // self.n_group
        self.renormalize = bool(renormalize)
        self.has_bias = bool(has_bias)
        self.logits_bf16 = bool(logits_bf16)
        self.bias_bf16 = bool(bias_bf16) if has_bias else False
        self.use_pdl = bool(use_pdl)

        self.experts_per_lane = self.num_experts // 32
        self.n_chunks = self.num_experts // 32  # 2, 4, 8, or 12

    @cute.jit
    def __call__(
        self,
        router_logits: cute.Tensor,  # [M, E] bf16/f32
        bias: cute.Tensor,  # [E] bf16/f32 (or dummy i32 expert_counts when !has_bias)
        topk_ids: cute.Tensor,  # [M, K] i32
        topk_weights: cute.Tensor,  # [M, K] f32
        expert_counts: cute.Tensor,  # [E] i32
        expert_offsets: cute.Tensor,  # [E + 1] i32
        permuted_token_idx: cute.Tensor,  # [M * K] i32
        unpermute_idx: cute.Tensor,  # [M, K] i32
        routed_scaling_factor: Float32,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            router_logits,
            bias,
            topk_ids,
            topk_weights,
            expert_counts,
            expert_offsets,
            permuted_token_idx,
            unpermute_idx,
            routed_scaling_factor,
            num_tokens,
        ).launch(
            grid=(1, 1, 1),
            block=[FUSED_ROUTER_THREADS, 1, 1],
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def _is_better_total(self, va: Float32, ia: Int32, vb: Float32, ib: Int32):
        """Strict total order on (value, id): valid > invalid, non-NaN > NaN, larger value, lowest ID."""
        a_ok = va == va
        b_ok = vb == vb
        a_nan = va != va
        b_nan = vb != vb
        val_beats = (
            (a_ok & b_nan)
            | (a_ok & b_ok & ((va > vb) | ((va == vb) & (ia < ib))))
            | (a_nan & b_nan & (ia < ib))
        )
        return (ia >= Int32(0)) & ((ib < Int32(0)) | val_beats)

    @cute.jit
    def _warp_argmax_lowest_id(self, val: Float32, idx: Int32, score: Float32):
        """Convergent 32-lane warp argmax with total NaN/tie ordering toward lowest ID."""
        best_v = val
        best_i = idx
        best_s = score
        for sh in cutlass.range_constexpr(5):
            off = 16 >> sh
            pv = Float32(cute.arch.shuffle_sync_bfly(best_v, offset=off))
            pi = Int32(cute.arch.shuffle_sync_bfly(best_i, offset=off))
            ps = Float32(cute.arch.shuffle_sync_bfly(best_s, offset=off))
            take = self._is_better_total(pv, pi, best_v, best_i)
            best_v = Float32(cutlass.select_(take, pv, best_v))
            best_i = Int32(cutlass.select_(take, pi, best_i))
            best_s = Float32(cutlass.select_(take, ps, best_s))
        return best_v, best_i, best_s

    @cute.jit
    def _warp_inclusive_scan_i32(self, val: Int32, lane: Int32) -> Int32:
        """Convergent 32-lane inclusive prefix sum."""
        acc = val
        for step in cutlass.range_constexpr(5):
            off = 1 << step
            prior = Int32(cute.arch.shuffle_sync_up(acc, offset=off))
            if lane >= Int32(off):
                acc = acc + prior
        return acc

    @cute.jit
    def _route_one_token(
        self,
        tok: Int32,
        lane: Int32,
        router_logits: cute.Tensor,
        bias_reg,
        topk_ids: cute.Tensor,
        topk_weights: cute.Tensor,
        s_topk_ids,
        s_counts_addr: Uint32,
        routed_scaling_factor: Float32,
    ):
        scores = cute.make_rmem_tensor((self.experts_per_lane,), Float32)
        choice = cute.make_rmem_tensor((self.experts_per_lane,), Float32)
        if const_expr(self.routing_mode == "softmax"):
            local_max = Float32(_NEG_INF)
            for p in cutlass.range_constexpr(self.experts_per_lane):
                e = Int32(p * 32) + lane
                v = Float32(router_logits[tok, e])
                scores[p] = v
                local_max = fmax_f32(local_max, v)
            row_max = warp_reduce(local_max, _fmax, width=32)
            local_sum = Float32(0.0)
            for p in cutlass.range_constexpr(self.experts_per_lane):
                ev = cute.math.exp(scores[p] - row_max, fastmath=False)
                scores[p] = ev
                local_sum = local_sum + ev
            row_sum = warp_reduce(local_sum, _fadd, width=32)
            inv_row_sum = div_rn_f32(Float32(1.0), row_sum)
            for p in cutlass.range_constexpr(self.experts_per_lane):
                sc = scores[p] * inv_row_sum
                scores[p] = sc
                if const_expr(self.has_bias):
                    choice[p] = sc + bias_reg[p]
                else:
                    choice[p] = sc
        else:
            for p in cutlass.range_constexpr(self.experts_per_lane):
                e = Int32(p * 32) + lane
                v = Float32(router_logits[tok, e])
                sc = div_rn_f32(
                    Float32(1.0),
                    Float32(1.0) + cute.math.exp(-v, fastmath=False),
                )
                scores[p] = sc
                if const_expr(self.has_bias):
                    choice[p] = sc + bias_reg[p]
                else:
                    choice[p] = sc

        avail_mask = Uint32((1 << self.experts_per_lane) - 1)

        if const_expr(self.routing_mode == "noaux_tc"):
            group_scores = cute.make_rmem_tensor((self.n_group,), Float32)
            for g in cutlass.range_constexpr(self.n_group):
                g_lo = Int32(g * self.group_size)
                g_hi = Int32((g + 1) * self.group_size)

                l_v1 = Float32(_NEG_INF)
                l_i1 = Int32(-1)
                for p in cutlass.range_constexpr(self.experts_per_lane):
                    e = Int32(p * 32) + lane
                    in_g = (e >= g_lo) & (e < g_hi)
                    cv = choice[p]
                    better = in_g & self._is_better_total(cv, e, l_v1, l_i1)
                    l_v1 = Float32(cutlass.select_(better, cv, l_v1))
                    l_i1 = Int32(cutlass.select_(better, e, l_i1))
                v1, id1, _ = self._warp_argmax_lowest_id(l_v1, l_i1, Float32(0.0))

                if const_expr(self.group_size >= 2):
                    l_v2 = Float32(_NEG_INF)
                    l_i2 = Int32(-1)
                    for p in cutlass.range_constexpr(self.experts_per_lane):
                        e = Int32(p * 32) + lane
                        in_g = (e >= g_lo) & (e < g_hi) & (e != id1)
                        cv = choice[p]
                        better = in_g & self._is_better_total(cv, e, l_v2, l_i2)
                        l_v2 = Float32(cutlass.select_(better, cv, l_v2))
                        l_i2 = Int32(cutlass.select_(better, e, l_i2))
                    v2, _, _ = self._warp_argmax_lowest_id(l_v2, l_i2, Float32(0.0))
                    group_scores[g] = v1 + v2
                else:
                    group_scores[g] = v1

            selected_groups = Uint32(0)
            for _ in cutlass.range_constexpr(self.topk_group):
                bg_val = Float32(_NEG_INF)
                bg_id = Int32(-1)
                for g in cutlass.range_constexpr(self.n_group):
                    g_bit = Uint32(1) << Uint32(g)
                    not_picked = (selected_groups & g_bit) == Uint32(0)
                    gs = group_scores[g]
                    take_g = not_picked & self._is_better_total(
                        gs, Int32(g), bg_val, bg_id
                    )
                    bg_val = Float32(cutlass.select_(take_g, gs, bg_val))
                    bg_id = Int32(cutlass.select_(take_g, Int32(g), bg_id))
                selected_groups = selected_groups | (Uint32(1) << Uint32(bg_id))

            for p in cutlass.range_constexpr(self.experts_per_lane):
                e = Int32(p * 32) + lane
                g_of_e = e // Int32(self.group_size)
                g_bit = Uint32(1) << Uint32(g_of_e)
                if (selected_groups & g_bit) == Uint32(0):
                    avail_mask = avail_mask & (
                        Uint32(0xFFFFFFFF) ^ (Uint32(1) << Uint32(p))
                    )

        sel_id = Int32(-1)
        sel_sc = Float32(0.0)
        for slot in cutlass.range_constexpr(self.top_k):
            l_val = Float32(_NEG_INF)
            l_id = Int32(-1)
            l_sc = Float32(0.0)
            for p in cutlass.range_constexpr(self.experts_per_lane):
                p_bit = Uint32(1) << Uint32(p)
                is_avail = (avail_mask & p_bit) != Uint32(0)
                e = Int32(p * 32) + lane
                cv = choice[p]
                sc = scores[p]
                take = is_avail & self._is_better_total(cv, e, l_val, l_id)
                l_val = Float32(cutlass.select_(take, cv, l_val))
                l_id = Int32(cutlass.select_(take, e, l_id))
                l_sc = Float32(cutlass.select_(take, sc, l_sc))

            _, win_id, win_sc = self._warp_argmax_lowest_id(l_val, l_id, l_sc)
            if lane == Int32(slot):
                sel_id = win_id
                sel_sc = win_sc
            for p in cutlass.range_constexpr(self.experts_per_lane):
                e = Int32(p * 32) + lane
                if e == win_id:
                    avail_mask = avail_mask & (
                        Uint32(0xFFFFFFFF) ^ (Uint32(1) << Uint32(p))
                    )

        if const_expr(self.renormalize):
            sum_sc = Float32(0.0)
            for s in cutlass.range_constexpr(self.top_k):
                sum_sc = sum_sc + Float32(cute.arch.shuffle_sync(sel_sc, offset=s))
            weight_val = (
                div_rn_f32(sel_sc, sum_sc + Float32(1e-20)) * routed_scaling_factor
            )
        else:
            weight_val = sel_sc * routed_scaling_factor

        if lane < Int32(self.top_k):
            topk_ids[tok, lane] = sel_id
            topk_weights[tok, lane] = weight_val
            s_topk_ids[tok * Int32(self.top_k) + lane] = sel_id
            red_add_shared_i32(s_counts_addr + sel_id * Int32(4), Int32(1))

    @cute.kernel
    def kernel(
        self,
        router_logits: cute.Tensor,
        bias: cute.Tensor,
        topk_ids: cute.Tensor,
        topk_weights: cute.Tensor,
        expert_counts: cute.Tensor,
        expert_offsets: cute.Tensor,
        permuted_token_idx: cute.Tensor,
        unpermute_idx: cute.Tensor,
        routed_scaling_factor: Float32,
        num_tokens: Int32,
    ):
        tid = Int32(cute.arch.thread_idx()[0])
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        smem = cutlass.memory.SmemAllocator()
        s_topk_ids = smem.allocate_tensor(
            Int32,
            cute.make_layout(MAX_FUSED_TOKENS * self.top_k),
            byte_alignment=16,
        )
        s_counts = smem.allocate_tensor(
            Int32, cute.make_layout(self.num_experts), byte_alignment=16
        )
        s_cursors = smem.allocate_tensor(
            Int32, cute.make_layout(self.num_experts), byte_alignment=16
        )
        s_warp_sums = smem.allocate_tensor(
            Int32, cute.make_layout(16), byte_alignment=16
        )

        s_counts_addr = shared_ptr_to_u32(s_counts.iterator)
        s_cursors_addr = shared_ptr_to_u32(s_cursors.iterator)

        # Zero shared histogram (safe before PDL wait: purely CTA-local SMEM).
        if tid < Int32(self.num_experts):
            s_counts[tid] = Int32(0)
        if const_expr(self.num_experts > FUSED_ROUTER_THREADS):
            idx_hi = tid + Int32(FUSED_ROUTER_THREADS)
            if idx_hi < Int32(self.num_experts):
                s_counts[idx_hi] = Int32(0)
        cute.arch.sync_threads()

        # Under PDL, wait for prior router GEMM stores before any dynamic global read/store.
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        # Preload correction bias into registers once per thread (reused across all tokens).
        bias_reg = cute.make_rmem_tensor((self.experts_per_lane,), Float32)
        if const_expr(self.has_bias):
            for p_b in cutlass.range_constexpr(self.experts_per_lane):
                bias_e = Int32(p_b * 32) + lane
                bias_reg[p_b] = Float32(bias[bias_e])

        # ------------------------------------------------------------------
        # Stage 1: Warp-parallel per-token gate activation, Top-K & SMEM hist
        # ------------------------------------------------------------------
        tok = warp
        while tok < num_tokens:
            self._route_one_token(
                tok,
                lane,
                router_logits,
                bias_reg,
                topk_ids,
                topk_weights,
                s_topk_ids,
                s_counts_addr,
                routed_scaling_factor,
            )
            tok = tok + Int32(FUSED_ROUTER_WARPS)

        cute.arch.sync_threads()

        # ------------------------------------------------------------------
        # Stage 2: Exact warp-hierarchical exclusive prefix-sum (E <= 384)
        # ------------------------------------------------------------------
        c0 = Int32(0)
        if tid < Int32(self.num_experts):
            c0 = s_counts[tid]
        scan0 = self._warp_inclusive_scan_i32(c0, lane)
        excl0 = scan0 - c0
        if lane == Int32(31) and warp < Int32(self.n_chunks):
            s_warp_sums[warp] = scan0

        c1 = Int32(0)
        excl1 = Int32(0)
        if const_expr(self.num_experts > FUSED_ROUTER_THREADS):
            idx1 = tid + Int32(FUSED_ROUTER_THREADS)
            if idx1 < Int32(self.num_experts):
                c1 = s_counts[idx1]
            scan1 = self._warp_inclusive_scan_i32(c1, lane)
            excl1 = scan1 - c1
            if lane == Int32(31) and (warp + Int32(8)) < Int32(self.n_chunks):
                s_warp_sums[warp + Int32(8)] = scan1

        cute.arch.sync_threads()

        if warp == Int32(0):
            ws = Int32(0)
            if lane < Int32(self.n_chunks):
                ws = s_warp_sums[lane]
            wscan = self._warp_inclusive_scan_i32(ws, lane)
            if lane < Int32(self.n_chunks):
                s_warp_sums[lane] = wscan - ws
            if lane == Int32(self.n_chunks - 1):
                expert_offsets[self.num_experts] = wscan

        cute.arch.sync_threads()

        if tid < Int32(self.num_experts):
            off0 = excl0 + s_warp_sums[warp]
            s_cursors[tid] = off0
            expert_counts[tid] = c0
            expert_offsets[tid] = off0
        if const_expr(self.num_experts > FUSED_ROUTER_THREADS):
            idx1 = tid + Int32(FUSED_ROUTER_THREADS)
            if idx1 < Int32(self.num_experts):
                off1 = excl1 + s_warp_sums[warp + Int32(8)]
                s_cursors[idx1] = off1
                expert_counts[idx1] = c1
                expert_offsets[idx1] = off1

        cute.arch.sync_threads()

        # ------------------------------------------------------------------
        # Stage 3: Parallel SMEM-cursor scatter for permuted & unpermute idx
        # ------------------------------------------------------------------
        total_assignments = num_tokens * Int32(self.top_k)
        flat = tid
        while flat < total_assignments:
            t_idx = flat // Int32(self.top_k)
            k_slot = flat - t_idx * Int32(self.top_k)
            e_id = s_topk_ids[flat]
            pos = atomic_add_shared_i32(s_cursors_addr + e_id * Int32(4), Int32(1))
            permuted_token_idx[pos] = t_idx
            unpermute_idx[t_idx, k_slot] = pos
            flat = flat + Int32(FUSED_ROUTER_THREADS)

        cute.arch.sync_threads()

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


@dataclass(frozen=True, kw_only=True)
class FusedRouterPermuteKey:
    device_ordinal: int
    num_experts: int
    top_k: int
    routing_mode: str
    n_group: int
    topk_group: int
    renormalize: bool
    has_bias: bool
    logits_bf16: bool
    bias_bf16: bool
    use_pdl: bool


_PROGRAM_CACHE: dict[FusedRouterPermuteKey, object] = {}
_PROGRAM_CACHE_LOCK = threading.Lock()
register_program_cache(_PROGRAM_CACHE, lock=_PROGRAM_CACHE_LOCK)


def clear_caches() -> None:
    """Clear compiled fused MoE router + permute programs."""
    with _PROGRAM_CACHE_LOCK:
        _PROGRAM_CACHE.clear()


def is_supported(device: torch.device | str | None = None) -> bool:
    """Return True when the target device supports SM120/SM121 b12x kernels."""
    return default_is_supported(device=device)


def fused_router_permute_operands(
    *, logits_bf16: bool, has_bias: bool, bias_bf16: bool
) -> tuple[tuple[str, int, object, int], ...]:
    """Canonical 8-tensor operand table for ``FusedMoERouterPermuteKernel``."""
    logits_dtype = cutlass.BFloat16 if logits_bf16 else cutlass.Float32
    logits_align = 2 if logits_bf16 else 4
    if has_bias:
        bias_dtype = cutlass.BFloat16 if bias_bf16 else cutlass.Float32
        bias_align = 2 if bias_bf16 else 4
    else:
        bias_dtype = cutlass.Int32
        bias_align = 4
    return (
        ("router_logits", 2, logits_dtype, logits_align),
        ("bias", 1, bias_dtype, bias_align),
        ("topk_ids", 2, cutlass.Int32, 4),
        ("topk_weights", 2, cutlass.Float32, 4),
        ("expert_counts", 1, cutlass.Int32, 4),
        ("expert_offsets", 1, cutlass.Int32, 4),
        ("permuted_token_idx", 1, cutlass.Int32, 4),
        ("unpermute_idx", 2, cutlass.Int32, 4),
    )


def compile_fused_router_permute(
    *,
    num_experts: int,
    top_k: int,
    routing_mode: str = "noaux_tc",
    n_group: int = 8,
    topk_group: int = 4,
    renormalize: bool = True,
    has_bias: bool = True,
    logits_bf16: bool = False,
    bias_bf16: bool = False,
    use_pdl: bool = False,
    device: torch.device | str | int | None = None,
    stream: cuda.CUstream | None = None,
):
    """Compile and cache ``FusedMoERouterPermuteKernel`` for a static router configuration."""
    eff_n_group = n_group if routing_mode == "noaux_tc" else 1
    eff_topk_group = topk_group if routing_mode == "noaux_tc" else 1
    validate_router_geometry(
        num_experts=num_experts,
        top_k=top_k,
        routing_mode=routing_mode,
        n_group=eff_n_group,
        topk_group=eff_topk_group,
    )
    if isinstance(device, bool):
        raise ValueError(
            f"CUDA device must be torch.device, str, or int, got {device!r}"
        )
    if device is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    elif type(device) is int:
        dev = torch.device("cuda", device)
    else:
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
    if dev.type != "cuda":
        raise ValueError(f"CUDA device required for compilation, got {dev!r}")

    eff_bias_bf16 = bool(bias_bf16) if has_bias else False
    key = FusedRouterPermuteKey(
        device_ordinal=int(dev.index),
        num_experts=int(num_experts),
        top_k=int(top_k),
        routing_mode=str(routing_mode),
        n_group=eff_n_group,
        topk_group=eff_topk_group,
        renormalize=bool(renormalize),
        has_bias=bool(has_bias),
        logits_bf16=bool(logits_bf16),
        bias_bf16=eff_bias_bf16,
        use_pdl=bool(use_pdl),
    )
    with _PROGRAM_CACHE_LOCK:
        cached = _PROGRAM_CACHE.get(key)
    if cached is not None:
        retain_program_carriers(cached)
        return cached

    with torch.cuda.device(dev):
        capturing = torch.cuda.is_current_stream_capturing()
        if not capturing and stream is not None:
            res, status = cuda.cuStreamIsCapturing(stream)
            if (
                res != cuda.CUresult.CUDA_SUCCESS
                or status != cuda.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_NONE
            ):
                capturing = True
        if capturing:
            raise RuntimeError(
                "fused_router_permute encountered a compile cache miss during CUDA Graph "
                "capture; pre-compile via compile_fused_router_permute(...) before capturing"
            )
        cu_stream = current_cuda_stream() if stream is None else stream
        fake_args = tuple(
            make_fake_tensor(
                dtype,
                tuple(cute.sym_int(32) for _ in range(rank)),
                tuple(cute.sym_int(64) for _ in range(rank - 1)) + (1,),
                assumed_align=align,
            )
            for _, rank, dtype, align in fused_router_permute_operands(
                logits_bf16=bool(logits_bf16),
                has_bias=bool(has_bias),
                bias_bf16=eff_bias_bf16,
            )
        )
        program = b12x_compile(
            FusedMoERouterPermuteKernel(
                num_experts=num_experts,
                top_k=top_k,
                routing_mode=routing_mode,
                n_group=eff_n_group,
                topk_group=eff_topk_group,
                renormalize=renormalize,
                has_bias=has_bias,
                logits_bf16=logits_bf16,
                bias_bf16=eff_bias_bf16,
                use_pdl=use_pdl,
            ),
            *fake_args,
            Float32(1.0),
            Int32(1),
            cu_stream,
            compile_spec=KernelCompileSpec.from_key(
                FUSED_ROUTER_PERMUTE_COMPILE_ID,
                FUSED_ROUTER_PERMUTE_COMPILE_VERSION,
                (
                    num_experts,
                    top_k,
                    routing_mode,
                    eff_n_group,
                    eff_topk_group,
                    bool(renormalize),
                    bool(has_bias),
                    bool(logits_bf16),
                    eff_bias_bf16,
                    bool(use_pdl),
                ),
            ),
        )
        load_programs(program)

    with _PROGRAM_CACHE_LOCK:
        _PROGRAM_CACHE[key] = program
    retain_program_carriers(program)
    return program


def _check_tensor_layout(
    name: str,
    tensor: torch.Tensor,
    *,
    device: torch.device,
    rank: int,
    dtypes: tuple[torch.dtype, ...],
) -> None:
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if tensor.dtype not in dtypes:
        raise ValueError(f"{name} must have dtype in {dtypes}, got {tensor.dtype}")
    if tensor.ndim != rank:
        raise ValueError(
            f"{name} must have rank {rank}, got shape {tuple(tensor.shape)}"
        )
    if any(size >= 2**31 for size in tensor.shape):
        raise ValueError(f"{name} shape {tuple(tensor.shape)} exceeds Int32 domain")
    if tensor.numel() == 0:
        return
    if tensor.stride(-1) != 1:
        raise ValueError(
            f"{name} must have unit inner stride, got stride {tensor.stride()}"
        )
    align = tensor.element_size()
    if tensor.data_ptr() % align != 0:
        raise ValueError(f"{name} base pointer must be {align}-byte aligned")
    span = 1
    for size, stride in sorted(zip(tensor.shape, tensor.stride()), key=lambda x: x[1]):
        if size > 1:
            if stride < span:
                raise ValueError(f"{name} must have nonoverlapping positive strides")
            span += (size - 1) * stride


def _tensor_byte_span(t: torch.Tensor) -> tuple[int, int] | None:
    if t.numel() == 0:
        return None
    start = t.data_ptr()
    end = start + t.element_size()
    for dim, stride in zip(t.shape, t.stride(), strict=True):
        if dim > 1:
            end += (dim - 1) * stride * t.element_size()
    return (start, end)


def _spans_overlap(a: tuple[int, int] | None, b: tuple[int, int] | None) -> bool:
    if a is None or b is None:
        return False
    return a[0] < b[1] and b[0] < a[1]


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.numel() == 0 or b.numel() == 0:
        return False
    if not _spans_overlap(_tensor_byte_span(a), _tensor_byte_span(b)):
        return False
    # Exact disjointness check for 2D column slices sharing one row stride (e.g. buf[:, :K] vs buf[:, K:]).
    if (
        a.ndim == 2
        and b.ndim == 2
        and a.shape[0] == b.shape[0]
        and a.stride(1) == 1
        and b.stride(1) == 1
    ):
        rs_a = a.stride(0) * a.element_size()
        rs_b = b.stride(0) * b.element_size()
        if rs_a == rs_b and rs_a > 0:
            rb_a = a.shape[1] * a.element_size()
            rb_b = b.shape[1] * b.element_size()
            if rb_a <= rs_a and rb_b <= rs_a:
                mod_diff = (b.data_ptr() - a.data_ptr()) % rs_a
                if rb_a <= mod_diff and mod_diff + rb_b <= rs_a:
                    return False
    return True


def _check_no_aliasing(
    *,
    router_logits: torch.Tensor,
    e_score_correction_bias: torch.Tensor | None,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    expert_counts: torch.Tensor,
    expert_offsets: torch.Tensor,
    permuted_token_idx: torch.Tensor,
    unpermute_idx: torch.Tensor,
) -> None:
    """Forbid any overlap between outputs and inputs or between distinct outputs."""
    inputs: list[tuple[str, torch.Tensor]] = [("router_logits", router_logits)]
    if e_score_correction_bias is not None:
        inputs.append(("e_score_correction_bias", e_score_correction_bias))
    outputs: tuple[tuple[str, torch.Tensor], ...] = (
        ("topk_ids", topk_ids),
        ("topk_weights", topk_weights),
        ("expert_counts", expert_counts),
        ("expert_offsets", expert_offsets),
        ("permuted_token_idx", permuted_token_idx),
        ("unpermute_idx", unpermute_idx),
    )
    for out_name, out_t in outputs:
        for in_name, in_t in inputs:
            if _tensors_overlap(out_t, in_t):
                raise ValueError(f"Output {out_name} must not overlap input {in_name}")
    for i in range(len(outputs)):
        for j in range(i + 1, len(outputs)):
            if _tensors_overlap(outputs[i][1], outputs[j][1]):
                raise ValueError(
                    f"Outputs {outputs[i][0]} and {outputs[j][0]} must not overlap"
                )


def fused_router_permute(
    *,
    router_logits: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    expert_counts: torch.Tensor,
    expert_offsets: torch.Tensor,
    permuted_token_idx: torch.Tensor,
    unpermute_idx: torch.Tensor,
    top_k: int,
    routing_mode: str = "noaux_tc",
    n_group: int = 8,
    topk_group: int = 4,
    renormalize: bool = True,
    routed_scaling_factor: float = 1.0,
    e_score_correction_bias: torch.Tensor | None = None,
    use_pdl: bool = False,
) -> None:
    """Execute single-launch fused MoE router + histogram + prefix-sum + permute scatter.

    Preconditions:
      - Capture-safe for CUDA Graphs once pre-compiled via
        ``compile_fused_router_permute(...)`` (zero allocations, zero host syncs,
        capture-time cache misses fail closed).
      - ``0 <= router_logits.shape[0] <= 512``.
      - All output buffers must be pairwise disjoint and disjoint from inputs.
      - Within a multi-token expert bucket, slot assignment order in
        ``permuted_token_idx`` is atomic-assigned while preserving an exact
        bijection with ``unpermute_idx``.
    """
    if router_logits.ndim != 2:
        raise ValueError(
            f"router_logits must be rank-2 [M, E], got shape {tuple(router_logits.shape)}"
        )
    num_tokens, num_experts = int(router_logits.shape[0]), int(router_logits.shape[1])
    if num_tokens > MAX_FUSED_TOKENS:
        raise ValueError(
            f"num_tokens ({num_tokens}) exceeds MAX_FUSED_TOKENS ({MAX_FUSED_TOKENS})"
        )

    eff_n_group = n_group if routing_mode == "noaux_tc" else 1
    eff_topk_group = topk_group if routing_mode == "noaux_tc" else 1
    validate_router_geometry(
        num_experts=num_experts,
        top_k=top_k,
        routing_mode=routing_mode,
        n_group=eff_n_group,
        topk_group=eff_topk_group,
    )
    if (
        not math.isfinite(routed_scaling_factor)
        or abs(float(routed_scaling_factor)) > 3.4028234663852886e38
    ):
        raise ValueError(
            f"routed_scaling_factor must be finite in FP32, got {routed_scaling_factor!r}"
        )

    if topk_ids.shape != (num_tokens, top_k):
        raise ValueError(
            f"topk_ids shape {tuple(topk_ids.shape)} does not match ({num_tokens}, {top_k})"
        )
    if topk_weights.shape != (num_tokens, top_k):
        raise ValueError(
            f"topk_weights shape {tuple(topk_weights.shape)} does not match ({num_tokens}, {top_k})"
        )
    if expert_counts.shape != (num_experts,):
        raise ValueError(
            f"expert_counts shape {tuple(expert_counts.shape)} does not match ({num_experts},)"
        )
    if expert_offsets.shape != (num_experts + 1,):
        raise ValueError(
            f"expert_offsets shape {tuple(expert_offsets.shape)} does not match ({num_experts + 1},)"
        )
    if permuted_token_idx.shape != (num_tokens * top_k,):
        raise ValueError(
            f"permuted_token_idx shape {tuple(permuted_token_idx.shape)} does not match ({num_tokens * top_k},)"
        )
    if unpermute_idx.shape != (num_tokens, top_k):
        raise ValueError(
            f"unpermute_idx shape {tuple(unpermute_idx.shape)} does not match ({num_tokens}, {top_k})"
        )
    has_bias = e_score_correction_bias is not None
    if has_bias:
        assert e_score_correction_bias is not None
        if e_score_correction_bias.shape != (num_experts,):
            raise ValueError(
                f"e_score_correction_bias shape {tuple(e_score_correction_bias.shape)} "
                f"does not match ({num_experts},)"
            )

    device = router_logits.device
    if device.type != "cuda":
        raise ValueError(f"CUDA device required, got {device!r}")

    _check_tensor_layout(
        "router_logits",
        router_logits,
        device=device,
        rank=2,
        dtypes=(torch.bfloat16, torch.float32),
    )
    if has_bias:
        assert e_score_correction_bias is not None
        _check_tensor_layout(
            "e_score_correction_bias",
            e_score_correction_bias,
            device=device,
            rank=1,
            dtypes=(torch.bfloat16, torch.float32),
        )
    _check_tensor_layout(
        "topk_ids", topk_ids, device=device, rank=2, dtypes=(torch.int32,)
    )
    _check_tensor_layout(
        "topk_weights", topk_weights, device=device, rank=2, dtypes=(torch.float32,)
    )
    _check_tensor_layout(
        "expert_counts", expert_counts, device=device, rank=1, dtypes=(torch.int32,)
    )
    _check_tensor_layout(
        "expert_offsets", expert_offsets, device=device, rank=1, dtypes=(torch.int32,)
    )
    _check_tensor_layout(
        "permuted_token_idx",
        permuted_token_idx,
        device=device,
        rank=1,
        dtypes=(torch.int32,),
    )
    _check_tensor_layout(
        "unpermute_idx", unpermute_idx, device=device, rank=2, dtypes=(torch.int32,)
    )
    _check_no_aliasing(
        router_logits=router_logits,
        e_score_correction_bias=e_score_correction_bias,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        expert_counts=expert_counts,
        expert_offsets=expert_offsets,
        permuted_token_idx=permuted_token_idx,
        unpermute_idx=unpermute_idx,
    )

    if num_tokens == 0:
        expert_counts.zero_()
        expert_offsets.zero_()
        return

    logits_bf16 = router_logits.dtype == torch.bfloat16
    bias_bf16 = (
        e_score_correction_bias.dtype == torch.bfloat16
        if e_score_correction_bias is not None
        else False
    )

    program = compile_fused_router_permute(
        num_experts=num_experts,
        top_k=top_k,
        routing_mode=routing_mode,
        n_group=eff_n_group,
        topk_group=eff_topk_group,
        renormalize=renormalize,
        has_bias=has_bias,
        logits_bf16=logits_bf16,
        bias_bf16=bias_bf16,
        use_pdl=use_pdl,
        device=device,
    )

    tensors = {
        "router_logits": router_logits,
        "bias": e_score_correction_bias if has_bias else expert_counts,
        "topk_ids": topk_ids,
        "topk_weights": topk_weights,
        "expert_counts": expert_counts,
        "expert_offsets": expert_offsets,
        "permuted_token_idx": permuted_token_idx,
        "unpermute_idx": unpermute_idx,
    }
    ops = fused_router_permute_operands(
        logits_bf16=logits_bf16,
        has_bias=has_bias,
        bias_bf16=bias_bf16,
    )
    dl_args = []
    for name, _, dtype, align in ops:
        t = tensors[name]
        converted = from_dlpack(t, assumed_align=align)
        converted.element_type = dtype
        dl_args.append(converted.mark_layout_dynamic(leading_dim=t.ndim - 1))

    with torch.cuda.device(device):
        run_compiled(
            program,
            (
                *dl_args,
                Float32(routed_scaling_factor),
                Int32(num_tokens),
                current_cuda_stream(),
            ),
        )


# ---------------------------------------------------------------------------
# Pure-PyTorch exact reference (CPU & GPU)
# ---------------------------------------------------------------------------


def _stable_topk_lowest_id(
    values: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic row-wise top-k: non-NaN > NaN, larger value, lowest column index."""
    f32 = values.float().contiguous()
    f32 = torch.where(f32 == 0.0, torch.zeros_like(f32), f32)
    bits = f32.view(torch.int32).to(torch.int64)
    sign_mask = torch.where(
        bits < 0, torch.full_like(bits, 0x7FFFFFFF), torch.zeros_like(bits)
    )
    ordered = bits ^ sign_mask
    ordered = torch.where(
        torch.isnan(f32), torch.full_like(ordered, -(1 << 33)), ordered
    )
    _, sorted_idx = torch.sort(ordered, dim=-1, descending=True, stable=True)
    top_idx = sorted_idx[..., :k]
    top_vals = f32.gather(-1, top_idx)
    return top_vals, top_idx


def fused_router_permute_reference(
    *,
    router_logits: torch.Tensor,
    top_k: int,
    routing_mode: str = "noaux_tc",
    n_group: int = 8,
    topk_group: int = 4,
    renormalize: bool = True,
    routed_scaling_factor: float = 1.0,
    e_score_correction_bias: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Exact reference returning ``(topk_ids, topk_weights, expert_counts, expert_offsets, permuted_token_idx, unpermute_idx)``."""
    num_tokens, num_experts = int(router_logits.shape[0]), int(router_logits.shape[1])
    device = router_logits.device
    eff_n_group = n_group if routing_mode == "noaux_tc" else 1
    eff_topk_group = topk_group if routing_mode == "noaux_tc" else 1
    validate_router_geometry(
        num_experts=num_experts,
        top_k=top_k,
        routing_mode=routing_mode,
        n_group=eff_n_group,
        topk_group=eff_topk_group,
    )

    if num_tokens == 0:
        return (
            torch.empty((0, top_k), dtype=torch.int32, device=device),
            torch.empty((0, top_k), dtype=torch.float32, device=device),
            torch.zeros((num_experts,), dtype=torch.int32, device=device),
            torch.zeros((num_experts + 1,), dtype=torch.int32, device=device),
            torch.empty((0,), dtype=torch.int32, device=device),
            torch.empty((0, top_k), dtype=torch.int32, device=device),
        )

    logits_f32 = router_logits.float()
    if routing_mode == "softmax":
        scores = torch.softmax(logits_f32, dim=-1)
    else:
        scores = torch.sigmoid(logits_f32)

    choice = (
        scores + e_score_correction_bias.float().unsqueeze(0)
        if e_score_correction_bias is not None
        else scores
    )

    if routing_mode == "noaux_tc":
        group_size = num_experts // eff_n_group
        grouped = choice.view(num_tokens, eff_n_group, group_size)
        if group_size >= 2:
            top2_vals, _ = _stable_topk_lowest_id(grouped, 2)
            group_scores = top2_vals.sum(dim=-1)
        else:
            group_scores = grouped.squeeze(-1)
        _, top_groups = _stable_topk_lowest_id(group_scores, eff_topk_group)
        top_groups_sorted = torch.sort(top_groups, dim=-1).values
        offsets_in_g = torch.arange(group_size, dtype=torch.int64, device=device)
        eligible_ids = (
            top_groups_sorted.unsqueeze(-1) * group_size + offsets_in_g
        ).reshape(num_tokens, eff_topk_group * group_size)
        eligible_choice = choice.gather(1, eligible_ids)
        _, local_topk = _stable_topk_lowest_id(eligible_choice, top_k)
        topk_idx = eligible_ids.gather(1, local_topk)
    else:
        _, topk_idx = _stable_topk_lowest_id(choice, top_k)
    topk_scores = scores.gather(1, topk_idx)
    if renormalize:
        denom = topk_scores.sum(dim=-1, keepdim=True) + 1e-20
        topk_weights = (topk_scores / denom) * float(routed_scaling_factor)
    else:
        topk_weights = topk_scores * float(routed_scaling_factor)

    topk_ids = topk_idx.to(torch.int32).contiguous()
    topk_weights = topk_weights.to(torch.float32).contiguous()

    flat_ids = topk_ids.reshape(-1)
    expert_counts = torch.bincount(flat_ids.long(), minlength=num_experts).to(
        torch.int32
    )
    expert_offsets = torch.zeros((num_experts + 1,), dtype=torch.int32, device=device)
    torch.cumsum(expert_counts, dim=0, out=expert_offsets[1:])

    # Stable sort by expert ID gives canonical permuted order and inverse unpermute_idx.
    order = torch.argsort(flat_ids, stable=True)
    permuted_token_idx = torch.div(order, top_k, rounding_mode="floor").to(torch.int32)
    unpermute_flat = torch.empty_like(permuted_token_idx)
    unpermute_flat[order] = torch.arange(
        num_tokens * top_k, dtype=torch.int32, device=device
    )
    unpermute_idx = unpermute_flat.view(num_tokens, top_k).contiguous()
    return (
        topk_ids,
        topk_weights,
        expert_counts,
        expert_offsets,
        permuted_token_idx,
        unpermute_idx,
    )


__all__ = [
    "FUSED_ROUTER_PERMUTE_COMPILE_ID",
    "FUSED_ROUTER_PERMUTE_COMPILE_VERSION",
    "FUSED_ROUTER_THREADS",
    "FUSED_ROUTER_WARPS",
    "FusedMoERouterPermuteKernel",
    "MAX_FUSED_TOKENS",
    "SUPPORTED_NUM_EXPERTS",
    "SUPPORTED_ROUTING_MODES",
    "SUPPORTED_TOP_K",
    "clear_caches",
    "compile_fused_router_permute",
    "fused_router_permute",
    "fused_router_permute_operands",
    "fused_router_permute_reference",
    "is_supported",
    "validate_router_geometry",
]
