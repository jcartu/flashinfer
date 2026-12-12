# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Experimental SM120/SM121 Q/K RMSNorm, NeoX RoPE and paged NVFP4 append.

Import this module explicitly to opt in. The caller owns the output and cache
buffers. Warm the specialization before capture and retain the buffers and
program until all replays have drained. No device metadata is read on the host.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from functools import cache
import math
import operator
import os
from threading import Lock
from weakref import WeakValueDictionary

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint8, Uint32, const_expr
from cutlass.cute.runtime import make_fake_stream

from b12x._lib.compile_plan import (
    compile_only_launches_enabled,
    load_programs,
    planning,
    retain_program_carriers,
)
from b12x._lib.compiler import KernelCompileSpec, compile as compile_cute, run_compiled
from b12x._lib.gating import default_is_supported
from b12x._lib.intrinsics.conversion import (
    cvt_f32_to_e4m3,
    cvt_fp32x2_to_e2m1x2,
    f16x2_to_f32x2,
    fp8_e4m3_to_f32,
    pack_f32x2_to_bf16x2,
    pack_f32x2_to_f16x2,
)
from b12x._lib.intrinsics.math import div_rn_f32, fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    ld_global_f32,
    ld_global_u32,
    ld_global_u64,
    ld_global_v2_u32,
    ld_global_v4_u32,
    st_global_u8,
    st_global_u16,
    st_global_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.reduction import warp_reduce
from b12x._lib.program_cache import register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pdl import parse_pdl_env, sm120_consumer_pdl_enabled
from b12x._lib.utils.pointers import make_ptr

_WARPS = 4
_ID = "attention.fused_qk_norm_rope_nvfp4_kv_write"


def _check_geometry(hq, hk, d, p):
    if type(hq) is not int or type(hk) is not int or hk <= 0 or hq <= 0 or hq % hk:
        raise ValueError("num_q_heads must be a positive multiple of num_kv_heads")
    if hq + 2 * hk > 65535 * _WARPS:
        raise ValueError("head count exceeds the grid Y limit")
    if type(d) is not int or d not in (64, 128, 256):
        raise ValueError("head_dim must be 64, 128 or 256")
    if type(p) is not int or p not in (16, 64):
        raise ValueError("page_size must be 16 or 64")


@dataclass(frozen=True)
class _Config:
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    page_size: int
    bf16: bool
    fp32_weights: bool
    positions_i64: bool
    mapping: str
    grouped_scales: bool
    use_pdl: bool

    def __post_init__(self):
        if self.mapping not in ("slots", "table", "indexed_table"):
            raise ValueError("mapping must be slots, table or indexed_table")
        if type(self.grouped_scales) is not bool or type(self.use_pdl) is not bool:
            raise TypeError("grouped_scales and resolved use_pdl must be bool")

    def compile_spec(self):
        return KernelCompileSpec.from_fields(_ID, 1, *vars(self).items())


class FusedQkNormRopeNvfp4KvWriteKernel:
    """One warp per Q, K or V head. Four warps share one rotary table row."""

    def __init__(self, config: _Config):
        self.cfg = config
        self.width = config.head_dim // 32
        self.heads = config.num_q_heads + 2 * config.num_kv_heads

    @cute.jit
    def __call__(
        self,
        inputs: tuple,
        metadata: tuple,
        outputs: tuple,
        strides: tuple,
        limits: tuple,
        eps: Float32,
        m: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(inputs, metadata, outputs, strides, limits, eps).launch(
            grid=(m, (self.heads + _WARPS - 1) // _WARPS, 1),
            block=(_WARPS * 32, 1, 1),
            stream=stream,
            use_pdl=self.cfg.use_pdl,
        )

    @cute.jit
    def _load(self, addr: Int64):
        if const_expr(self.width == 2):
            words = (ld_global_u32(addr),)
        elif const_expr(self.width == 4):
            words = ld_global_v2_u32(addr)
        else:
            words = ld_global_v4_u32(addr)
        x = cute.make_rmem_tensor((self.width,), Float32)
        for i in cutlass.range_constexpr(self.width // 2):
            if const_expr(self.cfg.bf16):
                x[2 * i] = u32_as_f32(words[i] << Uint32(16))
                x[2 * i + 1] = u32_as_f32(words[i] & Uint32(0xFFFF0000))
            else:
                x[2 * i], x[2 * i + 1] = f16x2_to_f32x2(words[i])
        return x

    @cute.jit
    def _norm_rope(
        self, x: cute.Tensor, weight: Int64, cs: cute.Tensor, lane: Int32, eps: Float32
    ):
        ss = Float32(0.0)
        for i in cutlass.range_constexpr(self.width):
            ss += x[i] * x[i]
        ss = warp_reduce(ss, operator.add)
        inv = cute.math.rsqrt(ss * Float32(1.0 / self.cfg.head_dim) + eps)
        col = lane * self.width
        if const_expr(self.cfg.fp32_weights):
            w = cute.make_rmem_tensor((self.width,), Float32)
            for i in cutlass.range_constexpr(self.width // 2):
                lo, hi = ld_global_v2_u32(weight + Int64(col + 2 * i) * 4)
                w[2 * i], w[2 * i + 1] = u32_as_f32(lo), u32_as_f32(hi)
        else:
            w = self._load(weight + Int64(col) * 2)
        # Opposite half-warps own the two halves of each NeoX pair.
        base = (lane % 16) * self.width
        sign = cutlass.select_(lane < 16, Float32(-1.0), Float32(1.0))
        for i in cutlass.range_constexpr(self.width):
            a = x[i] * inv * w[i]
            b = cute.arch.shuffle_sync_bfly(a, offset=16)
            x[i] = a * cs[base + i] + sign * b * cs[base + i + self.cfg.head_dim // 2]

    @cute.jit
    def _slot(
        self, metadata: tuple, row: Int64, pos: Int64, batches: Int64, pages: Int64
    ):
        base = Int64(metadata[1].toint())
        if const_expr(self.cfg.mapping == "slots"):
            slot = Int64(ld_global_u64(base + row * 8))
        else:
            if const_expr(self.cfg.mapping == "indexed_table"):
                batch = Int64(
                    Int32(ld_global_u32(Int64(metadata[2].toint()) + row * 4))
                )
            else:
                batch = cutlass.select_(batches == 1, Int64(0), row)
            logical = pos // Int64(self.cfg.page_size)
            slot = Int64(-1)
            if (batch >= 0) & (batch < batches) & (logical < pages):
                page = Int64(Int32(ld_global_u32(base + (batch * pages + logical) * 4)))
                slot = page * self.cfg.page_size + pos % self.cfg.page_size
        return slot

    @cute.jit
    def _quantize(
        self,
        x: cute.Tensor,
        data: Int64,
        scales: Int64,
        slot: Int64,
        capacity: Int64,
        head: Int64,
        lane: Int32,
    ):
        # Each group of 8, 4 or 2 lanes owns exactly 16 adjacent channels.
        amax = fabs_f32(x[0])
        for i in cutlass.range_constexpr(self.width - 1):
            amax = fmax_f32(amax, fabs_f32(x[i + 1]))
        amax = warp_reduce(amax, fmax_f32, 16 // self.width)
        sf = cvt_f32_to_e4m3(div_rn_f32(amax, Float32(6.0)))
        # Match paged_kv_write's smallest nonzero scale for tiny live blocks.
        if (amax > Float32(0.0)) & (sf == Uint32(0)):
            sf = Uint32(1)
        divisor = cutlass.select_(sf == Uint32(0), Float32(1.0), fp8_e4m3_to_f32(sf))
        packed = Uint32(0)
        for i in cutlass.range_constexpr(self.width // 2):
            byte = cvt_fp32x2_to_e2m1x2(
                div_rn_f32(x[2 * i], divisor), div_rn_f32(x[2 * i + 1], divisor)
            )
            packed |= byte << Uint32(8 * i)
        row = slot * self.cfg.num_kv_heads + head
        col = lane * self.width
        dst = data + row * (self.cfg.head_dim // 2) + Int64(col // 2)
        if const_expr(self.width == 2):
            st_global_u8(dst, Uint8(packed))
        elif const_expr(self.width == 4):
            st_global_u16(dst, packed)
        else:
            st_global_u32(dst, packed)
        if col % 16 == 0:
            block = Int64(col // 16)
            if const_expr(self.cfg.grouped_scales):
                # as_grouped_scale_view: one matrix of physical slots per KV head.
                tile = head * ((capacity + 127) // 128) + slot // 128
                sf_idx = (
                    (tile * (self.cfg.head_dim // 64) + block // 4) * 512
                    + (slot % 32) * 16
                    + ((slot // 32) % 4) * 4
                    + block % 4
                )
            else:
                sf_idx = row * (self.cfg.head_dim // 16) + block
            st_global_u8(scales + sf_idx, Uint8(sf))

    @cute.kernel
    def kernel(
        self,
        inputs: tuple,
        metadata: tuple,
        outputs: tuple,
        strides: tuple,
        limits: tuple,
        eps: Float32,
    ):
        q, k, v, qw, kw, table = inputs
        q_out, k_cache, v_cache, k_scales, v_scales = outputs
        sq, sk, sv = strides
        max_pos, capacity, batches, pages = limits
        token, group, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane = tid % 32
        row = Int64(token)
        head = group * _WARPS + tid // 32
        first_head = group * _WARPS
        cs = cutlass.memory.SmemAllocator().allocate_tensor(
            Float32, cute.make_layout((self.cfg.head_dim,)), byte_alignment=16
        )
        if const_expr(self.cfg.use_pdl):
            cute.arch.griddepcontrol_wait()
        if const_expr(self.cfg.positions_i64):
            pos = Int64(ld_global_u64(Int64(metadata[0].toint()) + row * 8))
        else:
            pos = Int64(Int32(ld_global_u32(Int64(metadata[0].toint()) + row * 4)))
        valid = (pos >= 0) & (pos < max_pos)
        if valid & (first_head < self.cfg.num_q_heads + self.cfg.num_kv_heads):
            angle = Int64(table.toint()) + pos * (self.cfg.head_dim * 4)
            for i in cutlass.range_constexpr((self.cfg.head_dim + 127) // 128):
                j = tid + i * 128
                if j < self.cfg.head_dim:
                    cs[j] = ld_global_f32(angle + Int64(j) * 4)
        cute.arch.sync_threads()
        if valid & (head < self.heads):
            is_q = head < self.cfg.num_q_heads
            is_v = head >= self.cfg.num_q_heads + self.cfg.num_kv_heads
            slot = Int64(-1)
            if head >= self.cfg.num_q_heads:
                slot = self._slot(metadata, row, pos, batches, pages)
            if is_q | ((slot >= 0) & (slot < capacity)):
                h = Int64(head)
                src = Int64(q.toint()) + row * sq
                if is_v:
                    h -= self.cfg.num_q_heads + self.cfg.num_kv_heads
                    src = Int64(v.toint()) + row * sv
                elif head >= self.cfg.num_q_heads:
                    h -= self.cfg.num_q_heads
                    src = Int64(k.toint()) + row * sk
                off = h * self.cfg.head_dim + Int64(lane * self.width)
                x = self._load(src + off * 2)
                if head < self.cfg.num_q_heads + self.cfg.num_kv_heads:
                    weight = cutlass.select_(is_q, Int64(qw.toint()), Int64(kw.toint()))
                    self._norm_rope(x, weight, cs, lane, eps)
                if is_q:
                    dst = (
                        Int64(q_out.toint())
                        + (row * (self.cfg.num_q_heads * self.cfg.head_dim) + off) * 2
                    )
                    for i in cutlass.range_constexpr(self.width // 2):
                        if const_expr(self.cfg.bf16):
                            word = pack_f32x2_to_bf16x2(x[2 * i], x[2 * i + 1])
                        else:
                            word = pack_f32x2_to_f16x2(x[2 * i], x[2 * i + 1])
                        st_global_u32(dst + 4 * i, word)
                else:
                    # Quantize the same rounded K that an unfused rotary op emits.
                    if head < self.cfg.num_q_heads + self.cfg.num_kv_heads:
                        for i in cutlass.range_constexpr(self.width):
                            if const_expr(self.cfg.bf16):
                                x[i] = Float32(cutlass.BFloat16(x[i]))
                            else:
                                x[i] = Float32(cutlass.Float16(x[i]))
                    data = cutlass.select_(
                        is_v, Int64(v_cache.toint()), Int64(k_cache.toint())
                    )
                    scales = cutlass.select_(
                        is_v, Int64(v_scales.toint()), Int64(k_scales.toint())
                    )
                    self._quantize(x, data, scales, slot, capacity, h, lane)
        if const_expr(self.cfg.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


_LOCK = Lock()
_PROGRAMS = {}
_BUILD_LOCKS = WeakValueDictionary()
register_program_cache(_PROGRAMS, lock=_LOCK)


def clear_caches() -> None:
    with _LOCK:
        _PROGRAMS.clear()


@cache
def is_supported(device: torch.device) -> bool:
    """Check the resolved device once, outside the graph replay path."""
    return default_is_supported(device)


def _cuda_device(device):
    # torch.device stores an int8 ordinal. Check the original value before it
    # can wrap to another device (including the current-device sentinel).
    if isinstance(device, str) and device.startswith("cuda:"):
        suffix = device[5:]
        if not suffix.isdecimal():
            raise ValueError("expected a CUDA ordinal in [0, 127]")
        device = int(suffix)
    if type(device) is int:
        if not 0 <= device <= 127:
            raise ValueError("expected a CUDA ordinal in [0, 127]")
        return torch.device("cuda", device)
    if device is None or device == "cuda":
        device = torch.device("cuda")
    if not isinstance(device, torch.device) or device.type != "cuda":
        raise ValueError("expected a CUDA device")
    if device.index is None and not planning():
        return torch.device("cuda", torch.cuda.current_device())
    return device


def _pointers(tensors):
    # All kernel offsets are in bytes, with access-specific alignment checked
    # before binding. No DLPack conversion or materialized layout is needed.
    return tuple(
        make_ptr(Uint8, t.data_ptr(), cutlass.AddressSpace.gmem) for t in tensors
    )


def _compile_args(config, stream):
    ptr = make_ptr(Uint8, 16, cutlass.AddressSpace.gmem)
    return (
        (ptr,) * 6,
        (ptr,) * (3 if config.mapping == "indexed_table" else 2),
        (ptr,) * 5,
        (Int64(1),) * 3,
        (Int64(1),) * 4,
        Float32(1e-6),
        Int32(1),
        stream,
    )


def _compile_device(config, stream):
    program = compile_cute(
        FusedQkNormRopeNvfp4KvWriteKernel(config),
        *_compile_args(config, stream),
        compile_spec=config.compile_spec(),
    )
    if not planning() and not compile_only_launches_enabled():
        load_programs(program)
    return program


def _resolve_program(config, dev):
    # Planning must both report the real program identity on a warm hit and
    # keep deferred carriers out of the executable cache on a miss.
    key = (dev.index, config)
    if not planning():
        with _LOCK:
            program = _PROGRAMS.get(key)
            if program is None:
                build_lock = _BUILD_LOCKS.setdefault(key, Lock())
        if program is not None:
            retain_program_carriers(program)
            return program
    device_ctx = nullcontext() if planning() else torch.cuda.device(dev)
    with device_ctx:
        if planning():
            return _compile_device(config, make_fake_stream())
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"{_ID} cache miss during CUDA graph capture; warm before capture"
            )
        raise_if_kernel_resolution_frozen(_ID, cache_key=key)
        with build_lock:
            with _LOCK:
                program = _PROGRAMS.get(key)
            if program is None:
                stream = current_cuda_stream()
                program = _compile_device(config, stream)
                with _LOCK:
                    _PROGRAMS[key] = program
    retain_program_carriers(program)
    return program


def compile_fused_qk_norm_rope_nvfp4_kv_write(
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    page_size: int,
    dtype: torch.dtype = torch.bfloat16,
    weight_dtype: torch.dtype | None = None,
    position_dtype: torch.dtype = torch.int64,
    mapping: str = "slots",
    grouped_scales: bool = False,
    use_pdl: bool | None = None,
    device: torch.device | str | int | None = None,
):
    """Resolve a program independent of token count, pool capacity and positions.

    ``mapping`` is ``slots``, ``table`` or ``indexed_table`` (with batch indices).
    During compile planning the b12x compiler supplies the target architecture.
    """
    if dtype not in (torch.bfloat16, torch.float16) or weight_dtype not in (
        None,
        dtype,
        torch.float32,
    ):
        raise TypeError("expected BF16 or FP16 with matching or FP32 weights")
    if position_dtype not in (torch.int32, torch.int64):
        raise TypeError("positions must be int32 or int64")
    if use_pdl is not None and type(use_pdl) is not bool:
        raise TypeError("use_pdl must be bool or None")
    _check_geometry(num_q_heads, num_kv_heads, head_dim, page_size)
    dev = _cuda_device(device)
    if not planning() and not is_supported(dev):
        raise RuntimeError(f"{_ID} requires SM120 or SM121")
    if use_pdl is None:
        # The planned target is already SM12x. Avoid the live capability query
        # in sm120_consumer_pdl_enabled while resolving the same global toggle.
        use_pdl = (
            bool(parse_pdl_env(os.getenv("B12X_SM120_CONSUMER_PDL")))
            if planning()
            else sm120_consumer_pdl_enabled(dev, default=False)
        )
    config = _Config(
        num_q_heads,
        num_kv_heads,
        head_dim,
        page_size,
        dtype == torch.bfloat16,
        weight_dtype == torch.float32,
        position_dtype == torch.int64,
        mapping,
        grouped_scales,
        use_pdl,
    )
    return _resolve_program(config, dev)


def _validate(inputs, metadata, outputs, mapping, eps):
    q, k, v, qw, kw, table = inputs
    q_out, kc, vc, ks, vs = outputs
    if q.ndim != 3 or k.ndim != 3 or kc.ndim != 4 or table.ndim != 2:
        raise ValueError("expected rank-3 Q/K, rank-4 k_cache and rank-2 cos_sin_cache")
    m, hq, d = q.shape
    hk = k.shape[1]
    pages, p = kc.shape[:2]
    _check_geometry(hq, hk, d, p)
    if not 0 <= m < 2**31 or pages <= 0 or not table.shape[0]:
        raise ValueError(
            "expected Int32 token count and nonempty cache and rotary table"
        )
    if (
        type(eps) not in (float, int)
        or not math.isfinite(eps)
        or not 2**-126 <= eps <= torch.finfo(torch.float32).max
    ):
        raise ValueError("eps must be positive, normal and finite in float32")
    if q.dtype not in (torch.bfloat16, torch.float16) or qw.dtype not in (
        q.dtype,
        torch.float32,
    ):
        raise TypeError("expected BF16 or FP16 with matching or FP32 weights")
    if metadata[0].dtype not in (torch.int32, torch.int64):
        raise TypeError("positions must be int32 or int64")
    # Projections may be slices of one packed QKV row. Other operands are
    # dense, apart from the canonical MMA permutation of scale storage.
    spans = []

    def check(
        name, t, shape, dtype, align, *, projection=False, mma=False, output=False
    ):
        if t.device != q.device or t.shape != shape or t.dtype != dtype:
            raise ValueError(f"{name} must be {dtype} {tuple(shape)} on {q.device}")
        if projection:
            if (
                t.stride(2) != 1
                or (shape[1] > 1 and t.stride(1) != d)
                or (m > 1 and (t.stride(0) < shape[1] * d or t.stride(0) * 2 % align))
            ):
                raise ValueError(
                    f"{name} needs aligned, nonoverlapping token rows with dense heads"
                )
        elif not mma and not t.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
        if not t.numel():
            return
        if getattr(t, "fake_mode", None) is not None and (
            planning() or compile_only_launches_enabled()
        ):
            return
        start = t.data_ptr()
        if start % align:
            raise ValueError(f"{name} must be {align}-byte aligned")
        span = (m - 1) * t.stride(0) + shape[1] * d if projection else t.numel()
        end = start + span * t.element_size()
        if output:
            for other, lo, hi in spans:
                if lo < end and start < hi:
                    raise ValueError(f"{name} must not overlap {other}")
        spans.append((name, start, end))

    vec = d // 16
    for name, t, heads in (("q", q, hq), ("k", k, hk), ("v", v, hk)):
        check(name, t, (m, heads, d), q.dtype, vec, projection=True)
    for name, t in (("q_weight", qw), ("k_weight", kw)):
        check(name, t, (d,), qw.dtype, 8 if qw.dtype == torch.float32 else vec)
    check("cos_sin_cache", table, (table.shape[0], d), torch.float32, 4)
    pos, dest = metadata[:2]
    check("positions", pos, (m,), pos.dtype, pos.element_size())
    if mapping == "slots":
        check("slot_mapping", dest, (m,), torch.int64, 8)
    else:
        if dest.ndim != 2 or not dest.shape[0] or not dest.shape[1]:
            raise ValueError("block_tables must be nonempty [batch, logical_pages]")
        check("block_tables", dest, dest.shape, torch.int32, 4)
        if mapping == "indexed_table":
            check("batch_indices", metadata[2], (m,), torch.int32, 4)
        elif dest.shape[0] not in (1, m):
            raise ValueError(
                "batch_indices required unless block_tables has one row or one row per token"
            )
    check("q_out", q_out, q.shape, q.dtype, 4, output=True)
    for name, t in (("k_cache", kc), ("v_cache", vc)):
        check(name, t, (pages, p, hk, d // 2), torch.uint8, vec // 4, output=True)
    mma = ks.ndim == 6
    tiles = (pages * p + 127) // 128
    shape = (32, 4, tiles, 4, d // 64, hk) if mma else (pages, p, hk, d // 16)
    for name, sf in (("k_scales", ks), ("v_scales", vs)):
        if sf.dtype not in (torch.uint8, torch.float8_e4m3fn):
            raise TypeError(f"{name} must hold uint8 or float8_e4m3fn bytes")
        if mma and sf.stride() != (16, 4, 8 * d, 1, 512, tiles * 8 * d):
            raise ValueError(
                f"{name} must have canonical as_grouped_scale_view strides"
            )
        check(name, sf, shape, sf.dtype, 1, mma=mma, output=True)


def fused_qk_norm_rope_nvfp4_kv_write(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    q_out: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    slot_mapping: torch.Tensor | None = None,
    block_tables: torch.Tensor | None = None,
    batch_indices: torch.Tensor | None = None,
    eps: float = 1e-6,
    use_pdl: bool | None = None,
) -> torch.Tensor:
    """Write and return ``q_out`` and scatter K/V to caller-owned storage.

    Q, K and V are BF16 or FP16 [tokens, heads, D] with dense heads, D in
    {64, 128, 256} and integral GQA. Shared [D] weights match Q or are FP32.
    RMSNorm and full-width NeoX rotation use FP32, then round once to Q's dtype.
    ``positions`` is int32/int64 [tokens] into FP32 [length, D] (cos then sin).
    Invalid positions skip all stores for that token.

    Supply either int64 physical ``slot_mapping`` [tokens] or int32
    ``block_tables`` [batch, logical_pages] indexed by position. An int32
    ``batch_indices`` [tokens] selects requests, otherwise use one shared row
    or one row per token. Live slots must be unique. Invalid slots, batches
    or pages skip only the cache write. Metadata can change between replays.

    Packed uint8 caches are [pages, P, Hkv, D/2], P in {16, 64}. Both use
    E2M1 (even channel low) with no global scale and E4M3 max/6 per 16 values.
    Scales are uint8 or float8_e4m3fn [pages, P, Hkv, D/16] or both are
    ``as_grouped_scale_view(storage, pages * P, D)`` with Hkv groups. All
    destinations must be disjoint from one another and from input spans.
    """
    if (slot_mapping is None) == (block_tables is None) or (
        slot_mapping is not None and batch_indices is not None
    ):
        raise ValueError(
            "provide either slot_mapping or block_tables with optional batch_indices"
        )
    inputs = (q, k, v, q_weight, k_weight, cos_sin_cache)
    outputs = (q_out, k_cache, v_cache, k_scales, v_scales)
    if slot_mapping is not None:
        mapping, metadata = "slots", (positions, slot_mapping)
    elif batch_indices is not None:
        mapping, metadata = "indexed_table", (positions, block_tables, batch_indices)
    else:
        mapping, metadata = "table", (positions, block_tables)
    _validate(inputs, metadata, outputs, mapping, eps)
    m, hq, d = q.shape
    if m == 0:
        return q_out
    program = compile_fused_qk_norm_rope_nvfp4_kv_write(
        num_q_heads=hq,
        num_kv_heads=k.shape[1],
        head_dim=d,
        page_size=k_cache.shape[1],
        dtype=q.dtype,
        weight_dtype=q_weight.dtype,
        position_dtype=positions.dtype,
        mapping=mapping,
        grouped_scales=k_scales.ndim == 6,
        use_pdl=use_pdl,
        device=q.device,
    )
    if planning() or compile_only_launches_enabled():
        return q_out
    limits = (
        cos_sin_cache.shape[0],
        k_cache.shape[0] * k_cache.shape[1],
        *(block_tables.shape if block_tables is not None else (0, 0)),
    )
    with torch.cuda.device(q.device):
        run_compiled(
            program,
            (
                _pointers(inputs),
                _pointers(metadata),
                _pointers(outputs),
                tuple(Int64(t.stride(0) * 2) for t in (q, k, v)),
                tuple(map(Int64, limits)),
                Float32(eps),
                Int32(m),
                current_cuda_stream(),
            ),
        )
    return q_out
