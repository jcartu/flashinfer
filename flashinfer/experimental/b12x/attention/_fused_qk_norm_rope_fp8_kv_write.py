# SPDX-License-Identifier: Apache-2.0
"""Experimental SM12x Q/K RMSNorm, rotary embedding and paged E4M3 append."""

from __future__ import annotations

from contextlib import nullcontext
import os
from threading import Lock
from typing import NamedTuple
from weakref import WeakValueDictionary

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32, const_expr
from cutlass.cute.runtime import from_dlpack, make_fake_tensor
from cutlass.runtime import make_fake_stream
import torch

from b12x._lib.compile_plan import (
    compile_only_launches_enabled,
    load_programs,
    planning,
    record_program,
    retain_program_carriers,
)
from b12x._lib.compiler import KernelCompileSpec, compile as compile_cute, run_compiled
from b12x._lib.gating import default_is_supported
from b12x._lib.intrinsics.conversion import (
    cvt_f32x4_to_e4m3x4,
    f16x2_to_f32x2,
    pack_f32x2_to_bf16x2,
    pack_f32x2_to_f16x2,
)
from b12x._lib.intrinsics.math import div_rn_f32, fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    elem_offset_3d_i64,
    elem_offset_4d_i64,
    get_ptr_as_int64,
    ld_global_f32,
    ld_global_u32,
    ld_global_u64,
    ld_global_v2_u32,
    ld_global_v4_u32,
    st_global_f32,
    st_global_u16,
    st_global_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.reduction import warp_reduce
from b12x._lib.program_cache import register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pdl import parse_pdl_env, sm120_consumer_pdl_enabled


class KernelConfig(NamedTuple):
    head_dim: int
    page_size: int
    fp16: bool = False
    fp32_weight: bool = True
    is_neox: bool = True
    dynamic_k: bool = False
    dynamic_v: bool = False

    def validate(self):
        if type(self.head_dim) is not int or self.head_dim not in (64, 128, 256):
            raise ValueError("head_dim must be 64, 128 or 256")
        if type(self.page_size) is not int or self.page_size not in (16, 64):
            raise ValueError("page_size must be 16 or 64")
        if any(type(flag) is not bool for flag in self[2:]):
            raise TypeError("kernel flags must be boolean")


def _add(x, y):
    return x + y


class FusedQkNormRopeFp8KvWriteKernel:
    """One warp per Q head or K/V pair. No inter-warp reduction or scratch."""

    def __init__(self, config: KernelConfig, use_pdl: bool):
        self.config = config
        self.use_pdl = use_pdl
        self.width = config.head_dim // 32

    @cute.jit
    def __call__(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        q_weight: cute.Tensor,
        k_weight: cute.Tensor,
        cos_sin_cache: cute.Tensor,
        positions: cute.Tensor,
        slot_mapping: cute.Tensor,
        out_q: cute.Tensor,
        k_cache: cute.Tensor,
        v_cache: cute.Tensor,
        k_scale: cute.Tensor,
        v_scale: cute.Tensor,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            q,
            k,
            v,
            q_weight,
            k_weight,
            cos_sin_cache,
            positions,
            slot_mapping,
            out_q,
            k_cache,
            v_cache,
            k_scale,
            v_scale,
            eps,
        ).launch(
            grid=(q.shape[0], (q.shape[1] + k.shape[1] + 3) // 4, 1),
            block=(128, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def _load(self, address: Int64):
        if const_expr(self.width == 2):
            words = (ld_global_u32(address),)
        elif const_expr(self.width == 4):
            words = ld_global_v2_u32(address)
        else:
            words = ld_global_v4_u32(address)
        values = cute.make_rmem_tensor((self.width,), Float32)
        for i in cutlass.range_constexpr(self.width // 2):
            if const_expr(self.config.fp16):
                lo, hi = f16x2_to_f32x2(words[i])
            else:
                lo = u32_as_f32(words[i] << Uint32(16))
                hi = u32_as_f32(words[i] & Uint32(0xFFFF0000))
            values[2 * i] = lo
            values[2 * i + 1] = hi
        return values

    @cute.jit
    def _rotate(
        self, src: Int64, weight: Int64, table: Int64, lane: Int32, eps: Float32
    ):
        x = self._load(src)
        col = lane * self.width
        total = Float32(0.0)
        for i in cutlass.range_constexpr(self.width):
            total += x[i] * x[i]
        inv = cute.math.rsqrt(
            warp_reduce(total, _add) * Float32(1.0 / self.config.head_dim) + eps,
            fastmath=True,
        )
        if const_expr(not self.config.fp32_weight):
            gains = self._load(weight + Int64(col) * 2)
        for i in cutlass.range_constexpr(self.width):
            if const_expr(self.config.fp32_weight):
                gain = ld_global_f32(weight + Int64(col + i) * 4)
            else:
                gain = gains[i]
            x[i] = (x[i] * inv) * gain

        # Lanes 16 apart own corresponding NeoX half-vectors. Interleaved
        # pairs are already together in a lane's registers.
        y = cute.make_rmem_tensor((self.width,), Float32)
        half = self.config.head_dim // 2
        for i in cutlass.range_constexpr(self.width):
            if const_expr(self.config.is_neox):
                other = cute.arch.shuffle_sync_bfly(x[i], offset=16)
                signed = cutlass.select_(lane < 16, -other, other)
                freq = (col + i) % half
            else:
                signed = -x[i + 1] if const_expr(i % 2 == 0) else x[i - 1]
                freq = (col + i) // 2
            angle = table + Int64(freq) * 4
            y[i] = x[i] * ld_global_f32(angle) + signed * ld_global_f32(
                angle + half * 4
            )
        return y

    @cute.jit
    def _append(
        self,
        values,
        cache,
        scales,
        page,
        offset,
        head,
        lane,
        dynamic: cutlass.Constexpr,
    ):
        if const_expr(dynamic):
            peak = Float32(0.0)
            for i in cutlass.range_constexpr(self.width):
                peak = fmax_f32(peak, fabs_f32(values[i]))
            peak = warp_reduce(peak, fmax_f32)
            scale = div_rn_f32(fmax_f32(peak, Float32(1e-6)), Float32(448.0))
            if lane == 0:
                st_global_f32(
                    get_ptr_as_int64(
                        scales, elem_offset_3d_i64(scales, page, offset, head)
                    ),
                    scale,
                )
        else:
            index = cutlass.select_(scales.shape[0] == 1, Int32(0), head)
            scale = ld_global_f32(get_ptr_as_int64(scales, index))
        dst = get_ptr_as_int64(
            cache, elem_offset_4d_i64(cache, page, offset, head, lane * self.width)
        )
        for i in cutlass.range_constexpr(self.width):
            values[i] = div_rn_f32(values[i], scale)
        if const_expr(self.width == 2):
            st_global_u16(
                dst, cvt_f32x4_to_e4m3x4(values[0], values[1], Float32(0), Float32(0))
            )
        else:
            for i in cutlass.range_constexpr(self.width // 4):
                j = i * 4
                st_global_u32(
                    dst + j,
                    cvt_f32x4_to_e4m3x4(
                        values[j], values[j + 1], values[j + 2], values[j + 3]
                    ),
                )

    @cute.kernel
    def kernel(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        q_weight: cute.Tensor,
        k_weight: cute.Tensor,
        cos_sin_cache: cute.Tensor,
        positions: cute.Tensor,
        slot_mapping: cute.Tensor,
        out_q: cute.Tensor,
        k_cache: cute.Tensor,
        v_cache: cute.Tensor,
        k_scale: cute.Tensor,
        v_scale: cute.Tensor,
        eps: Float32,
    ):
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        row, group, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane = tid % 32
        head = group * 4 + tid // 32
        col = lane * self.width
        pos = Int64(ld_global_u64(get_ptr_as_int64(positions, row)))
        if (pos >= 0) & (pos < Int64(cos_sin_cache.shape[0])):
            table = get_ptr_as_int64(
                cos_sin_cache, pos * Int64(cos_sin_cache.stride[0])
            )
            if head < q.shape[1]:
                src = get_ptr_as_int64(q, elem_offset_3d_i64(q, row, head, col))
                y = self._rotate(src, get_ptr_as_int64(q_weight, 0), table, lane, eps)
                dst = get_ptr_as_int64(out_q, elem_offset_3d_i64(out_q, row, head, col))
                for i in cutlass.range_constexpr(self.width // 2):
                    if const_expr(self.config.fp16):
                        word = pack_f32x2_to_f16x2(y[2 * i], y[2 * i + 1])
                    else:
                        word = pack_f32x2_to_bf16x2(y[2 * i], y[2 * i + 1])
                    st_global_u32(dst + i * 4, word)
            elif head < q.shape[1] + k.shape[1]:
                h = head - q.shape[1]
                slot = Int64(ld_global_u64(get_ptr_as_int64(slot_mapping, row)))
                size = Int64(self.config.page_size)
                if (slot >= 0) & (slot < Int64(k_cache.shape[0]) * size):
                    page = slot // size
                    offset = slot - page * size
                    key = self._rotate(
                        get_ptr_as_int64(k, elem_offset_3d_i64(k, row, h, col)),
                        get_ptr_as_int64(k_weight, 0),
                        table,
                        lane,
                        eps,
                    )
                    value = self._load(
                        get_ptr_as_int64(v, elem_offset_3d_i64(v, row, h, col))
                    )
                    self._append(
                        key,
                        k_cache,
                        k_scale,
                        page,
                        offset,
                        h,
                        lane,
                        self.config.dynamic_k,
                    )
                    self._append(
                        value,
                        v_cache,
                        v_scale,
                        page,
                        offset,
                        h,
                        lane,
                        self.config.dynamic_v,
                    )
        if const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


def _operands(config):
    dtype = cutlass.Float16 if config.fp16 else cutlass.BFloat16
    vector = config.head_dim // 16
    row = (dtype, 3, vector)
    weight = (Float32, 1, 4) if config.fp32_weight else (dtype, 1, vector)
    cache = (cutlass.Uint8, 4, min(vector // 2, 4))
    return (
        row,
        row,
        row,
        weight,
        weight,
        (Float32, 2, 4),
        (Int64, 1, 8),
        (Int64, 1, 8),
        row,
        cache,
        cache,
        (Float32, 3 if config.dynamic_k else 1, 4),
        (Float32, 3 if config.dynamic_v else 1, 4),
    )


def _compile_args(config, stream):
    return (
        *(
            make_fake_tensor(
                dtype,
                tuple(cute.sym_int(32) for _ in range(rank)),
                tuple(cute.sym_int(64) for _ in range(rank - 1)) + (1,),
                memspace=cutlass.AddressSpace.gmem,
                assumed_align=align,
            )
            for dtype, rank, align in _operands(config)
        ),
        Float32(1e-6),
        stream,
    )


_LOCK = Lock()
_CACHE = {}
_COMPILING = WeakValueDictionary()
register_program_cache(_CACHE, lock=_LOCK)


def _parse_cuda_device(device) -> torch.device:
    if isinstance(device, str) and device.startswith("cuda:"):
        index = device[5:]
        if not (1 <= len(index) <= 3 and index.isascii() and index.isdecimal()):
            raise ValueError("invalid CUDA ordinal")
        if str(int(index)) != index:
            raise ValueError("invalid CUDA ordinal")
        device = int(index)
    if isinstance(device, bool):
        raise ValueError("invalid CUDA ordinal")
    if type(device) is int:
        if not 0 <= device <= 127:
            raise ValueError("invalid CUDA ordinal")
        device = torch.device("cuda", device)
    dev = torch.device("cuda" if device is None else device)
    if dev.type != "cuda" or (dev.index is not None and not 0 <= dev.index <= 127):
        raise ValueError("expected a CUDA device")
    return dev


def is_supported(device=None) -> bool:
    """Return SM12x support, rejecting malformed or out-of-range device ordinals cleanly."""
    try:
        validated = None if device is None else _parse_cuda_device(device)
        return default_is_supported(validated)
    except (TypeError, ValueError, RuntimeError):
        return False


def _compile_device(config, dev, use_pdl):
    use_fake = planning() or not torch.cuda.is_available()
    device_ctx = nullcontext() if use_fake else torch.cuda.device(dev)
    with device_ctx:
        stream = make_fake_stream() if use_fake else current_cuda_stream()
        return compile_cute(
            FusedQkNormRopeFp8KvWriteKernel(config, use_pdl),
            *_compile_args(config, stream),
            compile_spec=KernelCompileSpec.from_facts(
                "attention.fused_qk_norm_rope_fp8_kv_write", 1, *config, use_pdl
            ),
        )


def _resolve_program(
    config: KernelConfig, device_ordinal: int, use_pdl: bool | None = None
):
    """Metadata-only compile factory under plan_compilations, eager otherwise."""
    config.validate()
    if type(device_ordinal) is not int or not 0 <= device_ordinal <= 127:
        raise ValueError("device ordinal must be an integer in [0, 127]")
    dev = torch.device("cuda", device_ordinal)
    if not planning() and not is_supported(dev):
        raise RuntimeError("fused QK norm RoPE FP8 KV write requires SM120 or SM121")
    if use_pdl is None:
        if planning():
            use_pdl = parse_pdl_env(os.environ.get("B12X_SM120_CONSUMER_PDL")) or False
        else:
            use_pdl = sm120_consumer_pdl_enabled(dev, default=False)
    if type(use_pdl) is not bool:
        raise TypeError("use_pdl must be bool or None")
    if planning() or compile_only_launches_enabled():
        # The planner and compile-only sweeps must observe a request even on a
        # warm process and must never publish deferred handles into _CACHE.
        program = _compile_device(config, dev, use_pdl)
        retain_program_carriers(program)
        return program
    key = device_ordinal, config, use_pdl
    with _LOCK:
        program = _CACHE.get(key)
    if program is None:
        raise_if_kernel_resolution_frozen(
            "fused QK norm RoPE FP8 KV write", cache_key=key
        )
        with torch.cuda.device(dev):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "warm up fused QK norm RoPE FP8 KV write before capture"
                )
        # Only same-key misses wait on one another. The registry lock must
        # remain available for reclamation and unrelated compilations.
        with _LOCK:
            gate = _COMPILING.setdefault(key, Lock())
        with gate:
            with _LOCK:
                program = _CACHE.get(key)
            if program is None:
                program = _compile_device(config, dev, use_pdl)
                load_programs(program)
                with _LOCK:
                    _CACHE[key] = program
    for identity in program.__b12x_programs__:
        record_program(identity, program)
    retain_program_carriers(program)
    return program


def _layout(name, tensor, align):
    if tensor.layout != torch.strided or tensor.stride(-1) != 1 or tensor.is_neg():
        raise ValueError(
            f"{name} requires unit inner stride and ordinary strided storage"
        )
    if any(n >= 2**31 for n in tensor.shape):
        raise ValueError(f"{name} exceeds Int32 shape range")
    if tensor.numel() == 0:
        return None
    start = tensor.data_ptr()
    unit = tensor.element_size()
    if start % align or any(
        n > 1 and s * unit % align
        for n, s in zip(tensor.shape[:-1], tensor.stride()[:-1])
    ):
        raise ValueError(f"{name} requires {align}-byte alignment")
    span = 1
    for stride, size in sorted(
        (s, n) for n, s in zip(tensor.shape, tensor.stride()) if n > 1
    ):
        if stride < span:
            raise ValueError(f"{name} has internal overlap")
        span += (size - 1) * stride
    return start, start + span * unit


def _validate(
    q,
    k,
    v,
    q_weight,
    k_weight,
    cos_sin_cache,
    positions,
    slot_mapping,
    out_q,
    k_cache,
    v_cache,
    k_scale,
    v_scale,
    eps,
    is_neox,
):
    if q.ndim != 3 or k.ndim != 3 or k_cache.ndim != 4 or cos_sin_cache.ndim != 2:
        raise ValueError("expected rank 3 Q/K, rank 4 K cache and rank 2 rotary table")
    m, hq, d = q.shape
    hk = k.shape[1]
    pages, size = k_cache.shape[:2]
    if not (0 < hk <= hq and hq % hk == 0 and hq + hk <= 4 * 65535):
        raise ValueError("invalid grouped query head counts or grid size")
    if not pages or not cos_sin_cache.shape[0]:
        raise ValueError("cache and rotary table must be nonempty")
    if q.dtype not in (torch.bfloat16, torch.float16) or q_weight.dtype not in (
        q.dtype,
        torch.float32,
    ):
        raise TypeError("expected BF16 or FP16 input and matching or FP32 weights")
    if (
        type(eps) not in (float, int)
        or not torch.finfo(torch.float32).tiny <= eps <= torch.finfo(torch.float32).max
    ):
        raise ValueError("eps must be a positive normal FP32 value")
    config = KernelConfig(
        d,
        size,
        q.dtype == torch.float16,
        q_weight.dtype == torch.float32,
        is_neox,
        k_scale.ndim == 3,
        v_scale.ndim == 3,
    )
    config.validate()
    cache_shape = (pages, size, hk, d)
    operands = [
        ("q", q, q.dtype, (m, hq, d), False),
        ("k", k, q.dtype, (m, hk, d), False),
        ("v", v, q.dtype, (m, hk, d), False),
        ("q_weight", q_weight, q_weight.dtype, (d,), False),
        ("k_weight", k_weight, q_weight.dtype, (d,), False),
        (
            "cos_sin_cache",
            cos_sin_cache,
            torch.float32,
            (cos_sin_cache.shape[0], d),
            False,
        ),
        ("positions", positions, torch.int64, (m,), False),
        ("slot_mapping", slot_mapping, torch.int64, (m,), False),
        ("out_q", out_q, q.dtype, q.shape, True),
        ("k_cache", k_cache, torch.float8_e4m3fn, cache_shape, True),
        ("v_cache", v_cache, torch.float8_e4m3fn, cache_shape, True),
    ]
    for name, scale in (("k_scale", k_scale), ("v_scale", v_scale)):
        dynamic = scale.ndim == 3
        if scale.ndim == 0:
            scale = scale.view(1)
        shape = cache_shape[:3] if dynamic else ((1,) if scale.numel() == 1 else (hk,))
        operands.append((name, scale, torch.float32, shape, dynamic))
    spans = []
    for (name, tensor, dtype, shape, write), (_, _, align) in zip(
        operands, _operands(config), strict=True
    ):
        if tensor.device != q.device or tensor.dtype != dtype or tensor.shape != shape:
            raise ValueError(f"{name} must be {dtype} {tuple(shape)} on {q.device}")
        span = _layout(name, tensor, align)
        if span is not None:
            for other, (lo, hi), mutable in spans:
                if (write or mutable) and span[0] < hi and lo < span[1]:
                    raise ValueError(f"{name} must not overlap {other}")
            spans.append((name, span, write))
    return config, tuple(tensor for _, tensor, *_ in operands)


def fused_qk_norm_rope_fp8_kv_write(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    out_q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    eps: float = 1e-6,
    is_neox: bool = True,
    use_pdl: bool | None = None,
) -> torch.Tensor:
    """Normalize and rotate Q/K in FP32, return caller-owned Q and append FP8 KV.

    Pass BF16 or FP16 Q/K/V [tokens, heads, D], weights [D] of that type
    or FP32, FP32 [positions, D] concatenated cos|sin and int64 position
    and slot vectors. D is 64, 128 or 256. NeoX pairs opposite halves;
    is_neox=False pairs adjacent channels. Out-of-table positions skip
    the whole row. Invalid slots skip only KV. Live slots must be unique.

    Each E4M3FN cache is [pages, P, kv_heads, D], P=16 or 64. A slot is
    page * P + offset. Independently pass positive finite FP32 scalar or
    [kv_heads] input scales (store x / scale), or [pages, P, kv_heads]
    output scales for dynamic max(abs(x), 1e-6) / 448 per slot and head.
    Scale values and slot uniqueness are caller contracts, not read back.
    Output byte spans must be disjoint from one another and all inputs.
    Warm each configuration before graph capture and keep buffers alive.
    """
    if not q.is_cuda:
        raise ValueError("expected CUDA tensors")
    config, tensors = _validate(
        q,
        k,
        v,
        q_weight,
        k_weight,
        cos_sin_cache,
        positions,
        slot_mapping,
        out_q,
        k_cache,
        v_cache,
        k_scale,
        v_scale,
        eps,
        is_neox,
    )
    if q.shape[0] == 0:
        return out_q
    ordinal = 0 if q.device.index is None else int(q.device.index)
    program = _resolve_program(config, ordinal, use_pdl)
    if not planning() and not compile_only_launches_enabled():
        with torch.cuda.device(q.device):
            args = []
            for tensor, (dtype, rank, align) in zip(
                tensors, _operands(config), strict=True
            ):
                if dtype == cutlass.Uint8:
                    tensor = tensor.view(torch.uint8)
                arg = from_dlpack(tensor, assumed_align=align)
                args.append(arg.mark_layout_dynamic(leading_dim=rank - 1))
            run_compiled(program, (*args, Float32(eps), current_cuda_stream()))
    return out_q
