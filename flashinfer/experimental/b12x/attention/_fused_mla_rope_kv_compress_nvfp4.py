# SPDX-License-Identifier: Apache-2.0

"""Experimental SM12x writer for a combined 512 + 64 channel MLA cache.

Opt in by calling this module directly. This is not the mixed-precision
sparse MLA record: the rotary tail has its own four NVFP4 blocks. No auto
routing, global calibration tensor or intermediate activation buffer is used.
"""

from __future__ import annotations

from contextlib import nullcontext
from functools import cache
import operator
import os
from threading import Lock

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32
from cutlass.cute.runtime import make_fake_stream

from b12x._lib.compile_plan import planning, retain_program_carriers
from b12x._lib.compiler import KernelCompileSpec, compile as compile_cute, run_compiled
from b12x._lib.gating import default_is_supported
from b12x._lib.intrinsics.conversion import (
    cvt_e2m1x8_f32,
    cvt_f32_to_e4m3,
    cvt_fp32x2_to_e2m1x2,
    fp8_e4m3_to_f32,
)
from b12x._lib.intrinsics.math import div_rn_f32, fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    ld_global_f32,
    ld_global_u32,
    ld_global_u64,
    ld_global_v4_u32,
    st_global_u8,
    st_global_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.packed import bfloat2_to_float2_scaled
from b12x._lib.intrinsics.reduction import warp_reduce
from b12x._lib.program_cache import register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pdl import parse_pdl_env, sm120_consumer_pdl_enabled
from b12x._lib.utils.pointers import make_ptr


@cute.jit
def _load_eight(address: Int64):
    words = ld_global_v4_u32(address)
    values = cute.make_rmem_tensor((8,), Float32)
    for i in cutlass.range_constexpr(4):
        values[2 * i] = u32_as_f32(words[i] << Uint32(16))
        values[2 * i + 1] = u32_as_f32(words[i] & Uint32(0xFFFF0000))
    return values


@cute.jit
def _block_scale(amax: Float32):
    bits = cvt_f32_to_e4m3(div_rn_f32(amax, Float32(6.0)))
    return Uint8(bits), fp8_e4m3_to_f32(bits)


class FusedMlaRopeKvCompressNvfp4Kernel:
    """One two-warp CTA per token. Each pair of lanes owns one latent block."""

    def __init__(self, page_size: int, mma_sf: bool, use_pdl: bool):
        self.page_size = page_size
        self.mma_sf = mma_sf
        self.use_pdl = use_pdl

    def compile_spec(self) -> KernelCompileSpec:
        return KernelCompileSpec.from_facts(
            "attention.fused_mla_rope_kv_compress_nvfp4",
            1,
            ("page_size", self.page_size),
            ("mma_sf", self.mma_sf),
            ("use_pdl", self.use_pdl),
        )

    @cute.jit
    def __call__(
        self,
        c_kv: cute.Pointer,
        k_rope: cute.Pointer,
        weight: cute.Pointer,
        cos_sin: cute.Pointer,
        positions: cute.Pointer,
        slots: cute.Pointer,
        out: cute.Pointer,
        out_sf: cute.Pointer,
        m: Int32,
        capacity: Int64,
        npos: Int64,
        c_stride: Int64,
        k_stride: Int64,
        page_stride: Int64,
        sf_stride: Int64,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            c_kv,
            k_rope,
            weight,
            cos_sin,
            positions,
            slots,
            out,
            out_sf,
            capacity,
            npos,
            c_stride,
            k_stride,
            page_stride,
            sf_stride,
            eps,
        ).launch(grid=(m, 1, 1), block=(64, 1, 1), stream=stream, use_pdl=self.use_pdl)

    @cute.jit
    def _store_scale(self, base: Int64, group: Int32, scale: Uint8):
        if cutlass.const_expr(self.mma_sf):
            # Each four-column tile contains 128 rows of four scale bytes.
            offset = (group // 4) * 512 + group % 4
        else:
            offset = group
        st_global_u8(base + Int64(offset), scale)

    @cute.kernel
    def kernel(
        self,
        c_kv: cute.Pointer,
        k_rope: cute.Pointer,
        weight: cute.Pointer,
        cos_sin: cute.Pointer,
        positions: cute.Pointer,
        slots: cute.Pointer,
        out: cute.Pointer,
        out_sf: cute.Pointer,
        capacity: Int64,
        npos: Int64,
        c_stride: Int64,
        k_stride: Int64,
        page_stride: Int64,
        sf_stride: Int64,
        eps: Float32,
    ):
        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        smem = cutlass.memory.SmemAllocator()
        sums = smem.allocate_tensor(Float32, cute.make_layout(2), byte_alignment=8)
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        token = Int64(row)
        slot = Int64(ld_global_u64(Int64(slots.toint()) + token * Int64(8)))
        pos = Int64(ld_global_u64(Int64(positions.toint()) + token * Int64(8)))
        if slot >= 0 and slot < capacity and pos >= 0 and pos < npos:
            page = slot // Int64(self.page_size)
            within = slot % Int64(self.page_size)
            dst = Int64(out.toint()) + page * page_stride + within * Int64(288)
            if cutlass.const_expr(self.mma_sf):
                sf_row = (
                    (slot // Int64(128)) * Int64(128 * 36)
                    + (slot % Int64(32)) * Int64(16)
                    + ((slot // Int64(32)) % Int64(4)) * Int64(4)
                )
            else:
                sf_row = page * sf_stride + within * Int64(36)
            sf = Int64(out_sf.toint()) + sf_row

            col = Int64(tid) * Int64(16)
            x = _load_eight(Int64(c_kv.toint()) + token * c_stride + col)
            w = _load_eight(Int64(weight.toint()) + col)
            pairs = cute.make_rmem_tensor((4,), Float32)
            for i in cutlass.range_constexpr(4):
                a, b = x[2 * i], x[2 * i + 1]
                pairs[i] = a * a + b * b
            local = (pairs[0] + pairs[1]) + (pairs[2] + pairs[3])
            partial = warp_reduce(local, operator.add)
            if tid % 32 == 0:
                sums[tid // 32] = partial
            cute.arch.sync_threads()
            mean = (sums[0] + sums[1]) * Float32(1.0 / 512.0)
            inv = div_rn_f32(Float32(1.0), cute.math.sqrt(mean + eps, fastmath=False))

            amax = Float32(0.0)
            for i in cutlass.range_constexpr(8):
                x[i] = Float32(BFloat16(x[i] * inv * w[i]))
                amax = fmax_f32(amax, fabs_f32(x[i]))
            code, scale = _block_scale(warp_reduce(amax, fmax_f32, 2))
            packed = Uint32(0)
            if scale != Float32(0.0):
                # A rounded reciprocal can move exact E2M1 midpoints off ties.
                for i in cutlass.range_constexpr(8):
                    x[i] = div_rn_f32(x[i], scale)
                packed = cvt_e2m1x8_f32(x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7])
            st_global_u32(dst + Int64(tid) * Int64(4), packed)
            if tid % 2 == 0:
                self._store_scale(sf, tid // 2, code)

            # The first warp rotates 32 adjacent pairs. Eight lanes now share
            # a scale; no shuffle ever crosses the latent/rotary boundary.
            if tid < 32:
                pair = Int64(tid) * Int64(4)
                word = ld_global_u32(Int64(k_rope.toint()) + token * k_stride + pair)
                angle = Int64(cos_sin.toint()) + pos * Int64(256) + pair
                ac, bc = bfloat2_to_float2_scaled(word, ld_global_f32(angle))
                asin, bsin = bfloat2_to_float2_scaled(
                    word, ld_global_f32(angle + Int64(128))
                )
                even = Float32(BFloat16(ac - bsin))
                odd = Float32(BFloat16(bc + asin))
                peak = fmax_f32(fabs_f32(even), fabs_f32(odd))
                rope_code, rope_scale = _block_scale(warp_reduce(peak, fmax_f32, 8))
                byte = Uint32(0)
                if rope_scale != Float32(0.0):
                    byte = cvt_fp32x2_to_e2m1x2(
                        div_rn_f32(even, rope_scale), div_rn_f32(odd, rope_scale)
                    )
                st_global_u8(dst + Int64(256) + Int64(tid), Uint8(byte))
                if tid % 8 == 0:
                    self._store_scale(sf, 32 + tid // 8, rope_code)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


# Raw pointers keep row count, table length, page count, strides and epsilon
# out of the codegen identity. All strides passed to the kernel are bytes.
_OPERANDS = (
    ("c_kv", BFloat16, 16),
    ("k_rope", BFloat16, 4),
    ("weight", BFloat16, 16),
    ("cos_sin_cache", Float32, 4),
    ("positions", Int64, 8),
    ("slot_mapping", Int64, 8),
    ("out", Uint8, 4),
    ("out_sf", Uint8, 1),
)


def _pointers(tensors):
    return tuple(
        make_ptr(
            dtype, tensor.data_ptr(), cutlass.AddressSpace.gmem, assumed_align=align
        )
        for tensor, (_, dtype, align) in zip(tensors, _OPERANDS, strict=True)
    )


def _compile_args(stream):
    return (
        *(
            make_ptr(dtype, 16, cutlass.AddressSpace.gmem, assumed_align=align)
            for _, dtype, align in _OPERANDS
        ),
        Int32(1),
        Int64(1),
        Int64(1),
        Int64(1024),
        Int64(128),
        Int64(288),
        Int64(36),
        Float32(1e-6),
        stream,
    )


_LOCK = Lock()
_PROGRAMS = {}
_BUILD_LOCKS = {}
register_program_cache(_PROGRAMS, lock=_LOCK)
is_supported = cache(default_is_supported)


def _compile_device(dev, page_size, mma_sf, use_pdl):
    kernel = FusedMlaRopeKvCompressNvfp4Kernel(page_size, mma_sf, use_pdl)
    device_ctx = nullcontext() if planning() else torch.cuda.device(dev)
    with device_ctx:
        if not planning() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "MLA writer cache miss during capture; warm up before capture"
            )
        stream = make_fake_stream() if planning() else current_cuda_stream()
        return compile_cute(
            kernel, *_compile_args(stream), compile_spec=kernel.compile_spec()
        )


def _resolve_program(dev, page_size, mma_sf, use_pdl):
    # Planning must record even a warm key, but a deferred carrier must never
    # displace an executable or turn a later cold capture into a cache hit.
    if planning():
        return _compile_device(dev, page_size, mma_sf, use_pdl)
    key = (dev.index, page_size, mma_sf, use_pdl)
    with _LOCK:
        program = _PROGRAMS.get(key)
        if program is None:
            build_lock = _BUILD_LOCKS.setdefault(key, Lock())
    if program is None:
        raise_if_kernel_resolution_frozen("MLA writer compilation", cache_key=key)
        # Serialize misses only for this specialization, not across devices.
        with build_lock:
            with _LOCK:
                program = _PROGRAMS.get(key)
            if program is None:
                program = _compile_device(dev, page_size, mma_sf, use_pdl)
                with _LOCK:
                    _PROGRAMS[key] = program
    retain_program_carriers(program)
    return program


def compile_fused_mla_rope_kv_compress_nvfp4(
    device_ordinal: int,
    page_size: int,
    *,
    mma_sf: bool = False,
    use_pdl: bool | None = None,
):
    """Warm the writer or return its deferred carrier under plan_compilations."""
    if type(device_ordinal) is not int or not 0 <= device_ordinal <= 127:
        raise ValueError("device_ordinal must be an integer in [0, 127]")
    if type(page_size) is not int or page_size not in (16, 64):
        raise ValueError("page_size must be 16 or 64")
    if type(mma_sf) is not bool or (use_pdl is not None and type(use_pdl) is not bool):
        raise TypeError("mma_sf must be bool and use_pdl must be bool or None")
    dev = torch.device("cuda", device_ordinal)
    if not planning() and not is_supported(dev):
        raise RuntimeError("the fused MLA writer requires SM120 or SM121 and CuTe DSL")
    if use_pdl is None:
        if planning():
            # The offline target is already SM12x. Do not query its capability.
            use_pdl = parse_pdl_env(os.getenv("B12X_SM120_CONSUMER_PDL")) or False
        else:
            use_pdl = sm120_consumer_pdl_enabled(dev, default=False)
    return _resolve_program(dev, page_size, mma_sf, use_pdl)


def _validate(
    c_kv, k_rope, weight, cos_sin_cache, positions, slot_mapping, out, out_sf, eps
):
    tensors = (
        c_kv,
        k_rope,
        weight,
        cos_sin_cache,
        positions,
        slot_mapping,
        out,
        out_sf,
    )
    for tensor, (name, _, align) in zip(tensors, _OPERANDS, strict=True):
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.layout != torch.strided
            or tensor.is_neg()
        ):
            raise TypeError(
                f"{name} must be a strided tensor without a negative view bit"
            )
        if tensor.device != c_kv.device:
            raise ValueError(f"{name} must be on the same device as c_kv")
        if tensor.data_ptr() % align:
            raise ValueError(f"{name} must be {align}-byte aligned")
    if (
        type(eps) not in (int, float)
        or not torch.finfo(torch.float32).tiny <= eps <= torch.finfo(torch.float32).max
    ):
        raise ValueError("eps must be positive, finite and normal in float32")
    if c_kv.ndim != 2 or c_kv.shape[0] >= 2**31:
        raise ValueError("c_kv must be rank two with an int32 row count")
    m = c_kv.shape[0]
    for name, x, width, alignment in (
        ("c_kv", c_kv, 512, 8),
        ("k_rope", k_rope, 64, 2),
    ):
        if x.dtype != torch.bfloat16 or x.shape != (m, width):
            raise ValueError(f"{name} must be BF16 [{m}, {width}]")
        if x.stride(1) != 1 or x.stride(0) < width or x.stride(0) % alignment:
            raise ValueError(
                f"{name} requires aligned nonoverlapping rows with unit inner stride"
            )
    if (
        weight.dtype != torch.bfloat16
        or weight.shape != (512,)
        or not weight.is_contiguous()
    ):
        raise ValueError("weight must be contiguous BF16 [512]")
    if (
        cos_sin_cache.dtype != torch.float32
        or cos_sin_cache.ndim != 2
        or cos_sin_cache.shape[1] != 64
        or not cos_sin_cache.is_contiguous()
    ):
        raise ValueError("cos_sin_cache must be contiguous float32 [positions, 64]")
    for name, ids in (("positions", positions), ("slot_mapping", slot_mapping)):
        if ids.dtype != torch.int64 or ids.shape != (m,) or not ids.is_contiguous():
            raise ValueError(f"{name} must be contiguous int64 [{m}]")
    if out.dtype != torch.uint8 or out.ndim != 3 or out.shape[2] != 288:
        raise ValueError("out must be uint8 [pages, page_size, 288]")
    pages, page_size, _ = out.shape
    if pages < 1 or page_size not in (16, 64):
        raise ValueError("out requires positive pages and page_size 16 or 64")
    if (
        out.stride()[1:] != (288, 1)
        or out.stride(0) < page_size * 288
        or out.stride(0) % 4
    ):
        raise ValueError("out requires nonoverlapping aligned pages of packed records")
    if out_sf.dtype not in (torch.uint8, torch.float8_e4m3fn):
        raise TypeError("out_sf must hold E4M3 bytes (uint8 or float8_e4m3fn)")
    if out_sf.ndim == 6:
        # as_grouped_scale_view(storage, pages * page_size, 576), including
        # the group and tile strides even when those axes are singletons.
        tiles = (pages * page_size + 127) // 128
        if out_sf.shape != (32, 4, tiles, 4, 9, 1) or out_sf.stride() != (
            16,
            4,
            4608,
            1,
            512,
            tiles * 4608,
        ):
            raise ValueError("out_sf must have canonical MMA shape and strides")
    elif (
        out_sf.shape != (pages, page_size, 36)
        or out_sf.stride()[1:] != (36, 1)
        or out_sf.stride(0) < page_size * 36
    ):
        raise ValueError(
            "out_sf must have nonoverlapping [pages, page_size, 36] records"
        )

    # Sources may be views of one projection. A cache write must not corrupt
    # another CTA's inputs, including indices and the other output's storage.
    spans = []
    for tensor, (name, _, _) in zip(tensors, _OPERANDS, strict=True):
        if not tensor.numel():
            continue
        start = tensor.data_ptr()
        last = sum(
            (n - 1) * s for n, s in zip(tensor.shape, tensor.stride(), strict=True)
        )
        stop = start + (last + 1) * tensor.element_size()
        if name in ("out", "out_sf"):
            for other, lo, hi in spans:
                if start < hi and lo < stop:
                    raise ValueError(f"{name} must not overlap {other}")
        spans.append((name, start, stop))
    return tensors


def fused_mla_rope_kv_compress_nvfp4(
    c_kv: torch.Tensor,
    k_rope: torch.Tensor,
    weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
    out: torch.Tensor,
    out_sf: torch.Tensor,
    *,
    eps: float = 1e-6,
    use_pdl: bool | None = None,
) -> None:
    """Normalize, rotate, quantize and scatter into caller-owned CUDA pages.

    BF16 ``c_kv[M,512]`` uses RMSNorm with ``weight[512]``. Adjacent pairs in
    BF16 ``k_rope[M,64]`` use the FP32 table ``[cos(:32), sin(:32)]`` indexed
    by int64 ``positions[M]``. Both results round to BF16 before block-16
    quantization with ``E4M3(amax / 6)``. Zero scales encode zero blocks.

    ``out[pages,P,288]`` holds E2M1 bytes, even channel low. ``out_sf`` holds
    36 E4M3 bytes per slot, either ``[pages,P,36]`` or the one-group MMA view
    over all physical slots. P is 16 or 64. Page strides can include padding.
    The two output spans must be disjoint from one another and all inputs.
    Int64 ``slot_mapping[M]`` entries are ``page * P + offset``. Live slots
    must be unique. Invalid slots or positions skip the entire row. Inputs
    must be finite with representable FP32 sums and BF16 transformed values.
    Warm the same page size, scale layout and PDL mode before graph capture.
    """
    tensors = _validate(
        c_kv, k_rope, weight, cos_sin_cache, positions, slot_mapping, out, out_sf, eps
    )
    if not c_kv.is_cuda:
        raise ValueError("the fused MLA writer requires CUDA tensors")
    m = c_kv.shape[0]
    if m == 0:
        return
    pages, page_size, _ = out.shape
    program = compile_fused_mla_rope_kv_compress_nvfp4(
        c_kv.device.index, page_size, mma_sf=out_sf.ndim == 6, use_pdl=use_pdl
    )
    if planning():
        return
    with torch.cuda.device(c_kv.device):
        run_compiled(
            program,
            (
                *_pointers(tensors),
                Int32(m),
                Int64(pages * page_size),
                Int64(cos_sin_cache.shape[0]),
                Int64(c_kv.stride(0) * 2),
                Int64(k_rope.stride(0) * 2),
                Int64(out.stride(0)),
                Int64(out_sf.stride(0)),
                Float32(eps),
                current_cuda_stream(),
            ),
        )
