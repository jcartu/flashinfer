# SPDX-License-Identifier: Apache-2.0
"""Experimental bidirectional BF16 attention with two NVFP4 products on SM12x.

Opt in with ``from b12x.attention.sage3_full_nvfp4 import run``. This is an
inference kernel, not an autograd operator. It uses the two-level probability
scaling of SageAttention3 (arXiv:2505.11594), without Q/K smoothing. Supply
finite activations in the NVFP4 block-scale range. Masked keys may be nonfinite.
"""

from __future__ import annotations

from contextlib import nullcontext
import os
from threading import RLock

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint8, Uint32, Uint64
from cutlass.cute.runtime import make_fake_stream
import torch

from b12x._lib.compile_plan import compile_only_launches_enabled, planning
from b12x._lib.compiler import KernelCompileSpec, compile as compile_cute, run_compiled
from b12x._lib.gating import default_is_supported
from b12x._lib.intrinsics.conversion import (
    cvt_f32_to_e4m3,
    cvt_fp32x2_to_e2m1x2,
    fp8_e4m3_to_f32,
    pack_f32x2_to_bf16x2,
)
from b12x._lib.intrinsics.math import div_rn_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    ld_global_u8,
    ld_global_u32,
    ld_global_v4_u32,
    st_global_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.mma import nvfp4_mma_m16n8k64_f32_e2m1
from b12x._lib.intrinsics.quantization import (
    bfloat2_to_float16,
    max_abs_16,
    quantize_and_pack_16_div_rn,
)
from b12x._lib.program_cache import register_program_cache
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pdl import parse_pdl_env, sm120_consumer_pdl_enabled
from b12x._lib.utils.pointers import make_ptr

_THREADS = 128
_TILE = 64
_P_RANGE = 448.0 * 6.0


@cute.jit
def _scale(amax):
    code = cvt_f32_to_e4m3(div_rn_f32(amax, Float32(6.0)))
    # A rounded-zero scale zeros the product in the MMA. Keep the divisor
    # nonzero even for an entirely masked group.
    return code, fmax_f32(fp8_e4m3_to_f32(code), Float32(2.0**-9))


@cute.jit
def _pack(values, words, scales, group):
    code, divisor = _scale(max_abs_16(values))
    bits = quantize_and_pack_16_div_rn(values, divisor)
    words[group * 2] = Uint32(bits)
    words[group * 2 + 1] = Uint32(bits >> Uint64(32))
    scales[group] = Uint8(code)


@cute.jit
def _scale_word(scales, start):
    word = Uint32(0)
    for i in cutlass.range_constexpr(4):
        word = word | (Uint32(scales[start + i]) << Uint32(8 * i))
    return word


@cute.jit
def _quad_max(x):
    x = fmax_f32(x, cute.arch.shuffle_sync_bfly(x, offset=1))
    return fmax_f32(x, cute.arch.shuffle_sync_bfly(x, offset=2))


@cute.jit
def _probabilities(scores, row: cutlass.Constexpr, c, maxima, sums, p, ps):
    # Each lane owns two adjacent logits per n8. Normalize at the tile's
    # own maximum, not the running maximum: a later, smaller tile still gets
    # the full E4M3 scale range. The denominator uses unrounded probabilities.
    peak = Float32(-1.0e30)
    for i in cutlass.range_constexpr(16):
        peak = fmax_f32(peak, scores[row * 16 + i])
    peak = _quad_max(peak)
    new_max = fmax_f32(maxima[row], peak)
    old_weight = cute.math.exp(maxima[row] - new_max, fastmath=True)
    weight = cute.math.exp(peak - new_max, fastmath=True)
    maxima[row] = new_max
    total = Float32(0.0)
    scale_word = Uint32(0)
    for g in cutlass.range_constexpr(4):
        block_max = Float32(0.0)
        for i in cutlass.range_constexpr(4):
            idx = row * 16 + g * 4 + i
            prob = cute.math.exp(scores[idx] - peak, fastmath=True)
            total = total + prob
            scores[idx] = prob * Float32(_P_RANGE)
            block_max = fmax_f32(block_max, scores[idx])
        code, divisor = _scale(_quad_max(block_max))
        scale_word = scale_word | (code << Uint32(8 * g))
        for j in cutlass.range_constexpr(2):
            idx = row * 16 + g * 4 + j * 2
            byte = cvt_fp32x2_to_e2m1x2(
                div_rn_f32(scores[idx], divisor), div_rn_f32(scores[idx + 1], divisor)
            )
            # Transpose the four lane bytes into one k8 word. Lane c takes
            # word c of each k32 half of the next A fragment.
            word = byte << Uint32(8 * c)
            word = word | cute.arch.shuffle_sync_bfly(word, offset=1)
            word = word | cute.arch.shuffle_sync_bfly(word, offset=2)
            if c == (g % 2) * 2 + j:
                p[row + 2 * (g // 2)] = word
    ps[row] = scale_word
    total = total + cute.arch.shuffle_sync_bfly(total, offset=1)
    total = total + cute.arch.shuffle_sync_bfly(total, offset=2)
    sums[row] = old_weight * sums[row] + weight * total
    return old_weight, div_rn_f32(weight, Float32(_P_RANGE))


class FusedSage3FullNvfp4DiffusionAttnKernel:
    """Four warps share K and transposed V. Each warp owns 16 query rows."""

    def __init__(self, head_dim: int, masked: bool, use_pdl: bool):
        self.d = head_dim
        self.masked = masked
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self,
        q: cute.Pointer,
        k: cute.Pointer,
        v: cute.Pointer,
        mask: cute.Pointer,
        out: cute.Pointer,
        batch: Int32,
        heads: Int32,
        m: Int32,
        n: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(q, k, v, mask, out, m, n).launch(
            grid=((m + _TILE - 1) // _TILE, heads, batch),
            block=(_THREADS, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def _stage_rows(
        self, base, start, length, valid, words, scales, query: cutlass.Constexpr
    ):
        tid, _, _ = cute.arch.thread_idx()
        for step in cutlass.range(_TILE * self.d // (16 * _THREADS), unroll=1):
            group = tid + step * _THREADS
            row = group // (self.d // 16)
            live = start + row < length
            if cutlass.const_expr(not query):
                live = valid[row] != 0
            pairs = cute.make_rmem_tensor((8,), Uint32)
            pairs.fill(Uint32(0))
            if live:
                addr = base + Int64(group * 32)
                for j in cutlass.range_constexpr(2):
                    a, b, c, d = ld_global_v4_u32(addr + Int64(16 * j))
                    (
                        pairs[4 * j],
                        pairs[4 * j + 1],
                        pairs[4 * j + 2],
                        pairs[4 * j + 3],
                    ) = a, b, c, d
            _pack(bfloat2_to_float16(pairs, Float32(1.0)), words, scales, group)

    @cute.jit
    def _stage_values(self, base, valid, words, scales):
        # Neighboring lanes read consecutive BF16 pairs. Each thread packs
        # two columns along the token axis, not along the channel axis.
        tid, _, _ = cute.arch.thread_idx()
        for step in cutlass.range(2 * self.d // _THREADS, unroll=1):
            pair = tid + step * _THREADS
            group = pair // (self.d // 2)
            col = (pair % (self.d // 2)) * 2
            lo = cute.make_rmem_tensor((16,), Float32)
            hi = cute.make_rmem_tensor((16,), Float32)
            for i in cutlass.range_constexpr(16):
                row = group * 16 + i
                x = Uint32(0)
                if valid[row] != 0:
                    x = ld_global_u32(base + Int64((row * self.d + col) * 2))
                lo[i] = u32_as_f32(x << Uint32(16))
                hi[i] = u32_as_f32(x & Uint32(0xFFFF0000))
            _pack(lo, words, scales, col * 4 + group)
            _pack(hi, words, scales, (col + 1) * 4 + group)

    @cute.jit
    def _qk(self, q, qs, k, ks, valid, r, c):
        scores = cute.make_rmem_tensor((32,), Float32)
        for j in cutlass.range_constexpr(8):
            a, b, x, y = Float32(0), Float32(0), Float32(0), Float32(0)
            for h in cutlass.range_constexpr(self.d // 64):
                offset = (8 * j + r) * (self.d // 8) + 8 * h
                a, b, x, y = nvfp4_mma_m16n8k64_f32_e2m1(
                    a,
                    b,
                    x,
                    y,
                    q[4 * h],
                    q[4 * h + 1],
                    q[4 * h + 2],
                    q[4 * h + 3],
                    k[offset + c],
                    k[offset + c + 4],
                    qs[h],
                    _scale_word(ks, offset // 2),
                )
            factor = Float32(self.d**-0.5)
            scores[2 * j], scores[2 * j + 1] = a * factor, b * factor
            scores[16 + 2 * j], scores[17 + 2 * j] = x * factor, y * factor
            for i in cutlass.range_constexpr(2):
                if valid[8 * j + 2 * c + i] == 0:
                    scores[2 * j + i] = Float32(float("-inf"))
                    scores[16 + 2 * j + i] = Float32(float("-inf"))
        return scores

    @cute.jit
    def _pv(self, p, ps, v, vs, r, c, acc, old, weight):
        sf = ps[0]
        if (c & 1) != 0:
            sf = ps[1]
        for j in cutlass.range_constexpr(self.d // 8):
            col = j * 8 + r
            a, b, x, y = nvfp4_mma_m16n8k64_f32_e2m1(
                Float32(0),
                Float32(0),
                Float32(0),
                Float32(0),
                p[0],
                p[1],
                p[2],
                p[3],
                v[col * 8 + c],
                v[col * 8 + c + 4],
                sf,
                _scale_word(vs, col * 4),
            )
            acc[4 * j] = old[0] * acc[4 * j] + weight[0] * a
            acc[4 * j + 1] = old[0] * acc[4 * j + 1] + weight[0] * b
            acc[4 * j + 2] = old[1] * acc[4 * j + 2] + weight[1] * x
            acc[4 * j + 3] = old[1] * acc[4 * j + 3] + weight[1] * y

    @cute.kernel
    def kernel(
        self,
        q: cute.Pointer,
        k: cute.Pointer,
        v: cute.Pointer,
        mask: cute.Pointer,
        out: cute.Pointer,
        m: Int32,
        n: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bx, head, batch = cute.arch.block_idx()
        _, heads, _ = cute.arch.grid_dim()
        bh = Int64(batch) * Int64(heads) + Int64(head)
        start = bx * _TILE
        q_offset = (bh * Int64(m) + Int64(start)) * Int64(2 * self.d)
        r, c = (tid % 32) // 4, tid % 4
        row = (tid // 32) * 16 + r
        smem = cutlass.memory.SmemAllocator()
        data_layout = cute.make_layout((_TILE * self.d // 8,))
        sf_layout = cute.make_layout((_TILE * self.d // 16,))
        words = smem.allocate_tensor(Uint32, data_layout, byte_alignment=16)
        scales = smem.allocate_tensor(Uint8, sf_layout, byte_alignment=16)
        values = smem.allocate_tensor(Uint32, data_layout, byte_alignment=16)
        vs = smem.allocate_tensor(Uint8, sf_layout, byte_alignment=16)
        valid = smem.allocate_tensor(
            Int32, cute.make_layout((_TILE,)), byte_alignment=4
        )
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        self._stage_rows(
            Int64(q.toint()) + q_offset, start, m, valid, words, scales, True
        )
        cute.arch.sync_threads()
        # Keep Q across tiles and recycle its shared storage for K. A scale
        # words for the two m8 halves come from lanes 4*r and 4*r+1.
        qa = cute.make_rmem_tensor((self.d // 16,), Uint32)
        qs = cute.make_rmem_tensor((self.d // 64,), Uint32)
        for h in cutlass.range_constexpr(self.d // 64):
            for i in cutlass.range_constexpr(4):
                qa[h * 4 + i] = words[
                    (row + 8 * (i % 2)) * (self.d // 8) + h * 8 + (i // 2) * 4 + c
                ]
            qs[h] = _scale_word(scales, (row + 8 * (c & 1)) * (self.d // 16) + h * 4)
        acc = cute.make_rmem_tensor((self.d // 2,), Float32)
        maxima = cute.make_rmem_tensor((2,), Float32)
        sums = cute.make_rmem_tensor((2,), Float32)
        acc.fill(Float32(0))
        maxima.fill(Float32(-1.0e30))
        sums.fill(Float32(0))
        for tile in cutlass.range((n + _TILE - 1) // _TILE, unroll=1):
            cute.arch.sync_threads()
            key = tile * _TILE
            if tid < _TILE:
                live = Int32(0)
                if key + tid < n:
                    live = Int32(1)
                    if cutlass.const_expr(self.masked):
                        addr = (
                            Int64(mask.toint())
                            + Int64(batch) * Int64(n)
                            + Int64(key + tid)
                        )
                        live = Int32(ld_global_u8(addr))
                valid[tid] = live
            cute.arch.sync_threads()
            offset = (bh * Int64(n) + Int64(key)) * Int64(2 * self.d)
            self._stage_rows(
                Int64(k.toint()) + offset, key, n, valid, words, scales, False
            )
            self._stage_values(Int64(v.toint()) + offset, valid, values, vs)
            cute.arch.sync_threads()
            scores = self._qk(qa, qs, words, scales, valid, r, c)
            p = cute.make_rmem_tensor((4,), Uint32)
            p.fill(Uint32(0))
            ps = cute.make_rmem_tensor((2,), Uint32)
            old = cute.make_rmem_tensor((2,), Float32)
            weight = cute.make_rmem_tensor((2,), Float32)
            for i in cutlass.range_constexpr(2):
                old[i], weight[i] = _probabilities(scores, i, c, maxima, sums, p, ps)
            self._pv(p, ps, values, vs, r, c, acc, old, weight)
        for i in cutlass.range_constexpr(2):
            if start + row + 8 * i < m:
                inv = div_rn_f32(Float32(1), fmax_f32(sums[i], Float32(1)))
                base = (
                    Int64(out.toint())
                    + q_offset
                    + Int64(((row + 8 * i) * self.d + 2 * c) * 2)
                )
                for j in cutlass.range_constexpr(self.d // 8):
                    pair = pack_f32x2_to_bf16x2(
                        acc[4 * j + 2 * i] * inv, acc[4 * j + 2 * i + 1] * inv
                    )
                    st_global_u32(base + Int64(j * 16), pair)
        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


_LOCK = RLock()
_CACHE: dict[tuple[int, int, bool, bool], object] = {}
register_program_cache(_CACHE, lock=_LOCK)


def is_supported(device=None) -> bool:
    return default_is_supported(device)


def _arguments(addresses, batch, heads, m, n, stream):
    pointers = tuple(
        make_ptr(Uint8, addr, cutlass.AddressSpace.gmem, assumed_align=align)
        for addr, align in zip(addresses, (16, 16, 4, 1, 4), strict=True)
    )
    return (*pointers, Int32(batch), Int32(heads), Int32(m), Int32(n), stream)


def _compile_device(d, masked, use_pdl, stream):
    spec = KernelCompileSpec.from_fields(
        "attention.sage3_full_nvfp4",
        1,
        ("head_dim", d),
        ("masked", masked),
        ("use_pdl", use_pdl),
    )
    return compile_cute(
        FusedSage3FullNvfp4DiffusionAttnKernel(d, masked, use_pdl),
        *_arguments((16,) * 5, 1, 1, 1, 1, stream),
        compile_spec=spec,
    )


def _resolve_program(ordinal, d, masked, use_pdl, stream):
    if planning():
        # Always record the request, even if execution has a warm handle.
        # Never install a deferred carrier in the execution cache.
        return _compile_device(d, masked, use_pdl, stream)
    key = (ordinal, d, masked, use_pdl)
    with _LOCK:
        cached = _CACHE.get(key)
    if cached is not None:
        return cached
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("warm up sage3_full_nvfp4 before CUDA graph capture")
    compiled = _compile_device(d, masked, use_pdl, stream)
    with _LOCK:
        return _CACHE.setdefault(key, compiled)


def _pdl(dev, use_pdl):
    if use_pdl is not None:
        if type(use_pdl) is not bool:
            raise TypeError("use_pdl must be bool or None")
        return use_pdl
    if planning():
        # The offline target already specifies SM12x. Do not probe the host.
        return bool(parse_pdl_env(os.getenv("B12X_SM120_CONSUMER_PDL")))
    return sm120_consumer_pdl_enabled(dev, default=False)


def compile(
    head_dim: int, *, device: int, masked: bool = False, use_pdl: bool | None = None
):
    """Warm one specialization or return its deferred program during planning."""
    if type(device) is not int or not 0 <= device <= 127:
        raise ValueError("device must be an integer CUDA ordinal in [0, 127]")
    if type(head_dim) is not int or head_dim not in (64, 128):
        raise ValueError("head_dim must be 64 or 128")
    if type(masked) is not bool:
        raise TypeError("masked must be bool")
    dev = torch.device("cuda", device)
    if not planning() and not is_supported(dev):
        raise RuntimeError("sage3_full_nvfp4 requires SM120 or SM121")
    device_ctx = nullcontext() if planning() else torch.cuda.device(dev)
    with device_ctx:
        stream = make_fake_stream() if planning() else current_cuda_stream()
        return _resolve_program(device, head_dim, masked, _pdl(dev, use_pdl), stream)


def _validate(q, k, v, key_valid, out):
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError("expected [batch, heads, tokens, head_dim]")
    batch, heads, m, d = q.shape
    n = k.shape[2]
    if d not in (64, 128) or k.shape != (batch, heads, n, d) or v.shape != k.shape:
        raise ValueError("incompatible Q/K/V shapes or head_dim not in {64, 128}")
    if max(batch, heads) > 65535 or max(m, n) > 2**31 - _TILE:
        raise ValueError("attention shape exceeds launch limits")
    if key_valid is not None and key_valid.shape != (batch, n):
        raise ValueError("key_valid must have shape [batch, keys]")
    if out is not None and out.shape != q.shape:
        raise ValueError("out must have the query shape")
    fake = hasattr(q, "fake_mode")
    for name, tensor, align in (
        ("q", q, 16),
        ("k", k, 16),
        ("v", v, 4),
        ("key_valid", key_valid, 1),
        ("out", out, 4),
    ):
        if tensor is None:
            continue
        dtype = torch.bool if name == "key_valid" else torch.bfloat16
        if tensor.dtype != dtype:
            raise TypeError(f"{name} must have dtype {dtype}")
        if tensor.device != q.device or not tensor.is_contiguous() or tensor.is_neg():
            raise ValueError(
                f"{name} must be contiguous on the query device without a negative view bit"
            )
        start = (
            tensor.storage_offset() * tensor.element_size()
            if fake
            else tensor.data_ptr()
        )
        if tensor.numel() and start % align:
            raise ValueError(f"{name} must be {align}-byte aligned")
        # Read-only inputs may share storage. Only the output is mutated.
        if name != "out" and out is not None and tensor.numel() and out.numel():
            if fake and tensor.untyped_storage() is not out.untyped_storage():
                continue
            dst = out.storage_offset() * out.element_size() if fake else out.data_ptr()
            if start < dst + out.nbytes and dst < start + tensor.nbytes:
                raise ValueError(f"out overlaps {name}")
    return batch, heads, m, n, d


def run(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    key_valid: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    use_pdl: bool | None = None,
) -> torch.Tensor:
    """Attend over all keys at scale ``head_dim**-0.5`` in a single launch.

    Q is contiguous BF16 [B,H,M,D], K/V are [B,H,N,D], D is 64 or 128.
    Q/K require 16-byte alignment, V and output require 4. A contiguous
    boolean [B,N] mask selects valid keys across heads. Empty or fully masked
    key sets yield zeros. Output has Q's shape and dtype and must not overlap
    any input. Warm the D, mask presence and PDL combination before capture.
    """
    if not q.is_cuda:
        raise ValueError("expected CUDA inputs")
    batch, heads, m, n, d = _validate(q, k, v, key_valid, out)
    dev = q.device
    if not planning() and not is_supported(dev):
        raise RuntimeError("sage3_full_nvfp4 requires SM120 or SM121")
    if out is None:
        out = torch.empty_like(q)
    if not batch or not heads or not m:
        return out
    device_ctx = nullcontext() if planning() else torch.cuda.device(dev)
    with device_ctx:
        stream = make_fake_stream() if planning() else current_cuda_stream()
        program = _resolve_program(
            dev.index, d, key_valid is not None, _pdl(dev, use_pdl), stream
        )
        if not planning():
            if compile_only_launches_enabled():
                run_compiled(program, ())
            else:
                addresses = (
                    q.data_ptr(),
                    k.data_ptr(),
                    v.data_ptr(),
                    0 if key_valid is None else key_valid.data_ptr(),
                    out.data_ptr(),
                )
                run_compiled(program, _arguments(addresses, batch, heads, m, n, stream))
    return out


__all__ = ["FusedSage3FullNvfp4DiffusionAttnKernel", "compile", "is_supported", "run"]
