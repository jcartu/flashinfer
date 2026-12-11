"""Paged K/V cache append for the layer families ``paged_decode`` serves.

Each token's new K and V rows go to their page slot (vLLM slot mapping:
``page * page_size + offset``); negative and out-of-capacity slots are padded
CUDA-graph rows and are skipped.  Supported cache formats (``const_expr``):

* ``"bfloat16"``: copies 16-byte vectors (8 BF16 elements per thread).
* ``"float8_e4m3fn"``: stores ``e4m3(x / scale)`` (FP32 division, round to
  nearest, saturating) for 16 values per 16-byte store.
* ``"nvfp4_4o6k"``: quantizes each 16-element channel block in registers with
  zero warp shuffles and zero shared memory — 4-or-6 L1 MAE block scale
  selection for K and fixed ``max / 6`` block scale for V — storing 8 packed
  E2M1 bytes (``st_global_v2_u32``) into ``[pages, P, Hkv, D // 2]`` and 1
  E4M3 scale byte (``st_global_u8``) into ``[pages, P, Hkv, D // 16]``.
* ``"nvfp4_4o6kv"``: identical 4-tensor block-16 E2M1 + E4M3FN layout as
  ``"nvfp4_4o6k"``, applying 4-or-6 L1 MAE block scale selection to both K
  and V.

All page, slot and head offsets are Int64.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Uint8, Uint32, const_expr
from cutlass.cutlass_dsl import Int64

from b12x._lib.intrinsics.conversion import (
    cvt_e2m1x8_f32,
    cvt_f32_to_e4m3,
    cvt_f32x4_to_e4m3x4,
    f16x2_to_f32x2,
    fp4_decode_4bytes,
    fp8_e4m3_to_f32,
    fp8_e4m3_to_f32_and_rcp,
)
from b12x._lib.intrinsics.math import fabs_f32
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_v4_u32,
    st_global_u8,
    st_global_v2_u32,
    st_global_v4_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.packed import (
    bfloat2_habs2,
    bfloat2_hmax2,
    bfloat2_hmax_to_f32,
)

KV_WRITE_THREADS = 128
_NVFP4_KV_FORMATS = ("nvfp4_4o6k", "nvfp4_4o6kv")
_KV_FORMATS = ("bfloat16", "float8_e4m3fn", *_NVFP4_KV_FORMATS)


@cute.jit
def _unpack_bf16x2(word: Uint32):
    return u32_as_f32(word << Uint32(16)), u32_as_f32(word & Uint32(0xFFFF0000))


@cute.jit
def _quant_block16_nvfp4(xs, amax: Float32, denom: Float32):
    """Quantize 16 FP32 values using block scale = ``e4m3(amax * denom)``."""
    sf_u32 = cvt_f32_to_e4m3(amax * denom)
    # Prevent underflow to 0 on tiny nonzero blocks (smallest positive E4M3 subnormal is 0x01).
    if amax > Float32(0.0) and (sf_u32 & Uint32(0x7F)) == Uint32(0):
        sf_u32 = Uint32(1)
    inv_sf = fp8_e4m3_to_f32_and_rcp(sf_u32)
    w0 = cvt_e2m1x8_f32(
        xs[0] * inv_sf,
        xs[1] * inv_sf,
        xs[2] * inv_sf,
        xs[3] * inv_sf,
        xs[4] * inv_sf,
        xs[5] * inv_sf,
        xs[6] * inv_sf,
        xs[7] * inv_sf,
    )
    w1 = cvt_e2m1x8_f32(
        xs[8] * inv_sf,
        xs[9] * inv_sf,
        xs[10] * inv_sf,
        xs[11] * inv_sf,
        xs[12] * inv_sf,
        xs[13] * inv_sf,
        xs[14] * inv_sf,
        xs[15] * inv_sf,
    )
    return w0, w1, sf_u32


@cute.jit
def _block16_mae(xs, w0: Uint32, w1: Uint32, sf_u32: Uint32) -> Float32:
    """Compute exact 16-element L1 reconstruction error using ``fp4_decode_4bytes``."""
    sf = fp8_e4m3_to_f32(sf_u32)
    h0, h1, h2, h3 = fp4_decode_4bytes(w0)
    h4, h5, h6, h7 = fp4_decode_4bytes(w1)
    err = Float32(0.0)
    pairs = (h0, h1, h2, h3, h4, h5, h6, h7)
    for i in cutlass.range_constexpr(8):
        d0, d1 = f16x2_to_f32x2(pairs[i])
        err = err + fabs_f32(xs[2 * i] - d0 * sf) + fabs_f32(xs[2 * i + 1] - d1 * sf)
    return err


class PagedKVWriteKernel:
    """One CTA per token; each thread writes 8- or 16-element vectors of K then V rows."""

    def __init__(
        self,
        *,
        num_kv_heads: int,
        head_dim_k: int,
        head_dim_v: int,
        page_size: int,
        kv_fp8: bool = False,
        kv_format: str | None = None,
    ):
        if kv_format is None:
            kv_format = "float8_e4m3fn" if kv_fp8 else "bfloat16"
        if kv_format not in _KV_FORMATS:
            raise ValueError(
                f"kv_format must be one of {_KV_FORMATS}, got {kv_format!r}"
            )
        self.page_size = int(page_size)
        self.kv_format = kv_format
        self.kv_fp8 = kv_format == "float8_e4m3fn"
        self.kv_nvfp4 = kv_format in _NVFP4_KV_FORMATS
        self.kv_nvfp4_4o6v = kv_format == "nvfp4_4o6kv"
        # Source (BF16) elements per thread vector (16 for FP8/NVFP4, 8 for BF16).
        self.vec = 16 if (self.kv_fp8 or self.kv_nvfp4) else 8
        self.cache_elem_bytes = 1 if (self.kv_fp8 or self.kv_nvfp4) else 2
        if head_dim_k % self.vec or head_dim_v % self.vec:
            raise ValueError(
                f"head dims must be multiples of the {self.vec}-element vector"
            )
        self.k_vecs = head_dim_k // self.vec
        self.v_vecs = head_dim_v // self.vec
        self.vecs_per_head = self.k_vecs + self.v_vecs
        self.total_vecs = int(num_kv_heads) * self.vecs_per_head
        self.iters = -(-self.total_vecs // KV_WRITE_THREADS)

    @cute.jit
    def __call__(
        self,
        key: cute.Tensor,  # [T, Hkv, Dk] bf16, unit inner stride
        value: cute.Tensor,  # [T, Hkv, Dv] bf16, unit inner stride
        k_cache: cute.Tensor,  # [pages, P, Hkv, Dk] bf16/u8 or [pages, P, Hkv, Dk//2] u8
        v_cache: cute.Tensor,  # [pages, P, Hkv, Dv] bf16/u8 or [pages, P, Hkv, Dv//2] u8
        slot_mapping: cute.Tensor,  # [T] int64
        k_scale: cute.Tensor,  # [1] f32 (BF16/FP8) or [pages, P, Hkv, Dk//16] u8 (NVFP4)
        v_scale: cute.Tensor,  # [1] f32 (BF16/FP8) or [pages, P, Hkv, Dv//16] u8 (NVFP4)
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            key, value, k_cache, v_cache, slot_mapping, k_scale, v_scale
        ).launch(
            grid=(num_tokens, 1, 1),
            block=[KV_WRITE_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )

    @cute.kernel
    def kernel(
        self,
        key: cute.Tensor,
        value: cute.Tensor,
        k_cache: cute.Tensor,
        v_cache: cute.Tensor,
        slot_mapping: cute.Tensor,
        k_scale: cute.Tensor,
        v_scale: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        token_idx, _, _ = cute.arch.block_idx()
        token = Int64(token_idx)
        # Decode appends a handful of rows per layer, so the kernel is one
        # memory round trip plus its stores.  Everything that does not depend
        # on the slot (the slot itself, any FP8 scales and this thread's
        # source rows) is loaded before the slot is examined.
        slot = Int64(slot_mapping[token_idx])
        k_s = Float32(1.0)
        v_s = Float32(1.0)
        if const_expr(self.kv_fp8):
            k_s = Float32(k_scale[0])
            v_s = Float32(v_scale[0])
        k_src = get_ptr_as_int64(key, 0) + token * Int64(key.stride[0]) * Int64(2)
        v_src = get_ptr_as_int64(value, 0) + token * Int64(value.stride[0]) * Int64(2)
        heads = []
        is_key = []
        blks = []
        rows = []
        for it in cutlass.range_constexpr(self.iters):
            # Idle lanes of the last pass reload the final vector and never store.
            v = cutlass.min(
                Int32(tidx) + Int32(it * KV_WRITE_THREADS), Int32(self.total_vecs - 1)
            )
            head = v // Int32(self.vecs_per_head)
            j = v - head * Int32(self.vecs_per_head)
            k_part = j < Int32(self.k_vecs)
            blk = cutlass.select_(k_part, j, j - Int32(self.k_vecs))
            col = Int64(blk) * Int64(self.vec)
            src = cutlass.select_(
                k_part,
                k_src + (Int64(head) * Int64(key.stride[1]) + col) * Int64(2),
                v_src + (Int64(head) * Int64(value.stride[1]) + col) * Int64(2),
            )
            heads.append(head)
            is_key.append(k_part)
            blks.append(blk)
            rows.append(self._load(src))
        capacity = Int64(k_cache.shape[0]) * Int64(self.page_size)
        if (slot >= Int64(0)) & (slot < capacity):
            page = slot // Int64(self.page_size)
            offset = slot - page * Int64(self.page_size)
            eb = Int64(self.cache_elem_bytes)
            k_row = (
                get_ptr_as_int64(k_cache, 0)
                + (page * Int64(k_cache.stride[0]) + offset * Int64(k_cache.stride[1]))
                * eb
            )
            v_row = (
                get_ptr_as_int64(v_cache, 0)
                + (page * Int64(v_cache.stride[0]) + offset * Int64(v_cache.stride[1]))
                * eb
            )
            ks_row = Int64(0)
            vs_row = Int64(0)
            if const_expr(self.kv_nvfp4):
                ks_row = (
                    get_ptr_as_int64(k_scale, 0)
                    + page * Int64(k_scale.stride[0])
                    + offset * Int64(k_scale.stride[1])
                )
                vs_row = (
                    get_ptr_as_int64(v_scale, 0)
                    + page * Int64(v_scale.stride[0])
                    + offset * Int64(v_scale.stride[1])
                )
            dst_vec_elems = 8 if const_expr(self.kv_nvfp4) else self.vec
            for i in cutlass.range_constexpr(self.iters):
                if Int32(tidx) + Int32(i * KV_WRITE_THREADS) < Int32(self.total_vecs):
                    head64 = Int64(heads[i])
                    blk64 = Int64(blks[i])
                    dst_col = blk64 * Int64(dst_vec_elems)
                    dst = cutlass.select_(
                        is_key[i],
                        k_row + (head64 * Int64(k_cache.stride[2]) + dst_col) * eb,
                        v_row + (head64 * Int64(v_cache.stride[2]) + dst_col) * eb,
                    )
                    dst_sf = Int64(0)
                    if const_expr(self.kv_nvfp4):
                        dst_sf = cutlass.select_(
                            is_key[i],
                            ks_row + head64 * Int64(k_scale.stride[2]) + blk64,
                            vs_row + head64 * Int64(v_scale.stride[2]) + blk64,
                        )
                    self._store(
                        dst,
                        rows[i],
                        cutlass.select_(is_key[i], k_s, v_s),
                        is_key[i],
                        dst_sf,
                    )
        cute.arch.sync_threads()
        cute.arch.griddepcontrol_launch_dependents()

    def _load(self, src: Int64):
        """This thread's source vector: 8 BF16 values, or 16 for FP8 / NVFP4."""
        a0, a1, a2, a3 = ld_global_v4_u32(src)
        if const_expr(self.kv_fp8 or self.kv_nvfp4):
            b0, b1, b2, b3 = ld_global_v4_u32(src + Int64(16))
            return a0, a1, a2, a3, b0, b1, b2, b3
        return a0, a1, a2, a3

    def _store(self, dst: Int64, row, scale: Float32, is_k, dst_sf: Int64):
        if const_expr(self.kv_nvfp4):
            a0, a1, a2, a3, b0, b1, b2, b3 = row
            self._store_nvfp4(dst, dst_sf, a0, a1, a2, a3, b0, b1, b2, b3, is_k)
        elif const_expr(self.kv_fp8):
            a0, a1, a2, a3, b0, b1, b2, b3 = row
            st_global_v4_u32(
                dst,
                self._e4m3x4(a0, a1, scale),
                self._e4m3x4(a2, a3, scale),
                self._e4m3x4(b0, b1, scale),
                self._e4m3x4(b2, b3, scale),
            )
        else:
            a0, a1, a2, a3 = row
            st_global_v4_u32(dst, a0, a1, a2, a3)

    @cute.jit
    def _store_nvfp4(
        self,
        dst: Int64,
        dst_sf: Int64,
        a0: Uint32,
        a1: Uint32,
        a2: Uint32,
        a3: Uint32,
        b0: Uint32,
        b1: Uint32,
        b2: Uint32,
        b3: Uint32,
        is_k,
    ):
        m01 = bfloat2_hmax2(bfloat2_habs2(a0), bfloat2_habs2(a1))
        m23 = bfloat2_hmax2(bfloat2_habs2(a2), bfloat2_habs2(a3))
        m45 = bfloat2_hmax2(bfloat2_habs2(b0), bfloat2_habs2(b1))
        m67 = bfloat2_hmax2(bfloat2_habs2(b2), bfloat2_habs2(b3))
        amax = bfloat2_hmax_to_f32(
            bfloat2_hmax2(bfloat2_hmax2(m01, m23), bfloat2_hmax2(m45, m67))
        )
        x0, x1 = _unpack_bf16x2(a0)
        x2, x3 = _unpack_bf16x2(a1)
        x4, x5 = _unpack_bf16x2(a2)
        x6, x7 = _unpack_bf16x2(a3)
        x8, x9 = _unpack_bf16x2(b0)
        x10, x11 = _unpack_bf16x2(b1)
        x12, x13 = _unpack_bf16x2(b2)
        x14, x15 = _unpack_bf16x2(b3)
        xs = (
            x0,
            x1,
            x2,
            x3,
            x4,
            x5,
            x6,
            x7,
            x8,
            x9,
            x10,
            x11,
            x12,
            x13,
            x14,
            x15,
        )
        w0, w1, sf_u32 = _quant_block16_nvfp4(xs, amax, Float32(1.0 / 6.0))
        if const_expr(self.kv_nvfp4_4o6v):
            w0_4, w1_4, sf_4 = _quant_block16_nvfp4(xs, amax, Float32(1.0 / 4.0))
            use4 = _block16_mae(xs, w0_4, w1_4, sf_4) < _block16_mae(xs, w0, w1, sf_u32)
            w0 = Uint32(cutlass.select_(use4, w0_4, w0))
            w1 = Uint32(cutlass.select_(use4, w1_4, w1))
            sf_u32 = Uint32(cutlass.select_(use4, sf_4, sf_u32))
        elif is_k:
            w0_4, w1_4, sf_4 = _quant_block16_nvfp4(xs, amax, Float32(1.0 / 4.0))
            use4 = _block16_mae(xs, w0_4, w1_4, sf_4) < _block16_mae(xs, w0, w1, sf_u32)
            w0 = Uint32(cutlass.select_(use4, w0_4, w0))
            w1 = Uint32(cutlass.select_(use4, w1_4, w1))
            sf_u32 = Uint32(cutlass.select_(use4, sf_4, sf_u32))
        st_global_v2_u32(dst, w0, w1)
        st_global_u8(dst_sf, Uint8(sf_u32))

    @cute.jit
    def _e4m3x4(self, lo: Uint32, hi: Uint32, scale: Float32) -> Uint32:
        """Four BF16 values (two bf16x2 words, low half first) to packed E4M3."""
        top = Uint32(0xFFFF0000)
        return cvt_f32x4_to_e4m3x4(
            u32_as_f32(lo << Uint32(16)) / scale,
            u32_as_f32(lo & top) / scale,
            u32_as_f32(hi << Uint32(16)) / scale,
            u32_as_f32(hi & top) / scale,
        )


KV_WRITE_COMPILE_ID = "attention.paged_kv_write"
KV_WRITE_COMPILE_VERSION = 3


def kv_write_operands(kv_dtype: str):
    """Canonical 7-operand (name, rank, cutlass dtype, alignment) table for ``PagedKVWriteKernel``.

    NVFP4 stores use ``st_global_v2_u32`` (8 B) for packed data and
    ``st_global_u8`` (1 B) for scales, supporting any multiple-of-16 head dim.
    """
    if kv_dtype in _NVFP4_KV_FORMATS:
        return (
            ("key", 3, cutlass.BFloat16, 16),
            ("value", 3, cutlass.BFloat16, 16),
            ("k_cache", 4, cutlass.Uint8, 8),
            ("v_cache", 4, cutlass.Uint8, 8),
            ("slot_mapping", 1, cutlass.Int64, 8),
            ("k_scales", 4, cutlass.Uint8, 1),
            ("v_scales", 4, cutlass.Uint8, 1),
        )
    fp8 = kv_dtype == "float8_e4m3fn"
    return (
        ("key", 3, cutlass.BFloat16, 16),
        ("value", 3, cutlass.BFloat16, 16),
        ("k_cache", 4, cutlass.Uint8 if fp8 else cutlass.BFloat16, 16),
        ("v_cache", 4, cutlass.Uint8 if fp8 else cutlass.BFloat16, 16),
        ("slot_mapping", 1, cutlass.Int64, 8),
        ("k_scale", 1, cutlass.Float32, 4),
        ("v_scale", 1, cutlass.Float32, 4),
    )


def compile_paged_kv_write(
    *,
    kv_dtype: str,
    num_kv_heads: int,
    head_dim_k: int,
    head_dim_v: int,
    page_size: int,
    stream: cuda.CUstream,
):
    """Compile ``PagedKVWriteKernel`` under one canonical compile identity shared across ops."""
    from cutlass.cute.runtime import make_fake_tensor

    from b12x._lib.compiler import KernelCompileSpec
    from b12x._lib.compiler import compile as b12x_compile

    operands = tuple(
        make_fake_tensor(
            dtype,
            tuple(cute.sym_int(32) for _ in range(rank)),
            tuple(cute.sym_int(64) for _ in range(rank - 1)) + (1,),
            assumed_align=align,
        )
        for _, rank, dtype, align in kv_write_operands(kv_dtype)
    )
    return b12x_compile(
        PagedKVWriteKernel(
            num_kv_heads=num_kv_heads,
            head_dim_k=head_dim_k,
            head_dim_v=head_dim_v,
            page_size=page_size,
            kv_format=kv_dtype,
        ),
        *operands,
        cutlass.Int32(1),
        stream,
        compile_spec=KernelCompileSpec.from_key(
            KV_WRITE_COMPILE_ID,
            KV_WRITE_COMPILE_VERSION,
            (num_kv_heads, head_dim_k, head_dim_v, page_size, kv_dtype),
        ),
    )


__all__ = [
    "KV_WRITE_COMPILE_ID",
    "KV_WRITE_COMPILE_VERSION",
    "KV_WRITE_THREADS",
    "PagedKVWriteKernel",
    "compile_paged_kv_write",
    "kv_write_operands",
]
