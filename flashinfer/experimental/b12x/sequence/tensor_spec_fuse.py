"""SM120 single-launch speculative verify, rejection-sample, and KV-commit megakernel.

``TensorSpecFuseKernel`` fuses the multi-kernel speculative decode verification
chain (per-position candidate sorting, temperature scaling, tie-preserving top-k,
softmax, top-p, min-p filtering, greedy or stochastic rejection sampling with
exact Philox-4x32-10 or SplitMix64 RNG, residual/bonus token drawing, mid-burst
EOS and ``max_new_tokens`` clipping, KV-slot tail masking, and sequence metadata
commit) into a single PDL-ready CuTe-DSL launch with zero intermediate HBM
round-trips.

Each CTA (64 threads = 2 warps) owns one batch row ``row = blockIdx.x`` across
all ``W`` speculative positions (``1 <= W <= 16``) and up to ``K <= 64`` target
candidates per position, keeping the filtered ``[W, 64]`` target distribution
entirely in shared memory (~10 KiB at ``W=16, K=64``).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.intrinsics.math import div_rn_f32, fmax_f32, fmin_f32
from b12x._lib.program_cache import program_cache
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x._lib.utils.pointers import make_ptr
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen

SPEC_FUSE_MAX_WIDTH = 16
SPEC_FUSE_MAX_TOPK = 64
SPEC_FUSE_MAX_DRAFT_SUPPORT = 64
SPEC_FUSE_MAX_EOS = 16
SPEC_FUSE_BLOCK_THREADS = 64

STATUS_RUNNING = 0
STATUS_FINISHED = 1
STATUS_ERROR = 2

RNG_MODES = ("philox", "splitmix64")
RngMode = Literal["philox", "splitmix64"]

# Largest float32 strictly below 1.0 (1.0 - 2^-24).
_MAX_UNIFORM_F32 = 0.9999999403953552
_INV_2_POW_32 = 2.3283064365386963e-10
_PROB_MASS_TOL = 1e-4

_PHILOX_M0 = 0xD2511F53
_PHILOX_M1 = 0xCD9E8D57
_PHILOX_W0 = 0x9E3779B9
_PHILOX_W1 = 0xBB67AE85

_COMPILE_VERSION = 1

_DTYPES = {
    torch.float32: Float32,
    torch.bfloat16: BFloat16,
    torch.int32: Int32,
    torch.int64: Int64,
}


# =============================================================================
# Exact IEEE-754 Bit-Level and Stateless RNG PTX Intrinsics
# =============================================================================


@dsl_user_op
def _f32_to_u32(val: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(val).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _u32_to_f32(bits: Uint32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(bits).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _u32_to_f32_rn(bits: Uint32, *, loc=None, ip=None) -> Float32:
    """Unsigned 32-bit integer to IEEE round-to-nearest-even float32."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(bits).ir_value(loc=loc, ip=ip)],
            "cvt.rn.f32.u32 $0, $1;",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _scaled_delta_f64_ptx(
    lane_raw: Float32,
    top1_raw: Float32,
    temperature: Float32,
    *,
    loc=None,
    ip=None,
) -> Float32:
    """FP64 overflow fallback for ``(lane_raw - top1_raw) / temperature``."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Float32(lane_raw).ir_value(loc=loc, ip=ip),
                Float32(top1_raw).ir_value(loc=loc, ip=ip),
                Float32(temperature).ir_value(loc=loc, ip=ip),
            ],
            """{
                .reg .f64 d_a, d_b, d_t, d_diff, d_q;
                cvt.f64.f32 d_a, $1;
                cvt.f64.f32 d_b, $2;
                cvt.f64.f32 d_t, $3;
                sub.rn.f64 d_diff, d_a, d_b;
                div.rn.f64 d_q, d_diff, d_t;
                cvt.rn.f32.f64 $0, d_q;
            }""",
            "=f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _mul_hi_u32(a: Uint32, b: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(a).ir_value(loc=loc, ip=ip), Uint32(b).ir_value(loc=loc, ip=ip)],
            "mul.hi.u32 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _mul_lo_u32(a: Uint32, b: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(a).ir_value(loc=loc, ip=ip), Uint32(b).ir_value(loc=loc, ip=ip)],
            "mul.lo.u32 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _unpack_i64_to_u32_pair(val: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int64(val).ir_value(loc=loc, ip=ip)],
        "mov.b64 {$0, $1}, $2;",
        "=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _splitmix64_u32_ptx(seed: Int64, counter: Int64, *, loc=None, ip=None) -> Uint32:
    """Bit-exact SplitMix64 returning the top 32 unsigned bits."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Int64(seed).ir_value(loc=loc, ip=ip),
                Int64(counter).ir_value(loc=loc, ip=ip),
            ],
            """{
                .reg .u64 z, t, c;
                mul.lo.u64 c, $2, 0x9E3779B97F4A7C15U;
                add.u64 z, $1, c;
                shr.b64 t, z, 30;
                xor.b64 z, z, t;
                mul.lo.u64 z, z, 0xBF58476D1CE4E5B9U;
                shr.b64 t, z, 27;
                xor.b64 z, z, t;
                mul.lo.u64 z, z, 0x94D049BB133111EBU;
                shr.b64 t, z, 31;
                xor.b64 z, z, t;
                shr.b64 z, z, 32;
                cvt.u32.u64 $0, z;
            }""",
            "=r,l,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _philox4x32_10_u32_device(seed: Int64, counter: Int64) -> Uint32:
    """Bit-exact Philox4x32-10 matching Triton ``tl.philox(seed, lo, hi, 0, 0)``."""
    k0, k1 = _unpack_i64_to_u32_pair(seed)
    c0, c1 = _unpack_i64_to_u32_pair(counter)
    c2 = Uint32(0)
    c3 = Uint32(0)
    m0 = Uint32(_PHILOX_M0)
    m1 = Uint32(_PHILOX_M1)
    w0 = Uint32(_PHILOX_W0)
    w1 = Uint32(_PHILOX_W1)
    for _ in cutlass.range_constexpr(10):
        hi0 = _mul_hi_u32(m0, c0)
        lo0 = _mul_lo_u32(m0, c0)
        hi1 = _mul_hi_u32(m1, c2)
        lo1 = _mul_lo_u32(m1, c2)
        c0 = hi1 ^ c1 ^ k0
        c1 = lo1
        c2 = hi0 ^ c3 ^ k1
        c3 = lo0
        k0 = k0 + w0
        k1 = k1 + w1
    return c0


@cute.jit
def _rng_uniform_device(
    seed: Int64,
    counter: Int64,
    use_splitmix: cutlass.Constexpr[bool],
) -> Float32:
    bits = (
        _splitmix64_u32_ptx(seed, counter)
        if cutlass.const_expr(use_splitmix)
        else _philox4x32_10_u32_device(seed, counter)
    )
    u = (_u32_to_f32_rn(bits) + Float32(0.5)) * Float32(_INV_2_POW_32)
    return fmin_f32(u, Float32(_MAX_UNIFORM_F32))


@cute.jit
def _is_finite_f32(val: Float32) -> Int32:
    bits = _f32_to_u32(val)
    return Int32(1) if (bits & Uint32(0x7F800000)) != Uint32(0x7F800000) else Int32(0)


@cute.jit
def _is_nan_or_pos_inf_f32(val: Float32) -> Int32:
    bits = _f32_to_u32(val)
    is_nan = (bits & Uint32(0x7FFFFFFF)) > Uint32(0x7F800000)
    is_pos_inf = bits == Uint32(0x7F800000)
    return Int32(1) if (is_nan or is_pos_inf) else Int32(0)


# =============================================================================
# CPU / Python Bit-Exact RNG and Reference Oracle
# =============================================================================


def philox4x32_10_u32_cpu(seed: int, counter: int) -> int:
    """Pure-Python bit-exact Philox4x32-10 returning the first 32-bit word."""
    s = seed & 0xFFFFFFFFFFFFFFFF
    c = counter & 0xFFFFFFFFFFFFFFFF
    k0 = s & 0xFFFFFFFF
    k1 = (s >> 32) & 0xFFFFFFFF
    c0 = c & 0xFFFFFFFF
    c1 = (c >> 32) & 0xFFFFFFFF
    c2 = 0
    c3 = 0
    for _ in range(10):
        p0 = _PHILOX_M0 * c0
        hi0 = (p0 >> 32) & 0xFFFFFFFF
        lo0 = p0 & 0xFFFFFFFF
        p1 = _PHILOX_M1 * c2
        hi1 = (p1 >> 32) & 0xFFFFFFFF
        lo1 = p1 & 0xFFFFFFFF
        c0 = (hi1 ^ c1 ^ k0) & 0xFFFFFFFF
        c1 = lo1
        c2 = (hi0 ^ c3 ^ k1) & 0xFFFFFFFF
        c3 = lo0
        k0 = (k0 + _PHILOX_W0) & 0xFFFFFFFF
        k1 = (k1 + _PHILOX_W1) & 0xFFFFFFFF
    return c0


def splitmix64_u32_cpu(seed: int, counter: int) -> int:
    """Pure-Python bit-exact SplitMix64 returning the top 32 unsigned bits."""
    s = seed & 0xFFFFFFFFFFFFFFFF
    c = counter & 0xFFFFFFFFFFFFFFFF
    z = (s + ((c * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF
    return (z >> 32) & 0xFFFFFFFF


def _u32_to_uniform_f32_cpu(bits: int) -> float:
    b_f = torch.tensor(float(bits & 0xFFFFFFFF), dtype=torch.float32)
    u = (b_f + torch.tensor(0.5, dtype=torch.float32)) * torch.tensor(
        _INV_2_POW_32, dtype=torch.float32
    )
    return float(min(float(u.item()), _MAX_UNIFORM_F32))


def rng_uniform_cpu(seed: int, counter: int, rng_mode: RngMode = "philox") -> float:
    """Bit-exact CPU uniform in (0, 1) matching ``_rng_uniform_device``."""
    if rng_mode == "philox":
        return _u32_to_uniform_f32_cpu(philox4x32_10_u32_cpu(seed, counter))
    if rng_mode == "splitmix64":
        return _u32_to_uniform_f32_cpu(splitmix64_u32_cpu(seed, counter))
    raise ValueError(f"unsupported rng_mode {rng_mode!r}, expected one of {RNG_MODES}")


# =============================================================================
# SM120 Single-Launch Fused Speculative Verify + Rejection + KV-Commit Kernel
# =============================================================================


class TensorSpecFuseKernel:
    """Single-launch SM120 CuTe-DSL speculative verification and commit megakernel.

    Block layout: 64 threads (2 warps) per CTA, 1 CTA per batch row ``b in [0, B)``.
    Thread ``tx in [0, 64)`` owns candidate lane ``tx`` during in-SMEM sorting,
    top-k/top-p/min-p filtering, renormalization, draft lookup, residual
    resampling, and CDF selection.
    """

    def __init__(
        self,
        width: int,
        k_target: int,
        s_draft: int,
        max_eos: int,
        logit_dtype: str = "float32",
        *,
        has_draft_probs: bool = True,
        rng_mode: RngMode = "philox",
        use_pdl: bool = False,
    ):
        if not 1 <= int(width) <= SPEC_FUSE_MAX_WIDTH:
            raise ValueError(
                f"width must be in [1, {SPEC_FUSE_MAX_WIDTH}], got {width}"
            )
        if not 1 <= int(k_target) <= SPEC_FUSE_MAX_TOPK:
            raise ValueError(
                f"k_target must be in [1, {SPEC_FUSE_MAX_TOPK}], got {k_target}"
            )
        if not 1 <= int(s_draft) <= SPEC_FUSE_MAX_DRAFT_SUPPORT:
            raise ValueError(
                f"s_draft must be in [1, {SPEC_FUSE_MAX_DRAFT_SUPPORT}], got {s_draft}"
            )
        if not 0 <= int(max_eos) <= SPEC_FUSE_MAX_EOS:
            raise ValueError(
                f"max_eos must be in [0, {SPEC_FUSE_MAX_EOS}], got {max_eos}"
            )
        if logit_dtype not in ("float32", "bfloat16"):
            raise ValueError(
                f"logit_dtype must be 'float32' or 'bfloat16', got {logit_dtype!r}"
            )
        if rng_mode not in RNG_MODES:
            raise ValueError(f"rng_mode must be in {RNG_MODES}, got {rng_mode!r}")
        self.width = int(width)
        self.k_target = int(k_target)
        self.s_draft = int(s_draft)
        self.max_eos = int(max_eos)
        self.logit_dtype = str(logit_dtype)
        self.has_draft_probs = bool(has_draft_probs)
        self.rng_mode = str(rng_mode)
        self.use_splitmix = self.rng_mode == "splitmix64"
        self.use_pdl = bool(use_pdl)

    def _shared_storage_cls(self):
        class SharedStorage:
            pass

        SharedStorage.__annotations__ = {
            "t_ids": cute.struct.Align[
                cute.struct.MemRange[Int32, self.width * SPEC_FUSE_BLOCK_THREADS], 16
            ],
            "t_probs": cute.struct.Align[
                cute.struct.MemRange[Float32, self.width * SPEC_FUSE_BLOCK_THREADS], 16
            ],
            "t_valid": cute.struct.Align[cute.struct.MemRange[Int32, self.width], 16],
            "sort_scores": cute.struct.Align[
                cute.struct.MemRange[Float32, SPEC_FUSE_BLOCK_THREADS], 16
            ],
            "sort_ids": cute.struct.Align[
                cute.struct.MemRange[Int32, SPEC_FUSE_BLOCK_THREADS], 16
            ],
            "sort_valid": cute.struct.Align[
                cute.struct.MemRange[Int32, SPEC_FUSE_BLOCK_THREADS], 16
            ],
            "d_ids": cute.struct.Align[
                cute.struct.MemRange[Int32, SPEC_FUSE_BLOCK_THREADS], 16
            ],
            "d_probs": cute.struct.Align[
                cute.struct.MemRange[Float32, SPEC_FUSE_BLOCK_THREADS], 16
            ],
            "red_f32": cute.struct.Align[
                cute.struct.MemRange[Float32, SPEC_FUSE_BLOCK_THREADS], 16
            ],
            "red_i32": cute.struct.Align[
                cute.struct.MemRange[Int32, SPEC_FUSE_BLOCK_THREADS], 16
            ],
            "emitted": cute.struct.Align[cute.struct.MemRange[Int32, self.width], 16],
        }
        return cute.struct(SharedStorage)

    @cute.jit
    def __call__(
        self,
        target_logits: cute.Pointer,
        target_ids: cute.Pointer,
        draft_token_ids: cute.Pointer,
        draft_support_ids: cute.Pointer,
        draft_support_probs: cute.Pointer,
        temperatures: cute.Pointer,
        top_ps: cute.Pointer,
        min_ps: cute.Pointer,
        top_ks: cute.Pointer,
        seeds: cute.Pointer,
        rng_offsets: cute.Pointer,
        offered_drafts: cute.Pointer,
        proposed_kv_slots: cute.Pointer,
        kv_lengths: cute.Pointer,
        generated_tokens: cute.Pointer,
        max_new_tokens: cute.Pointer,
        eos_ids: cute.Pointer,
        eos_counts: cute.Pointer,
        next_pending_token: cute.Pointer,
        out_emitted_tokens: cute.Pointer,
        out_accepted_drafts: cute.Pointer,
        out_emitted_count: cute.Pointer,
        out_bonus_emitted: cute.Pointer,
        out_committed_kv_slots: cute.Pointer,
        out_valid: cute.Pointer,
        out_status: cute.Pointer,
        out_survival: cute.Pointer,
        batch_size: Int32,
        vocab_size: Int32,
        stream: cuda.CUstream,
    ):
        flat = cute.make_layout((Int64(1) << Int64(40),))
        launch_call = self.kernel(
            cute.make_tensor(target_logits, flat),
            cute.make_tensor(target_ids, flat),
            cute.make_tensor(draft_token_ids, flat),
            cute.make_tensor(draft_support_ids, flat),
            cute.make_tensor(draft_support_probs, flat),
            cute.make_tensor(temperatures, flat),
            cute.make_tensor(top_ps, flat),
            cute.make_tensor(min_ps, flat),
            cute.make_tensor(top_ks, flat),
            cute.make_tensor(seeds, flat),
            cute.make_tensor(rng_offsets, flat),
            cute.make_tensor(offered_drafts, flat),
            cute.make_tensor(proposed_kv_slots, flat),
            cute.make_tensor(kv_lengths, flat),
            cute.make_tensor(generated_tokens, flat),
            cute.make_tensor(max_new_tokens, flat),
            cute.make_tensor(eos_ids, flat),
            cute.make_tensor(eos_counts, flat),
            cute.make_tensor(next_pending_token, flat),
            cute.make_tensor(out_emitted_tokens, flat),
            cute.make_tensor(out_accepted_drafts, flat),
            cute.make_tensor(out_emitted_count, flat),
            cute.make_tensor(out_bonus_emitted, flat),
            cute.make_tensor(out_committed_kv_slots, flat),
            cute.make_tensor(out_valid, flat),
            cute.make_tensor(out_status, flat),
            cute.make_tensor(out_survival, flat),
            vocab_size,
        )
        launch_call.launch(
            grid=(batch_size, 1, 1),
            block=(SPEC_FUSE_BLOCK_THREADS, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        target_logits: cute.Tensor,
        target_ids: cute.Tensor,
        draft_token_ids: cute.Tensor,
        draft_support_ids: cute.Tensor,
        draft_support_probs: cute.Tensor,
        temperatures: cute.Tensor,
        top_ps: cute.Tensor,
        min_ps: cute.Tensor,
        top_ks: cute.Tensor,
        seeds: cute.Tensor,
        rng_offsets: cute.Tensor,
        offered_drafts: cute.Tensor,
        proposed_kv_slots: cute.Tensor,
        kv_lengths: cute.Tensor,
        generated_tokens: cute.Tensor,
        max_new_tokens: cute.Tensor,
        eos_ids: cute.Tensor,
        eos_counts: cute.Tensor,
        next_pending_token: cute.Tensor,
        out_emitted_tokens: cute.Tensor,
        out_accepted_drafts: cute.Tensor,
        out_emitted_count: cute.Tensor,
        out_bonus_emitted: cute.Tensor,
        out_committed_kv_slots: cute.Tensor,
        out_valid: cute.Tensor,
        out_status: cute.Tensor,
        out_survival: cute.Tensor,
        vocab_size: Int32,
    ):
        # Strictly wait on prior grid before ANY global memory load or store.
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        tid = Int32(tx)
        row_i64 = Int64(row)

        storage = cutlass.utils.SmemAllocator().allocate(self._shared_storage_cls())
        t_ids = storage.t_ids.get_tensor(
            cute.make_layout((self.width * SPEC_FUSE_BLOCK_THREADS,))
        )
        t_probs = storage.t_probs.get_tensor(
            cute.make_layout((self.width * SPEC_FUSE_BLOCK_THREADS,))
        )
        t_valid = storage.t_valid.get_tensor(cute.make_layout((self.width,)))
        sort_scores = storage.sort_scores.get_tensor(
            cute.make_layout((SPEC_FUSE_BLOCK_THREADS,))
        )
        sort_ids = storage.sort_ids.get_tensor(
            cute.make_layout((SPEC_FUSE_BLOCK_THREADS,))
        )
        sort_valid = storage.sort_valid.get_tensor(
            cute.make_layout((SPEC_FUSE_BLOCK_THREADS,))
        )
        d_ids = storage.d_ids.get_tensor(cute.make_layout((SPEC_FUSE_BLOCK_THREADS,)))
        d_probs = storage.d_probs.get_tensor(
            cute.make_layout((SPEC_FUSE_BLOCK_THREADS,))
        )
        red_f32 = storage.red_f32.get_tensor(
            cute.make_layout((SPEC_FUSE_BLOCK_THREADS,))
        )
        red_i32 = storage.red_i32.get_tensor(
            cute.make_layout((SPEC_FUSE_BLOCK_THREADS,))
        )
        emitted = storage.emitted.get_tensor(cute.make_layout((self.width,)))

        neg_inf = _u32_to_f32(Uint32(0xFF800000))
        pos_inf = _u32_to_f32(Uint32(0x7F800000))

        # Per-row sampling parameters and state metadata.
        temperature = Float32(temperatures[row_i64])
        top_p = Float32(top_ps[row_i64])
        min_p = Float32(min_ps[row_i64])
        k_req = Int32(top_ks[row_i64])
        seed_val = Int64(seeds[row_i64])
        rng_off = Int64(rng_offsets[row_i64])
        offered = Int32(offered_drafts[row_i64])
        kv_len_before = Int32(kv_lengths[row_i64])
        gen_before = Int32(generated_tokens[row_i64])
        max_new = Int32(max_new_tokens[row_i64])
        eos_cnt = Int32(eos_counts[row_i64])

        temp_ok = (
            Int32(1)
            if (_is_finite_f32(temperature) != Int32(0) and temperature >= Float32(0.0))
            else Int32(0)
        )
        is_greedy = (
            Int32(1)
            if (temp_ok != Int32(0) and temperature == Float32(0.0))
            else Int32(0)
        )
        top_p_ok = (
            Int32(1)
            if (
                _is_finite_f32(top_p) != Int32(0)
                and top_p >= Float32(0.0)
                and top_p <= Float32(1.0)
            )
            else Int32(0)
        )
        min_p_ok = (
            Int32(1)
            if (
                _is_finite_f32(min_p) != Int32(0)
                and min_p >= Float32(0.0)
                and min_p <= Float32(1.0)
            )
            else Int32(0)
        )
        offered_ok = (
            Int32(1)
            if (offered >= Int32(0) and offered <= Int32(self.width - 1))
            else Int32(0)
        )
        eos_ok = (
            Int32(1)
            if (eos_cnt >= Int32(0) and eos_cnt <= Int32(self.max_eos))
            else Int32(0)
        )
        state_ok = (
            Int32(1)
            if (kv_len_before >= Int32(0) and gen_before >= Int32(0))
            else Int32(0)
        )
        k_eff = Int32(self.k_target)
        if is_greedy != Int32(0):
            k_eff = Int32(1)
        elif k_req > Int32(0):
            k_eff = cutlass.min(k_req, Int32(self.k_target))

        row_valid = (
            Int32(1)
            if (
                temp_ok != Int32(0)
                and top_p_ok != Int32(0)
                and min_p_ok != Int32(0)
                and offered_ok != Int32(0)
                and eos_ok != Int32(0)
                and state_ok != Int32(0)
            )
            else Int32(0)
        )
        safe_offered = cutlass.max(
            Int32(0), cutlass.min(offered, Int32(self.width - 1))
        )

        # =====================================================================
        # STAGE 1: Per-position in-SMEM sort + top-k + softmax + top-p + min-p
        # =====================================================================
        for w in cutlass.range_constexpr(self.width):
            step_needed = Int32(1) if Int32(w) <= safe_offered else Int32(0)
            if step_needed != Int32(0):
                in_k = tid < Int32(self.k_target)
                cid = Int32(-1)
                raw_logit = neg_inf
                if in_k:
                    g_off = (row_i64 * Int64(self.width) + Int64(w)) * Int64(
                        self.k_target
                    ) + Int64(tid)
                    cid = Int32(target_ids[g_off])
                    raw_logit = Float32(target_logits[g_off])

                present = in_k and (cid >= Int32(0)) and (cid < vocab_size)
                bad_val = Int32(0)
                raw_score = neg_inf
                elem_ok = Int32(0)
                if present:
                    if _is_nan_or_pos_inf_f32(raw_logit) != Int32(0):
                        bad_val = Int32(1)
                    elif _is_finite_f32(raw_logit) != Int32(0):
                        raw_score = raw_logit
                        elem_ok = Int32(1)

                # Block-OR bad_val across all 64 lanes.
                red_i32[tid] = bad_val
                cute.arch.sync_threads()
                for stride in (32, 16, 8, 4, 2, 1):
                    if tid < Int32(stride):
                        red_i32[tid] = red_i32[tid] | red_i32[tid + Int32(stride)]
                    cute.arch.sync_threads()
                any_bad = red_i32[0]
                cute.arch.sync_threads()

                # Write sortable tuple into SMEM and run 64-lane bitonic sort:
                # valid finite first, descending raw logit, ascending token ID.
                # Sorting raw logits before subtracting top1 and dividing by T > 0
                # preserves exact ordering while preventing logit / T overflow.
                sort_valid[tid] = elem_ok
                sort_scores[tid] = raw_score if elem_ok != Int32(0) else neg_inf
                sort_ids[tid] = cid if elem_ok != Int32(0) else Int32(0x7FFFFFFF)
                cute.arch.sync_threads()

                for size in (2, 4, 8, 16, 32, 64):
                    for stride in (32, 16, 8, 4, 2, 1):
                        if cutlass.const_expr(stride < size):
                            ixj = tid ^ Int32(stride)
                            va = sort_valid[tid]
                            sa = sort_scores[tid]
                            ia = sort_ids[tid]
                            vb = sort_valid[ixj]
                            sb = sort_scores[ixj]
                            ib = sort_ids[ixj]
                            cute.arch.sync_threads()

                            # True iff A should precede B in descending-score, ascending-ID order.
                            a_before_b = Int32(0)
                            if va != vb:
                                a_before_b = Int32(1) if va > vb else Int32(0)
                            elif va != Int32(0):
                                if sa > sb:
                                    a_before_b = Int32(1)
                                elif sa == sb and ia < ib:
                                    a_before_b = Int32(1)
                            else:
                                a_before_b = Int32(1) if ia < ib else Int32(0)

                            asc = (
                                Int32(1)
                                if ((tid & Int32(size)) == Int32(0))
                                else Int32(0)
                            )
                            want_better = asc if tid < ixj else (Int32(1) - asc)
                            take_b = (
                                (Int32(1) - a_before_b)
                                if want_better != Int32(0)
                                else a_before_b
                            )
                            if take_b != Int32(0):
                                sort_valid[tid] = vb
                                sort_scores[tid] = sb
                                sort_ids[tid] = ib
                            cute.arch.sync_threads()

                top1_ok = sort_valid[0]
                top1_raw = sort_scores[0]
                k_piv_ok = sort_valid[k_eff - Int32(1)]
                k_pivot_raw = (
                    sort_scores[k_eff - Int32(1)] if k_piv_ok != Int32(0) else neg_inf
                )

                lane_ok = sort_valid[tid]
                lane_raw = sort_scores[tid]
                lane_id = sort_ids[tid]

                # Fail closed on duplicate finite target IDs in the same (row, w) slice.
                dup_id = Int32(0)
                if lane_ok != Int32(0):
                    for j in cutlass.range_constexpr(SPEC_FUSE_BLOCK_THREADS):
                        if (
                            Int32(j) != tid
                            and sort_valid[j] != Int32(0)
                            and sort_ids[j] == lane_id
                        ):
                            dup_id = Int32(1)
                red_i32[tid] = dup_id
                cute.arch.sync_threads()
                for stride in (32, 16, 8, 4, 2, 1):
                    if tid < Int32(stride):
                        red_i32[tid] = red_i32[tid] | red_i32[tid + Int32(stride)]
                    cute.arch.sync_threads()
                any_dup = red_i32[0]
                cute.arch.sync_threads()

                active = Int32(0)
                if lane_ok != Int32(0):
                    if is_greedy != Int32(0):
                        active = Int32(1) if tid == Int32(0) else Int32(0)
                    else:
                        active = Int32(1) if lane_raw >= k_pivot_raw else Int32(0)

                # Numerically stable softmax (greedy short-circuits to exact 1.0 on lane 0;
                # stochastic subtracts top1_raw BEFORE dividing by temperature so small T
                # never overflows finite logits).
                prob = Float32(0.0)
                if is_greedy != Int32(0):
                    prob = Float32(1.0) if active != Int32(0) else Float32(0.0)
                else:
                    weight = Float32(0.0)
                    if active != Int32(0) and top1_ok != Int32(0):
                        raw_diff = lane_raw - top1_raw
                        delta = Float32(0.0)
                        if _is_finite_f32(raw_diff) != Int32(0):
                            delta = div_rn_f32(raw_diff, temperature)
                        else:
                            delta = _scaled_delta_f64_ptx(
                                lane_raw, top1_raw, temperature
                            )
                        if _is_finite_f32(delta) != Int32(0):
                            weight = cute.math.exp(delta, fastmath=False)
                    red_f32[tid] = weight
                    cute.arch.sync_threads()
                    for stride in (32, 16, 8, 4, 2, 1):
                        if tid < Int32(stride):
                            red_f32[tid] = red_f32[tid] + red_f32[tid + Int32(stride)]
                        cute.arch.sync_threads()
                    w_sum = red_f32[0]
                    cute.arch.sync_threads()
                    if active != Int32(0) and w_sum > Float32(0.0):
                        prob = div_rn_f32(weight, w_sum)

                # Tie-preserving top-p nucleus filtering (strictly skipped on greedy / top_p >= 1.0).
                kept = active
                if is_greedy == Int32(0) and top_p < Float32(1.0):
                    # Inclusive Hillis-Steele prefix sum over 64 lanes.
                    red_f32[tid] = prob
                    cute.arch.sync_threads()
                    for offset in (1, 2, 4, 8, 16, 32):
                        v_prev = (
                            red_f32[tid - Int32(offset)]
                            if tid >= Int32(offset)
                            else Float32(0.0)
                        )
                        v_cur = red_f32[tid]
                        cute.arch.sync_threads()
                        red_f32[tid] = v_cur + v_prev
                        cute.arch.sync_threads()
                    prev_idx = tid - Int32(1) if tid > Int32(0) else Int32(0)
                    before = red_f32[prev_idx] if tid > Int32(0) else Float32(0.0)
                    cute.arch.sync_threads()

                    keep_cand = (
                        Int32(1)
                        if (active != Int32(0) and (tid == Int32(0) or before < top_p))
                        else Int32(0)
                    )
                    red_f32[tid] = prob if keep_cand != Int32(0) else pos_inf
                    cute.arch.sync_threads()
                    for stride in (32, 16, 8, 4, 2, 1):
                        if tid < Int32(stride):
                            red_f32[tid] = fmin_f32(
                                red_f32[tid], red_f32[tid + Int32(stride)]
                            )
                        cute.arch.sync_threads()
                    p_cutoff = red_f32[0]
                    cute.arch.sync_threads()
                    kept = (
                        Int32(1)
                        if (active != Int32(0) and prob >= p_cutoff)
                        else Int32(0)
                    )
                    prob = prob if kept != Int32(0) else Float32(0.0)
                    red_f32[tid] = prob
                    cute.arch.sync_threads()
                    for stride in (32, 16, 8, 4, 2, 1):
                        if tid < Int32(stride):
                            red_f32[tid] = red_f32[tid] + red_f32[tid + Int32(stride)]
                        cute.arch.sync_threads()
                    p_sum = red_f32[0]
                    cute.arch.sync_threads()
                    prob = (
                        div_rn_f32(prob, p_sum)
                        if (kept != Int32(0) and p_sum > Float32(0.0))
                        else Float32(0.0)
                    )

                # Min-p filtering.
                if is_greedy == Int32(0) and min_p > Float32(0.0):
                    red_f32[tid] = prob
                    cute.arch.sync_threads()
                    p_max = red_f32[0]
                    cute.arch.sync_threads()
                    kept = (
                        Int32(1)
                        if (
                            kept != Int32(0)
                            and prob > Float32(0.0)
                            and prob >= p_max * min_p
                        )
                        else Int32(0)
                    )
                    prob = prob if kept != Int32(0) else Float32(0.0)
                    red_f32[tid] = prob
                    cute.arch.sync_threads()
                    for stride in (32, 16, 8, 4, 2, 1):
                        if tid < Int32(stride):
                            red_f32[tid] = red_f32[tid] + red_f32[tid + Int32(stride)]
                        cute.arch.sync_threads()
                    p_sum = red_f32[0]
                    cute.arch.sync_threads()
                    prob = (
                        div_rn_f32(prob, p_sum)
                        if (kept != Int32(0) and p_sum > Float32(0.0))
                        else Float32(0.0)
                    )

                # Final mass check & store into SMEM [W, 64] (zero HBM writes).
                red_f32[tid] = prob
                cute.arch.sync_threads()
                for stride in (32, 16, 8, 4, 2, 1):
                    if tid < Int32(stride):
                        red_f32[tid] = red_f32[tid] + red_f32[tid + Int32(stride)]
                    cute.arch.sync_threads()
                final_mass = red_f32[0]
                cute.arch.sync_threads()
                step_ok = (
                    Int32(1)
                    if (
                        any_bad == Int32(0)
                        and any_dup == Int32(0)
                        and top1_ok != Int32(0)
                        and _is_finite_f32(final_mass) != Int32(0)
                        and final_mass > Float32(0.0)
                    )
                    else Int32(0)
                )
                base_w = Int32(w * SPEC_FUSE_BLOCK_THREADS)
                t_ids[base_w + tid] = (
                    lane_id if (kept != Int32(0) and prob > Float32(0.0)) else Int32(-1)
                )
                t_probs[base_w + tid] = (
                    prob if (kept != Int32(0) and prob > Float32(0.0)) else Float32(0.0)
                )
                if tid == Int32(0):
                    t_valid[w] = step_ok
                cute.arch.sync_threads()
                if step_ok == Int32(0):
                    row_valid = Int32(0)
            else:
                if tid == Int32(0):
                    t_valid[w] = Int32(1)
                cute.arch.sync_threads()

        # =====================================================================
        # STAGE 2: Speculative prefix rejection sampling (100% in SMEM)
        # =====================================================================
        accepted = Int32(0)
        still_accepting = Int32(1)
        prev_survival = Float32(1.0)
        if cutlass.const_expr(self.width > 1):
            for d in cutlass.range_constexpr(self.width - 1):
                if Int32(d) < safe_offered:
                    d_step_idx = row_i64 * Int64(self.width - 1) + Int64(d)
                    draft_id = Int32(draft_token_ids[d_step_idx])
                    draft_id_ok = (
                        Int32(1)
                        if (draft_id >= Int32(0) and draft_id < vocab_size)
                        else Int32(0)
                    )
                    if draft_id_ok == Int32(0):
                        row_valid = Int32(0)

                    # Parallel 64-lane lookup of p(draft_id) in SMEM target distribution.
                    base_d = Int32(d * SPEC_FUSE_BLOCK_THREADS)
                    tp = t_probs[base_d + tid]
                    ti = t_ids[base_d + tid]
                    red_f32[tid] = (
                        tp if (ti == draft_id and tp > Float32(0.0)) else Float32(0.0)
                    )
                    cute.arch.sync_threads()
                    for stride in (32, 16, 8, 4, 2, 1):
                        if tid < Int32(stride):
                            red_f32[tid] = red_f32[tid] + red_f32[tid + Int32(stride)]
                        cute.arch.sync_threads()
                    p_x = red_f32[0]
                    cute.arch.sync_threads()

                    q_x = Float32(1.0)
                    if cutlass.const_expr(self.has_draft_probs):
                        in_sd = tid < Int32(self.s_draft)
                        did = Int32(-1)
                        dp = Float32(0.0)
                        d_entry_ok = Int32(1)
                        if in_sd:
                            d_off = d_step_idx * Int64(self.s_draft) + Int64(tid)
                            did = Int32(draft_support_ids[d_off])
                            dp = Float32(draft_support_probs[d_off])
                            dp_fin = (
                                Int32(1)
                                if (
                                    _is_finite_f32(dp) != Int32(0)
                                    and dp >= Float32(0.0)
                                )
                                else Int32(0)
                            )
                            did_ok = (
                                Int32(1)
                                if (
                                    dp == Float32(0.0)
                                    or (did >= Int32(0) and did < vocab_size)
                                )
                                else Int32(0)
                            )
                            d_entry_ok = dp_fin & did_ok
                        # Validate draft entries & sum(q) == 1.0 within tolerance.
                        red_i32[tid] = d_entry_ok
                        cute.arch.sync_threads()
                        for stride in (32, 16, 8, 4, 2, 1):
                            if tid < Int32(stride):
                                red_i32[tid] = (
                                    red_i32[tid] & red_i32[tid + Int32(stride)]
                                )
                            cute.arch.sync_threads()
                        d_all_ok = red_i32[0]
                        cute.arch.sync_threads()

                        red_f32[tid] = dp if in_sd else Float32(0.0)
                        cute.arch.sync_threads()
                        for stride in (32, 16, 8, 4, 2, 1):
                            if tid < Int32(stride):
                                red_f32[tid] = (
                                    red_f32[tid] + red_f32[tid + Int32(stride)]
                                )
                            cute.arch.sync_threads()
                        d_mass = red_f32[0]
                        cute.arch.sync_threads()
                        d_diff = d_mass - Float32(1.0)
                        d_abs_diff = d_diff if d_diff >= Float32(0.0) else -d_diff
                        d_mass_ok = (
                            Int32(1)
                            if (
                                _is_finite_f32(d_mass) != Int32(0)
                                and d_abs_diff <= Float32(_PROB_MASS_TOL)
                            )
                            else Int32(0)
                        )
                        if d_all_ok == Int32(0) or d_mass_ok == Int32(0):
                            row_valid = Int32(0)

                        dp_norm = (
                            div_rn_f32(dp, d_mass)
                            if (in_sd and dp > Float32(0.0) and d_mass > Float32(0.0))
                            else Float32(0.0)
                        )
                        d_ids[tid] = did if (in_sd and dp > Float32(0.0)) else Int32(-1)
                        d_probs[tid] = dp_norm
                        cute.arch.sync_threads()
                        # Fail closed on duplicate positive-probability draft_support_ids
                        # (matching Stage 1's unique target_ids contract and guaranteeing
                        # exact single-entry q lookup with zero FP32 accumulation drift).
                        d_dup = Int32(0)
                        if in_sd and dp > Float32(0.0):
                            for j in cutlass.range_constexpr(self.s_draft):
                                if Int32(j) != tid and d_ids[j] == did:
                                    d_dup = Int32(1)
                        red_i32[tid] = d_dup
                        cute.arch.sync_threads()
                        for stride in (32, 16, 8, 4, 2, 1):
                            if tid < Int32(stride):
                                red_i32[tid] = (
                                    red_i32[tid] | red_i32[tid + Int32(stride)]
                                )
                            cute.arch.sync_threads()
                        any_d_dup = red_i32[0]
                        cute.arch.sync_threads()
                        if any_d_dup != Int32(0):
                            row_valid = Int32(0)

                        q_x = Float32(0.0)
                        for j in cutlass.range_constexpr(self.s_draft):
                            if d_ids[j] == draft_id and d_probs[j] > Float32(0.0):
                                q_x = q_x + d_probs[j]
                        q_x = fmin_f32(q_x, Float32(1.0))
                        cute.arch.sync_threads()
                        # Fail closed on impossible draft proposals where q(draft_id) == 0.
                        if q_x <= Float32(0.0):
                            row_valid = Int32(0)

                    ratio = Float32(0.0)
                    if q_x > Float32(0.0):
                        ratio = fmin_f32(div_rn_f32(p_x, q_x), Float32(1.0))
                    elif p_x > Float32(0.0):
                        ratio = Float32(1.0)
                    prev_survival = prev_survival * ratio
                    if tid == Int32(0):
                        out_survival[d_step_idx] = (
                            prev_survival if row_valid != Int32(0) else Float32(-1.0)
                        )

                    u_step = _rng_uniform_device(
                        seed_val, rng_off + Int64(d), self.use_splitmix
                    )
                    accept_d = (
                        Int32(1)
                        if (
                            still_accepting != Int32(0)
                            and p_x > Float32(0.0)
                            and (p_x >= q_x or (u_step * q_x) <= p_x)
                        )
                        else Int32(0)
                    )
                    if accept_d != Int32(0):
                        if tid == Int32(0):
                            emitted[d] = draft_id
                        accepted = accepted + Int32(1)
                    else:
                        still_accepting = Int32(0)
                    cute.arch.sync_threads()
                else:
                    if tid == Int32(0):
                        d_step_idx = row_i64 * Int64(self.width - 1) + Int64(d)
                        out_survival[d_step_idx] = Float32(-1.0)
                    cute.arch.sync_threads()

        # =====================================================================
        # STAGE 3: Residual resampling on rejection OR bonus token on full accept
        # =====================================================================
        sample_step = cutlass.min(accepted, Int32(self.width - 1))
        base_s = sample_step * Int32(SPEC_FUSE_BLOCK_THREADS)
        st_id = t_ids[base_s + tid]
        st_prob = t_probs[base_s + tid]
        sample_prob = st_prob
        sample_active = (
            Int32(1) if (st_id >= Int32(0) and st_prob > Float32(0.0)) else Int32(0)
        )

        if cutlass.const_expr(self.width > 1):
            if accepted < safe_offered:
                d_step_idx = row_i64 * Int64(self.width - 1) + Int64(sample_step)
                q_at_t = Float32(0.0)
                if cutlass.const_expr(self.has_draft_probs):
                    in_sd = tid < Int32(self.s_draft)
                    did_s = Int32(-1)
                    dp_s = Float32(0.0)
                    if in_sd:
                        d_off = d_step_idx * Int64(self.s_draft) + Int64(tid)
                        did_s = Int32(draft_support_ids[d_off])
                        dp_s = Float32(draft_support_probs[d_off])
                    red_f32[tid] = dp_s if in_sd else Float32(0.0)
                    cute.arch.sync_threads()
                    for stride in (32, 16, 8, 4, 2, 1):
                        if tid < Int32(stride):
                            red_f32[tid] = red_f32[tid] + red_f32[tid + Int32(stride)]
                        cute.arch.sync_threads()
                    d_mass_s = red_f32[0]
                    cute.arch.sync_threads()
                    d_ids[tid] = did_s if in_sd else Int32(-1)
                    d_probs[tid] = (
                        div_rn_f32(dp_s, d_mass_s)
                        if (in_sd and d_mass_s > Float32(0.0))
                        else Float32(0.0)
                    )
                    cute.arch.sync_threads()
                    if sample_active != Int32(0):
                        for j in cutlass.range_constexpr(self.s_draft):
                            if d_ids[j] == st_id and d_probs[j] > Float32(0.0):
                                q_at_t = q_at_t + d_probs[j]
                        q_at_t = fmin_f32(q_at_t, Float32(1.0))
                    cute.arch.sync_threads()
                else:
                    rej_draft_id = Int32(draft_token_ids[d_step_idx])
                    if sample_active != Int32(0) and st_id == rej_draft_id:
                        q_at_t = Float32(1.0)

                res = (
                    fmax_f32(st_prob - q_at_t, Float32(0.0))
                    if sample_active != Int32(0)
                    else Float32(0.0)
                )
                red_f32[tid] = res
                cute.arch.sync_threads()
                for stride in (32, 16, 8, 4, 2, 1):
                    if tid < Int32(stride):
                        red_f32[tid] = red_f32[tid] + red_f32[tid + Int32(stride)]
                    cute.arch.sync_threads()
                res_mass = red_f32[0]
                cute.arch.sync_threads()
                if _is_finite_f32(res_mass) != Int32(0) and res_mass > Float32(0.0):
                    sample_prob = div_rn_f32(res, res_mass)
                    sample_active = Int32(1) if res > Float32(0.0) else Int32(0)
                else:
                    # Fail closed if rejection yields zero/non-finite residual mass
                    # rather than falling back to the unadjusted target distribution.
                    sample_prob = Float32(0.0)
                    sample_active = Int32(0)
                    row_valid = Int32(0)

        # Ensure at least one active candidate exists.
        red_i32[tid] = sample_active
        cute.arch.sync_threads()
        for stride in (32, 16, 8, 4, 2, 1):
            if tid < Int32(stride):
                red_i32[tid] = red_i32[tid] | red_i32[tid + Int32(stride)]
            cute.arch.sync_threads()
        any_sample_active = red_i32[0]
        cute.arch.sync_threads()
        if any_sample_active == Int32(0):
            row_valid = Int32(0)

        # Inclusive CDF scan over 64 lanes and draw with u_final.
        red_f32[tid] = sample_prob if sample_active != Int32(0) else Float32(0.0)
        cute.arch.sync_threads()
        for offset in (1, 2, 4, 8, 16, 32):
            v_prev = (
                red_f32[tid - Int32(offset)] if tid >= Int32(offset) else Float32(0.0)
            )
            v_cur = red_f32[tid]
            cute.arch.sync_threads()
            red_f32[tid] = v_cur + v_prev
            cute.arch.sync_threads()
        cdf_val = red_f32[tid]
        cute.arch.sync_threads()

        u_final = _rng_uniform_device(
            seed_val, rng_off + Int64(self.width), self.use_splitmix
        )
        hit = (
            Int32(1) if (sample_active != Int32(0) and cdf_val > u_final) else Int32(0)
        )

        # First lane where cdf > u_final; fallback to last active lane.
        red_i32[tid] = tid if hit != Int32(0) else Int32(SPEC_FUSE_BLOCK_THREADS)
        cute.arch.sync_threads()
        for stride in (32, 16, 8, 4, 2, 1):
            if tid < Int32(stride):
                a_v = red_i32[tid]
                b_v = red_i32[tid + Int32(stride)]
                red_i32[tid] = a_v if a_v < b_v else b_v
            cute.arch.sync_threads()
        first_hit = red_i32[0]
        cute.arch.sync_threads()

        red_i32[tid] = tid if sample_active != Int32(0) else Int32(-1)
        cute.arch.sync_threads()
        for stride in (32, 16, 8, 4, 2, 1):
            if tid < Int32(stride):
                a_v = red_i32[tid]
                b_v = red_i32[tid + Int32(stride)]
                red_i32[tid] = a_v if a_v > b_v else b_v
            cute.arch.sync_threads()
        last_active = red_i32[0]
        cute.arch.sync_threads()

        chosen_lane = (
            first_hit
            if first_hit < Int32(SPEC_FUSE_BLOCK_THREADS)
            else cutlass.max(last_active, Int32(0))
        )
        chosen_tok = t_ids[base_s + chosen_lane]
        if tid == Int32(0):
            emitted[sample_step] = chosen_tok
        cute.arch.sync_threads()

        # =====================================================================
        # STAGE 4: Mid-burst EOS & max_new_tokens clipping + KV-slot/state commit
        # =====================================================================
        if tid == Int32(0):
            row_w_base = row_i64 * Int64(self.width)
            final_emitted = Int32(0)
            rem = Int32(self.width)
            hit_eos = Int32(0)
            if row_valid != Int32(0):
                raw_emitted = accepted + Int32(1)
                if max_new > Int32(0):
                    if gen_before >= max_new:
                        rem = Int32(0)
                    else:
                        rem = cutlass.min(max_new - gen_before, Int32(self.width))
                capped_emitted = cutlass.min(raw_emitted, rem)

                final_emitted = capped_emitted
                if cutlass.const_expr(self.max_eos > 0):
                    for w in cutlass.range_constexpr(self.width):
                        if hit_eos == Int32(0) and Int32(w) < capped_emitted:
                            tok_w = emitted[w]
                            for e in cutlass.range_constexpr(self.max_eos):
                                if Int32(e) < eos_cnt:
                                    eos_tok = Int32(
                                        eos_ids[
                                            row_i64 * Int64(self.max_eos) + Int64(e)
                                        ]
                                    )
                                    if tok_w == eos_tok:
                                        final_emitted = Int32(w + 1)
                                        hit_eos = Int32(1)

                # Fail closed on signed int32 counter overflow or negative committed KV slot.
                if kv_len_before > (Int32(0x7FFFFFFF) - final_emitted) or gen_before > (
                    Int32(0x7FFFFFFF) - final_emitted
                ):
                    row_valid = Int32(0)
                for w in cutlass.range_constexpr(self.width):
                    if Int32(w) < final_emitted:
                        if Int32(proposed_kv_slots[row_w_base + Int64(w)]) < Int32(0):
                            row_valid = Int32(0)

            if row_valid == Int32(0):
                out_valid[row_i64] = Int32(0)
                out_accepted_drafts[row_i64] = Int32(0)
                out_emitted_count[row_i64] = Int32(0)
                out_bonus_emitted[row_i64] = Int32(0)
                out_status[row_i64] = Int32(STATUS_ERROR)
                for w in cutlass.range_constexpr(self.width):
                    out_emitted_tokens[row_w_base + Int64(w)] = Int32(-1)
                    out_committed_kv_slots[row_w_base + Int64(w)] = Int32(-1)
                if cutlass.const_expr(self.width > 1):
                    for d in cutlass.range_constexpr(self.width - 1):
                        out_survival[row_i64 * Int64(self.width - 1) + Int64(d)] = (
                            Float32(-1.0)
                        )
                else:
                    out_survival[row_i64] = Float32(-1.0)
            else:
                if cutlass.const_expr(self.width == 1):
                    out_survival[row_i64] = Float32(-1.0)

                committed_accepted = cutlass.min(accepted, final_emitted)
                bonus_flag = (
                    Int32(1)
                    if (
                        accepted == safe_offered
                        and final_emitted == (safe_offered + Int32(1))
                    )
                    else Int32(0)
                )
                gen_after = gen_before + final_emitted
                hit_limit = (
                    Int32(1)
                    if (max_new > Int32(0) and gen_after >= max_new)
                    else Int32(0)
                )
                finished = (
                    Int32(1)
                    if (hit_eos != Int32(0) or hit_limit != Int32(0) or rem == Int32(0))
                    else Int32(0)
                )

                for w in cutlass.range_constexpr(self.width):
                    if Int32(w) < final_emitted:
                        out_emitted_tokens[row_w_base + Int64(w)] = emitted[w]
                        out_committed_kv_slots[row_w_base + Int64(w)] = Int32(
                            proposed_kv_slots[row_w_base + Int64(w)]
                        )
                    else:
                        out_emitted_tokens[row_w_base + Int64(w)] = Int32(-1)
                        out_committed_kv_slots[row_w_base + Int64(w)] = Int32(-1)

                out_valid[row_i64] = Int32(1)
                out_accepted_drafts[row_i64] = committed_accepted
                out_emitted_count[row_i64] = final_emitted
                out_bonus_emitted[row_i64] = bonus_flag
                out_status[row_i64] = (
                    Int32(STATUS_FINISHED)
                    if finished != Int32(0)
                    else Int32(STATUS_RUNNING)
                )
                kv_lengths[row_i64] = kv_len_before + final_emitted
                generated_tokens[row_i64] = gen_after
                next_pending_token[row_i64] = (
                    emitted[final_emitted - Int32(1)]
                    if final_emitted > Int32(0)
                    else Int32(-1)
                )
                rng_offsets[row_i64] = rng_off + Int64(self.width + 1)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


# =============================================================================
# Compilation Cache, Validation, and Public Launcher
# =============================================================================


def _pointer(tensor: torch.Tensor):
    return make_ptr(
        _DTYPES[tensor.dtype],
        int(tensor.data_ptr()),
        cute.AddressSpace.gmem,
        assumed_align=tensor.element_size(),
    )


def _tensor_byte_range(tensor: torch.Tensor) -> tuple[int, int]:
    start = int(tensor.data_ptr())
    nbytes = int(tensor.numel()) * int(tensor.element_size())
    return start, start + nbytes


def _check_no_overlap(
    write_tensors: tuple[tuple[str, torch.Tensor], ...],
    other_tensors: tuple[tuple[str, torch.Tensor], ...],
) -> None:
    """Reject destructive aliasing between written outputs and inputs or other outputs."""
    write_ranges = [(name, *_tensor_byte_range(t)) for name, t in write_tensors]
    for i, (name_a, sa, ea) in enumerate(write_ranges):
        if sa == ea:
            continue
        for name_b, sb, eb in write_ranges[i + 1 :]:
            if sb == eb:
                continue
            if sa < eb and sb < ea:
                raise ValueError(
                    f"tensor_spec_fuse output buffers {name_a!r} and {name_b!r} must not overlap"
                )
        for name_o, so, eo in ((n, *_tensor_byte_range(t)) for n, t in other_tensors):
            if so == eo:
                continue
            if sa < eo and so < ea:
                raise ValueError(
                    f"tensor_spec_fuse written buffer {name_a!r} must not overlap input {name_o!r}"
                )


@program_cache
def _compile_tensor_spec_fuse_cached(
    ordinal: int,
    width: int,
    k_target: int,
    s_draft: int,
    max_eos: int,
    logit_dtype: str,
    has_draft_probs: bool,
    rng_mode: RngMode,
    use_pdl: bool,
):
    key = (
        int(width),
        int(k_target),
        int(s_draft),
        int(max_eos),
        str(logit_dtype),
        bool(has_draft_probs),
        str(rng_mode),
        bool(use_pdl),
    )
    raise_if_kernel_resolution_frozen(
        "cute.compile",
        target="sequence.tensor_spec_fuse",
        cache_key=key,
    )
    kernel = TensorSpecFuseKernel(
        width=width,
        k_target=k_target,
        s_draft=s_draft,
        max_eos=max_eos,
        logit_dtype=logit_dtype,
        has_draft_probs=has_draft_probs,
        rng_mode=rng_mode,
        use_pdl=use_pdl,
    )
    logit_torch_dtype = getattr(torch, logit_dtype)
    ptr_dtypes = (
        logit_torch_dtype,  # target_logits
        torch.int32,  # target_ids
        torch.int32,  # draft_token_ids
        torch.int32,  # draft_support_ids
        torch.float32,  # draft_support_probs
        torch.float32,  # temperatures
        torch.float32,  # top_ps
        torch.float32,  # min_ps
        torch.int32,  # top_ks
        torch.int64,  # seeds
        torch.int64,  # rng_offsets
        torch.int32,  # offered_drafts
        torch.int32,  # proposed_kv_slots
        torch.int32,  # kv_lengths
        torch.int32,  # generated_tokens
        torch.int32,  # max_new_tokens
        torch.int32,  # eos_ids
        torch.int32,  # eos_counts
        torch.int32,  # next_pending_token
        torch.int32,  # out_emitted_tokens
        torch.int32,  # out_accepted_drafts
        torch.int32,  # out_emitted_count
        torch.int32,  # out_bonus_emitted
        torch.int32,  # out_committed_kv_slots
        torch.int32,  # out_valid
        torch.int32,  # out_status
        torch.float32,  # out_survival
    )
    fake = tuple(
        make_ptr(_DTYPES[dt], 16, cute.AddressSpace.gmem, assumed_align=dt.itemsize)
        for dt in ptr_dtypes
    )
    with torch.cuda.device(ordinal):
        raw = b12x_compile(
            kernel,
            *fake,
            Int32(1),
            Int32(32768),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "sequence.tensor_spec_fuse", _COMPILE_VERSION, key
            ),
        )

    def run(
        *tensors: torch.Tensor,
        batch_size: int,
        vocab_size: int,
    ) -> None:
        with torch.cuda.device(ordinal):
            run_compiled(
                raw,
                (
                    *(_pointer(t) for t in tensors),
                    Int32(batch_size),
                    Int32(vocab_size),
                    current_cuda_stream(),
                ),
            )

    return attach_programs(run, raw)


def compile_tensor_spec_fuse(
    ordinal: int,
    width: int,
    k_target: int,
    s_draft: int = 1,
    max_eos: int = 1,
    *,
    logit_dtype: str = "float32",
    has_draft_probs: bool = True,
    rng_mode: RngMode = "philox",
    use_pdl: bool | None = None,
):
    """Compile or fetch the cached SM120 ``TensorSpecFuseKernel`` launcher."""
    resolved_pdl = (
        sm120_consumer_pdl_enabled(ordinal, env_var="B12X_SPEC_FUSE_PDL")
        if use_pdl is None
        else bool(use_pdl)
    )
    return _compile_tensor_spec_fuse_cached(
        int(ordinal),
        int(width),
        int(k_target),
        int(s_draft),
        int(max_eos),
        str(logit_dtype),
        bool(has_draft_probs),
        str(rng_mode),
        bool(resolved_pdl),
    )


@dataclass
class SpecFuseOutputs:
    """Caller-owned output tensors populated by ``launch_tensor_spec_fuse``."""

    emitted_tokens: torch.Tensor  # [B, W] int32
    accepted_drafts: torch.Tensor  # [B] int32
    emitted_count: torch.Tensor  # [B] int32
    bonus_emitted: torch.Tensor  # [B] int32
    committed_kv_slots: torch.Tensor  # [B, W] int32
    valid: torch.Tensor  # [B] int32
    status: torch.Tensor  # [B] int32
    survival: torch.Tensor  # [B, max(W - 1, 1)] float32


def allocate_spec_fuse_outputs(
    batch_size: int,
    width: int,
    *,
    device: torch.device | str,
) -> SpecFuseOutputs:
    """Allocate contiguous caller-owned output buffers for ``launch_tensor_spec_fuse``."""
    b = int(batch_size)
    w = int(width)
    if b < 1:
        raise ValueError(f"batch_size must be >= 1, got {b}")
    if not 1 <= w <= SPEC_FUSE_MAX_WIDTH:
        raise ValueError(f"width must be in [1, {SPEC_FUSE_MAX_WIDTH}], got {w}")
    surv_cols = max(w - 1, 1)
    return SpecFuseOutputs(
        emitted_tokens=torch.empty((b, w), dtype=torch.int32, device=device),
        accepted_drafts=torch.empty((b,), dtype=torch.int32, device=device),
        emitted_count=torch.empty((b,), dtype=torch.int32, device=device),
        bonus_emitted=torch.empty((b,), dtype=torch.int32, device=device),
        committed_kv_slots=torch.empty((b, w), dtype=torch.int32, device=device),
        valid=torch.empty((b,), dtype=torch.int32, device=device),
        status=torch.empty((b,), dtype=torch.int32, device=device),
        survival=torch.empty((b, surv_cols), dtype=torch.float32, device=device),
    )


def _require_tensor(
    t: torch.Tensor,
    name: str,
    shape: tuple[int, ...],
    dtypes: tuple[torch.dtype, ...],
    device: torch.device,
) -> None:
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(t).__name__}")
    if t.device != device:
        raise ValueError(f"{name} must reside on {device}, got {t.device}")
    if t.dtype not in dtypes:
        raise ValueError(f"{name} must have dtype in {dtypes}, got {t.dtype}")
    if tuple(t.shape) != shape:
        raise ValueError(f"{name} must have shape {shape}, got {tuple(t.shape)}")
    if not t.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def launch_tensor_spec_fuse(
    *,
    target_logits: torch.Tensor,
    target_ids: torch.Tensor,
    draft_token_ids: torch.Tensor,
    temperatures: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
    top_ks: torch.Tensor,
    seeds: torch.Tensor,
    rng_offsets: torch.Tensor,
    offered_drafts: torch.Tensor,
    proposed_kv_slots: torch.Tensor,
    kv_lengths: torch.Tensor,
    generated_tokens: torch.Tensor,
    max_new_tokens: torch.Tensor,
    eos_ids: torch.Tensor,
    eos_counts: torch.Tensor,
    next_pending_token: torch.Tensor,
    vocab_size: int,
    draft_support_ids: torch.Tensor | None = None,
    draft_support_probs: torch.Tensor | None = None,
    outputs: SpecFuseOutputs | None = None,
    rng_mode: RngMode = "philox",
    use_pdl: bool | None = None,
) -> SpecFuseOutputs:
    """Validate operands and run the single-launch SM120 speculative verify+commit kernel.

    Updates ``kv_lengths``, ``generated_tokens``, ``next_pending_token``, and
    ``rng_offsets`` in-place and writes step results into ``outputs`` (CUDA-graph
    safe with zero host synchronization).
    """
    if target_logits.ndim != 3:
        raise ValueError(
            f"target_logits must be 3D [B, W, K], got {tuple(target_logits.shape)}"
        )
    batch_size, width, k_target = (int(x) for x in target_logits.shape)
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if not 1 <= width <= SPEC_FUSE_MAX_WIDTH:
        raise ValueError(f"width must be in [1, {SPEC_FUSE_MAX_WIDTH}], got {width}")
    if not 1 <= k_target <= SPEC_FUSE_MAX_TOPK:
        raise ValueError(
            f"k_target must be in [1, {SPEC_FUSE_MAX_TOPK}], got {k_target}"
        )
    if int(vocab_size) < 1:
        raise ValueError(f"vocab_size must be >= 1, got {vocab_size}")

    device = target_logits.device
    if device.type != "cuda":
        raise ValueError(f"launch_tensor_spec_fuse requires CUDA tensors, got {device}")
    ordinal = int(
        device.index if device.index is not None else torch.cuda.current_device()
    )
    device = torch.device("cuda", ordinal)

    _require_tensor(
        target_logits,
        "target_logits",
        (batch_size, width, k_target),
        (torch.float32, torch.bfloat16),
        device,
    )
    _require_tensor(
        target_ids, "target_ids", (batch_size, width, k_target), (torch.int32,), device
    )
    draft_cols = max(width - 1, 1)
    _require_tensor(
        draft_token_ids,
        "draft_token_ids",
        (batch_size, draft_cols),
        (torch.int32,),
        device,
    )

    has_draft_probs = (draft_support_ids is not None) or (
        draft_support_probs is not None
    )
    if has_draft_probs:
        if draft_support_ids is None or draft_support_probs is None:
            raise ValueError(
                "draft_support_ids and draft_support_probs must both be provided or both None"
            )
        if draft_support_ids.ndim != 3:
            raise ValueError(
                f"draft_support_ids must be 3D [B, W-1, S_D], got {tuple(draft_support_ids.shape)}"
            )
        s_draft = int(draft_support_ids.shape[2])
        if not 1 <= s_draft <= SPEC_FUSE_MAX_DRAFT_SUPPORT:
            raise ValueError(
                f"s_draft must be in [1, {SPEC_FUSE_MAX_DRAFT_SUPPORT}], got {s_draft}"
            )
        _require_tensor(
            draft_support_ids,
            "draft_support_ids",
            (batch_size, draft_cols, s_draft),
            (torch.int32,),
            device,
        )
        _require_tensor(
            draft_support_probs,
            "draft_support_probs",
            (batch_size, draft_cols, s_draft),
            (torch.float32,),
            device,
        )
        ds_ids_arg = draft_support_ids
        ds_probs_arg = draft_support_probs
    else:
        s_draft = 1
        # Reuse existing valid-alignment pointers as non-dereferenced dummies (zero allocs).
        ds_ids_arg = draft_token_ids
        ds_probs_arg = temperatures

    if eos_ids.ndim != 2 or int(eos_ids.shape[0]) != batch_size:
        raise ValueError(f"eos_ids must be 2D [B, max_eos], got {tuple(eos_ids.shape)}")
    max_eos = int(eos_ids.shape[1])
    if not 0 <= max_eos <= SPEC_FUSE_MAX_EOS:
        raise ValueError(f"max_eos must be in [0, {SPEC_FUSE_MAX_EOS}], got {max_eos}")
    _require_tensor(eos_ids, "eos_ids", (batch_size, max_eos), (torch.int32,), device)
    eos_ids_arg = eos_ids if max_eos > 0 else eos_counts

    for name, t, dtypes in (
        ("temperatures", temperatures, (torch.float32,)),
        ("top_ps", top_ps, (torch.float32,)),
        ("min_ps", min_ps, (torch.float32,)),
        ("top_ks", top_ks, (torch.int32,)),
        ("seeds", seeds, (torch.int64,)),
        ("rng_offsets", rng_offsets, (torch.int64,)),
        ("offered_drafts", offered_drafts, (torch.int32,)),
        ("kv_lengths", kv_lengths, (torch.int32,)),
        ("generated_tokens", generated_tokens, (torch.int32,)),
        ("max_new_tokens", max_new_tokens, (torch.int32,)),
        ("eos_counts", eos_counts, (torch.int32,)),
        ("next_pending_token", next_pending_token, (torch.int32,)),
    ):
        _require_tensor(t, name, (batch_size,), dtypes, device)
    _require_tensor(
        proposed_kv_slots,
        "proposed_kv_slots",
        (batch_size, width),
        (torch.int32,),
        device,
    )

    if outputs is None:
        outputs = allocate_spec_fuse_outputs(batch_size, width, device=device)
    else:
        _require_tensor(
            outputs.emitted_tokens,
            "outputs.emitted_tokens",
            (batch_size, width),
            (torch.int32,),
            device,
        )
        _require_tensor(
            outputs.accepted_drafts,
            "outputs.accepted_drafts",
            (batch_size,),
            (torch.int32,),
            device,
        )
        _require_tensor(
            outputs.emitted_count,
            "outputs.emitted_count",
            (batch_size,),
            (torch.int32,),
            device,
        )
        _require_tensor(
            outputs.bonus_emitted,
            "outputs.bonus_emitted",
            (batch_size,),
            (torch.int32,),
            device,
        )
        _require_tensor(
            outputs.committed_kv_slots,
            "outputs.committed_kv_slots",
            (batch_size, width),
            (torch.int32,),
            device,
        )
        _require_tensor(
            outputs.valid, "outputs.valid", (batch_size,), (torch.int32,), device
        )
        _require_tensor(
            outputs.status, "outputs.status", (batch_size,), (torch.int32,), device
        )
        _require_tensor(
            outputs.survival,
            "outputs.survival",
            (batch_size, draft_cols),
            (torch.float32,),
            device,
        )

    write_list = (
        ("outputs.emitted_tokens", outputs.emitted_tokens),
        ("outputs.accepted_drafts", outputs.accepted_drafts),
        ("outputs.emitted_count", outputs.emitted_count),
        ("outputs.bonus_emitted", outputs.bonus_emitted),
        ("outputs.committed_kv_slots", outputs.committed_kv_slots),
        ("outputs.valid", outputs.valid),
        ("outputs.status", outputs.status),
        ("outputs.survival", outputs.survival),
        ("kv_lengths", kv_lengths),
        ("generated_tokens", generated_tokens),
        ("next_pending_token", next_pending_token),
        ("rng_offsets", rng_offsets),
    )
    readonly_list = [
        ("target_logits", target_logits),
        ("target_ids", target_ids),
        ("draft_token_ids", draft_token_ids),
        ("temperatures", temperatures),
        ("top_ps", top_ps),
        ("min_ps", min_ps),
        ("top_ks", top_ks),
        ("seeds", seeds),
        ("offered_drafts", offered_drafts),
        ("proposed_kv_slots", proposed_kv_slots),
        ("max_new_tokens", max_new_tokens),
        ("eos_counts", eos_counts),
    ]
    if max_eos > 0:
        readonly_list.append(("eos_ids", eos_ids))
    if has_draft_probs:
        readonly_list.append(("draft_support_ids", draft_support_ids))
        readonly_list.append(("draft_support_probs", draft_support_probs))
    _check_no_overlap(write_list, tuple(readonly_list))

    logit_dtype_str = "float32" if target_logits.dtype == torch.float32 else "bfloat16"
    fn = compile_tensor_spec_fuse(
        ordinal,
        width,
        k_target,
        s_draft,
        max_eos,
        logit_dtype=logit_dtype_str,
        has_draft_probs=has_draft_probs,
        rng_mode=rng_mode,
        use_pdl=use_pdl,
    )
    fn(
        target_logits,
        target_ids,
        draft_token_ids,
        ds_ids_arg,
        ds_probs_arg,
        temperatures,
        top_ps,
        min_ps,
        top_ks,
        seeds,
        rng_offsets,
        offered_drafts,
        proposed_kv_slots,
        kv_lengths,
        generated_tokens,
        max_new_tokens,
        eos_ids_arg,
        eos_counts,
        next_pending_token,
        outputs.emitted_tokens,
        outputs.accepted_drafts,
        outputs.emitted_count,
        outputs.bonus_emitted,
        outputs.committed_kv_slots,
        outputs.valid,
        outputs.status,
        outputs.survival,
        batch_size=batch_size,
        vocab_size=int(vocab_size),
    )
    return outputs


# =============================================================================
# Independent CPU / PyTorch Reference Oracle (Bit-Exact RNG + Semantics)
# =============================================================================


def _f32(x: float) -> float:
    return float(torch.tensor(x, dtype=torch.float32).item())


def _add_f32(a: float, b: float) -> float:
    return float(
        (
            torch.tensor(a, dtype=torch.float32) + torch.tensor(b, dtype=torch.float32)
        ).item()
    )


def _div_f32(a: float, b: float) -> float:
    return float(
        (
            torch.tensor(a, dtype=torch.float32) / torch.tensor(b, dtype=torch.float32)
        ).item()
    )


def _tree_sum_f32_64(vals: list[float]) -> float:
    """Exact 64-lane binary tree reduction matching TensorSpecFuseKernel SMEM sum."""
    buf = [_f32(v) for v in vals] + [0.0] * (SPEC_FUSE_BLOCK_THREADS - len(vals))
    for stride in (32, 16, 8, 4, 2, 1):
        for i in range(stride):
            buf[i] = _add_f32(buf[i], buf[i + stride])
    return buf[0]


def _hillis_steele_scan_f32_64(vals: list[float]) -> list[float]:
    """Exact 64-lane Hillis-Steele inclusive prefix sum matching TensorSpecFuseKernel."""
    buf = [_f32(v) for v in vals] + [0.0] * (SPEC_FUSE_BLOCK_THREADS - len(vals))
    for offset in (1, 2, 4, 8, 16, 32):
        nxt = list(buf)
        for i in range(offset, SPEC_FUSE_BLOCK_THREADS):
            nxt[i] = _add_f32(buf[i], buf[i - offset])
        buf = nxt
    return buf[: len(vals)]


def spec_fuse_reference(
    *,
    target_logits: torch.Tensor,
    target_ids: torch.Tensor,
    draft_token_ids: torch.Tensor,
    temperatures: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
    top_ks: torch.Tensor,
    seeds: torch.Tensor,
    rng_offsets: torch.Tensor,
    offered_drafts: torch.Tensor,
    proposed_kv_slots: torch.Tensor,
    kv_lengths: torch.Tensor,
    generated_tokens: torch.Tensor,
    max_new_tokens: torch.Tensor,
    eos_ids: torch.Tensor,
    eos_counts: torch.Tensor,
    next_pending_token: torch.Tensor,
    vocab_size: int,
    draft_support_ids: torch.Tensor | None = None,
    draft_support_probs: torch.Tensor | None = None,
    rng_mode: RngMode = "philox",
) -> tuple[SpecFuseOutputs, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent CPU FP32 reference oracle returning outputs + updated state copies."""
    t_logits = target_logits.detach().cpu().float()
    t_ids = target_ids.detach().cpu().to(torch.int32)
    d_toks = draft_token_ids.detach().cpu().to(torch.int32)
    temps = temperatures.detach().cpu().float()
    tps = top_ps.detach().cpu().float()
    mps = min_ps.detach().cpu().float()
    tks = top_ks.detach().cpu().to(torch.int32)
    s_arr = seeds.detach().cpu().to(torch.int64)
    off_arr = rng_offsets.detach().cpu().to(torch.int64).clone()
    off_drafts = offered_drafts.detach().cpu().to(torch.int32)
    prop_slots = proposed_kv_slots.detach().cpu().to(torch.int32)
    kv_lens = kv_lengths.detach().cpu().to(torch.int32).clone()
    gen_toks = generated_tokens.detach().cpu().to(torch.int32).clone()
    max_news = max_new_tokens.detach().cpu().to(torch.int32)
    e_ids = eos_ids.detach().cpu().to(torch.int32)
    e_cnts = eos_counts.detach().cpu().to(torch.int32)
    next_pend = next_pending_token.detach().cpu().to(torch.int32).clone()

    has_draft_probs = draft_support_ids is not None and draft_support_probs is not None
    ds_ids = (
        draft_support_ids.detach().cpu().to(torch.int32) if has_draft_probs else None
    )
    ds_probs = draft_support_probs.detach().cpu().float() if has_draft_probs else None

    b_sz, width, k_target = t_logits.shape
    max_eos = e_ids.shape[1]
    outs = allocate_spec_fuse_outputs(b_sz, width, device="cpu")

    for row in range(b_sz):
        temp = float(temps[row].item())
        tp = float(tps[row].item())
        mp = float(mps[row].item())
        k_req = int(tks[row].item())
        seed = int(s_arr[row].item())
        rng_off = int(off_arr[row].item())
        offered = int(off_drafts[row].item())
        kv_before = int(kv_lens[row].item())
        gen_before = int(gen_toks[row].item())
        max_new = int(max_news[row].item())
        eos_cnt = int(e_cnts[row].item())

        temp_ok = math.isfinite(temp) and temp >= 0.0
        is_greedy = temp_ok and temp == 0.0
        top_p_ok = math.isfinite(tp) and 0.0 <= tp <= 1.0
        min_p_ok = math.isfinite(mp) and 0.0 <= mp <= 1.0
        offered_ok = 0 <= offered <= width - 1
        eos_ok = 0 <= eos_cnt <= max_eos
        state_ok = kv_before >= 0 and gen_before >= 0
        row_valid = (
            temp_ok and top_p_ok and min_p_ok and offered_ok and eos_ok and state_ok
        )
        safe_offered = max(0, min(offered, width - 1))
        k_eff = 1 if is_greedy else (min(k_req, k_target) if k_req > 0 else k_target)

        # Stage 1: per-position sort + filter + renorm
        pos_ids: list[list[int]] = []
        pos_probs: list[list[float]] = []
        for w in range(width):
            if w > safe_offered:
                pos_ids.append([])
                pos_probs.append([])
                continue
            entries: list[tuple[float, int]] = []
            seen_cids: set[int] = set()
            any_bad = False
            any_dup = False
            for j in range(k_target):
                cid = int(t_ids[row, w, j].item())
                lv = float(t_logits[row, w, j].item())
                if 0 <= cid < vocab_size:
                    if math.isnan(lv) or (math.isinf(lv) and lv > 0.0):
                        any_bad = True
                    elif math.isfinite(lv):
                        if cid in seen_cids:
                            any_dup = True
                        seen_cids.add(cid)
                        entries.append((lv, cid))
            entries.sort(key=lambda pair: (-pair[0], pair[1]))
            if any_bad or any_dup or not entries:
                row_valid = False
                pos_ids.append([])
                pos_probs.append([])
                continue
            top1_raw = entries[0][0]
            k_pivot_raw = (
                entries[k_eff - 1][0] if len(entries) >= k_eff else float("-inf")
            )
            if is_greedy:
                filt = [(entries[0][1], 1.0)]
            else:
                active = [(sc, cid) for (sc, cid) in entries if sc >= k_pivot_raw]
                weights = []
                for sc, _ in active:
                    raw_diff = _f32(sc - top1_raw)
                    if math.isfinite(raw_diff):
                        delta = _div_f32(raw_diff, temp)
                    else:
                        delta = _f32((sc - top1_raw) / temp)
                    if math.isfinite(delta):
                        weights.append(
                            float(
                                torch.exp(
                                    torch.tensor(delta, dtype=torch.float32)
                                ).item()
                            )
                        )
                    else:
                        weights.append(0.0)
                w_sum = _tree_sum_f32_64(weights)
                probs = [_div_f32(wt, w_sum) for wt in weights]
                if tp < 1.0:
                    incl = _hillis_steele_scan_f32_64(probs)
                    keep_cands = []
                    for idx_p, pr in enumerate(probs):
                        before = 0.0 if idx_p == 0 else incl[idx_p - 1]
                        if idx_p == 0 or before < tp:
                            keep_cands.append(pr)
                    p_cutoff = min(keep_cands)
                    kept_probs = [pr if pr >= p_cutoff else 0.0 for pr in probs]
                    p_sum = _tree_sum_f32_64(kept_probs)
                    filt = [
                        (cid, _div_f32(pr, p_sum))
                        for (_, cid), pr in zip(active, kept_probs)
                        if pr > 0.0 and p_sum > 0.0
                    ]
                else:
                    filt = [(cid, pr) for (_, cid), pr in zip(active, probs)]
                if mp > 0.0 and filt:
                    p_max = filt[0][1]
                    thresh = _f32(p_max * mp)
                    kept_probs = [
                        pr if (pr > 0.0 and pr >= thresh) else 0.0 for _, pr in filt
                    ]
                    p_sum = _tree_sum_f32_64(kept_probs)
                    filt = (
                        [
                            (cid, _div_f32(pr, p_sum))
                            for (cid, _), pr in zip(filt, kept_probs)
                            if pr > 0.0
                        ]
                        if p_sum > 0.0
                        else []
                    )
            if not filt or sum(pr for _, pr in filt) <= 0.0:
                row_valid = False
                pos_ids.append([])
                pos_probs.append([])
            else:
                pos_ids.append([cid for cid, pr in filt if pr > 0.0])
                pos_probs.append([pr for _, pr in filt if pr > 0.0])

        # Stage 2: rejection sampling
        accepted = 0
        still_accepting = True
        prev_survival = 1.0
        emitted: list[int] = [-1] * width
        if width == 1:
            outs.survival[row, 0] = -1.0
        if width > 1:
            for d in range(width - 1):
                if d >= safe_offered:
                    outs.survival[row, d] = -1.0
                    continue
                draft_id = int(d_toks[row, d].item())
                if not (0 <= draft_id < vocab_size):
                    row_valid = False
                p_x = _f32(
                    sum(
                        pr
                        for cid, pr in zip(pos_ids[d], pos_probs[d])
                        if cid == draft_id
                    )
                )
                if has_draft_probs:
                    assert ds_ids is not None and ds_probs is not None
                    s_d = ds_ids.shape[2]
                    d_raw_probs: list[float] = []
                    d_raw_ids: list[int] = []
                    seen_dids: set[int] = set()
                    for j in range(s_d):
                        did = int(ds_ids[row, d, j].item())
                        dp = float(ds_probs[row, d, j].item())
                        if not (math.isfinite(dp) and dp >= 0.0):
                            row_valid = False
                        elif dp > 0.0:
                            if not (0 <= did < vocab_size):
                                row_valid = False
                            if did in seen_dids:
                                row_valid = False
                            seen_dids.add(did)
                        d_raw_ids.append(did)
                        d_raw_probs.append(dp)
                    d_mass = _tree_sum_f32_64(d_raw_probs)
                    if not (
                        math.isfinite(d_mass) and abs(d_mass - 1.0) <= _PROB_MASS_TOL
                    ):
                        row_valid = False
                    q_x = 0.0
                    for did, dp in zip(d_raw_ids, d_raw_probs):
                        dp_n = _div_f32(dp, d_mass) if d_mass > 0.0 else 0.0
                        if did == draft_id and dp_n > 0.0:
                            q_x = _add_f32(q_x, dp_n)
                    q_x = min(q_x, 1.0)
                    if q_x <= 0.0:
                        row_valid = False
                else:
                    q_x = 1.0
                if q_x > 0.0:
                    ratio = min(_div_f32(p_x, q_x), 1.0)
                elif p_x > 0.0:
                    ratio = 1.0
                else:
                    ratio = 0.0
                prev_survival = _f32(prev_survival * ratio)
                outs.survival[row, d] = prev_survival if row_valid else -1.0

                u_step = rng_uniform_cpu(seed, rng_off + d, rng_mode)
                if (
                    still_accepting
                    and p_x > 0.0
                    and (p_x >= q_x or _f32(u_step * q_x) <= p_x)
                ):
                    emitted[d] = draft_id
                    accepted += 1
                else:
                    still_accepting = False

        # Stage 3: residual or bonus token draw (preserving exact 64-lane positions)
        sample_step = min(accepted, width - 1)
        s_ids = list(pos_ids[sample_step])
        s_probs = list(pos_probs[sample_step])
        s_active = [cid >= 0 and pr > 0.0 for cid, pr in zip(s_ids, s_probs)]
        if width > 1 and accepted < safe_offered and any(s_active):
            if has_draft_probs:
                assert ds_ids is not None and ds_probs is not None
                s_d = ds_ids.shape[2]
                d_raw_ids_s = [
                    int(ds_ids[row, sample_step, j].item()) for j in range(s_d)
                ]
                d_raw_probs_s = [
                    float(ds_probs[row, sample_step, j].item()) for j in range(s_d)
                ]
                d_mass_s = _tree_sum_f32_64(d_raw_probs_s)
                d_norm_probs_s = [
                    _div_f32(dp, d_mass_s) if d_mass_s > 0.0 else 0.0
                    for dp in d_raw_probs_s
                ]
                d_map: dict[int, float] = {}
                for did, dp_n in zip(d_raw_ids_s, d_norm_probs_s):
                    if dp_n > 0.0:
                        d_map[did] = min(_add_f32(d_map.get(did, 0.0), dp_n), 1.0)
                res = [
                    max(_f32(pr - d_map.get(cid, 0.0)), 0.0) if act else 0.0
                    for cid, pr, act in zip(s_ids, s_probs, s_active)
                ]
            else:
                rej_id = int(d_toks[row, sample_step].item())
                res = [
                    max(_f32(pr - (1.0 if cid == rej_id else 0.0)), 0.0) if act else 0.0
                    for cid, pr, act in zip(s_ids, s_probs, s_active)
                ]
            res_mass = _tree_sum_f32_64(res)
            if math.isfinite(res_mass) and res_mass > 0.0:
                s_probs = [_div_f32(rv, res_mass) if rv > 0.0 else 0.0 for rv in res]
                s_active = [rv > 0.0 for rv in res]
            else:
                s_probs = [0.0] * len(s_ids)
                s_active = [False] * len(s_ids)
                row_valid = False

        if not any(s_active):
            row_valid = False
        else:
            u_final = rng_uniform_cpu(seed, rng_off + width, rng_mode)
            scan_in = [pr if act else 0.0 for pr, act in zip(s_probs, s_active)]
            cdfs = _hillis_steele_scan_f32_64(scan_in)
            last_active_idx = max(i for i, act in enumerate(s_active) if act)
            chosen = s_ids[last_active_idx]
            for cid, cdf, act in zip(s_ids, cdfs, s_active):
                if act and cdf > u_final:
                    chosen = cid
                    break
            emitted[sample_step] = chosen

        # Stage 4: EOS + max_new_tokens clip + KV-slot / metadata commit
        final_emitted = 0
        rem = width
        hit_eos = False
        if row_valid:
            raw_emitted = accepted + 1
            rem = max(max_new - gen_before, 0) if max_new > 0 else width
            capped = min(raw_emitted, rem)
            eos_set = {int(e_ids[row, e].item()) for e in range(eos_cnt)}
            final_emitted = capped
            for w in range(capped):
                if emitted[w] in eos_set:
                    final_emitted = w + 1
                    hit_eos = True
                    break
            if (
                kv_before > 0x7FFFFFFF - final_emitted
                or gen_before > 0x7FFFFFFF - final_emitted
            ):
                row_valid = False
            for w in range(final_emitted):
                if int(prop_slots[row, w].item()) < 0:
                    row_valid = False

        if not row_valid:
            outs.valid[row] = 0
            outs.accepted_drafts[row] = 0
            outs.emitted_count[row] = 0
            outs.bonus_emitted[row] = 0
            outs.status[row] = STATUS_ERROR
            outs.emitted_tokens[row].fill_(-1)
            outs.committed_kv_slots[row].fill_(-1)
            outs.survival[row].fill_(-1.0)
            continue

        committed_accepted = min(accepted, final_emitted)
        bonus_flag = (
            1 if (accepted == safe_offered and final_emitted == safe_offered + 1) else 0
        )
        gen_after = gen_before + final_emitted
        hit_limit = max_new > 0 and gen_after >= max_new
        finished = hit_eos or hit_limit or rem == 0

        for w in range(width):
            if w < final_emitted:
                outs.emitted_tokens[row, w] = emitted[w]
                outs.committed_kv_slots[row, w] = int(prop_slots[row, w].item())
            else:
                outs.emitted_tokens[row, w] = -1
                outs.committed_kv_slots[row, w] = -1

        outs.valid[row] = 1
        outs.accepted_drafts[row] = committed_accepted
        outs.emitted_count[row] = final_emitted
        outs.bonus_emitted[row] = bonus_flag
        outs.status[row] = STATUS_FINISHED if finished else STATUS_RUNNING
        kv_lens[row] = kv_before + final_emitted
        gen_toks[row] = gen_after
        next_pend[row] = emitted[final_emitted - 1] if final_emitted > 0 else -1
        next_off_u64 = (rng_off + (width + 1)) & 0xFFFFFFFFFFFFFFFF
        off_arr[row] = (
            next_off_u64 - (1 << 64) if next_off_u64 >= (1 << 63) else next_off_u64
        )

    return outs, kv_lens, gen_toks, next_pend, off_arr


__all__ = [
    "RNG_MODES",
    "RngMode",
    "SPEC_FUSE_BLOCK_THREADS",
    "SPEC_FUSE_MAX_DRAFT_SUPPORT",
    "SPEC_FUSE_MAX_EOS",
    "SPEC_FUSE_MAX_TOPK",
    "SPEC_FUSE_MAX_WIDTH",
    "STATUS_ERROR",
    "STATUS_FINISHED",
    "STATUS_RUNNING",
    "SpecFuseOutputs",
    "TensorSpecFuseKernel",
    "allocate_spec_fuse_outputs",
    "compile_tensor_spec_fuse",
    "launch_tensor_spec_fuse",
    "philox4x32_10_u32_cpu",
    "rng_uniform_cpu",
    "spec_fuse_reference",
    "splitmix64_u32_cpu",
]
