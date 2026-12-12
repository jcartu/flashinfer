"""Experimental, opt-in SM120 sampling from contiguous logits, one CTA per row."""

from contextlib import nullcontext
import os
import sys
from threading import Lock

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float16, Float32, Float64, Int32, Int64, Uint32, Uint64
import torch

from b12x._lib.compile_plan import planning, program_keys, record_program
from b12x._lib.compiler import KernelCompileSpec, compile as compile_cute, run_compiled
from b12x._lib.gating import is_b12x as is_supported
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_f32,
    ld_global_u16,
    ld_global_u64,
)
from b12x._lib.program_cache import register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pdl import parse_pdl_env, sm120_consumer_pdl_enabled
from b12x._lib.utils.pointers import make_ptr

_THREADS = 256
_TYPES = {torch.float16: Float16, torch.bfloat16: BFloat16, torch.float32: Float32}
_ID_BITS = 20  # Round the 18 live bits up to a whole number of radix digits.
_ID_MASK = (1 << _ID_BITS) - 1
_NO_CUTOFF = (1 << (32 + _ID_BITS)) - 1


@cute.jit
def _rng_arg(value: Uint64, stride: Int32, row: Int32):
    # Negative stride denotes an immediate, zero a broadcast device scalar.
    result = value
    if stride >= 0:
        result = ld_global_u64(Int64(value) + Int64(row) * Int64(stride) * Int64(8))
    return result


@cute.jit
def _uniform(seed: Uint64, offset: Uint64, row: Int32):
    # Philox4x32-10: low counter is the four-word block, high counter the row.
    a = Uint32(offset >> Uint64(2))
    b = Uint32(offset >> Uint64(34))
    c = Uint32(row)
    d = Uint32(0)
    k0 = Uint32(seed)
    k1 = Uint32(seed >> Uint64(32))
    for _ in cutlass.range_constexpr(10):
        x = Uint64(a) * Uint64(0xD2511F53)
        y = Uint64(c) * Uint64(0xCD9E8D57)
        a, b, c, d = (
            Uint32(y >> Uint64(32)) ^ b ^ k0,
            Uint32(y),
            Uint32(x >> Uint64(32)) ^ d ^ k1,
            Uint32(x),
        )
        k0 += Uint32(0x9E3779B9)
        k1 += Uint32(0xBB67AE85)
    lane = Uint32(offset) & Uint32(3)
    lo = a if lane == Uint32(0) else b
    hi = c if lane == Uint32(2) else d
    word = lo if lane < Uint32(2) else hi
    return (Float64(word) + Float64(0.5)) * Float64(2.0**-32)


@cute.jit
def _load(logits: cute.Tensor, base: Int64, token: Int32):
    addr = get_ptr_as_int64(logits, base + Int64(token))
    if cutlass.const_expr(logits.element_type == Float32):
        return ld_global_f32(addr)
    else:
        return Float32(ld_global_u16(addr).bitcast(logits.element_type))


def _rank_key(bits, token):
    # Zero-extended IEEE bits. Negative values already sort by descending
    # score. Reverse positive magnitudes, adding one to tie both zeros at
    # 0x80000000. The low bits break ties by ascending ID.
    positive = (bits >> 31) ^ 1
    ordered = (bits ^ (-positive & 0x7FFFFFFF)) + positive
    return (ordered << _ID_BITS) | token


@cute.jit
def _rank(score: Float32, token: Int32):
    return _rank_key(Int64(score.bitcast(Uint32)), Int64(token))


@cute.jit
def _argmax(logits: cute.Tensor, base: Int64, vocab: Int32, winners: cute.Tensor):
    tid = cute.arch.thread_idx()[0]
    best = Int64(_NO_CUTOFF)
    for i in cutlass.range(tid, vocab, _THREADS):
        best = cutlass.min(best, _rank(_load(logits, base, i), i))
    for s in cutlass.range_constexpr(5):
        best = cutlass.min(best, cute.arch.shuffle_sync_bfly(best, offset=1 << s))
    if tid % 32 == 0:
        winners[tid // 32] = best
    cute.arch.sync_threads()
    for w in cutlass.range_constexpr(_THREADS // 32):
        best = cutlass.min(best, winners[w])
    return Int32(best & Int64(_ID_MASK))


@cute.jit
def _reduce_bins(private: cute.Tensor, bins: cute.Tensor):
    # Each warp owns two digits. No floating-point atomics: reduction order
    # must not depend on the scheduling of warps or the previous invocation.
    tid = cute.arch.thread_idx()[0]
    lane = tid % 32
    cute.arch.sync_threads()
    for j in cutlass.range_constexpr(2):
        digit = tid // 32 + j * 8
        total = Float64(0)
        for w in cutlass.range_constexpr(_THREADS // 32):
            total += private[lane + 32 * w, digit]
        for s in cutlass.range_constexpr(5):
            total += cute.arch.shuffle_sync_bfly(total, offset=1 << s)
        if lane == 0:
            bins[digit] = total
    cute.arch.sync_threads()


@cute.jit
def _select(
    logits: cute.Tensor,
    base: Int64,
    vocab: Int32,
    maximum: Float64,
    temperature: Float64,
    min_p: Float64,
    cutoff: Int64,
    target: Float64,
    private: cute.Tensor,
    bins: cute.Tensor,
    *,
    count: cutlass.Constexpr,
    by_id: cutlass.Constexpr,
):
    """Refine an inclusive order statistic four bits at a time.

    For counts the target is an absolute rank. For mass it is a fraction
    of the first histogram, normalized after applying all prior filters.
    """
    tid = cute.arch.thread_idx()[0]
    prefix = Int64(0)
    remaining = target
    start = cutlass.const_expr(16 if by_id else 48)
    shift = Int32(start)
    while shift >= 0:
        for d in cutlass.range_constexpr(16):
            private[tid, d] = Float64(0)
        # Once we reach ID digits, the prefix bounds a contiguous subrange.
        first = Int32(prefix & Int64(_ID_MASK))
        end = vocab
        if shift < 16:
            end = cutlass.min(vocab, first + (Int32(16) << shift))
        for i in cutlass.range(first + tid, end, _THREADS):
            score = _load(logits, base, i)
            rank = _rank(score, i)
            key = rank
            if cutlass.const_expr(by_id):
                key = Int64(i)
            digit = (key - prefix) >> Int64(shift)
            if (rank <= cutoff) & (digit >= Int64(0)) & (digit < Int64(16)):
                mass = Float64(1)
                if cutlass.const_expr(not count):
                    value = Float64(score)
                    if value != maximum:
                        mass = cute.math.exp(
                            (value - maximum) / temperature, fastmath=False
                        )
                        if (mass < min_p) | (min_p == Float64(1)):
                            mass = Float64(0)
                private[tid, Int32(digit)] += mass
        _reduce_bins(private, bins)
        if cutlass.const_expr(not count):
            if shift == start:
                total = Float64(0)
                for d in cutlass.range_constexpr(16):
                    total += bins[d]
                remaining *= total
        # Retain the last nonempty bin if the finer sum rounds down by an ulp.
        before = Float64(0)
        skipped = Float64(0)
        chosen = Int32(-1)
        for d in cutlass.range_constexpr(16):
            mass = bins[d]
            if (mass > Float64(0)) & ((before < remaining) | (chosen < 0)):
                chosen = Int32(d)
                skipped = before
            before += mass
        remaining -= skipped
        prefix |= Int64(chosen) << Int64(shift)
        shift -= 4
        cute.arch.sync_threads()
    return prefix


class FusedTopKTopPMinPSamplingKernel:
    def __init__(self, use_pdl: bool):
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self,
        logits: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        vocab: Int32,
        temperature: Float64,
        min_p: Float64,
        top_k: Int32,
        top_p: Float64,
        seed: Uint64,
        seed_stride: Int32,
        offset: Uint64,
        offset_stride: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            cute.make_tensor(logits, cute.make_layout((Int64(rows) * Int64(vocab),))),
            cute.make_tensor(out, cute.make_layout((rows,))),
            vocab,
            temperature,
            min_p,
            top_k,
            top_p,
            seed,
            seed_stride,
            offset,
            offset_stride,
        ).launch(
            grid=(rows, 1, 1),
            block=(_THREADS, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        logits: cute.Tensor,
        out: cute.Tensor,
        vocab: Int32,
        temperature: Float64,
        min_p: Float64,
        top_k: Int32,
        top_p: Float64,
        seed: Uint64,
        seed_stride: Int32,
        offset: Uint64,
        offset_stride: Int32,
    ):
        row = cute.arch.block_idx()[0]
        base = Int64(row) * Int64(vocab)
        smem = cutlass.memory.SmemAllocator()
        winners = smem.allocate_tensor(Int64, cute.make_layout((_THREADS // 32,)))
        private = smem.allocate_tensor(Float64, cute.make_layout((_THREADS, 16)))
        bins = smem.allocate_tensor(Float64, cute.make_layout((16,)))
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        result = _argmax(logits, base, vocab, winners)
        if (temperature > Float64(0)) & (top_k != 1) & (top_p > Float64(0)):
            maximum = Float64(_load(logits, base, result))
            cutoff = Int64(_NO_CUTOFF)
            # Min-p keeps a prefix of the same order as top-k. Intersecting
            # with that prefix after count selection also handles fewer than k
            # survivors without a separate pass to count them.
            if (top_k > 0) & (top_k < vocab):
                cutoff = _select(
                    logits,
                    base,
                    vocab,
                    maximum,
                    temperature,
                    min_p,
                    cutoff,
                    Float64(top_k),
                    private,
                    bins,
                    count=True,
                    by_id=False,
                )
            if top_p < Float64(1):
                cutoff = _select(
                    logits,
                    base,
                    vocab,
                    maximum,
                    temperature,
                    min_p,
                    cutoff,
                    top_p,
                    private,
                    bins,
                    count=False,
                    by_id=False,
                )
            u = _uniform(
                _rng_arg(seed, seed_stride, row),
                _rng_arg(offset, offset_stride, row),
                row,
            )
            result = Int32(
                _select(
                    logits,
                    base,
                    vocab,
                    maximum,
                    temperature,
                    min_p,
                    cutoff,
                    u,
                    private,
                    bins,
                    count=False,
                    by_id=True,
                )
            )
        if cute.arch.thread_idx()[0] == 0:
            out[row] = result
        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


_CACHE = {}
_LOCK = Lock()
_COMPILE_LOCKS = {}
register_program_cache(_CACHE, lock=_LOCK)


def _pointer(dtype, address):
    return make_ptr(
        dtype, address, cutlass.AddressSpace.gmem, assumed_align=dtype.width // 8
    )


def _compile_args(dtype, stream):
    return (
        _pointer(_TYPES[dtype], 16),
        _pointer(Int32, 16),
        Int32(1),
        Int32(1024),
        Float64(1),
        Float64(0),
        Int32(0),
        Float64(1),
        Uint64(0),
        Int32(-1),
        Uint64(0),
        Int32(-1),
        stream,
    )


def _compile_device(dev, dtype, use_pdl):
    device_ctx = nullcontext() if planning() else torch.cuda.device(dev)
    with device_ctx:
        stream = (
            cute.runtime.make_fake_stream() if planning() else current_cuda_stream()
        )
        return compile_cute(
            FusedTopKTopPMinPSamplingKernel(use_pdl),
            *_compile_args(dtype, stream),
            compile_spec=KernelCompileSpec.from_key(
                "sampling.fused_topk_topp_minp", 1, (str(dtype), use_pdl)
            ),
        )


def _resolve_program(ordinal: int, dtype: torch.dtype, use_pdl: bool | None = None):
    if type(ordinal) is not int or not 0 <= ordinal <= 127:
        raise ValueError("CUDA ordinal must be an integer in [0, 127]")
    if dtype not in _TYPES:
        raise TypeError("expected float16, bfloat16 or float32 logits")
    if use_pdl is not None and type(use_pdl) is not bool:
        raise TypeError("use_pdl must be bool or None")
    dev = torch.device("cuda", ordinal)
    if not planning() and not is_supported(dev):
        raise RuntimeError("sampling requires a supported SM12x CUDA device")
    if use_pdl is None:
        if planning():
            use_pdl = bool(parse_pdl_env(os.environ.get("B12X_SM120_CONSUMER_PDL")))
        else:
            use_pdl = sm120_consumer_pdl_enabled(dev, default=False)
    if planning():
        # The compiler records a deferred carrier for the configured target.
        # Never let a real hit hide a planning request or cache the carrier.
        return _compile_device(dev, dtype, use_pdl)
    key = (ordinal, dtype, use_pdl)
    with _LOCK:
        program = _CACHE.get(key)
        if program is None:
            if key not in _COMPILE_LOCKS:
                _COMPILE_LOCKS[key] = Lock()
            lock = _COMPILE_LOCKS[key]
    if program is None:
        raise_if_kernel_resolution_frozen("sampling", cache_key=key)
        with torch.cuda.device(dev):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("warm up sampling before CUDA graph capture")
        with lock:
            with _LOCK:
                program = _CACHE.get(key)
            if program is None:
                program = _compile_device(dev, dtype, use_pdl)
                with _LOCK:
                    _CACHE[key] = program
    for identity in program_keys(program):
        record_program(identity, program)
    return program


def _validate_parameters(vocab, temperature, min_p, top_k, top_p):
    if not 1024 <= vocab <= 163840:
        raise ValueError("vocab must be in [1024, 163840]")
    if type(top_k) is not int or not 0 <= top_k <= vocab:
        raise ValueError("top_k must be an integer in [0, vocab]")
    if (
        type(temperature) not in (int, float)
        or not 0 <= temperature <= sys.float_info.max
    ):
        raise ValueError("temperature must be a finite nonnegative scalar")
    for name, value in (("min_p", min_p), ("top_p", top_p)):
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be a scalar in [0, 1]")


def _validate_buffer(tensor, name, device):
    if tensor.device != device or not tensor.is_contiguous() or tensor.is_neg():
        raise ValueError(
            f"{name} must be contiguous on {device} without a negative view bit"
        )


def _rng_input(value, name, rows, device):
    if isinstance(value, torch.Tensor):
        _validate_buffer(value, name, device)
        if value.dtype not in (torch.int64, torch.uint64) or value.shape not in (
            (1,),
            (rows,),
        ):
            raise ValueError(
                f"{name} must be int64 or uint64 with shape [1] or [batch]"
            )
        return value.data_ptr(), int(value.numel() != 1)
    if type(value) is not int or not 0 <= value < 2**64:
        raise ValueError(f"{name} must be an unsigned 64-bit integer or tensor")
    return value, -1


def _check_overlap(out, *inputs):
    if out.numel():
        start = out.data_ptr()
        for value in inputs:
            if isinstance(value, torch.Tensor):
                ptr = value.data_ptr()
                if ptr < start + out.nbytes and start < ptr + value.nbytes:
                    raise ValueError("out must not overlap logits, seed or offset")


def fused_topk_topp_minp_sampling(
    logits: torch.Tensor,
    *,
    temperature: float = 1.0,
    min_p: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    seed: int | torch.Tensor,
    offset: int | torch.Tensor = 0,
    out: torch.Tensor | None = None,
    use_pdl: bool | None = None,
) -> torch.Tensor:
    """Sample one int32 token per row. Warm up before capturing a CUDA graph.

    Supply contiguous [batch, vocab] FP16, BF16 or FP32 CUDA logits without
    NaNs (1024 <= vocab <= 163840). Ties prefer smaller IDs. Zero temperature,
    zero top_p or top_k=1 returns argmax. Otherwise keep weights at least
    min_p times the maximum, at most top_k entries (0 disables), then the
    shortest descending prefix reaching top_p of the remaining mass. Both
    probability controls are in [0, 1]. All equal maxima have unit weight,
    including infinite ties. Sampling traverses the survivors in token order.

    The Philox subsequence is the batch row. Seed and word offset are unsigned
    64-bit integers or contiguous [1] or [batch] int64/uint64 device tensors
    interpreted as bit patterns. Advance offset by one between draws. To vary
    draws on replay, update the device inputs in place. Optional contiguous
    int32 out has shape [batch] and must not overlap any input.
    """
    if not logits.is_cuda or logits.ndim != 2:
        raise ValueError("expected CUDA logits of shape [batch, vocab]")
    dev = logits.device
    _validate_buffer(logits, "logits", dev)
    if logits.dtype not in _TYPES:
        raise TypeError("expected float16, bfloat16 or float32 logits")
    rows, vocab = logits.shape
    if rows >= 2**31:
        raise ValueError("batch exceeds the CUDA grid limit")
    _validate_parameters(vocab, temperature, min_p, top_k, top_p)
    seed_value, seed_stride = _rng_input(seed, "seed", rows, dev)
    offset_value, offset_stride = _rng_input(offset, "offset", rows, dev)
    if out is None:
        out = torch.empty(rows, dtype=torch.int32, device=dev)
    else:
        _validate_buffer(out, "out", dev)
        if out.dtype != torch.int32 or out.shape != (rows,):
            raise ValueError("out must have shape [batch] and dtype int32")
        _check_overlap(out, logits, seed, offset)
    if rows == 0:
        return out
    program = _resolve_program(dev.index, logits.dtype, use_pdl)
    with torch.cuda.device(dev):
        run_compiled(
            program,
            (
                _pointer(_TYPES[logits.dtype], logits.data_ptr()),
                _pointer(Int32, out.data_ptr()),
                Int32(rows),
                Int32(vocab),
                Float64(temperature),
                Float64(min_p),
                Int32(top_k),
                Float64(top_p),
                Uint64(seed_value),
                Int32(seed_stride),
                Uint64(offset_value),
                Int32(offset_stride),
                current_cuda_stream(),
            ),
        )
    return out
