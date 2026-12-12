# SPDX-License-Identifier: Apache-2.0
"""Experimental SM12x diffusion inference. Opt in by importing this module.

Call ``sage3_diffusion_attn(q, k, v, key_valid=mask)`` on contiguous BF16
[B, sequence, heads, channels] tensors. This is a SageAttention3-style hybrid:
only QK uses NVFP4. No causal masking, dropout, backward or persistent KV cache.
Warm once outside graph capture with the same dimension, alignment and options.
"""

from contextlib import nullcontext
import math

import cutlass.cute as cute
from cutlass import Float32, Int32, Int64
import torch

from b12x._lib.compile_plan import (
    compile_only_launches_enabled,
    load_programs,
    planning,
    program_keys,
    record_program,
    retain_program_carriers,
)
from b12x._lib.compiler import KernelCompileSpec, run_compiled
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.gating import default_is_supported
from b12x._lib.program_cache import program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled

from ._kernel import BM, BN, CHUNK, Sage3

__all__ = ["compile_sage3_diffusion_attn", "is_supported", "sage3_diffusion_attn"]


def _compile_args(stream):
    return (*((Int64(0),) * 10), *((Int32(1),) * 5), Float32(1), stream)


def _specialization(dev, head_dim, has_key_valid, vector, fast_math, use_pdl):
    if type(head_dim) is not int or head_dim not in (64, 128):
        raise ValueError("head_dim must be 64 or 128")
    if use_pdl is None:
        use_pdl = sm120_consumer_pdl_enabled(dev, default=False)
    if not all(type(x) is bool for x in (has_key_valid, vector, fast_math, use_pdl)):
        raise TypeError(
            "has_key_valid, vector, fast_math and resolved use_pdl must be bool"
        )
    return head_dim, has_key_valid, vector, fast_math, use_pdl


def _build(dev, key):
    raise_if_kernel_resolution_frozen("sage3_diffusion_attn")
    offline = planning() and not torch.cuda.is_available()
    with nullcontext() if offline else torch.cuda.device(dev):
        if not offline and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("warm sage3_diffusion_attn before CUDA graph capture")
        stream = cute.runtime.make_fake_stream() if offline else current_cuda_stream()
        spec = KernelCompileSpec.from_key(
            "attention.sage3_diffusion",
            1,
            key,
            labels=("dim", "masked", "vector", "fast_math", "use_pdl"),
        )
        raw = b12x_compile(Sage3(*key), *_compile_args(stream), compile_spec=spec)
        # Keep the launch contract on the executable carrier, not in the
        # portable compile spec. Passing compiled= never resolves another kernel.
        raw._sage3_launch = (dev, key)
        if not planning() and not compile_only_launches_enabled():
            load_programs(raw)
        return raw


_cached = program_cache(_build)


def _resolve(dev, key, compiled=None):
    if not planning() and not is_supported(dev):
        raise RuntimeError("sage3_diffusion_attn requires SM120 or SM121 and CuTe DSL")
    if compiled is None:
        factory = _build if planning() or compile_only_launches_enabled() else _cached
        compiled = factory(dev, key)
    elif getattr(compiled, "_sage3_launch", None) != (dev, key):
        raise ValueError("compiled program does not match device or specialization")
    for program in program_keys(compiled):
        record_program(program, compiled)
    retain_program_carriers(compiled)
    return compiled


def _parse_cuda_device(device) -> torch.device:
    # torch.device can narrow large ordinals before the support check.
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


def compile_sage3_diffusion_attn(
    head_dim: int,
    *,
    has_key_valid: bool = False,
    vector: bool = True,
    fast_math: bool = False,
    use_pdl: bool | None = None,
    device=None,
):
    """Return a sequence-independent executable, or a deferred planning carrier.

    ``vector=True`` requires 16-byte Q/K/V and 4-byte output alignment. Offline
    planning uses the b12x compiler's configured target and a fake stream.
    """
    dev = _parse_cuda_device(device)
    if dev.index is None:
        dev = torch.device(
            "cuda", torch.cuda.current_device() if torch.cuda.is_available() else 0
        )
    key = _specialization(dev, head_dim, has_key_valid, vector, fast_math, use_pdl)
    return _resolve(dev, key)


def _layout(b, m, n, hq, hk, d):
    if d not in (64, 128) or hk <= 0 or hq <= 0 or hq % hk:
        raise ValueError("expected D=64 or 128 and Hq a positive multiple of Hkv")
    # Index products and launch counts use signed i32. Byte offsets widen
    # before multiplication. Counts in the masked reduction are exact in f32.
    qrows = b * hq * ((m + BM - 1) // BM * BM)
    krows = b * hk * ((n + BN - 1) // BN * BN)
    if max(m, n) > 2**24 or max(b, hq, hk, qrows * d, krows * d) >= 2**31:
        raise ValueError("shape exceeds sequence or int32 grid/index limits")
    stride = d // 2 + d // 16 + 4
    # Packed arrays and V are multiples of a full tile. Put the unpadded
    # partial reductions last so every other plane starts on a 16-byte boundary.
    pk = qrows * stride
    pv = pk + krows * stride
    mean = pv + krows * d * 2
    sums = mean + b * hk * d * 4
    size = sums + b * hk * ((n + CHUNK - 1) // CHUNK) * (d + 1) * 4
    return pk, pv, mean, sums, size


def sage3_diffusion_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    key_valid: torch.Tensor | None = None,
    softmax_scale: float | None = None,
    out: torch.Tensor | None = None,
    fast_math: bool = False,
    use_pdl: bool | None = None,
    compiled=None,
) -> torch.Tensor:
    """Noncausal MHA/GQA for Q[B,M,Hq,D], K/V[B,N,Hkv,D], D=64 or 128.

    ``key_valid`` is contiguous bool/uint8 [B,N], nonzero for keys to include
    in both K centering and softmax. Empty or fully masked KV yields zeros.
    ``fast_math`` enables approximate exp2. Input and output are BF16; use
    finite activations in the normal FP32 reduction and dot-product range.
    """
    if q.ndim != 4 or k.ndim != 4 or k.shape != v.shape or q.shape[::3] != k.shape[::3]:
        raise ValueError("expected matching [B,S,H,D] Q/K/V with identical K/V shapes")
    b, m, hq, d = q.shape
    _, n, hk, _ = k.shape
    pk, pv, mean, sums, size = _layout(b, m, n, hq, hk, d)
    dev = q.device
    inputs = (q, k, v)
    if key_valid is not None:
        if (
            key_valid.shape != (b, n)
            or key_valid.dtype not in (torch.bool, torch.uint8)
            or key_valid.device != dev
            or not key_valid.is_contiguous()
        ):
            raise ValueError(
                "key_valid must be contiguous bool or uint8 [B,N] on the input device"
            )
        inputs += (key_valid,)
    if out is not None:
        if out.shape != q.shape:
            raise ValueError("out shape must match q")
        for x in inputs:
            if (
                x.numel()
                and out.numel()
                and x.device == dev
                and out.device == dev
                and x.data_ptr() < out.data_ptr() + out.nbytes
                and out.data_ptr() < x.data_ptr() + x.nbytes
            ):
                raise ValueError("out must not overlap inputs")
    for x in (q, k, v, out):
        if x is not None and (
            x.device != dev
            or x.dtype != torch.bfloat16
            or not x.is_contiguous()
            or x.data_ptr() % 2
        ):
            raise ValueError(
                "expected contiguous, naturally aligned BF16 tensors on one device"
            )
    scale = d**-0.5 if softmax_scale is None else float(softmax_scale)
    if not math.isfinite(scale) or abs(scale) > torch.finfo(torch.float32).max:
        raise ValueError("softmax_scale must be finite in FP32")
    vector = not any(x.data_ptr() % 16 for x in (q, k, v)) and (
        out is None or out.data_ptr() % 4 == 0
    )
    key = _specialization(dev, d, key_valid is not None, vector, fast_math, use_pdl)
    if not q.numel() or not n:
        return torch.zeros_like(q) if out is None else out.zero_()
    if dev.type != "cuda":
        raise ValueError("CUDA tensors required")
    raw = _resolve(dev, key, compiled)
    if planning() or compile_only_launches_enabled():
        return torch.empty_like(q) if out is None else out
    with torch.cuda.device(dev):
        if out is None:
            out = torch.empty_like(q)
        scratch = torch.empty(size, device=dev, dtype=torch.uint8)
        base = scratch.data_ptr()
        if base % 16 or (vector and out.data_ptr() % 4):
            raise ValueError("misaligned scratch or output allocation")
        run_compiled(
            raw,
            (
                Int64(q.data_ptr()),
                Int64(k.data_ptr()),
                Int64(v.data_ptr()),
                Int64(0 if key_valid is None else key_valid.data_ptr()),
                Int64(out.data_ptr()),
                Int64(base + sums),
                Int64(base + mean),
                Int64(base),
                Int64(base + pk),
                Int64(base + pv),
                Int32(b),
                Int32(m),
                Int32(n),
                Int32(hq),
                Int32(hk),
                Float32(scale),
                current_cuda_stream(),
            ),
        )
    return out
