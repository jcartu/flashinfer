# SPDX-License-Identifier: Apache-2.0
"""Single-launch channel-wise Wan RMS normalization and optional SiLU.

Uses L2-clamp normalization (``max(sqrt(sum(x^2, dim=1)), 1e-12) * sqrt(C) * gamma``)
rather than ``flashinfer.fused_rmsnorm_silu`` (which adds ``eps=1e-6`` inside the mean).
"""

from __future__ import annotations

import math
from threading import RLock

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float16, Float32, Int32, Int64

from b12x._lib.compile_plan import (
    attach_programs,
    compile_only_launches_enabled,
    load_programs,
    planning,
    program_keys,
    record_program,
    retain_program_carriers,
)
from b12x._lib.compiler import KernelCompileSpec, compile as compile_cute, run_compiled
from b12x._lib.gating import default_is_supported
from b12x._lib.intrinsics.math import div_rn_f32
from b12x._lib.program_cache import register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import _normalize_cuda_device, current_cuda_stream
from b12x._lib.utils.pointers import make_ptr

SUPPORTED_CHANNELS = (144, 288, 576, 1152)
_THREADS = 128
_WARPS = _THREADS // 32
_EPSILON = 1.0e-12
_DTYPE_TO_CUTE = {
    torch.bfloat16: BFloat16,
    torch.float16: Float16,
    torch.float32: Float32,
}
_PROGRAM_CACHE = {}
_PROGRAM_CACHE_LOCK = RLock()
register_program_cache(_PROGRAM_CACHE, lock=_PROGRAM_CACHE_LOCK)


class FusedWanRmsNormSiluKernel:
    """Normalize C at every NCHW spatial position, then optionally apply SiLU."""

    def __init__(
        self,
        channels: int,
        *,
        input_dtype=BFloat16,
        output_dtype=BFloat16,
        channels_last: bool = False,
        apply_silu: bool = True,
        use_pdl: bool = True,
        fast_math: bool = False,
    ) -> None:
        if type(channels) is not int or channels not in SUPPORTED_CHANNELS:
            raise ValueError(f"channels must be one of {SUPPORTED_CHANNELS}")
        if input_dtype not in _DTYPE_TO_CUTE.values():
            raise TypeError("input_dtype must be BFloat16, Float16, or Float32")
        if output_dtype not in _DTYPE_TO_CUTE.values():
            raise TypeError("output_dtype must be BFloat16, Float16, or Float32")
        for name, value in (
            ("channels_last", channels_last),
            ("apply_silu", apply_silu),
            ("use_pdl", use_pdl),
            ("fast_math", fast_math),
        ):
            if type(value) is not bool:
                raise TypeError(f"{name} must be bool")
        self.channels = channels
        self.input_dtype = input_dtype
        self.output_dtype = output_dtype
        self.channels_last = channels_last
        self.apply_silu = apply_silu
        self.use_pdl = use_pdl
        self.fast_math = fast_math
        self.scale = math.sqrt(channels)

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        gamma: cute.Pointer,
        out: cute.Pointer,
        batch: Int32,
        height: Int32,
        width: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(x, gamma, out, height, width).launch(
            grid=(batch * height * width, 1, 1),
            block=(_THREADS, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        x: cute.Pointer,
        gamma: cute.Pointer,
        out: cute.Pointer,
        height: Int32,
        width: Int32,
    ) -> None:
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        row, _, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        lane = thread % 32
        warp = thread // 32
        row64 = Int64(row)
        if cutlass.const_expr(self.channels_last):
            row_base = row64 * Int64(self.channels)
            channel_stride = Int64(1)
        else:
            spatial = Int64(height) * Int64(width)
            batch = row64 // spatial
            pixel = row64 % spatial
            row_base = batch * Int64(self.channels) * spatial + pixel
            channel_stride = spatial

        total = Float32(0.0)
        for item in cutlass.range_constexpr((self.channels + _THREADS - 1) // _THREADS):
            channel = thread + item * _THREADS
            if channel < self.channels:
                index = row_base + Int64(channel) * channel_stride
                value = Float32(x[index])
                total = total + value * value
        for stage in cutlass.range_constexpr(5):
            total = total + cute.arch.shuffle_sync_bfly(total, offset=1 << stage)

        allocator = cutlass.utils.SmemAllocator()
        partials = allocator.allocate_tensor(
            Float32, cute.make_layout((_WARPS,)), byte_alignment=16
        )
        if lane == 0:
            partials[warp] = total
        cute.arch.sync_threads()
        if thread == 0:
            reduced = partials[0]
            for index in cutlass.range_constexpr(1, _WARPS):
                reduced = reduced + partials[index]
            partials[0] = reduced
        cute.arch.sync_threads()

        norm = cute.math.sqrt(partials[0], fastmath=self.fast_math)
        # Preserve NaN: ordered `<` is False for NaN, matching clamp_min / F.normalize.
        denominator = Float32(_EPSILON) if norm < Float32(_EPSILON) else norm
        for item in cutlass.range_constexpr((self.channels + _THREADS - 1) // _THREADS):
            channel = thread + item * _THREADS
            if channel < self.channels:
                index = row_base + Int64(channel) * channel_stride
                value = div_rn_f32(Float32(x[index]), denominator)
                value = value * Float32(self.scale) * Float32(gamma[channel])
                if cutlass.const_expr(self.apply_silu):
                    sigmoid = div_rn_f32(
                        Float32(1.0),
                        Float32(1.0) + cute.math.exp(-value, fastmath=self.fast_math),
                    )
                    value = value * sigmoid
                out[index] = self.output_dtype(value)
        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


def is_supported(device=None) -> bool:
    """Return whether device is a supported SM120/SM121 CUDA device."""
    if isinstance(device, bool) or not isinstance(
        device, (type(None), int, str, torch.device)
    ):
        return False
    try:
        if device is not None:
            _compile_device(device)
        return bool(default_is_supported(device))
    except (RuntimeError, ValueError, TypeError, AssertionError, OverflowError):
        return False


def _compile_device(device) -> torch.device:
    if isinstance(device, bool):
        raise ValueError("device must be a CUDA device, ordinal, string, or None")
    if isinstance(device, str) and device.startswith("cuda:"):
        suffix = device[5:]
        if (
            not suffix.isascii()
            or not suffix.isdigit()
            or len(suffix) > 3
            or str(int(suffix)) != suffix
        ):
            raise ValueError("malformed CUDA ordinal")
        device = int(suffix)
    dev, idx = _normalize_cuda_device(device)
    if dev is None:
        if device is None:
            idx = int(torch.cuda.current_device())
            dev = torch.device("cuda", idx)
        else:
            raise ValueError(f"CUDA device ordinal out of range: {device}")
    if dev.type != "cuda":
        raise ValueError(f"CUDA device required, got {dev}")
    if idx is None:
        idx = int(torch.cuda.current_device())
        dev = torch.device("cuda", idx)
    if idx < 0 or idx >= torch.cuda.device_count():
        raise ValueError(f"CUDA device ordinal out of range: {idx}")
    return dev


def compile_fused_wan_rms_norm_silu(
    channels: int,
    *,
    input_dtype=torch.bfloat16,
    output_dtype=torch.bfloat16,
    channels_last: bool = False,
    apply_silu: bool = True,
    use_pdl: bool = True,
    fast_math: bool = False,
    device=None,
    stream=None,
):
    """Compile one static channel/dtype/layout variant for dynamic image sizes."""
    if type(channels) is not int or channels not in SUPPORTED_CHANNELS:
        raise ValueError(f"channels must be one of {SUPPORTED_CHANNELS}")
    if input_dtype not in _DTYPE_TO_CUTE or output_dtype not in _DTYPE_TO_CUTE:
        raise TypeError("input and output dtypes must be BF16, FP16, or FP32")
    for name, value in (
        ("channels_last", channels_last),
        ("apply_silu", apply_silu),
        ("use_pdl", use_pdl),
        ("fast_math", fast_math),
    ):
        if type(value) is not bool:
            raise TypeError(f"{name} must be bool")
    dev = _compile_device(device)
    spec_key = (
        channels,
        str(input_dtype).removeprefix("torch."),
        str(output_dtype).removeprefix("torch."),
        channels_last,
        apply_silu,
        use_pdl,
        fast_math,
    )
    key = (dev.index, *spec_key)
    is_planning = planning()
    if not is_planning:
        with _PROGRAM_CACHE_LOCK:
            cached = _PROGRAM_CACHE.get(key)
        if cached is not None:
            retain_program_carriers(cached)
            for program_key in program_keys(cached):
                record_program(program_key, cached)
            return cached

    in_type, out_type = _DTYPE_TO_CUTE[input_dtype], _DTYPE_TO_CUTE[output_dtype]
    entry = FusedWanRmsNormSiluKernel(
        channels,
        input_dtype=in_type,
        output_dtype=out_type,
        channels_last=channels_last,
        apply_silu=apply_silu,
        use_pdl=use_pdl,
        fast_math=fast_math,
    )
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
            raise RuntimeError("compile the fused Wan norm before CUDA graph capture")
        cu_stream = current_cuda_stream() if stream is None else stream
        raise_if_kernel_resolution_frozen(
            "cute.compile", target=entry, cache_key=spec_key
        )
        pointers = tuple(
            make_ptr(dtype, 16, cute.AddressSpace.gmem, assumed_align=dtype.width // 8)
            for dtype in (in_type, Float32, out_type)
        )
        program = compile_cute(
            entry,
            *pointers,
            Int32(1),
            Int32(1),
            Int32(1),
            cu_stream,
            compile_spec=KernelCompileSpec.from_key(
                "norm.fused_wan_rms_norm_silu", 1, spec_key
            ),
        )
        if not is_planning and not compile_only_launches_enabled():
            load_programs(program)

    def launch(x_ptr, gamma_ptr, out_ptr, batch, height, width, launch_stream):
        return run_compiled(
            program,
            (x_ptr, gamma_ptr, out_ptr, batch, height, width, launch_stream),
        )

    attach_programs(launch, program)
    for program_key in program_keys(program):
        record_program(program_key, program)
    if is_planning:
        retain_program_carriers(launch)
        return launch
    with _PROGRAM_CACHE_LOCK:
        cached = _PROGRAM_CACHE.setdefault(key, launch)
    retain_program_carriers(cached)
    return cached


def clear_caches() -> None:
    with _PROGRAM_CACHE_LOCK:
        _PROGRAM_CACHE.clear()


def _overlaps(a: torch.Tensor, b: torch.Tensor) -> bool:
    if not a.numel() or not b.numel():
        return False
    a_begin, b_begin = a.data_ptr(), b.data_ptr()
    return a_begin < b_begin + b.nbytes and b_begin < a_begin + a.nbytes


def fused_wan_rms_norm_silu(
    x: torch.Tensor,
    gamma: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    apply_silu: bool = True,
    use_pdl: bool = True,
    fast_math: bool = False,
) -> torch.Tensor:
    """Apply WanRMS_norm along dim=1 (L2-clamp 1e-12, distinct from rmsnorm eps=1e-6) + optional SiLU."""
    if x.ndim != 4:
        raise ValueError("x must have shape [B, C, H, W]")
    batch, channels, height, width = map(int, x.shape)
    if batch < 0 or height <= 0 or width <= 0 or batch * height * width >= 2**31:
        raise ValueError("x must have positive spatial dimensions and a valid grid")
    if x.device.type != "cuda" or x.dtype not in _DTYPE_TO_CUTE:
        raise TypeError("x must be a CUDA BF16, FP16, or FP32 tensor")
    if gamma.shape != (channels,) or gamma.dtype != torch.float32:
        raise ValueError("gamma must be FP32 with shape [C]")
    if not gamma.is_cuda or gamma.device != x.device or not gamma.is_contiguous():
        raise ValueError("gamma must be contiguous on the input device")
    channels_last = x.is_contiguous(memory_format=torch.channels_last)
    if not x.is_contiguous() and not channels_last:
        raise ValueError("x must be contiguous NCHW or channels-last NHWC storage")
    if out is None:
        out = torch.empty_like(x, memory_format=torch.preserve_format)
    if out.shape != x.shape or out.dtype not in _DTYPE_TO_CUTE:
        raise ValueError("out must have input shape and BF16, FP16, or FP32 dtype")
    if out.device != x.device:
        raise ValueError("out must share the input device")
    if channels_last:
        if not out.is_contiguous(memory_format=torch.channels_last):
            raise ValueError("channels-last input requires channels-last output")
    elif not out.is_contiguous():
        raise ValueError("contiguous NCHW input requires contiguous NCHW output")
    exact_inplace = (
        out.data_ptr() == x.data_ptr()
        and out.dtype == x.dtype
        and out.stride() == x.stride()
        and out.nbytes == x.nbytes
    )
    if (_overlaps(x, out) and not exact_inplace) or _overlaps(gamma, out):
        raise ValueError(
            "out may only alias x via exact same-dtype/same-layout in-place and must not overlap gamma"
        )
    if batch == 0:
        if channels not in SUPPORTED_CHANNELS:
            raise ValueError(f"channels must be one of {SUPPORTED_CHANNELS}")
        if not all(type(flag) is bool for flag in (apply_silu, use_pdl, fast_math)):
            raise TypeError("apply_silu, use_pdl and fast_math must be bool")
        return out

    launch = compile_fused_wan_rms_norm_silu(
        channels,
        input_dtype=x.dtype,
        output_dtype=out.dtype,
        channels_last=channels_last,
        apply_silu=apply_silu,
        use_pdl=use_pdl,
        fast_math=fast_math,
        device=x.device,
    )
    pointers = tuple(
        make_ptr(
            dtype,
            tensor.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=dtype.width // 8,
        )
        for dtype, tensor in zip(
            (_DTYPE_TO_CUTE[x.dtype], Float32, _DTYPE_TO_CUTE[out.dtype]),
            (x, gamma, out),
            strict=True,
        )
    )
    with torch.cuda.device(x.device):
        launch(
            *pointers,
            Int32(batch),
            Int32(height),
            Int32(width),
            current_cuda_stream(),
        )
    return out


__all__ = [
    "FusedWanRmsNormSiluKernel",
    "SUPPORTED_CHANNELS",
    "clear_caches",
    "compile_fused_wan_rms_norm_silu",
    "fused_wan_rms_norm_silu",
    "is_supported",
]
