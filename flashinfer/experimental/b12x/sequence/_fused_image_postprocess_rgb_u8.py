# SPDX-License-Identifier: Apache-2.0
"""Single-launch NCHW image conversion to packed RGB or RGBA uint8."""

from __future__ import annotations

import re
from dataclasses import dataclass
from threading import RLock

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import (
    BFloat16,
    Float16,
    Float32,
    Int32,
    Int64,
    Uint8,
    Uint32,
    const_expr,
)
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import (
    attach_programs,
    planning,
    record_program,
    retain_program_carriers,
)
from b12x._lib.compiler import (
    KernelCompileSpec,
    compile as compile_cute,
    run_compiled,
)
from b12x._lib.gating import default_is_supported
from b12x._lib.intrinsics.conversion import f16x2_to_f32x2
from b12x._lib.intrinsics.math import fmax_f32, fmin_f32
from b12x._lib.intrinsics.memory import (
    ld_global_nc_v2_u32,
    ld_global_nc_v4_f32,
    ld_global_v2_u32,
    ld_global_v4_f32,
    st_global_v4_u32,
    u32_as_f32,
)
from b12x._lib.program_cache import register_program_cache
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr

IMAGE_RGB_U8 = 3
IMAGE_RGBA_U8 = 4
_THREADS = 256
_PIXELS_PER_THREAD = 16
_TILE_PIXELS = _THREADS * _PIXELS_PER_THREAD
_MAX_DEVICE_ORDINAL = 63
_PROGRAM_CACHE: dict[tuple[object, ...], object] = {}
_PROGRAM_CACHE_LOCK = RLock()
register_program_cache(_PROGRAM_CACHE, lock=_PROGRAM_CACHE_LOCK)


def _validate_channels(channels: int) -> None:
    if type(channels) is not int:
        raise TypeError("channels must be an int, not bool")
    if channels not in (IMAGE_RGB_U8, IMAGE_RGBA_U8):
        raise ValueError("channels must be 3 for RGB or 4 for RGBA")


def _input_type(dtype: torch.dtype):
    if dtype == torch.float32:
        return Float32, "fp32", 4
    if dtype == torch.bfloat16:
        return BFloat16, "bf16", 2
    if dtype == torch.float16:
        return Float16, "fp16", 2
    raise TypeError("input dtype must be FP32, BF16, or FP16")


def _validate_pdl(use_pdl: bool) -> None:
    if type(use_pdl) is not bool:
        raise TypeError("use_pdl must be bool")


@dsl_user_op
def _round_to_u32(value: Float32, *, loc=None, ip=None) -> Uint32:
    """Convert an in-range FP32 value with IEEE round-to-nearest-even."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(value).ir_value(loc=loc, ip=ip)],
            "{ .reg .s32 q; cvt.rni.s32.f32 q, $1; mov.b32 $0, q; }",
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _to_byte(value: Float32) -> Uint32:
    clamped = fmin_f32(fmax_f32(value, Float32(-1.0)), Float32(1.0))
    scaled = (clamped + Float32(1.0)) * Float32(127.5)
    rounded = _round_to_u32(scaled)
    return cutlass.select_(value != value, Uint32(0), rounded)


class FusedImagePostprocessRgbU8Kernel:
    """Fused clamp, scale, round, and NCHW to NHWC uint8 packing."""

    def __init__(
        self,
        channels: int,
        input_dtype: torch.dtype,
        *,
        use_pdl: bool = True,
    ) -> None:
        _validate_channels(channels)
        _validate_pdl(use_pdl)
        _, self.input_kind, self.element_size = _input_type(input_dtype)
        self.channels = channels
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self,
        source: cute.Pointer,
        output: cute.Pointer,
        batch: Int32,
        height: Int32,
        width: Int32,
        stream: cuda.CUstream,
    ) -> None:
        pixels = Int64(height) * Int64(width)
        self.kernel(source, output, height, width).launch(
            grid=(Int32(cute.ceil_div(pixels, _TILE_PIXELS)), batch, 1),
            block=(_THREADS, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        source: cute.Pointer,
        output: cute.Pointer,
        height: Int32,
        width: Int32,
    ) -> None:
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tile, batch_index, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        plane = Int64(height) * Int64(width)
        start = (Int64(tile) * Int64(_THREADS) + Int64(thread)) * Int64(
            _PIXELS_PER_THREAD
        )
        batch_index = Int64(batch_index)
        source_base = Int64(source.toint())
        output_base = Int64(output.toint())
        source_batch = batch_index * Int64(self.channels) * plane
        # Output offsets below count pixels, not bytes. An RGB batch can start
        # off a 16-byte boundary even when every input plane is aligned.
        output_batch = batch_index * plane
        destination = output_base + (output_batch + start) * Int64(self.channels)
        load_alignment = Int64(4 * self.element_size)
        vector_ok = (
            (start + Int64(_PIXELS_PER_THREAD) <= plane)
            & ((plane % Int64(4)) == Int64(0))
            & ((source_base % load_alignment) == Int64(0))
            & ((destination % Int64(16)) == Int64(0))
        )

        if vector_ok:
            values = cute.make_rmem_tensor((self.channels, 16), Float32)
            for channel in cutlass.range_constexpr(self.channels):
                channel_offset = source_batch + Int64(channel) * plane + start
                for group in cutlass.range_constexpr(4):
                    address = source_base + (channel_offset + Int64(group * 4)) * Int64(
                        self.element_size
                    )
                    if const_expr(self.input_kind == "fp32"):
                        if const_expr(self.use_pdl):
                            v0, v1, v2, v3 = ld_global_v4_f32(address)
                        else:
                            v0, v1, v2, v3 = ld_global_nc_v4_f32(address)
                    else:
                        if const_expr(self.use_pdl):
                            p0, p1 = ld_global_v2_u32(address)
                        else:
                            p0, p1 = ld_global_nc_v2_u32(address)
                        if const_expr(self.input_kind == "bf16"):
                            v0 = u32_as_f32(p0 << Uint32(16))
                            v1 = u32_as_f32(p0 & Uint32(0xFFFF0000))
                            v2 = u32_as_f32(p1 << Uint32(16))
                            v3 = u32_as_f32(p1 & Uint32(0xFFFF0000))
                        else:
                            v0, v1 = f16x2_to_f32x2(p0)
                            v2, v3 = f16x2_to_f32x2(p1)
                    item = group * 4
                    values[channel, item] = v0
                    values[channel, item + 1] = v1
                    values[channel, item + 2] = v2
                    values[channel, item + 3] = v3

            words = cute.make_rmem_tensor((self.channels * 4,), Uint32)
            for group in cutlass.range_constexpr(4):
                item = group * 4
                if const_expr(self.channels == IMAGE_RGB_U8):
                    r0 = _to_byte(values[0, item])
                    g0 = _to_byte(values[1, item])
                    b0 = _to_byte(values[2, item])
                    r1 = _to_byte(values[0, item + 1])
                    g1 = _to_byte(values[1, item + 1])
                    b1 = _to_byte(values[2, item + 1])
                    r2 = _to_byte(values[0, item + 2])
                    g2 = _to_byte(values[1, item + 2])
                    b2 = _to_byte(values[2, item + 2])
                    r3 = _to_byte(values[0, item + 3])
                    g3 = _to_byte(values[1, item + 3])
                    b3 = _to_byte(values[2, item + 3])
                    words[group * 3] = (
                        r0 | (g0 << Uint32(8)) | (b0 << Uint32(16)) | (r1 << Uint32(24))
                    )
                    words[group * 3 + 1] = (
                        g1 | (b1 << Uint32(8)) | (r2 << Uint32(16)) | (g2 << Uint32(24))
                    )
                    words[group * 3 + 2] = (
                        b2 | (r3 << Uint32(8)) | (g3 << Uint32(16)) | (b3 << Uint32(24))
                    )
                else:
                    for lane in cutlass.range_constexpr(4):
                        r = _to_byte(values[0, item + lane])
                        g = _to_byte(values[1, item + lane])
                        b = _to_byte(values[2, item + lane])
                        a = _to_byte(values[3, item + lane])
                        words[group * 4 + lane] = (
                            r | (g << Uint32(8)) | (b << Uint32(16)) | (a << Uint32(24))
                        )

            for chunk in cutlass.range_constexpr(self.channels):
                word = chunk * 4
                st_global_v4_u32(
                    destination + Int64(chunk * 16),
                    words[word],
                    words[word + 1],
                    words[word + 2],
                    words[word + 3],
                )
        else:
            for item in cutlass.range_constexpr(_PIXELS_PER_THREAD):
                pixel = start + Int64(item)
                if pixel < plane:
                    for channel in cutlass.range_constexpr(self.channels):
                        source_offset = source_batch + Int64(channel) * plane + pixel
                        value = Float32(source[source_offset])
                        output[
                            (output_batch + pixel) * Int64(self.channels)
                            + Int64(channel)
                        ] = Uint8(_to_byte(value))

        if const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


@dataclass(frozen=True)
class _Program:
    raw: object

    def run(self, args: tuple[object, ...]) -> None:
        for key in self.__b12x_programs__:
            record_program(key, self)
        run_compiled(self.raw, args)


def launch_grid(batch: int, height: int, width: int) -> tuple[int, int, int]:
    """Return runtime launch geometry without specializing a compiled program."""
    for name, value in (("batch", batch), ("height", height), ("width", width)):
        if type(value) is not int:
            raise TypeError(f"{name} must be an int, not bool")
        if value <= 0:
            raise ValueError(f"{name} must be positive")
    if batch > 65535:
        raise ValueError("batch exceeds CUDA grid y limit")
    if height * width >= 2**31:
        raise ValueError("height times width must fit in Int32")
    return ((height * width + _TILE_PIXELS - 1) // _TILE_PIXELS, batch, 1)


def _valid_device_arg(device: object) -> bool:
    if device is None:
        return True
    if type(device) is int:
        return 0 <= device <= _MAX_DEVICE_ORDINAL
    if isinstance(device, str):
        if device == "cuda":
            return True
        match = re.fullmatch(r"cuda:(0|[1-9][0-9]{0,2})", device)
        return match is not None and int(match.group(1)) <= _MAX_DEVICE_ORDINAL
    if isinstance(device, torch.device):
        return device.type == "cuda" and (
            device.index is None or 0 <= device.index <= _MAX_DEVICE_ORDINAL
        )
    return False


def is_supported(device=None) -> bool:
    """Return support without raising for malformed or unavailable devices."""
    if not _valid_device_arg(device):
        return False
    try:
        if device is not None:
            ordinal = device if type(device) is int else torch.device(device).index
            if ordinal is not None and ordinal >= torch.cuda.device_count():
                return False
        return bool(default_is_supported(device))
    except (RuntimeError, TypeError, ValueError):
        return False


def _compile_device(device: object) -> int:
    if isinstance(device, bool) or not _valid_device_arg(device):
        raise TypeError("device must be None, a CUDA device, or a non-bool int")
    if device is None:
        return int(torch.cuda.current_device())
    ordinal = device if type(device) is int else torch.device(device).index
    if ordinal is None:
        ordinal = int(torch.cuda.current_device())
    if ordinal >= torch.cuda.device_count():
        raise ValueError(f"CUDA device ordinal {ordinal} is out of range")
    return int(ordinal)


def _fake_args(input_dtype: torch.dtype) -> tuple[object, ...]:
    dtype, _, _ = _input_type(input_dtype)
    return (
        make_ptr(dtype, 16, cute.AddressSpace.gmem, assumed_align=dtype.width // 8),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=1),
        Int32(1),
        Int32(1),
        Int32(1),
        current_cuda_stream(),
    )


def _get_program(
    channels: int,
    input_dtype: torch.dtype,
    use_pdl: bool,
    ordinal: int,
) -> _Program:
    _validate_channels(channels)
    _input_type(input_dtype)
    _validate_pdl(use_pdl)
    if type(ordinal) is not int:
        raise TypeError("device ordinal must be an int, not bool")
    key = (ordinal, input_dtype, channels, use_pdl)
    is_planning = planning()
    if not is_planning:
        with _PROGRAM_CACHE_LOCK:
            cached = _PROGRAM_CACHE.get(key)
        if cached is not None:
            for program in cached.__b12x_programs__:
                record_program(program, cached)
            retain_program_carriers(cached)
            return cached
    entry = FusedImagePostprocessRgbU8Kernel(channels, input_dtype, use_pdl=use_pdl)
    with torch.cuda.device(ordinal):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "image postprocess must be compiled and warm before capture"
            )
        raw = compile_cute(
            entry,
            *_fake_args(input_dtype),
            compile_spec=KernelCompileSpec.from_key(
                "sequence.fused_image_postprocess_rgb_u8",
                1,
                (str(input_dtype), channels, use_pdl),
            ),
        )
    program = attach_programs(_Program(raw), raw)
    if not is_planning:
        with _PROGRAM_CACHE_LOCK:
            program = _PROGRAM_CACHE.setdefault(key, program)
    retain_program_carriers(program)
    return program


def compile_fused_image_postprocess_rgb_u8(
    channels: int,
    input_dtype: torch.dtype,
    *,
    device=None,
    use_pdl: bool = True,
) -> None:
    """Compile one static dtype, channel, and PDL specialization for ``device`` (current CUDA device when ``None``)."""
    _get_program(channels, input_dtype, use_pdl, _compile_device(device))


def _overlaps(source: torch.Tensor, output: torch.Tensor) -> bool:
    source_start = source.data_ptr()
    output_start = output.data_ptr()
    source_end = source_start + source.numel() * source.element_size()
    output_end = output_start + output.numel() * output.element_size()
    return source_start < output_end and output_start < source_end


def fused_image_postprocess_rgb_u8(
    source: torch.Tensor,
    *,
    output: torch.Tensor,
    use_pdl: bool = True,
) -> torch.Tensor:
    """Convert contiguous NCHW FP32, BF16, or FP16 into caller-owned NHWC uint8."""
    _validate_pdl(use_pdl)
    if source.ndim != 4 or source.shape[1] not in (IMAGE_RGB_U8, IMAGE_RGBA_U8):
        raise ValueError("source must have shape [B, 3 or 4, H, W]")
    if not source.is_cuda or not source.is_contiguous():
        raise ValueError("source must be contiguous CUDA NCHW storage")
    if any(type(size) is not int or size <= 0 for size in source.shape):
        raise ValueError("source dimensions must be positive")
    if source.shape[0] * source.shape[2] * source.shape[3] >= 2**31:
        raise ValueError("source launch geometry exceeds the Int32 domain")
    _input_type(source.dtype)
    channels = source.shape[1]
    expected_shape = (source.shape[0], source.shape[2], source.shape[3], channels)
    if output.shape != expected_shape or output.dtype != torch.uint8:
        raise ValueError("output must be uint8 with shape [B, H, W, C]")
    if output.device != source.device or not output.is_contiguous():
        raise ValueError("output must be contiguous NHWC storage on the source device")
    if _overlaps(source, output):
        raise ValueError("output must not alias source")

    batch, _, height, width = source.shape
    launch_grid(batch, height, width)
    ordinal = source.device.index
    if ordinal is None:
        ordinal = torch.cuda.current_device()
    with torch.cuda.device(ordinal):
        args = (
            make_ptr(
                _input_type(source.dtype)[0],
                source.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=source.element_size(),
            ),
            make_ptr(
                Uint8,
                output.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=1,
            ),
            Int32(batch),
            Int32(height),
            Int32(width),
            current_cuda_stream(),
        )
        _get_program(channels, source.dtype, use_pdl, int(ordinal)).run(args)
    return output


def clear_caches() -> None:
    with _PROGRAM_CACHE_LOCK:
        _PROGRAM_CACHE.clear()


__all__ = [
    "IMAGE_RGB_U8",
    "IMAGE_RGBA_U8",
    "FusedImagePostprocessRgbU8Kernel",
    "compile_fused_image_postprocess_rgb_u8",
    "fused_image_postprocess_rgb_u8",
    "is_supported",
    "launch_grid",
    "clear_caches",
]
