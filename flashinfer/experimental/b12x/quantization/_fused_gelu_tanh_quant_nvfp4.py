# SPDX-FileCopyrightText: Copyright (c) 2026 FlashInfer team
# SPDX-License-Identifier: Apache-2.0

"""Single-launch SM120 GELU(tanh) and block-16 NVFP4 quantization."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
import re
import threading

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float16, Float32, Int32, Int64, Uint8, Uint32, Uint64
import torch
import torch.nn.functional as F

from b12x._lib.compile_plan import (
    attach_programs,
    compile_only_launches_enabled,
    load_programs,
    planning,
    program_keys,
    record_program,
    retain_program_carriers,
)
from b12x._lib.compile_pool import CompileJob
from b12x._lib.compiler import (
    KernelCompileSpec,
    compile as b12x_compile,
    run_compiled,
)
from b12x._lib.gating import default_is_supported
from b12x._lib.intrinsics.constants import FLOAT8_E4M3_MAX
from b12x._lib.intrinsics.conversion import (
    cvt_e2m1x8_f32,
    cvt_f32_to_e4m3,
    f16x2_to_f32x2,
    fp8_e4m3_to_f32_and_rcp,
)
from b12x._lib.intrinsics.math import fabs_f32, fmax_f32, fmin_f32, rcp_approx_ftz
from b12x._lib.intrinsics.memory import (
    ld_global_f32,
    ld_global_nc_v4_f32,
    ld_global_nc_v4_u32,
    ld_global_u16,
    ld_global_v4_f32,
    ld_global_v4_u32,
    st_global_u8,
    st_global_u64,
    u32_as_f32,
)
from b12x._lib.intrinsics.packed import (
    bfloat2_to_float2_scaled,
    half2_to_float2_scaled,
)
from b12x._lib.intrinsics.quantization import quantize_block_fp4
from b12x._lib.intrinsics.reference import swizzle_block_scale
from b12x._lib.program_cache import program_cache, register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr
from b12x.preparation import (
    BackendConfig,
    FrozenMapping,
    MemoryRequirements,
    Plan,
    custom_plan,
    make_fixed_contract,
)
from b12x.preparation.types import require_prepared

COMPILE_ID = "quantization.fused_gelu_tanh_quant_nvfp4"
COMPILE_VERSION = 1
DEFAULT_THREADS = 256
MAX_GRID_CTAS = 4096
MAX_INT32 = (1 << 31) - 1
GELU_SQRT_2_OVER_PI = 0.7978845608028654
GELU_CUBIC_COEFF = 0.044715
SUPPORTED_SCALE_LAYOUTS = ("linear", "swizzled")
DIT_FFN_WIDTHS = (3072, 4096, 8192, 12288, 14336, 16384)
_CUDA_DEVICE_STR_RE = re.compile(r"^cuda(?::(0|[1-9][0-9]{0,2}))?$")
_MAX_CUDA_ORDINAL_EXCLUSIVE = 128


def _strict_int(
    value: object,
    *,
    name: str,
    minimum: int = 0,
    maximum: int = MAX_INT32,
    multiple_of: int | None = None,
) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be a strict int, got {value!r}")
    if value < minimum or value > maximum:
        raise ValueError(f"{name} must be in [{minimum}, {maximum}], got {value}")
    if multiple_of is not None and value % multiple_of:
        raise ValueError(f"{name} must be divisible by {multiple_of}, got {value}")
    return value


def _strict_bool(value: object, *, name: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{name} must be a strict bool, got {value!r}")
    return value


def _dtype_name(dtype: object, *, bias: bool = False) -> str:
    names = {
        "bf16": "bf16",
        "bfloat16": "bf16",
        "fp16": "fp16",
        "float16": "fp16",
    }
    if bias:
        names.update({"fp32": "fp32", "float32": "fp32"})
    if dtype in (torch.bfloat16, BFloat16):
        return "bf16"
    if dtype in (torch.float16, Float16):
        return "fp16"
    if bias and dtype in (torch.float32, Float32):
        return "fp32"
    if isinstance(dtype, str) and dtype in names:
        return names[dtype]
    kind = "bias_dtype" if bias else "input_dtype"
    raise ValueError(f"unsupported {kind} {dtype!r}")


def _torch_dtype(name: str | None) -> torch.dtype:
    return {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }[name]


def _cute_dtype(name: str | None):
    if name == "bf16":
        return BFloat16
    if name == "fp16":
        return Float16
    if name == "fp32":
        return Float32
    return Uint8


def _validate_config(
    *,
    n: int,
    input_dtype: str | torch.dtype = "bf16",
    has_bias: bool = False,
    bias_dtype: str | torch.dtype | None = None,
    scale_layout: str = "linear",
    fast_math: bool = False,
    use_pdl: bool = False,
    threads: int = DEFAULT_THREADS,
    x_aligned: bool = True,
    bias_aligned: bool = True,
    packed_aligned: bool = True,
) -> tuple[int, str, bool, str | None, str, bool, bool, int, bool, bool, bool]:
    n = _strict_int(n, name="n", minimum=16, multiple_of=16)
    input_name = _dtype_name(input_dtype)
    has_bias = _strict_bool(has_bias, name="has_bias")
    if has_bias:
        bias_name = (
            input_name if bias_dtype is None else _dtype_name(bias_dtype, bias=True)
        )
    elif bias_dtype is not None:
        raise ValueError("bias_dtype must be None when has_bias is False")
    else:
        bias_name = None
    if type(scale_layout) is not str or scale_layout not in SUPPORTED_SCALE_LAYOUTS:
        raise ValueError(
            f"scale_layout must be linear or swizzled, got {scale_layout!r}"
        )
    fast_math = _strict_bool(fast_math, name="fast_math")
    use_pdl = _strict_bool(use_pdl, name="use_pdl")
    threads = _strict_int(
        threads, name="threads", minimum=32, maximum=1024, multiple_of=32
    )
    alignments = tuple(
        _strict_bool(value, name=name)
        for name, value in (
            ("x_aligned", x_aligned),
            ("bias_aligned", bias_aligned),
            ("packed_aligned", packed_aligned),
        )
    )
    if not has_bias and not alignments[1]:
        raise ValueError("bias_aligned must be True when has_bias is False")
    return (
        n,
        input_name,
        has_bias,
        bias_name,
        scale_layout,
        fast_math,
        use_pdl,
        threads,
        *alignments,
    )


def nvfp4_scale_shape(m: int, n: int, scale_layout: str = "linear") -> tuple[int, int]:
    m = _strict_int(m, name="m")
    n = _strict_int(n, name="n", minimum=16, multiple_of=16)
    if scale_layout == "linear":
        return (m, n // 16)
    if scale_layout == "swizzled":
        if m > MAX_INT32 - 127:
            raise ValueError("padded row count exceeds the int32 launch ABI")
        return (((m + 127) // 128) * 128, ((n // 16 + 3) // 4) * 4)
    raise ValueError(f"scale_layout must be linear or swizzled, got {scale_layout!r}")


def compute_grid_x(m: int, n: int, scale_layout: str = "linear") -> int:
    shape = nvfp4_scale_shape(m, n, scale_layout)
    rows = shape[0] if scale_layout == "swizzled" else m
    return min(rows, MAX_GRID_CTAS)


def _resolve_cuda_device(device: torch.device | str | int | None) -> torch.device:
    if isinstance(device, bool):
        raise TypeError("device must not be bool")
    if device is None:
        if not torch.cuda.is_available():
            raise ValueError("CUDA device required")
        return torch.device("cuda", torch.cuda.current_device())
    if type(device) is int:
        ordinal = device
    elif isinstance(device, str):
        match = _CUDA_DEVICE_STR_RE.fullmatch(device)
        if match is None:
            raise ValueError(f"invalid CUDA device string {device!r}")
        if match.group(1) is None:
            if not torch.cuda.is_available():
                raise ValueError("CUDA device required")
            return torch.device("cuda", torch.cuda.current_device())
        ordinal = int(match.group(1))
    elif isinstance(device, torch.device):
        if device.type != "cuda":
            raise ValueError(f"CUDA device required, got {device}")
        if device.index is None:
            if not torch.cuda.is_available():
                raise ValueError("CUDA device required")
            return torch.device("cuda", torch.cuda.current_device())
        ordinal = device.index
    else:
        raise TypeError(f"unsupported device type {type(device).__name__}")
    if ordinal < 0 or ordinal >= _MAX_CUDA_ORDINAL_EXCLUSIVE:
        raise ValueError(f"invalid CUDA device ordinal {device!r}")
    if torch.cuda.is_available() and ordinal >= torch.cuda.device_count():
        raise ValueError(f"CUDA device ordinal {ordinal} is out of range")
    return torch.device("cuda", ordinal)


def is_supported(device: torch.device | str | int | None = None) -> bool:
    try:
        if device is None:
            return bool(default_is_supported(None))
        resolved = _resolve_cuda_device(device)
        if resolved.index is not None and resolved.index >= torch.cuda.device_count():
            return False
        return bool(default_is_supported(resolved))
    except (RuntimeError, ValueError, TypeError, AssertionError):
        return False


@cute.jit
def _flat(pointer: cute.Pointer):
    return cute.make_tensor(pointer, cute.make_layout((Int64(1) << Int64(50),)))


@cute.jit
def _canonicalize_zero_signs(packed: Uint32) -> Uint32:
    magnitude = packed & Uint32(0x77777777)
    nonzero = magnitude | (magnitude >> Uint32(1)) | (magnitude >> Uint32(2))
    nonzero = nonzero & Uint32(0x11111111)
    return packed & (Uint32(0x77777777) | (nonzero << Uint32(3)))


@cute.jit
def _quantize_block_fast(
    values: cute.Tensor, max_abs: Float32, global_scale: Float32
) -> tuple[Uint64, Uint8]:
    packed = Uint64(0)
    scale_byte = Uint8(0)
    if global_scale != Float32(0.0):
        scale_float = (max_abs * global_scale) * rcp_approx_ftz(Float32(6.0))
        scale_float = fmin_f32(scale_float, Float32(FLOAT8_E4M3_MAX))
        scale_u32 = cvt_f32_to_e4m3(scale_float)
        scale_byte = Uint8(scale_u32 & Uint32(0xFF))
        inv_scale = fp8_e4m3_to_f32_and_rcp(scale_u32)
        if inv_scale != Float32(0.0):
            q = cute.make_rmem_tensor((16,), Float32)
            for i in cutlass.range_constexpr(16):
                q[i] = (values[i] * global_scale) * inv_scale
            lo = _canonicalize_zero_signs(
                cvt_e2m1x8_f32(q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7])
            )
            hi = _canonicalize_zero_signs(
                cvt_e2m1x8_f32(q[8], q[9], q[10], q[11], q[12], q[13], q[14], q[15])
            )
            packed = (Uint64(hi) << Uint64(32)) | Uint64(lo)
    return packed, scale_byte


class FusedGeluTanhQuantNvfp4Kernel:
    """Ungated FP32 GELU(tanh) with in-register NVFP4 block quantization."""

    def __init__(
        self,
        *,
        n: int,
        input_dtype: str | torch.dtype = "bf16",
        has_bias: bool = False,
        bias_dtype: str | torch.dtype | None = None,
        scale_layout: str = "linear",
        fast_math: bool = False,
        use_pdl: bool = False,
        threads: int = DEFAULT_THREADS,
        x_aligned: bool = True,
        bias_aligned: bool = True,
        packed_aligned: bool = True,
    ) -> None:
        (
            self.n,
            self.input_dtype,
            self.has_bias,
            self.bias_dtype,
            self.scale_layout,
            self.fast_math,
            self.use_pdl,
            self.threads,
            self.x_aligned,
            self.bias_aligned,
            self.packed_aligned,
        ) = _validate_config(
            n=n,
            input_dtype=input_dtype,
            has_bias=has_bias,
            bias_dtype=bias_dtype,
            scale_layout=scale_layout,
            fast_math=fast_math,
            use_pdl=use_pdl,
            threads=threads,
            x_aligned=x_aligned,
            bias_aligned=bias_aligned,
            packed_aligned=packed_aligned,
        )
        self.blocks = self.n // 16
        self.k_tiles = (self.blocks + 3) // 4
        self.padded_blocks = self.k_tiles * 4
        self.chunks = (self.blocks + self.threads - 1) // self.threads
        self.is_swizzled = self.scale_layout == "swizzled"
        self.is_bf16 = self.input_dtype == "bf16"
        self.bias_is_bf16 = self.bias_dtype == "bf16"
        self.bias_is_fp32 = self.bias_dtype == "fp32"

    @cute.jit
    def _gelu(self, value: Float32) -> Float32:
        # Adding a finite FP32 bias to a BF16 extreme can overflow before GELU.
        if cutlass.const_expr(self.has_bias):
            limit = Float32(3.4028234663852886e38)
            value = fmin_f32(fmax_f32(value, -limit), limit)
        inner = Float32(GELU_SQRT_2_OVER_PI) * (
            value + Float32(GELU_CUBIC_COEFF) * value * value * value
        )
        inner = fmin_f32(fmax_f32(inner, Float32(-20.0)), Float32(20.0))
        tanh = cute.math.tanh(inner, fastmath=self.fast_math)
        return Float32(0.5) * value * (Float32(1.0) + tanh)

    @cute.jit
    def _load_x(self, address: Int64) -> cute.Tensor:
        values = cute.make_rmem_tensor((16,), Float32)
        if cutlass.const_expr(self.x_aligned):
            words = cute.make_rmem_tensor((8,), Uint32)
            w0, w1, w2, w3 = ld_global_v4_u32(address)
            w4, w5, w6, w7 = ld_global_v4_u32(address + Int64(16))
            for i, word in enumerate((w0, w1, w2, w3, w4, w5, w6, w7)):
                words[i] = word
            for i in cutlass.range_constexpr(8):
                if cutlass.const_expr(self.is_bf16):
                    values[2 * i], values[2 * i + 1] = bfloat2_to_float2_scaled(
                        words[i], Float32(1.0)
                    )
                else:
                    values[2 * i], values[2 * i + 1] = half2_to_float2_scaled(
                        words[i], Float32(1.0)
                    )
        else:
            for i in cutlass.range_constexpr(0, 16, 2):
                lo = Uint32(ld_global_u16(address + Int64(2 * i)))
                hi = Uint32(ld_global_u16(address + Int64(2 * i + 2)))
                packed = lo | (hi << Uint32(16))
                if cutlass.const_expr(self.is_bf16):
                    values[i] = u32_as_f32(lo << Uint32(16))
                    values[i + 1] = u32_as_f32(hi << Uint32(16))
                else:
                    values[i], values[i + 1] = f16x2_to_f32x2(packed)
        return values

    @cute.jit
    def _add_bias(self, values: cute.Tensor, address: Int64) -> None:
        if cutlass.const_expr(not self.has_bias):
            return
        if cutlass.const_expr(self.bias_aligned):
            if cutlass.const_expr(self.bias_is_fp32):
                for chunk in cutlass.range_constexpr(4):
                    if cutlass.const_expr(self.use_pdl):
                        b0, b1, b2, b3 = ld_global_v4_f32(address + Int64(chunk * 16))
                    else:
                        b0, b1, b2, b3 = ld_global_nc_v4_f32(
                            address + Int64(chunk * 16)
                        )
                    values[4 * chunk] = values[4 * chunk] + b0
                    values[4 * chunk + 1] = values[4 * chunk + 1] + b1
                    values[4 * chunk + 2] = values[4 * chunk + 2] + b2
                    values[4 * chunk + 3] = values[4 * chunk + 3] + b3
            else:
                words = cute.make_rmem_tensor((8,), Uint32)
                if cutlass.const_expr(self.use_pdl):
                    w0, w1, w2, w3 = ld_global_v4_u32(address)
                    w4, w5, w6, w7 = ld_global_v4_u32(address + Int64(16))
                else:
                    w0, w1, w2, w3 = ld_global_nc_v4_u32(address)
                    w4, w5, w6, w7 = ld_global_nc_v4_u32(address + Int64(16))
                for i, word in enumerate((w0, w1, w2, w3, w4, w5, w6, w7)):
                    words[i] = word
                for i in cutlass.range_constexpr(8):
                    if cutlass.const_expr(self.bias_is_bf16):
                        b0, b1 = bfloat2_to_float2_scaled(words[i], Float32(1.0))
                    else:
                        b0, b1 = half2_to_float2_scaled(words[i], Float32(1.0))
                    values[2 * i] = values[2 * i] + b0
                    values[2 * i + 1] = values[2 * i + 1] + b1
        else:
            for i in cutlass.range_constexpr(16):
                if cutlass.const_expr(self.bias_is_fp32):
                    bias = ld_global_f32(address + Int64(i * 4))
                else:
                    bits = Uint32(ld_global_u16(address + Int64(i * 2)))
                    if cutlass.const_expr(self.bias_is_bf16):
                        bias = u32_as_f32(bits << Uint32(16))
                    else:
                        bias, _ = f16x2_to_f32x2(bits)
                values[i] = values[i] + bias

    @cute.jit
    def _scale_address(self, base: Int64, row: Int64, block: Int32) -> Int64:
        if cutlass.const_expr(self.is_swizzled):
            row_in_tile = Int32(row & Int64(127))
            return (
                base
                + (row >> Int64(7)) * Int64(self.k_tiles * 512)
                + Int64(block >> Int32(2)) * Int64(512)
                + Int64(row_in_tile & Int32(31)) * Int64(16)
                + Int64(row_in_tile >> Int32(5)) * Int64(4)
                + Int64(block & Int32(3))
            )
        return base + row * Int64(self.blocks) + Int64(block)

    @cute.jit
    def __call__(
        self,
        x_ptr: cute.Pointer,
        bias_ptr: cute.Pointer,
        global_scale_ptr: cute.Pointer,
        packed_ptr: cute.Pointer,
        scale_ptr: cute.Pointer,
        runtime_m: Int32,
        runtime_rows: Int32,
        runtime_grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            x_ptr,
            bias_ptr,
            global_scale_ptr,
            packed_ptr,
            scale_ptr,
            runtime_m,
            runtime_rows,
        ).launch(
            grid=(runtime_grid_x, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        x_ptr: cute.Pointer,
        bias_ptr: cute.Pointer,
        global_scale_ptr: cute.Pointer,
        packed_ptr: cute.Pointer,
        scale_ptr: cute.Pointer,
        runtime_m: Int32,
        runtime_rows: Int32,
    ) -> None:
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        tid = Int32(cute.arch.thread_idx()[0])
        bid = Int64(cute.arch.block_idx()[0])
        gdim = Int64(cute.arch.grid_dim()[0])
        x_base = Int64(x_ptr.toint())
        bias_base = Int64(bias_ptr.toint())
        packed_base = Int64(packed_ptr.toint())
        scale_base = Int64(scale_ptr.toint())
        global_scale = Float32(_flat(global_scale_ptr)[Int32(0)])
        row = bid
        while row < Int64(runtime_rows):
            if row < Int64(runtime_m):
                for chunk in cutlass.range_constexpr(self.chunks):
                    block = Int32(chunk * self.threads) + tid
                    if block < Int32(self.blocks):
                        column = block * Int32(16)
                        x_address = (
                            x_base + row * Int64(self.n * 2) + Int64(column) * Int64(2)
                        )
                        values = self._load_x(x_address)
                        if cutlass.const_expr(self.has_bias):
                            self._add_bias(
                                values,
                                bias_base
                                + Int64(column) * Int64(4 if self.bias_is_fp32 else 2),
                            )
                        max_abs = Float32(0.0)
                        for i in cutlass.range_constexpr(16):
                            values[i] = self._gelu(values[i])
                            max_abs = fmax_f32(max_abs, fabs_f32(values[i]))
                        if cutlass.const_expr(self.fast_math):
                            packed, scale_byte = _quantize_block_fast(
                                values, max_abs, global_scale
                            )
                        else:
                            packed, scale_byte = quantize_block_fp4(
                                values, max_abs, global_scale
                            )
                        packed_address = (
                            packed_base
                            + row * Int64(self.n // 2)
                            + Int64(block) * Int64(8)
                        )
                        if cutlass.const_expr(self.packed_aligned):
                            st_global_u64(packed_address, packed)
                        else:
                            for i in cutlass.range_constexpr(8):
                                st_global_u8(
                                    packed_address + Int64(i),
                                    Uint8((packed >> Uint64(i * 8)) & Uint64(0xFF)),
                                )
                        st_global_u8(
                            self._scale_address(scale_base, row, block), scale_byte
                        )
                    elif cutlass.const_expr(self.is_swizzled):
                        if block < Int32(self.padded_blocks):
                            st_global_u8(
                                self._scale_address(scale_base, row, block), Uint8(0)
                            )
            elif cutlass.const_expr(self.is_swizzled):
                block = tid
                while block < Int32(self.padded_blocks):
                    st_global_u8(self._scale_address(scale_base, row, block), Uint8(0))
                    block = block + Int32(self.threads)
            row = row + gdim
        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


@dataclass(frozen=True)
class FusedGeluTanhQuantNvfp4Key:
    device_ordinal: int
    n: int
    input_dtype: str
    has_bias: bool
    bias_dtype: str | None
    scale_layout: str
    fast_math: bool
    use_pdl: bool
    threads: int
    x_aligned: bool
    bias_aligned: bool
    packed_aligned: bool


@dataclass(frozen=True)
class CompiledFusedGeluTanhQuantNvfp4:
    key: FusedGeluTanhQuantNvfp4Key
    raw: object
    x_cute_dtype: object
    bias_cute_dtype: object


_PROGRAM_CACHE: dict[FusedGeluTanhQuantNvfp4Key, CompiledFusedGeluTanhQuantNvfp4] = {}
_PROGRAM_CACHE_LOCK = threading.RLock()
register_program_cache(_PROGRAM_CACHE, lock=_PROGRAM_CACHE_LOCK)


def clear_caches() -> None:
    with _PROGRAM_CACHE_LOCK:
        _PROGRAM_CACHE.clear()


def program_cache_size() -> int:
    with _PROGRAM_CACHE_LOCK:
        return len(_PROGRAM_CACHE)


def _record_entry(entry):
    retain_program_carriers(entry)
    for program in program_keys(entry):
        record_program(program)
    return entry


def _stream_is_capturing(stream: cuda.CUstream | None) -> bool:
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return True
    if stream is not None:
        result, status = cuda.cuStreamIsCapturing(stream)
        return (
            result != cuda.CUresult.CUDA_SUCCESS
            or status != cuda.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_NONE
        )
    return False


def compile_fused_gelu_tanh_quant_nvfp4(
    *,
    n: int,
    input_dtype: str | torch.dtype = "bf16",
    has_bias: bool = False,
    bias_dtype: str | torch.dtype | None = None,
    scale_layout: str = "linear",
    fast_math: bool = False,
    use_pdl: bool = False,
    threads: int = DEFAULT_THREADS,
    x_aligned: bool = True,
    bias_aligned: bool = True,
    packed_aligned: bool = True,
    device: torch.device | str | int | None = None,
    stream: cuda.CUstream | None = None,
) -> CompiledFusedGeluTanhQuantNvfp4:
    config = _validate_config(
        n=n,
        input_dtype=input_dtype,
        has_bias=has_bias,
        bias_dtype=bias_dtype,
        scale_layout=scale_layout,
        fast_math=fast_math,
        use_pdl=use_pdl,
        threads=threads,
        x_aligned=x_aligned,
        bias_aligned=bias_aligned,
        packed_aligned=packed_aligned,
    )
    dev = _resolve_cuda_device(device)
    key = FusedGeluTanhQuantNvfp4Key(int(dev.index), *config)
    is_deferred = planning() or compile_only_launches_enabled()
    with _PROGRAM_CACHE_LOCK:
        cached = None if is_deferred else _PROGRAM_CACHE.get(key)
    if cached is not None:
        return _record_entry(cached)

    kernel = FusedGeluTanhQuantNvfp4Kernel(
        n=config[0],
        input_dtype=config[1],
        has_bias=config[2],
        bias_dtype=config[3],
        scale_layout=config[4],
        fast_math=config[5],
        use_pdl=config[6],
        threads=config[7],
        x_aligned=config[8],
        bias_aligned=config[9],
        packed_aligned=config[10],
    )
    spec_key = config
    raise_if_kernel_resolution_frozen("cute.compile", target=kernel, cache_key=spec_key)
    with torch.cuda.device(dev):
        if _stream_is_capturing(stream):
            raise RuntimeError("compile cache miss during CUDA Graph capture")
        raw = b12x_compile(
            kernel,
            make_ptr(
                _cute_dtype(config[1]),
                16,
                cute.AddressSpace.gmem,
                assumed_align=16 if config[8] else 2,
            ),
            make_ptr(
                _cute_dtype(config[3]),
                16,
                cute.AddressSpace.gmem,
                assumed_align=16 if config[9] else 2,
            ),
            make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(
                Uint8,
                16,
                cute.AddressSpace.gmem,
                assumed_align=8 if config[10] else 1,
            ),
            make_ptr(
                Uint8,
                16,
                cute.AddressSpace.gmem,
                assumed_align=1,
            ),
            Int32(1),
            Int32(128 if config[4] == "swizzled" else 1),
            Int32(1),
            current_cuda_stream() if stream is None else stream,
            compile_spec=KernelCompileSpec.from_key(
                COMPILE_ID, COMPILE_VERSION, spec_key
            ),
        )
        if not is_deferred:
            load_programs(raw)
    compiled = CompiledFusedGeluTanhQuantNvfp4(
        key=key,
        raw=raw,
        x_cute_dtype=_cute_dtype(config[1]),
        bias_cute_dtype=_cute_dtype(config[3]),
    )
    attach_programs(compiled, raw)
    if not is_deferred:
        with _PROGRAM_CACHE_LOCK:
            compiled = _PROGRAM_CACHE.setdefault(key, compiled)
    return _record_entry(compiled)


def _byte_span(tensor: torch.Tensor) -> tuple[int, int]:
    start = int(tensor.data_ptr())
    return start, start + tensor.numel() * tensor.element_size()


def _overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    a0, a1 = _byte_span(a)
    b0, b1 = _byte_span(b)
    return a0 < b1 and b0 < a1


def _check_no_aliasing(
    *,
    x: torch.Tensor,
    bias: torch.Tensor | None,
    global_scale: torch.Tensor,
    packed_out: torch.Tensor,
    scale_out: torch.Tensor,
) -> None:
    inputs = [("x", x), ("global_scale", global_scale)]
    if bias is not None:
        inputs.append(("bias", bias))
    outputs = (("packed_out", packed_out), ("scale_out", scale_out))
    for out_name, output in outputs:
        for in_name, input_tensor in inputs:
            if _overlap(output, input_tensor):
                raise ValueError(f"{out_name} must not overlap {in_name}")
    if _overlap(packed_out, scale_out):
        raise ValueError("packed_out and scale_out must not overlap")


def _validate_tensor(
    tensor: torch.Tensor,
    *,
    name: str,
    dtype: torch.dtype | tuple[torch.dtype, ...],
    shape: tuple[int, ...],
    device: torch.device,
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tensor.is_neg() or tensor.is_conj():
        raise ValueError(f"{name} must not be a negative or conjugate view")
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if tensor.dtype not in ((dtype,) if isinstance(dtype, torch.dtype) else dtype):
        raise TypeError(f"{name} has unsupported dtype {tensor.dtype}")
    if tuple(tensor.shape) != shape or not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous with shape {shape}")


def _launch(
    compiled: CompiledFusedGeluTanhQuantNvfp4,
    x: torch.Tensor,
    global_scale: torch.Tensor,
    packed_out: torch.Tensor,
    scale_out: torch.Tensor,
    *,
    bias: torch.Tensor | None,
    device: torch.device,
    stream: cuda.CUstream | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    key = compiled.key
    if device.type == "cuda" and device.index != key.device_ordinal:
        raise ValueError("compiled kernel belongs to a different CUDA device")
    m, n = (int(x.shape[0]), int(x.shape[1])) if x.ndim == 2 else (-1, -1)
    if m >= 0:
        _strict_int(m, name="m")
    _validate_tensor(
        x,
        name="x",
        dtype=_torch_dtype(key.input_dtype),
        shape=(m, key.n),
        device=device,
    )
    if key.has_bias:
        if bias is None:
            raise ValueError("bias is required by this compiled configuration")
        _validate_tensor(
            bias,
            name="bias",
            dtype=_torch_dtype(key.bias_dtype),
            shape=(key.n,),
            device=device,
        )
    elif bias is not None:
        raise ValueError("bias was not enabled for this compiled configuration")
    _validate_tensor(
        packed_out,
        name="packed_out",
        dtype=torch.uint8,
        shape=(m, key.n // 2),
        device=device,
    )
    scale_shape = nvfp4_scale_shape(m, key.n, key.scale_layout)
    _validate_tensor(
        scale_out,
        name="scale_out",
        dtype=(torch.uint8, torch.float8_e4m3fn),
        shape=scale_shape,
        device=device,
    )
    _validate_tensor(
        global_scale,
        name="global_scale",
        dtype=torch.float32,
        shape=tuple(global_scale.shape),
        device=device,
    )
    if global_scale.numel() != 1 or not global_scale.is_contiguous():
        raise ValueError("global_scale must be a contiguous scalar float32 tensor")
    if global_scale.data_ptr() % 4:
        raise ValueError("global_scale must be 4-byte aligned")
    _check_no_aliasing(
        x=x,
        bias=bias,
        global_scale=global_scale,
        packed_out=packed_out,
        scale_out=scale_out,
    )
    actual_alignment = (
        x.data_ptr() % 16 == 0,
        bias is None or bias.data_ptr() % 16 == 0,
        packed_out.data_ptr() % 8 == 0,
    )
    expected_alignment = (
        key.x_aligned,
        key.bias_aligned,
        key.packed_aligned,
    )
    if actual_alignment != expected_alignment:
        raise ValueError("tensor alignment differs from the compiled configuration")
    if m == 0 or compile_only_launches_enabled():
        if compile_only_launches_enabled():
            for program in program_keys(compiled):
                record_program(program)
        return packed_out, scale_out
    runtime_rows = scale_shape[0]
    grid_x = min(runtime_rows, MAX_GRID_CTAS)
    with torch.cuda.device(device):
        args = (
            make_ptr(
                compiled.x_cute_dtype,
                x.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16 if key.x_aligned else 2,
            ),
            make_ptr(
                compiled.bias_cute_dtype,
                bias.data_ptr() if bias is not None else 16,
                cute.AddressSpace.gmem,
                assumed_align=16 if key.bias_aligned else 2,
            ),
            make_ptr(
                Float32,
                global_scale.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=4,
            ),
            make_ptr(
                Uint8,
                packed_out.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=8 if key.packed_aligned else 1,
            ),
            make_ptr(
                Uint8, scale_out.data_ptr(), cute.AddressSpace.gmem, assumed_align=1
            ),
            Int32(m),
            Int32(runtime_rows),
            Int32(grid_x),
            current_cuda_stream() if stream is None else stream,
        )
        run_compiled(compiled.raw, args)
    return packed_out, scale_out


@dataclass(frozen=True, kw_only=True)
class FusedGeluTanhQuantNvfp4Query:
    n: int
    input_dtype: str = "bf16"
    has_bias: bool = False
    bias_dtype: str | None = None
    scale_layout: str = "linear"
    fast_math: bool = False
    use_pdl: bool = False
    threads: int = DEFAULT_THREADS
    x_aligned: bool = True
    bias_aligned: bool = True
    packed_aligned: bool = True

    def __post_init__(self) -> None:
        config = _validate_config(**dict(self.__dict__))
        for name, value in zip(tuple(self.__dataclass_fields__), config, strict=True):
            object.__setattr__(self, name, value)


FusedGeluTanhQuantNvfp4Config = BackendConfig
TUNING = replace(
    make_fixed_contract(
        component_id=COMPILE_ID,
        query_type=FusedGeluTanhQuantNvfp4Query,
        backend="cutedsl",
    ),
    query_schema_version=1,
    semantic_version=1,
)


@program_cache(scope="preparation")
def _compile_for_preparation(
    query_payload: Mapping[str, object] | tuple[tuple[str, object], ...], ordinal: int
) -> CompiledFusedGeluTanhQuantNvfp4:
    return compile_fused_gelu_tanh_quant_nvfp4(**dict(query_payload), device=ordinal)


@dataclass(frozen=True)
class FusedGeluTanhQuantNvfp4State:
    query: FusedGeluTanhQuantNvfp4Query
    device: torch.device
    compiled: CompiledFusedGeluTanhQuantNvfp4

    @property
    def __b12x_dependencies__(self):
        return (self.compiled,)

    def run(
        self,
        x: torch.Tensor,
        global_scale: torch.Tensor,
        packed_out: torch.Tensor,
        scale_out: torch.Tensor,
        *,
        bias: torch.Tensor | None = None,
        stream: cuda.CUstream | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _launch(
            self.compiled,
            x,
            global_scale,
            packed_out,
            scale_out,
            bias=bias,
            device=self.device,
            stream=stream,
        )


def plan_fused_gelu_tanh_quant_nvfp4(
    query: FusedGeluTanhQuantNvfp4Query,
    *,
    invocation: FrozenMapping = FrozenMapping(),
    override: FusedGeluTanhQuantNvfp4Config | None = None,
) -> Plan:
    if not isinstance(query, FusedGeluTanhQuantNvfp4Query):
        raise TypeError("query must be FusedGeluTanhQuantNvfp4Query")
    if invocation:
        raise ValueError("kernel semantics belong in the query")
    TUNING.validate_query(query, None)

    def materialize(selection, device):
        del selection
        if device.ordinal is None:
            raise RuntimeError("a CUDA device is required")
        compiled = _compile_for_preparation(TUNING.encode_query(query), device.ordinal)
        load_programs(compiled)
        return FusedGeluTanhQuantNvfp4State(
            query=query,
            device=torch.device("cuda", device.ordinal),
            compiled=compiled,
        )

    return custom_plan(
        contract=TUNING,
        query=query,
        invocation=FrozenMapping(invocation),
        override=override,
        shared=True,
        compile_jobs=lambda config, device: (
            CompileJob.create(
                "b12x.quantization._fused_gelu_tanh_quant_nvfp4:"
                "_compile_for_preparation",
                TUNING.encode_query(query),
                CompileJob.DEVICE_ORDINAL,
            ),
        ),
        memory_requirements=lambda config, device: MemoryRequirements(),
        materialize=materialize,
    )


def fused_gelu_tanh_quant_nvfp4(
    x: torch.Tensor,
    global_scale: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    packed_out: torch.Tensor | None = None,
    scale_out: torch.Tensor | None = None,
    scale_layout: str = "linear",
    fast_math: bool = False,
    use_pdl: bool = False,
    threads: int = DEFAULT_THREADS,
    stream: cuda.CUstream | None = None,
    compiled: CompiledFusedGeluTanhQuantNvfp4 | None = None,
    plan: Plan | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(x, torch.Tensor) or x.ndim != 2:
        raise ValueError("x must be a 2D tensor")
    if not x.is_cuda:
        raise ValueError("x must be a CUDA tensor")
    device = _resolve_cuda_device(x.device)
    if plan is not None:
        if compiled is not None or packed_out is None or scale_out is None:
            raise ValueError(
                "prepared execution requires outputs and no compiled entry"
            )
        state = require_prepared(plan, COMPILE_ID, device)
        return state.run(
            x, global_scale, packed_out, scale_out, bias=bias, stream=stream
        )
    m, n = int(x.shape[0]), int(x.shape[1])
    bias_name = _dtype_name(bias.dtype, bias=True) if bias is not None else None
    if compiled is not None:
        if not isinstance(compiled, CompiledFusedGeluTanhQuantNvfp4):
            raise TypeError(
                "compiled must be a CompiledFusedGeluTanhQuantNvfp4 instance"
            )
        requested_opts = (
            scale_layout,
            _strict_bool(fast_math, name="fast_math"),
            _strict_bool(use_pdl, name="use_pdl"),
            _strict_int(
                threads, name="threads", minimum=32, maximum=1024, multiple_of=32
            ),
        )
        compiled_opts = (
            compiled.key.scale_layout,
            compiled.key.fast_math,
            compiled.key.use_pdl,
            compiled.key.threads,
        )
        if requested_opts != compiled_opts:
            raise ValueError(
                f"compiled configuration {compiled_opts!r} does not match requested "
                f"(scale_layout, fast_math, use_pdl, threads)={requested_opts!r}"
            )
    if packed_out is None:
        packed_out = torch.empty((m, n // 2), dtype=torch.uint8, device=device)
    if scale_out is None:
        scale_out = torch.empty(
            nvfp4_scale_shape(m, n, scale_layout), dtype=torch.uint8, device=device
        )
    if compiled is None:
        config = dict(
            n=n,
            input_dtype=x.dtype,
            has_bias=bias is not None,
            bias_dtype=bias_name,
            scale_layout=scale_layout,
            fast_math=fast_math,
            use_pdl=use_pdl,
            threads=threads,
            x_aligned=x.data_ptr() % 16 == 0,
            bias_aligned=bias is None or bias.data_ptr() % 16 == 0,
            packed_aligned=packed_out.data_ptr() % 8 == 0,
        )
        compiled = compile_fused_gelu_tanh_quant_nvfp4(
            **config, device=device, stream=stream
        )
    return _launch(
        compiled,
        x,
        global_scale,
        packed_out,
        scale_out,
        bias=bias,
        device=device,
        stream=stream,
    )


def _quantize_activated_nvfp4(
    activated: torch.Tensor,
    global_scale: torch.Tensor | float,
    *,
    scale_layout: str = "linear",
) -> tuple[torch.Tensor, torch.Tensor]:
    if activated.ndim != 2 or activated.dtype != torch.float32:
        raise ValueError("activated must be a 2D float32 tensor")
    m, n = int(activated.shape[0]), int(activated.shape[1])
    _strict_int(n, name="n", minimum=16, multiple_of=16)
    if scale_layout not in SUPPORTED_SCALE_LAYOUTS:
        raise ValueError(f"unsupported scale_layout {scale_layout!r}")
    gs = torch.as_tensor(
        global_scale, dtype=torch.float32, device=activated.device
    ).reshape(1)
    blocks = activated.reshape(m, n // 16, 16)
    max_abs = blocks.abs().amax(dim=-1)
    raw_scale = (max_abs * gs / 6.0).clamp(max=FLOAT8_E4M3_MAX)
    scale = raw_scale.to(torch.float8_e4m3fn)
    scale_f32 = scale.float()
    valid = (scale_f32 != 0.0) & (gs != 0.0)
    safe_gs = torch.where(gs == 0.0, torch.ones_like(gs), gs)
    value_scale = (scale_f32 / safe_gs).unsqueeze(-1)
    magnitude = blocks.abs()
    code = torch.zeros_like(blocks, dtype=torch.uint8)
    code = torch.where(magnitude > value_scale * 0.25, torch.ones_like(code), code)
    code = torch.where(magnitude >= value_scale * 0.75, torch.full_like(code, 2), code)
    code = torch.where(magnitude > value_scale * 1.25, torch.full_like(code, 3), code)
    code = torch.where(magnitude >= value_scale * 1.75, torch.full_like(code, 4), code)
    code = torch.where(magnitude > value_scale * 2.5, torch.full_like(code, 5), code)
    code = torch.where(magnitude >= value_scale * 3.5, torch.full_like(code, 6), code)
    code = torch.where(magnitude > value_scale * 5.0, torch.full_like(code, 7), code)
    sign = torch.where(
        code != 0,
        (blocks < 0.0).to(torch.uint8) << 3,
        torch.zeros_like(code),
    )
    nibbles = torch.where(valid.unsqueeze(-1), code | sign, torch.zeros_like(code))
    pairs = nibbles.reshape(m, n // 2, 2)
    packed = (pairs[..., 0] | (pairs[..., 1] << 4)).contiguous()
    scale_u8 = scale.view(torch.uint8)
    if scale_layout == "swizzled":
        scale_u8 = swizzle_block_scale(scale_u8)
    return packed, scale_u8.contiguous()


def fused_gelu_tanh_quant_nvfp4_reference(
    x: torch.Tensor,
    global_scale: torch.Tensor | float,
    *,
    bias: torch.Tensor | None = None,
    scale_layout: str = "linear",
) -> tuple[torch.Tensor, torch.Tensor]:
    if x.ndim != 2 or x.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("x must be a 2D bf16 or fp16 tensor")
    value = x.float()
    if bias is not None:
        if bias.shape != (x.shape[1],) or bias.dtype not in (
            torch.bfloat16,
            torch.float16,
            torch.float32,
        ):
            raise ValueError("bias must be [N] bf16, fp16, or fp32")
        limit = torch.finfo(torch.float32).max
        value = (value + bias.float().unsqueeze(0)).clamp(-limit, limit)
    inner = GELU_SQRT_2_OVER_PI * (value + GELU_CUBIC_COEFF * value * value * value)
    activated = 0.5 * value * (1.0 + torch.tanh(inner.clamp(-20.0, 20.0)))
    return _quantize_activated_nvfp4(activated, global_scale, scale_layout=scale_layout)


_FP4_LUT = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def dequantize_nvfp4(
    packed: torch.Tensor,
    scale: torch.Tensor,
    *,
    scale_layout: str = "linear",
    global_scale: float = 1.0,
) -> torch.Tensor:
    """Dequantize NVFP4 packed bytes and UE4M3 block scales to FP32.

    By default ``global_scale=1.0`` returns values in global-scaled NVFP4 units;
    pass the quantization ``global_scale`` to recover original activation units.
    """
    m, n = int(packed.shape[0]), int(packed.shape[1]) * 2
    lut = torch.tensor(
        (*_FP4_LUT, *(-value for value in _FP4_LUT)),
        dtype=torch.float32,
        device=packed.device,
    )
    lo = (packed & 0x0F).long()
    hi = ((packed >> 4) & 0x0F).long()
    values = torch.stack((lut[lo], lut[hi]), dim=-1).reshape(m, n // 16, 16)
    scale_u8 = scale.view(torch.uint8)
    if scale_layout == "swizzled":
        rows, cols = nvfp4_scale_shape(m, n, "swizzled")
        scale_u8 = (
            scale_u8.reshape(rows // 128, cols // 4, 32, 4, 4)
            .permute(0, 3, 2, 1, 4)
            .contiguous()
            .reshape(rows, cols)[:m, : n // 16]
        )
    scales = scale_u8.contiguous().view(torch.float8_e4m3fn).float()
    out = (values * scales.unsqueeze(-1)).reshape(m, n)
    if global_scale != 1.0:
        out = out / float(global_scale)
    return out


__all__ = [
    "COMPILE_ID",
    "DEFAULT_THREADS",
    "CompiledFusedGeluTanhQuantNvfp4",
    "FusedGeluTanhQuantNvfp4Kernel",
    "FusedGeluTanhQuantNvfp4Key",
    "FusedGeluTanhQuantNvfp4Query",
    "FusedGeluTanhQuantNvfp4State",
    "TUNING",
    "clear_caches",
    "compile_fused_gelu_tanh_quant_nvfp4",
    "compute_grid_x",
    "dequantize_nvfp4",
    "fused_gelu_tanh_quant_nvfp4",
    "fused_gelu_tanh_quant_nvfp4_reference",
    "is_supported",
    "nvfp4_scale_shape",
    "plan_fused_gelu_tanh_quant_nvfp4",
]
