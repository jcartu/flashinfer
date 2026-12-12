# SPDX-License-Identifier: Apache-2.0

"""Single-launch SM120 CuTe-DSL fused FlowMatch Euler step with optional VAE unscale/shift.

Fuses the FlowMatch Euler latent update in FP32 with optional terminal VAE
unscale/shift for FLUX, Qwen-Image, and Z-Image diffusion transformers:

  next_latents = latents + (sigma_next - sigma_k) * velocity_sign * model_out

with optional terminal epilogue:
  - ``unscale_mode="none"``: ``out = next_latents``
  - ``unscale_mode="scalar"``: ``out = next_latents / scaling_factor + shift_factor``
  - ``unscale_mode="per_channel"``: ``out = next_latents * std[c] + mean[c]``

Schedule inputs are read from device scalars so CUDA Graph captures require zero
host-device synchronizations:
  - ``schedule_mode="sigmas"``: reads FP32 device scalars ``sigma_k`` and ``sigma_next``.
  - ``schedule_mode="step_index"``: reads integer device scalars ``step_index`` and
    ``step_count`` and computes the shifted FlowMatch sigma schedule in FP32:
      ``t(k) = (N - k) / N``, ``sigma(t) = (shift * t) / (1 + (shift - 1) * t)``.
    Outside ``0 <= k < N`` the Euler delta is zero; requested affine transforms still apply.

All batch, spatial, sequence, channel, and grid extents are runtime parameters
(zero compile-time shape specialization), with 64-bit element/byte offsets,
128-bit vectorized global memory accesses, IEEE round-to-nearest divisions when
``fast_math=False``, and SM120 Programmatic Dependent Launch (PDL) wait/release.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
import threading

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float16, Float32, Int32, Int64, const_expr
import torch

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
from b12x._lib.intrinsics.conversion import (
    pack_f32x2_to_bf16x2,
    pack_f32x2_to_f16x2,
)
from b12x._lib.intrinsics.math import div_rn_f32, rcp_approx_ftz
from b12x._lib.intrinsics.memory import (
    ld_global_nc_f32,
    ld_global_nc_v4_f32,
    ld_global_v4_f32,
    ld_global_v4_u32,
    st_global_v4_f32,
    st_global_v4_u32,
)
from b12x._lib.intrinsics.packed import (
    bfloat2_to_float2_scaled,
    half2_to_float2_scaled,
)
from b12x._lib.program_cache import program_cache, register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr
from b12x.preparation import (
    MemoryRequirements,
    Plan,
    custom_plan,
    make_fixed_contract,
)

FUSED_FLOW_MATCH_EULER_STEP_COMPILE_ID = "sequence.fused_flow_match_euler_step"
FUSED_FLOW_MATCH_EULER_STEP_COMPILE_VERSION = 1
FLOW_MATCH_EULER_STEP_COMPONENT = "sequence.fused_flow_match_euler_step"

DEFAULT_THREADS_PER_BLOCK = 256
SUPPORTED_THREADS_PER_BLOCK = (128, 256, 512)
VECTOR_ELEMENTS = 8
MAX_GRID_X = 65535

SUPPORTED_MODEL_OUT_DTYPES = ("bf16", "fp16", "fp32")
SUPPORTED_OUT_DTYPES = ("fp32", "bf16", "fp16")
SUPPORTED_SCHEDULE_MODES = ("sigmas", "step_index")
SUPPORTED_STEP_INDEX_DTYPES = ("i32", "i64")
SUPPORTED_UNSCALE_MODES = ("none", "scalar", "per_channel")

_FP32_MAX = 3.4028234663852886e38
_CUDA_ORDINAL_RE = re.compile(r"^(0|[1-9][0-9]{0,2})$")
_TORCH_TO_NAME: dict[torch.dtype, str] = {
    torch.bfloat16: "bf16",
    torch.float16: "fp16",
    torch.float32: "fp32",
}
_NAME_TO_CUTLASS: dict[str, object] = {
    "bf16": BFloat16,
    "fp16": Float16,
    "fp32": Float32,
}
_INDEX_TORCH_TO_NAME: dict[torch.dtype, str] = {
    torch.int32: "i32",
    torch.int64: "i64",
}
_INDEX_NAME_TO_CUTLASS: dict[str, object] = {
    "i32": Int32,
    "i64": Int64,
}


def _validate_strict_int(value: object, *, name: str) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an int (not bool), got {type(value).__name__}")
    return value


def _validate_strict_bool(value: object, *, name: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _validate_finite_float(value: object, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite real number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval) or abs(fval) > _FP32_MAX:
        raise ValueError(f"{name} must be finite in FP32 range, got {value!r}")
    return fval


def validate_flow_match_euler_config(
    *,
    model_out_dtype: str = "bf16",
    out_dtype: str = "fp32",
    schedule_mode: str = "sigmas",
    step_index_dtype: str = "i32",
    unscale_mode: str = "none",
    use_pdl: bool = False,
    fast_math: bool = False,
    threads_per_block: int = DEFAULT_THREADS_PER_BLOCK,
) -> tuple[str, str, str, str, str, bool, bool, int]:
    """Validate static compile-time configuration for ``FusedFlowMatchEulerStepKernel``."""
    if model_out_dtype not in SUPPORTED_MODEL_OUT_DTYPES:
        raise ValueError(
            f"model_out_dtype must be one of {SUPPORTED_MODEL_OUT_DTYPES}, "
            f"got {model_out_dtype!r}"
        )
    if out_dtype not in SUPPORTED_OUT_DTYPES:
        raise ValueError(
            f"out_dtype must be one of {SUPPORTED_OUT_DTYPES}, got {out_dtype!r}"
        )
    if schedule_mode not in SUPPORTED_SCHEDULE_MODES:
        raise ValueError(
            f"schedule_mode must be one of {SUPPORTED_SCHEDULE_MODES}, "
            f"got {schedule_mode!r}"
        )
    if schedule_mode == "step_index":
        if step_index_dtype not in SUPPORTED_STEP_INDEX_DTYPES:
            raise ValueError(
                f"step_index_dtype must be one of {SUPPORTED_STEP_INDEX_DTYPES}, "
                f"got {step_index_dtype!r}"
            )
        eff_step_index_dtype = step_index_dtype
    else:
        eff_step_index_dtype = "none"
    if unscale_mode not in SUPPORTED_UNSCALE_MODES:
        raise ValueError(
            f"unscale_mode must be one of {SUPPORTED_UNSCALE_MODES}, "
            f"got {unscale_mode!r}"
        )
    eff_use_pdl = _validate_strict_bool(use_pdl, name="use_pdl")
    eff_fast_math = _validate_strict_bool(fast_math, name="fast_math")
    eff_threads = _validate_strict_int(threads_per_block, name="threads_per_block")
    if eff_threads not in SUPPORTED_THREADS_PER_BLOCK:
        raise ValueError(
            f"threads_per_block must be one of {SUPPORTED_THREADS_PER_BLOCK}, "
            f"got {eff_threads!r}"
        )
    return (
        model_out_dtype,
        out_dtype,
        schedule_mode,
        eff_step_index_dtype,
        unscale_mode,
        eff_use_pdl,
        eff_fast_math,
        eff_threads,
    )


def compute_grid_x(
    num_elements: int,
    threads_per_block: int = DEFAULT_THREADS_PER_BLOCK,
) -> int:
    """Compute bounded dynamic ``grid_x`` for a runtime element count."""
    n = _validate_strict_int(num_elements, name="num_elements")
    tpb = _validate_strict_int(threads_per_block, name="threads_per_block")
    if n < 0:
        raise ValueError(f"num_elements must be non-negative, got {n}")
    if tpb not in SUPPORTED_THREADS_PER_BLOCK:
        raise ValueError(
            f"threads_per_block must be one of {SUPPORTED_THREADS_PER_BLOCK}, got {tpb}"
        )
    if n == 0:
        return 0
    vec_chunks = (n + VECTOR_ELEMENTS - 1) // VECTOR_ELEMENTS
    blocks = (vec_chunks + tpb - 1) // tpb
    return min(max(blocks, 1), MAX_GRID_X)


def is_supported(device: torch.device | str | int | None = None) -> bool:
    """Return True when the target device supports SM120/SM121 b12x kernels.

    Cleanly rejects bools, malformed ``"cuda:..."`` strings, and out-of-range
    ordinals before ``torch.device`` conversion, returning ``False`` without
    raising.
    """
    if isinstance(device, bool):
        return False
    try:
        if not torch.cuda.is_available():
            return False
        count = min(128, int(torch.cuda.device_count()))
        if count <= 0:
            return False
        if device is None:
            target: torch.device | None = None
        elif type(device) is int:
            if device < 0 or device >= count:
                return False
            target = torch.device("cuda", device)
        elif isinstance(device, str):
            if device == "cuda":
                target = torch.device("cuda")
            elif device.startswith("cuda:"):
                suffix = device[5:]
                if not _CUDA_ORDINAL_RE.fullmatch(suffix):
                    return False
                ordinal = int(suffix)
                if ordinal < 0 or ordinal >= count:
                    return False
                target = torch.device("cuda", ordinal)
            else:
                return False
        elif isinstance(device, torch.device):
            if device.type != "cuda":
                return False
            if device.index is not None and (device.index < 0 or device.index >= count):
                return False
            target = device
        else:
            return False
        return bool(default_is_supported(device=target))
    except (RuntimeError, ValueError, TypeError):
        return False


def _resolve_cuda_device(device: torch.device | str | int | None) -> torch.device:
    """Normalize a CUDA device specification, rejecting bools and malformed strings."""
    if isinstance(device, bool):
        raise TypeError(
            f"CUDA device must be torch.device, str, int, or None, got {device!r}"
        )
    if device is None:
        return torch.device("cuda", int(torch.cuda.current_device()))
    if type(device) is int:
        if device < 0 or device >= 128:
            raise ValueError(f"CUDA device ordinal out of range: {device!r}")
        if torch.cuda.is_available():
            count = int(torch.cuda.device_count())
            if device >= count:
                raise ValueError(
                    f"CUDA device ordinal {device} out of range for device_count={count}"
                )
        return torch.device("cuda", device)
    if isinstance(device, str):
        if device == "cuda":
            return torch.device("cuda", int(torch.cuda.current_device()))
        if device.startswith("cuda:"):
            suffix = device[5:]
            if not _CUDA_ORDINAL_RE.fullmatch(suffix):
                raise ValueError(f"malformed CUDA device string: {device!r}")
            ordinal = int(suffix)
            if ordinal < 0 or ordinal >= 128:
                raise ValueError(f"CUDA device ordinal out of range: {device!r}")
            if torch.cuda.is_available():
                count = int(torch.cuda.device_count())
                if ordinal >= count:
                    raise ValueError(
                        f"CUDA device ordinal {ordinal} out of range for "
                        f"device_count={count}"
                    )
            return torch.device("cuda", ordinal)
        raise ValueError(f"CUDA device required, got {device!r}")
    if isinstance(device, torch.device):
        if device.type != "cuda":
            raise ValueError(f"CUDA device required, got {device!r}")
        if device.index is None:
            return torch.device("cuda", int(torch.cuda.current_device()))
        if device.index < 0 or device.index >= 128:
            raise ValueError(f"CUDA device ordinal out of range: {device!r}")
        if torch.cuda.is_available():
            count = int(torch.cuda.device_count())
            if device.index >= count:
                raise ValueError(
                    f"CUDA device ordinal {device.index} out of range for "
                    f"device_count={count}"
                )
        return device
    raise TypeError(
        f"CUDA device must be torch.device, str, int, or None, got {device!r}"
    )


@cute.jit
def _f32_div(num: Float32, den: Float32, fast_math: cutlass.Constexpr[bool]) -> Float32:
    if const_expr(fast_math):
        return num * rcp_approx_ftz(den)
    return div_rn_f32(num, den)


class FusedFlowMatchEulerStepKernel:
    """Single-launch 128-bit vectorized SM120 CuTe-DSL FlowMatch Euler step kernel."""

    def __init__(
        self,
        *,
        model_out_dtype: str = "bf16",
        out_dtype: str = "fp32",
        schedule_mode: str = "sigmas",
        step_index_dtype: str = "i32",
        unscale_mode: str = "none",
        use_pdl: bool = False,
        fast_math: bool = False,
        threads_per_block: int = DEFAULT_THREADS_PER_BLOCK,
    ) -> None:
        (
            self.model_out_dtype,
            self.out_dtype,
            self.schedule_mode,
            self.step_index_dtype,
            self.unscale_mode,
            self.use_pdl,
            self.fast_math,
            self.threads_per_block,
        ) = validate_flow_match_euler_config(
            model_out_dtype=model_out_dtype,
            out_dtype=out_dtype,
            schedule_mode=schedule_mode,
            step_index_dtype=step_index_dtype,
            unscale_mode=unscale_mode,
            use_pdl=use_pdl,
            fast_math=fast_math,
            threads_per_block=threads_per_block,
        )

    def pointer_types(self) -> tuple[object, ...]:
        """Return the 7 CuTe pointer element types matching ``__call__``."""
        mo_ty = _NAME_TO_CUTLASS[self.model_out_dtype]
        out_ty = _NAME_TO_CUTLASS[self.out_dtype]
        if self.schedule_mode == "sigmas":
            sched_ty: object = Float32
        else:
            sched_ty = _INDEX_NAME_TO_CUTLASS[self.step_index_dtype]
        return (Float32, mo_ty, out_ty, sched_ty, sched_ty, Float32, Float32)

    @cute.jit
    def __call__(
        self,
        latents_ptr: cute.Pointer,
        model_out_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        sched_a_ptr: cute.Pointer,
        sched_b_ptr: cute.Pointer,
        channel_std_ptr: cute.Pointer,
        channel_mean_ptr: cute.Pointer,
        velocity_sign: Float32,
        shift: Float32,
        scaling_factor: Float32,
        shift_factor: Float32,
        num_elements: Int64,
        num_channels: Int64,
        spatial_size: Int64,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            latents_ptr,
            model_out_ptr,
            out_ptr,
            sched_a_ptr,
            sched_b_ptr,
            channel_std_ptr,
            channel_mean_ptr,
            velocity_sign,
            shift,
            scaling_factor,
            shift_factor,
            num_elements,
            num_channels,
            spatial_size,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(self.threads_per_block, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def _apply_scalar_unscale(
        self,
        val: Float32,
        elem_idx: Int64,
        std_base: Int64,
        mean_base: Int64,
        scaling_factor: Float32,
        shift_factor: Float32,
        num_channels: Int64,
        spatial_size: Int64,
    ) -> Float32:
        if const_expr(self.unscale_mode == "scalar"):
            return _f32_div(val, scaling_factor, self.fast_math) + shift_factor
        if const_expr(self.unscale_mode == "per_channel"):
            ch = (elem_idx // spatial_size) % num_channels
            ch_off = ch * Int64(4)
            s = ld_global_nc_f32(std_base + ch_off)
            m = ld_global_nc_f32(mean_base + ch_off)
            return val * s + m
        return val

    @cute.jit
    def _store_scalar_out(
        self,
        out_ptr: cute.Pointer,
        elem_idx: Int64,
        val: Float32,
    ) -> None:
        if const_expr(self.out_dtype == "fp32"):
            out_ptr[elem_idx] = val
        elif const_expr(self.out_dtype == "bf16"):
            out_ptr[elem_idx] = BFloat16(val)
        else:
            out_ptr[elem_idx] = Float16(val)

    @cute.kernel
    def kernel(
        self,
        latents_ptr: cute.Pointer,
        model_out_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        sched_a_ptr: cute.Pointer,
        sched_b_ptr: cute.Pointer,
        channel_std_ptr: cute.Pointer,
        channel_mean_ptr: cute.Pointer,
        velocity_sign: Float32,
        shift: Float32,
        scaling_factor: Float32,
        shift_factor: Float32,
        num_elements: Int64,
        num_channels: Int64,
        spatial_size: Int64,
    ) -> None:
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        # Resolve signed Euler step size from device scalars (zero host sync).
        dt_signed = Float32(0.0)
        if const_expr(self.schedule_mode == "sigmas"):
            sigma_k = Float32(sched_a_ptr[Int64(0)])
            sigma_next = Float32(sched_b_ptr[Int64(0)])
            dt_signed = (sigma_next - sigma_k) * velocity_sign
        else:
            step_k = Int64(sched_a_ptr[Int64(0)])
            step_n = Int64(sched_b_ptr[Int64(0)])
            if (step_k >= Int64(0)) & (step_k < step_n):
                n_f = Float32(step_n)
                t_k = _f32_div(Float32(step_n - step_k), n_f, self.fast_math)
                t_next = _f32_div(
                    Float32(step_n - step_k - Int64(1)), n_f, self.fast_math
                )
                shift_m1 = shift - Float32(1.0)
                s_k = _f32_div(
                    shift * t_k, Float32(1.0) + shift_m1 * t_k, self.fast_math
                )
                s_next = _f32_div(
                    shift * t_next, Float32(1.0) + shift_m1 * t_next, self.fast_math
                )
                dt_signed = (s_next - s_k) * velocity_sign

        bidx, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        gdimx, _, _ = cute.arch.grid_dim()
        global_tid = Int64(bidx) * Int64(self.threads_per_block) + Int64(tidx)
        grid_stride = Int64(gdimx) * Int64(self.threads_per_block)

        lat_base = Int64(latents_ptr.toint())
        mo_base = Int64(model_out_ptr.toint())
        out_base = Int64(out_ptr.toint())
        std_base = Int64(channel_std_ptr.toint())
        mean_base = Int64(channel_mean_ptr.toint())

        aligned16 = ((lat_base | mo_base | out_base) & Int64(15)) == Int64(0)

        if aligned16:
            vec_count = num_elements // Int64(VECTOR_ELEMENTS)
            ch_last_v4 = (
                (spatial_size == Int64(1))
                & ((num_channels & Int64(3)) == Int64(0))
                & (((std_base | mean_base) & Int64(15)) == Int64(0))
            )
            ch_plane_v8 = (spatial_size > Int64(1)) & (
                (spatial_size & Int64(7)) == Int64(0)
            )

            v_idx = global_tid
            while v_idx < vec_count:
                elem_base = v_idx * Int64(VECTOR_ELEMENTS)
                lat_off0 = lat_base + elem_base * Int64(4)
                lat_off1 = lat_off0 + Int64(16)
                l0, l1, l2, l3 = ld_global_v4_f32(lat_off0)
                l4, l5, l6, l7 = ld_global_v4_f32(lat_off1)

                if const_expr(self.model_out_dtype == "bf16"):
                    mo_off = mo_base + elem_base * Int64(2)
                    w0, w1, w2, w3 = ld_global_v4_u32(mo_off)
                    d0, d1 = bfloat2_to_float2_scaled(w0, dt_signed)
                    d2, d3 = bfloat2_to_float2_scaled(w1, dt_signed)
                    d4, d5 = bfloat2_to_float2_scaled(w2, dt_signed)
                    d6, d7 = bfloat2_to_float2_scaled(w3, dt_signed)
                elif const_expr(self.model_out_dtype == "fp16"):
                    mo_off = mo_base + elem_base * Int64(2)
                    w0, w1, w2, w3 = ld_global_v4_u32(mo_off)
                    d0, d1 = half2_to_float2_scaled(w0, dt_signed)
                    d2, d3 = half2_to_float2_scaled(w1, dt_signed)
                    d4, d5 = half2_to_float2_scaled(w2, dt_signed)
                    d6, d7 = half2_to_float2_scaled(w3, dt_signed)
                else:
                    mo_off0 = mo_base + elem_base * Int64(4)
                    mo_off1 = mo_off0 + Int64(16)
                    m0, m1, m2, m3 = ld_global_v4_f32(mo_off0)
                    m4, m5, m6, m7 = ld_global_v4_f32(mo_off1)
                    d0 = dt_signed * m0
                    d1 = dt_signed * m1
                    d2 = dt_signed * m2
                    d3 = dt_signed * m3
                    d4 = dt_signed * m4
                    d5 = dt_signed * m5
                    d6 = dt_signed * m6
                    d7 = dt_signed * m7

                y0 = l0 + d0
                y1 = l1 + d1
                y2 = l2 + d2
                y3 = l3 + d3
                y4 = l4 + d4
                y5 = l5 + d5
                y6 = l6 + d6
                y7 = l7 + d7

                if const_expr(self.unscale_mode == "scalar"):
                    y0 = _f32_div(y0, scaling_factor, self.fast_math) + shift_factor
                    y1 = _f32_div(y1, scaling_factor, self.fast_math) + shift_factor
                    y2 = _f32_div(y2, scaling_factor, self.fast_math) + shift_factor
                    y3 = _f32_div(y3, scaling_factor, self.fast_math) + shift_factor
                    y4 = _f32_div(y4, scaling_factor, self.fast_math) + shift_factor
                    y5 = _f32_div(y5, scaling_factor, self.fast_math) + shift_factor
                    y6 = _f32_div(y6, scaling_factor, self.fast_math) + shift_factor
                    y7 = _f32_div(y7, scaling_factor, self.fast_math) + shift_factor
                elif const_expr(self.unscale_mode == "per_channel"):
                    if ch_last_v4:
                        c0_off = (elem_base % num_channels) * Int64(4)
                        c4_off = ((elem_base + Int64(4)) % num_channels) * Int64(4)
                        s0, s1, s2, s3 = ld_global_nc_v4_f32(std_base + c0_off)
                        s4, s5, s6, s7 = ld_global_nc_v4_f32(std_base + c4_off)
                        b0, b1, b2, b3 = ld_global_nc_v4_f32(mean_base + c0_off)
                        b4, b5, b6, b7 = ld_global_nc_v4_f32(mean_base + c4_off)
                        y0 = y0 * s0 + b0
                        y1 = y1 * s1 + b1
                        y2 = y2 * s2 + b2
                        y3 = y3 * s3 + b3
                        y4 = y4 * s4 + b4
                        y5 = y5 * s5 + b5
                        y6 = y6 * s6 + b6
                        y7 = y7 * s7 + b7
                    elif ch_plane_v8:
                        c_off = ((elem_base // spatial_size) % num_channels) * Int64(4)
                        sc = ld_global_nc_f32(std_base + c_off)
                        mc = ld_global_nc_f32(mean_base + c_off)
                        y0 = y0 * sc + mc
                        y1 = y1 * sc + mc
                        y2 = y2 * sc + mc
                        y3 = y3 * sc + mc
                        y4 = y4 * sc + mc
                        y5 = y5 * sc + mc
                        y6 = y6 * sc + mc
                        y7 = y7 * sc + mc
                    else:
                        y0 = self._apply_scalar_unscale(
                            y0,
                            elem_base,
                            std_base,
                            mean_base,
                            scaling_factor,
                            shift_factor,
                            num_channels,
                            spatial_size,
                        )
                        y1 = self._apply_scalar_unscale(
                            y1,
                            elem_base + Int64(1),
                            std_base,
                            mean_base,
                            scaling_factor,
                            shift_factor,
                            num_channels,
                            spatial_size,
                        )
                        y2 = self._apply_scalar_unscale(
                            y2,
                            elem_base + Int64(2),
                            std_base,
                            mean_base,
                            scaling_factor,
                            shift_factor,
                            num_channels,
                            spatial_size,
                        )
                        y3 = self._apply_scalar_unscale(
                            y3,
                            elem_base + Int64(3),
                            std_base,
                            mean_base,
                            scaling_factor,
                            shift_factor,
                            num_channels,
                            spatial_size,
                        )
                        y4 = self._apply_scalar_unscale(
                            y4,
                            elem_base + Int64(4),
                            std_base,
                            mean_base,
                            scaling_factor,
                            shift_factor,
                            num_channels,
                            spatial_size,
                        )
                        y5 = self._apply_scalar_unscale(
                            y5,
                            elem_base + Int64(5),
                            std_base,
                            mean_base,
                            scaling_factor,
                            shift_factor,
                            num_channels,
                            spatial_size,
                        )
                        y6 = self._apply_scalar_unscale(
                            y6,
                            elem_base + Int64(6),
                            std_base,
                            mean_base,
                            scaling_factor,
                            shift_factor,
                            num_channels,
                            spatial_size,
                        )
                        y7 = self._apply_scalar_unscale(
                            y7,
                            elem_base + Int64(7),
                            std_base,
                            mean_base,
                            scaling_factor,
                            shift_factor,
                            num_channels,
                            spatial_size,
                        )

                if const_expr(self.out_dtype == "fp32"):
                    out_off0 = out_base + elem_base * Int64(4)
                    out_off1 = out_off0 + Int64(16)
                    st_global_v4_f32(out_off0, y0, y1, y2, y3)
                    st_global_v4_f32(out_off1, y4, y5, y6, y7)
                elif const_expr(self.out_dtype == "bf16"):
                    out_off = out_base + elem_base * Int64(2)
                    p0 = pack_f32x2_to_bf16x2(y0, y1)
                    p1 = pack_f32x2_to_bf16x2(y2, y3)
                    p2 = pack_f32x2_to_bf16x2(y4, y5)
                    p3 = pack_f32x2_to_bf16x2(y6, y7)
                    st_global_v4_u32(out_off, p0, p1, p2, p3)
                else:
                    out_off = out_base + elem_base * Int64(2)
                    p0 = pack_f32x2_to_f16x2(y0, y1)
                    p1 = pack_f32x2_to_f16x2(y2, y3)
                    p2 = pack_f32x2_to_f16x2(y4, y5)
                    p3 = pack_f32x2_to_f16x2(y6, y7)
                    st_global_v4_u32(out_off, p0, p1, p2, p3)

                v_idx = v_idx + grid_stride

            t_idx = vec_count * Int64(VECTOR_ELEMENTS) + global_tid
            while t_idx < num_elements:
                val = Float32(latents_ptr[t_idx]) + dt_signed * Float32(
                    model_out_ptr[t_idx]
                )
                val = self._apply_scalar_unscale(
                    val,
                    t_idx,
                    std_base,
                    mean_base,
                    scaling_factor,
                    shift_factor,
                    num_channels,
                    spatial_size,
                )
                self._store_scalar_out(out_ptr, t_idx, val)
                t_idx = t_idx + grid_stride
        else:
            t_idx = global_tid
            while t_idx < num_elements:
                val = Float32(latents_ptr[t_idx]) + dt_signed * Float32(
                    model_out_ptr[t_idx]
                )
                val = self._apply_scalar_unscale(
                    val,
                    t_idx,
                    std_base,
                    mean_base,
                    scaling_factor,
                    shift_factor,
                    num_channels,
                    spatial_size,
                )
                self._store_scalar_out(out_ptr, t_idx, val)
                t_idx = t_idx + grid_stride

        if const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


@dataclass(frozen=True, kw_only=True)
class FusedFlowMatchEulerStepKey:
    device_ordinal: int
    model_out_dtype: str
    out_dtype: str
    schedule_mode: str
    step_index_dtype: str
    unscale_mode: str
    use_pdl: bool
    fast_math: bool
    threads_per_block: int


@dataclass(frozen=True, kw_only=True)
class CompiledFlowMatchEulerStep:
    key: FusedFlowMatchEulerStepKey
    program: object
    pointer_types: tuple[object, ...]


_PROGRAM_CACHE: dict[FusedFlowMatchEulerStepKey, CompiledFlowMatchEulerStep] = {}
_PROGRAM_CACHE_LOCK = threading.Lock()
register_program_cache(_PROGRAM_CACHE, lock=_PROGRAM_CACHE_LOCK)


def clear_caches() -> None:
    """Clear compiled FlowMatch Euler step programs."""
    with _PROGRAM_CACHE_LOCK:
        _PROGRAM_CACHE.clear()


def program_cache_size() -> int:
    """Return the current number of cached compiled FlowMatch Euler step programs."""
    with _PROGRAM_CACHE_LOCK:
        return len(_PROGRAM_CACHE)


def _record_and_retain(handle: CompiledFlowMatchEulerStep) -> None:
    for prog_key in program_keys(handle):
        record_program(prog_key)
    retain_program_carriers(handle)


def _is_stream_capturing(stream: cuda.CUstream | None) -> bool:
    if torch.cuda.is_current_stream_capturing():
        return True
    if stream is not None:
        res, status = cuda.cuStreamIsCapturing(stream)
        if (
            res != cuda.CUresult.CUDA_SUCCESS
            or status != cuda.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_NONE
        ):
            return True
    return False


def compile_fused_flow_match_euler_step(
    *,
    model_out_dtype: str = "bf16",
    out_dtype: str = "fp32",
    schedule_mode: str = "sigmas",
    step_index_dtype: str = "i32",
    unscale_mode: str = "none",
    use_pdl: bool = False,
    fast_math: bool = False,
    threads_per_block: int = DEFAULT_THREADS_PER_BLOCK,
    device: torch.device | str | int | None = None,
    stream: cuda.CUstream | None = None,
) -> CompiledFlowMatchEulerStep:
    """Compile and cache ``FusedFlowMatchEulerStepKernel`` without shape specialization."""
    (
        eff_mo_dtype,
        eff_out_dtype,
        eff_sched_mode,
        eff_idx_dtype,
        eff_unscale_mode,
        eff_use_pdl,
        eff_fast_math,
        eff_tpb,
    ) = validate_flow_match_euler_config(
        model_out_dtype=model_out_dtype,
        out_dtype=out_dtype,
        schedule_mode=schedule_mode,
        step_index_dtype=step_index_dtype,
        unscale_mode=unscale_mode,
        use_pdl=use_pdl,
        fast_math=fast_math,
        threads_per_block=threads_per_block,
    )
    dev = _resolve_cuda_device(device)
    key = FusedFlowMatchEulerStepKey(
        device_ordinal=int(dev.index),
        model_out_dtype=eff_mo_dtype,
        out_dtype=eff_out_dtype,
        schedule_mode=eff_sched_mode,
        step_index_dtype=eff_idx_dtype,
        unscale_mode=eff_unscale_mode,
        use_pdl=eff_use_pdl,
        fast_math=eff_fast_math,
        threads_per_block=eff_tpb,
    )

    with _PROGRAM_CACHE_LOCK:
        cached = _PROGRAM_CACHE.get(key)
    if cached is not None:
        _record_and_retain(cached)
        return cached

    kernel = FusedFlowMatchEulerStepKernel(
        model_out_dtype=eff_mo_dtype,
        out_dtype=eff_out_dtype,
        schedule_mode=eff_sched_mode,
        step_index_dtype=eff_idx_dtype,
        unscale_mode=eff_unscale_mode,
        use_pdl=eff_use_pdl,
        fast_math=eff_fast_math,
        threads_per_block=eff_tpb,
    )
    raise_if_kernel_resolution_frozen("cute.compile", target=kernel, cache_key=key)

    with torch.cuda.device(dev):
        if _is_stream_capturing(stream):
            raise RuntimeError(
                "fused_flow_match_euler_step encountered a compile cache miss during "
                "CUDA Graph capture; pre-compile via "
                "compile_fused_flow_match_euler_step(...) before capturing"
            )
        cu_stream = current_cuda_stream() if stream is None else stream
        ptr_types = kernel.pointer_types()
        fake_ptrs = tuple(
            make_ptr(
                ty,
                16,
                cute.AddressSpace.gmem,
                assumed_align=max(1, ty.width // 8),
            )
            for ty in ptr_types
        )
        program = b12x_compile(
            kernel,
            *fake_ptrs,
            Float32(1.0),
            Float32(1.0),
            Float32(1.0),
            Float32(0.0),
            Int64(1),
            Int64(1),
            Int64(1),
            Int32(1),
            cu_stream,
            compile_spec=KernelCompileSpec.from_key(
                FUSED_FLOW_MATCH_EULER_STEP_COMPILE_ID,
                FUSED_FLOW_MATCH_EULER_STEP_COMPILE_VERSION,
                (
                    eff_mo_dtype,
                    eff_out_dtype,
                    eff_sched_mode,
                    eff_idx_dtype,
                    eff_unscale_mode,
                    eff_use_pdl,
                    eff_fast_math,
                    eff_tpb,
                ),
            ),
        )
        handle = CompiledFlowMatchEulerStep(
            key=key,
            program=program,
            pointer_types=ptr_types,
        )
        attach_programs(handle, program)
        if not planning() and not compile_only_launches_enabled():
            load_programs(handle)

    with _PROGRAM_CACHE_LOCK:
        existing = _PROGRAM_CACHE.get(key)
        if existing is None:
            _PROGRAM_CACHE[key] = handle
            result = handle
        else:
            result = existing
    _record_and_retain(result)
    return result


@dataclass(frozen=True, kw_only=True)
class FlowMatchEulerStepQuery:
    """Declarative query for ``PreparationSession`` integration."""

    model_out_dtype: str = "bf16"
    out_dtype: str = "fp32"
    schedule_mode: str = "sigmas"
    step_index_dtype: str = "i32"
    unscale_mode: str = "none"
    use_pdl: bool = False
    fast_math: bool = False
    threads_per_block: int = DEFAULT_THREADS_PER_BLOCK

    def __post_init__(self) -> None:
        (
            eff_mo,
            eff_out,
            eff_sched,
            eff_idx,
            eff_unscale,
            eff_pdl,
            eff_fm,
            eff_tpb,
        ) = validate_flow_match_euler_config(
            model_out_dtype=self.model_out_dtype,
            out_dtype=self.out_dtype,
            schedule_mode=self.schedule_mode,
            step_index_dtype=self.step_index_dtype,
            unscale_mode=self.unscale_mode,
            use_pdl=self.use_pdl,
            fast_math=self.fast_math,
            threads_per_block=self.threads_per_block,
        )
        object.__setattr__(self, "model_out_dtype", eff_mo)
        object.__setattr__(self, "out_dtype", eff_out)
        object.__setattr__(self, "schedule_mode", eff_sched)
        object.__setattr__(self, "step_index_dtype", eff_idx)
        object.__setattr__(self, "unscale_mode", eff_unscale)
        object.__setattr__(self, "use_pdl", eff_pdl)
        object.__setattr__(self, "fast_math", eff_fm)
        object.__setattr__(self, "threads_per_block", eff_tpb)


FLOW_MATCH_EULER_STEP_CONTRACT = make_fixed_contract(
    component_id=FLOW_MATCH_EULER_STEP_COMPONENT,
    query_type=FlowMatchEulerStepQuery,
    backend="cutedsl",
)


@program_cache(scope="preparation")
def _compile_plan_worker(
    payload: dict[str, object], device_ordinal: int
) -> CompiledFlowMatchEulerStep:
    query = FlowMatchEulerStepQuery(**dict(payload))
    return compile_fused_flow_match_euler_step(
        model_out_dtype=query.model_out_dtype,
        out_dtype=query.out_dtype,
        schedule_mode=query.schedule_mode,
        step_index_dtype=query.step_index_dtype,
        unscale_mode=query.unscale_mode,
        use_pdl=query.use_pdl,
        fast_math=query.fast_math,
        threads_per_block=query.threads_per_block,
        device=int(device_ordinal),
    )


def plan_fused_flow_match_euler_step(
    *,
    model_out_dtype: str = "bf16",
    out_dtype: str = "fp32",
    schedule_mode: str = "sigmas",
    step_index_dtype: str = "i32",
    unscale_mode: str = "none",
    use_pdl: bool = False,
    fast_math: bool = False,
    threads_per_block: int = DEFAULT_THREADS_PER_BLOCK,
    device: torch.device | str | int | None = None,
) -> Plan:
    """Create a declarative ``Plan`` for ``PreparationSession``."""
    query = FlowMatchEulerStepQuery(
        model_out_dtype=model_out_dtype,
        out_dtype=out_dtype,
        schedule_mode=schedule_mode,
        step_index_dtype=step_index_dtype,
        unscale_mode=unscale_mode,
        use_pdl=use_pdl,
        fast_math=fast_math,
        threads_per_block=threads_per_block,
    )
    payload = FLOW_MATCH_EULER_STEP_CONTRACT.encode_query(query)

    def compile_jobs(config, detected_device):
        return (
            CompileJob.create(
                "b12x.sequence._fused_flow_match_euler_step:_compile_plan_worker",
                payload,
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def memory_requirements(config, detected_device):
        return MemoryRequirements()

    def materialize(selection, detected_device):
        compiled = compile_fused_flow_match_euler_step(
            model_out_dtype=query.model_out_dtype,
            out_dtype=query.out_dtype,
            schedule_mode=query.schedule_mode,
            step_index_dtype=query.step_index_dtype,
            unscale_mode=query.unscale_mode,
            use_pdl=query.use_pdl,
            fast_math=query.fast_math,
            threads_per_block=query.threads_per_block,
            device=int(detected_device.ordinal),
        )
        load_programs(compiled)
        return compiled

    return custom_plan(
        contract=FLOW_MATCH_EULER_STEP_CONTRACT,
        query=query,
        device=device,
        compile_jobs=compile_jobs,
        memory_requirements=memory_requirements,
        materialize=materialize,
    )


def _tensor_byte_span(t: torch.Tensor) -> tuple[int, int] | None:
    if t.numel() == 0:
        return None
    if any(s < 0 for s in t.stride()):
        raise ValueError(f"negative strides are not supported: {t.stride()}")
    start = t.data_ptr()
    end = start + t.element_size()
    for dim, stride in zip(t.shape, t.stride(), strict=True):
        if dim > 1:
            end += (dim - 1) * stride * t.element_size()
    return (start, end)


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.device != b.device:
        return False
    span_a = _tensor_byte_span(a)
    span_b = _tensor_byte_span(b)
    if span_a is None or span_b is None:
        return False
    return span_a[0] < span_b[1] and span_b[0] < span_a[1]


def _check_contiguous_tensor(
    name: str,
    tensor: torch.Tensor,
    *,
    device: torch.device,
    dtypes: tuple[torch.dtype, ...],
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if tensor.dtype not in dtypes:
        raise ValueError(f"{name} must have dtype in {dtypes}, got {tensor.dtype}")
    if not tensor.is_contiguous():
        raise ValueError(
            f"{name} must be contiguous, got shape={tuple(tensor.shape)} "
            f"stride={tensor.stride()}"
        )
    if tensor.numel() > 0:
        align = tensor.element_size()
        if tensor.data_ptr() % align != 0:
            raise ValueError(f"{name} base pointer must be {align}-byte aligned")


def _check_device_scalar(
    name: str,
    tensor: torch.Tensor,
    *,
    device: torch.device,
    dtypes: tuple[torch.dtype, ...],
) -> None:
    _check_contiguous_tensor(name, tensor, device=device, dtypes=dtypes)
    if tensor.ndim > 1 or tensor.numel() != 1:
        raise ValueError(
            f"{name} must be a 0-D or 1-element 1-D scalar tensor, "
            f"got shape {tuple(tensor.shape)}"
        )


def _validate_and_resolve_inputs(
    *,
    latents: torch.Tensor,
    model_out: torch.Tensor,
    out: torch.Tensor | None,
    sigma_k: torch.Tensor | None,
    sigma_next: torch.Tensor | None,
    step_index: torch.Tensor | None,
    step_count: torch.Tensor | None,
    shift: float | None,
    velocity_sign: float,
    scaling_factor: float | None,
    shift_factor: float | None,
    channel_std: torch.Tensor | None,
    channel_mean: torch.Tensor | None,
    channel_dim: int,
    out_dtype: torch.dtype | None,
    require_cuda: bool,
) -> tuple[
    str,
    str,
    str,
    str,
    str,
    float,
    float,
    float,
    float,
    int,
    int,
    torch.dtype,
]:
    if not isinstance(latents, torch.Tensor):
        raise TypeError(f"latents must be a torch.Tensor, got {type(latents).__name__}")
    if latents.ndim < 1:
        raise ValueError(
            f"latents must have rank >= 1, got shape {tuple(latents.shape)}"
        )
    device = latents.device
    if require_cuda and device.type != "cuda":
        raise ValueError(f"CUDA device required, got {device!r}")

    _check_contiguous_tensor("latents", latents, device=device, dtypes=(torch.float32,))
    _check_contiguous_tensor(
        "model_out",
        model_out,
        device=device,
        dtypes=(torch.bfloat16, torch.float16, torch.float32),
    )
    if model_out.shape != latents.shape:
        raise ValueError(
            f"model_out shape {tuple(model_out.shape)} must match "
            f"latents shape {tuple(latents.shape)}"
        )

    eff_vsign = _validate_finite_float(velocity_sign, name="velocity_sign")

    # Schedule validation: exactly one of (sigma_k, sigma_next) or (step_index, step_count).
    has_sigmas = sigma_k is not None or sigma_next is not None
    has_step_idx = step_index is not None or step_count is not None
    if has_sigmas and has_step_idx:
        raise ValueError(
            "Provide either (sigma_k, sigma_next) or (step_index, step_count), not both"
        )
    if not has_sigmas and not has_step_idx:
        raise ValueError(
            "Must provide either (sigma_k, sigma_next) or (step_index, step_count)"
        )

    if has_sigmas:
        if sigma_k is None or sigma_next is None:
            raise ValueError("Both sigma_k and sigma_next are required in sigmas mode")
        if shift is not None:
            raise ValueError("shift is only valid with (step_index, step_count)")
        _check_device_scalar("sigma_k", sigma_k, device=device, dtypes=(torch.float32,))
        _check_device_scalar(
            "sigma_next", sigma_next, device=device, dtypes=(torch.float32,)
        )
        schedule_mode = "sigmas"
        step_index_dtype = "none"
        eff_shift = 1.0
    else:
        if step_index is None or step_count is None:
            raise ValueError(
                "Both step_index and step_count are required in step_index mode"
            )
        _check_device_scalar(
            "step_index",
            step_index,
            device=device,
            dtypes=(torch.int32, torch.int64),
        )
        _check_device_scalar(
            "step_count",
            step_count,
            device=device,
            dtypes=(torch.int32, torch.int64),
        )
        if step_index.dtype != step_count.dtype:
            raise ValueError(
                f"step_index dtype ({step_index.dtype}) must match "
                f"step_count dtype ({step_count.dtype})"
            )
        eff_shift = _validate_finite_float(
            1.0 if shift is None else shift, name="shift"
        )
        if eff_shift <= 0.0:
            raise ValueError(f"shift must be > 0, got {eff_shift!r}")
        schedule_mode = "step_index"
        step_index_dtype = _INDEX_TORCH_TO_NAME[step_index.dtype]

    # Terminal unscale/shift validation.
    has_scalar_unscale = scaling_factor is not None or shift_factor is not None
    has_channel_unscale = channel_std is not None or channel_mean is not None
    if has_scalar_unscale and has_channel_unscale:
        raise ValueError(
            "Cannot combine scalar (scaling_factor/shift_factor) with "
            "per-channel (channel_std/channel_mean) unscaling"
        )

    eff_channel_dim = _validate_strict_int(channel_dim, name="channel_dim")
    if eff_channel_dim < -latents.ndim or eff_channel_dim >= latents.ndim:
        raise ValueError(
            f"channel_dim ({eff_channel_dim}) out of range for rank {latents.ndim}"
        )
    axis = eff_channel_dim % latents.ndim
    num_channels = int(latents.shape[axis])
    spatial_size = math.prod(int(d) for d in latents.shape[axis + 1 :])

    if has_scalar_unscale:
        eff_scaling = _validate_finite_float(
            1.0 if scaling_factor is None else scaling_factor, name="scaling_factor"
        )
        if eff_scaling == 0.0:
            raise ValueError("scaling_factor must be non-zero")
        eff_shift_factor = _validate_finite_float(
            0.0 if shift_factor is None else shift_factor, name="shift_factor"
        )
        unscale_mode = "scalar"
    elif has_channel_unscale:
        if channel_std is None or channel_mean is None:
            raise ValueError(
                "Both channel_std and channel_mean are required for per-channel unscaling"
            )
        _check_contiguous_tensor(
            "channel_std", channel_std, device=device, dtypes=(torch.float32,)
        )
        _check_contiguous_tensor(
            "channel_mean", channel_mean, device=device, dtypes=(torch.float32,)
        )
        if channel_std.ndim != 1 or int(channel_std.shape[0]) != num_channels:
            raise ValueError(
                f"channel_std shape {tuple(channel_std.shape)} must be ({num_channels},)"
            )
        if channel_mean.ndim != 1 or int(channel_mean.shape[0]) != num_channels:
            raise ValueError(
                f"channel_mean shape {tuple(channel_mean.shape)} must be ({num_channels},)"
            )
        eff_scaling = 1.0
        eff_shift_factor = 0.0
        unscale_mode = "per_channel"
    else:
        eff_scaling = 1.0
        eff_shift_factor = 0.0
        unscale_mode = "none"

    if out is not None:
        _check_contiguous_tensor(
            "out",
            out,
            device=device,
            dtypes=(torch.float32, torch.bfloat16, torch.float16),
        )
        if out.shape != latents.shape:
            raise ValueError(
                f"out shape {tuple(out.shape)} must match "
                f"latents shape {tuple(latents.shape)}"
            )
        if out_dtype is not None and out.dtype != out_dtype:
            raise ValueError(
                f"out.dtype ({out.dtype}) does not match requested out_dtype ({out_dtype})"
            )
        resolved_out_dtype = out.dtype
    else:
        resolved_out_dtype = torch.float32 if out_dtype is None else out_dtype
        if resolved_out_dtype not in _TORCH_TO_NAME:
            raise ValueError(
                f"out_dtype must be float32, bfloat16, or float16, "
                f"got {resolved_out_dtype!r}"
            )

    if out is not None:
        _check_output_aliasing(
            out=out,
            latents=latents,
            model_out=model_out,
            sigma_k=sigma_k,
            sigma_next=sigma_next,
            step_index=step_index,
            step_count=step_count,
            channel_std=channel_std,
            channel_mean=channel_mean,
        )

    return (
        _TORCH_TO_NAME[model_out.dtype],
        _TORCH_TO_NAME[resolved_out_dtype],
        schedule_mode,
        step_index_dtype,
        unscale_mode,
        eff_vsign,
        eff_shift,
        eff_scaling,
        eff_shift_factor,
        num_channels,
        spatial_size,
        resolved_out_dtype,
    )


def _check_output_aliasing(
    *,
    out: torch.Tensor,
    latents: torch.Tensor,
    model_out: torch.Tensor,
    sigma_k: torch.Tensor | None,
    sigma_next: torch.Tensor | None,
    step_index: torch.Tensor | None,
    step_count: torch.Tensor | None,
    channel_std: torch.Tensor | None,
    channel_mean: torch.Tensor | None,
) -> None:
    """Allow exact in-place FP32 ``out`` aliasing ``latents``; forbid all partial/other overlaps."""
    if _tensors_overlap(out, latents):
        exact_inplace = (
            out.data_ptr() == latents.data_ptr()
            and out.dtype == latents.dtype
            and out.shape == latents.shape
            and out.stride() == latents.stride()
        )
        if not exact_inplace:
            raise ValueError(
                "out partially overlaps latents; only disjoint buffers or an exact "
                "in-place FP32 alias of latents are permitted"
            )

    disallowed_inputs: tuple[tuple[str, torch.Tensor | None], ...] = (
        ("model_out", model_out),
        ("sigma_k", sigma_k),
        ("sigma_next", sigma_next),
        ("step_index", step_index),
        ("step_count", step_count),
        ("channel_std", channel_std),
        ("channel_mean", channel_mean),
    )
    for name, tensor in disallowed_inputs:
        if tensor is not None and _tensors_overlap(out, tensor):
            raise ValueError(f"out must not overlap input {name}")


def fused_flow_match_euler_step(
    *,
    latents: torch.Tensor,
    model_out: torch.Tensor,
    out: torch.Tensor | None = None,
    sigma_k: torch.Tensor | None = None,
    sigma_next: torch.Tensor | None = None,
    step_index: torch.Tensor | None = None,
    step_count: torch.Tensor | None = None,
    shift: float | None = None,
    velocity_sign: float = 1.0,
    scaling_factor: float | None = None,
    shift_factor: float | None = None,
    channel_std: torch.Tensor | None = None,
    channel_mean: torch.Tensor | None = None,
    channel_dim: int = -1,
    out_dtype: torch.dtype | None = None,
    use_pdl: bool = False,
    fast_math: bool = False,
    threads_per_block: int = DEFAULT_THREADS_PER_BLOCK,
    prepared: CompiledFlowMatchEulerStep | None = None,
    stream: cuda.CUstream | None = None,
) -> torch.Tensor:
    """Execute single-launch SM120 fused FlowMatch Euler step (+ optional VAE unscale/shift).

    Pass a pre-allocated ``out`` tensor (or ``out=latents`` for exact in-place
    FP32 updates) and pre-compile via ``compile_fused_flow_match_euler_step``
    for zero-allocation, CUDA-Graph-capture-safe execution.
    """
    eff_use_pdl = _validate_strict_bool(use_pdl, name="use_pdl")
    eff_fast_math = _validate_strict_bool(fast_math, name="fast_math")
    eff_tpb = _validate_strict_int(threads_per_block, name="threads_per_block")
    if eff_tpb not in SUPPORTED_THREADS_PER_BLOCK:
        raise ValueError(
            f"threads_per_block must be one of {SUPPORTED_THREADS_PER_BLOCK}, "
            f"got {eff_tpb!r}"
        )

    (
        mo_dtype_name,
        out_dtype_name,
        schedule_mode,
        step_index_dtype,
        unscale_mode,
        eff_vsign,
        eff_shift,
        eff_scaling,
        eff_shift_factor,
        num_channels,
        spatial_size,
        resolved_out_dtype,
    ) = _validate_and_resolve_inputs(
        latents=latents,
        model_out=model_out,
        out=out,
        sigma_k=sigma_k,
        sigma_next=sigma_next,
        step_index=step_index,
        step_count=step_count,
        shift=shift,
        velocity_sign=velocity_sign,
        scaling_factor=scaling_factor,
        shift_factor=shift_factor,
        channel_std=channel_std,
        channel_mean=channel_mean,
        channel_dim=channel_dim,
        out_dtype=out_dtype,
        require_cuda=True,
    )

    device = latents.device
    device_ordinal = (
        int(device.index)
        if device.index is not None
        else int(torch.cuda.current_device())
    )
    expected_key = FusedFlowMatchEulerStepKey(
        device_ordinal=device_ordinal,
        model_out_dtype=mo_dtype_name,
        out_dtype=out_dtype_name,
        schedule_mode=schedule_mode,
        step_index_dtype=step_index_dtype,
        unscale_mode=unscale_mode,
        use_pdl=eff_use_pdl,
        fast_math=eff_fast_math,
        threads_per_block=eff_tpb,
    )

    if prepared is not None:
        if not isinstance(prepared, CompiledFlowMatchEulerStep):
            raise TypeError(
                f"prepared must be CompiledFlowMatchEulerStep, got {type(prepared).__name__}"
            )
        if prepared.key != expected_key:
            raise ValueError(
                f"prepared program key {prepared.key} does not match call key {expected_key}"
            )
        compiled = prepared
    else:
        compiled = compile_fused_flow_match_euler_step(
            model_out_dtype=mo_dtype_name,
            out_dtype=out_dtype_name,
            schedule_mode=schedule_mode,
            step_index_dtype=step_index_dtype,
            unscale_mode=unscale_mode,
            use_pdl=eff_use_pdl,
            fast_math=eff_fast_math,
            threads_per_block=eff_tpb,
            device=device,
            stream=stream,
        )

    dst = (
        out
        if out is not None
        else torch.empty(latents.shape, dtype=resolved_out_dtype, device=device)
    )
    num_elements = int(latents.numel())
    if num_elements == 0:
        return dst

    grid_x = compute_grid_x(num_elements, eff_tpb)
    sched_a = sigma_k if schedule_mode == "sigmas" else step_index
    sched_b = sigma_next if schedule_mode == "sigmas" else step_count
    assert sched_a is not None and sched_b is not None
    std_t = channel_std if unscale_mode == "per_channel" else latents
    mean_t = channel_mean if unscale_mode == "per_channel" else latents
    assert std_t is not None and mean_t is not None

    tensors = (latents, model_out, dst, sched_a, sched_b, std_t, mean_t)
    ptrs = tuple(
        make_ptr(
            ty,
            t.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=max(1, ty.width // 8),
        )
        for ty, t in zip(compiled.pointer_types, tensors, strict=True)
    )

    with torch.cuda.device(device):
        cu_stream = current_cuda_stream() if stream is None else stream
        run_compiled(
            compiled.program,
            (
                *ptrs,
                Float32(eff_vsign),
                Float32(eff_shift),
                Float32(eff_scaling),
                Float32(eff_shift_factor),
                Int64(num_elements),
                Int64(num_channels),
                Int64(spatial_size),
                Int32(grid_x),
                cu_stream,
            ),
        )
    return dst


def compute_shifted_sigmas_reference(
    step_index: torch.Tensor,
    step_count: torch.Tensor,
    *,
    shift: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch FP32 reference for shifted FlowMatch Euler ``(sigma_k, sigma_next)``."""
    eff_shift = _validate_finite_float(shift, name="shift")
    if eff_shift <= 0.0:
        raise ValueError(f"shift must be > 0, got {eff_shift!r}")
    if step_index.ndim > 1 or step_index.numel() != 1:
        raise ValueError(f"step_index must be scalar, got {tuple(step_index.shape)}")
    if step_count.ndim > 1 or step_count.numel() != 1:
        raise ValueError(f"step_count must be scalar, got {tuple(step_count.shape)}")
    k = step_index.reshape(()).to(torch.int64)
    n = step_count.reshape(()).to(torch.int64)
    zero = torch.zeros((), dtype=torch.float32, device=step_index.device)
    valid = (k >= 0) & (k < n)
    k = torch.where(valid, k, torch.zeros_like(k))
    safe_n = torch.where(valid, n, torch.ones_like(n))
    n_f = safe_n.to(torch.float32)
    t_k = (safe_n - k).to(torch.float32) / n_f
    t_next = (safe_n - k - 1).to(torch.float32) / n_f
    s_k = (eff_shift * t_k) / (1.0 + (eff_shift - 1.0) * t_k)
    s_next = (eff_shift * t_next) / (1.0 + (eff_shift - 1.0) * t_next)
    return torch.where(valid, s_k, zero), torch.where(valid, s_next, zero)


def fused_flow_match_euler_step_reference(
    *,
    latents: torch.Tensor,
    model_out: torch.Tensor,
    sigma_k: torch.Tensor | None = None,
    sigma_next: torch.Tensor | None = None,
    step_index: torch.Tensor | None = None,
    step_count: torch.Tensor | None = None,
    shift: float | None = None,
    velocity_sign: float = 1.0,
    scaling_factor: float | None = None,
    shift_factor: float | None = None,
    channel_std: torch.Tensor | None = None,
    channel_mean: torch.Tensor | None = None,
    channel_dim: int = -1,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Exact pure-PyTorch FP32 reference (runs on CPU and CUDA)."""
    (
        _,
        _,
        schedule_mode,
        _,
        unscale_mode,
        eff_vsign,
        eff_shift,
        eff_scaling,
        eff_shift_factor,
        _,
        _,
        resolved_out_dtype,
    ) = _validate_and_resolve_inputs(
        latents=latents,
        model_out=model_out,
        out=None,
        sigma_k=sigma_k,
        sigma_next=sigma_next,
        step_index=step_index,
        step_count=step_count,
        shift=shift,
        velocity_sign=velocity_sign,
        scaling_factor=scaling_factor,
        shift_factor=shift_factor,
        channel_std=channel_std,
        channel_mean=channel_mean,
        channel_dim=channel_dim,
        out_dtype=out_dtype,
        require_cuda=False,
    )

    if latents.numel() == 0:
        return torch.empty(
            latents.shape, dtype=resolved_out_dtype, device=latents.device
        )

    if schedule_mode == "sigmas":
        assert sigma_k is not None and sigma_next is not None
        s_k = sigma_k.reshape(()).to(torch.float32)
        s_next = sigma_next.reshape(()).to(torch.float32)
    else:
        assert step_index is not None and step_count is not None
        s_k, s_next = compute_shifted_sigmas_reference(
            step_index, step_count, shift=eff_shift
        )

    dt_signed = (s_next - s_k) * eff_vsign
    next_latents = latents.to(torch.float32) + dt_signed * model_out.to(torch.float32)

    if unscale_mode == "scalar":
        result = next_latents / eff_scaling + eff_shift_factor
    elif unscale_mode == "per_channel":
        assert channel_std is not None and channel_mean is not None
        axis = channel_dim % latents.ndim
        view_shape = [1] * latents.ndim
        view_shape[axis] = int(latents.shape[axis])
        result = next_latents * channel_std.view(view_shape) + channel_mean.view(
            view_shape
        )
    else:
        result = next_latents

    return result.to(resolved_out_dtype)


__all__ = [
    "CompiledFlowMatchEulerStep",
    "DEFAULT_THREADS_PER_BLOCK",
    "FLOW_MATCH_EULER_STEP_COMPONENT",
    "FLOW_MATCH_EULER_STEP_CONTRACT",
    "FUSED_FLOW_MATCH_EULER_STEP_COMPILE_ID",
    "FUSED_FLOW_MATCH_EULER_STEP_COMPILE_VERSION",
    "FlowMatchEulerStepQuery",
    "FusedFlowMatchEulerStepKernel",
    "FusedFlowMatchEulerStepKey",
    "MAX_GRID_X",
    "SUPPORTED_MODEL_OUT_DTYPES",
    "SUPPORTED_OUT_DTYPES",
    "SUPPORTED_SCHEDULE_MODES",
    "SUPPORTED_STEP_INDEX_DTYPES",
    "SUPPORTED_THREADS_PER_BLOCK",
    "SUPPORTED_UNSCALE_MODES",
    "VECTOR_ELEMENTS",
    "clear_caches",
    "compile_fused_flow_match_euler_step",
    "compute_grid_x",
    "compute_shifted_sigmas_reference",
    "fused_flow_match_euler_step",
    "fused_flow_match_euler_step_reference",
    "is_supported",
    "plan_fused_flow_match_euler_step",
    "program_cache_size",
    "validate_flow_match_euler_config",
]
