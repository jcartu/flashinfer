# SPDX-License-Identifier: Apache-2.0
"""Experimental SM12x gated activation and NVFP4 packing for down projections.

Opt in by calling this module directly. It does not participate in auto routing.
Both dimensions are launch arguments. Warm the desired specialization before
capture, then reuse the caller-owned destinations and device scale on replay.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from itertools import combinations
import os
import re
from threading import Lock

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint8, Uint32, const_expr
from cutlass.cute.runtime import make_fake_stream
import torch

from b12x._lib.compile_plan import (
    compile_only_launches_enabled,
    load_programs,
    planning,
    program_keys,
    record_program,
)
from b12x._lib.compiler import KernelCompileSpec, compile as compile_cute, run_compiled
from b12x._lib.gating import default_is_supported as is_supported
from b12x._lib.intrinsics.conversion import (
    cvt_e2m1x8_f32,
    cvt_f32_to_e4m3,
    f16x2_to_f32x2,
    fp8_e4m3_to_f32,
)
from b12x._lib.intrinsics.math import align_up, div_rn_f32, fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    ld_global_f32,
    ld_global_v4_u32,
    st_global_u8,
    st_global_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.reference import as_grouped_scale_view
from b12x._lib.program_cache import register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pdl import parse_pdl_env, sm120_consumer_pdl_enabled
from b12x._lib.utils.pointers import make_ptr

_THREADS = 128
_BLOCKS = _THREADS // 2  # Two lanes per 16-value scale block.


@dataclass(frozen=True)
class FusedSwiGluQuantNvfp4Kernel:
    bf16: bool
    geglu: bool
    interleaved: bool
    mma: bool
    use_pdl: bool

    def compile_spec(self) -> KernelCompileSpec:
        return KernelCompileSpec.from_facts(
            "quantization.fused_swiglu_quant_nvfp4",
            1,
            ("bf16", self.bf16),
            ("geglu", self.geglu),
            ("interleaved", self.interleaved),
            ("mma", self.mma),
            ("use_pdl", self.use_pdl),
        )

    def arguments(self, x, global_scale, out, out_sf, m, groups, stream):
        space = cutlass.AddressSpace.gmem
        return (
            make_ptr(cutlass.BFloat16 if self.bf16 else cutlass.Float16, x, space, 16),
            make_ptr(Float32, global_scale, space, 4),
            make_ptr(Uint8, out, space, 4),
            make_ptr(Uint8, out_sf, space, 4 if self.mma else 1),
            Int32(m),
            Int32(groups),
            stream,
        )

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        global_scale: cute.Pointer,
        out: cute.Pointer,
        out_sf: cute.Pointer,
        m: Int32,
        groups: Int32,
        stream: cuda.CUstream,
    ):
        tiles = (groups + _BLOCKS - 1) // _BLOCKS
        live = m * tiles
        grid = live
        if const_expr(self.mma):
            if m % 128 != 0:
                grid = live + (groups + 3) // 4
        self.kernel(x, global_scale, out, out_sf, m, groups, tiles, live).launch(
            grid=(grid, 1, 1),
            block=(_THREADS, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def _pair(self, word: Uint32):
        if const_expr(self.bf16):
            lo = u32_as_f32(word << Uint32(16))
            hi = u32_as_f32(word & Uint32(0xFFFF0000))
        else:
            lo, hi = f16x2_to_f32x2(word)
        return lo, hi

    @cute.jit
    def _activate(self, gate: Float32, up: Float32):
        if const_expr(self.geglu):
            cubic = gate * gate * gate
            arg = Float32(0.7978845608028654) * (gate + Float32(0.044715) * cubic)
            y = (
                Float32(0.5)
                * gate
                * (Float32(1.0) + cute.math.tanh(arg, fastmath=False))
            )
        else:
            y = div_rn_f32(gate, Float32(1.0) + cute.math.exp(-gate, fastmath=False))
        # Preserve the two rounding points of activation(gate) * up in the
        # projection dtype without materializing either tensor in global memory.
        if const_expr(self.bf16):
            y = Float32(cutlass.BFloat16(Float32(cutlass.BFloat16(y)) * up))
        else:
            y = Float32(cutlass.Float16(Float32(cutlass.Float16(y)) * up))
        return y

    @cute.jit
    def _load_activate(
        self, base: Int64, tid: Int32, groups: Int32, values: cute.Tensor
    ):
        if const_expr(self.interleaved):
            first = base + Int64(tid) * 32
            second = first + 16
        else:
            first = base + Int64(tid) * 16
            second = first + Int64(groups) * 32
        a = ld_global_v4_u32(first)
        b = ld_global_v4_u32(second)
        for i in cutlass.range_constexpr(4):
            a0, a1 = self._pair(a[i])
            b0, b1 = self._pair(b[i])
            if const_expr(self.interleaved):
                values[i] = self._activate(a0, a1)
                values[i + 4] = self._activate(b0, b1)
            else:
                values[2 * i] = self._activate(a0, b0)
                values[2 * i + 1] = self._activate(a1, b1)

    @cute.kernel
    def kernel(
        self,
        x: cute.Pointer,
        global_scale: cute.Pointer,
        out: cute.Pointer,
        out_sf: cute.Pointer,
        m: Int32,
        groups: Int32,
        tiles: Int32,
        live: Int32,
    ):
        tid = cute.arch.thread_idx()[0]
        cta = cute.arch.block_idx()[0]
        sf_base = Int64(out_sf.toint())
        quartets = (groups + 3) // 4
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        if cta < live:
            row = cta // tiles
            tile = cta % tiles
            group = tile * _BLOCKS + tid // 2
            index = Int64(row) * Int64(groups) + Int64(group)
            scale = fmax_f32(ld_global_f32(Int64(global_scale.toint())), Float32(0.0))
            values = cute.make_rmem_tensor((8,), Float32)
            values.fill(Float32(0.0))
            if group < groups:
                base = Int64(x.toint()) + Int64(row) * Int64(groups) * 64
                if const_expr(self.interleaved):
                    base = base + Int64(tile) * (_BLOCKS * 64)
                else:
                    base = base + Int64(tile) * (_BLOCKS * 32)
                self._load_activate(base, tid, groups, values)

            # All lanes participate, including both lanes of each padded block.
            amax = Float32(0.0)
            for i in cutlass.range_constexpr(8):
                amax = fmax_f32(amax, fabs_f32(values[i]))
            amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1))
            sf = cvt_f32_to_e4m3(div_rn_f32(amax, Float32(6.0)) * scale)
            if group < groups:
                # Match the reciprocal global scale convention of blockscaled.mm.
                inv = Float32(0.0)
                if sf != Uint32(0):
                    effective = fp8_e4m3_to_f32(sf) * div_rn_f32(Float32(1.0), scale)
                    inv = div_rn_f32(Float32(1.0), effective)
                for i in cutlass.range_constexpr(8):
                    values[i] = values[i] * inv
                packed = cvt_e2m1x8_f32(
                    values[0],
                    values[1],
                    values[2],
                    values[3],
                    values[4],
                    values[5],
                    values[6],
                    values[7],
                )
                st_global_u32(
                    Int64(out.toint()) + index * 8 + Int64(tid % 2) * 4, packed
                )

            if const_expr(self.mma):
                # Adjacent quartets in a logical row are 512 bytes apart. Pack
                # the four bytes before scattering, including zero column tails.
                scratch = cutlass.memory.SmemAllocator().allocate_tensor(
                    Uint8, cute.make_layout(_BLOCKS), byte_alignment=4
                )
                if tid % 2 == 0:
                    scratch[tid // 2] = Uint8(sf)
                cute.arch.sync_threads()
                q = tile * (_BLOCKS // 4) + tid
                if tid < _BLOCKS // 4 and q < quartets:
                    atom = Int64(row // 128) * Int64(quartets) + Int64(q)
                    offset = atom * 512 + Int64(row % 32 * 16 + row // 32 % 4 * 4)
                    st_global_u32(
                        sf_base + offset, cute.recast_tensor(scratch, Uint32)[tid]
                    )
            else:
                if tid % 2 == 0 and group < groups:
                    st_global_u8(sf_base + index, Uint8(sf))
        else:
            if const_expr(self.mma):
                # One CTA per partial 128x4 atom, in physical word order. These
                # stores are disjoint from the real rows, even for M == 1.
                if tid % 4 * 32 + tid // 4 >= m % 128:
                    atom = Int64(m // 128) * Int64(quartets) + Int64(cta - live)
                    st_global_u32(sf_base + atom * 512 + Int64(tid) * 4, Uint32(0))

        if const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


_CACHE: dict[tuple[int, FusedSwiGluQuantNvfp4Kernel], object] = {}
_LOCK = Lock()
register_program_cache(_CACHE, lock=_LOCK)


def clear_caches() -> None:
    with _LOCK:
        _CACHE.clear()


def _cuda_device(device: torch.device | str | int | None) -> torch.device:
    if device is None or device == "cuda":
        return torch.device("cuda")
    if isinstance(device, torch.device) and device.type == "cuda":
        if device.index is None:
            return device
        device = device.index
    if isinstance(device, str) and re.fullmatch(r"cuda:(0|[1-9][0-9]{0,2})", device):
        device = int(device[5:])
    # Check before torch.device can narrow the ordinal to a signed byte.
    if type(device) is not int or not 0 <= device <= 127:
        raise ValueError("expected a CUDA device with ordinal in [0, 127]")
    return torch.device("cuda", device)


def _compile_device(dev: torch.device, kernel: FusedSwiGluQuantNvfp4Kernel):
    if not planning() and not is_supported(dev):
        raise RuntimeError("fused_swiglu_quant_nvfp4 requires SM120/SM121")
    raise_if_kernel_resolution_frozen("cute.compile", target=kernel)
    device_ctx = nullcontext() if planning() else torch.cuda.device(dev)
    with device_ctx:
        if not planning() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "fused_swiglu_quant_nvfp4 cache miss during CUDA Graph capture; "
                "call compile_fused_swiglu_quant_nvfp4 before capture"
            )
        stream = make_fake_stream() if planning() else current_cuda_stream()
        program = compile_cute(
            kernel,
            *kernel.arguments(0, 0, 0, 0, 1, 1, stream),
            compile_spec=kernel.compile_spec(),
        )
        if not planning() and not compile_only_launches_enabled():
            load_programs(program)
        return program


def _resolve_program(dev: torch.device, kernel: FusedSwiGluQuantNvfp4Kernel):
    # Planning records the actual compiler request, never a resident handle.
    if planning():
        return _compile_device(dev, kernel)
    key = (dev.index, kernel)
    with _LOCK:
        program = _CACHE.get(key)
    if program is None:
        # The compiler serializes lowering by disk key. Do not serialize
        # unrelated specializations or hold the cache lock across CUDA calls.
        candidate = _compile_device(dev, kernel)
        with _LOCK:
            program = _CACHE.setdefault(key, candidate)
    for identity in program_keys(program):
        record_program(identity, program)
    return program


def _validate_options(dtype, activation, input_layout, sf_layout, use_pdl):
    if dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("x dtype must be bfloat16 or float16")
    if activation not in ("swiglu", "geglu"):
        raise ValueError("activation must be 'swiglu' or 'geglu'")
    if input_layout not in ("split", "interleaved"):
        raise ValueError("input_layout must be 'split' or 'interleaved'")
    if sf_layout not in ("linear", "mma"):
        raise ValueError("sf_layout must be 'linear' or 'mma'")
    if use_pdl is not None and type(use_pdl) is not bool:
        raise TypeError("use_pdl must be bool or None")


def _specialization(dev, dtype, activation, input_layout, sf_layout, use_pdl):
    if use_pdl is None:
        # The planner describes an SM12x target, not the host's hardware.
        if planning():
            use_pdl = parse_pdl_env(os.getenv("B12X_SM120_CONSUMER_PDL")) or False
        else:
            use_pdl = sm120_consumer_pdl_enabled(dev, default=False)
    return FusedSwiGluQuantNvfp4Kernel(
        dtype == torch.bfloat16,
        activation == "geglu",
        input_layout == "interleaved",
        sf_layout == "mma",
        use_pdl,
    )


def compile_fused_swiglu_quant_nvfp4(
    *,
    dtype: torch.dtype = torch.bfloat16,
    activation: str = "swiglu",
    input_layout: str = "split",
    sf_layout: str = "mma",
    use_pdl: bool | None = None,
    device: torch.device | str | int | None = None,
):
    """Resolve a shape-independent program, or describe it in plan_compilations()."""
    _validate_options(dtype, activation, input_layout, sf_layout, use_pdl)
    dev = _cuda_device(device)
    if dev.index is None and not planning():
        if not is_supported(dev):
            raise RuntimeError("fused_swiglu_quant_nvfp4 requires SM120/SM121")
        dev = _cuda_device(torch.cuda.current_device())
    kernel = _specialization(dev, dtype, activation, input_layout, sf_layout, use_pdl)
    return _resolve_program(dev, kernel)


def _geometry(m: int, n: int, sf_layout: str) -> tuple[int, int, int]:
    if type(m) is not int or m < 0 or type(n) is not int or n <= 0 or n % 16:
        raise ValueError("expected M >= 0 and N a positive multiple of 16")
    groups = n // 16
    quartets = (groups + 3) // 4
    grid = m * ((groups + _BLOCKS - 1) // _BLOCKS)
    if sf_layout == "mma" and m % 128:
        grid += quartets
    if grid >= 2**31 or groups + _BLOCKS >= 2**31:
        raise ValueError("shape exceeds the Int32 launch domain")
    return groups, align_up(m, 128) // 128, quartets


def allocate_outputs(
    m: int, n: int, *, sf_layout: str = "mma", device: torch.device | str = "cuda"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate packed bytes and E4M3 scales once, outside graph capture."""
    groups, row_tiles, quartets = _geometry(m, n, sf_layout)
    if sf_layout == "mma":
        storage = torch.empty(
            (1, row_tiles * quartets * 512), dtype=torch.uint8, device=device
        )
        sf = as_grouped_scale_view(storage, m, n)
    elif sf_layout == "linear":
        sf = torch.empty((m, groups), dtype=torch.float8_e4m3fn, device=device)
    else:
        raise ValueError("sf_layout must be 'linear' or 'mma'")
    return torch.empty((m, n // 2), dtype=torch.uint8, device=device), sf


def _validate_tensors(x, global_scale, out, out_sf, sf_layout):
    if x.ndim != 2 or x.shape[1] % 2:
        raise ValueError("x must have shape [M, 2*N]")
    m, n = x.shape[0], x.shape[1] // 2
    groups, row_tiles, quartets = _geometry(m, n, sf_layout)
    if global_scale.dtype != torch.float32 or global_scale.shape not in ((), (1,)):
        raise ValueError("global_scale must be a scalar or [1] float32 tensor")
    if out.dtype != torch.uint8 or out.shape != (m, n // 2):
        raise ValueError("out must be uint8 [M, N/2]")
    if out_sf.dtype != torch.float8_e4m3fn:
        raise ValueError("out_sf must have dtype float8_e4m3fn")
    if sf_layout == "mma":
        # as_grouped_scale_view permutes [1, row_tiles, quartets, 32, 4, 4].
        # is_contiguous() alone ignores incorrect singleton strides.
        pitch = quartets * 512
        if out_sf.shape != (32, 4, row_tiles, 4, quartets, 1) or out_sf.stride() != (
            16,
            4,
            pitch,
            1,
            512,
            max(1, row_tiles) * pitch,
        ):
            raise ValueError("out_sf must use the canonical 6-D MMA shape and strides")
    elif out_sf.shape != (m, groups):
        raise ValueError("linear out_sf must have shape [M, N/16]")
    spans = []
    for name, tensor, alignment in (
        ("x", x, 16),
        ("global_scale", global_scale, 4),
        ("out", out, 4),
        ("out_sf", out_sf, 4 if sf_layout == "mma" else 1),
    ):
        if tensor.device != x.device:
            raise ValueError(f"{name} must be on {x.device}")
        if not (name == "out_sf" and sf_layout == "mma") and not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
        if m:
            start = tensor.data_ptr()
            if start % alignment:
                raise ValueError(f"{name} must be {alignment}-byte aligned")
            spans.append((name, start, start + tensor.nbytes))
    # Each accepted layout occupies one dense byte interval, including MMA padding.
    for (lhs, a, b), (rhs, c, d) in combinations(spans, 2):
        if a < d and c < b:
            raise ValueError(f"{lhs} and {rhs} must not overlap")
    return m, groups


def fused_swiglu_quant_nvfp4(
    x: torch.Tensor,
    global_scale: torch.Tensor,
    *,
    out: torch.Tensor,
    out_sf: torch.Tensor,
    activation: str = "swiglu",
    input_layout: str = "split",
    sf_layout: str = "mma",
    use_pdl: bool | None = None,
) -> None:
    """Pack ``silu(gate) * up`` or ``gelu_tanh(gate) * up`` directly to NVFP4.

    ``x`` is contiguous BF16 or FP16 [M, 2*N], gate then up in halves (split)
    or alternating pairs (interleaved). N must be a positive multiple of 16.
    As in the unfused PyTorch expression, both activation and product round to
    the input dtype. Use finite inputs and products and a finite nonnegative
    FP32 device multiplier ``global_scale``. A zero scale encodes a zero block.

    Pass disjoint buffers from :func:`allocate_outputs`. Each pair of values
    occupies one byte, even column low. Scales are linear [M, N/16] or the
    zero-padded F8_128x4 MMA view used by ``blockscaled.mm``. All buffers must
    be on the same CUDA device. No scale values are read back to the host.
    """
    _validate_options(x.dtype, activation, input_layout, sf_layout, use_pdl)
    m, groups = _validate_tensors(x, global_scale, out, out_sf, sf_layout)
    dev = _cuda_device(x.device)
    if m == 0:
        return
    kernel = _specialization(dev, x.dtype, activation, input_layout, sf_layout, use_pdl)
    program = _resolve_program(dev, kernel)
    if planning() or compile_only_launches_enabled():
        return
    with torch.cuda.device(dev):
        run_compiled(
            program,
            kernel.arguments(
                x.data_ptr(),
                global_scale.data_ptr(),
                out.data_ptr(),
                out_sf.data_ptr(),
                m,
                groups,
                current_cuda_stream(),
            ),
        )
