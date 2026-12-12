# Copyright (c) 2026 by the b12x authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU contract, offline SM120 PTX, and SM120 GPU parity tests for FusedLatentPatchifyUnpatchifyKernel."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op
import pytest
import torch

from b12x._lib import compile_plan, program_cache
from b12x._lib.compile_plan import (
    DeferredCuTeKernel,
    ProgramKey,
    observe_programs,
    plan_compilations,
    program_keys,
    retain_compiled_programs,
)
from b12x._lib.intrinsics.memory import ld_global_u32, st_global_u32
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr
from b12x.sequence import _fused_latent_patchify_unpatchify as mod
from benchmarks.experimental.b12x import bench_fused_latent_patchify_unpatchify as bench
from benchmarks.experimental.b12x import common as bench_common


def _require_sm120() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    major, _ = torch.cuda.get_device_capability()
    if major < 12:
        pytest.skip(f"SM120+ required, found SM{major}x")
    return torch.device("cuda", torch.cuda.current_device())


def _raw_uint_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.uint16 if dtype in (torch.bfloat16, torch.float16) else torch.uint32


def _explicit_patchify_oracle(
    x: torch.Tensor,
    *,
    scale: float | torch.Tensor | None = None,
    shift: float | torch.Tensor | None = None,
    patch_layout: str = "chw_2x2",
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Independent scalar coordinate-mapping oracle for 2x2 patchify."""
    b, c, h, w = x.shape
    hp = h // 2
    wp = w // 2
    target_dtype = x.dtype if out_dtype is None else out_dtype
    out = torch.empty((b, hp * wp, c * 4), dtype=target_dtype, device=x.device)
    use_affine = scale is not None or shift is not None
    passthrough = (not use_affine) and (target_dtype == x.dtype)

    if passthrough:
        u_dt = _raw_uint_dtype(x.dtype)
        x_raw = x.contiguous().view(u_dt)
        o_raw = out.view(u_dt)
        for bi in range(b):
            for ph in range(hp):
                for pw in range(wp):
                    p = ph * wp + pw
                    for ci in range(c):
                        for r in range(2):
                            for s in range(2):
                                d = (
                                    ci * 4 + r * 2 + s
                                    if patch_layout == "chw_2x2"
                                    else (r * 2 + s) * c + ci
                                )
                                o_raw[bi, p, d] = x_raw[bi, ci, 2 * ph + r, 2 * pw + s]
        return out

    x_f = x.to(torch.float32)
    s_vec = (
        scale
        if isinstance(scale, torch.Tensor)
        else torch.full(
            (c,), 1.0 if scale is None else float(scale), dtype=torch.float32
        )
    )
    b_vec = (
        shift
        if isinstance(shift, torch.Tensor)
        else torch.full(
            (c,), 0.0 if shift is None else float(shift), dtype=torch.float32
        )
    )
    out_f = torch.empty((b, hp * wp, c * 4), dtype=torch.float32, device=x.device)
    for bi in range(b):
        for ph in range(hp):
            for pw in range(wp):
                p = ph * wp + pw
                for ci in range(c):
                    sc = s_vec[ci]
                    sh = b_vec[ci]
                    for r in range(2):
                        for s in range(2):
                            val = x_f[bi, ci, 2 * ph + r, 2 * pw + s]
                            if use_affine:
                                val = val * sc + sh
                            d = (
                                ci * 4 + r * 2 + s
                                if patch_layout == "chw_2x2"
                                else (r * 2 + s) * c + ci
                            )
                            out_f[bi, p, d] = val
    return out_f.to(target_dtype)


def _explicit_unpatchify_oracle(
    x: torch.Tensor,
    *,
    height: int,
    width: int,
    scale: float | torch.Tensor | None = None,
    shift: float | torch.Tensor | None = None,
    patch_layout: str = "chw_2x2",
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Independent scalar coordinate-mapping oracle for 2x2 unpatchify."""
    b, _np, d_total = x.shape
    c = d_total // 4
    hp = height // 2
    wp = width // 2
    target_dtype = x.dtype if out_dtype is None else out_dtype
    out = torch.empty((b, c, height, width), dtype=target_dtype, device=x.device)
    use_affine = scale is not None or shift is not None
    passthrough = (not use_affine) and (target_dtype == x.dtype)

    if passthrough:
        u_dt = _raw_uint_dtype(x.dtype)
        x_raw = x.contiguous().view(u_dt)
        o_raw = out.view(u_dt)
        for bi in range(b):
            for ph in range(hp):
                for pw in range(wp):
                    p = ph * wp + pw
                    for ci in range(c):
                        for r in range(2):
                            for s in range(2):
                                d = (
                                    ci * 4 + r * 2 + s
                                    if patch_layout == "chw_2x2"
                                    else (r * 2 + s) * c + ci
                                )
                                o_raw[bi, ci, 2 * ph + r, 2 * pw + s] = x_raw[bi, p, d]
        return out

    x_f = x.to(torch.float32)
    s_vec = (
        scale
        if isinstance(scale, torch.Tensor)
        else torch.full(
            (c,), 1.0 if scale is None else float(scale), dtype=torch.float32
        )
    )
    b_vec = (
        shift
        if isinstance(shift, torch.Tensor)
        else torch.full(
            (c,), 0.0 if shift is None else float(shift), dtype=torch.float32
        )
    )
    out_f = torch.empty((b, c, height, width), dtype=torch.float32, device=x.device)
    for bi in range(b):
        for ph in range(hp):
            for pw in range(wp):
                p = ph * wp + pw
                for ci in range(c):
                    sc = s_vec[ci]
                    sh = b_vec[ci]
                    for r in range(2):
                        for s in range(2):
                            d = (
                                ci * 4 + r * 2 + s
                                if patch_layout == "chw_2x2"
                                else (r * 2 + s) * c + ci
                            )
                            val = x_f[bi, p, d]
                            if use_affine:
                                val = val * sc + sh
                            out_f[bi, ci, 2 * ph + r, 2 * pw + s] = val
    return out_f.to(target_dtype)


def _make_raw_bit_payload_tensor(
    shape: tuple[int, ...], dtype: torch.dtype, seed: int
) -> torch.Tensor:
    """Build a tensor containing special IEEE bit payloads (-0.0, subnormals, inf, distinct NaNs)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    numel = 1
    for dim in shape:
        numel *= dim
    if dtype == torch.bfloat16:
        specials = torch.tensor(
            [
                0x0000,
                0x8000,
                0x0001,
                0x8001,
                0x3F80,
                0xBF80,
                0x7F80,
                0xFF80,
                0x7FC1,
                0x7FFF,
                0xFF81,
                0xFFC7,
            ],
            dtype=torch.uint16,
        )
        raw = torch.randint(0, 1 << 16, (numel,), generator=gen, dtype=torch.int32).to(
            torch.uint16
        )
        n_sp = min(numel, specials.numel())
        raw[:n_sp] = specials[:n_sp]
        return raw.view(dtype).reshape(shape).contiguous()
    if dtype == torch.float16:
        specials = torch.tensor(
            [
                0x0000,
                0x8000,
                0x0001,
                0x8001,
                0x3C00,
                0xBC00,
                0x7C00,
                0xFC00,
                0x7E01,
                0x7FFF,
                0xFE05,
                0xFC01,
            ],
            dtype=torch.uint16,
        )
        raw = torch.randint(0, 1 << 16, (numel,), generator=gen, dtype=torch.int32).to(
            torch.uint16
        )
        n_sp = min(numel, specials.numel())
        raw[:n_sp] = specials[:n_sp]
        return raw.view(dtype).reshape(shape).contiguous()
    specials = torch.tensor(
        [
            0x00000000,
            0x80000000,
            0x00000001,
            0x80000001,
            0x3F800000,
            0xBF800000,
            0x7F800000,
            0xFF800000,
            0x7FC01234,
            0x7F800001,
            0xFFC0BEEF,
            0x7FFFFFFF,
        ],
        dtype=torch.uint32,
    )
    raw = torch.randint(
        -(1 << 31), (1 << 31) - 1, (numel,), generator=gen, dtype=torch.int32
    ).to(torch.uint32)
    n_sp = min(numel, specials.numel())
    raw[:n_sp] = specials[:n_sp]
    return raw.view(dtype).reshape(shape).contiguous()


# =============================================================================
# Genuine Early-Release PDL Producer Kernel (used by both CPU PTX & GPU tests)
# =============================================================================


@dsl_user_op
def _pdl_nanosleep_u32(ns: Int32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int32(ns).ir_value(loc=loc, ip=ip)],
        "nanosleep.u32 $0;",
        "r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class _EarlyReleasePdlProducerKernel:
    """Releases downstream PDL dependents BEFORE a multi-ms nanosleep and global writes."""

    @cute.jit
    def __call__(
        self,
        dst_u32: cute.Pointer,
        src_u32: cute.Pointer,
        num_words: Int32,
        stream: cuda.CUstream,
    ) -> None:
        grid_x = (num_words + Int32(255)) // Int32(256)
        self.kernel(dst_u32, src_u32, num_words).launch(
            grid=(grid_x, 1, 1),
            block=(256, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        dst_u32: cute.Pointer,
        src_u32: cute.Pointer,
        num_words: Int32,
    ) -> None:
        cute.arch.griddepcontrol_launch_dependents()
        for _ in cutlass.range_constexpr(4):
            _pdl_nanosleep_u32(Int32(1_000_000))
        idx = Int32(cute.arch.block_idx()[0]) * Int32(256) + Int32(
            cute.arch.thread_idx()[0]
        )
        if idx < num_words:
            byte_off = Int64(idx) * Int64(4)
            val = ld_global_u32(Int64(src_u32.toint()) + byte_off)
            st_global_u32(Int64(dst_u32.toint()) + byte_off, val)


# =============================================================================
# CPU Tests (portable across both CPU-only CI and live SM120 GPU hosts)
# =============================================================================


def test_reference_and_unfused_baselines_against_explicit_oracle_cpu() -> None:
    """Invoke module references and benchmark unfused helpers on realistic CPU shapes."""
    gen = torch.Generator(device="cpu").manual_seed(123)

    # 1. Realistic target shapes covering C in {16, 32, 64}, odd patch counts, both layouts.
    realistic_cases = [
        (2, 16, 64, 64, torch.bfloat16, "chw_2x2", None, None),
        (1, 16, 30, 46, torch.bfloat16, "chw_2x2", 1.0 / 0.3611, 0.1159),
        (1, 32, 30, 46, torch.float16, "hwc_2x2", "channel", "channel"),
        (2, 64, 16, 24, torch.float32, "chw_2x2", "channel", None),
        (2, 16, 12, 18, torch.float16, "hwc_2x2", None, "channel"),
        (3, 17, 6, 10, torch.float32, "chw_2x2", 0.5, "channel"),
    ]
    for b, c, h, w, dt, layout, s_spec, b_spec in realistic_cases:
        x_img = torch.randn((b, c, h, w), generator=gen, dtype=torch.float32).to(dt)
        scale_arg = (
            torch.randn((c,), generator=gen, dtype=torch.float32) * 0.4 + 1.2
            if s_spec == "channel"
            else s_spec
        )
        shift_arg = (
            torch.randn((c,), generator=gen, dtype=torch.float32) * 0.3
            if b_spec == "channel"
            else b_spec
        )

        p_ref = mod.fused_latent_patchify_reference(
            x_img, scale=scale_arg, shift=shift_arg, patch_layout=layout
        )
        p_unf = bench._unfused_patchify(
            x_img, scale=scale_arg, shift=shift_arg, patch_layout=layout
        )
        p_out = torch.empty_like(p_ref)
        bench._unfused_patchify(
            x_img, out=p_out, scale=scale_arg, shift=shift_arg, patch_layout=layout
        )
        torch.testing.assert_close(p_unf, p_ref, atol=0.0, rtol=0.0)
        torch.testing.assert_close(p_out, p_ref, atol=0.0, rtol=0.0)

        u_ref = mod.fused_latent_unpatchify_reference(
            p_ref,
            height=h,
            width=w,
            scale=scale_arg,
            shift=shift_arg,
            patch_layout=layout,
        )
        u_unf = bench._unfused_unpatchify(
            p_ref,
            height=h,
            width=w,
            scale=scale_arg,
            shift=shift_arg,
            patch_layout=layout,
        )
        u_out = torch.empty_like(u_ref)
        bench._unfused_unpatchify(
            p_ref,
            height=h,
            width=w,
            out=u_out,
            scale=scale_arg,
            shift=shift_arg,
            patch_layout=layout,
        )
        torch.testing.assert_close(u_unf, u_ref, atol=0.0, rtol=0.0)
        torch.testing.assert_close(u_out, u_ref, atol=0.0, rtol=0.0)

    # 2. Cross-check against independent explicit coordinate-loop oracle (incl. C-order check).
    x_small = torch.arange(2 * 5 * 6 * 10, dtype=torch.float32).reshape(2, 5, 6, 10)
    s_small = torch.tensor([0.5, 1.25, -0.75, 2.0, 0.25], dtype=torch.float32)
    b_small = torch.tensor([0.1, -0.2, 0.3, -0.4, 0.5], dtype=torch.float32)

    p_chw = mod.fused_latent_patchify_reference(
        x_small, scale=s_small, shift=b_small, patch_layout="chw_2x2"
    )
    p_hwc = mod.fused_latent_patchify_reference(
        x_small, scale=s_small, shift=b_small, patch_layout="hwc_2x2"
    )
    assert not torch.equal(p_chw, p_hwc), "chw_2x2 and hwc_2x2 must differ for C > 1"

    for layout, out_t in (("chw_2x2", p_chw), ("hwc_2x2", p_hwc)):
        oracle_p = _explicit_patchify_oracle(
            x_small, scale=s_small, shift=b_small, patch_layout=layout
        )
        torch.testing.assert_close(out_t, oracle_p, atol=0.0, rtol=0.0)

        u_ref = mod.fused_latent_unpatchify_reference(
            out_t,
            height=6,
            width=10,
            scale=s_small,
            shift=b_small,
            patch_layout=layout,
            out_dtype=torch.bfloat16,
        )
        oracle_u = _explicit_unpatchify_oracle(
            out_t,
            height=6,
            width=10,
            scale=s_small,
            shift=b_small,
            patch_layout=layout,
            out_dtype=torch.bfloat16,
        )
        torch.testing.assert_close(u_ref, oracle_u, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("patch_layout", ["chw_2x2", "hwc_2x2"])
def test_inverse_roundtrip_and_raw_bit_payloads_cpu(
    dtype: torch.dtype, patch_layout: str
) -> None:
    """Verify exact inverse roundtrip and bitwise-exact raw bit payload preservation."""
    u_dt = _raw_uint_dtype(dtype)
    for shape in ((2, 16, 30, 46), (3, 17, 6, 10), (1, 3, 2, 2)):
        b, c, h, w = shape
        x = _make_raw_bit_payload_tensor(shape, dtype, seed=700 + c + h)
        packed = mod.fused_latent_patchify_reference(x, patch_layout=patch_layout)
        restored = mod.fused_latent_unpatchify_reference(
            packed, height=h, width=w, patch_layout=patch_layout
        )
        assert torch.equal(restored.view(u_dt), x.view(u_dt))

        repacked = mod.fused_latent_patchify_reference(
            restored, patch_layout=patch_layout
        )
        assert torch.equal(repacked.view(u_dt), packed.view(u_dt))

        # Check raw bit payloads against explicit coordinate oracle on small odd shape.
        if shape == (1, 3, 2, 2):
            oracle_p = _explicit_patchify_oracle(x, patch_layout=patch_layout)
            assert torch.equal(packed.view(u_dt), oracle_p.view(u_dt))

    # Inverse affine roundtrip in FP32 (exact powers of 2 -> zero rounding error).
    x_f32 = torch.randn((2, 16, 14, 22), dtype=torch.float32)
    s = torch.full((16,), 0.25, dtype=torch.float32)
    sh = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32)
    p = mod.fused_latent_patchify_reference(
        x_f32, scale=s, shift=sh, patch_layout=patch_layout
    )
    u = mod.fused_latent_unpatchify_reference(
        p,
        height=14,
        width=22,
        scale=1.0 / s,
        shift=-sh / s,
        patch_layout=patch_layout,
    )
    torch.testing.assert_close(u, x_f32, atol=1e-5, rtol=1e-5)


def test_strict_validation_and_alias_rejection_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enforce strict non-bool int checks, validation before compile, and alias safety."""
    # Strict non-bool int checks in constructor and compiler.
    with pytest.raises(TypeError, match="int \\(not bool\\)"):
        mod.FusedLatentPatchifyUnpatchifyKernel(channels=True)
    with pytest.raises(ValueError, match="channels must be >= 1"):
        mod.FusedLatentPatchifyUnpatchifyKernel(channels=0)
    with pytest.raises(TypeError, match="use_pdl must be a bool"):
        mod.FusedLatentPatchifyUnpatchifyKernel(channels=16, use_pdl=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="fast_math must be a bool"):
        mod.FusedLatentPatchifyUnpatchifyKernel(channels=16, fast_math=0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="mode must be one of"):
        mod.FusedLatentPatchifyUnpatchifyKernel(channels=16, mode="invalid")
    with pytest.raises(ValueError, match="patch_layout must be one of"):
        mod.FusedLatentPatchifyUnpatchifyKernel(channels=16, patch_layout="bad")
    with pytest.raises(ValueError, match="affine_mode must be one of"):
        mod.FusedLatentPatchifyUnpatchifyKernel(channels=16, affine_mode="bad")
    with pytest.raises(TypeError, match="in_dtype must be one of"):
        mod.FusedLatentPatchifyUnpatchifyKernel(channels=16, in_dtype=torch.float64)

    # Validation must run strictly BEFORE _compile_device.
    compile_spy = Mock(side_effect=AssertionError("_compile_device must not be called"))
    monkeypatch.setattr(mod, "_compile_device", compile_spy)
    with pytest.raises(TypeError, match="int \\(not bool\\)"):
        mod.compile_fused_latent_patchify_unpatchify(channels=False)
    with pytest.raises(ValueError, match="invalid CUDA device specifier"):
        mod.compile_fused_latent_patchify_unpatchify(channels=16, device="cuda:256")
    with pytest.raises(ValueError, match="invalid CUDA device specifier"):
        mod.compile_fused_latent_patchify_unpatchify(channels=16, device="cuda:128")
    with pytest.raises(ValueError, match="invalid CUDA device specifier"):
        mod.compile_fused_latent_patchify_unpatchify(channels=16, device="cuda:00")
    with pytest.raises(ValueError, match="invalid CUDA device specifier"):
        mod.compile_fused_latent_patchify_unpatchify(channels=16, device="cuda:0\n")
    with pytest.raises(ValueError, match="invalid CUDA device specifier"):
        mod.compile_fused_latent_patchify_unpatchify(channels=16, device=True)
    assert compile_spy.call_count == 0

    # Strict height/width non-bool int checks and scalar bool/non-finite checks in reference.
    x_tok = torch.zeros((1, 4, 16), dtype=torch.bfloat16)
    with pytest.raises(TypeError, match="height must be an int"):
        mod.fused_latent_unpatchify_reference(x_tok, height=True, width=4)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="width must be an int"):
        mod.fused_latent_unpatchify_reference(x_tok, height=4, width=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must be even"):
        mod.fused_latent_unpatchify_reference(x_tok, height=3, width=4)
    with pytest.raises(ValueError, match="does not match"):
        mod.fused_latent_unpatchify_reference(x_tok, height=6, width=6)

    x_img = torch.zeros((1, 4, 4, 4), dtype=torch.bfloat16)
    with pytest.raises(TypeError, match="scale must not be a bool"):
        mod.fused_latent_patchify_reference(x_img, scale=True)
    with pytest.raises(TypeError, match="shift must not be a bool"):
        mod.fused_latent_patchify_reference(x_img, shift=False)
    with pytest.raises(ValueError, match="must be finite"):
        mod.fused_latent_patchify_reference(x_img, scale=float("nan"))
    with pytest.raises(ValueError, match="must be finite"):
        mod.fused_latent_patchify_reference(x_img, shift=float("inf"))
    with pytest.raises(ValueError, match="dtype torch.float32"):
        mod.fused_latent_patchify_reference(
            x_img, scale=torch.ones((4,), dtype=torch.bfloat16)
        )
    with pytest.raises(ValueError, match="shape \\(4,\\)"):
        mod.fused_latent_patchify_reference(
            x_img, scale=torch.ones((1, 4), dtype=torch.float32)
        )
    with pytest.raises(ValueError, match="contiguous"):
        mod.fused_latent_patchify_reference(
            x_img, scale=torch.ones((8,), dtype=torch.float32)[::2]
        )

    # Read-only scalar/channel aliases (scale is shift, or scale sharing FP32 x storage) are safe.
    x_fp32 = torch.randn((1, 4, 4, 4), dtype=torch.float32)
    shared_vec = x_fp32.view(-1)[:4]
    out_shared = mod.fused_latent_patchify_reference(
        x_fp32, scale=shared_vec, shift=shared_vec
    )
    out_cloned = mod.fused_latent_patchify_reference(
        x_fp32, scale=shared_vec.clone(), shift=shared_vec.clone()
    )
    torch.testing.assert_close(out_shared, out_cloned, atol=0.0, rtol=0.0)

    # Overlap detector: exact, partial slice, mixed-dtype view, and disjoint slices.
    buf = torch.zeros((64,), dtype=torch.float32)
    assert mod._tensors_overlap(buf, buf)
    assert mod._tensors_overlap(buf[:32], buf[16:48])
    assert mod._tensors_overlap(buf[:16], buf[:16].view(torch.bfloat16))
    assert mod._tensors_overlap(buf[:16], buf[15:31].view(torch.bfloat16))
    assert not mod._tensors_overlap(buf[:32], buf[32:])
    assert not mod._tensors_overlap(buf[:0], buf[:16])


def test_is_supported_gating_and_no_ordinal_wrap_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify is_supported() portability on CPU/GPU hosts and no device ordinal wraparound."""
    # 1. Simulated CPU-only / unsupported environment (isolated with monkeypatch.context).
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: False)
        mp.setattr(torch.cuda, "device_count", lambda: 0)
        mp.setattr(mod, "default_is_supported", lambda _dev=None: False)
        for dev in (
            None,
            0,
            "cuda",
            "cuda:0",
            torch.device("cuda"),
            torch.device("cuda", 0),
        ):
            assert mod.is_supported(dev) is False

    # 2. Simulated 2-GPU SM120 host: valid devices delegate; malformed/wrapped ordinals fail closed.
    seen_delegations: list[object] = []

    def fake_default_is_supported(dev=None) -> bool:
        seen_delegations.append(dev)
        return True

    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setattr(torch.cuda, "device_count", lambda: 2)
        mp.setattr(mod, "default_is_supported", fake_default_is_supported)

        for valid_dev in (
            None,
            0,
            1,
            "cuda",
            "cuda:0",
            "cuda:1",
            torch.device("cuda"),
            torch.device("cuda", 0),
            torch.device("cuda", 1),
        ):
            assert mod.is_supported(valid_dev) is True
        assert len(seen_delegations) == 9

        seen_delegations.clear()
        invalid_devices = [
            True,
            False,
            -1,
            2,
            127,
            128,
            255,
            256,
            999,
            "cpu",
            "mps",
            "",
            "cuda:",
            "cuda:00",
            "cuda:01",
            "cuda:-1",
            "cuda:+0",
            "cuda: 0",
            "cuda:0\n",
            "cuda:2",
            "cuda:128",
            "cuda:255",
            "cuda:256",
            "cuda:" + "9" * 1000,
            "CUDA:0",
            "cuda:abc",
            torch.device("cpu"),
            torch.device("cuda:128"),
            1.5,
            object(),
        ]
        for bad_dev in invalid_devices:
            assert mod.is_supported(bad_dev) is False, f"expected False for {bad_dev!r}"
        assert seen_delegations == [], (
            f"invalid device specifiers must not reach default_is_supported: {seen_delegations}"
        )


def test_program_cache_planning_bypass_pod_spec_deferred_init_and_eviction_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify planning() bypass, POD CompileSpec, deferred kernel init, hit recording, and eviction."""
    mod.clear_caches()
    try:
        # 1. Verify POD KernelCompileSpec.from_key -> spec.legacy is False.
        _, spec = mod._build_compile_spec(
            channels=16,
            mode="patchify",
            patch_layout="chw_2x2",
            in_dtype_name="bfloat16",
            out_dtype_name="bfloat16",
            affine_mode="scalar",
            use_pdl=True,
            fast_math=False,
        )
        assert spec.legacy is False
        assert "channels" in spec.json_key

        # 2. Track kernel __init__ calls and compile_cute calls.
        init_calls = 0
        orig_init = mod.FusedLatentPatchifyUnpatchifyKernel.__init__

        def counting_init(self, *args, **kwargs):
            nonlocal init_calls
            init_calls += 1
            orig_init(self, *args, **kwargs)

        p_plan = ProgramKey("cute", "a" * 64, "patchify.plan")
        p_live = ProgramKey("cute", "b" * 64, "patchify.live")
        p_other = ProgramKey("cute", "c" * 64, "patchify.other")
        deferred = DeferredCuTeKernel(p_plan, ("plan", "patchify"))
        live_prog = compile_plan.CompiledCuTeProgram(lambda *_a: None, p_live)
        other_prog = compile_plan.CompiledCuTeProgram(lambda *_a: None, p_other)

        compile_specs_seen: list[object] = []

        def fake_compile_cute(kernel, *args, compile_spec=None, **kwargs):
            compile_specs_seen.append(compile_spec)
            if compile_plan.planning():
                compile_plan.record_program(p_plan)
                return deferred
            if kernel.channels == 16:
                return live_prog
            return other_prog

        monkeypatch.setattr(
            mod.FusedLatentPatchifyUnpatchifyKernel, "__init__", counting_init
        )
        monkeypatch.setattr(mod, "compile_cute", fake_compile_cute)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

        # 3. planning() must bypass _PROGRAM_CACHE (never cache DeferredCuTeKernel).
        with plan_compilations() as planned:
            planned_entry = mod.compile_fused_latent_patchify_unpatchify(
                channels=16,
                mode="patchify",
                in_dtype=torch.bfloat16,
                affine_mode="none",
                device=0,
            )
        assert planned_entry.compiled is deferred
        assert planned == {p_plan}
        assert mod.compiled_cache_size() == 0
        assert program_keys(planned_entry) == (p_plan,)
        assert compile_specs_seen[-1].legacy is False

        # 4. Non-planning call compiles, caches, and defers kernel init on warm hit.
        init_calls = 0
        first = mod.compile_fused_latent_patchify_unpatchify(
            channels=16,
            mode="patchify",
            in_dtype=torch.bfloat16,
            affine_mode="none",
            device=0,
        )
        assert init_calls == 1
        assert mod.compiled_cache_size() == 1
        assert first.compiled is live_prog

        # Warm hit must skip kernel construction AND record/retain program carriers.
        with observe_programs() as observed, retain_compiled_programs() as retained:
            second = mod.compile_fused_latent_patchify_unpatchify(
                channels=16,
                mode="patchify",
                in_dtype=torch.bfloat16,
                affine_mode="none",
                device=0,
            )
        assert second is first
        assert init_calls == 1, "warm cache hit must skip kernel object construction"
        assert observed == {p_live}, "warm cache hit must record program identity"
        assert p_live in set(program_keys(tuple(retained.owners.values())))

        # 5. Registered program cache eviction via program_cache.evict_unretained.
        other = mod.compile_fused_latent_patchify_unpatchify(
            channels=32,
            mode="unpatchify",
            in_dtype=torch.float16,
            affine_mode="channel",
            device=0,
        )
        assert other.compiled is other_prog
        assert mod.compiled_cache_size() == 2

        entries = [
            entry
            for entry in program_cache._MAPPING_CACHES
            if entry[0] is mod._PROGRAM_CACHE
        ]
        assert len(entries) == 1 and entries[0][2] is mod._PROGRAM_CACHE_LOCK

        with monkeypatch.context() as mp:
            mp.setattr(program_cache, "_CACHES", set())
            mp.setattr(program_cache, "_MAPPING_CACHES", entries)
            # p_live is pinned by both keep={p_live} and live `retained`; p_other is evicted.
            assert program_cache.evict_unretained({p_live}) == 1
            assert mod.compiled_cache_size() == 1
            # While `retained` still holds the warm-hit carrier, p_live cannot be evicted.
            assert program_cache.evict_unretained(set()) == 0
            assert mod.compiled_cache_size() == 1
            # Once the retention scope releases its owners, p_live is reclaimed cleanly.
            retained.owners.clear()
            assert program_cache.evict_unretained(set()) == 1
            assert mod.compiled_cache_size() == 0
    finally:
        mod.clear_caches()


def test_alignment_and_mixed_batch_offset_indexing_cpu() -> None:
    """Verify 128-bit/64-bit alignment invariants, bijection, and mixed batch offsets."""
    # Verify exact kernel CTA/thread indexing and alignment rules across target & edge shapes.
    cases = [
        # (B, C, H, W, elem_bytes, layout, img_base, tok_base, expect_all_v4)
        (2, 16, 64, 64, 2, "chw_2x2", 0x1000, 0x2000, True),
        (2, 32, 128, 192, 2, "hwc_2x2", 0x1000, 0x2000, True),
        (1, 64, 64, 64, 4, "chw_2x2", 0x1000, 0x2000, True),
        (4, 16, 30, 46, 2, "chw_2x2", 0x1000, 0x2000, False),  # odd H_p=15, W_p=23
        (
            4,
            3,
            30,
            46,
            2,
            "chw_2x2",
            0x1000,
            0x2000,
            False,
        ),  # odd batch stride % 16 == 8
        (3, 17, 14, 22, 2, "hwc_2x2", 0x1002, 0x2002, False),  # odd C + 2B unaligned
        (2, 16, 14, 22, 2, "hwc_2x2", 0x1002, 0x2002, False),  # even C + 2B unaligned
        (2, 17, 14, 22, 4, "chw_2x2", 0x1004, 0x2004, False),  # 4B unaligned ptrs
        (
            2,
            16,
            30,
            46,
            2,
            "chw_2x2",
            0x1008,
            0x2008,
            False,
        ),  # 8B aligned ptrs (64-bit)
    ]
    for b_sz, c_sz, h_sz, w_sz, eb, layout, img_base, tok_base, expect_all_v4 in cases:
        hp = h_sz // 2
        wp = w_sz // 2
        np_sz = hp * wp
        total_elems = b_sz * c_sz * h_sz * w_sz
        img_end = img_base + total_elems * eb
        tok_end = tok_base + total_elems * eb

        k = mod.FusedLatentPatchifyUnpatchifyKernel(
            channels=c_sz,
            mode="patchify",
            patch_layout=layout,
            in_dtype=torch.bfloat16 if eb == 2 else torch.float32,
            use_pdl=True,
        )
        num_wp_tiles = (wp + k.tile_wp - 1) // k.tile_wp
        grid_x = b_sz * hp * num_wp_tiles * k.num_c_tiles

        seen_img: set[int] = set()
        seen_tok: set[int] = set()
        v4_img = 0
        non_v4_img = 0
        v4_tok = 0
        v2_tok = 0
        scalar_tok = 0

        for bid in range(grid_x):
            c_tile = bid % k.num_c_tiles
            tmp0 = bid // k.num_c_tiles
            wp_tile = tmp0 % num_wp_tiles
            tmp1 = tmp0 // num_wp_tiles
            ph = tmp1 % hp
            b = tmp1 // hp
            c_base = c_tile * k.tile_c
            pw_base = wp_tile * k.tile_wp
            full_wp_tile = (pw_base + k.tile_wp) <= wp

            # Stage 1: IMG side coverage and alignment.
            for tid in range(k.threads):
                w_group = tid & 3
                r = (tid >> 2) & 1
                c_l = tid >> 3
                c = c_base + c_l
                if c >= c_sz:
                    continue
                row_idx = ((b * c_sz + c) * h_sz + ph * 2 + r) * w_sz
                img_row_addr = img_base + row_idx * eb
                pw_start = pw_base + w_group * 4
                chunk_addr = img_row_addr + pw_start * 2 * eb
                if full_wp_tile and (chunk_addr & 15) == 0:
                    v4_img += 1
                    assert chunk_addr % 16 == 0
                    span = 8 * eb
                    assert img_base <= chunk_addr and chunk_addr + span <= img_end
                    for off in range(8):
                        elem_idx = row_idx + pw_start * 2 + off
                        assert elem_idx not in seen_img
                        seen_img.add(elem_idx)
                else:
                    non_v4_img += 1
                    for p in range(4):
                        pw = pw_base + w_group * 4 + p
                        if pw < wp:
                            pair_addr = img_row_addr + pw * 2 * eb
                            if eb == 4 and (pair_addr & 7) == 0:
                                assert pair_addr % 8 == 0
                            elif eb == 2 and (pair_addr & 3) == 0:
                                assert pair_addr % 4 == 0
                            assert (
                                img_base <= pair_addr and pair_addr + 2 * eb <= img_end
                            )
                            for s in range(2):
                                elem_idx = row_idx + pw * 2 + s
                                assert elem_idx not in seen_img
                                seen_img.add(elem_idx)

            # Stage 2: TOK side coverage and alignment.
            for tid in range(k.threads):
                if layout == "chw_2x2":
                    c_pair = tid & 7
                    pw_l = tid >> 3
                    pw = pw_base + pw_l
                    c0 = c_base + c_pair * 2
                    c1 = c0 + 1
                    if pw >= wp:
                        continue
                    patch_elem = (b * np_sz + ph * wp + pw) * c_sz * 4
                    tok_patch_addr = tok_base + patch_elem * eb
                    dst_addr = tok_patch_addr + c0 * 4 * eb
                    if c1 < c_sz and (dst_addr & 15) == 0:
                        v4_tok += 1
                        assert dst_addr % 16 == 0
                        assert tok_base <= dst_addr and dst_addr + 8 * eb <= tok_end
                        for off in range(8):
                            e = patch_elem + c0 * 4 + off
                            assert e not in seen_tok
                            seen_tok.add(e)
                    else:
                        for dc in range(2):
                            cc = c0 + dc
                            if cc < c_sz:
                                c_dst = tok_patch_addr + cc * 4 * eb
                                if eb == 4 and (c_dst & 15) == 0:
                                    v4_tok += 1
                                    assert c_dst % 16 == 0
                                elif eb == 2 and (c_dst & 7) == 0:
                                    v2_tok += 1
                                    assert c_dst % 8 == 0
                                else:
                                    scalar_tok += 1
                                assert tok_base <= c_dst and c_dst + 4 * eb <= tok_end
                                for off in range(4):
                                    e = patch_elem + cc * 4 + off
                                    assert e not in seen_tok
                                    seen_tok.add(e)
                else:
                    c_half = tid & 1
                    rs = (tid >> 1) & 3
                    pw_l = tid >> 3
                    pw = pw_base + pw_l
                    c0 = c_base + c_half * 8
                    if pw >= wp:
                        continue
                    patch_elem = (b * np_sz + ph * wp + pw) * c_sz * 4
                    dst_elem = patch_elem + rs * c_sz + c0
                    dst_addr = tok_base + dst_elem * eb
                    if (c0 + 8) <= c_sz and (dst_addr & 15) == 0:
                        v4_tok += 1
                        assert dst_addr % 16 == 0
                        assert tok_base <= dst_addr and dst_addr + 8 * eb <= tok_end
                        for off in range(8):
                            e = dst_elem + off
                            assert e not in seen_tok
                            seen_tok.add(e)
                    else:
                        for g in range(2):
                            c_g = c0 + g * 4
                            g_addr = dst_addr + g * 4 * eb
                            if (c_g + 4) <= c_sz and eb == 2 and (g_addr & 7) == 0:
                                v2_tok += 1
                                assert g_addr % 8 == 0
                                assert tok_base <= g_addr and g_addr + 4 * eb <= tok_end
                                for off in range(4):
                                    e = dst_elem + g * 4 + off
                                    assert e not in seen_tok
                                    seen_tok.add(e)
                            elif (c_g + 4) <= c_sz and eb == 4 and (g_addr & 15) == 0:
                                v4_tok += 1
                                assert g_addr % 16 == 0
                                assert tok_base <= g_addr and g_addr + 4 * eb <= tok_end
                                for off in range(4):
                                    e = dst_elem + g * 4 + off
                                    assert e not in seen_tok
                                    seen_tok.add(e)
                            else:
                                for kk in range(4):
                                    if c_g + kk < c_sz:
                                        scalar_tok += 1
                                        e = dst_elem + g * 4 + kk
                                        assert e not in seen_tok
                                        seen_tok.add(e)

        assert len(seen_img) == total_elems
        assert len(seen_tok) == total_elems
        if expect_all_v4:
            assert v4_img > 0 and non_v4_img == 0
            assert v4_tok > 0 and v2_tok == 0 and scalar_tok == 0
        if img_base % 16 in (2, 4):
            assert v4_img == 0
        if tok_base % 16 in (2, 4):
            assert scalar_tok > 0
            if layout == "chw_2x2" or (c_sz * eb) % 16 == 0:
                assert v4_tok == 0 and v2_tok == 0
        if tok_base % 16 == 8 and eb == 2:
            assert v4_tok == 0 and v2_tok > 0 and scalar_tok == 0


def test_pdl_producer_and_consumer_offline_sm120a_ptx_ordering_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Compile producer and consumer offline for sm_120a and verify PTX ordering & variants."""
    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_120a")
    fake_stream = cute.runtime.make_fake_stream()

    def _compile_and_read_ptx(
        name: str, entry: object, args: tuple[object, ...]
    ) -> str:
        dump_dir = tmp_path / name
        dump_dir.mkdir(parents=True, exist_ok=True)
        cute.compile(
            entry,
            *args,
            fake_stream,
            options=f"--gpu-arch=sm_120a --keep-ptx --dump-dir={dump_dir}",
            no_jit_engine=True,
        )
        ptx_files = sorted(dump_dir.glob("*.ptx"))
        assert ptx_files, f"no PTX emitted for {name}"
        return "\n".join(p.read_text(encoding="utf-8") for p in ptx_files)

    # 1. Early-release producer kernel: release < nanosleep < global store.
    prod_ptx = _compile_and_read_ptx(
        "early_release_producer",
        _EarlyReleasePdlProducerKernel(),
        (
            make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
            Int32(256),
        ),
    )
    pos_rel = prod_ptx.find("griddepcontrol.launch_dependents")
    pos_sleep = prod_ptx.find("nanosleep.u32")
    pos_st = prod_ptx.find("st.global.u32")
    assert pos_rel >= 0 and pos_sleep >= 0 and pos_st >= 0
    assert pos_rel < pos_sleep < pos_st, (
        f"expected release ({pos_rel}) < sleep ({pos_sleep}) < store ({pos_st})"
    )

    def _consumer_args(in_dt: torch.dtype, out_dt: torch.dtype) -> tuple[object, ...]:
        in_ct = mod._DTYPE_TO_CUTLASS[in_dt]
        out_ct = mod._DTYPE_TO_CUTLASS[out_dt]
        return (
            make_ptr(
                in_ct,
                16,
                cute.AddressSpace.gmem,
                assumed_align=mod._DTYPE_TO_BYTES[in_dt],
            ),
            make_ptr(
                out_ct,
                16,
                cute.AddressSpace.gmem,
                assumed_align=mod._DTYPE_TO_BYTES[out_dt],
            ),
            make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            Float32(1.0),
            Float32(0.0),
            Int32(0),
            Int32(0),
            Int32(1),
            Int32(1),
            Int32(1),
        )

    # 2. Consumer PDL=True passthrough: wait < loads & stores < bar.sync < launch_dependents,
    #    vectorized 128-bit/64-bit + scalar fallback lowered, zero float affine ops.
    ptx_pdl_on = _compile_and_read_ptx(
        "patchify_bf16_pdl_on",
        mod.FusedLatentPatchifyUnpatchifyKernel(
            channels=16,
            mode="patchify",
            patch_layout="chw_2x2",
            in_dtype=torch.bfloat16,
            affine_mode="none",
            use_pdl=True,
            fast_math=False,
        ),
        _consumer_args(torch.bfloat16, torch.bfloat16),
    )
    pos_wait = ptx_pdl_on.find("griddepcontrol.wait")
    pos_ld = ptx_pdl_on.find("ld.global.")
    pos_st_last = ptx_pdl_on.rfind("st.global.")
    pos_bar_last = ptx_pdl_on.rfind("bar.sync")
    pos_launch_dep = ptx_pdl_on.find("griddepcontrol.launch_dependents")
    assert pos_wait >= 0 and pos_ld >= 0 and pos_st_last >= 0
    assert pos_wait < pos_ld
    assert pos_st_last < pos_bar_last < pos_launch_dep
    assert "ld.global.v4.u32" in ptx_pdl_on
    assert "st.global.v4.u32" in ptx_pdl_on
    assert "st.global.v2.u32" in ptx_pdl_on
    assert "st.global.u16" in ptx_pdl_on
    assert "mul.rn.f32" not in ptx_pdl_on and "fma.rn.f32" not in ptx_pdl_on

    # 3. Consumer PDL=False + fast_math=False vs fast_math=True on channel affine unpatchify.
    ptx_exact = _compile_and_read_ptx(
        "unpatchify_fp16_pdl_off_exact",
        mod.FusedLatentPatchifyUnpatchifyKernel(
            channels=17,
            mode="unpatchify",
            patch_layout="hwc_2x2",
            in_dtype=torch.float16,
            out_dtype=torch.float32,
            affine_mode="channel",
            use_pdl=False,
            fast_math=False,
        ),
        _consumer_args(torch.float16, torch.float32),
    )
    assert "griddepcontrol.wait" not in ptx_exact
    assert "griddepcontrol.launch_dependents" not in ptx_exact
    assert "mul.rn.f32" in ptx_exact and "add.rn.f32" in ptx_exact

    ptx_fast = _compile_and_read_ptx(
        "unpatchify_bf16_pdl_on_fastmath",
        mod.FusedLatentPatchifyUnpatchifyKernel(
            channels=32,
            mode="unpatchify",
            patch_layout="chw_2x2",
            in_dtype=torch.bfloat16,
            out_dtype=torch.bfloat16,
            affine_mode="scalar",
            use_pdl=True,
            fast_math=True,
        ),
        _consumer_args(torch.bfloat16, torch.bfloat16),
    )
    assert "fma.rn.f32" in ptx_fast


def test_benchmark_dry_run_no_gpu_queries_and_json_out_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify --dry-run executes zero GPU helper queries and supports nested --json-out."""

    def _forbid(*_args, **_kwargs):
        raise AssertionError("GPU query helper must not be called during --dry-run")

    monkeypatch.setattr(torch.cuda, "current_device", _forbid)
    monkeypatch.setattr(torch.cuda, "get_device_properties", _forbid)
    monkeypatch.setattr(bench_common, "get_hardware_info", _forbid)

    warm_json = tmp_path / "absent_parent" / "warm" / "dry_warm.json"
    cold_json = tmp_path / "absent_parent" / "cold" / "dry_cold.json"
    bench.main(["--dry-run", "--json-out", str(warm_json)])
    bench.main(["--dry-run", "--cold-l2", "--json-out", str(cold_json)])

    warm_data = json.loads(warm_json.read_text(encoding="utf-8"))
    cold_data = json.loads(cold_json.read_text(encoding="utf-8"))
    assert warm_data["dry_run"] is True
    assert warm_data["fast_math"] is False
    assert warm_data["cold_l2"] is False
    assert warm_data["l2_flush_bytes"] == 0
    assert len(warm_data["cases"]) == len(bench.DEFAULT_CASES)
    assert all(c["status"] == "dry_run_ok" for c in warm_data["cases"])

    assert cold_data["dry_run"] is True
    assert cold_data["fast_math"] is False
    assert cold_data["cold_l2"] is True
    assert cold_data["l2_flush_bytes"] > 0


# =============================================================================
# SM120 GPU Parity, Alignment, Cache-Reuse, & Early-Release PDL Tests
# =============================================================================


@torch.inference_mode()
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("patch_layout", ["chw_2x2", "hwc_2x2"])
@pytest.mark.parametrize("use_pdl", [True, False])
def test_gpu_patchify_unpatchify_parity_and_cache_reuse(
    dtype: torch.dtype, patch_layout: str, use_pdl: bool
) -> None:
    """Verify GPU numerical parity across target shapes and cache size == 1 across varying (B, H, W)."""
    device = _require_sm120()
    mod.clear_caches()
    gen = torch.Generator(device="cpu").manual_seed(404)

    # Dynamic (B, H, W) reuse check for fixed (C=16, mode, layout, dtype, affine_mode).
    shapes_c16 = [
        (1, 16, 64, 64),
        (2, 16, 128, 128),
        (1, 16, 128, 192),
        (1, 16, 192, 128),
        (4, 16, 64, 64),
        (1, 16, 30, 46),
    ]
    for b, c, h, w in shapes_c16:
        x_img = torch.randn((b, c, h, w), generator=gen, dtype=torch.float32).to(
            device=device, dtype=dtype
        )
        p_out = mod.fused_latent_patchify(
            x_img, patch_layout=patch_layout, use_pdl=use_pdl, fast_math=False
        )
        p_ref = mod.fused_latent_patchify_reference(x_img, patch_layout=patch_layout)
        torch.cuda.synchronize(device)
        assert torch.equal(p_out, p_ref)
    assert mod.compiled_cache_size() == 1, (
        "cache size must remain 1 across varying (B, H, W)"
    )

    # Scalar + per-channel affine, fast_math=False and fast_math=True, C in {16, 32, 64, 17}.
    for fast_math in (False, True):
        for b, c, h, w in (
            (2, 16, 128, 192),
            (1, 32, 256, 256),
            (1, 64, 64, 64),
            (3, 17, 30, 46),
        ):
            x_img = torch.randn((b, c, h, w), generator=gen, dtype=torch.float32).to(
                device=device, dtype=dtype
            )
            scale_c = (
                torch.randn((c,), generator=gen, dtype=torch.float32) * 0.3 + 1.25
            ).to(device=device)
            shift_c = (torch.randn((c,), generator=gen, dtype=torch.float32) * 0.2).to(
                device=device
            )

            for sc, sh in (
                (1.0 / 0.3611, 0.1159),
                (scale_c, shift_c),
                (scale_c, None),
                (None, shift_c),
            ):
                p_gpu = mod.fused_latent_patchify(
                    x_img,
                    scale=sc,
                    shift=sh,
                    patch_layout=patch_layout,
                    use_pdl=use_pdl,
                    fast_math=fast_math,
                )
                p_ref = mod.fused_latent_patchify_reference(
                    x_img, scale=sc, shift=sh, patch_layout=patch_layout
                )
                u_gpu = mod.fused_latent_unpatchify(
                    p_gpu,
                    height=h,
                    width=w,
                    scale=sc,
                    shift=sh,
                    patch_layout=patch_layout,
                    use_pdl=use_pdl,
                    fast_math=fast_math,
                )
                u_ref = mod.fused_latent_unpatchify_reference(
                    p_gpu,
                    height=h,
                    width=w,
                    scale=sc,
                    shift=sh,
                    patch_layout=patch_layout,
                )
                torch.cuda.synchronize(device)
                atol = (
                    0.0
                    if not fast_math
                    else (1e-2 if dtype == torch.bfloat16 else 1e-3)
                )
                rtol = (
                    0.0
                    if not fast_math
                    else (1e-2 if dtype == torch.bfloat16 else 1e-3)
                )
                torch.testing.assert_close(p_gpu, p_ref, atol=atol, rtol=rtol)
                torch.testing.assert_close(u_gpu, u_ref, atol=atol, rtol=rtol)


@torch.inference_mode()
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("patch_layout", ["chw_2x2", "hwc_2x2"])
def test_gpu_raw_bit_passthrough_and_exact_inverse(
    dtype: torch.dtype, patch_layout: str
) -> None:
    """Verify bitwise-exact passthrough on raw IEEE bit payloads and non-square odd shapes."""
    device = _require_sm120()
    u_dt = _raw_uint_dtype(dtype)
    for shape in ((2, 16, 30, 46), (3, 17, 14, 22), (2, 3, 6, 10)):
        b, c, h, w = shape
        x = _make_raw_bit_payload_tensor(shape, dtype, seed=909 + c + h).to(device)
        p = mod.fused_latent_patchify(x, patch_layout=patch_layout)
        u = mod.fused_latent_unpatchify(p, height=h, width=w, patch_layout=patch_layout)
        p_ref = mod.fused_latent_patchify_reference(x, patch_layout=patch_layout)
        torch.cuda.synchronize(device)
        assert torch.equal(p.view(u_dt), p_ref.view(u_dt))
        assert torch.equal(u.view(u_dt), x.view(u_dt))


@torch.inference_mode()
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("patch_layout", ["chw_2x2", "hwc_2x2"])
def test_gpu_unaligned_and_odd_tail_paths(
    dtype: torch.dtype, patch_layout: str
) -> None:
    """Explicitly exercise non-16B-aligned (and 8B-aligned) contiguous slices and odd tails."""
    device = _require_sm120()
    gen = torch.Generator(device="cpu").manual_seed(555)
    b, c, h, w = 2, 17, 30, 46
    numel = b * c * h * w
    hp, wp = h // 2, w // 2

    # Offset by 1 element -> guaranteed non-16B aligned (2B for BF16/FP16, 4B for FP32).
    raw_img = torch.randn((numel + 5,), generator=gen, dtype=torch.float32).to(
        device=device, dtype=dtype
    )
    x_unaligned = raw_img[1 : 1 + numel].view(b, c, h, w)
    assert x_unaligned.is_contiguous()
    assert x_unaligned.data_ptr() % 16 != 0

    raw_out = torch.empty((numel + 5,), dtype=dtype, device=device)
    out_unaligned = raw_out[1 : 1 + numel].view(b, hp * wp, c * 4)
    assert out_unaligned.is_contiguous()
    assert out_unaligned.data_ptr() % 16 != 0

    raw_scale = torch.randn((c + 3,), generator=gen, dtype=torch.float32).to(device)
    scale_unaligned = raw_scale[1 : 1 + c]
    assert scale_unaligned.is_contiguous()
    assert scale_unaligned.data_ptr() % 16 != 0

    # Also test read-only alias scale is shift on unaligned pointers.
    mod.fused_latent_patchify(
        x_unaligned,
        out=out_unaligned,
        scale=scale_unaligned,
        shift=scale_unaligned,
        patch_layout=patch_layout,
    )
    ref_p = mod.fused_latent_patchify_reference(
        x_unaligned,
        scale=scale_unaligned,
        shift=scale_unaligned,
        patch_layout=patch_layout,
    )
    torch.cuda.synchronize(device)
    torch.testing.assert_close(out_unaligned, ref_p, atol=0.0, rtol=0.0)

    # Unpatchify with unaligned input + unaligned output (and 8B-aligned slice for BF16/FP16).
    raw_u_out = torch.empty((numel + 5,), dtype=dtype, device=device)
    u_out_unaligned = raw_u_out[1 : 1 + numel].view(b, c, h, w)
    assert u_out_unaligned.is_contiguous()
    assert u_out_unaligned.data_ptr() % 16 != 0

    mod.fused_latent_unpatchify(
        out_unaligned,
        height=h,
        width=w,
        out=u_out_unaligned,
        scale=scale_unaligned,
        shift=None,
        patch_layout=patch_layout,
    )
    ref_u = mod.fused_latent_unpatchify_reference(
        out_unaligned,
        height=h,
        width=w,
        scale=scale_unaligned,
        shift=None,
        patch_layout=patch_layout,
    )
    torch.cuda.synchronize(device)
    torch.testing.assert_close(u_out_unaligned, ref_u, atol=0.0, rtol=0.0)

    # Explicitly exercise 8-byte (64-bit) alignment path (ptr % 16 == 8) for 16-bit dtypes.
    if dtype in (torch.bfloat16, torch.float16):
        x_8b = raw_img[4 : 4 + numel].view(b, c, h, w)
        out_8b = raw_out[4 : 4 + numel].view(b, hp * wp, c * 4)
        assert (
            x_8b.is_contiguous()
            and x_8b.data_ptr() % 8 == 0
            and x_8b.data_ptr() % 16 != 0
        )
        assert (
            out_8b.is_contiguous()
            and out_8b.data_ptr() % 8 == 0
            and out_8b.data_ptr() % 16 != 0
        )
        mod.fused_latent_patchify(x_8b, out=out_8b, patch_layout=patch_layout)
        ref_8b = mod.fused_latent_patchify_reference(x_8b, patch_layout=patch_layout)
        torch.cuda.synchronize(device)
        assert torch.equal(out_8b.view(torch.uint16), ref_8b.view(torch.uint16))


@torch.inference_mode()
def test_gpu_pdl_early_release_producer_chain() -> None:
    """Early-releasing PDL producer -> patchify/unpatchify consumer (eager + 3 graph replays)."""
    device = _require_sm120()
    b, c, h, w = 2, 16, 30, 46
    hp, wp = h // 2, w // 2
    numel = b * c * h * w
    num_words = numel // 2  # BF16 = 2 bytes -> 2 elems per u32 word.

    prod_kernel = _EarlyReleasePdlProducerKernel()
    compiled_prod = cute.compile(
        prod_kernel,
        make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
        Int32(num_words),
        current_cuda_stream(),
    )

    for mode in ("patchify", "unpatchify"):
        in_shape = (b, c, h, w) if mode == "patchify" else (b, hp * wp, c * 4)
        out_shape = (b, hp * wp, c * 4) if mode == "patchify" else (b, c, h, w)

        src = torch.empty(in_shape, dtype=torch.bfloat16, device=device)
        dst = torch.empty(in_shape, dtype=torch.bfloat16, device=device)
        out = torch.empty(out_shape, dtype=torch.bfloat16, device=device)
        scale_c = torch.linspace(0.75, 1.5, c, dtype=torch.float32, device=device)
        shift_c = torch.linspace(-0.2, 0.2, c, dtype=torch.float32, device=device)

        mod.compile_fused_latent_patchify_unpatchify(
            channels=c,
            mode=mode,
            patch_layout="chw_2x2",
            in_dtype=torch.bfloat16,
            out_dtype=torch.bfloat16,
            affine_mode="channel",
            use_pdl=True,
            fast_math=False,
            device=device,
        )

        def _launch_chain(_mode=mode) -> None:
            compiled_prod(
                make_ptr(
                    Uint32, dst.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                make_ptr(
                    Uint32, src.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                Int32(num_words),
                current_cuda_stream(),
            )
            if _mode == "patchify":
                mod.fused_latent_patchify(
                    dst, out=out, scale=scale_c, shift=shift_c, use_pdl=True
                )
            else:
                mod.fused_latent_unpatchify(
                    dst,
                    height=h,
                    width=w,
                    out=out,
                    scale=scale_c,
                    shift=shift_c,
                    use_pdl=True,
                )

        def _expected(_src=src, _mode=mode) -> torch.Tensor:
            if _mode == "patchify":
                return mod.fused_latent_patchify_reference(
                    _src, scale=scale_c, shift=shift_c
                )
            return mod.fused_latent_unpatchify_reference(
                _src, height=h, width=w, scale=scale_c, shift=shift_c
            )

        # 1. Eager launch: poison dst so any read before producer store fails immediately.
        src.normal_(0.0, 1.0)
        dst.fill_(float("nan"))
        out.fill_(float("nan"))
        _launch_chain()
        torch.cuda.synchronize(device)
        torch.testing.assert_close(out, _expected(), atol=0.0, rtol=0.0)

        # 2. Capture & 3 CUDA-graph replays on a side stream with strict stream ordering.
        side_stream = torch.cuda.Stream(device=device)
        side_stream.wait_stream(torch.cuda.current_stream(device))
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph, stream=side_stream):
                _launch_chain()
            for step in range(3):
                gen = torch.Generator(device="cpu").manual_seed(8000 + step)
                fresh = torch.randn(in_shape, generator=gen, dtype=torch.float32).to(
                    device=device, dtype=torch.bfloat16
                )
                src.copy_(fresh)
                dst.fill_(float("nan"))
                out.fill_(float("nan"))
                side_stream.wait_stream(torch.cuda.current_stream(device))
                with torch.cuda.stream(side_stream):
                    graph.replay()
                side_stream.synchronize()
                torch.testing.assert_close(out, _expected(), atol=0.0, rtol=0.0)
        finally:
            graph.reset()


@torch.inference_mode()
def test_gpu_alias_rejection_and_empty_tensors() -> None:
    """Verify GPU launchers reject write overlaps, allow read-only aliases, and handle B=0."""
    device = _require_sm120()
    buf = torch.randn((1, 16, 8, 8), dtype=torch.float32, device=device)

    with pytest.raises(ValueError, match="must not alias or overlap"):
        mod.fused_latent_patchify(buf, out=buf.view(1, 16, 64))
    x_sub = buf.reshape(-1)[:512].view(1, 8, 8, 8)
    out_mixed_overlap = buf.view(torch.bfloat16).reshape(-1)[:512].view(1, 16, 32)
    assert x_sub.is_contiguous() and out_mixed_overlap.is_contiguous()
    with pytest.raises(ValueError, match="must not alias or overlap"):
        mod.fused_latent_patchify(x_sub, out=out_mixed_overlap)
    out_partial_overlap = buf.reshape(-1)[256:768].view(1, 16, 32)
    with pytest.raises(ValueError, match="must not alias or overlap"):
        mod.fused_latent_patchify(x_sub, out=out_partial_overlap)
    with pytest.raises(ValueError, match="must not alias or overlap"):
        mod.fused_latent_patchify(
            x_sub,
            out=buf.reshape(-1)[512:].view(1, 16, 32),
            scale=buf.reshape(-1)[512:520],
        )

    # Read-only alias (scale is shift) works cleanly.
    scale = torch.ones((16,), dtype=torch.float32, device=device) * 0.5
    out = mod.fused_latent_patchify(buf, scale=scale, shift=scale)
    ref = mod.fused_latent_patchify_reference(buf, scale=scale, shift=scale)
    torch.cuda.synchronize(device)
    torch.testing.assert_close(out, ref, atol=0.0, rtol=0.0)

    # Empty batch B=0 returns cleanly shaped empty tensor without launching.
    empty_img = torch.empty((0, 16, 8, 8), dtype=torch.bfloat16, device=device)
    empty_tok = mod.fused_latent_patchify(empty_img)
    assert empty_tok.shape == (0, 16, 64) and empty_tok.dtype == torch.bfloat16
    empty_back = mod.fused_latent_unpatchify(empty_tok, height=8, width=8)
    assert empty_back.shape == (0, 16, 8, 8) and empty_back.dtype == torch.bfloat16
