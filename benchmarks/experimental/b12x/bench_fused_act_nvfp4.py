"""Cold-L2 SM120 CUDA-Graph A/B benchmark for FusedActNvfp4Kernel.

Compares single-launch FusedActNvfp4Kernel (silu_and_mul / gelu_and_mul /
swigluoai / relu2 with repo-aligned w13_layout="w31" [gate, up] + inline NVFP4
E2M1/UE4M3 128x4 swizzled quantization + PDL, defaulting to fast_math=False to
match the library default) against a realistic 2-kernel unfused baseline:
1-launch Triton BF16 activation writing directly into act_pad[:m] followed by
b12x Bf16ToFp4TmaKernel (zero FP32 intermediate buffers).

Because Bf16ToFp4TmaKernel requires M % 128 == 0, for M < 128 the benchmark
compiles one capacity bundle per shape (exercising dynamic grid_x) and reports
both fused_pad (pure 2-kernel -> 1-kernel fusion at identical rows_pad) and
fused_m (fusion plus 128-row padding elimination), alongside observed cos,
fp4_match, and sf_match parity rates.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from b12x.quantization.nvfp4._fused_act_nvfp4 import (
    GEGLU_CUBIC_COEFF,
    GEGLU_SQRT_2_OVER_PI,
    SWIGLUOAI_DEFAULT_ALPHA,
    SWIGLUOAI_DEFAULT_BETA,
    SWIGLUOAI_DEFAULT_LIMIT,
    compile_fused_act_nvfp4,
    fused_act_nvfp4_input_width,
    fused_act_nvfp4_scale_shape,
    fused_act_nvfp4_supported,
    launch_fused_act_nvfp4,
)
from b12x.quantization.nvfp4._impl import (
    allocate_bf16_to_fp4_tma_outputs,
    compile_bf16_to_fp4_tma,
)


@dataclass(frozen=True)
class BenchShape:
    name: str
    activation: str
    intermediate_size: int


DEFAULT_SHAPES: tuple[BenchShape, ...] = (
    BenchShape("qwen4-silu-i6144", "silu_and_mul", 6144),
    BenchShape("gemma4-gelu-i8192", "gelu_and_mul", 8192),
    BenchShape("minimax-oai-i3072", "swigluoai", 3072),
    BenchShape("nemotron-r2-i4096", "relu2", 4096),
    BenchShape("llama4-silu-i14336", "silu_and_mul", 14336),
)

_ACT_TO_ID = {
    "silu_and_mul": 0,
    "gelu_and_mul": 1,
    "swigluoai": 2,
    "relu2": 3,
}

_FP4_E2M1_LUT = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


@triton.jit
def _unfused_act_bf16_triton_kernel(
    x_ptr,
    out_ptr,
    inter: tl.constexpr,
    ACT_ID: tl.constexpr,
    BLOCK_N: tl.constexpr,
    LIMIT: tl.constexpr,
    ALPHA: tl.constexpr,
    BETA: tl.constexpr,
    GEGLU_K0: tl.constexpr,
    GEGLU_K1: tl.constexpr,
):
    """Single-launch Triton BF16 activation baseline (w31 [gate, up] layout)."""
    row = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1)
    cols = col_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = cols < inter
    cols_i64 = cols.to(tl.int64)
    out_off = row * inter + cols_i64

    if ACT_ID == 3:
        g = tl.load(x_ptr + out_off, mask=mask, other=0.0).to(tl.float32)
        r = tl.maximum(g, 0.0)
        y = r * r
    else:
        in_row = row * (2 * inter)
        g = tl.load(x_ptr + in_row + cols_i64, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(x_ptr + in_row + inter + cols_i64, mask=mask, other=0.0).to(
            tl.float32
        )
        if ACT_ID == 0:
            y = (g * tl.sigmoid(g)) * u
        elif ACT_ID == 1:
            inner = GEGLU_K0 * (g + GEGLU_K1 * g * g * g)
            y = (g * tl.sigmoid(2.0 * inner)) * u
        else:
            gc = tl.minimum(g, LIMIT)
            uc = tl.maximum(tl.minimum(u, LIMIT), -LIMIT)
            y = (gc * tl.sigmoid(ALPHA * gc)) * (uc + BETA)

    tl.store(out_ptr + out_off, y.to(tl.bfloat16), mask=mask)


def _launch_unfused_act_bf16(
    x: torch.Tensor,
    act_out: torch.Tensor,
    *,
    activation: str,
    inter: int,
) -> None:
    """Launch 1-kernel Triton BF16 activation writing into act_out[:m]."""
    m = int(x.shape[0])
    block_n = 1024
    grid = (m, triton.cdiv(inter, block_n))
    _unfused_act_bf16_triton_kernel[grid](
        x,
        act_out,
        inter=inter,
        ACT_ID=_ACT_TO_ID[activation],
        BLOCK_N=block_n,
        LIMIT=SWIGLUOAI_DEFAULT_LIMIT,
        ALPHA=SWIGLUOAI_DEFAULT_ALPHA,
        BETA=SWIGLUOAI_DEFAULT_BETA,
        GEGLU_K0=GEGLU_SQRT_2_OVER_PI,
        GEGLU_K1=GEGLU_CUBIC_COEFF,
        num_warps=8,
    )


def _dequant_swizzled_nvfp4(
    fp4_packed: torch.Tensor, scale_flat: torch.Tensor, *, m: int, inter: int
) -> torch.Tensor:
    device = fp4_packed.device
    lut = torch.tensor(_FP4_E2M1_LUT, dtype=torch.float32, device=device)
    lo = (fp4_packed & 0x0F).to(torch.long)
    hi = ((fp4_packed >> 4) & 0x0F).to(torch.long)
    vals = torch.stack((lut[lo], lut[hi]), dim=-1).reshape(m, inter // 16, 16)
    num_i_groups = inter // 64
    rows_pad = ((m + 127) // 128) * 128
    sf_bytes = scale_flat.view(torch.uint8).reshape(
        rows_pad // 128, num_i_groups, 32, 4, 4
    )
    sf_lin = sf_bytes.permute(0, 3, 2, 1, 4).reshape(rows_pad, inter // 16)[:m]
    scales = sf_lin.contiguous().view(torch.float8_e4m3fn).float()
    return (vals * scales.unsqueeze(-1)).reshape(m, inter)


def _time_interleaved_cold_l2(
    g_base: torch.cuda.CUDAGraph,
    g_cand: torch.cuda.CUDAGraph,
    l2_buf: torch.Tensor,
    *,
    warmup: int,
    iters: int,
    stream: torch.cuda.Stream,
) -> tuple[float, float]:
    base_starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    base_ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    cand_starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    cand_ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]

    with torch.cuda.stream(stream):
        for _ in range(warmup):
            l2_buf.add_(1)
            g_base.replay()
            l2_buf.add_(1)
            g_cand.replay()
        stream.synchronize()

        for i in range(iters):
            if i % 2 == 0:
                l2_buf.add_(1)
                base_starts[i].record(stream)
                g_base.replay()
                base_ends[i].record(stream)

                l2_buf.add_(1)
                cand_starts[i].record(stream)
                g_cand.replay()
                cand_ends[i].record(stream)
            else:
                l2_buf.add_(1)
                cand_starts[i].record(stream)
                g_cand.replay()
                cand_ends[i].record(stream)

                l2_buf.add_(1)
                base_starts[i].record(stream)
                g_base.replay()
                base_ends[i].record(stream)
        stream.synchronize()

    base_us = sorted(
        s.elapsed_time(e) * 1000.0 for s, e in zip(base_starts, base_ends, strict=True)
    )
    cand_us = sorted(
        s.elapsed_time(e) * 1000.0 for s, e in zip(cand_starts, cand_ends, strict=True)
    )
    return base_us[iters // 2], cand_us[iters // 2]


def run_benchmark(
    *,
    shapes: tuple[BenchShape, ...],
    ms: tuple[int, ...],
    warmup: int,
    iters: int,
    l2_flush_mib: int,
    fast_math: bool,
    dry_run: bool,
) -> None:
    if dry_run:
        print(
            f"DRY-RUN contract check (CPU, w13_layout=w31, fast_math={fast_math}, "
            "baseline=2k_triton_act+tma):"
        )
        for shape in shapes:
            inter = shape.intermediate_size
            for m in ms:
                ok = fused_act_nvfp4_supported(
                    m=m,
                    intermediate_size=inter,
                    activation=shape.activation,
                    w13_layout="w31",
                    scale_layout="swizzled_128x4",
                )
                sf_shape = fused_act_nvfp4_scale_shape(
                    m, inter, scale_layout="swizzled_128x4"
                )
                x_w = fused_act_nvfp4_input_width(shape.activation, inter)
                assert ok, f"unsupported {shape} M={m}"
                print(
                    f"  {shape.name:20s} M={m:4d} x=({m},{x_w}) "
                    f"fp4=({m},{inter // 2}) sf={sf_shape} [OK]"
                )
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required (or pass --dry-run)")

    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    l2_mib = getattr(props, "L2_cache_size", 0) // (1024 * 1024)
    eff_flush_mib = max(l2_flush_mib, 2 * max(l2_mib, 128))
    l2_buf = torch.empty(
        (eff_flush_mib * 1024 * 1024 // 4,), dtype=torch.int32, device=device
    )
    l2_buf.random_(0, 1024)
    stream = torch.cuda.Stream(device=device)

    cap_max_m = max(((max(ms) + 127) // 128) * 128, 128)
    print(
        f"Device: {props.name} (L2={l2_mib} MiB) | "
        f"L2 flush: {eff_flush_mib} MiB | warmup={warmup}, iters={iters}, "
        f"fast_math={fast_math}, w13_layout=w31, cap_max_m={cap_max_m}, "
        "baseline=2k_triton_act+tma"
    )
    print(
        f"{'shape':20s} {'M':>4s} {'pad_M':>5s} {'2k_tma_us':>10s} {'fused_pad':>10s} "
        f"{'fused_m':>9s} {'vs_2k_pad':>10s} {'vs_2k_m':>9s} {'cos':>9s} "
        f"{'fp4_m':>7s} {'sf_m':>7s}"
    )

    for shape in shapes:
        inter = shape.intermediate_size
        x_w = fused_act_nvfp4_input_width(shape.activation, inter)
        # Single capacity bundle per shape exercises dynamic runtime grid_x.
        bundle = compile_fused_act_nvfp4(
            max_m=cap_max_m,
            intermediate_size=inter,
            activation=shape.activation,
            w13_layout="w31",
            fast_math=fast_math,
            device_ordinal=device.index,
        )
        for m in ms:
            rows_pad = ((m + 127) // 128) * 128
            with torch.cuda.stream(stream):
                g = torch.Generator(device=device).manual_seed(42 + m + inter)
                x = (
                    torch.randn(
                        (m, x_w), dtype=torch.bfloat16, device=device, generator=g
                    )
                    * 0.8
                ).contiguous()
                gs = torch.tensor([1.5], dtype=torch.float32, device=device)

                # 2-kernel baseline buffers: 1-launch Triton BF16 act -> Bf16ToFp4TmaKernel
                act_pad = torch.zeros(
                    (rows_pad, inter), dtype=torch.bfloat16, device=device
                )
                tma_outs = allocate_bf16_to_fp4_tma_outputs(
                    rows_pad, inter, device=device
                )
                tma_launch = compile_bf16_to_fp4_tma(
                    rows_pad, inter, liveness_strategy="packed"
                )

                # Fused candidate buffers at exact M
                fp4_fused = torch.empty(
                    (m, inter // 2), dtype=torch.uint8, device=device
                )
                sf_fused = torch.empty(
                    fused_act_nvfp4_scale_shape(m, inter),
                    dtype=torch.uint8,
                    device=device,
                )

                # Optional padded fused buffers when M < rows_pad for pure 2k->1k comparison
                x_pad = None
                fp4_pad = None
                sf_pad = None
                if m < rows_pad:
                    x_pad = torch.zeros(
                        (rows_pad, x_w), dtype=torch.bfloat16, device=device
                    )
                    x_pad[:m].copy_(x)
                    fp4_pad = torch.empty(
                        (rows_pad, inter // 2), dtype=torch.uint8, device=device
                    )
                    sf_pad = torch.empty(
                        fused_act_nvfp4_scale_shape(rows_pad, inter),
                        dtype=torch.uint8,
                        device=device,
                    )

                # Warmup before CUDA graph capture
                _launch_unfused_act_bf16(
                    x, act_pad, activation=shape.activation, inter=inter
                )
                tma_launch(act_pad, gs, tma_outs.packed_a_flat, tma_outs.scale_flat)
                launch_fused_act_nvfp4(
                    x=x,
                    fp4_out=fp4_fused,
                    scale_out=sf_fused,
                    activation=shape.activation,
                    w13_layout="w31",
                    global_scale=gs,
                    fast_math=fast_math,
                    compiled=bundle,
                )
                if x_pad is not None and fp4_pad is not None and sf_pad is not None:
                    launch_fused_act_nvfp4(
                        x=x_pad,
                        fp4_out=fp4_pad,
                        scale_out=sf_pad,
                        activation=shape.activation,
                        w13_layout="w31",
                        global_scale=gs,
                        fast_math=fast_math,
                        compiled=bundle,
                    )
            stream.synchronize()

            g_base = torch.cuda.CUDAGraph()
            g_fused = torch.cuda.CUDAGraph()
            g_fused_pad = torch.cuda.CUDAGraph() if m < rows_pad else None
            with torch.cuda.stream(stream):
                with torch.cuda.graph(g_base, stream=stream):
                    _launch_unfused_act_bf16(
                        x, act_pad, activation=shape.activation, inter=inter
                    )
                    tma_launch(act_pad, gs, tma_outs.packed_a_flat, tma_outs.scale_flat)
                with torch.cuda.graph(g_fused, stream=stream):
                    launch_fused_act_nvfp4(
                        x=x,
                        fp4_out=fp4_fused,
                        scale_out=sf_fused,
                        activation=shape.activation,
                        w13_layout="w31",
                        global_scale=gs,
                        fast_math=fast_math,
                        compiled=bundle,
                    )
                if (
                    g_fused_pad is not None
                    and x_pad is not None
                    and fp4_pad is not None
                    and sf_pad is not None
                ):
                    with torch.cuda.graph(g_fused_pad, stream=stream):
                        launch_fused_act_nvfp4(
                            x=x_pad,
                            fp4_out=fp4_pad,
                            scale_out=sf_pad,
                            activation=shape.activation,
                            w13_layout="w31",
                            global_scale=gs,
                            fast_math=fast_math,
                            compiled=bundle,
                        )
                fp4_fused.zero_()
                sf_fused.fill_(0xFF)
                g_base.replay()
                g_fused.replay()
                if g_fused_pad is not None:
                    g_fused_pad.replay()
            stream.synchronize()

            # Fail-closed end-to-end parity verification vs 2-kernel Triton+TMA baseline
            if not torch.isfinite(sf_fused.view(torch.float8_e4m3fn).float()).all():
                raise RuntimeError(f"{shape.name}(M={m}): non-finite scale_out")
            tma_fp4_m = tma_outs.packed_a_storage[0, :m, :]
            gs_val = float(gs.item())
            dq_fused = (
                _dequant_swizzled_nvfp4(fp4_fused, sf_fused, m=m, inter=inter) / gs_val
            )
            dq_base = (
                _dequant_swizzled_nvfp4(
                    tma_fp4_m, tma_outs.scale_storage, m=m, inter=inter
                )
                / gs_val
            )
            cos = float(
                torch.nn.functional.cosine_similarity(
                    dq_fused.reshape(1, -1), dq_base.reshape(1, -1)
                ).item()
            )
            if not math.isfinite(cos) or cos < 0.9995:
                raise RuntimeError(
                    f"{shape.name}(M={m}): dequantized NVFP4 cosine vs 2k TMA baseline {cos:.6f} < 0.9995"
                )
            row_diff = (dq_fused - dq_base).norm(dim=-1)
            row_ref = dq_base.norm(dim=-1).clamp(min=1e-6)
            max_rel_err = float((row_diff / row_ref).max().item())
            if not math.isfinite(max_rel_err) or max_rel_err > 0.06:
                raise RuntimeError(
                    f"{shape.name}(M={m}): per-row activation rel L2 err {max_rel_err:.5f} > 0.06"
                )
            lo_f = fp4_fused & 0x0F
            hi_f = (fp4_fused >> 4) & 0x0F
            fp4_f_canon = torch.where(lo_f == 8, torch.zeros_like(lo_f), lo_f) | (
                torch.where(hi_f == 8, torch.zeros_like(hi_f), hi_f) << 4
            )
            lo_b = tma_fp4_m & 0x0F
            hi_b = (tma_fp4_m >> 4) & 0x0F
            fp4_b_canon = torch.where(lo_b == 8, torch.zeros_like(lo_b), lo_b) | (
                torch.where(hi_b == 8, torch.zeros_like(hi_b), hi_b) << 4
            )
            fp4_match = float((fp4_f_canon == fp4_b_canon).float().mean().item())
            if not math.isfinite(fp4_match) or fp4_match < 0.95:
                raise RuntimeError(
                    f"{shape.name}(M={m}): active-row FP4 byte match vs 2k TMA baseline {fp4_match:.4f} < 0.95"
                )
            num_i_groups = inter // 64
            sf_fused_full = (
                sf_fused.view(torch.uint8)
                .reshape(rows_pad // 128, num_i_groups, 32, 4, 4)
                .permute(0, 3, 2, 1, 4)
                .reshape(rows_pad, inter // 16)
            )
            sf_base_lin = (
                tma_outs.scale_storage.view(torch.uint8)
                .reshape(rows_pad // 128, num_i_groups, 32, 4, 4)
                .permute(0, 3, 2, 1, 4)
                .reshape(rows_pad, inter // 16)[:m]
            )
            sf_match = float((sf_fused_full[:m] == sf_base_lin).float().mean().item())
            if not math.isfinite(sf_match) or sf_match < 0.95:
                raise RuntimeError(
                    f"{shape.name}(M={m}): active-row scale byte match vs 2k TMA baseline {sf_match:.4f} < 0.95"
                )
            if m < rows_pad and int(sf_fused_full[m:].sum().item()) != 0:
                raise RuntimeError(
                    f"{shape.name}(M={m}): non-zero padded scale rows [{m}, {rows_pad})"
                )

            t_base, t_fused_m = _time_interleaved_cold_l2(
                g_base, g_fused, l2_buf, warmup=warmup, iters=iters, stream=stream
            )
            if g_fused_pad is not None:
                t_base_pad, t_fused_pad = _time_interleaved_cold_l2(
                    g_base,
                    g_fused_pad,
                    l2_buf,
                    warmup=warmup,
                    iters=iters,
                    stream=stream,
                )
            else:
                t_base_pad = t_base
                t_fused_pad = t_fused_m

            vs_2k_pad = t_base_pad / t_fused_pad if t_fused_pad > 0 else 0.0
            vs_2k_m = t_base / t_fused_m if t_fused_m > 0 else 0.0
            print(
                f"{shape.name:20s} {m:4d} {rows_pad:5d} {t_base:10.2f} {t_fused_pad:10.2f} "
                f"{t_fused_m:9.2f} {vs_2k_pad:9.3f}x {vs_2k_m:8.3f}x {cos:9.6f} "
                f"{fp4_match:7.4f} {sf_match:7.4f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run", action="store_true", help="CPU contract verification only"
    )
    parser.add_argument(
        "--ms", type=str, default="1,4,16,128,512", help="Comma-separated batch sizes"
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=60)
    parser.add_argument("--l2-flush-mib", type=int, default=256)
    parser.add_argument(
        "--fast-math",
        action="store_true",
        help="Opt into fast_math NVFP4 quantization (default False matches library default)",
    )
    args = parser.parse_args()
    ms = tuple(int(x.strip()) for x in args.ms.split(",") if x.strip())
    run_benchmark(
        shapes=DEFAULT_SHAPES,
        ms=ms,
        warmup=args.warmup,
        iters=args.iters,
        l2_flush_mib=args.l2_flush_mib,
        fast_math=args.fast_math,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
