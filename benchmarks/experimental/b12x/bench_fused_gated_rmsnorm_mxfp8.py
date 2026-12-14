"""Cold-L2 SM120 CUDA-Graph A/B benchmark for FusedGatedRmsNormMxfp8Kernel.

Compares single-launch FusedGatedRmsNormMxfp8Kernel (FP64 per-head/per-group
RMSNorm + SiLU/Sigmoid gate + inline block-32 MXFP8 E4M3/UE8M0 128x4 swizzled
quantization + SM120 PDL, defaulting to fast_math=False to match library
default) against a realistic 2-kernel unfused baseline:
  1. Fused gated-RMSNorm kernel producing BF16 into ``normed_buf``:
     - For D=128 ``norm_before_gate=True`` (GDN/KDA shapes): b12x's in-repo
       ``b12x.sequence.gdn_decode._kernels._gated_rmsnorm_kernel`` (1 launch).
     - For D=512 ``norm_before_gate=False`` (Nemotron Mamba-2): a 1-launch
       Triton fused gate-before-RMSNorm kernel.
  2. ``b12x._lib.quant.mxfp8_rows.quantize_mxfp8_rows_cute`` (1 launch).

Each shape compiles a single capacity bundle (``max_m=max(ms)``) and reuses it
across all ``M`` via dynamic ``grid_x``. Both paths operate on the exact same
``M`` rows (``quantize_mxfp8_rows_cute`` requires no 128-row input padding).
"""

from __future__ import annotations

import argparse
import math
import statistics
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from b12x._lib.intrinsics.math import align_up
from b12x.quantization.mxfp8._fused_gated_rmsnorm_mxfp8 import (
    compile_fused_gated_rmsnorm_mxfp8,
    fused_gated_rmsnorm_mxfp8_scale_shape,
    fused_gated_rmsnorm_mxfp8_supported,
    is_supported,
    launch_fused_gated_rmsnorm_mxfp8,
)


@dataclass(frozen=True)
class BenchShape:
    name: str
    num_heads: int
    head_dim: int
    gate_activation: str
    norm_before_gate: bool


DEFAULT_SHAPES: tuple[BenchShape, ...] = (
    BenchShape("qwen38-gdn-h32-d128", 32, 128, "silu", True),
    BenchShape("qwen4-gdn-h48-d128", 48, 128, "silu", True),
    BenchShape("kimi3-kda-h64-d128", 64, 128, "sigmoid", True),
    BenchShape("nemotron-mamba-g8-d512", 8, 512, "silu", False),
)


def _dequant_swizzled_mxfp8(
    q_e4m3: torch.Tensor, scale_swizzled: torch.Tensor, *, m: int, total_k: int
) -> torch.Tensor:
    groups_k = total_k // 32
    k_tiles = (groups_k + 3) // 4
    rows_pad = align_up(m, 128)
    vals = q_e4m3.float().reshape(m, groups_k, 32)
    sf_bytes = scale_swizzled.view(torch.uint8).reshape(
        rows_pad // 128, k_tiles, 32, 4, 4
    )
    sf_lin = sf_bytes.permute(0, 3, 2, 1, 4).reshape(rows_pad, k_tiles * 4)[
        :m, :groups_k
    ]
    scales = torch.ldexp(
        torch.ones_like(sf_lin, dtype=torch.float32), sf_lin.to(torch.int32) - 127
    )
    return (vals * scales.unsqueeze(-1)).reshape(m, total_k)


def _build_triton_gate_before_rmsnorm():
    """Return a 1-launch Triton fused gate-before-RMSNorm kernel for D=512."""
    import triton
    import triton.language as tl

    @triton.jit
    def _gate_before_rmsnorm_kernel(
        hidden_ptr,
        gate_ptr,
        weight_ptr,
        out_ptr,
        eps,
        NUM_HEADS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        SIGMOID_GATE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cols = tl.arange(0, HEAD_DIM)
        row_off = pid.to(tl.int64) * HEAD_DIM + cols.to(tl.int64)
        h = tl.load(hidden_ptr + row_off).to(tl.float32)
        g = tl.load(gate_ptr + row_off).to(tl.float32)
        gate = tl.sigmoid(g)
        if not SIGMOID_GATE:
            gate = gate * g
        gated = h * gate
        var = tl.sum(gated * gated, axis=0) / HEAD_DIM
        normed = gated * tl.rsqrt(var + eps)
        w = tl.load(weight_ptr + cols).to(tl.float32)
        tl.store(out_ptr + row_off, (normed * w).to(tl.bfloat16))

    return _gate_before_rmsnorm_kernel


def _make_2k_norm_launcher(
    shape: BenchShape,
    *,
    m: int,
    hidden: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    normed_m: torch.Tensor,
    num_tokens_t: torch.Tensor,
    eps: float,
    gate_before_kernel,
):
    """Build a 1-launch fused gated-RMSNorm baseline launcher for ``shape``."""
    nh, hd = shape.num_heads, shape.head_dim
    is_sigmoid = shape.gate_activation == "sigmoid"

    if shape.norm_before_gate and hd == 128:
        from b12x.sequence.gdn_decode._kernels import _gated_rmsnorm_kernel

        stride_tok = nh * hd
        stride_hd = hd
        grid = (m * nh,)

        def _launch_b12x_gdn_norm() -> None:
            _gated_rmsnorm_kernel[grid](
                normed_m,
                gate,
                weight,
                num_tokens_t,
                eps,
                m,
                stride_tok,
                stride_hd,
                stride_tok,
                stride_hd,
                VALUE_HEADS=nh,
                VALUE_HEAD_DIM=hd,
                SIGMOID_GATE=is_sigmoid,
                NORM_WEIGHT_FP32=False,
                KDA_NORM_FP32=True,
                num_warps=4,
            )

        return "b12x-gdn-triton", True, _launch_b12x_gdn_norm

    grid = (m * nh,)

    def _launch_triton_gate_before() -> None:
        gate_before_kernel[grid](
            hidden,
            gate,
            weight,
            normed_m,
            eps,
            NUM_HEADS=nh,
            HEAD_DIM=hd,
            SIGMOID_GATE=is_sigmoid,
            num_warps=4,
        )

    return "triton-1launch", False, _launch_triton_gate_before


def _time_interleaved_after_sweep(
    g_base: torch.cuda.CUDAGraph,
    g_fused: torch.cuda.CUDAGraph,
    sweep_buf: torch.Tensor,
    *,
    prep_base,
    warmup: int,
    iters: int,
    stream: torch.cuda.Stream,
) -> tuple[float, float]:
    """Return median latency in microseconds after buffer zero-fill sweep."""
    base_times: list[float] = []
    fused_times: list[float] = []
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            if prep_base is not None:
                prep_base()
            sweep_buf.zero_()
            g_base.replay()
            sweep_buf.zero_()
            g_fused.replay()
        stream.synchronize()

        for i in range(iters):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e2 = torch.cuda.Event(enable_timing=True)
            e3 = torch.cuda.Event(enable_timing=True)
            if (i & 1) == 0:
                if prep_base is not None:
                    prep_base()
                sweep_buf.zero_()
                e0.record(stream)
                g_base.replay()
                e1.record(stream)
                sweep_buf.zero_()
                e2.record(stream)
                g_fused.replay()
                e3.record(stream)
            else:
                sweep_buf.zero_()
                e2.record(stream)
                g_fused.replay()
                e3.record(stream)
                if prep_base is not None:
                    prep_base()
                sweep_buf.zero_()
                e0.record(stream)
                g_base.replay()
                e1.record(stream)
            stream.synchronize()
            base_times.append(e0.elapsed_time(e1) * 1000.0)
            fused_times.append(e2.elapsed_time(e3) * 1000.0)

    return float(statistics.median(base_times)), float(statistics.median(fused_times))


def _classify_regime(m: int, rows_pad: int, total_k: int) -> str:
    base = "no-padding" if m == rows_pad else "pad128"
    if (total_k // 32) % 4 != 0:
        return f"{base}+padK"
    return base


def run_benchmark(
    *,
    shapes: tuple[BenchShape, ...],
    ms: tuple[int, ...],
    warmup: int,
    iters: int,
    l2_flush_mib: int,
    emit_normed: bool,
    fast_math: bool,
    use_pdl: bool,
    dry_run: bool,
) -> None:
    if dry_run:
        print("DRY-RUN contract check (CPU):")
        for shape in shapes:
            nh, hd = shape.num_heads, shape.head_dim
            total_k = nh * hd
            for m in ms:
                ok = fused_gated_rmsnorm_mxfp8_supported(
                    m=m,
                    num_heads=nh,
                    head_dim=hd,
                    gate_activation=shape.gate_activation,
                    scale_layout="swizzled_128x4",
                )
                assert ok, f"unsupported {shape} M={m}"
                sf_shape = fused_gated_rmsnorm_mxfp8_scale_shape(
                    m, nh, hd, scale_layout="swizzled_128x4"
                )
                rows_pad = align_up(m, 128)
                regime = _classify_regime(m, rows_pad, total_k)
                print(
                    f"  {shape.name:24s} M={m:4d} x=({m},{nh},{hd}) "
                    f"q=({m},{total_k}) sf={sf_shape} [{regime}] [OK]"
                )
        return

    if not is_supported():
        raise RuntimeError(
            "bench_fused_gated_rmsnorm_mxfp8 requires a Blackwell SM12x GPU "
            "(use --dry-run on CPU)"
        )

    from b12x._lib.quant.mxfp8_rows import quantize_mxfp8_rows_cute

    dev_ord = int(torch.cuda.current_device())
    device = torch.device("cuda", dev_ord)
    stream = torch.cuda.Stream(device=device)
    sweep_buf = torch.empty(
        (l2_flush_mib * 1024 * 1024 // 4,), dtype=torch.int32, device=device
    )
    sweep_buf.zero_()
    gate_before_kernel = _build_triton_gate_before_rmsnorm()

    min_cos = 0.999 if fast_math else 0.9995
    min_sf_match = 0.95 if fast_math else 0.97
    max_rel_l2 = 0.05 if fast_math else 0.02

    print(
        "# Baseline: 2-kernel unfused (b12x _gated_rmsnorm_kernel / 1-launch Triton + b12x quantize_mxfp8_rows_cute) "
        f"vs single-launch FP64 FusedGatedRmsNormMxfp8Kernel (emit_normed={emit_normed}, "
        f"fast_math={fast_math}, use_pdl={use_pdl}, median after {l2_flush_mib} MiB buffer zero-fill sweep)"
    )
    print(
        f"{'shape':24s} {'M':>4s} {'sf_M':>5s} {'norm_base':>15s} {'regime':>11s} "
        f"{'2k_q_us':>10s} {'fused_us':>10s} {'speedup':>8s} "
        f"{'cos':>9s} {'rel_l2':>8s} {'sf_match':>8s}"
    )

    max_bench_m = max(ms)
    for shape in shapes:
        nh, hd = shape.num_heads, shape.head_dim
        total_k = nh * hd
        groups_k = total_k // 32
        k_tiles = (groups_k + 3) // 4

        # Compile ONE capacity bundle per shape and reuse across all M via dynamic grid_x.
        bundle = compile_fused_gated_rmsnorm_mxfp8(
            max_m=max_bench_m,
            num_heads=nh,
            head_dim=hd,
            gate_activation=shape.gate_activation,
            norm_before_gate=shape.norm_before_gate,
            emit_normed=emit_normed,
            scale_layout="swizzled_128x4",
            fast_math=fast_math,
            use_pdl=use_pdl,
            device_ordinal=dev_ord,
        )

        for m in ms:
            rows_pad = align_up(m, 128)
            sf_shape = fused_gated_rmsnorm_mxfp8_scale_shape(m, nh, hd)
            gen = torch.Generator(device=device)
            gen.manual_seed(24680 + m * 19 + total_k)

            hidden = torch.randn(
                (m, nh, hd), dtype=torch.bfloat16, device=device, generator=gen
            )
            gate = torch.randn(
                (m, nh, hd), dtype=torch.bfloat16, device=device, generator=gen
            )
            weight = (
                torch.randn((hd,), dtype=torch.float32, device=device, generator=gen)
                * 0.25
                + 1.0
            ).to(torch.bfloat16)
            num_tokens_t = torch.tensor([m], dtype=torch.int32, device=device)

            normed_buf = torch.empty((m, total_k), dtype=torch.bfloat16, device=device)
            normed_m = normed_buf.view(m, nh, hd)
            normed_fused = (
                torch.empty((m, total_k), dtype=torch.bfloat16, device=device)
                if emit_normed
                else None
            )

            q_base = torch.empty((m, total_k), dtype=torch.float8_e4m3fn, device=device)
            sf_base = torch.full(sf_shape, 0x33, dtype=torch.uint8, device=device)
            q_fused = torch.empty(
                (m, total_k), dtype=torch.float8_e4m3fn, device=device
            )
            sf_fused = torch.full(sf_shape, 0x33, dtype=torch.uint8, device=device)

            norm_label, is_inplace_norm, launch_norm_2k = _make_2k_norm_launcher(
                shape,
                m=m,
                hidden=hidden,
                gate=gate,
                weight=weight,
                normed_m=normed_m,
                num_tokens_t=num_tokens_t,
                eps=1e-6,
                gate_before_kernel=gate_before_kernel,
            )

            stream.wait_stream(torch.cuda.current_stream(device))

            with torch.cuda.stream(stream):
                if is_inplace_norm:
                    normed_m.copy_(hidden)
                launch_norm_2k()
                quantize_mxfp8_rows_cute(normed_buf, q_base, None, sf_base.reshape(-1))
                launch_fused_gated_rmsnorm_mxfp8(
                    hidden,
                    gate,
                    weight,
                    q_fused,
                    sf_fused,
                    normed_out=normed_fused,
                    eps=1e-6,
                    gate_activation=shape.gate_activation,
                    norm_before_gate=shape.norm_before_gate,
                    fast_math=fast_math,
                    use_pdl=use_pdl,
                    compiled=bundle,
                )
            stream.synchronize()

            g_base = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_base, stream=stream):
                launch_norm_2k()
                quantize_mxfp8_rows_cute(normed_buf, q_base, None, sf_base.reshape(-1))

            g_fused = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_fused, stream=stream):
                launch_fused_gated_rmsnorm_mxfp8(
                    hidden,
                    gate,
                    weight,
                    q_fused,
                    sf_fused,
                    normed_out=normed_fused,
                    eps=1e-6,
                    gate_activation=shape.gate_activation,
                    norm_before_gate=shape.norm_before_gate,
                    fast_math=fast_math,
                    use_pdl=use_pdl,
                    compiled=bundle,
                )

            # Mutate inputs after capture and poison payloads with E4M3 NaN (0x7F) and scales with 0x33.
            with torch.cuda.stream(stream):
                hidden.copy_(
                    torch.randn(
                        (m, nh, hd), dtype=torch.bfloat16, device=device, generator=gen
                    )
                )
                gate.copy_(
                    torch.randn(
                        (m, nh, hd), dtype=torch.bfloat16, device=device, generator=gen
                    )
                )
                if is_inplace_norm:
                    normed_m.copy_(hidden)
                q_base.view(torch.uint8).fill_(0x7F)
                sf_base.fill_(0x33)
                q_fused.view(torch.uint8).fill_(0x7F)
                sf_fused.fill_(0x33)
                if normed_fused is not None:
                    normed_fused.fill_(float("nan"))
                g_base.replay()
                g_fused.replay()
            stream.synchronize()

            if normed_fused is not None:
                if not bool(torch.isfinite(normed_fused).all().item()):
                    raise RuntimeError(
                        f"{shape.name}(M={m}): non-finite element in replayed fused normed_out"
                    )
                nf = normed_fused.float()
                nb = normed_buf.float()
                n_cos = float(
                    F.cosine_similarity(nf.reshape(1, -1), nb.reshape(1, -1)).item()
                )
                n_rel = float(torch.linalg.vector_norm(nf - nb).item()) / float(
                    torch.linalg.vector_norm(nb).clamp(min=1e-6).item()
                )
                if not math.isfinite(n_cos) or n_cos < min_cos or n_rel > max_rel_l2:
                    raise RuntimeError(
                        f"{shape.name}(M={m}): normed_out parity failed (cos={n_cos:.6f}, rel_l2={n_rel:.6f})"
                    )
                q_chk = torch.empty_like(q_fused)
                sf_chk = torch.full(sf_shape, 0x22, dtype=torch.uint8, device=device)
                quantize_mxfp8_rows_cute(normed_fused, q_chk, None, sf_chk.reshape(-1))
                torch.cuda.synchronize()
                if not bool(
                    torch.equal(q_fused.view(torch.uint8), q_chk.view(torch.uint8))
                ):
                    raise RuntimeError(
                        f"{shape.name}(M={m}): emit_normed q_out diverged from quantize_mxfp8_rows_cute(normed_out)"
                    )
                sf_chk_lin = (
                    sf_chk.view(torch.uint8)
                    .reshape(rows_pad // 128, k_tiles, 32, 4, 4)
                    .permute(0, 3, 2, 1, 4)
                    .reshape(rows_pad, k_tiles * 4)
                )
                sf_f_lin = (
                    sf_fused.view(torch.uint8)
                    .reshape(rows_pad // 128, k_tiles, 32, 4, 4)
                    .permute(0, 3, 2, 1, 4)
                    .reshape(rows_pad, k_tiles * 4)
                )
                if not bool(
                    torch.equal(sf_f_lin[:m, :groups_k], sf_chk_lin[:m, :groups_k])
                ):
                    raise RuntimeError(
                        f"{shape.name}(M={m}): emit_normed live scales diverged from quantize_mxfp8_rows_cute(normed_out)"
                    )

            dq_fused = _dequant_swizzled_mxfp8(q_fused, sf_fused, m=m, total_k=total_k)
            dq_base = _dequant_swizzled_mxfp8(q_base, sf_base, m=m, total_k=total_k)
            if not bool(torch.isfinite(dq_fused).all().item()):
                raise RuntimeError(
                    f"{shape.name}(M={m}): non-finite element in replayed fused MXFP8 payload"
                )
            if not bool(torch.isfinite(dq_base).all().item()):
                raise RuntimeError(
                    f"{shape.name}(M={m}): non-finite element in replayed baseline MXFP8 payload"
                )
            cos = float(
                F.cosine_similarity(
                    dq_fused.reshape(1, -1), dq_base.reshape(1, -1)
                ).item()
            )
            denom = float(torch.linalg.vector_norm(dq_base).clamp(min=1e-6).item())
            rel_l2 = float(torch.linalg.vector_norm(dq_fused - dq_base).item()) / denom
            if not math.isfinite(cos) or cos < min_cos:
                raise RuntimeError(
                    f"{shape.name}(M={m}): dequantized MXFP8 cosine {cos:.6f} < {min_cos}"
                )
            if not math.isfinite(rel_l2) or rel_l2 > max_rel_l2:
                raise RuntimeError(
                    f"{shape.name}(M={m}): dequantized MXFP8 rel_l2 {rel_l2:.6f} > {max_rel_l2}"
                )

            sf_fused_lin = (
                sf_fused.view(torch.uint8)
                .reshape(rows_pad // 128, k_tiles, 32, 4, 4)
                .permute(0, 3, 2, 1, 4)
                .reshape(rows_pad, k_tiles * 4)
            )
            sf_base_lin = (
                sf_base.view(torch.uint8)
                .reshape(rows_pad // 128, k_tiles, 32, 4, 4)
                .permute(0, 3, 2, 1, 4)
                .reshape(rows_pad, k_tiles * 4)
            )
            sf_match = float(
                (sf_fused_lin[:m, :groups_k] == sf_base_lin[:m, :groups_k])
                .float()
                .mean()
                .item()
            )
            if not math.isfinite(sf_match) or sf_match < min_sf_match:
                raise RuntimeError(
                    f"{shape.name}(M={m}): UE8M0 scale byte match {sf_match:.4f} < {min_sf_match}"
                )
            if m < rows_pad and not bool(torch.all(sf_fused_lin[m:] == 0x7F).item()):
                raise RuntimeError(
                    f"{shape.name}(M={m}): padded scale rows [{m}, {rows_pad}) != 0x7F"
                )
            if groups_k < k_tiles * 4 and not bool(
                torch.all(sf_fused_lin[:m, groups_k:] == 0x7F).item()
            ):
                raise RuntimeError(
                    f"{shape.name}(M={m}): padded K scale columns [{groups_k}, {k_tiles * 4}) != 0x7F"
                )

            def _prep_base() -> None:
                if is_inplace_norm:
                    normed_m.copy_(hidden)

            t_base, t_fused = _time_interleaved_after_sweep(
                g_base,
                g_fused,
                sweep_buf,
                prep_base=_prep_base,
                warmup=warmup,
                iters=iters,
                stream=stream,
            )
            speedup = t_base / t_fused if t_fused > 0 else 0.0
            regime = _classify_regime(m, rows_pad, total_k)
            print(
                f"{shape.name:24s} {m:4d} {rows_pad:5d} {norm_label:>15s} {regime:>11s} "
                f"{t_base:10.2f} {t_fused:10.2f} {speedup:7.3f}x "
                f"{cos:9.6f} {rel_l2:8.5f} {sf_match:8.4f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run", action="store_true", help="CPU contract verification only"
    )
    parser.add_argument("--ms", type=str, default="1,4,16,128,512")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=60)
    parser.add_argument(
        "--l2-flush-mib",
        type=int,
        default=256,
        help="Buffer zero-fill sweep size in MiB before each replay (default 256)",
    )
    parser.add_argument(
        "--emit-normed",
        action="store_true",
        help="Also emit BF16 normed_out from the fused kernel",
    )
    parser.add_argument(
        "--fast-math",
        action="store_true",
        help="Opt into fast_math exp in gate activation (default False matches library default)",
    )
    parser.add_argument("--no-pdl", action="store_true")
    args = parser.parse_args()
    ms = tuple(int(x.strip()) for x in args.ms.split(",") if x.strip())
    run_benchmark(
        shapes=DEFAULT_SHAPES,
        ms=ms,
        warmup=args.warmup,
        iters=args.iters,
        l2_flush_mib=args.l2_flush_mib,
        emit_normed=args.emit_normed,
        fast_math=args.fast_math,
        use_pdl=not args.no_pdl,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
