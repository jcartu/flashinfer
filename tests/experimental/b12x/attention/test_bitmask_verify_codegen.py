"""Offline SM120 work budget for the dual-cache sparse MLA verifier."""

import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8
from cutlass.base_dsl.compiler import CompilerDiagnosticError
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

from b12x.attention._shared.mla.bitmask_verify import BitmaskUnionVerifyMLAKernel


def test_mixed_masks_share_verify_mma_loops(tmp_path):
    # Request-wide masks: a four-token group can use any subset of the keys
    # staged by a warp. Partial groups must not pay a warp barrier per K step.
    kernel = BitmaskUnionVerifyMLAKernel(
        num_heads=16,
        verify_width=8,
        num_splits=4,
        use_dsmem=False,
        has_indexed=True,
        swa_contiguous=False,
        has_swa_mask=True,
        swa_mask_is_u8=True,
        swa_per_group=False,
        idx_mask_is_u8=True,
        idx_per_group=False,
        has_indexed_page_table=True,
        has_attn_sink=True,
        return_lse=True,
        lse_is_natural=True,
        has_live_counts=True,
        swa_page_size=64,
        indexed_page_size=64,
    )

    def tensor(dtype, rank, align=4):
        shape = tuple(cute.sym_int() for _ in range(rank))
        stride = tuple(cute.sym_int() for _ in range(rank - 1)) + (1,)
        return make_fake_tensor(dtype, shape, stride, assumed_align=align)

    def cache():
        return (
            tensor(Uint8, 1, 16),
            tensor(Int32, 2),
            tensor(Uint8, 2, 1),
            tensor(Int32, 1),
        )

    try:
        cute.compile(
            kernel,
            tensor(BFloat16, 3, 16),
            *cache(),
            *cache(),
            tensor(Int32, 2),
            tensor(Float32, 1),
            tensor(Int32, 1),
            tensor(BFloat16, 3, 16),
            tensor(Float32, 2),
            tensor(BFloat16, 4, 16),
            tensor(Float32, 3),
            Float32(0.0625),
            Int64(64 * 528),
            Int64(64 * 288),
            Int32(1024),
            Int32(4096),
            Int32(128),
            Int64(128),
            Int32(4),
            make_fake_stream(),
            options=f"--gpu-arch=sm_120a --keep-ptx --dump-dir={tmp_path}",
            no_jit_engine=True,
        )
    except CompilerDiagnosticError as exc:
        # CPU-only CI bundles cu12 ptxas, which rejects CUDA 13 SM120 FP8 cvt
        # instructions after --keep-ptx has already written the lowered PTX.
        if (
            torch.cuda.is_available()
            or exc.backend != "ptxas"
            or "Unexpected instruction types specified for 'cvt'" not in exc.ptxas_error
            or not list(tmp_path.glob("*.ptx"))
        ):
            raise
    (path,) = tmp_path.glob("*.ptx")
    ptx = path.read_text()
    assert "cp.async.bulk" in ptx and "st.global" in ptx
    # QK: 32 K steps x (1 SWA + 2 indexed). PV: 8 V tiles x 4 queries
    # x (1 SWA + 2 indexed). Count static sites, not executed instructions.
    mma_sites = ptx.count("mma.sync.aligned.m16n8k16")
    warp_barriers = ptx.count("bar.warp.sync")
    assert 0 < mma_sites <= 32 * 3 + 8 * 4 * 3 and warp_barriers < 32, (
        mma_sites,
        warp_barriers,
    )
