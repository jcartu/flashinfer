# `b12x` Paged NVFP4 (`nvfp4_4o6k` / `nvfp4_4o6kv`) KV Cache Layout Contract (SM120 / SM121)

This note specifies the physical storage layout, element quantization contract,
and kernel access invariants for `b12x`'s `nvfp4_4o6k` and `nvfp4_4o6kv` paged
KV formats across `b12x.attention.paged_kv_write`, `b12x.attention.paged_decode`,
and `b12x.attention.paged_nvfp4`, and records how they intentionally differ from
the SM100/SM103 MSA paged NVFP4 layout
([`nvfp4_msa_paged_kv_layout.md`](./nvfp4_msa_paged_kv_layout.md)) and upstream
`NVFP44Over6Config`.

## 1. Supported geometry

| Symbol | Value | Meaning |
|---|---|---|
| `(Dqk, Dvo)` | `(128, 128)`, `(256, 256)`, `(512, 256)`, `(512, 512)`; also `(192, 128)` for `paged_decode` | attention head dims (`paged_kv_write` supports any multiple of 16 for `nvfp4_4o6k` and `nvfp4_4o6kv`) |
| `P` | `64` or `128` | tokens per page (`page_size`) |
| `G` | `16` | contiguous head-dim channels per E4M3 block scale |
| `DATA_DIM` | `D // 2` (`64`, `96`, `128`, or `256`) | packed E2M1 bytes per token per KV head |
| `SCALE_DIM` | `D // G` (`8`, `12`, `16`, or `32`) | E4M3 block scale bytes per token per KV head |
| `Hkv` | runtime (`>= 1`) | KV heads per rank |
| `tail_pages_per_request` | `>= 0` (`paged_decode` only) | optional private speculative tail pages per request (`tail_k_cache`, `tail_v_cache`, `tail_k_scales`, `tail_v_scales`) |

For `Hkv = 8, D = 128, P = 128` across 8 global KV layers:
- FP8 E4M3 baseline: `2 * 128 * 8 * 128 = 262,144 B/layer/page` (`2,097,152 B/page` across 8 layers; `16.00 GiB` / 1M tokens).
- `nvfp4_4o6k` / `nvfp4_4o6kv`: `2 * 128 * 8 * (64 + 8) = 147,456 B/layer/page` (`1,179,648 B/page` across 8 layers; `9.00 GiB` / 1M tokens, **-43.75%**).

## 2. Element encoding (`nvfp4_4o6k` and `nvfp4_4o6kv`)

- **Packed data (`k_cache`, `v_cache`):** `uint8`, two E2M1 elements per byte
  with the even channel in the low nibble (`byte = code[2i] | (code[2i+1] << 4)`).
  Code bits are `sign << 3 | mag` (`0, 0.5, 1, 1.5, 2, 3, 4, 6`).
- **Block scales (`k_scales`, `v_scales`):** one non-negative finite FP8 E4M3
  byte (`float8_e4m3fn` or `uint8` bit-pattern) per 16 contiguous channels of
  one token, stored **linearly (unswizzled)**.
- **Per-side quantization rule (no global tensor scale):**
  - **`nvfp4_4o6k` Keys (`K`):** 4-or-6 L1 MAE block selection (`4o6k`). Each
    thread owns one 16-element block (`amax = max(|x|)`), evaluates both
    `s6 = e4m3(amax / 6)` and `s4 = e4m3(amax / 4)` in registers with zero warp
    shuffles and zero shared memory, and picks the scale minimizing
    `sum_i |x_i - dequant(q_i, s)|`.
  - **`nvfp4_4o6k` Values (`V`):** fixed `s6 = e4m3(amax / 6)` (avoids clipping
    large value outliers while keeping write cost minimal).
  - **`nvfp4_4o6kv` Keys (`K`) and Values (`V`):** applies 4-or-6 L1 MAE block
    selection to both `K` and `V`. Because the on-disk packed E2M1 + E4M3 scale
    representation is identical to `nvfp4_4o6k`, attention readers
    (`paged_decode`, `paged_nvfp4`) share the exact same dequantization path.
  - **No global scale tensor:** dequantization is directly
    `x = e2m1(q) * float(e4m3(sf))`, eliminating separate per-layer global scale
    calibration and keeping paged KV writes stateless per token.

## 3. Canonical 4-tensor token-major layout

`b12x` stores NVFP4 K/V data and scales in **four separate token-major tensors**
mirroring `b12x.attention.paged_decode`'s `[pages, page_size, Hkv, ...]` NHD
page pool layout (plus matching `[B * tail_pages_per_request, P, Hkv, ...]`
private tail tensors `tail_k_cache`, `tail_v_cache`, `tail_k_scales`, and
`tail_v_scales` when `tail_pages_per_request > 0` in `paged_decode`):

| Tensor | Shape (row-major) | Dtype | Row byte width | Alignment (attention / writer) |
|---|---|---|---|---|
| `k_cache` / `tail_k_cache` | `[pages, P, Hkv, Dqk // 2]` | `uint8` | `64` / `96` / `128` / `256 B` | 16 B / 8 B |
| `v_cache` / `tail_v_cache` | `[pages, P, Hkv, Dvo // 2]` | `uint8` | `64` / `128` / `256 B` | 16 B / 8 B |
| `k_scales` / `tail_k_scales` | `[pages, P, Hkv, Dqk // 16]` | `uint8` / `float8_e4m3fn` | `8` / `12` / `16` / `32 B` | 4 B (`Dqk=192`) or 8 B otherwise / 1 B |
| `v_scales` / `tail_v_scales` | `[pages, P, Hkv, Dvo // 16]` | `uint8` / `float8_e4m3fn` | `8` / `16` / `32 B` | 8 B / 1 B |

Standalone `paged_kv_write` emits 8-byte data stores (`st_global_v2_u32`) and
1-byte scale stores (`st_global_u8`), supporting any multiple-of-16 head dim for
`nvfp4_4o6k` and `nvfp4_4o6kv`. Attention readers (`paged_decode`, `paged_nvfp4`) require 16 B
alignment for packed data addresses and outer strides, and per-head-dim scale
alignment (**4 B for `Dqk=192`**, whose 12-byte scale rows are 4-byte aligned,
and **8 B for `D in (128, 256, 512)`**) for vectorized `cp.async` / coalesced loads.

### 3.1 Op ownership in `b12x.attention`

- **KV write (`b12x.attention.paged_kv_write` and `paged_decode.write_kv`):**
  Shared `PagedKVWriteKernel` (`paged_decode/_kv_write.py`) specialized via
  `const_expr` across `"bfloat16"`, `"float8_e4m3fn"`, `"nvfp4_4o6k"`, and
  `"nvfp4_4o6kv"`. Both standalone
  `paged_kv_write.run(..., k_scales=..., v_scales=...)` (dispatching through
  companion `@torch.library.custom_op("b12x::paged_kv_write_scaled",
  mutates_args=("k_cache", "k_scales", "v_cache", "v_scales"))`, leaving the
  existing 2-tensor `b12x::paged_kv_write` schema untouched for BF16/FP8) and
  `paged_decode.write_kv()` support both `nvfp4_4o6k` and `nvfp4_4o6kv`
  end-to-end.
- **Decode / verify (`b12x.attention.paged_decode`):**
  Shared `PagedDecodeKernel` (`paged_decode/_kernel.py`) specialized via
  `const_expr` for `Caps(kv_dtype="nvfp4_4o6k" | "nvfp4_4o6kv", ...)` across
  the decode geometries in section 1, `page_size in (64, 128)`, and
  `tail_pages_per_request >= 0`, with `k_scales`/`v_scales` (and
  `tail_k_scales`/`tail_v_scales` when `tail_pages_per_request > 0`) on
  `bind()`. Uses 4 consumer warps for `head_dim_vo >= 256`.
- **Chunked prefill (`b12x.attention.paged_nvfp4`):**
  Standalone `PagedNVFP4PrefillKernel` over `(128, 128)` (4-producer/8-consumer,
  `stage_rows=32`) and `(256, 256)` (4-producer/4-consumer, `stage_rows=16`
  split into two `[16, 128]` XOR-swizzled E4M3 subtiles, 2-chunk split-KV merge),
  plus `(512, 256)` and `(512, 512)` (4 K producers, 1 V producer, 2 consumers,
  `stage_rows=16`), for both page sizes and both formats.

The experimental SM120 readers opt in through `kv_dtype` (decode) or `kv_format`
(prefill). Wide heads require dense causal attention. The `msa_block_sparse`
route still requires `(128, 128)`, 128-token pages and `nvfp4_4o6k`.

For `Dqk=512` on SM120, each forward CTA computes the complete 512-channel dot
product before softmax and accumulates 128 value columns. This repeats QK work
across value tiles to bound register use. Only the first tile writes split LSE.
Partial outputs keep the full value width and merge over the same splits.

### 3.2 Ingress and MMA implications on SM120 / SM121

- **Why `k_scales`/`v_scales` use `cp.async` instead of TMA:** Token scale rows
  are `D // 16` bytes wide (`8 B` for `D=128`, `12 B` for `D=192`, `16 B` for
  `D=256`, `32 B` for `D=512`), where `8 B` and `12 B` strides violate TMA's 16-byte global
  stride/alignment requirement. The decode/verify producer uses `cp.async`
  (4-byte vector width for `Dqk=192`, 8-byte otherwise) into linear
  shared memory with 4-byte aligned `ld.shared.u32` scale reads and
  `ld_shared_u8_offset` data reads (gated by `const_expr` in
  `PagedDecodeKernel`, while BF16/FP8 keep TMA). When
  `tail_pages_per_request > 0`, pages at or above `tail_start_page` route to
  the request's private tail data/scale tensors without indexing `page_table`
  past `tail_start_page`. The prefill producer uses coalesced global loads into
  register dequantization (`e2m1 * e4m3 -> e4m3`) followed by XOR-swizzled E4M3
  SMEM staging for `ldmatrix` +
  `mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16`.
- **Dynamic range difference between decode and prefill:**
  - Decode/verify dequantizes to BF16 (`cvt.rn.bf16x2.e2m1x2` +
    `cvt.rn.bf16x2.e4m3x2` + `mul.bf16x2`) and executes BF16 MMA (exact up to
    `6 * 448 = 2688.0`).
  - Prefill/extend dequantizes to FP8 E4M3 (`|K|, |V|` saturate at `448.0`) and
    executes full-rate SM120 FP8-MMA with overflow-safe FP16-accum scaling:
    `Q_FP8_MAX = 1.0` for `D=128` (`128 * 1.0 * 448 = 57,344 < 65,504`),
    `Q_FP8_MAX_D256 = 0.5` for `D=256` and `Q_FP8_MAX_D512 = 0.25` for `D=512`
    (`512 * 0.25 * 448 = 57,344 < 65,504`)
    with factorized `((dot * sm_scale_log2_q) * q_amax)` Q-scale restoration to
    prevent `0 * inf = NaN` when `q_amax * sm_scale_log2_q` would overflow FP32,
    and
    `P_FP8_SCALE = 4.0`.

## 4. Intentional differences vs. SM100/SM103 MSA (`nvfp4_msa_paged_kv_layout.md`)

| Dimension | `b12x` `nvfp4_4o6k` / `nvfp4_4o6kv` (SM120/SM121) | `flashinfer.msa_ops` (SM100/SM103) |
|---|---|---|
| Storage topology | 4 separate token-major tensors `[pages, P, Hkv, ...]` (+ optional private tail tensors in `paged_decode`) | Single slab per page with head-major `[Hkv, P, ...]` regions |
| V-scale layout | Linear unswizzled `[pages, P, Hkv, Dvo // 16]` | SM100 consumer swizzle `(t//4)*4 + s//2, (s%2)*4 + t%4` |
| Quantization rule | `4o6k`: K 4-or-6 MAE, V `max/6`; `4o6kv`: K & V 4-or-6 MAE; no global scales | Per-side `k_global_scale` / `v_global_scale`; `nvfp4` or `nvfp4_4over6` |
| Attention families | Dense/sliding-window causal GQA (section 1), private tails, sinks, relative bias | MiniMax Sparse Attention (`TOPK=16`, `Hkv <= 4`) |
| `b12x` integration | Shared `paged_kv_write` / `paged_decode` + standalone `paged_nvfp4` prefill | Dedicated MSA route & `page_layout()` |
