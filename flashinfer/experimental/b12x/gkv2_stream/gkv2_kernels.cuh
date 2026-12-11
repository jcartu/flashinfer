// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "gkv2_format.hpp"

#include <cuda_runtime.h>
#include <cstdint>

namespace gkv2 {

static constexpr uint32_t kEncodeWarpsPerCta = 2u;
static constexpr uint32_t kEncodeThreadsPerCta = kEncodeWarpsPerCta * 32u;

static constexpr uint32_t kRawWarpsPerCta = 4u;
static constexpr uint32_t kRawThreadsPerCta = kRawWarpsPerCta * 32u;

static constexpr uint32_t kPlaneStride = kPlaneWords + 1u; // +1 word avoids SMEM bank conflicts

#if defined(__CUDA_ARCH__)
__device__ __forceinline__ void ptx_st_global_wt_v4_u32(void* addr, uint4 v) {
    asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

__device__ __forceinline__ uint4 ptx_ld_global_nc_v4_u32(const void* addr) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(addr));
    return v;
}

__device__ __forceinline__ uint32_t ptx_ld_global_cv_u32(const uint32_t* addr) {
    uint32_t v;
    asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(addr));
    return v;
}

__device__ __forceinline__ uint64_t ptx_globaltimer() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
#else
__device__ __forceinline__ void ptx_st_global_wt_v4_u32(void* addr, uint4 v) {
    *reinterpret_cast<uint4*>(addr) = v;
}

__device__ __forceinline__ uint4 ptx_ld_global_nc_v4_u32(const void* addr) {
    return *reinterpret_cast<const uint4*>(addr);
}

__device__ __forceinline__ uint32_t ptx_ld_global_cv_u32(const uint32_t* addr) {
    return *addr;
}

__device__ __forceinline__ uint64_t ptx_globaltimer() { return 0ull; }
#endif

__device__ __forceinline__ void warp_pace_sleep(
    uint32_t pace_ns,
    const uint32_t* host_throttle_devptr,
    uint32_t lane
) {
    uint32_t eff_ns = pace_ns;
    if (host_throttle_devptr != nullptr) {
        uint32_t dyn = 0u;
        if (lane == 0u) {
            dyn = ptx_ld_global_cv_u32(host_throttle_devptr);
        }
        dyn = __shfl_sync(0xFFFFFFFFu, dyn, 0);
        if (dyn > eff_ns) {
            eff_ns = dyn;
        }
    }
    if (eff_ns == 0u) {
        return;
    }
    if (eff_ns > kMaxPaceNs) {
        eff_ns = kMaxPaceNs;
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint64_t start_ns = 0ull;
    if (lane == 0u) {
        start_ns = ptx_globaltimer();
    }
    const uint32_t lo = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(start_ns), 0);
    const uint32_t hi = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(start_ns >> 32u), 0);
    const uint64_t deadline =
        ((static_cast<uint64_t>(hi) << 32u) | lo) + static_cast<uint64_t>(eff_ns);
    for (int iter = 0; iter < 64; ++iter) {
        uint32_t done = 0u;
        if (lane == 0u) {
            done = (ptx_globaltimer() >= deadline) ? 1u : 0u;
        }
        done = __shfl_sync(0xFFFFFFFFu, done, 0);
        if (done != 0u) {
            break;
        }
        const uint32_t step_ns = (eff_ns < 4000u) ? eff_ns : 4000u;
        __nanosleep(step_ns);
    }
#endif
}

__device__ __forceinline__ uint32_t warp_striped_crc32(
    const uint8_t* raw_smem,
    uint32_t raw_bytes,
    uint32_t lane_crc_smem[32],
    uint32_t lane
) {
    const uint32_t full_words = raw_bytes >> 2u;
    uint32_t c = 0xFFFFFFFFu;
    for (uint32_t w = lane; w < full_words; w += 32u) {
        const uint32_t word = load_u32_le(raw_smem + (w << 2u));
        c = crc32_ieee_update_u32(c, word);
    }
    if (lane == 0u) {
        for (uint32_t b = full_words << 2u; b < raw_bytes; ++b) {
            c = crc32_ieee_update_byte(c, raw_smem[b]);
        }
    }
    lane_crc_smem[lane] = c ^ 0xFFFFFFFFu;
    __syncwarp(0xFFFFFFFFu);
    uint32_t result = 0u;
    if (lane == 0u) {
        uint32_t acc = 0xFFFFFFFFu;
        for (uint32_t l = 0u; l < 32u; ++l) {
            acc = crc32_ieee_update_u32(acc, lane_crc_smem[l]);
        }
        result = acc ^ 0xFFFFFFFFu;
    }
    return __shfl_sync(0xFFFFFFFFu, result, 0);
}

__device__ __forceinline__ void warp_load_tile_to_smem(
    const uint8_t* src_dev,
    uint64_t raw_off,
    uint32_t raw_bytes,
    uint8_t* dst_smem,
    uint32_t lane
) {
    const uint8_t* src = src_dev + raw_off;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u);
    if (raw_bytes == kTileBytes && aligned16) {
        uint4* dst_v4 = reinterpret_cast<uint4*>(dst_smem);
        for (uint32_t idx = lane; idx < (kTileBytes >> 4u); idx += 32u) {
            dst_v4[idx] = ptx_ld_global_nc_v4_u32(src + (idx << 4u));
        }
    } else {
        for (uint32_t i = lane; i < raw_bytes; i += 32u) {
            dst_smem[i] = src[i];
        }
    }
    __syncwarp(0xFFFFFFFFu);
}

__device__ __forceinline__ void warp_stream_packet_to_mapped_host(
    const uint8_t* packet_smem,
    uint32_t wire_bytes,
    uint32_t raw_bytes,
    uint32_t tile_idx,
    bool compressed,
    ControlBlock* ctrl,
    uint8_t* host_slab_devptr,
    uint64_t host_slab_cap,
    TileDirEntry* host_dir_devptr,
    uint32_t lane
) {
    const uint32_t aligned_bytes = align_up_128(wire_bytes);
    uint64_t host_off = 0ull;
    uint32_t ok = 0u;
    if (lane == 0u) {
        host_off = static_cast<uint64_t>(atomicAdd(
            reinterpret_cast<unsigned long long*>(&ctrl->write_cursor),
            static_cast<unsigned long long>(aligned_bytes)
        ));
        if (host_off <= host_slab_cap &&
            static_cast<uint64_t>(aligned_bytes) <= host_slab_cap - host_off) {
            ok = 1u;
            atomicAdd(
                reinterpret_cast<unsigned long long*>(&ctrl->total_wire_bytes),
                static_cast<unsigned long long>(wire_bytes)
            );
            atomicAdd(
                reinterpret_cast<unsigned long long*>(&ctrl->total_raw_bytes),
                static_cast<unsigned long long>(raw_bytes)
            );
            if (compressed) {
                atomicAdd(&ctrl->compressed_tiles, 1u);
            } else {
                atomicAdd(&ctrl->raw_tiles, 1u);
            }
        } else {
            atomicAdd(&ctrl->overflow_count, 1u);
        }
    }
    ok = __shfl_sync(0xFFFFFFFFu, ok, 0);
    const uint32_t off_lo = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(host_off), 0);
    const uint32_t off_hi = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(host_off >> 32u), 0);
    host_off = (static_cast<uint64_t>(off_hi) << 32u) | static_cast<uint64_t>(off_lo);

    if (ok == 0u) {
        return;
    }

    const uint32_t num_vec4 = aligned_bytes >> 4u; // guaranteed multiple of 8 (128 B aligned)
    const uint4* smem_v4 = reinterpret_cast<const uint4*>(packet_smem);
    uint8_t* dst_base = host_slab_devptr + host_off;
    for (uint32_t idx = lane; idx < num_vec4; idx += 32u) {
        ptx_st_global_wt_v4_u32(dst_base + (idx << 4u), smem_v4[idx]);
    }
    __syncwarp(0xFFFFFFFFu);

    if (lane == 0u) {
        TileDirEntry entry{};
        entry.host_offset = host_off;
        entry.wire_bytes = wire_bytes;
        entry.raw_bytes = raw_bytes;
        uint4 dir_v4{};
        static_assert(sizeof(entry) == sizeof(uint4), "TileDirEntry == uint4");
        memcpy(&dir_v4, &entry, sizeof(uint4));
        ptx_st_global_wt_v4_u32(host_dir_devptr + tile_idx, dir_v4);
    }
}

struct alignas(16) EncodeWarpScratch {
    alignas(16) uint8_t out_buf[kMaxAlignedBytes];
    alignas(16) uint32_t planes[kMaxPlanes][kPlaneStride];
    alignas(16) uint8_t esc_buf[2048];
    alignas(16) uint32_t hist[256];
    alignas(16) uint32_t lane_crc[32];
    alignas(16) uint8_t esc_tmp[32];
    alignas(16) uint16_t plane_lens[kMaxPlanes];
    alignas(16) uint16_t plane_offs[kMaxPlanes];
    alignas(16) uint8_t plane_modes[kMaxPlanes];
    alignas(16) uint8_t exp_dict[8];
};

// Single-pass warp-cooperative SM120 Bitshuffle + Top-K Exponent Dictionary + RLE lossless KV codec
// streaming 128-byte aligned packets directly over PCIe via st.global.wt.v4.u32.
extern "C" __global__ __launch_bounds__(kEncodeThreadsPerCta, 4)
void gkv2_stream_encode_kernel(
    const uint8_t* __restrict__ src_dev,
    uint64_t total_raw_bytes,
    uint32_t num_tiles,
    uint32_t dtype_u32,
    ControlBlock* __restrict__ ctrl,
    uint8_t* __restrict__ host_slab_devptr,
    uint64_t host_slab_cap,
    TileDirEntry* __restrict__ host_dir_devptr,
    uint32_t pace_ns,
    const uint32_t* __restrict__ host_throttle_devptr
) {
    __shared__ EncodeWarpScratch smem_warps[kEncodeWarpsPerCta];

    const uint32_t warp_id = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    EncodeWarpScratch& ws = smem_warps[warp_id];
    const DType dtype = static_cast<DType>(dtype_u32);

    while (true) {
        uint32_t tile_idx = 0u;
        if (lane == 0u) {
            tile_idx = atomicAdd(&ctrl->next_tile, 1u);
        }
        tile_idx = __shfl_sync(0xFFFFFFFFu, tile_idx, 0);
        if (tile_idx >= num_tiles) {
            break;
        }

        const uint64_t raw_off = static_cast<uint64_t>(tile_idx) * static_cast<uint64_t>(kTileBytes);
        const uint64_t rem = (raw_off < total_raw_bytes) ? (total_raw_bytes - raw_off) : 0ull;
        const uint32_t raw_bytes =
            (rem >= static_cast<uint64_t>(kTileBytes)) ? kTileBytes : static_cast<uint32_t>(rem);
        if (raw_bytes == 0u) {
            break;
        }

        uint8_t* raw_smem = ws.out_buf + kHeaderBytes;
        warp_load_tile_to_smem(src_dev, raw_off, raw_bytes, raw_smem, lane);
        const uint32_t raw_crc = warp_striped_crc32(raw_smem, raw_bytes, ws.lane_crc, lane);

        bool use_rle = false;
        uint32_t num_planes = 0u;
        uint32_t esc_count = 0u;
        uint32_t esc_bytes = 0u;
        uint32_t payload_bytes = raw_bytes;
        uint32_t packed_modes = 0u;
        uint32_t planes_total = 0u;

        if (lane < 8u) {
            ws.exp_dict[lane] = 0u;
        }
        __syncwarp(0xFFFFFFFFu);

        if (dtype != DType::NVFP4_RAW && raw_bytes == kTileBytes) {
            if (dtype == DType::BF16) {
                num_planes = kBf16Planes;
                for (uint32_t b = lane; b < 256u; b += 32u) {
                    ws.hist[b] = 0u;
                }
                __syncwarp(0xFFFFFFFFu);

                for (uint32_t idx = lane; idx < 2048u; idx += 32u) {
                    const uint16_t x = static_cast<uint16_t>(raw_smem[2u * idx]) |
                                       (static_cast<uint16_t>(raw_smem[2u * idx + 1u]) << 8u);
                    const uint8_t e = static_cast<uint8_t>(rotl16_1(x) >> 8u);
                    atomicAdd(&ws.hist[e], 1u);
                }
                __syncwarp(0xFFFFFFFFu);

                // Extract Top-7 most frequent exponents (smallest exponent wins ties).
                for (uint32_t k = 0u; k < 7u; ++k) {
                    uint32_t best_cnt = 0u;
                    uint32_t best_e = 0u;
                    const uint32_t base_e = lane * 8u;
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        const uint32_t c = ws.hist[base_e + j];
                        if (c > best_cnt) {
                            best_cnt = c;
                            best_e = base_e + j;
                        }
                    }
                    for (int off = 16; off > 0; off >>= 1) {
                        const uint32_t oc = __shfl_xor_sync(0xFFFFFFFFu, best_cnt, off);
                        const uint32_t oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
                        if (oc > best_cnt || (oc == best_cnt && oe < best_e)) {
                            best_cnt = oc;
                            best_e = oe;
                        }
                    }
                    // Ensure all lanes finished reading ws.hist before lane 0 clears ws.hist[best_e].
                    __syncwarp(0xFFFFFFFFu);
                    if (lane == 0u) {
                        ws.exp_dict[k] = static_cast<uint8_t>(best_e);
                        if (best_cnt > 0u) {
                            ws.hist[best_e] = 0u;
                        }
                    }
                    __syncwarp(0xFFFFFFFFu);
                }

                const uint8_t d0 = ws.exp_dict[0];
                const uint8_t d1 = ws.exp_dict[1];
                const uint8_t d2 = ws.exp_dict[2];
                const uint8_t d3 = ws.exp_dict[3];
                const uint8_t d4 = ws.exp_dict[4];
                const uint8_t d5 = ws.exp_dict[5];
                const uint8_t d6 = ws.exp_dict[6];

                for (uint32_t blk = 0u; blk < 64u; ++blk) {
                    const uint32_t idx = blk * 32u + lane;
                    const uint16_t x = static_cast<uint16_t>(raw_smem[2u * idx]) |
                                       (static_cast<uint16_t>(raw_smem[2u * idx + 1u]) << 8u);
                    const uint16_t r = rotl16_1(x);
                    const uint8_t exp = static_cast<uint8_t>(r >> 8u);
                    const uint8_t lo = static_cast<uint8_t>(r & 0xFFu);

                    uint8_t code = 7u;
                    if (exp == d0) code = 0u;
                    else if (exp == d1) code = 1u;
                    else if (exp == d2) code = 2u;
                    else if (exp == d3) code = 3u;
                    else if (exp == d4) code = 4u;
                    else if (exp == d5) code = 5u;
                    else if (exp == d6) code = 6u;

                    const uint32_t esc_mask = __ballot_sync(0xFFFFFFFFu, code == 7u);
                    if (esc_mask != 0u) {
                        const uint32_t rank = __popc(esc_mask & ((1u << lane) - 1u));
                        if (code == 7u) {
                            ws.esc_buf[esc_count + rank] = exp;
                        }
                        esc_count += __popc(esc_mask);
                    }

                    #pragma unroll
                    for (uint32_t b = 0u; b < 3u; ++b) {
                        const uint32_t wc = __ballot_sync(0xFFFFFFFFu, (code >> b) & 1u);
                        if (lane == b) {
                            ws.planes[b][blk] = wc;
                        }
                    }
                    #pragma unroll
                    for (uint32_t b = 0u; b < 8u; ++b) {
                        const uint32_t wl = __ballot_sync(0xFFFFFFFFu, (lo >> b) & 1u);
                        if (lane == 3u + b) {
                            ws.planes[3u + b][blk] = wl;
                        }
                    }
                }
                esc_bytes = esc_count;
                __syncwarp(0xFFFFFFFFu);
            } else { // FP8_E4M3
                num_planes = kFp8Planes;
                if (lane < 16u) {
                    ws.hist[lane] = 0u;
                }
                __syncwarp(0xFFFFFFFFu);

                for (uint32_t idx = lane; idx < 4096u; idx += 32u) {
                    const uint8_t e4 = static_cast<uint8_t>(rotl8_1(raw_smem[idx]) >> 4u);
                    atomicAdd(&ws.hist[e4], 1u);
                }
                __syncwarp(0xFFFFFFFFu);

                for (uint32_t k = 0u; k < 3u; ++k) {
                    uint32_t best_cnt = (lane < 16u) ? ws.hist[lane] : 0u;
                    uint32_t best_e = (lane < 16u) ? lane : 16u;
                    for (int off = 16; off > 0; off >>= 1) {
                        const uint32_t oc = __shfl_xor_sync(0xFFFFFFFFu, best_cnt, off);
                        const uint32_t oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
                        if (oc > best_cnt || (oc == best_cnt && oe < best_e)) {
                            best_cnt = oc;
                            best_e = oe;
                        }
                    }
                    // Ensure all lanes finished reading ws.hist before lane 0 clears ws.hist[best_e].
                    __syncwarp(0xFFFFFFFFu);
                    if (lane == 0u) {
                        ws.exp_dict[k] = static_cast<uint8_t>(best_e);
                        if (best_cnt > 0u) {
                            ws.hist[best_e] = 0u;
                        }
                    }
                    __syncwarp(0xFFFFFFFFu);
                }

                const uint8_t d0 = ws.exp_dict[0];
                const uint8_t d1 = ws.exp_dict[1];
                const uint8_t d2 = ws.exp_dict[2];

                for (uint32_t half = 0u; half < 2u; ++half) {
                    for (uint32_t blk = 0u; blk < 64u; ++blk) {
                        const uint32_t idx = half * 2048u + blk * 32u + lane;
                        const uint8_t r = rotl8_1(raw_smem[idx]);
                        const uint8_t exp4 = static_cast<uint8_t>(r >> 4u);
                        const uint8_t lo4 = static_cast<uint8_t>(r & 0x0Fu);

                        uint8_t code = 3u;
                        if (exp4 == d0) code = 0u;
                        else if (exp4 == d1) code = 1u;
                        else if (exp4 == d2) code = 2u;

                        const uint32_t esc_mask = __ballot_sync(0xFFFFFFFFu, code == 3u);
                        const uint32_t blk_esc = __popc(esc_mask);
                        if (blk_esc != 0u) {
                            const uint32_t rank = __popc(esc_mask & ((1u << lane) - 1u));
                            if (code == 3u) {
                                ws.esc_tmp[rank] = exp4;
                            }
                            __syncwarp(0xFFFFFFFFu);
                            if (lane == 0u) {
                                for (uint32_t j = 0u; j < blk_esc; ++j) {
                                    const uint32_t pos = esc_count + j;
                                    const uint32_t bpos = pos >> 1u;
                                    if ((pos & 1u) == 0u) {
                                        // Full-byte store zeroes bits [7:4] (zero-pads trailing nibble if esc_count is odd).
                                        ws.esc_buf[bpos] = static_cast<uint8_t>(ws.esc_tmp[j] & 0x0Fu);
                                    } else {
                                        ws.esc_buf[bpos] = static_cast<uint8_t>(
                                            (ws.esc_buf[bpos] & 0x0Fu) | ((ws.esc_tmp[j] & 0x0Fu) << 4u)
                                        );
                                    }
                                }
                            }
                            esc_count += blk_esc;
                            __syncwarp(0xFFFFFFFFu);
                        }

                        const uint32_t w0 = __ballot_sync(0xFFFFFFFFu, code & 1u);
                        const uint32_t w1 = __ballot_sync(0xFFFFFFFFu, (code >> 1u) & 1u);
                        if (lane == 0u) ws.planes[half * 2u + 0u][blk] = w0;
                        else if (lane == 1u) ws.planes[half * 2u + 1u][blk] = w1;

                        #pragma unroll
                        for (uint32_t b = 0u; b < 4u; ++b) {
                            const uint32_t wl = __ballot_sync(0xFFFFFFFFu, (lo4 >> b) & 1u);
                            if (lane == 4u + b) {
                                ws.planes[4u + half * 4u + b][blk] = wl;
                            }
                        }
                    }
                }
                esc_bytes = (esc_count + 1u) >> 1u;
                __syncwarp(0xFFFFFFFFu);
            }

            // Pass A: parallel RLE sizing across lanes 0..num_planes-1 (does not modify raw_smem).
            if (lane < num_planes) {
                PlaneMode pm = PlaneMode::ALL_ZERO;
                uint16_t plen = 0u;
                encode_plane_rle64(ws.planes[lane], nullptr, pm, plen);
                ws.plane_modes[lane] = static_cast<uint8_t>(pm);
                ws.plane_lens[lane] = plen;
            }
            __syncwarp(0xFFFFFFFFu);

            uint32_t total_payload = 0u;
            if (lane == 0u) {
                uint32_t off = 0u;
                uint32_t pm_pack = 0u;
                for (uint32_t p = 0u; p < num_planes; ++p) {
                    ws.plane_offs[p] = static_cast<uint16_t>(off);
                    off += ws.plane_lens[p];
                    pm_pack |= (static_cast<uint32_t>(ws.plane_modes[p]) & 3u) << (2u * p);
                }
                planes_total = off;
                total_payload = off + esc_bytes;
                packed_modes = pm_pack;
            }
            planes_total = __shfl_sync(0xFFFFFFFFu, planes_total, 0);
            total_payload = __shfl_sync(0xFFFFFFFFu, total_payload, 0);
            packed_modes = __shfl_sync(0xFFFFFFFFu, packed_modes, 0);
            // Publish lane 0's ws.plane_offs[] writes to all warp lanes before Pass B reads them.
            __syncwarp(0xFFFFFFFFu);

            if (total_payload < kTileBytes) {
                use_rle = true;
                payload_bytes = total_payload;
                // Pass B: parallel non-overlapping plane emit + escape copy into raw_smem.
                if (lane < num_planes) {
                    PlaneMode pm_check = PlaneMode::ALL_ZERO;
                    uint16_t plen_check = 0u;
                    encode_plane_rle64(
                        ws.planes[lane],
                        raw_smem + ws.plane_offs[lane],
                        pm_check,
                        plen_check
                    );
                }
                for (uint32_t i = lane; i < esc_bytes; i += 32u) {
                    raw_smem[planes_total + i] = ws.esc_buf[i];
                }
                __syncwarp(0xFFFFFFFFu);
            }
        }

        const uint32_t wire_bytes = kHeaderBytes + payload_bytes;
        const uint32_t aligned_bytes = align_up_128(wire_bytes);

        if (lane == 0u) {
            TileHeader hdr{};
            hdr.magic = kMagic;
            hdr.version = kVersion;
            hdr.dtype = static_cast<uint8_t>(dtype);
            hdr.mode =
                static_cast<uint8_t>(use_rle ? TileMode::BITSHUFFLE_RLE : TileMode::RAW_BYPASS);
            hdr.tile_idx = tile_idx;
            hdr.raw_bytes = static_cast<uint16_t>(raw_bytes);
            hdr.payload_bytes = static_cast<uint16_t>(payload_bytes);
            hdr.raw_crc32 = raw_crc;
            hdr.wire_bytes = wire_bytes;
            if (use_rle) {
                for (uint32_t k = 0u; k < 7u; ++k) {
                    hdr.exp_dict[k] = ws.exp_dict[k];
                }
                hdr.num_planes = static_cast<uint8_t>(num_planes);
                hdr.escape_count = static_cast<uint16_t>(esc_count);
                hdr.escape_bytes = static_cast<uint16_t>(esc_bytes);
                hdr.plane_modes = packed_modes;
                for (uint32_t p = 0u; p < num_planes; ++p) {
                    hdr.plane_lens[p] = ws.plane_lens[p];
                }
            }
            memcpy(ws.out_buf, &hdr, kHeaderBytes);
        }

        for (uint32_t pad = wire_bytes + lane; pad < aligned_bytes; pad += 32u) {
            ws.out_buf[pad] = 0u;
        }
        __syncwarp(0xFFFFFFFFu);

        warp_stream_packet_to_mapped_host(
            ws.out_buf,
            wire_bytes,
            raw_bytes,
            tile_idx,
            use_rle,
            ctrl,
            host_slab_devptr,
            host_slab_cap,
            host_dir_devptr,
            lane
        );

        warp_pace_sleep(pace_ns, host_throttle_devptr, lane);
    }

    __threadfence_system();
}

struct alignas(16) RawWarpScratch {
    alignas(16) uint8_t out_buf[kMaxAlignedBytes];
    alignas(16) uint32_t lane_crc[32];
};

// Lightweight SM-direct streaming raw bypass kernel (for NVFP4 / incompressible planes).
// Zero CUDA Copy Engine usage; writes 128-byte aligned packets directly over PCIe.
extern "C" __global__ __launch_bounds__(kRawThreadsPerCta, 4)
void gkv2_stream_raw_bypass_kernel(
    const uint8_t* __restrict__ src_dev,
    uint64_t total_raw_bytes,
    uint32_t num_tiles,
    uint32_t dtype_u32,
    ControlBlock* __restrict__ ctrl,
    uint8_t* __restrict__ host_slab_devptr,
    uint64_t host_slab_cap,
    TileDirEntry* __restrict__ host_dir_devptr,
    uint32_t pace_ns,
    const uint32_t* __restrict__ host_throttle_devptr
) {
    __shared__ RawWarpScratch smem_warps[kRawWarpsPerCta];

    const uint32_t warp_id = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    RawWarpScratch& ws = smem_warps[warp_id];
    const DType dtype = static_cast<DType>(dtype_u32);

    while (true) {
        uint32_t tile_idx = 0u;
        if (lane == 0u) {
            tile_idx = atomicAdd(&ctrl->next_tile, 1u);
        }
        tile_idx = __shfl_sync(0xFFFFFFFFu, tile_idx, 0);
        if (tile_idx >= num_tiles) {
            break;
        }

        const uint64_t raw_off = static_cast<uint64_t>(tile_idx) * static_cast<uint64_t>(kTileBytes);
        const uint64_t rem = (raw_off < total_raw_bytes) ? (total_raw_bytes - raw_off) : 0ull;
        const uint32_t raw_bytes =
            (rem >= static_cast<uint64_t>(kTileBytes)) ? kTileBytes : static_cast<uint32_t>(rem);
        if (raw_bytes == 0u) {
            break;
        }

        uint8_t* raw_smem = ws.out_buf + kHeaderBytes;
        warp_load_tile_to_smem(src_dev, raw_off, raw_bytes, raw_smem, lane);
        const uint32_t raw_crc = warp_striped_crc32(raw_smem, raw_bytes, ws.lane_crc, lane);

        const uint32_t wire_bytes = kHeaderBytes + raw_bytes;
        const uint32_t aligned_bytes = align_up_128(wire_bytes);

        if (lane == 0u) {
            TileHeader hdr{};
            hdr.magic = kMagic;
            hdr.version = kVersion;
            hdr.dtype = static_cast<uint8_t>(dtype);
            hdr.mode = static_cast<uint8_t>(TileMode::RAW_BYPASS);
            hdr.tile_idx = tile_idx;
            hdr.raw_bytes = static_cast<uint16_t>(raw_bytes);
            hdr.payload_bytes = static_cast<uint16_t>(raw_bytes);
            hdr.raw_crc32 = raw_crc;
            hdr.wire_bytes = wire_bytes;
            memcpy(ws.out_buf, &hdr, kHeaderBytes);
        }

        for (uint32_t pad = wire_bytes + lane; pad < aligned_bytes; pad += 32u) {
            ws.out_buf[pad] = 0u;
        }
        __syncwarp(0xFFFFFFFFu);

        warp_stream_packet_to_mapped_host(
            ws.out_buf,
            wire_bytes,
            raw_bytes,
            tile_idx,
            false,
            ctrl,
            host_slab_devptr,
            host_slab_cap,
            host_dir_devptr,
            lane
        );

        warp_pace_sleep(pace_ns, host_throttle_devptr, lane);
    }

    __threadfence_system();
}

// SM-only ControlBlock reset (avoids cuMemset/Copy Engine on codec stream).
extern "C" __global__ void gkv2_reset_control_kernel(ControlBlock* __restrict__ ctrl) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        ctrl->next_tile = 0u;
        ctrl->overflow_count = 0u;
        ctrl->write_cursor = 0ull;
        ctrl->total_wire_bytes = 0ull;
        ctrl->total_raw_bytes = 0ull;
        ctrl->compressed_tiles = 0u;
        ctrl->raw_tiles = 0u;
        ctrl->reserved[0] = 0u;
        ctrl->reserved[1] = 0u;
    }
}

// SM-only ControlBlock snapshot publish to mapped host memory (avoids cuMemcpyDtoH/Copy Engine).
extern "C" __global__ void gkv2_publish_control_kernel(
    const ControlBlock* __restrict__ ctrl_dev,
    ControlBlock* __restrict__ ctrl_host_devptr
) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const uint4* src = reinterpret_cast<const uint4*>(ctrl_dev);
        uint8_t* dst = reinterpret_cast<uint8_t*>(ctrl_host_devptr);
        static_assert(sizeof(ControlBlock) == 3u * sizeof(uint4), "ControlBlock == 3 x uint4");
        ptx_st_global_wt_v4_u32(dst + 0u, src[0]);
        ptx_st_global_wt_v4_u32(dst + 16u, src[1]);
        ptx_st_global_wt_v4_u32(dst + 32u, src[2]);
        __threadfence_system();
    }
}

} // namespace gkv2
