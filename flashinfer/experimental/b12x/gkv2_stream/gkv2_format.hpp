// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#if defined(__CUDACC__)
#define GKV2_HD __host__ __device__ __forceinline__
#else
#define GKV2_HD inline
#endif

namespace gkv2 {

static constexpr uint32_t kMagic = 0x32564B47u; // "GKV2" LE
static constexpr uint16_t kVersion = 2u;
static constexpr uint32_t kTileBytes = 4096u;
static constexpr uint32_t kAlignBytes = 128u;
static constexpr uint32_t kHeaderBytes = 64u;
static constexpr uint32_t kMaxWireBytes = kHeaderBytes + kTileBytes; // 4160
static constexpr uint32_t kMaxAlignedBytes =
    ((kMaxWireBytes + kAlignBytes - 1u) / kAlignBytes) * kAlignBytes; // 4224
static constexpr uint32_t kMaxPlanes = 12u;                           // 11 for BF16, 12 for FP8
static constexpr uint32_t kBf16Planes = 11u;                          // 3 exp code + 8 lo
static constexpr uint32_t kFp8Planes = 12u;                           // 4 exp code + 8 lo4
static constexpr uint32_t kPlaneWords = 64u;
static constexpr uint32_t kPlaneBytes = kPlaneWords * 4u; // 256
static constexpr uint32_t kMaxPaceNs = 200000u;           // 200 us cap per tile

enum class DType : uint8_t {
    BF16 = 0,
    FP8_E4M3 = 1,
    NVFP4_RAW = 2,
};

enum class TileMode : uint8_t {
    RAW_BYPASS = 0,
    BITSHUFFLE_RLE = 1,
};

enum class PlaneMode : uint8_t {
    ALL_ZERO = 0,
    ALL_ONE = 1,
    RLE_WORDS = 2,
    RAW_PLANE = 3,
};

struct alignas(16) TileHeader {
    uint32_t magic;
    uint16_t version;
    uint8_t dtype;
    uint8_t mode;
    uint32_t tile_idx;
    uint16_t raw_bytes;
    uint16_t payload_bytes;
    uint8_t exp_dict[7];
    uint8_t num_planes;
    uint16_t escape_count;
    uint16_t escape_bytes;
    uint32_t plane_modes;
    uint32_t raw_crc32;
    uint32_t wire_bytes;
    uint16_t plane_lens[kMaxPlanes];
};
static_assert(sizeof(TileHeader) == kHeaderBytes, "TileHeader must be 64 bytes");

struct alignas(16) TileDirEntry {
    uint64_t host_offset;
    uint32_t wire_bytes;
    uint32_t raw_bytes;
};
static_assert(sizeof(TileDirEntry) == 16, "TileDirEntry must be 16 bytes");

struct alignas(16) ControlBlock {
    uint32_t next_tile;
    uint32_t overflow_count;
    uint64_t write_cursor;
    uint64_t total_wire_bytes;
    uint64_t total_raw_bytes;
    uint32_t compressed_tiles;
    uint32_t raw_tiles;
    uint32_t reserved[2];
};
static_assert(sizeof(ControlBlock) == 48, "ControlBlock layout check");

GKV2_HD uint32_t align_up_128(uint32_t v) {
    return (v + (kAlignBytes - 1u)) & ~(kAlignBytes - 1u);
}

GKV2_HD uint64_t align_up_128_u64(uint64_t v) {
    return (v + (static_cast<uint64_t>(kAlignBytes) - 1ull)) &
           ~(static_cast<uint64_t>(kAlignBytes) - 1ull);
}

GKV2_HD uint16_t rotl16_1(uint16_t x) {
    return static_cast<uint16_t>((x << 1u) | (x >> 15u));
}

GKV2_HD uint16_t rotr16_1(uint16_t x) {
    return static_cast<uint16_t>((x >> 1u) | (x << 15u));
}

GKV2_HD uint8_t rotl8_1(uint8_t x) {
    return static_cast<uint8_t>((x << 1u) | (x >> 7u));
}

GKV2_HD uint8_t rotr8_1(uint8_t x) {
    return static_cast<uint8_t>((x >> 1u) | (x << 7u));
}

GKV2_HD uint32_t crc32_ieee_update_byte(uint32_t crc, uint8_t b) {
    crc ^= static_cast<uint32_t>(b);
    for (int i = 0; i < 8; ++i) {
        const uint32_t mask = 0u - (crc & 1u);
        crc = (crc >> 1u) ^ (0xEDB88320u & mask);
    }
    return crc;
}

GKV2_HD uint32_t crc32_ieee_update_u32(uint32_t crc, uint32_t w) {
    crc = crc32_ieee_update_byte(crc, static_cast<uint8_t>(w & 0xFFu));
    crc = crc32_ieee_update_byte(crc, static_cast<uint8_t>((w >> 8u) & 0xFFu));
    crc = crc32_ieee_update_byte(crc, static_cast<uint8_t>((w >> 16u) & 0xFFu));
    crc = crc32_ieee_update_byte(crc, static_cast<uint8_t>((w >> 24u) & 0xFFu));
    return crc;
}

GKV2_HD uint32_t load_u32_le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

GKV2_HD void store_u32_le(uint8_t* p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

// Deterministic 32-lane striped CRC32 (matches GPU warp-striped computation bit-for-bit).
inline uint32_t compute_striped_crc32_host(const uint8_t* data, uint32_t len) {
    uint32_t lane_crc[32];
    const uint32_t full_words = len / 4u;
    for (uint32_t lane = 0; lane < 32u; ++lane) {
        uint32_t c = 0xFFFFFFFFu;
        for (uint32_t w = lane; w < full_words; w += 32u) {
            c = crc32_ieee_update_u32(c, load_u32_le(data + w * 4u));
        }
        if (lane == 0u) {
            for (uint32_t b = full_words * 4u; b < len; ++b) {
                c = crc32_ieee_update_byte(c, data[b]);
            }
        }
        lane_crc[lane] = c ^ 0xFFFFFFFFu;
    }
    uint32_t acc = 0xFFFFFFFFu;
    for (uint32_t lane = 0; lane < 32u; ++lane) {
        acc = crc32_ieee_update_u32(acc, lane_crc[lane]);
    }
    return acc ^ 0xFFFFFFFFu;
}

// Single-plane 64-word bitplane RLE encoder shared by CPU and GPU.
// When out == nullptr, runs in dry-run sizing mode and returns exact (mode, byte_len).
GKV2_HD void encode_plane_rle64(
    const uint32_t words[kPlaneWords],
    uint8_t* out,
    PlaneMode& out_mode,
    uint16_t& out_len
) {
    uint32_t all_or = 0u;
    uint32_t all_and = 0xFFFFFFFFu;
    for (uint32_t i = 0; i < kPlaneWords; ++i) {
        const uint32_t w = words[i];
        all_or |= w;
        all_and &= w;
    }
    if (all_or == 0u) {
        out_mode = PlaneMode::ALL_ZERO;
        out_len = 0u;
        return;
    }
    if (all_and == 0xFFFFFFFFu) {
        out_mode = PlaneMode::ALL_ONE;
        out_len = 0u;
        return;
    }

    uint32_t pos = 0u;
    uint32_t written = 0u;
    bool overflow = false;

    auto emit_byte = [&](uint8_t b) {
        if (written >= kPlaneBytes) {
            overflow = true;
            return;
        }
        if (out != nullptr) {
            out[written] = b;
        }
        ++written;
    };
    auto emit_u32 = [&](uint32_t w) {
        if (written + 4u > kPlaneBytes) {
            overflow = true;
            return;
        }
        if (out != nullptr) {
            store_u32_le(out + written, w);
        }
        written += 4u;
    };

    while (pos < kPlaneWords && !overflow) {
        const uint32_t w = words[pos];
        if (w == 0u || w == 0xFFFFFFFFu) {
            uint32_t run = 1u;
            while (pos + run < kPlaneWords && words[pos + run] == w) {
                ++run;
            }
            const uint8_t tag = (w == 0u) ? 0x00u : 0x40u;
            emit_byte(static_cast<uint8_t>(tag | (run - 1u)));
            pos += run;
            continue;
        }
        uint32_t rep = 1u;
        while (pos + rep < kPlaneWords && words[pos + rep] == w) {
            ++rep;
        }
        if (rep >= 2u) {
            emit_byte(static_cast<uint8_t>(0xC0u | (rep - 1u)));
            emit_u32(w);
            pos += rep;
            continue;
        }
        const uint32_t lit_start = pos;
        ++pos;
        while (pos < kPlaneWords) {
            const uint32_t cur = words[pos];
            if (cur == 0u || cur == 0xFFFFFFFFu) {
                break;
            }
            if (pos + 1u < kPlaneWords && words[pos + 1u] == cur) {
                break;
            }
            ++pos;
        }
        const uint32_t lit_cnt = pos - lit_start;
        emit_byte(static_cast<uint8_t>(0x80u | (lit_cnt - 1u)));
        for (uint32_t k = 0; k < lit_cnt && !overflow; ++k) {
            emit_u32(words[lit_start + k]);
        }
    }

    if (!overflow && written < kPlaneBytes) {
        out_mode = PlaneMode::RLE_WORDS;
        out_len = static_cast<uint16_t>(written);
        return;
    }

    out_mode = PlaneMode::RAW_PLANE;
    out_len = static_cast<uint16_t>(kPlaneBytes);
    if (out != nullptr) {
        for (uint32_t i = 0; i < kPlaneWords; ++i) {
            store_u32_le(out + i * 4u, words[i]);
        }
    }
}

inline bool decode_plane_rle64(
    const uint8_t* in,
    uint32_t in_len,
    PlaneMode mode,
    uint32_t words[kPlaneWords],
    std::string* err = nullptr
) {
    if (mode == PlaneMode::ALL_ZERO) {
        if (in_len != 0u) {
            if (err) *err = "ALL_ZERO plane has non-zero length";
            return false;
        }
        std::memset(words, 0, kPlaneBytes);
        return true;
    }
    if (mode == PlaneMode::ALL_ONE) {
        if (in_len != 0u) {
            if (err) *err = "ALL_ONE plane has non-zero length";
            return false;
        }
        std::memset(words, 0xFF, kPlaneBytes);
        return true;
    }
    if (mode == PlaneMode::RAW_PLANE) {
        if (in_len != kPlaneBytes) {
            if (err) *err = "RAW_PLANE length mismatch";
            return false;
        }
        for (uint32_t i = 0; i < kPlaneWords; ++i) {
            words[i] = load_u32_le(in + i * 4u);
        }
        return true;
    }
    if (mode != PlaneMode::RLE_WORDS) {
        if (err) *err = "invalid PlaneMode";
        return false;
    }

    uint32_t rd = 0u;
    uint32_t out_pos = 0u;
    while (rd < in_len) {
        const uint8_t op = in[rd++];
        const uint32_t tag = op >> 6u;
        const uint32_t cnt = (op & 0x3Fu) + 1u;
        if (out_pos + cnt > kPlaneWords) {
            if (err) *err = "RLE plane output overflow";
            return false;
        }
        if (tag == 0u) {
            for (uint32_t i = 0; i < cnt; ++i) words[out_pos++] = 0u;
        } else if (tag == 1u) {
            for (uint32_t i = 0; i < cnt; ++i) words[out_pos++] = 0xFFFFFFFFu;
        } else if (tag == 2u) {
            if (rd + cnt * 4u > in_len) {
                if (err) *err = "RLE literal run truncated";
                return false;
            }
            for (uint32_t i = 0; i < cnt; ++i) {
                words[out_pos++] = load_u32_le(in + rd);
                rd += 4u;
            }
        } else {
            if (rd + 4u > in_len) {
                if (err) *err = "RLE repeat word truncated";
                return false;
            }
            const uint32_t val = load_u32_le(in + rd);
            rd += 4u;
            for (uint32_t i = 0; i < cnt; ++i) words[out_pos++] = val;
        }
    }
    if (out_pos != kPlaneWords) {
        if (err) *err = "RLE plane did not decode exactly 64 words";
        return false;
    }
    return true;
}

// Host CPU reference encoder for 1 tile (bit-for-bit identical to GPU warp kernel).
inline uint32_t encode_tile_host(
    const uint8_t* raw_in,
    uint32_t raw_bytes,
    uint32_t tile_idx,
    DType dtype,
    uint8_t* packet_out
) {
    TileHeader hdr{};
    hdr.magic = kMagic;
    hdr.version = kVersion;
    hdr.dtype = static_cast<uint8_t>(dtype);
    hdr.tile_idx = tile_idx;
    hdr.raw_bytes = static_cast<uint16_t>(raw_bytes);
    hdr.raw_crc32 = compute_striped_crc32_host(raw_in, raw_bytes);

    if (dtype == DType::NVFP4_RAW || raw_bytes != kTileBytes) {
        hdr.mode = static_cast<uint8_t>(TileMode::RAW_BYPASS);
        hdr.payload_bytes = static_cast<uint16_t>(raw_bytes);
        hdr.wire_bytes = kHeaderBytes + raw_bytes;
        std::memcpy(packet_out, &hdr, kHeaderBytes);
        std::memcpy(packet_out + kHeaderBytes, raw_in, raw_bytes);
        const uint32_t aligned = align_up_128(hdr.wire_bytes);
        if (aligned > hdr.wire_bytes) {
            std::memset(packet_out + hdr.wire_bytes, 0, aligned - hdr.wire_bytes);
        }
        return hdr.wire_bytes;
    }

    uint32_t planes[kMaxPlanes][kPlaneWords];
    std::memset(planes, 0, sizeof(planes));
    uint8_t esc_buf[2048];
    std::memset(esc_buf, 0, sizeof(esc_buf));
    uint8_t exp_dict[7] = {};
    uint32_t num_planes = 0u;
    uint32_t esc_count = 0u;
    uint32_t esc_bytes = 0u;

    if (dtype == DType::BF16) {
        num_planes = kBf16Planes;
        uint32_t hist[256] = {};
        for (uint32_t i = 0; i < 2048u; ++i) {
            const uint16_t x = static_cast<uint16_t>(raw_in[2u * i]) |
                               (static_cast<uint16_t>(raw_in[2u * i + 1u]) << 8u);
            ++hist[rotl16_1(x) >> 8u];
        }
        for (uint32_t k = 0; k < 7u; ++k) {
            uint32_t best_cnt = 0u;
            uint32_t best_e = 0u;
            for (uint32_t e = 0; e < 256u; ++e) {
                if (hist[e] > best_cnt) {
                    best_cnt = hist[e];
                    best_e = e;
                }
            }
            exp_dict[k] = static_cast<uint8_t>(best_e);
            if (best_cnt > 0u) {
                hist[best_e] = 0u;
            }
        }
        for (uint32_t blk = 0; blk < 64u; ++blk) {
            for (uint32_t lane = 0; lane < 32u; ++lane) {
                const uint32_t idx = blk * 32u + lane;
                const uint16_t x = static_cast<uint16_t>(raw_in[2u * idx]) |
                                   (static_cast<uint16_t>(raw_in[2u * idx + 1u]) << 8u);
                const uint16_t r = rotl16_1(x);
                const uint8_t exp = static_cast<uint8_t>(r >> 8u);
                const uint8_t lo = static_cast<uint8_t>(r & 0xFFu);
                uint8_t code = 7u;
                for (uint8_t k = 0; k < 7u; ++k) {
                    if (exp == exp_dict[k]) {
                        code = k;
                        break;
                    }
                }
                if (code == 7u) {
                    esc_buf[esc_count++] = exp;
                }
                for (uint32_t b = 0; b < 3u; ++b) {
                    if ((code >> b) & 1u) planes[b][blk] |= (1u << lane);
                }
                for (uint32_t b = 0; b < 8u; ++b) {
                    if ((lo >> b) & 1u) planes[3u + b][blk] |= (1u << lane);
                }
            }
        }
        esc_bytes = esc_count;
    } else { // FP8_E4M3
        num_planes = kFp8Planes;
        uint32_t hist[16] = {};
        for (uint32_t i = 0; i < 4096u; ++i) {
            ++hist[rotl8_1(raw_in[i]) >> 4u];
        }
        for (uint32_t k = 0; k < 3u; ++k) {
            uint32_t best_cnt = 0u;
            uint32_t best_e = 0u;
            for (uint32_t e = 0; e < 16u; ++e) {
                if (hist[e] > best_cnt) {
                    best_cnt = hist[e];
                    best_e = e;
                }
            }
            exp_dict[k] = static_cast<uint8_t>(best_e);
            if (best_cnt > 0u) {
                hist[best_e] = 0u;
            }
        }
        for (uint32_t half = 0; half < 2u; ++half) {
            for (uint32_t blk = 0; blk < 64u; ++blk) {
                for (uint32_t lane = 0; lane < 32u; ++lane) {
                    const uint32_t idx = half * 2048u + blk * 32u + lane;
                    const uint8_t r = rotl8_1(raw_in[idx]);
                    const uint8_t exp4 = static_cast<uint8_t>(r >> 4u);
                    const uint8_t lo4 = static_cast<uint8_t>(r & 0x0Fu);
                    uint8_t code = 3u;
                    for (uint8_t k = 0; k < 3u; ++k) {
                        if (exp4 == exp_dict[k]) {
                            code = k;
                            break;
                        }
                    }
                    if (code == 3u) {
                        const uint32_t byte_pos = esc_count >> 1u;
                        if ((esc_count & 1u) == 0u) {
                            esc_buf[byte_pos] = exp4;
                        } else {
                            esc_buf[byte_pos] |= static_cast<uint8_t>(exp4 << 4u);
                        }
                        ++esc_count;
                    }
                    if (code & 1u) planes[half * 2u + 0u][blk] |= (1u << lane);
                    if ((code >> 1u) & 1u) planes[half * 2u + 1u][blk] |= (1u << lane);
                    for (uint32_t b = 0; b < 4u; ++b) {
                        if ((lo4 >> b) & 1u) planes[4u + half * 4u + b][blk] |= (1u << lane);
                    }
                }
            }
        }
        esc_bytes = (esc_count + 1u) >> 1u;
    }

    PlaneMode modes[kMaxPlanes] = {};
    uint16_t lens[kMaxPlanes] = {};
    uint32_t total_payload = esc_bytes;
    for (uint32_t p = 0; p < num_planes; ++p) {
        encode_plane_rle64(planes[p], nullptr, modes[p], lens[p]);
        total_payload += lens[p];
    }

    if (total_payload >= raw_bytes) {
        hdr.mode = static_cast<uint8_t>(TileMode::RAW_BYPASS);
        hdr.payload_bytes = static_cast<uint16_t>(raw_bytes);
        hdr.wire_bytes = kHeaderBytes + raw_bytes;
        std::memcpy(packet_out, &hdr, kHeaderBytes);
        std::memcpy(packet_out + kHeaderBytes, raw_in, raw_bytes);
        const uint32_t aligned = align_up_128(hdr.wire_bytes);
        if (aligned > hdr.wire_bytes) {
            std::memset(packet_out + hdr.wire_bytes, 0, aligned - hdr.wire_bytes);
        }
        return hdr.wire_bytes;
    }

    hdr.mode = static_cast<uint8_t>(TileMode::BITSHUFFLE_RLE);
    std::memcpy(hdr.exp_dict, exp_dict, sizeof(exp_dict));
    hdr.num_planes = static_cast<uint8_t>(num_planes);
    hdr.escape_count = static_cast<uint16_t>(esc_count);
    hdr.escape_bytes = static_cast<uint16_t>(esc_bytes);
    hdr.payload_bytes = static_cast<uint16_t>(total_payload);
    hdr.wire_bytes = kHeaderBytes + total_payload;

    uint32_t packed_modes = 0u;
    uint32_t off = kHeaderBytes;
    for (uint32_t p = 0; p < num_planes; ++p) {
        packed_modes |= (static_cast<uint32_t>(modes[p]) & 3u) << (2u * p);
        hdr.plane_lens[p] = lens[p];
        PlaneMode verify_m = PlaneMode::ALL_ZERO;
        uint16_t verify_l = 0u;
        encode_plane_rle64(planes[p], packet_out + off, verify_m, verify_l);
        off += lens[p];
    }
    if (esc_bytes > 0u) {
        std::memcpy(packet_out + off, esc_buf, esc_bytes);
        off += esc_bytes;
    }
    hdr.plane_modes = packed_modes;
    std::memcpy(packet_out, &hdr, kHeaderBytes);
    const uint32_t aligned = align_up_128(hdr.wire_bytes);
    if (aligned > hdr.wire_bytes) {
        std::memset(packet_out + hdr.wire_bytes, 0, aligned - hdr.wire_bytes);
    }
    return hdr.wire_bytes;
}

inline bool decode_tile_host(
    const uint8_t* packet_in,
    uint32_t packet_avail_bytes,
    uint32_t expected_tile_idx,
    DType expected_dtype,
    uint8_t* raw_out,
    uint32_t raw_out_cap,
    uint32_t& decoded_raw_bytes,
    std::string* err = nullptr
) {
    if (packet_avail_bytes < kHeaderBytes) {
        if (err) *err = "packet shorter than TileHeader";
        return false;
    }
    TileHeader hdr{};
    std::memcpy(&hdr, packet_in, kHeaderBytes);
    if (hdr.magic != kMagic) {
        if (err) *err = "bad GKV2 magic";
        return false;
    }
    if (hdr.version != kVersion) {
        if (err) *err = "unsupported GKV2 version";
        return false;
    }
    if (hdr.dtype != static_cast<uint8_t>(expected_dtype)) {
        if (err) *err = "dtype mismatch";
        return false;
    }
    if (hdr.tile_idx != expected_tile_idx) {
        if (err) *err = "tile_idx mismatch";
        return false;
    }
    if (hdr.raw_bytes == 0u || hdr.raw_bytes > kTileBytes || hdr.raw_bytes > raw_out_cap) {
        if (err) *err = "invalid raw_bytes";
        return false;
    }
    if (hdr.wire_bytes != kHeaderBytes + static_cast<uint32_t>(hdr.payload_bytes) ||
        hdr.wire_bytes > packet_avail_bytes || hdr.wire_bytes > kMaxWireBytes) {
        if (err) *err = "invalid wire_bytes / payload_bytes";
        return false;
    }

    const auto mode = static_cast<TileMode>(hdr.mode);
    if (mode == TileMode::RAW_BYPASS) {
        if (hdr.payload_bytes != hdr.raw_bytes) {
            if (err) *err = "RAW_BYPASS payload_bytes != raw_bytes";
            return false;
        }
        std::memcpy(raw_out, packet_in + kHeaderBytes, hdr.raw_bytes);
    } else if (mode == TileMode::BITSHUFFLE_RLE) {
        if (hdr.raw_bytes != kTileBytes) {
            if (err) *err = "BITSHUFFLE_RLE requires full 4096-byte tile";
            return false;
        }
        if (expected_dtype == DType::NVFP4_RAW) {
            if (err) *err = "NVFP4_RAW cannot use BITSHUFFLE_RLE";
            return false;
        }
        const uint32_t expected_planes =
            (expected_dtype == DType::BF16) ? kBf16Planes : kFp8Planes;
        if (hdr.num_planes != expected_planes) {
            if (err) *err = "unexpected num_planes";
            return false;
        }
        const uint32_t expected_esc_bytes =
            (expected_dtype == DType::BF16)
                ? static_cast<uint32_t>(hdr.escape_count)
                : ((static_cast<uint32_t>(hdr.escape_count) + 1u) >> 1u);
        if (hdr.escape_bytes != expected_esc_bytes) {
            if (err) *err = "escape_bytes != expected_esc_bytes";
            return false;
        }
        uint32_t sum_lens = hdr.escape_bytes;
        for (uint32_t p = 0; p < expected_planes; ++p) {
            sum_lens += hdr.plane_lens[p];
        }
        if (sum_lens != hdr.payload_bytes) {
            if (err) *err = "sum(plane_lens) + escape_bytes != payload_bytes";
            return false;
        }

        uint32_t planes[kMaxPlanes][kPlaneWords];
        uint32_t off = kHeaderBytes;
        for (uint32_t p = 0; p < expected_planes; ++p) {
            const auto pm = static_cast<PlaneMode>((hdr.plane_modes >> (2u * p)) & 3u);
            if (!decode_plane_rle64(packet_in + off, hdr.plane_lens[p], pm, planes[p], err)) {
                return false;
            }
            off += hdr.plane_lens[p];
        }
        const uint8_t* esc_ptr = packet_in + off;

        if (expected_dtype == DType::BF16) {
            uint32_t esc_rd = 0u;
            for (uint32_t blk = 0; blk < 64u; ++blk) {
                for (uint32_t lane = 0; lane < 32u; ++lane) {
                    uint8_t code = 0u;
                    for (uint32_t b = 0; b < 3u; ++b) {
                        code |= static_cast<uint8_t>(((planes[b][blk] >> lane) & 1u) << b);
                    }
                    uint8_t exp = 0u;
                    if (code < 7u) {
                        exp = hdr.exp_dict[code];
                    } else {
                        if (esc_rd >= hdr.escape_count) {
                            if (err) *err = "BF16 escape stream underrun";
                            return false;
                        }
                        exp = esc_ptr[esc_rd++];
                    }
                    uint8_t lo = 0u;
                    for (uint32_t b = 0; b < 8u; ++b) {
                        lo |= static_cast<uint8_t>(((planes[3u + b][blk] >> lane) & 1u) << b);
                    }
                    const uint16_t r = (static_cast<uint16_t>(exp) << 8u) | lo;
                    const uint16_t x = rotr16_1(r);
                    const uint32_t idx = blk * 32u + lane;
                    raw_out[2u * idx] = static_cast<uint8_t>(x & 0xFFu);
                    raw_out[2u * idx + 1u] = static_cast<uint8_t>(x >> 8u);
                }
            }
            if (esc_rd != hdr.escape_count) {
                if (err) *err = "BF16 trailing unused escapes";
                return false;
            }
        } else { // FP8_E4M3
            for (uint32_t k = 0; k < 3u; ++k) {
                if (hdr.exp_dict[k] >= 16u) {
                    if (err) *err = "FP8 exp_dict out of range";
                    return false;
                }
            }
            uint32_t esc_rd = 0u;
            for (uint32_t half = 0; half < 2u; ++half) {
                for (uint32_t blk = 0; blk < 64u; ++blk) {
                    for (uint32_t lane = 0; lane < 32u; ++lane) {
                        const uint8_t c0 =
                            static_cast<uint8_t>((planes[half * 2u + 0u][blk] >> lane) & 1u);
                        const uint8_t c1 =
                            static_cast<uint8_t>((planes[half * 2u + 1u][blk] >> lane) & 1u);
                        const uint8_t code = static_cast<uint8_t>(c0 | (c1 << 1u));
                        uint8_t exp4 = 0u;
                        if (code < 3u) {
                            exp4 = hdr.exp_dict[code];
                        } else {
                            if (esc_rd >= hdr.escape_count) {
                                if (err) *err = "FP8 escape stream underrun";
                                return false;
                            }
                            const uint8_t packed = esc_ptr[esc_rd >> 1u];
                            exp4 = (esc_rd & 1u) ? static_cast<uint8_t>(packed >> 4u)
                                                 : static_cast<uint8_t>(packed & 0x0Fu);
                            ++esc_rd;
                        }
                        uint8_t lo4 = 0u;
                        for (uint32_t b = 0; b < 4u; ++b) {
                            lo4 |= static_cast<uint8_t>(
                                ((planes[4u + half * 4u + b][blk] >> lane) & 1u) << b
                            );
                        }
                        const uint8_t r = static_cast<uint8_t>((exp4 << 4u) | lo4);
                        const uint32_t idx = half * 2048u + blk * 32u + lane;
                        raw_out[idx] = rotr8_1(r);
                    }
                }
            }
            if (esc_rd != hdr.escape_count) {
                if (err) *err = "FP8 trailing unused escapes";
                return false;
            }
        }
    } else {
        if (err) *err = "unknown TileMode";
        return false;
    }

    const uint32_t actual_crc = compute_striped_crc32_host(raw_out, hdr.raw_bytes);
    if (actual_crc != hdr.raw_crc32) {
        if (err) *err = "striped CRC32 mismatch";
        return false;
    }
    decoded_raw_bytes = hdr.raw_bytes;
    return true;
}

inline bool decode_slab_host(
    const uint8_t* host_slab,
    uint64_t host_slab_cap,
    const TileDirEntry* host_dir,
    uint32_t num_tiles,
    DType expected_dtype,
    std::vector<uint8_t>& decoded_out,
    uint64_t& total_wire_bytes_out,
    std::string* err = nullptr
) {
    uint64_t total_raw = 0u;
    uint64_t total_wire = 0u;
    for (uint32_t t = 0; t < num_tiles; ++t) {
        const auto& e = host_dir[t];
        if (e.raw_bytes == 0u || e.raw_bytes > kTileBytes) {
            if (err) *err = "dir entry raw_bytes out of range";
            return false;
        }
        if ((e.host_offset & (kAlignBytes - 1u)) != 0u) {
            if (err) *err = "dir entry host_offset not 128-byte aligned";
            return false;
        }
        const uint64_t aligned = align_up_128_u64(e.wire_bytes);
        if (e.wire_bytes < kHeaderBytes || e.wire_bytes > kMaxWireBytes ||
            e.host_offset > host_slab_cap || aligned > host_slab_cap - e.host_offset) {
            if (err) *err = "dir entry out of host_slab bounds";
            return false;
        }
        total_raw += e.raw_bytes;
        total_wire += e.wire_bytes;
    }

    decoded_out.resize(total_raw);
    uint64_t dst_off = 0u;
    for (uint32_t t = 0; t < num_tiles; ++t) {
        const auto& e = host_dir[t];
        uint32_t got_raw = 0u;
        if (!decode_tile_host(
                host_slab + e.host_offset,
                e.wire_bytes,
                t,
                expected_dtype,
                decoded_out.data() + dst_off,
                e.raw_bytes,
                got_raw,
                err
            )) {
            return false;
        }
        if (got_raw != e.raw_bytes) {
            if (err) *err = "decoded raw_bytes != dir entry raw_bytes";
            return false;
        }
        dst_off += got_raw;
    }
    total_wire_bytes_out = total_wire;
    return true;
}

// Realistic synthetic KV cache generators (deterministic PRNG, zero external deps).
inline uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31u);
}

// Realistic LLM BF16 KV cache distribution:
// - Narrow Gaussian activations per head/token (exponents clustered in ~6-7 values)
// - ~4% exact zeros / padding and ~0.5% attention-sink outliers (testing 127->128 cliff!)
inline void fill_realistic_bf16_kv(std::vector<uint8_t>& buf, uint64_t seed) {
    uint64_t rng = seed ^ 0xBF16CAFE12345678ull;
    const size_t n = buf.size() / 2u;
    for (size_t i = 0; i < n; ++i) {
        const uint64_t r1 = splitmix64(rng);
        const uint64_t r2 = splitmix64(rng);
        uint16_t bf = 0u;
        const uint32_t bucket = static_cast<uint32_t>(r1 & 1023u);
        if (bucket < 40u) {
            bf = (r2 & 1u) ? 0x8000u : 0x0000u; // exact +/- 0.0
        } else if (bucket < 46u) {
            const uint8_t exp = static_cast<uint8_t>(127u + (r2 & 3u));
            const uint8_t mant = static_cast<uint8_t>((r2 >> 4u) & 0x7Fu);
            const uint16_t sign = static_cast<uint16_t>((r2 >> 11u) & 1u);
            bf = static_cast<uint16_t>((sign << 15u) | (static_cast<uint16_t>(exp) << 7u) | mant);
        } else {
            static constexpr int8_t kOffsets[16] = {
                0, 0, 0, 0, 0, -1, -1, -1, 1, 1, 1, -2, -2, 2, -3, 3
            };
            const uint8_t exp = static_cast<uint8_t>(125 + kOffsets[(r1 >> 10u) & 15u]);
            const uint8_t mant = static_cast<uint8_t>((r2 >> 8u) & 0x7Fu);
            const uint16_t sign = static_cast<uint16_t>((r2 >> 15u) & 1u);
            bf = static_cast<uint16_t>((sign << 15u) | (static_cast<uint16_t>(exp) << 7u) | mant);
        }
        buf[2u * i] = static_cast<uint8_t>(bf & 0xFFu);
        buf[2u * i + 1u] = static_cast<uint8_t>(bf >> 8u);
    }
    if (buf.size() & 1u) {
        buf.back() = 0x5Au;
    }
}

// Realistic LLM FP8 E4M3 KV cache distribution (top-3 exponents cover ~87.5% of activations).
inline void fill_realistic_fp8_kv(std::vector<uint8_t>& buf, uint64_t seed) {
    uint64_t rng = seed ^ 0xF8E4E30012345678ull;
    static constexpr uint8_t kExpTable[16] = {
        6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 5, 5, 5, 8, 0
    };
    for (size_t i = 0; i < buf.size(); ++i) {
        const uint64_t r = splitmix64(rng);
        const uint8_t exp4 = kExpTable[r & 15u];
        const uint8_t mant3 = (exp4 == 0u) ? 0u : static_cast<uint8_t>((r >> 4u) & 7u);
        const uint8_t sign = static_cast<uint8_t>((r >> 7u) & 1u);
        buf[i] = static_cast<uint8_t>((sign << 7u) | (exp4 << 3u) | mant3);
    }
}

// Realistic NVFP4 KV payload (high-entropy 4-bit packed nibbles).
inline void fill_realistic_nvfp4_kv(std::vector<uint8_t>& buf, uint64_t seed) {
    uint64_t rng = seed ^ 0x4F4E564650340001ull;
    for (size_t i = 0; i < buf.size(); i += 8u) {
        const uint64_t r = splitmix64(rng);
        const size_t rem = (buf.size() - i < 8u) ? (buf.size() - i) : 8u;
        std::memcpy(buf.data() + i, &r, rem);
    }
}

} // namespace gkv2
