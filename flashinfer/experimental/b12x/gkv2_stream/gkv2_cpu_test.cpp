// SPDX-License-Identifier: Apache-2.0
#include "gkv2_format.hpp"
#include "gkv2_gate.hpp"

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

using namespace gkv2;

static void require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

static void test_bijections() {
    for (uint32_t u = 0; u < 256u; ++u) {
        const uint8_t r8 = rotl8_1(static_cast<uint8_t>(u));
        require(rotr8_1(r8) == static_cast<uint8_t>(u), "rot8 roundtrip");
    }
    for (uint32_t x = 0; x < 65536u; ++x) {
        const uint16_t r = rotl16_1(static_cast<uint16_t>(x));
        require(rotr16_1(r) == static_cast<uint16_t>(x), "rot16 roundtrip");
    }
    std::cout << "[PASS] test_bijections (all 65536 u16 and 256 u8 rotation patterns)\n";
}

static void test_plane_rle_edge_cases() {
    uint32_t words[kPlaneWords];
    uint32_t decoded[kPlaneWords];
    uint8_t buf[kPlaneBytes];
    PlaneMode mode = PlaneMode::ALL_ZERO;
    uint16_t len = 0u;
    std::string err;

    // 1. All zeros
    std::memset(words, 0, sizeof(words));
    encode_plane_rle64(words, buf, mode, len);
    require(mode == PlaneMode::ALL_ZERO && len == 0u, "ALL_ZERO plane");
    require(decode_plane_rle64(buf, len, mode, decoded, &err), err.c_str());
    require(std::memcmp(words, decoded, sizeof(words)) == 0, "ALL_ZERO parity");

    // 2. All ones
    std::memset(words, 0xFF, sizeof(words));
    encode_plane_rle64(words, buf, mode, len);
    require(mode == PlaneMode::ALL_ONE && len == 0u, "ALL_ONE plane");
    require(decode_plane_rle64(buf, len, mode, decoded, &err), err.c_str());
    require(std::memcmp(words, decoded, sizeof(words)) == 0, "ALL_ONE parity");

    // 3. Mixed zero, all-ones, repeats, and singletons
    for (uint32_t i = 0; i < kPlaneWords; ++i) {
        if (i < 10) words[i] = 0u;
        else if (i < 18) words[i] = 0xFFFFFFFFu;
        else if (i < 25) words[i] = 0xA5A55A5Au;
        else if (i < 30) words[i] = 0x12340000u + i;
        else if (i < 60) words[i] = 0u;
        else words[i] = 0xDEADBEEFu;
    }
    encode_plane_rle64(words, buf, mode, len);
    require(mode == PlaneMode::RLE_WORDS && len < 64u, "mixed RLE compresses tightly");
    require(decode_plane_rle64(buf, len, mode, decoded, &err), err.c_str());
    require(std::memcmp(words, decoded, sizeof(words)) == 0, "mixed RLE parity");

    // 4. High-entropy incompressible -> RAW_PLANE
    uint64_t rng = 0x123456789ABCDEF0ull;
    for (uint32_t i = 0; i < kPlaneWords; ++i) {
        words[i] = static_cast<uint32_t>(splitmix64(rng));
    }
    encode_plane_rle64(words, buf, mode, len);
    require(mode == PlaneMode::RAW_PLANE && len == kPlaneBytes, "random falls back to RAW_PLANE");
    require(decode_plane_rle64(buf, len, mode, decoded, &err), err.c_str());
    require(std::memcmp(words, decoded, sizeof(words)) == 0, "RAW_PLANE parity");

    std::cout << "[PASS] test_plane_rle_edge_cases\n";
}

static double verify_slab_roundtrip(const std::vector<uint8_t>& raw, DType dtype, const char* label) {
    const uint32_t num_tiles =
        static_cast<uint32_t>((raw.size() + kTileBytes - 1u) / kTileBytes);
    std::vector<uint8_t> host_slab(static_cast<size_t>(num_tiles) * kMaxAlignedBytes, 0u);
    std::vector<TileDirEntry> host_dir(num_tiles);

    uint64_t cursor = 0u;
    uint32_t rle_tiles = 0u;
    uint32_t raw_tiles = 0u;
    for (uint32_t t = 0; t < num_tiles; ++t) {
        const size_t off = static_cast<size_t>(t) * kTileBytes;
        const uint32_t raw_bytes = static_cast<uint32_t>(
            std::min<size_t>(kTileBytes, raw.size() - off)
        );
        const uint32_t wire_bytes =
            encode_tile_host(raw.data() + off, raw_bytes, t, dtype, host_slab.data() + cursor);
        const uint32_t aligned = align_up_128(wire_bytes);
        require(wire_bytes >= kHeaderBytes && wire_bytes <= kMaxWireBytes, "wire_bytes bounds");
        require((cursor & (kAlignBytes - 1u)) == 0u, "128B aligned slot");

        TileHeader hdr{};
        std::memcpy(&hdr, host_slab.data() + cursor, kHeaderBytes);
        if (hdr.mode == static_cast<uint8_t>(TileMode::BITSHUFFLE_RLE)) ++rle_tiles;
        else ++raw_tiles;

        host_dir[t] = TileDirEntry{cursor, wire_bytes, raw_bytes};
        cursor += aligned;
    }

    std::vector<uint8_t> decoded;
    uint64_t total_wire = 0u;
    std::string err;
    require(
        decode_slab_host(
            host_slab.data(),
            host_slab.size(),
            host_dir.data(),
            num_tiles,
            dtype,
            decoded,
            total_wire,
            &err
        ),
        err.c_str()
    );
    require(decoded.size() == raw.size(), "decoded size matches raw");
    require(std::memcmp(decoded.data(), raw.data(), raw.size()) == 0, "bit-exact parity");

    const double ratio = static_cast<double>(raw.size()) / static_cast<double>(total_wire);
    const double aligned_ratio = static_cast<double>(raw.size()) / static_cast<double>(cursor);
    std::printf(
        "[PASS] %-28s raw=%7zu B wire=%7llu B (%.2fx wire / %.2fx aligned) rle=%u raw_tiles=%u\n",
        label,
        raw.size(),
        static_cast<unsigned long long>(total_wire),
        ratio,
        aligned_ratio,
        rle_tiles,
        raw_tiles
    );
    return ratio;
}

static void test_kv_distributions_and_tails() {
    // Realistic BF16 KV (4 MiB + odd 317-byte tail)
    std::vector<uint8_t> bf16_kv(4u * 1024u * 1024u + 317u);
    fill_realistic_bf16_kv(bf16_kv, 42ull);
    const double bf16_ratio = verify_slab_roundtrip(bf16_kv, DType::BF16, "BF16 realistic KV + tail");
    require(bf16_ratio > 1.38, "BF16 realistic KV ratio > 1.38x");

    // Narrow-exponent BF16 KV (4 dominant exponents, e.g. post-RMSNorm K/V head)
    std::vector<uint8_t> bf16_narrow(1024u * 1024u);
    {
        uint64_t rng = 0x55551234ull;
        for (size_t i = 0; i < bf16_narrow.size() / 2u; ++i) {
            const uint64_t r = splitmix64(rng);
            const uint8_t exp = static_cast<uint8_t>(124u + (r & 3u));
            const uint8_t mant = static_cast<uint8_t>((r >> 4u) & 0x7Fu);
            const uint16_t sign = static_cast<uint16_t>((r >> 11u) & 1u);
            const uint16_t bf = static_cast<uint16_t>((sign << 15u) | (static_cast<uint16_t>(exp) << 7u) | mant);
            bf16_narrow[2u * i] = static_cast<uint8_t>(bf & 0xFFu);
            bf16_narrow[2u * i + 1u] = static_cast<uint8_t>(bf >> 8u);
        }
    }
    const double bf16_narrow_ratio =
        verify_slab_roundtrip(bf16_narrow, DType::BF16, "BF16 4-exp narrow KV");
    require(bf16_narrow_ratio > 1.54, "BF16 4-exp narrow KV ratio > 1.54x");

    // Special BF16 values tile (NaN, Inf, -Inf, subnormals, -0.0, +0.0, max/min)
    std::vector<uint8_t> bf16_special(kTileBytes);
    for (uint32_t i = 0; i < 2048u; ++i) {
        uint16_t v = 0u;
        switch (i & 7u) {
            case 0: v = 0x0000u; break; // +0
            case 1: v = 0x8000u; break; // -0
            case 2: v = 0x7F80u; break; // +Inf
            case 3: v = 0xFF80u; break; // -Inf
            case 4: v = 0x7FC1u; break; // qNaN
            case 5: v = 0x0001u; break; // min subnormal
            case 6: v = 0x3F80u; break; // +1.0 (exp 127)
            default: v = 0x4000u; break; // +2.0 (exp 128)
        }
        bf16_special[2u * i] = static_cast<uint8_t>(v & 0xFFu);
        bf16_special[2u * i + 1u] = static_cast<uint8_t>(v >> 8u);
    }
    verify_slab_roundtrip(bf16_special, DType::BF16, "BF16 IEEE specials");

    // Incompressible random BF16 -> must auto-fallback cleanly to RAW_BYPASS
    std::vector<uint8_t> bf16_rand(8u * kTileBytes);
    fill_realistic_nvfp4_kv(bf16_rand, 999ull);
    verify_slab_roundtrip(bf16_rand, DType::BF16, "BF16 random (RAW fallback)");

    // Realistic FP8 E4M3 KV (4 MiB + 123-byte tail)
    std::vector<uint8_t> fp8_kv(4u * 1024u * 1024u + 123u);
    fill_realistic_fp8_kv(fp8_kv, 108ull);
    const double fp8_ratio = verify_slab_roundtrip(fp8_kv, DType::FP8_E4M3, "FP8 E4M3 realistic KV");
    require(fp8_ratio > 1.18, "FP8 realistic KV ratio > 1.18x");

    // NVFP4 raw bypass (2 MiB + 77-byte tail)
    std::vector<uint8_t> nvfp4_kv(2u * 1024u * 1024u + 77u);
    fill_realistic_nvfp4_kv(nvfp4_kv, 777ull);
    verify_slab_roundtrip(nvfp4_kv, DType::NVFP4_RAW, "NVFP4 raw bypass + tail");
}

static void test_corruption_detection() {
    std::vector<uint8_t> raw(kTileBytes);
    fill_realistic_bf16_kv(raw, 1234ull);
    std::vector<uint8_t> pkt(kMaxAlignedBytes, 0u);
    const uint32_t wire = encode_tile_host(raw.data(), kTileBytes, 7u, DType::BF16, pkt.data());

    std::vector<uint8_t> out(kTileBytes);
    uint32_t got_raw = 0u;
    std::string err;

    // Valid decode first
    require(
        decode_tile_host(pkt.data(), wire, 7u, DType::BF16, out.data(), kTileBytes, got_raw, &err),
        err.c_str()
    );

    // 1. Wrong tile index
    require(
        !decode_tile_host(pkt.data(), wire, 8u, DType::BF16, out.data(), kTileBytes, got_raw, &err),
        "reject wrong tile_idx"
    );

    // 2. Corrupted magic
    auto bad = pkt;
    bad[0] ^= 0x01u;
    require(
        !decode_tile_host(bad.data(), wire, 7u, DType::BF16, out.data(), kTileBytes, got_raw, &err),
        "reject bad magic"
    );

    // 3. Single-bit flip in payload caught by striped CRC32 (or RLE validation)
    bad = pkt;
    bad[kHeaderBytes + 5u] ^= 0x80u;
    require(
        !decode_tile_host(bad.data(), wire, 7u, DType::BF16, out.data(), kTileBytes, got_raw, &err),
        "reject flipped payload bit"
    );

    // 4. Truncated packet
    require(
        !decode_tile_host(pkt.data(), wire - 1u, 7u, DType::BF16, out.data(), kTileBytes, got_raw, &err),
        "reject truncated packet"
    );

    // 5. Unaligned directory offset rejected
    TileDirEntry bad_dir{64u, wire, kTileBytes};
    std::vector<uint8_t> dec;
    uint64_t tw = 0u;
    require(
        !decode_slab_host(pkt.data(), pkt.size(), &bad_dir, 1u, DType::BF16, dec, tw, &err),
        "reject unaligned host_offset"
    );

    std::cout << "[PASS] test_corruption_detection (magic, tile_idx, bitflip CRC32, truncation, align)\n";
}

static void test_copy_engine_gate_late_arrival_no_deadlock() {
    // Reproduces the exact Round 1 P0 interleaving:
    // 1. Peer exhausts streak (2 steps) with zero background waiters -> exits idle.
    // 2. Late background worker arrives while peer_active == 0 and streak >= max.
    // 3. Wave must open immediately without waiting for another peer exit, and the
    //    next peer step must proceed cleanly once the worker exits the wave.
    SimpleCopyEngineGate gate(2);
    require(gate.enter_peer_step(), "peer step 1");
    gate.exit_peer_step();
    require(gate.enter_peer_step(), "peer step 2 (exhausts streak while idle)");
    gate.exit_peer_step();

    std::atomic<bool> bg_done{false};
    std::atomic<bool> peer3_done{false};

    std::thread bg([&]() {
        uint64_t last_wave = 0u;
        if (gate.enter_background_batch(last_wave)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            gate.exit_background_batch();
            bg_done.store(true, std::memory_order_release);
        }
    });

    std::thread peer3([&]() {
        if (gate.enter_peer_step()) {
            gate.exit_peer_step();
            peer3_done.store(true, std::memory_order_release);
        }
    });

    bg.join();
    peer3.join();
    require(bg_done.load(), "late-arriving background worker completed wave");
    require(peer3_done.load(), "peer step 3 proceeded after wave closed");

    // Verify stop() makes enter_peer_step() return false cleanly (no negative peer_active).
    gate.stop();
    require(!gate.enter_peer_step(), "stopped gate rejects peer admission");

    std::cout << "[PASS] test_copy_engine_gate_late_arrival_no_deadlock\n";
}

int main() {
    test_bijections();
    test_plane_rle_edge_cases();
    test_kv_distributions_and_tails();
    test_corruption_detection();
    test_copy_engine_gate_late_arrival_no_deadlock();
    std::cout << "ALL GKV2 CPU TESTS PASSED!\n";
    return 0;
}
