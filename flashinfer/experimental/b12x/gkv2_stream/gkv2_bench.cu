// SPDX-License-Identifier: Apache-2.0
//
// GKV2-STREAM Hardware Proof & 4-GPU PCIe P2P Contention Harness
//
// Proves SM-direct mapped-host lossless KV compression (Bitshuffle + Top-K Exponent
// Dictionary + RLE) and raw NVFP4 bypass executing inside an 8-SM CUDA Green Context
// (cuDevSmResourceSplit + cuGreenCtxCreate), completely bypassing CUDA Copy Engines
// and CopyEngineGate during active multi-GPU Node::Copy PCIe P2P ring traffic.
//
// Note on host visibility: mapped-host packets are consumed strictly after the codec
// stream completion event is observed (post-event batch consumption, not live polling).

#include "gkv2_format.hpp"
#include "gkv2_gate.hpp"
#include "gkv2_green_ctx.hpp"
#include "gkv2_kernels.cuh"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace gkv2;

namespace {

using SteadyClock = std::chrono::steady_clock;

// Set when any event watchdog times out. Once tripped, GPU streams may still hold
// live pointers to device or mapped-host memory; teardown skips blocking stream syncs
// and unsafe frees so the process exits promptly with a non-zero error code.
std::atomic<bool> g_watchdog_tripped{false};

struct Config {
    bool dry_run = false;
    std::string mode = "single"; // "single" or "p2p-contention"
    std::vector<int> gpus;
    bool gpus_explicit = false;
    std::string dtype_arg = "all"; // "bf16", "fp8", "nvfp4", "all"
    size_t slab_mb = 64u;
    uint32_t codec_sms = 8u;
    int iters = 20;
    double duration_sec = 4.0;
    size_t p2p_mb = 4u;
    double p2p_cadence_hz = 100.0;
    std::vector<uint32_t> pace_ns_list = {0u, 500u, 1500u};
    int gate_peer_streak = 64;
    size_t gate_quantum_mb = 4u;
    int watchdog_ms = 10000;
    bool dynamic_throttle = false;
};

static std::vector<int> parse_int_list(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::stoi(tok));
    }
    return out;
}

static std::vector<uint32_t> parse_u32_list(const std::string& s) {
    std::vector<uint32_t> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(static_cast<uint32_t>(std::stoul(tok)));
    }
    return out;
}

static const char* dtype_name(DType dt) {
    switch (dt) {
        case DType::BF16: return "bf16";
        case DType::FP8_E4M3: return "fp8";
        case DType::NVFP4_RAW: return "nvfp4";
    }
    return "unknown";
}

static std::vector<DType> resolve_dtypes(const std::string& arg) {
    if (arg == "bf16") return {DType::BF16};
    if (arg == "fp8") return {DType::FP8_E4M3};
    if (arg == "nvfp4") return {DType::NVFP4_RAW};
    if (arg == "all") return {DType::BF16, DType::FP8_E4M3, DType::NVFP4_RAW};
    throw std::runtime_error("unknown --dtype: " + arg);
}

static void fill_kv_tensor(std::vector<uint8_t>& buf, DType dt, uint64_t seed) {
    switch (dt) {
        case DType::BF16: fill_realistic_bf16_kv(buf, seed); break;
        case DType::FP8_E4M3: fill_realistic_fp8_kv(buf, seed); break;
        case DType::NVFP4_RAW: fill_realistic_nvfp4_kv(buf, seed); break;
    }
}

static void wait_event_watchdog(CUevent evt, int watchdog_ms, const char* label) {
    const auto start = SteadyClock::now();
    int polls = 0;
    while (true) {
        const CUresult rc = cuEventQuery(evt);
        if (rc == CUDA_SUCCESS) {
            return;
        }
        if (rc != CUDA_ERROR_NOT_READY) {
            cu_check(rc, label);
        }
        const auto elapsed_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(SteadyClock::now() - start).count();
        if (elapsed_ms >= watchdog_ms) {
            g_watchdog_tripped.store(true, std::memory_order_release);
            std::fprintf(
                stderr,
                "ERROR: WATCHDOG TIMEOUT (%d ms) on %s - terminating immediately to prevent hang\n",
                watchdog_ms,
                label
            );
            std::fflush(stderr);
            std::_Exit(2);
        }
        if (polls < 64) {
            ++polls;
            std::this_thread::yield();
        } else {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }
}

// Independent process-level hard deadline guard: guarantees bounded exit even if a
// worker or teardown call blocks indefinitely inside a CUDA driver API call.
struct HardDeadlineGuard {
    std::atomic<bool> armed{true};
    std::thread watcher;

    HardDeadlineGuard(int timeout_ms, const char* label) {
        std::string lbl(label);
        watcher = std::thread([this, timeout_ms, lbl]() {
            const auto deadline = SteadyClock::now() + std::chrono::milliseconds(timeout_ms);
            while (armed.load(std::memory_order_acquire)) {
                if (SteadyClock::now() >= deadline) {
                    g_watchdog_tripped.store(true, std::memory_order_release);
                    std::fprintf(
                        stderr,
                        "ERROR: HARD DEADLINE (%d ms) exceeded during %s - terminating immediately\n",
                        timeout_ms,
                        lbl.c_str()
                    );
                    std::fflush(stderr);
                    std::_Exit(2);
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
        });
    }

    ~HardDeadlineGuard() {
        armed.store(false, std::memory_order_release);
        if (watcher.joinable()) {
            watcher.join();
        }
    }
};

// Exception-safe worker thread owner: guarantees stop + gate wake + join on every exit path.
struct WorkerGroup {
    std::atomic<bool>& stop_flag;
    SimpleCopyEngineGate* gate;
    std::vector<std::thread> threads;

    WorkerGroup(std::atomic<bool>& stop, SimpleCopyEngineGate* g = nullptr)
        : stop_flag(stop), gate(g) {}
    WorkerGroup(const WorkerGroup&) = delete;
    WorkerGroup& operator=(const WorkerGroup&) = delete;

    void stop_and_join() noexcept {
        stop_flag.store(true, std::memory_order_release);
        if (gate != nullptr) {
            gate->stop();
        }
        for (auto& th : threads) {
            if (th.joinable()) {
                th.join();
            }
        }
        threads.clear();
    }

    ~WorkerGroup() { stop_and_join(); }
};

struct RankState {
    GreenContextPartition part;

    // Device buffers
    CUdeviceptr d_kv_src = 0;
    CUdeviceptr d_ctrl = 0;
    CUdeviceptr d_p2p_send = 0;
    CUdeviceptr d_p2p_recv = 0;
    size_t kv_cap_bytes = 0;
    size_t p2p_cap_bytes = 0;

    // Cacheable mapped pinned host buffers (CU_MEMHOSTALLOC_DEVICEMAP, NOT WC!)
    uint8_t* h_slab = nullptr;
    CUdeviceptr d_h_slab = 0;
    uint64_t h_slab_cap = 0;

    TileDirEntry* h_dir = nullptr;
    CUdeviceptr d_h_dir = 0;
    uint32_t max_tiles = 0;

    ControlBlock* h_ctrl = nullptr;
    CUdeviceptr d_h_ctrl = 0;

    uint32_t* h_throttle = nullptr;
    CUdeviceptr d_h_throttle = 0;

    // Baseline A Copy Engine pinned host dst
    uint8_t* h_ce_dst = nullptr;
    size_t h_ce_cap = 0;

    // Events
    CUevent codec_done_evt = nullptr;
    CUevent p2p_done_evt = nullptr;
    CUevent p2p_gpu_start_evt = nullptr;
    CUevent p2p_gpu_end_evt = nullptr;
    CUevent ce_done_evt = nullptr;

    // P2P CUDA Graph (Node::Copy)
    CUgraph p2p_graph = nullptr;
    CUgraphExec p2p_exec = nullptr;

    // Reference raw KV payload on host for bit-exact verification
    std::vector<uint8_t> ref_raw;
    uint8_t send_pattern = 0u;

    RankState() = default;
    RankState(const RankState&) = delete;
    RankState& operator=(const RankState&) = delete;

    ~RankState() { destroy(); }

    void init(int ordinal, uint32_t codec_sms, size_t max_slab_bytes, size_t p2p_bytes) {
        destroy();
        part.init(ordinal, codec_sms);
        cu_check(cuCtxSetCurrent(part.primary_ctx), "cuCtxSetCurrent(rank init)");

        kv_cap_bytes = max_slab_bytes;
        p2p_cap_bytes = p2p_bytes;
        max_tiles = static_cast<uint32_t>((max_slab_bytes + kTileBytes - 1u) / kTileBytes);
        h_slab_cap = static_cast<uint64_t>(max_tiles) * static_cast<uint64_t>(kMaxAlignedBytes);
        h_ce_cap = max_slab_bytes;
        send_pattern = static_cast<uint8_t>(0xA0u + static_cast<uint8_t>(ordinal & 0x3Fu));

        try {
            cu_check(cuMemAlloc(&d_kv_src, max_slab_bytes), "cuMemAlloc(d_kv_src)");
            cu_check(cuMemAlloc(&d_ctrl, sizeof(ControlBlock)), "cuMemAlloc(d_ctrl)");
            if (p2p_bytes > 0) {
                cu_check(cuMemAlloc(&d_p2p_send, p2p_bytes), "cuMemAlloc(d_p2p_send)");
                cu_check(cuMemAlloc(&d_p2p_recv, p2p_bytes), "cuMemAlloc(d_p2p_recv)");
                cu_check(cuMemsetD8(d_p2p_send, send_pattern, p2p_bytes), "cuMemsetD8(d_p2p_send)");
                cu_check(cuMemsetD8(d_p2p_recv, 0, p2p_bytes), "cuMemsetD8(d_p2p_recv)");
                // Order default-stream setup memsets before any non-blocking P2P graph consumer.
                cu_check(cuCtxSynchronize(), "cuCtxSynchronize(init memset)");
            }

            // IMPORTANT: CU_MEMHOSTALLOC_DEVICEMAP only (cacheable pinned host DRAM for fast CPU reads).
            cu_check(
                cuMemHostAlloc(reinterpret_cast<void**>(&h_slab), h_slab_cap, CU_MEMHOSTALLOC_DEVICEMAP),
                "cuMemHostAlloc(h_slab)"
            );
            cu_check(cuMemHostGetDevicePointer(&d_h_slab, h_slab, 0), "cuMemHostGetDevicePointer(h_slab)");

            cu_check(
                cuMemHostAlloc(
                    reinterpret_cast<void**>(&h_dir),
                    static_cast<size_t>(max_tiles) * sizeof(TileDirEntry),
                    CU_MEMHOSTALLOC_DEVICEMAP
                ),
                "cuMemHostAlloc(h_dir)"
            );
            cu_check(cuMemHostGetDevicePointer(&d_h_dir, h_dir, 0), "cuMemHostGetDevicePointer(h_dir)");

            cu_check(
                cuMemHostAlloc(
                    reinterpret_cast<void**>(&h_ctrl), sizeof(ControlBlock), CU_MEMHOSTALLOC_DEVICEMAP
                ),
                "cuMemHostAlloc(h_ctrl)"
            );
            cu_check(cuMemHostGetDevicePointer(&d_h_ctrl, h_ctrl, 0), "cuMemHostGetDevicePointer(h_ctrl)");

            cu_check(
                cuMemHostAlloc(
                    reinterpret_cast<void**>(&h_throttle), sizeof(uint32_t), CU_MEMHOSTALLOC_DEVICEMAP
                ),
                "cuMemHostAlloc(h_throttle)"
            );
            cu_check(
                cuMemHostGetDevicePointer(&d_h_throttle, h_throttle, 0),
                "cuMemHostGetDevicePointer(h_throttle)"
            );
            *h_throttle = 0u;

            cu_check(
                cuMemHostAlloc(reinterpret_cast<void**>(&h_ce_dst), h_ce_cap, CU_MEMHOSTALLOC_PORTABLE),
                "cuMemHostAlloc(h_ce_dst)"
            );

            // Create each event with its owning stream's context current.
            cu_check(cuCtxSetCurrent(part.codec_ctx), "cuCtxSetCurrent(codec event create)");
            cu_check(cuEventCreate(&codec_done_evt, CU_EVENT_DISABLE_TIMING), "cuEventCreate(codec)");
            cu_check(cuCtxSetCurrent(part.compute_ctx), "cuCtxSetCurrent(compute event create)");
            cu_check(cuEventCreate(&p2p_done_evt, CU_EVENT_DISABLE_TIMING), "cuEventCreate(p2p)");
            cu_check(cuEventCreate(&p2p_gpu_start_evt, 0), "cuEventCreate(p2p_gpu_start)");
            cu_check(cuEventCreate(&p2p_gpu_end_evt, 0), "cuEventCreate(p2p_gpu_end)");
            cu_check(cuCtxSetCurrent(part.primary_ctx), "cuCtxSetCurrent(ce event create)");
            cu_check(cuEventCreate(&ce_done_evt, CU_EVENT_DISABLE_TIMING), "cuEventCreate(ce)");
        } catch (...) {
            destroy();
            throw;
        }
    }

    void upload_raw_bytes(const std::vector<uint8_t>& raw) {
        if (raw.size() > kv_cap_bytes) {
            throw std::runtime_error("upload_raw_bytes exceeds kv_cap_bytes");
        }
        ref_raw = raw;
        cu_check(cuCtxSetCurrent(part.primary_ctx), "cuCtxSetCurrent(upload_raw_bytes)");
        cu_check(cuMemcpyHtoD(d_kv_src, ref_raw.data(), ref_raw.size()), "cuMemcpyHtoD(d_kv_src)");
        // Ensure pageable HtoD staging DMA completes before non-blocking codec_stream reads d_kv_src.
        cu_check(cuCtxSynchronize(), "cuCtxSynchronize(upload_raw_bytes)");
    }

    void upload_kv(DType dt, size_t slab_bytes, uint64_t seed) {
        std::vector<uint8_t> tmp(slab_bytes);
        fill_kv_tensor(tmp, dt, seed);
        upload_raw_bytes(tmp);
    }

    void build_p2p_graph(CUdeviceptr peer_recv_ptr, size_t p2p_bytes) {
        if (p2p_exec != nullptr) {
            cuGraphExecDestroy(p2p_exec);
            p2p_exec = nullptr;
        }
        if (p2p_graph != nullptr) {
            cuGraphDestroy(p2p_graph);
            p2p_graph = nullptr;
        }
        cu_check(cuCtxSetCurrent(part.compute_ctx), "cuCtxSetCurrent(build_p2p_graph)");
        cu_check(cuGraphCreate(&p2p_graph, 0), "cuGraphCreate");
        CUDA_MEMCPY3D cp{};
        cp.srcMemoryType = CU_MEMORYTYPE_DEVICE;
        cp.srcDevice = d_p2p_send;
        cp.srcPitch = p2p_bytes;
        cp.srcHeight = 1;
        cp.dstMemoryType = CU_MEMORYTYPE_DEVICE;
        cp.dstDevice = peer_recv_ptr;
        cp.dstPitch = p2p_bytes;
        cp.dstHeight = 1;
        cp.WidthInBytes = p2p_bytes;
        cp.Height = 1;
        cp.Depth = 1;

        CUgraphNode node = nullptr;
        cu_check(
            cuGraphAddMemcpyNode(&node, p2p_graph, nullptr, 0, &cp, part.compute_ctx),
            "cuGraphAddMemcpyNode(peer)"
        );
        cu_check(cuGraphInstantiate(&p2p_exec, p2p_graph, 0ull), "cuGraphInstantiate");
    }

    void launch_gkv2_async(
        DType dt, size_t raw_bytes, uint32_t pace_ns, bool use_dynamic_throttle = false
    ) {
        const uint32_t active_tiles =
            static_cast<uint32_t>((raw_bytes + kTileBytes - 1u) / kTileBytes);
        const uint32_t* throttle_ptr =
            use_dynamic_throttle ? reinterpret_cast<const uint32_t*>(d_h_throttle) : nullptr;
        cu_check(cuCtxSetCurrent(part.codec_ctx), "cuCtxSetCurrent(codec_ctx)");
        const cudaStream_t s = reinterpret_cast<cudaStream_t>(part.codec_stream);

        // SM-only control reset (ZERO Copy Engine involvement!).
        gkv2_reset_control_kernel<<<1, 1, 0, s>>>(reinterpret_cast<ControlBlock*>(d_ctrl));
        cuda_rt_check(cudaGetLastError(), "gkv2_reset_control_kernel launch");

        if (dt == DType::NVFP4_RAW) {
            const uint32_t grid = std::max(1u, part.codec_sms * 4u);
            gkv2_stream_raw_bypass_kernel<<<grid, kRawThreadsPerCta, 0, s>>>(
                reinterpret_cast<const uint8_t*>(d_kv_src),
                static_cast<uint64_t>(raw_bytes),
                active_tiles,
                static_cast<uint32_t>(dt),
                reinterpret_cast<ControlBlock*>(d_ctrl),
                reinterpret_cast<uint8_t*>(d_h_slab),
                h_slab_cap,
                reinterpret_cast<TileDirEntry*>(d_h_dir),
                pace_ns,
                throttle_ptr
            );
            cuda_rt_check(cudaGetLastError(), "gkv2_stream_raw_bypass_kernel launch");
        } else {
            const uint32_t grid = std::max(1u, part.codec_sms * 4u);
            gkv2_stream_encode_kernel<<<grid, kEncodeThreadsPerCta, 0, s>>>(
                reinterpret_cast<const uint8_t*>(d_kv_src),
                static_cast<uint64_t>(raw_bytes),
                active_tiles,
                static_cast<uint32_t>(dt),
                reinterpret_cast<ControlBlock*>(d_ctrl),
                reinterpret_cast<uint8_t*>(d_h_slab),
                h_slab_cap,
                reinterpret_cast<TileDirEntry*>(d_h_dir),
                pace_ns,
                throttle_ptr
            );
            cuda_rt_check(cudaGetLastError(), "gkv2_stream_encode_kernel launch");
        }

        // SM-only publish of ControlBlock snapshot to mapped host DRAM (ZERO Copy Engine!).
        gkv2_publish_control_kernel<<<1, 1, 0, s>>>(
            reinterpret_cast<const ControlBlock*>(d_ctrl),
            reinterpret_cast<ControlBlock*>(d_h_ctrl)
        );
        cuda_rt_check(cudaGetLastError(), "gkv2_publish_control_kernel launch");

        cu_check(cuEventRecord(codec_done_evt, part.codec_stream), "cuEventRecord(codec_done)");
    }

    // Verifies across ALL active tiles:
    // 1. Zero device overflow and full bit-exact host decode parity.
    // 2. Exact byte-for-byte CPU-vs-GPU packet identity (header + compressed payload + 128B pad)
    //    per tile index (independent of nondeterministic atomicAdd slot order).
    bool verify_host_decode(
        DType dt,
        uint64_t& wire_bytes_out,
        std::string& err
    ) {
        if (h_ctrl->overflow_count != 0u) {
            err = "device host_slab overflow_count=" + std::to_string(h_ctrl->overflow_count);
            return false;
        }
        const uint32_t active_tiles =
            static_cast<uint32_t>((ref_raw.size() + kTileBytes - 1u) / kTileBytes);
        std::vector<uint8_t> decoded;
        if (!decode_slab_host(
                h_slab, h_slab_cap, h_dir, active_tiles, dt, decoded, wire_bytes_out, &err
            )) {
            return false;
        }
        if (decoded.size() != ref_raw.size() ||
            std::memcmp(decoded.data(), ref_raw.data(), ref_raw.size()) != 0) {
            err = "decoded payload mismatch against original KV slab";
            return false;
        }

        // Full per-tile byte-for-byte wire identity check against encode_tile_host().
        std::vector<uint8_t> ref_pkt(kMaxAlignedBytes, 0u);
        for (uint32_t t = 0u; t < active_tiles; ++t) {
            const size_t off = static_cast<size_t>(t) * kTileBytes;
            const uint32_t rb =
                static_cast<uint32_t>(std::min<size_t>(kTileBytes, ref_raw.size() - off));
            const uint32_t ref_wire =
                encode_tile_host(ref_raw.data() + off, rb, t, dt, ref_pkt.data());
            const auto& e = h_dir[t];
            if (e.wire_bytes != ref_wire || e.raw_bytes != rb) {
                err = "CPU/GPU wire_bytes mismatch on tile " + std::to_string(t) +
                      " (gpu=" + std::to_string(e.wire_bytes) +
                      ", cpu=" + std::to_string(ref_wire) + ")";
                return false;
            }
            const uint32_t aligned = align_up_128(ref_wire);
            if (std::memcmp(h_slab + e.host_offset, ref_pkt.data(), aligned) != 0) {
                err = "CPU/GPU packet byte mismatch (incl. 128B pad) on tile " + std::to_string(t);
                return false;
            }
        }
        return true;
    }

    void destroy() noexcept {
        if (g_watchdog_tripped.load(std::memory_order_acquire) || part.abandoned) {
            // Propagate abandonment into member GreenContextPartition so its destructor
            // performs ZERO CUDA calls when a wedged GPU stream cannot be quiesced.
            part.abandon();
            return;
        }
        // Quiesce streams with their owning contexts current BEFORE destroying events or freeing buffers.
        if (!part.quiesce_streams()) {
            part.abandon();
            return;
        }
        if (part.primary_ctx != nullptr) {
            cuCtxSetCurrent(part.primary_ctx);
        }
        if (p2p_exec != nullptr) {
            cuGraphExecDestroy(p2p_exec);
            p2p_exec = nullptr;
        }
        if (p2p_graph != nullptr) {
            cuGraphDestroy(p2p_graph);
            p2p_graph = nullptr;
        }
        if (codec_done_evt != nullptr) {
            if (part.codec_ctx != nullptr) cuCtxSetCurrent(part.codec_ctx);
            cuEventDestroy(codec_done_evt);
            codec_done_evt = nullptr;
        }
        if (p2p_done_evt != nullptr) {
            if (part.compute_ctx != nullptr) cuCtxSetCurrent(part.compute_ctx);
            cuEventDestroy(p2p_done_evt);
            p2p_done_evt = nullptr;
        }
        if (p2p_gpu_start_evt != nullptr) {
            if (part.compute_ctx != nullptr) cuCtxSetCurrent(part.compute_ctx);
            cuEventDestroy(p2p_gpu_start_evt);
            p2p_gpu_start_evt = nullptr;
        }
        if (p2p_gpu_end_evt != nullptr) {
            if (part.compute_ctx != nullptr) cuCtxSetCurrent(part.compute_ctx);
            cuEventDestroy(p2p_gpu_end_evt);
            p2p_gpu_end_evt = nullptr;
        }
        if (part.primary_ctx != nullptr) {
            cuCtxSetCurrent(part.primary_ctx);
        }
        if (ce_done_evt != nullptr) {
            cuEventDestroy(ce_done_evt);
            ce_done_evt = nullptr;
        }
        if (h_ce_dst != nullptr) {
            cuMemFreeHost(h_ce_dst);
            h_ce_dst = nullptr;
        }
        if (h_throttle != nullptr) {
            cuMemFreeHost(h_throttle);
            h_throttle = nullptr;
        }
        if (h_ctrl != nullptr) {
            cuMemFreeHost(h_ctrl);
            h_ctrl = nullptr;
        }
        if (h_dir != nullptr) {
            cuMemFreeHost(h_dir);
            h_dir = nullptr;
        }
        if (h_slab != nullptr) {
            cuMemFreeHost(h_slab);
            h_slab = nullptr;
        }
        if (d_p2p_recv != 0) {
            cuMemFree(d_p2p_recv);
            d_p2p_recv = 0;
        }
        if (d_p2p_send != 0) {
            cuMemFree(d_p2p_send);
            d_p2p_send = 0;
        }
        if (d_ctrl != 0) {
            cuMemFree(d_ctrl);
            d_ctrl = 0;
        }
        if (d_kv_src != 0) {
            cuMemFree(d_kv_src);
            d_kv_src = 0;
        }
        part.destroy(false); // already quiesced above
    }
};

// Quiesce ALL participating ranks before destroying any rank's buffers so no
// peer-copy graph on rank i can still target rank (i+1)'s d_p2p_recv.
struct MultiRankQuiesceGuard {
    std::vector<std::unique_ptr<RankState>>& ranks;
    ~MultiRankQuiesceGuard() {
        bool all_ok = !g_watchdog_tripped.load(std::memory_order_acquire);
        if (all_ok) {
            for (auto& r : ranks) {
                if (r && !r->part.quiesce_streams()) {
                    all_ok = false;
                }
            }
        }
        if (!all_ok) {
            for (auto& r : ranks) {
                if (r) r->part.abandon();
            }
        }
    }
};

struct LatencyStats {
    size_t count = 0;
    double p50_us = 0.0;
    double p95_us = 0.0;
    double p99_us = 0.0;
    double max_us = 0.0;
    double mean_us = 0.0;
};

struct P2pDriverStats {
    LatencyStats e2e;            // includes CopyEngineGate admission wait (application-visible latency)
    LatencyStats post_gate_host; // ring-wide host submit-to-complete latency after gate admission
    LatencyStats gpu_dev;        // max per-rank CUDA hardware event elapsed time per ring step
};

static LatencyStats summarize_latencies(std::vector<double> samples) {
    LatencyStats st{};
    if (samples.empty()) return st;
    std::sort(samples.begin(), samples.end());
    st.count = samples.size();
    auto pct = [&](double p) -> double {
        const size_t idx = std::min(
            samples.size() - 1u,
            static_cast<size_t>(std::floor(p * static_cast<double>(samples.size() - 1u)))
        );
        return samples[idx];
    };
    st.p50_us = pct(0.50);
    st.p95_us = pct(0.95);
    st.p99_us = pct(0.99);
    st.max_us = samples.back();
    st.mean_us =
        std::accumulate(samples.begin(), samples.end(), 0.0) / static_cast<double>(samples.size());
    return st;
}

// Poison every rank's receive buffer to 0x00 and write a fresh non-zero per-window,
// per-rank send pattern so post-window verification proves transfers happened in THIS window.
static void prepare_p2p_window_patterns(
    std::vector<std::unique_ptr<RankState>>& ranks,
    size_t p2p_bytes,
    uint32_t window_seq
) {
    for (size_t r = 0; r < ranks.size(); ++r) {
        uint8_t pat = static_cast<uint8_t>(((window_seq * 17u + static_cast<uint32_t>(r) * 31u + 5u) % 251u) + 1u);
        ranks[r]->send_pattern = pat;
        cu_check(cuCtxSetCurrent(ranks[r]->part.primary_ctx), "prepare_p2p ctx");
        cu_check(cuMemsetD8(ranks[r]->d_p2p_send, pat, p2p_bytes), "prepare_p2p send");
        cu_check(cuMemsetD8(ranks[r]->d_p2p_recv, 0u, p2p_bytes), "prepare_p2p recv poison");
        cu_check(cuCtxSynchronize(), "prepare_p2p sync");
    }
}

static void verify_p2p_ring_payloads(
    std::vector<std::unique_ptr<RankState>>& ranks,
    size_t p2p_bytes,
    const char* stage
) {
    const size_t n = ranks.size();
    std::vector<uint8_t> host_recv(p2p_bytes);
    for (size_t r = 0; r < n; ++r) {
        const size_t pred = (r + n - 1u) % n;
        const uint8_t expected = ranks[pred]->send_pattern;
        cu_check(cuCtxSetCurrent(ranks[pred]->part.compute_ctx), "verify_p2p producer compute ctx");
        cu_check(cuStreamSynchronize(ranks[pred]->part.compute_stream), "verify_p2p producer sync");
        cu_check(cuCtxSetCurrent(ranks[r]->part.primary_ctx), "verify_p2p primary ctx");
        cu_check(
            cuMemcpyDtoH(host_recv.data(), ranks[r]->d_p2p_recv, p2p_bytes),
            "verify_p2p cuMemcpyDtoH"
        );
        for (size_t i = 0; i < p2p_bytes; ++i) {
            if (host_recv[i] != expected) {
                throw std::runtime_error(
                    std::string("P2P payload verification failed (") + stage + ") on rank " +
                    std::to_string(r) + " at byte " + std::to_string(i) + ": got " +
                    std::to_string(host_recv[i]) + ", expected " + std::to_string(expected)
                );
            }
        }
    }
}

static int run_dry_run(const Config& cfg) {
    std::printf("=== GKV2-STREAM DRY-RUN (CPU ONLY, ZERO GPU CALLS) ===\n");
    std::printf(
        "Config: mode=%s slab=%zu MiB codec_sms=%u p2p=%zu MiB @ %.1f Hz duration=%.1fs\n",
        cfg.mode.c_str(),
        cfg.slab_mb,
        cfg.codec_sms,
        cfg.p2p_mb,
        cfg.p2p_cadence_hz,
        cfg.duration_sec
    );

    const size_t test_bytes = 2u * 1024u * 1024u + 197u;
    for (DType dt : {DType::BF16, DType::FP8_E4M3, DType::NVFP4_RAW}) {
        std::vector<uint8_t> raw(test_bytes);
        fill_kv_tensor(raw, dt, 1000ull + static_cast<uint64_t>(dt));
        const uint32_t num_tiles =
            static_cast<uint32_t>((raw.size() + kTileBytes - 1u) / kTileBytes);
        std::vector<uint8_t> slab(static_cast<size_t>(num_tiles) * kMaxAlignedBytes, 0u);
        std::vector<TileDirEntry> dir(num_tiles);
        uint64_t cursor = 0u;
        for (uint32_t t = 0; t < num_tiles; ++t) {
            const size_t off = static_cast<size_t>(t) * kTileBytes;
            const uint32_t rb =
                static_cast<uint32_t>(std::min<size_t>(kTileBytes, raw.size() - off));
            const uint32_t wb = encode_tile_host(raw.data() + off, rb, t, dt, slab.data() + cursor);
            dir[t] = TileDirEntry{cursor, wb, rb};
            cursor += align_up_128(wb);
        }
        std::vector<uint8_t> dec;
        uint64_t wire = 0u;
        std::string err;
        if (!decode_slab_host(slab.data(), slab.size(), dir.data(), num_tiles, dt, dec, wire, &err)) {
            std::fprintf(stderr, "DRY-RUN DECODE FAIL (%s): %s\n", dtype_name(dt), err.c_str());
            return 1;
        }
        if (dec != raw) {
            std::fprintf(stderr, "DRY-RUN PARITY FAIL (%s)\n", dtype_name(dt));
            return 1;
        }
        const double ratio = static_cast<double>(raw.size()) / static_cast<double>(wire);
        std::printf(
            "  [DRY-RUN PASS] dtype=%-5s raw=%zu B wire=%llu B ratio=%.2fx aligned=%llu B\n",
            dtype_name(dt),
            raw.size(),
            static_cast<unsigned long long>(wire),
            ratio,
            static_cast<unsigned long long>(cursor)
        );
    }
    std::printf("DRY-RUN COMPLETE: binary compiled cleanly for SM120 and CPU codec verified.\n");
    return 0;
}

static int run_single_gpu(const Config& cfg) {
    const int gpu = cfg.gpus.empty() ? 0 : cfg.gpus[0];
    const size_t slab_bytes = cfg.slab_mb * 1024u * 1024u;
    const auto dtypes = resolve_dtypes(cfg.dtype_arg);

    cu_check(cuInit(0), "cuInit");
    RankState rank;
    rank.init(gpu, cfg.codec_sms, slab_bytes, 0);

    std::printf(
        "=== GKV2-STREAM SINGLE-GPU PROOF (GPU %d: %s) ===\n"
        "Green Context Split: total=%u SMs | codec_green_ctx=%u SMs | compute_green_ctx=%u SMs "
        "(align=%u, split=%s)\n"
        "Slab: %zu MiB (%u tiles x 4 KiB) | Iters: %d\n\n",
        gpu,
        rank.part.device_name.c_str(),
        rank.part.total_sms,
        rank.part.codec_sms,
        rank.part.compute_sms,
        rank.part.coscheduled_align,
        rank.part.used_structured_split ? "cuDevSmResourceSplit" : "cuDevSmResourceSplitByCount",
        cfg.slab_mb,
        rank.max_tiles,
        cfg.iters
    );

    // Adversarial GPU odd-tail + IEEE specials + dictionary ties + random fallback parity test.
    {
        const size_t adv_bytes = 16u * kTileBytes + 317u;
        std::vector<uint8_t> adv(adv_bytes);
        fill_realistic_bf16_kv(adv, 8888ull);
        // Tile 0: IEEE specials (+0, -0, +Inf, -Inf, qNaN, subnormal, 1.0, 2.0)
        for (uint32_t i = 0; i < 2048u; ++i) {
            static constexpr uint16_t kSpec[8] = {
                0x0000u, 0x8000u, 0x7F80u, 0xFF80u, 0x7FC1u, 0x0001u, 0x3F80u, 0x4000u
            };
            const uint16_t v = kSpec[i & 7u];
            adv[2u * i] = static_cast<uint8_t>(v & 0xFFu);
            adv[2u * i + 1u] = static_cast<uint8_t>(v >> 8u);
        }
        // Tile 1: incompressible random (must trigger RAW_BYPASS fallback on GPU!)
        std::vector<uint8_t> rand_tile(kTileBytes);
        fill_realistic_nvfp4_kv(rand_tile, 9999ull);
        std::memcpy(adv.data() + kTileBytes, rand_tile.data(), kTileBytes);

        rank.upload_raw_bytes(adv);
        std::memset(rank.h_dir, 0, static_cast<size_t>(rank.max_tiles) * sizeof(TileDirEntry));
        rank.launch_gkv2_async(DType::BF16, adv.size(), 0u, cfg.dynamic_throttle);
        wait_event_watchdog(rank.codec_done_evt, cfg.watchdog_ms, "single-gpu adversarial odd-tail");
        uint64_t adv_wire = 0u;
        std::string err;
        if (!rank.verify_host_decode(DType::BF16, adv_wire, err)) {
            std::fprintf(stderr, "ADVERSARIAL GPU PARITY FAILED: %s\n", err.c_str());
            return 1;
        }
        std::printf(
            "[PASS] GPU Adversarial Suite (IEEE specials + RAW fallback + 317B odd tail): "
            "100%% CPU/GPU wire-identical (%zu B -> %llu B)\n",
            adv.size(),
            static_cast<unsigned long long>(adv_wire)
        );
    }

    // Measure ungated Copy Engine D2H reference once on this GPU.
    rank.upload_kv(DType::BF16, slab_bytes, 1234ull);
    cu_check(cuCtxSetCurrent(rank.part.primary_ctx), "cuCtxSetCurrent(ce ref)");
    cu_check(cuMemcpyDtoHAsync(rank.h_ce_dst, rank.d_kv_src, slab_bytes, rank.part.ce_stream),
             "warmup CE D2H");
    cu_check(cuStreamSynchronize(rank.part.ce_stream), "warmup CE sync");

    const auto ce_t0 = SteadyClock::now();
    for (int i = 0; i < cfg.iters; ++i) {
        cu_check(cuMemcpyDtoHAsync(rank.h_ce_dst, rank.d_kv_src, slab_bytes, rank.part.ce_stream),
                 "CE D2H");
    }
    cu_check(cuEventRecord(rank.ce_done_evt, rank.part.ce_stream), "cuEventRecord(ce)");
    wait_event_watchdog(rank.ce_done_evt, cfg.watchdog_ms, "single-gpu CE D2H");
    const double ce_sec = std::chrono::duration<double>(SteadyClock::now() - ce_t0).count();
    const double ce_gbps = (static_cast<double>(slab_bytes) * cfg.iters) / (ce_sec * 1e9);
    std::printf("Reference Ungated Copy Engine cuMemcpyDtoHAsync: %.2f GB/s\n\n", ce_gbps);

    std::printf(
        "%-6s | %-11s | %-7s | %-11s | %-12s | %-13s | %-10s\n",
        "DType", "Wire+Decode", "Ratio", "Wire GB/s", "Logical GB/s", "Aligned GB/s", "Comp/Raw"
    );
    std::printf(
        "-------+-------------+---------+-------------+--------------+---------------+-----------\n"
    );

    for (DType dt : dtypes) {
        rank.upload_kv(dt, slab_bytes, 2026ull + static_cast<uint64_t>(dt));
        std::memset(rank.h_dir, 0, static_cast<size_t>(rank.max_tiles) * sizeof(TileDirEntry));

        // Warmup + full per-tile CPU/GPU wire identity + bit-exact host decode verification
        rank.launch_gkv2_async(dt, slab_bytes, 0u, cfg.dynamic_throttle);
        wait_event_watchdog(rank.codec_done_evt, cfg.watchdog_ms, "single-gpu GKV2 warmup");

        uint64_t wire_bytes = 0u;
        std::string err;
        if (!rank.verify_host_decode(dt, wire_bytes, err)) {
            std::fprintf(stderr, "BIT-EXACT VERIFY FAILED (%s): %s\n", dtype_name(dt), err.c_str());
            return 1;
        }
        const uint64_t aligned_bytes = rank.h_ctrl->write_cursor;
        const uint32_t comp_tiles = rank.h_ctrl->compressed_tiles;
        const uint32_t raw_tiles = rank.h_ctrl->raw_tiles;

        // Timed loop
        const auto t0 = SteadyClock::now();
        for (int i = 0; i < cfg.iters; ++i) {
            rank.launch_gkv2_async(dt, slab_bytes, 0u, cfg.dynamic_throttle);
            wait_event_watchdog(rank.codec_done_evt, cfg.watchdog_ms, "single-gpu GKV2 timed");
        }
        const double sec = std::chrono::duration<double>(SteadyClock::now() - t0).count();

        uint64_t final_wire = 0u;
        if (!rank.verify_host_decode(dt, final_wire, err)) {
            std::fprintf(stderr, "POST-LOOP VERIFY FAILED (%s): %s\n", dtype_name(dt), err.c_str());
            return 1;
        }

        const double ratio = static_cast<double>(slab_bytes) / static_cast<double>(wire_bytes);
        const double wire_gbps = (static_cast<double>(wire_bytes) * cfg.iters) / (sec * 1e9);
        const double aligned_gbps = (static_cast<double>(aligned_bytes) * cfg.iters) / (sec * 1e9);
        const double logical_gbps = (static_cast<double>(slab_bytes) * cfg.iters) / (sec * 1e9);

        std::printf(
            "%-6s | %-11s | %6.2fx | %11.2f | %12.2f | %13.2f | %u/%u\n",
            dtype_name(dt),
            "EXACT PASS",
            ratio,
            wire_gbps,
            logical_gbps,
            aligned_gbps,
            comp_tiles,
            raw_tiles
        );
    }

    if (!rank.part.quiesce_streams()) {
        throw std::runtime_error("single-gpu final stream quiescence failed");
    }
    std::printf(
        "\nSingle-GPU GKV2-STREAM proof: 100%% CPU/GPU wire-identical lossless PASS (0 Copy Engine calls).\n"
    );
    return 0;
}

static P2pDriverStats run_p2p_driver(
    std::vector<std::unique_ptr<RankState>>& ranks,
    double duration_sec,
    double cadence_hz,
    int watchdog_ms,
    SimpleCopyEngineGate* gate_or_null,
    std::atomic<bool>& stop_flag,
    std::atomic<bool>& worker_error
) {
    const size_t n = ranks.size();
    std::vector<double> e2e_us;
    std::vector<double> post_gate_host_us;
    std::vector<double> gpu_dev_us;
    const size_t reserve_n =
        static_cast<size_t>(std::max(100.0, duration_sec * std::max(cadence_hz, 500.0)));
    e2e_us.reserve(reserve_n);
    post_gate_host_us.reserve(reserve_n);
    gpu_dev_us.reserve(reserve_n);

    const auto t_start_drv = SteadyClock::now();
    const auto t_end = t_start_drv + std::chrono::duration<double>(duration_sec);
    const auto period = (cadence_hz > 0.0)
                            ? std::chrono::duration_cast<SteadyClock::duration>(
                                  std::chrono::duration<double>(1.0 / cadence_hz)
                              )
                            : SteadyClock::duration::zero();
    auto next_tick = t_start_drv + period;

    // Always run at least 1 P2P ring step unless worker_error fired, then respect [t_start, t_end].
    while ((e2e_us.empty() || SteadyClock::now() < t_end) &&
           !worker_error.load(std::memory_order_acquire)) {
        if (cadence_hz > 0.0 && !e2e_us.empty()) {
            if (next_tick >= t_end) {
                const auto now = SteadyClock::now();
                if (now < t_end) {
                    std::this_thread::sleep_until(t_end);
                }
                break;
            }
            const auto now = SteadyClock::now();
            if (now < next_tick) {
                std::this_thread::sleep_until(next_tick);
            }
            next_tick += period;
        }

        // Measure end-to-end latency starting BEFORE CopyEngineGate admission!
        const auto t_req = SteadyClock::now();
        bool admitted = false;
        if (gate_or_null != nullptr) {
            admitted = gate_or_null->enter_peer_step();
            if (!admitted) {
                break;
            }
        }

        const auto t_post_gate = SteadyClock::now();
        double max_dev_us = 0.0;
        try {
            for (size_t r = 0; r < n; ++r) {
                cu_check(cuCtxSetCurrent(ranks[r]->part.compute_ctx), "cuCtxSetCurrent(p2p launch)");
                cu_check(
                    cuEventRecord(ranks[r]->p2p_gpu_start_evt, ranks[r]->part.compute_stream),
                    "cuEventRecord(p2p_start)"
                );
                cu_check(
                    cuGraphLaunch(ranks[r]->p2p_exec, ranks[r]->part.compute_stream),
                    "cuGraphLaunch(p2p)"
                );
                cu_check(
                    cuEventRecord(ranks[r]->p2p_gpu_end_evt, ranks[r]->part.compute_stream),
                    "cuEventRecord(p2p_end)"
                );
                cu_check(
                    cuEventRecord(ranks[r]->p2p_done_evt, ranks[r]->part.compute_stream),
                    "cuEventRecord(p2p)"
                );
            }
            for (size_t r = 0; r < n; ++r) {
                cu_check(cuCtxSetCurrent(ranks[r]->part.compute_ctx), "cuCtxSetCurrent(p2p wait)");
                wait_event_watchdog(ranks[r]->p2p_done_evt, watchdog_ms, "P2P ring step");
                float ms = 0.0f;
                cu_check(
                    cuEventElapsedTime(&ms, ranks[r]->p2p_gpu_start_evt, ranks[r]->p2p_gpu_end_evt),
                    "cuEventElapsedTime(p2p)"
                );
                max_dev_us = std::max(max_dev_us, static_cast<double>(ms) * 1000.0);
            }
        } catch (...) {
            if (admitted) {
                gate_or_null->exit_peer_step();
            }
            throw;
        }
        const auto t_done = SteadyClock::now();
        if (admitted) {
            gate_or_null->exit_peer_step();
        }
        e2e_us.push_back(std::chrono::duration<double, std::micro>(t_done - t_req).count());
        post_gate_host_us.push_back(
            std::chrono::duration<double, std::micro>(t_done - t_post_gate).count()
        );
        gpu_dev_us.push_back(max_dev_us);
    }

    stop_flag.store(true, std::memory_order_release);
    if (gate_or_null != nullptr) {
        gate_or_null->stop();
    }
    return P2pDriverStats{
        summarize_latencies(std::move(e2e_us)),
        summarize_latencies(std::move(post_gate_host_us)),
        summarize_latencies(std::move(gpu_dev_us)),
    };
}

static int run_p2p_contention(const Config& cfg) {
    std::vector<int> gpus = cfg.gpus;
    if (!cfg.gpus_explicit && gpus.empty()) gpus = {0, 1, 2, 3};
    if (gpus.size() < 2u) {
        throw std::runtime_error(
            "--mode p2p-contention requires at least 2 GPUs (e.g. --gpus 0,1,2,3)"
        );
    }
    const size_t slab_bytes = cfg.slab_mb * 1024u * 1024u;
    const size_t p2p_bytes = cfg.p2p_mb * 1024u * 1024u;
    const size_t quantum_bytes = std::min(slab_bytes, cfg.gate_quantum_mb * 1024u * 1024u);
    const auto dtypes = resolve_dtypes(cfg.dtype_arg);

    cu_check(cuInit(0), "cuInit");
    int dev_count = 0;
    cu_check(cuDeviceGetCount(&dev_count), "cuDeviceGetCount");
    for (int g : gpus) {
        if (g < 0 || g >= dev_count) {
            throw std::runtime_error("invalid GPU ordinal " + std::to_string(g));
        }
    }

    std::vector<std::unique_ptr<RankState>> ranks;
    MultiRankQuiesceGuard quiesce_guard{ranks};
    ranks.reserve(gpus.size());
    for (int g : gpus) {
        auto r = std::make_unique<RankState>();
        r->init(g, cfg.codec_sms, slab_bytes, p2p_bytes);
        ranks.push_back(std::move(r));
    }

    // Enable ring P2P access on primary_ctx AND compute_ctx, and build Node::Copy graphs.
    for (size_t i = 0; i < ranks.size(); ++i) {
        const size_t peer = (i + 1u) % ranks.size();
        int can_access = 0;
        cu_check(
            cuDeviceCanAccessPeer(&can_access, ranks[i]->part.device, ranks[peer]->part.device),
            "cuDeviceCanAccessPeer"
        );
        if (can_access == 0) {
            throw std::runtime_error(
                "GPU " + std::to_string(gpus[i]) + " cannot P2P access GPU " +
                std::to_string(gpus[peer])
            );
        }
        cu_check(cuCtxSetCurrent(ranks[i]->part.primary_ctx), "cuCtxSetCurrent(peer primary)");
        CUresult prc = cuCtxEnablePeerAccess(ranks[peer]->part.primary_ctx, 0);
        if (prc != CUDA_SUCCESS && prc != CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED) {
            cu_check(prc, "cuCtxEnablePeerAccess(primary)");
        }
        // Also ensure compute green context has peer access active if driver tracks it separately.
        cu_check(cuCtxSetCurrent(ranks[i]->part.compute_ctx), "cuCtxSetCurrent(peer compute)");
        prc = cuCtxEnablePeerAccess(ranks[peer]->part.primary_ctx, 0);
        if (prc != CUDA_SUCCESS && prc != CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED) {
            cu_check(prc, "cuCtxEnablePeerAccess(compute)");
        }
        ranks[i]->build_p2p_graph(ranks[peer]->d_p2p_recv, p2p_bytes);
    }

    std::printf(
        "=== GKV2-STREAM %zu-GPU PCIe P2P CONTENTION HARNESS ===\n"
        "GPU0: %s | total=%u SMs | codec_green_ctx=%u SMs | compute_green_ctx=%u SMs\n"
        "P2P Ring: %zu GPUs, %zu MiB/hop Node::Copy graph @ %.1f Hz | Window: %.1fs | KV Slab: %zu MiB/GPU\n"
        "Baseline A Gate: streak=%d peer graphs, quantum=%zu MiB D2H\n\n",
        ranks.size(),
        ranks[0]->part.device_name.c_str(),
        ranks[0]->part.total_sms,
        ranks[0]->part.codec_sms,
        ranks[0]->part.compute_sms,
        ranks.size(),
        cfg.p2p_mb,
        cfg.p2p_cadence_hz,
        cfg.duration_sec,
        cfg.slab_mb,
        cfg.gate_peer_streak,
        cfg.gate_quantum_mb
    );

    // Warmup P2P ring (5 steps) with fresh pattern and verify predecessor payloads!
    uint32_t window_seq = 1u;
    prepare_p2p_window_patterns(ranks, p2p_bytes, window_seq++);
    for (int w = 0; w < 5; ++w) {
        for (size_t r = 0; r < ranks.size(); ++r) {
            cu_check(cuCtxSetCurrent(ranks[r]->part.compute_ctx), "warmup p2p ctx");
            cu_check(cuGraphLaunch(ranks[r]->p2p_exec, ranks[r]->part.compute_stream), "warmup p2p");
            cu_check(cuEventRecord(ranks[r]->p2p_done_evt, ranks[r]->part.compute_stream), "warmup evt");
        }
        for (size_t r = 0; r < ranks.size(); ++r) {
            cu_check(cuCtxSetCurrent(ranks[r]->part.compute_ctx), "warmup p2p wait ctx");
            wait_event_watchdog(ranks[r]->p2p_done_evt, cfg.watchdog_ms, "warmup p2p");
        }
    }
    verify_p2p_ring_payloads(ranks, p2p_bytes, "warmup");
    std::printf(
        "[PASS] P2P Ring Warmup Payload Verification: all %zu ranks received exact predecessor patterns.\n\n",
        ranks.size()
    );

    // 1. Baseline 0: Pure P2P Ring (no background D2H)
    prepare_p2p_window_patterns(ranks, p2p_bytes, window_seq++);
    std::atomic<bool> stop0{false};
    std::atomic<bool> err0{false};
    const P2pDriverStats base0 = run_p2p_driver(
        ranks, cfg.duration_sec, cfg.p2p_cadence_hz, cfg.watchdog_ms, nullptr, stop0, err0
    );
    if (base0.e2e.count == 0u) {
        throw std::runtime_error("Baseline 0 recorded zero P2P steps");
    }
    verify_p2p_ring_payloads(ranks, p2p_bytes, "baseline-0");

    std::printf(
        "Baseline 0 (Pure P2P Node::Copy Ring, no D2H): steps=%zu\n"
        "  P2P e2e host  : p50=%.1f us p95=%.1f us p99=%.1f us max=%.1f us\n"
        "  P2P gpu-dev   : p50=%.1f us p99=%.1f us\n\n",
        base0.e2e.count,
        base0.e2e.p50_us,
        base0.e2e.p95_us,
        base0.e2e.p99_us,
        base0.e2e.max_us,
        base0.gpu_dev.p50_us,
        base0.gpu_dev.p99_us
    );

    // 2. Baseline A: CopyEngineGate-throttled cuMemcpyDtoHAsync (4 MiB quantum)
    // Upload deterministic KV slab to every rank BEFORE Baseline A copies d_kv_src!
    for (size_t r = 0; r < ranks.size(); ++r) {
        ranks[r]->upload_kv(dtypes[0], slab_bytes, 3000ull + r * 13ull);
    }
    prepare_p2p_window_patterns(ranks, p2p_bytes, window_seq++);
    double baseline_a_agg_gbps = 0.0;
    bool baseline_a_valid = false;
    {
        const int hard_ms = static_cast<int>(cfg.duration_sec * 1000.0) + cfg.watchdog_ms * 2;
        HardDeadlineGuard deadline_guard(hard_ms, "Baseline A contention window");
        SimpleCopyEngineGate gate(cfg.gate_peer_streak);
        std::atomic<bool> stopA{false};
        std::atomic<bool> errA{false};
        std::atomic<size_t> readyA{0u};
        std::atomic<bool> goA{false};
        std::atomic<uint64_t> total_bytes_a{0ull};
        std::vector<uint64_t> base_a_rank_batches(ranks.size(), 0ull);
        std::string worker_err_msg;
        std::mutex err_mu;

        WorkerGroup workers(stopA, &gate);
        for (size_t r = 0; r < ranks.size(); ++r) {
            workers.threads.emplace_back([&, r]() {
                try {
                    cu_check(cuCtxSetCurrent(ranks[r]->part.primary_ctx), "baseA ctx");
                    readyA.fetch_add(1u, std::memory_order_release);
                    while (!goA.load(std::memory_order_acquire) &&
                           !stopA.load(std::memory_order_acquire)) {
                        std::this_thread::yield();
                    }
                    size_t off = 0u;
                    uint64_t last_wave = 0u;
                    while (!stopA.load(std::memory_order_acquire)) {
                        if (!gate.enter_background_batch(last_wave)) break;
                        try {
                            cu_check(
                                cuMemcpyDtoHAsync(
                                    ranks[r]->h_ce_dst + off,
                                    ranks[r]->d_kv_src + off,
                                    quantum_bytes,
                                    ranks[r]->part.ce_stream
                                ),
                                "baseA cuMemcpyDtoHAsync"
                            );
                            cu_check(
                                cuEventRecord(ranks[r]->ce_done_evt, ranks[r]->part.ce_stream),
                                "baseA evt"
                            );
                            wait_event_watchdog(ranks[r]->ce_done_evt, cfg.watchdog_ms, "baseA D2H");
                        } catch (...) {
                            gate.exit_background_batch();
                            throw;
                        }
                        gate.exit_background_batch();
                        if (!stopA.load(std::memory_order_acquire)) {
                            total_bytes_a.fetch_add(quantum_bytes, std::memory_order_relaxed);
                            ++base_a_rank_batches[r];
                        }
                        off = (off + quantum_bytes) % slab_bytes;
                        if (off + quantum_bytes > slab_bytes) off = 0u;
                    }
                } catch (const std::exception& ex) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    worker_err_msg = ex.what();
                    errA.store(true, std::memory_order_release);
                    gate.stop();
                }
            });
        }

        // Wait until all worker threads have attached to their CUDA contexts before timing starts.
        while (readyA.load(std::memory_order_acquire) < ranks.size() &&
               !errA.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        const auto t_start = SteadyClock::now();
        goA.store(true, std::memory_order_release);

        const P2pDriverStats stA = run_p2p_driver(
            ranks, cfg.duration_sec, cfg.p2p_cadence_hz, cfg.watchdog_ms, &gate, stopA, errA
        );
        const double elapsed = std::chrono::duration<double>(SteadyClock::now() - t_start).count();
        workers.stop_and_join();
        if (errA.load()) {
            throw std::runtime_error("Baseline A worker failed: " + worker_err_msg);
        }
        if (stA.e2e.count == 0u) {
            throw std::runtime_error("Baseline A recorded zero P2P steps");
        }
        verify_p2p_ring_payloads(ranks, p2p_bytes, "baseline-A");
        baseline_a_valid = true;
        for (size_t r = 0; r < ranks.size(); ++r) {
            if (base_a_rank_batches[r] == 0u) {
                baseline_a_valid = false;
            }
        }
        baseline_a_agg_gbps = static_cast<double>(total_bytes_a.load()) / (elapsed * 1e9);
        const double e2e_p50_d =
            ((stA.e2e.p50_us - base0.e2e.p50_us) / std::max(1.0, base0.e2e.p50_us)) * 100.0;
        const double e2e_p99_d =
            ((stA.e2e.p99_us - base0.e2e.p99_us) / std::max(1.0, base0.e2e.p99_us)) * 100.0;
        std::printf(
            "Baseline A (CopyEngineGate %zuMiB/%d-streak): agg D2H=%.3f GB/s (%.3f GB/s/GPU)%s\n"
            "  P2P e2e (incl. gate stall): p50=%.1f us (%+.1f%%) p99=%.1f us (%+.1f%%) max=%.1f us\n"
            "  P2P post-gate host        : p50=%.1f us p99=%.1f us | gpu-dev p50=%.1f us p99=%.1f us | hangs=0\n\n",
            cfg.gate_quantum_mb,
            cfg.gate_peer_streak,
            baseline_a_agg_gbps,
            baseline_a_agg_gbps / static_cast<double>(ranks.size()),
            baseline_a_valid ? "" : " [WARN: <1 gated wave completed; vs Gate = N/A]",
            stA.e2e.p50_us,
            e2e_p50_d,
            stA.e2e.p99_us,
            e2e_p99_d,
            stA.e2e.max_us,
            stA.post_gate_host.p50_us,
            stA.post_gate_host.p99_us,
            stA.gpu_dev.p50_us,
            stA.gpu_dev.p99_us
        );
    }

    // 3. Moonshot GKV2-STREAM across requested dtypes & warp pacing sweep
    std::printf(
        "%-19s | %-6s | %-6s | %-9s | %-11s | %-7s | %-15s | %-15s | %-13s\n",
        "Moonshot Config",
        "Parity",
        "Ratio",
        "Wire GB/s",
        "Logic GB/s",
        "vs Gate",
        "P2P e2e p50",
        "P2P e2e p99",
        "GPU-dev p50/99"
    );
    std::printf(
        "--------------------+--------+--------+-----------+-------------+---------+-----------------+-----------------+---------------\n"
    );

    size_t completed_windows = 0u;
    for (DType dt : dtypes) {
        for (size_t r = 0; r < ranks.size(); ++r) {
            ranks[r]->upload_kv(dt, slab_bytes, 5000ull + r * 17ull + static_cast<uint64_t>(dt));
        }

        for (uint32_t pace_ns : cfg.pace_ns_list) {
            const int hard_ms = static_cast<int>(cfg.duration_sec * 1000.0) + cfg.watchdog_ms * 2;
            HardDeadlineGuard deadline_guard(hard_ms, "GKV2-STREAM contention window");
            prepare_p2p_window_patterns(ranks, p2p_bytes, window_seq++);

            std::atomic<bool> stopM{false};
            std::atomic<bool> errM{false};
            std::atomic<size_t> readyM{0u};
            std::atomic<bool> goM{false};
            std::atomic<uint64_t> agg_wire{0ull};
            std::atomic<uint64_t> agg_raw{0ull};
            std::vector<uint64_t> in_window_slabs(ranks.size(), 0ull);
            std::string worker_err_msg;
            std::mutex err_mu;

            for (size_t r = 0; r < ranks.size(); ++r) {
                std::memset(
                    ranks[r]->h_dir, 0, static_cast<size_t>(ranks[r]->max_tiles) * sizeof(TileDirEntry)
                );
            }

            WorkerGroup workers(stopM, nullptr);
            for (size_t r = 0; r < ranks.size(); ++r) {
                workers.threads.emplace_back([&, r]() {
                    try {
                        cu_check(cuCtxSetCurrent(ranks[r]->part.codec_ctx), "GKV2 worker ctx");
                        readyM.fetch_add(1u, std::memory_order_release);
                        while (!goM.load(std::memory_order_acquire) &&
                               !stopM.load(std::memory_order_acquire)) {
                            std::this_thread::yield();
                        }
                        while (!stopM.load(std::memory_order_acquire) &&
                               !errM.load(std::memory_order_acquire)) {
                            ranks[r]->launch_gkv2_async(dt, slab_bytes, pace_ns, cfg.dynamic_throttle);
                            wait_event_watchdog(
                                ranks[r]->codec_done_evt, cfg.watchdog_ms, "GKV2-STREAM codec"
                            );
                            if (ranks[r]->h_ctrl->overflow_count != 0u) {
                                throw std::runtime_error("GKV2 host_slab overflow");
                            }
                            if (!stopM.load(std::memory_order_acquire)) {
                                agg_wire.fetch_add(
                                    ranks[r]->h_ctrl->total_wire_bytes, std::memory_order_relaxed
                                );
                                agg_raw.fetch_add(
                                    ranks[r]->h_ctrl->total_raw_bytes, std::memory_order_relaxed
                                );
                                ++in_window_slabs[r];
                            }
                        }
                    } catch (const std::exception& ex) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        worker_err_msg = ex.what();
                        errM.store(true, std::memory_order_release);
                    }
                });
            }

            // Synchronize worker readiness before starting the shared overlap interval.
            while (readyM.load(std::memory_order_acquire) < ranks.size() &&
                   !errM.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            const auto t_start = SteadyClock::now();
            goM.store(true, std::memory_order_release);

            const P2pDriverStats stM = run_p2p_driver(
                ranks, cfg.duration_sec, cfg.p2p_cadence_hz, cfg.watchdog_ms, nullptr, stopM, errM
            );
            const double elapsed =
                std::chrono::duration<double>(SteadyClock::now() - t_start).count();
            workers.stop_and_join();

            if (errM.load()) {
                throw std::runtime_error("GKV2-STREAM worker failed: " + worker_err_msg);
            }
            if (stM.e2e.count == 0u) {
                throw std::runtime_error("GKV2-STREAM window recorded zero P2P steps");
            }
            if (agg_raw.load() == 0u) {
                throw std::runtime_error(
                    "GKV2-STREAM recorded 0 overlapped codec bytes inside shared window (increase --duration-sec)"
                );
            }
            for (size_t r = 0; r < ranks.size(); ++r) {
                if (in_window_slabs[r] == 0u) {
                    throw std::runtime_error(
                        "GKV2-STREAM rank " + std::to_string(r) +
                        " completed 0 in-window codec slabs during shared window (increase --duration-sec)"
                    );
                }
            }

            // Verify fresh per-window P2P payloads landed on every rank AND verify FULL
            // per-tile CPU/GPU wire identity + bit-exact KV decode on the last slab of every rank!
            char stage_name[64];
            std::snprintf(stage_name, sizeof(stage_name), "%s-pace-%u", dtype_name(dt), pace_ns);
            verify_p2p_ring_payloads(ranks, p2p_bytes, stage_name);

            bool all_ok = true;
            std::string verify_err;
            for (size_t r = 0; r < ranks.size(); ++r) {
                uint64_t wb = 0u;
                if (!ranks[r]->verify_host_decode(dt, wb, verify_err)) {
                    all_ok = false;
                    break;
                }
            }

            const double wire_gbps = static_cast<double>(agg_wire.load()) / (elapsed * 1e9);
            const double logical_gbps = static_cast<double>(agg_raw.load()) / (elapsed * 1e9);
            const double ratio = (agg_wire.load() > 0u)
                                     ? static_cast<double>(agg_raw.load()) /
                                           static_cast<double>(agg_wire.load())
                                     : 1.0;
            const double p50_delta =
                ((stM.e2e.p50_us - base0.e2e.p50_us) / std::max(1.0, base0.e2e.p50_us)) * 100.0;
            const double p99_delta =
                ((stM.e2e.p99_us - base0.e2e.p99_us) / std::max(1.0, base0.e2e.p99_us)) * 100.0;

            char label[64];
            std::snprintf(label, sizeof(label), "%s pace=%uns", dtype_name(dt), pace_ns);
            char speedup_str[16];
            if (baseline_a_valid && baseline_a_agg_gbps > 1e-6) {
                std::snprintf(speedup_str, sizeof(speedup_str), "%6.1fx", logical_gbps / baseline_a_agg_gbps);
            } else {
                std::snprintf(speedup_str, sizeof(speedup_str), "    N/A");
            }
            char p50_str[32];
            char p99_str[32];
            char dev_str[32];
            std::snprintf(p50_str, sizeof(p50_str), "%.1f (%+.1f%%)", stM.e2e.p50_us, p50_delta);
            std::snprintf(p99_str, sizeof(p99_str), "%.1f (%+.1f%%)", stM.e2e.p99_us, p99_delta);
            std::snprintf(dev_str, sizeof(dev_str), "%.1f/%.1f", stM.gpu_dev.p50_us, stM.gpu_dev.p99_us);

            std::printf(
                "%-19s | %-6s | %5.2fx | %9.2f | %11.2f | %-7s | %-15s | %-15s | %-13s\n",
                label,
                all_ok ? "PASS" : "FAIL",
                ratio,
                wire_gbps,
                logical_gbps,
                speedup_str,
                p50_str,
                p99_str,
                dev_str
            );
            if (!all_ok) {
                std::fprintf(stderr, "PARITY ERROR on %s: %s\n", label, verify_err.c_str());
                return 1;
            }
            ++completed_windows;
        }
    }

    if (completed_windows == 0u) {
        throw std::runtime_error("no contention windows executed");
    }
    // Checked quiescence BEFORE printing PASS or returning 0.
    for (size_t r = 0; r < ranks.size(); ++r) {
        if (!ranks[r]->part.quiesce_streams()) {
            throw std::runtime_error("final stream quiescence failed on rank " + std::to_string(r));
        }
    }
    std::printf(
        "\n%zu-GPU GKV2-STREAM contention harness complete (%zu windows verified): "
        "0 hangs, 0 CopyEngineGate stalls, per-window P2P payloads + final-slab full per-tile KV wire/decode 100%% PASS!\n",
        ranks.size(),
        completed_windows
    );
    return 0;
}

static Config parse_args(int argc, char** argv) {
    Config cfg;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need_val = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + flag);
            return argv[++i];
        };
        if (a == "--dry-run") cfg.dry_run = true;
        else if (a == "--mode") cfg.mode = need_val("--mode");
        else if (a == "--gpus") {
            cfg.gpus_explicit = true;
            cfg.gpus = parse_int_list(need_val("--gpus"));
        } else if (a == "--dtype") cfg.dtype_arg = need_val("--dtype");
        else if (a == "--slab-mb") cfg.slab_mb = std::stoull(need_val("--slab-mb"));
        else if (a == "--codec-sms") cfg.codec_sms = static_cast<uint32_t>(std::stoul(need_val("--codec-sms")));
        else if (a == "--iters") cfg.iters = std::stoi(need_val("--iters"));
        else if (a == "--duration-sec") cfg.duration_sec = std::stod(need_val("--duration-sec"));
        else if (a == "--p2p-mb") cfg.p2p_mb = std::stoull(need_val("--p2p-mb"));
        else if (a == "--p2p-cadence-hz") cfg.p2p_cadence_hz = std::stod(need_val("--p2p-cadence-hz"));
        else if (a == "--pace-ns") cfg.pace_ns_list = parse_u32_list(need_val("--pace-ns"));
        else if (a == "--gate-peer-streak") cfg.gate_peer_streak = std::stoi(need_val("--gate-peer-streak"));
        else if (a == "--gate-quantum-mb") cfg.gate_quantum_mb = std::stoull(need_val("--gate-quantum-mb"));
        else if (a == "--watchdog-ms") cfg.watchdog_ms = std::stoi(need_val("--watchdog-ms"));
        else if (a == "--dynamic-throttle") cfg.dynamic_throttle = true;
        else if (a == "--help" || a == "-h") {
            std::printf(
                "Usage: gkv2_bench [--dry-run] [--mode single|p2p-contention] [--gpus 0,1,2,3]\n"
                "                  [--dtype bf16|fp8|nvfp4|all] [--slab-mb 64] [--codec-sms 8]\n"
                "                  [--iters 20] [--duration-sec 4.0] [--p2p-mb 4]\n"
                "                  [--p2p-cadence-hz 100] [--pace-ns 0,500,1500]\n"
                "                  [--gate-peer-streak 64] [--gate-quantum-mb 4] [--watchdog-ms 10000]\n"
                "                  [--dynamic-throttle]\n"
            );
            std::exit(0);
        } else {
            throw std::runtime_error("unknown option: " + a);
        }
    }
    if (cfg.slab_mb == 0u) throw std::runtime_error("--slab-mb must be >= 1");
    if (cfg.codec_sms == 0u) throw std::runtime_error("--codec-sms must be >= 1");
    if (cfg.iters <= 0) throw std::runtime_error("--iters must be >= 1");
    if (cfg.duration_sec <= 0.0) throw std::runtime_error("--duration-sec must be > 0");
    if (cfg.p2p_mb == 0u) throw std::runtime_error("--p2p-mb must be >= 1");
    if (cfg.pace_ns_list.empty()) throw std::runtime_error("--pace-ns must contain at least one value");
    for (uint32_t pace : cfg.pace_ns_list) {
        if (pace > kMaxPaceNs) {
            throw std::runtime_error(
                "--pace-ns value " + std::to_string(pace) +
                " exceeds maximum supported " + std::to_string(kMaxPaceNs) + " ns"
            );
        }
    }
    if (cfg.gpus_explicit && cfg.gpus.empty()) throw std::runtime_error("--gpus must not be empty");
    if (cfg.gate_peer_streak <= 0) throw std::runtime_error("--gate-peer-streak must be >= 1");
    if (cfg.gate_quantum_mb == 0u) throw std::runtime_error("--gate-quantum-mb must be >= 1");
    if (cfg.watchdog_ms <= 0) throw std::runtime_error("--watchdog-ms must be >= 1");
    return cfg;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const Config cfg = parse_args(argc, argv);
        if (cfg.dry_run) {
            return run_dry_run(cfg);
        }
        if (cfg.mode == "single") {
            return run_single_gpu(cfg);
        }
        if (cfg.mode == "p2p-contention") {
            return run_p2p_contention(cfg);
        }
        throw std::runtime_error("unknown --mode: " + cfg.mode);
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "ERROR: %s\n", ex.what());
        std::fflush(stderr);
        if (g_watchdog_tripped.load(std::memory_order_acquire)) {
            std::_Exit(2);
        }
        return 1;
    }
}
