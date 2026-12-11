// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>

namespace gkv2 {

inline std::string cu_err_string(CUresult r) {
    const char* name = nullptr;
    const char* desc = nullptr;
    cuGetErrorName(r, &name);
    cuGetErrorString(r, &desc);
    std::ostringstream oss;
    oss << (name ? name : "CUDA_ERROR_UNKNOWN") << " (" << static_cast<int>(r) << "): "
        << (desc ? desc : "unknown");
    return oss.str();
}

inline void cu_check(CUresult r, const char* what) {
    if (r != CUDA_SUCCESS) {
        throw std::runtime_error(std::string(what) + " failed: " + cu_err_string(r));
    }
}

inline void cuda_rt_check(cudaError_t r, const char* what) {
    if (r != cudaSuccess) {
        throw std::runtime_error(std::string(what) + " failed: " + cudaGetErrorString(r));
    }
}

inline uint32_t round_up_u32(uint32_t value, uint32_t align) {
    if (align <= 1u) return value;
    return ((value + align - 1u) / align) * align;
}

// Mirrors helios/src/runtime_core/persistent_worker.rs::PartitionRequest::Codec:
// partitions one GPU's SM execution resources into a dedicated codec_green_ctx
// (e.g., 8 SMs) and a backfill compute_green_ctx (remaining SMs).
// Note: Green-context SM partitions separate SM scheduling resources; actual
// concurrent overlap and P2P non-interference are measured empirically by the
// live contention harness.
struct GreenContextPartition {
    int device_ordinal = -1;
    CUdevice device = 0;
    CUcontext primary_ctx = nullptr;
    CUgreenCtx codec_gctx = nullptr;
    CUgreenCtx compute_gctx = nullptr;
    CUcontext codec_ctx = nullptr;
    CUcontext compute_ctx = nullptr;
    CUstream codec_stream = nullptr;
    CUstream compute_stream = nullptr;
    CUstream ce_stream = nullptr;

    uint32_t total_sms = 0u;
    uint32_t codec_sms = 0u;
    uint32_t compute_sms = 0u;
    uint32_t coscheduled_align = 0u;
    bool used_structured_split = false;
    bool abandoned = false;
    std::string device_name;

    GreenContextPartition() = default;
    GreenContextPartition(const GreenContextPartition&) = delete;
    GreenContextPartition& operator=(const GreenContextPartition&) = delete;

    ~GreenContextPartition() { destroy(); }

    void abandon() noexcept { abandoned = true; }

    void init(int ordinal, uint32_t requested_codec_sms = 8u) {
        destroy();
        device_ordinal = ordinal;
        try {
            cu_check(cuDeviceGet(&device, ordinal), "cuDeviceGet");
            char name_buf[128] = {};
            cu_check(cuDeviceGetName(name_buf, sizeof(name_buf), device), "cuDeviceGetName");
            device_name = name_buf;

            cu_check(cuDevicePrimaryCtxRetain(&primary_ctx, device), "cuDevicePrimaryCtxRetain");
            cu_check(cuCtxSetCurrent(primary_ctx), "cuCtxSetCurrent(primary)");

            CUdevResource dev_sm_res{};
            cu_check(
                cuDeviceGetDevResource(device, &dev_sm_res, CU_DEV_RESOURCE_TYPE_SM),
                "cuDeviceGetDevResource(SM)"
            );
            total_sms = dev_sm_res.sm.smCount;
            coscheduled_align = dev_sm_res.sm.smCoscheduledAlignment == 0u ? 2u : dev_sm_res.sm.smCoscheduledAlignment;
            const uint32_t min_part = std::max(dev_sm_res.sm.minSmPartitionSize, coscheduled_align);
            const uint32_t aligned_codec =
                round_up_u32(std::max(requested_codec_sms, min_part), coscheduled_align);

            if (aligned_codec >= total_sms || (total_sms - aligned_codec) < min_part) {
                throw std::runtime_error(
                    "insufficient SMs for codec green context partition (total=" +
                    std::to_string(total_sms) + ", aligned_codec=" +
                    std::to_string(aligned_codec) + ")"
                );
            }

            CUdevResource codec_res{};
            CUdevResource compute_res{};

            CUdevResource groups[2]{};
            CU_DEV_SM_RESOURCE_GROUP_PARAMS params[2]{};
            params[0].smCount = aligned_codec;
            params[0].coscheduledSmCount = coscheduled_align;
            params[0].preferredCoscheduledSmCount = 0u;
            params[0].flags = 0u;

            params[1].smCount = 0u;
            params[1].coscheduledSmCount = coscheduled_align;
            params[1].preferredCoscheduledSmCount = 0u;
            params[1].flags = CU_DEV_SM_RESOURCE_GROUP_BACKFILL;

            CUresult split_rc = cuDevSmResourceSplit(groups, 2u, &dev_sm_res, nullptr, 0u, params);
            if (split_rc == CUDA_SUCCESS) {
                codec_res = groups[0];
                compute_res = groups[1];
                used_structured_split = true;
            } else if (split_rc == CUDA_ERROR_NOT_SUPPORTED) {
                // CUDA 13.0 fallback matching persistent_worker.rs.
                unsigned int nb_groups = 1u;
                CUdevResource rem{};
                cu_check(
                    cuDevSmResourceSplitByCount(
                        &codec_res, &nb_groups, &dev_sm_res, &rem, 0u, aligned_codec
                    ),
                    "cuDevSmResourceSplitByCount(codec)"
                );
                if (nb_groups < 1u || rem.type != CU_DEV_RESOURCE_TYPE_SM || rem.sm.smCount == 0u) {
                    throw std::runtime_error("cuDevSmResourceSplitByCount left no compute SMs");
                }
                compute_res = rem;
                used_structured_split = false;
            } else {
                cu_check(split_rc, "cuDevSmResourceSplit");
            }

            CUdevResourceDesc codec_desc = nullptr;
            CUdevResourceDesc compute_desc = nullptr;
            cu_check(
                cuDevResourceGenerateDesc(&codec_desc, &codec_res, 1u),
                "cuDevResourceGenerateDesc(codec)"
            );
            cu_check(
                cuDevResourceGenerateDesc(&compute_desc, &compute_res, 1u),
                "cuDevResourceGenerateDesc(compute)"
            );

            cu_check(
                cuGreenCtxCreate(&codec_gctx, codec_desc, device, CU_GREEN_CTX_DEFAULT_STREAM),
                "cuGreenCtxCreate(codec)"
            );
            cu_check(
                cuGreenCtxCreate(&compute_gctx, compute_desc, device, CU_GREEN_CTX_DEFAULT_STREAM),
                "cuGreenCtxCreate(compute)"
            );

            CUdevResource actual_codec{};
            CUdevResource actual_compute{};
            cu_check(
                cuGreenCtxGetDevResource(codec_gctx, &actual_codec, CU_DEV_RESOURCE_TYPE_SM),
                "cuGreenCtxGetDevResource(codec)"
            );
            cu_check(
                cuGreenCtxGetDevResource(compute_gctx, &actual_compute, CU_DEV_RESOURCE_TYPE_SM),
                "cuGreenCtxGetDevResource(compute)"
            );
            codec_sms = actual_codec.sm.smCount;
            compute_sms = actual_compute.sm.smCount;
            if (codec_sms != aligned_codec) {
                throw std::runtime_error(
                    "codec_green_ctx SM count mismatch: requested aligned " +
                    std::to_string(aligned_codec) + " SMs, driver provisioned " +
                    std::to_string(codec_sms) + " SMs"
                );
            }

            cu_check(cuCtxFromGreenCtx(&codec_ctx, codec_gctx), "cuCtxFromGreenCtx(codec)");
            cu_check(cuCtxFromGreenCtx(&compute_ctx, compute_gctx), "cuCtxFromGreenCtx(compute)");

            cu_check(
                cuGreenCtxStreamCreate(&codec_stream, codec_gctx, CU_STREAM_NON_BLOCKING, 0),
                "cuGreenCtxStreamCreate(codec)"
            );
            cu_check(
                cuGreenCtxStreamCreate(&compute_stream, compute_gctx, CU_STREAM_NON_BLOCKING, 0),
                "cuGreenCtxStreamCreate(compute)"
            );

            cu_check(cuCtxSetCurrent(primary_ctx), "cuCtxSetCurrent(primary for ce_stream)");
            cu_check(cuStreamCreate(&ce_stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate(ce)");
        } catch (...) {
            destroy();
            throw;
        }
    }

    // Synchronizes every stream with its owning context current.
    // Returns true iff every stream synchronized cleanly.
    bool quiesce_streams() noexcept {
        if (abandoned || primary_ctx == nullptr) return !abandoned;
        bool ok = true;
        if (ce_stream != nullptr) {
            if (cuCtxSetCurrent(primary_ctx) != CUDA_SUCCESS ||
                cuStreamSynchronize(ce_stream) != CUDA_SUCCESS) {
                ok = false;
            }
        }
        if (codec_stream != nullptr && codec_ctx != nullptr) {
            if (cuCtxSetCurrent(codec_ctx) != CUDA_SUCCESS ||
                cuStreamSynchronize(codec_stream) != CUDA_SUCCESS) {
                ok = false;
            }
        }
        if (compute_stream != nullptr && compute_ctx != nullptr) {
            if (cuCtxSetCurrent(compute_ctx) != CUDA_SUCCESS ||
                cuStreamSynchronize(compute_stream) != CUDA_SUCCESS) {
                ok = false;
            }
        }
        if (!ok) {
            abandoned = true;
        }
        return ok;
    }

    void destroy(bool quiesce = true) noexcept {
        if (abandoned) {
            return;
        }
        if (quiesce && !quiesce_streams()) {
            // A stream failed to synchronize; leave CUDA handles untouched so live
            // kernels cannot fault on torn-down contexts/buffers before process exit.
            return;
        }
        // Per CUDA spec: destroy all streams before destroying their green contexts.
        if (ce_stream != nullptr) {
            if (primary_ctx != nullptr) cuCtxSetCurrent(primary_ctx);
            cuStreamDestroy(ce_stream);
            ce_stream = nullptr;
        }
        if (codec_stream != nullptr) {
            if (codec_ctx != nullptr) cuCtxSetCurrent(codec_ctx);
            cuStreamDestroy(codec_stream);
            codec_stream = nullptr;
        }
        if (compute_stream != nullptr) {
            if (compute_ctx != nullptr) cuCtxSetCurrent(compute_ctx);
            cuStreamDestroy(compute_stream);
            compute_stream = nullptr;
        }
        if (primary_ctx != nullptr) {
            cuCtxSetCurrent(primary_ctx);
        }
        codec_ctx = nullptr;
        compute_ctx = nullptr;
        if (codec_gctx != nullptr) {
            cuGreenCtxDestroy(codec_gctx);
            codec_gctx = nullptr;
        }
        if (compute_gctx != nullptr) {
            cuGreenCtxDestroy(compute_gctx);
            compute_gctx = nullptr;
        }
        if (primary_ctx != nullptr) {
            cuDevicePrimaryCtxRelease(device);
            primary_ctx = nullptr;
        }
        device_ordinal = -1;
    }
};

} // namespace gkv2
