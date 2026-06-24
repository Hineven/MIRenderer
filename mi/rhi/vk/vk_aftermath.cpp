/*
 * Created: 2026/06/21
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "vk_aftermath.h"

#include <atomic>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <mutex>
#include <string>
#include <vector>

#include <core/infra.h>

MI_NAMESPACE_BEGIN

#ifdef MI_ENABLE_AFTERMATH
#include <GFSDK_Aftermath.h>
#include <GFSDK_Aftermath_GpuCrashDump.h>

namespace aftermath {

namespace {

std::atomic<bool> g_initialized {false};

// One in-flight crash dump at a time. The driver delivers the dump as:
//   1) descriptionCb (optional, adds key/value metadata)
//   2) gpuCrashDumpCb  (the raw .nv-gpudmp blob)
//   3) shaderDebugInfoCb (per-shader SPIR-V debug info, only if the
//      VK_NV_device_diagnostics_config shader-debug-info bit is enabled)
//   4) resolveMarkerCb (optional)
// We accumulate the dump blob + shader debug info blobs and write them out as
// the gpuCrashDumpCb arrives. Shader debug info is written as sidecar files
// the Nsight Aftermath GUI picks up alongside the .nv-gpudmp.
struct CrashDumpState {
    std::mutex mutex;
    std::vector<uint8_t> dump_blob;
    std::atomic<uint32_t> shader_debug_info_counter {0};
};

CrashDumpState g_crash;

std::string MakeDumpPath(const char * suffix, const char * ext) {
    auto base = std::filesystem::current_path();
    std::time_t now = std::time(nullptr);
    std::tm tm_buf {};
#if defined(MI_COMPILER_MSVC)
    localtime_s(&tm_buf, &now);
#else
    localtime_r(&now, &tm_buf);
#endif
    char ts[32] {};
    std::strftime(ts, sizeof(ts), "%Y%m%d_%H%M%S", &tm_buf);
    std::string name = "mi_aftermath_" + std::string(ts);
    if (suffix && *suffix) { name += "_"; name += suffix; }
    return (base / (name + ext)).string();
}

void OnGpuCrashDump(const void * pGpuCrashDump, const uint32_t gpuCrashDumpSize,
                    void * /*pUserData*/) {
    // The crash dump is fully assembled at this point. Flush it to disk.
    // Shader debug info callbacks (if any) may arrive before or after; we
    // write them to separate sidecar files keyed by an atomic counter.
    std::lock_guard lock(g_crash.mutex);
    g_crash.dump_blob.assign(
        static_cast<const uint8_t *>(pGpuCrashDump),
        static_cast<const uint8_t *>(pGpuCrashDump) + gpuCrashDumpSize);

    std::string path = MakeDumpPath(nullptr, ".nv-gpudmp");
    FILE * f = nullptr;
#if defined(MI_COMPILER_MSVC)
    fopen_s(&f, path.c_str(), "wb");
#else
    f = std::fopen(path.c_str(), "wb");
#endif
    if (f) {
        std::fwrite(g_crash.dump_blob.data(), 1, g_crash.dump_blob.size(), f);
        std::fclose(f);
        MI_LOG(MIInfraLogType::kError, "Aftermath: GPU crash dump written to: {}", path);
    } else {
        MI_LOG(MIInfraLogType::kError, "Aftermath: failed to write crash dump to: {}", path);
    }
}

void OnShaderDebugInfo(const void * pShaderDebugInfo,
                       const uint32_t shaderDebugInfoSize,
                       void * /*pUserData*/) {
    if (!pShaderDebugInfo || shaderDebugInfoSize == 0) return;
    uint32_t idx = g_crash.shader_debug_info_counter.fetch_add(1);
    std::string path = MakeDumpPath(
        ("shader_" + std::to_string(idx)).c_str(), ".nvdbg");
    FILE * f = nullptr;
#if defined(MI_COMPILER_MSVC)
    fopen_s(&f, path.c_str(), "wb");
#else
    f = std::fopen(path.c_str(), "wb");
#endif
    if (f) {
        std::fwrite(pShaderDebugInfo, 1, shaderDebugInfoSize, f);
        std::fclose(f);
        MI_INFO("Aftermath: shader debug info #{} written to: {}", idx, path);
    }
}

void OnDescription(PFN_GFSDK_Aftermath_AddGpuCrashDumpDescription addValue,
                   void * /*pUserData*/) {
    if (!addValue) return;
    addValue(GFSDK_Aftermath_GpuCrashDumpDescriptionKey_ApplicationName, "MIRenderer");
}

}  // namespace

void Initialize() {
    if (g_initialized.exchange(true)) return;

    // DeferDebugInfoCallbacks: collect shader debug info only at crash time
    // (not on every shader compile), so normal runs are not slowed down.
    auto res = GFSDK_Aftermath_EnableGpuCrashDumps(
        GFSDK_Aftermath_Version_API,
        GFSDK_Aftermath_GpuCrashDumpWatchedApiFlags_Vulkan,
        GFSDK_Aftermath_GpuCrashDumpFeatureFlags_DeferDebugInfoCallbacks,
        OnGpuCrashDump,
        OnShaderDebugInfo,
        OnDescription,
        nullptr,        // resolveMarkerCb (optional)
        nullptr);       // pUserData
    if (res != GFSDK_Aftermath_Result_Success) {
        MI_LOG(MIInfraLogType::kError, "Aftermath: EnableGpuCrashDumps failed (0x{:08X}). "
                 "Crash dumps disabled.", static_cast<unsigned>(res));
        g_initialized = false;
        return;
    }
    MI_INFO("Aftermath: initialized. On device lost, a .nv-gpudmp will be written "
            "next to the executable as mi_aftermath_<timestamp>.nv-gpudmp. "
            "Open it in Nsight Graphics / Nsight Aftermath.");
}

void Shutdown() {
    if (!g_initialized.exchange(false)) return;
    GFSDK_Aftermath_DisableGpuCrashDumps();
}

bool IsEnabled() { return g_initialized.load(); }

}  // namespace aftermath

#else  // !MI_ENABLE_AFTERMATH

namespace aftermath {
void Initialize() {}
void Shutdown() {}
bool IsEnabled() { return false; }
}  // namespace aftermath

#endif  // MI_ENABLE_AFTERMATH

MI_NAMESPACE_END
