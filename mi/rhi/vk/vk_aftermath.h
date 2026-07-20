/*
 * Created: 2026/06/21
 * Author:  hineven
 * See LICENSE for licensing.
 *
 * Thin wrapper over NVIDIA Nsight Aftermath (GPU crash dump capture).
 * Used to diagnose device-lost crashes that the Vulkan validation layer does
 * not catch (e.g. ray-traversal faults, shader OOB that does not trip a VUID).
 *
 * Workflow:
 *   - aftermath::Initialize() on the RHI thread at startup.
 *   - Enable VK_NV_device_diagnostics_config (with the shader-debug-info bit)
 *     on the VkDevice so the driver records shader binaries / source mapping.
 *     See vk_rhi.cpp for the extension plumbing.
 *   - On device lost, the driver invokes our callbacks and we write a
 *     mi_aftermath_<timestamp>.ndump (+ per-shader .nvdbg sidecars) next to
 *     the executable. Open the .ndump in Nsight Graphics / Nsight Aftermath to
 *     see the faulting shader, instruction, and (when debug info is present)
 *     source attribution.
 *
 * Threading: Initialize/Shutdown must run on the RHI thread. The crash
 * callbacks are driver-invoked and free-threaded; they only do file I/O under
 * a mutex.
 *
 * Build toggle: gated by MI_ENABLE_AFTERMATH. When off, all functions are
 * no-op stubs so the rest of the RHI can call them unconditionally.
 */

#ifndef MI_VK_AFTERMATH_H
#define MI_VK_AFTERMATH_H

#include <core/base.h>

MI_NAMESPACE_BEGIN

namespace aftermath {

// One-time initialization. Call on the RHI thread at startup, before any
// device-lost can occur. Must be paired with Shutdown() before process exit.
// No-op when MI_ENABLE_AFTERMATH is off.
void Initialize();

// Tear down the Aftermath runtime. No-op when disabled.
void Shutdown();

// True if Aftermath is active (initialized and enabled). Use to gate the
// VK_NV_device_diagnostics_config extension enabling in the device setup.
bool IsEnabled();

// Log the Aftermath shader binary hash of a SPIR-V module about to be handed
// to vkCreateShaderModule, together with a human-readable name, and dump the
// module binary to <cwd>/shader_binaries/<hash-hex>.spv.
// The hash matches the "Shader hash" field in decoded .nv-gpudmp crash dumps,
// so a faulting shader can be identified by grepping the log. The dumped .spv
// lets Nsight Graphics resolve shader binaries (add the directory under
// Tools > Options > Search Paths > Shader Binaries) for SASS/source correlation.
// No-op unless Aftermath is enabled AND the build has shader debugging
// (MI_ENABLE_SHADER_DEBUGGING: Debug / RelWithDebInfo configs).
void TrackShaderModule(const void * spirv_data, size_t spirv_size_bytes,
                       const char * shader_entry, const char * pipeline_name);

}  // namespace aftermath

MI_NAMESPACE_END

#endif  // MI_VK_AFTERMATH_H
