/*
 * Created: 2025/9/24
 * Author:  hineven
 * See LICENSE for licensing.
 */
#include <rdg/rdg_helper.h>
#include <renderer/mi_renderer.h>
#include <renderer/mi_noise.h>
#include <renderer/mi_resource_allocator.h>
#include <renderer/mi_static_mesh.h>
#include <renderer/mi_volume_grid.h>
#include <renderer/mi_giga_voxel.h>
#include "dlss/ngx_context.h"
#include "dlss/dlss_rr_context.h"
#include "sobol_samples.h"
#include "rhi/rhi_buffer.h"

MI_NAMESPACE_BEGIN

namespace {
// Shader macro injection (MI_RENDERABLE_TYPE_*) is driven by the static
// RayTracedRenderableClassRegistrator objects defined in each built-in
// renderable's translation unit. A static library only pulls object files that
// resolve a referenced symbol, so an application that never mentions
// StaticMesh/VolumeGrid (for example a voxel-only app) would otherwise compile
// its shaders without those macros and fail on undeclared MI_RENDERABLE_TYPE_*.
// Referencing the registrators here forces the object files (and therefore
// their static initializers) into every executable that links the renderer.
const void * const g_builtin_renderable_class_anchors[] = {
    &StaticMeshInstance::kClassRegistrator,
    &VolumeGridInstance::kClassRegistrator,
    &GigaVoxelInstance::kClassRegistrator,
};
} // namespace

void Renderer::Init(DeviceBindlessResourceAllocator * allocator, RDGResourcePool * pool) {
    // Keep the anchor array alive (see its comment above).
    (void)g_builtin_renderable_class_anchors;
    device_allocator_ = allocator;
    pool_ = pool;
    draw_registry_adapter_ = TRef<DrawRegistryAdapter>(new DrawRegistryAdapter(draw_registry_, allocator));
    async_streamer_.Init();
    // Initialize blue noise texture
    {
        blue_noise_128x128_ = RHI::Get().CreateTexture(RHITextureType::k2D, {128, 128, 1}, PixelFormatType::kR32_FLOAT,
            RHITextureUsageFlagBits::kUnorderedAccess | RHITextureUsageFlagBits::kShaderResource | RHITextureUsageFlagBits::kTransfer);
        auto blue_noise_data_128x128 = NoiseHelpers::BlueNoiseTexture2D(128, 128);
        Helpers::Upload_Async(
            RHI::Get().GetGraphicsCommandQueue(), blue_noise_128x128_.Raw(),
            blue_noise_data_128x128.data(), sizeof(float) * blue_noise_data_128x128.size(),
            RHITextureLayoutType::kShaderReadOnlyOptimal, RHIGPUAccessFlagBits::kShaderRead
        );
    }
    // Initialize sobol sampler
    {
        sobol_256x256_ = RHI::Get().CreateBuffer(
            sizeof(uint8_t) * 256 * 256,
            RHIBufferUsageFlagBits::kStorage);
        sobol_scrambling_tile_256x256x8_ = RHI::Get().CreateBuffer(
            sizeof(uint8_t) * 256 * 256 * 8,
            RHIBufferUsageFlagBits::kStorage);
        Helpers::Upload_Async(sobol_256x256_->GetSpan(), Sobol256x256, sizeof(Sobol256x256));
        Helpers::Upload_Async(sobol_scrambling_tile_256x256x8_->GetSpan(), ScramblingTiles, sizeof(ScramblingTiles));
    }
    // Register console commands for the renderer
    Console::RegisterCommands();

    // Initialize DLSS Ray Reconstruction as optional component
    if (NGXContext::ProbeAvailability()) {
        ngx_context_ = TRef<NGXContext>(new NGXContext());
        if (!ngx_context_->Initialize()) {
            MI_LOG(MIInfraLogType::kWarning, "NGX initialization failed, DLSS Ray Reconstruction disabled.");
            ngx_context_ = nullptr;
        } else {
            MI_LOG(MIInfraLogType::kInfo, "NGX initialized successfully.");
        }
    } else {
        MI_LOG(MIInfraLogType::kInfo, "DLSS Ray Reconstruction not available (non-RTX GPU or NGX not found).");
    }
}

MI_NAMESPACE_END