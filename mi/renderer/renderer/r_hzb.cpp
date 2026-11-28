/*
 * Created: 2025/7/24
 * Author:  hineven
 * See LICENSE for licensing.
 */
#include "../include/renderer/r_geometry_buffer.h"
#include "rdg/rdg_shader.h"
#include "rdg/rdg_builder.h"
#include "rdg/rdg_cmd.h"
#include "rdg/rdg_helper.h"
#include "rhi/rhi_buffer.h"
#include "renderer/mi_cvar.h"
#include "renderer/mi_renderer.h"
#include "r_view_common.h"
MI_NAMESPACE_BEGIN

class ComputeHiZBufferShader : public RDGShader {
public:
    BEGIN_SHADER_PARAMETERS(Params)
        SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)
        SHADER_RESOURCE_PARAMETER(Texture2D, InDepthBuffer)
        SHADER_RESOURCE_PARAMETER(Texture2D, InFlagsBuffer)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWInHiZBuffer)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWInFarHiZBuffer)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWInOrFlagsBuffer)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWOutHiZBuffer)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWOutFarHiZBuffer)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWOutOrFlagsBuffer)
        SHADER_RESOURCE_PARAMETER(SamplerState, PointEdgeSampler)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Params)
    DECLARE_SHADER()
    constexpr static uint32_t kTileSize = 16; // 16x16 tiles
    static std::vector<std::string> GetShaderDefaultMacros () {
        return {"TILE_SIZE=" + std::to_string(kTileSize)};
    }
    static std::vector<std::string> GetShaderOptionalMacros () {
        return {"DEPTH_AS_INPUT"};
    }
};

IMPLEMENT_RDG_COMPUTE_SHADER(ComputeHiZBufferShader, "mi/renderer/shaders/HiZBuffer.hlsl", "ComputeHiZBuffer");

class RasterDepthBoundsShader : public RDGShader {
public:
    BEGIN_SHADER_PARAMETERS(Params)
        SHADER_RESOURCE_PARAMETER(Texture2D, InDepthBuffer)
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWOutDepthBounds)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Params)
    DECLARE_SHADER()
    constexpr static uint32_t kTileSize = 16;
};
IMPLEMENT_RDG_COMPUTE_SHADER(RasterDepthBoundsShader,
    "mi/renderer/shaders/RasterDepthBounds.hlsl", "ComputeRasterDepthBounds");

void Renderer::Render_ComputeHiZBuffer(
    [[maybe_unused]] RendererView * view, RenderGraphBuilder & builder
) {
    RDGSectionGuard section(builder, "Render_ComputeHiZBuffer");
    auto & lib = RDGShaderLibrary::Get();
    uint32_t max_resolution = std::max(
        view->film_width_, view->film_height_
    );
    uint32_t hiz_levels = 0;
    while ((1u << hiz_levels) < max_resolution) hiz_levels ++;
    uint32_t hiz_dimensions = 1 << (hiz_levels - 1);
    view->hzb_ = RDGTexture::Create(
        RHITextureDesc {
            RHITextureType::k2D, RHITextureDimensions {hiz_dimensions, hiz_dimensions, 1u},
            hiz_levels, 1u, PixelFormatType::kR32_FLOAT,
            RHITextureUsageFlagBits::kUnorderedAccess | RHITextureUsageFlagBits::kShaderResource
        }
    );
    view->hzb_->SetName("HiZBuffer");
    view->far_hzb_ = RDGTexture::Create(
        RHITextureDesc {
            RHITextureType::k2D, RHITextureDimensions {hiz_dimensions, hiz_dimensions, 1u},
            hiz_levels, 1u, PixelFormatType::kR32_FLOAT,
            RHITextureUsageFlagBits::kUnorderedAccess | RHITextureUsageFlagBits::kShaderResource
        }
    );
    view->far_hzb_->SetName("FarHiZBuffer");
    view->or_flags_ = RDGTexture::Create(
        RHITextureDesc {
            RHITextureType::k2D, RHITextureDimensions {hiz_dimensions, hiz_dimensions, 1u},
            hiz_levels, 1u, PixelFormatType::kR8_UINT,
            RHITextureUsageFlagBits::kUnorderedAccess | RHITextureUsageFlagBits::kShaderResource
        }
    );
    view->or_flags_->SetName("OrFlags");

    for (uint32_t level = 0; level < hiz_levels; level++) {
        auto ini = RDGShaderInitializationInfo{};
        if (level == 0) ini.optional_macros.push_back("DEPTH_AS_INPUT");
        auto shader = lib.GetShader<ComputeHiZBufferShader>(ini);
        auto params = builder.Allocate<ComputeHiZBufferShader::ShaderParameters>();
        params->PointEdgeSampler = RHI::Get().GetGlobalSamplers().point_edge;
        params->View = view->view_common_params_;
        params->InDepthBuffer = view->g_buffer_->G_depth_.Raw();
        params->InFlagsBuffer = view->g_buffer_->G_flags_.Raw();
        params->RWInHiZBuffer = level == 0 ? nullptr : view->hzb_.Raw();
        params->RWInHiZBuffer.mip_level = level == 0 ? 0 : (level - 1);
        params->RWInFarHiZBuffer = level == 0 ? nullptr : view->far_hzb_.Raw();
        params->RWInFarHiZBuffer.mip_level = level == 0 ? 0 : (level - 1);
        params->RWInOrFlagsBuffer = level == 0 ? nullptr : view->or_flags_.Raw();
        params->RWInOrFlagsBuffer.mip_level = level == 0 ? 0 : (level - 1);
        params->RWOutHiZBuffer = view->hzb_.Raw();
        params->RWOutHiZBuffer.mip_level = level;
        params->RWOutFarHiZBuffer = view->far_hzb_.Raw();
        params->RWOutFarHiZBuffer.mip_level = level;
        params->RWOutOrFlagsBuffer = view->or_flags_.Raw();
        params->RWOutOrFlagsBuffer.mip_level = level;
        auto groups = glm::uvec2(
            DivideAndRoundUp(1 << (hiz_levels - level - 1), ComputeHiZBufferShader::kTileSize),
            DivideAndRoundUp(1 << (hiz_levels - level - 1), ComputeHiZBufferShader::kTileSize)
        );
        builder.AddPass<ComputeHiZBufferShader>(
            {}, shader, params,
            [shader, params, groups](RDGPass * pass, RHICommandQueueGraphics & queue) {
                auto tid = pass->GetParameterTableId();
                RDGCommandHelper::Dispatch(queue, shader, tid, groups.x, groups.y);
            }
        )->SetName("ComputeHiZBuffer Level " + std::to_string(level));
    }

    view->main_cull_view_.CaptureHistory(view->hzb_, view->far_hzb_, view->or_flags_);

    if (view->film_width_ == 0 || view->film_height_ == 0) return;
    const uint64_t frame_index = RHI::Get().GetFrameIndex();
    auto & readback_slot = view->PrepareRasterDepthBoundsReadback(frame_index);
    const glm::uvec2 dimensions = readback_slot.dimensions;
    const size_t byte_size = static_cast<size_t>(dimensions.x) * dimensions.y * sizeof(glm::vec2);
    auto depth_bounds = RDGBuffer::Create(RHIBufferUsageFlagBits::kStorage, byte_size);
    depth_bounds->SetName("Raster Depth Bounds");
    depth_bounds->SetExport();
    auto shader = lib.GetShader<RasterDepthBoundsShader>();
    auto params = builder.Allocate<RasterDepthBoundsShader::ShaderParameters>();
    params->InDepthBuffer = view->g_buffer_->G_depth_.Raw();
    params->RWOutDepthBounds = depth_bounds.Raw();
    const uint32_t groups_x = DivideAndRoundUp(dimensions.x, RasterDepthBoundsShader::kTileSize);
    const uint32_t groups_y = DivideAndRoundUp(dimensions.y, RasterDepthBoundsShader::kTileSize);
    builder.AddPass<RasterDepthBoundsShader>({}, shader, params,
        [shader, params, groups_x, groups_y](RDGPass * pass, RHICommandQueueGraphics & queue) {
            RDGCommandHelper::Dispatch(queue, shader, pass->GetParameterTableId(), groups_x, groups_y);
        })->SetName("Compute Raster Depth Bounds");
    Helpers::ReadbackWithRDG(builder, depth_bounds.Raw(), 0,
        RHIBufferSpan {readback_slot.buffer.Raw(), 0, byte_size});
}

MI_NAMESPACE_END
