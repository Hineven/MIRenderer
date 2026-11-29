/*
 * Created: 2026/11/29
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <renderer/mi_renderer.h>
#include <renderer/mi_giga_voxel.h>
#include <renderer/mi_resource_allocator.h>
#include <renderer/mi_buffer_heap.h>
#include <renderer/r_geometry_buffer.h>
#include <rhi/rhi_buffer.h>
#include <rdg/rdg_cmd.h>
#include <rdg/rdg_builder.h>
#include <rdg/rdg_shader.h>
#include <rdg/rdg_helper.h>

#include "r_view_common.h"

MI_NAMESPACE_BEGIN

class DecodeVisibilityShader : public RDGShader {
public:
    BEGIN_SHADER_PARAMETERS(Params)
        SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableTransformBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableWorldBaseBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableNormalTransformBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, PrevRenderableTransformBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, PrevRenderableWorldBaseBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableHashBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, PrevRenderableHashBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, StaticMeshDescriptionBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, StaticMeshHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GeometryHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, MaterialHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, IndexBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, VertexBuffer)

        // GigaVoxel buffers (for the GigaVoxel decode branch).
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelVertexBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelIndexBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelChunkHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelChunkTransformBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, PrevGigaVoxelChunkTransformBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelChunkNonEmptySubchunkMetadataBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelMaterialBuffer)

        SHADER_RESOURCE_PARAMETER(SamplerState, LinearWrapSampler)
        SHADER_RESOURCE_PARAMETER(SamplerState, PointWrapSampler)

        SHADER_RESOURCE_PARAMETER(Texture2D, VisibilityTexture)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWAlbedo)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWNormal)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWGeometryNormal)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWEmission)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWMetallicRoughness)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWMotionVector)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWWorldPosition)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWRenderPosition)
        SHADER_RESOURCE_PARAMETER(Texture2D, DepthTexture)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Params)
    DECLARE_SHADER()
    constexpr static uint32_t kTileSize = 16;
    static std::vector<std::string> GetShaderDefaultMacros() {
        return {
            "TILE_SIZE=" + std::to_string(kTileSize)
        };
    }
};

IMPLEMENT_RDG_COMPUTE_SHADER(DecodeVisibilityShader, "mi/renderer/shaders/DrawStaticMeshes.hlsl", "DecodeVisibility");

void Renderer::Render_DecodeVisibility(RendererView * view, RenderGraphBuilder & builder) {
    RDGSectionGuard section_guard(builder, "Render_DecodeVisibility");
    auto shader = RDGShaderLibrary::Get().GetShader<DecodeVisibilityShader>();
    auto tiles_x = DivideAndRoundUp(view->film_width_, DecodeVisibilityShader::kTileSize);
    auto tiles_y = DivideAndRoundUp(view->film_height_, DecodeVisibilityShader::kTileSize);
    auto params = builder.Allocate<DecodeVisibilityShader::Params>();
    {
        params->View = view->view_common_params_;
        params->RenderableHeaderBuffer = builder.Import(view->scene_->GetDeviceScene()->d_renderable_headers_.Raw());
        params->RenderableTransformBuffer = builder.Import(view->scene_->GetDeviceScene()->d_renderable_transforms_.Raw());
        params->RenderableWorldBaseBuffer = builder.Import(view->scene_->GetDeviceScene()->d_renderable_world_bases_.Raw());
        params->RenderableNormalTransformBuffer = builder.Import(view->scene_->GetDeviceScene()->d_renderable_normal_transforms_.Raw());
        params->PrevRenderableTransformBuffer = builder.Import(device_allocator_->GetPrevRenderableTransformBuffer());
        params->PrevRenderableWorldBaseBuffer = builder.Import(device_allocator_->GetPrevRenderableWorldBaseBuffer());
        params->RenderableHashBuffer = builder.Import(device_allocator_->GetRenderableHashBuffer());
        params->PrevRenderableHashBuffer = builder.Import(device_allocator_->GetPrevRenderableHashBuffer());
        params->StaticMeshDescriptionBuffer = builder.Import(device_allocator_->static_mesh_description_uber_buffer_->GetRHI());
        params->StaticMeshHeaderBuffer = builder.Import(device_allocator_->static_mesh_header_buffer_.Raw());
        params->GeometryHeaderBuffer = builder.Import(device_allocator_->geometry_header_buffer_.Raw());
        params->MaterialHeaderBuffer = builder.Import(device_allocator_->material_header_buffer_.Raw());
        params->IndexBuffer = builder.Import(device_allocator_->index_uber_buffer_->GetRHI());
        params->VertexBuffer = builder.Import(device_allocator_->vertex_uber_buffer_->GetRHI());
        // GigaVoxel buffers (for the GigaVoxel decode branch).
        params->GigaVoxelHeaderBuffer = builder.Import(device_allocator_->GetGigaVoxelHeaderBuffer());
        params->GigaVoxelVertexBuffer = builder.Import(GigaVoxel::GetGlobalGeometryHeap()->GetGPUVertexBuffer());
        params->GigaVoxelIndexBuffer = builder.Import(GigaVoxel::GetGlobalGeometryHeap()->GetGPUIndexBuffer());
        params->GigaVoxelChunkHeaderBuffer = builder.Import(GigaVoxel::GetGlobalGeometryHeap()->GetGPUChunkHeaderBuffer());
        params->GigaVoxelChunkTransformBuffer = giga_voxel_draw_transforms_buffer_
            ? builder.Import(giga_voxel_draw_transforms_buffer_.Raw()) : nullptr;
        params->PrevGigaVoxelChunkTransformBuffer = prev_giga_voxel_draw_transforms_buffer_
            ? builder.Import(prev_giga_voxel_draw_transforms_buffer_.Raw()) : nullptr;
        params->GigaVoxelChunkNonEmptySubchunkMetadataBuffer = builder.Import(
            device_allocator_->GetGigaVoxelChunkNonEmptySubchunkMetadataBuffer()->GetRHI(0));
        params->GigaVoxelMaterialBuffer = builder.Import(device_allocator_->GetGigaVoxelChunkMaterialBuffer()->GetRHI(0));
        params->LinearWrapSampler = RHI::Get().GetGlobalSamplers().linear_wrap;
        params->PointWrapSampler = RHI::Get().GetGlobalSamplers().point_wrap;
        params->RWAlbedo = view->g_buffer_->G_albedo_.Raw();
        params->RWNormal = view->g_buffer_->G_normal_.Raw();
        params->RWGeometryNormal = view->g_buffer_->G_geometry_normal_.Raw();
        params->RWEmission = view->g_buffer_->G_emission_.Raw();
        params->RWMetallicRoughness = view->g_buffer_->G_metallic_roughness_.Raw();
        params->RWMotionVector = view->g_buffer_->G_motion_vector_.Raw();
        params->RWWorldPosition = view->g_buffer_->G_world_position_.Raw();
        params->RWRenderPosition = view->g_buffer_->G_render_position_.Raw();
        params->VisibilityTexture = view->g_buffer_->G_visibility_.Raw();
        params->DepthTexture = view->g_buffer_->G_depth_.Raw();
    }
    Helpers::AddComputePass(builder, shader, params, tiles_x, tiles_y);
}

MI_NAMESPACE_END
