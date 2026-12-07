/*
 * Created: 2026/11/28
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <bit>

#include <renderer/mi_renderer.h>
#include <renderer/mi_scene.h>
#include <renderer/mi_giga_voxel.h>
#include <renderer/mi_resource_allocator.h>
#include <renderer/mi_static_mesh.h>
#include <renderer/mi_buffer_heap.h>
#include <rdg/rdg_helper.h>
#include <rdg/rdg_resource.h>
#include <rdg/rdg_cmd.h>
#include <rdg/rdg_shader.h>

#include "r_persistent.h"
#include "shaders/shared/SharedSunShadow.hlsl"

MI_NAMESPACE_BEGIN

static CVar<int> CVar_SunShadowDebugLevel(
    "r.sun_shadow.debug_level",
    "Force one clipmap level for debug culling/depth exports; -1 uses the interleaved scheduler.",
    -1
);

namespace {

uint64_t GetSunDirectionRevision(glm::vec3 direction) {
    const float len2 = glm::dot(direction, direction);
    direction = len2 > 1e-12f ? glm::normalize(direction) : glm::vec3(0.0f, -1.0f, 0.0f);
    uint64_t revision = 0x9E3779B97F4A7C15ull;
    for (uint32_t axis = 0; axis < 3; ++axis) {
        uint64_t value = std::bit_cast<uint32_t>(direction[axis]);
        revision = (revision ^ value) * 1099511628211ull;
    }
    return revision;
}

} // namespace

class SunShadowStaticMeshShader : public RDGShader {
public:
    BEGIN_SHADER_PARAMETERS(Params)
        SHADER_UNIFORM_BUFFER(SunShadowLightShaderParameters, LightView)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableTransformBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableWorldBaseBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableIndexAndDescriptorIndexBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, StaticMeshDescriptionBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, StaticMeshHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, MaterialHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(SamplerState, LinearWrapSampler)
        SHADER_VERTEX_BUFFER(sizeof(DefaultStaticMeshVertex), VertexBuffer)
        SHADER_VERTEX_ATTRIBUTE(0, offsetof(DefaultStaticMeshVertex, Position), RHIVertexAttributeFormatType::k3xFp32, position)
        SHADER_VERTEX_ATTRIBUTE(0, offsetof(DefaultStaticMeshVertex, Normal), RHIVertexAttributeFormatType::k3xFp32, normal)
        SHADER_VERTEX_ATTRIBUTE(0, offsetof(DefaultStaticMeshVertex, UV), RHIVertexAttributeFormatType::k2xFp32, uv)
        SHADER_RENDER_TARGET(PixelFormatType::kD32_FLOAT, Depth, {})
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Params)
    DECLARE_SHADER()

    static RDGShaderPipelineConfig GetShaderPipelineConfig() {
        RDGShaderPipelineConfig config {};
        config.depth_compare_op = RHIDepthCompareOpType::kGreater;
        return config;
    }
};

IMPLEMENT_RDG_GRAPHICS_SHADER(SunShadowStaticMeshShader,
    "mi/renderer/shaders/SunShadow.hlsl", "SunShadowStaticMeshVS", "SunShadowStaticMeshPS");

class SunShadowGigaVoxelOpaqueShader : public RDGShader {
public:
    BEGIN_SHADER_PARAMETERS(Params)
        SHADER_UNIFORM_BUFFER(SunShadowLightShaderParameters, LightView)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableIndexAndChunkIndexBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelChunkHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelChunkTransformBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableTransformBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableWorldBaseBuffer)
        SHADER_VERTEX_BUFFER(sizeof(GigaVoxelVertex), VertexBuffer)
        SHADER_VERTEX_ATTRIBUTE(0, offsetof(GigaVoxelVertex, position), RHIVertexAttributeFormatType::k3xFp32, position)
        SHADER_RENDER_TARGET(PixelFormatType::kD32_FLOAT, Depth, {})
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Params)
    DECLARE_SHADER()

    static RDGShaderPipelineConfig GetShaderPipelineConfig() {
        RDGShaderPipelineConfig config {};
        config.depth_compare_op = RHIDepthCompareOpType::kGreater;
        return config;
    }
};

IMPLEMENT_RDG_GRAPHICS_SHADER(SunShadowGigaVoxelOpaqueShader,
    "mi/renderer/shaders/SunShadow.hlsl", "SunShadowGigaVoxelVS", "SunShadowGigaVoxelOpaquePS");

class SunShadowGigaVoxelMaskedShader : public RDGShader {
public:
    BEGIN_SHADER_PARAMETERS(Params)
        SHADER_UNIFORM_BUFFER(SunShadowLightShaderParameters, LightView)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableIndexAndChunkIndexBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelChunkHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelChunkTransformBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableTransformBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableWorldBaseBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelVertexBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelIndexBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelChunkNonEmptySubchunkMetadataBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelMaterialBuffer)
        SHADER_RESOURCE_PARAMETER(SamplerState, PointWrapSampler)
        SHADER_VERTEX_BUFFER(sizeof(GigaVoxelVertex), VertexBuffer)
        SHADER_VERTEX_ATTRIBUTE(0, offsetof(GigaVoxelVertex, position), RHIVertexAttributeFormatType::k3xFp32, position)
        SHADER_RENDER_TARGET(PixelFormatType::kD32_FLOAT, Depth, {})
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Params)
    DECLARE_SHADER()

    static RDGShaderPipelineConfig GetShaderPipelineConfig() {
        RDGShaderPipelineConfig config {};
        config.depth_compare_op = RHIDepthCompareOpType::kGreater;
        return config;
    }
};

IMPLEMENT_RDG_GRAPHICS_SHADER(SunShadowGigaVoxelMaskedShader,
    "mi/renderer/shaders/SunShadow.hlsl", "SunShadowGigaVoxelVS", "SunShadowGigaVoxelMaskedPS");

class SunShadowDepthCopyShader : public RDGShader {
public:
    BEGIN_SHADER_PARAMETERS(Params)
        SHADER_UNIFORM_BUFFER(SunShadowDebugShaderParameters, Debug)
        SHADER_RESOURCE_PARAMETER(Texture2DArray, SunShadowDepthArray)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, SunShadowDepthCopy)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Params)
    DECLARE_SHADER()
};

IMPLEMENT_RDG_COMPUTE_SHADER(SunShadowDepthCopyShader,
    "mi/renderer/shaders/SunShadowDebug.hlsl", "CopySunShadowDepthLayer");

void Renderer::Render_PrepareSunShadow(RendererView * view, RenderGraphBuilder & builder) {
    ctx.sun_shadow.batches.clear();
    ctx.sun_shadow.active_level = kInvalidSunShadowLevel;
    ctx.sun_shadow.d_level_view_matrix = nullptr;
    ctx.sun_shadow.d_level_parameters = nullptr;
    ctx.sun_shadow.d_debug_depth_copy = nullptr;
    if ((!CVar_SunShadowEnable.Get()
            && !CVar_SunShadowDebugCulling.Get() && !CVar_SunShadowDebugDepth.Get())
        || !CVar_DrawRegistryEnable.Get()) return;

    auto * clipmap = view->persistent_data_->sun_shadow_clipmap_.Raw();
    mi_assert(clipmap, "Sun shadow persistent data must exist before culling.");
    const auto & light = view->scene_->directional_light_;
    const auto & main_view = view->main_cull_view_.GetCurrentState();
    const uint64_t sun_revision = GetSunDirectionRevision(light.direction);
    const uint64_t geometry_revision = draw_registry_adapter_->GetStats().content_revision;
    std::array<SunShadowRasterState, kSunShadowLevelCount> candidates;
    auto & levels = clipmap->GetLevels();
    for (uint32_t level = 0; level < kSunShadowLevelCount; ++level) {
        candidates[level] = clipmap->BuildLevelRasterState(
            level, main_view, light.direction, view->scene_->GetAABB());
        levels[level].dirty = clipmap->NeedsLevelRaster(
            level, candidates[level], sun_revision, geometry_revision);
    }
    uint32_t active_level = clipmap->SelectLevelToRaster(main_view.frame_index);
    if (active_level == kInvalidSunShadowLevel
        && (CVar_SunShadowDebugCulling.Get() || CVar_SunShadowDebugDepth.Get())) {
        active_level = 0;
    }
    if ((CVar_SunShadowDebugCulling.Get() || CVar_SunShadowDebugDepth.Get())
        && CVar_SunShadowDebugLevel.Get() >= 0
        && CVar_SunShadowDebugLevel.Get() < static_cast<int>(kSunShadowLevelCount)) {
        active_level = static_cast<uint32_t>(CVar_SunShadowDebugLevel.Get());
    }
    if (active_level == kInvalidSunShadowLevel) {
        Render_UploadSunShadowParameters(view, builder);
        return;
    }
    ctx.sun_shadow.active_level = active_level;
    ctx.sun_shadow.raster_state = candidates[active_level];
    ctx.sun_shadow.sun_direction_revision = sun_revision;
    ctx.sun_shadow.geometry_revision = geometry_revision;

    constexpr size_t kMaxSparseCommandCount = 1 << 20;
    constexpr uint64_t kMaxIndexWork = 1ull << 32;
    size_t sparse_command_count = 0;
    uint64_t index_work = 0;
    bool valid_layout = true;
    for (const DrawBatchId batch_id : draw_registry_.GetOrderedBatchIds()) {
        const auto & batch = *draw_registry_.GetBatch(batch_id);
        if (!batch.active || batch.retired
            || batch.pass_family != DrawPassFlags(DrawPassFlagBits::kShadowDepth)
            || batch.range_cull_data.empty() || batch.binding_stride == 0
            || !batch.vertex_buffer || !batch.index_buffer) continue;
        const size_t range_count = batch.range_cull_data.size();
        if (batch.binding_table.size() != range_count * batch.binding_stride) {
            valid_layout = false;
            break;
        }
        sparse_command_count += range_count;
        for (const auto & range : batch.range_cull_data) {
            if (range.active) index_work += range.base_command.index_count;
        }
    }
    if (!valid_layout || sparse_command_count > kMaxSparseCommandCount || index_work > kMaxIndexWork) {
        clipmap->CancelLevelRaster(active_level);
        ctx.sun_shadow.active_level = kInvalidSunShadowLevel;
        Render_UploadSunShadowParameters(view, builder);
        return;
    }

    if (clipmap->ConsumeInitialClearRequest()) {
        Helpers::Clear(builder, clipmap->GetDepthArray(), glm::vec4(0.0f),
            0, 0, kSunShadowLevelCount);
    }
    clipmap->BeginLevelRaster(active_level, ctx.sun_shadow.raster_state);
    const auto & level = levels[active_level];
    const std::string level_prefix = "SunShadowL" + std::to_string(active_level);
    ctx.sun_shadow.d_level_view_matrix = RDGBuffer::Create(
        RHIBufferUsageFlagBits::kStorage, sizeof(glm::mat4));
    ctx.sun_shadow.d_level_view_matrix->SetName(level_prefix + "ViewMatrix");
    const glm::mat4 level_view_matrix = glm::mat4(ctx.sun_shadow.raster_state.view_state.world_to_ndc_reversed_z);
    Helpers::UploadWithRDG(builder, ctx.sun_shadow.d_level_view_matrix.Raw(),
        &level_view_matrix, sizeof(level_view_matrix));

    for (const DrawBatchId batch_id : draw_registry_.GetOrderedBatchIds()) {
        const auto & batch = *draw_registry_.GetBatch(batch_id);
        if (!batch.active || batch.retired
            || batch.pass_family != DrawPassFlags(DrawPassFlagBits::kShadowDepth)
            || batch.range_cull_data.empty() || batch.binding_stride == 0
            || !batch.vertex_buffer || !batch.index_buffer) continue;
        const size_t range_count = batch.range_cull_data.size();
        if (range_count > kMaxSparseCommandCount) continue;

        FrameContext::SunShadow::BatchOutput output {};
        output.batch_id = batch.id;
        const std::string prefix = level_prefix + "Batch" + std::to_string(batch.id);
        output.commands = RDGBuffer::Create(
            RHIBufferUsageFlagBits::kStorage | RHIBufferUsageFlagBits::kIndirect,
            range_count * sizeof(RHIDrawIndexedIndirectCommand));
        output.commands->SetName(prefix + "DrawCommands");
        output.command_count = RDGBuffer::Create(
            RHIBufferUsageFlagBits::kStorage | RHIBufferUsageFlagBits::kIndirect, sizeof(uint32_t));
        output.command_count->SetName(prefix + "DrawCommandCount");
        output.bindings = RDGBuffer::Create(
            RHIBufferUsageFlagBits::kStorage, batch.binding_table.size());
        output.bindings->SetName(prefix + "Bindings");
        Helpers::Clear(builder, output.bindings.Raw(), 0);
        view->upload_context_.Add(output.bindings.Raw(), batch.binding_table.data(),
            batch.binding_table.size());
        Render_CullDrawBatch(builder, level.cull_view, view->render_base_, batch, ctx.d_draw_item_cull_data.Raw(),
            output.commands.Raw(), output.command_count.Raw(), 0, 0, 0);
        view->upload_context_.AddExtraBarrier(output.commands.Raw());
        view->upload_context_.AddExtraBarrier(output.bindings.Raw());
        ctx.sun_shadow.batches.push_back(std::move(output));
    }
    if (!CVar_SunShadowEnable.Get() && !CVar_SunShadowDebugDepth.Get()) {
        clipmap->CancelLevelRaster(active_level);
        Render_UploadSunShadowParameters(view, builder);
    }
}

void Renderer::Render_DrawSunShadow(RendererView * view, RenderGraphBuilder & builder) {
    if (ctx.sun_shadow.active_level == kInvalidSunShadowLevel
        || (!CVar_SunShadowEnable.Get() && !CVar_SunShadowDebugDepth.Get())
        || !CVar_DrawRegistryEnable.Get()) return;
    RDGSectionGuard section(builder, "Render_DrawSunShadow");
    const uint32_t active_level = ctx.sun_shadow.active_level;
    auto * clipmap = view->persistent_data_->sun_shadow_clipmap_.Raw();
    Helpers::Clear(builder, clipmap->GetDepthArray(), glm::vec4(0.0f), 0, active_level, 1);

    auto light_view = builder.Allocate<SunShadowLightShaderParameters>();
    const glm::dmat4 render_origin = glm::translate(glm::dmat4(1.0), view->render_origin_);
    light_view->RenderToNDCReversedZ =
        glm::mat4(ctx.sun_shadow.raster_state.view_state.world_to_ndc_reversed_z * render_origin);
    light_view->RenderBase = view->render_base_;
    light_view->Padding = 0;
    auto * scene = view->scene_->GetDeviceScene();
    auto * heap = GigaVoxel::GetGlobalGeometryHeap();

    for (const auto & output : ctx.sun_shadow.batches) {
        const auto * batch = draw_registry_.GetBatch(output.batch_id);
        if (!batch || !batch->active || batch->retired) continue;
        // The translucent and the liquid GigaVoxel groups cast no shadow.
        if (batch->source_type != DrawSourceType::kStaticMesh
            && batch->pipeline_key >= kGigaVoxelBinaryDrawGroupCount) continue;
        const uint32_t command_capacity = static_cast<uint32_t>(batch->range_cull_data.size());
        auto * vertex_buffer = batch->vertex_buffer.Raw();
        auto * index_buffer = batch->index_buffer.Raw();
        const auto cull_mode = batch->cull_mode;
        auto * commands = output.commands.Raw();
        auto * command_count_buffer = output.command_count.Raw();

        if (batch->source_type == DrawSourceType::kStaticMesh) {
            auto params = builder.Allocate<SunShadowStaticMeshShader::Params>();
            params->LightView = light_view;
            params->RenderableHeaderBuffer = builder.Import(scene->d_renderable_headers_.Raw());
            params->RenderableTransformBuffer = builder.Import(scene->d_renderable_transforms_.Raw());
            params->RenderableWorldBaseBuffer = builder.Import(scene->d_renderable_world_bases_.Raw());
            params->RenderableIndexAndDescriptorIndexBuffer = output.bindings.Raw();
            params->StaticMeshDescriptionBuffer = builder.Import(
                device_allocator_->GetStaticMeshDescriptionUberBuffer()->GetRHI());
            params->StaticMeshHeaderBuffer = builder.Import(device_allocator_->GetStaticMeshHeaderBuffer());
            params->MaterialHeaderBuffer = builder.Import(device_allocator_->GetMaterialHeaderBuffer());
            params->LinearWrapSampler = RHI::Get().GetGlobalSamplers().linear_wrap;
            params->Depth = clipmap->GetDepthArray();
            params->Depth.array_layer = active_level;
            params->Depth.load_op = RHILoadOpType::kLoad;
            auto shader = RDGShaderLibrary::Get().GetShader<SunShadowStaticMeshShader>();
            auto pass = builder.AddPass<SunShadowStaticMeshShader>({}, shader, params,
                [params, shader, vertex_buffer, index_buffer, cull_mode, commands, command_count_buffer, command_capacity](
                    RDGPass * pass, RHICommandQueueGraphics & queue) {
                    RDGCommandHelper::BeginGraphicsRender(queue, shader, pass->GetParameterTableId(),
                        &SunShadowStaticMeshShader::GetShaderParamStructInfo()->render_pass_info_, params);
                    queue.SetCullMode(cull_mode);
                    queue.BindVertexBuffer(0, vertex_buffer->GetSpan());
                    queue.DrawIndexedIndirectCount(
                        index_buffer->GetSpan(), commands->GetRHI(), command_count_buffer->GetRHI(), command_capacity);
                    RDGCommandHelper::EndGraphicsRender(queue);
                });
            pass->AddBufferH(commands, RHIGPUAccessFlagBits::kIndirectCommandRead);
            pass->AddBufferH(command_count_buffer, RHIGPUAccessFlagBits::kIndirectCommandRead);
            continue;
        }

        const bool masked = batch->pipeline_key != 0;
        if (!masked) {
            auto params = builder.Allocate<SunShadowGigaVoxelOpaqueShader::Params>();
            params->LightView = light_view;
            params->RenderableIndexAndChunkIndexBuffer = output.bindings.Raw();
            params->GigaVoxelChunkHeaderBuffer = builder.Import(heap->GetGPUChunkHeaderBuffer());
            params->GigaVoxelChunkTransformBuffer = giga_voxel_draw_transforms_buffer_
                ? builder.Import(giga_voxel_draw_transforms_buffer_.Raw()) : nullptr;
            params->RenderableHeaderBuffer = builder.Import(scene->d_renderable_headers_.Raw());
            params->RenderableTransformBuffer = builder.Import(scene->d_renderable_transforms_.Raw());
            params->RenderableWorldBaseBuffer = builder.Import(scene->d_renderable_world_bases_.Raw());
            params->Depth = clipmap->GetDepthArray();
            params->Depth.array_layer = active_level;
            params->Depth.load_op = RHILoadOpType::kLoad;
            auto shader = RDGShaderLibrary::Get().GetShader<SunShadowGigaVoxelOpaqueShader>();
            auto pass = builder.AddPass<SunShadowGigaVoxelOpaqueShader>({}, shader, params,
                [params, shader, vertex_buffer, index_buffer, cull_mode, commands, command_count_buffer, command_capacity](
                    RDGPass * pass, RHICommandQueueGraphics & queue) {
                    RDGCommandHelper::BeginGraphicsRender(queue, shader, pass->GetParameterTableId(),
                        &SunShadowGigaVoxelOpaqueShader::GetShaderParamStructInfo()->render_pass_info_, params);
                    queue.SetCullMode(cull_mode);
                    queue.BindVertexBuffer(0, vertex_buffer->GetSpan());
                    queue.DrawIndexedIndirectCount(
                        index_buffer->GetSpan(), commands->GetRHI(), command_count_buffer->GetRHI(), command_capacity);
                    RDGCommandHelper::EndGraphicsRender(queue);
                });
            pass->AddBufferH(commands, RHIGPUAccessFlagBits::kIndirectCommandRead);
            pass->AddBufferH(command_count_buffer, RHIGPUAccessFlagBits::kIndirectCommandRead);
        } else {
            auto params = builder.Allocate<SunShadowGigaVoxelMaskedShader::Params>();
            params->LightView = light_view;
            params->RenderableIndexAndChunkIndexBuffer = output.bindings.Raw();
            params->GigaVoxelChunkHeaderBuffer = builder.Import(heap->GetGPUChunkHeaderBuffer());
            params->GigaVoxelChunkTransformBuffer = giga_voxel_draw_transforms_buffer_
                ? builder.Import(giga_voxel_draw_transforms_buffer_.Raw()) : nullptr;
            params->RenderableHeaderBuffer = builder.Import(scene->d_renderable_headers_.Raw());
            params->RenderableTransformBuffer = builder.Import(scene->d_renderable_transforms_.Raw());
            params->RenderableWorldBaseBuffer = builder.Import(scene->d_renderable_world_bases_.Raw());
            params->GigaVoxelHeaderBuffer = builder.Import(device_allocator_->GetGigaVoxelHeaderBuffer());
            params->GigaVoxelVertexBuffer = builder.Import(heap->GetGPUVertexBuffer());
            params->GigaVoxelIndexBuffer = builder.Import(heap->GetGPUIndexBuffer());
            params->GigaVoxelChunkNonEmptySubchunkMetadataBuffer = builder.Import(
                device_allocator_->GetGigaVoxelChunkNonEmptySubchunkMetadataBuffer()->GetRHI(0));
            params->GigaVoxelMaterialBuffer = builder.Import(
                device_allocator_->GetGigaVoxelChunkMaterialBuffer()->GetRHI(0));
            params->PointWrapSampler = RHI::Get().GetGlobalSamplers().point_wrap;
            params->Depth = clipmap->GetDepthArray();
            params->Depth.array_layer = active_level;
            params->Depth.load_op = RHILoadOpType::kLoad;
            auto shader = RDGShaderLibrary::Get().GetShader<SunShadowGigaVoxelMaskedShader>();
            auto pass = builder.AddPass<SunShadowGigaVoxelMaskedShader>({}, shader, params,
                [params, shader, vertex_buffer, index_buffer, cull_mode, commands, command_count_buffer, command_capacity](
                    RDGPass * pass, RHICommandQueueGraphics & queue) {
                    RDGCommandHelper::BeginGraphicsRender(queue, shader, pass->GetParameterTableId(),
                        &SunShadowGigaVoxelMaskedShader::GetShaderParamStructInfo()->render_pass_info_, params);
                    queue.SetCullMode(cull_mode);
                    queue.BindVertexBuffer(0, vertex_buffer->GetSpan());
                    queue.DrawIndexedIndirectCount(
                        index_buffer->GetSpan(), commands->GetRHI(), command_count_buffer->GetRHI(), command_capacity);
                    RDGCommandHelper::EndGraphicsRender(queue);
                });
            pass->AddBufferH(commands, RHIGPUAccessFlagBits::kIndirectCommandRead);
            pass->AddBufferH(command_count_buffer, RHIGPUAccessFlagBits::kIndirectCommandRead);
        }
    }
    if (CVar_SunShadowDebugDepth.Get()) {
        ctx.sun_shadow.d_debug_depth_copy = RDGTexture::Create2D(
            kSunShadowResolution, kSunShadowResolution, PixelFormatType::kR32_FLOAT,
            RHITextureUsageFlagBits::kUnorderedAccess | RHITextureUsageFlagBits::kTransferSrc);
        ctx.sun_shadow.d_debug_depth_copy->SetName(
            "SunShadowL" + std::to_string(active_level) + "DepthCopy");
        auto copy_params = builder.Allocate<SunShadowDepthCopyShader::Params>();
        copy_params->Debug = builder.Allocate<SunShadowDebugShaderParameters>();
        copy_params->Debug->Level = active_level;
        copy_params->Debug->Padding = {};
        copy_params->SunShadowDepthArray = clipmap->GetDepthArray();
        copy_params->SunShadowDepthCopy = ctx.sun_shadow.d_debug_depth_copy.Raw();
        auto copy_shader = RDGShaderLibrary::Get().GetShader<SunShadowDepthCopyShader>();
        const uint32_t copy_groups = DivideAndRoundUp(kSunShadowResolution, 8u);
        Helpers::AddComputePass<SunShadowDepthCopyShader>(
            builder, copy_shader, copy_params, copy_groups, copy_groups);
    }
    clipmap->CommitLevelRaster(active_level, ctx.sun_shadow.raster_state,
        ctx.sun_shadow.sun_direction_revision, ctx.sun_shadow.geometry_revision);
    Render_UploadSunShadowParameters(view, builder);
}

void Renderer::Render_UploadSunShadowParameters(RendererView * view, RenderGraphBuilder & builder) {
    const auto * clipmap = view->persistent_data_->sun_shadow_clipmap_.Raw();
    std::array<SunShadowLevelShaderParameters, kSunShadowLevelCount> published {};
    for (uint32_t level_index = 0; level_index < kSunShadowLevelCount; ++level_index) {
        const auto & level = clipmap->GetLevels()[level_index];
        auto & output = published[level_index];
        const glm::dmat4 render_origin = glm::translate(glm::dmat4(1.0), view->render_origin_);
        output.RenderToNDCReversedZ = glm::mat4(level.capture_world_to_ndc_reversed_z * render_origin);
        output.LightOriginAndExtent = glm::vec4(
            glm::vec3(level.light_origin - view->render_origin_), SunShadowClipmap::GetLevelExtentMeters(level_index));
        output.DepthRangeAndTexelSize = glm::vec4(
            glm::vec2(level.light_depth_range), static_cast<float>(level.texel_world_size), 0.0f);
        output.UpdateSerial = glm::uvec2(
            static_cast<uint32_t>(level.update_serial),
            static_cast<uint32_t>(level.update_serial >> 32));
        output.Ready = level.ready ? 1u : 0u;
        output.Padding = 0;
    }
    ctx.sun_shadow.d_level_parameters = RDGBuffer::Create(
        RHIBufferUsageFlagBits::kStorage, sizeof(published));
    ctx.sun_shadow.d_level_parameters->SetName("SunShadowLevels");
    Helpers::UploadWithRDG(builder, ctx.sun_shadow.d_level_parameters.Raw(),
        published.data(), sizeof(published));
}

MI_NAMESPACE_END
