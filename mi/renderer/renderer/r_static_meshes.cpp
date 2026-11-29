/*
 * Created: 2025/5/22
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <ranges>
#include <algorithm>
#include <cstring>
#include <renderer/mi_renderer.h>
#include <rhi/rhi_buffer.h>
#include <rdg/rdg_cmd.h>
#include <rdg/rdg_builder.h>
#include <rdg/rdg_shader.h>
#include <rdg/rdg_helper.h>

#include <renderer/mi_material.h>
#include <renderer/mi_renderable.h>
#include <renderer/mi_resource_allocator.h>
#include <renderer/mi_static_mesh.h>
#include <renderer/mi_buffer_heap.h>
#include <renderer/mi_giga_voxel.h>
#include <renderer/r_geometry_buffer.h>

#include "r_view_common.h"

MI_NAMESPACE_BEGIN

CVar<float> CVar_DeferredStaticMeshFragmentOpaqueThreshold(
    "r.static_mesh.fragment_opaque_threshold",
    "Threshold for determining whether a fragment of a static mesh is opaque or not. Fragments with alpha values below this threshold in the deferred rendering process will be discarded.",
    0.9f
);

struct DrawDeferredStaticMeshesShaderUB {
    float FragmentOpaqueThreshold;
    uint32_t Padding[3];
};

class DrawDeferredStaticMeshesShader : public RDGShader {
public:
    BEGIN_SHADER_PARAMETERS(Params)
        SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)
        SHADER_UNIFORM_BUFFER(DrawDeferredStaticMeshesShaderUB, UB)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableTransformBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableNormalTransformBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableIndexAndDescriptorIndexBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, MaterialHeaderBuffer)

        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GeometryHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, StaticMeshDescriptionBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, StaticMeshHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(SamplerState, LinearWrapSampler)
        SHADER_RESOURCE_PARAMETER(SamplerState, PointWrapSampler)

        SHADER_VERTEX_BUFFER(sizeof(DefaultStaticMeshVertex), VertexBuffer)
        SHADER_VERTEX_ATTRIBUTE(0, offsetof(DefaultStaticMeshVertex, Position), RHIVertexAttributeFormatType::k3xFp32, position)
        SHADER_VERTEX_ATTRIBUTE(0, offsetof(DefaultStaticMeshVertex, Normal), RHIVertexAttributeFormatType::k3xFp32, normal)
        SHADER_VERTEX_ATTRIBUTE(0, offsetof(DefaultStaticMeshVertex, UV), RHIVertexAttributeFormatType::k2xFp32, uv)


        SHADER_RENDER_TARGET(PixelFormatType::kR32G32B32A32_UINT, Visibility, {})
        SHADER_RENDER_TARGET(PixelFormatType::kD32_FLOAT, Depth, {})
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Params)
    DECLARE_SHADER()

    static RDGShaderPipelineConfig GetShaderPipelineConfig() {
        RDGShaderPipelineConfig config {};
        // Reversed-z depth buffer
        config.depth_compare_op = RHIDepthCompareOpType::kGreater;
        return config;
    }
};

IMPLEMENT_RDG_GRAPHICS_SHADER(DrawDeferredStaticMeshesShader, "mi/renderer/shaders/DrawStaticMeshes.hlsl", "DrawDeferredStaticMeshesVS", "DrawDeferredStaticMeshesPS");

void Renderer::Render_PrepareStaticMeshes (RendererView *view, [[maybe_unused]] RenderGraphBuilder &builder) {
    auto SpawnGPUDrawData = [&] (FrameContext::StaticMeshes & data, bool forward) {
        std::vector<const DrawBatch *> batches;
        for (const DrawBatchId batch_id : draw_registry_.GetOrderedBatchIds()) {
            const auto & batch = *draw_registry_.GetBatch(batch_id);
            if (!batch.active || batch.retired || batch.source_type != DrawSourceType::kStaticMesh
                || batch.pass_family != DrawPassFlags(DrawPassFlagBits::kMainRaster)
                || batch.pipeline_key != (forward ? 1u : 0u)) continue;
            batches.push_back(&batch);
        }
        uint32_t command_capacity = 0;
        for (const auto * batch : batches) command_capacity += static_cast<uint32_t>(batch->ranges_by_binding.size());
        data.d_static_draw_commands = RDGBuffer::Create(
            RHIBufferUsageFlagBits::kStorage | RHIBufferUsageFlagBits::kIndirect,
            sizeof(RHIDrawIndexedIndirectCommand) * command_capacity);
        data.d_static_draw_commands->SetName(
            forward ? "StaticMeshForwardDrawCommandsBuffer" : "StaticMeshDeferredDrawCommandsBuffer");
        data.d_static_draw_command_counts = RDGBuffer::Create(
            RHIBufferUsageFlagBits::kStorage | RHIBufferUsageFlagBits::kIndirect,
            sizeof(uint32_t) * batches.size());
        data.d_static_draw_command_counts->SetName(
            forward ? "StaticMeshForwardDrawCommandCountsBuffer" : "StaticMeshDeferredDrawCommandCountsBuffer");
        data.d_static_mesh_draw_command_renderable_descriptor_indices = RDGBuffer::Create(
            RHIBufferUsageFlagBits::kStorage, sizeof(uint32_t) * 2 * command_capacity);
        if (command_capacity != 0) {
            Helpers::Clear(builder, data.d_static_mesh_draw_command_renderable_descriptor_indices.Raw(), 0);
        }
        data.gpu_draw_batches.clear();
        data.gpu_draw_batches.reserve(batches.size());
        uint32_t first_command = 0;
        for (const auto * batch : batches) {
            const uint32_t count = static_cast<uint32_t>(batch->ranges_by_binding.size());
            if (count == 0) continue;
            const uint32_t count_offset = static_cast<uint32_t>(data.gpu_draw_batches.size());
            data.gpu_draw_batches.push_back({
                batch->vertex_buffer.Raw(), batch->index_buffer.Raw(), batch->cull_mode,
                first_command, count, count_offset});
            view->upload_context_.Add(data.d_static_mesh_draw_command_renderable_descriptor_indices.Raw(),
                batch->binding_table.data(), batch->binding_table.size(),
                static_cast<size_t>(first_command) * sizeof(uint32_t) * 2);
            Render_CullDrawBatch(builder, view->main_cull_view_, *batch, ctx.d_draw_item_cull_data.Raw(),
                data.d_static_draw_commands.Raw(), data.d_static_draw_command_counts.Raw(),
                first_command, count_offset, first_command);
            first_command += count;
        }
        view->upload_context_.AddExtraBarrier(data.d_static_draw_commands.Raw());
        view->upload_context_.AddExtraBarrier(data.d_static_mesh_draw_command_renderable_descriptor_indices.Raw());
    };

    auto SpawnRegistryDrawData = [&] (FrameContext::StaticMeshes & data, bool forward) {
        std::vector<const DrawBatch *> batches;
        for (const DrawBatchId batch_id : draw_registry_.GetOrderedBatchIds()) {
            const auto & batch = *draw_registry_.GetBatch(batch_id);
            if (!batch.active || batch.retired || batch.source_type != DrawSourceType::kStaticMesh
                || batch.pass_family != DrawPassFlags(DrawPassFlagBits::kMainRaster)
                || batch.pipeline_key != (forward ? 1u : 0u)) continue;
            batches.push_back(&batch);
        }
        for (const auto * batch : batches) {
            for (uint32_t binding_id = 0; binding_id < batch->ranges_by_binding.size(); ++binding_id) {
                DrawInvocationSortingHeader header {};
                header.vertex_buffer = batch->vertex_buffer.Raw();
                header.index_buffer = batch->index_buffer.Raw();
                header.cull_mode = batch->cull_mode;
                if (batch->binding_stride == sizeof(uint32_t) * 2
                    && batch->binding_table.size() >= (static_cast<size_t>(binding_id) + 1) * batch->binding_stride) {
                    const auto * binding = batch->binding_table.data()
                        + static_cast<size_t>(binding_id) * batch->binding_stride;
                    std::memcpy(&header.world_renderable_handle, binding, sizeof(uint32_t));
                    std::memcpy(&header.descriptor_index, binding + sizeof(uint32_t), sizeof(uint32_t));
                }
                const DrawRangeId range_id = batch->ranges_by_binding[binding_id];
                const auto * range = draw_registry_.GetRange(range_id);
                if (range && range->active && !range->retired
                    && ctx.main_visible_set.IsItemVisible(range->item_id)) {
                    header.indirect_command = draw_registry_.MakeRangeCommand(*range);
                }
                data.draw_invocation_sorting_headers.push_back(header);
            }
        }

        data.d_static_draw_commands = RDGBuffer::Create(
            RHIBufferUsageFlagBits::kIndirect,
            sizeof(RHIDrawIndexedIndirectCommand) * data.draw_invocation_sorting_headers.size());
        data.d_static_draw_commands->SetName("StaticMeshDrawCommandsBuffer");
        data.d_static_mesh_draw_command_renderable_descriptor_indices = RDGBuffer::Create(
            RHIBufferUsageFlagBits::kStorage,
            sizeof(uint32_t) * 2 * data.draw_invocation_sorting_headers.size());
        data.draw_indirect_commands.reserve(data.draw_invocation_sorting_headers.size());
        auto * bindings = static_cast<uint32_t *>(view->temp_allocator_.Allocate(
            data.draw_invocation_sorting_headers.size() * sizeof(uint32_t) * 2));
        for (auto [i, header] : std::views::enumerate(data.draw_invocation_sorting_headers)) {
            header.indirect_command.first_instance = static_cast<uint32_t>(i);
            data.draw_indirect_commands.push_back(header.indirect_command);
            bindings[i * 2] = header.world_renderable_handle;
            bindings[i * 2 + 1] = header.descriptor_index;
        }
        view->upload_context_.Add(data.d_static_draw_commands.Raw(), data.draw_indirect_commands.data(),
            sizeof(RHIDrawIndexedIndirectCommand) * data.draw_indirect_commands.size());
        view->upload_context_.Add(data.d_static_mesh_draw_command_renderable_descriptor_indices.Raw(),
            bindings, data.draw_indirect_commands.size() * sizeof(uint32_t) * 2);
        view->upload_context_.AddExtraBarrier(data.d_static_draw_commands.Raw());
        view->upload_context_.AddExtraBarrier(data.d_static_mesh_draw_command_renderable_descriptor_indices.Raw());
    };

    // Generate draw commands
    auto SpawnDrawData = [&] (FrameContext::StaticMeshes & data, bool forward) {
        for (auto & e : ctx.visible_renderables) {
            if (auto mesh_instance = e->As<StaticMeshInstance>()) {
                auto mesh = mesh_instance->GetStaticMesh();
                for (const auto& [descriptor_index, tup] : std::views::zip(mesh->GetGeometries(), mesh->GetMaterials()) | std::views::enumerate) {
                    auto geom = std::get<0>(tup);
                    auto mat = std::get<1>(tup);
                    if (forward != mat->IsForward()) continue;
                    auto dev = geom->GetDeviceGeometry();
                    mi_assert(dev, "Device geometry should be created for visible static mesh geometries!"); 
                    RHIDrawIndexedIndirectCommand cmd {};
                    cmd.first_instance = 0; // Filled after sorting
                    // The offset within its index uber buffer
                    cmd.first_index = (uint32_t)(dev->GetDeviceIndexBuffer()->GetOffset() / sizeof(uint32_t));
                    // The offset within its vertex uber buffer
                    cmd.vertex_offset = (uint32_t)(dev->GetDeviceVertexBuffer()->GetOffset() / sizeof(DefaultStaticMeshVertex));
                    cmd.instance_count = 1;
                    cmd.index_count = geom->GetIndexCount();

                    DrawInvocationSortingHeader header {};

                    header.descriptor_index = (uint)descriptor_index;
                    header.world_renderable_handle = e->GetIndex();

                    header.vertex_buffer = dev->GetDeviceVertexBuffer()->GetRHI().buffer;
                    header.index_buffer = dev->GetDeviceIndexBuffer()->GetRHI().buffer;
                    header.cull_mode = mat->IsDoubleSided() ? RHICullModeType::kNone : RHICullModeType::kBack;
                    header.indirect_command = cmd;

                    data.draw_invocation_sorting_headers.push_back(header);
                }
            }
        }


        // Draw commands for static meshes
        data.d_static_draw_commands = RDGBuffer::Create(
            RHIBufferUsageFlagBits::kIndirect,
            sizeof(RHIDrawIndexedIndirectCommand) * data.draw_invocation_sorting_headers.size()
        );
        data.d_static_draw_commands->SetName("StaticMeshDrawCommandsBuffer");
        // Used to index the renderable & material for draw commands, used for viewport rasterization
        data.d_static_mesh_draw_command_renderable_descriptor_indices = RDGBuffer::Create(
            RHIBufferUsageFlagBits::kStorage,
            sizeof(uint32_t) * 2 * data.draw_invocation_sorting_headers.size()
        );

        // TODO support more static meshes (remove O(NlogN) and O(N) scans, use incremental methods)
        {
            // Sort the headers, batch draw calls with the same vertex & index buffer
            std::sort(data.draw_invocation_sorting_headers.begin(), data.draw_invocation_sorting_headers.end(),
                [](const DrawInvocationSortingHeader & a, const DrawInvocationSortingHeader & b) {
                    if (a.vertex_buffer != b.vertex_buffer) return a.vertex_buffer < b.vertex_buffer;
                    if (a.index_buffer != b.index_buffer) return a.index_buffer < b.index_buffer;
                    return a.cull_mode < b.cull_mode;
                }
            );
            // Generate and upload indirect commands & extra buffers for draw
            {
                data.draw_indirect_commands.reserve(data.draw_invocation_sorting_headers.size());
                auto draw_indirect_renderable_and_descriptor_indices = (uint32_t*)view->temp_allocator_.Allocate(data.draw_invocation_sorting_headers.size() * sizeof(uint32_t) * 2);
                for (auto [i, e] : std::views::enumerate(data.draw_invocation_sorting_headers)) {
                    // Fill the first instance of each draw
                    e.indirect_command.first_instance = (uint32_t)i;
                    data.draw_indirect_commands.push_back(e.indirect_command);
                    draw_indirect_renderable_and_descriptor_indices[i * 2] = e.world_renderable_handle;
                    draw_indirect_renderable_and_descriptor_indices[i * 2 + 1] = e.descriptor_index;
                }

                auto size = sizeof(RHIDrawIndexedIndirectCommand) * data.draw_indirect_commands.size();
                // Upload the draw commands
                // no need for temporary memory allocation, because draw_indirect_commands is freed after UploadContext::Fire()
                view->upload_context_.Add(data.d_static_draw_commands.Raw(), data.draw_indirect_commands.data(), size);
                // Upload the renderable & material indices
                view->upload_context_.Add(data.d_static_mesh_draw_command_renderable_descriptor_indices.Raw(),
                    draw_indirect_renderable_and_descriptor_indices, data.draw_indirect_commands.size() * sizeof(uint32_t) * 2);
                // Even if there are zero bytes to upload (no forward/deferred draws), register a prior write to satisfy ordering
                // and prevent debug read-before-write warnings when the buffers are later bound for indirect draws.
                view->upload_context_.AddExtraBarrier(data.d_static_draw_commands.Raw());
                view->upload_context_.AddExtraBarrier(data.d_static_mesh_draw_command_renderable_descriptor_indices.Raw());
            }
        }
    };
    if (CVar_DrawRegistryEnable.Get() && CVar_DrawRegistryGPUCulling.Get()) {
        SpawnGPUDrawData(ctx.deferred_static_meshes, false);
        SpawnGPUDrawData(ctx.forward_static_meshes, true);
    } else if (CVar_DrawRegistryEnable.Get()) {
        SpawnRegistryDrawData(ctx.deferred_static_meshes, false);
        SpawnRegistryDrawData(ctx.forward_static_meshes, true);
    } else {
        SpawnDrawData(ctx.deferred_static_meshes, false);
        SpawnDrawData(ctx.forward_static_meshes, true);
    }
}

class DecodeVisibilityShader : public RDGShader {
public:
    BEGIN_SHADER_PARAMETERS(Params)
        SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableTransformBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableNormalTransformBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, PrevRenderableTransformBuffer)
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
        SHADER_RESOURCE_PARAMETER(Texture2D, DepthTexture)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Params)
    DECLARE_SHADER()
    constexpr static uint32_t kTileSize = 16; // 16x16 tiles
    static std::vector<std::string> GetShaderDefaultMacros() {
        return {
            "TILE_SIZE=" + std::to_string(kTileSize)
        };
    }
};

IMPLEMENT_RDG_COMPUTE_SHADER(DecodeVisibilityShader, "mi/renderer/shaders/DrawStaticMeshes.hlsl", "DecodeVisibility");

void Renderer::Render_DrawDeferredStaticMeshes(RendererView *view, RenderGraphBuilder &builder) {
    RDGSectionGuard section_guard(builder, "Render_DrawDeferredStaticMeshes");
    {   
        auto params = builder.Allocate<DrawDeferredStaticMeshesShader::Params>();
        params->View = view->view_common_params_;
        auto UB = builder.Allocate<DrawDeferredStaticMeshesShaderUB>();
        UB->FragmentOpaqueThreshold = CVar_DeferredStaticMeshFragmentOpaqueThreshold.Get();
        params->UB = UB;
        params->RenderableHeaderBuffer = builder.Import(view->scene_->GetDeviceScene()->d_renderable_headers_.Raw());
        params->RenderableTransformBuffer = builder.Import(view->scene_->GetDeviceScene()->d_renderable_transforms_.Raw());
        params->RenderableNormalTransformBuffer = builder.Import(view->scene_->GetDeviceScene()->d_renderable_normal_transforms_.Raw());
        params->RenderableIndexAndDescriptorIndexBuffer = ctx.deferred_static_meshes.d_static_mesh_draw_command_renderable_descriptor_indices.Raw();
        params->MaterialHeaderBuffer = builder.Import(device_allocator_->material_header_buffer_.Raw());

        params->GeometryHeaderBuffer = builder.Import(device_allocator_->geometry_header_buffer_.Raw());
        params->StaticMeshDescriptionBuffer = builder.Import(device_allocator_->static_mesh_description_uber_buffer_->GetRHI());
        params->StaticMeshHeaderBuffer = builder.Import(device_allocator_->static_mesh_header_buffer_.Raw());
        params->LinearWrapSampler = RHI::Get().GetGlobalSamplers().linear_wrap;
        params->PointWrapSampler = RHI::Get().GetGlobalSamplers().point_wrap;

        params->Visibility = view->g_buffer_->G_visibility_.Raw();
        params->Visibility.load_op = RHILoadOpType::kClear;
        params->Visibility.clear_value = {std::bit_cast<float>(0xffffffffu), std::bit_cast<float>(0xffffffffu), 0, 0};
        params->Depth = view->g_buffer_->G_depth_.Raw();
        params->Depth.load_op = RHILoadOpType::kClear;
        params->Depth.clear_value = {0.0f, 0};
        auto shader = RDGShaderLibrary::Get().GetShader<DrawDeferredStaticMeshesShader>();

        // Rasterize static meshes with batched drawing
        auto raster_pass = builder.AddPass<DrawDeferredStaticMeshesShader>({}, shader, params,
            [params, shader, data = ctx.deferred_static_meshes, rdg_draw_cmd = ctx.deferred_static_meshes.d_static_draw_commands.Raw()]
            ([[maybe_unused]] RDGPass * pass, RHICommandQueueGraphics & queue) {
                auto tid = pass->GetParameterTableId();
                RDGCommandHelper::BeginGraphicsRender(queue, shader, tid,
                    &DrawDeferredStaticMeshesShader::GetShaderParamStructInfo()->render_pass_info_, params);
                auto prev_cull_mode = RHICullModeType::kMax;
                RHIBuffer * last_vertex_buffer {};
                RHIBuffer * last_index_buffer {};
                RHIBufferSpan cmd_span = rdg_draw_cmd->GetRHI();
                if (CVar_DrawRegistryEnable.Get() && CVar_DrawRegistryGPUCulling.Get()
                    && CVar_DrawRegistryGPUDraw.Get()) {
                    for (const auto & span : data.gpu_draw_batches) {
                        queue.SetCullMode(span.cull_mode);
                        queue.BindVertexBuffer(0, span.vertex_buffer->GetSpan());
                        RHIBufferSpan span_commands = cmd_span;
                        span_commands.offset += span.first_command * sizeof(RHIDrawIndexedIndirectCommand);
                        span_commands.size = span.command_capacity * sizeof(RHIDrawIndexedIndirectCommand);
                        RHIBufferSpan count_span = data.d_static_draw_command_counts->GetRHI();
                        count_span.offset += span.command_count_offset * sizeof(uint32_t);
                        count_span.size = sizeof(uint32_t);
                        queue.DrawIndexedIndirectCount(
                            span.index_buffer->GetSpan(), span_commands, count_span, span.command_capacity);
                    }
                } else if (!CVar_DrawRegistryEnable.Get() || !CVar_DrawRegistryGPUCulling.Get()) {
                    for (int i = 0; i < (int)data.draw_indirect_commands.size(); i++) {
                        auto & hdr = data.draw_invocation_sorting_headers[i];
                        auto curr_cull_mode = hdr.cull_mode;
                        bool should_flush_draw = false;
                        if (prev_cull_mode != curr_cull_mode) {
                            queue.SetCullMode(curr_cull_mode);
                            prev_cull_mode = curr_cull_mode;
                            should_flush_draw = true;
                        }
                        bool vertex_or_index_changed = (
                            last_vertex_buffer != hdr.vertex_buffer
                            || last_index_buffer != hdr.index_buffer);
                        should_flush_draw |= vertex_or_index_changed;
                        if (should_flush_draw) {
                            if (i > 0) {
                                auto first_cmd = (uint32_t)(cmd_span.offset / sizeof(RHIDrawIndexedIndirectCommand));
                                queue.DrawIndexedIndirect(
                                    data.draw_invocation_sorting_headers[i-1].index_buffer->GetSpan(),
                                    cmd_span, i - first_cmd);
                                cmd_span.offset = i * sizeof(RHIDrawIndexedIndirectCommand);
                            }
                        }
                        if (vertex_or_index_changed) {
                            last_vertex_buffer = hdr.vertex_buffer;
                            last_index_buffer = hdr.index_buffer;
                            queue.BindVertexBuffer(0, hdr.vertex_buffer->GetSpan());
                        }
                    }
                    if (!data.draw_indirect_commands.empty()) {
                        int i = (int)data.draw_indirect_commands.size();
                        auto first_cmd = (uint32_t)(cmd_span.offset / sizeof(RHIDrawIndexedIndirectCommand));
                        queue.DrawIndexedIndirect(
                            data.draw_invocation_sorting_headers[i-1].index_buffer->GetSpan(),
                            cmd_span, i - first_cmd);
                    }
                }
                RDGCommandHelper::EndGraphicsRender(queue);
            }
        );

        // Place barriers for geometry / indirect buffers manually
        {
            // TODO utilize DeviceBindlessAllocator, place less barriers.
            std::set<RHIBuffer*> barrier_buffers;
            for (auto & e : ctx.visible_renderables) {
                if (!e->IsDirty()) continue ;
                if (auto mesh_instance = e->As<StaticMeshInstance>()) {
                    auto mesh = mesh_instance->GetStaticMesh();
                    for (auto geom : mesh->GetGeometries()) {
                        if (auto dev = geom->GetDeviceGeometry()) {
                            if (auto vb = dev->GetDeviceVertexBuffer()) barrier_buffers.insert(vb->GetRHI().buffer);
                            if (auto ib = dev->GetDeviceIndexBuffer()) barrier_buffers.insert(ib->GetRHI().buffer);
                        }
                    }
                }
            }
            for (auto e : barrier_buffers) {
                // Destructors of temporaries created in one line of code will destruct after the line
                raster_pass->AddBufferH(
                    builder.Import(e, RHIGPUAccessFlagBits::kTransferWrite, RHIPipelineStageFlagBits::kTransfer),
                    RHIGPUAccessFlagBits::kVertexAttributeRead | RHIGPUAccessFlagBits::kIndexRead
                );
            }

            // Indirect command
            raster_pass->AddBufferH(ctx.deferred_static_meshes.d_static_draw_commands.Raw(), RHIGPUAccessFlagBits::kIndirectCommandRead);
            raster_pass->AddBufferH(ctx.deferred_static_meshes.d_static_draw_command_counts.Raw(), RHIGPUAccessFlagBits::kIndirectCommandRead);
        }
    }
    // NOTE: visibility decode is now a separate pass (Render_DecodeVisibility),
    // called by the renderer AFTER GigaVoxel VC rasterization so both static
    // mesh and GigaVoxel visibility are resolved in one decode dispatch.
}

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
        params->RenderableNormalTransformBuffer = builder.Import(view->scene_->GetDeviceScene()->d_renderable_normal_transforms_.Raw());
        // History transforms are allocated in the device allocator
        params->PrevRenderableTransformBuffer = builder.Import(device_allocator_->GetPrevRenderableTransformBuffer());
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
        params->VisibilityTexture = view->g_buffer_->G_visibility_.Raw();
        params->DepthTexture = view->g_buffer_->G_depth_.Raw();
    }
    Helpers::AddComputePass(builder, shader, params, tiles_x, tiles_y);
}

class DrawForwardStaticMeshesShader : public RDGShader {
public:
    BEGIN_SHADER_PARAMETERS(Params)
        SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableTransformBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableNormalTransformBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableIndexAndDescriptorIndexBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, StaticMeshDescriptionBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, StaticMeshHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, MaterialHeaderBuffer)

        SHADER_RESOURCE_PARAMETER(SamplerState, LinearWrapSampler)
        SHADER_RESOURCE_PARAMETER(SamplerState, PointWrapSampler)

        SHADER_VERTEX_BUFFER(sizeof(DefaultStaticMeshVertex), VertexBuffer)
        SHADER_VERTEX_ATTRIBUTE(0, offsetof(DefaultStaticMeshVertex, Position), RHIVertexAttributeFormatType::k3xFp32, position)
        SHADER_VERTEX_ATTRIBUTE(0, offsetof(DefaultStaticMeshVertex, Normal), RHIVertexAttributeFormatType::k3xFp32, normal)
        SHADER_VERTEX_ATTRIBUTE(0, offsetof(DefaultStaticMeshVertex, UV), RHIVertexAttributeFormatType::k2xFp32, uv)

        SHADER_RENDER_TARGET(PixelFormatType::kR32G32B32A32_UINT, Visibility, {})
        SHADER_RENDER_TARGET(PixelFormatType::kR8G8B8A8_UNORM, Color, RDGShaderRenderTargetBlendingSettings{
            .blend_op = RHIBlendOpType::kBlendAdd,
            .src_blend = RHIBlendFactorType::kSrcAlpha,
            .dst_blend = RHIBlendFactorType::kOneMinusSrcAlpha
        })
        SHADER_RENDER_TARGET(PixelFormatType::kD32_FLOAT, Depth, {})
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Params)
    DECLARE_SHADER()

    static RDGShaderPipelineConfig GetShaderPipelineConfig() {
        RDGShaderPipelineConfig config {};
        // Reversed-z depth buffer
        config.depth_compare_op = RHIDepthCompareOpType::kGreater;
        return config;
    }
};

IMPLEMENT_RDG_GRAPHICS_SHADER(
    DrawForwardStaticMeshesShader,
    "mi/renderer/shaders/DrawStaticMeshes.hlsl",
    "DrawForwardStaticMeshesVS", "DrawForwardStaticMeshesPS"
);

void Renderer::Render_DrawForwardStaticMeshes(RendererView *view, RenderGraphBuilder &builder) {
    RDGSectionGuard section_guard(builder, "Render_DrawForwardStaticMeshes");
    Helpers::Clear(builder, view->forward_depth_.Raw(), {});

    {
        auto params = builder.Allocate<DrawForwardStaticMeshesShader::Params>();
        params->View = view->view_common_params_;
        params->RenderableHeaderBuffer = builder.Import(view->scene_->GetDeviceScene()->d_renderable_headers_.Raw());
        params->RenderableTransformBuffer = builder.Import(view->scene_->GetDeviceScene()->d_renderable_transforms_.Raw());
        params->RenderableNormalTransformBuffer = builder.Import(view->scene_->GetDeviceScene()->d_renderable_normal_transforms_.Raw());
        params->StaticMeshDescriptionBuffer = builder.Import(device_allocator_->static_mesh_description_uber_buffer_->GetRHI());
        params->StaticMeshHeaderBuffer = builder.Import(device_allocator_->static_mesh_header_buffer_.Raw());
        params->RenderableIndexAndDescriptorIndexBuffer = ctx.forward_static_meshes.d_static_mesh_draw_command_renderable_descriptor_indices.Raw();
        params->MaterialHeaderBuffer = builder.Import(device_allocator_->material_header_buffer_.Raw());

        params->LinearWrapSampler = RHI::Get().GetGlobalSamplers().linear_wrap;
        params->PointWrapSampler = RHI::Get().GetGlobalSamplers().point_wrap;

        params->Visibility = view->g_buffer_->G_visibility_.Raw();
        params->Color = view->overlay_.Raw();
        params->Color.load_op = RHILoadOpType::kLoad;
        params->Depth = view->forward_depth_.Raw();
        auto shader = RDGShaderLibrary::Get().GetShader<DrawForwardStaticMeshesShader>();

        // Rasterize static meshes with batched drawing
        auto raster_pass = builder.AddPass<DrawForwardStaticMeshesShader>({}, shader, params,
            [params, shader, data = ctx.forward_static_meshes, rdg_draw_cmd = ctx.forward_static_meshes.d_static_draw_commands.Raw()]
            ([[maybe_unused]] RDGPass * pass, RHICommandQueueGraphics & queue) {
                auto tid = pass->GetParameterTableId();
                RDGCommandHelper::BeginGraphicsRender(queue, shader, tid,
                    &DrawForwardStaticMeshesShader::GetShaderParamStructInfo()->render_pass_info_, params);
                queue.SetCullMode(RHICullModeType::kBack);
                RHIBuffer * last_vertex_buffer {};
                RHIBuffer * last_index_buffer {};
                RHIBufferSpan cmd_span = rdg_draw_cmd->GetRHI();
                if (CVar_DrawRegistryEnable.Get() && CVar_DrawRegistryGPUCulling.Get()
                    && CVar_DrawRegistryGPUDraw.Get()) {
                    for (const auto & span : data.gpu_draw_batches) {
                        queue.SetCullMode(span.cull_mode);
                        queue.BindVertexBuffer(0, span.vertex_buffer->GetSpan());
                        RHIBufferSpan span_commands = cmd_span;
                        span_commands.offset += span.first_command * sizeof(RHIDrawIndexedIndirectCommand);
                        span_commands.size = span.command_capacity * sizeof(RHIDrawIndexedIndirectCommand);
                        RHIBufferSpan count_span = data.d_static_draw_command_counts->GetRHI();
                        count_span.offset += span.command_count_offset * sizeof(uint32_t);
                        count_span.size = sizeof(uint32_t);
                        queue.DrawIndexedIndirectCount(
                            span.index_buffer->GetSpan(), span_commands, count_span, span.command_capacity);
                    }
                } else if (!CVar_DrawRegistryEnable.Get() || !CVar_DrawRegistryGPUCulling.Get()) {
                    for (int i = 0; i < (int)data.draw_indirect_commands.size(); i++) {
                        auto & hdr = data.draw_invocation_sorting_headers[i];
                        if (last_vertex_buffer != hdr.vertex_buffer || last_index_buffer != hdr.index_buffer) {
                            if (i > 0) {
                                auto first_cmd = (uint32_t)(cmd_span.offset / sizeof(RHIDrawIndexedIndirectCommand));
                                queue.DrawIndexedIndirect(
                                    data.draw_invocation_sorting_headers[i-1].index_buffer->GetSpan(),
                                    cmd_span, i - first_cmd);
                                cmd_span.offset = i * sizeof(RHIDrawIndexedIndirectCommand);
                            }
                            last_vertex_buffer = hdr.vertex_buffer;
                            last_index_buffer = hdr.index_buffer;
                            queue.BindVertexBuffer(0, hdr.vertex_buffer->GetSpan());
                        }
                    }
                    if (!data.draw_indirect_commands.empty()) {
                        int i = (int)data.draw_indirect_commands.size();
                        auto first_cmd = (uint32_t)(cmd_span.offset / sizeof(RHIDrawIndexedIndirectCommand));
                        queue.DrawIndexedIndirect(
                            data.draw_invocation_sorting_headers[i-1].index_buffer->GetSpan(),
                            cmd_span, i - first_cmd);
                    }
                }
                RDGCommandHelper::EndGraphicsRender(queue);
            }
        );

        // Place barriers for geometry / indirect buffers manually
        {
            // TODO utilize DeviceBindlessAllocator, place less barriers.
            std::set<RHIBuffer*> barrier_buffers;
            for (auto & e : ctx.visible_renderables) {
                if (!e->IsDirty()) continue ;
                if (auto mesh_instance = e->As<StaticMeshInstance>()) {
                    auto mesh = mesh_instance->GetStaticMesh();
                    for (const auto& geom : mesh->GetGeometries()) {
                        if (auto dev = geom->GetDeviceGeometry()) {
                            if (auto vb = dev->GetDeviceVertexBuffer()) barrier_buffers.insert(vb->GetRHI().buffer);
                            if (auto ib = dev->GetDeviceIndexBuffer()) barrier_buffers.insert(ib->GetRHI().buffer);
                        }
                    }
                }
            }
            for (auto e : barrier_buffers) {
                raster_pass->AddBufferH(
                    builder.Import(e, RHIGPUAccessFlagBits::kTransferWrite, RHIPipelineStageFlagBits::kTransfer),
                    RHIGPUAccessFlagBits::kVertexAttributeRead | RHIGPUAccessFlagBits::kIndexRead
                );
            }

            // Indirect command
            raster_pass->AddBufferH(ctx.forward_static_meshes.d_static_draw_commands.Raw(), RHIGPUAccessFlagBits::kIndirectCommandRead);
            raster_pass->AddBufferH(ctx.forward_static_meshes.d_static_draw_command_counts.Raw(), RHIGPUAccessFlagBits::kIndirectCommandRead);
        }
    }
}



MI_NAMESPACE_END
