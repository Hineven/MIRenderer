/*
 * Created: 2026/06/19
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <ranges>
#include <algorithm>
#include <cstring>
#include <unordered_map>
#include <unordered_set>

#include <renderer/mi_renderer.h>
#include <renderer/mi_buffer_heap.h>
#include <renderer/mi_giga_voxel.h>
#include <rhi/rhi_buffer.h>
#include <rdg/rdg_cmd.h>
#include <rdg/rdg_builder.h>
#include <rdg/rdg_shader.h>
#include <rdg/rdg_helper.h>
#include <renderer/mi_resource_allocator.h>
#include <renderer/r_geometry_buffer.h>

#include "r_view_common.h"
#include "r_debug.h"
#include "r_translucent.h"

MI_NAMESPACE_BEGIN

// Used to prevent small pixel leaks in T-junctions of meshes produced by greedy meshing
CVar<bool> CVar_GigaVoxelConservativeRaster(
    "r.gigavoxel.conservative_raster",
    "Rasterize the binary GigaVoxel layer conservatively: a pixel is drawn when a triangle touches any part of it.",
    false
);
CVar<bool> CVar_GigaVoxelFixVisibilityHoles(
    "r.gigavoxel.fix_visibility_holes",
    "Fill the pixels that the GigaVoxel raster passes left empty although the centre of the pixel lies on a triangle.",
    true
);

// HW raster pass for GigaVoxel VC chunk geometry. Opaque only.
class DrawGigaVoxelVCShader : public RDGShader {
public:
    BEGIN_SHADER_PARAMETERS(Params)
        SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)
        // Per-draw (RenderableIndex, GlobalChunkIndex).
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableIndexAndChunkIndexBuffer)
        // Per-chunk header (the VS reads ChunkOrigin to place chunk-local verts).
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelChunkHeaderBuffer)
        // Renderable asset metadata, used by the masked material path.
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelChunkTransformBuffer)

        // GigaVoxelVertex position attribute.
        SHADER_VERTEX_BUFFER(sizeof(GigaVoxelVertex), VertexBuffer)
        SHADER_VERTEX_ATTRIBUTE(0, offsetof(GigaVoxelVertex, position),
                                RHIVertexAttributeFormatType::k3xFp32, position)

        SHADER_RENDER_TARGET(PixelFormatType::kR32G32B32A32_UINT, Visibility, {})
        SHADER_RENDER_TARGET(PixelFormatType::kD32_FLOAT, Depth, {})
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Params)
    DECLARE_SHADER()

    static RDGShaderPipelineConfig GetShaderPipelineConfig() {
        RDGShaderPipelineConfig config {};
        // Reversed-z
        config.depth_compare_op = RHIDepthCompareOpType::kGreater;
        return config;
    }
};

IMPLEMENT_RDG_GRAPHICS_SHADER(DrawGigaVoxelVCShader,
    "mi/renderer/shaders/DrawGigaVoxel.hlsl", "DrawGigaVoxelVCVS", "DrawGigaVoxelVCPS");

// HW raster pass for the VC subchunks that hold a non-opaque triangle.
class DrawGigaVoxelMaskedShader : public RDGShader {
public:
    BEGIN_SHADER_PARAMETERS(Params)
        SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableIndexAndChunkIndexBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelChunkHeaderBuffer)
        // Read by the PS only: the renderable's asset leads to the atlas, the
        // subchunk metadata and the material table to the triangle and its tile.
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelChunkTransformBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelVertexBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelIndexBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelChunkNonEmptySubchunkMetadataBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelMaterialBuffer)
        SHADER_RESOURCE_PARAMETER(SamplerState, PointWrapSampler)

        SHADER_VERTEX_BUFFER(sizeof(GigaVoxelVertex), VertexBuffer)
        SHADER_VERTEX_ATTRIBUTE(0, offsetof(GigaVoxelVertex, position),
                                RHIVertexAttributeFormatType::k3xFp32, position)

        SHADER_RENDER_TARGET(PixelFormatType::kR32G32B32A32_UINT, Visibility, {})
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

IMPLEMENT_RDG_GRAPHICS_SHADER(DrawGigaVoxelMaskedShader,
    "mi/renderer/shaders/DrawGigaVoxel.hlsl", "DrawGigaVoxelVCVS", "DrawGigaVoxelMaskedPS");

// Conservative rasterization variants of the two passes above. A pixel is drawn
// when a triangle touches any part of it, which closes the sub-pixel gaps that
// the T junctions between the quads of two meshing units leave behind.
static RDGShaderPipelineConfig WithConservativeRasterization(RDGShaderPipelineConfig config) {
    config.conservative_rasterization = true;
    return config;
}

class DrawGigaVoxelVCConservativeShader : public DrawGigaVoxelVCShader {
public:
    DECLARE_SHADER(DrawGigaVoxelVCShader)

    static RDGShaderPipelineConfig GetShaderPipelineConfig() {
        return WithConservativeRasterization(DrawGigaVoxelVCShader::GetShaderPipelineConfig());
    }
};

IMPLEMENT_RDG_GRAPHICS_SHADER_SHADER_SHARED_PARAMETER(DrawGigaVoxelVCConservativeShader,
    "mi/renderer/shaders/DrawGigaVoxel.hlsl", "DrawGigaVoxelVCVS", "DrawGigaVoxelVCPS");

class DrawGigaVoxelMaskedConservativeShader : public DrawGigaVoxelMaskedShader {
public:
    DECLARE_SHADER(DrawGigaVoxelMaskedShader)

    static RDGShaderPipelineConfig GetShaderPipelineConfig() {
        return WithConservativeRasterization(DrawGigaVoxelMaskedShader::GetShaderPipelineConfig());
    }
};

IMPLEMENT_RDG_GRAPHICS_SHADER_SHADER_SHARED_PARAMETER(DrawGigaVoxelMaskedConservativeShader,
    "mi/renderer/shaders/DrawGigaVoxel.hlsl", "DrawGigaVoxelVCVS", "DrawGigaVoxelMaskedPS");

// HW raster pass for the liquid triangles of the VC chunks. Draws over a copy
// of the depth of the binary layer and writes the liquid layer, its motion
// vectors and the normal of the liquid surface.
class DrawGigaVoxelLiquidShader : public RDGShader {
public:
    BEGIN_SHADER_PARAMETERS(Params)
        SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableIndexAndChunkIndexBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelChunkHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelChunkTransformBuffer)
        // Read by the PS only: the renderable's asset leads to the atlas, the
        // subchunk metadata and the material table to the triangle and its tile.
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, PrevGigaVoxelChunkTransformBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableHashBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, PrevRenderableHashBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelVertexBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelIndexBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelChunkNonEmptySubchunkMetadataBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelMaterialBuffer)
        SHADER_RESOURCE_PARAMETER(SamplerState, PointWrapSampler)

        SHADER_VERTEX_BUFFER(sizeof(GigaVoxelVertex), VertexBuffer)
        SHADER_VERTEX_ATTRIBUTE(0, offsetof(GigaVoxelVertex, position),
                                RHIVertexAttributeFormatType::k3xFp32, position)

        // The liquid layer: rgb = color * coverage, a = coverage.
        SHADER_RENDER_TARGET(PixelFormatType::kR16G16B16A16_FLOAT, Layer, {})
        SHADER_RENDER_TARGET(PixelFormatType::kR32G32_FLOAT, MotionVector, {})
        // xyz = the normal of the liquid surface in 0..1.
        SHADER_RENDER_TARGET(PixelFormatType::kR8G8B8A8_UNORM, Normal, {})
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

IMPLEMENT_RDG_GRAPHICS_SHADER(DrawGigaVoxelLiquidShader,
    "mi/renderer/shaders/DrawGigaVoxel.hlsl", "DrawGigaVoxelLiquidVS", "DrawGigaVoxelLiquidPS");

// =============================================================================
// Publish DrawItemId-indexed transforms through ordinary RDG resources.
// =============================================================================
void Renderer::Render_UploadGigaVoxelTransforms(RendererView * view, RenderGraphBuilder & builder) {
    const size_t row_count = draw_registry_.GetGigaVoxelTransformRowCount();
    if (row_count == 0) return;
    const auto current_dirty = draw_registry_.GetDirtyGigaVoxelTransformRows();
    const auto previous_dirty = draw_registry_.GetDirtyPrevGigaVoxelTransformRows();
    const bool grow = row_count > giga_voxel_draw_transform_capacity_;
    if (!grow && current_dirty.empty() && previous_dirty.empty()) return;

    if (grow) {
        const size_t new_capacity = std::max(row_count,
            giga_voxel_draw_transform_capacity_ ? giga_voxel_draw_transform_capacity_ * 2 : size_t{1024});
        giga_voxel_draw_transform_capacity_ = new_capacity;
        giga_voxel_draw_transforms_buffer_ = RHI::Get().CreateBuffer(
            new_capacity * sizeof(GigaVoxelChunkBaseTransform), RHIBufferUsageFlagBits::kStorage);
        giga_voxel_draw_transforms_buffer_->SetName("GigaVoxelDrawItemTransforms");
        prev_giga_voxel_draw_transforms_buffer_ = RHI::Get().CreateBuffer(
            new_capacity * sizeof(GigaVoxelChunkBaseTransform), RHIBufferUsageFlagBits::kStorage);
        prev_giga_voxel_draw_transforms_buffer_->SetName("PrevGigaVoxelDrawItemTransforms");
    }

    auto current_buffer = builder.Import(giga_voxel_draw_transforms_buffer_.Raw());
    auto previous_buffer = builder.Import(prev_giga_voxel_draw_transforms_buffer_.Raw());
    const auto & items = draw_registry_.GetItems();
    const auto & transforms = draw_registry_.GetGigaVoxelTransforms();
    const auto & previous_transforms = draw_registry_.GetPrevGigaVoxelTransforms();
    const auto make_row = [&](DrawItemId row, const WorldBaseTransform & transform) {
        return GigaVoxelChunkBaseTransform {
            transform.to_base_transform, transform.world_base, items[row].desc.source_header_id};
    };

    // BatchedUploadContext reads its source spans in Fire(), after this function
    // returns. Frame allocations keep every staged row alive until that copy.
    constexpr size_t kStagingRowsPerBlock = 4096;
    if (grow) {
        const auto upload_full = [&](RDGBuffer * buffer, std::span<const WorldBaseTransform> source) {
            for (size_t begin = 0; begin < row_count; begin += kStagingRowsPerBlock) {
                const size_t count = std::min(kStagingRowsPerBlock, row_count - begin);
                auto * staged = static_cast<GigaVoxelChunkBaseTransform *>(view->temp_allocator_.Allocate(
                    count * sizeof(GigaVoxelChunkBaseTransform)));
                for (size_t i = 0; i < count; ++i) {
                    const DrawItemId row = static_cast<DrawItemId>(begin + i);
                    const auto source_type = items[row].desc.source_type;
                    if (source_type == DrawSourceType::kGigaVoxelExactChunk
                        || source_type == DrawSourceType::kGigaVoxelLFCNode) {
                        staged[i] = make_row(row, source[row]);
                    } else {
                        staged[i] = {};
                    }
                }
                view->upload_context_.Add(buffer, staged,
                    count * sizeof(GigaVoxelChunkBaseTransform),
                    begin * sizeof(GigaVoxelChunkBaseTransform));
            }
        };
        upload_full(current_buffer, transforms);
        upload_full(previous_buffer, previous_transforms);
    } else {
        const auto upload_dirty = [&](RDGBuffer * buffer, std::span<const WorldBaseTransform> source,
                                      std::span<const DrawItemId> rows) {
            for (size_t begin = 0; begin < rows.size(); begin += kStagingRowsPerBlock) {
                const size_t count = std::min(kStagingRowsPerBlock, rows.size() - begin);
                auto * staged = static_cast<GigaVoxelChunkBaseTransform *>(view->temp_allocator_.Allocate(
                    count * sizeof(GigaVoxelChunkBaseTransform)));
                for (size_t i = 0; i < count; ++i) {
                    const DrawItemId row = rows[begin + i];
                    staged[i] = make_row(row, source[row]);
                }
                for (size_t i = 0; i < count; ++i) {
                    const DrawItemId row = rows[begin + i];
                    view->upload_context_.Add(buffer, &staged[i], sizeof(staged[i]),
                        static_cast<size_t>(row) * sizeof(staged[i]));
                }
            }
        };
        upload_dirty(current_buffer, transforms, current_dirty);
        upload_dirty(previous_buffer, previous_transforms, previous_dirty);
    }
    draw_registry_.ConsumeGigaVoxelTransformUploads();
}

// =============================================================================
// build per-subchunk indirect draw commands.
// One draw per non-empty subchunk across all visible GigaVoxelInstance renderables.
// A companion GigaVoxelDrawHeader is written per draw for the VS and the visibility payload.
// =============================================================================
void Renderer::Render_PrepareGigaVoxel(RendererView * view, [[maybe_unused]] RenderGraphBuilder & builder) {
    using VC = FrameContext::GigaVoxelVC;
    static_assert(VC::kDrawGroupCount == kGigaVoxelDrawGroupCount
        && VC::kOpaqueDrawGroup == static_cast<uint32_t>(GigaVoxelDrawGroup::kOpaque)
        && VC::kMaskedDrawGroup == static_cast<uint32_t>(GigaVoxelDrawGroup::kMasked));
    auto & data = ctx.giga_voxel_vc;
    data.draw_invocation_sorting_headers.clear();
    data.draw_indirect_commands.clear();
    data.lod_debug_rows.clear();
    data.d_lod_debug_rows = nullptr;
    data.visible_command_count = {};
    data.gpu_command_capacity = 0;
    const bool collect_lod_debug = IsGigaVoxelLODDebugViewEnabled();
    // One raster batch per draw group. The commands of a group follow those
    // of the groups before it in the command buffer.
    using PipelineBatches = std::array<const DrawBatch *, kGigaVoxelDrawGroupCount>;
    const auto collect_batches = [&](PipelineBatches & batches) {
        for (const DrawBatchId batch_id : draw_registry_.GetOrderedBatchIds()) {
            const auto & batch = *draw_registry_.GetBatch(batch_id);
            if (!batch.active || batch.retired || batch.source_type != DrawSourceType::kGigaVoxelExactChunk
                || batch.pass_family != DrawPassFlags(DrawPassFlagBits::kMainRaster)
                || batch.pipeline_key >= batches.size()) continue;
            batches[batch.pipeline_key] = &batch;
        }
        uint32_t total = 0;
        for (uint32_t group = 0; group < batches.size(); ++group) {
            data.command_capacity[group] = batches[group]
                ? static_cast<uint32_t>(batches[group]->ranges_by_binding.size()) : 0;
            data.first_command[group] = total;
            total += data.command_capacity[group];
        }
        return total;
    };
    if (CVar_DrawRegistryEnable.Get() && CVar_DrawRegistryGPUCulling.Get()) {
        PipelineBatches batches {};
        data.gpu_command_capacity = collect_batches(batches);
        for (uint32_t group = 0; group < batches.size(); ++group) {
            data.visible_command_count[group] = batches[group] ? batches[group]->active_range_count : 0;
        }

        if (collect_lod_debug) {
            for (const auto & item : draw_registry_.GetItems()) {
                if (!item.active || item.retired
                    || (item.desc.source_type != DrawSourceType::kGigaVoxelExactChunk
                        && item.desc.source_type != DrawSourceType::kGigaVoxelLFCNode)
                    || !IsDrawItemAABBVisible(item.desc.world_bounds, view->main_cull_view_.GetCurrentState())) continue;
                const auto * variant = draw_registry_.GetVariant(item.variants[0]);
                if (!variant) continue;
                for (const DrawRangeId range_id : variant->ranges) {
                    const auto * range = draw_registry_.GetRange(range_id);
                    if (!range || !range->active || range->retired) continue;
                    const auto * batch = draw_registry_.GetBatch(range->batch_id);
                    if (!batch || batch->binding_stride != sizeof(uint32_t) * 4) continue;
                    uint32_t chunk_header = UINT32_MAX;
                    std::memcpy(&chunk_header,
                        batch->binding_table.data() + static_cast<size_t>(range->binding_id) * batch->binding_stride
                            + 3 * sizeof(uint32_t), sizeof(uint32_t));
                    data.lod_debug_rows.emplace_back(chunk_header,
                        item.desc.lod_level >= 0 ? static_cast<uint32_t>(item.desc.lod_level) : 0xFu);
                    break;
                }
            }
            std::sort(data.lod_debug_rows.begin(), data.lod_debug_rows.end(),
                [](const glm::uvec2 & a, const glm::uvec2 & b) { return a.x < b.x; });
        }
        if (data.gpu_command_capacity == 0) {
            data.d_draw_commands = nullptr;
            data.d_draw_command_counts = nullptr;
            data.d_renderable_chunk_indices = nullptr;
            return;
        }

        data.d_draw_commands = RDGBuffer::Create(
            RHIBufferUsageFlagBits::kStorage | RHIBufferUsageFlagBits::kIndirect,
            sizeof(RHIDrawIndexedIndirectCommand) * data.gpu_command_capacity);
        data.d_draw_commands->SetName("GigaVoxelVCDrawCommandsBuffer");
        data.d_draw_command_counts = RDGBuffer::Create(
            RHIBufferUsageFlagBits::kStorage | RHIBufferUsageFlagBits::kIndirect,
            sizeof(uint32_t) * kGigaVoxelDrawGroupCount);
        data.d_draw_command_counts->SetName("GigaVoxelVCDrawCommandCountsBuffer");
        data.d_renderable_chunk_indices = RDGBuffer::Create(
            RHIBufferUsageFlagBits::kStorage, sizeof(uint32_t) * 4 * data.gpu_command_capacity);
        data.d_renderable_chunk_indices->SetName("GigaVoxelVCRenderableChunkIndexBuffer");
        Helpers::Clear(builder, data.d_renderable_chunk_indices.Raw(), 0);
        for (uint32_t pipeline = 0; pipeline < batches.size(); ++pipeline) {
            const auto * batch = batches[pipeline];
            if (!batch) continue;
            const uint32_t first_output = data.first_command[pipeline];
            view->upload_context_.Add(data.d_renderable_chunk_indices.Raw(), batch->binding_table.data(),
                batch->binding_table.size(), static_cast<size_t>(first_output) * sizeof(uint32_t) * 4);
            Render_CullDrawBatch(builder, view->main_cull_view_, view->render_base_, *batch, ctx.d_draw_item_cull_data.Raw(),
                data.d_draw_commands.Raw(), data.d_draw_command_counts.Raw(),
                first_output, pipeline, first_output);
        }
        view->upload_context_.AddExtraBarrier(data.d_draw_commands.Raw());
        view->upload_context_.AddExtraBarrier(data.d_renderable_chunk_indices.Raw());
        if (collect_lod_debug && !data.lod_debug_rows.empty()) {
            data.d_lod_debug_rows = RDGBuffer::Create(
                RHIBufferUsageFlagBits::kStorage, sizeof(glm::uvec2) * data.lod_debug_rows.size());
            data.d_lod_debug_rows->SetName("GigaVoxelLODDebugRows");
            view->upload_context_.Add(data.d_lod_debug_rows.Raw(), data.lod_debug_rows.data(),
                sizeof(glm::uvec2) * data.lod_debug_rows.size());
            view->upload_context_.AddExtraBarrier(data.d_lod_debug_rows.Raw());
        }
        return;
    }
    if (CVar_DrawRegistryEnable.Get()) {
        PipelineBatches batches {};
        const uint32_t command_capacity = collect_batches(batches);
        if (command_capacity == 0) {
            data.d_draw_commands = nullptr;
            data.d_renderable_chunk_indices = nullptr;
            return;
        }

        // TODO remove sorting, use stable classification and storage.
        data.draw_invocation_sorting_headers.resize(command_capacity);
        std::unordered_set<DrawItemId> debug_items;
        for (uint32_t pipeline = 0; pipeline < batches.size(); ++pipeline) {
            const auto * batch = batches[pipeline];
            if (!batch) continue;
            const uint32_t first_output = data.first_command[pipeline];
            for (uint32_t binding_id = 0; binding_id < batch->ranges_by_binding.size(); ++binding_id) {
                const uint32_t output_index = first_output + binding_id;
                auto & header = data.draw_invocation_sorting_headers[output_index];
                if (batch->binding_stride == sizeof(uint32_t) * 4
                    && batch->binding_table.size() >= (static_cast<size_t>(binding_id) + 1) * batch->binding_stride) {
                    const auto * binding = reinterpret_cast<const uint32_t *>(
                        batch->binding_table.data() + static_cast<size_t>(binding_id) * batch->binding_stride);
                    header.renderable_index = binding[0];
                    header.draw_item_id = binding[1];
                    header.subchunk_index = binding[2];
                    header.global_chunk_index = binding[3];
                }
                header.indirect_command.first_instance = output_index;
                const DrawRangeId range_id = batch->ranges_by_binding[binding_id];
                const auto * range = draw_registry_.GetRange(range_id);
                if (!range || !range->active || range->retired
                    || !ctx.main_visible_set.IsItemVisible(range->item_id)) continue;
                header.indirect_command = draw_registry_.MakeRangeCommand(*range);
                header.indirect_command.first_instance = output_index;
                ++data.visible_command_count[pipeline];
                if (collect_lod_debug && debug_items.insert(range->item_id).second) {
                    const auto * item = draw_registry_.GetItem(range->item_id);
                    data.lod_debug_rows.emplace_back(header.global_chunk_index,
                        item && item->desc.lod_level >= 0 ? static_cast<uint32_t>(item->desc.lod_level) : 0xFu);
                }
            }
        }

        data.d_draw_commands = RDGBuffer::Create(
            RHIBufferUsageFlagBits::kStorage | RHIBufferUsageFlagBits::kIndirect,
            sizeof(RHIDrawIndexedIndirectCommand) * command_capacity);
        data.d_draw_commands->SetName("GigaVoxelVCDrawCommandsBuffer");
        data.d_renderable_chunk_indices = RDGBuffer::Create(
            RHIBufferUsageFlagBits::kStorage, sizeof(uint32_t) * 4 * command_capacity);
        data.d_renderable_chunk_indices->SetName("GigaVoxelVCRenderableChunkIndexBuffer");
        data.draw_indirect_commands.reserve(command_capacity);
        auto * renderable_chunk = static_cast<uint32_t *>(view->temp_allocator_.Allocate(
            static_cast<size_t>(command_capacity) * sizeof(uint32_t) * 4));
        for (auto [i, header] : std::views::enumerate(data.draw_invocation_sorting_headers)) {
            data.draw_indirect_commands.push_back(header.indirect_command);
            renderable_chunk[i * 4] = header.renderable_index;
            renderable_chunk[i * 4 + 1] = header.draw_item_id;
            renderable_chunk[i * 4 + 2] = header.subchunk_index;
            renderable_chunk[i * 4 + 3] = header.global_chunk_index;
        }
        view->upload_context_.Add(data.d_draw_commands.Raw(), data.draw_indirect_commands.data(),
            sizeof(RHIDrawIndexedIndirectCommand) * command_capacity);
        view->upload_context_.Add(data.d_renderable_chunk_indices.Raw(), renderable_chunk,
            static_cast<size_t>(command_capacity) * sizeof(uint32_t) * 4);
        view->upload_context_.AddExtraBarrier(data.d_draw_commands.Raw());
        view->upload_context_.AddExtraBarrier(data.d_renderable_chunk_indices.Raw());

        if (collect_lod_debug && !data.lod_debug_rows.empty()) {
            std::sort(data.lod_debug_rows.begin(), data.lod_debug_rows.end(),
                [](const glm::uvec2 & a, const glm::uvec2 & b) { return a.x < b.x; });
            data.d_lod_debug_rows = RDGBuffer::Create(
                RHIBufferUsageFlagBits::kStorage, sizeof(glm::uvec2) * data.lod_debug_rows.size());
            data.d_lod_debug_rows->SetName("GigaVoxelLODDebugRows");
            view->upload_context_.Add(data.d_lod_debug_rows.Raw(), data.lod_debug_rows.data(),
                sizeof(glm::uvec2) * data.lod_debug_rows.size());
            view->upload_context_.AddExtraBarrier(data.d_lod_debug_rows.Raw());
        }
        return;
    }
    // TODO per-subchunk culling for VC.
    // The legacy emitter still consumes the persistent items, but builds its
    // instance/chunk lookup once instead of scanning items per subchunk.
    std::unordered_map<uint64_t, DrawItemId> draw_items_by_source;
    for (const auto & item : draw_registry_.GetItems()) {
        if (item.retired || item.desc.source_header_id == UINT32_MAX
            || (item.desc.source_type != DrawSourceType::kGigaVoxelExactChunk
                && item.desc.source_type != DrawSourceType::kGigaVoxelLFCNode)) continue;
        const uint64_t key = (static_cast<uint64_t>(item.desc.instance_id) << 32)
            | item.desc.source_header_id;
        draw_items_by_source[key] = item.id;
    }
    // The commands are laid out by draw group, like the command buffer of the
    // draw registry paths.
    std::array<std::vector<GigaVoxelDrawHeader>, kGigaVoxelDrawGroupCount> group_headers;
    auto SpawnDraws = [&] {
        for (auto & e : ctx.visible_renderables) {
            auto gv_inst = e->As<GigaVoxelInstance>();
            if (!gv_inst) continue;
            auto * gv = gv_inst->GetGigaVoxel();
            if (!gv) continue;
            uint32_t renderable_index = e->GetIndex();
            gv->ForEachRasterChunk([&](GigaVoxelChunkId id, const GigaVoxelChunkHandle & h,
                                       const std::vector<GigaVoxelSubchunkDrawRange> & ranges,
                                       const auto &) {
                if (!h.valid || h.IsEmpty()) return;
                if (collect_lod_debug) {
                    const int32_t level = gv->GetLFCLevel(id);
                    data.lod_debug_rows.emplace_back(
                        h.chunk_header_index, level >= 0 ? static_cast<uint32_t>(level) : 0xFu);
                }
                for (const auto & subchunk : ranges) {
                    if (subchunk.index_count == 0 || subchunk.vertex_count == 0) {
                        continue; // never draw an empty / non-existent subchunk
                    }
                    RHIDrawIndexedIndirectCommand cmd {};
                    cmd.first_instance = 0; // filled after sorting
                    cmd.first_index = h.index_offset + subchunk.index_offset;
                    cmd.vertex_offset = static_cast<int32_t>(h.vertex_offset + subchunk.vertex_offset);
                    cmd.instance_count = 1;
                    cmd.index_count = subchunk.index_count;

                    GigaVoxelDrawHeader hdr {};
                    const uint64_t source_key = (static_cast<uint64_t>(renderable_index) << 32)
                        | h.chunk_header_index;
                    const auto draw_item = draw_items_by_source.find(source_key);
                    if (draw_item == draw_items_by_source.end()) {
                        mi_assert(false, "GigaVoxel draw source has no persistent DrawItem.");
                        return;
                    }
                    hdr.renderable_index = renderable_index;
                    hdr.global_chunk_index = h.chunk_header_index;
                    hdr.draw_item_id = draw_item->second;
                    hdr.subchunk_index = PackGigaVoxelDrawRangeBinding(subchunk);
                    hdr.indirect_command = cmd;
                    const uint32_t group = static_cast<uint32_t>(subchunk.group);
                    group_headers[group < group_headers.size() ? group
                        : static_cast<uint32_t>(GigaVoxelDrawGroup::kMasked)].push_back(hdr);
                }
            });
        }
    };
    SpawnDraws();
    uint32_t command_count = 0;
    for (uint32_t group = 0; group < group_headers.size(); ++group) {
        data.first_command[group] = command_count;
        data.command_capacity[group] = static_cast<uint32_t>(group_headers[group].size());
        data.visible_command_count[group] = data.command_capacity[group];
        command_count += data.command_capacity[group];
        data.draw_invocation_sorting_headers.insert(data.draw_invocation_sorting_headers.end(),
                                                     group_headers[group].begin(), group_headers[group].end());
    }

    // No visible GigaVoxel geometry: skip the per-frame indirect buffers entirely.
    if (data.draw_invocation_sorting_headers.empty()) {
        data.d_draw_commands = nullptr;
        data.d_renderable_chunk_indices = nullptr;
        return;
    }

    data.d_draw_commands = RDGBuffer::Create(
        RHIBufferUsageFlagBits::kStorage | RHIBufferUsageFlagBits::kIndirect,
        sizeof(RHIDrawIndexedIndirectCommand) * data.draw_invocation_sorting_headers.size());
    data.d_draw_commands->SetName("GigaVoxelVCDrawCommandsBuffer");
    data.d_renderable_chunk_indices = RDGBuffer::Create(
        RHIBufferUsageFlagBits::kStorage,
        sizeof(uint32_t) * 4 * data.draw_invocation_sorting_headers.size());
    data.d_renderable_chunk_indices->SetName("GigaVoxelVCRenderableChunkIndexBuffer");

    {
        data.draw_indirect_commands.reserve(data.draw_invocation_sorting_headers.size());
        auto * renderable_chunk = (uint32_t *)view->temp_allocator_.Allocate(
            data.draw_invocation_sorting_headers.size() * sizeof(uint32_t) * 4);
        for (auto [i, h] : std::views::enumerate(data.draw_invocation_sorting_headers)) {
            h.indirect_command.first_instance = (uint32_t)i;
            data.draw_indirect_commands.push_back(h.indirect_command);
            renderable_chunk[i * 4] = h.renderable_index;
            renderable_chunk[i * 4 + 1] = h.draw_item_id;
            renderable_chunk[i * 4 + 2] = h.subchunk_index;
            renderable_chunk[i * 4 + 3] = h.global_chunk_index;
        }
        auto size = sizeof(RHIDrawIndexedIndirectCommand) * data.draw_indirect_commands.size();
        view->upload_context_.Add(data.d_draw_commands.Raw(), data.draw_indirect_commands.data(), size);
        view->upload_context_.Add(data.d_renderable_chunk_indices.Raw(),
            renderable_chunk, data.draw_indirect_commands.size() * sizeof(uint32_t) * 4);
        // Always register a prior write to satisfy ordering checks
        view->upload_context_.AddExtraBarrier(data.d_draw_commands.Raw());
        view->upload_context_.AddExtraBarrier(data.d_renderable_chunk_indices.Raw());
    }

    if (collect_lod_debug && !data.lod_debug_rows.empty()) {
        std::sort(data.lod_debug_rows.begin(), data.lod_debug_rows.end(),
            [](const glm::uvec2 & a, const glm::uvec2 & b) { return a.x < b.x; });
        data.d_lod_debug_rows = RDGBuffer::Create(
            RHIBufferUsageFlagBits::kStorage,
            sizeof(glm::uvec2) * data.lod_debug_rows.size());
        data.d_lod_debug_rows->SetName("GigaVoxelLODDebugRows");
        view->upload_context_.Add(data.d_lod_debug_rows.Raw(), data.lod_debug_rows.data(),
            sizeof(glm::uvec2) * data.lod_debug_rows.size());
        view->upload_context_.AddExtraBarrier(data.d_lod_debug_rows.Raw());
    }
}

// =============================================================================
// Render_DrawGigaVoxelVC — rasterize VC chunks into the shared visibility/depth.
// Runs AFTER Render_DrawDeferredStaticMeshes (which clears visibility+depth).
// =============================================================================
void Renderer::Render_DrawGigaVoxelVC(RendererView * view, RenderGraphBuilder & builder) {
    auto & data = ctx.giga_voxel_vc;
    const bool gpu_culling = CVar_DrawRegistryEnable.Get() && CVar_DrawRegistryGPUCulling.Get();
    if (gpu_culling && !CVar_DrawRegistryGPUDraw.Get()) return;
    const uint32_t command_capacity = gpu_culling
        ? data.gpu_command_capacity : static_cast<uint32_t>(data.draw_indirect_commands.size());
    if (command_capacity == 0) return;

    RDGSectionGuard section_guard(builder, "Render_DrawGigaVoxelVC");
    auto * heap = GigaVoxel::GetGlobalGeometryHeap();
    auto * gpu_vbuf = heap->GetGPUVertexBuffer();
    auto * gpu_ibuf = heap->GetGPUIndexBuffer();

    // Draw opaque subchunks first.
    const uint32_t opaque_count = data.command_capacity[static_cast<uint32_t>(GigaVoxelDrawGroup::kOpaque)];
    const uint32_t masked_first = data.first_command[static_cast<uint32_t>(GigaVoxelDrawGroup::kMasked)];
    const uint32_t masked_count = data.command_capacity[static_cast<uint32_t>(GigaVoxelDrawGroup::kMasked)];
    if (opaque_count > 0) {
        auto params = builder.Allocate<DrawGigaVoxelVCShader::Params>();
        params->View = view->view_common_params_;
        params->RenderableIndexAndChunkIndexBuffer = data.d_renderable_chunk_indices.Raw();
        // Geometry headers and DrawItemId-indexed transform rows.
        params->GigaVoxelChunkHeaderBuffer = builder.Import(heap->GetGPUChunkHeaderBuffer());
        params->RenderableHeaderBuffer = builder.Import(
            view->scene_->GetDeviceScene()->d_renderable_headers_.Raw());
        params->GigaVoxelChunkTransformBuffer = giga_voxel_draw_transforms_buffer_
            ? builder.Import(giga_voxel_draw_transforms_buffer_.Raw()) : nullptr;

        params->Visibility = view->g_buffer_->G_visibility_.Raw();
        params->Visibility.load_op = RHILoadOpType::kLoad;
        params->Depth = view->g_buffer_->G_depth_.Raw();
        params->Depth.load_op = RHILoadOpType::kLoad;

        auto shader = CVar_GigaVoxelConservativeRaster.Get()
            ? static_cast<DrawGigaVoxelVCShader *>(
                RDGShaderLibrary::Get().GetShader<DrawGigaVoxelVCConservativeShader>())
            : RDGShaderLibrary::Get().GetShader<DrawGigaVoxelVCShader>();

        auto raster_pass = builder.AddPass<DrawGigaVoxelVCShader>({}, shader, params,
            [params, shader, count = opaque_count, gpu_vbuf, gpu_ibuf, gpu_culling,
             rdg_draw_cmd = data.d_draw_commands.Raw(), rdg_draw_count = data.d_draw_command_counts.Raw()]
            ([[maybe_unused]] RDGPass * pass, RHICommandQueueGraphics & queue) {
                auto tid = pass->GetParameterTableId();
                RDGCommandHelper::BeginGraphicsRender(queue, shader, tid,
                    &DrawGigaVoxelVCShader::GetShaderParamStructInfo()->render_pass_info_, params);
                queue.SetCullMode(RHICullModeType::kBack);
                queue.BindVertexBuffer(0, gpu_vbuf->GetSpan());
                RHIBufferSpan cmd_span = rdg_draw_cmd->GetRHI();
                cmd_span.size = count * sizeof(RHIDrawIndexedIndirectCommand);
                if (gpu_culling) {
                    RHIBufferSpan count_span = rdg_draw_count->GetRHI();
                    count_span.size = sizeof(uint32_t);
                    queue.DrawIndexedIndirectCount(
                        RHIBufferSpan{gpu_ibuf, 0, 0}, cmd_span, count_span, count);
                } else {
                    queue.DrawIndexedIndirect(RHIBufferSpan{gpu_ibuf, 0, 0}, cmd_span, count);
                }
                RDGCommandHelper::EndGraphicsRender(queue);
            }
        );

        raster_pass->AddBufferH(data.d_draw_commands.Raw(), RHIGPUAccessFlagBits::kIndirectCommandRead);
        raster_pass->AddBufferH(data.d_draw_command_counts.Raw(), RHIGPUAccessFlagBits::kIndirectCommandRead);
    }

    if (masked_count == 0) return;

    // Non-opaque subchunks.
    auto masked_params = builder.Allocate<DrawGigaVoxelMaskedShader::Params>();
    masked_params->View = view->view_common_params_;
    masked_params->RenderableIndexAndChunkIndexBuffer = data.d_renderable_chunk_indices.Raw();
    masked_params->GigaVoxelChunkHeaderBuffer = builder.Import(heap->GetGPUChunkHeaderBuffer());
    masked_params->RenderableHeaderBuffer = builder.Import(
        view->scene_->GetDeviceScene()->d_renderable_headers_.Raw());
    masked_params->GigaVoxelChunkTransformBuffer = giga_voxel_draw_transforms_buffer_
        ? builder.Import(giga_voxel_draw_transforms_buffer_.Raw()) : nullptr;
    masked_params->GigaVoxelHeaderBuffer = builder.Import(device_allocator_->GetGigaVoxelHeaderBuffer());
    masked_params->GigaVoxelVertexBuffer = builder.Import(gpu_vbuf);
    masked_params->GigaVoxelIndexBuffer = builder.Import(gpu_ibuf);
    masked_params->GigaVoxelChunkNonEmptySubchunkMetadataBuffer = builder.Import(
        device_allocator_->GetGigaVoxelChunkNonEmptySubchunkMetadataBuffer()->GetRHI(0));
    masked_params->GigaVoxelMaterialBuffer = builder.Import(
        device_allocator_->GetGigaVoxelChunkMaterialBuffer()->GetRHI(0));
    masked_params->PointWrapSampler = RHI::Get().GetGlobalSamplers().point_wrap;
    masked_params->Visibility = view->g_buffer_->G_visibility_.Raw();
    masked_params->Visibility.load_op = RHILoadOpType::kLoad;
    masked_params->Depth = view->g_buffer_->G_depth_.Raw();
    masked_params->Depth.load_op = RHILoadOpType::kLoad;

    auto masked_shader = CVar_GigaVoxelConservativeRaster.Get()
        ? static_cast<DrawGigaVoxelMaskedShader *>(
            RDGShaderLibrary::Get().GetShader<DrawGigaVoxelMaskedConservativeShader>())
        : RDGShaderLibrary::Get().GetShader<DrawGigaVoxelMaskedShader>();
    auto masked_pass = builder.AddPass<DrawGigaVoxelMaskedShader>({}, masked_shader, masked_params,
        [masked_params, masked_shader, first = masked_first, count = masked_count,
         gpu_vbuf, gpu_ibuf, gpu_culling, rdg_draw_cmd = data.d_draw_commands.Raw(),
         rdg_draw_count = data.d_draw_command_counts.Raw()]
        ([[maybe_unused]] RDGPass * pass, RHICommandQueueGraphics & queue) {
            auto tid = pass->GetParameterTableId();
            RDGCommandHelper::BeginGraphicsRender(queue, masked_shader, tid,
                &DrawGigaVoxelMaskedShader::GetShaderParamStructInfo()->render_pass_info_, masked_params);
            // Two-sided rasterization.
            queue.SetCullMode(RHICullModeType::kNone);
            queue.BindVertexBuffer(0, gpu_vbuf->GetSpan());
            RHIBufferSpan cmd_span = rdg_draw_cmd->GetRHI();
            cmd_span.offset += first * sizeof(RHIDrawIndexedIndirectCommand);
            cmd_span.size = count * sizeof(RHIDrawIndexedIndirectCommand);
            if (gpu_culling) {
                RHIBufferSpan count_span = rdg_draw_count->GetRHI();
                count_span.offset += sizeof(uint32_t);
                count_span.size = sizeof(uint32_t);
                queue.DrawIndexedIndirectCount(
                    RHIBufferSpan{gpu_ibuf, 0, 0}, cmd_span, count_span, count);
            } else {
                queue.DrawIndexedIndirect(RHIBufferSpan{gpu_ibuf, 0, 0}, cmd_span, count);
            }
            RDGCommandHelper::EndGraphicsRender(queue);
        }
    );
    masked_pass->AddBufferH(data.d_draw_commands.Raw(), RHIGPUAccessFlagBits::kIndirectCommandRead);
    masked_pass->AddBufferH(data.d_draw_command_counts.Raw(), RHIGPUAccessFlagBits::kIndirectCommandRead);
}

// =============================================================================
// Visibility holes. Fills the pixels that Render_DrawGigaVoxelVC left empty
// although the centre of the pixel lies on a triangle.
// =============================================================================

// Tests every empty pixel against the triangles under its eight neighbours
// and appends a record for each pixel that one of them claims.
class FindGigaVoxelVisibilityHolesShader : public RDGShader {
public:
    BEGIN_SHADER_PARAMETERS(Params)
        SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelVertexBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelIndexBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelChunkHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelChunkTransformBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelChunkNonEmptySubchunkMetadataBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelMaterialBuffer)
        SHADER_RESOURCE_PARAMETER(SamplerState, PointWrapSampler)
        SHADER_RESOURCE_PARAMETER(Texture2D, VisibilityTexture)
        SHADER_RESOURCE_PARAMETER(Texture2D, DepthTexture)
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWGigaVoxelVisibilityHoles)
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWGigaVoxelVisibilityHoleCount)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Params)
    DECLARE_SHADER()

    constexpr static uint32_t kTileSize = 8;
};

IMPLEMENT_RDG_COMPUTE_SHADER(FindGigaVoxelVisibilityHolesShader,
    "mi/renderer/shaders/DrawGigaVoxel.hlsl", "FindGigaVoxelVisibilityHoles");

// Draws a quad over the pixel of every record, with the visibility of the
// record and the depth of its triangle.
class FillGigaVoxelVisibilityHolesShader : public RDGShader {
public:
    BEGIN_SHADER_PARAMETERS(Params)
        SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelVisibilityHoles)

        SHADER_RENDER_TARGET(PixelFormatType::kR32G32B32A32_UINT, Visibility, {})
        SHADER_RENDER_TARGET(PixelFormatType::kD32_FLOAT, Depth, {})
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Params)
    DECLARE_SHADER()

    static RDGShaderPipelineConfig GetShaderPipelineConfig() {
        RDGShaderPipelineConfig config {};
        // Reversed-z. The pixel is empty, so its depth of 0 passes the test.
        config.depth_compare_op = RHIDepthCompareOpType::kGreater;
        return config;
    }
};

IMPLEMENT_RDG_GRAPHICS_SHADER(FillGigaVoxelVisibilityHolesShader, "mi/renderer/shaders/DrawGigaVoxel.hlsl",
    "FillGigaVoxelVisibilityHolesVS", "FillGigaVoxelVisibilityHolesPS");

void Renderer::Render_FixGigaVoxelVisibilityHoles(RendererView * view, RenderGraphBuilder & builder) {
    if (!CVar_GigaVoxelFixVisibilityHoles.Get()) return;
    // The conditions of Render_DrawGigaVoxelVC: there is nothing to repair when it drew nothing.
    auto & data = ctx.giga_voxel_vc;
    const bool gpu_culling = CVar_DrawRegistryEnable.Get() && CVar_DrawRegistryGPUCulling.Get();
    if (gpu_culling && !CVar_DrawRegistryGPUDraw.Get()) return;
    const uint32_t command_capacity = gpu_culling
        ? data.gpu_command_capacity : static_cast<uint32_t>(data.draw_indirect_commands.size());
    if (command_capacity == 0) return;

    RDGSectionGuard section_guard(builder, "Render_FixGigaVoxelVisibilityHoles");
    constexpr uint32_t max_holes = GIGA_VOXEL_MAX_VISIBILITY_HOLES;
    auto holes = builder.CreateBuffer<GigaVoxelVisibilityHole>(max_holes);
    auto count = builder.CreateBuffer<uint32_t>(1);
    Helpers::Clear(builder, count.Raw(), 0);

    {
        auto shader = RDGShaderLibrary::Get().GetShader<FindGigaVoxelVisibilityHolesShader>();
        auto params = builder.Allocate<FindGigaVoxelVisibilityHolesShader::Params>();
        params->View = view->view_common_params_;
        params->RenderableHeaderBuffer = builder.Import(
            view->scene_->GetDeviceScene()->d_renderable_headers_.Raw());
        params->GigaVoxelHeaderBuffer = builder.Import(device_allocator_->GetGigaVoxelHeaderBuffer());
        params->GigaVoxelVertexBuffer = builder.Import(GigaVoxel::GetGlobalGeometryHeap()->GetGPUVertexBuffer());
        params->GigaVoxelIndexBuffer = builder.Import(GigaVoxel::GetGlobalGeometryHeap()->GetGPUIndexBuffer());
        params->GigaVoxelChunkHeaderBuffer = builder.Import(
            GigaVoxel::GetGlobalGeometryHeap()->GetGPUChunkHeaderBuffer());
        params->GigaVoxelChunkTransformBuffer = giga_voxel_draw_transforms_buffer_
            ? builder.Import(giga_voxel_draw_transforms_buffer_.Raw()) : nullptr;
        params->GigaVoxelChunkNonEmptySubchunkMetadataBuffer = builder.Import(
            device_allocator_->GetGigaVoxelChunkNonEmptySubchunkMetadataBuffer()->GetRHI(0));
        params->GigaVoxelMaterialBuffer = builder.Import(
            device_allocator_->GetGigaVoxelChunkMaterialBuffer()->GetRHI(0));
        params->PointWrapSampler = RHI::Get().GetGlobalSamplers().point_wrap;
        params->VisibilityTexture = view->g_buffer_->G_visibility_.Raw();
        params->DepthTexture = view->g_buffer_->G_depth_.Raw();
        params->RWGigaVoxelVisibilityHoles = holes.Raw();
        params->RWGigaVoxelVisibilityHoleCount = count.Raw();

        auto tiles_x = DivideAndRoundUp(view->film_width_, FindGigaVoxelVisibilityHolesShader::kTileSize);
        auto tiles_y = DivideAndRoundUp(view->film_height_, FindGigaVoxelVisibilityHolesShader::kTileSize);
        Helpers::AddComputePass(builder, shader, params, tiles_x, tiles_y);
    }

    // Six vertices, a quad over the pixel, per record.
    auto command = Helpers::SpawnDrawIndirectCommand(builder, 6u, count.Raw(), 6u, max_holes);

    auto shader = RDGShaderLibrary::Get().GetShader<FillGigaVoxelVisibilityHolesShader>();
    auto params = builder.Allocate<FillGigaVoxelVisibilityHolesShader::Params>();
    params->View = view->view_common_params_;
    params->GigaVoxelVisibilityHoles = holes.Raw();
    params->Visibility = view->g_buffer_->G_visibility_.Raw();
    params->Visibility.load_op = RHILoadOpType::kLoad;
    params->Depth = view->g_buffer_->G_depth_.Raw();
    params->Depth.load_op = RHILoadOpType::kLoad;

    builder.AddPass<FillGigaVoxelVisibilityHolesShader>({}, shader, params,
        [shader, params, command = command.Raw()](RDGPass * pass, RHICommandQueueGraphics & queue) {
            auto tid = pass->GetParameterTableId();
            RDGCommandHelper::BeginGraphicsRender(queue, shader, tid,
                &FillGigaVoxelVisibilityHolesShader::GetShaderParamStructInfo()->render_pass_info_, params);
            queue.SetCullMode(RHICullModeType::kNone);
            queue.DrawIndirect(command->GetRHI(), 1);
            RDGCommandHelper::EndGraphicsRender(queue);
        }
    )->AddBufferH(command.Raw(), RHIGPUAccessFlagBits::kIndirectCommandRead, RHIPipelineStageFlagBits::kIndirect);
}

// =============================================================================
// Render_DrawGigaVoxelLiquid — the GigaVoxel triangles of the liquid layer.
//
// Render_PrepareLiquidLayer has initialized the shared targets from the
// binary layer. This pass loads them and draws only the liquid group of the
// GigaVoxel chunks. Other renderables can add their own liquid raster passes
// against the same contract. The liquid is shaded later, over the lighting
// of the binary layer.
// =============================================================================
void Renderer::Render_DrawGigaVoxelLiquid(RendererView * view, RenderGraphBuilder & builder) {
    auto * g_buffer = view->g_buffer_.Raw();
    if (!g_buffer || !g_buffer->L_layer_) return;

    RDGSectionGuard section_guard(builder, "Render_DrawGigaVoxelLiquid");

    auto & data = ctx.giga_voxel_vc;
    const uint32_t group = static_cast<uint32_t>(GigaVoxelDrawGroup::kLiquid);
    const uint32_t count = data.command_capacity[group];
    if (count == 0) return;
    const bool gpu_culling = CVar_DrawRegistryEnable.Get() && CVar_DrawRegistryGPUCulling.Get();
    if (gpu_culling && !CVar_DrawRegistryGPUDraw.Get()) return;

    auto * heap = GigaVoxel::GetGlobalGeometryHeap();
    auto * gpu_vbuf = heap->GetGPUVertexBuffer();
    auto * gpu_ibuf = heap->GetGPUIndexBuffer();
    auto * scene = view->scene_->GetDeviceScene();

    auto params = builder.Allocate<DrawGigaVoxelLiquidShader::Params>();
    params->View = view->view_common_params_;
    params->RenderableIndexAndChunkIndexBuffer = data.d_renderable_chunk_indices.Raw();
    params->GigaVoxelChunkHeaderBuffer = builder.Import(heap->GetGPUChunkHeaderBuffer());
    params->GigaVoxelChunkTransformBuffer = giga_voxel_draw_transforms_buffer_
        ? builder.Import(giga_voxel_draw_transforms_buffer_.Raw()) : nullptr;
    params->PrevGigaVoxelChunkTransformBuffer = prev_giga_voxel_draw_transforms_buffer_
        ? builder.Import(prev_giga_voxel_draw_transforms_buffer_.Raw()) : nullptr;
    params->RenderableHeaderBuffer = builder.Import(scene->d_renderable_headers_.Raw());
    params->RenderableHashBuffer = builder.Import(device_allocator_->GetRenderableHashBuffer());
    params->PrevRenderableHashBuffer = builder.Import(device_allocator_->GetPrevRenderableHashBuffer());
    params->GigaVoxelHeaderBuffer = builder.Import(device_allocator_->GetGigaVoxelHeaderBuffer());
    params->GigaVoxelVertexBuffer = builder.Import(gpu_vbuf);
    params->GigaVoxelIndexBuffer = builder.Import(gpu_ibuf);
    params->GigaVoxelChunkNonEmptySubchunkMetadataBuffer = builder.Import(
        device_allocator_->GetGigaVoxelChunkNonEmptySubchunkMetadataBuffer()->GetRHI(0));
    params->GigaVoxelMaterialBuffer = builder.Import(
        device_allocator_->GetGigaVoxelChunkMaterialBuffer()->GetRHI(0));
    params->PointWrapSampler = RHI::Get().GetGlobalSamplers().point_wrap;
    params->Layer = g_buffer->L_layer_.Raw();
    params->Layer.load_op = RHILoadOpType::kLoad;
    params->MotionVector = g_buffer->L_motion_vector_.Raw();
    params->MotionVector.load_op = RHILoadOpType::kLoad;
    params->Normal = g_buffer->L_normal_.Raw();
    params->Normal.load_op = RHILoadOpType::kLoad;
    params->Depth = g_buffer->L_depth_.Raw();
    params->Depth.load_op = RHILoadOpType::kLoad;

    auto shader = RDGShaderLibrary::Get().GetShader<DrawGigaVoxelLiquidShader>();
    auto liquid_pass = builder.AddPass<DrawGigaVoxelLiquidShader>({}, shader, params,
        [params, shader, group, first = data.first_command[group], count,
         gpu_vbuf, gpu_ibuf, gpu_culling, rdg_draw_cmd = data.d_draw_commands.Raw(),
         rdg_draw_count = data.d_draw_command_counts.Raw()]
        ([[maybe_unused]] RDGPass * pass, RHICommandQueueGraphics & queue) {
            auto tid = pass->GetParameterTableId();
            RDGCommandHelper::BeginGraphicsRender(queue, shader, tid,
                &DrawGigaVoxelLiquidShader::GetShaderParamStructInfo()->render_pass_info_, params);
            // Two-sided rasterization.
            queue.SetCullMode(RHICullModeType::kNone);
            queue.BindVertexBuffer(0, gpu_vbuf->GetSpan());
            RHIBufferSpan cmd_span = rdg_draw_cmd->GetRHI();
            cmd_span.offset += first * sizeof(RHIDrawIndexedIndirectCommand);
            cmd_span.size = count * sizeof(RHIDrawIndexedIndirectCommand);
            if (gpu_culling) {
                RHIBufferSpan count_span = rdg_draw_count->GetRHI();
                count_span.offset += group * sizeof(uint32_t);
                count_span.size = sizeof(uint32_t);
                queue.DrawIndexedIndirectCount(
                    RHIBufferSpan{gpu_ibuf, 0, 0}, cmd_span, count_span, count);
            } else {
                queue.DrawIndexedIndirect(RHIBufferSpan{gpu_ibuf, 0, 0}, cmd_span, count);
            }
            RDGCommandHelper::EndGraphicsRender(queue);
        }
    );
    liquid_pass->AddBufferH(data.d_draw_commands.Raw(), RHIGPUAccessFlagBits::kIndirectCommandRead);
    liquid_pass->AddBufferH(data.d_draw_command_counts.Raw(), RHIGPUAccessFlagBits::kIndirectCommandRead);
}

class EmitGigaVoxelTranslucentShader : public RDGShader {
public:
    struct EmitGigaVoxelTranslucentUB {
        uint32_t FirstCommand;
        uint32_t CommandCapacity;
        uint32_t CommandCountIndex;
        uint32_t PrimitiveCapacity;
    };
    BEGIN_SHADER_PARAMETERS(Params)
        SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)
        SHADER_UNIFORM_BUFFER(EmitGigaVoxelTranslucentUB, UB)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, DrawCommands)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, DrawCommandCounts)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableIndexAndChunkIndexBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelChunkHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelChunkTransformBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelVertexBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelIndexBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelMaterialBuffer)
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWPrimitives)
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWRequestedCount)
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWOrdinalKeys)
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWDepthKeys)
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWRecordIndices)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Params)
    DECLARE_SHADER()

    static std::vector<std::string> GetShaderDefaultMacros() {
        return {"WAVE_SIZE=" + std::to_string(RHI::Get().GetDeviceProperties().wave_size)};
    }
    static std::vector<std::string> GetShaderOptionalMacros() {
        return {"GIGA_VOXEL_TRANSLUCENT_GPU_CULLING"};
    }
};
IMPLEMENT_RDG_COMPUTE_SHADER(EmitGigaVoxelTranslucentShader,
    "mi/renderer/shaders/EmitGigaVoxelTranslucent.hlsl", "EmitGigaVoxelTranslucent");

void Renderer::Render_EmitGigaVoxelTranslucent(RendererView * view, RenderGraphBuilder & builder) {
    if (!view->translucent_ || !view->translucent_->primitives) return;
    auto & data = ctx.giga_voxel_vc;
    const uint32_t group = static_cast<uint32_t>(GigaVoxelDrawGroup::kTranslucent);
    const uint32_t command_capacity = data.command_capacity[group];
    if (command_capacity == 0 || !data.d_draw_commands || !data.d_renderable_chunk_indices) return;
    const bool gpu_culling = CVar_DrawRegistryEnable.Get() && CVar_DrawRegistryGPUCulling.Get();
    if (gpu_culling && !CVar_DrawRegistryGPUDraw.Get()) return;

    RDGSectionGuard section_guard(builder, "Render_EmitGigaVoxelTranslucent");
    auto & translucent = *view->translucent_;
    auto * heap = GigaVoxel::GetGlobalGeometryHeap();
    auto * scene = view->scene_->GetDeviceScene();
    auto ub = builder.Allocate<EmitGigaVoxelTranslucentShader::EmitGigaVoxelTranslucentUB>();
    ub->FirstCommand = data.first_command[group];
    ub->CommandCapacity = command_capacity;
    ub->CommandCountIndex = group;
    ub->PrimitiveCapacity = translucent.primitive_capacity;

    auto params = builder.Allocate<EmitGigaVoxelTranslucentShader::Params>();
    params->View = view->view_common_params_;
    params->UB = ub;
    params->DrawCommands = data.d_draw_commands.Raw();
    params->DrawCommandCounts = gpu_culling ? data.d_draw_command_counts.Raw() : nullptr;
    params->RenderableIndexAndChunkIndexBuffer = data.d_renderable_chunk_indices.Raw();
    params->RenderableHeaderBuffer = builder.Import(scene->d_renderable_headers_.Raw());
    params->GigaVoxelHeaderBuffer = builder.Import(device_allocator_->GetGigaVoxelHeaderBuffer());
    params->GigaVoxelChunkHeaderBuffer = builder.Import(heap->GetGPUChunkHeaderBuffer());
    params->GigaVoxelChunkTransformBuffer = giga_voxel_draw_transforms_buffer_
        ? builder.Import(giga_voxel_draw_transforms_buffer_.Raw()) : nullptr;
    params->GigaVoxelVertexBuffer = builder.Import(heap->GetGPUVertexBuffer());
    params->GigaVoxelIndexBuffer = builder.Import(heap->GetGPUIndexBuffer());
    params->GigaVoxelMaterialBuffer = builder.Import(
        device_allocator_->GetGigaVoxelChunkMaterialBuffer()->GetRHI(0));
    params->RWPrimitives = translucent.primitives.Raw();
    params->RWRequestedCount = translucent.requested_count.Raw();
    params->RWOrdinalKeys = translucent.keys_a.Raw();
    params->RWDepthKeys = translucent.keys_b.Raw();
    params->RWRecordIndices = translucent.values_a.Raw();

    RDGShaderInitializationInfo ini {};
    if (gpu_culling) ini.optional_macros.push_back("GIGA_VOXEL_TRANSLUCENT_GPU_CULLING");
    auto shader = RDGShaderLibrary::Get().GetShader<EmitGigaVoxelTranslucentShader>(ini);
    const uint32_t group_count = DivideAndRoundUp(command_capacity, 16);
    builder.AddPass<EmitGigaVoxelTranslucentShader>({}, shader, params,
        [shader, group_count](RDGPass * pass, RHICommandQueueGraphics & queue) {
            RDGCommandHelper::Dispatch(queue, shader, pass->GetParameterTableId(), group_count);
        })->SetName("Emit GigaVoxel Translucent");
}

MI_NAMESPACE_END
