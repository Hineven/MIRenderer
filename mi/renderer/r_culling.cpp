/*
 * Created: 2026/11/27
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <renderer/mi_renderer.h>

#include <rdg/rdg_builder.h>
#include <rdg/rdg_cmd.h>
#include <rdg/rdg_helper.h>
#include <rdg/rdg_resource.h>
#include <rdg/rdg_shader.h>

#include "shaders/shared/SharedCulling.hlsl"

MI_NAMESPACE_BEGIN

class CullDrawBatchShader : public RDGShader {
public:
    BEGIN_SHADER_PARAMETERS(Params)
        SHADER_UNIFORM_BUFFER(CullViewShaderParameters, CullView)
        SHADER_UNIFORM_BUFFER(DrawBatchCullShaderParameters, Batch)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, InItems)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, InRanges)
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWOutCommands)
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWOutCommandCounts)
        SHADER_RESOURCE_PARAMETER(Texture2D, InHistoryHiZ)
        SHADER_RESOURCE_PARAMETER(Texture2D, InHistoryOrFlags)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Params)
    DECLARE_SHADER()
    constexpr static uint32_t kThreadGroupSize = 64;
};

IMPLEMENT_RDG_COMPUTE_SHADER(
    CullDrawBatchShader, "mi/renderer/shaders/CullDrawBatch.hlsl", "CullDrawBatch");

void Renderer::Render_CullDrawBatch(
    RenderGraphBuilder & builder, const CullView & cull_view, const glm::ivec3 & render_base,
    const DrawBatch & batch, RDGBuffer * item_cull_data, RDGBuffer * output_commands, RDGBuffer * output_command_counts,
    uint32_t output_command_offset, uint32_t output_command_count_offset, uint32_t output_first_instance) {
    constexpr size_t kMaxBatchRangeCount = 1 << 20;
    if (!item_cull_data || !output_commands || !output_command_counts
        || batch.range_cull_data.size() != batch.ranges_by_binding.size()
        || batch.range_cull_data.size() > kMaxBatchRangeCount) {
        mi_assert(false, "Invalid draw batch culling layout.");
        return;
    }
    const uint32_t range_count = static_cast<uint32_t>(batch.range_cull_data.size());
    const size_t output_capacity = output_commands->GetAllocationSize() / sizeof(RHIDrawIndexedIndirectCommand);
    if (output_command_offset > output_capacity || range_count > output_capacity - output_command_offset) {
        mi_assert(false, "Draw batch culling output exceeds the indirect command buffer.");
        return;
    }
    const size_t count_capacity = output_command_counts->GetRequestedSize() / sizeof(uint32_t);
    if (output_command_count_offset >= count_capacity) {
        mi_assert(false, "Draw batch culling output exceeds the indirect count buffer.");
        return;
    }
    Helpers::Clear(builder, output_command_counts, 0,
        static_cast<size_t>(output_command_count_offset) * sizeof(uint32_t), sizeof(uint32_t));
    if (range_count == 0) return;

    auto range_data = RDGBuffer::Create(
        RHIBufferUsageFlagBits::kStorage, batch.range_cull_data.size() * sizeof(DrawRangeCullData));
    range_data->SetName("DrawRegistryRangeCullData" + std::to_string(batch.id));

    Helpers::UploadWithRDG(builder, range_data.Raw(), batch.range_cull_data.data(),
        batch.range_cull_data.size() * sizeof(DrawRangeCullData));

    auto params = builder.Allocate<CullDrawBatchShader::ShaderParameters>();
    params->CullView = builder.Allocate<CullViewShaderParameters>();
    const auto & current = cull_view.GetCurrentState();
    const auto & history = cull_view.GetHistory();
    const glm::dmat4 render_origin = glm::translate(glm::dmat4(1.0), glm::dvec3(render_base));
    params->CullView->CurrentRenderToNDCReversedZ =
        glm::mat4(current.world_to_ndc_reversed_z * render_origin);
    params->CullView->HistoryRenderToNDCReversedZ =
        glm::mat4(history.view_state.world_to_ndc_reversed_z * render_origin);
    params->CullView->HistoryHZBDimensions = history.view_state.hiz_dimensions;
    params->CullView->HistoryFilmDimensions = history.view_state.viewport_dimensions;
    params->CullView->HistoryValid = CVar_DrawRegistryHistoryHiZ.Get()
        && cull_view.CanUseHistory() ? 1u : 0u;
    params->CullView->HistoryMipLevels = history.far_hiz_texture
        ? history.far_hiz_texture->GetDesc().mip_levels : 0;
    params->CullView->Padding = {};
    params->Batch = builder.Allocate<DrawBatchCullShaderParameters>();
    params->Batch->RangeCount = range_count;
    params->Batch->OutputCommandOffset = output_command_offset;
    params->Batch->OutputCommandCountOffset = output_command_count_offset;
    params->Batch->OutputFirstInstance = output_first_instance;
    params->Batch->OutputCapacity = static_cast<uint32_t>(output_capacity);
    const auto item_count = draw_registry_.GetItems().size();
    params->Batch->ItemCount = static_cast<uint32_t>(item_count);
    const size_t max_index_count = batch.index_buffer
        ? batch.index_buffer->GetBufferSize() / sizeof(uint32_t) : 0;
    params->Batch->MaxIndexCount = max_index_count > UINT32_MAX
        ? UINT32_MAX : static_cast<uint32_t>(max_index_count);
    // Main-raster ranges currently describe one geometry instance per command.
    params->Batch->MaxInstanceCount = 1;
    params->Batch->PassMask = batch.pass_family.flags;
    params->Batch->Padding = {};
    params->InItems = item_cull_data;
    params->InRanges = range_data.Raw();
    params->RWOutCommands = output_commands;
    params->RWOutCommandCounts = output_command_counts;
    params->InHistoryHiZ = params->CullView->HistoryValid ? history.far_hiz_texture.Raw() : nullptr;
    params->InHistoryOrFlags = params->CullView->HistoryValid ? history.or_flags_texture.Raw() : nullptr;

    auto shader = RDGShaderLibrary::Get().GetShader<CullDrawBatchShader>();
    const uint32_t groups = DivideAndRoundUp(range_count, CullDrawBatchShader::kThreadGroupSize);
    builder.AddPass<CullDrawBatchShader>({}, shader, params,
        [shader, params, groups](RDGPass * pass, RHICommandQueueGraphics & queue) {
            RDGCommandHelper::Dispatch(queue, shader, pass->GetParameterTableId(), groups);
        })->SetName("CullDrawBatch " + std::to_string(batch.id));
}

MI_NAMESPACE_END
