/*
 * Created: 2025/4/18
 * Author:  hineven
 * See LICENSE for licensing.
 */
#include <imgui.h>

#include "3d_viewer.h"
#include "../../mi/renderer/include/renderer/mi_renderer.h"
#include "../../mi/renderer/include/renderer/mi_renderer_view.h"
#include "core/util/debug_prof.h"
#include "rdg/rdg_builder.h"
#include "rdg/rdg_cmd.h"
#include "rdg/rdg_helper.h"
#include "rdg/rdg_shader.h"
#include "rhi/rhi_buffer.h"

using namespace MI_NAMESPACE;


class ImGuiRenderShader : public RDGShader {
    DECLARE_SHADER()
    struct ImGuiRenderUB {
        glm::vec2 Scale;
        glm::vec2 Padding;
    };
    BEGIN_SHADER_PARAMETERS(Parameters)
        SHADER_UNIFORM_BUFFER(ImGuiRenderUB, UB)
        SHADER_RESOURCE_PARAMETER(Texture2D, ImGuiTexture)
        SHADER_RESOURCE_PARAMETER(SamplerState, ImGuiSampler)
        SHADER_RENDER_TARGET(PixelFormatType::kB8G8R8A8_SRGB, OutColor)
        SHADER_VERTEX_BUFFER(sizeof(ImDrawVert), vertex_buffer)
        SHADER_VERTEX_ATTRIBUTE(0, 0, RHIVertexAttributeFormatType::k2xFp32, pos)
        SHADER_VERTEX_ATTRIBUTE(0, 8, RHIVertexAttributeFormatType::k2xFp32, uv)
        SHADER_VERTEX_ATTRIBUTE(0, 16, RHIVertexAttributeFormatType::k1xFp32, col) // This is a uint actually
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Parameters)
};

IMPLEMENT_RDG_GRAPHICS_SHADER(ImGuiRenderShader, "applications/3d_viewer/shaders/imgui.hlsl", "ImGuiVS", "ImGuiPS");

class SuspendedDisplayShader : public RDGShader {
    DECLARE_SHADER()
public:
    struct SuspendedDisplayUB {
        glm::vec2 OutputDimensions;
        glm::vec2 Padding;
    };
    BEGIN_SHADER_PARAMETERS(Parameters)
        SHADER_UNIFORM_BUFFER(SuspendedDisplayUB, UB)
        SHADER_RESOURCE_PARAMETER(Texture2D, InTexture)
        SHADER_RESOURCE_PARAMETER(SamplerState, LinearEdgeSampler)
        SHADER_RENDER_TARGET(PixelFormatType::kB8G8R8A8_SRGB, Output)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Parameters)
};

IMPLEMENT_RDG_GRAPHICS_SHADER(
    SuspendedDisplayShader, "applications/3d_viewer/shaders/SuspendedDisplay.hlsl", "VS_Main", "PS_Main");

void RenderSuspendedDisplay (
    RenderGraphBuilder & builder, RDGTexture * backbuffer, RDGTexture * scene_color) {
    auto shader = RDGShaderLibrary::Get().GetShader<SuspendedDisplayShader>();
    auto params = builder.Allocate<SuspendedDisplayShader::ShaderParameters>();
    params->UB = builder.Allocate<SuspendedDisplayShader::SuspendedDisplayUB>();
    auto dimensions = backbuffer->GetDesc().dimensions;
    params->UB->OutputDimensions = glm::vec2(dimensions.width, dimensions.height);
    params->InTexture = scene_color;
    params->LinearEdgeSampler = RHI::Get().GetGlobalSamplers().linear_edge;
    params->Output = backbuffer;
    params->Output.load_op = RHILoadOpType::kClear;
    params->Output.store_op = RHIStoreOpType::kStore;
    builder.AddPass<SuspendedDisplayShader>(
        {}, shader, params, [shader, params](RDGPass * pass, RHICommandQueueGraphics & queue) {
        auto render_pass_info = &SuspendedDisplayShader::GetShaderParamStructInfo()->render_pass_info_;
        RDGCommandHelper::Draw(queue, shader, pass->GetParameterTableId(), render_pass_info, params, 3);
    });
}


void RenderImGui (RenderGraphBuilder & builder, RDGTexture * backbuffer) {
    ImDrawData * draw_data = ImGui::GetDrawData();
    if (draw_data->TotalVtxCount == 0 || draw_data->TotalIdxCount == 0) {
        return;
    }
    auto vertex_buffer = RDGBuffer::Create(RHIBufferUsageFlagBits::kVertex, draw_data->TotalVtxCount * sizeof(ImDrawVert));
    auto index_buffer = RDGBuffer::Create(RHIBufferUsageFlagBits::kIndex, draw_data->TotalIdxCount * sizeof(ImDrawIdx));

    auto & rhi = RHI::Get();
    auto vertex_staging = rhi.CreateBuffer(draw_data->TotalVtxCount * sizeof(ImDrawVert), RHIBufferUsageFlagBits::kStaging);
    auto index_staging = rhi.CreateBuffer(draw_data->TotalIdxCount * sizeof(ImDrawIdx), RHIBufferUsageFlagBits::kStaging);
    // Upload vertex data
    size_t vertex_buffer_byte_offset = 0;
    size_t index_buffer_byte_offset = 0;
    for (int i = 0; i < draw_data->CmdListsCount; i++) {
        const ImDrawList * cmd_list = draw_data->CmdLists[i];
        size_t vertex_size = cmd_list->VtxBuffer.Size * sizeof(ImDrawVert);
        size_t index_size = cmd_list->IdxBuffer.Size * sizeof(ImDrawIdx);
        memcpy((std::byte*)vertex_staging->Map() + vertex_buffer_byte_offset, cmd_list->VtxBuffer.Data, vertex_size);
        memcpy((std::byte*)index_staging->Map() + index_buffer_byte_offset, cmd_list->IdxBuffer.Data, index_size);
        vertex_buffer_byte_offset += vertex_size;
        index_buffer_byte_offset += index_size;
    }

    auto params = builder.Allocate<ImGuiRenderShader::ShaderParameters>();
    params->OutColor = backbuffer;
    params->OutColor.load_op = RHILoadOpType::kLoad;
    params->OutColor.store_op = RHIStoreOpType::kStore;
    params->vertex_buffer = vertex_buffer.Raw();
    auto window_size = ImGui::GetIO().DisplaySize;
    params->UB = builder.Allocate<ImGuiRenderShader::ImGuiRenderUB>();
    params->UB->Scale = {1.f / window_size.x, 1.f / window_size.y};
    params->ImGuiTexture = nullptr; // This parameter is set inside the draw pass
    params->ImGuiSampler = rhi.GetGlobalSamplers().linear_wrap;

    // Upload vertex data
    builder.AddPass("Upload ImGui Vertices", {},
        [vertex_raw = vertex_buffer.Raw(), vertex_staging,
            index_raw = index_buffer.Raw(), index_staging]
        ([[maybe_unused]] RDGPass * pass, RHICommandQueueGraphics & cmd) {
        cmd.CopyBuffer(vertex_staging->GetSpan(), vertex_raw->GetRHI());
        cmd.CopyBuffer(index_staging->GetSpan(), index_raw->GetRHI());
    })->AddBufferH(vertex_buffer.Raw(), RHIGPUAccessFlagBits::kWrite)
    ->AddBufferH(index_buffer.Raw(), RHIGPUAccessFlagBits::kWrite);

    // Collect all ImDrawCmd
    std::vector<ImDrawCmd> draw_cmds;
    for (int i = 0; i < draw_data->CmdListsCount; i++) {
        const ImDrawList* cmd_list = draw_data->CmdLists[i];
        for (int j = 0; j < cmd_list->CmdBuffer.Size; j++) {
            const ImDrawCmd* pcmd = &cmd_list->CmdBuffer[j];
            draw_cmds.push_back(*pcmd);
            draw_cmds.back().UserCallbackDataOffset = 0;
        }
        // Use this unused field to store the vertex buffer offset after completion of each draw list
        draw_cmds.back().UserCallbackDataOffset = cmd_list->VtxBuffer.Size;
    }

    // Draw
    auto shader = RDGShaderLibrary::Get().GetShader<ImGuiRenderShader>();
    builder.AddPass<ImGuiRenderShader>({}, shader, params, [
        index_raw = index_buffer.Raw(), draw_cmds, params, shader
    ](RDGPass * pass, RHICommandQueueGraphics & cmd) {
        auto render_pass_info = &ImGuiRenderShader::GetShaderParamStructInfo()->render_pass_info_;
        auto ub_slot = shader->ConvertParamResourceIndexToResourceSlot<RHIParamType::kUniformBuffer>(0);
        auto srv_slot = shader->ConvertParamResourceIndexToResourceSlot<RHIParamType::kSRVTexture>(0);
        auto sampler_slot = shader->ConvertParamResourceIndexToResourceSlot<RHIParamType::kSampler>(0);

        RHITexture * last_texture = nullptr;

        uint32_t tid = UINT32_MAX;
        bool rendering = false;
        int vertex_offset = 0;
        int index_offset = 0;
        for (auto draw_cmd : draw_cmds) {
            auto texture = (RHITexture*)draw_cmd.GetTexID();
            if (!rendering) {
                params->ImGuiTexture = nullptr;
                tid = pass->GetParameterTableId();
                RDGCommandHelper::BeginGraphicsRender(cmd, shader, tid, render_pass_info, params);
                rendering = true;
                last_texture = nullptr;
            }
            if (texture != last_texture) {
                RHIBindPipelineParametersDesc desc {};
                auto ub_ptr = pass->GetGraph()->GetUniformBufferForParameterStruct(params->UB);
                if (ub_ptr.buffer && ub_slot != UINT32_MAX) {
                    auto ub_descs = cmd.Allocate<RHIPipelineParameterBufferDesc[]>(1);
                    auto span = ub_ptr.buffer->GetRHI();
                    span.offset += ub_ptr.offset;
                    ub_descs[0] = {span, ub_slot};
                    desc.uniforms = {ub_descs, 1};
                }
                if (params->ImGuiSampler && sampler_slot != UINT32_MAX) {
                    auto sampler_descs = cmd.Allocate<RHIPipelineParameterResourceDesc[]>(1);
                    sampler_descs[0] = {params->ImGuiSampler, sampler_slot};
                    desc.samplers = {sampler_descs, 1};
                }
                if (texture && srv_slot != UINT32_MAX) {
                    auto srv_descs = cmd.Allocate<RHIPipelineParameterTextureDesc[]>(1);
                    srv_descs[0] = {texture, srv_slot};
                    srv_descs[0].layout = RHITextureLayoutType::kShaderReadOnlyOptimal;
                    desc.srvs = {srv_descs, 1};
                }
                tid =  RDGCommandHelper::AllocateParameterTableId();
                cmd.CreateSignatureParameterTable(tid, shader->GetRootSignature(), desc);
                cmd.BindSignatureParameterTable(tid, RHIBindPointType::kGraphics);
                last_texture = texture;
            }
            cmd.SetScissor(
                (int)draw_cmd.ClipRect.x, (int)draw_cmd.ClipRect.y,
                (uint32_t)(draw_cmd.ClipRect.z - draw_cmd.ClipRect.x),
                (uint32_t)(draw_cmd.ClipRect.w - draw_cmd.ClipRect.y)
            );
            cmd.DrawIndexed(index_raw->GetRHI(), draw_cmd.ElemCount, 1,
                           index_offset, vertex_offset, 0, RHIIndexType::kUint16);
            index_offset += draw_cmd.ElemCount;
            vertex_offset += draw_cmd.UserCallbackDataOffset;
        }
        if (rendering) {
            RDGCommandHelper::EndGraphicsRender(cmd);
        }
    })->AddBufferH(index_buffer.Raw(), RHIGPUAccessFlagBits::kIndexRead);
}

TRef<RendererExports> RenderFrame (
    RenderGraphBuilder & builder, RendererView * view_state, bool render_scene,
    TRef<RDGTexture> & suspended_scene_color) {
    DEBUG_PROFILE_SECTION(RenderFrameSection);
    auto backbuffer = builder.Import(RHI::Get().GetBackBuffer());
    auto backbuffer_desc = backbuffer->GetDesc();
    bool snapshot_matches = suspended_scene_color &&
        suspended_scene_color->GetDesc().format == backbuffer_desc.format &&
        suspended_scene_color->GetDesc().dimensions.width == backbuffer_desc.dimensions.width &&
        suspended_scene_color->GetDesc().dimensions.height == backbuffer_desc.dimensions.height;

    if (!render_scene && snapshot_matches) {
        RenderSuspendedDisplay(builder, backbuffer, suspended_scene_color.Raw());
    } else {
        builder.AddPass("ClearBackBuffer", RDGPassType::kGeneric, {}, {}, {}, {},
            [bf = backbuffer]([[maybe_unused]] RDGPass * pass, RHICommandQueueGraphics & queue) {
            queue.ClearTexture(bf->GetRHI(), {0, 0, 0, 1});
        })->AddTextureH(backbuffer, RDGTextureUsageType::kTransferWrite);
    }

    TRef<RendererExports> exports;
    if (render_scene) {
        auto & renderer = Renderer::Get();
        exports = renderer.Render(view_state, builder);

        if (!snapshot_matches) {
            suspended_scene_color = RDGTexture::Create2D(
                backbuffer_desc.dimensions.width, backbuffer_desc.dimensions.height,
                backbuffer_desc.format,
                RHITextureUsageFlagBits::kTransfer | RHITextureUsageFlagBits::kShaderResource);
            suspended_scene_color->SetName("ViewerSuspendedScene");
            suspended_scene_color->SetExport();
        }
        Helpers::CopyTexture(builder, backbuffer, suspended_scene_color.Raw());
    }

    ImGui::Render();
    RenderImGui(builder, backbuffer);

    return exports;
}

