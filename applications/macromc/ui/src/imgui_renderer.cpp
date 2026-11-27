/*
 * Created: 2026/11/27
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "imgui_renderer.h"

#include <algorithm>
#include <cstring>

#include "core/pixel_format.h"
#include "rdg/rdg_builder.h"
#include "rdg/rdg_cmd.h"
#include "rdg/rdg_shader.h"
#include "rhi/rhi.h"
#include "rhi/rhi_buffer.h"

using namespace mi;

namespace {

// Textures that no frame named for this many frames are released.
constexpr uint64_t kTextureIdleFrames = 600;

class MacroMCImGuiRenderShader : public RDGShader {
    DECLARE_SHADER()
    struct ImGuiRenderUB {
        glm::vec2 Scale;
        glm::vec2 Padding;
    };
    BEGIN_SHADER_PARAMETERS(Parameters)
        SHADER_UNIFORM_BUFFER(ImGuiRenderUB, UB)
        SHADER_RESOURCE_PARAMETER(Texture2D, ImGuiTexture)
        SHADER_RESOURCE_PARAMETER(SamplerState, ImGuiSampler)
        SHADER_RENDER_TARGET(
            PixelFormatType::kB8G8R8A8_SRGB, OutColor,
            RDGShaderRenderTargetBlendingSettings{
                RHIBlendOpType::kBlendAdd,
                RHIBlendFactorType::kSrcAlpha,
                RHIBlendFactorType::kOneMinusSrcAlpha})
        SHADER_VERTEX_BUFFER(sizeof(ImDrawVert), vertex_buffer)
        SHADER_VERTEX_ATTRIBUTE(0, offsetof(ImDrawVert, pos), RHIVertexAttributeFormatType::k2xFp32, pos)
        SHADER_VERTEX_ATTRIBUTE(0, offsetof(ImDrawVert, uv), RHIVertexAttributeFormatType::k2xFp32, uv)
        SHADER_VERTEX_ATTRIBUTE(0, offsetof(ImDrawVert, col), RHIVertexAttributeFormatType::k1xFp32, col)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Parameters)
};

IMPLEMENT_RDG_GRAPHICS_SHADER(MacroMCImGuiRenderShader,
                              "applications/macromc/ui/shaders/imgui.hlsl",
                              "ImGuiVS", "ImGuiPS");

} // namespace

namespace macromc::ui {

ImGuiRenderer::ImGuiRenderer() = default;

ImGuiRenderer::~ImGuiRenderer() = default;

bool ImGuiRenderer::UploadFontAtlas(ImFontAtlas* atlas) {
    unsigned char* pixels = nullptr;
    int width = 0;
    int height = 0;
    atlas->GetTexDataAsRGBA32(&pixels, &width, &height);

    auto& rhi = RHI::Get();
    auto texture = rhi.CreateTexture(
        RHITextureDesc{
            RHITextureType::k2D,
            {static_cast<uint32_t>(width), static_cast<uint32_t>(height), 1},
            1, 1, PixelFormatType::kR8G8B8A8_UNORM,
            RHITextureUsageFlagBits::kShaderResource |
                RHITextureUsageFlagBits::kTransferDst});
    texture->SetName("MacroMCUIFontAtlas");

    const size_t byte_size = static_cast<size_t>(width) * height * 4;
    auto staging = rhi.CreateBuffer(byte_size, RHIBufferUsageFlagBits::kStaging);
    std::memcpy(staging->Map(), pixels, byte_size);

    auto& cmd = rhi.GetGraphicsCommandQueue();
    cmd.TextureBarrier(texture.Raw(), RHITextureLayoutType::kTransferDstOptimal,
                       RHIPipelineStageFlagBits::kAll, RHIPipelineStageFlagBits::kAll,
                       RHIGPUAccessFlagBits::kNone, RHIGPUAccessFlagBits::kWrite);
    cmd.CopyBufferToTexture(staging->GetSpan(), texture.Raw());
    cmd.TextureBarrier(texture.Raw(), RHITextureLayoutType::kShaderReadOnlyOptimal,
                       RHIPipelineStageFlagBits::kAll, RHIPipelineStageFlagBits::kAll,
                       RHIGPUAccessFlagBits::kWrite, RHIGPUAccessFlagBits::kRead);
    cmd.EnqueueTranslateAndSubmit();
    rhi.WaitForIdle();

    atlas->SetTexID((ImTextureID)texture.Raw());
    atlas->ClearTexData();
    font_texture_ = std::move(texture);
    return true;
}

ImTextureID ImGuiRenderer::AcquireTexture(const UiImage& image) {
    if (image.GetWidth() <= 0 || image.GetHeight() <= 0) return 0;
    std::lock_guard lock(mutex_);
    std::shared_ptr<TextureEntry> entry;
    if (auto it = textures_.find(image.GetId()); it != textures_.end()) entry = it->second;
    const bool sized = entry && entry->width == image.GetWidth() &&
                       entry->height == image.GetHeight();
    if (!sized || entry->uploaded_revision != image.GetRevision()) {
        // No texture yet, or the pixels changed: hand the new pixels over with
        // this frame. Until the upload lands, the previous texture is drawn.
        pending_uploads_.emplace_back(&image, image.GetRevision());
    }
    if (sized) {
        entry->last_wanted = frame_counter_;
        RHITexture* raw = entry->texture.Raw();
        wanted_.push_back(std::move(entry));
        return (ImTextureID)raw;
    }
    return 0;
}

void ImGuiRenderer::Submit(const ImDrawData* draw_data) {
    auto frame = std::make_shared<Frame>();
    if (draw_data) {
        frame->display_size = draw_data->DisplaySize;
        frame->framebuffer_scale = draw_data->FramebufferScale;
        frame->vertices.reserve(draw_data->TotalVtxCount);
        frame->indices.reserve(draw_data->TotalIdxCount);
        for (int i = 0; i < draw_data->CmdListsCount; ++i) {
            const ImDrawList* list = draw_data->CmdLists[i];
            const int vertex_base = static_cast<int>(frame->vertices.size());
            const int index_base = static_cast<int>(frame->indices.size());
            frame->vertices.insert(frame->vertices.end(),
                                   list->VtxBuffer.Data, list->VtxBuffer.Data + list->VtxBuffer.Size);
            frame->indices.insert(frame->indices.end(),
                                  list->IdxBuffer.Data, list->IdxBuffer.Data + list->IdxBuffer.Size);
            for (int j = 0; j < list->CmdBuffer.Size; ++j) {
                // Renderer callbacks are not used by this UI.
                if (list->CmdBuffer[j].UserCallback != nullptr) continue;
                DrawCommand command;
                command.cmd = list->CmdBuffer[j];
                // A draw list that outgrows the index range is split into
                // commands that carry their own offsets.
                command.vertex_offset = vertex_base + static_cast<int>(command.cmd.VtxOffset);
                command.index_offset = index_base + static_cast<int>(command.cmd.IdxOffset);
                frame->commands.push_back(command);
            }
        }
    }

    // Copy the pixels of the queued uploads: the UI thread has finished
    // writing them for this frame.
    std::lock_guard lock(mutex_);
    ++frame_counter_;
    for (const auto& [image, revision] : pending_uploads_) {
        if (!image) continue;
        // An acquire that a later Publish() overtook no longer describes the
        // pixels.
        if (image->GetRevision() != revision) continue;
        // Identical acquires of one image need one upload.
        const bool queued = std::any_of(frame->uploads.begin(), frame->uploads.end(),
                                        [&](const Upload& other) {
                                            return other.image_id == image->GetId();
                                        });
        if (queued) continue;
        Upload upload;
        upload.image_id = image->GetId();
        upload.revision = revision;
        upload.width = image->GetWidth();
        upload.height = image->GetHeight();
        upload.pixels = std::make_shared<const std::vector<uint32_t>>(
            image->Pixels(), image->Pixels() + static_cast<size_t>(upload.width) * upload.height);
        frame->uploads.push_back(std::move(upload));
    }
    pending_uploads_.clear();
    frame->textures = std::move(wanted_);
    wanted_.clear();
    frame_ = std::move(frame);
}

std::shared_ptr<ImGuiRenderer::TextureEntry> ImGuiRenderer::EntryFor(const Upload& upload) {
    std::lock_guard lock(mutex_);
    std::shared_ptr<TextureEntry>& slot = textures_[upload.image_id];
    if (!slot || slot->width != upload.width || slot->height != upload.height) {
        // A block that changed its size gets a new texture. Frames that still
        // draw the old one keep their reference.
        slot = std::make_shared<TextureEntry>();
        slot->width = upload.width;
        slot->height = upload.height;
        // Keep it until the UI thread names it.
        slot->last_wanted = frame_counter_;
        slot->texture = RHI::Get().CreateTexture(
            RHITextureDesc{
                RHITextureType::k2D,
                {static_cast<uint32_t>(upload.width), static_cast<uint32_t>(upload.height), 1},
                1, 1, PixelFormatType::kR8G8B8A8_UNORM,
                RHITextureUsageFlagBits::kShaderResource |
                    RHITextureUsageFlagBits::kTransferDst});
        slot->texture->SetName("MacroMCUiImage");
    }
    slot->uploaded_revision = upload.revision;
    return slot;
}

void ImGuiRenderer::RenderTo(RenderGraphBuilder& builder, RDGTexture* backbuffer) {
    std::shared_ptr<const Frame> frame;
    {
        std::lock_guard lock(mutex_);
        frame = frame_;
        // Release the textures that no frame named recently. A frame that is
        // still being rendered holds its own reference.
        std::erase_if(textures_, [this](const auto& pair) {
            return frame_counter_ - pair.second->last_wanted > kTextureIdleFrames;
        });
    }
    if (!frame || frame->vertices.empty() || frame->indices.empty()) return;
    const Frame& draw = *frame;

    auto& rhi = RHI::Get();
    auto vertex_buffer = RDGBuffer::Create(
        RHIBufferUsageFlagBits::kVertex,
        draw.vertices.size() * sizeof(ImDrawVert));
    auto index_buffer = RDGBuffer::Create(
        RHIBufferUsageFlagBits::kIndex,
        draw.indices.size() * sizeof(ImDrawIdx));

    const size_t vertex_bytes = draw.vertices.size() * sizeof(ImDrawVert);
    const size_t index_bytes = draw.indices.size() * sizeof(ImDrawIdx);
    auto vertex_staging = rhi.CreateBuffer(vertex_bytes, RHIBufferUsageFlagBits::kStaging);
    auto index_staging = rhi.CreateBuffer(index_bytes, RHIBufferUsageFlagBits::kStaging);
    std::memcpy(vertex_staging->Map(), draw.vertices.data(), vertex_bytes);
    std::memcpy(index_staging->Map(), draw.indices.data(), index_bytes);

    auto params = builder.Allocate<MacroMCImGuiRenderShader::ShaderParameters>();
    params->OutColor = backbuffer;
    params->OutColor.load_op = RHILoadOpType::kLoad;
    params->OutColor.store_op = RHIStoreOpType::kStore;
    params->vertex_buffer = vertex_buffer.Raw();

    params->UB = builder.Allocate<MacroMCImGuiRenderShader::ImGuiRenderUB>();
    params->UB->Scale = {1.0f / std::max(1.0f, draw.display_size.x),
                         1.0f / std::max(1.0f, draw.display_size.y)};
    params->ImGuiTexture = nullptr;
    params->ImGuiSampler = rhi.GetGlobalSamplers().linear_wrap;

    builder.AddPass(
        "Upload ImGui Vertices", {},
        [vertex_raw = vertex_buffer.Raw(), vertex_staging,
         index_raw = index_buffer.Raw(), index_staging]
        ([[maybe_unused]] RDGPass* pass, RHICommandQueueGraphics& cmd) {
            cmd.CopyBuffer(vertex_staging->GetSpan(), vertex_raw->GetRHI());
            cmd.CopyBuffer(index_staging->GetSpan(), index_raw->GetRHI());
        })
        ->AddBufferH(vertex_buffer.Raw(), RHIGPUAccessFlagBits::kWrite)
        ->AddBufferH(index_buffer.Raw(), RHIGPUAccessFlagBits::kWrite);

    // Images whose pixels changed are uploaded right before the draw pass.
    // The pass overwrites the whole texture, so its previous contents are
    // discarded.
    std::vector<RHITexture*> uploaded;
    for (const auto& upload : draw.uploads) {
        const std::shared_ptr<TextureEntry> entry = EntryFor(upload);
        const size_t byte_size = upload.pixels->size() * sizeof(uint32_t);
        auto staging = rhi.CreateBuffer(byte_size, RHIBufferUsageFlagBits::kStaging);
        std::memcpy(staging->Map(), upload.pixels->data(), byte_size);
        TRef<RDGTexture> texture = builder.Import(entry->texture.Raw());
        builder.AddPass(
            "Upload UI Image", {},
            [texture_raw = texture.Raw(), staging]
            ([[maybe_unused]] RDGPass* pass, RHICommandQueueGraphics& cmd) {
                cmd.CopyBufferToTexture(staging->GetSpan(), texture_raw->GetRHI());
            })
            ->AddTextureH(texture.Raw(), RDGTextureUsageType::kTransferWrite);
        uploaded.push_back(entry->texture.Raw());
    }

    auto shader = RDGShaderLibrary::Get().GetShader<MacroMCImGuiRenderShader>();
    RDGPass* draw_pass = builder.AddPass<MacroMCImGuiRenderShader>(
        {}, shader, params,
        [index_raw = index_buffer.Raw(), frame, params, shader]
        (RDGPass* pass, RHICommandQueueGraphics& cmd) {
            const auto* render_pass_info =
                &MacroMCImGuiRenderShader::GetShaderParamStructInfo()->render_pass_info_;
            const auto ub_slot = shader->ConvertParamResourceIndexToResourceSlot<
                RHIParamType::kUniformBuffer>(0);
            const auto srv_slot = shader->ConvertParamResourceIndexToResourceSlot<
                RHIParamType::kSRVTexture>(0);
            const auto sampler_slot = shader->ConvertParamResourceIndexToResourceSlot<
                RHIParamType::kSampler>(0);

            RHITexture* last_texture = nullptr;
            bool rendering = false;

            for (const DrawCommand& command : frame->commands) {
                auto* texture = (RHITexture*)command.cmd.GetTexID();
                // Without a texture nothing can be sampled: the image is still
                // waiting for its first upload.
                if (!texture || command.cmd.ElemCount == 0) continue;
                if (!rendering) {
                    params->ImGuiTexture = nullptr;
                    const uint32_t tid = pass->GetParameterTableId();
                    RDGCommandHelper::BeginGraphicsRender(
                        cmd, shader, tid, render_pass_info, params);
                    rendering = true;
                    last_texture = nullptr;
                }
                if (texture != last_texture) {
                    RHIBindPipelineParametersDesc desc {};
                    auto ub_ptr = pass->GetGraph()->GetUniformBufferForParameterStruct(
                        params->UB);
                    if (ub_ptr.buffer && ub_slot != UINT32_MAX) {
                        auto ub_descs = cmd.Allocate<RHIPipelineParameterBufferDesc[]>(1);
                        auto span = ub_ptr.buffer->GetRHI();
                        span.offset += ub_ptr.offset;
                        ub_descs[0] = {span, ub_slot};
                        desc.uniforms = {ub_descs, 1};
                    }
                    if (params->ImGuiSampler && sampler_slot != UINT32_MAX) {
                        auto sampler_descs =
                            cmd.Allocate<RHIPipelineParameterResourceDesc[]>(1);
                        sampler_descs[0] = {params->ImGuiSampler, sampler_slot};
                        desc.samplers = {sampler_descs, 1};
                    }
                    if (texture && srv_slot != UINT32_MAX) {
                        auto srv_descs =
                            cmd.Allocate<RHIPipelineParameterTextureDesc[]>(1);
                        srv_descs[0] = {texture, srv_slot};
                        srv_descs[0].layout = RHITextureLayoutType::kShaderReadOnlyOptimal;
                        desc.srvs = {srv_descs, 1};
                    }
                    const uint32_t tid = RDGCommandHelper::AllocateParameterTableId();
                    cmd.CreateSignatureParameterTable(
                        tid, shader->GetRootSignature(), desc);
                    cmd.BindSignatureParameterTable(tid, RHIBindPointType::kGraphics);
                    last_texture = texture;
                }
                const ImVec4& clip = command.cmd.ClipRect;
                const float clip_min_x = clip.x * frame->framebuffer_scale.x;
                const float clip_min_y = clip.y * frame->framebuffer_scale.y;
                const float clip_max_x = clip.z * frame->framebuffer_scale.x;
                const float clip_max_y = clip.w * frame->framebuffer_scale.y;
                cmd.SetScissor(
                    static_cast<int>(clip_min_x),
                    static_cast<int>(clip_min_y),
                    static_cast<uint32_t>(std::max(0.0f, clip_max_x - clip_min_x)),
                    static_cast<uint32_t>(std::max(0.0f, clip_max_y - clip_min_y)));
                cmd.DrawIndexed(index_raw->GetRHI(), command.cmd.ElemCount, 1,
                                command.index_offset, command.vertex_offset, 0,
                                RHIIndexType::kUint16);
            }
            if (rendering) {
                RDGCommandHelper::EndGraphicsRender(cmd);
            }
        })
        ->AddBufferH(index_buffer.Raw(), RHIGPUAccessFlagBits::kIndexRead)
        ->AddBufferH(vertex_buffer.Raw(), RHIGPUAccessFlagBits::kVertexAttributeRead);

    // The draw pass binds the image textures outside the parameter table, so
    // their reads are declared here to order them after their uploads.
    for (const auto& entry : draw.textures) {
        RHITexture* raw = entry->texture.Raw();
        if (!raw) continue;
        if (std::find(uploaded.begin(), uploaded.end(), raw) != uploaded.end()) continue;
        // Left in this layout by the frame that uploaded it.
        RDGTexture* texture = builder.Import(
            raw, RHITextureLayoutType::kShaderReadOnlyOptimal,
            RHIGPUAccessFlagBits::kShaderSampledRead, RHIPipelineStageFlagBits::kFragment);
        draw_pass->AddTexture(texture, RHITextureLayoutType::kShaderReadOnlyOptimal,
                              RHIGPUAccessFlagBits::kShaderSampledRead,
                              RHIPipelineStageFlagBits::kFragment);
    }
}

void ImGuiRenderer::Reset() {
    std::lock_guard lock(mutex_);
    textures_.clear();
    frame_.reset();
    font_texture_.SafeRelease();
}

} // namespace macromc::ui
