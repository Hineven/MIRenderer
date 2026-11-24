/*
 * Created: 2026/10/31
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "ui/ui_backend.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <GLFW/glfw3.h>

#include "core/pixel_format.h"
#include "rdg/rdg_builder.h"
#include "rdg/rdg_cmd.h"
#include "rdg/rdg_shader.h"
#include "rhi/rhi.h"
#include "rhi/rhi_buffer.h"

using namespace mi;

namespace {

ImVec4 ToImVec4(const glm::vec4& c) {
    return ImVec4(c.x, c.y, c.z, c.w);
}

ImU32 ToU32(const glm::vec4& c) {
    return IM_COL32(
        static_cast<int>(std::clamp(c.x, 0.0f, 1.0f) * 255.0f),
        static_cast<int>(std::clamp(c.y, 0.0f, 1.0f) * 255.0f),
        static_cast<int>(std::clamp(c.z, 0.0f, 1.0f) * 255.0f),
        static_cast<int>(std::clamp(c.w, 0.0f, 1.0f) * 255.0f));
}

ImVec2 Shift(const ImVec2& p, const ImVec2& offset) {
    return ImVec2(p.x + offset.x, p.y + offset.y);
}

ImVec2 Min(const macromc::ui::UiRect& r) { return ImVec2(r.x, r.y); }
ImVec2 Max(const macromc::ui::UiRect& r) { return ImVec2(r.Right(), r.Bottom()); }

} // namespace

// =============================================================================
// ImGui overlay pass (RDG).
// =============================================================================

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

namespace {

struct UiDrawSnapshot {
    std::vector<ImDrawVert> vertices;
    std::vector<ImDrawIdx> indices;
    std::vector<ImDrawCmd> commands;
    ImVec2 display_size {};
    ImVec2 framebuffer_scale {1.0f, 1.0f};
};

float g_imgui_display_scale = 1.0f;

// UI uses logical coordinates; captured gameplay keeps raw mouse deltas.
void ScaleAwareCursorPosCallback(GLFWwindow* window, double x, double y) {
    if (glfwGetInputMode(window, GLFW_CURSOR) != GLFW_CURSOR_DISABLED) {
        x /= g_imgui_display_scale;
        y /= g_imgui_display_scale;
    }
    ImGui_ImplGlfw_CursorPosCallback(window, x, y);
}

void RenderImGuiOverlay(RenderGraphBuilder& builder, RDGTexture* backbuffer,
                        std::shared_ptr<const UiDrawSnapshot> snapshot) {
    if (!snapshot || snapshot->vertices.empty() || snapshot->indices.empty()) return;
    const auto& draw_data = *snapshot;

    auto vertex_buffer = RDGBuffer::Create(
        RHIBufferUsageFlagBits::kVertex,
        draw_data.vertices.size() * sizeof(ImDrawVert));
    auto index_buffer = RDGBuffer::Create(
        RHIBufferUsageFlagBits::kIndex,
        draw_data.indices.size() * sizeof(ImDrawIdx));

    auto& rhi = RHI::Get();
    const size_t vertex_bytes = draw_data.vertices.size() * sizeof(ImDrawVert);
    const size_t index_bytes = draw_data.indices.size() * sizeof(ImDrawIdx);
    auto vertex_staging = rhi.CreateBuffer(vertex_bytes, RHIBufferUsageFlagBits::kStaging);
    auto index_staging = rhi.CreateBuffer(index_bytes, RHIBufferUsageFlagBits::kStaging);
    std::memcpy(vertex_staging->Map(), draw_data.vertices.data(), vertex_bytes);
    std::memcpy(index_staging->Map(), draw_data.indices.data(), index_bytes);

    auto params = builder.Allocate<MacroMCImGuiRenderShader::ShaderParameters>();
    params->OutColor = backbuffer;
    params->OutColor.load_op = RHILoadOpType::kLoad;
    params->OutColor.store_op = RHIStoreOpType::kStore;
    params->vertex_buffer = vertex_buffer.Raw();

    params->UB = builder.Allocate<MacroMCImGuiRenderShader::ImGuiRenderUB>();
    params->UB->Scale = {1.0f / std::max(1.0f, draw_data.display_size.x),
                         1.0f / std::max(1.0f, draw_data.display_size.y)};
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

    auto shader = RDGShaderLibrary::Get().GetShader<MacroMCImGuiRenderShader>();
    builder.AddPass<MacroMCImGuiRenderShader>(
        {}, shader, params,
        [index_raw = index_buffer.Raw(), snapshot, params, shader]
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
            int vertex_offset = 0;
            int index_offset = 0;

            for (const auto& draw_cmd : snapshot->commands) {
                auto* texture = (RHITexture*)draw_cmd.GetTexID();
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
                const float clip_min_x = draw_cmd.ClipRect.x * snapshot->framebuffer_scale.x;
                const float clip_min_y = draw_cmd.ClipRect.y * snapshot->framebuffer_scale.y;
                const float clip_max_x = draw_cmd.ClipRect.z * snapshot->framebuffer_scale.x;
                const float clip_max_y = draw_cmd.ClipRect.w * snapshot->framebuffer_scale.y;
                cmd.SetScissor(
                    static_cast<int>(clip_min_x),
                    static_cast<int>(clip_min_y),
                    static_cast<uint32_t>(std::max(0.0f, clip_max_x - clip_min_x)),
                    static_cast<uint32_t>(std::max(0.0f, clip_max_y - clip_min_y)));
                cmd.DrawIndexed(index_raw->GetRHI(), draw_cmd.ElemCount, 1,
                                index_offset, vertex_offset, 0, RHIIndexType::kUint16);
                index_offset += static_cast<int>(draw_cmd.ElemCount);
                vertex_offset += static_cast<int>(draw_cmd.UserCallbackDataOffset);
            }
            if (rendering) {
                RDGCommandHelper::EndGraphicsRender(cmd);
            }
        })
        ->AddBufferH(index_buffer.Raw(), RHIGPUAccessFlagBits::kIndexRead);
}

// Forwards history/completion keys to the node's on_key handler.
struct InputCallbackContext {
    const macromc::ui::UiNode* node = nullptr;
};

int MacroMCUiInputTextCallback(ImGuiInputTextCallbackData* data) {
    auto* ctx = static_cast<InputCallbackContext*>(data->UserData);
    if (!ctx || !ctx->node || !ctx->node->on_key) return 0;

    macromc::ui::UiKey key;
    if (data->EventFlag == ImGuiInputTextFlags_CallbackHistory) {
        if (data->EventKey == ImGuiKey_UpArrow) key = macromc::ui::UiKey::kUp;
        else if (data->EventKey == ImGuiKey_DownArrow) key = macromc::ui::UiKey::kDown;
        else return 0;
    } else if (data->EventFlag == ImGuiInputTextFlags_CallbackCompletion) {
        key = macromc::ui::UiKey::kTab;
    } else {
        return 0;
    }

    std::string text(data->Buf, static_cast<size_t>(data->BufTextLen));
    int cursor = data->CursorPos;
    if (!ctx->node->on_key(key, text, cursor)) return 0;

    data->DeleteChars(0, data->BufTextLen);
    data->InsertChars(0, text.c_str());
    data->CursorPos = std::clamp(cursor, 0, data->BufTextLen);
    return 0;
}

} // namespace

namespace macromc::ui {

// =============================================================================
// ImGuiBackend
// =============================================================================

class ImGuiBackend final : public IUiBackend {
public:
    bool Initialize(GLFWwindow* window, const UiTheme& theme,
                    const UiBackendConfig& config) override;
    void Shutdown() override;

    UiTextMetrics MeasureText(std::string_view text, const UiTextStyle& style,
                              float max_width) override;
    UiBackendMetrics GetMetrics() const override {
        UiBackendMetrics metrics;
        metrics.line_height = ImGui::GetTextLineHeight();
        metrics.font_size = ImGui::GetFontSize();
        metrics.title_bar_height = ImGui::GetFrameHeight();
        metrics.scrollbar_width = ImGui::GetStyle().ScrollbarSize;
        return metrics;
    }
    void GetDisplaySize(float& width, float& height) const override;

    void BeginFrame(const UiFrameInfo& info) override;
    void DrawTree(const UiNode& root, const UiTheme& theme,
                  std::unordered_map<UiId, UiWindowState>* window_states) override;
    void EndFrame() override;
    void RenderTo(mi::RenderGraphBuilder& builder, mi::RDGTexture* backbuffer) override;

    bool IsKeyPressed(UiKey key) const override;
    bool WantCaptureMouse() const override;
    bool WantCaptureKeyboard() const override;
    bool WantTextInput() const override;

private:
    void ApplyTheme(const UiTheme& theme);
    void UploadFontAtlas();
    void DrawWindow(const UiNode& node, const UiTheme& theme,
                    std::unordered_map<UiId, UiWindowState>* window_states);
    void DrawNode(const UiNode& node, const UiTheme& theme, const ImVec2& offset);

    struct InputState {
        std::vector<char> buffer;
        std::string last_value;
        bool active = false;
    };

    bool initialized_ = false;
    bool logged_first_draw_ = false;
    float display_scale_ = 1.0f;
    GLFWwindow* window_ = nullptr;
    TRef<RHITexture> font_texture_;
    UiBackendMetrics metrics_ {};
    std::unordered_map<UiId, InputState> inputs_;
    std::mutex draw_snapshot_mutex_;
    std::shared_ptr<const UiDrawSnapshot> draw_snapshot_;
};

bool ImGuiBackend::Initialize(GLFWwindow* window, const UiTheme& theme,
                              const UiBackendConfig& config) {
    if (initialized_) return true;
    window_ = window;
    display_scale_ = std::max(0.01f, config.display_scale);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.LogFilename = nullptr;
    ImFontConfig font_config;
    font_config.SizePixels = 13.0f * display_scale_;
    io.Fonts->AddFontDefault(&font_config);
    io.FontGlobalScale = 1.0f / display_scale_;

    ImGui::StyleColorsDark();
    ApplyTheme(theme);

    if (!ImGui_ImplGlfw_InitForVulkan(window, true)) {
        ImGui::DestroyContext();
        return false;
    }
    g_imgui_display_scale = display_scale_;
    if (display_scale_ != 1.0f) {
        glfwSetCursorPosCallback(window, ScaleAwareCursorPosCallback);
    }

    UploadFontAtlas();

    initialized_ = true;
    return true;
}

void ImGuiBackend::ApplyTheme(const UiTheme& theme) {
    ImGuiStyle& style = ImGui::GetStyle();
    style.WindowPadding = ImVec2(theme.padding, theme.padding);
    style.ItemSpacing = ImVec2(theme.gap, theme.gap);
    style.FramePadding = ImVec2(theme.padding, 2.0f);
    style.WindowRounding = 4.0f;
    style.FrameRounding = 3.0f;
    style.ScrollbarSize = theme.scrollbar_width;
    style.ScrollbarRounding = 3.0f;

    auto set = [&](ImGuiCol idx, UiColor color) {
        style.Colors[idx] = ToImVec4(theme.Get(color));
    };
    set(ImGuiCol_Text, UiColor::kText);
    set(ImGuiCol_TextDisabled, UiColor::kDim);
    set(ImGuiCol_WindowBg, UiColor::kWindowBg);
    style.Colors[ImGuiCol_ChildBg] = ImVec4(0, 0, 0, 0);
    set(ImGuiCol_PopupBg, UiColor::kPanel);
    set(ImGuiCol_Border, UiColor::kBorder);
    set(ImGuiCol_FrameBg, UiColor::kInput);
    set(ImGuiCol_FrameBgHovered, UiColor::kButtonHover);
    set(ImGuiCol_FrameBgActive, UiColor::kButtonActive);
    set(ImGuiCol_TitleBg, UiColor::kPanel);
    set(ImGuiCol_TitleBgActive, UiColor::kPanel);
    set(ImGuiCol_Button, UiColor::kButton);
    set(ImGuiCol_ButtonHovered, UiColor::kButtonHover);
    set(ImGuiCol_ButtonActive, UiColor::kButtonActive);
    set(ImGuiCol_ScrollbarBg, UiColor::kPanel);
    set(ImGuiCol_ScrollbarGrab, UiColor::kScrollbar);
    set(ImGuiCol_ScrollbarGrabHovered, UiColor::kButtonHover);
    set(ImGuiCol_ScrollbarGrabActive, UiColor::kButtonActive);
    set(ImGuiCol_CheckMark, UiColor::kAccent);
}

void ImGuiBackend::UploadFontAtlas() {
    unsigned char* pixels = nullptr;
    int width = 0;
    int height = 0;
    ImGuiIO& io = ImGui::GetIO();
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);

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

    io.Fonts->SetTexID((ImTextureID)texture.Raw());
    io.Fonts->ClearTexData();
    font_texture_ = std::move(texture);
}

void ImGuiBackend::Shutdown() {
    if (!initialized_) return;
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    font_texture_.SafeRelease();
    inputs_.clear();
    draw_snapshot_.reset();
    initialized_ = false;
}

UiTextMetrics ImGuiBackend::MeasureText(std::string_view text,
                                        const UiTextStyle& style,
                                        float max_width) {
    ImFont* font = ImGui::GetFont();
    if (!font) return {0, 0};
    const float size = style.size > 0 ? style.size : ImGui::GetFontSize();
    const ImVec2 result = font->CalcTextSizeA(
        size, FLT_MAX, max_width, text.data(), text.data() + text.size());
    return {result.x, result.y};
}

void ImGuiBackend::GetDisplaySize(float& width, float& height) const {
    const ImVec2 size = ImGui::GetIO().DisplaySize;
    width = size.x;
    height = size.y;
}

void ImGuiBackend::BeginFrame(const UiFrameInfo& /*info*/) {
    ImGui_ImplGlfw_NewFrame();
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize.x /= display_scale_;
    io.DisplaySize.y /= display_scale_;
    io.DisplayFramebufferScale.x *= display_scale_;
    io.DisplayFramebufferScale.y *= display_scale_;
    ImGui::NewFrame();
    // The font metrics are only valid once a frame is active.
    metrics_.line_height = ImGui::GetTextLineHeight();
    metrics_.font_size = ImGui::GetFontSize();
    metrics_.title_bar_height = ImGui::GetFrameHeight();
    metrics_.scrollbar_width = ImGui::GetStyle().ScrollbarSize;
}

void ImGuiBackend::DrawTree(
    const UiNode& root, const UiTheme& theme,
    std::unordered_map<UiId, UiWindowState>* window_states) {
    for (const auto& child : root.children) {
        if (!child || !child->visible) continue;
        if (child->type == UiNodeType::kWindow) {
            DrawWindow(*child, theme, window_states);
        } else {
            DrawNode(*child, theme, ImVec2(0, 0));
        }
    }
}

void ImGuiBackend::DrawWindow(
    const UiNode& node, const UiTheme& theme,
    std::unordered_map<UiId, UiWindowState>* window_states) {
    const ImVec2 pos(node.rect.x, node.rect.y);
    const ImVec2 size(node.rect.w, node.rect.h);
    ImGui::SetNextWindowPos(pos, ImGuiCond_Always);
    ImGui::SetNextWindowSize(size, ImGuiCond_Always);

    ImGuiWindowFlags flags = ImGuiWindowFlags_NoCollapse |
                             ImGuiWindowFlags_NoSavedSettings |
                             ImGuiWindowFlags_NoScrollbar |
                             ImGuiWindowFlags_NoScrollWithMouse;
    if (!node.show_title_bar) {
        flags |= ImGuiWindowFlags_NoTitleBar;
        flags |= ImGuiWindowFlags_NoBackground;
    }
    if (!node.resizable) flags |= ImGuiWindowFlags_NoResize;
    if (!node.movable) flags |= ImGuiWindowFlags_NoMove;

    const float window_padding = node.padding >= 0.0f ? node.padding : theme.padding;
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding,
                        ImVec2(window_padding, window_padding));
    ImGui::Begin(node.title.c_str(), nullptr, flags);

    const ImVec2 actual_pos = ImGui::GetWindowPos();
    const ImVec2 actual_size = ImGui::GetWindowSize();
    if (window_states) {
        UiWindowState& state = (*window_states)[node.id];
        state.rect = UiRect{actual_pos.x, actual_pos.y, actual_size.x, actual_size.y};
        state.initialized = true;
    }

    if (!node.show_title_bar) {
        ImGui::GetWindowDrawList()->AddRectFilled(
            actual_pos, ImVec2(actual_pos.x + actual_size.x, actual_pos.y + actual_size.y),
            ToU32(theme.Get(UiColor::kPanel)), 4.0f);
    }

    const ImVec2 offset(actual_pos.x - node.rect.x, actual_pos.y - node.rect.y);
    for (const auto& child : node.children) {
        if (child && child->visible) {
            DrawNode(*child, theme, offset);
        }
    }

    ImGui::End();
    ImGui::PopStyleVar();
}

void ImGuiBackend::DrawNode(const UiNode& node, const UiTheme& theme,
                            const ImVec2& offset) {
    const ImVec2 min = Shift(Min(node.rect), offset);
    const ImVec2 max = Shift(Max(node.rect), offset);
    const ImVec2 clip_min = Shift(Min(node.clip), offset);
    const ImVec2 clip_max = Shift(Max(node.clip), offset);
    ImDrawList* draw_list = ImGui::GetWindowDrawList();

    auto push_clip = [&] {
        draw_list->PushClipRect(clip_min, clip_max, true);
    };
    auto pop_clip = [&] {
        draw_list->PopClipRect();
    };

    switch (node.type) {
    case UiNodeType::kColumn:
    case UiNodeType::kRow:
        for (const auto& child : node.children) {
            if (child && child->visible) DrawNode(*child, theme, offset);
        }
        break;

    case UiNodeType::kText: {
        if (node.text.empty()) break;
        ImFont* font = ImGui::GetFont();
        const float font_size = theme.font_size;
        const ImVec2 text_size = font->CalcTextSizeA(
            font_size, FLT_MAX, 0.0f, node.text.c_str(),
            node.text.c_str() + node.text.size());
        const float text_y = min.y + (node.rect.h - text_size.y) * 0.5f;
        push_clip();
        draw_list->AddText(font, font_size, ImVec2(min.x, text_y),
                           ToU32(theme.Get(node.color)),
                           node.text.c_str(), node.text.c_str() + node.text.size());
        pop_clip();
        break;
    }

    case UiNodeType::kTextInput: {
        if (!node.text_value) break;
        InputState& state = inputs_[node.id];
        if (state.buffer.empty()) state.buffer.assign(4096, '\0');

        if (!state.active && *node.text_value != state.last_value) {
            const size_t copy_len = std::min(state.buffer.size() - 1,
                                             node.text_value->size());
            std::memcpy(state.buffer.data(), node.text_value->data(), copy_len);
            state.buffer[copy_len] = '\0';
            state.last_value = *node.text_value;
        } else if (state.buffer[0] == '\0' && !node.text_value->empty()) {
            const size_t copy_len = std::min(state.buffer.size() - 1,
                                             node.text_value->size());
            std::memcpy(state.buffer.data(), node.text_value->data(), copy_len);
            state.buffer[copy_len] = '\0';
            state.last_value = *node.text_value;
        }

        ImGui::SetCursorScreenPos(min);
        ImGui::SetNextItemWidth(std::max(1.0f, node.rect.w));
        ImGui::PushID(reinterpret_cast<const void*>(
            static_cast<uintptr_t>(node.id)));
        ImGui::PushStyleVar(
            ImGuiStyleVar_FramePadding,
            ImVec2(theme.padding,
                   std::max(2.0f, (node.rect.h - metrics_.line_height) * 0.5f)));

        InputCallbackContext callback_context{&node};
        const bool submitted = ImGui::InputText(
            "##input", state.buffer.data(), state.buffer.size(),
            ImGuiInputTextFlags_EnterReturnsTrue |
                ImGuiInputTextFlags_CallbackHistory |
                ImGuiInputTextFlags_CallbackCompletion,
            &MacroMCUiInputTextCallback, &callback_context);
        state.active = ImGui::IsItemActive();

        const std::string current(state.buffer.data());
        if (current != *node.text_value) {
            *node.text_value = current;
            state.last_value = current;
            if (node.on_change) node.on_change();
        }
        if (submitted) {
            if (node.on_submit) node.on_submit();
            // The submit handler may clear/replace the text; keep focus.
            if (*node.text_value != std::string(state.buffer.data())) {
                const size_t copy_len = std::min(state.buffer.size() - 1,
                                                 node.text_value->size());
                std::memcpy(state.buffer.data(), node.text_value->data(), copy_len);
                state.buffer[copy_len] = '\0';
                state.last_value = *node.text_value;
            }
            ImGui::SetKeyboardFocusHere(-1);
        }

        ImGui::PopStyleVar();
        ImGui::PopID();
        break;
    }

    case UiNodeType::kButton: {
        ImGui::SetCursorScreenPos(min);
        ImGui::PushID(reinterpret_cast<const void*>(
            static_cast<uintptr_t>(node.id)));
        const bool clicked = ImGui::InvisibleButton(
            "##button", ImVec2(std::max(1.0f, node.rect.w),
                               std::max(1.0f, node.rect.h)));
        const bool hovered = ImGui::IsItemHovered();
        const bool held = ImGui::IsItemActive();
        ImGui::PopID();

        const UiColor bg = held ? UiColor::kButtonActive
                                : (hovered ? UiColor::kButtonHover : UiColor::kButton);
        draw_list->AddRectFilled(min, max, ToU32(theme.Get(bg)), 3.0f);
        draw_list->AddRect(min, max, ToU32(theme.Get(UiColor::kBorder)), 3.0f);

        if (!node.text.empty()) {
            ImFont* font = ImGui::GetFont();
            const float font_size = theme.font_size;
            const ImVec2 text_size = font->CalcTextSizeA(
                font_size, FLT_MAX, 0.0f, node.text.c_str(),
                node.text.c_str() + node.text.size());
            draw_list->AddText(
                font, font_size,
                ImVec2(min.x + (node.rect.w - text_size.x) * 0.5f,
                       min.y + (node.rect.h - text_size.y) * 0.5f),
                ToU32(theme.Get(UiColor::kText)), node.text.c_str(),
                node.text.c_str() + node.text.size());
        }
        if (clicked && node.on_click) node.on_click();
        break;
    }

    case UiNodeType::kCheckbox: {
        ImGui::SetCursorScreenPos(min);
        ImGui::PushID(reinterpret_cast<const void*>(
            static_cast<uintptr_t>(node.id)));
        const bool clicked = ImGui::InvisibleButton(
            "##checkbox", ImVec2(std::max(1.0f, node.rect.w),
                                 std::max(1.0f, node.rect.h)));
        const bool hovered = ImGui::IsItemHovered();
        ImGui::PopID();

        const float box = std::min(node.rect.h, theme.row_height) * 0.7f;
        const ImVec2 box_min(min.x, min.y + (node.rect.h - box) * 0.5f);
        const ImVec2 box_max(box_min.x + box, box_min.y + box);
        draw_list->AddRectFilled(box_min, box_max,
                                 ToU32(theme.Get(UiColor::kInput)), 2.0f);
        draw_list->AddRect(box_min, box_max,
                           hovered ? ToU32(theme.Get(UiColor::kAccent))
                                   : ToU32(theme.Get(UiColor::kBorder)),
                           2.0f);
        const bool checked = node.bool_value && *node.bool_value;
        if (checked) {
            draw_list->AddRectFilled(
                ImVec2(box_min.x + 3.0f, box_min.y + 3.0f),
                ImVec2(box_max.x - 3.0f, box_max.y - 3.0f),
                ToU32(theme.Get(UiColor::kAccent)), 1.0f);
        }
        if (!node.text.empty()) {
            ImFont* font = ImGui::GetFont();
            const float font_size = theme.font_size;
            const ImVec2 text_size = font->CalcTextSizeA(
                font_size, FLT_MAX, 0.0f, node.text.c_str(),
                node.text.c_str() + node.text.size());
            draw_list->AddText(
                font, font_size,
                ImVec2(box_max.x + theme.gap,
                       min.y + (node.rect.h - text_size.y) * 0.5f),
                ToU32(theme.Get(UiColor::kText)), node.text.c_str(),
                node.text.c_str() + node.text.size());
        }
        if (clicked) {
            if (node.bool_value) *node.bool_value = !*node.bool_value;
            if (node.on_change) node.on_change();
        }
        break;
    }

    case UiNodeType::kSeparator:
        draw_list->AddLine(ImVec2(min.x, min.y), ImVec2(max.x, min.y),
                           ToU32(theme.Get(UiColor::kBorder)));
        break;

    case UiNodeType::kSpacer:
        break;

    case UiNodeType::kScrollArea: {
        push_clip();
        for (const auto& child : node.children) {
            if (child && child->visible) DrawNode(*child, theme, offset);
        }
        pop_clip();

        const float row_h = node.row_height > 0.0f ? node.row_height : theme.row_height;
        const int visible = row_h > 0.0f
                                ? static_cast<int>(node.content.h / row_h)
                                : 0;
        if (node.item_count > visible && node.scroll_offset) {
            const float track_h = node.rect.h;
            const float content_h = static_cast<float>(node.item_count) * row_h;
            const float thumb_h = std::max(
                20.0f, track_h * (static_cast<float>(visible) * row_h) /
                           std::max(1.0f, content_h));
            const int max_offset = std::max(1, node.item_count - visible);
            const float t = static_cast<float>(*node.scroll_offset) /
                            static_cast<float>(max_offset);
            const float thumb_y = node.rect.y + t * (track_h - thumb_h);
            const float x = node.rect.Right() - theme.scrollbar_width;
            draw_list->AddRectFilled(
                ImVec2(x, node.rect.y),
                ImVec2(node.rect.Right(), node.rect.Bottom()),
                ToU32(theme.Get(UiColor::kPanel)), 2.0f);
            draw_list->AddRectFilled(
                ImVec2(x + 2.0f, thumb_y),
                ImVec2(node.rect.Right() - 2.0f, thumb_y + thumb_h),
                ToU32(theme.Get(UiColor::kScrollbar)), 2.0f);
        }

        if (node.on_scroll &&
            ImGui::IsMouseHoveringRect(min, max) &&
            ImGui::IsWindowHovered(
                ImGuiHoveredFlags_AllowWhenBlockedByActiveItem |
                ImGuiHoveredFlags_ChildWindows)) {
            const float wheel = ImGui::GetIO().MouseWheel;
            if (wheel != 0.0f) {
                node.on_scroll(static_cast<int>(std::lround(-wheel * 3.0f)));
            }
        }
        break;
    }

    case UiNodeType::kWindow:
    case UiNodeType::kRoot:
        break;
    }
}

void ImGuiBackend::EndFrame() {
    ImGui::Render();
    auto snapshot = std::make_shared<UiDrawSnapshot>();
    if (const ImDrawData* data = ImGui::GetDrawData()) {
        snapshot->display_size = data->DisplaySize;
        snapshot->framebuffer_scale = data->FramebufferScale;
        snapshot->vertices.reserve(data->TotalVtxCount);
        snapshot->indices.reserve(data->TotalIdxCount);
        snapshot->commands.reserve(data->TotalIdxCount / 3);
        for (int i = 0; i < data->CmdListsCount; ++i) {
            const ImDrawList* list = data->CmdLists[i];
            snapshot->vertices.insert(snapshot->vertices.end(),
                list->VtxBuffer.Data, list->VtxBuffer.Data + list->VtxBuffer.Size);
            snapshot->indices.insert(snapshot->indices.end(),
                list->IdxBuffer.Data, list->IdxBuffer.Data + list->IdxBuffer.Size);
            const size_t first_command = snapshot->commands.size();
            for (int j = 0; j < list->CmdBuffer.Size; ++j) {
                snapshot->commands.push_back(list->CmdBuffer[j]);
                snapshot->commands.back().UserCallbackDataOffset = 0;
            }
            if (snapshot->commands.size() > first_command) {
                snapshot->commands.back().UserCallbackDataOffset = list->VtxBuffer.Size;
            }
        }
        if (!logged_first_draw_ && data->TotalVtxCount > 0) {
            MI_INFO("UI draw: {} vertices, {} indices, {} draw lists",
                    data->TotalVtxCount, data->TotalIdxCount, data->CmdListsCount);
            logged_first_draw_ = true;
        }
    }
    std::lock_guard lock(draw_snapshot_mutex_);
    draw_snapshot_ = std::move(snapshot);
}

void ImGuiBackend::RenderTo(mi::RenderGraphBuilder& builder,
                            mi::RDGTexture* backbuffer) {
    std::shared_ptr<const UiDrawSnapshot> snapshot;
    {
        std::lock_guard lock(draw_snapshot_mutex_);
        snapshot = draw_snapshot_;
    }
    RenderImGuiOverlay(builder, backbuffer, std::move(snapshot));
}

bool ImGuiBackend::IsKeyPressed(UiKey key) const {
    switch (key) {
    case UiKey::kUp: return ImGui::IsKeyPressed(ImGuiKey_UpArrow);
    case UiKey::kDown: return ImGui::IsKeyPressed(ImGuiKey_DownArrow);
    case UiKey::kTab: return ImGui::IsKeyPressed(ImGuiKey_Tab);
    case UiKey::kPageUp: return ImGui::IsKeyPressed(ImGuiKey_PageUp);
    case UiKey::kPageDown: return ImGui::IsKeyPressed(ImGuiKey_PageDown);
    case UiKey::kEnter: return ImGui::IsKeyPressed(ImGuiKey_Enter);
    case UiKey::kEscape: return ImGui::IsKeyPressed(ImGuiKey_Escape);
    case UiKey::kToggleConsole: return ImGui::IsKeyPressed(ImGuiKey_GraveAccent);
    }
    return false;
}

bool ImGuiBackend::WantCaptureMouse() const {
    return ImGui::GetIO().WantCaptureMouse;
}

bool ImGuiBackend::WantCaptureKeyboard() const {
    return ImGui::GetIO().WantCaptureKeyboard;
}

bool ImGuiBackend::WantTextInput() const {
    return ImGui::GetIO().WantTextInput;
}

std::unique_ptr<IUiBackend> CreateImGuiBackend() {
    return std::make_unique<ImGuiBackend>();
}

} // namespace macromc::ui
