/*
 * Created: 2026/11/27
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_UI_IMGUI_RENDERER_H
#define MACROMC_UI_IMGUI_RENDERER_H

// Private to the ui module: the one place that knows both ImGui and the RHI.

#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#include <imgui.h>

#include "core/refcounted.h"
#include "rhi/rhi_texture.h"
#include "ui/image.h"

namespace mi {
class RenderGraphBuilder;
class RDGTexture;
} // namespace mi

namespace macromc::ui {

// Draws ImGui frames over the backbuffer through the render graph, and keeps
// the textures of the UiImage blocks.
//
// Threading: Submit() and AcquireTexture() run on the UI thread, RenderTo()
// on the render thread of the frame that was submitted last. A submitted frame
// owns its vertex data, the pixels of its uploads and the textures its draw
// commands name, so the render thread never reads memory that the UI thread
// is writing.
class ImGuiRenderer {
public:
    ImGuiRenderer();
    ~ImGuiRenderer();

    // Copies the font atlas into a texture. Runs on the thread that owns the
    // graphics command queue; waits for the GPU.
    bool UploadFontAtlas(ImFontAtlas* atlas);
    // The texture of `image`, or 0 until its pixels were uploaded at the
    // current size. Queues an upload when the pixels are newer than the
    // texture. Must be called for an image every frame that draws it.
    ImTextureID AcquireTexture(const UiImage& image);
    // Copies the draw data and the pixels of the queued uploads.
    void Submit(const ImDrawData* draw_data);
    void RenderTo(mi::RenderGraphBuilder& builder, mi::RDGTexture* backbuffer);
    // Drops every texture. No frame may be in flight.
    void Reset();

private:
    struct TextureEntry {
        int width = 0;
        int height = 0;
        // Revision of the pixels the texture holds.
        uint64_t uploaded_revision = 0;
        // Frame counter value of the last AcquireTexture() that named it.
        uint64_t last_wanted = 0;
        mi::TRef<mi::RHITexture> texture;
    };
    struct Upload {
        uint64_t image_id = 0;
        uint64_t revision = 0;
        int width = 0;
        int height = 0;
        std::shared_ptr<const std::vector<uint32_t>> pixels;
    };
    // Offsets are absolute, counted over all draw lists of the frame.
    struct DrawCommand {
        ImDrawCmd cmd;
        int vertex_offset = 0;
        int index_offset = 0;
    };
    struct Frame {
        std::vector<ImDrawVert> vertices;
        std::vector<ImDrawIdx> indices;
        std::vector<DrawCommand> commands;
        ImVec2 display_size {};
        ImVec2 framebuffer_scale {1.0f, 1.0f};
        std::vector<Upload> uploads;
        // Textures the commands name, in order of first use.
        std::vector<std::shared_ptr<TextureEntry>> textures;
    };

    // Render thread. Makes the entry of an upload hold a texture of its size.
    std::shared_ptr<TextureEntry> EntryFor(const Upload& upload);

    std::mutex mutex_;
    std::unordered_map<uint64_t, std::shared_ptr<TextureEntry>> textures_;
    std::shared_ptr<const Frame> frame_;
    mi::TRef<mi::RHITexture> font_texture_;

    // UI thread only.
    std::vector<std::pair<const UiImage*, uint64_t>> pending_uploads_;
    std::vector<std::shared_ptr<TextureEntry>> wanted_;
    uint64_t frame_counter_ = 0;
};

} // namespace macromc::ui

#endif // MACROMC_UI_IMGUI_RENDERER_H
