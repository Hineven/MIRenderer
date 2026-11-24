/*
 * Created: 2026/10/31
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_UI_BACKEND_H
#define MACROMC_UI_BACKEND_H

#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>

#include "ui/ui_node.h"

struct GLFWwindow;

namespace mi {
class RenderGraphBuilder;
class RDGTexture;
}

namespace macromc::ui {

struct UiBackendConfig {
    std::string window_title;
    float display_scale = 1.0f;
};

struct UiFrameInfo {
    float display_width = 0;
    float display_height = 0;
    float delta_seconds = 0;
};

// Consumes a laid-out tree; layout, ids and panels live in the SDK.
class IUiBackend {
public:
    virtual ~IUiBackend() = default;

    virtual bool Initialize(GLFWwindow* window, const UiTheme& theme,
                            const UiBackendConfig& config) = 0;
    virtual void Shutdown() = 0;

    virtual UiTextMetrics MeasureText(std::string_view text,
                                      const UiTextStyle& style,
                                      float max_width) = 0;
    virtual UiBackendMetrics GetMetrics() const = 0;
    virtual void GetDisplaySize(float& width, float& height) const = 0;

    virtual void BeginFrame(const UiFrameInfo& info) = 0;
    // window_states is non-owning and updated in place on drag/resize.
    virtual void DrawTree(
        const UiNode& root, const UiTheme& theme,
        std::unordered_map<UiId, UiWindowState>* window_states) = 0;
    virtual void EndFrame() = 0;
    virtual void RenderTo(mi::RenderGraphBuilder& builder,
                          mi::RDGTexture* backbuffer) = 0;

    virtual bool IsKeyPressed(UiKey key) const = 0;
    virtual bool WantCaptureMouse() const = 0;
    virtual bool WantCaptureKeyboard() const = 0;
    virtual bool WantTextInput() const = 0;
};

// Kept out of the public API surface so applications never see ImGui types.
std::unique_ptr<IUiBackend> CreateImGuiBackend();

} // namespace macromc::ui

#endif // MACROMC_UI_BACKEND_H
