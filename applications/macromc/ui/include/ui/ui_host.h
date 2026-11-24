/*
 * Created: 2026/10/31
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_UI_HOST_H
#define MACROMC_UI_HOST_H

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/util/command_line.h"
#include "ui/log_buffer.h"
#include "ui/ui_types.h"

struct GLFWwindow;

namespace mi {
class RenderGraphBuilder;
class RDGTexture;
}

namespace macromc::ui {

class IUiBackend;
class UiPanel;
class UiBuilder;
class ConsolePanel;

struct UiStatus {
    float fps = 0;
    float frame_ms = 0;
    uint64_t frame_index = 0;
    uint64_t tick_index = 0;
    uint32_t chunks = 0;
    uint32_t uploads_pending = 0;
    uint32_t meshes_in_flight = 0;
};

struct UiConfig {
    bool show_console = true;
    size_t log_capacity = 4096;
    float display_scale = 1.0f;
};

class UiHost {
public:
    using CommandDispatcher =
        std::function<mi::CommandExecuteResult(std::string_view)>;

    UiHost();
    ~UiHost();

    UiHost(const UiHost&) = delete;
    UiHost& operator=(const UiHost&) = delete;

    // Creates the default (ImGui) backend.
    bool Initialize(GLFWwindow* window, const UiConfig& config = {});
    // Test/alternate-backend entry point.
    bool Initialize(GLFWwindow* window, std::unique_ptr<IUiBackend> backend,
                    const UiConfig& config = {});
    void Shutdown();
    bool IsInitialized() const { return initialized_; }

    void BeginFrame(float delta_seconds);
    void TickPanels();
    void DrawPanels();
    void EndFrame();
    void RenderTo(mi::RenderGraphBuilder& builder, mi::RDGTexture* backbuffer);

    template <class T, class... Args>
    T* AddPanel(Args&&... args) {
        auto panel = std::make_unique<T>(std::forward<Args>(args)...);
        panel->host_ = this;
        T* raw = panel.get();
        panels_.push_back(std::move(panel));
        return raw;
    }

    ConsolePanel* Console();
    LogBuffer& Logs() { return logs_; }
    const LogBuffer& Logs() const { return logs_; }

    void SetCommandDispatcher(CommandDispatcher dispatcher);
    mi::CommandExecuteResult ExecuteCommand(std::string_view line);

    bool WantCaptureMouse() const;
    bool WantCaptureKeyboard() const;

    UiTheme& Theme() { return theme_; }
    const UiTheme& Theme() const { return theme_; }
    IUiBackend* Backend() { return backend_.get(); }

    UiWindowState* GetWindowState(UiId id, const UiRect& default_rect);
    float GetDisplayWidth() const { return display_width_; }
    float GetDisplayHeight() const { return display_height_; }

private:
    void RebuildPanel(UiPanel& panel);

    std::unique_ptr<IUiBackend> backend_;
    std::vector<std::unique_ptr<UiPanel>> panels_;
    std::unordered_map<UiId, UiWindowState> windows_;
    LogBuffer logs_;
    UiTheme theme_;
    UiConfig config_;
    CommandDispatcher dispatcher_;
    float display_width_ = 0;
    float display_height_ = 0;
    bool initialized_ = false;
};

} // namespace macromc::ui

#endif // MACROMC_UI_HOST_H
