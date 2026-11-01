/*
 * Created: 2026/10/31
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "ui/ui_host.h"

#include <algorithm>
#include <string>
#include <utility>

#include "core/infra.h"
#include "ui/console_panel.h"
#include "ui/ui_backend.h"
#include "ui/ui_builder.h"
#include "ui_layout.h"
#include "ui/ui_panel.h"

namespace macromc::ui {

namespace {

UiLogLevel ToUiLogLevel(mi::MIInfraLogType type) {
    switch (type) {
    case mi::MIInfraLogType::kWarning:
        return UiLogLevel::kWarning;
    case mi::MIInfraLogType::kError:
        return UiLogLevel::kError;
    default:
        return UiLogLevel::kInfo;
    }
}

} // namespace

UiHost::UiHost() = default;

UiHost::~UiHost() {
    Shutdown();
}

bool UiHost::Initialize(GLFWwindow* window, const UiConfig& config) {
    return Initialize(window, CreateImGuiBackend(), config);
}

bool UiHost::Initialize(GLFWwindow* window, std::unique_ptr<IUiBackend> backend,
                        const UiConfig& config) {
    Shutdown();
    if (!backend) return false;

    config_ = config;

    // Placeholder metrics until the backend reports the real ones below.
    theme_ = UiTheme{};
    theme_.font_size = 13.0f;
    theme_.row_height = 18.0f;
    theme_.padding = 6.0f;

    backend_ = std::move(backend);
    if (!backend_->Initialize(window, theme_, UiBackendConfig{})) {
        backend_.reset();
        return false;
    }

    const UiBackendMetrics metrics = backend_->GetMetrics();
    if (metrics.font_size > 0.0f) theme_.font_size = metrics.font_size;
    if (metrics.line_height > 0.0f)
        theme_.row_height = std::max(theme_.row_height, metrics.line_height + 4.0f);
    if (metrics.scrollbar_width > 0.0f) theme_.scrollbar_width = metrics.scrollbar_width;

    if (mi::HasInfra()) {
        mi::GetInfra().SetLogCallback(
            [this](mi::MIInfraLogType type, const std::string& message,
                   const std::string& location) {
                logs_.Push(ToUiLogLevel(type), message, location);
            });
    }

    initialized_ = true;

    backend_->GetDisplaySize(display_width_, display_height_);
    MI_INFO("UI initialized");
    return true;
}

void UiHost::Shutdown() {
    if (!initialized_ && !backend_ && panels_.empty()) return;
    if (mi::HasInfra()) {
        mi::GetInfra().SetLogCallback({});
    }
    if (backend_) {
        backend_->Shutdown();
        backend_.reset();
    }
    panels_.clear();
    windows_.clear();
    initialized_ = false;
}

void UiHost::BeginFrame(float delta_seconds) {
    if (!initialized_) return;
    UiFrameInfo info;
    info.display_width = display_width_;
    info.display_height = display_height_;
    info.delta_seconds = delta_seconds;
    backend_->BeginFrame(info);
    backend_->GetDisplaySize(display_width_, display_height_);

    // Font metrics are only meaningful after the backend has started a frame.
    const UiBackendMetrics metrics = backend_->GetMetrics();
    const float previous_font_size = theme_.font_size;
    if (metrics.font_size > 0.0f) theme_.font_size = metrics.font_size;
    if (metrics.line_height > 0.0f)
        theme_.row_height = std::max(theme_.row_height, metrics.line_height + 4.0f);
    if (metrics.scrollbar_width > 0.0f) theme_.scrollbar_width = metrics.scrollbar_width;
    if (theme_.font_size != previous_font_size) {
        for (auto& panel : panels_) panel->Invalidate();
    }
}

void UiHost::CheckGlobalHotkeys() {
    if (!backend_) return;
    if (backend_->IsKeyPressed(UiKey::kToggleConsole) && !backend_->WantTextInput()) {
        if (ConsolePanel* console = Console()) {
            console->SetVisible(!console->IsVisible());
        }
    }
    if (backend_->IsKeyPressed(UiKey::kEscape)) {
        if (ConsolePanel* console = Console()) {
            console->SetVisible(false);
        }
    }
}

void UiHost::TickPanels() {
    if (!initialized_) return;
    CheckGlobalHotkeys();
    for (auto& panel : panels_) {
        panel->Tick();
        if (panel->IsVisible() && panel->IsDirty()) {
            RebuildPanel(*panel);
        }
    }
}

void UiHost::RebuildPanel(UiPanel& panel) {
    UiNode root;
    root.type = UiNodeType::kRoot;
    root.rect = UiRect{0.0f, 0.0f, display_width_, display_height_};
    root.clip = root.rect;

    UiBuilder builder(root, theme_, this);
    panel.Build(builder);

    LayoutTree(root, *backend_, theme_, windows_);
    panel.root_ = std::move(root);
    panel.ClearDirty();
}

void UiHost::DrawPanels() {
    if (!initialized_) return;
    for (auto& panel : panels_) {
        if (!panel->IsVisible()) continue;
        backend_->DrawTree(panel->GetRoot(), theme_, &windows_);
    }
}

void UiHost::EndFrame() {
    if (!initialized_) return;
    backend_->EndFrame();
}

void UiHost::RenderTo(mi::RenderGraphBuilder& builder, mi::RDGTexture* backbuffer) {
    if (!initialized_) return;
    backend_->RenderTo(builder, backbuffer);
}

ConsolePanel* UiHost::Console() {
    for (auto& panel : panels_) {
        if (auto* console = dynamic_cast<ConsolePanel*>(panel.get())) {
            return console;
        }
    }
    return nullptr;
}

void UiHost::SetCommandDispatcher(CommandDispatcher dispatcher) {
    dispatcher_ = std::move(dispatcher);
}

mi::CommandExecuteResult UiHost::ExecuteCommand(std::string_view line) {
    logs_.Push(UiLogLevel::kCommand, "> " + std::string(line));

    mi::CommandExecuteResult result;
    if (dispatcher_) {
        result = dispatcher_(line);
    } else {
        auto match = mi::CommandRegistry::Get().Match(line);
        if (!match.has_value()) {
            result = {false, "Unknown command: " + std::string(line), {}};
        } else if (match->kind == mi::CommandMatchKind::kFull && match->command) {
            result = match->command->Execute(match.value());
        } else if (match->kind == mi::CommandMatchKind::kPartial && match->command) {
            result = {false,
                      "Ambiguous command: " + std::string(line) +
                          "\nDid you mean:\n " + match->command->ToString(),
                      {}};
        } else if (match->kind == mi::CommandMatchKind::kBadMatch && match->command) {
            result = {false,
                      "Bad arguments: " + std::string(line) +
                          "\nUsage:\n " + match->command->ToString(),
                      {}};
        } else {
            result = {false, "Unknown command: " + std::string(line), {}};
        }
    }

    if (!result.ok) {
        logs_.Push(UiLogLevel::kError,
                   result.message.empty() ? "Command failed" : result.message);
    } else if (!result.message.empty()) {
        logs_.Push(UiLogLevel::kInfo, result.message);
    }
    return result;
}

bool UiHost::WantCaptureMouse() const {
    return backend_ && backend_->WantCaptureMouse();
}

bool UiHost::WantCaptureKeyboard() const {
    return backend_ && backend_->WantCaptureKeyboard();
}

UiWindowState* UiHost::GetWindowState(UiId id, const UiRect& default_rect) {
    auto it = windows_.find(id);
    if (it == windows_.end()) {
        UiWindowState state;
        state.rect = default_rect;
        state.initialized = true;
        it = windows_.emplace(id, state).first;
    } else if (!it->second.initialized) {
        it->second.rect = default_rect;
        it->second.initialized = true;
    }
    return &it->second;
}

} // namespace macromc::ui
