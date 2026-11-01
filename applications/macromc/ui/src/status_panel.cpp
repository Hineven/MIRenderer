/*
 * Created: 2026/10/31
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "ui/status_panel.h"

#include <format>
#include <utility>

#include "ui/ui_builder.h"
#include "ui/ui_host.h"

namespace macromc::ui {

void StatusPanel::SetProvider(Provider provider) {
    provider_ = std::move(provider);
    Invalidate();
}

void StatusPanel::Tick() {
    if (!provider_) return;
    const UiStatus status = provider_();
    std::string text = std::format(
        "FPS {:.1f} ({:.2f} ms)  frame {}  tick {}  chunks {}  upload {}  mesh {}",
        status.fps, status.frame_ms, status.frame_index, status.tick_index,
        status.chunks, status.uploads_pending, status.meshes_in_flight);
    if (text != text_) {
        text_ = std::move(text);
        Invalidate();
    }
}

void StatusPanel::Build(UiBuilder& builder) {
    UiHost* host = GetHost();
    if (!host) return;

    UiWindowOptions window;
    window.rect = UiRect{8.0f, 8.0f, 760.0f, 28.0f};
    window.show_title_bar = false;
    window.resizable = false;
    window.movable = false;
    window.layout.padding = 4.0f;

    builder.Window("status", "Status", window, [&] {
        builder.Text(text_, UiColor::kDim);
    });
}

} // namespace macromc::ui
