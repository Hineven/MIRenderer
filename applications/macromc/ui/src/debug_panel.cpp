/*
 * Created: 2026/11/23
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "ui/debug_panel.h"

#include <algorithm>
#include <format>
#include <utility>
#include <vector>

#include "ui/ui_builder.h"
#include "ui/ui_host.h"

namespace macromc::ui {

namespace {

// Layout for rows inside the scroll area: each scroll-area child already gets
// exactly one row_height slot, so rows must not add extra padding on top.
UiLayoutOptions ScrollRowLayout() {
    UiLayoutOptions layout;
    layout.padding = 0.0f;
    return layout;
}

std::string FormatVec3(const glm::dvec3& v) {
    return std::format("({:.2f}, {:.2f}, {:.2f})", v.x, v.y, v.z);
}

} // namespace

void DebugPanel::SetProvider(Provider provider) {
    provider_ = std::move(provider);
    Invalidate();
}

void DebugPanel::Tick() {
    if (!provider_) return;
    snapshot_ = provider_();
    // Live counters: rebuild the small tree every frame.
    Invalidate();
}

void DebugPanel::SaveBookmark() {
    if (on_save_bookmark) on_save_bookmark(bookmark_name_);
    bookmark_name_.clear();
    Invalidate();
}

void DebugPanel::BuildBookmarkRow(UiBuilder& builder, size_t index,
                                  const std::string& name) {
    builder.PushId(std::to_string(index));
    builder.Row([&] {
        builder.Text(name.empty() ? "(unnamed)" : name);
        builder.Button("apply", "Apply", [this, index] {
            if (on_apply_bookmark) on_apply_bookmark(index);
        });
        builder.Button("update", "Update", [this, index] {
            if (on_update_bookmark) on_update_bookmark(index);
        });
        builder.Button("delete", "Delete", [this, index] {
            if (on_delete_bookmark) on_delete_bookmark(index);
        });
    }, ScrollRowLayout());
    builder.PopId();
}

void DebugPanel::Build(UiBuilder& builder) {
    UiHost* host = GetHost();
    if (!host) return;
    const UiTheme& theme = host->Theme();

    // Each scroll-area child occupies exactly one row_height slot, so the
    // body is a flat list of row emitters; item_count then always matches the
    // built children.
    using RowFn = std::function<void(UiBuilder&)>;
    std::vector<RowFn> rows;
    rows.reserve(32);

    const auto text_row = [&rows](std::string text, UiColor color = UiColor::kText) {
        rows.push_back([text = std::move(text), color](UiBuilder& b) {
            b.Text(text, color);
        });
    };

    // --- Frame ---------------------------------------------------------------
    rows.push_back([](UiBuilder& b) { b.Separator(); });
    text_row("Frame", UiColor::kAccent);
    const DebugFrameTiming& frame = snapshot_.frame;
    text_row(std::format("fps {:.1f}  frame {:.2f} ms", frame.fps, frame.frame_ms));
    text_row(std::format("render thread {:.2f} ms  gpu {:.2f} ms",
                         frame.work_ms, frame.gpu_ms));
    text_row(std::format("wait rhi {:.2f} ms  wait gpu {:.2f} ms",
                         frame.submit_wait_ms, frame.gpu_wait_ms));

    // --- Camera -----------------------------------------------------------
    const DebugCameraSnapshot& cam = snapshot_.camera;
    text_row("Camera", UiColor::kAccent);
    text_row(std::format("pos {}", FormatVec3(cam.position)));
    text_row(std::format("yaw {:.1f}  pitch {:.1f}",
                         cam.yaw_degrees, cam.pitch_degrees));
    text_row(std::format("fov {:.1f}", cam.fov_y_degrees));
    text_row(std::format("near {:.3f}  far {:.1f}",
                         cam.near_plane, cam.far_plane));

    rows.push_back([this](UiBuilder& b) {
        b.Row([&] {
            UiTextInputOptions input;
            input.width = UiSize::Fill();
            input.hint = "bookmark name";
            input.on_submit = [this] { SaveBookmark(); };
            b.TextInput("bookmark_name", &bookmark_name_, input);
            b.Button("save", "Save", [this] { SaveBookmark(); });
        }, ScrollRowLayout());
    });

    if (snapshot_.bookmark_names.empty()) {
        text_row("(no bookmarks)", UiColor::kDim);
    }
    for (size_t i = 0; i < snapshot_.bookmark_names.size(); ++i) {
        rows.push_back([this, i, name = snapshot_.bookmark_names[i]](UiBuilder& b) {
            BuildBookmarkRow(b, i, name);
        });
    }

    // --- Render controls ----------------------------------------------------
    rows.push_back([](UiBuilder& b) { b.Separator(); });
    text_row("Render Controls", UiColor::kAccent);
    rows.push_back([this](UiBuilder& b) {
        b.Row([&] {
            b.Button("suspend", snapshot_.render_suspended ? "Resume" : "Suspend",
                     [this] {
                         if (on_toggle_suspend) on_toggle_suspend();
                     });
            b.Button("step1", "Step 1", [this] {
                if (on_step) on_step(1);
            });
            b.Button("step10", "Step 10", [this] {
                if (on_step) on_step(10);
            });
        }, ScrollRowLayout());
    });
    rows.push_back([this](UiBuilder& b) {
        b.Row([&] {
            b.Button("reload", "Reload Shaders", [this] {
                if (on_reload_shaders) on_reload_shaders();
            });
            b.Button("dump", "Dump Diagnostics", [this] {
                if (on_dump_diagnostics) on_dump_diagnostics();
            });
        }, ScrollRowLayout());
    });

    // --- Streaming / gameplay ------------------------------------------------
    rows.push_back([](UiBuilder& b) { b.Separator(); });
    text_row("Streaming / Gameplay", UiColor::kAccent);
    const DebugStreamingSnapshot& stream = snapshot_.streaming;
    text_row(std::format("registry {}  envelope {}",
                         stream.registry_chunks, stream.envelope_chunks));
    text_row(std::format("pending uploads {}", stream.pending_uploads));
    text_row(std::format("meshes in flight {}", stream.meshes_in_flight));
    text_row(std::format("LFC jobs {}  cache {}",
                         stream.lfc_generation_jobs, stream.lfc_cached_nodes));

    // --- Renderer / LFC -------------------------------------------------------
    rows.push_back([](UiBuilder& b) { b.Separator(); });
    text_row("Renderer / LFC", UiColor::kAccent);
    const DebugRenderSnapshot& render = snapshot_.render;
    text_row(std::format("nodes reg {} host {} res {} upl {}",
                         render.registered_nodes, render.host_nodes,
                         render.resident_nodes, render.uploading_nodes));
    text_row(std::format("pending requests {}", render.pending_requests));
    text_row(std::format("raster {}  rt {}", render.raster_nodes, render.rt_nodes));
    text_row(std::format("fallback raster {}  rt {}",
                         render.raster_fallback_nodes, render.rt_fallback_nodes));
    text_row(std::format("rt revision {}", render.rt_revision));

    UiWindowOptions window;
    window.rect = UiRect{40.0f, 40.0f, 500.0f, 640.0f};
    window.resizable = true;
    window.layout.gap = theme.gap;

    builder.Window("debug", "Debug", window, [&] {
        UiScrollOptions scroll;
        scroll.scroll_offset = &scroll_offset_;
        scroll.item_count = static_cast<int>(rows.size());
        scroll.row_height = theme.row_height;
        scroll.height = UiSize::Fill();
        scroll.on_scroll = [this](int delta) {
            scroll_offset_ = std::max(0, scroll_offset_ + delta);
            Invalidate();
        };
        builder.ScrollArea("body", scroll, [&] {
            for (const auto& row : rows) row(builder);
        });
    });
}

} // namespace macromc::ui
