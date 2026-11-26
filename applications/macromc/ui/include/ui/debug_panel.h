/*
 * Created: 2026/11/23
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_UI_DEBUG_PANEL_H
#define MACROMC_UI_DEBUG_PANEL_H

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include <glm/glm.hpp>

#include "ui/ui_panel.h"

namespace macromc::ui {

// POD view of the camera pose. Angles are already in degrees, ready to print.
struct DebugCameraSnapshot {
    glm::dvec3 position {};
    float yaw_degrees = 0.0f;
    float pitch_degrees = 0.0f;
    float fov_y_degrees = 0.0f;
    float near_plane = 0.0f;
    float far_plane = 0.0f;
};

// Gameplay-side streaming counters: chunk registry / streamer envelope, the
// gameplay mesh pipeline, and the LFC generation service jobs + node cache.
struct DebugStreamingSnapshot {
    uint32_t registry_chunks = 0;
    uint32_t envelope_chunks = 0;
    uint32_t pending_uploads = 0;
    uint32_t meshes_in_flight = 0;
    uint32_t lfc_generation_jobs = 0;
    uint32_t lfc_cached_nodes = 0;
};

// Render-side GigaVoxel / LFC counters (values of GigaVoxelLFCStreamingStats).
struct DebugRenderSnapshot {
    uint32_t registered_nodes = 0;
    uint32_t host_nodes = 0;
    uint32_t resident_nodes = 0;
    uint32_t uploading_nodes = 0;
    uint32_t pending_requests = 0;
    uint32_t raster_nodes = 0;
    uint32_t rt_nodes = 0;
    uint32_t raster_fallback_nodes = 0;
    uint32_t rt_fallback_nodes = 0;
    uint64_t rt_revision = 0;
};

// Frame timing of the render loop (RenderFrameTiming in render_thread_context.h).
struct DebugFrameTiming {
    float fps = 0.0f;
    float frame_ms = 0.0f;
    float work_ms = 0.0f;
    float submit_wait_ms = 0.0f;
    float gpu_wait_ms = 0.0f;
    float gpu_ms = 0.0f;
};

// Everything the panel displays. The provider returns this by value; bookmark
// names ride along (in the owner's storage order) so the panel never touches
// MacroMCApp or renderer types.
struct DebugPanelSnapshot {
    DebugFrameTiming frame;
    DebugCameraSnapshot camera;
    DebugStreamingSnapshot streaming;
    DebugRenderSnapshot render;
    bool render_suspended = false;
    std::vector<std::string> bookmark_names;
};

// Debug window: camera bookmarks, render controls and streaming / LFC stats.
//
// Data flow: the provider snapshot is polled once per Tick on the UI thread
// (must be cheap and non-blocking), and every action leaves through the
// callbacks below, fired on the thread that draws the UI. Unset callbacks
// leave the matching controls inert.
class DebugPanel : public UiPanel {
public:
    using Provider = std::function<DebugPanelSnapshot()>;

    void SetProvider(Provider provider);

    // Render controls.
    std::function<void()> on_toggle_suspend;      // Suspend <-> Resume toggle
    std::function<void(uint32_t steps)> on_step;  // Render N frames while suspended
    std::function<void()> on_reload_shaders;
    std::function<void()> on_dump_diagnostics;

    // Bookmark actions. `index` refers to snapshot.bookmark_names of the
    // frame that built the clicked row; the owner maps it onto its own
    // storage. An empty name passed to on_save_bookmark lets the owner pick
    // its own naming policy.
    std::function<void(const std::string& name)> on_save_bookmark;
    std::function<void(size_t index)> on_apply_bookmark;
    std::function<void(size_t index)> on_update_bookmark;
    std::function<void(size_t index)> on_delete_bookmark;

    void Tick() override;
    void Build(UiBuilder& builder) override;

private:
    void SaveBookmark();
    void BuildBookmarkRow(UiBuilder& builder, size_t index, const std::string& name);

    Provider provider_;
    DebugPanelSnapshot snapshot_;
    std::string bookmark_name_;
    int scroll_offset_ = 0;
};

} // namespace macromc::ui

#endif // MACROMC_UI_DEBUG_PANEL_H
