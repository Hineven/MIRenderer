/*
 * Created: 2026/11/27
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_UI_DEBUG_UI_H
#define MACROMC_UI_DEBUG_UI_H

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <glm/glm.hpp>

#include "core/util/command_line.h"
#include "renderer/mi_renderer_view.h"
#include "ui/command_completion.h"
#include "ui/image.h"
#include "ui/log_buffer.h"
#include "ui/time_series.h"
#include "worldgen/macro_terrain.h"

struct GLFWwindow;
struct ImGuiContext;

namespace mi {
class RenderGraphBuilder;
class RDGTexture;
}

namespace macromc::ui {

class ImGuiRenderer;
class TerrainMap;

// =============================================================================
// Snapshots. The application builds one per UI frame; the UI only reads them
// and never reaches into MacroMCApp or the renderer.
// =============================================================================

// The camera pose. Angles are in degrees, ready to print.
struct DebugCameraSnapshot {
    glm::dvec3 position {};
    float yaw_degrees = 0.0f;
    float pitch_degrees = 0.0f;
    float fov_y_degrees = 0.0f;
    float near_plane = 0.0f;
    float far_plane = 0.0f;
};

// Frame timing of the render loop: exponential averages over the recent
// frames that rendered the scene (RenderFrameTiming in render_thread_context.h).
struct DebugFrameTiming {
    float fps = 0.0f;
    float frame_ms = 0.0f;
    float work_ms = 0.0f;
    float rhi_wait_ms = 0.0f;
    float gpu_wait_ms = 0.0f;
    float gpu_ms = 0.0f;
};

// One rendered frame of the render loop. `gpu_ms` is negative while the GPU
// time of the frame is not resolved yet, which holds for the newest samples.
struct DebugFrameSample {
    uint64_t index = 0;
    float frame_ms = 0.0f;
    float work_ms = 0.0f;
    float rhi_wait_ms = 0.0f;
    float gpu_wait_ms = 0.0f;
    float gpu_ms = -1.0f;
    float command_drain_ms = 0.0f;
    float render_callback_ms = 0.0f;
    mi::RendererViewCpuProfile renderer_cpu {};
};

// GPU time of one section of a frame's render graph.
struct DebugGpuSection {
    std::string name;
    float ms = 0.0f;
};

// Counters of the gameplay thread: chunk streaming, the mesh pipeline and the
// LFC generation service. `stream_age_ms` is UINT64_MAX until streaming
// starts.
struct DebugStreamingSnapshot {
    uint64_t tick_index = 0;
    uint64_t stream_age_ms = UINT64_MAX;
    uint32_t registry_chunks = 0;
    uint32_t envelope_chunks = 0;
    uint32_t pending_unloads = 0;
    uint32_t dirty_chunks = 0;
    uint32_t mesh_requests = 0;
    uint32_t meshes_in_flight = 0;
    uint32_t pending_uploads = 0;
    uint32_t pending_removals = 0;
    uint32_t chunks_ready_total = 0;
    uint32_t lfc_jobs = 0;
    uint32_t lfc_queued = 0;
    uint32_t lfc_deferred = 0;
    uint32_t lfc_cached_nodes = 0;
    uint64_t lfc_chunks_generated = 0;
    uint64_t lfc_nodes_generated = 0;
    uint32_t lfc_pending_commands = 0;
    uint64_t lfc_exact_hits = 0;
    uint64_t lfc_exact_misses = 0;
    uint64_t lfc_lod_hits = 0;
    // The name of the block a placement puts.
    std::string held_block;
};

// Counters of the render thread's GigaVoxel shell: the exact chunks (VC/TFC)
// and the LFC nodes. The per-level arrays count LFC nodes from level 0 on.
struct DebugRenderSnapshot {
    uint32_t deferred_uploads = 0;
    // Raster draws of the exact chunks.
    uint32_t vc_opaque_draws = 0;
    uint32_t vc_masked_draws = 0;
    // Exact chunks.
    uint32_t chunks_host_only = 0;
    uint32_t chunks_uploading = 0;
    uint32_t chunks_resident = 0;
    uint32_t chunks_evicting = 0;
    uint32_t chunks_resident_vc = 0;
    uint32_t chunks_resident_tfc = 0;
    uint32_t uploads_started = 0;
    uint32_t uploads_published = 0;
    uint32_t chunks_evicted = 0;
    size_t chunks_host_bytes = 0;
    size_t chunks_resident_bytes = 0;
    size_t chunks_pending_bytes = 0;
    // LFC nodes.
    uint32_t lfc_registered = 0;
    uint32_t lfc_host = 0;
    uint32_t lfc_uploading = 0;
    uint32_t lfc_resident = 0;
    uint32_t lfc_empty = 0;
    uint32_t lfc_raster = 0;
    uint32_t lfc_rt = 0;
    uint32_t lfc_raster_unresolved = 0;
    uint32_t lfc_rt_unresolved = 0;
    uint32_t lfc_pending_requests = 0;
    uint32_t lfc_raster_occluded = 0;
    size_t lfc_host_bytes = 0;
    size_t lfc_resident_bytes = 0;
    size_t lfc_pending_bytes = 0;
    // LFC nodes from level 0 to level 12.
    static constexpr size_t kLfcLevels = 13;
    std::array<uint32_t, kLfcLevels> lfc_registered_by_level {};
    std::array<uint32_t, kLfcLevels> lfc_resident_by_level {};
    std::array<uint32_t, kLfcLevels> lfc_raster_by_level {};
    std::array<uint32_t, kLfcLevels> lfc_rt_by_level {};
};

enum class DebugMetricType : uint8_t {
    kTimer,
    kCounter,
    kGauge,
};

// One metric of the CPU profiler, as of the last merge (MetricSnapshot in
// profiler/profiler.h).
struct DebugMetric {
    std::string name;
    DebugMetricType type = DebugMetricType::kGauge;
    // Timers: cumulative distribution since the last reset.
    uint64_t total_ns = 0;
    uint64_t call_count = 0;
    uint64_t min_ns = UINT64_MAX;
    uint64_t max_ns = 0;
    uint64_t last_ns = 0;
    // Counters: the cumulative total. Gauges: the latest value.
    uint64_t value = 0;
};

struct DebugSnapshot {
    DebugFrameTiming frame;
    DebugCameraSnapshot camera;
    DebugStreamingSnapshot streaming;
    DebugRenderSnapshot render;
    bool render_suspended = false;

    // The newest rendered frames of the render loop, oldest first.
    std::vector<DebugFrameSample> frame_history;
    // Replaced only when the owner refreshes them, so copying the pointers is
    // cheap and the lists may lag a few frames behind the rest.
    std::shared_ptr<const std::vector<DebugGpuSection>> gpu_sections;
    std::shared_ptr<const std::vector<DebugMetric>> metrics;

    // Camera bookmarks, by index.
    std::vector<std::string> bookmark_names;
    std::vector<glm::dvec3> bookmark_positions;

    // Null while the macro terrain is loaded or generated.
    std::shared_ptr<const MacroTerrainData> terrain;
};

// =============================================================================
// DebugUi
// =============================================================================

enum class DebugTab : uint8_t {
    kPerformance,
    kStreaming,
    kRenderer,
    kCamera,
    kProfiler,
    kTerrain,
    kCommands,
};

// One tab of the debug window.
struct DebugTabInfo {
    DebugTab tab;
    // Lower case. `mc ui tab <name>` takes it.
    const char* name;
    // The label of the tab item.
    const char* label;
};

// The tabs, in the order of the tab bar.
std::span<const DebugTabInfo> DebugTabInfos();
// The tab with this name, case-insensitive.
std::optional<DebugTab> ParseDebugTab(std::string_view name);

// The layers of the terrain map by the names `mc map layer` takes.
std::span<const char* const> TerrainMapLayerNames();

// The readout of the terrain map at a world position: a header line, then one
// "name: value" per line. Reads the planes of the terrain only, so it runs on
// any thread.
std::string DescribeMacroTerrain(const MacroTerrainData& terrain, double x, double z);

// The debug UI of MacroMC: a status bar, a console and a debug window with one
// tab per area. The windows are ImGui code inside this module. The application
// hands over one snapshot per frame and receives the actions through the
// callbacks below.
//
// Threading: every method but RenderTo() runs on the UI thread, which is the
// main thread. RenderTo() runs on the render thread and reads only the frame
// that EndFrame() published.
class DebugUi {
public:
    using Provider = std::function<DebugSnapshot()>;
    using CommandDispatcher =
        std::function<mi::CommandExecuteResult(std::string_view)>;

    struct Config {
        size_t log_capacity = 4096;
        // Scale for renderer output to suit hi-DPI displays.
        float display_scale = 1.0f;
        // Scale for the UI elements, independent of the renderer output.
        float ui_scale = 1.5f;
        // ImGui layout file (window sizes, positions, open sections), relative
        // to the working directory. Empty disables persistence.
        std::string layout_path = "cache/macromc_imgui.ini";
    };

    DebugUi();
    ~DebugUi();
    DebugUi(const DebugUi&) = delete;
    DebugUi& operator=(const DebugUi&) = delete;

    // Creates the ImGui context, the GLFW platform bindings and the font
    // texture. Must run on the thread that owns the graphics command queue.
    bool Initialize(GLFWwindow* window, const Config& config);
    // Must run after the render thread stopped.
    void Shutdown();
    bool IsInitialized() const { return initialized_; }

    // The UI frame. BeginFrame() polls the provider and updates the
    // histories; Draw() submits the visible windows; EndFrame() publishes the
    // frame for the render thread.
    void BeginFrame(float delta_seconds);
    void Draw(bool interactive);
    void EndFrame();
    // Render thread: draws the published frame over the backbuffer.
    void RenderTo(mi::RenderGraphBuilder& builder, mi::RDGTexture* backbuffer);

    // The provider must be cheap and must not block: it runs every frame.
    void SetProvider(Provider provider) { provider_ = std::move(provider); }
    // Without a dispatcher, commands go to the global mi::CommandRegistry.
    void SetCommandDispatcher(CommandDispatcher dispatcher) {
        dispatcher_ = std::move(dispatcher);
    }
    mi::CommandExecuteResult ExecuteCommand(std::string_view line);
    // The log sink of the console.
    LogBuffer& Logs() { return logs_; }

    bool WantCaptureMouse() const;
    bool WantCaptureKeyboard() const;

    // Console window. The owner sets the state; the status bar asks it through
    // on_console_visibility.
    bool IsConsoleVisible() const { return console_visible_; }
    void SetConsoleVisible(bool visible);
    const std::vector<std::string>& GetHistory() const { return console_.history; }
    void SetHistory(std::vector<std::string> history);
    // Replaces the line being typed and focuses the console input.
    void SetConsoleInput(std::string line);

    // Debug window. The owner sets the state; the status bar asks it through
    // on_debug_visibility and on_overlay_changed.
    bool IsDebugVisible() const { return debug_visible_; }
    void SetDebugVisible(bool visible);
    // What the status bar shows for the overlay. The owner keeps the flag.
    bool IsDebugOverlay() const { return debug_overlay_; }
    void SetDebugOverlay(bool enabled) { debug_overlay_ = enabled; }
    // Selects a tab of the debug window.
    void SelectTab(DebugTab tab) { debug_.requested_tab = static_cast<int>(tab); }

    // Actions. Each runs on the UI thread; an unset callback leaves the
    // matching controls inert.
    std::function<void()> on_toggle_suspend;
    std::function<void(uint32_t steps)> on_step;
    std::function<void()> on_reload_shaders;
    std::function<void()> on_dump_diagnostics;
    std::function<void()> on_reset_profiler;
    // The status bar's toggles were used.
    std::function<void(bool visible)> on_console_visibility;
    std::function<void(bool visible)> on_debug_visibility;
    std::function<void(bool enabled)> on_overlay_changed;

    // The terrain map of the Terrain tab.
    // Centers the map, `width_m` meters wide, on a world position, and stops
    // following the player.
    void SetTerrainView(double x, double z, double width_m);
    // By the name `mc map layer` takes. False when there is no such layer.
    bool SetTerrainLayer(std::string_view name);
    // Moves the player above the ground at a world position, or above the
    // water. A nullopt takes the setting of the tab. False without terrain.
    bool TeleportToTerrain(double x, double z, std::optional<float> altitude_m,
                           std::optional<float> pitch_deg);
    // An empty name lets the owner pick one.
    std::function<void(const std::string& name)> on_save_bookmark;
    std::function<void(size_t index)> on_apply_bookmark;
    std::function<void(size_t index)> on_update_bookmark;
    std::function<void(size_t index)> on_delete_bookmark;
    // Moves the player. A nullopt angle keeps the current one.
    std::function<void(const glm::dvec3& position,
                       std::optional<float> yaw_rad,
                       std::optional<float> pitch_rad)> on_teleport;

private:
    // Number of display lines the console keeps.
    static constexpr size_t kMaxConsoleLines = 512;
    // Number of commands the console remembers.
    static constexpr size_t kMaxHistory = 128;
    // Rendered frames kept for the frame-time plot.
    static constexpr size_t kFrameHistory = 600;

    struct ConsoleLine {
        UiLogLevel level = UiLogLevel::kInfo;
        // The timestamp is part of the text.
        std::string text;
        uint32_t count = 1;
    };

    struct ConsoleState {
        std::vector<ConsoleLine> lines;  // newest last
        std::string input;
        std::vector<std::string> history;
        int history_index = -1;
        std::string saved_input;
        bool auto_scroll = true;
        bool show_info = true;
        bool show_warning = true;
        bool show_error = true;
        bool show_command = true;
        // Completion of the input, with the candidates of the token being
        // typed. It follows the input, except while Tab cycles: see
        // completion_input and completion_text.
        CompletionResult completion;
        // The input that `completion` was computed for, or that the last Tab
        // press wrote.
        std::string completion_input;
        // The input a Tab cycle replaces the token of. It is the input as the
        // cycle started.
        std::string completion_base;
        // The candidate that Tab selected, -1 for none.
        int completion_index = -1;
        // The input as the last Tab press left it. While the input stays
        // equal to it, the next Tab goes on with the cycle; typing anything
        // else ends it.
        std::string completion_text;
        // Focus the input on the next draw.
        bool focus_input = false;
        // Scroll the log to its end on the next draw.
        bool scroll_to_end = false;
    };

    // A profiler metric, tracked between snapshots for the value of the
    // interval that passed since the previous snapshot.
    struct MetricTrack {
        DebugMetricType type = DebugMetricType::kGauge;
        // Timers: the mean duration of the interval, in ms. Counters: the
        // increments per second. Gauges: the latest value.
        float interval = 0.0f;
        // Timers: calls per second. Counters: same as `interval`.
        float rate = 0.0f;
        uint64_t last_total_ns = 0;
        uint64_t last_count = 0;
        uint64_t last_value = 0;
        double last_time = 0.0;
        bool primed = false;
        TimeSeries series {600, 0.1f};
    };

    struct DebugState {
        // The tab that the next draw selects, -1 for none.
        int requested_tab = -1;

        // Performance.
        // The newest rendered frames, oldest first.
        std::vector<DebugFrameSample> frames;
        uint64_t last_frame_index = 0;
        size_t frame_plot_count = 240;
        // Upper end of the frame-time plot in ms, 0 for automatic.
        float frame_plot_y_max = 0.0f;
        TimeSeries trend_fps {600, 0.1f};
        TimeSeries trend_frame_ms {600, 0.1f};
        TimeSeries trend_work_ms {600, 0.1f};
        TimeSeries trend_gpu_ms {600, 0.1f};
        TimeSeries trend_rhi_wait_ms {600, 0.1f};
        TimeSeries trend_gpu_wait_ms {600, 0.1f};
        // Every rendered frame, not the average: its spread shows stutters.
        TimeSeries trend_frame_raw_ms {600, 0.1f};
        int gpu_section_count = 16;

        // Renderer thread CPU profiling over the same rendered-frame history.
        size_t renderer_frame_count = 240;
        float renderer_plot_y_max = 0.0f;
        bool renderer_profile_scroll_top = true;

        // Streaming. Fed ten times a second. `stream_plot_mask` selects the
        // bit-ordered series of the streaming plot.
        double stream_stamp = -1.0;
        uint64_t last_nodes_generated = 0;
        uint32_t stream_plot_mask = 0x0fu;
        TimeSeries st_registry {600, 0.1f};
        TimeSeries st_envelope {600, 0.1f};
        TimeSeries st_uploads {600, 0.1f};
        TimeSeries st_meshes {600, 0.1f};
        TimeSeries st_lfc_jobs {600, 0.1f};
        TimeSeries st_lfc_cached {600, 0.1f};
        TimeSeries st_generated {600, 0.1f};
        TimeSeries st_opaque_draws {600, 0.1f};
        TimeSeries st_masked_draws {600, 0.1f};

        // Camera.
        std::string bookmark_name;
        double teleport_position[3] = {0.0, 600.0, 0.0};

        // Profiler.
        std::string profiler_filter;
        std::unordered_map<std::string, MetricTrack> metrics;
        std::vector<std::string> pinned;

        // Commands.
        std::string command_filter;
    };

    struct TerrainState {
        // The terrain the map was built for.
        std::shared_ptr<const MacroTerrainData> data;
        std::unique_ptr<TerrainMap> map;
        UiImage image;
        int layer = 0;
        // The view follows the player.
        bool follow_player = true;
        // View center and width in meters once following is off.
        double center_x = 0.0;
        double center_z = 0.0;
        double width_m = 0.0;
        // The point that Teleport moves the player to.
        bool has_target = false;
        double target_x = 0.0;
        double target_z = 0.0;
        float arrive_altitude_m = 48.0f;
        float arrive_pitch_deg = -35.0f;
        bool arrive_face_north = true;
        // The map widget of the last frame, in screen pixels.
        float widget_x = 0.0f;
        float widget_y = 0.0f;
        float widget_w = 0.0f;
        float widget_h = 0.0f;
        // True once the widget was laid out.
        bool widget_valid = false;
        // What the image holds. The map is drawn again when the view, the
        // layer, the image size or the readiness of the map leaves this state.
        bool rendered_valid = false;
        int rendered_layer = -1;
        int rendered_image_width = 0;
        int rendered_image_height = 0;
        double rendered_center_x = 0.0;
        double rendered_center_z = 0.0;
        double rendered_width_m = 0.0;
        bool rendered_ready = false;
        // UI time of the last drawing of the map.
        double last_render_time = -1.0;
        // The left button is held over the map.
        bool dragging = false;
        // The held button moved farther than a click allows.
        bool moved = false;
        float press_x = 0.0f;
        float press_y = 0.0f;
    };

    // Console.
    void DrainLogs();
    void SubmitConsole();
    // Replaces the token being typed with the candidate and focuses the input.
    void ApplyCompletion(const CompletionCandidate& candidate);
    bool ConsoleInputCallback(int event_flag, int key, std::string& text, int& cursor);
    void DrawConsole(bool interactive);

    // Histories, fed once per frame from the snapshot.
    void UpdateHistories(const DebugSnapshot& snapshot);

    // Windows. `interactive` is false while the mouse is captured by the
    // game: the windows are then drawn without taking any input.
    void DrawStatus(const DebugSnapshot& snapshot, bool interactive);
    void DrawDebug(const DebugSnapshot& snapshot, bool interactive);
    void DrawPerformanceTab(const DebugSnapshot& snapshot);
    void DrawStreamingTab(const DebugSnapshot& snapshot);
    void DrawRendererTab(const DebugSnapshot& snapshot);
    void DrawCameraTab(const DebugSnapshot& snapshot);
    void DrawRendererThreadProfile();
    void DrawProfilerTab(const DebugSnapshot& snapshot);
    void DrawTerrainTab(const DebugSnapshot& snapshot);
    void DrawCommandsTab();
    // Moves the player to the target of the terrain map.
    void TeleportToTarget();

    Config config_;
    bool initialized_ = false;
    // What is drawn, and what the status bar shows for the overlay. The owner
    // sets them.
    bool console_visible_ = false;
    bool debug_visible_ = false;
    bool debug_overlay_ = false;
    float display_scale_ = 1.0f;
    float ui_scale_ = 1.5f;
    GLFWwindow* window_ = nullptr;
    ImGuiContext* imgui_ = nullptr;
#if MACROMC_ENABLE_DEBUG_UI
    std::unique_ptr<ImGuiRenderer> renderer_;
#endif
    Provider provider_;
    CommandDispatcher dispatcher_;
    LogBuffer logs_;
    ConsoleState console_;
    DebugState debug_;
    TerrainState terrain_;
    // The snapshot of the current frame.
    DebugSnapshot snapshot_;
    // The profiler list that the histories were fed with last.
    std::shared_ptr<const std::vector<DebugMetric>> metrics_list_;
    // Seconds since the first frame; the clock of the histories.
    double ui_time_ = 0.0;
};

} // namespace macromc::ui

#endif // MACROMC_UI_DEBUG_UI_H
