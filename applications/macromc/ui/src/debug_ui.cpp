/*
 * Created: 2026/11/27
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "ui/debug_ui.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <string>
#include <utility>

#include "core/infra.h"
#include "terrain_map.h"

#if MACROMC_ENABLE_DEBUG_UI
#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_impl_glfw.h>

#include "imgui_renderer.h"
#include "widgets.h"
#endif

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

#if MACROMC_ENABLE_DEBUG_UI

float g_imgui_all_scale = 1.0f;

// UI uses logical coordinates; captured gameplay keeps raw mouse deltas.
void ScaleAwareCursorPosCallback(GLFWwindow* window, double x, double y) {
    if (glfwGetInputMode(window, GLFW_CURSOR) != GLFW_CURSOR_DISABLED) {
        x /= g_imgui_all_scale;
        y /= g_imgui_all_scale;
    }
    ImGui_ImplGlfw_CursorPosCallback(window, x, y);
}

void ApplyTheme() {
    ImGui::StyleColorsDark();
    ImGuiStyle& style = ImGui::GetStyle();
    style.WindowPadding = ImVec2(6.0f, 6.0f);
    style.FramePadding = ImVec2(6.0f, 3.0f);
    style.ItemSpacing = ImVec2(6.0f, 6.0f);
    style.ItemInnerSpacing = ImVec2(4.0f, 4.0f);
    style.IndentSpacing = 12.0f;
    style.WindowRounding = 4.0f;
    style.FrameRounding = 3.0f;
    style.ScrollbarRounding = 3.0f;
    style.GrabRounding = 2.0f;
    style.TabRounding = 3.0f;
    style.ScrollbarSize = 12.0f;
    style.WindowTitleAlign = ImVec2(0.01f, 0.5f);
    auto set = [&](ImGuiCol index, float r, float g, float b, float a = 1.0f) {
        style.Colors[index] = ImVec4(r, g, b, a);
    };
    set(ImGuiCol_Text, 0.90f, 0.90f, 0.92f);
    set(ImGuiCol_TextDisabled, 0.58f, 0.58f, 0.62f);
    set(ImGuiCol_WindowBg, 0.10f, 0.10f, 0.12f, 0.96f);
    set(ImGuiCol_ChildBg, 0.0f, 0.0f, 0.0f, 0.0f);
    set(ImGuiCol_PopupBg, 0.12f, 0.12f, 0.14f, 0.97f);
    set(ImGuiCol_Border, 0.28f, 0.28f, 0.33f);
    set(ImGuiCol_FrameBg, 0.07f, 0.07f, 0.09f);
    set(ImGuiCol_FrameBgHovered, 0.33f, 0.33f, 0.38f);
    set(ImGuiCol_FrameBgActive, 0.20f, 0.20f, 0.24f);
    set(ImGuiCol_TitleBg, 0.12f, 0.12f, 0.14f);
    set(ImGuiCol_TitleBgActive, 0.12f, 0.12f, 0.14f);
    set(ImGuiCol_TitleBgCollapsed, 0.12f, 0.12f, 0.14f);
    set(ImGuiCol_Button, 0.26f, 0.26f, 0.30f);
    set(ImGuiCol_ButtonHovered, 0.33f, 0.33f, 0.38f);
    set(ImGuiCol_ButtonActive, 0.20f, 0.20f, 0.24f);
    set(ImGuiCol_CheckMark, 0.42f, 0.80f, 1.00f);
    set(ImGuiCol_ScrollbarBg, 0.12f, 0.12f, 0.14f);
    set(ImGuiCol_ScrollbarGrab, 0.34f, 0.34f, 0.40f);
    set(ImGuiCol_ScrollbarGrabHovered, 0.33f, 0.33f, 0.38f);
    set(ImGuiCol_ScrollbarGrabActive, 0.20f, 0.20f, 0.24f);
    set(ImGuiCol_Tab, 0.16f, 0.16f, 0.19f);
    set(ImGuiCol_TabHovered, 0.26f, 0.26f, 0.31f);
    set(ImGuiCol_TabSelected, 0.20f, 0.28f, 0.34f);
    set(ImGuiCol_TabSelectedOverline, 0.42f, 0.80f, 1.00f);
    set(ImGuiCol_TabDimmed, 0.13f, 0.13f, 0.16f);
    set(ImGuiCol_TabDimmedSelected, 0.17f, 0.22f, 0.27f);
    set(ImGuiCol_TabDimmedSelectedOverline, 0.42f, 0.80f, 1.00f);
    set(ImGuiCol_Header, 0.18f, 0.18f, 0.22f);
    set(ImGuiCol_HeaderHovered, 0.24f, 0.24f, 0.29f);
    set(ImGuiCol_HeaderActive, 0.28f, 0.28f, 0.34f);
    set(ImGuiCol_Separator, 0.28f, 0.28f, 0.33f);
    set(ImGuiCol_PlotLines, 0.42f, 0.80f, 1.00f);
    set(ImGuiCol_TextSelectedBg, 0.30f, 0.45f, 0.60f, 0.60f);
}

// "label value" as one piece of the status bar, with a tooltip.
void StatusMetric(const char* label, const char* value, const ImVec4& color, const char* tooltip) {
    ImGui::BeginGroup();
    ImGui::AlignTextToFramePadding();
    ImGui::TextDisabled("%s", label);
    ImGui::SameLine(0.0f, 0.0f);
    ImGui::TextColored(color, "%s", value);
    ImGui::EndGroup();
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
        ImGui::SetTooltip("%s", tooltip);
    }
}

#endif // MACROMC_ENABLE_DEBUG_UI

} // namespace

DebugUi::DebugUi() = default;

DebugUi::~DebugUi() {
    Shutdown();
}

namespace {

constexpr DebugTabInfo kDebugTabs[] = {
    {DebugTab::kPerformance, "performance", "Performance"},
    {DebugTab::kStreaming, "streaming", "Streaming"},
    {DebugTab::kRenderer, "renderer", "Renderer"},
    {DebugTab::kCamera, "camera", "Camera"},
    {DebugTab::kProfiler, "profiler", "Profiler"},
    {DebugTab::kTerrain, "terrain", "Terrain"},
    {DebugTab::kCommands, "commands", "Commands"},
};

} // namespace

std::span<const DebugTabInfo> DebugTabInfos() {
    return kDebugTabs;
}

std::optional<DebugTab> ParseDebugTab(std::string_view name) {
    const auto iequal = [](char a, char b) {
        return std::tolower(static_cast<unsigned char>(a)) ==
               std::tolower(static_cast<unsigned char>(b));
    };
    for (const DebugTabInfo& info : kDebugTabs) {
        const std::string_view tab_name = info.name;
        if (tab_name.size() == name.size() &&
            std::equal(tab_name.begin(), tab_name.end(), name.begin(), iequal)) {
            return info.tab;
        }
    }
    return std::nullopt;
}

bool DebugUi::Initialize(GLFWwindow* window, const Config& config) {
#if MACROMC_ENABLE_DEBUG_UI
    if (initialized_) return true;
    if (!window) return false;
    config_ = config;
    window_ = window;
    display_scale_ = std::max(config.display_scale, 0.01f);
    ui_scale_ = std::max(config.ui_scale, 0.01f);
    logs_.SetCapacity(std::max<size_t>(config.log_capacity, 16));

    IMGUI_CHECKVERSION();
    imgui_ = ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.LogFilename = nullptr;
    // The layout file: created below, loaded on the first frame and saved
    // every few seconds while it changes and on shutdown.
    if (!config_.layout_path.empty()) {
        std::error_code error;
        std::filesystem::create_directories(
            std::filesystem::path(config_.layout_path).parent_path(), error);
        io.IniFilename = config_.layout_path.c_str();
    } else {
        io.IniFilename = nullptr;
    }
    // The renderer splits draw lists that outgrow the 16-bit index range.
    io.BackendFlags |= ImGuiBackendFlags_RendererHasVtxOffset;
    ImFontConfig font_config;
    font_config.SizePixels = 13.0f * display_scale_ * ui_scale_;
    io.Fonts->AddFontDefault(&font_config);
    io.FontGlobalScale = 1.0f / (display_scale_ * ui_scale_);
    ApplyTheme();

    if (!ImGui_ImplGlfw_InitForVulkan(window, true)) {
        ImGui::DestroyContext(imgui_);
        imgui_ = nullptr;
        return false;
    }
    g_imgui_all_scale = display_scale_ * ui_scale_;
    if (g_imgui_all_scale != 1.0f) {
        glfwSetCursorPosCallback(window, ScaleAwareCursorPosCallback);
    }

    renderer_ = std::make_unique<ImGuiRenderer>();
    renderer_->UploadFontAtlas(io.Fonts);

    initialized_ = true;
    return true;
#else
    (void)window;
    (void)config;
    return false;
#endif
}

void DebugUi::Shutdown() {
#if MACROMC_ENABLE_DEBUG_UI
    if (!initialized_) return;
    // Put ImGui's own cursor callback back first: shutting the platform
    // bindings down then restores the callback that was installed before
    // them, instead of leaving the scale wrapper calling into a dead context.
    if (window_ && display_scale_ != 1.0f) {
        glfwSetCursorPosCallback(window_, ImGui_ImplGlfw_CursorPosCallback);
    }
    // Destroying the context saves the layout file.
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext(imgui_);
    imgui_ = nullptr;
    renderer_->Reset();
    renderer_.reset();
    window_ = nullptr;
    initialized_ = false;
#endif
}

void DebugUi::BeginFrame(float delta_seconds) {
#if MACROMC_ENABLE_DEBUG_UI
    if (!initialized_) return;
    ui_time_ += std::max(delta_seconds, 0.0f);
    ImGui_ImplGlfw_NewFrame();
    ImGuiIO& io = ImGui::GetIO();
    if (glfwGetWindowAttrib(window_, GLFW_FOCUSED)) {
        // The backend also feeds the real cursor of a focused window, in
        // pixels. The same position in logical units comes after it, and the
        // later event is the one drawn.
        double x = 0.0;
        double y = 0.0;
        glfwGetCursorPos(window_, &x, &y);
        io.AddMousePosEvent(static_cast<float>(x) / (display_scale_ * ui_scale_),
                            static_cast<float>(y) / (display_scale_ * ui_scale_));
    }
    // The window is `display_scale_*ui_scale_` times the logical size of the UI.
    io.DisplaySize.x /= display_scale_ * ui_scale_;
    io.DisplaySize.y /= display_scale_ * ui_scale_;
    io.DisplayFramebufferScale.x *= display_scale_ * ui_scale_;
    io.DisplayFramebufferScale.y *= display_scale_ * ui_scale_;
    ImGui::NewFrame();
    if (provider_) snapshot_ = provider_();
    UpdateHistories(snapshot_);
#else
    (void)delta_seconds;
#endif
}

void DebugUi::Draw(bool interactive) {
#if MACROMC_ENABLE_DEBUG_UI
    if (!initialized_) return;
    DrawStatus(snapshot_, interactive);
    if (console_visible_) DrawConsole(interactive);
    if (debug_visible_) DrawDebug(snapshot_, interactive);
#else
    (void)interactive;
#endif
}

void DebugUi::EndFrame() {
#if MACROMC_ENABLE_DEBUG_UI
    if (!initialized_) return;
    ImGui::Render();
    renderer_->Submit(ImGui::GetDrawData());
#endif
}

void DebugUi::RenderTo(mi::RenderGraphBuilder& builder, mi::RDGTexture* backbuffer) {
#if MACROMC_ENABLE_DEBUG_UI
    if (!initialized_ || !renderer_) return;
    renderer_->RenderTo(builder, backbuffer);
#else
    (void)builder;
    (void)backbuffer;
#endif
}

void DebugUi::UpdateHistories(const DebugSnapshot& snapshot) {
#if MACROMC_ENABLE_DEBUG_UI
    DebugState& debug = debug_;
    debug.frames.reserve(kFrameHistory);
    bool render_profile_advanced = false;
    for (const DebugFrameSample& sample : snapshot.frame_history) {
        if (sample.index <= debug.last_frame_index) continue;
        render_profile_advanced = true;
        debug.last_frame_index = sample.index;
        debug.frames.push_back(sample);
        debug.trend_frame_raw_ms.Push(ui_time_, sample.frame_ms);
    }
    // A sample comes back on later frames until its GPU time is resolved, so
    // the newest ones are looked up again.
    constexpr size_t kUnresolvedTail = 4;
    for (size_t i = snapshot.frame_history.size() > kUnresolvedTail
                       ? snapshot.frame_history.size() - kUnresolvedTail
                       : 0;
         i < snapshot.frame_history.size(); ++i) {
        const DebugFrameSample& sample = snapshot.frame_history[i];
        if (sample.gpu_ms < 0.0f) continue;
        const size_t tail = std::min<size_t>(debug.frames.size(), kUnresolvedTail);
        for (size_t j = 1; j <= tail; ++j) {
            DebugFrameSample& known = debug.frames[debug.frames.size() - j];
            if (known.index <= sample.index) {
                if (known.index == sample.index) known.gpu_ms = sample.gpu_ms;
                break;
            }
        }
    }
    if (debug.frames.size() > kFrameHistory) {
        debug.frames.erase(debug.frames.begin(), debug.frames.begin() +
                              (debug.frames.size() - kFrameHistory));
    }

    // Suspended display frames hold the last scene profiling trends. A debug
    // step publishes a real scene sample and advances them once.
    const DebugFrameTiming& frame = snapshot.frame;
    if (frame.fps > 0.0f && (!snapshot.render_suspended || render_profile_advanced)) {
        debug.trend_fps.Push(ui_time_, frame.fps);
        debug.trend_frame_ms.Push(ui_time_, frame.frame_ms);
        debug.trend_work_ms.Push(ui_time_, frame.work_ms);
        debug.trend_gpu_ms.Push(ui_time_, frame.gpu_ms);
        debug.trend_rhi_wait_ms.Push(ui_time_, frame.rhi_wait_ms);
        debug.trend_gpu_wait_ms.Push(ui_time_, frame.gpu_wait_ms);
    }

    // The streaming counters, ten times a second.
    const DebugStreamingSnapshot& streaming = snapshot.streaming;
    if (debug.stream_stamp < 0.0 || ui_time_ - debug.stream_stamp >= 0.1) {
        if (debug.stream_stamp >= 0.0 && streaming.lfc_nodes_generated >= debug.last_nodes_generated) {
            const float rate = static_cast<float>(
                static_cast<double>(streaming.lfc_nodes_generated - debug.last_nodes_generated) /
                (ui_time_ - debug.stream_stamp));
            debug.st_generated.Push(ui_time_, rate);
        }
        debug.last_nodes_generated = streaming.lfc_nodes_generated;
        debug.stream_stamp = ui_time_;
        debug.st_registry.Push(ui_time_, static_cast<float>(streaming.registry_chunks));
        debug.st_envelope.Push(ui_time_, static_cast<float>(streaming.envelope_chunks));
        debug.st_uploads.Push(ui_time_, static_cast<float>(streaming.pending_uploads));
        debug.st_meshes.Push(ui_time_, static_cast<float>(streaming.meshes_in_flight));
        debug.st_lfc_jobs.Push(ui_time_, static_cast<float>(streaming.lfc_jobs));
        debug.st_lfc_cached.Push(ui_time_, static_cast<float>(streaming.lfc_cached_nodes));
        debug.st_opaque_draws.Push(ui_time_, static_cast<float>(snapshot.render.vc_opaque_draws));
        debug.st_masked_draws.Push(ui_time_, static_cast<float>(snapshot.render.vc_masked_draws));
    }

    // The profiler metrics, whenever the owner published a new list.
    if (snapshot.metrics && snapshot.metrics.get() != metrics_list_.get()) {
        metrics_list_ = snapshot.metrics;
        for (const DebugMetric& metric : *metrics_list_) {
            MetricTrack& track = debug.metrics[metric.name];
            const bool continuous = track.primed && metric.total_ns >= track.last_total_ns &&
                                    metric.call_count >= track.last_count &&
                                    metric.value >= track.last_value && ui_time_ > track.last_time;
            if (!continuous) {
                track = MetricTrack{};
                track.last_time = ui_time_;
            } else {
                const double seconds = ui_time_ - track.last_time;
                const double count = static_cast<double>(metric.call_count - track.last_count);
                const double total = static_cast<double>(metric.total_ns - track.last_total_ns);
                switch (metric.type) {
                case DebugMetricType::kTimer:
                    // The mean duration of the interval, in ms.
                    track.interval = count > 0.0 ? static_cast<float>(total / count / 1.0e6) : 0.0f;
                    track.rate = static_cast<float>(count / seconds);
                    break;
                case DebugMetricType::kCounter:
                    track.interval = static_cast<float>(
                        static_cast<double>(metric.value - track.last_value) / seconds);
                    track.rate = track.interval;
                    break;
                case DebugMetricType::kGauge:
                    track.interval = static_cast<float>(metric.value);
                    track.rate = 0.0f;
                    break;
                }
                track.series.Push(ui_time_, track.interval);
            }
            track.type = metric.type;
            track.primed = true;
            track.last_time = ui_time_;
            track.last_total_ns = metric.total_ns;
            track.last_count = metric.call_count;
            track.last_value = metric.value;
        }
    }
#else
    (void)snapshot;
#endif
}

void DebugUi::DrawStatus(const DebugSnapshot& snapshot, bool interactive) {
#if MACROMC_ENABLE_DEBUG_UI
    constexpr ImGuiWindowFlags flags =
        ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
        ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse |
        ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoSavedSettings |
        ImGuiWindowFlags_AlwaysAutoResize;
    const widgets::Palette& palette = widgets::GetPalette();
    const DebugFrameTiming& frame = snapshot.frame;
    ImGui::SetNextWindowPos(ImVec2(8.0f, 8.0f), ImGuiCond_Always);
    ImGui::SetNextWindowBgAlpha(0.85f);
    ImGui::Begin("##status", nullptr, flags | (interactive ? 0 : ImGuiWindowFlags_NoInputs));

    char text[48];
    ImVec4 fps_color = palette.good;
    if (frame.fps < 28.0f) fps_color = palette.error;
    else if (frame.fps < 55.0f) fps_color = palette.warning;
    if (frame.fps > 0.0f) {
        std::snprintf(text, sizeof text, "%.1f", frame.fps);
    } else {
        std::snprintf(text, sizeof text, "-");
        fps_color = palette.dim;
    }
    StatusMetric("FPS ", text, fps_color,
                 "Frames the render thread rendered per second.\n"
                 "An exponential average over the frames that rendered the scene.");
    ImGui::SameLine();
    std::snprintf(text, sizeof text, "%.2f ms", frame.frame_ms);
    StatusMetric("frame ", text, palette.text,
                 "From the start of one rendered frame to the start of the next.");
    ImGui::SameLine();
    std::snprintf(text, sizeof text, "%.2f ms", frame.work_ms);
    StatusMetric("render ", text, palette.text,
                 "Work of the render thread per frame, up to the frame-overlap wait:\n"
                 "command dispatch, the render graph and its recording.");
    ImGui::SameLine();
    std::snprintf(text, sizeof text, "%.2f ms", frame.gpu_ms);
    StatusMetric("gpu ", text, palette.text,
                 "GPU time from the first to the last timestamp of the frame's graph.");
    ImGui::SameLine();
    std::snprintf(text, sizeof text, "%u", snapshot.streaming.registry_chunks);
    StatusMetric("chunks ", text, palette.text, "Chunks the gameplay chunk registry tracks.");
    ImGui::SameLine();
    std::snprintf(text, sizeof text, "%u", snapshot.streaming.pending_uploads);
    StatusMetric("uploads ", text, palette.text,
                 "Chunk meshes that wait for their upload to the render thread.");
    ImGui::SameLine();
    std::snprintf(text, sizeof text, "%u", snapshot.streaming.meshes_in_flight);
    StatusMetric("meshes ", text, palette.text, "Chunk meshes that a worker thread is building.");
    ImGui::SameLine();
    StatusMetric("hand ", snapshot.streaming.held_block.c_str(), palette.text,
                 "The block a placement puts. The mouse wheel steps through the blocks in hand.");

    ImGui::SameLine();
    ImGui::TextDisabled("|");
    ImGui::SameLine();
    ImGui::BeginDisabled(!interactive);
    bool console = console_visible_;
    if (widgets::ToggleButton("Console", &console) && on_console_visibility) {
        on_console_visibility(console);
    }
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
        ImGui::SetTooltip("Show or hide the console window.");
    }
    ImGui::SameLine();
    bool debug = debug_visible_;
    if (widgets::ToggleButton("Debug", &debug) && on_debug_visibility) {
        on_debug_visibility(debug);
    }
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
        ImGui::SetTooltip("Show or hide the debug window.");
    }
    ImGui::SameLine();
    bool overlay = debug_overlay_;
    if (widgets::ToggleButton("Overlay", &overlay) && on_overlay_changed) {
        on_overlay_changed(overlay);
    }
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
        ImGui::SetTooltip("Keep the debug window up, without taking input,\n"
                          "while the menu is closed.");
    }
    ImGui::EndDisabled();
    ImGui::End();
#else
    (void)snapshot;
    (void)interactive;
#endif
}

mi::CommandExecuteResult DebugUi::ExecuteCommand(std::string_view line) {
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

bool DebugUi::WantCaptureMouse() const {
#if MACROMC_ENABLE_DEBUG_UI
    return initialized_ && ImGui::GetIO().WantCaptureMouse;
#else
    return false;
#endif
}

bool DebugUi::WantCaptureKeyboard() const {
#if MACROMC_ENABLE_DEBUG_UI
    return initialized_ && ImGui::GetIO().WantCaptureKeyboard;
#else
    return false;
#endif
}

void DebugUi::SetConsoleVisible(bool visible) {
    console_visible_ = visible;
    if (visible) console_.focus_input = true;
}

void DebugUi::SetHistory(std::vector<std::string> history) {
    if (history.size() > kMaxHistory) {
        history.erase(history.begin(), history.end() - kMaxHistory);
    }
    console_.history = std::move(history);
    console_.history_index = -1;
    console_.saved_input.clear();
}

void DebugUi::SetConsoleInput(std::string line) {
    console_.input = std::move(line);
    console_.focus_input = true;
    // The console may be hidden behind a menu. Its owner decides.
    if (!console_visible_ && on_console_visibility) on_console_visibility(true);
}

void DebugUi::SetDebugVisible(bool visible) {
    debug_visible_ = visible;
}

void DebugUi::DrainLogs() {
#if MACROMC_ENABLE_DEBUG_UI
    std::vector<UiLogEntry> entries;
    logs_.DrainNew(entries);
    if (entries.empty()) return;
    ConsoleState& console = console_;
    for (const auto& entry : entries) {
        std::string text = entry.text;
        // One display line per entry: newlines inside a message become spaces.
        for (char& c : text) {
            if (c == '\n' || c == '\r') c = ' ';
        }
        // The timestamp is part of the text, so a message that repeats in a
        // later second starts a new line.
        const std::time_t t = std::chrono::system_clock::to_time_t(entry.timestamp);
        std::tm tm {};
#ifdef _WIN32
        localtime_s(&tm, &t);
#else
        localtime_r(&t, &tm);
#endif
        char stamp[16];
        std::snprintf(stamp, sizeof stamp, "[%02d:%02d:%02d]", tm.tm_hour, tm.tm_min, tm.tm_sec);
        ConsoleLine line;
        line.level = entry.level;
        line.text = std::string(stamp) + " " + text;
        line.count = entry.count;
        if (!console.lines.empty() && console.lines.back().text == line.text &&
            console.lines.back().level == line.level) {
            console.lines.back().count += entry.count;
        } else {
            console.lines.push_back(std::move(line));
        }
    }
    if (console.lines.size() > kMaxConsoleLines) {
        console.lines.erase(console.lines.begin(),
                            console.lines.begin() + (console.lines.size() - kMaxConsoleLines));
    }
    if (console.auto_scroll) console.scroll_to_end = true;
#endif
}

#if !MACROMC_ENABLE_DEBUG_UI
// The terrain tab is ImGui code and is not built; the commands that drive it
// link to these.
void DebugUi::SetTerrainView(double, double, double) {}

bool DebugUi::SetTerrainLayer(std::string_view) {
    return false;
}

bool DebugUi::TeleportToTerrain(double, double, std::optional<float>, std::optional<float>) {
    return false;
}
#endif

} // namespace macromc::ui
