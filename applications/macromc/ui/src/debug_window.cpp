/*
 * Created: 2026/11/27
 * Author:  hineven
 * See LICENSE for licensing.
 */

// The debug window: one tab per debug area. The performance, streaming,
// renderer and camera tabs live here.

#include <imgui.h>
#include <imgui_stdlib.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <format>
#include <string>
#include <vector>

#include "ui/debug_ui.h"
#include "widgets.h"

namespace macromc::ui {

namespace {

constexpr float kFpsMeaningful = 0.01f;

float FpsOf(float frame_ms) {
    return frame_ms > kFpsMeaningful ? 1000.0f / frame_ms : 0.0f;
}

// The frame times of the rendered frames in a plot window.
struct FrameStats {
    size_t count = 0;
    float mean_ms = 0.0f;
    float median_ms = 0.0f;
    float p99_ms = 0.0f;
    float max_ms = 0.0f;
    // Frames longer than twice the median one.
    int slow_frames = 0;
};

FrameStats ComputeFrameStats(const std::vector<DebugFrameSample>& frames, size_t count) {
    FrameStats stats;
    const size_t n = std::min(count, frames.size());
    stats.count = n;
    if (n == 0) return stats;
    std::vector<float> sorted;
    sorted.reserve(n);
    double sum = 0.0;
    for (size_t i = frames.size() - n; i < frames.size(); ++i) {
        sorted.push_back(frames[i].frame_ms);
        sum += frames[i].frame_ms;
    }
    std::sort(sorted.begin(), sorted.end());
    stats.mean_ms = static_cast<float>(sum / static_cast<double>(n));
    stats.median_ms = sorted[n / 2];
    stats.p99_ms = sorted[std::min(n - 1, n * 99 / 100)];
    stats.max_ms = sorted.back();
    for (const float value : sorted) {
        if (value > 2.0f * stats.median_ms) ++stats.slow_frames;
    }
    return stats;
}

ImVec4 RateColor(float fps, const widgets::Palette& palette) {
    if (fps < 28.0f) return palette.error;
    if (fps < 55.0f) return palette.warning;
    return palette.good;
}

// A color square with a name, for the line under a plot.
void LegendItem(const ImVec4& color, const char* name) {
    ImDrawList* draw_list = ImGui::GetWindowDrawList();
    const ImVec2 cursor = ImGui::GetCursorScreenPos();
    const float height = ImGui::GetTextLineHeight();
    draw_list->AddRectFilled(ImVec2(cursor.x, cursor.y + height * 0.25f),
                             ImVec2(cursor.x + 7.0f, cursor.y + height * 0.75f),
                             ImGui::GetColorU32(color));
    ImGui::SetCursorScreenPos(ImVec2(cursor.x + 11.0f, cursor.y));
    ImGui::TextUnformatted(name);
}

// One metric of a tab: the label, the value at the right, a sparkline and a
// tooltip.
void Row(const char* label, const std::string& value, const char* tooltip,
         const TimeSeries* series = nullptr, const ImVec4* color = nullptr) {
    widgets::MetricRow(label, value.c_str(), tooltip, series, color);
}

// A button of a group that chooses one value of a setting.
bool ChoiceButton(const char* label, bool chosen) {
    if (chosen) {
        ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_TabSelected));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered,
                              ImGui::GetStyleColorVec4(ImGuiCol_TabHovered));
    }
    const bool clicked = ImGui::Button(label);
    if (chosen) ImGui::PopStyleColor(2);
    return clicked && !chosen;
}

// The parts of each rendered frame, stacked from the bottom: the work of the
// render thread, then the two frame-overlap waits. The frame time and the GPU
// time are lines over them. Frames above the top of the plot are cut off.
void FramePlot(const char* id, const std::vector<DebugFrameSample>& frames, size_t count,
               float y_max_setting) {
    ImDrawList* draw_list = ImGui::GetWindowDrawList();
    const widgets::Palette& palette = widgets::GetPalette();
    const ImGuiStyle& style = ImGui::GetStyle();
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    const ImVec2 size(std::max(ImGui::GetContentRegionAvail().x, 1.0f), 170.0f);
    const ImVec2 frame_max(origin.x + size.x, origin.y + size.y);
    ImGui::InvisibleButton(id, size);
    const bool hovered = ImGui::IsItemHovered();
    draw_list->AddRectFilled(origin, frame_max, ImGui::GetColorU32(palette.plot_background),
                             style.FrameRounding);
    const ImU32 border = ImGui::GetColorU32(ImGuiCol_Border);

    const size_t n = std::min(count, frames.size());
    if (n < 2) {
        draw_list->AddText(ImVec2(origin.x + 6.0f, origin.y + 4.0f),
                           ImGui::GetColorU32(palette.dim), "no frames yet");
        draw_list->AddRect(origin, frame_max, border, style.FrameRounding);
        return;
    }
    const size_t first = frames.size() - n;
    if (y_max_setting <= 0.0f) {
        // The 99th percentile with headroom, never below two 120 Hz frames.
        y_max_setting = std::max(ComputeFrameStats(frames, n).p99_ms * 1.25f, 8.4f);
    }
    const float y_max = y_max_setting;
    const float sample_px = size.x / static_cast<float>(n);
    // Right edge of a sample.
    const auto x_of = [&](size_t i) {
        return frame_max.x - static_cast<float>(frames.size() - 1 - i) * sample_px;
    };
    const auto y_of = [&](float value) {
        return frame_max.y - std::clamp(value, 0.0f, y_max) / y_max * size.y;
    };

    // Refresh rate marks.
    static const float kRates[] = {240.0f, 144.0f, 120.0f, 60.0f, 30.0f};
    const ImU32 grid_color = ImGui::GetColorU32(palette.plot_grid);
    const ImU32 dim_color = ImGui::GetColorU32(palette.dim);
    for (const float rate : kRates) {
        const float ms = 1000.0f / rate;
        if (ms >= y_max) continue;
        const float y = y_of(ms);
        draw_list->AddLine(ImVec2(origin.x, y), ImVec2(frame_max.x, y), grid_color);
        const std::string label = std::format("{:g} Hz", rate);
        draw_list->AddText(
            ImVec2(frame_max.x - ImGui::CalcTextSize(label.c_str()).x - 4.0f, y + 2.0f),
            dim_color, label.c_str());
    }

    draw_list->PushClipRect(origin, frame_max, true);
    const ImU32 work_color = ImGui::GetColorU32(palette.work);
    const ImU32 rhi_wait_color = ImGui::GetColorU32(palette.rhi_wait);
    const ImU32 gpu_wait_color = ImGui::GetColorU32(palette.gpu_wait);
    const auto band = [&](size_t i, float low_a, float high_a, float low_b, float high_b,
                          ImU32 color) {
        draw_list->AddQuadFilled(ImVec2(x_of(i) - sample_px, y_of(low_a)),
                                 ImVec2(x_of(i) - sample_px, y_of(high_a)),
                                 ImVec2(x_of(i), y_of(high_b)),
                                 ImVec2(x_of(i), y_of(low_b)), color);
    };
    for (size_t i = first + 1; i < frames.size(); ++i) {
        const DebugFrameSample& previous = frames[i - 1];
        const DebugFrameSample& current = frames[i];
        const float a = previous.work_ms + previous.rhi_wait_ms;
        const float b = current.work_ms + current.rhi_wait_ms;
        band(i, 0.0f, previous.work_ms, 0.0f, current.work_ms, work_color);
        band(i, previous.work_ms, a, current.work_ms, b, rhi_wait_color);
        band(i, a, a + previous.gpu_wait_ms, b, b + current.gpu_wait_ms, gpu_wait_color);
    }

    static std::vector<ImVec2> line;
    const auto polyline = [&](bool gpu) {
        line.clear();
        for (size_t i = first; i < frames.size(); ++i) {
            const float value = gpu ? frames[i].gpu_ms : frames[i].frame_ms;
            if (value < 0.0f) continue;
            line.emplace_back(x_of(i) - sample_px * 0.5f, y_of(value));
        }
        if (line.size() >= 2) {
            draw_list->AddPolyline(line.data(), static_cast<int>(line.size()),
                                   ImGui::GetColorU32(gpu ? palette.gpu : palette.frame), 0, 1.5f);
        }
    };
    polyline(true);
    polyline(false);

    std::string tooltip;
    if (hovered) {
        const float mouse_x = ImGui::GetIO().MousePos.x;
        // The sample whose center is nearest to the mouse.
        const size_t index = std::clamp<size_t>(
            frames.size() - 1 - static_cast<size_t>((frame_max.x - mouse_x) / sample_px + 0.5f),
            first, frames.size() - 1);
        const DebugFrameSample& sample = frames[index];
        const float x = x_of(index) - sample_px * 0.5f;
        draw_list->AddLine(ImVec2(x, origin.y), ImVec2(x, frame_max.y),
                           ImGui::GetColorU32(palette.plot_cursor));
        const std::string gpu = sample.gpu_ms >= 0.0f
            ? std::format("{:.2f} ms", sample.gpu_ms)
            : std::string("not resolved yet");
        tooltip = std::format(
            "frame {}\nframe time {:.2f} ms\nrender thread {:.2f} ms\nwait RHI {:.2f} ms\n"
            "wait GPU {:.2f} ms\ngpu {}",
            sample.index, sample.frame_ms, sample.work_ms, sample.rhi_wait_ms,
            sample.gpu_wait_ms, gpu);
    }
    draw_list->PopClipRect();
    draw_list->AddRect(origin, frame_max, border, style.FrameRounding);
    if (hovered) ImGui::SetTooltip("%s", tooltip.c_str());
}

} // namespace

void DebugUi::DrawDebug(const DebugSnapshot& snapshot, bool interactive) {
    DebugState& debug = debug_;
    ImGui::SetNextWindowPos(ImVec2(8.0f, 40.0f), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(544.0f, 672.0f), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSizeConstraints(ImVec2(380.0f, 200.0f), ImVec2(FLT_MAX, FLT_MAX));
    const ImGuiWindowFlags flags =
        ImGuiWindowFlags_NoCollapse | (interactive ? 0 : ImGuiWindowFlags_NoInputs);
    if (!ImGui::Begin("Debug###debug", nullptr, flags)) {
        ImGui::End();
        return;
    }
    if (ImGui::BeginTabBar("debug_tabs", ImGuiTabBarFlags_FittingPolicyScroll)) {
        for (const DebugTabInfo& info : DebugTabInfos()) {
            const ImGuiTabItemFlags set_selected =
                debug.requested_tab == static_cast<int>(info.tab) ? ImGuiTabItemFlags_SetSelected : 0;
            if (!ImGui::BeginTabItem(info.label, nullptr, set_selected)) continue;
            switch (info.tab) {
            case DebugTab::kPerformance: DrawPerformanceTab(snapshot); break;
            case DebugTab::kStreaming: DrawStreamingTab(snapshot); break;
            case DebugTab::kRenderer: DrawRendererTab(snapshot); break;
            case DebugTab::kCamera: DrawCameraTab(snapshot); break;
            case DebugTab::kProfiler: DrawProfilerTab(snapshot); break;
            case DebugTab::kTerrain: DrawTerrainTab(snapshot); break;
            case DebugTab::kCommands: DrawCommandsTab(); break;
            }
            ImGui::EndTabItem();
        }
        debug.requested_tab = -1;
        ImGui::EndTabBar();
    }
    ImGui::End();
}

void DebugUi::DrawPerformanceTab(const DebugSnapshot& snapshot) {
    DebugState& debug = debug_;
    const widgets::Palette& palette = widgets::GetPalette();
    const DebugFrameTiming& frame = snapshot.frame;

    if (widgets::Section("Frame time")) {
        const FrameStats stats = ComputeFrameStats(debug.frames, debug.frame_plot_count);
        const ImVec4 fps_color = RateColor(frame.fps, palette);
        Row("fps", std::format("{:.1f}", frame.fps),
            "Frames the render thread rendered per second: an exponential average over the\n"
            "frames that rendered the scene.",
            &debug.trend_fps, &fps_color);
        Row("mean fps", std::format("{:.1f}   frame {:.2f} ms", FpsOf(stats.mean_ms), stats.mean_ms),
            "Mean frame time over the frames in the plot below.");
        Row("1% low", std::format("{:.1f}   frame {:.2f} ms", FpsOf(stats.p99_ms), stats.p99_ms),
            "The frame time that one frame in a hundred exceeds, over the frames in the plot.");
        Row("worst frame", std::format("{:.2f} ms", stats.max_ms),
            "The longest frame in the plot. Its height in the plot is cut off at the top.");
        Row("slow frames", std::format("{} of {}", stats.slow_frames, stats.count),
            "Frames in the plot that took more than twice the median frame.");

        FramePlot("##frame_plot", debug.frames, debug.frame_plot_count, debug.frame_plot_y_max);
        LegendItem(palette.work, "render thread");
        ImGui::SameLine();
        LegendItem(palette.rhi_wait, "wait RHI");
        ImGui::SameLine();
        LegendItem(palette.gpu_wait, "wait GPU");
        ImGui::SameLine();
        LegendItem(palette.frame, "frame time");
        ImGui::SameLine();
        LegendItem(palette.gpu, "gpu");

        ImGui::TextDisabled("window");
        ImGui::SameLine();
        static const size_t kWindows[] = {120, 240, 600};
        for (const size_t count : kWindows) {
            const std::string label = std::format("{}", count);
            if (ChoiceButton(label.c_str(), debug.frame_plot_count == count)) {
                debug.frame_plot_count = count;
            }
            ImGui::SameLine();
        }
        ImGui::TextDisabled("top");
        ImGui::SameLine();
        if (ChoiceButton("auto", debug.frame_plot_y_max <= 0.0f)) debug.frame_plot_y_max = 0.0f;
        ImGui::SameLine();
        static const float kTops[] = {8.4f, 16.7f, 33.4f, 100.0f};
        for (const float top : kTops) {
            const std::string label = std::format("{:g} ms", top);
            if (ChoiceButton(label.c_str(), debug.frame_plot_y_max == top)) {
                debug.frame_plot_y_max = top;
            }
            ImGui::SameLine();
        }
        ImGui::NewLine();
    }

    if (widgets::Section("Trend, last 60 s")) {
        const TimeSeries* fps_series[] = {&debug.trend_fps};
        const char* fps_names[] = {"fps"};
        const ImVec4 fps_colors[] = {palette.accent};
        widgets::TimePlot("##trend_fps", ImVec2(0.0f, 80.0f), fps_series, fps_names, fps_colors, 1,
                          0.0f, FLT_MAX, true, "%.0f");
        const TimeSeries* ms_series[] = {&debug.trend_frame_raw_ms, &debug.trend_frame_ms,
                                         &debug.trend_gpu_ms, &debug.trend_rhi_wait_ms,
                                         &debug.trend_gpu_wait_ms};
        const char* ms_names[] = {"every frame", "frame (average)", "gpu", "wait RHI", "wait GPU"};
        const ImVec4 ms_colors[] = {palette.dim, palette.frame, palette.gpu, palette.rhi_wait,
                                    palette.gpu_wait};
        widgets::TimePlot("##trend_ms", ImVec2(0.0f, 110.0f), ms_series, ms_names, ms_colors, 5,
                          0.0f, FLT_MAX, true, "%.1f");
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
            ImGui::SetTooltip(
                "Milliseconds per frame. The band of the first series spans the shortest and\n"
                "the longest frame of each tenth of a second, so stutters show as spikes.");
        }
    }

    if (widgets::Section("GPU sections", false)) {
        ImGui::SliderInt("rows", &debug.gpu_section_count, 4, 48);
        const auto& sections = snapshot.gpu_sections;
        if (!sections || sections->empty()) {
            ImGui::TextDisabled("no GPU timestamps yet");
        } else {
            const int count = std::min(debug.gpu_section_count, static_cast<int>(sections->size()));
            float max_ms = 0.0f;
            float total_ms = 0.0f;
            for (const DebugGpuSection& section : *sections) {
                max_ms = std::max(max_ms, section.ms);
                total_ms += section.ms;
            }
            if (ImGui::BeginTable("gpu_sections", 3,
                                  ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV)) {
                ImGui::TableSetupColumn("section", ImGuiTableColumnFlags_WidthStretch, 3.0f);
                ImGui::TableSetupColumn("ms", ImGuiTableColumnFlags_WidthFixed, 64.0f);
                ImGui::TableSetupColumn("share", ImGuiTableColumnFlags_WidthStretch, 2.0f);
                ImGui::TableHeadersRow();
                for (int i = 0; i < count; ++i) {
                    const DebugGpuSection& section = (*sections)[i];
                    ImGui::TableNextRow();
                    ImGui::TableNextColumn();
                    ImGui::TextUnformatted(section.name.c_str());
                    const bool hovered = ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip);
                    ImGui::TableNextColumn();
                    ImGui::Text("%.3f", section.ms);
                    ImGui::TableNextColumn();
                    widgets::Bar(section.ms / std::max(max_ms, 1.0e-6f), palette.gpu);
                    if (hovered) {
                        ImGui::SetTooltip(
                            "%s\n%.3f ms, %.1f%% of the timestamped GPU time of the frame",
                            section.name.c_str(), section.ms,
                            100.0f * section.ms / std::max(total_ms, 1.0e-6f));
                    }
                }
                ImGui::EndTable();
            }
            ImGui::TextDisabled("timestamped GPU time of the frame: %.2f ms in %zu sections",
                                total_ms, sections->size());
        }
    }

    if (widgets::Section("Averages of the render loop", false)) {
        Row("frame", std::format("{:.2f} ms", frame.frame_ms),
            "From the start of one rendered frame to the start of the next.",
            &debug.trend_frame_ms, &palette.frame);
        Row("render thread", std::format("{:.2f} ms", frame.work_ms),
            "Work of the render thread per frame, up to the frame-overlap wait:\n"
            "command dispatch, the render graph and its recording.",
            &debug.trend_work_ms, &palette.work);
        Row("wait RHI", std::format("{:.2f} ms", frame.rhi_wait_ms),
            "The frame-overlap wait for the RHI thread to finish the previous frame.",
            nullptr, &palette.rhi_wait);
        Row("wait GPU", std::format("{:.2f} ms", frame.gpu_wait_ms),
            "The frame-overlap wait for the GPU to finish the previous frame.",
            nullptr, &palette.gpu_wait);
        Row("gpu", std::format("{:.2f} ms", frame.gpu_ms),
            "GPU time from the first to the last timestamp of the frame's graph.",
            &debug.trend_gpu_ms, &palette.gpu);
        Row("frames in the plot", std::to_string(debug.frames.size()),
            "Rendered frames kept for the frame-time plot, at most 600.");
    }
}

void DebugUi::DrawStreamingTab(const DebugSnapshot& snapshot) {
    DebugState& debug = debug_;
    const widgets::Palette& palette = widgets::GetPalette();
    const DebugStreamingSnapshot& s = snapshot.streaming;

    if (widgets::Section("Gameplay thread")) {
        const std::string age = s.stream_age_ms == UINT64_MAX
            ? std::string("not streaming")
            : widgets::FormatSeconds(static_cast<double>(s.stream_age_ms) / 1000.0);
        Row("streaming for", age,
            "Time since the first streaming tick after the macro terrain was published.");
        Row("tick", widgets::FormatCount(s.tick_index), "Gameplay ticks since startup, 60 per second.");
        Row("chunks tracked", widgets::FormatCount(s.registry_chunks),
            "Chunks the chunk registry tracks, loaded or on their way.", &debug.st_registry);
        Row("envelope", widgets::FormatCount(s.envelope_chunks),
            "Chunks the streaming envelope wants around the player.", &debug.st_envelope);
        Row("chunks ready, total", widgets::FormatCount(s.chunks_ready_total),
            "Chunks that reached the ready state since startup.");
        Row("dirty", widgets::FormatCount(s.dirty_chunks), "Chunks whose mesh has to be rebuilt.");
        Row("mesh requests", widgets::FormatCount(s.mesh_requests),
            "Chunks that wait for a worker thread to build their mesh.");
        Row("meshes in flight", widgets::FormatCount(s.meshes_in_flight),
            "Chunk meshes that a worker thread is building.", &debug.st_meshes);
        Row("uploads pending", widgets::FormatCount(s.pending_uploads),
            "Finished chunk meshes that wait to cross to the render thread.", &debug.st_uploads);
        Row("removals pending", widgets::FormatCount(s.pending_removals),
            "Unloaded chunks whose renderer-side record is about to be destroyed.");
        Row("unloads pending", widgets::FormatCount(s.pending_unloads),
            "Chunks in their grace period before they unload.");
    }

    if (widgets::Section("LFC generation service")) {
        Row("units in flight", widgets::FormatCount(s.lfc_jobs),
            "Generation units the service has handed to the task system.",
            &debug.st_lfc_jobs);
        Row("units queued", widgets::FormatCount(s.lfc_queued),
            "Generation units waiting in the queue of the service.");
        Row("nodes deferred", widgets::FormatCount(s.lfc_deferred),
            "Nodes with units that wait for room in the queue.");
        Row("nodes in cache", widgets::FormatCount(s.lfc_cached_nodes),
            "LFC nodes the service holds.", &debug.st_lfc_cached);
        Row("final, this session", std::format("{} leaves and nodes",
                                               widgets::FormatCount(s.lfc_chunks_generated)),
            "L0 leaves and L1+ nodes that became final in this session.");
        Row("nodes per second", std::format("{:.1f}", debug.st_generated.Mean()),
            "LFC nodes that became final per second, mean of the last 60 s.",
            &debug.st_generated);
        Row("commands pending", widgets::FormatCount(s.lfc_pending_commands),
            "Commands that wait to be sent to the render thread.");
        Row("archive hits", std::format("{} exact, {} LOD", widgets::FormatCount(s.lfc_exact_hits),
                                        widgets::FormatCount(s.lfc_lod_hits)),
            "Nodes and leaves that the archive already held.");
        Row("archive misses", widgets::FormatCount(s.lfc_exact_misses),
            "Exact chunks that were not in the archive and had to be generated.");
    }

    if (widgets::Section("Plot, last 60 s")) {
        static const char* kNames[] = {"chunks tracked", "envelope", "uploads pending",
                                       "meshes in flight", "units in flight", "nodes in cache"};
        TimeSeries* const series[] = {&debug.st_registry, &debug.st_envelope, &debug.st_uploads,
                                      &debug.st_meshes, &debug.st_lfc_jobs, &debug.st_lfc_cached};
        TimeSeries* selected[6] = {};
        const char* selected_names[6] = {};
        ImVec4 selected_colors[6];
        int selected_count = 0;
        for (int i = 0; i < 6; ++i) {
            const uint32_t bit = 1u << i;
            bool on = (debug.stream_plot_mask & bit) != 0;
            if (ImGui::Checkbox(kNames[i], &on)) {
                debug.stream_plot_mask = on ? (debug.stream_plot_mask | bit)
                                            : (debug.stream_plot_mask & ~bit);
            }
            if (i < 5) ImGui::SameLine();
            if (on && selected_count < 6) {
                selected[selected_count] = series[i];
                selected_names[selected_count] = kNames[i];
                selected_colors[selected_count] = palette.series[selected_count];
                ++selected_count;
            }
        }
        if (selected_count > 0) {
            widgets::TimePlot("##stream_plot", ImVec2(0.0f, 130.0f), selected, selected_names,
                              selected_colors, selected_count, 0.0f, FLT_MAX, true, "%.0f");
        }
    }
}

void DebugUi::DrawRendererTab(const DebugSnapshot& snapshot) {
    DebugState& debug = debug_;
    const widgets::Palette& palette = widgets::GetPalette();
    const DebugRenderSnapshot& r = snapshot.render;

    if (widgets::Section("Exact chunks, VC and TFC")) {
        Row("resident", widgets::FormatCount(r.chunks_resident),
            "Exact chunks whose geometry is on the GPU.");
        Row("resident VC / TFC", std::format("{} / {}", widgets::FormatCount(r.chunks_resident_vc),
                                             widgets::FormatCount(r.chunks_resident_tfc)),
            "Resident exact chunks in the visual class and the far class.");
        if (r.chunks_resident > 0) {
            const float share = static_cast<float>(r.chunks_resident_vc) /
                                static_cast<float>(r.chunks_resident);
            widgets::Bar(share, palette.accent);
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
                ImGui::SetTooltip("Share of the resident exact chunks that are VC: %.1f%%",
                                  100.0f * share);
            }
        }
        Row("uploading", widgets::FormatCount(r.chunks_uploading),
            "Exact chunks whose upload to the GPU is under way.");
        Row("host only", widgets::FormatCount(r.chunks_host_only),
            "Exact chunks that hold geometry on the CPU but not on the GPU.");
        Row("evicting", widgets::FormatCount(r.chunks_evicting),
            "Exact chunks whose GPU geometry is being released.");
        Row("uploads, total", std::format("{} started, {} published",
                                          widgets::FormatCount(r.uploads_started),
                                          widgets::FormatCount(r.uploads_published)),
            "Chunk uploads started and finished since startup.");
        Row("evicted, total", widgets::FormatCount(r.chunks_evicted),
            "Exact chunks whose GPU geometry was released since startup.");
        Row("deferred uploads", widgets::FormatCount(r.deferred_uploads),
            "Uploads that the renderer put back because of allocation pressure.");
        const size_t peak = std::max({r.chunks_host_bytes, r.chunks_resident_bytes,
                                      r.chunks_pending_bytes, size_t{1}});
        Row("host memory", widgets::FormatBytes(r.chunks_host_bytes),
            "Geometry of the exact chunks on the CPU.");
        widgets::Bar(static_cast<float>(static_cast<double>(r.chunks_host_bytes) / peak),
                     palette.work);
        Row("GPU memory", widgets::FormatBytes(r.chunks_resident_bytes),
            "Geometry of the exact chunks on the GPU.");
        widgets::Bar(static_cast<float>(static_cast<double>(r.chunks_resident_bytes) / peak),
                     palette.gpu);
        Row("pending memory", widgets::FormatBytes(r.chunks_pending_bytes),
            "Geometry of the exact chunks that is being uploaded.");
        widgets::Bar(static_cast<float>(static_cast<double>(r.chunks_pending_bytes) / peak),
                     palette.warning);
    }

    if (widgets::Section("Raster draws of the exact chunks")) {
        Row("opaque draws", widgets::FormatCount(r.vc_opaque_draws),
            "Indirect draws per frame for the subchunks that hold opaque triangles only.\n"
            "Back faces are culled.", &debug.st_opaque_draws, &palette.frame);
        Row("masked draws", widgets::FormatCount(r.vc_masked_draws),
            "Indirect draws per frame for the subchunks that hold a non-opaque triangle.\n"
            "The pixel shader tests the alpha of the atlas texel; back faces are drawn.",
            &debug.st_masked_draws, &palette.gpu);
        const uint32_t total = r.vc_opaque_draws + r.vc_masked_draws;
        if (total > 0) {
            widgets::Bar(static_cast<float>(r.vc_masked_draws) / static_cast<float>(total),
                         palette.gpu);
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
                ImGui::SetTooltip("Share of the draws that take the masked path.");
            }
        }
    }

    if (widgets::Section("LFC nodes")) {
        Row("registered", widgets::FormatCount(r.lfc_registered),
            "LFC nodes the renderer knows.");
        Row("host", widgets::FormatCount(r.lfc_host),
            "LFC nodes that hold data on the CPU.");
        Row("uploading", widgets::FormatCount(r.lfc_uploading),
            "LFC nodes whose upload is under way.");
        Row("resident", widgets::FormatCount(r.lfc_resident),
            "LFC nodes that hold data on the GPU.");
        Row("empty", widgets::FormatCount(r.lfc_empty),
            "LFC nodes whose current data is valid and empty.");
        Row("raster", widgets::FormatCount(r.lfc_raster),
            "LFC nodes that the raster selection of this frame uses.");
        Row("ray tracing", widgets::FormatCount(r.lfc_rt),
            "LFC nodes that the ray tracing selection of this frame uses.");
        Row("fallbacks", std::format("{} raster, {} ray tracing",
                                     widgets::FormatCount(r.lfc_raster_fallback),
                                     widgets::FormatCount(r.lfc_rt_fallback)),
            "Selected nodes that are not ready and show an ancestor instead.");
        Row("occluded", widgets::FormatCount(r.lfc_raster_occluded),
            "Raster nodes that the depth test of the previous frame hid.");
        Row("requests pending", widgets::FormatCount(r.lfc_pending_requests),
            "Node requests that wait to reach the generation service.");
        Row("host memory", widgets::FormatBytes(r.lfc_host_bytes), "LFC data on the CPU.");
        Row("GPU memory", widgets::FormatBytes(r.lfc_resident_bytes), "LFC data on the GPU.");
        Row("pending memory", widgets::FormatBytes(r.lfc_pending_bytes),
            "LFC data that is being uploaded.");
    }

    if (widgets::Section("LFC nodes by level")) {
        if (ImGui::BeginTable("lfc_levels", 6,
                              ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV)) {
            ImGui::TableSetupColumn("level");
            ImGui::TableSetupColumn("cell");
            ImGui::TableSetupColumn("registered");
            ImGui::TableSetupColumn("resident");
            ImGui::TableSetupColumn("raster");
            ImGui::TableSetupColumn("ray tracing");
            ImGui::TableHeadersRow();
            for (size_t level = 0; level < DebugRenderSnapshot::kLfcLevels; ++level) {
                const uint32_t registered = r.lfc_registered_by_level[level];
                const uint32_t resident = r.lfc_resident_by_level[level];
                const uint32_t raster = r.lfc_raster_by_level[level];
                const uint32_t rt = r.lfc_rt_by_level[level];
                if (registered == 0 && level > 3) continue;
                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                ImGui::Text("L%zu", level);
                ImGui::TableNextColumn();
                ImGui::TextDisabled("%d m", 1 << level);
                ImGui::TableNextColumn();
                ImGui::Text("%u", registered);
                ImGui::TableNextColumn();
                ImGui::Text("%u", resident);
                ImGui::TableNextColumn();
                ImGui::Text("%u", raster);
                ImGui::TableNextColumn();
                ImGui::Text("%u", rt);
            }
            ImGui::EndTable();
        }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
            ImGui::SetTooltip(
                "A node of level L covers cells of 2^L meters.\n"
                "Levels up to 3 are always listed.");
        }
    }

    if (widgets::Section("Render controls")) {
        if (snapshot.render_suspended) {
            if (ImGui::Button("Resume")) {
                if (on_toggle_suspend) on_toggle_suspend();
            }
        } else if (ImGui::Button("Suspend")) {
            if (on_toggle_suspend) on_toggle_suspend();
        }
        ImGui::SameLine();
        if (ImGui::Button("Step 1") && on_step) on_step(1);
        ImGui::SameLine();
        if (ImGui::Button("Step 10") && on_step) on_step(10);
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
            ImGui::SetTooltip("Render that many frames while suspended.");
        }
        if (ImGui::Button("Reload shaders")) {
            if (on_reload_shaders) on_reload_shaders();
        }
        ImGui::SameLine();
        if (ImGui::Button("Dump diagnostics")) {
            if (on_dump_diagnostics) on_dump_diagnostics();
        }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
            ImGui::SetTooltip(
                "Print camera, streaming, shell and upload diagnostics and the longest\n"
                "GPU sections to the console. Same as: mc debug dump");
        }
        if (snapshot.render_suspended) {
            ImGui::SameLine();
            ImGui::TextColored(palette.warning, "rendering suspended");
        }
    }
}

void DebugUi::DrawCameraTab(const DebugSnapshot& snapshot) {
    DebugState& debug = debug_;
    const DebugCameraSnapshot& camera = snapshot.camera;

    if (widgets::Section("Pose")) {
        Row("position", std::format("({:.2f}, {:.2f}, {:.2f})", camera.position.x,
                                    camera.position.y, camera.position.z),
            "Position of the player, in meters.");
        Row("yaw, pitch", std::format("{:.1f}, {:.1f} deg", camera.yaw_degrees, camera.pitch_degrees),
            "View angles. Forward is\n(cos(pitch) sin(yaw), sin(pitch), -cos(pitch) cos(yaw)).");
        Row("field of view", std::format("{:.1f} deg", camera.fov_y_degrees), "Vertical field of view.");
        Row("near, far", std::format("{:.3f}, {:.1f} m", camera.near_plane, camera.far_plane),
            "Near and far plane of the camera.");
        if (ImGui::Button("Copy position")) {
            ImGui::SetClipboardText(std::format("{:.2f} {:.2f} {:.2f}", camera.position.x,
                                                camera.position.y, camera.position.z)
                                        .c_str());
        }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
            ImGui::SetTooltip("Copy \"x y z\" to the clipboard, as mc player tp takes it.");
        }
    }

    if (widgets::Section("Teleport")) {
        double* position = debug.teleport_position;
        ImGui::SetNextItemWidth(96.0f);
        ImGui::InputDouble("x", &position[0], 0.0, 0.0, "%.1f");
        ImGui::SetNextItemWidth(96.0f);
        ImGui::SameLine();
        ImGui::InputDouble("y", &position[1], 0.0, 0.0, "%.1f");
        ImGui::SetNextItemWidth(96.0f);
        ImGui::SameLine();
        const bool go = ImGui::InputDouble("z", &position[2], 0.0, 0.0, "%.1f",
                                           ImGuiInputTextFlags_EnterReturnsTrue);
        ImGui::SameLine();
        const bool button = ImGui::Button("Teleport");
        if ((go || button) && on_teleport) {
            on_teleport(glm::dvec3(position[0], position[1], position[2]), std::nullopt,
                        std::nullopt);
        }
    }

    if (widgets::Section("Bookmarks")) {
        ImGui::SetNextItemWidth(std::max(ImGui::GetContentRegionAvail().x - 70.0f, 60.0f));
        const bool save_enter = ImGui::InputText("##bookmark_name", &debug.bookmark_name,
                                                 ImGuiInputTextFlags_EnterReturnsTrue);
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
            ImGui::SetTooltip("A name for the next bookmark. Empty picks a numbered name.");
        }
        ImGui::SameLine();
        const bool save_button = ImGui::Button("Save");
        if ((save_enter || save_button) && on_save_bookmark) {
            on_save_bookmark(debug.bookmark_name);
            debug.bookmark_name.clear();
        }

        if (snapshot.bookmark_names.empty()) {
            ImGui::TextDisabled("no bookmarks");
        }
        if (ImGui::BeginTable("bookmarks", 4, ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV)) {
            ImGui::TableSetupColumn("name", ImGuiTableColumnFlags_WidthStretch, 2.0f);
            ImGui::TableSetupColumn("position", ImGuiTableColumnFlags_WidthStretch, 3.0f);
            ImGui::TableSetupColumn("##actions", ImGuiTableColumnFlags_WidthFixed, 164.0f);
            ImGui::TableSetupColumn("##delete", ImGuiTableColumnFlags_WidthFixed, 52.0f);
            ImGui::TableHeadersRow();
            for (size_t i = 0; i < snapshot.bookmark_names.size(); ++i) {
                const std::string& name = snapshot.bookmark_names[i];
                ImGui::PushID(static_cast<int>(i));
                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                ImGui::TextUnformatted(name.empty() ? "(unnamed)" : name.c_str());
                ImGui::TableNextColumn();
                if (i < snapshot.bookmark_positions.size()) {
                    const glm::dvec3& position = snapshot.bookmark_positions[i];
                    ImGui::Text("({:.1f}, {:.1f}, {:.1f})", position.x, position.y, position.z);
                }
                ImGui::TableNextColumn();
                ImGui::BeginDisabled(!on_apply_bookmark);
                if (ImGui::SmallButton("Apply") && on_apply_bookmark) on_apply_bookmark(i);
                ImGui::EndDisabled();
                ImGui::SameLine();
                ImGui::BeginDisabled(!on_update_bookmark);
                if (ImGui::SmallButton("Update") && on_update_bookmark) on_update_bookmark(i);
                ImGui::EndDisabled();
                ImGui::TableNextColumn();
                ImGui::BeginDisabled(!on_delete_bookmark);
                if (ImGui::SmallButton("Delete") && on_delete_bookmark) on_delete_bookmark(i);
                ImGui::EndDisabled();
                ImGui::PopID();
            }
            ImGui::EndTable();
        }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
            ImGui::SetTooltip(
                "Apply moves the player to the bookmark. Update stores the current pose\n"
                "under the name. Saved camera poses live in macromc_config.json.");
        }
    }
}

} // namespace macromc::ui
