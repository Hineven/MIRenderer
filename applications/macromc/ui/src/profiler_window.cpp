/*
 * Created: 2026/11/27
 * Author:  hineven
 * See LICENSE for licensing.
 */

// The profiler tab: the metrics of the CPU profiler, the value of the last
// interval with its history, and a plot of the pinned ones.

#include <imgui.h>
#include <imgui_stdlib.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cfloat>
#include <format>
#include <string>
#include <vector>

#include "ui/debug_ui.h"
#include "widgets.h"

namespace macromc::ui {

namespace {

std::string ToLower(std::string text) {
    for (char& c : text) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return text;
}

// Case-insensitive substring test; an empty needle matches everything.
bool Contains(const std::string& text, const std::string& lower_needle) {
    if (lower_needle.empty()) return true;
    const auto equal = [](char a, char b) {
        return std::tolower(static_cast<unsigned char>(a)) == b;
    };
    return std::search(text.begin(), text.end(), lower_needle.begin(), lower_needle.end(), equal) !=
           text.end();
}

std::string FormatDuration(float milliseconds) {
    if (milliseconds >= 1.0f) return std::format("{:.2f} ms", milliseconds);
    return std::format("{:.1f} us", milliseconds * 1000.0f);
}

bool IsPinned(const std::vector<std::string>& pinned, const std::string& name) {
    return std::find(pinned.begin(), pinned.end(), name) != pinned.end();
}

void TogglePin(std::vector<std::string>& pinned, const std::string& name) {
    if (const auto it = std::find(pinned.begin(), pinned.end(), name); it != pinned.end()) {
        pinned.erase(it);
    } else {
        pinned.push_back(name);
    }
}

enum RendererWorkPart : size_t {
    kWorkCommand = 0,
    kWorkRenderer,
    kWorkCompile,
    kWorkExecute,
    kWorkOtherCallback,
    kWorkOtherThread,
    kWorkPartCount,
};

using RendererWorkParts = std::array<float, kWorkPartCount>;
using CpuProfile = mi::RendererViewCpuProfile;

// The top-level parts do not overlap. The detailed renderer timers below may
// nest and must not be stacked.
RendererWorkParts SplitRendererWork(const DebugFrameSample& sample) {
    const CpuProfile& cpu = sample.renderer_cpu;
    RendererWorkParts parts {};
    parts[kWorkCommand] = std::max(sample.command_drain_ms, 0.0f);
    parts[kWorkRenderer] = std::max(cpu.renderer_total_ms, 0.0f);
    parts[kWorkCompile] = std::max(cpu.graph_compile_ms, 0.0f);
    parts[kWorkExecute] = std::max(cpu.graph_execute_ms, 0.0f);
    parts[kWorkOtherCallback] = std::max(sample.render_callback_ms - cpu.renderer_total_ms
        - cpu.graph_compile_ms - cpu.graph_execute_ms, 0.0f);
    parts[kWorkOtherThread] = std::max(sample.work_ms - sample.command_drain_ms
        - sample.render_callback_ms, 0.0f);
    return parts;
}

float ReadWork(const DebugFrameSample& sample) { return sample.work_ms; }
float ReadCommand(const DebugFrameSample& sample) { return sample.command_drain_ms; }
float ReadCallback(const DebugFrameSample& sample) { return sample.render_callback_ms; }
float ReadOtherCallback(const DebugFrameSample& sample) {
    return SplitRendererWork(sample)[kWorkOtherCallback];
}
float ReadOtherThread(const DebugFrameSample& sample) {
    return SplitRendererWork(sample)[kWorkOtherThread];
}

template <float CpuProfile::*Member>
float ReadCpu(const DebugFrameSample& sample) {
    return sample.renderer_cpu.*Member;
}

using SectionReader = float (*)(const DebugFrameSample&);

struct SectionStats {
    float latest = 0.0f;
    float mean = 0.0f;
    float p99 = 0.0f;
    float max = 0.0f;
    const DebugFrameSample* max_frame = nullptr;
};

SectionStats ComputeSectionStats(const std::vector<DebugFrameSample>& frames, size_t count,
                                 SectionReader read) {
    SectionStats stats;
    const size_t n = std::min(count, frames.size());
    if (n == 0) return stats;
    const size_t first = frames.size() - n;
    stats.latest = read(frames.back());
    stats.max_frame = &frames[first];
    double sum = 0.0;
    std::vector<float> sorted;
    sorted.reserve(n);
    for (size_t i = first; i < frames.size(); ++i) {
        const float value = read(frames[i]);
        sum += value;
        sorted.push_back(value);
        if (value > stats.max) {
            stats.max = value;
            stats.max_frame = &frames[i];
        }
    }
    std::sort(sorted.begin(), sorted.end());
    stats.mean = static_cast<float>(sum / static_cast<double>(n));
    stats.p99 = sorted[std::min(n - 1, n * 99 / 100)];
    return stats;
}

bool RendererChoiceButton(const char* label, bool chosen) {
    if (chosen) {
        ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_TabSelected));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered,
                              ImGui::GetStyleColorVec4(ImGuiCol_TabHovered));
    }
    const bool clicked = ImGui::SmallButton(label);
    if (chosen) ImGui::PopStyleColor(2);
    return clicked && !chosen;
}

void RendererWorkPlot(const char* id, const std::vector<DebugFrameSample>& frames, size_t count,
                      float y_max_setting) {
    const widgets::Palette& palette = widgets::GetPalette();
    const ImGuiStyle& style = ImGui::GetStyle();
    ImDrawList* draw_list = ImGui::GetWindowDrawList();
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    const ImVec2 size(std::max(ImGui::GetContentRegionAvail().x, 1.0f), 140.0f);
    const ImVec2 frame_max(origin.x + size.x, origin.y + size.y);
    ImGui::InvisibleButton(id, size);
    const bool hovered = ImGui::IsItemHovered();
    draw_list->AddRectFilled(origin, frame_max, ImGui::GetColorU32(palette.plot_background),
                             style.FrameRounding);
    const ImU32 border = ImGui::GetColorU32(ImGuiCol_Border);

    const size_t n = std::min(count, frames.size());
    if (n == 0) {
        draw_list->AddText(ImVec2(origin.x + 6.0f, origin.y + 4.0f),
                           ImGui::GetColorU32(palette.dim), "no rendered frames yet");
        draw_list->AddRect(origin, frame_max, border, style.FrameRounding);
        return;
    }
    const size_t first = frames.size() - n;
    if (y_max_setting <= 0.0f) {
        y_max_setting = std::max(ComputeSectionStats(frames, n, ReadWork).p99 * 1.25f, 1.0f);
    }
    const float y_max = y_max_setting;
    const float sample_px = size.x / static_cast<float>(n);
    const auto y_of = [&](float value) {
        return frame_max.y - std::clamp(value, 0.0f, y_max) / y_max * size.y;
    };

    const float grid_step = widgets::NiceStep(y_max, 4);
    for (float ms = grid_step; ms < y_max; ms += grid_step) {
        const float y = y_of(ms);
        draw_list->AddLine(ImVec2(origin.x, y), ImVec2(frame_max.x, y),
                           ImGui::GetColorU32(palette.plot_grid));
        const std::string label = std::format("{:g} ms", ms);
        draw_list->AddText(ImVec2(origin.x + 4.0f, y - ImGui::GetTextLineHeight() - 1.0f),
                           ImGui::GetColorU32(palette.dim), label.c_str());
    }

    const std::array<ImU32, kWorkPartCount> colors = {
        ImGui::GetColorU32(palette.series[1]), ImGui::GetColorU32(palette.series[0]),
        ImGui::GetColorU32(palette.series[2]), ImGui::GetColorU32(palette.series[3]),
        ImGui::GetColorU32(palette.series[4]), ImGui::GetColorU32(palette.dim),
    };
    draw_list->PushClipRect(origin, frame_max, true);
    for (size_t i = first; i < frames.size(); ++i) {
        const RendererWorkParts parts = SplitRendererWork(frames[i]);
        const float x0 = origin.x + static_cast<float>(i - first) * sample_px;
        const float x1 = origin.x + static_cast<float>(i - first + 1) * sample_px;
        float accumulated = 0.0f;
        for (size_t part = 0; part < parts.size(); ++part) {
            const float y0 = y_of(accumulated);
            accumulated += parts[part];
            const float y1 = y_of(accumulated);
            if (y0 > y1) {
                draw_list->AddRectFilled(ImVec2(x0, y1), ImVec2(std::max(x1, x0 + 1.0f), y0),
                                         colors[part]);
            }
        }
    }

    std::string tooltip;
    if (hovered) {
        const float mouse_x = ImGui::GetIO().MousePos.x;
        const size_t offset = std::clamp<size_t>(
            static_cast<size_t>((mouse_x - origin.x) / sample_px), 0, n - 1);
        const size_t index = first + offset;
        const DebugFrameSample& sample = frames[index];
        const RendererWorkParts parts = SplitRendererWork(sample);
        const float x = origin.x + (static_cast<float>(offset) + 0.5f) * sample_px;
        draw_list->AddLine(ImVec2(x, origin.y), ImVec2(x, frame_max.y),
                           ImGui::GetColorU32(palette.plot_cursor));
        tooltip = std::format(
            "frame #{}\nrender thread work {:.3f} ms\ncommand dispatch {:.3f} ms\n"
            "Renderer::Render {:.3f} ms\ngraph compile {:.3f} ms\ngraph execute {:.3f} ms\n"
            "other callback {:.3f} ms\nother render thread {:.3f} ms",
            sample.index, sample.work_ms, parts[kWorkCommand], parts[kWorkRenderer],
            parts[kWorkCompile], parts[kWorkExecute], parts[kWorkOtherCallback],
            parts[kWorkOtherThread]);
    }
    draw_list->PopClipRect();
    draw_list->AddRect(origin, frame_max, border, style.FrameRounding);
    if (hovered) ImGui::SetTooltip("%s", tooltip.c_str());
}

enum class ActivityKind : uint8_t {
    kNone,
    kLfcResolve,
    kBlasBuild,
    kBlasCache,
    kPtlas,
};

struct RendererSection {
    const char* name;
    int depth;
    SectionReader read;
    ActivityKind activity;
    const char* description;
};

std::string ActivityText(const DebugFrameSample& sample, ActivityKind kind) {
    const CpuProfile& cpu = sample.renderer_cpu;
    switch (kind) {
    case ActivityKind::kNone:
        return {};
    case ActivityKind::kLfcResolve:
        return std::format("{} target visits, {} published visits, {} emitted nodes",
                           widgets::FormatCount(cpu.giga_voxel_lfc_target_visits),
                           widgets::FormatCount(cpu.giga_voxel_lfc_published_visits),
                           widgets::FormatCount(cpu.giga_voxel_lfc_emitted_nodes));
    case ActivityKind::kBlasBuild:
        return std::format("{} BLAS builds", widgets::FormatCount(cpu.giga_voxel_blas_build_count));
    case ActivityKind::kBlasCache:
        return std::format("{} downloads ({}), {} restores ({})",
                           widgets::FormatCount(cpu.giga_voxel_blas_download_count),
                           widgets::FormatBytes(cpu.giga_voxel_blas_download_bytes),
                           widgets::FormatCount(cpu.giga_voxel_blas_restore_count),
                           widgets::FormatBytes(cpu.giga_voxel_blas_restore_bytes));
    case ActivityKind::kPtlas:
        return std::format("{} writes, {} updates, {} dirty partitions, {} rebuilds, {} full rewrites",
                           widgets::FormatCount(cpu.ptlas_write_instance_count),
                           widgets::FormatCount(cpu.ptlas_update_instance_count),
                           widgets::FormatCount(cpu.ptlas_dirty_partition_count),
                           widgets::FormatCount(cpu.ptlas_full_rebuild_count),
                           widgets::FormatCount(cpu.ptlas_full_rewrite_count));
    }
    return {};
}

} // namespace

void DebugUi::DrawRendererThreadProfile() {
    if (!widgets::Section("Renderer thread")) {
        debug_.renderer_profile_scroll_top = true;
        return;
    }
    DebugState& debug = debug_;
    if (debug.frames.empty()) {
        ImGui::TextDisabled("no rendered scene frames yet");
        return;
    }

    static const RendererSection kSections[] = {
        {"render thread work", 0, ReadWork, ActivityKind::kNone,
         "Work before the frame-overlap waits."},
        {"command dispatch", 1, ReadCommand, ActivityKind::kNone,
         "Gameplay commands, deferred upload retries and shell lifecycle."},
        {"render callback", 1, ReadCallback, ActivityKind::kNone,
         "Scene recording, UI, exports, graph compilation and execution."},
        {"Renderer::Render", 2, ReadCpu<&CpuProfile::renderer_total_ms>, ActivityKind::kNone,
         "Total synchronous Renderer::Render time."},
        {"renderable update", 3, ReadCpu<&CpuProfile::renderable_update_ms>, ActivityKind::kNone,
         "Dirty and transform-dirty renderable updates."},
        {"chunk streaming", 4, ReadCpu<&CpuProfile::giga_voxel_chunk_streaming_ms>,
         ActivityKind::kNone, "Exact-chunk streaming, including its nested sections."},
        {"chunk stats", 5, ReadCpu<&CpuProfile::giga_voxel_chunk_stats_ms>, ActivityKind::kNone,
         "Exact-chunk statistics refresh."},
        {"BLAS cache", 5, ReadCpu<&CpuProfile::giga_voxel_blas_cache_ms>, ActivityKind::kBlasCache,
         "Serialized BLAS downloads and host-cache restores."},
        {"LFC streaming", 4, ReadCpu<&CpuProfile::giga_voxel_lfc_streaming_ms>,
         ActivityKind::kNone, "LFC streaming, including its nested sections."},
        {"prepare", 5, ReadCpu<&CpuProfile::giga_voxel_lfc_prepare_ms>, ActivityKind::kNone,
         "Build the resolver input and node flags."},
        {"resolve", 5, ReadCpu<&CpuProfile::giga_voxel_lfc_resolve_ms>, ActivityKind::kLfcResolve,
         "Raster and ray-tracing LOD resolution."},
        {"target", 6, ReadCpu<&CpuProfile::giga_voxel_lfc_target_ms>, ActivityKind::kNone,
         "Target coverage traversal, nested in resolve."},
        {"published", 6, ReadCpu<&CpuProfile::giga_voxel_lfc_published_ms>, ActivityKind::kNone,
         "Published coverage traversal, nested in resolve."},
        {"emit", 6, ReadCpu<&CpuProfile::giga_voxel_lfc_emit_ms>, ActivityKind::kNone,
         "Resolve-output emission, nested in resolve."},
        {"node pass", 5, ReadCpu<&CpuProfile::giga_voxel_lfc_node_pass_ms>, ActivityKind::kNone,
         "Selection marks and generation requests, including their nested sections."},
        {"marks", 6, ReadCpu<&CpuProfile::giga_voxel_lfc_marks_ms>, ActivityKind::kNone,
         "Node-position mark propagation, nested in node pass."},
        {"requests", 6, ReadCpu<&CpuProfile::giga_voxel_lfc_requests_ms>, ActivityKind::kNone,
         "Generation-request emission, nested in node pass."},
        {"upload / budgets", 5, ReadCpu<&CpuProfile::giga_voxel_lfc_upload_ms>,
         ActivityKind::kNone, "Budget enforcement, eviction and upload dispatch."},
        {"stats", 5, ReadCpu<&CpuProfile::giga_voxel_lfc_stats_ms>, ActivityKind::kNone,
         "LFC streaming-statistics refresh."},
        {"BLAS build", 4, ReadCpu<&CpuProfile::giga_voxel_blas_build_ms>, ActivityKind::kBlasBuild,
         "Dirty chunk BLAS construction, including the detailed operations below."},
        {"size query", 5, ReadCpu<&CpuProfile::giga_voxel_blas_size_query_ms>, ActivityKind::kNone,
         "BLAS build-size queries, nested in BLAS build."},
        {"resource create", 5, ReadCpu<&CpuProfile::giga_voxel_blas_resource_create_ms>,
         ActivityKind::kNone, "BLAS resource creation, including AS and scratch creation."},
        {"AS create", 6, ReadCpu<&CpuProfile::giga_voxel_blas_as_create_ms>, ActivityKind::kNone,
         "Acceleration-structure allocation, nested in resource create."},
        {"scratch create", 6, ReadCpu<&CpuProfile::giga_voxel_blas_scratch_create_ms>,
         ActivityKind::kNone, "Scratch-buffer allocation, nested in resource create."},
        {"command record", 5, ReadCpu<&CpuProfile::giga_voxel_blas_command_record_ms>,
         ActivityKind::kNone, "BLAS build-command recording, nested in BLAS build."},
        {"visible AABB", 4, ReadCpu<&CpuProfile::giga_voxel_visible_aabb_ms>, ActivityKind::kNone,
         "Visible-chunk aggregate AABB rebuild."},
        {"RT instance sync", 3, ReadCpu<&CpuProfile::rt_instance_sync_ms>, ActivityKind::kNone,
         "Combined renderable-local and renderer-wide RT instance synchronization."},
        {"PTLAS write", 3, ReadCpu<&CpuProfile::ptlas_write_ms>, ActivityKind::kPtlas,
         "PTLAS planning, instance packing and resource creation."},
        {"draw registry sync", 3, ReadCpu<&CpuProfile::draw_registry_sync_ms>, ActivityKind::kNone,
         "Persistent draw-record synchronization."},
        {"draw transform upload", 3, ReadCpu<&CpuProfile::draw_transform_upload_ms>,
         ActivityKind::kNone, "GigaVoxel draw-transform upload preparation."},
        {"graph compile", 2, ReadCpu<&CpuProfile::graph_compile_ms>, ActivityKind::kNone,
         "MacroMCFrame render-graph compilation."},
        {"graph execute", 2, ReadCpu<&CpuProfile::graph_execute_ms>, ActivityKind::kNone,
         "MacroMCFrame render-graph execution and command recording."},
        {"other callback", 2, ReadOtherCallback, ActivityKind::kNone,
         "Render callback minus Renderer::Render, graph compile and graph execute."},
        {"other render thread", 1, ReadOtherThread, ActivityKind::kNone,
         "Function-queue drain, async streamer tick, debug snapshots and LFC request publication."},
    };
    static const char* const kWorkNames[kWorkPartCount] = {
        "commands", "renderer", "compile", "execute", "other callback", "other thread",
    };

    const size_t count = std::min(debug.renderer_frame_count, debug.frames.size());
    ImGui::TextDisabled("%zu scene frames; suspended display keeps this view frozen.", count);
    ImGui::TextDisabled("window");
    ImGui::SameLine();
    for (const size_t window : {size_t{120}, size_t{240}, size_t{600}}) {
        const std::string label = std::to_string(window);
        if (RendererChoiceButton(label.c_str(), debug.renderer_frame_count == window)) {
            debug.renderer_frame_count = window;
        }
        ImGui::SameLine();
    }
    ImGui::TextDisabled("top");
    ImGui::SameLine();
    if (RendererChoiceButton("auto", debug.renderer_plot_y_max <= 0.0f)) {
        debug.renderer_plot_y_max = 0.0f;
    }
    ImGui::SameLine();
    for (const float top : {4.0f, 8.4f, 16.7f, 33.4f, 100.0f}) {
        const std::string label = std::format("{:g}", top);
        if (RendererChoiceButton(label.c_str(), debug.renderer_plot_y_max == top)) {
            debug.renderer_plot_y_max = top;
        }
        ImGui::SameLine();
    }
    ImGui::NewLine();

    RendererWorkPlot("##renderer_work_plot", debug.frames, count, debug.renderer_plot_y_max);
    const widgets::Palette& palette = widgets::GetPalette();
    const ImVec4 work_colors[kWorkPartCount] = {
        palette.series[1], palette.series[0], palette.series[2],
        palette.series[3], palette.series[4], palette.dim,
    };
    for (size_t i = 0; i < kWorkPartCount; ++i) {
        widgets::LegendSwatch(ImGui::GetColorU32(work_colors[i]), kWorkNames[i]);
        if (i + 1 < kWorkPartCount) ImGui::SameLine();
    }
    ImGui::TextDisabled("Top-level stack is non-overlapping; nested rows overlap. Times are ms.");

    std::vector<SectionStats> stats;
    stats.reserve(std::size(kSections));
    for (const RendererSection& section : kSections) {
        stats.push_back(ComputeSectionStats(debug.frames, count, section.read));
    }

    const ImGuiTableFlags flags = ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV |
                                  ImGuiTableFlags_ScrollY | ImGuiTableFlags_SizingFixedFit;
    if (ImGui::BeginTable("renderer_cpu_sections", 6, flags, ImVec2(0.0f, 280.0f))) {
        ImGui::TableSetupColumn("section", ImGuiTableColumnFlags_WidthStretch, 3.0f);
        ImGui::TableSetupColumn("latest", ImGuiTableColumnFlags_WidthFixed, 56.0f);
        ImGui::TableSetupColumn("mean", ImGuiTableColumnFlags_WidthFixed, 56.0f);
        ImGui::TableSetupColumn("p99", ImGuiTableColumnFlags_WidthFixed, 56.0f);
        ImGui::TableSetupColumn("max", ImGuiTableColumnFlags_WidthFixed, 56.0f);
        ImGui::TableSetupColumn("max frame", ImGuiTableColumnFlags_WidthFixed, 68.0f);
        ImGui::TableSetupScrollFreeze(0, 1);
        ImGui::TableHeadersRow();
        if (debug.renderer_profile_scroll_top) {
            ImGui::SetScrollY(0.0f);
            debug.renderer_profile_scroll_top = false;
        }

        for (size_t i = 0; i < std::size(kSections); ++i) {
            const RendererSection& section = kSections[i];
            const SectionStats& value = stats[i];
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::Indent(static_cast<float>(section.depth) * 11.0f);
            ImGui::TextUnformatted(section.name);
            const bool hovered = ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip);
            ImGui::Unindent(static_cast<float>(section.depth) * 11.0f);
            ImGui::TableNextColumn();
            ImGui::Text("%.3f", value.latest);
            ImGui::TableNextColumn();
            ImGui::Text("%.3f", value.mean);
            ImGui::TableNextColumn();
            ImGui::Text("%.3f", value.p99);
            ImGui::TableNextColumn();
            ImGui::Text("%.3f", value.max);
            ImGui::TableNextColumn();
            ImGui::Text("#%llu", static_cast<unsigned long long>(value.max_frame->index));
            if (hovered) {
                std::string tooltip = std::format("{}\nAll times are milliseconds per rendered frame.",
                                                  section.description);
                const DebugFrameSample& latest = debug.frames.back();
                if (const std::string activity = ActivityText(latest, section.activity);
                    !activity.empty()) {
                    tooltip += "\nlatest: " + activity;
                }
                if (value.max_frame && value.max_frame->index != latest.index) {
                    if (const std::string activity = ActivityText(*value.max_frame, section.activity);
                        !activity.empty()) {
                        tooltip += std::format("\nmax frame #{}: {}", value.max_frame->index, activity);
                    }
                }
                ImGui::SetTooltip("%s", tooltip.c_str());
            }
        }
        ImGui::EndTable();
    }
}

void DebugUi::DrawProfilerTab(const DebugSnapshot& snapshot) {
    DrawRendererThreadProfile();

    DebugState& debug = debug_;
    const widgets::Palette& palette = widgets::GetPalette();
    const std::string filter = ToLower(debug.profiler_filter);

    // The metrics in name order, narrowed by the filter.
    std::vector<const DebugMetric*> metrics;
    if (snapshot.metrics) {
        for (const DebugMetric& metric : *snapshot.metrics) {
            if (Contains(metric.name, filter)) metrics.push_back(&metric);
        }
        std::sort(metrics.begin(), metrics.end(),
                  [](const DebugMetric* a, const DebugMetric* b) { return a->name < b->name; });
    }

    ImGui::SetNextItemWidth(220.0f);
    ImGui::InputTextWithHint("##profiler_filter", "filter by name", &debug.profiler_filter);
    ImGui::SameLine();
    if (ImGui::Button("Reset")) {
        if (on_reset_profiler) on_reset_profiler();
    }
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
        ImGui::SetTooltip("Clear every metric of the CPU profiler. Same as: mc profiler reset");
    }
    ImGui::TextDisabled("%zu of %zu metrics, ten times a second; hover a row for details.",
                        metrics.size(), snapshot.metrics ? snapshot.metrics->size() : 0);

    if (widgets::Section("Pinned")) {
        const TimeSeries* series[8] = {};
        const char* names[8] = {};
        ImVec4 colors[8];
        int count = 0;
        for (const std::string& name : debug.pinned) {
            if (count >= 8) break;
            const auto track = debug.metrics.find(name);
            if (track == debug.metrics.end() || track->second.series.Empty()) continue;
            series[count] = &track->second.series;
            names[count] = name.c_str();
            colors[count] = palette.series[count % 6];
            ++count;
        }
        if (count > 0) {
            widgets::TimePlot("##pinned_plot", ImVec2(0.0f, 140.0f), series, names, colors, count,
                              0.0f, FLT_MAX, false, "%.3f");
        }
        for (const std::string& name : debug.pinned) {
            if (ImGui::SmallButton(std::format("unpin##{}", name).c_str())) {
                TogglePin(debug.pinned, name);
                break;
            }
            ImGui::SameLine(0.0f, 4.0f);
            ImGui::TextUnformatted(name.c_str());
        }
        if (debug.pinned.empty()) {
            ImGui::TextDisabled("Pin metrics in the table below to plot their last 60 s here.");
        }
    }

    // The table fills the rest of the tab.
    const ImGuiTableFlags flags = ImGuiTableFlags_Resizable | ImGuiTableFlags_RowBg |
                                  ImGuiTableFlags_BordersInnerV | ImGuiTableFlags_ScrollY |
                                  ImGuiTableFlags_SizingStretchProp;
    const float height = std::max(ImGui::GetContentRegionAvail().y, 80.0f);
    if (ImGui::BeginTable("metrics", 5, flags, ImVec2(0.0f, height))) {
        ImGui::TableSetupColumn("pin", ImGuiTableColumnFlags_WidthFixed, 36.0f);
        ImGui::TableSetupColumn("metric", ImGuiTableColumnFlags_WidthStretch, 3.0f);
        ImGui::TableSetupColumn("value", ImGuiTableColumnFlags_WidthFixed, 72.0f);
        ImGui::TableSetupColumn("per second", ImGuiTableColumnFlags_WidthFixed, 60.0f);
        ImGui::TableSetupColumn("last 60 s", ImGuiTableColumnFlags_WidthFixed, 80.0f);
        ImGui::TableSetupScrollFreeze(0, 1);
        ImGui::TableHeadersRow();

        const float spark_height = ImGui::GetTextLineHeight() + 4.0f;
        for (const DebugMetric* metric : metrics) {
            const auto track = debug.metrics.find(metric->name);
            const bool tracked = track != debug.metrics.end() && !track->second.series.Empty();
            const bool pinned = IsPinned(debug.pinned, metric->name);

            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            const std::string pin_label = std::format("{}##{}", pinned ? "unpin" : "pin", metric->name);
            if (ImGui::SmallButton(pin_label.c_str())) {
                TogglePin(debug.pinned, metric->name);
            }
            ImGui::TableNextColumn();
            if (pinned) {
                ImGui::TextColored(palette.accent, "%s", metric->name.c_str());
            } else {
                ImGui::TextUnformatted(metric->name.c_str());
            }
            const bool hovered = ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip);

            // The value of the last interval, its rate, and the interval's
            // place in the last minute.
            ImGui::TableNextColumn();
            if (tracked) {
                const MetricTrack& state = track->second;
                switch (metric->type) {
                case DebugMetricType::kTimer:
                    ImGui::TextUnformatted(FormatDuration(state.interval).c_str());
                    break;
                case DebugMetricType::kCounter:
                    ImGui::Text("%.2f", state.interval);
                    break;
                case DebugMetricType::kGauge:
                    ImGui::Text("%llu", static_cast<unsigned long long>(metric->value));
                    break;
                }
            } else {
                ImGui::TextDisabled("-");
            }
            ImGui::TableNextColumn();
            if (tracked && metric->type == DebugMetricType::kTimer) {
                ImGui::Text("%.0f calls", track->second.rate);
            } else {
                ImGui::TextDisabled("-");
            }
            ImGui::TableNextColumn();
            if (tracked) {
                widgets::Sparkline(track->second.series, ImVec2(72.0f, spark_height),
                                   pinned ? palette.accent : palette.series[0]);
            } else {
                ImGui::TextDisabled("waiting");
            }

            if (hovered) {
                std::string tooltip;
                switch (metric->type) {
                case DebugMetricType::kTimer:
                    tooltip = "timer: the duration of a code region\n"
                              "value: its mean duration over the last interval\n"
                              "per second: its calls over the last interval";
                    break;
                case DebugMetricType::kCounter:
                    tooltip = "counter: a total that only grows\n"
                              "value: its growth per second over the last interval";
                    break;
                case DebugMetricType::kGauge:
                    tooltip = "gauge: an instantaneous value\nvalue: the latest one";
                    break;
                }
                if (tracked) {
                    const MetricTrack& state = track->second;
                    float low = 0.0f;
                    float high = 0.0f;
                    state.series.Range(low, high);
                    tooltip += std::format("\n\nlast 60 s: mean {:.3f}, lowest {:.3f}, highest {:.3f}",
                                           state.series.Mean(), low, high);
                }
                if (metric->type == DebugMetricType::kTimer) {
                    tooltip += std::format("\nsince reset: {} calls, {}",
                                           widgets::FormatCount(metric->call_count),
                                           widgets::FormatSeconds(
                                               static_cast<double>(metric->total_ns) / 1.0e9));
                    if (metric->call_count > 0) {
                        tooltip += std::format("\nshortest {}, longest {}",
                                               FormatDuration(static_cast<float>(metric->min_ns) / 1.0e6f),
                                               FormatDuration(static_cast<float>(metric->max_ns) / 1.0e6f));
                    }
                } else if (metric->type == DebugMetricType::kCounter) {
                    tooltip += "\nsince reset: " + widgets::FormatCount(metric->value);
                }
                ImGui::SetTooltip("%s", tooltip.c_str());
            }
        }
        ImGui::EndTable();
    }
}

} // namespace macromc::ui
