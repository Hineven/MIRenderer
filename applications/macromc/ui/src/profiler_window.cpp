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

} // namespace

void DebugUi::DrawProfilerTab(const DebugSnapshot& snapshot) {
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
