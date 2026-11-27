/*
 * Created: 2026/11/27
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "widgets.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <vector>

namespace macromc::ui::widgets {

namespace {

// A run of consecutive buckets of a time series, merged for drawing.
struct Point {
    // Center of the run, in buckets counted from the oldest filled one.
    float center_bucket = 0.0f;
    float last = 0.0f;
    float min = 0.0f;
    float max = 0.0f;
};

// Merges the buckets of `series` into at most `max_points` points.
void Resample(const TimeSeries& series, size_t max_points, std::vector<Point>& out) {
    out.clear();
    const size_t count = series.Count();
    if (count == 0) return;
    const size_t capacity = std::max<size_t>(max_points, 1);
    const size_t run = std::max<size_t>((count + capacity - 1) / capacity, 1);
    for (size_t begin = 0; begin < count; begin += run) {
        const size_t end = std::min(begin + run, count);
        Point point;
        point.min = FLT_MAX;
        point.max = -FLT_MAX;
        for (size_t i = begin; i < end; ++i) {
            const TimeSeries::Bucket& bucket = series.At(i);
            point.last = bucket.last;
            point.min = std::min(point.min, bucket.min);
            point.max = std::max(point.max, bucket.max);
        }
        point.center_bucket = static_cast<float>((begin + end) * 0.5);
        out.push_back(point);
    }
}

// Screen x of a point. The newest bucket ends at the right edge; what is
// older lies left of it, one `bucket_px` per bucket.
float PointX(const Point& point, size_t filled, float bucket_px, float right) {
    return right - (static_cast<float>(filled) - point.center_bucket) * bucket_px;
}

} // namespace

const Palette& GetPalette() {
    static const Palette palette;
    return palette;
}

bool ToggleButton(const char* label, bool* enabled) {
    const bool on = *enabled;
    if (on) {
        ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_TabSelected));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImGui::GetStyleColorVec4(ImGuiCol_TabHovered));
    }
    const bool clicked = ImGui::Button(label);
    if (on) ImGui::PopStyleColor(2);
    if (clicked) *enabled = !*enabled;
    return clicked;
}

void LegendSwatch(ImU32 color, const char* name) {
    ImDrawList* draw_list = ImGui::GetWindowDrawList();
    const ImVec2 cursor = ImGui::GetCursorScreenPos();
    const float height = ImGui::GetTextLineHeight();
    draw_list->AddRectFilled(ImVec2(cursor.x, cursor.y + height * 0.25f),
                             ImVec2(cursor.x + 7.0f, cursor.y + height * 0.75f), color);
    ImGui::SetCursorScreenPos(ImVec2(cursor.x + 11.0f, cursor.y));
    ImGui::TextUnformatted(name);
}

bool Section(const char* title, bool open) {
    return ImGui::CollapsingHeader(title, open ? ImGuiTreeNodeFlags_DefaultOpen : 0);
}

void MetricRow(const char* label, const char* value, const char* tooltip,
               const TimeSeries* sparkline, const ImVec4* value_color) {
    const ImGuiStyle& style = ImGui::GetStyle();
    const float spark_width = sparkline ? 64.0f : 0.0f;
    // Right edge of the content, in window coordinates, without a scrollbar.
    const float right = ImGui::GetWindowWidth() - style.WindowPadding.x -
                        (ImGui::GetScrollMaxY() > 0.0f ? style.ScrollbarSize : 0.0f);
    const float value_width = ImGui::CalcTextSize(value).x;

    ImGui::BeginGroup();
    ImGui::AlignTextToFramePadding();
    ImGui::TextDisabled("%s", label);
    if (value_color) ImGui::PushStyleColor(ImGuiCol_Text, *value_color);
    ImGui::SameLine(std::max(ImGui::GetCursorPosX(),
                             right - spark_width - (sparkline ? style.ItemSpacing.x : 0.0f) -
                                 value_width));
    ImGui::TextUnformatted(value);
    if (value_color) ImGui::PopStyleColor();
    if (sparkline) {
        ImGui::SameLine();
        Sparkline(*sparkline, ImVec2(spark_width, ImGui::GetFrameHeight()), GetPalette().accent);
    }
    ImGui::EndGroup();
    if (tooltip && ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
        ImGui::SetTooltip("%s", tooltip);
    }
}

void Sparkline(const TimeSeries& series, const ImVec2& size, const ImVec4& color,
               float y_min, float y_max) {
    ImDrawList* draw_list = ImGui::GetWindowDrawList();
    const Palette& palette = GetPalette();
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    const ImVec2 frame_size(std::max(size.x, 1.0f), std::max(size.y, 1.0f));
    const ImVec2 frame_max(origin.x + frame_size.x, origin.y + frame_size.y);
    ImGui::Dummy(frame_size);
    draw_list->AddRectFilled(origin, frame_max, ImGui::GetColorU32(palette.plot_background), 2.0f);
    const size_t count = series.Count();
    if (count < 2) return;
    if (y_max <= y_min) {
        series.Range(y_min, y_max);
        if (y_max <= y_min) y_max = y_min + 1.0f;
    }
    std::vector<Point> points;
    Resample(series, static_cast<size_t>(frame_size.x) + 1, points);
    const float bucket_px = frame_size.x / static_cast<float>(count);
    std::vector<ImVec2> line;
    line.reserve(points.size());
    for (const Point& point : points) {
        line.emplace_back(PointX(point, count, bucket_px, frame_max.x),
                          frame_max.y - (point.last - y_min) / (y_max - y_min) * frame_size.y);
    }
    draw_list->PushClipRect(origin, frame_max, true);
    // The area under the line, one quad per run.
    const ImU32 band = ImGui::GetColorU32(ImVec4(color.x, color.y, color.z, color.w * 0.16f));
    for (size_t i = 0; i + 1 < line.size(); ++i) {
        draw_list->AddQuadFilled(line[i], line[i + 1],
                                 ImVec2(line[i + 1].x, frame_max.y),
                                 ImVec2(line[i].x, frame_max.y), band);
    }
    draw_list->AddPolyline(line.data(), static_cast<int>(line.size()),
                           ImGui::GetColorU32(color), 0, 1.0f);
    draw_list->PopClipRect();
}

void TimePlot(const char* id, const ImVec2& size, const TimeSeries* const* series,
              const char* const* names, const ImVec4* colors, int count,
              float y_min, float y_max, bool include_zero, const char* value_format) {
    ImDrawList* draw_list = ImGui::GetWindowDrawList();
    const ImGuiStyle& style = ImGui::GetStyle();
    const Palette& palette = GetPalette();
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    const ImVec2 frame_size(size.x > 0.0f ? size.x : ImGui::GetContentRegionAvail().x,
                            std::max(size.y > 0.0f ? size.y : 90.0f, 1.0f));
    const ImVec2 frame_max(origin.x + frame_size.x, origin.y + frame_size.y);
    ImGui::InvisibleButton(id, frame_size);
    const bool hovered = ImGui::IsItemHovered();
    draw_list->AddRectFilled(origin, frame_max, ImGui::GetColorU32(palette.plot_background),
                             style.FrameRounding);

    float low = FLT_MAX;
    float high = -FLT_MAX;
    bool any = false;
    for (int s = 0; s < count; ++s) {
        float series_low = 0.0f;
        float series_high = 0.0f;
        if (!series[s] || !series[s]->Range(series_low, series_high)) continue;
        low = std::min(low, series_low);
        high = std::max(high, series_high);
        any = true;
    }
    if (!any) {
        draw_list->AddText(ImVec2(origin.x + 6.0f, origin.y + 4.0f),
                           ImGui::GetColorU32(palette.dim), "no data yet");
        return;
    }
    // A caller that passes the whole float range leaves the range to the data.
    const bool auto_range = y_max <= y_min || y_max >= FLT_MAX;
    if (auto_range) {
        y_min = include_zero ? std::min(low, 0.0f) : low;
        y_max = high;
        if (y_max <= y_min) {
            y_max = y_min + (std::abs(y_min) > 0.0f ? std::abs(y_min) * 0.1f : 1.0f);
        }
        const float pad = (y_max - y_min) * 0.08f;
        y_max += pad;
        if (!include_zero) y_min -= pad;
    }
    const auto y_of = [&](float value) {
        return frame_max.y - (value - y_min) / (y_max - y_min) * frame_size.y;
    };

    // Grid and labels.
    const float step = NiceStep(y_max - y_min, 4);
    const ImU32 grid_color = ImGui::GetColorU32(palette.plot_grid);
    char label[64];
    for (float value = std::ceil(y_min / step) * step; value <= y_max; value += step) {
        const float y = y_of(value);
        draw_list->AddLine(ImVec2(origin.x, y), ImVec2(frame_max.x, y), grid_color);
        std::snprintf(label, sizeof label, value_format, value);
        draw_list->AddText(ImVec2(origin.x + 4.0f, y + 2.0f),
                           ImGui::GetColorU32(palette.dim), label);
    }
    draw_list->PushClipRect(origin, frame_max, true);

    const size_t max_points = static_cast<size_t>(frame_size.x) + 1;
    std::vector<Point> points;
    std::vector<ImVec2> line;

    // The run under the mouse, counted in the first series that has data.
    int hover_run = -1;
    if (hovered) {
        for (int s = 0; s < count && hover_run < 0; ++s) {
            if (!series[s] || series[s]->Count() == 0) continue;
            Resample(*series[s], max_points, points);
            const float bucket_px = frame_size.x / static_cast<float>(series[s]->BucketCount());
            float best = FLT_MAX;
            for (size_t i = 0; i < points.size(); ++i) {
                const float distance = std::abs(PointX(points[i], series[s]->Count(), bucket_px,
                                                       frame_max.x) -
                                                ImGui::GetIO().MousePos.x);
                if (distance < best) {
                    best = distance;
                    hover_run = static_cast<int>(i);
                }
            }
        }
    }

    for (int s = 0; s < count; ++s) {
        const TimeSeries* current = series[s];
        if (!current || current->Count() == 0) continue;
        Resample(*current, max_points, points);
        const float bucket_px = frame_size.x / static_cast<float>(current->BucketCount());
        line.clear();
        for (const Point& point : points) {
            line.emplace_back(PointX(point, current->Count(), bucket_px, frame_max.x),
                              y_of(point.last));
        }
        // The spread of the samples inside each run, under the line.
        const ImU32 band = ImGui::GetColorU32(ImVec4(colors[s].x, colors[s].y, colors[s].z,
                                                     colors[s].w * 0.20f));
        for (size_t i = 0; i + 1 < line.size(); ++i) {
            draw_list->AddQuadFilled(ImVec2(line[i].x, y_of(points[i].min)),
                                     ImVec2(line[i + 1].x, y_of(points[i + 1].min)),
                                     ImVec2(line[i + 1].x, y_of(points[i + 1].max)),
                                     ImVec2(line[i].x, y_of(points[i].max)), band);
        }
        draw_list->AddPolyline(line.data(), static_cast<int>(line.size()),
                               ImGui::GetColorU32(colors[s]), 0, 1.5f);
    }

    std::string tooltip;
    float hover_seconds = 0.0f;
    if (hover_run >= 0) {
        bool marker_drawn = false;
        for (int s = 0; s < count; ++s) {
            const TimeSeries* current = series[s];
            if (!current || current->Count() == 0) continue;
            Resample(*current, max_points, points);
            if (hover_run >= static_cast<int>(points.size())) continue;
            const Point& point = points[hover_run];
            const float bucket_px = frame_size.x / static_cast<float>(current->BucketCount());
            const float x = PointX(point, current->Count(), bucket_px, frame_max.x);
            if (!marker_drawn) {
                draw_list->AddLine(ImVec2(x, origin.y), ImVec2(x, frame_max.y),
                                   ImGui::GetColorU32(palette.plot_cursor));
                marker_drawn = true;
            }
            draw_list->AddCircleFilled(ImVec2(x, y_of(point.last)), 3.0f,
                                       ImGui::GetColorU32(colors[s]));
            char value[64];
            std::snprintf(value, sizeof value, value_format, point.last);
            char low_text[48];
            std::snprintf(low_text, sizeof low_text, value_format, point.min);
            char high_text[48];
            std::snprintf(high_text, sizeof high_text, value_format, point.max);
            tooltip += std::string(names ? names[s] : "") + " " + value + "  (" + low_text +
                       " .. " + high_text + ")\n";
            hover_seconds = (static_cast<float>(current->Count()) - point.center_bucket) *
                            current->BucketSeconds();
        }
    }
    draw_list->PopClipRect();
    draw_list->AddRect(origin, frame_max, ImGui::GetColorU32(ImGuiCol_Border), style.FrameRounding);
    if (hover_run >= 0) {
        char when[48];
        std::snprintf(when, sizeof when, "%.1f s ago", hover_seconds);
        ImGui::SetTooltip("%s%s", tooltip.c_str(), when);
    }

    // Legend.
    const float text_height = ImGui::GetTextLineHeight();
    for (int s = 0; s < count; ++s) {
        if (s > 0) ImGui::SameLine();
        const ImVec2 cursor = ImGui::GetCursorScreenPos();
        draw_list->AddRectFilled(ImVec2(cursor.x, cursor.y + text_height * 0.25f),
                                 ImVec2(cursor.x + 7.0f, cursor.y + text_height * 0.75f),
                                 ImGui::GetColorU32(colors[s]));
        ImGui::SetCursorScreenPos(ImVec2(cursor.x + 11.0f, cursor.y));
        ImGui::TextUnformatted(names ? names[s] : "");
    }
}

void Bar(float fraction, const ImVec4& color, float height) {
    ImDrawList* draw_list = ImGui::GetWindowDrawList();
    const ImGuiStyle& style = ImGui::GetStyle();
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    const ImVec2 size(std::max(ImGui::GetContentRegionAvail().x, 1.0f),
                      height > 0.0f ? height : ImGui::GetFrameHeight());
    ImGui::Dummy(size);
    fraction = std::clamp(fraction, 0.0f, 1.0f);
    draw_list->AddRectFilled(origin, ImVec2(origin.x + size.x, origin.y + size.y),
                             ImGui::GetColorU32(ImGuiCol_FrameBg), style.FrameRounding);
    if (fraction > 0.0f) {
        draw_list->AddRectFilled(origin,
                                 ImVec2(origin.x + std::max(size.x * fraction, 2.0f),
                                        origin.y + size.y),
                                 ImGui::GetColorU32(color), style.FrameRounding);
    }
}

std::string FormatBytes(size_t bytes) {
    static const char* kUnits[] = {"B", "KiB", "MiB", "GiB", "TiB"};
    double value = static_cast<double>(bytes);
    int unit = 0;
    while (value >= 1024.0 && unit < 4) {
        value /= 1024.0;
        ++unit;
    }
    char buffer[48];
    if (unit == 0) {
        std::snprintf(buffer, sizeof buffer, "%llu B", static_cast<unsigned long long>(bytes));
    } else {
        std::snprintf(buffer, sizeof buffer, value >= 100.0 ? "%.0f %s" : "%.2f %s", value,
                      kUnits[unit]);
    }
    return buffer;
}

std::string FormatCount(uint64_t value) {
    std::string digits = std::to_string(value);
    std::string out;
    for (size_t i = 0; i < digits.size(); ++i) {
        if (i > 0 && (digits.size() - i) % 3 == 0) out += ',';
        out += digits[i];
    }
    return out;
}

std::string FormatSeconds(double seconds) {
    if (!(seconds >= 0.0)) return "-";
    char buffer[48];
    if (seconds < 60.0) {
        std::snprintf(buffer, sizeof buffer, "%.1fs", seconds);
        return buffer;
    }
    const uint64_t total = static_cast<uint64_t>(seconds + 0.5);
    const uint64_t hours = total / 3600;
    const uint64_t minutes = (total % 3600) / 60;
    const uint64_t rest = total % 60;
    if (hours > 0) {
        std::snprintf(buffer, sizeof buffer, "%lluh%02llum", static_cast<unsigned long long>(hours),
                      static_cast<unsigned long long>(minutes));
    } else {
        std::snprintf(buffer, sizeof buffer, "%llum%02llus",
                      static_cast<unsigned long long>(minutes), static_cast<unsigned long long>(rest));
    }
    return buffer;
}

float NiceStep(float range, int target_ticks) {
    if (!(range > 0.0f) || target_ticks <= 0) return 1.0f;
    const float rough = range / static_cast<float>(target_ticks);
    const float base = std::pow(10.0f, std::floor(std::log10(rough)));
    const float fraction = rough / base;
    const float nice = fraction < 1.5f ? 1.0f : fraction < 3.5f ? 2.0f : fraction < 7.5f ? 5.0f : 10.0f;
    return nice * base;
}

} // namespace macromc::ui::widgets
