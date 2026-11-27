/*
 * Created: 2026/11/27
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_UI_WIDGETS_H
#define MACROMC_UI_WIDGETS_H

// Private to the ui module: drawing helpers shared by the debug windows.

#include <cfloat>
#include <cstddef>
#include <cstdint>
#include <string>

#include <imgui.h>

#include "ui/time_series.h"

namespace macromc::ui::widgets {

// Colors of the debug windows that are not ImGui style colors.
struct Palette {
    ImVec4 text = ImVec4(0.90f, 0.90f, 0.92f, 1.00f);
    ImVec4 dim = ImVec4(0.58f, 0.58f, 0.62f, 1.00f);
    ImVec4 warning = ImVec4(1.00f, 0.78f, 0.30f, 1.00f);
    ImVec4 error = ImVec4(1.00f, 0.42f, 0.42f, 1.00f);
    ImVec4 accent = ImVec4(0.42f, 0.80f, 1.00f, 1.00f);
    ImVec4 good = ImVec4(0.45f, 0.85f, 0.50f, 1.00f);
    // Parts of a frame of the render loop.
    ImVec4 frame = ImVec4(0.95f, 0.95f, 0.95f, 1.00f);
    ImVec4 work = ImVec4(0.42f, 0.80f, 1.00f, 1.00f);
    ImVec4 rhi_wait = ImVec4(0.72f, 0.52f, 0.95f, 1.00f);
    ImVec4 gpu_wait = ImVec4(0.95f, 0.62f, 0.30f, 1.00f);
    ImVec4 gpu = ImVec4(0.95f, 0.40f, 0.55f, 1.00f);
    // Generic series.
    ImVec4 series[6] = {
        ImVec4(0.42f, 0.80f, 1.00f, 1.00f), ImVec4(1.00f, 0.70f, 0.30f, 1.00f),
        ImVec4(0.50f, 0.88f, 0.50f, 1.00f), ImVec4(0.90f, 0.50f, 0.95f, 1.00f),
        ImVec4(0.95f, 0.45f, 0.50f, 1.00f), ImVec4(0.85f, 0.85f, 0.55f, 1.00f),
    };
    ImVec4 plot_background = ImVec4(0.05f, 0.05f, 0.07f, 1.00f);
    ImVec4 plot_grid = ImVec4(0.22f, 0.22f, 0.27f, 1.00f);
    ImVec4 plot_cursor = ImVec4(1.00f, 1.00f, 1.00f, 0.55f);
};
const Palette& GetPalette();

// A button that stays highlighted while `enabled` is true.
bool ToggleButton(const char* label, bool* enabled);

// A color square with a name, for the line under a plot. `color` is packed
// as the pixels of UiImage.
void LegendSwatch(ImU32 color, const char* name);

// A collapsible section of a tab.
bool Section(const char* title, bool open = true);

// "label  value  [sparkline]" on one row, with a tooltip over the whole row.
void MetricRow(const char* label, const char* value, const char* tooltip,
               const TimeSeries* sparkline = nullptr,
               const ImVec4* value_color = nullptr);

// One-line chart without axes. `y_min` and `y_max` of FLT_MAX scale to the data.
void Sparkline(const TimeSeries& series, const ImVec2& size, const ImVec4& color,
               float y_min = FLT_MAX, float y_max = FLT_MAX);

// A chart of time series over one y range, with a grid, a legend and a
// tooltip for the bucket under the mouse. `y_max` of FLT_MAX, or not above
// `y_min`, scales the range to the data; the lower bound then stays at zero
// when `include_zero` is set. `colors` holds one entry per series.
void TimePlot(const char* id, const ImVec2& size, const TimeSeries* const* series,
              const char* const* names, const ImVec4* colors, int count,
              float y_min, float y_max, bool include_zero, const char* value_format);

// A bar from the left edge to `fraction`, clipped to [0, 1], over the whole row.
void Bar(float fraction, const ImVec4& color, float height = 0.0f);

// "1.00", "1023", "1.23M". Bytes use binary prefixes (KiB, MiB, GiB).
std::string FormatBytes(size_t bytes);
std::string FormatCount(uint64_t value);
// "3.2s", "1m05s", "2h03m".
std::string FormatSeconds(double seconds);
// Step of a grid with about `target_ticks` lines over `range`, a power of
// two times 1, 2 or 5.
float NiceStep(float range, int target_ticks);

} // namespace macromc::ui::widgets

#endif // MACROMC_UI_WIDGETS_H
