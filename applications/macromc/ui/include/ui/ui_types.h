/*
 * Created: 2026/10/31
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_UI_TYPES_H
#define MACROMC_UI_TYPES_H

#include <cstdint>
#include <string>

#include <glm/glm.hpp>

namespace macromc::ui {

// Stable identifier for stateful nodes, derived from a string path by UiBuilder.
using UiId = uint64_t;

struct UiRect {
    float x = 0;
    float y = 0;
    float w = 0;
    float h = 0;

    float Right() const { return x + w; }
    float Bottom() const { return y + h; }

    bool Contains(float px, float py) const {
        return px >= x && px < x + w && py >= y && py < y + h;
    }

    UiRect Intersect(const UiRect& o) const {
        const float nx = x > o.x ? x : o.x;
        const float ny = y > o.y ? y : o.y;
        const float nr = Right() < o.Right() ? Right() : o.Right();
        const float nb = Bottom() < o.Bottom() ? Bottom() : o.Bottom();
        return UiRect{nx, ny, nr > nx ? nr - nx : 0.0f, nb > ny ? nb - ny : 0.0f};
    }
};

// Semantic colors resolved through UiTheme.
enum class UiColor : uint8_t {
    kText,
    kDim,
    kWarning,
    kError,
    kAccent,
    kButton,
    kButtonHover,
    kButtonActive,
    kPanel,
    kInput,
    kBorder,
    kScrollbar,
    kWindowBg,
    kCount,
};

inline constexpr int kUiColorCount = static_cast<int>(UiColor::kCount);

struct UiTextStyle {
    float size = 16.0f;
    bool bold = false;
};

struct UiTextMetrics {
    float width = 0;
    float height = 0;
};

// Layout metrics supplied by the backend.
struct UiBackendMetrics {
    float line_height = 16.0f;
    float font_size = 16.0f;
    float title_bar_height = 24.0f;
    float scrollbar_width = 12.0f;
};

// One small dark theme. Colors are linear-ish sRGB values in [0, 1].
struct UiTheme {
    glm::vec4 colors[kUiColorCount] {};
    float padding = 8.0f;
    float gap = 6.0f;
    float row_height = 22.0f;
    float font_size = 16.0f;
    float scrollbar_width = 12.0f;

    UiTheme();
    const glm::vec4& Get(UiColor color) const {
        const int i = static_cast<int>(color);
        return colors[i >= 0 && i < kUiColorCount ? i : 0];
    }
};

// Content size, fixed size, or fill. No flex weights.
struct UiSize {
    enum class Mode : uint8_t { kAuto, kFixed, kFill };

    Mode mode = Mode::kAuto;
    float value = 0.0f;

    static UiSize Auto() { return {}; }
    static UiSize Fixed(float v) {
        UiSize s;
        s.mode = Mode::kFixed;
        s.value = v;
        return s;
    }
    static UiSize Fill() {
        UiSize s;
        s.mode = Mode::kFill;
        return s;
    }
};

// Owned by the SDK; backends write back drag/resize once per frame.
struct UiWindowState {
    UiRect rect {};
    bool initialized = false;
};

// Keys backends translate their native codes into.
enum class UiKey : int {
    kUp,
    kDown,
    kTab,
    kPageUp,
    kPageDown,
    kEnter,
    kEscape,
    kToggleConsole,
};

} // namespace macromc::ui

#endif // MACROMC_UI_TYPES_H
