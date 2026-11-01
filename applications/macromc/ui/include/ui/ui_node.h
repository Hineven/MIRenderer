/*
 * Created: 2026/10/31
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_UI_NODE_H
#define MACROMC_UI_NODE_H

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "ui/ui_types.h"

namespace macromc::ui {

enum class UiNodeType : uint8_t {
    kRoot,
    kWindow,
    kColumn,
    kRow,
    kText,
    kTextInput,
    kButton,
    kCheckbox,
    kSeparator,
    kSpacer,
    kScrollArea,
};

// One node of a declarative tree, rebuilt when its panel is invalidated.
struct UiNode {
    UiNodeType type = UiNodeType::kRoot;
    UiId id = 0;

    // Computed by layout (absolute screen-space rectangles).
    UiRect rect {};
    UiRect clip {};
    UiRect content {};

    std::string text;
    UiColor color = UiColor::kText;
    bool visible = true;

    UiSize width = UiSize::Auto();
    UiSize height = UiSize::Auto();
    float gap = -1.0f;      // -1 -> theme.gap
    float padding = -1.0f;  // -1 -> theme.padding

    // Bindings into the owning panel's model.
    std::string* text_value = nullptr;
    bool* bool_value = nullptr;
    std::function<void()> on_click;
    std::function<void()> on_change;
    std::function<void()> on_submit;
    // Returns true when the handler modified `text`/`cursor`.
    std::function<bool(UiKey, std::string&, int&)> on_key;
    std::function<void(int)> on_scroll;

    // ScrollArea fields.
    int* scroll_offset = nullptr;
    int item_count = 0;
    float row_height = 0.0f;  // 0 -> theme.row_height

    // Window fields.
    std::string title;
    bool show_title_bar = true;
    bool resizable = true;
    bool movable = true;

    std::vector<std::unique_ptr<UiNode>> children;
};

} // namespace macromc::ui

#endif // MACROMC_UI_NODE_H
