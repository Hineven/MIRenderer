/*
 * Created: 2026/10/31
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_UI_BUILDER_H
#define MACROMC_UI_BUILDER_H

#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "ui/ui_node.h"

namespace macromc::ui {

class UiHost;

struct UiLayoutOptions {
    UiSize width = UiSize::Auto();
    UiSize height = UiSize::Auto();
    float gap = -1.0f;
    float padding = -1.0f;
};

struct UiWindowOptions {
    UiRect rect {40.0f, 40.0f, 900.0f, 500.0f};
    bool show_title_bar = true;
    bool resizable = true;
    bool movable = true;
    UiLayoutOptions layout {};
};

struct UiTextInputOptions {
    std::string hint;
    std::function<void()> on_submit;
    std::function<void()> on_change;
    std::function<bool(UiKey, std::string&, int&)> on_key;
    UiSize width = UiSize::Fill();
    UiSize height = UiSize::Auto();
};

struct UiScrollOptions {
    int* scroll_offset = nullptr;
    int item_count = 0;
    float row_height = 0.0f;  // 0 -> theme.row_height
    UiSize height = UiSize::Fill();
    // Wheel delta in rows (+ = scroll down). Implemented by the backend.
    std::function<void(int)> on_scroll;
};

// Builds a node tree; no drawing, no retained state.
class UiBuilder {
public:
    UiBuilder(UiNode& root, const UiTheme& theme, UiHost* host);

    void PushId(std::string_view key);
    void PopId();

    void Window(std::string_view id, std::string_view title,
                const UiWindowOptions& options, std::function<void()> body);
    void Column(std::function<void()> body, const UiLayoutOptions& options = {});
    void Row(std::function<void()> body, const UiLayoutOptions& options = {});

    void ScrollArea(std::string_view id, const UiScrollOptions& options,
                    std::function<void()> body);

    void Text(std::string_view text, UiColor color = UiColor::kText);
    void TextInput(std::string_view id, std::string* value,
                   const UiTextInputOptions& options = {});
    void Button(std::string_view id, std::string_view label,
                std::function<void()> on_click,
                const UiLayoutOptions& options = {});
    void Checkbox(std::string_view id, std::string_view label, bool* value,
                  std::function<void()> on_change = {});
    void Separator();
    void Spacer(float height);

private:
    UiNode* Current();
    UiNode* AddNode(UiNodeType type);
    UiId MakeId(std::string_view local) const;
    void ApplyLayout(UiNode& node, const UiLayoutOptions& options);

    UiNode& root_;
    const UiTheme& theme_;
    UiHost* host_ = nullptr;
    std::vector<UiNode*> stack_;
    std::vector<std::string> id_stack_;
};

} // namespace macromc::ui

#endif // MACROMC_UI_BUILDER_H
