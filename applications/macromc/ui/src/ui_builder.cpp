/*
 * Created: 2026/10/31
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "ui/ui_builder.h"

#include <utility>

#include "ui/ui_host.h"

namespace macromc::ui {

namespace {

uint64_t Fnv1a(std::string_view text, uint64_t seed = 1469598103934665603ull) {
    uint64_t hash = seed;
    for (const unsigned char c : text) {
        hash ^= static_cast<uint64_t>(c);
        hash *= 1099511628211ull;
    }
    return hash;
}

} // namespace

UiBuilder::UiBuilder(UiNode& root, const UiTheme& theme, UiHost* host)
    : root_(root), theme_(theme), host_(host) {
    stack_.push_back(&root_);
}

void UiBuilder::PushId(std::string_view key) {
    id_stack_.emplace_back(key);
}

void UiBuilder::PopId() {
    if (!id_stack_.empty()) id_stack_.pop_back();
}

UiId UiBuilder::MakeId(std::string_view local) const {
    uint64_t hash = 1469598103934665603ull;
    for (const auto& part : id_stack_) {
        hash = Fnv1a(part, hash);
        hash = Fnv1a("/", hash);
    }
    return Fnv1a(local, hash);
}

UiNode* UiBuilder::Current() {
    return stack_.back();
}

UiNode* UiBuilder::AddNode(UiNodeType type) {
    auto node = std::make_unique<UiNode>();
    node->type = type;
    UiNode* raw = node.get();
    Current()->children.push_back(std::move(node));
    return raw;
}

void UiBuilder::ApplyLayout(UiNode& node, const UiLayoutOptions& options) {
    node.width = options.width;
    node.height = options.height;
    node.gap = options.gap;
    node.padding = options.padding;
}

void UiBuilder::Window(std::string_view id, std::string_view title,
                       const UiWindowOptions& options, std::function<void()> body) {
    const UiId ui_id = MakeId(id);
    UiNode* node = AddNode(UiNodeType::kWindow);
    node->id = ui_id;
    node->title = std::string(title);
    node->show_title_bar = options.show_title_bar;
    node->resizable = options.resizable;
    node->movable = options.movable;
    ApplyLayout(*node, options.layout);

    UiRect rect = options.rect;
    if (host_) {
        if (UiWindowState* state = host_->GetWindowState(ui_id, options.rect)) {
            rect = state->rect;
        }
    }
    node->rect = rect;

    stack_.push_back(node);
    PushId(id);
    if (body) body();
    PopId();
    stack_.pop_back();
}

void UiBuilder::Column(std::function<void()> body, const UiLayoutOptions& options) {
    UiNode* node = AddNode(UiNodeType::kColumn);
    ApplyLayout(*node, options);
    stack_.push_back(node);
    if (body) body();
    stack_.pop_back();
}

void UiBuilder::Row(std::function<void()> body, const UiLayoutOptions& options) {
    UiNode* node = AddNode(UiNodeType::kRow);
    ApplyLayout(*node, options);
    stack_.push_back(node);
    if (body) body();
    stack_.pop_back();
}

void UiBuilder::ScrollArea(std::string_view id, const UiScrollOptions& options,
                           std::function<void()> body) {
    UiNode* node = AddNode(UiNodeType::kScrollArea);
    node->id = MakeId(id);
    node->scroll_offset = options.scroll_offset;
    node->item_count = options.item_count;
    node->row_height = options.row_height;
    node->height = options.height;
    node->on_scroll = options.on_scroll;
    node->width = UiSize::Fill();
    node->gap = 0.0f;
    node->padding = 0.0f;
    stack_.push_back(node);
    PushId(id);
    if (body) body();
    PopId();
    stack_.pop_back();
}

void UiBuilder::Text(std::string_view text, UiColor color) {
    UiNode* node = AddNode(UiNodeType::kText);
    node->text = std::string(text);
    node->color = color;
}

void UiBuilder::TextInput(std::string_view id, std::string* value,
                          const UiTextInputOptions& options) {
    UiNode* node = AddNode(UiNodeType::kTextInput);
    node->id = MakeId(id);
    node->text = options.hint;
    node->text_value = value;
    node->on_submit = options.on_submit;
    node->on_change = options.on_change;
    node->on_key = options.on_key;
    node->width = options.width;
    node->height = options.height;
}

void UiBuilder::Button(std::string_view id, std::string_view label,
                       std::function<void()> on_click,
                       const UiLayoutOptions& options) {
    UiNode* node = AddNode(UiNodeType::kButton);
    node->id = MakeId(id);
    node->text = std::string(label);
    node->on_click = std::move(on_click);
    ApplyLayout(*node, options);
}

void UiBuilder::Checkbox(std::string_view id, std::string_view label, bool* value,
                         std::function<void()> on_change) {
    UiNode* node = AddNode(UiNodeType::kCheckbox);
    node->id = MakeId(id);
    node->text = std::string(label);
    node->bool_value = value;
    node->on_change = std::move(on_change);
}

void UiBuilder::Separator() {
    UiNode* node = AddNode(UiNodeType::kSeparator);
    node->width = UiSize::Fill();
    node->height = UiSize::Fixed(1.0f);
}

void UiBuilder::Spacer(float height) {
    UiNode* node = AddNode(UiNodeType::kSpacer);
    node->width = UiSize::Fixed(0.0f);
    node->height = UiSize::Fixed(height);
}

} // namespace macromc::ui
