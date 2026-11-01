/*
 * Created: 2026/10/31
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "ui_layout.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace macromc::ui {

namespace {

struct Size2 {
    float w = 0;
    float h = 0;
};

float Gap(const UiNode& node, const UiTheme& theme) {
    return node.gap >= 0.0f ? node.gap : theme.gap;
}

float Padding(const UiNode& node, const UiTheme& theme) {
    return node.padding >= 0.0f ? node.padding : theme.padding;
}

bool IsContainer(UiNodeType type) {
    return type == UiNodeType::kColumn || type == UiNodeType::kRow ||
           type == UiNodeType::kScrollArea;
}

UiRect Inset(UiRect rect, float padding) {
    return UiRect{rect.x + padding, rect.y + padding,
                  std::max(0.0f, rect.w - 2.0f * padding),
                  std::max(0.0f, rect.h - 2.0f * padding)};
}

Size2 MeasureNode(const UiNode& node, IUiBackend& backend, const UiTheme& theme,
                  float avail_w, float avail_h) {
    switch (node.type) {
    case UiNodeType::kText: {
        UiTextStyle style;
        style.size = theme.font_size;
        const UiTextMetrics m = backend.MeasureText(node.text, style, 0.0f);
        return {m.width, m.height};
    }
    case UiNodeType::kTextInput: {
        float w = 240.0f;
        if (node.width.mode == UiSize::Mode::kFill) w = avail_w;
        else if (node.width.mode == UiSize::Mode::kFixed) w = node.width.value;
        const float h = node.height.mode == UiSize::Mode::kFixed
                            ? node.height.value
                            : theme.row_height;
        return {std::min(w, avail_w), h};
    }
    case UiNodeType::kButton: {
        UiTextStyle style;
        style.size = theme.font_size;
        const UiTextMetrics m = backend.MeasureText(node.text, style, 0.0f);
        return {m.width + 2.0f * theme.padding, theme.row_height};
    }
    case UiNodeType::kCheckbox: {
        UiTextStyle style;
        style.size = theme.font_size;
        const UiTextMetrics m = backend.MeasureText(node.text, style, 0.0f);
        return {theme.row_height + theme.gap + m.width, theme.row_height};
    }
    case UiNodeType::kSeparator:
        return {avail_w, 1.0f};
    case UiNodeType::kSpacer:
        return {0.0f, node.height.mode == UiSize::Mode::kFixed ? node.height.value : 0.0f};
    case UiNodeType::kScrollArea: {
        float h = avail_h;
        if (node.height.mode == UiSize::Mode::kFixed) h = node.height.value;
        else if (node.height.mode == UiSize::Mode::kAuto)
            h = std::min(avail_h, theme.row_height * 10.0f);
        return {avail_w, h};
    }
    case UiNodeType::kColumn: {
        const float pad = Padding(node, theme);
        const float gap = Gap(node, theme);
        const float cw = std::max(0.0f, avail_w - 2.0f * pad);
        const float ch = std::max(0.0f, avail_h - 2.0f * pad);
        float total = 0.0f;
        int count = 0;
        for (const auto& child : node.children) {
            const Size2 s = MeasureNode(*child, backend, theme, cw, ch);
            if (child->height.mode != UiSize::Mode::kFill) total += s.h;
            ++count;
        }
        total += gap * std::max(0, count - 1);
        return {avail_w, total + 2.0f * pad};
    }
    case UiNodeType::kRow: {
        const float pad = Padding(node, theme);
        const float gap = Gap(node, theme);
        const float cw = std::max(0.0f, avail_w - 2.0f * pad);
        const float ch = std::max(0.0f, avail_h - 2.0f * pad);
        float total = 0.0f;
        float max_h = 0.0f;
        int count = 0;
        for (const auto& child : node.children) {
            const Size2 s = MeasureNode(*child, backend, theme, cw, ch);
            if (child->width.mode != UiSize::Mode::kFill) total += s.w;
            max_h = std::max(max_h, s.h);
            ++count;
        }
        total += gap * std::max(0, count - 1);
        return {total + 2.0f * pad, max_h + 2.0f * pad};
    }
    default:
        return {avail_w, avail_h};
    }
}

float ResolveChildWidth(const UiNode& child, const Size2& natural, float avail_w) {
    switch (child.width.mode) {
    case UiSize::Mode::kFill:
        return avail_w;
    case UiSize::Mode::kFixed:
        return std::min(child.width.value, avail_w);
    case UiSize::Mode::kAuto:
        if (IsContainer(child.type)) return avail_w;
        return std::min(natural.w, avail_w);
    }
    return avail_w;
}

void ArrangeNode(UiNode& node, IUiBackend& backend, const UiTheme& theme,
                 UiRect rect, UiRect parent_clip,
                 std::unordered_map<UiId, UiWindowState>& windows);

void ArrangeColumnChildren(UiNode& parent, IUiBackend& backend, const UiTheme& theme,
                           UiRect content, UiRect clip,
                           std::unordered_map<UiId, UiWindowState>& windows) {
    const float gap = Gap(parent, theme);
    const size_t count = parent.children.size();
    std::vector<Size2> natural(count);
    float used = 0.0f;
    int fill_count = 0;
    for (size_t i = 0; i < count; ++i) {
        natural[i] = MeasureNode(*parent.children[i], backend, theme, content.w, content.h);
        if (parent.children[i]->height.mode == UiSize::Mode::kFill) {
            ++fill_count;
        } else {
            used += natural[i].h;
        }
    }
    used += gap * static_cast<float>(count > 1 ? count - 1 : 0);
    const float remaining = std::max(0.0f, content.h - used);
    const float fill_h = fill_count > 0 ? remaining / static_cast<float>(fill_count) : 0.0f;

    float y = content.y;
    for (size_t i = 0; i < count; ++i) {
        UiNode& child = *parent.children[i];
        float h = 0.0f;
        if (child.height.mode == UiSize::Mode::kFill) {
            h = fill_h;
        } else if (child.height.mode == UiSize::Mode::kFixed) {
            h = child.height.value;
        } else {
            h = natural[i].h;
        }
        const float w = ResolveChildWidth(child, natural[i], content.w);
        ArrangeNode(child, backend, theme, UiRect{content.x, y, w, h}, clip, windows);
        y += h + gap;
    }
}

void ArrangeRowChildren(UiNode& parent, IUiBackend& backend, const UiTheme& theme,
                        UiRect content, UiRect clip,
                        std::unordered_map<UiId, UiWindowState>& windows) {
    const float gap = Gap(parent, theme);
    const size_t count = parent.children.size();
    std::vector<Size2> natural(count);
    float used = 0.0f;
    int fill_count = 0;
    for (size_t i = 0; i < count; ++i) {
        natural[i] = MeasureNode(*parent.children[i], backend, theme, content.w, content.h);
        if (parent.children[i]->width.mode == UiSize::Mode::kFill) {
            ++fill_count;
        } else {
            used += natural[i].w;
        }
    }
    used += gap * static_cast<float>(count > 1 ? count - 1 : 0);
    const float remaining = std::max(0.0f, content.w - used);
    const float fill_w = fill_count > 0 ? remaining / static_cast<float>(fill_count) : 0.0f;

    float x = content.x;
    for (size_t i = 0; i < count; ++i) {
        UiNode& child = *parent.children[i];
        float w = 0.0f;
        if (child.width.mode == UiSize::Mode::kFill) {
            w = fill_w;
        } else if (child.width.mode == UiSize::Mode::kFixed) {
            w = std::min(child.width.value, content.w);
        } else if (IsContainer(child.type)) {
            w = content.w;
        } else {
            w = std::min(natural[i].w, content.w);
        }

        float h = content.h;
        if (child.height.mode == UiSize::Mode::kFixed) {
            h = child.height.value;
        } else if (child.height.mode == UiSize::Mode::kAuto) {
            h = std::min(natural[i].h, content.h);
        }

        ArrangeNode(child, backend, theme, UiRect{x, content.y, w, h}, clip, windows);
        x += w + gap;
    }
}

void ArrangeWindow(UiNode& node, IUiBackend& backend, const UiTheme& theme,
                   UiRect parent_clip,
                   std::unordered_map<UiId, UiWindowState>& windows) {
    UiRect rect = node.rect;
    auto it = windows.find(node.id);
    if (it != windows.end()) rect = it->second.rect;

    const UiBackendMetrics metrics = backend.GetMetrics();
    const float title = node.show_title_bar ? metrics.title_bar_height : 0.0f;
    const float pad = Padding(node, theme);
    const UiRect content{
        rect.x + pad,
        rect.y + title + pad,
        std::max(0.0f, rect.w - 2.0f * pad),
        std::max(0.0f, rect.h - title - 2.0f * pad)
    };

    node.rect = rect;
    node.content = content;
    node.clip = parent_clip.Intersect(content);

    ArrangeColumnChildren(node, backend, theme, content, node.clip, windows);
}

void ArrangeNode(UiNode& node, IUiBackend& backend, const UiTheme& theme,
                 UiRect rect, UiRect parent_clip,
                 std::unordered_map<UiId, UiWindowState>& windows) {
    node.rect = rect;
    node.clip = parent_clip.Intersect(rect);

    switch (node.type) {
    case UiNodeType::kColumn: {
        const float pad = Padding(node, theme);
        const UiRect content = Inset(rect, pad);
        node.content = content;
        ArrangeColumnChildren(node, backend, theme, content, node.clip, windows);
        break;
    }
    case UiNodeType::kRow: {
        const float pad = Padding(node, theme);
        const UiRect content = Inset(rect, pad);
        node.content = content;
        ArrangeRowChildren(node, backend, theme, content, node.clip, windows);
        break;
    }
    case UiNodeType::kScrollArea: {
        const float pad = Padding(node, theme);
        const UiRect content = Inset(rect, pad);
        node.content = content;

        const float row_h = node.row_height > 0.0f ? node.row_height : theme.row_height;
        const int visible = row_h > 0.0f
                                ? static_cast<int>(std::floor(content.h / row_h))
                                : 0;
        const int max_offset = std::max(0, node.item_count - visible);
        int offset = 0;
        if (node.scroll_offset) {
            *node.scroll_offset = std::clamp(*node.scroll_offset, 0, max_offset);
            offset = *node.scroll_offset;
        }
        const bool has_scrollbar = node.item_count > visible;
        const float scrollbar = has_scrollbar ? theme.scrollbar_width : 0.0f;

        const size_t count = node.children.size();
        for (size_t i = 0; i < count; ++i) {
            UiNode& child = *node.children[i];
            const float y = content.y + (static_cast<float>(i) - static_cast<float>(offset)) * row_h;
            const UiRect row_rect{content.x, y,
                                  std::max(0.0f, content.w - scrollbar), row_h};
            ArrangeNode(child, backend, theme, row_rect, content, windows);
        }
        break;
    }
    case UiNodeType::kWindow:
        ArrangeWindow(node, backend, theme, parent_clip, windows);
        break;
    default:
        break;
    }
}

} // namespace

void LayoutTree(UiNode& root, IUiBackend& backend, const UiTheme& theme,
                std::unordered_map<UiId, UiWindowState>& windows) {
    root.rect = UiRect{0.0f, 0.0f, root.rect.w, root.rect.h};
    root.clip = root.rect;
    for (auto& child : root.children) {
        if (child->type == UiNodeType::kWindow) {
            ArrangeWindow(*child, backend, theme, root.clip, windows);
        } else {
            ArrangeNode(*child, backend, theme, root.rect, root.clip, windows);
        }
    }
}

} // namespace macromc::ui
