/*
 * Created: 2026/10/31
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "ui/console_panel.h"

#include <algorithm>
#include <ctime>
#include <format>
#include <string>
#include <utility>

#include "core/util/command_line.h"
#include "ui/ui_builder.h"
#include "ui/ui_host.h"

namespace macromc::ui {

namespace {

constexpr size_t kMaxDisplayLines = 512;
constexpr size_t kMaxHistory = 128;

std::string FormatTimestamp(std::chrono::system_clock::time_point tp) {
    const std::time_t t = std::chrono::system_clock::to_time_t(tp);
    std::tm tm {};
#ifdef _WIN32
    localtime_s(&tm, &t);
#else
    localtime_r(&t, &tm);
#endif
    return std::format("[{:02}:{:02}:{:02}]", tm.tm_hour, tm.tm_min, tm.tm_sec);
}

UiColor ColorFor(UiLogLevel level) {
    switch (level) {
    case UiLogLevel::kWarning:
        return UiColor::kWarning;
    case UiLogLevel::kError:
        return UiColor::kError;
    case UiLogLevel::kCommand:
        return UiColor::kAccent;
    default:
        return UiColor::kText;
    }
}

std::string MakeDisplayText(const UiLogEntry& entry) {
    std::string text = entry.text;
    // The console uses fixed-height rows; keep multi-line messages on one row.
    for (char& c : text) {
        if (c == '\n' || c == '\r') c = ' ';
    }
    if (entry.count > 1) {
        text += std::format("  (x{})", entry.count);
    }
    return std::format("{} {}", FormatTimestamp(entry.timestamp), text);
}

} // namespace

ConsolePanel::ConsolePanel() = default;

void ConsolePanel::SetHistory(std::vector<std::string> history) {
    if (history.size() > kMaxHistory) {
        history.erase(history.begin(), history.end() - kMaxHistory);
    }
    history_ = std::move(history);
    history_index_ = -1;
    saved_input_.clear();
}

void ConsolePanel::ClearLogs() {
    display_.clear();
    visible_.clear();
    scroll_offset_ = 0;
    auto_scroll_ = true;
    Invalidate();
}

void ConsolePanel::Tick() {
    DrainLogs();
    if (filters_dirty_) {
        filters_dirty_ = false;
        RebuildVisible();
    }
}

void ConsolePanel::DrainLogs() {
    UiHost* host = GetHost();
    if (!host) return;

    std::vector<UiLogEntry> entries;
    host->Logs().DrainNew(entries);
    if (entries.empty()) return;

    for (const auto& entry : entries) {
        DisplayLine line;
        line.level = entry.level;
        line.text = MakeDisplayText(entry);
        line.count = entry.count;
        if (!display_.empty() && display_.back().text == line.text &&
            display_.back().level == line.level) {
            display_.back().count += line.count;
        } else {
            display_.push_back(std::move(line));
        }
    }

    if (display_.size() > kMaxDisplayLines) {
        display_.erase(display_.begin(),
                       display_.begin() + (display_.size() - kMaxDisplayLines));
    }
    if (auto_scroll_) {
        scroll_offset_ = 0x7fffffff;
    }
    RebuildVisible();
    Invalidate();
}

void ConsolePanel::RebuildVisible() {
    visible_.clear();
    visible_.reserve(display_.size());
    for (const auto& line : display_) {
        bool show = true;
        switch (line.level) {
        case UiLogLevel::kWarning: show = show_warning_; break;
        case UiLogLevel::kError: show = show_error_; break;
        case UiLogLevel::kCommand: show = show_command_; break;
        default: show = show_info_; break;
        }
        if (show) visible_.push_back(line);
    }
}

void ConsolePanel::Submit() {
    if (input_.empty()) return;
    std::string line = input_;
    input_.clear();

    if (!history_.empty() && history_.back() == line) {
        // Avoid immediate duplicates.
    } else {
        history_.push_back(line);
        if (history_.size() > kMaxHistory) history_.erase(history_.begin());
    }
    history_index_ = -1;
    saved_input_.clear();

    if (UiHost* host = GetHost()) {
        host->ExecuteCommand(line);
    }
    auto_scroll_ = true;
    scroll_offset_ = 0x7fffffff;
    Invalidate();
}

bool ConsolePanel::OnKey(UiKey key, std::string& text, int& cursor) {
    switch (key) {
    case UiKey::kUp: {
        if (history_.empty()) return false;
        if (history_index_ == -1) {
            saved_input_ = text;
            history_index_ = static_cast<int>(history_.size()) - 1;
        } else if (history_index_ > 0) {
            --history_index_;
        }
        text = history_[history_index_];
        cursor = static_cast<int>(text.size());
        return true;
    }
    case UiKey::kDown: {
        if (history_index_ == -1) return false;
        ++history_index_;
        if (history_index_ >= static_cast<int>(history_.size())) {
            history_index_ = -1;
            text = saved_input_;
        } else {
            text = history_[history_index_];
        }
        cursor = static_cast<int>(text.size());
        return true;
    }
    case UiKey::kTab: {
        auto result = mi::CommandRegistry::Get().Complete(text);
        if (result.items.empty()) return false;
        std::string prefix = result.items.front().text;
        for (const auto& item : result.items) {
            size_t i = 0;
            while (i < prefix.size() && i < item.text.size() &&
                   prefix[i] == item.text[i]) {
                ++i;
            }
            prefix.resize(i);
            if (prefix.empty()) break;
        }
        const size_t current_len =
            text.size() > result.replace_begin ? text.size() - result.replace_begin : 0;
        if (prefix.size() <= current_len) return false;
        text.resize(std::min(result.replace_begin, text.size()));
        text += prefix;
        cursor = static_cast<int>(text.size());
        return true;
    }
    default:
        return false;
    }
}

void ConsolePanel::Build(UiBuilder& builder) {
    UiHost* host = GetHost();
    if (!host) return;

    UiWindowOptions window;
    window.rect = UiRect{560.0f, 40.0f, 680.0f, 640.0f};
    window.show_title_bar = true;
    window.resizable = true;
    window.layout.gap = host->Theme().gap;

    builder.Window("console", "Console", window, [&] {
        builder.Row([&] {
            builder.Checkbox("info", "Info", &show_info_, [this] {
                filters_dirty_ = true;
                Invalidate();
            });
            builder.Checkbox("warn", "Warn", &show_warning_, [this] {
                filters_dirty_ = true;
                Invalidate();
            });
            builder.Checkbox("error", "Error", &show_error_, [this] {
                filters_dirty_ = true;
                Invalidate();
            });
            builder.Checkbox("commands", "Commands", &show_command_, [this] {
                filters_dirty_ = true;
                Invalidate();
            });
            builder.Button("clear", "Clear", [this] { ClearLogs(); });
        });

        UiScrollOptions scroll;
        scroll.scroll_offset = &scroll_offset_;
        scroll.item_count = static_cast<int>(visible_.size());
        scroll.row_height = host->Theme().row_height;
        scroll.height = UiSize::Fill();
        scroll.on_scroll = [this](int delta) {
            auto_scroll_ = false;
            scroll_offset_ = std::max(0, scroll_offset_ + delta);
            Invalidate();
        };
        builder.ScrollArea("log", scroll, [&] {
            for (const auto& line : visible_) {
                builder.Text(line.text, ColorFor(line.level));
            }
        });

        builder.Row([&] {
            UiTextInputOptions input;
            input.width = UiSize::Fill();
            input.on_submit = [this] { Submit(); };
            input.on_key = [this](UiKey key, std::string& text, int& cursor) {
                return OnKey(key, text, cursor);
            };
            builder.TextInput("command", &input_, input);
            builder.Button("send", "Send", [this] { Submit(); });
        });
    });
}

} // namespace macromc::ui
