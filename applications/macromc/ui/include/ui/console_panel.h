/*
 * Created: 2026/10/31
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_UI_CONSOLE_PANEL_H
#define MACROMC_UI_CONSOLE_PANEL_H

#include <string>
#include <vector>

#include "ui/log_buffer.h"
#include "ui/ui_panel.h"

namespace macromc::ui {

// A window with level filters, a scrolling log area and a command input.
class ConsolePanel : public UiPanel {
public:
    ConsolePanel();

    void Tick() override;
    void Build(UiBuilder& builder) override;

    void ClearLogs();
    const std::vector<std::string>& GetHistory() const { return history_; }
    void SetHistory(std::vector<std::string> history);

private:
    struct DisplayLine {
        UiLogLevel level = UiLogLevel::kInfo;
        std::string text;
        uint32_t count = 1;
    };

    void DrainLogs();
    void RebuildVisible();
    void Submit();
    bool OnKey(UiKey key, std::string& text, int& cursor);

    std::vector<DisplayLine> display_;
    std::vector<DisplayLine> visible_;

    std::string input_;
    std::vector<std::string> history_;
    int history_index_ = -1;
    std::string saved_input_;

    int scroll_offset_ = 0;
    bool auto_scroll_ = true;
    bool filters_dirty_ = false;

    bool show_info_ = true;
    bool show_warning_ = true;
    bool show_error_ = true;
    bool show_command_ = true;
};

} // namespace macromc::ui

#endif // MACROMC_UI_CONSOLE_PANEL_H
