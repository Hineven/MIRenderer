/*
 * Created: 2026/11/27
 * Author:  hineven
 * See LICENSE for licensing.
 */

// The console window: level filters, the log, a usage line with the
// completion list, and the command input.

#include <imgui.h>
#include <imgui_stdlib.h>

#include <algorithm>
#include <cfloat>
#include <cstdio>
#include <string>
#include <vector>

#include "ui/debug_ui.h"
#include "widgets.h"

namespace macromc::ui {

namespace {

// Candidates shown at once; the rest is reached by scrolling.
constexpr int kVisibleCandidates = 8;

ImVec4 ColorFor(UiLogLevel level) {
    const widgets::Palette& palette = widgets::GetPalette();
    switch (level) {
    case UiLogLevel::kWarning: return palette.warning;
    case UiLogLevel::kError: return palette.error;
    case UiLogLevel::kCommand: return palette.accent;
    default: return palette.text;
    }
}

bool Shown(bool info, bool warning, bool error, bool command, UiLogLevel level) {
    switch (level) {
    case UiLogLevel::kWarning: return warning;
    case UiLogLevel::kError: return error;
    case UiLogLevel::kCommand: return command;
    default: return info;
    }
}

// Replaces [begin, end) of `line` with `text`.
std::string ReplaceToken(const std::string& line, size_t begin, size_t end, const std::string& text) {
    return line.substr(0, std::min(begin, line.size())) + text +
           line.substr(std::min(std::max(end, begin), line.size()));
}

// The longest text that every candidate starts with.
std::string CommonPrefix(const std::vector<CompletionCandidate>& candidates) {
    std::string prefix = candidates.front().text;
    for (const CompletionCandidate& candidate : candidates) {
        size_t i = 0;
        while (i < prefix.size() && i < candidate.text.size() && prefix[i] == candidate.text[i]) {
            ++i;
        }
        prefix.resize(i);
    }
    return prefix;
}

} // namespace

bool DebugUi::ConsoleInputCallback(int event_flag, int key, std::string& text, int& cursor) {
    ConsoleState& console = console_;
    if (event_flag == ImGuiInputTextFlags_CallbackCompletion) {
        // The input is what the last Tab wrote: go on with that cycle. Each
        // Tab replaces the token of the cycle's input with the next candidate.
        const bool cycling = text == console.completion_text;
        if (!cycling) console.completion_index = -1;
        if (text != console.completion_input) {
            console.completion = CompleteCommand(text);
            console.completion_input = text;
        }
        if (!cycling) console.completion_base = text;
        const std::vector<CompletionCandidate>& candidates = console.completion.candidates;
        if (candidates.empty()) return false;
        const size_t begin = console.completion.replace_begin;
        const size_t end = console.completion.replace_end;
        const std::string typed = console.completion_base.substr(begin, end - begin);
        std::string next;
        bool ends_cycle = false;
        if (console.completion_index < 0 && CommonPrefix(candidates).size() > typed.size()) {
            // The candidates agree on more than what was typed: complete to
            // that first. The next Tab starts over from it.
            next = ReplaceToken(text, begin, end, CommonPrefix(candidates));
            ends_cycle = true;
        } else {
            console.completion_index = console.completion_index < 0
                ? 0
                : (console.completion_index + 1) % static_cast<int>(candidates.size());
            next = ReplaceToken(console.completion_base, begin, end,
                                candidates[console.completion_index].text);
            if (candidates.size() == 1 && end == console.completion_base.size()) {
                // A single candidate at the end of the line is a whole token:
                // move on to the next one.
                next += ' ';
                ends_cycle = true;
            }
        }
        if (ends_cycle) {
            // The list follows the input again, and the next Tab starts a new
            // cycle.
            console.completion_text.clear();
            console.completion_input.clear();
        } else {
            // The list stays that of the cycle while the input does.
            console.completion_text = next;
            console.completion_input = next;
        }
        text = next;
        cursor = static_cast<int>(text.size());
        return true;
    }
    if (event_flag == ImGuiInputTextFlags_CallbackHistory) {
        if (key == ImGuiKey_UpArrow) {
            if (console.history.empty()) return false;
            if (console.history_index < 0) {
                console.saved_input = text;
                console.history_index = static_cast<int>(console.history.size()) - 1;
            } else if (console.history_index > 0) {
                --console.history_index;
            }
            text = console.history[console.history_index];
        } else {
            if (console.history_index < 0) return false;
            ++console.history_index;
            if (console.history_index >= static_cast<int>(console.history.size())) {
                console.history_index = -1;
                text = console.saved_input;
            } else {
                text = console.history[console.history_index];
            }
        }
        cursor = static_cast<int>(text.size());
        return true;
    }
    return false;
}

void DebugUi::ApplyCompletion(const CompletionCandidate& candidate) {
    ConsoleState& console = console_;
    console.input = ReplaceToken(console.input, console.completion.replace_begin,
                                 console.completion.replace_end, candidate.text);
    // The input is no longer what Tab wrote: the list starts over.
    console.completion_text.clear();
    console.completion_index = -1;
    console.focus_input = true;
}
void DebugUi::SubmitConsole() {
    ConsoleState& console = console_;
    // Whitespace only is not a command.
    if (console.input.find_first_not_of(" \t\r\n") == std::string::npos) {
        console.input.clear();
        return;
    }
    std::string line = console.input;
    console.input.clear();
    if (console.history.empty() || console.history.back() != line) {
        console.history.push_back(line);
        if (console.history.size() > kMaxHistory) console.history.erase(console.history.begin());
    }
    console.history_index = -1;
    console.saved_input.clear();
    console.completion_index = -1;
    console.completion_text.clear();
    ExecuteCommand(line);
    console.auto_scroll = true;
    console.scroll_to_end = true;
}

void DebugUi::DrawConsole(bool interactive) {
    ConsoleState& console = console_;
    const widgets::Palette& palette = widgets::GetPalette();
    const ImGuiStyle& style = ImGui::GetStyle();
    DrainLogs();
    const auto shown = [&console](UiLogLevel level) {
        return Shown(console.show_info, console.show_warning, console.show_error,
                     console.show_command, level);
    };

    // The window is not collapsible, so it is drawn when Begin() returns.
    const ImGuiWindowFlags flags =
        ImGuiWindowFlags_NoCollapse | (interactive ? 0 : ImGuiWindowFlags_NoInputs);
    ImGui::SetNextWindowPos(ImVec2(568.0f, 40.0f), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(704.0f, 672.0f), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSizeConstraints(ImVec2(320.0f, 160.0f), ImVec2(FLT_MAX, FLT_MAX));
    (void) ImGui::Begin("Console###console", nullptr, flags);

    // Filters, then the buttons at the right end of the row.
    ImGui::Checkbox("Info", &console.show_info);
    ImGui::SameLine();
    ImGui::Checkbox("Warnings", &console.show_warning);
    ImGui::SameLine();
    ImGui::Checkbox("Errors", &console.show_error);
    ImGui::SameLine();
    ImGui::Checkbox("Commands", &console.show_command);
    ImGui::SameLine();
    ImGui::Checkbox("Auto-scroll", &console.auto_scroll);
    {
        const float right = ImGui::GetWindowWidth() - style.WindowPadding.x -
                            (ImGui::GetScrollMaxY() > 0.0f ? style.ScrollbarSize : 0.0f);
        // Two small buttons: the texts and the side padding of both.
        const float buttons = ImGui::CalcTextSize("Copy").x + ImGui::CalcTextSize("Clear").x +
                              style.FramePadding.x * 4.0f + style.ItemSpacing.x;
        ImGui::SameLine(std::max(ImGui::GetCursorPosX() + style.ItemSpacing.x, right - buttons));
        if (ImGui::SmallButton("Copy")) {
            std::string text;
            for (const ConsoleLine& line : console.lines) {
                if (shown(line.level)) text += line.text + "\n";
            }
            ImGui::SetClipboardText(text.c_str());
        }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
            ImGui::SetTooltip("Copy the lines that pass the filters to the clipboard.");
        }
        ImGui::SameLine();
        if (ImGui::SmallButton("Clear")) console.lines.clear();
    }
    ImGui::Separator();

    // The completion follows the input, unless Tab is cycling candidates.
    // Typing ends a cycle.
    if (console.input != console.completion_text) console.completion_index = -1;
    if (console.input != console.completion_input) {
        console.completion = CompleteCommand(console.input);
        console.completion_input = console.input;
        console.completion_base = console.input;
    }
    const CommandHelp help = DescribeCommand(console.input);
    const int candidates = static_cast<int>(console.completion.candidates.size());
    const float line_stride = ImGui::GetTextLineHeightWithSpacing();
    const float list_height = candidates > 0
        ? std::min(candidates, kVisibleCandidates) * line_stride + style.WindowPadding.y * 2.0f +
              (candidates > kVisibleCandidates ? style.ScrollbarSize : 0.0f)
        : 0.0f;
    const float reserve = ImGui::GetFrameHeightWithSpacing() + line_stride + list_height +
                          style.ItemSpacing.y * 3.0f;

    // The log. It stays at its end while auto-scroll is on and the user did
    // not scroll up.
    const float log_height = std::max(ImGui::GetContentRegionAvail().y - reserve, line_stride * 2.0f);
    if (ImGui::BeginChild("log", ImVec2(0.0f, log_height), ImGuiChildFlags_Borders)) {
        // Long messages wrap at the edge of the log.
        ImGui::PushTextWrapPos(0.0f);
        for (const ConsoleLine& line : console.lines) {
            if (!shown(line.level)) continue;
            ImGui::PushStyleColor(ImGuiCol_Text, ColorFor(line.level));
            if (line.count > 1) {
                ImGui::Text("%s  (x%u)", line.text.c_str(), line.count);
            } else {
                ImGui::TextUnformatted(line.text.c_str());
            }
            ImGui::PopStyleColor();
        }
        ImGui::PopTextWrapPos();
        const bool at_end = ImGui::GetScrollY() >= ImGui::GetScrollMaxY() - 4.0f;
        if ((console.auto_scroll && at_end) || console.scroll_to_end) {
            ImGui::SetScrollHereY(1.0f);
        }
        console.scroll_to_end = false;
    }
    ImGui::EndChild();

    // What the input points at.
    ImGui::BeginGroup();
    switch (help.state) {
    case CommandHelp::State::kEmpty:
        ImGui::TextDisabled("Tab completes, Up and Down browse the history, Enter runs.");
        break;
    case CommandHelp::State::kUnknown:
        ImGui::TextColored(palette.error, "Unknown command");
        break;
    case CommandHelp::State::kReady:
        ImGui::TextColored(palette.good, "ready");
        break;
    case CommandHelp::State::kIncomplete:
        ImGui::TextDisabled("incomplete");
        break;
    }
    if (help.state == CommandHelp::State::kReady || help.state == CommandHelp::State::kIncomplete) {
        for (size_t i = 0; i < help.usage.size(); ++i) {
            // The token at the caret is the one being typed.
            const bool current = i == help.token_index;
            ImGui::SameLine(0.0f, style.ItemInnerSpacing.x);
            if (current) {
                ImGui::TextColored(palette.accent, "%s", help.usage[i].c_str());
            } else {
                ImGui::TextUnformatted(help.usage[i].c_str());
            }
        }
    }
    ImGui::EndGroup();
    if (help.command && !help.description.empty() && ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
        ImGui::SetTooltip("%s%s\n%s", FormatUsage(*help.command).c_str(),
                          help.description.empty() ? "" : "\n", help.description.c_str());
    }

    if (candidates > 0) {
        if (ImGui::BeginChild("completion", ImVec2(0.0f, list_height), ImGuiChildFlags_FrameStyle)) {
            const float text_height = ImGui::GetTextLineHeight();
            for (int i = 0; i < candidates; ++i) {
                const CompletionCandidate& candidate = console.completion.candidates[i];
                const std::string& note = candidate.note;
                const float note_width = note.empty() ? 0.0f : ImGui::CalcTextSize(note.c_str()).x;
                const float avail = ImGui::GetContentRegionAvail().x;
                char label[600];
                std::snprintf(label, sizeof label, "%s##%d", candidate.text.c_str(), i);
                const bool selected = i == console.completion_index;
                if (ImGui::Selectable(label, selected, 0,
                                      ImVec2(std::max(avail - note_width - style.ItemSpacing.x, 40.0f),
                                             text_height))) {
                    ApplyCompletion(candidate);
                }
                const bool visible = ImGui::IsItemVisible();
                const bool hovered = ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip |
                                                          ImGuiHoveredFlags_DelayNormal);
                if (!note.empty()) {
                    ImGui::SameLine();
                    ImGui::TextDisabled("%s", note.c_str());
                }
                if (selected && !visible) ImGui::SetScrollHereY(0.5f);
                if (hovered && candidate.command && !candidate.description.empty()) {
                    ImGui::SetTooltip("%s\n%s", FormatUsage(*candidate.command).c_str(),
                                      candidate.description.c_str());
                }
            }
        }
        ImGui::EndChild();
    }

    // The input.
    const float run_width = ImGui::CalcTextSize("Run").x + style.FramePadding.x * 2.0f;
    ImGui::SetNextItemWidth(std::max(ImGui::GetContentRegionAvail().x - run_width -
                                         style.ItemSpacing.x, 40.0f));
    if (console.focus_input) {
        ImGui::SetKeyboardFocusHere();
        console.focus_input = false;
    }
    const ImGuiInputTextFlags input_flags = ImGuiInputTextFlags_EnterReturnsTrue |
                                            ImGuiInputTextFlags_CallbackCompletion |
                                            ImGuiInputTextFlags_CallbackHistory;
    const auto callback = [](ImGuiInputTextCallbackData* data) -> int {
        auto* self = static_cast<DebugUi*>(data->UserData);
        std::string text(data->Buf, static_cast<size_t>(data->BufTextLen));
        int cursor = data->CursorPos;
        if (!self->ConsoleInputCallback(data->EventFlag, static_cast<int>(data->EventKey), text, cursor)) {
            return 0;
        }
        data->DeleteChars(0, data->BufTextLen);
        data->InsertChars(0, text.c_str());
        data->CursorPos = std::clamp(cursor, 0, data->BufTextLen);
        return 0;
    };
    const bool submit = ImGui::InputText("##input", &console.input, input_flags, callback, this);
    if (submit) SubmitConsole();
    // While the console has the keyboard, the input keeps the focus: Enter
    // releases it, and the user types without clicking into the input first.
    // This has to run while the input is the last item.
    if (ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows) &&
        !ImGui::IsAnyItemActive() && !ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
        ImGui::SetKeyboardFocusHere(-1);
    }
    ImGui::SameLine();
    if (ImGui::Button("Run")) SubmitConsole();

    ImGui::End();
}

} // namespace macromc::ui
