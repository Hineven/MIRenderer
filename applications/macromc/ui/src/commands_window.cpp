/*
 * Created: 2026/11/27
 * Author:  hineven
 * See LICENSE for licensing.
 */

// The commands tab: every console command with its usage and description.

#include <imgui.h>
#include <imgui_stdlib.h>

#include <algorithm>
#include <cctype>
#include <cfloat>
#include <format>
#include <string>
#include <vector>

#include "core/util/command_line.h"
#include "ui/command_completion.h"
#include "ui/debug_ui.h"

namespace macromc::ui {

namespace {

std::string ToLower(std::string text) {
    for (char& c : text) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return text;
}

// Case-insensitive substring test; an empty needle matches everything.
bool Contains(const std::string& text, const std::string& lower_needle) {
    if (lower_needle.empty()) return true;
    const auto equal = [](char a, char b) {
        return std::tolower(static_cast<unsigned char>(a)) == b;
    };
    return std::search(text.begin(), text.end(), lower_needle.begin(), lower_needle.end(), equal) !=
           text.end();
}

// The leading keyword tokens of a command, up to its first argument.
std::string KeywordPrefix(const mi::Command& command) {
    std::string prefix;
    for (const mi::CommandTokenSpec& spec : command.GetPattern()) {
        if (spec.type != mi::CommandTokenType::kKeywordSet || spec.keywords.empty()) break;
        prefix += spec.keywords.front();
        prefix += ' ';
    }
    return prefix;
}

// True when every token of the pattern is a keyword, so the keyword prefix
// runs the command.
bool RunsAsIs(const mi::Command& command) {
    for (const mi::CommandTokenSpec& spec : command.GetPattern()) {
        if (spec.type != mi::CommandTokenType::kKeywordSet) return false;
    }
    return !command.GetPattern().empty();
}

} // namespace

void DebugUi::DrawCommandsTab() {
    DebugState& debug = debug_;
    const std::string filter = ToLower(debug.command_filter);

    std::vector<const mi::Command*> commands;
    for (const auto& command : mi::CommandRegistry::Get().GetCommands()) {
        commands.push_back(command.get());
    }
    std::sort(commands.begin(), commands.end(), [](const mi::Command* a, const mi::Command* b) {
        return FormatUsage(*a) < FormatUsage(*b);
    });

    ImGui::SetNextItemWidth(260.0f);
    ImGui::InputTextWithHint("##command_filter", "search by name or description",
                             &debug.command_filter);
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
        ImGui::SetTooltip("Case-insensitive. Matches the usage and the description.");
    }
    ImGui::TextWrapped(
        "Console copies the keywords of the command into the input. Run needs a command without arguments.");

    const ImGuiTableFlags flags = ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV |
                                  ImGuiTableFlags_ScrollY | ImGuiTableFlags_SizingStretchProp;
    const float height = std::max(ImGui::GetContentRegionAvail().y, 80.0f);
    if (ImGui::BeginTable("commands", 3, flags, ImVec2(0.0f, height))) {
        ImGui::TableSetupColumn("command", ImGuiTableColumnFlags_WidthStretch, 2.8f);
        ImGui::TableSetupColumn("description", ImGuiTableColumnFlags_WidthStretch, 2.2f);
        ImGui::TableSetupColumn("##actions", ImGuiTableColumnFlags_WidthFixed, 126.0f);
        ImGui::TableSetupScrollFreeze(0, 1);
        ImGui::TableHeadersRow();
        for (const mi::Command* command : commands) {
            const std::string usage = FormatUsage(*command);
            // The description on one line; the tooltip shows it whole.
            std::string line = command->GetDescription();
            for (char& c : line) {
                if (c == '\n' || c == '\r') c = ' ';
            }
            if (!Contains(ToLower(usage), filter) && !Contains(ToLower(line), filter)) {
                continue;
            }
            ImGui::PushID(command);
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            const bool hovered = ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip);
            ImGui::TextUnformatted(usage.c_str());
            if (hovered) {
                ImGui::SetTooltip("%s\n%s", usage.c_str(), command->GetDescription().c_str());
            }
            ImGui::TableNextColumn();
            ImGui::TextDisabled("%s", line.c_str());
            ImGui::TableNextColumn();
            if (ImGui::SmallButton("Console")) {
                SetConsoleInput(KeywordPrefix(*command));
            }
            if (RunsAsIs(*command)) {
                ImGui::SameLine();
                if (ImGui::SmallButton("Run")) ExecuteCommand(KeywordPrefix(*command));
                if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
                    ImGui::SetTooltip("Run the command now. Its output goes to the console.");
                }
            }
            ImGui::PopID();
        }
        ImGui::EndTable();
    }
}

} // namespace macromc::ui
