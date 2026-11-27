/*
 * Created: 2026/11/27
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_UI_COMMAND_COMPLETION_H
#define MACROMC_UI_COMMAND_COMPLETION_H

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace mi {
class Command;
}

namespace macromc::ui {

// One entry of the completion list under the console input.
struct CompletionCandidate {
    // Replaces the token being typed.
    std::string text;
    // Argument name for free tokens, empty for keywords.
    std::string note;
    // Description of the command the candidate belongs to.
    std::string description;
    const mi::Command* command = nullptr;
};

struct CompletionResult {
    // Replace [replace_begin, replace_end) of the line with a candidate's text.
    size_t replace_begin = 0;
    size_t replace_end = 0;
    // Sorted by text.
    std::vector<CompletionCandidate> candidates;
    // Name of the token being completed, e.g. "toggle" or "x". Empty when the
    // token is a keyword or nothing can be completed.
    std::string token_name;
};

// Candidates for the last token of the line. Gathers the completion of every
// command whose leading keywords match, so the list shows what each candidate
// belongs to. Must be called from the thread that owns the command registry.
CompletionResult CompleteCommand(std::string_view line);

// The usage of a command, one entry per pattern token. A token that may be
// omitted is wrapped in brackets, a free one in angle brackets.
std::vector<std::string> UsageTokens(const mi::Command& command);
std::string FormatUsage(const mi::Command& command);

// What the typed line points at, shown above the input while typing.
struct CommandHelp {
    enum class State {
        kEmpty,       // nothing typed
        kUnknown,     // no command starts with these tokens
        kIncomplete,  // a command matches, but the line cannot run yet
        kReady,       // Enter runs the line
    };
    State state = State::kEmpty;
    const mi::Command* command = nullptr;
    std::vector<std::string> usage;
    std::string description;
    // Index of the token being typed, counted in usage tokens. Equals
    // usage.size() when the line is complete.
    size_t token_index = 0;
};
CommandHelp DescribeCommand(std::string_view line);

} // namespace macromc::ui

#endif // MACROMC_UI_COMMAND_COMPLETION_H
