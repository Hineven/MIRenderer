/*
 * Created: 2026/11/27
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "ui/command_completion.h"

#include <algorithm>
#include <filesystem>
#include <map>
#include <utility>

#include "core/infra.h"
#include "core/util/command_line.h"

namespace macromc::ui {

namespace {

std::string TokenText(const mi::CommandTokenSpec& spec) {
    std::string text;
    switch (spec.type) {
    case mi::CommandTokenType::kKeywordSet:
        if (spec.keywords.size() == 1) {
            text = spec.keywords.front();
            break;
        }
        text = "{";
        for (size_t i = 0; i < spec.keywords.size(); ++i) {
            if (i > 0) text += "|";
            text += spec.keywords[i];
        }
        text += "}";
        break;
    case mi::CommandTokenType::kPath:
        text = "<" + (spec.name.empty() ? std::string("path") : spec.name) + ">";
        break;
    case mi::CommandTokenType::kFree:
        text = "<" + (spec.name.empty() ? std::string("value") : spec.name) + ">";
        break;
    }
    if (!spec.default_value.empty()) text = "[" + text + "]";
    return text;
}

// Index of the pattern token the caret is in: the next one after a trailing
// space, otherwise the one the last token belongs to.
size_t TypedTokenIndex(const mi::CommandLineTokenizeResult& tokens) {
    if (tokens.tokens.empty()) return 0;
    return tokens.ends_with_space ? tokens.tokens.size() : tokens.tokens.size() - 1;
}

} // namespace

std::vector<std::string> UsageTokens(const mi::Command& command) {
    std::vector<std::string> tokens;
    tokens.reserve(command.GetPattern().size());
    for (const auto& spec : command.GetPattern()) tokens.push_back(TokenText(spec));
    return tokens;
}

std::string FormatUsage(const mi::Command& command) {
    const std::vector<std::string> tokens = UsageTokens(command);
    std::string out;
    for (const auto& token : tokens) {
        if (!out.empty()) out += ' ';
        out += token;
    }
    return out.empty() ? command.GetName() : out;
}

CompletionResult CompleteCommand(std::string_view line) {
    CompletionResult result;
    mi::CommandLineCompletionRequest request;
    request.line = line;
    request.cursor_pos = line.size();
    const mi::CommandRegistry& registry = mi::CommandRegistry::Get();
    const std::filesystem::path resource_root = mi::GetInfra().GetResourceDirectory();
    const size_t target_index = TypedTokenIndex(mi::CommandLineTokenize(line));

    std::map<std::string, size_t> index_of;  // candidate text -> index
    bool any = false;
    for (const auto& command : registry.GetCommands()) {
        const std::optional<mi::CommandLineCompletionResult> completion =
            command->Complete(request, resource_root);
        if (!completion) continue;
        if (!any) {
            result.replace_begin = completion->replace_begin;
            result.replace_end = completion->replace_end;
            any = true;
        } else {
            result.replace_begin = std::max(result.replace_begin, completion->replace_begin);
            result.replace_end = std::min(result.replace_end, completion->replace_end);
        }
        // The name of the argument being completed, shared by all candidates
        // of this command.
        const auto& pattern = command->GetPattern();
        std::string note;
        if (target_index < pattern.size()) note = pattern[target_index].name;
        if (result.token_name.empty()) result.token_name = note;
        for (const auto& item : completion->items) {
            const size_t index = result.candidates.size();
            if (index_of.emplace(item.text, index).second) {
                result.candidates.push_back(
                    {item.text, note, command->GetDescription(), command.get()});
            }
        }
    }

    if (!any || result.replace_begin > result.replace_end) {
        result.replace_begin = line.size();
        result.replace_end = line.size();
        result.candidates.clear();
        result.token_name.clear();
        return result;
    }
    // The map is ordered by text; rebuild the list in that order.
    std::vector<CompletionCandidate> sorted;
    sorted.reserve(result.candidates.size());
    for (const auto& [text, index] : index_of) sorted.push_back(result.candidates[index]);
    result.candidates = std::move(sorted);
    return result;
}

CommandHelp DescribeCommand(std::string_view line) {
    CommandHelp help;
    const mi::CommandLineTokenizeResult tokens = mi::CommandLineTokenize(line);
    if (tokens.tokens.empty()) return help;

    const std::optional<mi::CommandMatchResult> match = mi::CommandRegistry::Get().Match(line);
    if (match && match->command) {
        help.command = match->command;
        help.state = match->kind == mi::CommandMatchKind::kFull
            ? CommandHelp::State::kReady
            : CommandHelp::State::kIncomplete;
    } else {
        // The line is a keyword prefix: point at what the completion would
        // continue it to.
        const CompletionResult completion = CompleteCommand(line);
        help.command = completion.candidates.empty() ? nullptr
                                                      : completion.candidates.front().command;
        if (!help.command) {
            help.state = CommandHelp::State::kUnknown;
            return help;
        }
        help.state = CommandHelp::State::kIncomplete;
    }
    help.usage = UsageTokens(*help.command);
    help.description = help.command->GetDescription();
    // Equal to usage.size() once every token of the pattern has been typed.
    help.token_index = tokens.ends_with_space ? tokens.tokens.size()
                                               : tokens.tokens.size() - 1;
    if (help.token_index > help.usage.size()) help.token_index = help.usage.size();
    return help;
}

} // namespace macromc::ui
