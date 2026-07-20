/*
 * Created: 2025/12/25
 * Author:  hineven
 * See LICENSE for licensing.
 */
#include <sstream>
#include <algorithm>
#include <format>
#include <glm/glm.hpp>
#include <core/infra.h>
#include <core/util/command_line.h>
#include <renderer/mi_console.h>
#include <renderer/mi_cvar.h>

MI_NAMESPACE_BEGIN

static inline std::string trim(const std::string& s) {
    size_t start = s.find_first_not_of(" \t\r\n");
    if (start == std::string::npos) return "";
    size_t end = s.find_last_not_of(" \t\r\n");
    return s.substr(start, end - start + 1);
}

static std::vector<std::string> CompleteCVarId(std::string_view prefix) {
    auto &reg = CVarRegistry::GetInstance();
    auto list = reg.GetAllCVars();

    std::vector<std::string> out;
    out.reserve(list.size());
    for (auto *e : list) {
        const auto &id = e->GetId();
        if (prefix.empty() || id.rfind(std::string(prefix), 0) == 0) {
            out.push_back(id);
        }
    }

    std::sort(out.begin(), out.end());
    return out;
}

void Console::RegisterCommands() {
    CommandRegistry::Get().MakeAndRegisterWithResult(
        "set_cvar",
        {
            CommandTokenSpec::KeywordSet({"s"}),
            CommandTokenSpec::Free({}, "cvar", &CompleteCVarId),
            CommandTokenSpec::Free({}, "value"),
        },
        [](const CommandMatchResult &match) -> CommandExecuteResult {
            // args: ["s", <cvar>, <value>]
            if (match.args.size() < 2) {
                return {.ok = false, .message = "expected 's <cvar> <value>'"};
            }

            const std::string &name = match.args[1];

            auto& reg = CVarRegistry::GetInstance();
            CVarBase* base = reg.GetCVar(name);
            if (!base) {
                return {.ok = false, .message = std::format("unknown cvar '{}'", name)};
            }

            // Query form (currently unreachable through CommandRegistry::Match since
            // 'value' has no default; kept for direct invocation).
            if (match.args.size() < 3 || match.args[2].empty()) {
                return {.ok = true, .message = std::format("{}\n{}", base->ToString(), base->GetDescription())};
            }

            const std::string &value = match.args[2];
            if (!base->FromString(value)) {
                return {.ok = false, .message = std::format("invalid value '{}' for cvar '{}'", value, name)};
            }
            return {.ok = true, .message = std::format("{} = {}", name, base->ToString())};
        },
        "Set a console variable to a new value."
    );
}

MI_NAMESPACE_END
