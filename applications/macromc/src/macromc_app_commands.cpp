/*
 * Created: 2026/06/17
 * Author:  hineven
 * See LICENSE for licensing.
 */

// Console command registration for MacroMC. Commands are registered into the
// global mi::CommandRegistry; their results go through MI_LOG, which the
// console shows.

#include "macromc_app.h"

#include <array>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <glm/trigonometric.hpp>

#include "core/infra.h"
#include "core/util/command_line.h"
#include "profiler/profiler.h"
#include "ui/debug_ui.h"

MACROMC_NAMESPACE_BEGIN

namespace {

// Format a single metric snapshot as one log line. Timers show a distribution
// (avg/min/max/last + count); counters/gauges show their value.
std::string FormatMetric(const MetricSnapshot& m) {
    auto us = [](uint64_t ns) { return ns / 1000.0; };  // ns -> microseconds
    if (m.type == MetricType::kTimer) {
        double avg = m.call_count ? us(m.total_ns / m.call_count) : 0.0;
        return std::format("  [T] {:<28} avg={:.1f}us min={:.1f}us max={:.1f}us "
                           "last={:.1f}us n={}",
                           m.name, avg, us(m.min_ns), us(m.max_ns), us(m.last_ns),
                           m.call_count);
    }
    const char* tag = (m.type == MetricType::kCounter) ? "[C]" : "[G]";
    return std::format("  {} {:<28} value={}", tag, m.name, m.value);
}

// Completion of a free token that takes one of `words`.
mi::CommandTokenSpec::FreeCompletionFn CompleteWords(std::vector<std::string> words) {
    return [words = std::move(words)](std::string_view prefix) {
        std::vector<std::string> matches;
        for (const std::string& word : words) {
            if (word.starts_with(prefix)) matches.push_back(word);
        }
        return matches;
    };
}

// The words the on/off arguments of the UI commands take.
mi::CommandTokenSpec::FreeCompletionFn OnOffCompletion() {
    return CompleteWords({"toggle", "on", "off"});
}

// `text` quoted and escaped, as a JSON string.
std::string JsonString(std::string_view text) {
    std::string out = "\"";
    for (const char c : text) {
        if (c == '"' || c == '\\') out += '\\';
        out += c;
    }
    return out + "\"";
}

// The three integer coordinates of a world edit command. Nullopt when one of
// them is not a whole integer.
std::optional<std::array<int, 3>> ParseBlockCoords(const mi::CommandMatchResult& match) {
    std::array<int, 3> out {};
    for (int i = 0; i < 3; ++i) {
        const std::string& text = match.args[static_cast<size_t>(3 + i)];
        size_t used = 0;
        try {
            out[static_cast<size_t>(i)] = std::stoi(text, &used);
        } catch (const std::exception&) {
            return std::nullopt;
        }
        if (used != text.size()) return std::nullopt;
    }
    return out;
}

// The edits behind mc.world. A placement puts a block into air, a break sets
// air, a setblock replaces whatever the position holds. The commands run on
// the gameplay thread, which owns the world. Without coordinates a placement
// or a break takes the block the crosshair pick names: for a placement, the
// one in front of the picked block. Without a block name a placement puts the
// block in hand.
enum class WorldEdit : uint8_t { kPlace, kBreak, kSetblock };

mi::CommandExecuteResult RunWorldEdit(MacroMCApp& app, const mi::CommandMatchResult& match, WorldEdit edit) {
    const bool place = edit == WorldEdit::kPlace;
    const bool setblock = edit == WorldEdit::kSetblock;
    const char* usage = place ? "usage: mc world place [x y z] [block]"
                       : setblock ? "usage: mc world setblock <x y z> <block>"
                                  : "usage: mc world break [x y z]";
    glm::ivec3 block;
    bool from_pick = false;
    if (!setblock && match.args[3] == "pick" && match.args[4] == "pick" && match.args[5] == "pick") {
        const PlayerPickSnapshot pick = app.GetPickSnapshot();
        if (!pick.has_hit) return {false, "no block within reach", {}};
        block = place ? pick.hit.block + pick.hit.normal : pick.hit.block;
        from_pick = true;
    } else {
        const auto coords = ParseBlockCoords(match);
        if (!coords) return {false, usage, {}};
        block = glm::ivec3((*coords)[0], (*coords)[1], (*coords)[2]);
    }
    // What the edit puts: the block in hand or the one the command names. A
    // break puts air.
    BlockId block_id = kAirBlockId;
    if (place || setblock) {
        const std::string& wanted = match.args[6];
        const BlockDefinition* named = wanted == "hand"
            ? GetGlobalBlockRegistry().GetDefinition(app.HeldBlock())
            : GetGlobalBlockRegistry().GetDefinition(wanted);
        if (!named) {
            return {false, std::format("unknown block {}. {}", wanted, usage), {}};
        }
        block_id = named->id;
    }
    std::string reason;
    // A placement is the use of a block in hand: where it goes must be air.
    const bool edited = app.EditBlock(block, block_id, place, reason);
    const BlockDefinition* def = GetGlobalBlockRegistry().GetDefinition(block_id);
    const std::string& name = def ? def->name : std::format("block {}", static_cast<int>(block_id));
    const char* verb = place ? "placed" : setblock ? "set" : "broke";
    return {edited,
            edited ? std::format("{} {} at ({}, {}, {})", verb, name, block.x, block.y, block.z)
                   : reason,
            std::format(R"({{"ok":{},"block":[{},{},{}],"from_pick":{},"block_id":{},"block_name":{}}})",
                        edited, block.x, block.y, block.z, from_pick, block_id, JsonString(name))};
}

// Body of mc.player.hand. Without an argument it reports the block in hand.
// next and prev step through the list as the wheel does; a block name holds
// that block.
mi::CommandExecuteResult RunHand(MacroMCApp& app, const mi::CommandMatchResult& match) {
    const std::string& word = match.args[3];
    if (word == "next") {
        app.StepHand(1);
    } else if (word == "prev") {
        app.StepHand(-1);
    } else if (word != "show" && !app.SelectHand(word)) {
        return {false, std::format("the hand does not carry {}. usage: mc player hand [next|prev|block]", word), {}};
    }
    const BlockDefinition* def = GetGlobalBlockRegistry().GetDefinition(app.HeldBlock());
    const std::string name = def ? def->name : std::string("none");
    return {true,
            std::format("in hand: {}", name),
            std::format(R"({{"block_id":{},"block_name":{}}})", app.HeldBlock(), JsonString(name))};
}

// The tab names of the debug window.
mi::CommandTokenSpec::FreeCompletionFn DebugTabCompletion() {
    std::vector<std::string> names;
    for (const ui::DebugTabInfo& info : ui::DebugTabInfos()) names.push_back(info.name);
    return CompleteWords(std::move(names));
}

// The layer names of the terrain map.
mi::CommandTokenSpec::FreeCompletionFn TerrainLayerCompletion() {
    std::vector<std::string> names;
    for (const char* name : ui::TerrainMapLayerNames()) names.push_back(name);
    return CompleteWords(std::move(names));
}

// The tab names of the debug window, as the usage line prints them.
std::string DebugTabUsage() {
    std::string usage = "mc ui tab <";
    for (const ui::DebugTabInfo& info : ui::DebugTabInfos()) {
        if (usage.back() != '<') usage += "|";
        usage += info.name;
    }
    return usage + ">";
}

// Reads the on/off argument of a command: the entry of `args` at `index`, or
// "toggle" when it is missing.
bool ParseOnOff(const std::vector<std::string>& args, size_t index, bool current) {
    const std::string arg = args.size() > index ? args[index] : std::string("toggle");
    if (arg.empty() || arg == "toggle") return !current;
    return arg == "1" || arg == "true" || arg == "on";
}

// The layer names of the terrain map, as the usage line prints them.
std::string TerrainLayerUsage() {
    std::string usage = "mc map layer <";
    for (const char* name : ui::TerrainMapLayerNames()) {
        if (usage.back() != '<') usage += "|";
        usage += name;
    }
    return usage + ">";
}

// Reads the free arguments of a command from `first` on as doubles, one per
// entry of `defaults`. An entry that is set fills in a missing argument; an
// empty one makes the argument required. Nullopt on a missing or invalid one.
std::optional<std::vector<double>> ParseDoubles(
    const std::vector<std::string>& args, size_t first,
    const std::vector<std::optional<double>>& defaults) {
    std::vector<double> values;
    for (size_t i = 0; i < defaults.size(); ++i) {
        if (first + i < args.size()) {
            try {
                values.push_back(std::stod(args[first + i]));
            } catch (const std::exception&) {
                return std::nullopt;
            }
        } else if (defaults[i]) {
            values.push_back(*defaults[i]);
        } else {
            return std::nullopt;
        }
    }
    return values;
}

mi::CommandExecuteResult TimeQueryResult(MacroMCApp& app, std::string prefix = "time") {
    auto& cycle = app.GetDayNightCycle();
    const auto state = cycle.Evaluate();
    const double sun_degrees = glm::degrees(state.sun_elevation_radians);
    const double moon_degrees = glm::degrees(state.moon_elevation_radians);
    const char* source = state.moon_active ? "moon" : "sun";
    return {true,
        std::format("{}: day={} hour={:.6f} day_length={:.3f}min auto={} speed={:.3f} "
                    "sun={:.3f}deg moon={:.3f}deg phase={:.4f} source={}",
            prefix, cycle.GetDayIndex(), cycle.GetTimeOfDayHours(), cycle.GetDayLengthSeconds() / 60.0,
            !cycle.IsPaused(), cycle.GetTimeScale(), sun_degrees, moon_degrees,
            state.moon_illumination, source),
        std::format(R"({{"day":{},"absolute_days":{:.12f},"hours":{:.9f},"scale":{:.6f},)"
                    R"("effective_scale":{:.6f},"day_length_seconds":{:.3f},"auto":{},"paused":{},)"
                    R"("sun_elevation_degrees":{:.6f},"moon_elevation_degrees":{:.6f},)"
                    R"("moon_illumination":{:.8f},"source":{}}})",
            cycle.GetDayIndex(), cycle.GetAbsoluteDays(), cycle.GetTimeOfDayHours(),
            cycle.GetTimeScale(), cycle.GetEffectiveTimeScale(), cycle.GetDayLengthSeconds(),
            !cycle.IsPaused(), cycle.IsPaused(), sun_degrees, moon_degrees,
            state.moon_illumination, JsonString(source))};
}

std::optional<double> ParseTimeOfDay(std::string_view text) {
    if (text == "midnight") return 0.0;
    if (text == "sunrise") return 6.0;
    if (text == "day") return 8.0;
    if (text == "noon") return 12.0;
    if (text == "sunset") return 18.0;
    if (text == "night") return 20.0;
    try {
        size_t used = 0;
        const double value = std::stod(std::string(text), &used);
        if (used == text.size() && std::isfinite(value)) return value;
    } catch (const std::exception&) {
    }
    return std::nullopt;
}

} // namespace

void RegisterMacroMCCommands(MacroMCApp& app) {
    // mc profiler dump — print all collected metrics.
    mi::CommandRegistry::Get().MakeAndRegister(
        "mc.profiler.dump",
        {mi::CommandTokenSpec::KeywordSet({"mc"}),
         mi::CommandTokenSpec::KeywordSet({"profiler"}),
         mi::CommandTokenSpec::KeywordSet({"dump"})},
        [prof = app.GetProfiler()](const mi::CommandMatchResult&) {
            if (!prof) {
                MI_LOG(mi::MIInfraLogType::kWarning, "mc.profiler.dump: no active profiler");
                return;
            }
            auto snaps = prof->GetSnapshot();
            MI_LOG(mi::MIInfraLogType::kInfo,
                   "mc.profiler.dump: {} metrics", snaps.size());
            for (const auto& m : snaps) {
                MI_LOG(mi::MIInfraLogType::kInfo, "{}", FormatMetric(m));
            }
        });

    // mc profiler reset — clear all metrics.
    mi::CommandRegistry::Get().MakeAndRegister(
        "mc.profiler.reset",
        {mi::CommandTokenSpec::KeywordSet({"mc"}),
         mi::CommandTokenSpec::KeywordSet({"profiler"}),
         mi::CommandTokenSpec::KeywordSet({"reset"})},
        [prof = app.GetProfiler()](const mi::CommandMatchResult&) {
            if (prof) {
                prof->Reset();
                MI_LOG(mi::MIInfraLogType::kInfo, "mc.profiler.reset: metrics cleared");
            }
        });

    mi::CommandRegistry::Get().MakeAndRegisterWithResult(
        "mc.time.set",
        {mi::CommandTokenSpec::KeywordSet({"mc"}),
         mi::CommandTokenSpec::KeywordSet({"time"}),
         mi::CommandTokenSpec::KeywordSet({"set"}),
         mi::CommandTokenSpec::Free({}, "hours|midnight|sunrise|day|noon|sunset|night",
             CompleteWords({"midnight", "sunrise", "day", "noon", "sunset", "night"}))},
        [&app](const mi::CommandMatchResult& match) -> mi::CommandExecuteResult {
            const auto hours = ParseTimeOfDay(match.args[3]);
            if (!hours) return {false, "usage: mc time set <hours|midnight|sunrise|day|noon|sunset|night>", {}};
            app.GetDayNightCycle().SetTimeOfDayHours(*hours);
            return TimeQueryResult(app, "time set");
        },
        "Set the local solar time in hours or with a named preset.");
    mi::CommandRegistry::Get().MakeAndRegisterWithResult(
        "mc.time.add",
        {mi::CommandTokenSpec::KeywordSet({"mc"}),
         mi::CommandTokenSpec::KeywordSet({"time"}),
         mi::CommandTokenSpec::KeywordSet({"add"}),
         mi::CommandTokenSpec::Free({}, "hours")},
        [&app](const mi::CommandMatchResult& match) -> mi::CommandExecuteResult {
            try {
                const double hours = std::stod(match.args[3]);
                if (!std::isfinite(hours)) throw std::invalid_argument("hours");
                app.GetDayNightCycle().AddHours(hours);
                return TimeQueryResult(app, "time add");
            } catch (const std::exception&) {
                return {false, "usage: mc time add <hours>", {}};
            }
        },
        "Advance game time by a signed number of hours.");
    mi::CommandRegistry::Get().MakeAndRegisterWithResult(
        "mc.time.pause",
        {mi::CommandTokenSpec::KeywordSet({"mc"}),
         mi::CommandTokenSpec::KeywordSet({"time"}),
         mi::CommandTokenSpec::KeywordSet({"pause"})},
        [&app](const mi::CommandMatchResult&) {
            app.GetDayNightCycle().SetPaused(true);
            return TimeQueryResult(app, "time paused");
        },
        "Pause day-night progression.");
    mi::CommandRegistry::Get().MakeAndRegisterWithResult(
        "mc.time.resume",
        {mi::CommandTokenSpec::KeywordSet({"mc"}),
         mi::CommandTokenSpec::KeywordSet({"time"}),
         mi::CommandTokenSpec::KeywordSet({"resume"})},
        [&app](const mi::CommandMatchResult&) {
            app.GetDayNightCycle().SetPaused(false);
            return TimeQueryResult(app, "time resumed");
        },
        "Resume day-night progression.");
    mi::CommandRegistry::Get().MakeAndRegisterWithResult(
        "mc.time.day_length",
        {mi::CommandTokenSpec::KeywordSet({"mc"}),
         mi::CommandTokenSpec::KeywordSet({"time"}),
         mi::CommandTokenSpec::KeywordSet({"day_length"}),
         mi::CommandTokenSpec::Free({}, "minutes")},
        [&app](const mi::CommandMatchResult& match) -> mi::CommandExecuteResult {
            try {
                const double minutes = std::stod(match.args[3]);
                if (!app.GetDayNightCycle().SetDayLengthSeconds(minutes * 60.0)) {
                    return {false, "day length must be a finite positive number of minutes", {}};
                }
                return TimeQueryResult(app, "time day_length");
            } catch (const std::exception&) {
                return {false, "usage: mc time day_length <minutes>", {}};
            }
        },
        "Set real minutes of a complete day at 60 gameplay TPS; 90 selects an hour and a half.");
    mi::CommandRegistry::Get().MakeAndRegisterWithResult(
        "mc.time.auto",
        {mi::CommandTokenSpec::KeywordSet({"mc"}),
         mi::CommandTokenSpec::KeywordSet({"time"}),
         mi::CommandTokenSpec::KeywordSet({"auto"}),
         mi::CommandTokenSpec::Free("toggle", "on|off|toggle", OnOffCompletion())},
        [&app](const mi::CommandMatchResult& match) {
            auto& cycle = app.GetDayNightCycle();
            const bool automatic = ParseOnOff(match.args, 3, !cycle.IsPaused());
            cycle.SetPaused(!automatic);
            return TimeQueryResult(app, automatic ? "time auto on" : "time auto off");
        },
        "Enable or disable automatic day-night progression: mc time auto [on|off|toggle].");
    mi::CommandRegistry::Get().MakeAndRegisterWithResult(
        "mc.time.speed",
        {mi::CommandTokenSpec::KeywordSet({"mc"}),
         mi::CommandTokenSpec::KeywordSet({"time"}),
         mi::CommandTokenSpec::KeywordSet({"speed"}),
         mi::CommandTokenSpec::Free({}, "scale")},
        [&app](const mi::CommandMatchResult& match) -> mi::CommandExecuteResult {
            try {
                const double scale = std::stod(match.args[3]);
                if (!app.GetDayNightCycle().SetTimeScale(scale)) {
                    return {false, "time scale must be finite and non-negative", {}};
                }
                return TimeQueryResult(app, "time speed");
            } catch (const std::exception&) {
                return {false, "usage: mc time speed <non-negative scale>", {}};
            }
        },
        "Set the day-night progression multiplier; zero stops time.");
    mi::CommandRegistry::Get().MakeAndRegisterWithResult(
        "mc.time.query",
        {mi::CommandTokenSpec::KeywordSet({"mc"}),
         mi::CommandTokenSpec::KeywordSet({"time"}),
         mi::CommandTokenSpec::KeywordSet({"query"})},
        [&app](const mi::CommandMatchResult&) { return TimeQueryResult(app); },
        "Print the game date, solar time, celestial elevations and active light.");

    mi::CommandRegistry::Get().MakeAndRegisterWithResult(
        "mc.ui.console",
        {mi::CommandTokenSpec::KeywordSet({"mc"}),
         mi::CommandTokenSpec::KeywordSet({"ui"}),
         mi::CommandTokenSpec::KeywordSet({"console"}),
         mi::CommandTokenSpec::Free("toggle", "on|off|toggle", OnOffCompletion())},
        [&app](const mi::CommandMatchResult& match) -> mi::CommandExecuteResult {
            if (!app.HasUi()) {
                return {false, "MacroMC debug UI is disabled", {}};
            }
            const bool visible = ParseOnOff(match.args, 3, app.IsConsoleVisible());
            app.SetConsoleVisible(visible);
            return {true, visible ? "console visible" : "console hidden", {}};
        },
        "Show or hide the MacroMC console: mc ui console [on|off|toggle].");

    mi::CommandRegistry::Get().MakeAndRegisterWithResult(
        "mc.ui.debug",
        {mi::CommandTokenSpec::KeywordSet({"mc"}),
         mi::CommandTokenSpec::KeywordSet({"ui"}),
         mi::CommandTokenSpec::KeywordSet({"debug"}),
         mi::CommandTokenSpec::Free("toggle", "on|off|toggle", OnOffCompletion())},
        [&app](const mi::CommandMatchResult& match) -> mi::CommandExecuteResult {
            if (!app.HasUi()) {
                return {false, "MacroMC debug UI is disabled", {}};
            }
            const bool visible = ParseOnOff(match.args, 3, app.IsDebugVisible());
            app.ShowDebugWindow(visible);
            return {true, visible ? "debug window shown" : "debug window hidden", {}};
        },
        "Show or hide the debug window: mc ui debug [on|off|toggle].\n"
        "Shown, it stays up while the menu is closed.");

    mi::CommandRegistry::Get().MakeAndRegisterWithResult(
        "mc.ui.tab",
        {mi::CommandTokenSpec::KeywordSet({"mc"}),
         mi::CommandTokenSpec::KeywordSet({"ui"}),
         mi::CommandTokenSpec::KeywordSet({"tab"}),
         mi::CommandTokenSpec::Free({}, "tab", DebugTabCompletion())},
        [&app](const mi::CommandMatchResult& match) -> mi::CommandExecuteResult {
            if (!app.HasUi()) {
                return {false, "MacroMC debug UI is disabled", {}};
            }
            const std::string name = match.args.size() > 3 ? match.args[3] : std::string{};
            if (!app.ShowDebugTab(name)) {
                return {false, "usage: " + DebugTabUsage(), {}};
            }
            return {true, "debug window on the " + name + " tab", {}};
        },
        "Show a tab of the debug window: mc ui tab <name>.");

    // ---- Macro terrain map (the Terrain tab) ----
    mi::CommandRegistry::Get().MakeAndRegisterWithResult(
        "mc.map.view",
        {mi::CommandTokenSpec::KeywordSet({"mc"}),
         mi::CommandTokenSpec::KeywordSet({"map"}),
         mi::CommandTokenSpec::KeywordSet({"view"}),
         mi::CommandTokenSpec::Free({}, "x"),
         mi::CommandTokenSpec::Free({}, "z"),
         mi::CommandTokenSpec::Free({}, "width_m")},
        [&app](const mi::CommandMatchResult& match) -> mi::CommandExecuteResult {
            ui::DebugUi* ui = app.GetDebugUi();
            const auto values = ui ? ParseDoubles(match.args, 3, {{}, {}, {}}) : std::nullopt;
            if (!values) return {false, "usage: mc map view <x> <z> <width_m>", {}};
            ui->SetTerrainView((*values)[0], (*values)[1], (*values)[2]);
            app.ShowDebugTab("terrain");
            return {true, std::format("terrain map centered on x {:.0f}, z {:.0f}, {:.0f} m wide",
                                      (*values)[0], (*values)[1], (*values)[2]),
                    {}};
        },
        "Show the terrain map centered on a world position, width_m meters wide.");

    mi::CommandRegistry::Get().MakeAndRegisterWithResult(
        "mc.map.layer",
        {mi::CommandTokenSpec::KeywordSet({"mc"}),
         mi::CommandTokenSpec::KeywordSet({"map"}),
         mi::CommandTokenSpec::KeywordSet({"layer"}),
         mi::CommandTokenSpec::Free({}, "layer", TerrainLayerCompletion())},
        [&app](const mi::CommandMatchResult& match) -> mi::CommandExecuteResult {
            const std::string name = match.args.size() > 3 ? match.args[3] : std::string{};
            if (!app.GetDebugUi() || !app.GetDebugUi()->SetTerrainLayer(name)) {
                return {false, "usage: " + TerrainLayerUsage(), {}};
            }
            app.ShowDebugTab("terrain");
            return {true, "terrain map shows the " + name + " layer", {}};
        },
        "Color the terrain map by a layer of the macro terrain.");

    mi::CommandRegistry::Get().MakeAndRegisterWithResult(
        "mc.map.sample",
        {mi::CommandTokenSpec::KeywordSet({"mc"}),
         mi::CommandTokenSpec::KeywordSet({"map"}),
         mi::CommandTokenSpec::KeywordSet({"sample"}),
         mi::CommandTokenSpec::Free({}, "x"),
         mi::CommandTokenSpec::Free({}, "z")},
        [&app](const mi::CommandMatchResult& match) -> mi::CommandExecuteResult {
            const auto values = ParseDoubles(match.args, 3, {{}, {}});
            if (!values) return {false, "usage: mc map sample <x> <z>", {}};
            const auto terrain = app.GetMacroTerrain();
            if (!terrain) return {false, "the macro terrain is not loaded yet", {}};
            return {true, ui::DescribeMacroTerrain(*terrain, (*values)[0], (*values)[1]), {}};
        },
        "Print the macro terrain at a world position: elevation, water, slope, landform,\n"
        "lithology, surface material, soil, climate, drainage area and denudation.");

    mi::CommandRegistry::Get().MakeAndRegisterWithResult(
        "mc.map.tp",
        {mi::CommandTokenSpec::KeywordSet({"mc"}),
         mi::CommandTokenSpec::KeywordSet({"map"}),
         mi::CommandTokenSpec::KeywordSet({"tp"}),
         mi::CommandTokenSpec::Free({}, "x"),
         mi::CommandTokenSpec::Free({}, "z"),
         mi::CommandTokenSpec::Free("48", "altitude_m"),
         mi::CommandTokenSpec::Free("-35", "pitch_deg")},
        [&app](const mi::CommandMatchResult& match) -> mi::CommandExecuteResult {
            ui::DebugUi* ui = app.GetDebugUi();
            const auto values = ui ? ParseDoubles(match.args, 3, {{}, {}, {48.0}, {-35.0}})
                                   : std::nullopt;
            if (!values) {
                return {false, "usage: mc map tp <x> <z> [altitude_m] [pitch_deg]", {}};
            }
            if (!ui->TeleportToTerrain((*values)[0], (*values)[1], static_cast<float>((*values)[2]),
                                       static_cast<float>((*values)[3]))) {
                return {false, "the macro terrain is not loaded yet", {}};
            }
            return {true, std::format("teleported above x {:.0f}, z {:.0f}, {:.0f} m over the ground",
                                      (*values)[0], (*values)[1], (*values)[2]),
                    {}};
        },
        "Teleport the player above the ground at a world position, as the Teleport button of\n"
        "the terrain map does. The arrival looks north, down by pitch_deg.");

    // ---- Player (fly camera) ----
    mi::CommandRegistry::Get().MakeAndRegisterWithResult(
        "mc.player.pos",
        {mi::CommandTokenSpec::KeywordSet({"mc"}),
         mi::CommandTokenSpec::KeywordSet({"player"}),
         mi::CommandTokenSpec::KeywordSet({"pos"})},
        [&app](const mi::CommandMatchResult&) -> mi::CommandExecuteResult {
            auto* player = app.GetPlayer();
            if (!player) return {false, "player not initialized", {}};
            const auto& p = player->GetPosition();
            return {true,
                    std::format("pos=({:.3f}, {:.3f}, {:.3f}) yaw={:.2f} pitch={:.2f} (deg)",
                                p.x, p.y, p.z,
                                glm::degrees(player->GetYaw()),
                                glm::degrees(player->GetPitch())),
                    {}};
        },
        "Print the fly-camera player position and view angles.");

    mi::CommandRegistry::Get().MakeAndRegisterWithResult(
        "mc.player.pick",
        {mi::CommandTokenSpec::KeywordSet({"mc"}),
         mi::CommandTokenSpec::KeywordSet({"player"}),
         mi::CommandTokenSpec::KeywordSet({"pick"})},
        [&app](const mi::CommandMatchResult&) -> mi::CommandExecuteResult {
            const PlayerPickSnapshot pick = app.GetPickSnapshot();
            if (!pick.has_hit) {
                return {true,
                        std::format("no block within reach (collision chunks={}, bodies={})",
                                    pick.physics_chunks, pick.physics_bodies),
                        std::format(R"({{"hit":false,"physics_chunks":{},"physics_bodies":{}}})",
                                    pick.physics_chunks, pick.physics_bodies)};
            }
            const VoxelPickHit& hit = pick.hit;
            const BlockDefinition* def = GetGlobalBlockRegistry().GetDefinition(pick.block_id);
            const std::string name = def ? def->name : std::string("unknown");
            const glm::ivec3 place = hit.block + hit.normal;
            const ChunkCoord chunk = BlockWorldToChunkCoord(hit.block);
            return {true,
                    std::format("pick=({}, {}, {}) {} dist={:.2f} normal=({}, {}, {}) class={} "
                                "place=({}, {}, {})",
                                hit.block.x, hit.block.y, hit.block.z, name, hit.distance,
                                hit.normal.x, hit.normal.y, hit.normal.z, BlockClassName(hit.block_class),
                                place.x, place.y, place.z),
                    std::format(R"({{"hit":true,"block":[{},{},{}],"normal":[{},{},{}],"distance":{:.3f},)"
                                R"("block_id":{},"block_name":{},"class":{},"place":[{},{},{}],"chunk":[{},{},{}],)"
                                R"("physics_chunks":{},"physics_bodies":{}}})",
                                hit.block.x, hit.block.y, hit.block.z, hit.normal.x, hit.normal.y,
                                hit.normal.z, hit.distance, pick.block_id, JsonString(name),
                                JsonString(BlockClassName(hit.block_class)), place.x, place.y, place.z,
                                chunk.x, chunk.y, chunk.z, pick.physics_chunks, pick.physics_bodies)};
        },
        "Print the block the crosshair points at: block, face normal, distance, class and the\n"
        "position a new block would take. Water is passed over.");

    mi::CommandRegistry::Get().MakeAndRegisterWithResult(
        "mc.world.place",
        {mi::CommandTokenSpec::KeywordSet({"mc"}),
         mi::CommandTokenSpec::KeywordSet({"world"}),
         mi::CommandTokenSpec::KeywordSet({"place"}),
         mi::CommandTokenSpec::Free("pick", "x"),
         mi::CommandTokenSpec::Free("pick", "y"),
         mi::CommandTokenSpec::Free("pick", "z"),
         mi::CommandTokenSpec::Free("hand", "block")},
        [&app](const mi::CommandMatchResult& match) { return RunWorldEdit(app, match, WorldEdit::kPlace); },
        "Place a block: mc world place [x y z] [block]. The block is the one in hand unless the\n"
        "command names one. Without coordinates the block takes the position in front of the one\n"
        "the crosshair points at. The target must be air.");
    mi::CommandRegistry::Get().MakeAndRegisterWithResult(
        "mc.world.break",
        {mi::CommandTokenSpec::KeywordSet({"mc"}),
         mi::CommandTokenSpec::KeywordSet({"world"}),
         mi::CommandTokenSpec::KeywordSet({"break"}),
         mi::CommandTokenSpec::Free("pick", "x"),
         mi::CommandTokenSpec::Free("pick", "y"),
         mi::CommandTokenSpec::Free("pick", "z")},
        [&app](const mi::CommandMatchResult& match) { return RunWorldEdit(app, match, WorldEdit::kBreak); },
        "Set a block to air: mc world break [x y z]. Without coordinates the block the crosshair\n"
        "points at is broken.");
    mi::CommandRegistry::Get().MakeAndRegisterWithResult(
        "mc.world.setblock",
        {mi::CommandTokenSpec::KeywordSet({"mc"}),
         mi::CommandTokenSpec::KeywordSet({"world"}),
         mi::CommandTokenSpec::KeywordSet({"setblock"}),
         mi::CommandTokenSpec::Free({}, "x"),
         mi::CommandTokenSpec::Free({}, "y"),
         mi::CommandTokenSpec::Free({}, "z"),
         mi::CommandTokenSpec::Free({}, "block")},
        [&app](const mi::CommandMatchResult& match) { return RunWorldEdit(app, match, WorldEdit::kSetblock); },
        "Set the block at a position, whatever it holds: mc world setblock <x y z> <block>.\n"
        "The block air clears the position. The chunk must be loaded. For debugging and tests.");

    mi::CommandRegistry::Get().MakeAndRegisterWithResult(
        "mc.player.hand",
        {mi::CommandTokenSpec::KeywordSet({"mc"}),
         mi::CommandTokenSpec::KeywordSet({"player"}),
         mi::CommandTokenSpec::KeywordSet({"hand"}),
         mi::CommandTokenSpec::Free("show", "name")},
        [&app](const mi::CommandMatchResult& match) { return RunHand(app, match); },
        "The block a placement puts: mc player hand [next|prev|block]. Without an argument print\n"
        "the block in hand. The wheel steps through the same list.");

    mi::CommandRegistry::Get().MakeAndRegisterWithResult(
        "mc.player.tp",
        {mi::CommandTokenSpec::KeywordSet({"mc"}),
         mi::CommandTokenSpec::KeywordSet({"player"}),
         mi::CommandTokenSpec::KeywordSet({"tp"}),
         mi::CommandTokenSpec::Free({}, "x"),
         mi::CommandTokenSpec::Free({}, "y"),
         mi::CommandTokenSpec::Free({}, "z")},
        [&app](const mi::CommandMatchResult& match) -> mi::CommandExecuteResult {
            auto* player = app.GetPlayer();
            if (!player) return {false, "player not initialized", {}};
            try {
                const glm::dvec3 position(std::stod(match.args[3]),
                                          std::stod(match.args[4]),
                                          std::stod(match.args[5]));
                app.TeleportPlayer(position, std::nullopt, std::nullopt);
                return {true,
                        std::format("teleported to ({:.3f}, {:.3f}, {:.3f})",
                                    position.x, position.y, position.z),
                        {}};
            } catch (const std::exception&) {
                return {false, "usage: mc.player.tp <x> <y> <z>", {}};
            }
        },
        "Teleport the player: mc.player.tp <x> <y> <z>.");

    mi::CommandRegistry::Get().MakeAndRegisterWithResult(
        "mc.player.rot",
        {mi::CommandTokenSpec::KeywordSet({"mc"}),
         mi::CommandTokenSpec::KeywordSet({"player"}),
         mi::CommandTokenSpec::KeywordSet({"rot"})},
        [&app](const mi::CommandMatchResult&) -> mi::CommandExecuteResult {
            auto* player = app.GetPlayer();
            if (!player) return {false, "player not initialized", {}};
            return {true,
                    std::format("yaw={:.2f} pitch={:.2f} (deg)",
                                glm::degrees(player->GetYaw()),
                                glm::degrees(player->GetPitch())),
                    {}};
        },
        "Print the player view angles in degrees.");

    mi::CommandRegistry::Get().MakeAndRegisterWithResult(
        "mc.player.face",
        {mi::CommandTokenSpec::KeywordSet({"mc"}),
         mi::CommandTokenSpec::KeywordSet({"player"}),
         mi::CommandTokenSpec::KeywordSet({"face"}),
         mi::CommandTokenSpec::Free({}, "yaw_deg"),
         mi::CommandTokenSpec::Free({}, "pitch_deg")},
        [&app](const mi::CommandMatchResult& match) -> mi::CommandExecuteResult {
            auto* player = app.GetPlayer();
            if (!player) return {false, "player not initialized", {}};
            try {
                const float yaw_deg = static_cast<float>(std::stod(match.args[3]));
                const float pitch_deg = static_cast<float>(std::stod(match.args[4]));
                player->SetViewAngles(glm::radians(yaw_deg), glm::radians(pitch_deg));
                app.PublishPlayerView();
                return {true,
                        std::format("view angles set to yaw={:.2f} pitch={:.2f} (deg)",
                                    glm::degrees(player->GetYaw()),
                                    glm::degrees(player->GetPitch())),
                        {}};
            } catch (const std::exception&) {
                return {false, "usage: mc.player.face <yaw_deg> <pitch_deg>", {}};
            }
        },
        "Set the player view angles in degrees (pitch clamped): mc.player.face <yaw_deg> <pitch_deg>.");

    for (const std::string action : {std::string("save"), std::string("load"),
            std::string("update"), std::string("delete")}) {
        mi::CommandRegistry::Get().MakeAndRegisterWithResult(
            "mc.camera." + action,
            {mi::CommandTokenSpec::KeywordSet({"mc"}),
             mi::CommandTokenSpec::KeywordSet({"camera"}),
             mi::CommandTokenSpec::KeywordSet({action}),
             mi::CommandTokenSpec::Free("", "name", [&app](std::string_view prefix) {
                 // The saved names; save also takes a new one.
                 std::vector<std::string> matches;
                 for (const std::string& name : app.GetCameraBookmarkNames()) {
                     if (name.starts_with(prefix)) matches.push_back(name);
                 }
                 return matches;
             })},
            [&app, action](const mi::CommandMatchResult& match) -> mi::CommandExecuteResult {
                const std::string name = match.args.size() > 3 ? match.args[3] : std::string{};
                if (name.empty() && action != "save") {
                    return {false, "usage: mc.camera." + action + " <name>", {}};
                }
                bool ok = false;
                if (action == "save") ok = app.SaveCameraBookmark(name);
                else if (action == "load") ok = app.ApplyCameraBookmark(name);
                else if (action == "update") ok = app.UpdateCameraBookmark(name);
                else ok = app.DeleteCameraBookmark(name);
                return {ok, ok ? "camera " + action + " succeeded"
                               : "camera " + action + " failed: bookmark not found or duplicate name",
                        {}};
            },
            "Manage a saved camera bookmark.");
    }

    mi::CommandRegistry::Get().MakeAndRegisterWithResult(
        "mc.camera.list",
        {mi::CommandTokenSpec::KeywordSet({"mc"}),
         mi::CommandTokenSpec::KeywordSet({"camera"}),
         mi::CommandTokenSpec::KeywordSet({"list"})},
        [&app](const mi::CommandMatchResult&) -> mi::CommandExecuteResult {
            const auto names = app.GetCameraBookmarkNames();
            std::string message = names.empty() ? "no camera bookmarks" : "camera bookmarks:";
            for (const auto& name : names) message += "\n  " + name;
            return {true, message, {}};
        },
        "List saved camera bookmarks.");

    mi::CommandRegistry::Get().MakeAndRegisterWithResult(
        "mc.debug.dump",
        {mi::CommandTokenSpec::KeywordSet({"mc"}),
         mi::CommandTokenSpec::KeywordSet({"debug"}),
         mi::CommandTokenSpec::KeywordSet({"dump"}),
         mi::CommandTokenSpec::Free("0", "delay_ticks")},
        [&app](const mi::CommandMatchResult& match) -> mi::CommandExecuteResult {
            uint32_t delay_ticks = 0;
            try {
                delay_ticks = static_cast<uint32_t>(std::stoul(match.args[3]));
            } catch (const std::exception&) {
                return {false, "usage: mc debug dump [delay_ticks]", {}};
            }
            app.RequestDebugDump(delay_ticks);
            return {true,
                    delay_ticks > 0
                        ? std::format("scheduled diagnostics after {} gameplay ticks", delay_ticks)
                        : "scheduled gameplay and render diagnostics",
                    {}};
        },
        "Print camera, streaming, shell transform, AABB, and upload diagnostics after an optional gameplay-tick delay.");

    mi::CommandRegistry::Get().MakeAndRegisterWithResult(
        "mc.quit",
        {mi::CommandTokenSpec::KeywordSet({"mc"}),
         mi::CommandTokenSpec::KeywordSet({"quit"})},
        [&app](const mi::CommandMatchResult&) -> mi::CommandExecuteResult {
            app.RequestStop();
            return {true, "shutdown requested", {}};
        },
        "Request orderly MacroMC shutdown.");

    mi::CommandRegistry::Get().MakeAndRegisterWithResult(
        "mc.menu",
        {mi::CommandTokenSpec::KeywordSet({"mc"}),
         mi::CommandTokenSpec::KeywordSet({"menu"}),
         mi::CommandTokenSpec::Free("toggle", "on|off|toggle", OnOffCompletion())},
        [&app](const mi::CommandMatchResult& match) -> mi::CommandExecuteResult {
            const bool open = ParseOnOff(match.args, 2, app.IsMenuOpen());
            app.SetMenuOpen(open);
            return {true, open ? "menu open" : "menu closed", {}};
        },
        "Open/close the menu placeholder (same as Esc): mc menu [on|off|toggle].");
}

MACROMC_NAMESPACE_END
