/*
 * Created: 2026/06/17
 * Author:  hineven
 * See LICENSE for licensing.
 */

// Console command registration for MacroMC. Commands are registered into the
// global mi::CommandRegistry; results are printed through MI_LOG, which the
// console panel consumes.

#include "macromc_app.h"

#include <string>
#include <vector>

#include <glm/trigonometric.hpp>

#include "core/infra.h"
#include "core/util/command_line.h"
#include "profiler/profiler.h"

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
        "mc.ui.console",
        {mi::CommandTokenSpec::KeywordSet({"mc"}),
         mi::CommandTokenSpec::KeywordSet({"ui"}),
         mi::CommandTokenSpec::KeywordSet({"console"}),
         mi::CommandTokenSpec::Free("toggle", "visible")},
        [&app](const mi::CommandMatchResult& match) -> mi::CommandExecuteResult {
            if (!app.HasUi()) {
                return {false, "MacroMC debug UI is disabled", {}};
            }
            const std::string arg =
                match.args.size() >= 4 ? match.args[3] : std::string("toggle");
            bool visible = false;
            if (arg.empty() || arg == "toggle") {
                visible = !app.IsConsoleVisible();
            } else {
                visible = (arg == "1" || arg == "true" || arg == "on");
            }
            app.SetConsoleVisible(visible);
            return {true, visible ? "console visible" : "console hidden", {}};
        },
        "Show or hide the MacroMC console: mc.ui.console [1|0|toggle].");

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
                player->SnapTo(position);
                app.PublishPlayerView();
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
             mi::CommandTokenSpec::Free("", "name")},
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
         mi::CommandTokenSpec::Free("toggle", "on|off|toggle")},
        [&app](const mi::CommandMatchResult& match) -> mi::CommandExecuteResult {
            const std::string arg = match.args.size() > 2 ? match.args[2] : std::string("toggle");
            const bool open = (arg.empty() || arg == "toggle")
                                  ? !app.IsMenuOpen()
                                  : (arg == "1" || arg == "true" || arg == "on");
            app.SetMenuOpen(open);
            return {true, open ? "menu open" : "menu closed", {}};
        },
        "Open/close the menu placeholder (same as Esc): mc menu [1|0|toggle].");
}

MACROMC_NAMESPACE_END
