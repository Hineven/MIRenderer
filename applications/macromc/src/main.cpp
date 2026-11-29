/*
 * Created: 2026/06/17
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "macromc_app.h"

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <iostream>

#include <argparse/argparse.hpp>
#include <cpptrace/cpptrace.hpp>
#include <windows.h>

#include "core/platform.h"
#include "renderer/mi_cvar.h"

#if MI_ENABLE_SHADER_DEBUGGING
#include "infra_impl/infra.h"
#endif

namespace {
// Print a symbolized trace for crashes in headless runs.
LONG WINAPI MacroMCCrashHandler(EXCEPTION_POINTERS * info) {
    std::fprintf(stderr, "MacroMC crashed: exception code 0x%08lx\n",
                 info && info->ExceptionRecord ? info->ExceptionRecord->ExceptionCode : 0ul);
    std::fflush(stderr);
    try {
        auto trace = cpptrace::generate_trace(1, 64);
        std::fprintf(stderr, "%s\n", trace.to_string().c_str());
    } catch (...) {
        std::fprintf(stderr, "cpptrace failed to unwind\n");
    }
    std::fflush(stderr);
    return EXCEPTION_EXECUTE_HANDLER;
}
} // namespace

int main(int argc, char** argv) {
    using namespace MI_NAMESPACE;

    SetUnhandledExceptionFilter(MacroMCCrashHandler);

    macromc::MacroMCStartConfig cfg {};
    argparse::ArgumentParser program("MacroMC");
    program.add_argument("-resolution-x")
        .help("Window width in pixels")
        .default_value(static_cast<int>(cfg.window_width))
        .scan<'i', int>();
    program.add_argument("-resolution-y")
        .help("Window height in pixels")
        .default_value(static_cast<int>(cfg.window_height))
        .scan<'i', int>();
    program.add_argument("--scale")
        .help("Window and UI scale; scene rendering keeps the base resolution")
        .default_value(cfg.window_scale)
        .scan<'f', float>();
    program.add_argument("--ui-scale")
        .help("UI scale; renderer output keeps the base resolution")
        .default_value(cfg.ui_scale)
        .scan<'f', float>();
    program.add_argument("--view-distance")
        .help("View distance in meters; camera far is clamped to at least 64 km")
        .default_value(cfg.view_distance_m)
        .scan<'f', float>();
    program.add_argument("--lfc-root-level")
        .help("Highest LFC level seeded around the player (3-11)")
        .default_value(static_cast<int>(cfg.lfc_root_level))
        .scan<'i', int>();
    program.add_argument("--no-shader-popup")
        .help("Disable modal shader-compilation error popups")
        .default_value(false)
        .implicit_value(true);
    try {
        program.parse_args(argc, argv);
        cfg.window_width = static_cast<uint32_t>(std::clamp(program.get<int>("-resolution-x"), 256, 8192));
        cfg.window_height = static_cast<uint32_t>(std::clamp(program.get<int>("-resolution-y"), 256, 8192));
        if (cfg.window_width < 256 || cfg.window_height < 256) {
            throw std::runtime_error("Window resolution must be at least 256x256");
        }
        cfg.window_scale = program.get<float>("--scale");
        cfg.ui_scale = program.get<float>("--ui-scale");
        cfg.view_distance_m = program.get<float>("--view-distance");
        cfg.lfc_root_level = static_cast<uint32_t>(program.get<int>("--lfc-root-level"));
        if (!std::isfinite(cfg.window_scale) || cfg.window_scale <= 0.0f) {
            throw std::runtime_error("--scale must be a finite positive number");
        }
        if (!std::isfinite(cfg.view_distance_m) || cfg.view_distance_m < 512.0f) {
            throw std::runtime_error("--view-distance must be at least 512 meters");
        }
        if (cfg.lfc_root_level < 3 || cfg.lfc_root_level > 11) {
            throw std::runtime_error("--lfc-root-level must be in [3, 11]");
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        std::cerr << program;
        return -1;
    }
    if (program.get<bool>("--no-shader-popup")) {
        SetPlatformBlockingPopupsEnabled(false);
        if (auto* cvar = CVarRegistry::GetInstance().GetCVar<bool>("r.shader.error_popup")) {
            cvar->Set(false);
        }
    }

    if (const char* startup_command = std::getenv("MACROMC_STARTUP_COMMAND")) {
        cfg.startup_command = startup_command;
    }
    if (const char* endpoint = std::getenv("MACROMC_ZMQ_ENDPOINT")) {
        cfg.zmq_endpoint = endpoint;
    }
    if (const char* enable = std::getenv("MACROMC_ZMQ_ENABLE")) {
        cfg.zmq_enable = std::string_view(enable) != "0";
    }

#if MI_ENABLE_SHADER_DEBUGGING
    auto infra = std::make_unique<MyInfra>(false, MI_PROJECT_ROOT);
#else
    auto infra = std::make_unique<MyInfra>(true);
#endif

    try {
        macromc::RunMacroMC(std::move(infra), cfg);
    } catch (const std::exception& e) {
        std::cerr << "MacroMC fatal: " << e.what() << std::endl;
        return -1;
    }
    return 0;
}
