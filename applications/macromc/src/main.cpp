/*
 * Created: 2026/06/17
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "macromc_app.h"

#include <cstdio>
#include <cstdlib>
#include <iostream>

#include <cpptrace/cpptrace.hpp>
#include <windows.h>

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
