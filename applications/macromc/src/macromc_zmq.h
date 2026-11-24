/*
 * Created: 2026/11/04
 * Author:  hineven
 * See LICENSE for licensing.
 */

#pragma once

#include "app_zmq_server.h"
#include "macromc/macromc.h"

MACROMC_NAMESPACE_BEGIN

class MacroMCApp;

const std::vector<mi::AppZmqExportBinding>& GetMacroMCFrameExportBindings();

// MacroMC host adapter for AppZmqServer. The server is polled by RenderFrame,
// so RPC handlers and export readbacks execute on the MacroMC render thread.
class MacroMCZmqServer : public mi::AppZmqServer {
public:
    using Config = mi::AppZmqServer::Config;

    MacroMCZmqServer(MacroMCApp* app, const Config& cfg);

protected:
    nlohmann::json GetStatusJson() override;
    nlohmann::json GetRecentLogsJson(size_t max_count) override;
    const std::vector<mi::AppZmqExportBinding>& GetExportBindings() const override;
    const std::vector<mi::AppZmqRDGNamedResourceMeta>& GetRDGNamedResources() override;
    std::vector<mi::AppZmqExportedRenderResult> TakeExportedResults() override;
    void SetSuspended(bool value) override;
    void RequestOneFrameRendering() override;
    void AppendApplicationRpcHandlers(std::vector<RpcHandler>& table) override;
    mi::CommandExecuteResult ExecuteConsoleCommand(const mi::CommandMatchResult& match) override;

private:
    MacroMCApp* app_;
};

MACROMC_NAMESPACE_END
