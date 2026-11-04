#pragma once

#include <memory>
#include <string>
#include <vector>

#include "app_zmq_server.h"
#include "fwd.h"

MI_NAMESPACE_BEGIN

// Viewer-specific host adapter for the shared application ZMQ server. Common
// protocol, frame barriers, CVar commands and export replies live in
// AppZmqServer; this class exposes ViewerApp state and scene-editing RPCs.
class ViewerZmqServer : public AppZmqServer {
public:
    using Config = AppZmqServer::Config;
    using ShaderReloadError = AppZmqServer::ShaderReloadError;

    explicit ViewerZmqServer(ViewerApp* viewer, const Config& cfg);

protected:
    nlohmann::json GetStatusJson() override;
    nlohmann::json GetRecentLogsJson(size_t max_count) override;
    const std::vector<AppZmqExportBinding>& GetExportBindings() const override;
    const std::vector<AppZmqRDGNamedResourceMeta>& GetRDGNamedResources() override;
    std::vector<AppZmqExportedRenderResult> TakeExportedResults() override;
    void SetSuspended(bool value) override;
    void RequestOneFrameRendering() override;
    void AppendApplicationRpcHandlers(std::vector<RpcHandler>& table) override;

private:
    ViewerApp* viewer_ {};
    std::vector<AppZmqRDGNamedResourceMeta> rdg_resource_cache_;
};

MI_NAMESPACE_END
