/*
 * Created: 2026/11/04
 * Author:  hineven
 * See LICENSE for licensing.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/pixel_format.h"
#include "core/util/command_line.h"

namespace zmq {
class context_t;
class socket_t;
}

MI_NAMESPACE_BEGIN

struct AppZmqExportBinding {
    const char* name;
    const char* export_id;
    const char* source_texture_id;
    PixelFormatType format {PixelFormatType::kUnknown};
    bool is_tonemapped {false};
};

struct AppZmqExportedRenderResult {
    std::vector<std::byte> bytes;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t depth = 0;
    PixelFormatType format = PixelFormatType::kUnknown;
    std::string name;
    bool is_buffer = false;
};

struct AppZmqRDGNamedResourceMeta {
    std::string name;
    bool is_buffer = false;
    PixelFormatType format = PixelFormatType::kUnknown;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t depth = 0;
    size_t size_bytes = 0;
};

// Shared single-client ZMQ REP server for render applications. PollEvents runs
// on the render thread before graph construction. Deferred operations use that
// call as their frame barrier, and export replies carry binary frames after the
// JSON metadata frame. Hosts implement only state access and application RPCs.
class AppZmqServer {
public:
    struct Config {
        std::string bind_endpoint = "tcp://127.0.0.1:25957";
        bool enable = true;
    };

    struct ShaderReloadError {
        std::string shader_name;
        std::string source_location;
        std::string message;
        std::string file;
        int line = 0;
    };

    explicit AppZmqServer(Config cfg);
    virtual ~AppZmqServer();

    AppZmqServer(const AppZmqServer&) = delete;
    AppZmqServer& operator=(const AppZmqServer&) = delete;

    void Initialize();
    void Destroy();

    std::vector<std::string> PollEvents();
    void ReplyExportedFrame(std::vector<std::string> skipped_channels = {});
    bool ConsumeReloadShadersRequest();
    void ReplyReloadShaders(bool ok, std::vector<ShaderReloadError> errors = {});
    void BroadcastInfo(const std::string& info);

protected:
    struct RpcOutcome {
        bool ok = true;
        bool deferred = false;
        nlohmann::json result;
        std::string err_code;
        std::string err_message;

        static RpcOutcome Ok(nlohmann::json result = nlohmann::json::object()) {
            RpcOutcome o;
            o.result = std::move(result);
            return o;
        }
        static RpcOutcome Deferred() {
            RpcOutcome o;
            o.deferred = true;
            return o;
        }
        static RpcOutcome Err(std::string code, std::string message) {
            RpcOutcome o;
            o.ok = false;
            o.err_code = std::move(code);
            o.err_message = std::move(message);
            return o;
        }
    };

    struct RpcHandler {
        std::string name;
        std::string description;
        std::string params_help;
        std::function<RpcOutcome(const nlohmann::json& args)> fn;
    };

    struct PendingOp {
        enum class Kind { kExport, kReloadShaders, kStepFrames, kBatch } kind;
        int frames_remaining = -1;
        std::vector<std::string> export_types;
        bool export_armed = false;
        bool reload_shaders_requested = false;
        int step_total = 0;
        struct BatchItem {
            std::string cmd;
            nlohmann::json args;
        };
        std::vector<BatchItem> batch_items;
        size_t batch_index = 0;
        nlohmann::json batch_results = nlohmann::json::array();
    };

    virtual nlohmann::json GetStatusJson() = 0;
    virtual nlohmann::json GetRecentLogsJson(size_t max_count) = 0;
    virtual const std::vector<AppZmqExportBinding>& GetExportBindings() const = 0;
    virtual const std::vector<AppZmqRDGNamedResourceMeta>& GetRDGNamedResources() = 0;
    virtual std::vector<AppZmqExportedRenderResult> TakeExportedResults() = 0;
    virtual void SetSuspended(bool value) = 0;
    virtual void RequestOneFrameRendering() = 0;
    virtual void AppendApplicationRpcHandlers(std::vector<RpcHandler>& table);
    virtual CommandExecuteResult ExecuteConsoleCommand(const CommandMatchResult& match);

    bool StartReloadShaders();
    const AppZmqExportBinding* FindExportBinding(std::string_view name) const;
    std::vector<std::string> GetSupportedExportNames() const;

private:
    std::vector<RpcHandler> BuildRpcTable();
    RpcOutcome DispatchRpc(const std::string& cmd, const nlohmann::json& args);
    bool StartExport(std::vector<std::string> types, int pre_frames);
    bool StartStepFrames(int n);
    bool StartBatch(std::vector<PendingOp::BatchItem> items);
    std::vector<std::string> ServicePendingOp();
    std::vector<std::string> ServiceBatch();
    std::vector<std::string> ArmPendingExport();
    nlohmann::json MakeReply(const RpcOutcome& outcome) const;
    void SendReply(const nlohmann::json& reply);
    void CompletePendingOp(const nlohmann::json& reply);
    bool ValidateRequestedExportChannels(
        const std::vector<std::string>& requested_types,
        std::string& out_invalid_type
    ) const;

    Config cfg_;
    std::unique_ptr<::zmq::context_t> ctx_;
    std::unique_ptr<::zmq::socket_t> rep_;
    std::optional<PendingOp> pending_op_;
    std::vector<RpcHandler> rpc_table_;
};

MI_NAMESPACE_END
