#pragma once

#include <atomic>
#include <memory>
#include <string>
#include <thread>
#include <vector>
#include <optional>
#include <functional>

#include <nlohmann/json.hpp>
#include <core/task.h>
#include "fwd.h"

namespace zmq {
    class context_t;
    class socket_t;
    class message_t;
};

MI_NAMESPACE_BEGIN

// Simple protocol (single client):
// - Server: ZMQ REP at cfg.bind_endpoint
// - Client: ZMQ REQ
// - Request: single JSON frame {"cmd": string, "args": {}}
// - Reply: JSON meta frame {"ok": bool, "v": 2, ...} optionally followed by
//   binary frames (for exports). Errors carry "err" (human string) plus
//   "err_code" (snake_case machine code).
//
// Commands are dispatched through a per-instance handler registry
// (GetRpcTable); `list_commands` enumerates it together with the renderer
// console CommandRegistry.
//
// Deferred commands (render_and_export_current_frame / reload_shaders /
// step_frames / batch) start a PendingOp and reply in a later frame, driven
// by ServicePendingOp() in PollEvents(). While a deferred op is pending, new
// requests are not received (the single REQ client blocks until the reply).
//
// Frame barrier semantics: one PollEvents() call happens per main-loop
// iteration, before that frame's render. step_frames(n) (standalone or inside
// batch) renders exactly n frames; commands after the barrier are guaranteed
// those n renders were submitted before they execute.
class ViewerZmqServer {
public:
    struct Config {
        std::string bind_endpoint = "tcp://127.0.0.1:25957"; // localhost only for safety
        bool enable = true; // allow disabling via cvar later
    };

    explicit ViewerZmqServer(ViewerApp * viewer, const Config& cfg);
    ~ViewerZmqServer();

    void Initialize();
    void Destroy();

    // Called by the viewer each frame. Returns list of requested export types to be processed by the viewer.
    std::vector<std::string> PollEvents();

    // Called by the viewer to reply with exported frame data for the last export request.
    // `skipped_channels` lists requested channels that could not be read back this frame
    // (e.g. texture missing or lacking kTransferSrc usage); they are surfaced in the reply.
    void ReplyExportedFrame(std::vector<std::string> skipped_channels = {});
    bool ConsumeReloadShadersRequest();

    // One failed shader compilation from a hot-reload batch, surfaced to RPC clients.
    struct ShaderReloadError {
        std::string shader_name;
        std::string source_location;
        std::string message;
        std::string file;   // best-effort parse from message; empty when unknown
        int line = 0;       // best-effort parse from message; 0 when unknown
    };
    // ok = no compile errors. On failure, `errors` carries the structured list and
    // the reply gets ok=false / err_code=shader_compilation_failed.
    void ReplyReloadShaders(bool ok, std::vector<ShaderReloadError> errors = {});

    // Submit a one-shot notification to clients (best-effort). Optional.
    void BroadcastInfo(const std::string& info);

private:
    // Outcome of a synchronously executed RPC handler.
    struct RpcOutcome {
        bool ok = true;
        bool deferred = false;           // handler started a deferred op; reply comes later
        nlohmann::json result;           // fields merged into the reply object
        std::string err_code;            // snake_case machine-readable code
        std::string err_message;         // human-readable (also sent as "err")

        static RpcOutcome Ok(nlohmann::json result = nlohmann::json::object()) {
            RpcOutcome o; o.result = std::move(result); return o;
        }
        static RpcOutcome Deferred() {
            RpcOutcome o; o.deferred = true; return o;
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
        std::string description;         // help text; declare regulations/semantics here
        std::string params_help;         // parameter documentation (informal schema)
        std::function<RpcOutcome(const nlohmann::json& args)> fn;
    };

    // A deferred operation whose reply is sent in a later frame.
    struct PendingOp {
        enum class Kind { kExport, kReloadShaders, kStepFrames, kBatch } kind;

        // Frame barrier countdown. >0: frames still to render. 0: barrier
        // satisfied, complete on this PollEvents call. -1: no barrier active.
        int frames_remaining = -1;

        // kExport
        std::vector<std::string> export_types;
        bool export_armed = false; // the export render has been requested

        // kReloadShaders: handoff flag consumed by the render loop.
        bool reload_shaders_requested = false;

        // kStepFrames
        int step_total = 0;

        // kBatch
        struct BatchItem { std::string cmd; nlohmann::json args; };
        std::vector<BatchItem> batch_items;
        size_t batch_index = 0;
        nlohmann::json batch_results = nlohmann::json::array();
    };

    std::vector<RpcHandler> BuildRpcTable();
    RpcOutcome DispatchRpc(const std::string& cmd, const nlohmann::json& args);

    // Start deferred ops (called by handlers). Return false if another op is pending.
    bool StartExport(std::vector<std::string> types, int pre_frames);
    bool StartReloadShaders();
    bool StartStepFrames(int n);
    bool StartBatch(std::vector<PendingOp::BatchItem> items);

    // Advance the pending op by one frame. Returns export types to arm this frame, if any.
    std::vector<std::string> ServicePendingOp();
    std::vector<std::string> ServiceBatch();
    // Request the export render for the pending kExport op and hand out its types.
    std::vector<std::string> ArmPendingExport();

    nlohmann::json MakeReply(const RpcOutcome& outcome) const;
    void SendReply(const nlohmann::json& reply);
    void CompletePendingOp(const nlohmann::json& reply);

    std::unique_ptr<::zmq::context_t> ctx_ {};
    std::unique_ptr<::zmq::socket_t> rep_ {};

    std::optional<PendingOp> pending_op_;
    std::vector<RpcHandler> rpc_table_;

    ViewerApp * viewer_ {};

    Config cfg_{};
};

MI_NAMESPACE_END
