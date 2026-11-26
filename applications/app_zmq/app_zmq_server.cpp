/*
 * Created: 2026/11/04
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "app_zmq_server.h"

#include <cctype>
#include <chrono>

#include <glm/glm.hpp>
#include <zmq.hpp>

#include "core/common.h"
#include "core/util/command_line.h"
#include "infra_impl/infra.h"
#include "renderer/mi_cvar.h"

MI_NAMESPACE_BEGIN

namespace {

nlohmann::json GetCVarJson(CVarBase* cvar) {
    nlohmann::json j;
    j["id"] = cvar->GetId();
    j["type"] = ToString(cvar->GetType());
    j["description"] = cvar->GetDescription();
    switch (cvar->GetType()) {
        case CVarType::kBool:
            j["value"] = static_cast<CVar<bool>*>(cvar)->Get();
            break;
        case CVarType::kInt:
            j["value"] = static_cast<CVar<int>*>(cvar)->Get();
            break;
        case CVarType::kFloat:
            j["value"] = static_cast<CVar<float>*>(cvar)->Get();
            break;
        case CVarType::kFloat2: {
            const auto value = static_cast<CVar<glm::vec2>*>(cvar)->Get();
            j["value"] = {value[0], value[1]};
            break;
        }
        case CVarType::kFloat3: {
            const auto value = static_cast<CVar<glm::vec3>*>(cvar)->Get();
            j["value"] = {value[0], value[1], value[2]};
            break;
        }
        case CVarType::kFloat4: {
            const auto value = static_cast<CVar<glm::vec4>*>(cvar)->Get();
            j["value"] = {value[0], value[1], value[2], value[3]};
            break;
        }
        case CVarType::kString:
            j["value"] = static_cast<CVar<std::string>*>(cvar)->Get();
            break;
        default:
            j["value"] = nullptr;
            break;
    }
    return j;
}

std::string ToLower(std::string value) {
    for (auto& c : value) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return value;
}

} // namespace

AppZmqServer::AppZmqServer(Config cfg) : cfg_(std::move(cfg)) {}

AppZmqServer::~AppZmqServer() {
    Destroy();
}

void AppZmqServer::Initialize() {
    rpc_table_ = BuildRpcTable();
    if (!cfg_.enable) return;
    try {
        ctx_ = std::make_unique<zmq::context_t>(1);
        rep_ = std::make_unique<zmq::socket_t>(*ctx_, zmq::socket_type::rep);
        rep_->set(zmq::sockopt::immediate, 1);
        rep_->set(zmq::sockopt::linger, 0);
        rep_->bind(cfg_.bind_endpoint);
    } catch (const zmq::error_t& e) {
        MI_LOG(MIInfraLogType::kError, "ZMQ init/bind failed: {}", e.what());
        rep_.reset();
        ctx_.reset();
        return;
    }
    MI_INFO("AppZmqServer: listening on {}", cfg_.bind_endpoint);
}

void AppZmqServer::Destroy() {
    try {
        if (rep_) rep_->close();
    } catch (const zmq::error_t&) {
    }
    rep_.reset();
    ctx_.reset();
    pending_op_.reset();
}

void AppZmqServer::BroadcastInfo(const std::string& info) {
    MI_LOG(MIInfraLogType::kWarning, "BroadcastInfo not supported in REQ/REP mode. msg={}", info);
}

const AppZmqExportBinding* AppZmqServer::FindExportBinding(std::string_view name) const {
    for (const auto& binding : GetExportBindings()) {
        if (name == binding.name) return &binding;
    }
    return nullptr;
}

std::vector<std::string> AppZmqServer::GetSupportedExportNames() const {
    std::vector<std::string> names;
    names.reserve(GetExportBindings().size());
    for (const auto& binding : GetExportBindings()) names.emplace_back(binding.name);
    return names;
}

bool AppZmqServer::ValidateRequestedExportChannels(
    const std::vector<std::string>& requested_types,
    std::string& out_invalid_type
) const {
    if (requested_types.empty()) {
        out_invalid_type.clear();
        return false;
    }
    for (const auto& type : requested_types) {
        if (type.rfind("rdg:", 0) == 0 && type.size() > 4) continue;
        if (!FindExportBinding(type)) {
            out_invalid_type = type;
            return false;
        }
    }
    return true;
}

void AppZmqServer::AppendApplicationRpcHandlers(std::vector<RpcHandler>&) {}

CommandExecuteResult AppZmqServer::ExecuteConsoleCommand(const CommandMatchResult& match) {
    return match.command->Execute(match);
}

std::vector<AppZmqServer::RpcHandler> AppZmqServer::BuildRpcTable() {
    using nlohmann::json;
    std::vector<RpcHandler> table;

    table.push_back({
        "ping", "Liveness check. Returns {pong: true}.", "no params",
        [](const json&) { return RpcOutcome::Ok({{"pong", true}}); }
    });
    table.push_back({
        "get_status",
        "Application status: frame_index, is_suspended, camera {position, direction, up, fov_y, near_plane, far_plane}. fov_y is in radians.",
        "no params",
        [this](const json&) { return RpcOutcome::Ok({{"status", GetStatusJson()}}); }
    });
    table.push_back({
        "console_execute",
        "Execute a console command line. Prefer typed RPCs where one exists; use list_commands for discovery.",
        "line: string",
        [this](const json& args) -> RpcOutcome {
            const auto line = args.value("line", std::string{});
            auto match = CommandRegistry::Get().Match(line);
            if (match.has_value() && match->kind == CommandMatchKind::kFull) {
                auto result = ExecuteConsoleCommand(match.value());
                RpcOutcome o;
                o.ok = result.ok;
                json r = json::object();
                if (!result.message.empty()) r["message"] = result.message;
                if (!result.payload_json.empty()) r["payload_json"] = result.payload_json;
                o.result = std::move(r);
                if (!result.ok) {
                    o.err_code = "command_failed";
                    o.err_message = result.message.empty() ? "command_failed" : result.message;
                }
                return o;
            }
            auto o = RpcOutcome::Err("bad_command", "bad command");
            if (match.has_value() && match->command) o.result = {{"usage", match->command->ToString()}};
            return o;
        }
    });
    table.push_back({
        "set_suspended",
        "Suspend or resume free-running scene rendering. While suspended, frames render only for step_frames or export requests.",
        "value: bool",
        [this](const json& args) {
            SetSuspended(args.value("value", false));
            return RpcOutcome::Ok();
        }
    });
    table.push_back({
        "get_cvar", "Get one console variable by exact id.", "name: string",
        [](const json& args) -> RpcOutcome {
            const auto name = args.value("name", std::string{});
            auto* cvar = CVarRegistry::GetInstance().GetCVar(name);
            if (!cvar) return RpcOutcome::Err("cvar_not_found", "cvar_not_found: " + name);
            return RpcOutcome::Ok({{"cvar", GetCVarJson(cvar)}});
        }
    });
    table.push_back({
        "set_cvar",
        "Set a console variable using its FromString parser and return the updated value.",
        "name: string; value: string|number|bool",
        [](const json& args) -> RpcOutcome {
            const auto name = args.value("name", std::string{});
            auto* cvar = CVarRegistry::GetInstance().GetCVar(name);
            if (!cvar) return RpcOutcome::Err("cvar_not_found", "cvar_not_found: " + name);
            if (!args.contains("value")) return RpcOutcome::Err("missing_param", "missing_param: 'value'");
            const std::string value = args["value"].is_string()
                ? args["value"].get<std::string>() : args["value"].dump();
            if (!cvar->FromString(value)) {
                return RpcOutcome::Err("cvar_invalid_value",
                    std::format("invalid value '{}' for cvar '{}' (type {})", value, name, ToString(cvar->GetType())));
            }
            return RpcOutcome::Ok({{"cvar", GetCVarJson(cvar)}});
        }
    });
    table.push_back({
        "list_cvars", "List console variables.", "filter: string = \"\"",
        [](const json& args) {
            const std::string filter = ToLower(args.value("filter", std::string{}));
            json cvars = json::array();
            for (auto* cvar : CVarRegistry::GetInstance().GetAllCVars()) {
                if (!filter.empty() && ToLower(cvar->GetId()).find(filter) == std::string::npos) continue;
                cvars.push_back(GetCVarJson(cvar));
            }
            return RpcOutcome::Ok({{"cvars", std::move(cvars)}});
        }
    });
    table.push_back({
        "get_recent_logs", "Get the most recent unique log entries.", "count: int = 20",
        [this](const json& args) {
            return RpcOutcome::Ok({{"logs", GetRecentLogsJson(args.value("count", 20u))}});
        }
    });
    table.push_back({
        "list_commands", "List RPC and console commands.", "filter: string = \"\"",
        [this](const json& args) {
            const std::string filter = ToLower(args.value("filter", std::string{}));
            auto matches = [&](const std::string& name) {
                return filter.empty() || ToLower(name).find(filter) != std::string::npos;
            };
            json cmds = json::array();
            for (const auto& h : rpc_table_) {
                if (!matches(h.name)) continue;
                cmds.push_back({{"name", h.name}, {"kind", "rpc"},
                    {"description", h.description}, {"params", h.params_help}});
            }
            for (const auto& c : CommandRegistry::Get().GetCommands()) {
                if (!matches(c->GetName())) continue;
                cmds.push_back({{"name", c->GetName()}, {"kind", "console"},
                    {"usage", c->ToString()}, {"description", c->GetDescription()}});
            }
            return RpcOutcome::Ok({{"commands", std::move(cmds)}});
        }
    });
    table.push_back({
        "list_export_channels", "List fixed channels accepted by render_and_export_current_frame.", "no params",
        [this](const json&) {
            json channels = json::array();
            for (const auto& binding : GetExportBindings()) {
                channels.push_back({{"name", binding.name}, {"format", ToString(binding.format)},
                    {"is_tonemapped", binding.is_tonemapped}});
            }
            return RpcOutcome::Ok({{"channels", std::move(channels)}});
        }
    });
    table.push_back({
        "list_rdg_resources",
        "List named resources from the most recently rendered graph. Export them with the exact rdg:<name> syntax.",
        "filter: string = \"\"",
        [this](const json& args) {
            const std::string filter = ToLower(args.value("filter", std::string{}));
            json resources = json::array();
            for (const auto& meta : GetRDGNamedResources()) {
                if (!filter.empty() && ToLower(meta.name).find(filter) == std::string::npos) continue;
                json item = {{"name", meta.name}, {"kind", meta.is_buffer ? "buffer" : "texture"}};
                if (meta.is_buffer) {
                    item["size_bytes"] = meta.size_bytes;
                } else {
                    item["format"] = ToString(meta.format);
                    item["width"] = meta.width;
                    item["height"] = meta.height;
                    item["depth"] = meta.depth;
                }
                resources.push_back(std::move(item));
            }
            return RpcOutcome::Ok({{"resources", std::move(resources)}});
        }
    });
    table.push_back({
        "render_and_export_current_frame",
        "Render settle frames and export fixed channels or rdg:<name> resources. Binary frames follow the JSON metadata.",
        "types: string[] = [\"radiance\"]; pre_frames: int = 0",
        [this](const json& args) -> RpcOutcome {
            auto types = args.value("types", std::vector<std::string>{"radiance"});
            const int pre_frames = args.value("pre_frames", 0);
            if (pre_frames < 0) return RpcOutcome::Err("invalid_param", "pre_frames must be >= 0");
            std::string invalid_type;
            if (!ValidateRequestedExportChannels(types, invalid_type)) {
                json supported = {{"supported_types", GetSupportedExportNames()}};
                if (types.empty()) {
                    auto o = RpcOutcome::Err("empty_export_types", "empty_export_types");
                    o.result = std::move(supported);
                    return o;
                }
                auto o = RpcOutcome::Err("unsupported_export_type", "unsupported_export_type: " + invalid_type);
                o.result = std::move(supported);
                o.result["type"] = invalid_type;
                return o;
            }
            if (!StartExport(std::move(types), pre_frames)) {
                return RpcOutcome::Err("op_busy", "another deferred operation is pending");
            }
            return RpcOutcome::Deferred();
        }
    });
    table.push_back({
        "step_frames",
        "Render exactly n frames, then reply. This is an explicit submitted-frame barrier.",
        "n: int = 1",
        [this](const json& args) -> RpcOutcome {
            const int n = args.value("n", 1);
            if (n < 1) return RpcOutcome::Err("invalid_param", "n must be >= 1");
            if (!StartStepFrames(n)) return RpcOutcome::Err("op_busy", "another deferred operation is pending");
            return RpcOutcome::Deferred();
        }
    });
    table.push_back({
        "reload_shaders",
        "Hot-reload cached shaders. Compilation failures return structured errors.",
        "no params",
        [this](const json&) -> RpcOutcome {
            if (!StartReloadShaders()) return RpcOutcome::Err("op_busy", "another deferred operation is pending");
            return RpcOutcome::Deferred();
        }
    });
    table.push_back({
        "batch",
        "Execute synchronous commands sequentially. step_frames acts as a frame barrier inside the batch.",
        "cmds: [{cmd: string, args: object}, ...] — max 128 items",
        [this](const json& args) -> RpcOutcome {
            if (!args.contains("cmds") || !args["cmds"].is_array()) {
                return RpcOutcome::Err("invalid_param", "cmds must be an array of {cmd, args}");
            }
            std::vector<PendingOp::BatchItem> items;
            const auto& cmds = args["cmds"];
            if (cmds.size() > 128) return RpcOutcome::Err("invalid_param", "batch too large (max 128)");
            for (const auto& c : cmds) {
                if (!c.is_object() || !c.contains("cmd") || !c["cmd"].is_string()) {
                    return RpcOutcome::Err("invalid_param", "each batch item needs a 'cmd' string");
                }
                PendingOp::BatchItem item;
                item.cmd = c["cmd"].get<std::string>();
                item.args = c.contains("args") && c["args"].is_object() ? c["args"] : json::object();
                items.push_back(std::move(item));
            }
            if (items.empty()) return RpcOutcome::Ok({{"results", json::array()}});
            if (!StartBatch(std::move(items))) return RpcOutcome::Err("op_busy", "another deferred operation is pending");
            return RpcOutcome::Deferred();
        }
    });

    AppendApplicationRpcHandlers(table);
    return table;
}

AppZmqServer::RpcOutcome AppZmqServer::DispatchRpc(const std::string& cmd, const nlohmann::json& args) {
    for (const auto& h : rpc_table_) {
        if (h.name == cmd) return h.fn(args);
    }
    return RpcOutcome::Err("unknown_cmd", "unknown_cmd: " + cmd + " (see list_commands)");
}

bool AppZmqServer::StartExport(std::vector<std::string> types, int pre_frames) {
    if (pending_op_) return false;
    PendingOp op;
    op.kind = PendingOp::Kind::kExport;
    op.export_types = std::move(types);
    op.frames_remaining = pre_frames;
    pending_op_ = std::move(op);
    return true;
}

bool AppZmqServer::StartReloadShaders() {
    if (pending_op_) return false;
    PendingOp op;
    op.kind = PendingOp::Kind::kReloadShaders;
    op.reload_shaders_requested = true;
    pending_op_ = std::move(op);
    return true;
}

bool AppZmqServer::StartStepFrames(int n) {
    if (pending_op_) return false;
    PendingOp op;
    op.kind = PendingOp::Kind::kStepFrames;
    op.frames_remaining = n;
    op.step_total = n;
    pending_op_ = std::move(op);
    return true;
}

bool AppZmqServer::StartBatch(std::vector<PendingOp::BatchItem> items) {
    if (pending_op_) return false;
    PendingOp op;
    op.kind = PendingOp::Kind::kBatch;
    op.batch_items = std::move(items);
    pending_op_ = std::move(op);
    return true;
}

std::vector<std::string> AppZmqServer::ServicePendingOp() {
    auto& op = *pending_op_;
    switch (op.kind) {
        case PendingOp::Kind::kExport:
            if (op.frames_remaining > 0) {
                RequestOneFrameRendering();
                op.frames_remaining--;
                return {};
            }
            return ArmPendingExport();
        case PendingOp::Kind::kReloadShaders:
            return {};
        case PendingOp::Kind::kStepFrames:
            if (op.frames_remaining > 0) {
                RequestOneFrameRendering();
                op.frames_remaining--;
                return {};
            }
            CompletePendingOp({{"ok", true}, {"v", 2}, {"stepped", op.step_total}});
            return {};
        case PendingOp::Kind::kBatch:
            return ServiceBatch();
    }
    return {};
}

std::vector<std::string> AppZmqServer::ServiceBatch() {
    using nlohmann::json;
    auto& op = *pending_op_;
    if (op.frames_remaining > 0) {
        RequestOneFrameRendering();
        op.frames_remaining--;
        return {};
    }
    if (op.frames_remaining == 0) {
        op.frames_remaining = -1;
        op.batch_index++;
    }
    while (op.batch_index < op.batch_items.size()) {
        const auto& item = op.batch_items[op.batch_index];
        if (item.cmd == "step_frames") {
            int n = item.args.value("n", 1);
            if (n < 1) n = 1;
            op.batch_results.push_back({{"cmd", item.cmd}, {"ok", true}, {"stepped", n}});
            op.frames_remaining = n;
            RequestOneFrameRendering();
            op.frames_remaining--;
            return {};
        }
        auto outcome = DispatchRpc(item.cmd, item.args);
        json r;
        r["cmd"] = item.cmd;
        r["ok"] = outcome.ok;
        if (outcome.ok) {
            if (outcome.result.is_object() && !outcome.result.empty()) r["result"] = outcome.result;
        } else {
            r["err"] = outcome.err_message.empty() ? outcome.err_code : outcome.err_message;
            r["err_code"] = outcome.err_code.empty() ? "error" : outcome.err_code;
        }
        op.batch_results.push_back(std::move(r));
        op.batch_index++;
    }
    CompletePendingOp({{"ok", true}, {"v", 2}, {"results", op.batch_results}});
    return {};
}

std::vector<std::string> AppZmqServer::ArmPendingExport() {
    RequestOneFrameRendering();
    pending_op_->export_armed = true;
    return pending_op_->export_types;
}

nlohmann::json AppZmqServer::MakeReply(const RpcOutcome& outcome) const {
    nlohmann::json reply = {{"ok", outcome.ok}, {"v", 2}};
    if (outcome.result.is_object()) {
        for (auto it = outcome.result.begin(); it != outcome.result.end(); ++it) reply[it.key()] = it.value();
    }
    if (!outcome.ok) {
        reply["err"] = outcome.err_message.empty()
            ? (outcome.err_code.empty() ? "error" : outcome.err_code) : outcome.err_message;
        reply["err_code"] = outcome.err_code.empty() ? "error" : outcome.err_code;
    }
    return reply;
}

void AppZmqServer::SendReply(const nlohmann::json& reply) {
    const std::string s = reply.dump();
    try {
        rep_->send(zmq::buffer(s), zmq::send_flags::none);
    } catch (const zmq::error_t& e) {
        MI_LOG(MIInfraLogType::kWarning, "ZMQ send error: {}", e.what());
    }
}

void AppZmqServer::CompletePendingOp(const nlohmann::json& reply) {
    SendReply(reply);
    pending_op_.reset();
}

std::vector<std::string> AppZmqServer::PollEvents() {
    using nlohmann::json;
    if (!rep_) return {};
    if (pending_op_) return ServicePendingOp();

    std::vector<zmq::pollitem_t> items(1);
    items[0].socket = rep_->handle();
    items[0].fd = 0;
    items[0].events = ZMQ_POLLIN;
    items[0].revents = 0;
    try {
        if (zmq::poll(items.data(), 1, std::chrono::milliseconds(0)) == 0) return {};
    } catch (const zmq::error_t& e) {
        MI_LOG(MIInfraLogType::kWarning, "ZMQ poll error: {}", e.what());
        return {};
    }
    if ((items[0].revents & ZMQ_POLLIN) == 0) return {};

    zmq::message_t payload;
    try {
        (void)rep_->recv(payload, zmq::recv_flags::none);
    } catch (const zmq::error_t& e) {
        MI_LOG(MIInfraLogType::kWarning, "ZMQ recv error: {}", e.what());
        return {};
    }

    json reply;
    bool send_reply = true;
    std::vector<std::string> armed_exports;
    try {
        const std::string msg_str(static_cast<const char*>(payload.data()), payload.size());
        json j = json::parse(msg_str, nullptr, false);
        if (j.is_discarded()) throw std::runtime_error("json_parse_error");
        const std::string cmd = j.value("cmd", "");
        json args = j.contains("args") && j["args"].is_object() ? j["args"] : json::object();
        auto outcome = DispatchRpc(cmd, args);
        if (outcome.deferred) {
            send_reply = false;
            if (pending_op_ && pending_op_->kind == PendingOp::Kind::kExport
                && pending_op_->frames_remaining == 0) {
                armed_exports = ArmPendingExport();
            }
        } else {
            reply = MakeReply(outcome);
        }
    } catch (const std::exception& e) {
        reply = {{"ok", false}, {"v", 2},
            {"err", std::string("json_parse_error: ") + e.what()},
            {"err_code", "json_parse_error"}};
    }
    if (send_reply) SendReply(reply);
    return armed_exports;
}

void AppZmqServer::ReplyExportedFrame(std::vector<std::string> skipped_channels) {
    if (!rep_ || !pending_op_ || pending_op_->kind != PendingOp::Kind::kExport
        || !pending_op_->export_armed) return;
    auto results = TakeExportedResults();
    nlohmann::json exports = nlohmann::json::array();
    for (const auto& res : results) {
        nlohmann::json item = {
            {"name", res.name},
            {"kind", res.is_buffer ? "buffer" : "texture"},
            {"width", res.width},
            {"height", res.height},
            {"depth", res.depth},
            {"format", ToString(res.format)},
            {"size_bytes", res.bytes.size()}
        };
        if (!res.is_buffer) item["bytes_per_pixel"] = GetPixelFormatBytesPerPixel(res.format);
        exports.push_back(std::move(item));
    }
    const std::string meta = nlohmann::json{
        {"ok", true}, {"v", 2}, {"exports", exports},
        {"skipped_channels", std::move(skipped_channels)}
    }.dump();
    try {
        if (!results.empty()) {
            rep_->send(zmq::buffer(meta), zmq::send_flags::sndmore);
            for (size_t i = 0; i < results.size(); ++i) {
                const auto flags = i + 1 == results.size() ? zmq::send_flags::none : zmq::send_flags::sndmore;
                rep_->send(zmq::buffer(results[i].bytes), flags);
            }
        } else {
            rep_->send(zmq::buffer(meta), zmq::send_flags::none);
        }
    } catch (const zmq::error_t& e) {
        MI_LOG(MIInfraLogType::kWarning, "ZMQ send error: {}", e.what());
    }
    pending_op_.reset();
}

bool AppZmqServer::ConsumeReloadShadersRequest() {
    if (!pending_op_ || pending_op_->kind != PendingOp::Kind::kReloadShaders
        || !pending_op_->reload_shaders_requested) return false;
    pending_op_->reload_shaders_requested = false;
    return true;
}

void AppZmqServer::ReplyReloadShaders(bool ok, std::vector<ShaderReloadError> errors) {
    if (!rep_ || !pending_op_ || pending_op_->kind != PendingOp::Kind::kReloadShaders) return;
    nlohmann::json reply = {{"ok", ok}, {"v", 2}};
    if (!ok) {
        reply["err"] = "shader_compilation_failed";
        reply["err_code"] = "shader_compilation_failed";
        nlohmann::json array = nlohmann::json::array();
        for (const auto& e : errors) {
            nlohmann::json item = {{"shader", e.shader_name}, {"message", e.message}};
            if (!e.source_location.empty()) item["source_location"] = e.source_location;
            if (!e.file.empty()) item["file"] = e.file;
            if (e.line > 0) item["line"] = e.line;
            array.push_back(std::move(item));
        }
        reply["errors"] = std::move(array);
    }
    CompletePendingOp(reply);
}

MI_NAMESPACE_END
