#include <coroutine>
#include <cctype>
#include <nlohmann/json.hpp>
#include <zmq.hpp>
#include <filesystem>

#include <glm/geometric.hpp>

#include "viewer_zmq.h"

#include "viewer_app.h"
#include "core/common.h"
#include "core/util/command_line.h"
#include "infra_impl/infra.h"

MI_NAMESPACE_BEGIN

ViewerZmqServer::ViewerZmqServer(ViewerApp* viewer, const Config& cfg) : viewer_(viewer), cfg_(cfg) {
    rpc_table_ = BuildRpcTable();
}

ViewerZmqServer::~ViewerZmqServer() { Destroy(); }

void ViewerZmqServer::Initialize() {
    if (!cfg_.enable) return;

    try {
        ctx_ = std::make_unique<zmq::context_t>(1);
        rep_ = std::make_unique<zmq::socket_t>(*ctx_, zmq::socket_type::rep);

        int immediate = 1;
        rep_->set(zmq::sockopt::immediate, immediate);
        rep_->set(zmq::sockopt::linger, 0);

        rep_->bind(cfg_.bind_endpoint);
    } catch (const zmq::error_t& e) {
        MI_LOG(MIInfraLogType::kError, "ZMQ init/bind failed: {}", e.what());
        return;
    }

    MI_INFO("ViewerZmqServer: Listening on {}", cfg_.bind_endpoint);
    MI_INFO("ViewerZmqServer initialized.");
}

void ViewerZmqServer::Destroy() {
    MI_INFO("ViewerZmqServer destroying...");
    try {
        if (rep_) rep_->close();
    } catch (const zmq::error_t&) {
    }
    rep_.reset();
    ctx_.reset();
    pending_op_.reset();
}

void ViewerZmqServer::BroadcastInfo(const std::string& info) {
    MI_LOG(MIInfraLogType::kWarning, "BroadcastInfo not supported in REQ/REP mode. msg={}", info);
}

static nlohmann::json ToJson (glm::vec3 v) {
    return nlohmann::json{ v.x, v.y, v.z };
}

static nlohmann::json CameraToJson(const Camera& camera) {
    return nlohmann::json{
        {"position", ToJson(camera.position)},
        {"direction", ToJson(camera.direction)},
        {"up", ToJson(camera.up)},
        {"fov_y", camera.fov_Y},
        {"near_plane", camera.near_plane},
        {"far_plane", camera.far_plane}
    };
}

static nlohmann::json DirectionalLightToJson(const DirectionalLight& light) {
    return nlohmann::json{
        {"enabled", light.enabled},
        {"direction", ToJson(light.direction)},
        {"color", ToJson(light.color)},
        {"intensity", light.intensity}
    };
}

static const char* ToConsoleLogTypeString(ViewerImGuiConsole::ConsoleLogType type) {
    switch (type) {
        case ViewerImGuiConsole::ConsoleLogType::kInfo:
            return "info";
        case ViewerImGuiConsole::ConsoleLogType::kWarning:
            return "warning";
        case ViewerImGuiConsole::ConsoleLogType::kError:
            return "error";
        case ViewerImGuiConsole::ConsoleLogType::kRaw:
            return "raw";
        default:
            return "raw";
    }
}

static nlohmann::json GetConsoleLogJson(const ViewerImGuiConsole::ConsoleLogEntry& entry) {
    using namespace std::chrono;
    const auto timestamp_ms = duration_cast<milliseconds>(entry.timestamp.time_since_epoch()).count();
    return nlohmann::json{
        {"text", entry.text},
        {"location", entry.location},
        {"type", ToConsoleLogTypeString(entry.type)},
        {"count", entry.count},
        {"timestamp_ms", timestamp_ms}
    };
}

static nlohmann::json GetCVarJson(CVarBase* cvar) {
    nlohmann::json j;
    j["id"] = cvar->GetId();
    j["type"] = ToString(cvar->GetType());
    j["description"] = cvar->GetDescription();
    switch (cvar->GetType()) {
        case CVarType::kBool: {
            auto* cv = static_cast<CVar<bool>*>(cvar);
            j["value"] = cv->Get();
            break;
        }
        case CVarType::kInt: {
            auto* cv = static_cast<CVar<int>*>(cvar);
            j["value"] = cv->Get();
            break;
        }
        case CVarType::kFloat: {
            auto* cv = static_cast<CVar<float>*>(cvar);
            j["value"] = cv->Get();
            break;
        }
        case CVarType::kFloat2: {
            auto* cv = static_cast<CVar<glm::vec2>*>(cvar);
            j["value"] = { cv->Get()[0], cv->Get()[1] };
            break;
        }
        case CVarType::kFloat3: {
            auto* cv = static_cast<CVar<glm::vec3>*>(cvar);
            j["value"] = { cv->Get()[0], cv->Get()[1], cv->Get()[2] };
            break;
        }
        case CVarType::kFloat4: {
            auto* cv = static_cast<CVar<glm::vec4>*>(cvar);
            j["value"] = { cv->Get()[0], cv->Get()[1], cv->Get()[2], cv->Get()[3] };
            break;
        }
        case CVarType::kString: {
            auto* cv = static_cast<CVar<std::string>*>(cvar);
            j["value"] = cv->Get();
            break;
        }
        default:
            j["value"] = nullptr;
            break;
    }
    return j;
}

static bool ValidateRequestedExportChannels(
    const std::vector<std::string>& requested_types,
    std::string& out_invalid_type
) {
    if (requested_types.empty()) {
        out_invalid_type.clear();
        return false;
    }
    for (const auto& type : requested_types) {
        // "rdg:<name>" passthrough: arbitrary named RDG resources can only be
        // validated once the frame's graph is built; failures land in skipped_channels.
        if (type.rfind("rdg:", 0) == 0 && type.size() > 4) continue;
        if (!FindViewerFrameExportBinding(type)) {
            out_invalid_type = type;
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// RPC handler registry
// ---------------------------------------------------------------------------

std::vector<ViewerZmqServer::RpcHandler> ViewerZmqServer::BuildRpcTable() {
    using nlohmann::json;
    std::vector<RpcHandler> table;

    auto no_viewer = [] { return RpcOutcome::Err("no_viewer", "no_viewer"); };

    table.push_back({
        "ping",
        "Liveness check. Returns {pong: true}.",
        "no params",
        [](const json&) { return RpcOutcome::Ok({{"pong", true}}); }
    });

    table.push_back({
        "get_status",
        "Viewer status: frame_index, is_suspended, camera {position, direction, up, fov_y, near_plane, far_plane}. fov_y is in radians (renderer semantics).",
        "no params",
        [this, no_viewer](const json&) -> RpcOutcome {
            if (!viewer_) return no_viewer();
            auto status = viewer_->GetStatus();
            return RpcOutcome::Ok({{"status", {
                {"frame_index", status.frame_index},
                {"is_suspended", status.is_suspended},
                {"camera", CameraToJson(status.camera)}
            }}});
        }
    });

    table.push_back({
        "get_profiling",
        "Latest resolved RDG pass GPU time periods (previous rendered frame): {passes: [{pass_name, class_names, duration_ms}], total_ms}. Requires MI_ENABLE_TIMESTAMP. Durations are GPU wall time per pass.",
        "no params",
        [this, no_viewer](const json&) -> RpcOutcome {
            if (!viewer_) return no_viewer();
            json passes = json::array();
            double total_ms = 0.0;
            for (const auto& p : viewer_->GetLatestRDGTimePeriods()) {
                const double ms = static_cast<double>(p.duration) * 1000.0;
                total_ms += ms;
                passes.push_back({
                    {"pass_name", p.pass_name},
                    {"class_names", p.class_names},
                    {"duration_ms", ms}
                });
            }
            return RpcOutcome::Ok({{"passes", std::move(passes)}, {"total_ms", total_ms}});
        }
    });

    table.push_back({
        "console_execute",
        "Execute a renderer console command line (same commands as the in-app console). Prefer typed RPCs where one exists; use list_commands to discover both kinds.",
        "line: string — e.g. \"s r.direct_lighting.ssrt_disabled 1\"",
        [this, no_viewer](const json& args) -> RpcOutcome {
            if (!viewer_) return no_viewer();
            auto line = args.value("line", std::string{});
            auto match = CommandRegistry::Get().Match(line);
            if (match.has_value() && match->kind == CommandMatchKind::kFull) {
                auto result = match->command->Execute(match.value());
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
            if (match.has_value() && match->command) {
                o.result = {{"usage", match->command->ToString()}};
            }
            return o;
        }
    });

    table.push_back({
        "set_suspended",
        "Suspend or resume the free-running render loop. While suspended, frames only render when explicitly requested (step_frames / export). Recommended agent workflow: suspend once, then drive the viewer with step_frames / batch / export.",
        "value: bool",
        [this](const json& args) -> RpcOutcome {
            bool value = args.value("value", false);
            if (viewer_) viewer_->SetSuspended(value);
            return RpcOutcome::Ok();
        }
    });

    table.push_back({
        "get_cvar",
        "Get one console variable by exact id: {id, type, value, description}.",
        "name: string — cvar id, e.g. \"r.direct_lighting.ssrt_disabled\"",
        [](const json& args) -> RpcOutcome {
            auto name = args.value("name", std::string{});
            auto cvar = CVarRegistry::GetInstance().GetCVar(name);
            if (!cvar) return RpcOutcome::Err("cvar_not_found", "cvar_not_found: " + name);
            return RpcOutcome::Ok({{"cvar", GetCVarJson(cvar)}});
        }
    });

    table.push_back({
        "set_cvar",
        "Set a console variable to a new value (typed; prefer over 's <cvar> <value>' console lines). Returns the updated cvar.",
        "name: string; value: string|number|bool — parsed via the cvar's FromString",
        [](const json& args) -> RpcOutcome {
            auto name = args.value("name", std::string{});
            auto& reg = CVarRegistry::GetInstance();
            CVarBase* cvar = reg.GetCVar(name);
            if (!cvar) return RpcOutcome::Err("cvar_not_found", "cvar_not_found: " + name);
            if (!args.contains("value")) {
                return RpcOutcome::Err("missing_param", "missing_param: 'value'");
            }
            std::string value;
            if (args["value"].is_string()) value = args["value"].get<std::string>();
            else value = args["value"].dump();
            if (!cvar->FromString(value)) {
                return RpcOutcome::Err("cvar_invalid_value",
                    std::format("invalid value '{}' for cvar '{}' (type {})", value, name, ToString(cvar->GetType())));
            }
            return RpcOutcome::Ok({{"cvar", GetCVarJson(cvar)}});
        }
    });

    table.push_back({
        "list_cvars",
        "List console variables: [{id, type, value, description}, ...].",
        "filter: string = \"\" — case-insensitive substring on the cvar id",
        [](const json& args) -> RpcOutcome {
            auto to_lower = [](std::string s) {
                for (auto& c : s) c = (char)std::tolower((unsigned char)c);
                return s;
            };
            const std::string lf = to_lower(args.value("filter", std::string{}));
            json cvars = json::array();
            for (auto* cvar : CVarRegistry::GetInstance().GetAllCVars()) {
                if (!lf.empty() && to_lower(cvar->GetId()).find(lf) == std::string::npos) continue;
                cvars.push_back(GetCVarJson(cvar));
            }
            return RpcOutcome::Ok({{"cvars", std::move(cvars)}});
        }
    });

    table.push_back({
        "get_recent_logs",
        "Get the most recent unique console log entries (with collapse counts).",
        "count: int = 20",
        [this, no_viewer](const json& args) -> RpcOutcome {
            if (!viewer_) return no_viewer();
            auto max_count = args.value("count", 20u);
            auto logs = viewer_->GetLatestUniqueLogs(max_count);
            json logs_json = json::array();
            for (const auto& log : logs) {
                logs_json.push_back(GetConsoleLogJson(log));
            }
            return RpcOutcome::Ok({{"logs", std::move(logs_json)}});
        }
    });

    table.push_back({
        "list_commands",
        "List all RPC commands (this server, with help text) and all renderer console commands (usage + description). This is the discovery entry point.",
        "filter: string = \"\" — case-insensitive substring on the command name",
        [this](const json& args) -> RpcOutcome {
            auto to_lower = [](std::string s) {
                for (auto& c : s) c = (char)std::tolower((unsigned char)c);
                return s;
            };
            const std::string lf = to_lower(args.value("filter", std::string{}));
            auto matches = [&](const std::string& name) {
                return lf.empty() || to_lower(name).find(lf) != std::string::npos;
            };
            json cmds = json::array();
            for (const auto& h : rpc_table_) {
                if (!matches(h.name)) continue;
                cmds.push_back({
                    {"name", h.name},
                    {"kind", "rpc"},
                    {"description", h.description},
                    {"params", h.params_help}
                });
            }
            for (const auto& c : CommandRegistry::Get().GetCommands()) {
                if (!matches(c->GetName())) continue;
                cmds.push_back({
                    {"name", c->GetName()},
                    {"kind", "console"},
                    {"usage", c->ToString()},
                    {"description", c->GetDescription()}
                });
            }
            return RpcOutcome::Ok({{"commands", std::move(cmds)}});
        }
    });

    table.push_back({
        "list_export_channels",
        "List export channel names usable with render_and_export_current_frame: [{name, format, is_tonemapped}, ...].",
        "no params",
        [](const json&) -> RpcOutcome {
            json channels = json::array();
            for (const auto& name : GetSupportedViewerFrameExportNames()) {
                auto* binding = FindViewerFrameExportBinding(name);
                channels.push_back({
                    {"name", name},
                    {"format", binding ? ToString(binding->format) : "unknown"},
                    {"is_tonemapped", binding ? binding->is_tonemapped : false}
                });
            }
            return RpcOutcome::Ok({{"channels", std::move(channels)}});
        }
    });

    table.push_back({
        "list_rdg_resources",
        "List named RDG resources referenced by the most recently rendered frame's render graph: [{name, kind, format?, width?, height?, size_bytes?}, ...]. "
        "These exact names can be exported via render_and_export_current_frame with the \"rdg:<name>\" type syntax (textures and buffers only; 2D textures only for now). "
        "Names may repeat within a frame; exporting such a name captures all occurrences (suffixed #2, #3, ...).",
        "filter: string = \"\" — case-insensitive substring on the resource name",
        [this, no_viewer](const json& args) -> RpcOutcome {
            if (!viewer_) return no_viewer();
            auto to_lower = [](std::string s) {
                for (auto& c : s) c = (char)std::tolower((unsigned char)c);
                return s;
            };
            const std::string lf = to_lower(args.value("filter", std::string{}));
            json resources = json::array();
            for (const auto& meta : viewer_->GetRDGNamedResourceCache()) {
                if (!lf.empty() && to_lower(meta.name).find(lf) == std::string::npos) continue;
                json item = {
                    {"name", meta.name},
                    {"kind", meta.is_buffer ? "buffer" : "texture"}
                };
                if (meta.is_buffer) {
                    item["size_bytes"] = meta.size_bytes;
                } else {
                    item["format"] = ToString(meta.format);
                    item["width"] = meta.width;
                    item["height"] = meta.height;
                }
                resources.push_back(std::move(item));
            }
            return RpcOutcome::Ok({{"resources", std::move(resources)}});
        }
    });

    table.push_back({
        "get_directional_light",
        "Get the scene's directional light state: {enabled, direction (travel direction, normalized), color, intensity}.",
        "no params",
        [this, no_viewer](const json&) -> RpcOutcome {
            if (!viewer_ || !viewer_->scene_) return no_viewer();
            const auto& light = viewer_->scene_->directional_light_;
            return RpcOutcome::Ok({{"directional_light", DirectionalLightToJson(light)}});
        }
    });

    table.push_back({
        "set_directional_light",
        "Set any subset of the directional light state. direction is the light's TRAVEL direction (renderer semantics; normalized on input, lenient). "
        "intensity is clamped >= 0. Changes apply from the next rendered frame (sky re-integrates every frame; no cache reset needed). Returns the full light state.",
        "enabled?: bool; direction?: [x,y,z]; color?: [r,g,b]; intensity?: float",
        [this, no_viewer](const json& args) -> RpcOutcome {
            if (!viewer_ || !viewer_->scene_) return no_viewer();
            auto& light = viewer_->scene_->directional_light_;
            auto parse_vec3 = [](const json& j, glm::vec3& out) -> bool {
                if (!j.is_array() || j.size() != 3) return false;
                try {
                    out = glm::vec3(j[0].get<float>(), j[1].get<float>(), j[2].get<float>());
                } catch (...) {
                    return false;
                }
                return true;
            };
            glm::vec3 v;
            if (auto it = args.find("enabled"); it != args.end()) {
                if (!it->is_boolean()) return RpcOutcome::Err("invalid_param", "enabled must be a bool");
                light.enabled = it->get<bool>();
            }
            if (auto it = args.find("direction"); it != args.end()) {
                if (!parse_vec3(*it, v)) return RpcOutcome::Err("invalid_param", "direction must be [x, y, z]");
                const float len = glm::length(v);
                if (len <= 1e-6f) return RpcOutcome::Err("invalid_param", "direction length is too small");
                light.direction = v / len;
            }
            if (auto it = args.find("color"); it != args.end()) {
                if (!parse_vec3(*it, v)) return RpcOutcome::Err("invalid_param", "color must be [r, g, b]");
                light.color = v;
            }
            if (auto it = args.find("intensity"); it != args.end()) {
                float f;
                try { f = it->get<float>(); } catch (...) {
                    return RpcOutcome::Err("invalid_param", "intensity must be a number");
                }
                light.intensity = std::max(0.0f, f);
            }
            return RpcOutcome::Ok({{"directional_light", DirectionalLightToJson(light)}});
        }
    });

    table.push_back({
        "set_camera",
        "Atomically set any subset of the camera state (renderer semantics; fov_y in radians). Non-unit direction/up vectors are normalized (lenient). Euler/look-at conversions belong on the client side. Returns the full camera state after applying.",
        "position?: [x,y,z]; direction?: [x,y,z]; up?: [x,y,z]; fov_y?: float (radians); near_plane?: float; far_plane?: float",
        [this](const json& args) -> RpcOutcome {
            if (!viewer_ || !viewer_->view_) {
                return RpcOutcome::Err("camera_not_ready", "camera not ready yet");
            }
            auto& cam = viewer_->view_->camera_;
            auto parse_vec3 = [](const json& j, glm::vec3& out) -> bool {
                if (!j.is_array() || j.size() != 3) return false;
                try {
                    out = glm::vec3(j[0].get<float>(), j[1].get<float>(), j[2].get<float>());
                } catch (...) {
                    return false;
                }
                return true;
            };
            glm::vec3 v;
            if (auto it = args.find("position"); it != args.end()) {
                if (!parse_vec3(*it, v)) return RpcOutcome::Err("invalid_param", "position must be [x, y, z]");
                cam.position = v;
            }
            if (auto it = args.find("direction"); it != args.end()) {
                if (!parse_vec3(*it, v)) return RpcOutcome::Err("invalid_param", "direction must be [x, y, z]");
                const float len = glm::length(v);
                if (len <= 1e-6f) return RpcOutcome::Err("invalid_param", "direction length is too small");
                cam.direction = v / len;
            }
            if (auto it = args.find("up"); it != args.end()) {
                if (!parse_vec3(*it, v)) return RpcOutcome::Err("invalid_param", "up must be [x, y, z]");
                const float len = glm::length(v);
                if (len <= 1e-6f) return RpcOutcome::Err("invalid_param", "up vector length is too small");
                cam.up = v / len;
            }
            if (auto it = args.find("fov_y"); it != args.end()) {
                float f = it->get<float>();
                if (!(f > 0.001f && f < 3.13f)) {
                    return RpcOutcome::Err("invalid_param", "fov_y must be in (0, pi) radians");
                }
                cam.fov_Y = f;
            }
            if (auto it = args.find("near_plane"); it != args.end()) {
                float f = it->get<float>();
                if (!(f > 0.0f)) return RpcOutcome::Err("invalid_param", "near_plane must be > 0");
                cam.near_plane = f;
            }
            if (auto it = args.find("far_plane"); it != args.end()) {
                float f = it->get<float>();
                if (!(f > 0.0f)) return RpcOutcome::Err("invalid_param", "far_plane must be > 0");
                cam.far_plane = f;
            }
            return RpcOutcome::Ok({{"camera", CameraToJson(cam)}});
        }
    });

    table.push_back({
        "render_and_export_current_frame",
        "Render one fresh frame and export the given channels (deferred reply with binary frames). pre_frames > 0 renders that many settle frames first (e.g. to let streaming / temporal history converge), then exports the next frame. "
        "Besides the fixed channels (see list_export_channels), a type of the form \"rdg:<name>\" exports an arbitrary named RDG texture/buffer from that frame's graph (see list_rdg_resources; exact case-sensitive match, duplicates exported with #2/#3 suffixes). "
        "Binary frames follow the reply meta in the same order as the \"exports\" array; buffer entries carry kind=\"buffer\" and raw bytes (no width/height/format).",
        "types: string[] = [\"radiance\"] (see list_export_channels / list_rdg_resources); pre_frames: int = 0",
        [this](const json& args) -> RpcOutcome {
            auto types = args.value("types", std::vector<std::string>{"radiance"});
            int pre_frames = args.value("pre_frames", 0);
            if (pre_frames < 0) {
                return RpcOutcome::Err("invalid_param", "pre_frames must be >= 0");
            }
            std::string invalid_type;
            if (!ValidateRequestedExportChannels(types, invalid_type)) {
                json supported = {{"supported_types", GetSupportedViewerFrameExportNames()}};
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
        "reload_shaders",
        "Hot-reload cached shaders (deferred reply; replies after the reload finishes). On shader compile failure the reply is ok=false with err_code=shader_compilation_failed and an \"errors\" array of {shader, message, file, line}. Failed shaders stay invalid and are retried on the next reload; the renderer keeps running (no modal popup when popups are disabled, see --no-shader-popup / r.shader.error_popup).",
        "no params",
        [this, no_viewer](const json&) -> RpcOutcome {
            if (!viewer_) return no_viewer();
            if (!StartReloadShaders()) {
                return RpcOutcome::Err("op_busy", "another deferred operation is pending");
            }
            return RpcOutcome::Deferred();
        }
    });

    table.push_back({
        "step_frames",
        "Render exactly n frames, then reply. This is THE explicit frame barrier: commands sent after the reply are guaranteed those n frames were submitted before they execute. Works both when suspended (requests one-frame renders) and free-running.",
        "n: int = 1",
        [this](const json& args) -> RpcOutcome {
            int n = args.value("n", 1);
            if (n < 1) return RpcOutcome::Err("invalid_param", "n must be >= 1");
            if (!StartStepFrames(n)) {
                return RpcOutcome::Err("op_busy", "another deferred operation is pending");
            }
            return RpcOutcome::Deferred();
        }
    });

    table.push_back({
        "batch",
        "Execute a list of commands sequentially, then reply with per-item results. Only synchronous commands plus step_frames are allowed (deferred commands fail per-item with op_busy). step_frames acts as an explicit frame barrier; all other items execute back-to-back within the same frame.",
        "cmds: [{cmd: string, args: object}, ...] — max 128 items",
        [this](const json& args) -> RpcOutcome {
            if (!args.contains("cmds") || !args["cmds"].is_array()) {
                return RpcOutcome::Err("invalid_param", "cmds must be an array of {cmd, args}");
            }
            std::vector<PendingOp::BatchItem> items;
            const auto& cmds = args["cmds"];
            if (cmds.size() > 128) {
                return RpcOutcome::Err("invalid_param", "batch too large (max 128)");
            }
            for (const auto& c : cmds) {
                if (!c.is_object() || !c.contains("cmd") || !c["cmd"].is_string()) {
                    return RpcOutcome::Err("invalid_param", "each batch item needs a 'cmd' string");
                }
                PendingOp::BatchItem item;
                item.cmd = c["cmd"].get<std::string>();
                if (c.contains("args") && c["args"].is_object()) item.args = c["args"];
                else item.args = json::object();
                items.push_back(std::move(item));
            }
            if (items.empty()) {
                return RpcOutcome::Ok({{"results", json::array()}});
            }
            if (!StartBatch(std::move(items))) {
                return RpcOutcome::Err("op_busy", "another deferred operation is pending");
            }
            return RpcOutcome::Deferred();
        }
    });

    table.push_back({
        "load_gltf_abs_path",
        "Load a glTF/GLB model from an absolute path. Returns {renderable_indices}.",
        "path: string (absolute)",
        [this, no_viewer](const json& args) -> RpcOutcome {
            auto path_str = args.value("path", std::string{});
            if (!viewer_) return no_viewer();
            if (path_str.empty()) return RpcOutcome::Err("missing_path", "missing_path");
            std::vector<uint32_t> indices;
            bool ok = viewer_->LoadGLTFAbsolute(std::filesystem::path(path_str), &indices);
            if (!ok) return RpcOutcome::Err("load_failed", "load_failed");
            return RpcOutcome::Ok({{"renderable_indices", indices}});
        }
    });

    table.push_back({
        "load_ply_abs_path",
        "Unsupported: VolumePrimitives / GaussianRadianceField features were removed.",
        "path: string",
        [](const json&) -> RpcOutcome {
            return RpcOutcome::Err("unsupported", "unsupported: volume_primitives/gaussian_radiance_field removed");
        }
    });

    table.push_back({
        "remove_renderable_node",
        "Remove a renderable node by index (see load_gltf_abs_path results).",
        "index: int",
        [this, no_viewer](const json& args) -> RpcOutcome {
            uint32_t idx = args.value("index", UINT32_MAX);
            if (!viewer_) return no_viewer();
            if (idx == UINT32_MAX) return RpcOutcome::Err("missing_index", "missing_index");
            bool ok = viewer_->RemoveRenderableNodeByIndex(idx);
            if (!ok) return RpcOutcome::Err("remove_failed", "remove_failed");
            return RpcOutcome::Ok();
        }
    });

    table.push_back({
        "load_scene_config",
        "Load a full scene config, either inline JSON or an absolute file path. Clears the existing scene.",
        "json: string — inline scene config JSON; or path: string (absolute)",
        [this, no_viewer](const json& args) -> RpcOutcome {
            if (!viewer_) return no_viewer();
            const auto scene_json_str = args.value("json", std::string{});
            const auto scene_path_str = args.value("path", std::string{});
            if (scene_json_str.empty() && scene_path_str.empty()) {
                return RpcOutcome::Err("missing_json_or_path", "missing_json_or_path");
            }
            bool ok = false;
            std::string error;
            if (!scene_path_str.empty()) {
                const std::filesystem::path scene_path(scene_path_str);
                if (!scene_path.is_absolute()) {
                    return RpcOutcome::Err("path_must_be_absolute", "path_must_be_absolute");
                }
                ok = viewer_->LoadSceneFromConfigAbsolutePath(scene_path, &error, true);
            } else {
                ok = viewer_->LoadSceneFromConfigJsonString(scene_json_str, &error, true);
            }
            if (!ok) {
                return RpcOutcome::Err("load_scene_failed", error.empty() ? "load_scene_failed" : error);
            }
            return RpcOutcome::Ok();
        }
    });

    return table;
}

ViewerZmqServer::RpcOutcome ViewerZmqServer::DispatchRpc(const std::string& cmd, const nlohmann::json& args) {
    for (const auto& h : rpc_table_) {
        if (h.name == cmd) return h.fn(args);
    }
    return RpcOutcome::Err("unknown_cmd", "unknown_cmd: " + cmd + " (see list_commands)");
}

// ---------------------------------------------------------------------------
// Deferred operation state machine
// ---------------------------------------------------------------------------

bool ViewerZmqServer::StartExport(std::vector<std::string> types, int pre_frames) {
    if (pending_op_) return false;
    PendingOp op;
    op.kind = PendingOp::Kind::kExport;
    op.export_types = std::move(types);
    op.frames_remaining = pre_frames; // settle frames to render before the export frame
    pending_op_ = std::move(op);
    return true;
}

bool ViewerZmqServer::StartReloadShaders() {
    if (pending_op_) return false;
    PendingOp op;
    op.kind = PendingOp::Kind::kReloadShaders;
    op.reload_shaders_requested = true;
    pending_op_ = std::move(op);
    return true;
}

bool ViewerZmqServer::StartStepFrames(int n) {
    if (pending_op_) return false;
    PendingOp op;
    op.kind = PendingOp::Kind::kStepFrames;
    op.frames_remaining = n;
    op.step_total = n;
    pending_op_ = std::move(op);
    return true;
}

bool ViewerZmqServer::StartBatch(std::vector<PendingOp::BatchItem> items) {
    if (pending_op_) return false;
    PendingOp op;
    op.kind = PendingOp::Kind::kBatch;
    op.batch_items = std::move(items);
    pending_op_ = std::move(op);
    return true;
}

std::vector<std::string> ViewerZmqServer::ServicePendingOp() {
    auto& op = *pending_op_;
    switch (op.kind) {
        case PendingOp::Kind::kExport: {
            if (op.frames_remaining > 0) {
                // Render one settle frame.
                if (viewer_) viewer_->one_frame_rendering_requested_ = true;
                op.frames_remaining--;
                return {};
            }
            return ArmPendingExport();
        }
        case PendingOp::Kind::kReloadShaders:
            // Progress is driven by the render loop (ConsumeReloadShadersRequest);
            // completion arrives via ReplyReloadShaders.
            return {};
        case PendingOp::Kind::kStepFrames: {
            if (op.frames_remaining > 0) {
                if (viewer_) viewer_->one_frame_rendering_requested_ = true;
                op.frames_remaining--;
                return {};
            }
            CompletePendingOp({{"ok", true}, {"v", 2}, {"stepped", op.step_total}});
            return {};
        }
        case PendingOp::Kind::kBatch:
            return ServiceBatch();
    }
    return {};
}

std::vector<std::string> ViewerZmqServer::ServiceBatch() {
    using nlohmann::json;
    auto& op = *pending_op_;

    // Frame barrier in progress: render one frame per PollEvents call.
    if (op.frames_remaining > 0) {
        if (viewer_) viewer_->one_frame_rendering_requested_ = true;
        op.frames_remaining--;
        return {};
    }
    if (op.frames_remaining == 0) {
        // Barrier satisfied at this frame boundary; resume after the step item.
        op.frames_remaining = -1;
        op.batch_index++;
    }

    // Execute items back-to-back until the next barrier or completion.
    while (op.batch_index < op.batch_items.size()) {
        const auto& item = op.batch_items[op.batch_index];
        if (item.cmd == "step_frames") {
            int n = item.args.value("n", 1);
            if (n < 1) n = 1;
            op.batch_results.push_back({{"cmd", item.cmd}, {"ok", true}, {"stepped", n}});
            op.frames_remaining = n;
            // This frame's render counts as the first barrier frame.
            if (viewer_) viewer_->one_frame_rendering_requested_ = true;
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

std::vector<std::string> ViewerZmqServer::ArmPendingExport() {
    auto& op = *pending_op_;
    if (viewer_) viewer_->one_frame_rendering_requested_ = true;
    op.export_armed = true;
    return op.export_types;
}

// ---------------------------------------------------------------------------
// Reply helpers
// ---------------------------------------------------------------------------

nlohmann::json ViewerZmqServer::MakeReply(const RpcOutcome& outcome) const {
    nlohmann::json reply;
    reply["ok"] = outcome.ok;
    reply["v"] = 2;
    if (outcome.result.is_object()) {
        for (auto it = outcome.result.begin(); it != outcome.result.end(); ++it) {
            reply[it.key()] = it.value();
        }
    }
    if (!outcome.ok) {
        reply["err"] = outcome.err_message.empty()
            ? (outcome.err_code.empty() ? "error" : outcome.err_code)
            : outcome.err_message;
        reply["err_code"] = outcome.err_code.empty() ? "error" : outcome.err_code;
    }
    return reply;
}

void ViewerZmqServer::SendReply(const nlohmann::json& reply) {
    auto s = reply.dump();
    try {
        rep_->send(zmq::buffer(s), zmq::send_flags::none);
    } catch (const zmq::error_t& e) {
        MI_LOG(MIInfraLogType::kWarning, "ZMQ send error: {}", e.what());
    }
}

void ViewerZmqServer::CompletePendingOp(const nlohmann::json& reply) {
    SendReply(reply);
    pending_op_.reset();
}

// ---------------------------------------------------------------------------
// Main polling entry (called once per frame by the viewer main loop)
// ---------------------------------------------------------------------------

std::vector<std::string> ViewerZmqServer::PollEvents() {
    using json = nlohmann::json;
    if (!rep_) return {};

    // A pending deferred op owns the reply slot; advance it instead of
    // receiving new requests (the REQ client blocks until we reply).
    if (pending_op_) {
        return ServicePendingOp();
    }

    std::vector<zmq::pollitem_t> items(1);
    items[0] = zmq::pollitem_t{};
    items[0].socket = rep_->handle();
    items[0].fd = 0;
    items[0].events = ZMQ_POLLIN;
    items[0].revents = 0;

    try {
        auto num_items = zmq::poll(items.data(), 1, std::chrono::milliseconds(0));
        if (num_items == 0) return {};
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

    std::string msg_str(reinterpret_cast<char*>(payload.data()), payload.size());
    json reply;
    bool send_reply = true;
    std::vector<std::string> armed_exports;
    try {
        json j = json::parse(msg_str, nullptr, false);
        if (j.is_discarded()) throw std::runtime_error("json_parse_error");
        std::string cmd = j.value("cmd", "");
        json args = json::object();
        if (j.contains("args") && j["args"].is_object()) args = j["args"];

        auto outcome = DispatchRpc(cmd, args);
        if (outcome.deferred) {
            send_reply = false;
            // A zero-settle export arms within the same frame it was requested.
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

// ---------------------------------------------------------------------------
// Render-loop driven completion entry points
// ---------------------------------------------------------------------------

void ViewerZmqServer::ReplyExportedFrame(std::vector<std::string> skipped_channels) {
    if (!rep_ || !pending_op_ || pending_op_->kind != PendingOp::Kind::kExport
        || !pending_op_->export_armed) return;

    using nlohmann::json;
    std::vector<ViewerApp::ExportedRenderResult> results;
    {
        results = viewer_->GetAndClearExportedFrameResults();
    }

    json exports = json::array();
    for (const auto& res : results) {
        json item = {
            {"name",  res.name},
            {"kind", res.is_buffer ? "buffer" : "texture"},
            {"width", res.width},
            {"height", res.height},
            {"format", ToString(res.format)},
            {"size_bytes", res.bytes.size()}
        };
        if (!res.is_buffer) {
            item["bytes_per_pixel"] = GetPixelFormatBytesPerPixel(res.format);
        }
        exports.push_back(item);
    }
    json reply_meta = {
        {"ok", true}, {"v", 2}, {"exports", exports},
        {"skipped_channels", std::move(skipped_channels)}
    };

    auto meta_str = reply_meta.dump();

    try {
        if (!results.empty()) {
            rep_->send(zmq::buffer(meta_str), zmq::send_flags::sndmore);
            for (size_t i = 0; i < results.size(); ++i) {
                const auto& res = results[i];
                auto flags = (i + 1 == results.size()) ? zmq::send_flags::none : zmq::send_flags::sndmore;
                rep_->send(zmq::buffer(res.bytes), flags);
            }
        } else {
            rep_->send(zmq::buffer(meta_str), zmq::send_flags::none);
        }
    } catch (const zmq::error_t& e) {
        MI_LOG(MIInfraLogType::kWarning, "ZMQ send error: {}", e.what());
    }

    pending_op_.reset();
}

bool ViewerZmqServer::ConsumeReloadShadersRequest() {
    if (!pending_op_ || pending_op_->kind != PendingOp::Kind::kReloadShaders) {
        return false;
    }
    if (!pending_op_->reload_shaders_requested) {
        return false;
    }
    pending_op_->reload_shaders_requested = false;
    return true;
}

void ViewerZmqServer::ReplyReloadShaders(bool ok, std::vector<ShaderReloadError> errors) {
    if (!rep_ || !pending_op_ || pending_op_->kind != PendingOp::Kind::kReloadShaders) return;

    nlohmann::json reply = {
        {"ok", ok},
        {"v", 2}
    };
    if (!ok) {
        reply["err"] = "shader_compilation_failed";
        reply["err_code"] = "shader_compilation_failed";
        nlohmann::json arr = nlohmann::json::array();
        for (const auto& e : errors) {
            nlohmann::json item = {
                {"shader", e.shader_name},
                {"message", e.message},
            };
            if (!e.source_location.empty()) item["source_location"] = e.source_location;
            if (!e.file.empty()) item["file"] = e.file;
            if (e.line > 0) item["line"] = e.line;
            arr.push_back(std::move(item));
        }
        reply["errors"] = std::move(arr);
    }
    CompletePendingOp(reply);
}

MI_NAMESPACE_END
