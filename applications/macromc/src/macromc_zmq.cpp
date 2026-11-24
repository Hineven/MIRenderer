/*
 * Created: 2026/11/04
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "macromc_zmq.h"

#include <algorithm>
#include <chrono>
#include <cmath>

#include <glm/geometric.hpp>

#include "macromc_app.h"
#include "gigavoxel_bridge/gigavoxel_bridge.h"

MACROMC_NAMESPACE_BEGIN

namespace {

nlohmann::json Vec3ToJson(const glm::vec3& value) {
    return {value.x, value.y, value.z};
}

nlohmann::json DirectionalLightToJson(const mi::DirectionalLight& light) {
    return {
        {"enabled", light.enabled},
        {"direction", Vec3ToJson(light.direction)},
        {"color", Vec3ToJson(light.color)},
        {"intensity", light.intensity}
    };
}

const char* ToRemoteLogType(ui::UiLogLevel level) {
    switch (level) {
        case ui::UiLogLevel::kInfo: return "info";
        case ui::UiLogLevel::kWarning: return "warning";
        case ui::UiLogLevel::kError: return "error";
        case ui::UiLogLevel::kCommand: return "raw";
        default: return "raw";
    }
}

bool ParseVec3(const nlohmann::json& value, glm::vec3& out) {
    if (!value.is_array() || value.size() != 3) return false;
    try {
        out = glm::vec3(value[0].get<float>(), value[1].get<float>(), value[2].get<float>());
    } catch (...) {
        return false;
    }
    return true;
}

} // namespace

MacroMCZmqServer::MacroMCZmqServer(MacroMCApp* app, const Config& cfg)
    : AppZmqServer(cfg), app_(app) {}

nlohmann::json MacroMCZmqServer::GetStatusJson() {
    const RenderCameraSnapshot snapshot = app_->render_ctx_->GetView();
    return {
        {"frame_index", app_->render_frame_count_.load(std::memory_order_relaxed)},
        {"is_suspended", app_->render_suspended_.load(std::memory_order_relaxed)},
        {"camera", {
            {"position", Vec3ToJson(snapshot.position)},
            {"direction", Vec3ToJson(snapshot.forward)},
            {"up", Vec3ToJson(snapshot.up)},
            {"fov_y", snapshot.fov_y_rad},
            {"near_plane", snapshot.near_plane},
            {"far_plane", snapshot.far_plane}
        }}
    };
}

nlohmann::json MacroMCZmqServer::GetRecentLogsJson(size_t max_count) {
    using namespace std::chrono;
    nlohmann::json logs = nlohmann::json::array();
    for (const auto& entry : app_->remote_logs_.Snapshot(max_count)) {
        logs.push_back({
            {"text", entry.text},
            {"location", entry.location},
            {"type", ToRemoteLogType(entry.level)},
            {"count", entry.count},
            {"timestamp_ms", duration_cast<milliseconds>(entry.timestamp.time_since_epoch()).count()}
        });
    }
    return logs;
}

const std::vector<mi::AppZmqExportBinding>& GetMacroMCFrameExportBindings() {
    using mi::PixelFormatType;
    static const std::vector<mi::AppZmqExportBinding> bindings = {
        {"backbuffer", "backbuffer", nullptr, PixelFormatType::kUnknown, false},
        {"radiance", "radiance", nullptr, PixelFormatType::kUnknown, false},
        {"color", "tonemapped_color", "radiance", PixelFormatType::kB8G8R8A8_SRGB, true},
        {"overlay", "overlay", nullptr, PixelFormatType::kUnknown, false},
        {"depth", "depth", nullptr, PixelFormatType::kUnknown, false},
        {"transmittance", "transmittance", nullptr, PixelFormatType::kUnknown, false},
        {"visibility", "visibility", nullptr, PixelFormatType::kUnknown, false},
        {"normal", "normal", nullptr, PixelFormatType::kUnknown, false},
        {"geometry_normal", "geometry_normal", nullptr, PixelFormatType::kUnknown, false},
        {"albedo", "albedo", nullptr, PixelFormatType::kUnknown, false},
        {"diffuse_direct", "diffuse_direct", nullptr, PixelFormatType::kUnknown, false},
        {"diffuse_indirect", "diffuse_indirect", nullptr, PixelFormatType::kUnknown, false},
        {"denoised_diffuse_direct", "denoised_diffuse_direct", nullptr, PixelFormatType::kUnknown, false},
        {"denoised_diffuse_indirect", "denoised_diffuse_indirect", nullptr, PixelFormatType::kUnknown, false},
        {"cloud_radiance", "cloud_radiance", nullptr, PixelFormatType::kUnknown, false},
        {"motion_vector", "motion_vector", nullptr, PixelFormatType::kUnknown, false},
    };
    return bindings;
}

const std::vector<mi::AppZmqExportBinding>& MacroMCZmqServer::GetExportBindings() const {
    return GetMacroMCFrameExportBindings();
}

const std::vector<mi::AppZmqRDGNamedResourceMeta>& MacroMCZmqServer::GetRDGNamedResources() {
    return app_->rdg_named_resource_cache_;
}

std::vector<mi::AppZmqExportedRenderResult> MacroMCZmqServer::TakeExportedResults() {
    std::vector<mi::AppZmqExportedRenderResult> results;
    results.swap(app_->exported_render_results_);
    return results;
}

void MacroMCZmqServer::SetSuspended(bool value) {
    app_->render_suspended_.store(value, std::memory_order_release);
}

void MacroMCZmqServer::RequestOneFrameRendering() {
    app_->one_frame_rendering_requested_.store(true, std::memory_order_release);
}

mi::CommandExecuteResult MacroMCZmqServer::ExecuteConsoleCommand(const mi::CommandMatchResult& match) {
    return app_->ExecuteConsoleCommand(match);
}

void MacroMCZmqServer::AppendApplicationRpcHandlers(std::vector<RpcHandler>& table) {
    using nlohmann::json;

    table.push_back({
        "get_directional_light", "Get the MacroMC scene directional light.", "no params",
        [this](const json&) -> RpcOutcome {
            if (!app_->scene_) return RpcOutcome::Err("scene_not_ready", "scene_not_ready");
            return RpcOutcome::Ok({{"directional_light", DirectionalLightToJson(app_->scene_->directional_light_)}});
        }
    });
    table.push_back({
        "set_directional_light",
        "Set any subset of the MacroMC directional light. direction is the normalized travel direction.",
        "enabled?: bool; direction?: [x,y,z]; color?: [r,g,b]; intensity?: float",
        [this](const json& args) -> RpcOutcome {
            if (!app_->scene_) return RpcOutcome::Err("scene_not_ready", "scene_not_ready");
            auto& light = app_->scene_->directional_light_;
            glm::vec3 value;
            if (auto it = args.find("enabled"); it != args.end()) {
                if (!it->is_boolean()) return RpcOutcome::Err("invalid_param", "enabled must be a bool");
                light.enabled = it->get<bool>();
            }
            if (auto it = args.find("direction"); it != args.end()) {
                if (!ParseVec3(*it, value)) return RpcOutcome::Err("invalid_param", "direction must be [x,y,z]");
                const float length = glm::length(value);
                if (length <= 1e-6f) return RpcOutcome::Err("invalid_param", "direction length is too small");
                light.direction = value / length;
            }
            if (auto it = args.find("color"); it != args.end()) {
                if (!ParseVec3(*it, value)) return RpcOutcome::Err("invalid_param", "color must be [r,g,b]");
                light.color = value;
            }
            if (auto it = args.find("intensity"); it != args.end()) {
                float intensity;
                try { intensity = it->get<float>(); } catch (...) {
                    return RpcOutcome::Err("invalid_param", "intensity must be a number");
                }
                light.intensity = std::max(0.0f, intensity);
            }
            return RpcOutcome::Ok({{"directional_light", DirectionalLightToJson(light)}});
        }
    });
    table.push_back({
        "get_gigavoxel_lfc_stats", "Get independent raster / RT LFC selections and streaming diagnostics.", "no params",
        [this](const json&) -> RpcOutcome {
            if (!app_->scene_) return RpcOutcome::Err("scene_not_ready", "scene_not_ready");
            json assets = json::array();
            const auto selection_to_json = [](const mi::GigaVoxel * gv,
                const std::vector<mi::GigaVoxelLFCNodeKey> & selection) {
                json result = json::array();
                for (const auto & key : selection) {
                    json node = {{"level", key.level}, {"x", key.base_leaf_coord.x},
                        {"y", key.base_leaf_coord.y}, {"z", key.base_leaf_coord.z}};
                    const auto info = gv->GetChunkDebugInfo(gv->GetLFCChunkId(key));
                    if (info.valid && info.local_aabb.IsValid()) {
                        const glm::vec3 origin = mi::GigaVoxelChunkWorldOrigin(key.base_leaf_coord);
                        node["mesh_min"] = Vec3ToJson(info.local_aabb.min + origin);
                        node["mesh_max"] = Vec3ToJson(info.local_aabb.max + origin);
                        node["chunk_header_index"] = info.chunk_header_index;
                    }
                    result.push_back(std::move(node));
                }
                return result;
            };
            for (auto * renderable : app_->scene_->GetRenderables()) {
                const auto * instance = renderable ? renderable->As<mi::GigaVoxelInstance>() : nullptr;
                const auto * gv = instance ? instance->GetGigaVoxel() : nullptr;
                if (!gv || gv->GetLFCStreamingStats().registered_nodes == 0) continue;
                const auto & stats = gv->GetLFCStreamingStats();
                assets.push_back({
                    {"registered_nodes", stats.registered_nodes}, {"host_nodes", stats.host_nodes},
                    {"uploading_nodes", stats.uploading_nodes}, {"resident_nodes", stats.resident_nodes},
                    {"ready_uploading_nodes", stats.ready_uploading_nodes},
                    {"stale_uploading_nodes", stats.stale_uploading_nodes},
                    {"required_uploading_nodes", stats.required_uploading_nodes},
                    {"raster_nodes", stats.raster_nodes}, {"rt_nodes", stats.rt_nodes},
                    {"raster_fallback_nodes", stats.raster_fallback_nodes},
                    {"rt_fallback_nodes", stats.rt_fallback_nodes}, {"pending_requests", stats.pending_requests},
                    {"host_bytes", stats.host_bytes}, {"resident_bytes", stats.resident_bytes},
                    {"pending_bytes", stats.pending_bytes}, {"rt_instances_revision", stats.rt_instances_revision},
                    {"raster_selection", selection_to_json(gv, gv->GetLFCRasterSelection())},
                    {"rt_selection", selection_to_json(gv, gv->GetLFCRTSelection())},
                    {"raster_unresolved", selection_to_json(gv, gv->GetLFCRasterUnresolved())},
                    {"rt_unresolved", selection_to_json(gv, gv->GetLFCRTUnresolved())}
                });
            }
            return RpcOutcome::Ok({{"assets", std::move(assets)}});
        }
    });
    table.push_back({
        "get_gigavoxel_chunk_stats", "Get one exact VC/TFC chunk's host and device streaming state.",
        "x: int; y: int; z: int",
        [this](const json& args) -> RpcOutcome {
            if (!app_->scene_) return RpcOutcome::Err("scene_not_ready", "scene_not_ready");
            const ChunkCoord coord {args.value("x", 0), args.value("y", 0), args.value("z", 0)};
            const auto id = EncodeGigaVoxelChunkId(coord);
            json assets = json::array();
            for (auto * renderable : app_->scene_->GetRenderables()) {
                const auto * instance = renderable ? renderable->As<mi::GigaVoxelInstance>() : nullptr;
                const auto * gv = instance ? instance->GetGigaVoxel() : nullptr;
                if (!gv) continue;
                const auto info = gv->GetChunkDebugInfo(id);
                if (!info.valid) continue;
                assets.push_back({
                    {"device_valid", info.device_valid}, {"host_valid", info.host_valid},
                    {"residency_required", info.residency_required},
                    {"representation", static_cast<uint32_t>(info.representation)},
                    {"stream_state", static_cast<uint32_t>(info.stream_state)},
                    {"distance_to_camera", info.distance_to_camera},
                    {"host_revision", info.host_revision}, {"device_revision", info.device_revision},
                    {"chunk_header_index", info.chunk_header_index}
                });
            }
            return RpcOutcome::Ok({{"assets", std::move(assets)}});
        }
    });
    table.push_back({
        "set_camera",
        "Queue a player camera update on the main thread. Supports position, direction, up=(0,1,0), fov_y, near_plane and far_plane.",
        "position?: [x,y,z]; direction?: [x,y,z]; up?: [0,1,0]; fov_y?: float; near_plane?: float; far_plane?: float",
        [this](const json& args) -> RpcOutcome {
            std::optional<glm::dvec3> position;
            std::optional<float> yaw;
            std::optional<float> pitch;
            std::optional<float> fov_y;
            std::optional<float> near_plane;
            std::optional<float> far_plane;
            glm::vec3 value;
            if (auto it = args.find("position"); it != args.end()) {
                if (!ParseVec3(*it, value)) return RpcOutcome::Err("invalid_param", "position must be [x,y,z]");
                position = glm::dvec3(value);
            }
            if (auto it = args.find("direction"); it != args.end()) {
                if (!ParseVec3(*it, value)) return RpcOutcome::Err("invalid_param", "direction must be [x,y,z]");
                const float length = glm::length(value);
                if (length <= 1e-6f) return RpcOutcome::Err("invalid_param", "direction length is too small");
                value /= length;
                yaw = std::atan2(value.x, -value.z);
                pitch = std::asin(std::clamp(value.y, -1.0f, 1.0f));
            }
            if (auto it = args.find("up"); it != args.end()) {
                if (!ParseVec3(*it, value) || glm::length(value - glm::vec3(0, 1, 0)) > 1e-4f) {
                    return RpcOutcome::Err("invalid_param", "MacroMC currently requires up=[0,1,0]");
                }
            }
            if (auto it = args.find("fov_y"); it != args.end()) {
                const float f = it->get<float>();
                if (!(f > 0.001f && f < 3.13f)) return RpcOutcome::Err("invalid_param", "fov_y must be in (0,pi)");
                fov_y = f;
            }
            if (auto it = args.find("near_plane"); it != args.end()) {
                const float f = it->get<float>();
                if (!(f > 0.0f)) return RpcOutcome::Err("invalid_param", "near_plane must be > 0");
                near_plane = f;
            }
            if (auto it = args.find("far_plane"); it != args.end()) {
                const float f = it->get<float>();
                if (!(f > 0.0f)) return RpcOutcome::Err("invalid_param", "far_plane must be > 0");
                far_plane = f;
            }
            const bool queued = app_->PostToMainThread(
                [app = app_, position, yaw, pitch, fov_y, near_plane, far_plane]() mutable {
                    if (!app->player_) return;
                    if (position) app->player_->SnapTo(*position);
                    if (yaw || pitch) {
                        app->player_->SetViewAngles(
                            yaw.value_or(app->player_->GetYaw()),
                            pitch.value_or(app->player_->GetPitch())
                        );
                    }
                    if (fov_y) app->view_fov_y_rad_ = *fov_y;
                    if (near_plane) app->view_near_plane_ = *near_plane;
                    if (far_plane) app->view_far_plane_ = *far_plane;
                    app->PublishPlayerView();
                }
            );
            if (!queued) return RpcOutcome::Err("command_queue_full", "main-thread command queue is full");
            return RpcOutcome::Ok({{"queued", true}});
        }
    });
}

MACROMC_NAMESPACE_END
