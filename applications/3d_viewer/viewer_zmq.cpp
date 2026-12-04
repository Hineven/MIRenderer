#include "viewer_zmq.h"

#include <chrono>
#include <filesystem>

#include <glm/geometric.hpp>

#include "viewer_app.h"
#include "renderer/mi_giga_voxel.h"

MI_NAMESPACE_BEGIN

namespace {

nlohmann::json ToJson(glm::vec3 v) {
    return nlohmann::json{v.x, v.y, v.z};
}

nlohmann::json CameraToJson(const Camera& camera) {
    return {
        {"position", ToJson(camera.position)},
        {"direction", ToJson(camera.direction)},
        {"up", ToJson(camera.up)},
        {"fov_y", camera.fov_Y},
        {"near_plane", camera.near_plane},
        {"far_plane", camera.far_plane}
    };
}

nlohmann::json DirectionalLightToJson(const DirectionalLight& light) {
    return {
        {"enabled", light.enabled},
        {"direction", ToJson(light.direction)},
        {"color", ToJson(light.color)},
        {"intensity", light.intensity}
    };
}

const char* ToConsoleLogTypeString(ViewerImGuiConsole::ConsoleLogType type) {
    switch (type) {
        case ViewerImGuiConsole::ConsoleLogType::kInfo: return "info";
        case ViewerImGuiConsole::ConsoleLogType::kWarning: return "warning";
        case ViewerImGuiConsole::ConsoleLogType::kError: return "error";
        default: return "raw";
    }
}

nlohmann::json GetConsoleLogJson(const ViewerImGuiConsole::ConsoleLogEntry& entry) {
    using namespace std::chrono;
    return {
        {"text", entry.text},
        {"location", entry.location},
        {"type", ToConsoleLogTypeString(entry.type)},
        {"count", entry.count},
        {"timestamp_ms", duration_cast<milliseconds>(entry.timestamp.time_since_epoch()).count()}
    };
}

} // namespace

ViewerZmqServer::ViewerZmqServer(ViewerApp* viewer, const Config& cfg)
    : AppZmqServer(cfg), viewer_(viewer) {}

nlohmann::json ViewerZmqServer::GetStatusJson() {
    if (!viewer_) return nullptr;
    const auto status = viewer_->GetStatus();
    return {
        {"frame_index", status.frame_index},
        {"is_suspended", status.is_suspended},
        {"camera", CameraToJson(status.camera)}
    };
}

nlohmann::json ViewerZmqServer::GetRecentLogsJson(size_t max_count) {
    nlohmann::json logs = nlohmann::json::array();
    if (!viewer_) return logs;
    for (const auto& entry : viewer_->GetLatestUniqueLogs(max_count)) {
        logs.push_back(GetConsoleLogJson(entry));
    }
    return logs;
}

const std::vector<AppZmqExportBinding>& ViewerZmqServer::GetExportBindings() const {
    return GetViewerFrameExportBindings();
}

const std::vector<AppZmqRDGNamedResourceMeta>& ViewerZmqServer::GetRDGNamedResources() {
    rdg_resource_cache_.clear();
    if (!viewer_) return rdg_resource_cache_;
    rdg_resource_cache_.reserve(viewer_->GetRDGNamedResourceCache().size());
    for (const auto& meta : viewer_->GetRDGNamedResourceCache()) {
        rdg_resource_cache_.push_back({
            meta.name, meta.is_buffer, meta.format, meta.width, meta.height, meta.depth, meta.size_bytes
        });
    }
    return rdg_resource_cache_;
}

std::vector<AppZmqExportedRenderResult> ViewerZmqServer::TakeExportedResults() {
    std::vector<AppZmqExportedRenderResult> results;
    if (!viewer_) return results;
    auto viewer_results = viewer_->GetAndClearExportedFrameResults();
    results.reserve(viewer_results.size());
    for (auto& res : viewer_results) {
        results.push_back({
            std::move(res.bytes), res.width, res.height, res.depth, res.format, std::move(res.name), res.is_buffer
        });
    }
    return results;
}

void ViewerZmqServer::SetSuspended(bool value) {
    if (viewer_) viewer_->SetSuspended(value);
}

void ViewerZmqServer::RequestOneFrameRendering() {
    if (viewer_) viewer_->one_frame_rendering_requested_ = true;
}

void ViewerZmqServer::AppendApplicationRpcHandlers(std::vector<RpcHandler>& table) {
    using nlohmann::json;
    auto no_viewer = [] { return RpcOutcome::Err("no_viewer", "no_viewer"); };

    table.push_back({
        "get_profiling",
        "Latest resolved RDG pass GPU time periods from the previous rendered frame.",
        "no params",
        [this, no_viewer](const json&) -> RpcOutcome {
            if (!viewer_) return no_viewer();
            json passes = json::array();
            double total_ms = 0.0;
            for (const auto& p : viewer_->GetLatestRDGTimePeriods()) {
                const double ms = static_cast<double>(p.duration) * 1000.0;
                total_ms += ms;
                passes.push_back({{"pass_name", p.pass_name}, {"class_names", p.class_names}, {"duration_ms", ms}});
            }
            return RpcOutcome::Ok({{"passes", std::move(passes)}, {"total_ms", total_ms}});
        }
    });
    table.push_back({
        "get_directional_light",
        "Get the scene directional light. direction is the light travel direction.",
        "no params",
        [this, no_viewer](const json&) -> RpcOutcome {
            if (!viewer_ || !viewer_->scene_) return no_viewer();
            return RpcOutcome::Ok({{"directional_light", DirectionalLightToJson(viewer_->scene_->directional_light_)}});
        }
    });
    table.push_back({
        "set_directional_light",
        "Set any subset of the directional light state. direction is the travel direction and is normalized on input.",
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
        "Atomically set any subset of the viewer camera. fov_y is in radians; direction and up are normalized.",
        "position?: [x,y,z]; direction?: [x,y,z]; up?: [x,y,z]; fov_y?: float; near_plane?: float; far_plane?: float",
        [this](const json& args) -> RpcOutcome {
            if (!viewer_ || !viewer_->view_) return RpcOutcome::Err("camera_not_ready", "camera not ready yet");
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
                const float f = it->get<float>();
                if (!(f > 0.001f && f < 3.13f)) return RpcOutcome::Err("invalid_param", "fov_y must be in (0, pi)");
                cam.fov_Y = f;
            }
            if (auto it = args.find("near_plane"); it != args.end()) {
                const float f = it->get<float>();
                if (!(f > 0.0f)) return RpcOutcome::Err("invalid_param", "near_plane must be > 0");
                cam.near_plane = f;
            }
            if (auto it = args.find("far_plane"); it != args.end()) {
                const float f = it->get<float>();
                if (!(f > 0.0f)) return RpcOutcome::Err("invalid_param", "far_plane must be > 0");
                cam.far_plane = f;
            }
            return RpcOutcome::Ok({{"camera", CameraToJson(cam)}});
        }
    });
    table.push_back({
        "load_gltf_abs_path", "Load a glTF/GLB model from an absolute path.", "path: string (absolute)",
        [this, no_viewer](const json& args) -> RpcOutcome {
            const auto path = args.value("path", std::string{});
            if (!viewer_) return no_viewer();
            if (path.empty()) return RpcOutcome::Err("missing_path", "missing_path");
            std::vector<uint32_t> indices;
            if (!viewer_->LoadGLTFAbsolute(std::filesystem::path(path), &indices)) {
                return RpcOutcome::Err("load_failed", "load_failed");
            }
            return RpcOutcome::Ok({{"renderable_indices", indices}});
        }
    });
    table.push_back({
        "load_ply_abs_path", "Unsupported: VolumePrimitives and GaussianRadianceField were removed.", "path: string",
        [](const json&) {
            return RpcOutcome::Err("unsupported", "unsupported: volume_primitives/gaussian_radiance_field removed");
        }
    });
    table.push_back({
        "remove_renderable_node", "Remove a renderable node by index.", "index: int",
        [this, no_viewer](const json& args) -> RpcOutcome {
            const uint32_t idx = args.value("index", UINT32_MAX);
            if (!viewer_) return no_viewer();
            if (idx == UINT32_MAX) return RpcOutcome::Err("missing_index", "missing_index");
            if (!viewer_->RemoveRenderableNodeByIndex(idx)) return RpcOutcome::Err("remove_failed", "remove_failed");
            return RpcOutcome::Ok();
        }
    });
    table.push_back({
        "load_scene_config", "Load a scene from inline JSON or an absolute file path.", "json: string; or path: string",
        [this, no_viewer](const json& args) -> RpcOutcome {
            if (!viewer_) return no_viewer();
            const auto scene_json = args.value("json", std::string{});
            const auto scene_path = args.value("path", std::string{});
            if (scene_json.empty() && scene_path.empty()) {
                return RpcOutcome::Err("missing_json_or_path", "missing_json_or_path");
            }
            bool ok = false;
            std::string error;
            if (!scene_path.empty()) {
                const std::filesystem::path path(scene_path);
                if (!path.is_absolute()) return RpcOutcome::Err("path_must_be_absolute", "path_must_be_absolute");
                ok = viewer_->LoadSceneFromConfigAbsolutePath(path, &error, true);
            } else {
                ok = viewer_->LoadSceneFromConfigJsonString(scene_json, &error, true);
            }
            if (!ok) return RpcOutcome::Err("load_scene_failed", error.empty() ? "load_scene_failed" : error);
            return RpcOutcome::Ok();
        }
    });
    table.push_back({
        "get_gigavoxel_lfc_stats", "Get independent raster / RT LFC selections and streaming diagnostics.", "no params",
        [this, no_viewer](const json&) -> RpcOutcome {
            if (!viewer_ || !viewer_->scene_) return no_viewer();
            json assets = json::array();
            const auto selection_to_json = [](const std::vector<GigaVoxelLFCNodeKey> & selection) {
                json result = json::array();
                for (const auto & key : selection) {
                    result.push_back({{"level", key.level}, {"x", key.base_leaf_coord.x},
                        {"y", key.base_leaf_coord.y}, {"z", key.base_leaf_coord.z}});
                }
                return result;
            };
            for (auto * renderable : viewer_->scene_->GetRenderables()) {
                const auto * instance = renderable ? renderable->As<GigaVoxelInstance>() : nullptr;
                const auto * gv = instance ? instance->GetGigaVoxel() : nullptr;
                if (!gv || gv->GetLFCStreamingStats().registered_nodes == 0) continue;
                const auto & stats = gv->GetLFCStreamingStats();
                const auto & cache = gv->GetHostCacheStats();
                assets.push_back({
                    {"registered_nodes", stats.registered_nodes}, {"host_nodes", stats.host_nodes},
                    {"uploading_nodes", stats.uploading_nodes}, {"resident_nodes", stats.resident_nodes},
                    {"raster_nodes", stats.raster_nodes}, {"rt_nodes", stats.rt_nodes},
                    {"raster_fallback_nodes", stats.raster_fallback_nodes},
                    {"rt_fallback_nodes", stats.rt_fallback_nodes}, {"pending_requests", stats.pending_requests},
                    {"payload_requests_emitted", stats.payload_requests_emitted},
                    {"host_bytes", stats.host_bytes}, {"resident_bytes", stats.resident_bytes},
                    {"pending_bytes", stats.pending_bytes}, {"rt_instances_revision", stats.rt_instances_revision},
                    {"host_cache", {
                        {"entry_count", cache.entry_count}, {"geometry_bytes", cache.geometry_bytes},
                        {"blas_bytes", cache.blas_bytes}, {"staging_bytes", cache.staging_bytes},
                        {"evictions", cache.evictions}, {"invalidations", cache.invalidations},
                        {"revision_invalidations", cache.revision_invalidations},
                        {"geometry_cache_hits", cache.geometry_cache_hits},
                        {"blas_downloads", cache.blas_downloads},
                        {"blas_downloaded_bytes", cache.blas_downloaded_bytes},
                        {"blas_restores", cache.blas_restores},
                        {"blas_restored_bytes", cache.blas_restored_bytes},
                        {"pending_downloads", cache.pending_downloads}
                    }},
                    {"raster_selection", selection_to_json(gv->GetLFCRasterSelection())},
                    {"rt_selection", selection_to_json(gv->GetLFCRTSelection())}
                });
            }
            return RpcOutcome::Ok({{"assets", std::move(assets)}});
        }
    });
    table.push_back({
        "evict_gigavoxel_lfc_host", "Drop one LFC host mesh to exercise parent fallback and request feedback.",
        "level: int; x: int; y: int; z: int",
        [this, no_viewer](const json& args) -> RpcOutcome {
            if (!viewer_ || !viewer_->scene_) return no_viewer();
            const GigaVoxelLFCNodeKey key {{args.value("x", 0), args.value("y", 0), args.value("z", 0)},
                static_cast<uint8_t>(args.value("level", 0))};
            uint32_t evicted = 0;
            for (auto * renderable : viewer_->scene_->GetRenderables()) {
                auto * instance = renderable ? renderable->As<GigaVoxelInstance>() : nullptr;
                auto * gv = instance ? instance->GetGigaVoxel() : nullptr;
                if (!gv || gv->GetLFCChunkId(key) == kInvalidGigaVoxelChunkId) continue;
                gv->EvictLFCHost(key);
                ++evicted;
            }
            return RpcOutcome::Ok({{"evicted", evicted}});
        }
    });
    table.push_back({
        "set_gigavoxel_lfc_budgets", "Set LFC host / device and unified host-cache budgets.",
        "host_bytes?: int; device_bytes?: int; cache_enabled?: bool; cache_bytes?: int; cache_staging_bytes?: int",
        [this, no_viewer](const json& args) -> RpcOutcome {
            if (!viewer_ || !viewer_->scene_) return no_viewer();
            uint32_t updated = 0;
            for (auto * renderable : viewer_->scene_->GetRenderables()) {
                auto * instance = renderable ? renderable->As<GigaVoxelInstance>() : nullptr;
                auto * gv = instance ? instance->GetGigaVoxel() : nullptr;
                if (!gv || gv->GetLFCStreamingStats().registered_nodes == 0) continue;
                auto config = gv->GetLFCStreamingConfig();
                if (args.contains("host_bytes")) config.host_budget_bytes = args["host_bytes"].get<size_t>();
                if (args.contains("device_bytes")) config.device_budget_bytes = args["device_bytes"].get<size_t>();
                gv->SetLFCStreamingConfig(config);
                auto cache_config = gv->GetHostCacheConfig();
                if (args.contains("cache_enabled")) cache_config.enabled = args["cache_enabled"].get<bool>();
                if (args.contains("cache_bytes")) cache_config.budget_bytes = args["cache_bytes"].get<size_t>();
                if (args.contains("cache_staging_bytes")) {
                    cache_config.staging_budget_bytes = args["cache_staging_bytes"].get<size_t>();
                }
                gv->SetHostCacheConfig(cache_config);
                ++updated;
            }
            return RpcOutcome::Ok({{"updated", updated}});
        }
    });
}

MI_NAMESPACE_END
