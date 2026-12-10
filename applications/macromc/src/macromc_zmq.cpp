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

nlohmann::json DVec3ToJson(const glm::dvec3& value) {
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

bool ParseDVec3(const nlohmann::json& value, glm::dvec3& out) {
    if (!value.is_array() || value.size() != 3) return false;
    try {
        out = glm::dvec3(value[0].get<double>(), value[1].get<double>(), value[2].get<double>());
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
    // Averaged frame timing of the render thread, in milliseconds.
    const RenderFrameTiming timing = app_->render_ctx_->GetFrameTiming();
    return {
        {"frame_index", app_->render_frame_count_.load(std::memory_order_relaxed)},
        {"is_suspended", app_->render_suspended_.load(std::memory_order_relaxed)},
        {"frame_ms", timing.frame * 1000.0},
        // Work of the render thread per frame, up to the frame-overlap wait.
        {"render_thread_ms", timing.work * 1000.0},
        // Frame-overlap waits for the RHI thread and for the GPU.
        {"rhi_wait_ms", timing.submit_wait * 1000.0},
        {"gpu_wait_ms", timing.gpu_wait * 1000.0},
        // GPU time from the first to the last timestamp of the frame's graph.
        {"gpu_ms", timing.gpu * 1000.0},
        {"camera", {
            {"position", DVec3ToJson(snapshot.position)},
            {"direction", DVec3ToJson(snapshot.forward)},
            {"up", DVec3ToJson(snapshot.up)},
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
        // The frame after the temporal anti-aliasing and the composition of the liquid layer.
        {"frame_radiance", "frame_radiance", nullptr, PixelFormatType::kUnknown, false},
        {"color", "tonemapped_color", "radiance", PixelFormatType::kB8G8R8A8_SRGB, true},
        {"overlay", "overlay", nullptr, PixelFormatType::kUnknown, false},
        {"depth", "depth", nullptr, PixelFormatType::kUnknown, false},
        // The liquid layer and the textures it is shaded and composited with.
        {"liquid_depth", "liquid_depth", nullptr, PixelFormatType::kUnknown, false},
        {"liquid_motion_vector", "liquid_motion_vector", nullptr, PixelFormatType::kUnknown, false},
        {"liquid_layer", "liquid_layer", nullptr, PixelFormatType::kUnknown, false},
        {"liquid_normal", "liquid_normal", nullptr, PixelFormatType::kUnknown, false},
        {"liquid_shading_normal", "liquid_shading_normal", nullptr, PixelFormatType::kUnknown, false},
        {"liquid_reflection_raw", "liquid_reflection_raw", nullptr, PixelFormatType::kUnknown, false},
        {"liquid_reflection_ray_info", "liquid_reflection_ray_info", nullptr, PixelFormatType::kUnknown, false},
        {"liquid_reflection", "liquid_reflection", nullptr, PixelFormatType::kUnknown, false},
        {"liquid_shaded", "liquid_shaded", nullptr, PixelFormatType::kUnknown, false},
        {"liquid_radiance", "liquid_radiance", nullptr, PixelFormatType::kUnknown, false},
        {"translucent_under", "translucent_under", nullptr, PixelFormatType::kUnknown, false},
        {"translucent_front", "translucent_front", nullptr, PixelFormatType::kUnknown, false},
        {"transmittance", "transmittance", nullptr, PixelFormatType::kUnknown, false},
        {"visibility", "visibility", nullptr, PixelFormatType::kUnknown, false},
        {"normal", "normal", nullptr, PixelFormatType::kUnknown, false},
        {"geometry_normal", "geometry_normal", nullptr, PixelFormatType::kUnknown, false},
        {"albedo", "albedo", nullptr, PixelFormatType::kUnknown, false},
        {"diffuse_direct", "diffuse_direct", nullptr, PixelFormatType::kUnknown, false},
        {"sun_shadow_visibility", "sun_shadow_visibility", nullptr, PixelFormatType::kUnknown, false},
        {"sun_direct", "sun_direct", nullptr, PixelFormatType::kUnknown, false},
        {"denoised_sun_direct", "denoised_sun_direct", nullptr, PixelFormatType::kUnknown, false},
        {"sun_shadow_reference_visibility", "sun_shadow_reference_visibility", nullptr, PixelFormatType::kUnknown, false},
        {"sun_direct_reference", "sun_direct_reference", nullptr, PixelFormatType::kUnknown, false},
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
        "get_frame_history", "Get raw per-frame timing samples, without exponential averaging.", "no params",
        [this](const json&) -> RpcOutcome {
            if (!app_->render_ctx_) return RpcOutcome::Err("renderer_not_ready", "renderer_not_ready");
            json samples = json::array();
            for (const auto& sample : app_->render_ctx_->GetFrameHistory()) {
                const auto& cpu = sample.renderer_cpu;
                samples.push_back({{"index", sample.index}, {"frame_ms", sample.frame_ms},
                    {"work_ms", sample.work_ms}, {"rhi_wait_ms", sample.rhi_wait_ms},
                    {"gpu_wait_ms", sample.gpu_wait_ms}, {"gpu_ms", sample.gpu_ms},
                    {"command_drain_ms", sample.command_drain_ms},
                    {"render_callback_ms", sample.render_callback_ms},
                    {"renderer_cpu", {
                        {"renderer_total_ms", cpu.renderer_total_ms},
                        {"renderable_update_ms", cpu.renderable_update_ms},
                        {"giga_voxel_chunk_streaming_ms", cpu.giga_voxel_chunk_streaming_ms},
                        {"giga_voxel_chunk_stats_ms", cpu.giga_voxel_chunk_stats_ms},
                        {"giga_voxel_lfc_streaming_ms", cpu.giga_voxel_lfc_streaming_ms},
                        {"giga_voxel_lfc_cut_update_ms", cpu.giga_voxel_lfc_cut_update_ms},
                        {"giga_voxel_lfc_cut_visits", cpu.giga_voxel_lfc_cut_visits},
                        {"giga_voxel_lfc_merge_candidates", cpu.giga_voxel_lfc_merge_candidates},
                        {"giga_voxel_lfc_split_transactions", cpu.giga_voxel_lfc_split_transactions},
                        {"giga_voxel_lfc_merge_transactions", cpu.giga_voxel_lfc_merge_transactions},
                        {"giga_voxel_lfc_forced_split_transactions", cpu.giga_voxel_lfc_forced_split_transactions},
                        {"giga_voxel_lfc_forced_merge_transactions", cpu.giga_voxel_lfc_forced_merge_transactions},
                        {"giga_voxel_lfc_visibility_ms", cpu.giga_voxel_lfc_visibility_ms},
                        {"giga_voxel_lfc_upload_ms", cpu.giga_voxel_lfc_upload_ms},
                        {"giga_voxel_blas_build_ms", cpu.giga_voxel_blas_build_ms},
                        {"giga_voxel_blas_size_query_ms", cpu.giga_voxel_blas_size_query_ms},
                        {"giga_voxel_blas_resource_create_ms", cpu.giga_voxel_blas_resource_create_ms},
                        {"giga_voxel_blas_as_create_ms", cpu.giga_voxel_blas_as_create_ms},
                        {"giga_voxel_blas_scratch_create_ms", cpu.giga_voxel_blas_scratch_create_ms},
                        {"giga_voxel_blas_command_record_ms", cpu.giga_voxel_blas_command_record_ms},
                        {"giga_voxel_blas_build_count", cpu.giga_voxel_blas_build_count},
                        {"giga_voxel_blas_cache_ms", cpu.giga_voxel_blas_cache_ms},
                        {"giga_voxel_blas_download_count", cpu.giga_voxel_blas_download_count},
                        {"giga_voxel_blas_restore_count", cpu.giga_voxel_blas_restore_count},
                        {"giga_voxel_blas_download_bytes", cpu.giga_voxel_blas_download_bytes},
                        {"giga_voxel_blas_restore_bytes", cpu.giga_voxel_blas_restore_bytes},
                        {"giga_voxel_visible_aabb_ms", cpu.giga_voxel_visible_aabb_ms},
                        {"rt_instance_sync_ms", cpu.rt_instance_sync_ms},
                        {"ptlas_write_ms", cpu.ptlas_write_ms},
                        {"ptlas_write_instance_count", cpu.ptlas_write_instance_count},
                        {"ptlas_update_instance_count", cpu.ptlas_update_instance_count},
                        {"ptlas_dirty_partition_count", cpu.ptlas_dirty_partition_count},
                        {"ptlas_full_rebuild_count", cpu.ptlas_full_rebuild_count},
                        {"ptlas_full_rewrite_count", cpu.ptlas_full_rewrite_count},
                        {"rt_instance_reused_slot_count", cpu.rt_instance_reused_slot_count},
                        {"draw_registry_sync_ms", cpu.draw_registry_sync_ms},
                        {"draw_transform_upload_ms", cpu.draw_transform_upload_ms},
                        {"graph_compile_ms", cpu.graph_compile_ms},
                        {"graph_execute_ms", cpu.graph_execute_ms}
                    }}});
            }
            return RpcOutcome::Ok({{"samples", std::move(samples)}});
        }
    });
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
            // Published on the next tick, so this reply carries the previous snapshot.
            if (app_->lfc_service_) app_->lfc_service_->RequestNodeDebugInfo();
            json assets = json::array();
            const auto selection_to_json = [this](const mi::GigaVoxel * gv,
                const std::vector<mi::GigaVoxelLFCNodeKey> & selection) {
                json result = json::array();
                for (const auto & key : selection) {
                    json node = {{"level", key.level}, {"x", key.base_leaf_coord.x},
                        {"y", key.base_leaf_coord.y}, {"z", key.base_leaf_coord.z}};
                    if (app_->lfc_service_) {
                        const auto generation = app_->lfc_service_->GetNodeDebugInfo(
                            {{key.base_leaf_coord.x, key.base_leaf_coord.y, key.base_leaf_coord.z}, key.level});
                        if (generation) {
                            node["generation_active"] = generation->active;
                            node["generation_has_data"] = generation->has_data;
                            node["generation_final_pending"] = generation->final_pending;
                            node["generation_published"] = generation->published;
                            node["generation_mesh_dirty"] = generation->mesh_dirty;
                            node["generation_task_running"] = generation->task_running;
                            node["generation_retiring"] = generation->retiring;
                            node["generation_queued"] = generation->queued;
                            node["generation_mesh_pins"] = generation->mesh_pins;
                            node["generation_wants_mesh"] = generation->wants_mesh;
                            node["generation_masks_ready"] = generation->masks_ready;
                            node["generation_in_dirty"] = generation->in_dirty;
                            node["generation_deferred"] = generation->deferred;
                            node["generation_stamps"] = json::array({generation->data_stamp,
                                generation->uploaded_data_stamp, generation->mesh_data_stamp});
                            if (generation->has_data) {
                                node["generation_source_kind"] = static_cast<uint8_t>(generation->source_kind);
                                node["generation_source_revision"] = generation->source_revision;
                            }
                        }
                    }
                    const auto info = gv->GetChunkDebugInfo(gv->GetLFCChunkId(key));
                    node["registered"] = info.valid;
                    if (info.valid) {
                        node["host_valid"] = info.host_valid;
                        node["device_valid"] = info.device_valid;
                        node["device_empty"] = info.device_empty;
                        node["residency_required"] = info.residency_required;
                        node["stream_state"] = static_cast<uint32_t>(info.stream_state);
                        node["host_revision"] = info.host_revision;
                        node["device_revision"] = info.device_revision;
                    }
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
                const auto & cache = gv->GetHostCacheStats();
                assets.push_back({
                    {"registered_nodes", stats.registered_nodes}, {"host_nodes", stats.host_nodes},
                    {"uploading_nodes", stats.uploading_nodes}, {"resident_nodes", stats.resident_nodes},
                    {"evictable_nodes", stats.evictable_nodes}, {"device_evictions", stats.device_evictions},
                    {"empty_nodes", stats.empty_nodes}, {"ready_uploading_nodes", stats.ready_uploading_nodes},
                    {"stale_uploading_nodes", stats.stale_uploading_nodes},
                    {"required_uploading_nodes", stats.required_uploading_nodes},
                    {"raster_nodes", stats.raster_nodes}, {"rt_nodes", stats.rt_nodes},
                    {"raster_unresolved_nodes", stats.raster_unresolved_nodes},
                    {"rt_unresolved_nodes", stats.rt_unresolved_nodes}, {"pending_requests", stats.pending_requests},
                    {"payload_requests_emitted", stats.payload_requests_emitted},
                    {"raster_cut_nodes", stats.raster_cut_nodes},
                    {"raster_occlusion_queries", stats.raster_occlusion_queries},
                    {"raster_occluded_nodes", stats.raster_occluded_nodes},
                    {"raster_occlusion_unknown_nodes", stats.raster_occlusion_unknown_nodes},
                    {"raster_depth_frame_index", stats.raster_depth_frame_index},
                    {"raster_depth_frame_age", stats.raster_depth_frame_age},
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
                    {"registered_by_level", stats.registered_by_level},
                    {"resident_by_level", stats.resident_by_level},
                    {"raster_by_level", stats.raster_by_level}, {"rt_by_level", stats.rt_by_level},
                    {"raster_unresolved_by_level", stats.raster_unresolved_by_level},
                    {"rt_unresolved_by_level", stats.rt_unresolved_by_level},
                    {"raster_visible", selection_to_json(gv, gv->GetLFCRasterVisible())},
                    {"rt_visible", selection_to_json(gv, gv->GetLFCRTVisible())},
                    {"raster_cut", selection_to_json(gv, gv->GetLFCRasterCut())},
                    {"rt_cut", selection_to_json(gv, gv->GetLFCRTCut())},
                    {"raster_unresolved", selection_to_json(gv, gv->GetLFCRasterUnresolved())},
                    {"rt_unresolved", selection_to_json(gv, gv->GetLFCRTUnresolved())}
                });
            }
            return RpcOutcome::Ok({{"assets", std::move(assets)}});
        }
    });
    table.push_back({
        "set_gigavoxel_lfc_budgets", "Set LFC host and device budgets for streaming validation.",
        "host_bytes?: int; device_bytes?: int; max_cut_visits?: int; max_device_evictions?: int",
        [this](const json & args) -> RpcOutcome {
            if (!app_->scene_) return RpcOutcome::Err("scene_not_ready", "scene_not_ready");
            uint32_t updated = 0;
            for (auto * renderable : app_->scene_->GetRenderables()) {
                auto * instance = renderable ? renderable->As<mi::GigaVoxelInstance>() : nullptr;
                auto * gv = instance ? instance->GetGigaVoxel() : nullptr;
                if (!gv) continue;
                auto config = gv->GetLFCStreamingConfig();
                if (args.contains("host_bytes")) config.host_budget_bytes = args["host_bytes"].get<size_t>();
                if (args.contains("device_bytes")) config.device_budget_bytes = args["device_bytes"].get<size_t>();
                // Cut nodes each ring visits a frame; every visit also maintains the node.
                if (args.contains("max_cut_visits")) {
                    config.max_cut_visits_per_frame = args["max_cut_visits"].get<uint32_t>();
                }
                if (args.contains("max_device_evictions")) {
                    config.max_device_evictions_per_frame = args["max_device_evictions"].get<uint32_t>();
                }
                gv->SetLFCStreamingConfig(config);
                ++updated;
            }
            return RpcOutcome::Ok({{"updated", updated}});
        }
    });
    table.push_back({
        "set_gigavoxel_host_cache_config", "Configure the per-asset geometry and serialized BLAS host cache.",
        "enabled?: bool; budget_bytes?: int; staging_budget_bytes?: int; "
        "max_download_bytes_per_frame?: int; max_restore_bytes_per_frame?: int",
        [this](const json & args) -> RpcOutcome {
            if (!app_->scene_) return RpcOutcome::Err("scene_not_ready", "scene_not_ready");
            uint32_t updated = 0;
            for (auto * renderable : app_->scene_->GetRenderables()) {
                auto * instance = renderable ? renderable->As<mi::GigaVoxelInstance>() : nullptr;
                auto * gv = instance ? instance->GetGigaVoxel() : nullptr;
                if (!gv) continue;
                auto config = gv->GetHostCacheConfig();
                if (args.contains("enabled")) config.enabled = args["enabled"].get<bool>();
                if (args.contains("budget_bytes")) config.budget_bytes = args["budget_bytes"].get<size_t>();
                if (args.contains("staging_budget_bytes")) {
                    config.staging_budget_bytes = args["staging_budget_bytes"].get<size_t>();
                }
                if (args.contains("max_download_bytes_per_frame")) {
                    config.max_download_bytes_per_frame = args["max_download_bytes_per_frame"].get<size_t>();
                }
                if (args.contains("max_restore_bytes_per_frame")) {
                    config.max_restore_bytes_per_frame = args["max_restore_bytes_per_frame"].get<size_t>();
                }
                gv->SetHostCacheConfig(config);
                ++updated;
            }
            return RpcOutcome::Ok({{"updated", updated}});
        }
    });
    table.push_back({
        "get_streaming_stats",
        "Get the gameplay and render streaming snapshots. stream_age_ms counts from the first "
        "streaming tick after the macro terrain was published.",
        "no params",
        [this](const json&) -> RpcOutcome {
            MacroMCApp::GameplayDebugSnapshot g;
            {
                std::lock_guard lock(app_->gameplay_debug_mutex_);
                g = app_->gameplay_debug_snapshot_;
            }
            json gameplay = {
                {"tick_index", g.tick_index}, {"stream_age_ms", g.stream_age_ms},
                {"time_absolute_days", g.time_absolute_days}, {"time_hours", g.time_hours},
                {"time_scale", g.time_scale}, {"effective_time_scale", g.effective_time_scale},
                {"day_length_seconds", g.day_length_seconds},
                {"time_paused", g.time_paused}, {"time_auto", g.time_auto},
                {"sun_elevation_degrees", g.sun_elevation_degrees},
                {"moon_elevation_degrees", g.moon_elevation_degrees},
                {"moon_illumination", g.moon_illumination}, {"moon_active", g.moon_active},
                {"direct_light_intensity", g.direct_light_intensity},
                {"shadow_strength", g.shadow_strength},
                {"chunks_ready_total", g.chunks_ready_total},
                {"registry_entries", g.registry_entries}, {"envelope", g.envelope},
                {"pending_unloads", g.pending_unloads}, {"dirty", g.dirty},
                {"mesh_requests", g.mesh_requests}, {"meshes_in_flight", g.meshes_in_flight},
                {"pending_uploads", g.pending_uploads}, {"pending_removals", g.pending_removals},
                {"lfc_cached", g.lfc_cached}, {"lfc_jobs", g.lfc_jobs},
                {"lfc_queue", g.lfc_queue}, {"lfc_deferred", g.lfc_deferred},
                {"lfc_chunks_generated", g.lfc_chunks_generated},
                {"lfc_pending_commands", g.lfc_pending_commands},
                {"lfc_exact_hits", g.lfc_exact_hits}, {"lfc_exact_misses", g.lfc_exact_misses},
                {"lfc_lod_hits", g.lfc_lod_hits}, {"lfc_generated_nodes", g.lfc_generated_nodes},
                {"physics_chunks", g.physics_chunks}, {"physics_bodies", g.physics_bodies},
                {"physics_pending", g.physics_pending}, {"physics_unoptimized", g.physics_unoptimized},
                {"physics_slowest_chunk_us", g.physics_slowest_chunk_us},
                {"physics_slowest_shape_us", g.physics_slowest_shape_us},
                {"block_edits_applied", g.block_edits_applied}, {"block_edits_rejected", g.block_edits_rejected},
                {"block_edit_commits", g.block_edit_commits},
                {"last_block_edit_tick", g.last_block_edit_tick}, {"last_block_edit", g.last_block_edit},
                {"last_block_edit_reject", g.last_block_edit_reject},
                {"held_block", g.held_block},
                {"chunk_snapshots_published", g.chunk_snapshots_published},
                {"chunk_snapshots_pending", g.chunk_snapshots_pending},
                {"chunk_snapshots_total", g.chunk_snapshots_total}
            };
            json render = nullptr;
            if (app_->render_ctx_) {
                const auto snapshot = app_->render_ctx_->GetDebugSnapshot();
                const auto & s = snapshot.shells.streaming;
                const auto & l = snapshot.shells.lfc;
                const auto & c = snapshot.shells.host_cache;
                render = {
                    {"deferred_uploads", snapshot.deferred_chunk_uploads},
                    {"auto_exposure_valid", snapshot.auto_exposure.valid},
                    {"exposure_current", snapshot.auto_exposure.current_exposure},
                    {"exposure_target", snapshot.auto_exposure.target_exposure},
                    {"exposure_metered_luminance", snapshot.auto_exposure.metered_luminance},
                    {"exposure_histogram_frame", snapshot.auto_exposure.last_histogram_frame},
                    {"view_delta_time_seconds", snapshot.auto_exposure.delta_time_seconds},
                    {"vc_opaque_draws", snapshot.giga_voxel_opaque_draws},
                    {"vc_masked_draws", snapshot.giga_voxel_masked_draws},
                    {"host_only_chunks", s.host_only_chunks}, {"uploading_chunks", s.uploading_chunks},
                    {"resident_chunks", s.resident_chunks}, {"evicting_chunks", s.evicting_chunks},
                    {"resident_vc_chunks", s.resident_vc_chunks}, {"resident_tfc_chunks", s.resident_tfc_chunks},
                    {"uploads_started", s.uploads_started}, {"uploads_published", s.uploads_published},
                    {"chunks_evicted", s.chunks_evicted},
                    {"host_bytes", s.host_bytes}, {"resident_bytes", s.resident_bytes},
                    {"pending_bytes", s.pending_bytes},
                    {"lfc_registered_nodes", l.registered_nodes}, {"lfc_host_nodes", l.host_nodes},
                    {"lfc_uploading_nodes", l.uploading_nodes}, {"lfc_resident_nodes", l.resident_nodes},
                    {"lfc_raster_nodes", l.raster_nodes}, {"lfc_rt_nodes", l.rt_nodes},
                    {"lfc_raster_unresolved_nodes", l.raster_unresolved_nodes},
                    {"lfc_rt_unresolved_nodes", l.rt_unresolved_nodes},
                    {"lfc_pending_requests", l.pending_requests},
                    {"lfc_payload_requests_emitted", l.payload_requests_emitted},
                    {"cache_entries", c.entry_count}, {"cache_geometry_bytes", c.geometry_bytes},
                    {"cache_blas_bytes", c.blas_bytes}, {"cache_staging_bytes", c.staging_bytes},
                    {"cache_evictions", c.evictions}, {"cache_invalidations", c.invalidations},
                    {"cache_revision_invalidations", c.revision_invalidations},
                    {"cache_geometry_hits", c.geometry_cache_hits},
                    {"cache_blas_downloads", c.blas_downloads},
                    {"cache_blas_downloaded_bytes", c.blas_downloaded_bytes},
                    {"cache_blas_restores", c.blas_restores},
                    {"cache_blas_restored_bytes", c.blas_restored_bytes},
                    {"cache_pending_downloads", c.pending_downloads}
                };
            }
            return RpcOutcome::Ok({{"gameplay", std::move(gameplay)}, {"render", std::move(render)}});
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
            glm::dvec3 value;
            if (auto it = args.find("position"); it != args.end()) {
                if (!ParseDVec3(*it, value)) return RpcOutcome::Err("invalid_param", "position must be [x,y,z]");
                position = value;
            }
            if (auto it = args.find("direction"); it != args.end()) {
                if (!ParseDVec3(*it, value)) return RpcOutcome::Err("invalid_param", "direction must be [x,y,z]");
                const double length = glm::length(value);
                if (length <= 1e-6) return RpcOutcome::Err("invalid_param", "direction length is too small");
                value /= length;
                yaw = static_cast<float>(std::atan2(value.x, -value.z));
                pitch = static_cast<float>(std::asin(std::clamp(value.y, -1.0, 1.0)));
            }
            if (auto it = args.find("up"); it != args.end()) {
                if (!ParseDVec3(*it, value) || glm::length(value - glm::dvec3(0.0, 1.0, 0.0)) > 1e-4) {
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
