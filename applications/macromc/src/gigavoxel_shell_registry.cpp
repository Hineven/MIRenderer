/*
 * Created: 2026/06/18
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "gigavoxel_shell_registry.h"

#include "gigavoxel_bridge/gigavoxel_bridge.h"

#include <algorithm>
#include <core/infra.h>
#include <utility>

#include "renderer/mi_scene.h"

MACROMC_NAMESPACE_BEGIN

GigaVoxelShellRegistry::GigaVoxelShellRegistry(mi::Scene * scene)
    : scene_(scene) {}

GigaVoxelShellRegistry::~GigaVoxelShellRegistry() {
    // Drop every shell's instance. Each instance delayed-frees via the render
    // thread's recycle queue and in turn releases its GigaVoxel asset.
    shells_.clear();
}

void GigaVoxelShellRegistry::HandleCommand(const CreateGigaVoxelShellCmd & cmd) {
    if (cmd.shell == kInvalidShellId) return;
    // Replace an existing shell first (release old instance, then create).
    shells_.erase(cmd.shell);
    shell_indices_.erase(cmd.shell);
    auto gv = mi::GigaVoxel::Create();
    if (!gv) return;
    gv->SetStreamingConfig(exact_streaming_);
    gv->SetLFCStreamingConfig(lfc_streaming_);
    gv->SetHostCacheConfig(host_cache_config_);
    // Assign a dense shell index (low 8 bits of instance customIndex).
    uint8_t idx;
    if (!shell_index_free_.empty()) {
        idx = shell_index_free_.back();
        shell_index_free_.pop_back();
    } else {
        idx = static_cast<uint8_t>(shell_indices_.size());
    }
    shell_indices_[cmd.shell] = idx;
    gv->SetShellIndex(idx);
    // Build the instance (owns the asset) and register it into the scene.
    auto instance = mi::GigaVoxelInstance::Create(scene_, gv);
    if (!instance) return;
    shells_[cmd.shell] = std::move(instance);
}

void GigaVoxelShellRegistry::HandleCommand(const DestroyGigaVoxelShellCmd & cmd) {
    shells_.erase(cmd.shell);
    auto it = shell_indices_.find(cmd.shell);
    if (it != shell_indices_.end()) {
        shell_index_free_.push_back(it->second);
        shell_indices_.erase(it);
    }
}

bool GigaVoxelShellRegistry::HandleCommand(UploadChunkMeshCmd & cmd, bool log_failure) {
    auto it = shells_.find(cmd.shell);
    if (it == shells_.end()) return true;
    auto chunk_id = EncodeGigaVoxelChunkId(cmd.coord);
    mi::GigaVoxelChunkCoord gv_coord{cmd.coord.x, cmd.coord.y, cmd.coord.z};
    const auto result = it->second->GetGigaVoxel()->UploadChunk_Async(
        chunk_id, gv_coord,
        cmd.subchunk_vertex_offsets,
        cmd.subchunk_index_offsets,
        cmd.subchunk_metadata,
        cmd.vertices,
        cmd.indices,
        cmd.triangle_materials,
        cmd.residency);
    if (result == mi::GigaVoxelUpdateResult::kSuccess) return true;

    if (log_failure) {
        MI_WARN("GigaVoxel upload failed: shell={} chunk=({}, {}, {}) result={}",
                (uint32_t)cmd.shell, cmd.coord.x, cmd.coord.y, cmd.coord.z, (int)result);
    }
    return result == mi::GigaVoxelUpdateResult::kInvalidArgument;
}

void GigaVoxelShellRegistry::HandleCommand(UpdateSubchunkMeshCmd & cmd) {
    auto it = shells_.find(cmd.shell);
    if (it == shells_.end()) return;
    const auto result = it->second->GetGigaVoxel()->UpdateSubchunk_Async(
        EncodeGigaVoxelChunkId(cmd.coord), cmd.subchunk_index, cmd.opaque, cmd.triangle_groups,
        std::move(cmd.vertices), std::move(cmd.indices),
        std::move(cmd.triangle_materials));
    if (result != mi::GigaVoxelUpdateResult::kSuccess) {
        MI_WARN("GigaVoxel subchunk update failed: shell={} chunk=({}, {}, {}) index={} result={}",
                (uint32_t)cmd.shell, cmd.coord.x, cmd.coord.y, cmd.coord.z,
                cmd.subchunk_index, (int)result);
    }
}

void GigaVoxelShellRegistry::HandleCommand(const DestroyChunkMeshCmd & cmd) {
    auto it = shells_.find(cmd.shell);
    if (it == shells_.end()) return;
    it->second->GetGigaVoxel()->RemoveChunk(EncodeGigaVoxelChunkId(cmd.coord));
}

void GigaVoxelShellRegistry::HandleCommand(const RegisterLFCNodeCmd & cmd) {
    auto it = shells_.find(cmd.shell);
    if (it == shells_.end()) return;
    if (!it->second->GetGigaVoxel()->RegisterLFCNode(cmd.key, cmd.desc)) {
        MI_WARN("Invalid LFC node registration: shell={} level={} coord=({}, {}, {})",
            static_cast<uint32_t>(cmd.shell), cmd.key.level, cmd.key.base_leaf_coord.x,
            cmd.key.base_leaf_coord.y, cmd.key.base_leaf_coord.z);
    }
}

void GigaVoxelShellRegistry::HandleCommand(const UploadLFCHostCmd & cmd) {
    auto it = shells_.find(cmd.shell);
    if (it == shells_.end()) return;
    auto * giga_voxel = it->second->GetGigaVoxel();
    const auto result = giga_voxel->UploadLFC_Async(cmd.key, cmd.desc, cmd.mesh);
    if (result != mi::GigaVoxelUpdateResult::kSuccess) {
        MI_WARN("LFC host upload failed: shell={} level={} coord=({}, {}, {}) result={} "
            "subchunks={} vertices={} indices={} materials={}",
            static_cast<uint32_t>(cmd.shell), cmd.key.level, cmd.key.base_leaf_coord.x,
            cmd.key.base_leaf_coord.y, cmd.key.base_leaf_coord.z, static_cast<int>(result),
            cmd.mesh.subchunk_metadata.size(), cmd.mesh.vertices.size(), cmd.mesh.indices.size(),
            cmd.mesh.triangle_materials.size());
    }
}

void GigaVoxelShellRegistry::ConsumeLFCRequests(std::vector<GigaVoxelLFCRequestEnvelope> & out) {
    for (auto & [shell, instance] : shells_) {
        if (!instance) continue;
        auto requests = instance->GetGigaVoxel()->ConsumeLFCRequests();
        out.reserve(out.size() + requests.size());
        for (auto & request : requests) out.push_back({shell, std::move(request)});
    }
}

GigaVoxelShellDebugStats GigaVoxelShellRegistry::GetDebugStats() const {
    GigaVoxelShellDebugStats total;
    for (const auto& [shell, instance] : shells_) {
        if (!instance) continue;
        const auto* asset = instance->GetGigaVoxel();
        if (!asset) continue;
        const auto& s = asset->GetStreamingStats();
        total.streaming.host_only_chunks += s.host_only_chunks;
        total.streaming.uploading_chunks += s.uploading_chunks;
        total.streaming.resident_chunks += s.resident_chunks;
        total.streaming.evicting_chunks += s.evicting_chunks;
        total.streaming.resident_vc_chunks += s.resident_vc_chunks;
        total.streaming.resident_tfc_chunks += s.resident_tfc_chunks;
        total.streaming.host_bytes += s.host_bytes;
        total.streaming.resident_bytes += s.resident_bytes;
        total.streaming.pending_bytes += s.pending_bytes;
        total.streaming.uploads_started += s.uploads_started;
        total.streaming.uploads_published += s.uploads_published;
        total.streaming.chunks_evicted += s.chunks_evicted;

        const auto& l = asset->GetLFCStreamingStats();
        total.lfc.registered_nodes += l.registered_nodes;
        total.lfc.host_nodes += l.host_nodes;
        total.lfc.uploading_nodes += l.uploading_nodes;
        total.lfc.resident_nodes += l.resident_nodes;
        total.lfc.empty_nodes += l.empty_nodes;
        total.lfc.ready_uploading_nodes += l.ready_uploading_nodes;
        total.lfc.stale_uploading_nodes += l.stale_uploading_nodes;
        total.lfc.required_uploading_nodes += l.required_uploading_nodes;
        total.lfc.raster_nodes += l.raster_nodes;
        total.lfc.rt_nodes += l.rt_nodes;
        total.lfc.raster_unresolved_nodes += l.raster_unresolved_nodes;
        total.lfc.rt_unresolved_nodes += l.rt_unresolved_nodes;
        total.lfc.pending_requests += l.pending_requests;
        total.lfc.payload_requests_emitted += l.payload_requests_emitted;
        total.lfc.host_bytes += l.host_bytes;
        total.lfc.resident_bytes += l.resident_bytes;
        total.lfc.pending_bytes += l.pending_bytes;
        total.lfc.rt_instances_revision = std::max(total.lfc.rt_instances_revision, l.rt_instances_revision);

        const auto & c = asset->GetHostCacheStats();
        total.host_cache.entry_count += c.entry_count;
        total.host_cache.geometry_bytes += c.geometry_bytes;
        total.host_cache.blas_bytes += c.blas_bytes;
        total.host_cache.staging_bytes += c.staging_bytes;
        total.host_cache.evictions += c.evictions;
        total.host_cache.invalidations += c.invalidations;
        total.host_cache.revision_invalidations += c.revision_invalidations;
        total.host_cache.geometry_cache_hits += c.geometry_cache_hits;
        total.host_cache.blas_downloads += c.blas_downloads;
        total.host_cache.blas_downloaded_bytes += c.blas_downloaded_bytes;
        total.host_cache.blas_restores += c.blas_restores;
        total.host_cache.blas_restored_bytes += c.blas_restored_bytes;
        total.host_cache.pending_downloads += c.pending_downloads;
    }
    return total;
}

void GigaVoxelShellRegistry::DumpDebugInfo() const {
    for (const auto& [shell, instance] : shells_) {
        if (!instance) continue;
        const auto* asset = instance->GetGigaVoxel();
        const auto& transform = instance->GetTransform();
        const mi::AABB local = instance->GetAABB();
        const mi::WorldAABB world = local.IsValid() ? instance->GetWorldAABB() : mi::WorldAABB::Empty();
        MI_LOG(mi::MIInfraLogType::kInfo,
               "MacroMC render shell={} chunks={} position=({:.3f}, {:.3f}, {:.3f}) "
               "rotation=({:.3f}, {:.3f}, {:.3f}) scale=({:.3f}, {:.3f}, {:.3f})",
               (uint32_t)shell, asset ? asset->GetChunkCount() : 0,
               transform.position.x, transform.position.y, transform.position.z,
               transform.rotation.x, transform.rotation.y, transform.rotation.z,
               transform.scale.x, transform.scale.y, transform.scale.z);
        MI_LOG(mi::MIInfraLogType::kInfo,
               "  streaming host_only={} uploading={} resident={} evicting={} vc={} tfc={} "
               "host_bytes={} resident_bytes={} pending_bytes={} uploads_started={} "
               "uploads_published={} chunks_evicted={} partition_groups={}",
               asset ? asset->GetStreamingStats().host_only_chunks : 0,
               asset ? asset->GetStreamingStats().uploading_chunks : 0,
               asset ? asset->GetStreamingStats().resident_chunks : 0,
               asset ? asset->GetStreamingStats().evicting_chunks : 0,
               asset ? asset->GetStreamingStats().resident_vc_chunks : 0,
               asset ? asset->GetStreamingStats().resident_tfc_chunks : 0,
               asset ? asset->GetStreamingStats().host_bytes : 0,
               asset ? asset->GetStreamingStats().resident_bytes : 0,
               asset ? asset->GetStreamingStats().pending_bytes : 0,
               asset ? asset->GetStreamingStats().uploads_started : 0,
               asset ? asset->GetStreamingStats().uploads_published : 0,
               asset ? asset->GetStreamingStats().chunks_evicted : 0,
               asset ? asset->GetTFCPartitionGroupCount() : 0);
        MI_LOG(mi::MIInfraLogType::kInfo,
               "  lfc registered={} host={} uploading={} resident={} raster={} rt={} "
               "unresolved_raster={} unresolved_rt={} requests={} rt_revision={}",
               asset ? asset->GetLFCStreamingStats().registered_nodes : 0,
               asset ? asset->GetLFCStreamingStats().host_nodes : 0,
               asset ? asset->GetLFCStreamingStats().uploading_nodes : 0,
               asset ? asset->GetLFCStreamingStats().resident_nodes : 0,
               asset ? asset->GetLFCStreamingStats().raster_nodes : 0,
               asset ? asset->GetLFCStreamingStats().rt_nodes : 0,
               asset ? asset->GetLFCStreamingStats().raster_unresolved_nodes : 0,
               asset ? asset->GetLFCStreamingStats().rt_unresolved_nodes : 0,
               asset ? asset->GetLFCStreamingStats().pending_requests : 0,
               asset ? asset->GetLFCStreamingStats().rt_instances_revision : 0);
        MI_LOG(mi::MIInfraLogType::kInfo,
               "  local_aabb=({:.3f}, {:.3f}, {:.3f})..({:.3f}, {:.3f}, {:.3f}) "
               "world_aabb=({:.3f}, {:.3f}, {:.3f})..({:.3f}, {:.3f}, {:.3f})",
               local.min.x, local.min.y, local.min.z, local.max.x, local.max.y, local.max.z,
               world.min.x, world.min.y, world.min.z, world.max.x, world.max.y, world.max.z);
    }
}

MACROMC_NAMESPACE_END
