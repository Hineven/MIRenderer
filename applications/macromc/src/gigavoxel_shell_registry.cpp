/*
 * Created: 2026/06/18
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "gigavoxel_shell_registry.h"

#include "gigavoxel_bridge/gigavoxel_bridge.h"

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
        EncodeGigaVoxelChunkId(cmd.coord), cmd.subchunk_index, cmd.opaque,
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

void GigaVoxelShellRegistry::DumpDebugInfo() const {
    for (const auto& [shell, instance] : shells_) {
        if (!instance) continue;
        const auto* asset = instance->GetGigaVoxel();
        const auto& transform = instance->GetTransform();
        const mi::AABB local = instance->GetAABB();
        const mi::AABB world = local.IsValid() ? local.Transformed(transform) : mi::AABB::Empty();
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
               "  local_aabb=({:.3f}, {:.3f}, {:.3f})..({:.3f}, {:.3f}, {:.3f}) "
               "world_aabb=({:.3f}, {:.3f}, {:.3f})..({:.3f}, {:.3f}, {:.3f})",
               local.min.x, local.min.y, local.min.z, local.max.x, local.max.y, local.max.z,
               world.min.x, world.min.y, world.min.z, world.max.x, world.max.y, world.max.z);
    }
}

MACROMC_NAMESPACE_END
