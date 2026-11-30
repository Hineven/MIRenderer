/*
 * Created: 2026/11/23
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <renderer/mi_giga_voxel.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <unordered_set>

#include <renderer/mi_async_streamer.h>
#include <renderer/mi_cvar.h>
#include <renderer/mi_renderer_view.h>
#include <rhi/rhi.h>
#include <rhi/rhi_as.h>

MI_NAMESPACE_BEGIN

namespace {

using LFCKeySet = std::unordered_set<GigaVoxelLFCNodeKey, GigaVoxelLFCNodeKeyHash>;

static CVar<bool> CVar_GigaVoxelLFCRasterOcclusion(
    "r.gigavoxel.lfc.raster_occlusion",
    "Use the N-2 HiZ/LowZ snapshot to stop refining fully occluded raster LFC parents.",
    true
);

class RasterDepthBoundsOcclusionQuery final : public GigaVoxelLFCOcclusionQuery {
public:
    RasterDepthBoundsOcclusionQuery(
        const RendererView::RasterDepthBoundsSnapshot & snapshot, const glm::dmat4x3 & local_to_world)
        : local_to_world_(local_to_world) {
        depth_.pyramid = snapshot.pyramid;
        depth_.dimensions = snapshot.dimensions;
        depth_.world_to_ndc_reversed_z = snapshot.world_to_ndc_reversed_z;
    }

    bool IsFullyOccluded(const AABB & local_aabb) const override {
        ++query_count;
        const bool occluded = IsGigaVoxelLFCAABBFullyOccluded(
            WorldAABB(local_aabb).Transformed(local_to_world_), depth_);
        if (occluded) ++occluded_count;
        else ++unknown_count;
        return occluded;
    }

    mutable uint32_t query_count = 0;
    mutable uint32_t occluded_count = 0;
    mutable uint32_t unknown_count = 0;

private:
    GigaVoxelLFCDepthBoundsView depth_ {};
    glm::dmat4x3 local_to_world_ {};
};

struct ChunkCoordHash {
    size_t operator () (GigaVoxelChunkCoord coord) const {
        size_t hash = std::hash<int32_t> {}(coord.x);
        hash ^= std::hash<int32_t> {}(coord.y) + 0x9E3779B9u + (hash << 6) + (hash >> 2);
        hash ^= std::hash<int32_t> {}(coord.z) + 0x9E3779B9u + (hash << 6) + (hash >> 2);
        return hash;
    }
};

bool Contains(const std::vector<GigaVoxelLFCNodeKey> & keys, GigaVoxelLFCNodeKey key) {
    return std::find(keys.begin(), keys.end(), key) != keys.end();
}

// Frames between two looks at the known empty nodes; see SweepLFCEmptyNodes.
constexpr uint32_t kLFCEmptySweepInterval = 64;

bool KeyLess(const GigaVoxelLFCNodeKey & a, const GigaVoxelLFCNodeKey & b) {
    if (a.level != b.level) return a.level > b.level;
    if (a.base_leaf_coord.y != b.base_leaf_coord.y) return a.base_leaf_coord.y < b.base_leaf_coord.y;
    if (a.base_leaf_coord.z != b.base_leaf_coord.z) return a.base_leaf_coord.z < b.base_leaf_coord.z;
    return a.base_leaf_coord.x < b.base_leaf_coord.x;
}

bool ValidNodeKey(GigaVoxelLFCNodeKey key) {
    if (key.level > kGigaVoxelLFCMaxLevel) return false;
    const int32_t scale = static_cast<int32_t>(GetGigaVoxelLFCLevelScale(key.level));
    if (key.base_leaf_coord.x % scale != 0 || key.base_leaf_coord.z % scale != 0) return false;
    if (key.level < kGigaVoxelLFCFullHeightLevel) {
        if (key.base_leaf_coord.y % scale != 0) return false;
    } else if (key.base_leaf_coord.y != 0) {
        return false;
    }
    return true;
}

size_t GetLFCPayloadBudgetBytes(size_t source_bytes, size_t blas_bytes, bool ray_traced) {
    const size_t reserved_blas = blas_bytes ? blas_bytes : (ray_traced ? source_bytes : 0);
    return source_bytes > SIZE_MAX - reserved_blas ? SIZE_MAX : source_bytes + reserved_blas;
}

bool ValidHostMesh(const GigaVoxelHostMesh & mesh) {
    const size_t count = mesh.subchunk_metadata.size();
    if (count != mesh.subchunk_vertex_offsets.size() || count != mesh.subchunk_index_offsets.size()
        || count > GIGA_VOXEL_MAX_SUBCHUNKS_PER_CHUNK || mesh.indices.size() % 3 != 0
        || mesh.triangle_materials.size() != mesh.indices.size() / 3
        || mesh.vertices.empty() != mesh.indices.empty()
        || mesh.vertices.size() > UINT32_MAX || mesh.indices.size() > UINT32_MAX) {
        return false;
    }
    if (mesh.vertices.empty()) return count == 0 && mesh.triangle_materials.empty();
    if (count == 0) return false;
    for (size_t i = 0; i < count; ++i) {
        const uint32_t v_begin = mesh.subchunk_vertex_offsets[i];
        const uint32_t i_begin = mesh.subchunk_index_offsets[i];
        const uint32_t v_end = i + 1 < count ? mesh.subchunk_vertex_offsets[i + 1]
            : static_cast<uint32_t>(mesh.vertices.size());
        const uint32_t i_end = i + 1 < count ? mesh.subchunk_index_offsets[i + 1]
            : static_cast<uint32_t>(mesh.indices.size());
        if (v_begin > v_end || v_end > mesh.vertices.size()
            || i_begin > i_end || i_end > mesh.indices.size()
            || i_begin % 3 != 0 || (i_end - i_begin) % 3 != 0
            || mesh.subchunk_metadata[i].subchunk_index >= GIGA_VOXEL_MAX_SUBCHUNKS_PER_CHUNK) {
            return false;
        }
#ifndef NDEBUG
        for (uint32_t index = i_begin; index < i_end; ++index) {
            mi_assert(mesh.indices[index] < v_end - v_begin,
                "GigaVoxel LFC subchunk-local index is out of range.");
        }
#endif
    }
    return true;
}

} // namespace

GigaVoxelChunkId GigaVoxel::AllocateLFCChunkId() {
    std::vector<uint32_t> collided_slots;
    GigaVoxelChunkId result = kInvalidGigaVoxelChunkId;
    while (result == kInvalidGigaVoxelChunkId) {
        const uint32_t slot = lfc_chunk_id_slots_.AllocateSlot();
        const GigaVoxelChunkId id = kLFCChunkIdTag | slot;
        if (!chunk_records_.contains(id) && !lfc_id_to_key_.contains(id)) {
            result = id;
        } else {
            // Preserve the caller-owned 64-bit VC/TFC id space. Collisions are
            // checked in constant time and their slots return to the allocator.
            collided_slots.push_back(slot);
        }
    }
    for (const uint32_t slot : collided_slots) lfc_chunk_id_slots_.FreeSlot(slot);
    return result;
}

void GigaVoxel::FreeLFCChunkId(GigaVoxelChunkId id) {
    mi_assert((id & kLFCChunkIdTag) != 0, "Attempting to free a non-LFC chunk id.");
    lfc_chunk_id_slots_.FreeSlot(static_cast<uint32_t>(id & ~kLFCChunkIdTag));
}

bool GigaVoxel::RegisterLFCNode(GigaVoxelLFCNodeKey key, const GigaVoxelLFCNodeDesc & desc) {
    if (!ValidNodeKey(key)) return false;
    // Only the geometric children of this level may be marked; this rejects both
    // a non-zero mask on an L0 leaf and Y-bit children above the full-height level.
    if ((desc.child_mask & ~GetGigaVoxelLFCFullChildMask(key.level)) != 0) return false;

    const bool empty = !desc.non_empty;
    LFCNodeRecord * existing = FindLFCNodeByKey(key);
    const bool inserted = existing == nullptr;
    const bool was_empty = existing && !existing->desc.non_empty;
    auto [node, emplaced] = EmplaceLFCNode(key, empty);
    if (emplaced) {
        node.id = AllocateLFCChunkId();
        node.stream.coord = key.base_leaf_coord;
        node.stream.target_representation = GigaVoxelChunkRepresentation::kLFC;
        lfc_id_to_key_[node.id] = key;
    }
    if (!inserted && desc.source_revision < node.desc.source_revision) return true;
    const bool became_empty = !inserted && node.desc.non_empty && !desc.non_empty;
    const bool became_nonempty = !inserted && !node.desc.non_empty && desc.non_empty;
    node.desc = desc;
    if (became_empty || became_nonempty) RetireLFCHost(node);
    // Content that appears or vanishes moves the node to the other table. The
    // reference does not survive the move.
    if (was_empty != empty) {
        if (empty) CancelLFCNodeRequest(node, key);
        MoveLFCNode(key, empty);
    }
    if (!empty) RefreshEmptyChildMask(*FindLFCNodeByKey(key), key);
    RefreshParentEmptyChildMask(key);
    ++lfc_streaming_version_;
    return true;
}

GigaVoxelUpdateResult GigaVoxel::UploadLFC_Async(
    GigaVoxelLFCNodeKey key, const GigaVoxelHostMesh & mesh) {
    auto * found = FindLFCNodeByKey(key);
    if (!found || !ValidHostMesh(mesh)) return GigaVoxelUpdateResult::kInvalidArgument;
    auto & node = *found;
    auto & stream = node.stream;
    const uint64_t host_revision = stream.host.revision + 1;
    stream.host = mesh;
    stream.host.revision = host_revision;
    stream.host.local_aabb = AABB::Empty();
    for (const auto & vertex : mesh.vertices) stream.host.local_aabb.Encapsulate(vertex.position);
    ++stream.generation;
    stream.residency_required = !mesh.IsEmpty();
    stream.stream_state = stream.pending ? GigaVoxelDeviceStreamState::kUploading
        : node.current_mesh_valid ? GigaVoxelDeviceStreamState::kResident : GigaVoxelDeviceStreamState::kHostOnly;
    node.host_mesh_valid = true;
    node.host_source_revision = node.desc.source_revision;
    if (mesh.IsEmpty()) {
        // The empty version publishes immediately. Any older upload is stale and
        // must not replace it when its asynchronous request completes.
        stream.pending = {};
        stream.upload = {};
        node.pending_source_revision = 0;
        RetireDevicePayload(node.id, stream);
        node.current_mesh_valid = true;
        node.current_mesh_empty = true;
        node.current_mesh_revision = host_revision;
        node.current_source_revision = node.host_source_revision;
        stream.stream_state = GigaVoxelDeviceStreamState::kResident;
        stream.residency_required = false;
    }
    ++lfc_streaming_version_;
    return GigaVoxelUpdateResult::kSuccess;
}

GigaVoxelUpdateResult GigaVoxel::UploadLFC_Async(
    GigaVoxelLFCNodeKey key, const GigaVoxelLFCNodeDesc & desc, const GigaVoxelHostMesh & mesh) {
    const auto * existing = FindLFCNodeByKey(key);
    if (existing && desc.source_revision < existing->desc.source_revision) {
        MI_WARN("UploadLFC_Async: stale source revision for LFC node ({}, {}, {}, {}).", key.level, key.base_leaf_coord.x, key.base_leaf_coord.y, key.base_leaf_coord.z);
        return GigaVoxelUpdateResult::kSuccess;
    }
    if (!ValidHostMesh(mesh)) {
        MI_WARN("UploadLFC_Async: invalid host mesh for LFC node ({}, {}, {}, {}).", key.level, key.base_leaf_coord.x, key.base_leaf_coord.y, key.base_leaf_coord.z);
        return GigaVoxelUpdateResult::kInvalidArgument;
    }
    if (!RegisterLFCNode(key, desc)) {
        MI_WARN("UploadLFC_Async: failed to register LFC node ({}, {}, {}, {}).", key.level, key.base_leaf_coord.x, key.base_leaf_coord.y, key.base_leaf_coord.z);
        return GigaVoxelUpdateResult::kInvalidArgument;
    }
    return UploadLFC_Async(key, mesh);
}

void GigaVoxel::RetireLFCHost(LFCNodeRecord & node) {
    ++node.stream.generation;
    const uint64_t host_revision = node.stream.host.revision;
    node.stream.host = {};
    // Host eviction releases bytes, not the node's version history. Reusing a
    // revision after re-upload would make later replacements look already current.
    node.stream.host.revision = host_revision;
    node.stream.pending = {};
    node.stream.upload = {};
    node.stream.residency_required = false;
    node.host_mesh_valid = false;
    node.host_source_revision = 0;
    node.pending_source_revision = 0;
    if (node.current_mesh_valid) {
        RetireDevicePayload(node.id, node.stream);
    }
    node.stream.stream_state = GigaVoxelDeviceStreamState::kHostOnly;
}

void GigaVoxel::RemoveLFCNode(GigaVoxelLFCNodeKey key) {
    auto * found = FindLFCNodeByKey(key);
    if (!found) return;
    const bool empty = !found->desc.non_empty;
    auto & node = *found;
    ++node.stream.generation;
    node.stream.pending = {};
    node.stream.upload = {};
    RetireDevicePayload(node.id, node.stream);
    FreeLFCChunkId(node.id);
    lfc_id_to_key_.erase(node.id);
    EraseLFCNode(key, empty);
    RefreshParentEmptyChildMask(key);
    lfc_unregistered_requests_.erase(key);
    lfc_request_outbox_[key] = GigaVoxelLFCRequest{key};
    const bool rt_changed = Contains(lfc_rt_selection_, key);
    std::erase(lfc_raster_selection_, key);
    std::erase(lfc_rt_selection_, key);
    if (rt_changed) ++lfc_rt_instances_revision_;
    ++lfc_streaming_version_;
}

void GigaVoxel::EvictLFCHost(GigaVoxelLFCNodeKey key) {
    if (auto * node = FindLFCNodeByKey(key)) {
        RetireLFCHost(*node);
        ++lfc_streaming_version_;
    }
}

GigaVoxelChunkId GigaVoxel::GetLFCChunkId(GigaVoxelLFCNodeKey key) const {
    const auto * node = FindLFCNodeByKey(key);
    return node ? node->id : kInvalidGigaVoxelChunkId;
}

void GigaVoxel::ClearLFCNodes() {
    // Exact chunks may reappear when the suppression coverage is cleared.
    for (const auto & [id, record] : chunk_records_) {
        MarkRasterDrawDirty(id);
        MarkRTInstanceDirty(id);
    }
    const auto retire = [this](const LFCTable & nodes) {
        for (const auto & [key, node] : nodes) {
            const_cast<LFCNodeRecord &>(node).stream.generation = node.stream.generation + 1;
            auto & stream = const_cast<LFCNodeRecord &>(node).stream;
            stream.pending = {};
            stream.upload = {};
            RetireDevicePayload(node.id, stream);
            FreeLFCChunkId(node.id);
            lfc_request_outbox_[key] = GigaVoxelLFCRequest{key};
        }
    };
    retire(lfc_nodes_);
    retire(lfc_empty_nodes_);
    lfc_nodes_.clear();
    lfc_node_positions_.clear();
    lfc_empty_nodes_.clear();
    lfc_empty_positions_.clear();
    lfc_empty_by_level_.fill(0);
    lfc_id_to_key_.clear();
    lfc_unregistered_requests_.clear();
    lfc_payload_pending_ = 0;
    lfc_raster_target_selection_.clear();
    lfc_rt_target_selection_.clear();
    lfc_target_lists_partial_ = false;
    lfc_raster_selection_.clear();
    lfc_rt_selection_.clear();
    lfc_raster_suppressed_exact_.clear();
    lfc_rt_suppressed_exact_.clear();
    lfc_raster_unresolved_.clear();
    lfc_rt_unresolved_.clear();
    lfc_stats_ = {};
    ++lfc_rt_instances_revision_;
    ++lfc_streaming_version_;
}

std::vector<GigaVoxelLFCRequest> GigaVoxel::ConsumeLFCRequests() {
    std::vector<GigaVoxelLFCRequest> result;
    result.reserve(lfc_request_outbox_.size());
    for (const auto & [key, request] : lfc_request_outbox_) result.push_back(request);
    std::sort(result.begin(), result.end(), [](const auto & a, const auto & b) {
        if (a.priority != b.priority) return a.priority > b.priority;
        if (a.key.level != b.key.level) return a.key.level > b.key.level;
        if (a.key.base_leaf_coord.y != b.key.base_leaf_coord.y)
            return a.key.base_leaf_coord.y < b.key.base_leaf_coord.y;
        if (a.key.base_leaf_coord.z != b.key.base_leaf_coord.z)
            return a.key.base_leaf_coord.z < b.key.base_leaf_coord.z;
        return a.key.base_leaf_coord.x < b.key.base_leaf_coord.x;
    });
    lfc_request_outbox_.clear();
    return result;
}

std::vector<GigaVoxelChunkId> GigaVoxel::GetLFCDeviceWorkingChunkSet() const {
    std::vector<GigaVoxelChunkId> result;
    const auto collect = [&](const LFCTable & nodes) {
        for (const auto & [key, node] : nodes) {
            if (node.host_mesh_valid || node.current_mesh_valid || node.stream.pending
                || node.stream.stream_state == GigaVoxelDeviceStreamState::kEvicting
                || chunk_blas_dirty_.contains(node.id)) {
                result.push_back(node.id);
            }
        }
    };
    result.reserve(lfc_nodes_.size() + lfc_empty_nodes_.size());
    collect(lfc_nodes_);
    collect(lfc_empty_nodes_);
    return result;
}

bool GigaVoxel::HasPendingLFCStreaming() const {
    for (const auto & [key, node] : lfc_nodes_) {
        const auto & stream = node.stream;
        if (stream.pending) return true;
        if (stream.residency_required && node.host_mesh_valid
            && (!node.current_mesh_valid || node.current_mesh_revision != stream.host.revision)) return true;
    }
    return false;
}

void GigaVoxel::UpdateLFCStats() {
    lfc_stats_.registered_nodes = static_cast<uint32_t>(lfc_nodes_.size() + lfc_empty_nodes_.size());
    // The known empty children of the refined nodes are leaves of the raster
    // ideal cut too; the list of it is completed only on request.
    size_t known_empty_targets = 0;
    lfc_stats_.host_nodes = lfc_stats_.uploading_nodes = lfc_stats_.resident_nodes = 0;
    lfc_stats_.empty_nodes = 0;
    lfc_stats_.ready_uploading_nodes = lfc_stats_.stale_uploading_nodes = 0;
    lfc_stats_.required_uploading_nodes = 0;
    lfc_stats_.raster_nodes = static_cast<uint32_t>(lfc_raster_selection_.size());
    lfc_stats_.rt_nodes = static_cast<uint32_t>(lfc_rt_selection_.size());
    lfc_stats_.raster_target_nodes = static_cast<uint32_t>(lfc_raster_target_selection_.size()
        + known_empty_targets);
    lfc_stats_.raster_fallback_nodes = lfc_stats_.rt_fallback_nodes = 0;
    lfc_stats_.raster_occlusion_queries = lfc_stats_.raster_occluded_nodes = 0;
    lfc_stats_.raster_occlusion_unknown_nodes = 0;
    lfc_stats_.raster_depth_frame_index = UINT64_MAX;
    lfc_stats_.raster_depth_frame_age = UINT64_MAX;
    lfc_stats_.pending_requests = lfc_payload_pending_;
    lfc_stats_.host_bytes = lfc_stats_.resident_bytes = lfc_stats_.pending_bytes = 0;
    lfc_stats_.registered_by_level = lfc_empty_by_level_;
    lfc_stats_.resident_by_level.fill(0);
    lfc_stats_.raster_by_level.fill(0);
    lfc_stats_.rt_by_level.fill(0);
    lfc_stats_.raster_unresolved_by_level.fill(0);
    lfc_stats_.rt_unresolved_by_level.fill(0);
    for (const auto & [key, node] : lfc_nodes_) {
        ++lfc_stats_.registered_by_level[key.level];
        known_empty_targets += node.refined_raster ? std::popcount(node.empty_child_mask) : 0;
        const auto & stream = node.stream;
        if (node.host_mesh_valid) {
            ++lfc_stats_.host_nodes;
            lfc_stats_.host_bytes += stream.host.GetSourceBytes();
        }
        if (stream.pending) {
            ++lfc_stats_.uploading_nodes;
            lfc_stats_.pending_bytes += stream.pending->source_bytes;
            if (stream.upload && stream.upload->IsReady()) ++lfc_stats_.ready_uploading_nodes;
            if (stream.pending_generation != stream.generation || !stream.residency_required)
                ++lfc_stats_.stale_uploading_nodes;
            if (stream.residency_required) ++lfc_stats_.required_uploading_nodes;
        }
        if (node.current_mesh_valid) {
            ++lfc_stats_.resident_nodes;
            ++lfc_stats_.resident_by_level[key.level];
            if (node.current_mesh_empty) ++lfc_stats_.empty_nodes;
        }
        if (stream.current) {
            lfc_stats_.resident_bytes += stream.current->source_bytes;
            if (stream.current->blas) lfc_stats_.resident_bytes += stream.current->blas->GetSize();
        }
    }
    for (const auto & key : lfc_raster_selection_) ++lfc_stats_.raster_by_level[key.level];
    for (const auto & key : lfc_rt_selection_) ++lfc_stats_.rt_by_level[key.level];
    for (const auto & key : lfc_raster_unresolved_) ++lfc_stats_.raster_unresolved_by_level[key.level];
    for (const auto & key : lfc_rt_unresolved_) ++lfc_stats_.rt_unresolved_by_level[key.level];
    lfc_stats_.rt_instances_revision = lfc_rt_instances_revision_;
}

// =============================================================================
// The streaming tick
// =============================================================================
// The tick resolves the raster and the RT coverage and then updates every node
// in one pass. All state is addressed by position in the resolver arrays, so
// a tick over N nodes costs a small number of passes over N and no hash lookup
// per node. The request state that a tick compares against lives in the node
// records.
void GigaVoxel::TickLFCStreaming(RendererView * view, const Transform & instance_transform) {
    if (!view || lfc_nodes_.empty()) {
        lfc_resolver_.ResetTargets();
        for (const auto & [id, record] : chunk_records_) {
            if (lfc_rt_suppressed_exact_.contains({record.coord, 0})) MarkRTInstanceDirty(id);
        }
        for (const auto & [key, node] : lfc_nodes_) {
            if (node.rt_visible) MarkRTInstanceDirty(node.id);
        }
        const bool rt_changed = !lfc_rt_selection_.empty() || !lfc_rt_suppressed_exact_.empty();
        if (!view) {
            // Without a view there is no coverage. The per-node state goes
            // with it, so the next tick compares against empty request state.
            for (auto & [key, node] : lfc_nodes_) {
                node.raster_visible = node.rt_visible = false;
                node.in_raster_target = node.in_rt_target = false;
                node.request_listed = node.request_payload_pending = false;
            }
        }
        lfc_raster_target_selection_.clear();
        lfc_rt_target_selection_.clear();
        lfc_raster_selection_.clear();
        lfc_rt_selection_.clear();
        lfc_raster_suppressed_exact_.clear();
        lfc_rt_suppressed_exact_.clear();
        lfc_raster_unresolved_.clear();
        lfc_rt_unresolved_.clear();
        lfc_unregistered_requests_.clear();
        lfc_payload_pending_ = 0;
        if (rt_changed) ++lfc_rt_instances_revision_;
        UpdateLFCStats();
        return;
    }
    const uint64_t frame = RHI::Get().GetFrameIndex();
    if (lfc_last_streaming_tick_frame_ == frame) return;
    lfc_last_streaming_tick_frame_ = frame;
    ++lfc_tick_serial_;

    // Nothing that the result depends on has changed since the last tick:
    // the same view, no node or exact chunk update, no finished transfer and
    // no candidate left to start. The selections, the residency and the
    // requests of that tick stand.
    const bool instance_unchanged = lfc_last_occlusion_transform_valid_
        && lfc_last_occlusion_transform_.position == instance_transform.position
        && lfc_last_occlusion_transform_.rotation == instance_transform.rotation
        && lfc_last_occlusion_transform_.scale == instance_transform.scale;
    const bool occlusion_enabled = CVar_GigaVoxelLFCRasterOcclusion.Get();
    const bool view_changed = !instance_unchanged || !(lfc_last_camera_ == view->camera_)
        || lfc_last_film_size_ != glm::uvec2(view->film_width_, view->film_height_)
        || lfc_last_occlusion_enabled_ != occlusion_enabled;
    bool transfer_finished = false;
    for (const auto & transfer : lfc_transfers_) {
        if (transfer.request->IsReady()) {
            transfer_finished = true;
            break;
        }
    }
    // The registrations are looked at every so often. A sweep runs at least
    // once per registration grace period, so a node that is needed keeps its
    // registration and a grace of zero still removes at once.
    const uint32_t sweep_interval = std::min(kLFCEmptySweepInterval,
        std::max(1u, lfc_config_.registration_grace_frames + 1));
    if (!view_changed && !transfer_finished && !lfc_streaming_retry_
        && lfc_streaming_version_ == lfc_streaming_version_seen_
        && lfc_plan_input_revision_ == lfc_plan_input_revision_seen_
        && instances_revision_ == lfc_instances_revision_seen_) {
        if (frame % sweep_interval == 0) {
            SweepLFCRegistrations(lfc_last_local_position_, lfc_last_raster_split_distances_,
                                  lfc_last_rt_split_distances_, frame, sweep_interval);
        }
        return;
    }

    const glm::dmat4x3 to_local = instance_transform.GetToLocalTransformMatrix();
    GigaVoxelLFCView local_view {};
    local_view.position = to_local * glm::dvec4(view->camera_.position, 1.0);
    local_view.forward = glm::vec3(glm::normalize(
        to_local * glm::dvec4(glm::dvec3(view->camera_.direction), 0.0)));
    local_view.up = glm::vec3(glm::normalize(
        to_local * glm::dvec4(glm::dvec3(view->camera_.up), 0.0)));
    local_view.tan_half_fov_y = static_cast<float>(std::tan(view->camera_.fov_Y * 0.5));
    local_view.aspect_ratio = view->film_height_ ? float(view->film_width_) / float(view->film_height_) : 1.0f;
    local_view.near_plane = static_cast<float>(view->camera_.near_plane);
    local_view.far_plane = static_cast<float>(view->camera_.far_plane);
    local_view.enable_frustum = true;
    lfc_last_occlusion_transform_ = instance_transform;
    lfc_last_occlusion_transform_valid_ = true;

    auto raster_split_distances = lfc_config_.raster_split_distances;
    auto rt_split_distances = lfc_config_.rt_split_distances;
    const float focal_pixels = local_view.tan_half_fov_y > 0.0f
        ? float(view->film_height_) / (2.0f * local_view.tan_half_fov_y) : 0.0f;
    const auto apply_screen_size = [&](auto & distances, float node_screen_size) {
        if (node_screen_size <= 0.0f || focal_pixels <= 0.0f) return;
        for (uint8_t level = 0; level <= kGigaVoxelLFCMaxLevel; ++level) {
            const float horizontal_width = GetGigaVoxelLFCNodeExtent(level).x;
            distances[level] = std::max(distances[level],
                horizontal_width * focal_pixels / node_screen_size);
        }
    };
    apply_screen_size(raster_split_distances, lfc_config_.raster_node_screen_size);
    apply_screen_size(rt_split_distances, lfc_config_.rt_node_screen_size);

    // ---- The resolver array ----
    const auto prepare_start = std::chrono::steady_clock::now();
    // The LFC nodes keep their persistent order. Exact leaves without an L0
    // registration are appended, so every position addresses both domains.
    const size_t node_count = lfc_nodes_.size();
    auto & resolver = lfc_resolver_;
    auto & nodes = lfc_resolver_nodes_;
    auto & node_flags = lfc_tick_node_flags_;
    const bool input_changed = lfc_streaming_version_ != lfc_streaming_version_seen_
        || lfc_plan_input_revision_ != lfc_plan_input_revision_seen_ || nodes.empty();
    if (input_changed) {
        nodes.clear();
        node_flags.clear();
        lfc_tick_exact_leaves_.clear();
        const size_t capacity = node_count + chunk_handles_.size();
        nodes.reserve(capacity);
        node_flags.reserve(capacity);
        for (auto & entry : lfc_nodes_) {
            const auto & key = entry.first;
            auto & node = entry.second;
            auto & stream = node.stream;
            const auto box = GetGigaVoxelLFCNodeLocalAABB(key);
            const bool raster_ready = node.current_mesh_valid
                && node.current_source_revision >= node.desc.source_revision;
            const bool rt_ready = raster_ready
                && (node.current_mesh_empty || (stream.current && stream.current->blas));
            uint32_t flags = raster_ready ? kGigaVoxelLFCNodeRasterReady : 0;
            if (rt_ready) flags |= kGigaVoxelLFCNodeRTReady;
            node_flags.push_back(flags);
            nodes.push_back({key, box, node.desc.child_mask, node.desc.non_empty,
                false, false, false, !node.current_mesh_empty, node.empty_child_mask,
                stream.distance_to_camera});
        }
        // Only exact leaves outside the persistent tree need a temporary position
        // map. Registered L0 leaves already have a position in lfc_node_positions_.
        std::unordered_map<GigaVoxelChunkCoord, uint32_t, ChunkCoordHash> leaf_position;
        leaf_position.reserve(chunk_handles_.size());
        for (const auto & [id, record] : chunk_records_) {
            if (!record.current) continue;
            const GigaVoxelLFCNodeKey leaf_key {record.coord, 0};
            uint32_t exact = kGigaVoxelLFCNodeRasterExact;
            if (record.current->blas) exact |= kGigaVoxelLFCNodeRTExact;
            uint32_t position;
            if (const auto leaf = lfc_node_positions_.find(leaf_key); leaf != lfc_node_positions_.end()) {
                position = leaf->second;
            } else if (const auto appended = leaf_position.find(record.coord); appended != leaf_position.end()) {
                position = appended->second;
            } else {
                const auto box = GetGigaVoxelLFCNodeLocalAABB(leaf_key);
                position = static_cast<uint32_t>(nodes.size());
                leaf_position.emplace(record.coord, position);
                node_flags.push_back(0);
                // A leaf that stands for exact chunks over an L0 node without a registration.
                nodes.push_back({leaf_key, box, 0, true, false});
            }
            if ((node_flags[position] & kGigaVoxelLFCNodeRasterExact) == 0) {
                lfc_tick_exact_leaves_.push_back(position);
            }
            node_flags[position] |= exact;
        }

        resolver.SetNodes(nodes, node_flags);
        lfc_plan_input_revision_seen_ = lfc_plan_input_revision_;
    }

    view->cpu_profile_.giga_voxel_lfc_prepare_ms += std::chrono::duration<float, std::milli>(
        std::chrono::steady_clock::now() - prepare_start).count();

    // ---- Resolve ----
    const auto resolve_start = std::chrono::steady_clock::now();
    const auto & depth_snapshot = view->raster_depth_bounds_snapshot_;
    RasterDepthBoundsOcclusionQuery occlusion_query(
        depth_snapshot, instance_transform.GetToWorldTransformMatrix());
    const glm::uvec2 expected_depth_dimensions {
        (view->film_width_ + 3) / 4, (view->film_height_ + 3) / 4
    };
    const bool occlusion_usable = occlusion_enabled && !force_lfc_residency_
        && depth_snapshot.valid && frame >= 2 && depth_snapshot.frame_index == frame - 2
        && depth_snapshot.dimensions == expected_depth_dimensions
        && depth_snapshot.camera == view->camera_ && instance_unchanged;
    // Raster Target and Published coverage share the frustum and occlusion
    // query. RT coverage uses neither: its cut depends on camera distance and
    // readiness, not on the direction in which the camera happens to look.
    const auto resolve = [&](bool rt,
                             const std::array<float, kGigaVoxelLFCMaxLevel + 1> & split_distances,
                             float hysteresis, bool with_occlusion, bool with_frustum,
                             GigaVoxelLFCResolveOutput & out) {
        local_view.enable_frustum = true;
        local_view.occlusion_query = with_occlusion && occlusion_usable ? &occlusion_query : nullptr;
        resolver.Resolve(rt, split_distances, hysteresis, local_view, with_frustum);
        view->cpu_profile_.giga_voxel_lfc_target_ms += resolver.target_ms;
        view->cpu_profile_.giga_voxel_lfc_published_ms += resolver.published_ms;
        view->cpu_profile_.giga_voxel_lfc_emit_ms += resolver.emit_ms;
        view->cpu_profile_.giga_voxel_lfc_target_visits += resolver.target_visits;
        view->cpu_profile_.giga_voxel_lfc_published_visits += resolver.published_visits;
        view->cpu_profile_.giga_voxel_lfc_emitted_nodes += resolver.emitted_nodes;
        local_view.occlusion_query = nullptr;
        std::swap(resolver.output, out);
    };
    resolve(false, raster_split_distances,
            lfc_config_.raster_hysteresis, true, true, lfc_raster_resolve_);
    resolve(true, rt_split_distances,
            lfc_config_.rt_hysteresis, false, false, lfc_rt_resolve_);
    view->cpu_profile_.giga_voxel_lfc_resolve_ms += std::chrono::duration<float, std::milli>(
        std::chrono::steady_clock::now() - resolve_start).count();
    const auto & raster = lfc_raster_resolve_;
    const auto & rt = lfc_rt_resolve_;

    // ---- Marks by position ----
    const auto node_pass_start = std::chrono::steady_clock::now();
    for (auto & flags : node_flags) flags &= ~kLFCTickOutputMask;
    const auto require = [&](const std::vector<uint32_t> & positions, uint32_t flag) {
        for (const uint32_t position : positions) node_flags[position] |= kLFCTickRequired | flag;
    };
    require(raster.target, kLFCTickRasterTarget);
    require(rt.target, kLFCTickRTTarget);
    require(raster.selected, kLFCTickRasterFallback);
    require(raster.unresolved_positions, kLFCTickRasterFallback);
    require(raster.retained, kLFCTickRasterFallback);
    require(rt.selected, kLFCTickRTFallback);
    require(rt.unresolved_positions, kLFCTickRTFallback);
    require(rt.retained, kLFCTickRTFallback);
    for (const uint32_t position : raster.dependencies) node_flags[position] |= kLFCTickRequired;
    for (const uint32_t position : rt.dependencies) node_flags[position] |= kLFCTickRequired;
    for (const uint32_t position : raster.selected) node_flags[position] |= kLFCTickRasterSelected;
    for (const uint32_t position : rt.selected) node_flags[position] |= kLFCTickRTSelected;
    for (const uint32_t position : raster.refined) node_flags[position] |= kLFCTickRasterRefined;
    for (const uint32_t position : rt.refined) node_flags[position] |= kLFCTickRTRefined;

    // ---- The published coverage ----
    lfc_raster_selection_.clear();
    lfc_raster_selection_.reserve(raster.selected.size());
    for (const uint32_t position : raster.selected) {
        lfc_raster_selection_.push_back(nodes[position].key);
    }
    std::sort(lfc_raster_selection_.begin(), lfc_raster_selection_.end(), KeyLess);
    lfc_tick_keys_.clear();
    lfc_tick_keys_.reserve(rt.selected.size());
    for (const uint32_t position : rt.selected) lfc_tick_keys_.push_back(nodes[position].key);
    std::sort(lfc_tick_keys_.begin(), lfc_tick_keys_.end(), KeyLess);
    LFCKeySet raster_suppressed;
    for (const uint32_t position : raster.suppressed_external) {
        raster_suppressed.insert(nodes[position].key);
    }
    LFCKeySet rt_suppressed;
    for (const uint32_t position : rt.suppressed_external) {
        rt_suppressed.insert(nodes[position].key);
    }
    if (lfc_rt_selection_ != lfc_tick_keys_ || lfc_rt_suppressed_exact_ != rt_suppressed) {
        ++lfc_rt_instances_revision_;
    }
    lfc_rt_selection_.swap(lfc_tick_keys_);
    if (lfc_raster_suppressed_exact_ != raster_suppressed) {
        // Exact chunk ids are caller-defined, so translate changed coverage through
        // their registered coordinates instead of assuming a packed id encoding.
        for (const auto & [id, record] : chunk_records_) {
            const GigaVoxelLFCNodeKey key {record.coord, 0};
            if (lfc_raster_suppressed_exact_.contains(key) != raster_suppressed.contains(key)) {
                MarkRasterDrawDirty(id);
            }
        }
    }
    if (lfc_rt_suppressed_exact_ != rt_suppressed) {
        for (const auto & [id, record] : chunk_records_) {
            const GigaVoxelLFCNodeKey key {record.coord, 0};
            if (lfc_rt_suppressed_exact_.contains(key) != rt_suppressed.contains(key)) {
                MarkRTInstanceDirty(id);
            }
        }
    }
    lfc_raster_suppressed_exact_ = std::move(raster_suppressed);
    lfc_rt_suppressed_exact_ = std::move(rt_suppressed);
    lfc_raster_unresolved_ = raster.unresolved;
    std::sort(lfc_raster_unresolved_.begin(), lfc_raster_unresolved_.end(), KeyLess);
    lfc_rt_unresolved_ = rt.unresolved;
    std::sort(lfc_rt_unresolved_.begin(), lfc_rt_unresolved_.end(), KeyLess);
    // The ideal cut, in visit order.
    const auto keep_target = [](const GigaVoxelLFCResolveOutput & out,
                                const std::vector<GigaVoxelLFCResolverNode> & nodes,
                                std::vector<GigaVoxelLFCNodeKey> & keys) {
        keys.clear();
        keys.reserve(out.target.size() + out.target_unregistered.size());
        for (const uint32_t position : out.target) keys.push_back(nodes[position].key);
        keys.insert(keys.end(), out.target_unregistered.begin(), out.target_unregistered.end());
    };
    keep_target(raster, nodes, lfc_raster_target_selection_);
    keep_target(rt, nodes, lfc_rt_target_selection_);
    // The known empty leaves are appended when a reader asks for the lists.
    lfc_target_lists_partial_ = true;

    // ---- One pass over the nodes with content ----
    uint32_t published = 0;
    uint32_t payload_pending = 0;
    size_t device_bytes = 0;
    size_t host_bytes = 0;
    lfc_tick_candidates_.clear();
    lfc_transfers_.clear();
    for (size_t position = 0; position < node_count; ++position) {
        auto & [key, node] = lfc_nodes_[position];
        auto & stream = node.stream;
        const auto box = GetGigaVoxelLFCNodeLocalAABB(key);
        const glm::dvec3 delta = glm::max(glm::max(glm::dvec3(box.min) - local_view.position,
            local_view.position - glm::dvec3(box.max)), glm::dvec3(0.0));
        stream.distance_to_camera = static_cast<float>(glm::length(delta));
        const uint32_t flags = node_flags[position];
        const bool required = (flags & kLFCTickRequired) != 0;
        const bool raster_target = (flags & kLFCTickRasterTarget) != 0;
        const bool rt_target = (flags & kLFCTickRTTarget) != 0;
        const bool raster_fallback = (flags & kLFCTickRasterFallback) != 0;
        const bool rt_fallback = (flags & kLFCTickRTFallback) != 0;
        node.in_raster_target = raster_target;
        node.in_rt_target = rt_target;
        node.refined_raster = (flags & kLFCTickRasterRefined) != 0;
        node.refined_rt = (flags & kLFCTickRTRefined) != 0;
        node.required = required;
        // The selections are final from here on: retiring or publishing a
        // mesh below asks whether the node is traced.
        const bool next_raster_visible = (flags & kLFCTickRasterSelected) != 0;
        if (node.raster_visible != next_raster_visible) MarkRasterDrawDirty(node.id);
        node.raster_visible = next_raster_visible;
        const bool next_rt_visible = (flags & kLFCTickRTSelected) != 0;
        if (node.rt_visible != next_rt_visible) MarkRTInstanceDirty(node.id);
        node.rt_visible = next_rt_visible;

        // Residency. A mesh within the retention distance stays resident.
        if (node.last_required_frame == 0 || required) node.last_required_frame = frame;
        const float keep_distance = std::max(raster_split_distances[key.level],
            rt_split_distances[key.level]) + lfc_config_.residency_margin;
        const bool retained = (node.current_mesh_valid || stream.pending)
            && stream.distance_to_camera <= keep_distance;
        stream.residency_required = force_lfc_residency_ ? node.host_mesh_valid
            : required || retained;
        if (node.current_mesh_valid && !stream.residency_required) {
            ++stream.generation;
            RetireDevicePayload(node.id, stream);
        }

        // A finished upload publishes, up to the per-frame limit. A stale one
        // is dropped.
        if (stream.pending && stream.upload && stream.upload->IsReady()) {
            if (stream.pending_generation != stream.generation || !stream.residency_required) {
                stream.pending = {};
                stream.upload = {};
                stream.stream_state = node.current_mesh_valid ? GigaVoxelDeviceStreamState::kResident
                    : GigaVoxelDeviceStreamState::kHostOnly;
            } else if (published < lfc_config_.max_blas_builds_per_frame) {
                auto payload = stream.pending;
                PublishDevicePayload(node.id, stream, std::move(payload));
                ++published;
            }
        }

        if (stream.current) {
            device_bytes += GetLFCPayloadBudgetBytes(stream.current->source_bytes,
                stream.current->blas ? stream.current->blas->GetSize() : 0, ray_traced_);
        }
        if (stream.pending) {
            device_bytes += GetLFCPayloadBudgetBytes(stream.pending->source_bytes, 0, ray_traced_);
        }
        host_bytes += stream.host.GetSourceBytes();

        // Requests. The generator hears from a node when its reasons, its
        // payload state or its revision change. A node of this table always
        // has content, so a required node is listed.
        const bool listed = required;
        if (listed || node.request_listed || node.request_payload_pending) {
            GigaVoxelLFCRequestReasonFlags reasons;
            if (listed) {
                if (raster_target && (flags & kGigaVoxelLFCNodeRasterExact) == 0) {
                    reasons |= GigaVoxelLFCRequestReasonFlagBits::kRaster;
                }
                if (rt_target && (flags & kGigaVoxelLFCNodeRTExact) == 0) {
                    reasons |= GigaVoxelLFCRequestReasonFlagBits::kRT;
                }
                if ((raster_fallback && !raster_target) || (rt_fallback && !rt_target)) {
                    reasons |= GigaVoxelLFCRequestReasonFlagBits::kFallback;
                }
            }
            const bool needs_payload = listed && reasons.flags != 0
                && (!node.host_mesh_valid || node.host_source_revision < node.desc.source_revision);
            const uint32_t sent_reasons = node.request_listed ? node.request_reasons.flags : 0u;
            if (sent_reasons != reasons.flags || node.request_payload_pending != needs_payload
                || (listed && node.request_listed && node.request_revision != node.desc.source_revision)) {
                const float priority = 1.0f / (1.0f + stream.distance_to_camera);
                lfc_request_outbox_[key] = GigaVoxelLFCRequest{key,
                    listed ? node.desc.source_revision : node.request_revision,
                    listed ? priority : node.request_priority, reasons, needs_payload};
            }
            node.request_listed = listed;
            node.request_reasons = reasons;
            node.request_payload_pending = needs_payload;
            if (listed) {
                node.request_revision = node.desc.source_revision;
                node.request_priority = 1.0f / (1.0f + stream.distance_to_camera);
            }
            if (needs_payload) ++payload_pending;
        }

        // Upload candidates: a required mesh whose device copy is missing or old.
        if (stream.residency_required && !stream.pending && node.host_mesh_valid
            && (!node.current_mesh_valid || node.current_mesh_revision != stream.host.revision)) {
            lfc_tick_candidates_.push_back(&node);
        }

        // Polled for completion by the ticks that follow.
        if (stream.pending) lfc_transfers_.push_back({key, stream.upload});
    }

    // Requests of the exact leaves without an LFC node and of the unknown
    // nodes of the ideal cut. Both have no record to keep their state, so the
    // keys with a reason are kept in a small table.
    auto & unknown = lfc_tick_unknown_;
    unknown.clear();
    unknown.reserve(raster.target_unregistered.size() + rt.target_unregistered.size()
        + raster.unresolved.size() + rt.unresolved.size());
    for (const auto & key : raster.target_unregistered) unknown.push_back({key, kLFCTickRasterTarget});
    for (const auto & key : rt.target_unregistered) unknown.push_back({key, kLFCTickRTTarget});
    // An unresolved node is required as a fallback.
    for (const auto & key : raster.unresolved) {
        if (resolver.Find(key) == kInvalidGigaVoxelLFCPosition) {
            unknown.push_back({key, kLFCTickRasterFallback});
        }
    }
    for (const auto & key : rt.unresolved) {
        if (resolver.Find(key) == kInvalidGigaVoxelLFCPosition) {
            unknown.push_back({key, kLFCTickRTFallback});
        }
    }
    std::sort(unknown.begin(), unknown.end(), [](const auto & a, const auto & b) {
        return KeyLess(a.first, b.first);
    });
    const auto cut_reasons = [](uint32_t flags) {
        const bool raster_target = (flags & kLFCTickRasterTarget) != 0;
        const bool rt_target = (flags & kLFCTickRTTarget) != 0;
        const bool raster_fallback = (flags & kLFCTickRasterFallback) != 0;
        const bool rt_fallback = (flags & kLFCTickRTFallback) != 0;
        GigaVoxelLFCRequestReasonFlags reasons;
        if (raster_target && (flags & kGigaVoxelLFCNodeRasterExact) == 0) {
            reasons |= GigaVoxelLFCRequestReasonFlagBits::kRaster;
        }
        if (rt_target && (flags & kGigaVoxelLFCNodeRTExact) == 0) {
            reasons |= GigaVoxelLFCRequestReasonFlagBits::kRT;
        }
        if ((raster_fallback && !raster_target) || (rt_fallback && !rt_target)) {
            reasons |= GigaVoxelLFCRequestReasonFlagBits::kFallback;
        }
        return reasons;
    };
    const auto send_unregistered = [this](GigaVoxelLFCNodeKey key, float priority,
                                          GigaVoxelLFCRequestReasonFlags reasons) {
        auto & sent = lfc_unregistered_requests_[key];
        if (sent.reasons.flags != reasons.flags) {
            lfc_request_outbox_[key] = GigaVoxelLFCRequest{key, 0, priority, reasons, true};
        }
        sent.reasons = reasons;
        sent.priority = priority;
        sent.tick = lfc_tick_serial_;
    };
    const auto distance_of = [&](GigaVoxelLFCNodeKey key) {
        const auto box = GetGigaVoxelLFCNodeLocalAABB(key);
        const glm::dvec3 delta = glm::max(glm::max(glm::dvec3(box.min) - local_view.position,
            local_view.position - glm::dvec3(box.max)), glm::dvec3(0.0));
        return static_cast<float>(glm::length(delta));
    };
    for (const uint32_t position : lfc_tick_exact_leaves_) {
        if (position < node_count) continue;
        const uint32_t flags = node_flags[position];
        if ((flags & kLFCTickRequired) == 0) continue;
        const auto reasons = cut_reasons(flags);
        if (reasons.flags == 0) continue;
        const auto & key = nodes[position].key;
        send_unregistered(key, 1.0f / (1.0f + distance_of(key)), reasons);
    }
    for (size_t begin = 0; begin < unknown.size();) {
        size_t end = begin + 1;
        uint32_t flags = unknown[begin].second;
        while (end < unknown.size() && unknown[end].first == unknown[begin].first) {
            flags |= unknown[end].second;
            ++end;
        }
        const auto reasons = cut_reasons(flags);
        if (reasons.flags != 0) {
            const auto & key = unknown[begin].first;
            send_unregistered(key, 1.0f / (1.0f + distance_of(key)), reasons);
        }
        begin = end;
    }
    // A key of the table that this tick gave no reason cancels its request. A
    // key that has registered since is the node pass's to request: the request
    // it wrote for the key earlier in this tick is in the outbox, and a
    // cancellation under the same key would replace it.
    for (auto it = lfc_unregistered_requests_.begin(); it != lfc_unregistered_requests_.end();) {
        if (it->second.tick == lfc_tick_serial_) {
            ++it;
            continue;
        }
        const auto node = lfc_node_positions_.find(it->first);
        const bool requested_by_node_pass = node != lfc_node_positions_.end()
            && lfc_nodes_[node->second].second.request_listed
            && lfc_nodes_[node->second].second.request_reasons.flags != 0;
        if (!requested_by_node_pass) {
            lfc_request_outbox_[it->first] = GigaVoxelLFCRequest{it->first, 0, it->second.priority,
                GigaVoxelLFCRequestReasonFlags {}, false};
        }
        it = lfc_unregistered_requests_.erase(it);
    }
    lfc_payload_pending_ = payload_pending + static_cast<uint32_t>(lfc_unregistered_requests_.size());
    view->cpu_profile_.giga_voxel_lfc_node_pass_ms += std::chrono::duration<float, std::milli>(
        std::chrono::steady_clock::now() - node_pass_start).count();

    // ---- Budgets ----
    const auto upload_start = std::chrono::steady_clock::now();
    if (device_bytes > lfc_config_.device_budget_bytes) {
        auto & victims = lfc_tick_victims_;
        victims.clear();
        for (auto & [key, node] : lfc_nodes_) {
            if (node.stream.current || node.stream.pending) victims.push_back(&node);
        }
        std::sort(victims.begin(), victims.end(), [](const auto * a, const auto * b) {
            if (a->stream.residency_required != b->stream.residency_required)
                return a->stream.residency_required < b->stream.residency_required;
            return a->stream.distance_to_camera > b->stream.distance_to_camera;
        });
        for (auto * node : victims) {
            if (device_bytes <= lfc_config_.device_budget_bytes) break;
            auto & stream = node->stream;
            if (stream.residency_required) continue;
            ++stream.generation;
            if (stream.pending) {
                const size_t bytes = GetLFCPayloadBudgetBytes(
                    stream.pending->source_bytes, 0, ray_traced_);
                device_bytes -= std::min(device_bytes, bytes);
                stream.pending = {};
                stream.upload = {};
            }
            if (stream.current) {
                const size_t bytes = GetLFCPayloadBudgetBytes(stream.current->source_bytes,
                    stream.current->blas ? stream.current->blas->GetSize() : 0, ray_traced_);
                RetireDevicePayload(node->id, stream);
                device_bytes -= std::min(device_bytes, bytes);
            }
        }
    }

    if (host_bytes > lfc_config_.host_budget_bytes) {
        auto & victims = lfc_tick_victims_;
        victims.clear();
        for (auto & [key, node] : lfc_nodes_) {
            if (node.host_mesh_valid && !node.stream.residency_required) victims.push_back(&node);
        }
        std::sort(victims.begin(), victims.end(), [](const auto * a, const auto * b) {
            return a->stream.distance_to_camera > b->stream.distance_to_camera;
        });
        uint32_t evictions = 0;
        for (auto * node : victims) {
            if (host_bytes <= lfc_config_.host_budget_bytes
                || evictions >= lfc_config_.max_host_evictions_per_frame) break;
            host_bytes -= std::min(host_bytes, node->stream.host.GetSourceBytes());
            RetireLFCHost(*node);
            ++evictions;
        }
    }

    // ---- Uploads ----
    auto & candidates = lfc_tick_candidates_;
    std::sort(candidates.begin(), candidates.end(), [](const auto * a, const auto * b) {
        return a->stream.distance_to_camera < b->stream.distance_to_camera;
    });
    const bool may_start = OrderUploadCandidates(
        candidates, [](const LFCNodeRecord * node) { return node->id; }, true);
    size_t upload_bytes = 0;
    uint32_t uploads = 0;
    for (auto * node : candidates) {
        auto & stream = node->stream;
        if (!may_start
            || uploads >= lfc_config_.max_uploads_per_frame
            || upload_bytes >= lfc_config_.max_upload_bytes_per_frame) break;
        if (stream.host.IsEmpty()) {
            // An empty mesh is a valid version that publishes without a
            // transfer. A node that lost its device state while it was neither
            // required nor within retention distance is restored only here:
            // there is nothing to upload for it, so skipping it would leave it
            // unresolved for good.
            const auto key = lfc_id_to_key_.find(node->id);
            if (key == lfc_id_to_key_.end()) continue;
            GigaVoxelHostMesh mesh = stream.host;
            (void)UploadLFC_Async(key->second, std::move(mesh));
            continue;
        }
        const size_t bytes = stream.host.GetSourceBytes();
        const size_t budgeted_bytes = GetLFCPayloadBudgetBytes(bytes, 0, ray_traced_);
        if ((uploads > 0 && upload_bytes + bytes > lfc_config_.max_upload_bytes_per_frame)
            || device_bytes > lfc_config_.device_budget_bytes
            || budgeted_bytes > lfc_config_.device_budget_bytes - device_bytes) continue;
        node->pending_source_revision = node->host_source_revision;
        const auto result = StartChunkUpload(node->id, stream);
        NoteUploadResult(node->id, result);
        if (result == GigaVoxelUpdateResult::kStreamingGrowthBlocked
            || result == GigaVoxelUpdateResult::kStreamingBusy) break;
        if (result != GigaVoxelUpdateResult::kSuccess) continue;
        upload_bytes += bytes;
        device_bytes += budgeted_bytes;
        ++uploads;
        lfc_transfers_.push_back({lfc_id_to_key_.at(node->id), stream.upload});
    }
    // A candidate that stayed behind waits for the next tick, which then
    // runs although nothing else changed.
    lfc_streaming_retry_ = uploads < candidates.size();
    view->cpu_profile_.giga_voxel_lfc_upload_ms += std::chrono::duration<float, std::milli>(
        std::chrono::steady_clock::now() - upload_start).count();

    // The registrations are looked at every so often; see the top of the tick.
    if (frame % sweep_interval == 0) {
        SweepLFCRegistrations(local_view.position, raster_split_distances, rt_split_distances,
                              frame, sweep_interval);
    }

    // ---- Statistics ----
    UpdateLFCStats();
    lfc_stats_.raster_occlusion_queries = occlusion_query.query_count;
    lfc_stats_.raster_occluded_nodes = occlusion_query.occluded_count;
    lfc_stats_.raster_occlusion_unknown_nodes = occlusion_query.unknown_count;
    if (depth_snapshot.valid && depth_snapshot.frame_index <= frame) {
        lfc_stats_.raster_depth_frame_index = depth_snapshot.frame_index;
        lfc_stats_.raster_depth_frame_age = frame - depth_snapshot.frame_index;
    }
    // A selected node stands in for an unpublished split below it.
    const auto count_fallbacks = [&](const GigaVoxelLFCResolveOutput & out) {
        for (auto & flags : node_flags) flags &= ~kLFCTickUnresolvedBelow;
        // The walk that set the mark went on to the root.
        const auto mark = [&](uint32_t position) {
            for (; position != kInvalidGigaVoxelLFCPosition;
                 position = resolver.GetAncestor(position)) {
                if ((node_flags[position] & kLFCTickUnresolvedBelow) != 0) break;
                node_flags[position] |= kLFCTickUnresolvedBelow;
            }
        };
        for (const uint32_t position : out.unresolved_positions) mark(resolver.GetAncestor(position));
        // An unknown node has no position. Its nearest registered ancestor
        // and everything above it stand in for it as well.
        for (const auto & key : out.unresolved) {
            if (resolver.Find(key) != kInvalidGigaVoxelLFCPosition) continue;
            auto ancestor = key;
            while (ancestor.level < kGigaVoxelLFCMaxLevel) {
                ancestor = GetGigaVoxelLFCParentKey(ancestor);
                const uint32_t position = resolver.Find(ancestor);
                if (position != kInvalidGigaVoxelLFCPosition) {
                    mark(position);
                    break;
                }
            }
        }
        uint32_t count = 0;
        for (const uint32_t position : out.selected) {
            count += (node_flags[position] & kLFCTickUnresolvedBelow) != 0;
        }
        return count;
    };
    lfc_stats_.raster_fallback_nodes = count_fallbacks(raster);
    lfc_stats_.rt_fallback_nodes = count_fallbacks(rt);

    // This tick covered every change so far. The removals of the sweep above
    // change the version after the comparison values are taken.
    lfc_streaming_version_seen_ = lfc_streaming_version_;
    lfc_instances_revision_seen_ = instances_revision_;
    lfc_last_camera_ = view->camera_;
    lfc_last_film_size_ = {view->film_width_, view->film_height_};
    lfc_last_occlusion_enabled_ = occlusion_enabled;
    lfc_last_local_position_ = local_view.position;
    lfc_last_raster_split_distances_ = raster_split_distances;
    lfc_last_rt_split_distances_ = rt_split_distances;
}

void GigaVoxel::SweepLFCRegistrations(const glm::dvec3 & local_position,
    const std::array<float, kGigaVoxelLFCMaxLevel + 1> & raster_split_distances,
    const std::array<float, kGigaVoxelLFCMaxLevel + 1> & rt_split_distances,
    uint64_t frame, uint32_t interval) {
    // The removal budget of the ticks that this sweep stands in for.
    const size_t removal_budget = size_t{lfc_config_.max_registration_removals_per_frame} * interval;
    const auto beyond_retention = [&](GigaVoxelLFCNodeKey key) {
        const auto box = GetGigaVoxelLFCNodeLocalAABB(key);
        const glm::dvec3 delta = glm::max(glm::max(glm::dvec3(box.min) - local_position,
            local_position - glm::dvec3(box.max)), glm::dvec3(0.0));
        const float keep_distance = std::max(raster_split_distances[key.level],
            rt_split_distances[key.level]) + lfc_config_.residency_margin;
        return glm::length(delta) > keep_distance;
    };
    lfc_tick_stale_.clear();
    // A node with content is needed as the last tick found it.
    for (const auto & [key, node] : lfc_nodes_) {
        if (node.required || node.stream.pending || !beyond_retention(key)
            || frame < node.last_required_frame
            || frame - node.last_required_frame < lfc_config_.registration_grace_frames) continue;
        lfc_tick_stale_.push_back(key);
        if (lfc_tick_stale_.size() >= removal_budget) break;
    }
    if (lfc_tick_stale_.size() < removal_budget) {
        for (auto & [key, node] : lfc_empty_nodes_) {
            // A known empty node covers its place while the ideal cut
            // descends into its parent.
            const LFCNodeRecord * parent = key.level < kGigaVoxelLFCMaxLevel
                ? FindLFCNodeByKey(GetGigaVoxelLFCParentKey(key)) : nullptr;
            const bool needed = parent && parent->desc.non_empty
                && (parent->refined_raster || parent->refined_rt);
            if (node.last_required_frame == 0 || needed) node.last_required_frame = frame;
            // An empty mesh is a valid version that publishes without a transfer.
            if (needed && node.host_mesh_valid && !node.current_mesh_valid && !node.stream.pending) {
                GigaVoxelHostMesh mesh = node.stream.host;
                (void)UploadLFC_Async(key, std::move(mesh));
            }
            if (needed || node.stream.pending || !beyond_retention(key)
                || frame < node.last_required_frame
                || frame - node.last_required_frame < lfc_config_.registration_grace_frames) continue;
            lfc_tick_stale_.push_back(key);
            if (lfc_tick_stale_.size() >= removal_budget) break;
        }
    }
    for (const auto & key : lfc_tick_stale_) RemoveLFCNode(key);
}

void GigaVoxel::CompleteLFCTargetLists() const {
    if (!lfc_target_lists_partial_) return;
    lfc_target_lists_partial_ = false;
    for (const auto & [key, node] : lfc_empty_nodes_) {
        if (key.level >= kGigaVoxelLFCMaxLevel) continue;
        const auto parent = lfc_node_positions_.find(GetGigaVoxelLFCParentKey(key));
        if (parent == lfc_node_positions_.end()) continue;
        const auto & record = lfc_nodes_[parent->second].second;
        if (record.refined_raster) lfc_raster_target_selection_.push_back(key);
        if (record.refined_rt) lfc_rt_target_selection_.push_back(key);
    }
}

MI_NAMESPACE_END
