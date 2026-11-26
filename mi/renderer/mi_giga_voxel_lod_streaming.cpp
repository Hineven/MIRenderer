/*
 * Created: 2026/11/23
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <renderer/mi_giga_voxel.h>

#include <algorithm>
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
        const RendererView::RasterDepthBoundsSnapshot & snapshot, const glm::mat4x3 & local_to_world)
        : local_to_world_(local_to_world) {
        depth_.pyramid = snapshot.pyramid;
        depth_.dimensions = snapshot.dimensions;
        depth_.world_to_ndc_reversed_z = snapshot.world_to_ndc_reversed_z;
    }

    bool IsFullyOccluded(const AABB & local_aabb) const override {
        ++query_count;
        const bool occluded = IsGigaVoxelLFCAABBFullyOccluded(
            local_aabb.Transformed(local_to_world_), depth_);
        if (occluded) ++occluded_count;
        else ++unknown_count;
        return occluded;
    }

    mutable uint32_t query_count = 0;
    mutable uint32_t occluded_count = 0;
    mutable uint32_t unknown_count = 0;

private:
    GigaVoxelLFCDepthBoundsView depth_ {};
    glm::mat4x3 local_to_world_ {};
};

struct ChunkCoordHash {
    size_t operator () (GigaVoxelChunkCoord coord) const {
        size_t hash = std::hash<int32_t> {}(coord.x);
        hash ^= std::hash<int32_t> {}(coord.y) + 0x9E3779B9u + (hash << 6) + (hash >> 2);
        hash ^= std::hash<int32_t> {}(coord.z) + 0x9E3779B9u + (hash << 6) + (hash >> 2);
        return hash;
    }
};

bool IsAncestor(GigaVoxelLFCNodeKey ancestor, GigaVoxelLFCNodeKey node) {
    if (ancestor.level <= node.level) return false;
    auto parent = GetGigaVoxelLFCParentKey(node);
    while (parent.level < ancestor.level) parent = GetGigaVoxelLFCParentKey(parent);
    return parent == ancestor;
}

bool Contains(const std::vector<GigaVoxelLFCNodeKey> & keys, GigaVoxelLFCNodeKey key) {
    return std::find(keys.begin(), keys.end(), key) != keys.end();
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

    auto [it, inserted] = lfc_nodes_.try_emplace(key);
    auto & node = it->second;
    if (inserted) {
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
    return true;
}

GigaVoxelUpdateResult GigaVoxel::UploadLFC_Async(
    GigaVoxelLFCNodeKey key, const GigaVoxelHostMesh & mesh) {
    const auto it = lfc_nodes_.find(key);
    if (it == lfc_nodes_.end() || !ValidHostMesh(mesh)) return GigaVoxelUpdateResult::kInvalidArgument;
    auto & node = it->second;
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
    return GigaVoxelUpdateResult::kSuccess;
}

GigaVoxelUpdateResult GigaVoxel::UploadLFC_Async(
    GigaVoxelLFCNodeKey key, const GigaVoxelLFCNodeDesc & desc, const GigaVoxelHostMesh & mesh) {
    const auto existing = lfc_nodes_.find(key);
    if (existing != lfc_nodes_.end() && desc.source_revision < existing->second.desc.source_revision) {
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
    const auto it = lfc_nodes_.find(key);
    if (it == lfc_nodes_.end()) return;
    auto & node = it->second;
    ++node.stream.generation;
    node.stream.pending = {};
    node.stream.upload = {};
    RetireDevicePayload(node.id, node.stream);
    FreeLFCChunkId(node.id);
    lfc_id_to_key_.erase(node.id);
    lfc_nodes_.erase(it);
    lfc_requests_.erase(key);
    lfc_payload_pending_.erase(key);
    lfc_request_outbox_[key] = GigaVoxelLFCRequest{key};
    const bool rt_changed = Contains(lfc_rt_selection_, key);
    std::erase(lfc_raster_selection_, key);
    std::erase(lfc_rt_selection_, key);
    if (rt_changed) ++lfc_rt_instances_revision_;
}

void GigaVoxel::EvictLFCHost(GigaVoxelLFCNodeKey key) {
    const auto it = lfc_nodes_.find(key);
    if (it != lfc_nodes_.end()) RetireLFCHost(it->second);
}

GigaVoxelChunkId GigaVoxel::GetLFCChunkId(GigaVoxelLFCNodeKey key) const {
    const auto it = lfc_nodes_.find(key);
    return it != lfc_nodes_.end() ? it->second.id : kInvalidGigaVoxelChunkId;
}

void GigaVoxel::ClearLFCNodes() {
    for (auto & [key, node] : lfc_nodes_) {
        ++node.stream.generation;
        node.stream.pending = {};
        node.stream.upload = {};
        RetireDevicePayload(node.id, node.stream);
        FreeLFCChunkId(node.id);
        lfc_request_outbox_[key] = GigaVoxelLFCRequest{key};
    }
    lfc_nodes_.clear();
    lfc_id_to_key_.clear();
    lfc_requests_.clear();
    lfc_payload_pending_.clear();
    lfc_raster_target_selection_.clear();
    lfc_rt_target_selection_.clear();
    lfc_raster_selection_.clear();
    lfc_rt_selection_.clear();
    lfc_raster_suppressed_exact_.clear();
    lfc_rt_suppressed_exact_.clear();
    lfc_raster_unresolved_.clear();
    lfc_rt_unresolved_.clear();
    lfc_stats_ = {};
    ++lfc_rt_instances_revision_;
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
    result.reserve(lfc_nodes_.size());
    for (const auto & [key, node] : lfc_nodes_) {
        if (node.host_mesh_valid || node.current_mesh_valid || node.stream.pending
            || node.stream.stream_state == GigaVoxelDeviceStreamState::kEvicting
            || chunk_blas_dirty_.contains(node.id)) {
            result.push_back(node.id);
        }
    }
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
    lfc_stats_.registered_nodes = static_cast<uint32_t>(lfc_nodes_.size());
    lfc_stats_.host_nodes = lfc_stats_.uploading_nodes = lfc_stats_.resident_nodes = 0;
    lfc_stats_.empty_nodes = 0;
    lfc_stats_.ready_uploading_nodes = lfc_stats_.stale_uploading_nodes = 0;
    lfc_stats_.required_uploading_nodes = 0;
    lfc_stats_.raster_nodes = static_cast<uint32_t>(lfc_raster_selection_.size());
    lfc_stats_.rt_nodes = static_cast<uint32_t>(lfc_rt_selection_.size());
    lfc_stats_.raster_target_nodes = static_cast<uint32_t>(lfc_raster_target_selection_.size());
    lfc_stats_.raster_fallback_nodes = lfc_stats_.rt_fallback_nodes = 0;
    lfc_stats_.raster_occlusion_queries = lfc_stats_.raster_occluded_nodes = 0;
    lfc_stats_.raster_occlusion_unknown_nodes = 0;
    lfc_stats_.raster_depth_frame_index = UINT64_MAX;
    lfc_stats_.raster_depth_frame_age = UINT64_MAX;
    lfc_stats_.pending_requests = static_cast<uint32_t>(lfc_payload_pending_.size());
    lfc_stats_.host_bytes = lfc_stats_.resident_bytes = lfc_stats_.pending_bytes = 0;
    lfc_stats_.registered_by_level.fill(0);
    lfc_stats_.resident_by_level.fill(0);
    lfc_stats_.raster_by_level.fill(0);
    lfc_stats_.rt_by_level.fill(0);
    lfc_stats_.raster_unresolved_by_level.fill(0);
    lfc_stats_.rt_unresolved_by_level.fill(0);
    for (const auto & [key, node] : lfc_nodes_) {
        ++lfc_stats_.registered_by_level[key.level];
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

void GigaVoxel::TickLFCStreaming(RendererView * view, const Transform & instance_transform) {
    if (!view || lfc_nodes_.empty()) {
        const bool rt_changed = !lfc_rt_selection_.empty() || !lfc_rt_suppressed_exact_.empty();
        lfc_raster_target_selection_.clear();
        lfc_rt_target_selection_.clear();
        lfc_raster_selection_.clear();
        lfc_rt_selection_.clear();
        lfc_raster_suppressed_exact_.clear();
        lfc_rt_suppressed_exact_.clear();
        lfc_raster_unresolved_.clear();
        lfc_rt_unresolved_.clear();
        lfc_requests_.clear();
        lfc_payload_pending_.clear();
        if (rt_changed) ++lfc_rt_instances_revision_;
        UpdateLFCStats();
        return;
    }
    const uint64_t frame = RHI::Get().GetFrameIndex();
    if (lfc_last_streaming_tick_frame_ == frame) return;
    lfc_last_streaming_tick_frame_ = frame;

    const glm::mat4x3 to_local = instance_transform.GetToLocalTransformMatrix();
    GigaVoxelLFCView local_view {};
    local_view.position = to_local * glm::vec4(view->camera_.position, 1.0f);
    local_view.forward = glm::normalize(to_local * glm::vec4(view->camera_.direction, 0.0f));
    local_view.up = glm::normalize(to_local * glm::vec4(view->camera_.up, 0.0f));
    local_view.tan_half_fov_y = std::tan(view->camera_.fov_Y * 0.5f);
    local_view.aspect_ratio = view->film_height_ ? float(view->film_width_) / float(view->film_height_) : 1.0f;
    local_view.near_plane = view->camera_.near_plane;
    local_view.far_plane = view->camera_.far_plane;
    local_view.enable_frustum = true;
    const bool instance_unchanged = lfc_last_occlusion_transform_valid_
        && lfc_last_occlusion_transform_.position == instance_transform.position
        && lfc_last_occlusion_transform_.rotation == instance_transform.rotation
        && lfc_last_occlusion_transform_.scale == instance_transform.scale;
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

    std::vector<GigaVoxelLFCResolverNode> raster_nodes;
    std::vector<GigaVoxelLFCResolverNode> rt_nodes;
    raster_nodes.reserve(lfc_nodes_.size());
    rt_nodes.reserve(lfc_nodes_.size());
    std::unordered_map<GigaVoxelChunkCoord, uint32_t, ChunkCoordHash> exact_coverage;
    exact_coverage.reserve(chunk_records_.size());
    for (const auto & [id, record] : chunk_records_) {
        if (!record.current) continue;
        uint32_t & coverage = exact_coverage[record.coord];
        coverage |= 1u;
        if (record.current->blas) coverage |= 2u;
    }
    std::unordered_map<GigaVoxelLFCNodeKey, size_t, GigaVoxelLFCNodeKeyHash> node_indices;
    node_indices.reserve(lfc_nodes_.size());
    for (auto & [key, node] : lfc_nodes_) {
        const auto box = GetGigaVoxelLFCNodeLocalAABB(key);
        const glm::vec3 delta = glm::max(glm::max(box.min - local_view.position,
            local_view.position - box.max), glm::vec3(0.0f));
        node.stream.distance_to_camera = glm::length(delta);
        node_indices[key] = raster_nodes.size();
        const bool raster_ready = node.current_mesh_valid
            && node.current_source_revision >= node.desc.source_revision;
        const bool rt_ready = raster_ready
            && (node.current_mesh_empty || (node.stream.current && node.stream.current->blas));
        raster_nodes.push_back({key, box, node.desc.child_mask, node.desc.non_empty,
            raster_ready, false, false, !node.current_mesh_empty});
        rt_nodes.push_back({key, box, node.desc.child_mask, node.desc.non_empty,
            rt_ready, false, false, !node.current_mesh_empty});
    }
    for (const auto & [coord, coverage] : exact_coverage) {
        const GigaVoxelLFCNodeKey leaf {coord, 0};
        auto [leaf_it, inserted] = node_indices.try_emplace(leaf, raster_nodes.size());
        if (inserted) {
            const auto box = GetGigaVoxelLFCNodeLocalAABB(leaf);
            raster_nodes.push_back({leaf, box, 0, true, false});
            rt_nodes.push_back({leaf, box, 0, true, false});
        }
        const size_t index = leaf_it->second;
        raster_nodes[index].externally_covered = (coverage & 1u) != 0;
        rt_nodes[index].externally_covered = (coverage & 2u) != 0;
        auto parent = GetGigaVoxelLFCParentKey(leaf);
        while (true) {
            const auto parent_it = node_indices.find(parent);
            if (parent_it != node_indices.end()) {
                raster_nodes[parent_it->second].has_external_coverage |= raster_nodes[index].externally_covered;
                rt_nodes[parent_it->second].has_external_coverage |= rt_nodes[index].externally_covered;
            }
            if (parent.level == kGigaVoxelLFCMaxLevel) break;
            parent = GetGigaVoxelLFCParentKey(parent);
        }
    }
    const auto & depth_snapshot = view->raster_depth_bounds_snapshot_;
    RasterDepthBoundsOcclusionQuery occlusion_query(
        depth_snapshot, instance_transform.GetToWorldTransformMatrix());
    const glm::uvec2 expected_depth_dimensions {
        (view->film_width_ + 3) / 4, (view->film_height_ + 3) / 4
    };
    if (CVar_GigaVoxelLFCRasterOcclusion.Get() && !force_lfc_residency_
        && depth_snapshot.valid && frame >= 2 && depth_snapshot.frame_index == frame - 2
        && depth_snapshot.dimensions == expected_depth_dimensions
        && depth_snapshot.camera == view->camera_ && instance_unchanged) {
        local_view.occlusion_query = &occlusion_query;
    }
    auto raster_target = ResolveGigaVoxelLFCTargetCoverage(raster_nodes,
        lfc_raster_target_selection_, raster_split_distances, lfc_config_.raster_hysteresis, local_view);
    auto raster = ResolveGigaVoxelLFCPublishedCoverage(raster_target, raster_nodes, local_view);
    local_view.occlusion_query = nullptr;
    local_view.enable_frustum = false;
    auto rt_target = ResolveGigaVoxelLFCTargetCoverage(rt_nodes,
        lfc_rt_target_selection_, rt_split_distances, lfc_config_.rt_hysteresis, local_view);
    auto rt = ResolveGigaVoxelLFCPublishedCoverage(rt_target, rt_nodes, local_view);

    lfc_raster_target_selection_ = std::move(raster_target.selection);
    lfc_rt_target_selection_ = std::move(rt_target.selection);

    LFCKeySet raster_suppressed(raster.suppressed_external.begin(), raster.suppressed_external.end());
    LFCKeySet rt_suppressed(rt.suppressed_external.begin(), rt.suppressed_external.end());
    if (lfc_rt_selection_ != rt.selected || lfc_rt_suppressed_exact_ != rt_suppressed) {
        ++lfc_rt_instances_revision_;
    }
    lfc_raster_selection_ = raster.selected;
    lfc_rt_selection_ = rt.selected;
    lfc_raster_suppressed_exact_ = std::move(raster_suppressed);
    lfc_rt_suppressed_exact_ = std::move(rt_suppressed);
    lfc_raster_unresolved_ = raster.unresolved;
    lfc_rt_unresolved_ = rt.unresolved;

    LFCKeySet required;
    LFCKeySet raster_required;
    LFCKeySet rt_required;
    LFCKeySet raster_fallback_required;
    LFCKeySet rt_fallback_required;
    for (const auto & key : lfc_raster_target_selection_) {
        required.insert(key);
        raster_required.insert(key);
    }
    for (const auto & key : lfc_rt_target_selection_) {
        required.insert(key);
        rt_required.insert(key);
    }
    const auto add_published_dependencies = [&](const GigaVoxelLFCResolveResult & result,
                                                 LFCKeySet & fallback) {
        for (const auto & key : result.selected) {
            required.insert(key);
            fallback.insert(key);
        }
        for (const auto & key : result.unresolved) {
            required.insert(key);
            fallback.insert(key);
        }
        for (const auto & key : result.retained) {
            required.insert(key);
            fallback.insert(key);
        }
        for (const auto & key : result.dependencies) required.insert(key);
    };
    add_published_dependencies(raster, raster_fallback_required);
    add_published_dependencies(rt, rt_fallback_required);

    for (auto & [key, node] : lfc_nodes_) {
        auto & stream = node.stream;
        if (node.last_required_frame == 0 || required.contains(key)) node.last_required_frame = frame;
        const float keep_distance = std::max(raster_split_distances[key.level],
            rt_split_distances[key.level]) + lfc_config_.residency_margin;
        const bool retained = (node.current_mesh_valid || stream.pending)
            && stream.distance_to_camera <= keep_distance;
        stream.residency_required = force_lfc_residency_ ? node.host_mesh_valid
            : required.contains(key) || retained;
        if (node.current_mesh_valid && !stream.residency_required) {
            ++stream.generation;
            RetireDevicePayload(node.id, stream);
        }
    }

    uint32_t published = 0;
    for (auto & [key, node] : lfc_nodes_) {
        auto & stream = node.stream;
        if (!stream.pending || !stream.upload || !stream.upload->IsReady()) continue;
        if (stream.pending_generation != stream.generation || !stream.residency_required) {
            stream.pending = {};
            stream.upload = {};
            stream.stream_state = node.current_mesh_valid ? GigaVoxelDeviceStreamState::kResident
                : GigaVoxelDeviceStreamState::kHostOnly;
            continue;
        }
        if (published >= lfc_config_.max_blas_builds_per_frame) continue;
        auto payload = stream.pending;
        PublishDevicePayload(node.id, stream, std::move(payload));
        ++published;
    }

    size_t device_bytes = 0;
    for (const auto & [key, node] : lfc_nodes_) {
        if (node.stream.current) device_bytes += GetLFCPayloadBudgetBytes(
            node.stream.current->source_bytes,
            node.stream.current->blas ? node.stream.current->blas->GetSize() : 0, ray_traced_);
        if (node.stream.pending) device_bytes += GetLFCPayloadBudgetBytes(
            node.stream.pending->source_bytes, 0, ray_traced_);
    }
    if (device_bytes > lfc_config_.device_budget_bytes) {
        std::vector<LFCNodeRecord *> victims;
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

    size_t host_bytes = 0;
    for (const auto & [key, node] : lfc_nodes_) host_bytes += node.stream.host.GetSourceBytes();
    if (host_bytes > lfc_config_.host_budget_bytes) {
        std::vector<LFCNodeRecord *> victims;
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

    std::unordered_map<GigaVoxelLFCNodeKey, GigaVoxelLFCRequest, GigaVoxelLFCNodeKeyHash> requests;
    LFCKeySet payload_pending;
    for (const auto & key : required) {
        const bool is_raster_target = raster_required.contains(key);
        const bool is_rt_target = rt_required.contains(key);
        uint32_t exact = 0;
        if (key.level == 0) {
            const auto external = exact_coverage.find(key.base_leaf_coord);
            if (external != exact_coverage.end()) exact = external->second;
        }
        GigaVoxelLFCRequestReasonFlags reasons;
        if (is_raster_target && (exact & 1u) == 0) reasons |= GigaVoxelLFCRequestReasonFlagBits::kRaster;
        if (is_rt_target && (exact & 2u) == 0) reasons |= GigaVoxelLFCRequestReasonFlagBits::kRT;
        if ((raster_fallback_required.contains(key) && !is_raster_target)
            || (rt_fallback_required.contains(key) && !is_rt_target)) {
            reasons |= GigaVoxelLFCRequestReasonFlagBits::kFallback;
        }

        const auto node_it = lfc_nodes_.find(key);
        if (node_it == lfc_nodes_.end()) {
            if (reasons.flags == 0) continue;
            const auto box = GetGigaVoxelLFCNodeLocalAABB(key);
            const glm::vec3 delta = glm::max(glm::max(box.min - local_view.position,
                local_view.position - box.max), glm::vec3(0.0f));
            GigaVoxelLFCRequest request {key};
            request.priority = 1.0f / (1.0f + glm::length(delta));
            request.reason_mask = reasons;
            request.needs_payload = true;
            requests[key] = request;
            payload_pending.insert(key);
            continue;
        }
        const auto & node = node_it->second;
        if (!node.desc.non_empty) continue;
        GigaVoxelLFCRequest request;
        request.key = key;
        request.minimum_revision = node.desc.source_revision;
        request.priority = 1.0f / (1.0f + node.stream.distance_to_camera);
        request.reason_mask = reasons;
        requests[key] = request;
        if (reasons.flags != 0
            && (!node.host_mesh_valid || node.host_source_revision < node.desc.source_revision)) {
            payload_pending.insert(key);
            requests[key].needs_payload = true;
        }
    }
    LFCKeySet request_keys;
    for (const auto & [key, request] : lfc_requests_) request_keys.insert(key);
    for (const auto & [key, request] : requests) request_keys.insert(key);
    for (const auto & key : request_keys) {
        const auto old = lfc_requests_.find(key);
        const auto current = requests.find(key);
        const uint32_t old_reasons = old != lfc_requests_.end() ? old->second.reason_mask.flags : 0;
        const uint32_t new_reasons = current != requests.end() ? current->second.reason_mask.flags : 0;
        const uint64_t revision = current != requests.end() ? current->second.minimum_revision
            : old->second.minimum_revision;
        const float priority = current != requests.end() ? current->second.priority : old->second.priority;
        const bool payload_state_changed = lfc_payload_pending_.contains(key) != payload_pending.contains(key);
        if (old_reasons != new_reasons || payload_state_changed
            || (current != requests.end() && old != lfc_requests_.end()
                && old->second.minimum_revision != current->second.minimum_revision)) {
            lfc_request_outbox_[key] = GigaVoxelLFCRequest{key, revision, priority,
                GigaVoxelLFCRequestReasonFlags(new_reasons), payload_pending.contains(key)};
        }
    }
    lfc_requests_ = std::move(requests);
    lfc_payload_pending_ = std::move(payload_pending);

    std::vector<LFCNodeRecord *> candidates;
    for (auto & [key, node] : lfc_nodes_) {
        auto & stream = node.stream;
        if (stream.residency_required && !stream.pending && node.host_mesh_valid
            && (!node.current_mesh_valid || node.current_mesh_revision != stream.host.revision)) {
            candidates.push_back(&node);
        }
    }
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
    }
    std::vector<GigaVoxelLFCNodeKey> stale_registrations;
    for (const auto & [key, node] : lfc_nodes_) {
        if (required.contains(key) || node.stream.pending) continue;
        const float keep_distance = std::max(raster_split_distances[key.level],
            rt_split_distances[key.level]) + lfc_config_.residency_margin;
        if (node.stream.distance_to_camera <= keep_distance
            || frame < node.last_required_frame
            || frame - node.last_required_frame < lfc_config_.registration_grace_frames) continue;
        stale_registrations.push_back(key);
        if (stale_registrations.size() >= lfc_config_.max_registration_removals_per_frame) break;
    }
    for (const auto & key : stale_registrations) RemoveLFCNode(key);

    UpdateLFCStats();
    lfc_stats_.raster_occlusion_queries = occlusion_query.query_count;
    lfc_stats_.raster_occluded_nodes = occlusion_query.occluded_count;
    lfc_stats_.raster_occlusion_unknown_nodes = occlusion_query.unknown_count;
    if (depth_snapshot.valid && depth_snapshot.frame_index <= frame) {
        lfc_stats_.raster_depth_frame_index = depth_snapshot.frame_index;
        lfc_stats_.raster_depth_frame_age = frame - depth_snapshot.frame_index;
    }
    // any_of over an empty unresolved list can never count a fallback; skip the
    // selected-by-unresolved scans entirely in the common fully-resolved case.
    if (!raster.unresolved.empty()) {
        for (const auto & selected : lfc_raster_selection_) {
            if (std::ranges::any_of(raster.unresolved, [&](const auto & key) { return IsAncestor(selected, key); }))
                ++lfc_stats_.raster_fallback_nodes;
        }
    }
    if (!rt.unresolved.empty()) {
        for (const auto & selected : lfc_rt_selection_) {
            if (std::ranges::any_of(rt.unresolved, [&](const auto & key) { return IsAncestor(selected, key); }))
                ++lfc_stats_.rt_fallback_nodes;
        }
    }
}

MI_NAMESPACE_END
