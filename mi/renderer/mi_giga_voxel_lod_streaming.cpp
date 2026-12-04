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
    if (existing && desc.source_revision < existing->desc.source_revision) return true;
    // Content that appears or vanishes moves the node to the other table. The
    // record keeps its identity: the move precedes the lookup that hands out
    // the reference, and no reference may cross it.
    if (existing && was_empty != empty) MoveLFCNode(key, empty);
    auto [node, emplaced] = EmplaceLFCNode(key, empty);
    if (emplaced) {
        node.id = AllocateLFCChunkId();
        node.stream.coord = key.base_leaf_coord;
        node.stream.target_representation = GigaVoxelChunkRepresentation::kLFC;
        lfc_id_to_key_[node.id] = key;
        // Requests raised while the node was unregistered belong to it from the
        // start, so the residency evaluation of its first dirty tick sees them.
        if (const auto request = lfc_coverage_requests_.find(key); request != lfc_coverage_requests_.end()) {
            node.coverage_request = request->second;
            lfc_coverage_requests_.erase(request);
        }
        for (uint32_t domain = 0; domain < 2; ++domain) {
            const auto external = lfc_exact_coverage_counts_[domain].find(key);
            node.external_coverage[domain] = external != lfc_exact_coverage_counts_[domain].end()
                ? external->second : 0;
        }
        lfc_coverage_[0].ClearBinding(key);
        lfc_coverage_[1].ClearBinding(key);
        LinkLFCRegistration(key);
    }
    const bool became_empty = !inserted && node.desc.non_empty && !desc.non_empty;
    const bool became_nonempty = !inserted && !node.desc.non_empty && desc.non_empty;
    // Children the node did not list before may hold content.
    const bool children_appeared = !inserted && node.effective_empty && node.desc.child_mask != desc.child_mask;
    node.desc = desc;
    if (became_empty || became_nonempty) RetireLFCHost(node);
    if (!inserted && was_empty != empty && empty) CancelLFCNodeRequest(node, key);
    if (!empty) RefreshEmptyChildMask(*FindLFCNodeByKey(key), key);
    RefreshParentEmptyChildMask(key);
    if (empty) {
        auto * registered = FindLFCNodeByKey(key);
        if (TryRestoreLFCHost(*registered) && registered->stream.Host().IsEmpty()) {
            registered->current_mesh_valid = true;
            registered->current_mesh_empty = true;
            registered->current_mesh_revision = registered->stream.Host().revision;
            registered->current_source_revision = registered->host_source_revision;
            registered->stream.stream_state = GigaVoxelDeviceStreamState::kResident;
            registered->stream.residency_required = false;
            SyncLFCEvictable(key, *registered);
        }
    }
    if (became_empty && !node.external_coverage[0] && !node.external_coverage[1]) {
        // Nothing shows at the node any more. It leaves the cut under a
        // refined parent and joins again when content appears. A leaf an exact
        // payload covers stays: the coverage is accounted through it.
        for (uint32_t domain = 0; domain < 2; ++domain) lfc_coverage_[domain].Uncover(key, domain != 0, *this);
    }
    if (became_nonempty || children_appeared) OnLFCContentAppeared(key);
    lfc_debug_selection_dirty_ = true;
    lfc_streaming_state_dirty_.insert(key);
    SyncLFCNodeStats(key);
    return true;
}

GigaVoxelUpdateResult GigaVoxel::UploadLFC_Async(
    GigaVoxelLFCNodeKey key, const GigaVoxelHostMesh & mesh) {
    auto * found = FindLFCNodeByKey(key);
    if (!found || !ValidHostMesh(mesh)) return GigaVoxelUpdateResult::kInvalidArgument;
    auto & node = *found;
    auto & stream = node.stream;
    if (!stream.cache_entry) {
        stream.cache_entry = host_cache_.Acquire(GigaVoxelHostCacheKey::LFC(key));
        stream.host_revision_counter = stream.Host().revision;
    }
    const uint64_t host_revision = stream.NextHostRevision();
    stream.Host() = mesh;
    stream.Host().revision = host_revision;
    stream.Host().local_aabb = AABB::Empty();
    for (const auto & vertex : mesh.vertices) stream.Host().local_aabb.Encapsulate(vertex.position);
    stream.cache_entry->source_revision = node.desc.source_revision;
    stream.cache_entry->source_fingerprint = node.desc.source_fingerprint;
    stream.cache_entry->source_valid = true;
    OnHostMeshChanged(stream);
    ++stream.generation;
    stream.residency_required = !mesh.IsEmpty();
    SyncLFCEvictable(key, node);
    stream.stream_state = stream.pending ? GigaVoxelDeviceStreamState::kUploading
        : node.current_mesh_valid ? GigaVoxelDeviceStreamState::kResident : GigaVoxelDeviceStreamState::kHostOnly;
    node.host_mesh_valid = true;
    node.host_source_revision = node.desc.source_revision;
    node.host_source_fingerprint = node.desc.source_fingerprint;
    lfc_host_payload_keys_.insert(key);
    // A face of its own ends an emptiness that was inferred from its children.
    const bool face_appeared = node.effective_empty && !mesh.IsEmpty();
    if (face_appeared) OnLFCContentAppeared(key);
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
        SyncLFCEvictable(key, node);
    }
    // An empty version settles at once; a cut node stops being a hole now.
    RefreshLFCCutNode(key, node);
    lfc_debug_selection_dirty_ = true;
    lfc_streaming_state_dirty_.insert(key);
    SyncLFCNodeStats(key);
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
    node.stream.cache_entry = {};
    node.stream.pending = {};
    node.stream.upload = {};
    node.stream.residency_required = false;
    node.host_mesh_valid = false;
    node.host_source_revision = 0;
    node.host_source_fingerprint = 0;
    node.pending_source_revision = 0;
    // Host eviction releases only the host representation. An older device
    // payload remains drawable until the normal upload replacement publishes.
    node.stream.stream_state = node.current_mesh_valid ? GigaVoxelDeviceStreamState::kResident
        : GigaVoxelDeviceStreamState::kHostOnly;
    if (const auto key = lfc_id_to_key_.find(node.id); key != lfc_id_to_key_.end()) {
        lfc_host_payload_keys_.erase(key->second);
        SyncLFCEvictable(key->second, node);
        lfc_streaming_state_dirty_.insert(key->second);
        SyncLFCNodeStats(key->second);
    }
}

bool GigaVoxel::TryRestoreLFCHost(LFCNodeRecord & node) {
    auto & stream = node.stream;
    // A matching record-pinned host mesh needs no cache lookup.
    if (node.host_mesh_valid && stream.cache_entry
        && node.host_source_revision == node.desc.source_revision
        && node.host_source_fingerprint == node.desc.source_fingerprint) {
        return true;
    }
    const auto key = lfc_id_to_key_.find(node.id);
    if (key == lfc_id_to_key_.end()) return false;
    if (!stream.cache_entry) {
        stream.cache_entry = host_cache_.Acquire(GigaVoxelHostCacheKey::LFC(key->second));
        stream.host_revision_counter = stream.Host().revision;
    }
    auto & entry = *stream.cache_entry;
    const bool matches = entry.source_valid
        && entry.source_revision == node.desc.source_revision
        && entry.source_fingerprint == node.desc.source_fingerprint;
    if (!matches) {
        if (node.host_mesh_valid || stream.pending || entry.source_valid) {
            ++stream.generation;
            if (entry.source_valid) ++host_cache_.GetStats().revision_invalidations;
            stream.pending = {};
            stream.upload = {};
            entry.source_valid = false;
            entry.mesh = {};
            entry.serialized_blas = std::vector<std::byte> {};
            entry.blas_mesh_revision = 0;
            entry.blas_storage_size = 0;
            entry.blas_download_dirty = false;
            host_cache_.RefreshAccounting(entry);
        }
        node.host_mesh_valid = false;
        node.host_source_revision = 0;
        node.host_source_fingerprint = 0;
        node.pending_source_revision = 0;
        lfc_host_payload_keys_.erase(key->second);
        SyncLFCNodeStats(key->second);
        return false;
    }
    host_cache_.Touch(entry);
    if (node.host_mesh_valid) return true;
    node.host_mesh_valid = true;
    node.host_source_revision = entry.source_revision;
    node.host_source_fingerprint = entry.source_fingerprint;
    stream.host_revision_counter = std::max(stream.host_revision_counter, entry.mesh.revision);
    ++host_cache_.GetStats().geometry_cache_hits;
    lfc_host_payload_keys_.insert(key->second);
    SyncLFCNodeStats(key->second);
    return true;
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
    lfc_coverage_[0].Remove(key, false, *this);
    lfc_coverage_[1].Remove(key, true, *this);
    UnlinkLFCRegistration(key);
    MarkRasterDrawDirty(node.id);
    MarkRTInstanceDirty(node.id);
    FreeLFCChunkId(node.id);
    lfc_id_to_key_.erase(node.id);
    EraseLFCNode(key, empty);
    lfc_host_payload_keys_.erase(key);
    lfc_device_payload_keys_.erase(key);
    lfc_streaming_active_.erase(key);
    SyncLFCNodeStats(key);
    RefreshParentEmptyChildMask(key);
    lfc_coverage_requests_.erase(key);
    if (lfc_request_states_.erase(key) != 0) {
        lfc_request_outbox_[key] = GigaVoxelLFCRequest{key};
    }
    lfc_debug_selection_dirty_ = true;
    ++lfc_rt_instances_revision_;
}

void GigaVoxel::EvictLFCHost(GigaVoxelLFCNodeKey key) {
    if (auto * node = FindLFCNodeByKey(key)) {
        RetireLFCHost(*node);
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
    lfc_root_set_.clear();
    lfc_registered_parent_.clear();
    lfc_registered_children_.clear();
    lfc_coverage_[0].Reset();
    lfc_coverage_[1].Reset();
    lfc_coverage_requests_.clear();
    lfc_request_states_.clear();
    lfc_payload_pending_ = 0;
    lfc_raster_target_selection_.clear();
    lfc_rt_target_selection_.clear();
    lfc_raster_selection_.clear();
    lfc_rt_selection_.clear();
    lfc_raster_suppressed_exact_.clear();
    lfc_rt_suppressed_exact_.clear();
    lfc_raster_unresolved_.clear();
    lfc_rt_unresolved_.clear();
    lfc_exact_coverage_counts_[0].clear();
    lfc_exact_coverage_counts_[1].clear();
    lfc_exact_ids_by_node_.clear();
    lfc_exact_coverage_state_.clear();
    lfc_exact_dirty_chunks_[0].clear();
    lfc_exact_dirty_chunks_[1].clear();
    lfc_streaming_state_dirty_.clear();
    lfc_streaming_active_.clear();
    lfc_device_payload_keys_.clear();
    lfc_host_payload_keys_.clear();
    lfc_evictable_keys_.clear();
    lfc_evictable_cursor_ = 0;
    lfc_stats_ = {};
    lfc_stats_records_.clear();
    lfc_debug_selection_dirty_ = true;
    for (const auto & [id, record] : chunk_records_) {
        SyncExactLFCCoverage(id);
    }
    ++lfc_rt_instances_revision_;
}

std::vector<GigaVoxelLFCRequest> GigaVoxel::ConsumeLFCRequests() {
    std::vector<GigaVoxelLFCRequest> result;
    result.reserve(lfc_request_outbox_.size());
    for (const auto & [key, request] : lfc_request_outbox_) {
        result.push_back(request);
        if (request.needs_payload) ++lfc_stats_.payload_requests_emitted;
    }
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
            && (!node.current_mesh_valid || node.current_mesh_revision != stream.Host().revision)) return true;
    }
    return false;
}

void GigaVoxel::SyncLFCNodeStats(GigaVoxelLFCNodeKey key) {
    const auto previous_it = lfc_stats_records_.find(key);
    const LFCStatsRecord previous = previous_it == lfc_stats_records_.end()
        ? LFCStatsRecord {} : previous_it->second;
    LFCStatsRecord next;
    next.level = key.level;
    if (const auto * node = FindLFCNodeByKey(key)) {
        const auto & stream = node->stream;
        next.registered = true;
        next.host = node->host_mesh_valid;
        next.host_bytes = next.host ? stream.Host().GetSourceBytes() : 0;
        next.uploading = stream.pending != nullptr;
        next.pending_bytes = next.uploading ? stream.pending->source_bytes : 0;
        next.ready_uploading = next.uploading && IsChunkUploadComplete(stream);
        next.stale_uploading = next.uploading
            && (stream.pending_generation != stream.generation || !stream.residency_required);
        next.required_uploading = next.uploading && stream.residency_required;
        next.resident = node->current_mesh_valid;
        next.empty = next.resident && node->current_mesh_empty;
        if (stream.current) {
            next.resident_bytes = stream.current->source_bytes;
            if (stream.current->blas) next.resident_bytes += stream.current->blas->GetSize();
        }
    }
    const auto count = [](uint32_t & value, bool old_state, bool new_state) {
        value = static_cast<uint32_t>(static_cast<int64_t>(value)
            + static_cast<int>(new_state) - static_cast<int>(old_state));
    };
    count(lfc_stats_.registered_nodes, previous.registered, next.registered);
    count(lfc_stats_.host_nodes, previous.host, next.host);
    count(lfc_stats_.uploading_nodes, previous.uploading, next.uploading);
    count(lfc_stats_.ready_uploading_nodes, previous.ready_uploading, next.ready_uploading);
    count(lfc_stats_.stale_uploading_nodes, previous.stale_uploading, next.stale_uploading);
    count(lfc_stats_.required_uploading_nodes, previous.required_uploading, next.required_uploading);
    count(lfc_stats_.resident_nodes, previous.resident, next.resident);
    count(lfc_stats_.empty_nodes, previous.empty, next.empty);
    if (previous.registered) --lfc_stats_.registered_by_level[previous.level];
    if (next.registered) ++lfc_stats_.registered_by_level[next.level];
    if (previous.resident) --lfc_stats_.resident_by_level[previous.level];
    if (next.resident) ++lfc_stats_.resident_by_level[next.level];
    const auto bytes = [](size_t & value, size_t old_bytes, size_t new_bytes) {
        value += new_bytes;
        value -= std::min(value, old_bytes);
    };
    bytes(lfc_stats_.host_bytes, previous.host_bytes, next.host_bytes);
    bytes(lfc_stats_.pending_bytes, previous.pending_bytes, next.pending_bytes);
    bytes(lfc_stats_.resident_bytes, previous.resident_bytes, next.resident_bytes);
    if (next.registered) lfc_stats_records_[key] = next;
    else if (previous_it != lfc_stats_records_.end()) lfc_stats_records_.erase(previous_it);
}

void GigaVoxel::UpdateLFCStats() {
    lfc_stats_.pending_requests = lfc_payload_pending_;
    lfc_stats_.rt_instances_revision = lfc_rt_instances_revision_;
    lfc_stats_.raster_target_nodes = static_cast<uint32_t>(lfc_coverage_[0].GetCutSize());
    lfc_stats_.evictable_nodes = static_cast<uint32_t>(lfc_evictable_keys_.size());
}

const void * GigaVoxel::BindCoverageNode(GigaVoxelLFCNodeKey key, bool rt) const {
    (void)rt;
    return FindLFCNodeByKey(key);
}

static float GetLFCCoverageDistance(GigaVoxelLFCNodeKey key, const glm::dvec3 & view_position) {
    const auto box = GetGigaVoxelLFCNodeLocalAABB(key);
    const glm::dvec3 delta = glm::max(glm::max(glm::dvec3(box.min) - view_position,
        view_position - glm::dvec3(box.max)), glm::dvec3(0.0));
    return static_cast<float>(glm::length(delta));
}

GigaVoxelLFCCoverageInput GigaVoxel::GetCoverageInput(
    GigaVoxelLFCNodeKey key, bool rt, const void * binding, bool binding_initialized) const {
    GigaVoxelLFCCoverageInput input;
    const auto * node = binding_initialized ? static_cast<const LFCNodeRecord *>(binding)
        : FindLFCNodeByKey(key);
    input.registered = node != nullptr;
    input.non_empty = !node || node->desc.non_empty;
    input.child_mask = node ? node->desc.child_mask : 0;
    if (node) {
        input.mesh_empty = node->current_mesh_valid ? node->current_mesh_empty
            : node->host_mesh_valid && node->stream.Host().IsEmpty();
        if (node->effective_empty && input.mesh_empty) input.non_empty = false;
        input.has_external_coverage = node->external_coverage[rt] != 0;
    } else {
        const auto external = lfc_exact_coverage_counts_[rt].find(key);
        input.has_external_coverage = external != lfc_exact_coverage_counts_[rt].end()
            && external->second != 0;
    }
    input.externally_covered = key.level == 0 && input.has_external_coverage;
    if (node) {
        const bool blas_ready = !rt || node->current_mesh_empty
            || (node->stream.current && node->stream.current->blas);
        input.ready = !input.non_empty || (node->current_mesh_valid && blas_ready
            && node->current_source_revision >= node->desc.source_revision);
        input.drawable = input.non_empty && !input.externally_covered && node->current_mesh_valid
            && !node->current_mesh_empty && node->stream.current && blas_ready;
    }
    input.distance_to_view = GetLFCCoverageDistance(key, lfc_local_view_position_);
    return input;
}

float GigaVoxel::GetCoverageDistance(GigaVoxelLFCNodeKey key, bool rt, const void * binding) const {
    (void)rt;
    (void)binding;
    return GetLFCCoverageDistance(key, lfc_local_view_position_);
}

bool GigaVoxel::IsCoverageOccluded(GigaVoxelLFCNodeKey key, bool rt) const {
    if (rt || !lfc_active_occlusion_query_) return false;
    return lfc_active_occlusion_query_->IsFullyOccluded(GetGigaVoxelLFCNodeLocalAABB(key));
}

void GigaVoxel::SetCoverageRequest(
    GigaVoxelLFCNodeKey key, bool rt, bool needed, float priority, const void * binding,
    bool binding_initialized) {
    auto * node = binding_initialized
        ? const_cast<LFCNodeRecord *>(static_cast<const LFCNodeRecord *>(binding))
        : FindLFCNodeByKey(key);
    // An unregistered key keeps its request state until the node registers.
    auto & state = node ? node->coverage_request : lfc_coverage_requests_[key];
    const bool needed_changed = state.needed[rt] != needed;
    if (needed_changed) lfc_streaming_state_dirty_.insert(key);
    state.needed[rt] = needed;
    state.priority[rt] = priority;
    if (node && node->stream.pending) lfc_streaming_state_dirty_.insert(key);

    const bool registered = node != nullptr;
    const bool non_empty = !node || node->desc.non_empty;
    const uint64_t source_revision = node ? node->desc.source_revision : 0;
    const uint64_t source_fingerprint = node ? node->desc.source_fingerprint : 0;
    const uint64_t host_source_revision = node ? node->host_source_revision : 0;
    const uint64_t host_source_fingerprint = node ? node->host_source_fingerprint : 0;
    const bool host_valid = node && node->host_mesh_valid;
    std::array<bool, 2> externally_covered {};
    if (key.level == 0) {
        for (uint32_t domain = 0; domain < 2; ++domain) {
            if (node) {
                externally_covered[domain] = node->external_coverage[domain] != 0;
                continue;
            }
            const auto external = lfc_exact_coverage_counts_[domain].find(key);
            externally_covered[domain] = external != lfc_exact_coverage_counts_[domain].end()
                && external->second != 0;
        }
    }
    if (!needed_changed && state.signature_valid
        && state.registered == registered && state.non_empty == non_empty
        && state.source_revision == source_revision
        && state.source_fingerprint == source_fingerprint
        && state.host_source_revision == host_source_revision
        && state.host_source_fingerprint == host_source_fingerprint
        && state.host_valid == host_valid
        && state.externally_covered[0] == externally_covered[0]
        && state.externally_covered[1] == externally_covered[1]) {
        return;
    }

    GigaVoxelLFCRequestReasonFlags reasons;
    for (uint32_t domain = 0; domain < 2; ++domain) {
        if (!state.needed[domain] || !non_empty || externally_covered[domain]) continue;
        reasons |= domain ? GigaVoxelLFCRequestReasonFlagBits::kRT
                          : GigaVoxelLFCRequestReasonFlagBits::kRaster;
    }

    GigaVoxelLFCRequest next {key};
    if (reasons.flags != 0) {
        next.minimum_revision = source_revision;
        next.priority = std::max(state.priority[0], state.priority[1]);
        next.reason_mask = reasons;
        next.needs_payload = !host_valid || host_source_revision != source_revision
            || host_source_fingerprint != source_fingerprint;
    }
    state.source_revision = source_revision;
    state.source_fingerprint = source_fingerprint;
    state.host_source_revision = host_source_revision;
    state.host_source_fingerprint = host_source_fingerprint;
    state.registered = registered;
    state.host_valid = host_valid;
    state.non_empty = non_empty;
    state.externally_covered[0] = externally_covered[0];
    state.externally_covered[1] = externally_covered[1];
    state.signature_valid = true;
    const auto previous = lfc_request_states_.find(key);
    if (previous != lfc_request_states_.end() && previous->second.needs_payload && !next.needs_payload) {
        mi_assert(lfc_payload_pending_ > 0, "LFC payload request count underflow.");
        --lfc_payload_pending_;
    } else if ((previous == lfc_request_states_.end() || !previous->second.needs_payload)
        && next.needs_payload) {
        ++lfc_payload_pending_;
    }
    const bool changed = previous == lfc_request_states_.end()
        ? reasons.flags != 0
        : previous->second.reason_mask.flags != reasons.flags
            || previous->second.needs_payload != next.needs_payload
            || previous->second.minimum_revision != next.minimum_revision;
    if (reasons.flags == 0) {
        lfc_request_states_.erase(key);
        if (!node && !state.needed[0] && !state.needed[1]) lfc_coverage_requests_.erase(key);
    } else {
        lfc_request_states_[key] = next;
    }
    if (changed) lfc_request_outbox_[key] = next;
}

void GigaVoxel::OnCoverageCutChanged(GigaVoxelLFCNodeKey key, bool rt, bool cut) {
    lfc_debug_selection_dirty_ = true;
    lfc_streaming_state_dirty_.insert(key);
    const auto exact = lfc_exact_ids_by_node_.find(key);
    if (exact != lfc_exact_ids_by_node_.end()) {
        lfc_exact_dirty_chunks_[rt].insert(exact->second.begin(), exact->second.end());
    }
    auto * node = FindLFCNodeByKey(key);
    if (!node) return;
    if (!cut) {
        DropLFCNode(key, *node, rt);
        return;
    }
    // A node can become cut outside the update ring, when a child is removed.
    // One that already has a payload then draws at once, so its extent never
    // opens up between the removal and the next visit.
    if (GetCoverageInput(key, rt, node, true).drawable) MaintainLFCNode(key, *node, rt);
}

void GigaVoxel::OnCoverageVisited(GigaVoxelLFCNodeKey key, bool rt) {
    if (auto * node = FindLFCNodeByKey(key)) MaintainLFCNode(key, *node, rt);
}

void GigaVoxel::OnCoverageNodeEmpty(GigaVoxelLFCNodeKey key, bool rt) {
    (void)rt;
    auto * node = FindLFCNodeByKey(key);
    if (!node || node->effective_empty) return;
    node->effective_empty = true;
    lfc_debug_selection_dirty_ = true;
    lfc_streaming_state_dirty_.insert(key);
}

void GigaVoxel::OnLFCContentAppeared(GigaVoxelLFCNodeKey key) {
    // The node's own emptiness was an inference from its children.
    if (auto * node = FindLFCNodeByKey(key); node && node->effective_empty) {
        node->effective_empty = false;
        lfc_streaming_state_dirty_.insert(key);
    }
    GigaVoxelLFCNodeKey top = key;
    for (GigaVoxelLFCNodeKey current = key; current.level < kGigaVoxelLFCMaxLevel;) {
        current = GetGigaVoxelLFCParentKey(current);
        auto * node = FindLFCNodeByKey(current);
        if (!node || !node->effective_empty) break;
        node->effective_empty = false;
        lfc_streaming_state_dirty_.insert(current);
        top = current;
    }
    // A node under a refined parent is not asked for any more. It joins the
    // cut itself, so its extent is covered while its payload streams in.
    for (uint32_t domain = 0; domain < 2; ++domain) lfc_coverage_[domain].Cover(top, domain != 0, *this);
}

namespace {

void ShiftLFCStat(uint32_t & value, int delta) {
    value = static_cast<uint32_t>(static_cast<int64_t>(value) + delta);
}

// How many evictable nodes one victim choice compares.
constexpr uint32_t kLFCEvictableSample = 16;

} // namespace

void GigaVoxel::SyncLFCEvictable(GigaVoxelLFCNodeKey key, LFCNodeRecord & node) {
    const bool evictable = node.stream.current && !node.stream.residency_required;
    const uint32_t index = node.evictable_index;
    if (evictable) {
        if (index == kNotLFCEvictable) {
            node.evictable_index = static_cast<uint32_t>(lfc_evictable_keys_.size());
            lfc_evictable_keys_.push_back(key);
        }
        return;
    }
    if (index == kNotLFCEvictable) return;
    mi_assert(index < lfc_evictable_keys_.size() && lfc_evictable_keys_[index] == key,
              "The evictable position of an LFC node does not lead to its key.");
    node.evictable_index = kNotLFCEvictable;
    EraseLFCEvictableAt(index);
}

void GigaVoxel::EraseLFCEvictableAt(uint32_t index) {
    auto & keys = lfc_evictable_keys_;
    mi_assert(index < keys.size(), "An evictable position is out of range.");
    const uint32_t last = static_cast<uint32_t>(keys.size() - 1);
    if (index != last) {
        keys[index] = keys[last];
        // The node of the key that moved learns its new position.
        if (auto * moved = FindLFCNodeByKey(keys[index])) moved->evictable_index = index;
    }
    keys.pop_back();
}

uint32_t GigaVoxel::PickLFCEvictableVictim() const {
    const uint32_t count = static_cast<uint32_t>(lfc_evictable_keys_.size());
    uint32_t victim = kNotLFCEvictable;
    float farthest = -1.0f;
    for (uint32_t i = 0; i < kLFCEvictableSample && i < count; ++i) {
        const uint32_t index = (lfc_evictable_cursor_ + i) % count;
        const float distance = GetLFCCoverageDistance(lfc_evictable_keys_[index], lfc_local_view_position_);
        if (distance > farthest) {
            farthest = distance;
            victim = index;
        }
    }
    return victim;
}

bool GigaVoxel::EvictLFCDevicePayloads(size_t & device_bytes, size_t limit, uint32_t & evictions) {
    while (device_bytes > limit) {
        if (evictions >= lfc_config_.max_device_evictions_per_frame) return false;
        const uint32_t index = PickLFCEvictableVictim();
        if (index == kNotLFCEvictable) return false;
        const auto key = lfc_evictable_keys_[index];
        auto * node = FindLFCNodeByKey(key);
        if (!node || !node->stream.current || node->stream.residency_required
            || node->evictable_index != index) {
            // An entry whose node changed without passing the list is dropped.
            mi_assert(false, "An LFC node is listed as evictable but is not.");
            if (node && node->evictable_index == index) node->evictable_index = kNotLFCEvictable;
            EraseLFCEvictableAt(index);
            continue;
        }
        auto & stream = node->stream;
        const size_t bytes = GetLFCPayloadBudgetBytes(stream.current->source_bytes,
            stream.current->blas ? stream.current->blas->GetSize() : 0, ray_traced_);
        ++stream.generation;
        // The retiring of the payload removes the entry. The next choice
        // continues where this one was taken.
        lfc_evictable_cursor_ = index;
        RetireDevicePayload(node->id, stream);
        device_bytes -= std::min(device_bytes, bytes);
        ++evictions;
    }
    return true;
}

uint32_t GigaVoxel::CountLFCEvictableMismatches() const {
    uint32_t mismatches = 0;
    const uint32_t listed = static_cast<uint32_t>(lfc_evictable_keys_.size());
    for (uint32_t index = 0; index < listed; ++index) {
        const auto * node = FindLFCNodeByKey(lfc_evictable_keys_[index]);
        if (!node || node->evictable_index != index || !node->stream.current
            || node->stream.residency_required) {
            ++mismatches;
        }
    }
    const auto scan = [&](const LFCTable & nodes) {
        for (const auto & [key, node] : nodes) {
            const bool evictable = node.stream.current && !node.stream.residency_required;
            const bool is_listed = node.evictable_index != kNotLFCEvictable;
            if (evictable != is_listed
                || (is_listed && node.evictable_index >= lfc_evictable_keys_.size())) {
                ++mismatches;
            }
        }
    };
    scan(lfc_nodes_);
    scan(lfc_empty_nodes_);
    return mismatches;
}

void GigaVoxel::MaintainLFCNode(GigaVoxelLFCNodeKey key, LFCNodeRecord & node, bool rt) {
    const auto input = GetCoverageInput(key, rt, &node, true);
    const bool unresolved = input.non_empty && !input.externally_covered && !input.ready;
    if (node.counted_unresolved[rt] != unresolved) {
        node.counted_unresolved[rt] = unresolved;
        ShiftLFCStat(rt ? lfc_stats_.rt_unresolved_by_level[key.level]
                        : lfc_stats_.raster_unresolved_by_level[key.level], unresolved ? 1 : -1);
        ShiftLFCStat(rt ? lfc_stats_.rt_fallback_nodes : lfc_stats_.raster_fallback_nodes,
                     unresolved ? 1 : -1);
    }
    node.stream.distance_to_camera = input.distance_to_view;
    node.required = true;
    node.last_required_frame = RHI::Get().GetFrameIndex();
    TryRestoreLFCHost(node);
    node.stream.residency_required = true;
    SyncLFCEvictable(key, node);
    bool visible = input.drawable;
    if (!rt && visible) visible = IsGigaVoxelLFCAABBVisible(GetGigaVoxelLFCNodeLocalAABB(key), lfc_local_view_);
    SetLFCNodeVisible(key, node, rt, visible);
    if (IsLFCUploadUnsettled(node)) lfc_streaming_active_.insert(key);
}

void GigaVoxel::RefreshLFCCutNode(GigaVoxelLFCNodeKey key, LFCNodeRecord & node) {
    for (uint32_t domain = 0; domain < 2; ++domain) {
        if (lfc_coverage_[domain].IsCut(key)) MaintainLFCNode(key, node, domain != 0);
    }
}

void GigaVoxel::DropLFCNode(GigaVoxelLFCNodeKey key, LFCNodeRecord & node, bool rt) {
    if (node.counted_unresolved[rt]) {
        node.counted_unresolved[rt] = false;
        ShiftLFCStat(rt ? lfc_stats_.rt_unresolved_by_level[key.level]
                        : lfc_stats_.raster_unresolved_by_level[key.level], -1);
        ShiftLFCStat(rt ? lfc_stats_.rt_fallback_nodes : lfc_stats_.raster_fallback_nodes, -1);
    }
    SetLFCNodeVisible(key, node, rt, false);
}

void GigaVoxel::SetLFCNodeVisible(GigaVoxelLFCNodeKey key, LFCNodeRecord & node, bool rt, bool visible) {
    bool & flag = rt ? node.rt_visible : node.raster_visible;
    if (flag == visible) return;
    flag = visible;
    if (rt) {
        MarkRTInstanceDirty(node.id);
        ++lfc_rt_instances_revision_;
    } else {
        MarkRasterDrawDirty(node.id);
    }
    ShiftLFCStat(rt ? lfc_stats_.rt_nodes : lfc_stats_.raster_nodes, visible ? 1 : -1);
    ShiftLFCStat(rt ? lfc_stats_.rt_by_level[key.level] : lfc_stats_.raster_by_level[key.level],
                 visible ? 1 : -1);
}

bool GigaVoxel::IsLFCUploadUnsettled(const LFCNodeRecord & node) {
    return node.stream.pending || (node.stream.residency_required && node.host_mesh_valid
        && (!node.current_mesh_valid || node.current_mesh_revision != node.stream.Host().revision));
}

GigaVoxelLFCNodeKey GigaVoxel::FindRegisteredLFCAncestor(GigaVoxelLFCNodeKey key) const {
    while (key.level < kGigaVoxelLFCMaxLevel) {
        key = GetGigaVoxelLFCParentKey(key);
        if (FindLFCNodeByKey(key)) return key;
    }
    return {{0, 0, 0}, UINT8_MAX};
}

static bool IsLFCDescendant(GigaVoxelLFCNodeKey ancestor, GigaVoxelLFCNodeKey key) {
    if (ancestor.level < key.level) return false;
    while (key.level < ancestor.level) key = GetGigaVoxelLFCParentKey(key);
    return key == ancestor;
}

void GigaVoxel::LinkLFCRegistration(GigaVoxelLFCNodeKey key) {
    if (lfc_registered_parent_.contains(key) || lfc_root_set_.contains(key)) return;
    const auto parent = FindRegisteredLFCAncestor(key);
    const bool has_parent = parent.level != UINT8_MAX;
    auto & siblings = has_parent ? lfc_registered_children_[parent] : lfc_root_set_;
    std::vector<GigaVoxelLFCNodeKey> reparent;
    for (const auto & sibling : siblings) {
        if (sibling != key && IsLFCDescendant(key, sibling)) reparent.push_back(sibling);
    }
    for (const auto child : reparent) {
        if (has_parent) lfc_registered_children_[parent].erase(child);
        else lfc_root_set_.erase(child);
        lfc_registered_children_[key].insert(child);
        lfc_registered_parent_[child] = key;
    }
    if (has_parent) {
        lfc_registered_parent_[key] = parent;
        lfc_registered_children_[parent].insert(key);
    } else {
        lfc_root_set_.insert(key);
    }
}

void GigaVoxel::UnlinkLFCRegistration(GigaVoxelLFCNodeKey key) {
    const auto parent_it = lfc_registered_parent_.find(key);
    const bool has_parent = parent_it != lfc_registered_parent_.end();
    const auto parent = has_parent ? parent_it->second : GigaVoxelLFCNodeKey {};
    if (has_parent) {
        lfc_registered_children_[parent].erase(key);
        lfc_registered_parent_.erase(parent_it);
    } else {
        lfc_root_set_.erase(key);
    }
    const auto children_it = lfc_registered_children_.find(key);
    if (children_it != lfc_registered_children_.end()) {
        const std::vector children(children_it->second.begin(), children_it->second.end());
        lfc_registered_children_.erase(children_it);
        for (const auto child : children) {
            if (has_parent) {
                lfc_registered_parent_[child] = parent;
                lfc_registered_children_[parent].insert(child);
            } else {
                lfc_registered_parent_.erase(child);
                lfc_root_set_.insert(child);
            }
        }
    }
}

void GigaVoxel::SyncExactLFCCoverage(GigaVoxelChunkId id) {
    const auto record = chunk_records_.find(id);
    std::array<bool, 2> next {
        record != chunk_records_.end() && record->second.current != nullptr,
        record != chunk_records_.end() && record->second.current && record->second.current->blas
    };
    const auto previous_it = lfc_exact_coverage_state_.find(id);
    const std::array<bool, 2> previous = previous_it == lfc_exact_coverage_state_.end()
        ? std::array<bool, 2> {} : previous_it->second;
    if (previous == next) return;
    mi_assert(record != chunk_records_.end(), "Exact coverage sync requires the chunk record.");
    const auto coord = record->second.coord;
    GigaVoxelLFCNodeKey key {coord, 0};
    while (true) {
        const bool was_present = previous[0] || previous[1];
        const bool present = next[0] || next[1];
        if (was_present != present) {
            if (present) lfc_exact_ids_by_node_[key].insert(id);
            else {
                const auto bucket = lfc_exact_ids_by_node_.find(key);
                if (bucket != lfc_exact_ids_by_node_.end()) {
                    bucket->second.erase(id);
                    if (bucket->second.empty()) lfc_exact_ids_by_node_.erase(bucket);
                }
            }
        }
        auto * lfc_node = FindLFCNodeByKey(key);
        for (uint32_t domain = 0; domain < 2; ++domain) {
            if (previous[domain] == next[domain]) continue;
            auto & counts = lfc_exact_coverage_counts_[domain];
            if (next[domain]) {
                ++counts[key];
                if (lfc_node) ++lfc_node->external_coverage[domain];
            } else {
                const auto count = counts.find(key);
                mi_assert(count != counts.end() && count->second > 0, "Exact coverage count underflow.");
                if (--count->second == 0) counts.erase(count);
                if (lfc_node) {
                    mi_assert(lfc_node->external_coverage[domain] > 0,
                        "Node exact coverage count underflow.");
                    --lfc_node->external_coverage[domain];
                }
            }
            lfc_exact_dirty_chunks_[domain].insert(id);
        }
        if (key.level == kGigaVoxelLFCMaxLevel) break;
        key = GetGigaVoxelLFCParentKey(key);
    }
    if (next[0] || next[1]) lfc_exact_coverage_state_[id] = next;
    else lfc_exact_coverage_state_.erase(id);
    lfc_debug_selection_dirty_ = true;
}

bool GigaVoxel::IsExactLFCSuppressed(GigaVoxelLFCNodeKey leaf, bool rt) const {
    auto key = leaf;
    while (key.level < kGigaVoxelLFCMaxLevel) {
        key = GetGigaVoxelLFCParentKey(key);
        if (lfc_coverage_[rt].IsCut(key)) return true;
    }
    return false;
}

void GigaVoxel::SyncPayloadBounds(GigaVoxelChunkId id) {
    const auto * record = FindChunkRecord(id);
    // An empty LFC mesh has no device payload, so `current` is exactly what draws.
    const bool present = record && record->current;
    const bool member = lfc_payload_bounds_members_.contains(id);
    mi_assert(present == member || record, "A chunk left its record with a payload in the bounds tree.");
    if (present == member || !record) return;
    GigaVoxelLFCNodeKey key;
    if (const auto lfc = lfc_id_to_key_.find(id); lfc != lfc_id_to_key_.end()) key = lfc->second;
    else key = {record->coord, 0};
    if (present) {
        lfc_payload_bounds_tree_.Insert(key);
        lfc_payload_bounds_members_.insert(id);
    } else {
        lfc_payload_bounds_tree_.Remove(key);
        lfc_payload_bounds_members_.erase(id);
    }
    lfc_payload_bounds_dirty_ = true;
}

void GigaVoxel::MaterializeLFCDebugSelections() const {
    if (!lfc_debug_selection_dirty_) return;
    lfc_raster_target_selection_.clear();
    lfc_rt_target_selection_.clear();
    lfc_raster_selection_.clear();
    lfc_rt_selection_.clear();
    lfc_raster_unresolved_.clear();
    lfc_rt_unresolved_.clear();
    for (uint32_t domain = 0; domain < 2; ++domain) {
        auto & target = domain ? lfc_rt_target_selection_ : lfc_raster_target_selection_;
        auto & selection = domain ? lfc_rt_selection_ : lfc_raster_selection_;
        auto & unresolved = domain ? lfc_rt_unresolved_ : lfc_raster_unresolved_;
        lfc_coverage_[domain].ForEachCutWithBinding([&](GigaVoxelLFCNodeKey key, const void * binding) {
            target.push_back(key);
            const auto input = GetCoverageInput(key, domain, binding);
            if (input.non_empty && !input.externally_covered && !input.ready) unresolved.push_back(key);
            const auto * node = FindLFCNodeByKey(key);
            if (node && (domain ? node->rt_visible : node->raster_visible)) selection.push_back(key);
        });
        std::sort(target.begin(), target.end(), KeyLess);
        std::sort(selection.begin(), selection.end(), KeyLess);
        std::sort(unresolved.begin(), unresolved.end(), KeyLess);
    }
    lfc_debug_selection_dirty_ = false;
}

const std::vector<GigaVoxelLFCNodeKey> & GigaVoxel::GetLFCRasterSelection() const {
    MaterializeLFCDebugSelections();
    return lfc_raster_selection_;
}

const std::vector<GigaVoxelLFCNodeKey> & GigaVoxel::GetLFCRTSelection() const {
    MaterializeLFCDebugSelections();
    return lfc_rt_selection_;
}
const std::vector<GigaVoxelLFCNodeKey> & GigaVoxel::GetLFCRasterTargetSelection() const {
    MaterializeLFCDebugSelections();
    return lfc_raster_target_selection_;
}
const std::vector<GigaVoxelLFCNodeKey> & GigaVoxel::GetLFCRTTargetSelection() const {
    MaterializeLFCDebugSelections();
    return lfc_rt_target_selection_;
}
const std::vector<GigaVoxelLFCNodeKey> & GigaVoxel::GetLFCRasterUnresolved() const {
    MaterializeLFCDebugSelections();
    return lfc_raster_unresolved_;
}
const std::vector<GigaVoxelLFCNodeKey> & GigaVoxel::GetLFCRTUnresolved() const {
    MaterializeLFCDebugSelections();
    return lfc_rt_unresolved_;
}

void GigaVoxel::TickLFCStreaming(RendererView * view, const Transform & instance_transform) {
    if (!view || lfc_root_set_.empty()) {
        for (auto & nodes : {&lfc_nodes_, &lfc_empty_nodes_}) {
            for (auto & [key, node] : *nodes) {
                DropLFCNode(key, node, false);
                DropLFCNode(key, node, true);
                node.coverage_request = {};
                node.required = false;
                node.stream.residency_required = false;
                SyncLFCEvictable(key, node);
            }
        }
        lfc_coverage_[0].Reset();
        lfc_coverage_[1].Reset();
        for (const auto & [key, request] : lfc_request_states_) {
            lfc_request_outbox_[key] = GigaVoxelLFCRequest{key};
        }
        lfc_request_states_.clear();
        lfc_coverage_requests_.clear();
        lfc_payload_pending_ = 0;
        for (const auto & [id, record] : chunk_records_) {
            MarkRasterDrawDirty(id);
            MarkRTInstanceDirty(id);
        }
        lfc_raster_suppressed_exact_.clear();
        lfc_rt_suppressed_exact_.clear();
        lfc_debug_selection_dirty_ = true;
        ++lfc_rt_instances_revision_;
        UpdateLFCStats();
        lfc_stats_.device_evictions = 0;
        return;
    }
    const uint64_t frame = RHI::Get().GetFrameIndex();
    if (lfc_last_streaming_tick_frame_ == frame) return;
    lfc_last_streaming_tick_frame_ = frame;

    const bool instance_unchanged = lfc_last_occlusion_transform_valid_
        && lfc_last_occlusion_transform_.position == instance_transform.position
        && lfc_last_occlusion_transform_.rotation == instance_transform.rotation
        && lfc_last_occlusion_transform_.scale == instance_transform.scale;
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
    local_view = PrepareGigaVoxelLFCView(local_view);
    lfc_local_view_ = local_view;
    lfc_local_view_position_ = local_view.position;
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

    const auto & depth_snapshot = view->raster_depth_bounds_snapshot_;
    RasterDepthBoundsOcclusionQuery occlusion_query(depth_snapshot, instance_transform.GetToWorldTransformMatrix());
    const glm::uvec2 expected_depth_dimensions {(view->film_width_ + 3) / 4, (view->film_height_ + 3) / 4};
    const bool occlusion_usable = CVar_GigaVoxelLFCRasterOcclusion.Get() && !force_lfc_residency_
        && depth_snapshot.valid && frame >= 2 && depth_snapshot.frame_index == frame - 2
        && depth_snapshot.dimensions == expected_depth_dimensions
        && depth_snapshot.camera == view->camera_ && instance_unchanged;
    lfc_active_occlusion_query_ = occlusion_usable ? &occlusion_query : nullptr;
    lfc_roots_scratch_.assign(lfc_root_set_.begin(), lfc_root_set_.end());
    lfc_tick_candidates_.clear();
    lfc_tick_victims_.clear();

    const auto resolve_start = std::chrono::steady_clock::now();
    lfc_coverage_[0].Update(lfc_roots_scratch_, raster_split_distances, lfc_config_.raster_hysteresis,
        lfc_config_.max_cut_visits_per_frame, lfc_config_.forced_lod_gap, false, *this);
    lfc_active_occlusion_query_ = nullptr;
    lfc_coverage_[1].Update(lfc_roots_scratch_, rt_split_distances, lfc_config_.rt_hysteresis,
        lfc_config_.max_cut_visits_per_frame, lfc_config_.forced_lod_gap, true, *this);
    view->cpu_profile_.giga_voxel_lfc_cut_update_ms += std::chrono::duration<float, std::milli>(
        std::chrono::steady_clock::now() - resolve_start).count();
    for (const auto & coverage : lfc_coverage_) {
        const auto & stats = coverage.GetFrameStats();
        view->cpu_profile_.giga_voxel_lfc_cut_visits += stats.cut_visits;
        view->cpu_profile_.giga_voxel_lfc_merge_candidates += stats.merge_candidates;
        view->cpu_profile_.giga_voxel_lfc_split_transactions += stats.split_transactions;
        view->cpu_profile_.giga_voxel_lfc_merge_transactions += stats.merge_transactions;
        view->cpu_profile_.giga_voxel_lfc_forced_split_transactions += stats.forced_split_transactions;
        view->cpu_profile_.giga_voxel_lfc_forced_merge_transactions += stats.forced_merge_transactions;
    }

    for (uint32_t domain = 0; domain < 2; ++domain) {
        auto & suppressed = domain ? lfc_rt_suppressed_exact_ : lfc_raster_suppressed_exact_;
        bool revision_changed = false;
        for (const auto id : lfc_exact_dirty_chunks_[domain]) {
            const auto record = chunk_records_.find(id);
            if (record == chunk_records_.end() || !record->second.current) continue;
            const GigaVoxelLFCNodeKey leaf {record->second.coord, 0};
            const bool next = IsExactLFCSuppressed(leaf, domain);
            const bool previous = suppressed.contains(leaf);
            if (next == previous) continue;
            if (next) suppressed.insert(leaf);
            else suppressed.erase(leaf);
            if (domain) MarkRTInstanceDirty(id);
            else MarkRasterDrawDirty(id);
            revision_changed = true;
        }
        lfc_exact_dirty_chunks_[domain].clear();
        if (domain && revision_changed) ++lfc_rt_instances_revision_;
    }

    const auto visibility_start = std::chrono::steady_clock::now();
    if (force_lfc_residency_) {
        // UpdateOnDevice is a synchronous diagnostic path. It explicitly asks
        // for every host version, including nodes outside the current cut.
        for (auto & [key, node] : lfc_nodes_) {
            TryRestoreLFCHost(node);
            node.stream.residency_required = node.host_mesh_valid;
            SyncLFCEvictable(key, node);
            if (IsLFCUploadUnsettled(node)) lfc_streaming_active_.insert(key);
        }
    }
    // Only the nodes whose cut membership, request or streaming state changed
    // are revisited here. Every cut node is maintained by the update ring
    // within one of its rounds, so nothing walks the whole cut per frame.
    for (const auto key : lfc_streaming_state_dirty_) {
        auto * node = FindLFCNodeByKey(key);
        if (!node) continue;
        bool selected = false;
        for (uint32_t domain = 0; domain < 2; ++domain) selected |= lfc_coverage_[domain].IsCut(key);
        const bool requested = node->coverage_request.needed[0] || node->coverage_request.needed[1];
        const bool required = selected || requested;
        node->required = required;
        node->stream.residency_required = required || (force_lfc_residency_ && node->host_mesh_valid);
        SyncLFCEvictable(key, *node);
        if (required) {
            node->last_required_frame = frame;
            TryRestoreLFCHost(*node);
        }
        if (selected) {
            RefreshLFCCutNode(key, *node);
        } else if (IsLFCUploadUnsettled(*node)) {
            lfc_streaming_active_.insert(key);
        }
    }
    lfc_streaming_state_dirty_.clear();
    view->cpu_profile_.giga_voxel_lfc_visibility_ms += std::chrono::duration<float, std::milli>(
        std::chrono::steady_clock::now() - visibility_start).count();
    const auto upload_start = std::chrono::steady_clock::now();
    lfc_tick_publish_.clear();
    for (auto it = lfc_streaming_active_.begin(); it != lfc_streaming_active_.end();) {
        const GigaVoxelLFCNodeKey key = *it;
        auto * node = FindLFCNodeByKey(key);
        // Settled, removed or no longer required uploads leave the set.
        if (!node || !IsLFCUploadUnsettled(*node)) {
            it = lfc_streaming_active_.erase(it);
            continue;
        }
        ++it;
        auto & stream = node->stream;
        stream.distance_to_camera = GetLFCCoverageDistance(key, lfc_local_view_position_);
        if (!stream.pending) {
            lfc_tick_candidates_.push_back(node);
            continue;
        }
        // In-flight uploads are polled wherever their nodes are.
        SyncLFCNodeStats(key);
        if (!IsChunkUploadComplete(stream)) continue;
        if (stream.pending_generation != stream.generation || !stream.residency_required) {
            // A result that is stale or no longer required is dropped.
            stream.pending = {};
            stream.upload = {};
            stream.stream_state = node->current_mesh_valid ? GigaVoxelDeviceStreamState::kResident
                : GigaVoxelDeviceStreamState::kHostOnly;
            SyncLFCNodeStats(key);
        } else {
            lfc_tick_publish_.push_back(node);
        }
    }
    std::sort(lfc_tick_publish_.begin(), lfc_tick_publish_.end(), [](const auto * a, const auto * b) {
        return a->stream.distance_to_camera < b->stream.distance_to_camera;
    });
    uint32_t published = 0;
    for (auto * node : lfc_tick_publish_) {
        if (published >= lfc_config_.max_blas_builds_per_frame) break;
        auto payload = node->stream.pending;
        const auto key = lfc_id_to_key_.find(node->id);
        PublishDevicePayload(node->id, node->stream, std::move(payload));
        // The new payload draws in this frame, in every domain the node is cut in.
        if (key != lfc_id_to_key_.end()) RefreshLFCCutNode(key->second, *node);
        ++published;
    }

    UpdateLFCStats();
    size_t device_bytes = lfc_stats_.resident_bytes + lfc_stats_.pending_bytes;
    uint32_t retirements = 0;
    // Over the limit, the farthest evictable payloads leave. The upload loop
    // below draws from the same list when a required upload does not fit, so
    // neither path walks the nodes.
    (void)EvictLFCDevicePayloads(device_bytes, lfc_config_.device_budget_bytes, retirements);
    size_t host_bytes = lfc_stats_.host_bytes;
    if (host_bytes > lfc_config_.host_budget_bytes) {
        lfc_tick_victims_.clear();
        for (const auto & key : lfc_host_payload_keys_) {
            auto * node = FindLFCNodeByKey(key);
            if (node && !node->stream.residency_required) {
                node->stream.distance_to_camera = GetLFCCoverageDistance(key, lfc_local_view_position_);
                lfc_tick_victims_.push_back(node);
            }
        }
        std::sort(lfc_tick_victims_.begin(), lfc_tick_victims_.end(), [](const auto * a, const auto * b) {
            return a->stream.distance_to_camera > b->stream.distance_to_camera;
        });
        uint32_t evictions = 0;
        for (auto * node : lfc_tick_victims_) {
            if (host_bytes <= lfc_config_.host_budget_bytes
                || evictions >= lfc_config_.max_host_evictions_per_frame) break;
            host_bytes -= std::min(host_bytes, node->stream.Host().GetSourceBytes());
            RetireLFCHost(*node);
            ++evictions;
        }
    }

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
        if (stream.pending || !stream.residency_required || !node->host_mesh_valid
            || (node->current_mesh_valid && node->current_mesh_revision == stream.Host().revision)) continue;
        if (!may_start || uploads >= lfc_config_.max_uploads_per_frame
            || upload_bytes >= lfc_config_.max_upload_bytes_per_frame) break;
        if (stream.Host().IsEmpty()) {
            const auto key = lfc_id_to_key_.find(node->id);
            if (key == lfc_id_to_key_.end()) continue;
            GigaVoxelHostMesh mesh = stream.Host();
            (void)UploadLFC_Async(key->second, std::move(mesh));
            continue;
        }
        const size_t bytes = stream.Host().GetSourceBytes();
        if (uploads > 0 && upload_bytes + bytes > lfc_config_.max_upload_bytes_per_frame) continue;
        const size_t budgeted_bytes = GetLFCPayloadBudgetBytes(bytes, 0, ray_traced_);
        // A required upload makes room for itself: payloads of nodes that are
        // no longer required leave now, instead of the upload waiting for a
        // tick that happens to run over the budget.
        if (budgeted_bytes > lfc_config_.device_budget_bytes) continue;
        if (device_bytes > lfc_config_.device_budget_bytes - budgeted_bytes
            && !EvictLFCDevicePayloads(device_bytes, lfc_config_.device_budget_bytes - budgeted_bytes,
                                       retirements)) {
            continue;
        }
        const auto key = lfc_id_to_key_.find(node->id);
        if (key == lfc_id_to_key_.end()) continue;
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
    view->cpu_profile_.giga_voxel_lfc_upload_ms += std::chrono::duration<float, std::milli>(
        std::chrono::steady_clock::now() - upload_start).count();

    lfc_stats_.raster_occlusion_queries = occlusion_query.query_count;
    lfc_stats_.raster_occluded_nodes = occlusion_query.occluded_count;
    lfc_stats_.raster_occlusion_unknown_nodes = occlusion_query.unknown_count;
    if (depth_snapshot.valid && depth_snapshot.frame_index <= frame) {
        lfc_stats_.raster_depth_frame_index = depth_snapshot.frame_index;
        lfc_stats_.raster_depth_frame_age = frame - depth_snapshot.frame_index;
    }
    lfc_debug_selection_dirty_ = true;
    UpdateLFCStats();
    lfc_stats_.device_evictions = retirements;
}

MI_NAMESPACE_END
