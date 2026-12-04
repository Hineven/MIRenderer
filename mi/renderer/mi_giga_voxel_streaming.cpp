/*
 * Created: 2026/11/22
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <renderer/mi_giga_voxel.h>

#include <algorithm>
#include <cfloat>

#include <renderer/mi_async_streamer.h>
#include <renderer/mi_buffer_heap.h>
#include <renderer/mi_renderer.h>
#include <rhi/rhi.h>
#include <rhi/rhi_as.h>
#include <rhi/rhi_buffer.h>

MI_NAMESPACE_BEGIN

namespace {

template<typename T>
std::span<const std::byte> AsBytes(const T & value) {
    return {reinterpret_cast<const std::byte *>(&value), sizeof(T)};
}

template<typename T>
std::span<const std::byte> AsBytes(const std::vector<T> & values) {
    return {reinterpret_cast<const std::byte *>(values.data()), values.size() * sizeof(T)};
}

class StreamingUploadSession final : public RefCounted<> {
public:
    explicit StreamingUploadSession(DeviceBindlessResourceAllocator * allocator) : allocator_(allocator) {}
    ~StreamingUploadSession() override { allocator_->EndGigaVoxelStreamingUpload(); }
private:
    DeviceBindlessResourceAllocator * allocator_;
};

} // namespace

bool GigaVoxel::HasPendingStreaming() const {
    for (const auto & [id, record] : chunk_records_) {
        if (record.pending) return true;
        if (!record.Host().IsEmpty() && record.residency_required
            && (!record.current || record.current->revision != record.Host().revision))
            return true;
    }
    return HasPendingLFCStreaming();
}

GigaVoxel::ChunkRecord & GigaVoxel::EmplaceChunkRecord(GigaVoxelChunkId id) {
    auto [it, inserted] = chunk_records_.try_emplace(id);
    if (inserted) {
        it->second.cache_entry = host_cache_.Acquire(GigaVoxelHostCacheKey::Exact(id));
        it->second.host_revision_counter = it->second.Host().revision;
    }
    return it->second;
}

void GigaVoxel::OnHostMeshChanged(ChunkRecord & record) {
    auto & entry = *record.cache_entry;
    entry.serialized_blas = std::vector<std::byte> {};
    entry.blas_mesh_revision = 0;
    entry.blas_storage_size = 0;
    entry.blas_download_dirty = ray_traced_ && host_cache_.IsEnabled();
    host_cache_.RefreshAccounting(entry);
    host_cache_.Touch(entry);
}

void GigaVoxel::SetHostCacheConfig(const GigaVoxelHostCacheConfig & config) {
    host_cache_.SetConfig(config);
    if (!config.enabled) return;
    const auto admit = [this](ChunkRecord & record) {
        host_cache_.Admit(record.cache_entry);
        if (ray_traced_ && record.cache_entry && !record.cache_entry->HasReadyBLAS()) {
            record.cache_entry->blas_download_dirty = true;
            if (record.current && record.current->blas) QueueBLASDownload(record, record.current->blas.Raw());
        }
    };
    for (auto & [id, record] : chunk_records_) admit(record);
    for (auto & [key, node] : lfc_nodes_) admit(node.stream);
    for (auto & [key, node] : lfc_empty_nodes_) admit(node.stream);
}

GigaVoxel::ChunkRecord * GigaVoxel::FindChunkRecord(GigaVoxelChunkId id) {
    const auto regular = chunk_records_.find(id);
    if (regular != chunk_records_.end()) return &regular->second;
    if (auto * node = FindLFCNode(id)) return &node->stream;
    return nullptr;
}

const GigaVoxel::ChunkRecord * GigaVoxel::FindChunkRecord(GigaVoxelChunkId id) const {
    const auto regular = chunk_records_.find(id);
    if (regular != chunk_records_.end()) return &regular->second;
    if (auto * node = FindLFCNode(id)) return &node->stream;
    return nullptr;
}

GigaVoxel::LFCNodeRecord * GigaVoxel::FindLFCNodeByKey(GigaVoxelLFCNodeKey key) {
    if (auto position = lfc_node_positions_.find(key); position != lfc_node_positions_.end()) {
        return &lfc_nodes_[position->second].second;
    }
    if (auto position = lfc_empty_positions_.find(key); position != lfc_empty_positions_.end()) {
        return &lfc_empty_nodes_[position->second].second;
    }
    return nullptr;
}

const GigaVoxel::LFCNodeRecord * GigaVoxel::FindLFCNodeByKey(GigaVoxelLFCNodeKey key) const {
    if (auto position = lfc_node_positions_.find(key); position != lfc_node_positions_.end()) {
        return &lfc_nodes_[position->second].second;
    }
    if (auto position = lfc_empty_positions_.find(key); position != lfc_empty_positions_.end()) {
        return &lfc_empty_nodes_[position->second].second;
    }
    return nullptr;
}

GigaVoxel::LFCNodeRecord * GigaVoxel::FindLFCNode(GigaVoxelChunkId id) {
    const auto key = lfc_id_to_key_.find(id);
    return key == lfc_id_to_key_.end() ? nullptr : FindLFCNodeByKey(key->second);
}

const GigaVoxel::LFCNodeRecord * GigaVoxel::FindLFCNode(GigaVoxelChunkId id) const {
    const auto key = lfc_id_to_key_.find(id);
    return key == lfc_id_to_key_.end() ? nullptr : FindLFCNodeByKey(key->second);
}

std::pair<GigaVoxel::LFCNodeRecord &, bool> GigaVoxel::EmplaceLFCNode(GigaVoxelLFCNodeKey key, bool empty) {
    auto & positions = empty ? lfc_empty_positions_ : lfc_node_positions_;
    if (const auto position = positions.find(key); position != positions.end()) {
        return {(empty ? lfc_empty_nodes_ : lfc_nodes_)[position->second].second, false};
    }
    auto & nodes = empty ? lfc_empty_nodes_ : lfc_nodes_;
    nodes.emplace_back();
    nodes.back().first = key;
    nodes.back().second.stream.cache_entry = host_cache_.Acquire(GigaVoxelHostCacheKey::LFC(key));
    nodes.back().second.stream.host_revision_counter = nodes.back().second.stream.Host().revision;
    positions.emplace(key, static_cast<uint32_t>(nodes.size() - 1));
    if (empty) ++lfc_empty_by_level_[key.level];
    return {nodes.back().second, true};
}

void GigaVoxel::EraseLFCNodeAt(LFCTable & nodes, LFCPositions & positions, uint32_t index) {
    const auto erased_key = nodes[index].first;
    lfc_coverage_[0].ClearBinding(erased_key);
    lfc_coverage_[1].ClearBinding(erased_key);
    positions.erase(erased_key);
    const uint32_t last = static_cast<uint32_t>(nodes.size() - 1);
    if (index != last) {
        nodes[index] = std::move(nodes[last]);
        positions[nodes[index].first] = index;
        lfc_coverage_[0].ClearBinding(nodes[index].first);
        lfc_coverage_[1].ClearBinding(nodes[index].first);
    }
    nodes.pop_back();
}

void GigaVoxel::EraseLFCNode(GigaVoxelLFCNodeKey key, bool empty) {
    auto & positions = empty ? lfc_empty_positions_ : lfc_node_positions_;
    auto & nodes = empty ? lfc_empty_nodes_ : lfc_nodes_;
    const auto position = positions.find(key);
    if (position == positions.end()) return;
    EraseLFCNodeAt(nodes, positions, position->second);
    if (empty) --lfc_empty_by_level_[key.level];
}

void GigaVoxel::MoveLFCNode(GigaVoxelLFCNodeKey key, bool to_empty) {
    auto & from_positions = to_empty ? lfc_node_positions_ : lfc_empty_positions_;
    auto & from_nodes = to_empty ? lfc_nodes_ : lfc_empty_nodes_;
    auto & to_positions = to_empty ? lfc_empty_positions_ : lfc_node_positions_;
    auto & to_nodes = to_empty ? lfc_empty_nodes_ : lfc_nodes_;
    const auto position = from_positions.find(key);
    if (position == from_positions.end()) return;
    const uint32_t index = position->second;
    auto entry = std::move(from_nodes[index]);
    EraseLFCNodeAt(from_nodes, from_positions, index);
    to_nodes.push_back(std::move(entry));
    to_positions.emplace(key, static_cast<uint32_t>(to_nodes.size() - 1));
    lfc_empty_by_level_[key.level] += to_empty ? 1 : -1;
}

void GigaVoxel::RefreshEmptyChildMask(LFCNodeRecord & node, GigaVoxelLFCNodeKey key) {
    node.empty_child_mask = 0;
    ForEachGigaVoxelLFCChild(key.level, [&](uint32_t child) {
        if (lfc_empty_positions_.contains(GetGigaVoxelLFCChildKey(key, child))) {
            node.empty_child_mask |= 1u << child;
        }
    });
}

void GigaVoxel::RefreshParentEmptyChildMask(GigaVoxelLFCNodeKey key) {
    if (key.level >= kGigaVoxelLFCMaxLevel) return;
    const auto parent_key = GetGigaVoxelLFCParentKey(key);
    const auto parent = lfc_node_positions_.find(parent_key);
    if (parent != lfc_node_positions_.end()) {
        RefreshEmptyChildMask(lfc_nodes_[parent->second].second, parent_key);
    }
}

void GigaVoxel::CancelLFCNodeRequest(LFCNodeRecord & node, GigaVoxelLFCNodeKey key) {
    SetCoverageRequest(key, false, false, 0.0f, &node, true);
    SetCoverageRequest(key, true, false, 0.0f, &node, true);
}

int32_t GigaVoxel::GetLFCLevel(GigaVoxelChunkId id) const {
    const auto key = lfc_id_to_key_.find(id);
    return key == lfc_id_to_key_.end() ? -1 : key->second.level;
}

bool GigaVoxel::IsChunkRasterVisible(GigaVoxelChunkId id) const {
    // An LFC node carries the raster coverage of the last streaming tick.
    if (const auto * node = FindLFCNode(id)) return node->raster_visible;
    const auto * record = FindChunkRecord(id);
    return !record || !lfc_raster_suppressed_exact_.contains({record->coord, 0});
}

bool GigaVoxel::IsChunkRTVisible(GigaVoxelChunkId id) const {
    if (const auto * node = FindLFCNode(id)) return node->rt_visible;
    const auto * record = FindChunkRecord(id);
    return !record || !lfc_rt_suppressed_exact_.contains({record->coord, 0});
}

const std::vector<GigaVoxelSubchunkDrawRange> * GigaVoxel::GetChunkSubchunkDrawRanges(
    GigaVoxelChunkId id) const {
    auto record = FindChunkRecord(id);
    return record && record->current ? &record->current->subchunks.draw_ranges : nullptr;
}

void GigaVoxel::RegisterRTInstance(GigaVoxelInstance * instance) {
    mi_check(std::ranges::find(rt_instance_subscribers_, instance) == rt_instance_subscribers_.end(),
        "GigaVoxel instance subscribed twice.");
    rt_instance_subscribers_.push_back(instance);
}

void GigaVoxel::UnregisterRTInstance(GigaVoxelInstance * instance) {
    std::erase(rt_instance_subscribers_, instance);
}

void GigaVoxel::MarkRTInstanceDirty(GigaVoxelChunkId id) {
    for (auto * instance : rt_instance_subscribers_) instance->MarkRTInstanceDirty(id);
}

void GigaVoxel::MarkRasterDrawDirty(GigaVoxelChunkId id) {
    if (raster_draw_dirty_chunk_set_.insert(id).second) {
        raster_draw_dirty_chunks_.push_back(id);
        ++raster_draw_revision_;
    }
}

std::vector<GigaVoxelChunkId> GigaVoxel::ConsumeRasterDrawDirtyChunks() {
    auto result = std::move(raster_draw_dirty_chunks_);
    raster_draw_dirty_chunks_.clear();
    raster_draw_dirty_chunk_set_.clear();
    return result;
}

GigaVoxelChunkDebugInfo GigaVoxel::GetChunkDebugInfo(GigaVoxelChunkId id) const {
    GigaVoxelChunkDebugInfo info {};
    auto * record = FindChunkRecord(id);
    if (!record) return info;
    info.valid = true;
    const auto * lfc_node = FindLFCNode(id);
    info.device_valid = lfc_node ? lfc_node->current_mesh_valid : record->current != nullptr;
    info.device_empty = lfc_node && lfc_node->current_mesh_valid && lfc_node->current_mesh_empty;
    info.stream_state = record->stream_state;
    info.generation = record->generation;
    info.host_revision = record->Host().revision;
    info.local_aabb = record->current ? record->current->local_aabb : record->Host().local_aabb;
    info.distance_to_camera = record->distance_to_camera;
    info.host_valid = lfc_node ? lfc_node->host_mesh_valid : !record->Host().IsEmpty();
    info.residency_required = record->residency_required;
    info.representation = record->target_representation;
    if (const auto partition = chunk_partitions_.find(id); partition != chunk_partitions_.end()) {
        info.representation = partition->second.representation;
        info.partition_id = partition->second.id;
    }
    if (lfc_node && lfc_node->current_mesh_valid) {
        info.device_revision = lfc_node->current_mesh_revision;
    }
    if (record->current) {
        info.residency = record->current->handle.residency;
        info.device_revision = record->current->revision;
        info.chunk_header_index = record->current->handle.chunk_header_index;
    }
    return info;
}

GigaVoxelUpdateResult GigaVoxel::StartChunkUpload([[maybe_unused]] GigaVoxelChunkId id, ChunkRecord & record) {
    if (record.pending || record.Host().IsEmpty()) return GigaVoxelUpdateResult::kStreamingBusy;
    // A ready cache payload waits for the next restore budget instead of
    // falling back to another BLAS build.
    if (CheckBLASRestore(record) == BLASRestoreStatus::kDeferred) {
        return GigaVoxelUpdateResult::kStreamingBusy;
    }
    auto * allocator = Renderer::Get().GetDeviceAllocator();
    auto * heap = GetGlobalGeometryHeap();
    const auto & host = record.Host();

    TRef<DevicePayload> payload(new DevicePayload());
    payload->revision = host.revision;
    payload->local_aabb = host.local_aabb;
    payload->handle = heap->AllocateChunk(
        static_cast<uint32_t>(host.vertices.size()),
        static_cast<uint32_t>(host.indices.size()), GigaVoxelChunkResidency::kCold);
    if (!payload->handle.valid) {
        return allocator->CanGrowGigaVoxelStreamingBuffers()
            ? GigaVoxelUpdateResult::kOutOfMemory : GigaVoxelUpdateResult::kStreamingGrowthBlocked;
    }
    payload->handle.coord = record.coord;
    payload->handle.material_mode = record.target_representation == GigaVoxelChunkRepresentation::kLFC
        ? GIGA_VOXEL_MATERIAL_MODE_DIRECT_RGB8 : GIGA_VOXEL_MATERIAL_MODE_ATLAS;

    const uint32_t source_subchunk_count = static_cast<uint32_t>(host.subchunk_metadata.size());
    uint32_t subchunk_count = 0;
    for (uint32_t i = 0; i < source_subchunk_count; ++i) {
        const uint32_t v_offset = host.subchunk_vertex_offsets[i];
        const uint32_t i_offset = host.subchunk_index_offsets[i];
        const uint32_t v_end = i + 1 < source_subchunk_count ? host.subchunk_vertex_offsets[i + 1]
            : static_cast<uint32_t>(host.vertices.size());
        const uint32_t i_end = i + 1 < source_subchunk_count ? host.subchunk_index_offsets[i + 1]
            : static_cast<uint32_t>(host.indices.size());
        if (v_end > v_offset && i_end > i_offset) ++subchunk_count;
    }
    payload->subchunks.subchunks_device = GetChunkNonEmptySubchunkMetadataBuffer()
        ->AllocateRefCounted(subchunk_count).first;
    payload->subchunks.materials_device = GetChunkMaterialBuffer()
        ->AllocateRefCounted(static_cast<uint32_t>(host.triangle_materials.size())).first;
    // The arrays grow by replacing their buffers, under the same gate as the
    // geometry heap. A refused growth waits for the gate; a failure with the
    // gate open is final for this attempt.
    if (!payload->subchunks.subchunks_device || !payload->subchunks.materials_device) {
        return allocator->CanGrowGigaVoxelStreamingBuffers()
            ? GigaVoxelUpdateResult::kOutOfMemory : GigaVoxelUpdateResult::kStreamingGrowthBlocked;
    }

    payload->subchunks.subchunks.reserve(subchunk_count);
    payload->subchunks.draw_ranges.reserve(subchunk_count);
    std::vector<GigaVoxelChunkNonEmptySubchunkMetadata> device_meta;
    device_meta.reserve(subchunk_count);
    for (uint32_t i = 0; i < source_subchunk_count; ++i) {
        const uint32_t v_offset = host.subchunk_vertex_offsets[i];
        const uint32_t i_offset = host.subchunk_index_offsets[i];
        const uint32_t v_count = (i + 1 < source_subchunk_count ? host.subchunk_vertex_offsets[i + 1]
            : static_cast<uint32_t>(host.vertices.size())) - v_offset;
        const uint32_t i_count = (i + 1 < source_subchunk_count ? host.subchunk_index_offsets[i + 1]
            : static_cast<uint32_t>(host.indices.size())) - i_offset;
        if (v_count == 0 || i_count == 0) continue;
        const auto & source = host.subchunk_metadata[i];
        payload->subchunks.subchunks.push_back({
            v_offset, v_count, v_count, i_offset, i_count, i_count,
            source.subchunk_index, source.opaque
        });
        payload->subchunks.draw_ranges.push_back({
            v_offset, v_count, i_offset, i_count,
            static_cast<uint32_t>(payload->subchunks.draw_ranges.size())
        });
        GigaVoxelChunkNonEmptySubchunkMetadata meta {};
        meta.SubchunkVertexOffset = v_offset;
        meta.SubchunkIndexOffset = i_offset;
        meta.SubchunkVertexCount = v_count;
        meta.SubchunkIndexCount = i_count;
        device_meta.push_back(meta);
    }
    payload->subchunks.last_update_frame = RHI::Get().GetFrameIndex();

    GigaVoxelChunkHeader header {};
    header.VertexOffset = payload->handle.vertex_offset;
    header.IndexOffset = payload->handle.index_offset;
    header.VertexCount = payload->handle.vertex_count;
    header.IndexCount = payload->handle.index_count;
    header.ChunkOrigin = GigaVoxelChunkWorldOrigin(record.coord);
    const auto meta_offset = payload->subchunks.subchunks_device->GetElementOffset();
    mi_check(meta_offset <= 0x7FFFFFu, "GigaVoxel subchunk metadata offset exceeds the header field.");
    header.NonEmptySubchunkMetadataListOffset_Count = PackNonEmptySubchunkMetadataListOffset_Count(
        meta_offset, subchunk_count);
    header.MaterialTableOffset = payload->subchunks.materials_device->GetElementOffset();
    header.MaterialMode = payload->handle.material_mode;

    const AsyncUploadDesc uploads[] = {
        {{heap->GetGPUVertexBuffer(), payload->handle.vertex_offset * sizeof(GigaVoxelVertex),
          host.vertices.size() * sizeof(GigaVoxelVertex)}, AsBytes(host.vertices)},
        {{heap->GetGPUIndexBuffer(), payload->handle.index_offset * sizeof(uint32_t),
          host.indices.size() * sizeof(uint32_t)}, AsBytes(host.indices)},
        {payload->subchunks.subchunks_device->GetRHI(0), AsBytes(device_meta)},
        {payload->subchunks.materials_device->GetRHI(0), AsBytes(host.triangle_materials)},
        {{heap->GetGPUChunkHeaderBuffer(),
          payload->handle.chunk_header_index * sizeof(GigaVoxelChunkHeader), sizeof(header)}, AsBytes(header)}
    };
    payload->source_bytes = host.vertices.size() * sizeof(GigaVoxelVertex)
        + (host.indices.size() + host.triangle_materials.size()) * sizeof(uint32_t)
        + device_meta.size() * sizeof(GigaVoxelChunkNonEmptySubchunkMetadata)
        + sizeof(GigaVoxelChunkHeader);

    if (!allocator->CanStartGigaVoxelStreamingUpload()) return GigaVoxelUpdateResult::kStreamingGrowthBlocked;
    allocator->BeginGigaVoxelStreamingUpload();
    auto request = Renderer::Get().GetAsyncStreamer().TryUpload(uploads);
    if (!request) {
        allocator->EndGigaVoxelStreamingUpload();
        return GigaVoxelUpdateResult::kStreamingBusy;
    }
    request->AddLifetimeGuard(payload.Raw());
    request->AddLifetimeGuard(TRef<RefCounted<>>(new StreamingUploadSession(allocator)));
    TryRestoreBLAS(record, *payload);
    record.pending = std::move(payload);
    record.upload = std::move(request);
    record.pending_generation = record.generation;
    record.stream_state = GigaVoxelDeviceStreamState::kUploading;
    if (FindLFCNode(id)) {
        const auto key = lfc_id_to_key_.find(id);
        if (key != lfc_id_to_key_.end()) SyncLFCNodeStats(key->second);
    }
    ++streaming_stats_.uploads_started;
    return GigaVoxelUpdateResult::kSuccess;
}

void GigaVoxel::RetireDevicePayload(GigaVoxelChunkId id, ChunkRecord & record) {
    auto * lfc_node = FindLFCNode(id);
    if (!record.current && (!lfc_node || !lfc_node->current_mesh_valid)) return;
    MarkRTInstanceDirty(id);
    if (IsChunkRasterVisible(id) || IsChunkRTVisible(id)) MarkRasterDrawDirty(id);
    chunk_blas_dirty_.erase(id);
    // The handle leaving the index is hot only while its chunk is.
    {
        const auto handle = chunk_handles_.find(id);
        if (handle != chunk_handles_.end()) {
            if (handle->second.residency == GigaVoxelChunkResidency::kHot) --hot_chunk_count_;
            chunk_handles_.erase(handle);
        }
    }
    ReleaseChunkPartition(id);
    record.current = {};
    if (lfc_node) {
        lfc_node->current_mesh_valid = false;
        lfc_node->current_mesh_empty = false;
        lfc_node->current_mesh_revision = 0;
        lfc_node->current_source_revision = 0;
    }
    record.stream_state = record.pending ? GigaVoxelDeviceStreamState::kEvicting
                                         : GigaVoxelDeviceStreamState::kHostOnly;
    if (lfc_node) {
        const auto key = lfc_id_to_key_.find(id);
        if (key != lfc_id_to_key_.end()) {
            lfc_device_payload_keys_.erase(key->second);
            SyncLFCEvictable(key->second, *lfc_node);
        }
    }
    aabb_dirty_ = true;
    if (!lfc_node) {
        SyncExactLFCCoverage(id);
        BumpInstancesRevision();
    } else {
        lfc_debug_selection_dirty_ = true;
        if (const auto key = lfc_id_to_key_.find(id); key != lfc_id_to_key_.end()) {
            SyncLFCNodeStats(key->second);
        }
        if (IsChunkRTVisible(id)) ++lfc_rt_instances_revision_;
    }
    SyncPayloadBounds(id);
    SetDirty();
}

void GigaVoxel::EvictDevice(GigaVoxelChunkId id, ChunkRecord & record) {
    ++record.generation;
    record.residency_required = false;
    RetireDevicePayload(id, record);
    ++streaming_stats_.chunks_evicted;
}

void GigaVoxel::PublishDevicePayload(
    GigaVoxelChunkId id, ChunkRecord & record, TRef<DevicePayload> payload) {
    auto * lfc_node = FindLFCNode(id);
    const uint64_t lfc_source_revision = lfc_node ? lfc_node->pending_source_revision : 0;
    RetireDevicePayload(id, record);
    UpdateChunkPartition(id, record.coord, record.target_representation);
    record.current = std::move(payload);
    chunk_handles_[id] = record.current->handle;
    if (record.current->handle.residency == GigaVoxelChunkResidency::kHot) ++hot_chunk_count_;
    if (record.pending == record.current) {
        record.pending = {};
        record.upload = {};
        if (lfc_node) lfc_node->pending_source_revision = 0;
    }
    if (lfc_node) {
        lfc_node->current_mesh_valid = true;
        lfc_node->current_mesh_empty = false;
        lfc_node->current_mesh_revision = record.current->revision;
        lfc_node->current_source_revision = lfc_source_revision;
    }
    record.stream_state = record.pending ? GigaVoxelDeviceStreamState::kUploading
                                         : GigaVoxelDeviceStreamState::kResident;
    if (lfc_node) {
        const auto key = lfc_id_to_key_.find(id);
        if (key != lfc_id_to_key_.end()) {
            lfc_device_payload_keys_.insert(key->second);
            SyncLFCEvictable(key->second, *lfc_node);
        }
    }
    MarkRTInstanceDirty(id);
    if (!record.current->blas) {
        chunk_blas_dirty_.insert(id);
    }
    aabb_dirty_ = true;
    ++streaming_stats_.uploads_published;
    if (!lfc_node) {
        SyncExactLFCCoverage(id);
        BumpInstancesRevision();
    } else {
        lfc_debug_selection_dirty_ = true;
        if (const auto key = lfc_id_to_key_.find(id); key != lfc_id_to_key_.end()) {
            SyncLFCNodeStats(key->second);
        }
        if (IsChunkRTVisible(id)) ++lfc_rt_instances_revision_;
    }
    if (IsChunkRasterVisible(id) || IsChunkRTVisible(id)) MarkRasterDrawDirty(id);
    SyncPayloadBounds(id);
    SetDirty();
}

void GigaVoxel::RecomputeAABB() {
    aabb_ = AABB::Empty();
    for (const auto & [id, record] : chunk_records_) {
        if (!record.current) continue;
        const glm::vec3 origin = GigaVoxelChunkWorldOrigin(record.coord);
        aabb_.Encapsulate(AABB(record.current->local_aabb.min + origin,
                               record.current->local_aabb.max + origin));
    }
    for (const auto & [key, node] : lfc_nodes_) {
        const auto & record = node.stream;
        if (!record.current) continue;
        const glm::vec3 origin = GigaVoxelChunkWorldOrigin(record.coord);
        aabb_.Encapsulate(AABB(record.current->local_aabb.min + origin,
                               record.current->local_aabb.max + origin));
    }
    aabb_dirty_ = false;
}

void GigaVoxel::UpdateStreamingStats() {
    auto & stats = streaming_stats_;
    stats.host_only_chunks = stats.uploading_chunks = stats.resident_chunks = stats.evicting_chunks = 0;
    stats.resident_vc_chunks = stats.resident_tfc_chunks = 0;
    stats.host_bytes = stats.resident_bytes = stats.pending_bytes = 0;
    for (const auto & [id, record] : chunk_records_) {
        stats.host_bytes += record.Host().GetSourceBytes();
        switch (record.stream_state) {
            case GigaVoxelDeviceStreamState::kHostOnly: ++stats.host_only_chunks; break;
            case GigaVoxelDeviceStreamState::kUploading: ++stats.uploading_chunks; break;
            case GigaVoxelDeviceStreamState::kResident: ++stats.resident_chunks; break;
            case GigaVoxelDeviceStreamState::kEvicting: ++stats.evicting_chunks; break;
        }
        if (record.current) {
            stats.resident_bytes += record.current->source_bytes;
            if (record.current->blas) stats.resident_bytes += record.current->blas->GetSize();
            if (record.partition_is_tfc) ++stats.resident_tfc_chunks;
            else ++stats.resident_vc_chunks;
        }
        if (record.pending) stats.pending_bytes += record.pending->source_bytes;
    }
}

void GigaVoxel::ReplaceHostSubchunk(
    ChunkRecord & record, uint32_t subchunk_index, bool opaque,
    const std::vector<GigaVoxelVertex> & vertices,
    const std::vector<uint32_t> & indices,
    const std::vector<uint32_t> & triangle_materials) {
    GigaVoxelHostMesh updated;
    updated.revision = record.NextHostRevision();
    updated.local_aabb = AABB::Empty();
    for (uint32_t index = 0; index < GIGA_VOXEL_MAX_SUBCHUNKS_PER_CHUNK; ++index) {
        const auto old = std::find_if(record.Host().subchunk_metadata.begin(),
            record.Host().subchunk_metadata.end(), [index](const auto & value) {
                return value.subchunk_index == index;
            });
        const bool replace = index == subchunk_index;
        if (!replace && old == record.Host().subchunk_metadata.end()) continue;

        const uint32_t old_index = old == record.Host().subchunk_metadata.end() ? 0
            : static_cast<uint32_t>(old - record.Host().subchunk_metadata.begin());
        const uint32_t old_v_offset = replace ? 0 : record.Host().subchunk_vertex_offsets[old_index];
        const uint32_t old_i_offset = replace ? 0 : record.Host().subchunk_index_offsets[old_index];
        const uint32_t old_v_offset_end = replace ? 0 : old_index + 1 < record.Host().subchunk_metadata.size()
            ? record.Host().subchunk_vertex_offsets[old_index + 1] : static_cast<uint32_t>(record.Host().vertices.size());
        const uint32_t old_i_offset_end = replace ? 0 : old_index + 1 < record.Host().subchunk_metadata.size()
            ? record.Host().subchunk_index_offsets[old_index + 1] : static_cast<uint32_t>(record.Host().indices.size());
        const uint32_t v_count = replace ? static_cast<uint32_t>(vertices.size()) : old_v_offset_end - old_v_offset;
        const uint32_t i_count = replace ? static_cast<uint32_t>(indices.size()) : old_i_offset_end - old_i_offset;

        updated.subchunk_vertex_offsets.push_back(static_cast<uint32_t>(updated.vertices.size()));
        updated.subchunk_index_offsets.push_back(static_cast<uint32_t>(updated.indices.size()));
        updated.subchunk_metadata.push_back({index, replace ? opaque : old->opaque});
        if (replace) {
            updated.vertices.insert(updated.vertices.end(), vertices.begin(), vertices.end());
            updated.indices.insert(updated.indices.end(), indices.begin(), indices.end());
            updated.triangle_materials.insert(updated.triangle_materials.end(),
                triangle_materials.begin(), triangle_materials.end());
        } else {
            updated.vertices.insert(updated.vertices.end(), record.Host().vertices.begin() + old_v_offset,
                record.Host().vertices.begin() + old_v_offset + v_count);
            updated.indices.insert(updated.indices.end(), record.Host().indices.begin() + old_i_offset,
                record.Host().indices.begin() + old_i_offset + i_count);
            updated.triangle_materials.insert(updated.triangle_materials.end(),
                record.Host().triangle_materials.begin() + old_i_offset / 3,
                record.Host().triangle_materials.begin() + old_i_offset / 3 + i_count / 3);
        }
        const uint32_t first = static_cast<uint32_t>(updated.vertices.size()) - v_count;
        for (uint32_t i = first; i < updated.vertices.size(); ++i)
            updated.local_aabb.Encapsulate(updated.vertices[i].position);
    }
    record.Host() = std::move(updated);
    OnHostMeshChanged(record);
    ++record.generation;
    if (record.current) {
        record.current->revision = record.Host().revision;
        record.current->local_aabb = record.Host().local_aabb;
    }
    aabb_dirty_ = true;
}

void GigaVoxel::TickChunkStreaming(const glm::vec3 & camera_position, const Transform & instance_transform,
                                   RendererViewCpuProfile * cpu_profile) {
    const uint64_t frame = RHI::Get().GetFrameIndex();
    if (last_streaming_tick_frame_ == frame) return;
    last_streaming_tick_frame_ = frame;
    TickBLASCache(cpu_profile);
    streaming_stats_.uploads_started = 0;
    streaming_stats_.uploads_published = 0;
    streaming_stats_.chunks_evicted = 0;
    host_cache_.TrimToBudget();

    const glm::vec3 half_chunk(kGigaVoxelChunkSizeX * 0.5f,
        kGigaVoxelChunkSizeY * 0.5f, kGigaVoxelChunkSizeZ * 0.5f);
    // One pass updates every exact chunk: residency, representation,
    // publication of finished uploads, the TFC byte count and the upload
    // candidates.
    std::vector<std::pair<GigaVoxelChunkId, ChunkRecord *>> candidates;
    size_t tfc_bytes = 0;
    uint32_t published = 0;
    for (auto & [id, record] : chunk_records_) {
        const glm::vec3 center = instance_transform.TransformPoint(
            GigaVoxelChunkWorldOrigin(record.coord) + half_chunk);
        record.distance_to_camera = glm::length(center - camera_position);
        if (streaming_config_.enable_lod) {
            if (record.target_representation == GigaVoxelChunkRepresentation::kVC) {
                if (record.distance_to_camera > streaming_config_.vc_distance
                    + streaming_config_.representation_hysteresis)
                    record.target_representation = GigaVoxelChunkRepresentation::kTFC;
            } else if (record.distance_to_camera < streaming_config_.vc_distance
                - streaming_config_.representation_hysteresis) {
                record.target_representation = GigaVoxelChunkRepresentation::kVC;
            }

            if (record.Host().IsEmpty()) {
                record.residency_required = false;
            } else if (record.target_representation == GigaVoxelChunkRepresentation::kVC) {
                record.residency_required = true;
            } else if (record.current || record.pending) {
                record.residency_required = record.distance_to_camera
                    <= streaming_config_.tfc_distance + streaming_config_.residency_margin;
            } else {
                record.residency_required = record.distance_to_camera <= streaming_config_.tfc_distance;
            }
        } else {
            record.residency_required = !record.Host().IsEmpty();
        }

        if (record.current) {
            bool representation_ready = true;
            if (record.target_representation == GigaVoxelChunkRepresentation::kTFC
                && record.current->handle.residency == GigaVoxelChunkResidency::kHot) {
                representation_ready = DemoteChunkToCold(id);
            }
            // A published chunk has its partition; the record keeps its representation.
            if (representation_ready
                && record.partition_is_tfc != (record.target_representation == GigaVoxelChunkRepresentation::kTFC)) {
                UpdateChunkPartition(id, record.coord, record.target_representation);
                MarkRTInstanceDirty(id);
                BumpInstancesRevision();
                SetDirty();
            }
        }
        if (!record.residency_required && record.current)
            EvictDevice(id, record);

        // A finished upload publishes, up to the per-frame limit. A stale one is dropped.
        if (record.pending && IsChunkUploadComplete(record)) {
            if (record.pending_generation != record.generation || !record.residency_required) {
                record.pending = {};
                record.upload = {};
                record.stream_state = record.current ? GigaVoxelDeviceStreamState::kResident
                                                     : GigaVoxelDeviceStreamState::kHostOnly;
            } else if (published < streaming_config_.max_blas_builds_per_frame) {
                auto payload = record.pending;
                PublishDevicePayload(id, record, std::move(payload));
                ++published;
            }
        }

        if (record.current && record.partition_is_tfc) {
            tfc_bytes += record.current->source_bytes
                + (record.current->blas ? record.current->blas->GetSize() : 0);
        }
        if (record.pending && record.target_representation == GigaVoxelChunkRepresentation::kTFC)
            tfc_bytes += record.pending->source_bytes;

        // An upload candidate: a required mesh whose device copy is missing or old.
        if (record.residency_required && !record.pending && !record.Host().IsEmpty()
            && (!record.current || record.current->revision != record.Host().revision))
            candidates.emplace_back(id, &record);
    }

    if (tfc_bytes > streaming_config_.tfc_device_budget_bytes) {
        std::vector<std::pair<GigaVoxelChunkId, ChunkRecord *>> victims;
        for (auto & [id, record] : chunk_records_) {
            if (record.target_representation == GigaVoxelChunkRepresentation::kTFC)
                victims.emplace_back(id, &record);
        }
        std::sort(victims.begin(), victims.end(), [](const auto & a, const auto & b) {
            return a.second->distance_to_camera > b.second->distance_to_camera;
        });
        for (const auto & [id, record] : victims) {
            if (tfc_bytes <= streaming_config_.tfc_device_budget_bytes) break;
            const size_t current_bytes = record->current ? record->current->source_bytes
                + (record->current->blas ? record->current->blas->GetSize() : 0) : 0;
            if (record->pending) ++record->generation;
            if (record->current) {
                EvictDevice(id, *record);
                tfc_bytes -= std::min(tfc_bytes, current_bytes);
            }
        }
    }

    std::sort(candidates.begin(), candidates.end(), [](const auto & a, const auto & b) {
        return a.second->distance_to_camera < b.second->distance_to_camera;
    });
    const bool may_start = OrderUploadCandidates(
        candidates, [](const auto & candidate) { return candidate.first; }, false);
    size_t upload_bytes = 0;
    uint32_t uploads = 0;
    for (const auto & [id, record] : candidates) {
        if (!may_start
            || uploads >= streaming_config_.max_uploads_per_frame
            || upload_bytes >= streaming_config_.max_upload_bytes_per_frame)
            break;
        const size_t source_bytes = record->Host().GetSourceBytes();
        if (uploads > 0 && upload_bytes + source_bytes > streaming_config_.max_upload_bytes_per_frame)
            continue;
        if (record->target_representation == GigaVoxelChunkRepresentation::kTFC
            && tfc_bytes + source_bytes > streaming_config_.tfc_device_budget_bytes)
            continue;
        const auto result = StartChunkUpload(id, *record);
        NoteUploadResult(id, result);
        if (result == GigaVoxelUpdateResult::kStreamingGrowthBlocked
            || result == GigaVoxelUpdateResult::kStreamingBusy) break;
        if (result != GigaVoxelUpdateResult::kSuccess) continue;
        upload_bytes += source_bytes;
        ++uploads;
        if (record->target_representation == GigaVoxelChunkRepresentation::kTFC)
            tfc_bytes += source_bytes;
    }

    if (aabb_dirty_) RecomputeAABB();
    if (cpu_profile) {
        RendererViewCpuScope scope(cpu_profile->giga_voxel_chunk_stats_ms);
        UpdateStreamingStats();
    } else {
        UpdateStreamingStats();
    }
}

void GigaVoxel::UpdateOnDevice(DeviceBindlessResourceAllocator * alloc) {
    const auto saved_config = streaming_config_;
    const auto saved_lfc_config = lfc_config_;
    streaming_config_.enable_lod = false;
    streaming_config_.vc_distance = streaming_config_.tfc_distance = FLT_MAX;
    streaming_config_.representation_hysteresis = 0.0f;
    streaming_config_.residency_margin = 0.0f;
    streaming_config_.tfc_device_budget_bytes = SIZE_MAX;
    streaming_config_.max_upload_bytes_per_frame = SIZE_MAX;
    streaming_config_.max_uploads_per_frame = UINT32_MAX;
    streaming_config_.max_blas_builds_per_frame = UINT32_MAX;
    lfc_config_.device_budget_bytes = SIZE_MAX;
    lfc_config_.max_upload_bytes_per_frame = SIZE_MAX;
    lfc_config_.max_uploads_per_frame = UINT32_MAX;
    lfc_config_.max_blas_builds_per_frame = UINT32_MAX;
    force_lfc_residency_ = true;
    RendererView lfc_view;
    lfc_view.film_width_ = lfc_view.film_height_ = 1;
    auto & streamer = Renderer::Get().GetAsyncStreamer();
    TickChunkStreaming(glm::vec3(0.0f), Transform{});
    TickLFCStreaming(&lfc_view, Transform{});
    while (HasPendingStreaming()) {
        TickChunkStreaming(glm::vec3(0.0f), Transform{});
        TickLFCStreaming(&lfc_view, Transform{});
        streamer.Flush();
        RHI::Get().AdvanceFrame().wait();
        streamer.Tick();
    }
    force_lfc_residency_ = false;
    for (auto & [key, node] : lfc_nodes_) {
        node.stream.residency_required = false;
        SyncLFCEvictable(key, node);
    }
    streaming_config_ = saved_config;
    lfc_config_ = saved_lfc_config;
    auto & queue = RHI::Get().GetGraphicsCommandQueue();
    BuildDirtyChunkBLAS_Async(alloc, queue);
    queue.WaitForIdle("GigaVoxel::UpdateOnDevice");
}

MI_NAMESPACE_END
