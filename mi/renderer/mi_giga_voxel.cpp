/*
 * Created: 2026/06/15
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <renderer/mi_giga_voxel.h>

#include <algorithm>
#include <functional>
#include <ranges>

#include <rdg/rdg_builder.h>
#include <rdg/rdg_helper.h>
#include <renderer/mi_buffer_heap.h>
#include <renderer/mi_renderer.h>
#include <renderer/mi_scene.h>
#include <rhi/rhi.h>
#include <rhi/rhi_as.h>
#include <rhi/rhi_bindless.h>
#include <rhi/rhi_buffer.h>

#include "shaders/shared/SharedRenderable.hlsl"
#include "rdg/rdg_ray_tracing_registry.h"

MI_NAMESPACE_BEGIN

// ============================= DeviceGigaVoxel =============================
DeviceGigaVoxel::DeviceGigaVoxel(DeviceBindlessResourceAllocator * allocator) {
    slot_ = allocator->AllocateGigaVoxelSlotKeeper();
}

DeviceGigaVoxel::~DeviceGigaVoxel() {
}

// ================================ GigaVoxel =================================

GigaVoxelGeometryHeap * GigaVoxel::GetGlobalGeometryHeap() {
    return Renderer::Get().GetDeviceAllocator()->GetGigaVoxelGeometryHeap();
}

DeviceUberBufferArrayInterface * GigaVoxel::GetChunkNonEmptySubchunkMetadataBuffer () {
    return Renderer::Get().GetDeviceAllocator()->GetGigaVoxelChunkNonEmptySubchunkMetadataBuffer();
}

DeviceUberBufferArrayInterface * GigaVoxel::GetChunkMaterialBuffer () {
    return Renderer::Get().GetDeviceAllocator()->GetGigaVoxelChunkMaterialBuffer();
}

GigaVoxel::GigaVoxel() {
    // Ensure the global geometry heap exists (lazily created on first access).
    (void) GetGlobalGeometryHeap();
}

TRef<GigaVoxel> GigaVoxel::Create() {
    return TRef(new GigaVoxel());
}

void GigaVoxel::SetGlobalAtlas(TRef<Texture> atlas) {
    Renderer::Get().GetDeviceAllocator()->SetGigaVoxelAtlas(std::move(atlas));
}

uint32_t GigaVoxel::GetGlobalAtlasBindlessIndex() {
    return Renderer::Get().GetDeviceAllocator()->GetGigaVoxelAtlasBindlessIndex();
}

void GigaVoxel::SetDirty(bool dirty) {
    if (tracker_ && !dirty_ && dirty) {
        tracker_->OnObjectTurnedDirty(this);
    }
    dirty_ = dirty;
}

void GigaVoxel::BumpInstancesRevision() { ++instances_revision_; }

size_t GigaVoxelTFCPartitionGroupCoordHash::operator () (
    GigaVoxelTFCPartitionGroupCoord coord) const {
    size_t hash = std::hash<int32_t> {}(coord.x);
    const auto combine = [&hash](int32_t value) {
        hash ^= std::hash<int32_t> {}(value) + static_cast<size_t>(0x9E3779B9u)
              + (hash << 6) + (hash >> 2);
    };
    combine(coord.y);
    combine(coord.z);
    return hash;
}

GigaVoxel::ChunkPartition GigaVoxel::AllocateChunkPartition() {
    // Group identity is asset-local CPU metadata. The independently allocated
    // PTLAS lease lives in GigaVoxelInstance's RTInstanceSet.
    ChunkPartition partition;
    partition.id = next_partition_group_id_++;
    mi_check(next_partition_group_id_ != 0, "GigaVoxel partition group id space exhausted.");
    return partition;
}

void GigaVoxel::UpdateChunkPartition(GigaVoxelChunkId id, GigaVoxelChunkCoord coord,
                                     GigaVoxelChunkRepresentation representation) {
    const auto old = chunk_partitions_.find(id);
    if (representation == GigaVoxelChunkRepresentation::kTFC &&
        old != chunk_partitions_.end() &&
        old->second.representation == GigaVoxelChunkRepresentation::kTFC) {
        const auto group_coord = GetGigaVoxelTFCPartitionGroupCoord(coord);
        if (GetGigaVoxelTFCPartitionGroupCoord(old->second.coord) == group_coord) {
            auto & group = tfc_partition_groups_[group_coord];
            if (group.members.empty()) group.partition = AllocateChunkPartition();
            group.members.insert(id);
            auto partition = group.partition;
            partition.representation = representation;
            partition.coord = coord;
            chunk_partitions_[id] = std::move(partition);
            NoteChunkPartition(id, representation);
            return;
        }
    }

    ChunkPartition new_partition;
    if (representation == GigaVoxelChunkRepresentation::kTFC) {
        auto & group = tfc_partition_groups_[GetGigaVoxelTFCPartitionGroupCoord(coord)];
        if (group.members.empty()) group.partition = AllocateChunkPartition();
        group.members.insert(id);
        new_partition = group.partition;
    } else {
        new_partition = AllocateChunkPartition();
    }
    new_partition.representation = representation;
    new_partition.coord = coord;

    ReleaseChunkPartition(id);
    chunk_partitions_[id] = std::move(new_partition);
    NoteChunkPartition(id, representation);
}

void GigaVoxel::NoteChunkPartition(GigaVoxelChunkId id, GigaVoxelChunkRepresentation representation) {
    // An LFC node has no exact chunk record.
    const auto record = chunk_records_.find(id);
    if (record != chunk_records_.end()) {
        record->second.partition_is_tfc = representation == GigaVoxelChunkRepresentation::kTFC;
    }
}

void GigaVoxel::ReleaseChunkPartition(GigaVoxelChunkId id) {
    const auto old = chunk_partitions_.find(id);
    if (old == chunk_partitions_.end()) return;
    if (old->second.representation == GigaVoxelChunkRepresentation::kTFC) {
        const auto group_coord = GetGigaVoxelTFCPartitionGroupCoord(old->second.coord);
        auto group = tfc_partition_groups_.find(group_coord);
        if (group != tfc_partition_groups_.end()) {
            group->second.members.erase(id);
            if (group->second.members.empty())
                tfc_partition_groups_.erase(group);
        }
    }
    chunk_partitions_.erase(old);
    NoteChunkPartition(id, GigaVoxelChunkRepresentation::kVC);
}

// DEBUG-ONLY check: no degenerate triangles
constexpr float kGigaVoxelGeometryEps = 1e-6f;

static void DebugAssertChunkGeometryValid([[maybe_unused]] const std::vector<GigaVoxelVertex> & vertices,
                                          [[maybe_unused]] const std::vector<uint32_t> & indices,
                                          [[maybe_unused]] const std::vector<uint32_t> & triangle_materials) {
#ifndef NDEBUG
    (void)vertices;
    mi_assert(triangle_materials.size() == indices.size() / 3,
              "GigaVoxel chunk triangle material table is not parallel to the index buffer (producer bug).");
#endif
}

// Subchunk-local indices require validating against that subchunk's own vertex slice
static void DebugAssertSubchunkGeometryValid(
    std::span<const GigaVoxelVertex> vertices,
    std::span<const uint32_t> indices,
    std::span<const uint32_t> triangle_materials) {
    (void)vertices;
    (void)indices;
    (void)triangle_materials;
#ifndef NDEBUG
    mi_assert(triangle_materials.size() == indices.size() / 3,
              "GigaVoxel subchunk triangle material table is not parallel to the index buffer.");
    if (indices.empty() || vertices.empty()) return;
    for (size_t i = 0; i + 2 < indices.size(); i += 3) {
        uint32_t ia = indices[i], ib = indices[i + 1], ic = indices[i + 2];
        mi_assert(ia < vertices.size() && ib < vertices.size() && ic < vertices.size(),
                  "GigaVoxel subchunk index out of range (producer bug).");
        glm::vec3 e1 = vertices[ib].position - vertices[ia].position;
        glm::vec3 e2 = vertices[ic].position - vertices[ia].position;
        float area_sq = glm::dot(glm::cross(e1, e2), glm::cross(e1, e2));
        mi_assert(area_sq >= kGigaVoxelGeometryEps * kGigaVoxelGeometryEps,
                  "GigaVoxel subchunk contains a degenerate triangle (producer must skip zero-area quads).");
    }
#endif
}

// Hot chunks reserve per-subchunk slack so a small edit can be applied without
// rebuilding the whole chunk. The index slot is aligned to 3 because the
// material table follows the index layout, one entry per triangle slot.
constexpr uint32_t kHotVertexSlackMin = 64;
constexpr uint32_t kHotIndexSlackMin = 96;
constexpr uint32_t kHotVertexAlign = 16;
constexpr uint32_t kHotIndexAlign = 3;
// Idle threshold and per-frame cooling budget. These are frame-count based
// placeholders until the global VRAM pressure system exists.
constexpr uint64_t kHotChunkIdleFrames = 1200; // ~20 s at 60 Hz
constexpr uint32_t kMaxCoolingTransitionsPerFrame = 4;
// Proactive eviction watermark for the fixed hot region. Keeping headroom makes
// the delayed release of evicted ranges overlap with the next allocations.
constexpr size_t kHotPressurePercent = 80;
constexpr size_t kMaxHotEvictionsPerPressure = 4;

static uint32_t AlignUp(uint32_t value, uint32_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

static uint32_t HotVertexCapacity(uint32_t count) {
    const uint32_t slack = std::max(kHotVertexSlackMin, count / 4);
    return AlignUp(count + slack, kHotVertexAlign);
}

static uint32_t HotIndexCapacity(uint32_t count) {
    const uint32_t slack = std::max(kHotIndexSlackMin, count / 4);
    return AlignUp(count + slack, kHotIndexAlign);
}

static void UploadGigaVoxelRange(RHIBuffer * buffer, size_t byte_offset,
                                 const void * data, size_t bytes,
                                 RHICommandQueueGraphics * queue,
                                 BatchedUploadContext * ctx,
                                 RHIPipelineStageFlags stage = RHIPipelineStageFlagBits::kAllGraphics) {
    if (bytes == 0) return;
    const RHIBufferSpan span {buffer, byte_offset, bytes};
    if (ctx) {
        ctx->AddWithBarrier(span, data, bytes, stage);
    } else {
        Helpers::Upload_Async(*queue, span, data, bytes);
    }
}

static void CopyGigaVoxelRange(RHICommandQueueGraphics & queue,
                               RHIBufferSpan src, RHIBufferSpan dst) {
    if (src.size == 0 || dst.size == 0) return;
    queue.BufferBarrier(src, RHIPipelineStageFlagBits::kAll,
                        RHIPipelineStageFlagBits::kTransfer,
                        RHIGPUAccessFlagBits::kWrite,
                        RHIGPUAccessFlagBits::kTransferRead);
    queue.BufferBarrier(dst, RHIPipelineStageFlagBits::kAll,
                        RHIPipelineStageFlagBits::kTransfer,
                        RHIGPUAccessFlagBits::kWrite,
                        RHIGPUAccessFlagBits::kTransferWrite);
    queue.CopyBuffer(src, dst);
    queue.BufferBarrier(dst, RHIPipelineStageFlagBits::kTransfer,
                        RHIPipelineStageFlagBits::kAll,
                        RHIGPUAccessFlagBits::kTransferWrite,
                        RHIGPUAccessFlagBits::kAll);
}

static void CopyGigaVoxelMaterialRange(RHICommandQueueGraphics & queue,
                                       DeviceUberBufferArrayAllocation * src_allocation,
                                       uint32_t src_first_entry,
                                       DeviceUberBufferArrayAllocation * dst_allocation,
                                       uint32_t dst_first_entry,
                                       uint32_t entry_count) {
    if (!src_allocation || !dst_allocation || entry_count == 0) return;
    RHIBufferSpan src = src_allocation->GetRHI(0);
    RHIBufferSpan dst = dst_allocation->GetRHI(0);
    src.offset += size_t(src_first_entry) * sizeof(uint32_t);
    src.size = size_t(entry_count) * sizeof(uint32_t);
    dst.offset += size_t(dst_first_entry) * sizeof(uint32_t);
    dst.size = size_t(entry_count) * sizeof(uint32_t);
    CopyGigaVoxelRange(queue, src, dst);
}

GigaVoxelUpdateResult GigaVoxel::UploadChunk_Async(
    GigaVoxelChunkId id,
    GigaVoxelChunkCoord coord,
    const std::vector<uint32_t>& subchunk_vertex_offsets,
    const std::vector<uint32_t>& subchunk_index_offsets,
    const std::vector<GigaVoxelSubchunkMetadata>& subchunk_meta,
    const std::vector<GigaVoxelVertex>& vertices,
    const std::vector<uint32_t>& indices,
    const std::vector<uint32_t>& triangle_materials,
    GigaVoxelChunkResidency residency) {
    return UploadChunkInternal(id, coord, subchunk_vertex_offsets, subchunk_index_offsets,
                               subchunk_meta, vertices, indices, triangle_materials,
                               GigaVoxelChunkRepresentation::kVC, residency, false);
}

GigaVoxelUpdateResult GigaVoxel::UploadTFC_Async(
    GigaVoxelChunkId id,
    GigaVoxelChunkCoord coord,
    const std::vector<uint32_t>& subchunk_vertex_offsets,
    const std::vector<uint32_t>& subchunk_index_offsets,
    const std::vector<GigaVoxelSubchunkMetadata>& subchunk_meta,
    const std::vector<GigaVoxelVertex>& vertices,
    const std::vector<uint32_t>& indices,
    const std::vector<uint32_t>& triangle_materials) {
    return UploadChunkInternal(id, coord, subchunk_vertex_offsets, subchunk_index_offsets,
                               subchunk_meta, vertices, indices, triangle_materials,
                               GigaVoxelChunkRepresentation::kTFC,
                               GigaVoxelChunkResidency::kCold, true);
}

GigaVoxelUpdateResult GigaVoxel::UploadChunkInternal(GigaVoxelChunkId id,
                                             GigaVoxelChunkCoord coord,
                                             const std::vector<uint32_t>& subchunk_vertex_offsets,
                                             const std::vector<uint32_t>& subchunk_index_offsets,
                                             const std::vector<GigaVoxelSubchunkMetadata>& in_subchunk_metadata,
                                             const std::vector<GigaVoxelVertex>& vertices,
                                             const std::vector<uint32_t>& indices,
                                             const std::vector<uint32_t>& triangle_materials,
                                             GigaVoxelChunkRepresentation representation,
                                             GigaVoxelChunkResidency residency,
                                             bool force_representation) {
    if (FindLFCNode(id)) return GigaVoxelUpdateResult::kInvalidArgument;
    if (in_subchunk_metadata.size() != subchunk_vertex_offsets.size() ||
        in_subchunk_metadata.size() != subchunk_index_offsets.size()) {
        return GigaVoxelUpdateResult::kInvalidArgument;
    }
    if (in_subchunk_metadata.size() > GIGA_VOXEL_MAX_SUBCHUNKS_PER_CHUNK) {
        return GigaVoxelUpdateResult::kInvalidArgument;
    }
    if (indices.size() % 3 != 0 ||
        triangle_materials.size() != indices.size() / 3 ||
        vertices.empty() != indices.empty() ||
        vertices.size() > UINT32_MAX || indices.size() > UINT32_MAX) {
        return GigaVoxelUpdateResult::kInvalidArgument;
    }

    DebugAssertChunkGeometryValid(vertices, indices, triangle_materials);
    if (vertices.empty()) {
        auto [it, inserted] = chunk_records_.try_emplace(id);
        auto & record = it->second;
        if (inserted) record.cache_entry = host_cache_.Acquire(GigaVoxelHostCacheKey::Exact(id));
        record.coord = coord;
        if (inserted || force_representation) record.target_representation = representation;
        const uint64_t revision = record.NextHostRevision();
        record.Host() = {};
        record.Host().revision = revision;
        OnHostMeshChanged(record);
        ++record.generation;
        record.residency_required = false;
        EvictDevice(id, record);
        return GigaVoxelUpdateResult::kSuccess;
    }

    const bool hot = residency == GigaVoxelChunkResidency::kHot;
    const uint32_t actual_vertex_count = static_cast<uint32_t>(vertices.size());
    const uint32_t actual_index_count = static_cast<uint32_t>(indices.size());

    // Build the CPU subchunk metadata. Cold chunks use the producer's compact
    // offsets; hot chunks re-layout into per-subchunk reserved slots.
    struct SourceRange {
        uint32_t v_off {};
        uint32_t i_off {};
        uint32_t v_count {};
        uint32_t i_count {};
    };
    std::vector<SourceRange> source_ranges;
    auto subchunk_meta_structs = std::vector<ChunkNonEmptySubchunkMetadataList::ChunkNonEmptySubchunkMetadata>();
    subchunk_meta_structs.reserve(in_subchunk_metadata.size());
    source_ranges.reserve(in_subchunk_metadata.size());
    uint64_t hot_vertex_capacity = 0;
    uint64_t hot_index_capacity = 0;
    for (size_t i = 0; i < in_subchunk_metadata.size(); ++i) {
        const uint32_t next_voffset = (i < (in_subchunk_metadata.size() - 1))
            ? subchunk_vertex_offsets[i + 1] : actual_vertex_count;
        const uint32_t next_ioffset = (i < (in_subchunk_metadata.size() - 1))
            ? subchunk_index_offsets[i + 1] : actual_index_count;
        if (subchunk_vertex_offsets[i] > next_voffset ||
            subchunk_index_offsets[i] > next_ioffset ||
            subchunk_index_offsets[i] % 3 != 0 ||
            (next_ioffset - subchunk_index_offsets[i]) % 3 != 0 ||
            in_subchunk_metadata[i].subchunk_index >= GIGA_VOXEL_MAX_SUBCHUNKS_PER_CHUNK) {
            return GigaVoxelUpdateResult::kInvalidArgument;
        }
        const uint32_t v_count = next_voffset - subchunk_vertex_offsets[i];
        const uint32_t i_count = next_ioffset - subchunk_index_offsets[i];
        if (!in_subchunk_metadata[i].triangle_groups.Fits(in_subchunk_metadata[i].opaque, i_count / 3)) {
            return GigaVoxelUpdateResult::kInvalidArgument;
        }
        if (v_count == 0 || i_count == 0) continue;

        ChunkNonEmptySubchunkMetadataList::ChunkNonEmptySubchunkMetadata meta {};
        meta.subchunk_vertex_count = v_count;
        meta.subchunk_index_count = i_count;
        meta.subchunk_index = in_subchunk_metadata[i].subchunk_index;
        meta.opaque = in_subchunk_metadata[i].opaque;
        meta.triangle_groups = in_subchunk_metadata[i].triangle_groups;
        if (hot) {
            if (hot_vertex_capacity > UINT32_MAX || hot_index_capacity > UINT32_MAX) {
                return GigaVoxelUpdateResult::kInvalidArgument;
            }
            meta.subchunk_vertex_capacity = HotVertexCapacity(v_count);
            meta.subchunk_index_capacity = HotIndexCapacity(i_count);
            meta.subchunk_vertex_offset = static_cast<uint32_t>(hot_vertex_capacity);
            meta.subchunk_index_offset = static_cast<uint32_t>(hot_index_capacity);
            hot_vertex_capacity += meta.subchunk_vertex_capacity;
            hot_index_capacity += meta.subchunk_index_capacity;
        } else {
            meta.subchunk_vertex_capacity = v_count;
            meta.subchunk_index_capacity = i_count;
            meta.subchunk_vertex_offset = subchunk_vertex_offsets[i];
            meta.subchunk_index_offset = subchunk_index_offsets[i];
        }
        source_ranges.push_back(SourceRange{
            subchunk_vertex_offsets[i], subchunk_index_offsets[i], v_count, i_count});
        subchunk_meta_structs.push_back(meta);
        DebugAssertSubchunkGeometryValid(
            std::span<const GigaVoxelVertex>(vertices.data() + subchunk_vertex_offsets[i], v_count),
            std::span<const uint32_t>(indices.data() + subchunk_index_offsets[i], i_count),
            std::span<const uint32_t>(triangle_materials.data() + subchunk_index_offsets[i] / 3, i_count / 3));
    }
    if (!vertices.empty() && subchunk_meta_structs.empty()) {
        return GigaVoxelUpdateResult::kInvalidArgument;
    }
    if (hot && (hot_vertex_capacity > UINT32_MAX || hot_index_capacity > UINT32_MAX)) {
        return GigaVoxelUpdateResult::kInvalidArgument;
    }

    if (!hot) {
        auto [record_it, inserted] = chunk_records_.try_emplace(id);
        ChunkRecord & record = record_it->second;
        if (inserted) {
            record.cache_entry = host_cache_.Acquire(GigaVoxelHostCacheKey::Exact(id));
            record.host_revision_counter = record.Host().revision;
        }
        record.coord = coord;
        if (inserted || force_representation) record.target_representation = representation;
        record.Host().subchunk_vertex_offsets = subchunk_vertex_offsets;
        record.Host().subchunk_index_offsets = subchunk_index_offsets;
        record.Host().subchunk_metadata = in_subchunk_metadata;
        record.Host().vertices = vertices;
        record.Host().indices = indices;
        record.Host().triangle_materials = triangle_materials;
        record.Host().local_aabb = AABB::Empty();
        for (const auto & v : vertices) record.Host().local_aabb.Encapsulate(v.position);
        record.Host().revision = record.NextHostRevision();
        OnHostMeshChanged(record);
        ++record.generation;
        record.residency_required = true;
        record.stream_state = record.pending ? GigaVoxelDeviceStreamState::kUploading
            : record.current ? GigaVoxelDeviceStreamState::kResident
                             : GigaVoxelDeviceStreamState::kHostOnly;
        return GigaVoxelUpdateResult::kSuccess;
    }

    const uint32_t alloc_vertex_count = hot
        ? static_cast<uint32_t>(hot_vertex_capacity) : actual_vertex_count;
    const uint32_t alloc_index_count = hot
        ? static_cast<uint32_t>(hot_index_capacity) : actual_index_count;
    auto * heap = GetGlobalGeometryHeap();
    if (hot && (alloc_vertex_count > kGigaVoxelHotVertexElements ||
                alloc_index_count > kGigaVoxelHotIndexElements)) {
        // A single chunk larger than the fixed hot region can never become hot.
        return GigaVoxelUpdateResult::kOutOfMemory;
    }
    // Preflight before touching the old version. A hot upload keeps the old
    // chunk alive until the new one is fully published, so the request must fit
    // alongside it. If it cannot, start eviction and report pressure; the
    // released hot ranges become reusable only after the delayed-free window.
    if (hot && !heap->CanAllocateHot(alloc_vertex_count, alloc_index_count)) {
        EvictHotChunks(id, kMaxHotEvictionsPerPressure);
        return GigaVoxelUpdateResult::kHotPressure;
    }
    GigaVoxelChunkHandle h = heap->AllocateChunk(
        alloc_vertex_count, alloc_index_count, residency);
    if (!h.valid) {
        // The geometry preflight passed, so the remaining failure is header-slot
        // exhaustion or cold buffer-growth exhaustion.
        return GigaVoxelUpdateResult::kOutOfMemory;
    }
    // Metadata allocations below can still fail. None of the chunk's state is
    // published until every allocation succeeds, so a late failure only drops
    // the handle (its delayed keepers release the ranges a few frames later).
    auto fail_upload = [&]() {
        heap->FreeChunk(h);
        return GigaVoxelUpdateResult::kOutOfMemory;
    };
    // Stamp the chunk's grid coord onto the handle (the heap writes the derived
    // world origin into the per-chunk header row from it).
    h.coord = coord;
    auto & upload_queue = RHI::Get().GetGraphicsCommandQueue();
    if (hot) {
        // Upload each subchunk's actual slice into its reserved slot.
        uint32_t max_vertex_slack = 0;
        uint32_t max_index_slack = 0;
        for (const auto & meta : subchunk_meta_structs) {
            max_vertex_slack = std::max(max_vertex_slack,
                meta.subchunk_vertex_capacity - meta.subchunk_vertex_count);
            max_index_slack = std::max(max_index_slack,
                meta.subchunk_index_capacity - meta.subchunk_index_count);
        }
        std::vector<GigaVoxelVertex> zero_vertices(
            max_vertex_slack, GigaVoxelVertex{glm::vec3(0.0f)});
        std::vector<uint32_t> zero_indices(max_index_slack, 0);
        for (size_t i = 0; i < subchunk_meta_structs.size(); ++i) {
            const auto & meta = subchunk_meta_structs[i];
            const auto & src = source_ranges[i];
            UploadGigaVoxelRange(
                GetGlobalGeometryHeap()->GetGPUVertexBuffer(),
                (h.vertex_offset + meta.subchunk_vertex_offset) * sizeof(GigaVoxelVertex),
                vertices.data() + src.v_off, meta.subchunk_vertex_count * sizeof(GigaVoxelVertex),
                &upload_queue, nullptr);
            const uint32_t vertex_slack =
                meta.subchunk_vertex_capacity - meta.subchunk_vertex_count;
            if (vertex_slack > 0) {
                UploadGigaVoxelRange(
                    GetGlobalGeometryHeap()->GetGPUVertexBuffer(),
                    (h.vertex_offset + meta.subchunk_vertex_offset + meta.subchunk_vertex_count) * sizeof(GigaVoxelVertex),
                    zero_vertices.data(), vertex_slack * sizeof(GigaVoxelVertex),
                    &upload_queue, nullptr);
            }
            UploadGigaVoxelRange(
                GetGlobalGeometryHeap()->GetGPUIndexBuffer(),
                (h.index_offset + meta.subchunk_index_offset) * sizeof(uint32_t),
                indices.data() + src.i_off, meta.subchunk_index_count * sizeof(uint32_t),
                &upload_queue, nullptr);
            const uint32_t slack = meta.subchunk_index_capacity - meta.subchunk_index_count;
            if (slack > 0) {
                UploadGigaVoxelRange(
                    GetGlobalGeometryHeap()->GetGPUIndexBuffer(),
                    (h.index_offset + meta.subchunk_index_offset + meta.subchunk_index_count) * sizeof(uint32_t),
                    zero_indices.data(), slack * sizeof(uint32_t), &upload_queue, nullptr);
            }
        }
    } else {
        heap->UpdateChunk_Async(h, vertices, indices, &upload_queue);
    }

    auto meta_list = ChunkNonEmptySubchunkMetadataList{
        .subchunks = subchunk_meta_structs,
        .last_update_frame = RHI::Get().GetFrameIndex(),
    };
    // The list order is the order of the device array and of the BLAS
    // geometries; the uploads below keep pairing the source ranges with
    // `subchunk_meta_structs`.
    OrderTracedSubchunksFirst(meta_list);
    // Allocate a per-chunk non-empty subchunk metadata list. An empty chunk has
    // no metadata; a null allocation then means "nothing to upload".
    using SubchunkMetaDevice = GigaVoxelChunkNonEmptySubchunkMetadata;
    meta_list.subchunks_device = GetChunkNonEmptySubchunkMetadataBuffer()
        ->AllocateRefCounted(static_cast<uint32_t>(meta_list.subchunks.size())).first;
    if (!meta_list.subchunks.empty() && !meta_list.subchunks_device) {
        return fail_upload();
    }
    if (meta_list.subchunks_device) {
        std::vector<SubchunkMetaDevice> subchunk_meta_device(meta_list.subchunks.size());
        for (size_t i = 0; i < meta_list.subchunks.size(); ++i) {
            subchunk_meta_device[i].SubchunkVertexOffset = meta_list.subchunks[i].subchunk_vertex_offset;
            subchunk_meta_device[i].SubchunkIndexOffset = meta_list.subchunks[i].subchunk_index_offset;
            subchunk_meta_device[i].SubchunkVertexCount = meta_list.subchunks[i].subchunk_vertex_count;
            subchunk_meta_device[i].SubchunkIndexCount = meta_list.subchunks[i].subchunk_index_count;
        }
        Helpers::Upload_Async(upload_queue, meta_list.subchunks_device->GetRHI(0),
            subchunk_meta_device.data(), subchunk_meta_device.size() * sizeof(SubchunkMetaDevice));
    }

    // Per-triangle material table. Hot chunks pad the table to the reserved
    // index layout (one entry per index slot / 3).
    const uint32_t material_entry_count = hot
        ? static_cast<uint32_t>(hot_index_capacity / 3)
        : actual_index_count / 3;
    meta_list.materials_device = GetChunkMaterialBuffer()
        ->AllocateRefCounted(material_entry_count).first;
    if (material_entry_count > 0 && !meta_list.materials_device) {
        return fail_upload();
    }
    if (meta_list.materials_device && material_entry_count > 0) {
        if (hot) {
            std::vector<uint32_t> padded_materials(material_entry_count, 0);
            for (size_t i = 0; i < subchunk_meta_structs.size(); ++i) {
                const auto & meta = subchunk_meta_structs[i];
                const auto & src = source_ranges[i];
                const uint32_t src_first = src.i_off / 3;
                const uint32_t dst_first = meta.subchunk_index_offset / 3;
                const uint32_t triangle_count = meta.subchunk_index_count / 3;
                std::copy_n(triangle_materials.data() + src_first, triangle_count,
                            padded_materials.data() + dst_first);
            }
            Helpers::Upload_Async(upload_queue, meta_list.materials_device->GetRHI(0),
                padded_materials.data(), padded_materials.size() * sizeof(uint32_t));
        } else {
            Helpers::Upload_Async(upload_queue, meta_list.materials_device->GetRHI(0),
                triangle_materials.data(), triangle_materials.size() * sizeof(uint32_t));
        }
    }
    RebuildDrawRanges(meta_list);
    auto [record_it, inserted] = chunk_records_.try_emplace(id);
    ChunkRecord & record = record_it->second;
    if (inserted) {
        record.cache_entry = host_cache_.Acquire(GigaVoxelHostCacheKey::Exact(id));
        record.host_revision_counter = record.Host().revision;
    }
    record.coord = coord;
    if (inserted || force_representation) record.target_representation = representation;
    record.Host().subchunk_vertex_offsets = subchunk_vertex_offsets;
    record.Host().subchunk_index_offsets = subchunk_index_offsets;
    record.Host().subchunk_metadata = in_subchunk_metadata;
    record.Host().vertices = vertices;
    record.Host().indices = indices;
    record.Host().triangle_materials = triangle_materials;
    record.Host().local_aabb = AABB::Empty();
    for (const auto & v : vertices) record.Host().local_aabb.Encapsulate(v.position);
    record.Host().revision = record.NextHostRevision();
    OnHostMeshChanged(record);
    ++record.generation;
    record.residency_required = true;

    TRef<DevicePayload> payload(new DevicePayload());
    payload->handle = h;
    payload->subchunks = std::move(meta_list);
    payload->local_aabb = record.Host().local_aabb;
    payload->revision = record.Host().revision;
    payload->source_bytes = record.Host().GetSourceBytes();
    heap->UpdateChunkHeader(payload->handle, payload->subchunks.subchunks_device.Raw(),
                            payload->subchunks.materials_device.Raw(), &upload_queue);
    PublishDevicePayload(id, record, std::move(payload));
    return GigaVoxelUpdateResult::kSuccess;
}

void GigaVoxel::RebuildDrawRanges(ChunkNonEmptySubchunkMetadataList & meta_list) {
    meta_list.draw_ranges.clear();
    meta_list.draw_ranges.reserve(meta_list.subchunks.size() * 2);
    for (uint32_t i = 0; i < meta_list.subchunks.size(); ++i) {
        const auto & s = meta_list.subchunks[i];
        const uint32_t total = s.subchunk_index_count / 3;
        const auto & groups = s.triangle_groups;
        // Counts that do not fit the subchunk leave it whole, as masked.
        const bool groups_fit = !s.opaque
            && groups.translucent <= total && groups.liquid <= total - groups.translucent;
        const uint32_t binary = groups_fit ? total - groups.translucent - groups.liquid : total;
        uint32_t first = 0;
        const auto add = [&](uint32_t triangles, GigaVoxelDrawGroup group) {
            if (triangles == 0) return;
            meta_list.draw_ranges.push_back(GigaVoxelSubchunkDrawRange{
                s.subchunk_vertex_offset, s.subchunk_vertex_count,
                s.subchunk_index_offset + first * 3, triangles * 3, i, first, group});
            first += triangles;
        };
        if (s.opaque) {
            add(total, GigaVoxelDrawGroup::kOpaque);
            continue;
        }
        add(binary, GigaVoxelDrawGroup::kMasked);
        if (groups_fit) {
            add(groups.translucent, GigaVoxelDrawGroup::kTranslucent);
            add(groups.liquid, GigaVoxelDrawGroup::kLiquid);
        }
    }
}

uint32_t GigaVoxel::BinaryIndexCountOf(
    const ChunkNonEmptySubchunkMetadataList::ChunkNonEmptySubchunkMetadata & s) {
    const uint32_t total = s.subchunk_index_count / 3;
    const auto & groups = s.triangle_groups;
    if (s.opaque || groups.translucent > total || groups.liquid > total - groups.translucent) {
        return s.subchunk_index_count;
    }
    return (total - groups.translucent - groups.liquid) * 3;
}

void GigaVoxel::OrderTracedSubchunksFirst(ChunkNonEmptySubchunkMetadataList & meta_list) {
    std::stable_partition(meta_list.subchunks.begin(), meta_list.subchunks.end(),
        [](const ChunkNonEmptySubchunkMetadataList::ChunkNonEmptySubchunkMetadata & s) {
            return BinaryIndexCountOf(s) != 0;
        });
}

void GigaVoxel::UploadSubchunkMetadata(ChunkNonEmptySubchunkMetadataList & meta_list,
                                       RHICommandQueueGraphics & queue) {
    using SubchunkMetaDevice = GigaVoxelChunkNonEmptySubchunkMetadata;
    OrderTracedSubchunksFirst(meta_list);
    RebuildDrawRanges(meta_list);
    if (meta_list.subchunks.empty() || !meta_list.subchunks_device) return;
    std::vector<SubchunkMetaDevice> device(meta_list.subchunks.size());
    for (size_t i = 0; i < meta_list.subchunks.size(); ++i) {
        device[i].SubchunkVertexOffset = meta_list.subchunks[i].subchunk_vertex_offset;
        device[i].SubchunkIndexOffset = meta_list.subchunks[i].subchunk_index_offset;
        device[i].SubchunkVertexCount = meta_list.subchunks[i].subchunk_vertex_count;
        device[i].SubchunkIndexCount = meta_list.subchunks[i].subchunk_index_count;
    }
    Helpers::Upload_Async(queue, meta_list.subchunks_device->GetRHI(0),
        device.data(), device.size() * sizeof(SubchunkMetaDevice));
}

GigaVoxelUpdateResult GigaVoxel::RebuildHotChunk(
    GigaVoxelChunkId id,
    uint32_t subchunk_index,
    bool opaque,
    GigaVoxelSubchunkTriangleGroups triangle_groups,
    std::vector<GigaVoxelVertex> vertices,
    std::vector<uint32_t> indices,
    std::vector<uint32_t> triangle_materials) {
    if (vertices.empty() || indices.empty() || indices.size() % 3 != 0 ||
        triangle_materials.size() != indices.size() / 3) {
        return GigaVoxelUpdateResult::kInvalidArgument;
    }
    auto hit = chunk_handles_.find(id);
    auto record_it = chunk_records_.find(id);
    if (hit == chunk_handles_.end() || record_it == chunk_records_.end()
        || !record_it->second.current) {
        return GigaVoxelUpdateResult::kInvalidArgument;
    }
    auto & record = record_it->second;
    DebugAssertSubchunkGeometryValid(vertices, indices, triangle_materials);

    GigaVoxelChunkHandle & old_h = hit->second;
    auto & meta = record.current->subchunks;

    struct Entry {
        uint32_t subchunk_index {};
        bool opaque {};
        GigaVoxelSubchunkTriangleGroups triangle_groups {};
        bool gpu_source {};
        uint32_t v_count {};
        uint32_t i_count {};
        uint32_t old_v_off {};
        uint32_t old_i_off {};
        std::vector<GigaVoxelVertex> vertices;
        std::vector<uint32_t> indices;
        std::vector<uint32_t> materials;
        uint32_t v_off {};
        uint32_t v_cap {};
        uint32_t i_off {};
        uint32_t i_cap {};
    };
    std::vector<Entry> entries;
    entries.reserve(meta.subchunks.size() + 1);
    bool inserted = false;
    auto add_cpu_entry = [&] {
        Entry e;
        e.subchunk_index = subchunk_index;
        e.opaque = opaque;
        e.triangle_groups = triangle_groups;
        e.gpu_source = false;
        e.v_count = static_cast<uint32_t>(vertices.size());
        e.i_count = static_cast<uint32_t>(indices.size());
        e.vertices = std::move(vertices);
        e.indices = std::move(indices);
        e.materials = std::move(triangle_materials);
        entries.push_back(std::move(e));
        inserted = true;
    };
    for (const auto & s : meta.subchunks) {
        if (!inserted && s.subchunk_index >= subchunk_index) {
            add_cpu_entry();
        }
        if (s.subchunk_index == subchunk_index) {
            continue;
        }
        Entry e;
        e.subchunk_index = s.subchunk_index;
        e.opaque = s.opaque;
        e.triangle_groups = s.triangle_groups;
        e.gpu_source = true;
        e.v_count = s.subchunk_vertex_count;
        e.i_count = s.subchunk_index_count;
        e.old_v_off = s.subchunk_vertex_offset;
        e.old_i_off = s.subchunk_index_offset;
        entries.push_back(std::move(e));
    }
    if (!inserted) add_cpu_entry();

    uint64_t total_v_capacity = 0;
    uint64_t total_i_capacity = 0;
    for (auto & e : entries) {
        if (total_v_capacity > UINT32_MAX || total_i_capacity > UINT32_MAX) {
            return GigaVoxelUpdateResult::kOutOfMemory;
        }
        e.v_off = static_cast<uint32_t>(total_v_capacity);
        e.v_cap = HotVertexCapacity(e.v_count);
        total_v_capacity += e.v_cap;
        e.i_off = static_cast<uint32_t>(total_i_capacity);
        e.i_cap = HotIndexCapacity(e.i_count);
        total_i_capacity += e.i_cap;
    }
    if (total_v_capacity > kGigaVoxelHotVertexElements ||
        total_i_capacity > kGigaVoxelHotIndexElements) {
        // The total hot layout exceeds the fixed region: permanent failure.
        return GigaVoxelUpdateResult::kOutOfMemory;
    }
    const uint32_t alloc_v_capacity = static_cast<uint32_t>(total_v_capacity);
    const uint32_t alloc_i_capacity = static_cast<uint32_t>(total_i_capacity);

    auto * heap = GetGlobalGeometryHeap();
    if (!heap->CanAllocateHot(alloc_v_capacity, alloc_i_capacity)) {
        EvictHotChunks(id, kMaxHotEvictionsPerPressure);
        return GigaVoxelUpdateResult::kHotPressure;
    }
    GigaVoxelChunkHandle new_h = heap->AllocateChunkGeometry(
        alloc_v_capacity, alloc_i_capacity, GigaVoxelChunkResidency::kHot);
    if (!new_h.valid) {
        // The preflight guarantees hot space; anything left is a heap invariant
        // failure (or a uint32 offset overflow).
        return GigaVoxelUpdateResult::kOutOfMemory;
    }
    new_h.chunk_header_index = old_h.chunk_header_index;
    new_h.header_slot_keeper = old_h.header_slot_keeper;
    new_h.coord = old_h.coord;

    auto new_materials = GetChunkMaterialBuffer()
        ->AllocateRefCounted(alloc_i_capacity / 3).first;
    if (!new_materials) {
        heap->FreeChunk(new_h);
        return GigaVoxelUpdateResult::kOutOfMemory;
    }
    auto & queue = RHI::Get().GetGraphicsCommandQueue();

    // Zero unused slack in every reserved slot so reused slots never expose
    // stale geometry (see UploadChunk_Async).
    uint32_t max_vertex_slack = 0;
    uint32_t max_index_slack = 0;
    for (const auto & e : entries) {
        max_vertex_slack = std::max(max_vertex_slack, e.v_cap - e.v_count);
        max_index_slack = std::max(max_index_slack, e.i_cap - e.i_count);
    }
    std::vector<GigaVoxelVertex> zero_vertices(
        max_vertex_slack, GigaVoxelVertex{glm::vec3(0.0f)});
    std::vector<uint32_t> zero_indices(max_index_slack, 0);

    for (const auto & e : entries) {
        if (e.gpu_source) {
            CopyGigaVoxelRange(queue,
                {heap->GetGPUVertexBuffer(),
                 (old_h.vertex_offset + e.old_v_off) * sizeof(GigaVoxelVertex),
                 e.v_count * sizeof(GigaVoxelVertex)},
                {heap->GetGPUVertexBuffer(),
                 (new_h.vertex_offset + e.v_off) * sizeof(GigaVoxelVertex),
                 e.v_count * sizeof(GigaVoxelVertex)});
            CopyGigaVoxelRange(queue,
                {heap->GetGPUIndexBuffer(),
                 (old_h.index_offset + e.old_i_off) * sizeof(uint32_t),
                 e.i_count * sizeof(uint32_t)},
                {heap->GetGPUIndexBuffer(),
                 (new_h.index_offset + e.i_off) * sizeof(uint32_t),
                 e.i_count * sizeof(uint32_t)});
            CopyGigaVoxelMaterialRange(queue,
                meta.materials_device.Raw(), e.old_i_off / 3,
                new_materials.Raw(), e.i_off / 3, e.i_count / 3);
        } else {
            UploadGigaVoxelRange(
                heap->GetGPUVertexBuffer(),
                (new_h.vertex_offset + e.v_off) * sizeof(GigaVoxelVertex),
                e.vertices.data(), e.v_count * sizeof(GigaVoxelVertex), &queue, nullptr);
            UploadGigaVoxelRange(
                heap->GetGPUIndexBuffer(),
                (new_h.index_offset + e.i_off) * sizeof(uint32_t),
                e.indices.data(), e.i_count * sizeof(uint32_t), &queue, nullptr);
            const RHIBufferSpan material_span = new_materials->GetRHI(0);
            UploadGigaVoxelRange(
                material_span.buffer,
                material_span.offset + size_t(e.i_off / 3) * sizeof(uint32_t),
                e.materials.data(), e.materials.size() * sizeof(uint32_t), &queue, nullptr);
        }
        const uint32_t vertex_slack = e.v_cap - e.v_count;
        if (vertex_slack > 0) {
            UploadGigaVoxelRange(
                heap->GetGPUVertexBuffer(),
                (new_h.vertex_offset + e.v_off + e.v_count) * sizeof(GigaVoxelVertex),
                zero_vertices.data(), vertex_slack * sizeof(GigaVoxelVertex), &queue, nullptr);
        }
        const uint32_t index_slack = e.i_cap - e.i_count;
        if (index_slack > 0) {
            UploadGigaVoxelRange(
                heap->GetGPUIndexBuffer(),
                (new_h.index_offset + e.i_off + e.i_count) * sizeof(uint32_t),
                zero_indices.data(), index_slack * sizeof(uint32_t), &queue, nullptr);
        }
    }

    auto new_subchunks_device = GetChunkNonEmptySubchunkMetadataBuffer()
        ->AllocateRefCounted(static_cast<uint32_t>(entries.size())).first;
    if (!new_subchunks_device) {
        heap->FreeChunk(new_h);
        return GigaVoxelUpdateResult::kOutOfMemory;
    }

    meta.subchunks.clear();
    meta.subchunks.reserve(entries.size());
    for (const auto & e : entries) {
        ChunkNonEmptySubchunkMetadataList::ChunkNonEmptySubchunkMetadata s {};
        s.subchunk_vertex_offset = e.v_off;
        s.subchunk_vertex_count = e.v_count;
        s.subchunk_vertex_capacity = e.v_cap;
        s.subchunk_index_offset = e.i_off;
        s.subchunk_index_count = e.i_count;
        s.subchunk_index_capacity = e.i_cap;
        s.subchunk_index = e.subchunk_index;
        s.opaque = e.opaque;
        s.triangle_groups = e.triangle_groups;
        meta.subchunks.push_back(s);
    }
    meta.subchunks_device = new_subchunks_device;
    meta.materials_device = new_materials;
    meta.last_update_frame = RHI::Get().GetFrameIndex();
    UploadSubchunkMetadata(meta, queue);
    heap->UpdateChunkHeader(new_h, meta.subchunks_device.Raw(),
                            meta.materials_device.Raw(), &queue);

    hit->second = new_h;
    record.current->handle = new_h;

    const auto edited = std::find_if(entries.begin(), entries.end(), [](const auto & entry) {
        return !entry.gpu_source;
    });
    mi_assert(edited != entries.end(), "Missing hot-edit host payload.");
    ReplaceHostSubchunk(record, subchunk_index, opaque, triangle_groups, edited->vertices,
                        edited->indices, edited->materials);

    chunk_blas_dirty_.insert(id);
    MarkRasterDrawDirty(id);
    BumpInstancesRevision();
    SetDirty();
    return GigaVoxelUpdateResult::kSuccess;
}

GigaVoxelUpdateResult GigaVoxel::UpdateSubchunk_Async(
    GigaVoxelChunkId id,
    uint32_t subchunk_index,
    bool opaque,
    GigaVoxelSubchunkTriangleGroups triangle_groups,
    std::vector<GigaVoxelVertex> vertices,
    std::vector<uint32_t> indices,
    std::vector<uint32_t> triangle_materials) {
    if (vertices.empty() || indices.empty() || indices.size() % 3 != 0 ||
        triangle_materials.size() != indices.size() / 3 ||
        subchunk_index >= GIGA_VOXEL_MAX_SUBCHUNKS_PER_CHUNK ||
        !triangle_groups.Fits(opaque, static_cast<uint32_t>(indices.size() / 3))) {
        return GigaVoxelUpdateResult::kInvalidArgument;
    }
    DebugAssertSubchunkGeometryValid(vertices, indices, triangle_materials);

    auto hit = chunk_handles_.find(id);
    auto record_it = chunk_records_.find(id);
    if (hit == chunk_handles_.end() || record_it == chunk_records_.end()
        || !record_it->second.current) {
        return GigaVoxelUpdateResult::kInvalidArgument;
    }
    auto & record = record_it->second;
    if (record.target_representation != GigaVoxelChunkRepresentation::kVC) {
        // TFC and LFC stay cold and use whole-chunk replacement. The VC cold-edit
        // path below deliberately promotes to hot and is therefore not valid here.
        return GigaVoxelUpdateResult::kInvalidArgument;
    }
    // Cold chunks become hot on the first edit. Build the hot layout directly
    // from the cold source; promoting first would allocate a second full layout
    // only to replace it immediately.
    if (hit->second.residency == GigaVoxelChunkResidency::kCold) {
        return RebuildHotChunk(id, subchunk_index, opaque, triangle_groups,
                               std::move(vertices), std::move(indices),
                               std::move(triangle_materials));
    }
    auto find_subchunk = [subchunk_index](auto & subchunks) {
        return std::find_if(subchunks.begin(), subchunks.end(),
            [subchunk_index](const auto & s) { return s.subchunk_index == subchunk_index; });
    };
    auto sub_it = find_subchunk(record.current->subchunks.subchunks);
    if (sub_it == record.current->subchunks.subchunks.end() ||
        vertices.size() > sub_it->subchunk_vertex_capacity ||
        indices.size() > sub_it->subchunk_index_capacity) {
        return RebuildHotChunk(id, subchunk_index, opaque, triangle_groups,
                               std::move(vertices), std::move(indices),
                               std::move(triangle_materials));
    }

    GigaVoxelChunkHandle & h = hit->second;
    auto & meta = record.current->subchunks;

    auto & queue = RHI::Get().GetGraphicsCommandQueue();
    auto * heap = GetGlobalGeometryHeap();
    UploadGigaVoxelRange(
        heap->GetGPUVertexBuffer(),
        (h.vertex_offset + sub_it->subchunk_vertex_offset) * sizeof(GigaVoxelVertex),
        vertices.data(), vertices.size() * sizeof(GigaVoxelVertex), &queue, nullptr);
    const uint32_t vertex_slack =
        sub_it->subchunk_vertex_capacity - static_cast<uint32_t>(vertices.size());
    if (vertex_slack > 0) {
        std::vector<GigaVoxelVertex> zeros(
            vertex_slack, GigaVoxelVertex{glm::vec3(0.0f)});
        UploadGigaVoxelRange(
            heap->GetGPUVertexBuffer(),
            (h.vertex_offset + sub_it->subchunk_vertex_offset + vertices.size()) * sizeof(GigaVoxelVertex),
            zeros.data(), zeros.size() * sizeof(GigaVoxelVertex), &queue, nullptr);
    }

    UploadGigaVoxelRange(
        heap->GetGPUIndexBuffer(),
        (h.index_offset + sub_it->subchunk_index_offset) * sizeof(uint32_t),
        indices.data(), indices.size() * sizeof(uint32_t), &queue, nullptr);
    const uint32_t index_slack =
        sub_it->subchunk_index_capacity - static_cast<uint32_t>(indices.size());
    if (index_slack > 0) {
        std::vector<uint32_t> zeros(index_slack, 0);
        UploadGigaVoxelRange(
            heap->GetGPUIndexBuffer(),
            (h.index_offset + sub_it->subchunk_index_offset + indices.size()) * sizeof(uint32_t),
            zeros.data(), zeros.size() * sizeof(uint32_t), &queue, nullptr);
    }

    RHIBufferSpan material_span = meta.materials_device->GetRHI(0);
    material_span.offset += size_t(sub_it->subchunk_index_offset / 3) * sizeof(uint32_t);
    material_span.size = triangle_materials.size() * sizeof(uint32_t);
    if (material_span.size > 0) {
        Helpers::Upload_Async(queue, material_span,
                              triangle_materials.data(), material_span.size);
    }

    sub_it->subchunk_vertex_count = static_cast<uint32_t>(vertices.size());
    sub_it->subchunk_index_count = static_cast<uint32_t>(indices.size());
    sub_it->opaque = opaque;
    sub_it->triangle_groups = triangle_groups;
    meta.last_update_frame = RHI::Get().GetFrameIndex();
    UploadSubchunkMetadata(meta, queue);
    heap->UpdateChunkHeader(h, meta.subchunks_device.Raw(),
                            meta.materials_device.Raw(), &queue);

    ReplaceHostSubchunk(record, subchunk_index, opaque, triangle_groups,
                        vertices, indices, triangle_materials);

    chunk_blas_dirty_.insert(id);
    MarkRasterDrawDirty(id);
    BumpInstancesRevision();
    SetDirty();
    return GigaVoxelUpdateResult::kSuccess;
}

bool GigaVoxel::DemoteChunkToCold(GigaVoxelChunkId id) {
    auto hit = chunk_handles_.find(id);
    auto record_it = chunk_records_.find(id);
    if (hit == chunk_handles_.end() || record_it == chunk_records_.end()
        || !record_it->second.current) return false;
    GigaVoxelChunkHandle & old_h = hit->second;
    auto & record = record_it->second;
    auto & meta = record.current->subchunks;
    if (!old_h.valid || old_h.IsEmpty() ||
        old_h.residency != GigaVoxelChunkResidency::kHot) {
        return true;
    }

    uint32_t total_v = 0;
    uint32_t total_i = 0;
    for (const auto & s : meta.subchunks) {
        total_v += s.subchunk_vertex_count;
        total_i += s.subchunk_index_count;
    }

    auto * heap = GetGlobalGeometryHeap();
    const GigaVoxelChunkHandle new_h = [&] {
        GigaVoxelChunkHandle h = heap->AllocateChunkGeometry(
            total_v, total_i, GigaVoxelChunkResidency::kCold);
        if (!h.valid) return h;
        h.chunk_header_index = old_h.chunk_header_index;
        h.header_slot_keeper = old_h.header_slot_keeper;
        h.coord = old_h.coord;
        return h;
    }();
    if (!new_h.valid) return false;

    auto new_materials = GetChunkMaterialBuffer()
        ->AllocateRefCounted(total_i / 3).first;
    if (!new_materials) return false;
    auto & queue = RHI::Get().GetGraphicsCommandQueue();
    uint32_t cold_v = 0;
    uint32_t cold_i = 0;
    for (auto & s : meta.subchunks) {
        CopyGigaVoxelRange(queue,
            {heap->GetGPUVertexBuffer(),
             (old_h.vertex_offset + s.subchunk_vertex_offset) * sizeof(GigaVoxelVertex),
             s.subchunk_vertex_count * sizeof(GigaVoxelVertex)},
            {heap->GetGPUVertexBuffer(),
             (new_h.vertex_offset + cold_v) * sizeof(GigaVoxelVertex),
             s.subchunk_vertex_count * sizeof(GigaVoxelVertex)});
        CopyGigaVoxelRange(queue,
            {heap->GetGPUIndexBuffer(),
             (old_h.index_offset + s.subchunk_index_offset) * sizeof(uint32_t),
             s.subchunk_index_count * sizeof(uint32_t)},
            {heap->GetGPUIndexBuffer(),
             (new_h.index_offset + cold_i) * sizeof(uint32_t),
             s.subchunk_index_count * sizeof(uint32_t)});
        CopyGigaVoxelMaterialRange(queue,
            meta.materials_device.Raw(), s.subchunk_index_offset / 3,
            new_materials.Raw(), cold_i / 3,
            s.subchunk_index_count / 3);

        s.subchunk_vertex_offset = cold_v;
        s.subchunk_vertex_capacity = s.subchunk_vertex_count;
        s.subchunk_index_offset = cold_i;
        s.subchunk_index_capacity = s.subchunk_index_count;
        cold_v += s.subchunk_vertex_count;
        cold_i += s.subchunk_index_count;
    }
    meta.materials_device = new_materials;
    meta.last_update_frame = RHI::Get().GetFrameIndex();
    UploadSubchunkMetadata(meta, queue);
    heap->UpdateChunkHeader(new_h, meta.subchunks_device.Raw(),
                            meta.materials_device.Raw(), &queue);

    hit->second = new_h;
    record.current->handle = new_h;
    --hot_chunk_count_;
    chunk_blas_dirty_.insert(id);
    MarkRasterDrawDirty(id);
    BumpInstancesRevision();
    SetDirty();
    return true;
}

void GigaVoxel::EvictHotChunks(GigaVoxelChunkId pinned, size_t max_count) {
    for (size_t n = 0; n < max_count; ++n) {
        GigaVoxelChunkId victim = kInvalidGigaVoxelChunkId;
        uint64_t oldest = UINT64_MAX;
        for (const auto & [id, h] : chunk_handles_) {
            if (id == pinned) continue;
            if (!h.valid || h.IsEmpty() ||
                h.residency != GigaVoxelChunkResidency::kHot) {
                continue;
            }
            auto record = chunk_records_.find(id);
            if (record == chunk_records_.end() || !record->second.current) continue;
            if (record->second.current->subchunks.last_update_frame < oldest) {
                oldest = record->second.current->subchunks.last_update_frame;
                victim = id;
            }
        }
        if (victim == kInvalidGigaVoxelChunkId) return;
        // Demotion records the GPU copies and swaps the handle immediately. The
        // released hot range is recycled after the delayed-destruction window,
        // so this call only starts the reclamation; the upload will be retried.
        if (!DemoteChunkToCold(victim)) return;
    }
}

void GigaVoxel::TickChunkResidency() {
    const uint64_t frame = RHI::Get().GetFrameIndex();
    if (last_residency_tick_frame_ == frame) return;
    last_residency_tick_frame_ = frame;
    // Hot chunks exist only after an edit. Scanning the handle index for them
    // costs a pass over every chunk of the asset.
    if (hot_chunk_count_ == 0) return;

    // Start retiring the oldest hot chunks once the fixed hot region is close to full.
    const GigaVoxelHeapPressure pressure = GetGlobalGeometryHeap()->GetPressure();
    const bool hot_high_water =
        (pressure.vertex_hot_capacity > 0 &&
         pressure.vertex_hot_used * 100 >= pressure.vertex_hot_capacity * kHotPressurePercent) ||
        (pressure.index_hot_capacity > 0 &&
         pressure.index_hot_used * 100 >= pressure.index_hot_capacity * kHotPressurePercent);
    if (hot_high_water) {
        EvictHotChunks(kInvalidGigaVoxelChunkId, kMaxCoolingTransitionsPerFrame);
        return;
    }

    uint32_t cooled = 0;
    for (auto & [id, h] : chunk_handles_) {
        if (cooled >= kMaxCoolingTransitionsPerFrame) break;
        if (!h.valid || h.IsEmpty() ||
            h.residency != GigaVoxelChunkResidency::kHot) {
            continue;
        }
        auto record = chunk_records_.find(id);
        if (record == chunk_records_.end() || !record->second.current) continue;
        if (frame < record->second.current->subchunks.last_update_frame + kHotChunkIdleFrames) continue;
        if (DemoteChunkToCold(id)) ++cooled;
    }
}

void GigaVoxel::RemoveChunk(GigaVoxelChunkId id) {
    if (FindLFCNode(id)) {
        RemoveLFCNode(lfc_id_to_key_.at(id));
        return;
    }
    auto it = chunk_records_.find(id);
    if (it == chunk_records_.end()) return;
    RetireDevicePayload(id, it->second);
    it->second.pending = {};
    it->second.upload = {};
    host_cache_.Invalidate(GigaVoxelHostCacheKey::Exact(id));
    chunk_records_.erase(it);
    BumpInstancesRevision();
    SetDirty();
}

void GigaVoxel::BuildDirtyChunkBLAS_Async(DeviceBindlessResourceAllocator * alloc, RHICommandQueueGraphics & queue,
                                          RendererViewCpuProfile * cpu_profile) {

    if (!dirty_ && chunk_blas_dirty_.empty()) return;

    // Lazy device-object creation (bindless slot).
    if (!device_giga_voxel_) {
        device_giga_voxel_ = new DeviceGigaVoxel(alloc);
        mi_check(device_giga_voxel_->IsValid(), "Failed to allocate GigaVoxel slot.");
    }

    if (dirty_) {
        GigaVoxelHeader header {};
        header.AtlasBindlessIndex = GetGlobalAtlasBindlessIndex();
        Helpers::Upload_Async(queue, alloc->GetGigaVoxelHeaderBuffer(),
                              sizeof(GigaVoxelHeader) * device_giga_voxel_->GetIndex(), header);
    }

    // Build per-chunk BLAS for every dirty chunk
    // Each chunk's BLAS references its own vertex/index span (offset+count from
    // the handle). Indices are subchunk-local.
    bool regular_rt_changed = false;
    if (ray_traced_) {
        auto gpu_vbuf = GetGlobalGeometryHeap()->GetGPUVertexBuffer();
        auto gpu_ibuf = GetGlobalGeometryHeap()->GetGPUIndexBuffer();
        for (GigaVoxelChunkId id : chunk_blas_dirty_) {
            auto it = chunk_handles_.find(id);
            auto * record = FindChunkRecord(id);
            if (it == chunk_handles_.end() || !record || !record->current)
                continue;
            const GigaVoxelChunkHandle & h = it->second;
            if (!h.valid || h.IsEmpty()) continue;
            auto & payload = *record->current;
            const auto & subchunk_meta = payload.subchunks.subchunks;
            TRef<RHIAccelerationStructure> & blas_slot = payload.blas;
            auto num_subchunks = static_cast<uint32_t>(subchunk_meta.size());
            auto as_geom = queue.Allocate<RHIASGeometry[]>(num_subchunks);
            uint32_t as_geom_count = 0;
            // Each subchunk is a geometry.
            for (uint32_t i = 0; i < num_subchunks; i++) {
                auto cur_subchunk_meta = subchunk_meta[i];
                // Only the opaque and masked triangles are traced. They come
                // first in a subchunk; the translucent and the liquid ones are
                // drawn after the opaque lighting and let every ray through.
                const uint32_t traced_index_count = BinaryIndexCountOf(cur_subchunk_meta);
                if (traced_index_count == 0) continue;
                const uint32_t geometry_index = as_geom_count++;
                as_geom[geometry_index] = RHIASGeometry{
                    RHIASGeometryType::kTriangles,
                    cur_subchunk_meta.opaque ? (uint32_t)RHIASGeometryFlagBits::kOpaque : 0,
                    {
                        RHIBufferSpan{gpu_vbuf,
                                      (h.vertex_offset + cur_subchunk_meta.subchunk_vertex_offset) * sizeof(GigaVoxelVertex),
                                      cur_subchunk_meta.subchunk_vertex_count * sizeof(GigaVoxelVertex)},
                        sizeof(GigaVoxelVertex),
                        cur_subchunk_meta.subchunk_vertex_count,
                        RHIVertexAttributeFormatType::k3xFp32,
                        RHIBufferSpan{gpu_ibuf, (h.index_offset + cur_subchunk_meta.subchunk_index_offset) * sizeof(uint32_t),
                                      traced_index_count * sizeof(uint32_t)},
                        traced_index_count,
                        RHIIndexType::kUint32
                    }
                };
            }
            if (as_geom_count == 0) {
                // The chunk holds nothing that a ray can hit: it stays out of
                // the top level structure.
                blas_slot = nullptr;
                MarkRTInstanceDirty(id);
                SyncExactLFCCoverage(id);
                regular_rt_changed = true;
                continue;
            }
            float size_query_ms = 0.0f;
            RHIAccelerationStructureBuildSizesInfo sizes;
            {
                RendererViewCpuScope scope(size_query_ms);
                sizes = RHI::Get().GetAccelerationStructureBuildSizes({
                    RHIAccelerationStructureType::kBottomLevel,
                    RHIAccelerationStructureBuildFlagBits::kPreferFastTrace,
                    std::span<const RHIASGeometry>(as_geom, as_geom_count),
                    0
                });
            }
            float resource_create_ms = 0.0f;
            float as_create_ms = 0.0f;
            float scratch_create_ms = 0.0f;
            TRef<RHIBuffer> scratch;
            {
                RendererViewCpuScope scope(resource_create_ms);
                {
                    RendererViewCpuScope as_scope(as_create_ms);
                    if (!blas_slot || blas_slot->GetSize() < sizes.acceleration_structure_size) {
                        blas_slot = RHI::Get().CreateAccelerationStructure(
                            RHIAccelerationStructureType::kBottomLevel, sizes.acceleration_structure_size);
                    }
                }
                {
                    RendererViewCpuScope scratch_scope(scratch_create_ms);
                    scratch = RHI::Get().CreateBuffer(sizes.build_scratch_size,
                        RHIBufferUsageFlagBits::kAccelerationStructureScratch);
                }
            }
            auto build_info = RHIAccelerationStructureBuildGeometryInfo{
                RHIAccelerationStructureType::kBottomLevel,
                RHIAccelerationStructureBuildFlagBits::kPreferFastTrace,
                RHIAccelerationStructureBuildMode::kBuild,
                {},
                blas_slot.Raw(),
                {as_geom, as_geom_count}, {}, {}
            };
            float command_record_ms = 0.0f;
            {
                RendererViewCpuScope scope(command_record_ms);
                queue.AccelerationStructureBarrier(
                    blas_slot.Raw(),
                    RHIPipelineStageFlagBits::kRayTracing | RHIPipelineStageFlagBits::kAccelerationStructureBuild,
                    RHIPipelineStageFlagBits::kAccelerationStructureBuild,
                    RHIGPUAccessFlagBits::kAccelerationStructureRW,
                    RHIGPUAccessFlagBits::kAccelerationStructureRW);
                queue.BuildAccelerationStructure(build_info, scratch->GetSpan());
                queue.AccelerationStructureBarrier(
                    blas_slot.Raw(),
                    RHIPipelineStageFlagBits::kAccelerationStructureBuild,
                    RHIPipelineStageFlagBits::kRayTracing | RHIPipelineStageFlagBits::kAccelerationStructureBuild,
                    RHIGPUAccessFlagBits::kAccelerationStructureWrite,
                    RHIGPUAccessFlagBits::kAccelerationStructureRW);
            }
            QueueBLASDownload(*record, blas_slot.Raw());
            if (cpu_profile) {
                ++cpu_profile->giga_voxel_blas_build_count;
                cpu_profile->giga_voxel_blas_size_query_ms += size_query_ms;
                cpu_profile->giga_voxel_blas_resource_create_ms += resource_create_ms;
                cpu_profile->giga_voxel_blas_as_create_ms += as_create_ms;
                cpu_profile->giga_voxel_blas_scratch_create_ms += scratch_create_ms;
                cpu_profile->giga_voxel_blas_command_record_ms += command_record_ms;
            }
            // The BLAS completes the shared structural input for traced geometry.
            MarkRTInstanceDirty(id);
            if (FindLFCNode(id)) {
                lfc_debug_lists_dirty_ = true;
                if (const auto key = lfc_id_to_key_.find(id); key != lfc_id_to_key_.end()) {
                    SyncLFCNodeStats(key->second);
                    // BLAS completion jointly publishes a shared-cut node to both consumers.
                    if (lfc_coverage_.IsCut(key->second)) {
                        MaintainLFCNode(key->second, *FindLFCNodeByKey(key->second), false);
                        MaintainLFCNode(key->second, *FindLFCNodeByKey(key->second), true);
                    }
                }
                if (IsChunkRTVisible(id)) ++lfc_rt_instances_revision_;
            } else {
                SyncExactLFCCoverage(id);
                regular_rt_changed = true;
            }
        }
    }
    chunk_blas_dirty_.clear();
    // Only BLASes participating in the RT projection invalidate the cached instances.
    // Raster frustum visibility and draw-list changes stay out of PTLAS.
    if (regular_rt_changed) BumpInstancesRevision();
    SetDirty(false);
}

// ============================ GigaVoxelInstance =============================
GigaVoxelInstance::GigaVoxelInstance(Scene * scene)
    : Renderable(RenderableType::kGigaVoxelInstance, scene) {
    // Acquire a slot in the global GigaVoxelInstanceRTHeaderBuffer side table.
    auto * alloc = Renderer::Get().GetDeviceAllocator();
    rt_header_slot_ = alloc->AllocateGigaVoxelInstanceRTHeaderSlot();
}

GigaVoxelInstance::~GigaVoxelInstance() {
    if (giga_voxel_) giga_voxel_->UnregisterRTInstance(this);
    if (rt_header_slot_ != 0xFFFFFFFFu) {
        Renderer::Get().GetDeviceAllocator()->FreeGigaVoxelInstanceRTHeaderSlot(rt_header_slot_);
        rt_header_slot_ = 0xFFFFFFFFu;
    }
}

TRef<GigaVoxelInstance> GigaVoxelInstance::Create(Scene * scene, TRef<GigaVoxel> giga_voxel, Transform transform) {
    if (!scene || !giga_voxel) return {};
    auto inst = TRef(new GigaVoxelInstance(scene));
    if (inst->IsValid()) {
        inst->SetTransform(transform);
        inst->scene_ = scene;
        inst->giga_voxel_ = std::move(giga_voxel);  // instance owns the asset
        inst->giga_voxel_->RegisterRTInstance(inst.Raw());
        return std::move(inst);
    }
    return {};
}

bool GigaVoxelInstance::BuildRTChunkInstance(GigaVoxelChunkId id,
    RenderableBLASInstance & desc, uint32_t & group) const {
    if (!giga_voxel_ || !giga_voxel_->IsChunkRTVisible(id)) return false;
    const auto * record = giga_voxel_->FindChunkRecord(id);
    if (!record || !record->current || !record->current->blas) return false;
    const auto partition = giga_voxel_->chunk_partitions_.find(id);
    if (partition == giga_voxel_->chunk_partitions_.end()) return false;

    const auto & handle = record->current->handle;
    const glm::dvec3 origin = glm::dvec3(GigaVoxelChunkWorldBase(record->coord));
    const auto & local_aabb = record->current->local_aabb;
    Transform chunk_transform = GetTransform();
    chunk_transform.position = chunk_transform.TransformPoint(origin);

    desc = {};
    desc.blas = record->current->blas.Raw();
    desc.transform = WorldBaseTransform::FromTransform(chunk_transform);
    desc.instance_custom_index = (rt_header_slot_ << 16) | handle.chunk_header_index;
    desc.instance_mask = 0xFF;
    desc.instance_contribution_to_hit_group_index = kClassRegistrator.GetClassIndex();
    desc.partition_index = partition->second.id;
    desc.explicit_aabb = WorldAABB(local_aabb).Transformed(chunk_transform);
    group = partition->second.id;
    return true;
}

RTPartitionHandle GigaVoxelInstance::AcquireRTPartition(uint32_t group) {
    if (const auto it = rt_partition_groups_.find(group); it != rt_partition_groups_.end()) {
        return it->second.handle;
    }
    RTPartitionGroup record;
    record.handle = GetRTInstances().CreatePartition();
    auto [it, inserted] = rt_partition_groups_.emplace(group, record);
    mi_check(inserted, "GigaVoxel RT partition group was created twice.");
    return it->second.handle;
}

void GigaVoxelInstance::ReleaseRTPartition(uint32_t group) {
    const auto it = rt_partition_groups_.find(group);
    if (it == rt_partition_groups_.end() || it->second.member_count != 0) return;
    GetRTInstances().ReleasePartition(it->second.handle);
    rt_partition_groups_.erase(it);
}

void GigaVoxelInstance::MarkRTInstanceDirty(GigaVoxelChunkId id) {
    if (rt_dirty_chunk_set_.insert(id).second) rt_dirty_chunks_.push_back(id);
}

void GigaVoxelInstance::SyncRTChunk(GigaVoxelChunkId id) {
    RenderableBLASInstance desc {};
    uint32_t group = UINT32_MAX;
    const bool valid = BuildRTChunkInstance(id, desc, group);
    auto existing = rt_chunk_instances_.find(id);
    if (!valid) {
        if (existing == rt_chunk_instances_.end()) return;
        GetRTInstances().RemoveInstance(existing->second.handle);
        auto & group_record = rt_partition_groups_[existing->second.group];
        mi_check(group_record.member_count > 0, "GigaVoxel RT group membership underflow.");
        if (group_record.member_count > 0) --group_record.member_count;
        const uint32_t old_group = existing->second.group;
        rt_chunk_instances_.erase(existing);
        ReleaseRTPartition(old_group);
        return;
    }

    if (existing == rt_chunk_instances_.end()) {
        const auto partition = AcquireRTPartition(group);
        const auto handle = GetRTInstances().CreateInstance(partition, desc);
        if (!handle) {
            ReleaseRTPartition(group);
            return;
        }
        rt_chunk_instances_.emplace(id, RTChunkInstance {handle, group});
        ++rt_partition_groups_[group].member_count;
        return;
    }

    if (existing->second.group != group) {
        const auto partition = AcquireRTPartition(group);
        GetRTInstances().MoveInstance(existing->second.handle, partition);
        ++rt_partition_groups_[group].member_count;
        auto & old_record = rt_partition_groups_[existing->second.group];
        mi_check(old_record.member_count > 0, "GigaVoxel RT group membership underflow.");
        if (old_record.member_count > 0) --old_record.member_count;
        const uint32_t old_group = existing->second.group;
        existing->second.group = group;
        ReleaseRTPartition(old_group);
    }
    GetRTInstances().UpdateInstance(existing->second.handle, desc);
}

void GigaVoxelInstance::SyncRTInstances() {
    if (!giga_voxel_) return;
    const uint64_t frame = RHI::Get().GetFrameIndex();
    if (rt_sync_frame_ == frame) return;
    rt_sync_frame_ = frame;
    if (rt_sync_all_ || IsTransformDirty()) {
        for (const auto & [id, record] : giga_voxel_->chunk_records_) SyncRTChunk(id);
        for (const auto & [key, node] : giga_voxel_->lfc_nodes_) SyncRTChunk(node.id);
        rt_sync_all_ = false;
    }
    for (const auto id : rt_dirty_chunks_) SyncRTChunk(id);
    rt_dirty_chunks_.clear();
    rt_dirty_chunk_set_.clear();
}

void GigaVoxelInstance::RebuildVisibleAABB() {
    // The asset aggregates the bounds of its device payloads on the LFC key tree
    // whenever a payload is published or retired. Only the transform is left.
    if (!giga_voxel_) {
        aabb_ = AABB::Empty();
        world_aabb_ = WorldAABB::Empty();
        return;
    }
    const AABB asset_aabb = giga_voxel_->GetPayloadBounds();
    giga_voxel_->lfc_payload_bounds_dirty_ = false;
    raster_draw_revision_seen_ = giga_voxel_->raster_draw_revision_;
    const glm::dmat4x3 to_world = GetTransform().GetToWorldTransformMatrix();
    aabb_ = asset_aabb;
    world_aabb_ = asset_aabb.IsValid() ? WorldAABB(asset_aabb).Transformed(to_world) : WorldAABB::Empty();
}

void GigaVoxelInstance::Update([[maybe_unused]] RendererView * view, [[maybe_unused]] RenderGraphBuilder & builder) {
    // Build per-chunk BLAS for any dirty chunks.  BLAS build commands land before the TLAS gather later this frame.
    // This runs every frame: the asset is streamed (chunks are uploaded at any time via UploadChunk) and the instance has no way to know in advance which
    // frame the asset changed.
    auto * alloc = Renderer::Get().GetDeviceAllocator();
    if (giga_voxel_) {
        RendererViewCpuScope scope(view->cpu_profile_.giga_voxel_chunk_streaming_ms);
        giga_voxel_->TickChunkStreaming(glm::vec3(view->camera_.position), GetTransform(), &view->cpu_profile_);
    }
    if (giga_voxel_) {
        RendererViewCpuScope scope(view->cpu_profile_.giga_voxel_lfc_streaming_ms);
        giga_voxel_->TickLFCStreaming(view, GetTransform());
    }
    // Local idle cooling runs before the dirty-BLAS build so a demoted chunk's
    // BLAS rebuild sees the new cold range in the same frame.
    if (giga_voxel_) giga_voxel_->TickChunkResidency();
    if (giga_voxel_ && giga_voxel_->HasDirtyBLAS()) {
        RendererViewCpuScope scope(view->cpu_profile_.giga_voxel_blas_build_ms);
        auto & queue = RHI::Get().GetGraphicsCommandQueue();
        giga_voxel_->BuildDirtyChunkBLAS_Async(alloc, queue, &view->cpu_profile_);
        SetBLASUpdated(true);
    }

    // Payload publications and retirements refresh only the culling AABB. RT
    // descriptors are synchronized independently through the chunk dirty
    // protocol below.
    const bool refresh_visible_aabb = giga_voxel_
        && (giga_voxel_->lfc_payload_bounds_dirty_ || IsTransformDirty());
    if (refresh_visible_aabb) {
        RendererViewCpuScope scope(view->cpu_profile_.giga_voxel_visible_aabb_ms);
        RebuildVisibleAABB();
    }

    // Refresh this instance's row in the GigaVoxelInstanceRTHeaderBuffer side
    // table every frame. RT hit shaders index it via the high 8 bits of the
    // per-chunk InstanceCustomIndex to recover {RenderableIndex, GigaVoxelIndex}.
    // GigaVoxelIndex can change when device_giga_voxel_ is lazily created, so we
    // re-upload unconditionally (cheap: 8 bytes).
    if (alloc && rt_header_slot_ != 0xFFFFFFFFu) {
        GigaVoxelInstanceRTHeader row {};
        row.RenderableIndex = GetIndex();
        row.GigaVoxelIndex = (giga_voxel_ && giga_voxel_->GetDeviceGigaVoxel())
            ? giga_voxel_->GetDeviceGigaVoxel()->GetIndex() : 0xFFFFFFFFu;
        Helpers::Upload_Async(
            RHI::Get().GetGraphicsCommandQueue(),
            RHIBufferSpan{alloc->GetGigaVoxelInstanceRTHeaderBuffer(),
                          rt_header_slot_ * sizeof(GigaVoxelInstanceRTHeader),
                          sizeof(GigaVoxelInstanceRTHeader)},
            &row, sizeof(row));
    }
    {
        RendererViewCpuScope scope(view->cpu_profile_.rt_instance_sync_ms);
        SyncRTInstances();
    }

    // Intentionally do NOT clear dirty_: the instance should be updated every frame.
    // Update runs unconditionally.
}

std::span<const RenderableBLASInstance> GigaVoxelInstance::GetPartitionedBLASInstances() const {
    // Compatibility and diagnostics only. The renderer consumes RTInstanceTable
    // directly and never builds this snapshot in its hot path.
    cached_instances_.clear();
    const auto & table = GetRTInstances().GetTable();
    for (const auto & [id, record] : rt_chunk_instances_) {
        const uint32_t slot = record.handle.slot;
        if (!table.IsSlotPresent(slot) || !table.IsSlotTraceActive(slot)) continue;
        cached_instances_.push_back(table.GetSlotDescriptor(slot));
        cached_instances_.back().partition_index = table.GetSlotPartitionIndex(slot);
    }
    return std::span<const RenderableBLASInstance>(cached_instances_);
}

RenderableHeader GigaVoxelInstance::GetDeviceRenderableHeader() const {
    return std::bit_cast<RenderableHeader>(GigaVoxelInstanceHeader{
        giga_voxel_ && giga_voxel_->GetDeviceGigaVoxel() ? giga_voxel_->GetDeviceGigaVoxel()->GetIndex() : 0xFFFFFFFFu,
        0, 0, GetRenderableFlags()
    });
}

RHIAccelerationStructure * GigaVoxelInstance::GetBLAS() const {
    // Chunk BLASes are exposed through RTInstanceTable; there is no single BLAS
    // representing the whole GigaVoxelInstance.
    return nullptr;
}

RayTracedRenderableClassRegistrator<GigaVoxelInstance> GigaVoxelInstance::kClassRegistrator("GigaVoxel", "GigaVoxel");

uint32_t GigaVoxelInstance::GetRayTracedClassIndex() const {
    return kClassRegistrator.GetClassIndex();
}

uint32_t GigaVoxelInstance::GetInstanceCustomIndex() const {
    // BuildRTChunkInstance encodes [RTHeaderIndex:8][chunk_header_index:16].
    // The legacy single-BLAS contract uses the plain RenderableIndex.
    return GetIndex();
}

bool GigaVoxelInstance::IsEmpty() const {
    return !giga_voxel_ || (giga_voxel_->chunk_records_.empty() && giga_voxel_->lfc_nodes_.empty());
}

MI_NAMESPACE_END
