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

#include "shaders/shared/SharedRenderable.hlsl"
#include "rdg/rdg_ray_tracing_registry.h"

MI_NAMESPACE_BEGIN

static void ReleaseChunkPartitionDelayed(DeviceBindlessResourceAllocator * owner, uint32_t partition) {
    if (auto * partition_allocator = owner->GetPartitionAllocator()) {
        partition_allocator->FreePartition(partition);
    }
}

// ============================= DeviceGigaVoxel =============================
DeviceGigaVoxel::DeviceGigaVoxel(DeviceBindlessResourceAllocator * allocator) {
    slot_ = allocator->AllocateGigaVoxelSlotKeeper();
}

DeviceGigaVoxel::~DeviceGigaVoxel() {
    // Slot is freed (delayed) by the SlotKeeper. Geometry lives in the
    // GigaVoxelGeometryHeap (owned by GigaVoxel); per-chunk BLASes are also on
    // the GigaVoxel asset — neither lives here.
}

// ================================ GigaVoxel =================================
// The global atlas + geometry heap now live on DeviceBindlessResourceAllocator
// (owned there so they are destroyed before the RHI singleton, fixing the exit
// crash from static-destruction order). These statics are thin delegates.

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
    auto * allocator = Renderer::Get().GetDeviceAllocator();
    auto * partition_allocator = allocator->GetPartitionAllocator();
    mi_check(partition_allocator != nullptr, "GigaVoxel requires a partition allocator.");
    const uint32_t partition = partition_allocator->AllocatePartition();
    return ChunkPartition{
        partition,
        TRef<DelayedDestructionResource>(
            new TDelayedReleaseKeeper<DeviceBindlessResourceAllocator>(
                allocator, partition, &ReleaseChunkPartitionDelayed))
    };
}

void GigaVoxel::UpdateChunkPartition(GigaVoxelChunkId id, GigaVoxelChunkCoord coord,
                                     GigaVoxelChunkRepresentation representation) {
    const auto old_representation = chunk_representations_.find(id);
    const auto old_coord = chunk_coords_.find(id);
    if (representation == GigaVoxelChunkRepresentation::kTFC &&
        old_representation != chunk_representations_.end() &&
        old_representation->second == GigaVoxelChunkRepresentation::kTFC &&
        old_coord != chunk_coords_.end()) {
        const auto group_coord = GetGigaVoxelTFCPartitionGroupCoord(coord);
        if (GetGigaVoxelTFCPartitionGroupCoord(old_coord->second) == group_coord) {
            // A whole-mesh replacement within one group keeps both membership and
            // the partition id stable. Also repair a missing per-chunk reference
            // without disturbing the other members.
            auto & group = tfc_partition_groups_[group_coord];
            if (group.members.empty()) group.partition = AllocateChunkPartition();
            group.members.insert(id);
            chunk_partitions_[id] = group.partition;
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

    // Acquire the replacement first. Releasing the old VC entry or TFC
    // membership afterwards cannot transiently destroy the new partition.
    ReleaseChunkPartition(id);
    chunk_partitions_[id] = std::move(new_partition);
}

void GigaVoxel::ReleaseChunkPartition(GigaVoxelChunkId id) {
    const auto representation = chunk_representations_.find(id);
    const auto coord = chunk_coords_.find(id);
    if (representation != chunk_representations_.end() &&
        representation->second == GigaVoxelChunkRepresentation::kTFC &&
        coord != chunk_coords_.end()) {
        const auto group_coord = GetGigaVoxelTFCPartitionGroupCoord(coord->second);
        auto group = tfc_partition_groups_.find(group_coord);
        if (group != tfc_partition_groups_.end()) {
            group->second.members.erase(id);
            if (group->second.members.empty()) {
                // Erasing the group drops its owning keeper. Per-chunk TRefs may
                // extend that keeper briefly; final id release remains delayed.
                tfc_partition_groups_.erase(group);
            }
        }
    }
    chunk_partitions_.erase(id);
}

GigaVoxelChunkDebugInfo GigaVoxel::GetChunkDebugInfo(GigaVoxelChunkId id) const {
    GigaVoxelChunkDebugInfo info {};
    const auto handle = chunk_handles_.find(id);
    if (handle == chunk_handles_.end() || !handle->second.valid) return info;
    info.valid = true;
    info.residency = handle->second.residency;
    if (const auto it = chunk_representations_.find(id); it != chunk_representations_.end()) {
        info.representation = it->second;
    }
    if (const auto it = chunk_partitions_.find(id); it != chunk_partitions_.end()) {
        info.partition_id = it->second.id;
    }
    return info;
}

// Epsilon for geometry validity guards. Degenerate triangles (area below this)
// must NOT reach the renderer layer — the producer (greedy mesher) is contracted
// to skip zero-area quads. A BLAS built over sliver/coincident triangles can
// yield a malformed BVH that hard-hangs the driver during the partitioned-TLAS
// build or traversal. This check is DEBUG-ONLY: in release the contract is
// trusted (filtering in the renderer would be wasted perf on every upload).
constexpr float kGigaVoxelGeometryEps = 1e-6f;

// Debug-only contract check: no degenerate (zero/near-zero-area) triangles,
// no out-of-range indices, and a per-triangle material table parallel to the
// index buffer. The producer must guarantee all three; this just catches
// violations early in debug.
static void DebugAssertChunkGeometryValid([[maybe_unused]] const std::vector<GigaVoxelVertex> & vertices,
                                          [[maybe_unused]] const std::vector<uint32_t> & indices,
                                          [[maybe_unused]] const std::vector<uint32_t> & triangle_materials) {
#ifndef NDEBUG
    (void)vertices;
    mi_assert(triangle_materials.size() == indices.size() / 3,
              "GigaVoxel chunk triangle material table is not parallel to the index buffer (producer bug).");
#endif
}

// Subchunk-local indices require validating against that subchunk's own vertex
// slice, not the whole chunk's vertex array.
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

// Recompute the full asset world AABB from all live chunks' local AABBs (each
// translated to world by its chunk origin). This is the last-resort fallback
// for incremental maintenance; prefer the incremental path in UploadChunk /
// RemoveChunk. Operates purely on the per-chunk local AABBs + coords (no vertex
// scan), so it does NOT depend on the geometry heap.
static void RecomputeAABB(const std::unordered_map<GigaVoxelChunkId, AABB> & local_aabbs,
                          const std::unordered_map<GigaVoxelChunkId, GigaVoxelChunkCoord> & coords,
                          AABB & out) {
    out = AABB::Empty();
    for (const auto & [id, local] : local_aabbs) {
        auto cit = coords.find(id);
        if (cit == coords.end()) continue;
        glm::vec3 origin = GigaVoxelChunkWorldOrigin(cit->second);
        out.Encapsulate(AABB(local.min + origin, local.max + origin));
    }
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
                               GigaVoxelChunkRepresentation::kVC, residency);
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
                               GigaVoxelChunkResidency::kCold);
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
                                             GigaVoxelChunkResidency residency) {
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
    // Debug-only contract check: the producer (greedy mesher) must not hand the
    // renderer degenerate triangles — a BLAS over them can hard-hang the driver.
    // Release builds trust the contract (no per-upload filtering cost).
    DebugAssertChunkGeometryValid(vertices, indices, triangle_materials);
    // Empty results are revision updates too: remove any previous geometry and
    // avoid sending zero-sized ranges through the geometry/metadata allocators.
    if (vertices.empty()) {
        RemoveChunk(id);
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
        if (v_count == 0 || i_count == 0) continue;

        ChunkNonEmptySubchunkMetadataList::ChunkNonEmptySubchunkMetadata meta {};
        meta.subchunk_vertex_count = v_count;
        meta.subchunk_index_count = i_count;
        meta.subchunk_index = in_subchunk_metadata[i].subchunk_index;
        meta.opaque = in_subchunk_metadata[i].opaque;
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
        // Upload each subchunk's actual slice into its reserved slot; the unused
        // slack is zeroed so reused slots never expose stale geometry (draws and
        // BLAS builds use the actual counts).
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
    // Allocate a per-chunk non-empty subchunk metadata list. An empty chunk has
    // no metadata; a null allocation then means "nothing to upload", not a
    // failure.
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
    // index layout (one entry per index slot / 3), so the existing chunk-local
    // primitive-index lookup remains valid for the whole-chunk draw.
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
    meta_list.draw_ranges.reserve(meta_list.subchunks.size());
    for (size_t i = 0; i < meta_list.subchunks.size(); ++i) {
        const auto & s = meta_list.subchunks[i];
        meta_list.draw_ranges.push_back(GigaVoxelSubchunkDrawRange{
            s.subchunk_vertex_offset, s.subchunk_vertex_count,
            s.subchunk_index_offset, s.subchunk_index_count,
            static_cast<uint32_t>(i)});
    }
    // Capture the old bounds before overwriting them. The old chunk stays alive
    // until the new version is fully allocated and uploaded, so a failed upload
    // leaves the previous contents untouched.
    AABB old_chunk_world_aabb = AABB::Empty();
    const bool had_old = chunk_aabbs_.count(id) && chunk_coords_.count(id);
    if (had_old) {
        glm::vec3 old_origin = GigaVoxelChunkWorldOrigin(chunk_coords_[id]);
        AABB old_local = chunk_aabbs_[id];
        old_chunk_world_aabb = AABB(old_local.min + old_origin, old_local.max + old_origin);
    }
    // Per-chunk local AABB from the uploaded vertices; the PTLAS world AABB
    // adds the chunk's world origin.
    AABB chunk_local_aabb {};
    if (!vertices.empty()) {
        chunk_local_aabb.min = vertices[0].position;
        chunk_local_aabb.max = vertices[0].position;
        for (const auto & v : vertices) {
            chunk_local_aabb.min = glm::min(chunk_local_aabb.min, v.position);
            // auto xx = glm::max(chunk_local_aabb.max, v.position);
            chunk_local_aabb.max = glm::max(chunk_local_aabb.max, v.position);
        }
    }

    // Partition assignment is part of publication. It can retain a TFC group,
    // acquire a new group, or allocate a fresh VC partition without disturbing
    // the old geometry before every allocation above has succeeded.
    UpdateChunkPartition(id, coord, representation);

    // Publish the new version and retire the old one. Its geometry range and
    // header slot are released through the delayed keepers.
    if (auto old = chunk_handles_.find(id); old != chunk_handles_.end()) {
        heap->FreeChunk(old->second);
        chunk_handles_.erase(old);
        chunk_BLAS_.erase(id);
    }
    chunk_handles_[id] = h;
    chunk_coords_[id] = coord;
    chunk_representations_[id] = representation;
    auto & stored_meta = chunk_subchunks_[id];
    stored_meta = std::move(meta_list);

    // Publish the chunk header row.
    heap->UpdateChunkHeader(h, stored_meta.subchunks_device.Raw(),
                            stored_meta.materials_device.Raw(), &upload_queue);

    // The partition was assigned before publication. The instance revision bump
    // below makes GigaVoxelInstance refresh its cached RT instances.
    chunk_aabbs_[id] = chunk_local_aabb;
    glm::vec3 origin = GigaVoxelChunkWorldOrigin(coord);
    AABB chunk_world_aabb(chunk_local_aabb.min + origin, chunk_local_aabb.max + origin);
    // This chunk's geometry changed -> its BLAS must be (re)built.
    chunk_blas_dirty_.insert(id);
    auto min_aabb_border = glm::equal(old_chunk_world_aabb.min, aabb_.min);
    auto max_aabb_border = glm::equal(old_chunk_world_aabb.max, aabb_.max);
    if (had_old && (glm::any(min_aabb_border) || glm::any(max_aabb_border))) {
        auto greater_min = glm::lessThan(old_chunk_world_aabb.min, chunk_world_aabb.min);
        auto smaller_max = glm::lessThan(chunk_world_aabb.max, old_chunk_world_aabb.max);
        if (glm::any(min_aabb_border & greater_min) || glm::any(max_aabb_border & smaller_max)) {
            // The chunk shrank but the old aabb border was shared -> need to
            // check all other chunks to find the new border (can't just shrink
            // the asset aabb by the delta).
            RecomputeAABB(chunk_aabbs_, chunk_coords_, aabb_);
        } else {
            // The chunk grew beyond the old aabb border -> just expand the asset aabb.
            aabb_.Encapsulate(chunk_world_aabb);
        }
    } else {
        // Just incremental update.
        aabb_.Encapsulate(chunk_world_aabb);
    }
    BumpInstancesRevision();
    SetDirty();
    return GigaVoxelUpdateResult::kSuccess;
}

void GigaVoxel::UploadSubchunkMetadata(ChunkNonEmptySubchunkMetadataList & meta_list,
                                       RHICommandQueueGraphics & queue) {
    using SubchunkMetaDevice = GigaVoxelChunkNonEmptySubchunkMetadata;
    meta_list.draw_ranges.clear();
    meta_list.draw_ranges.reserve(meta_list.subchunks.size());
    for (size_t i = 0; i < meta_list.subchunks.size(); ++i) {
        const auto & s = meta_list.subchunks[i];
        meta_list.draw_ranges.push_back(GigaVoxelSubchunkDrawRange{
            s.subchunk_vertex_offset, s.subchunk_vertex_count,
            s.subchunk_index_offset, s.subchunk_index_count,
            static_cast<uint32_t>(i)});
    }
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
    std::vector<GigaVoxelVertex> vertices,
    std::vector<uint32_t> indices,
    std::vector<uint32_t> triangle_materials) {
    if (vertices.empty() || indices.empty() || indices.size() % 3 != 0 ||
        triangle_materials.size() != indices.size() / 3) {
        return GigaVoxelUpdateResult::kInvalidArgument;
    }
    auto hit = chunk_handles_.find(id);
    auto mit = chunk_subchunks_.find(id);
    if (hit == chunk_handles_.end() || mit == chunk_subchunks_.end()) {
        return GigaVoxelUpdateResult::kInvalidArgument;
    }
    DebugAssertSubchunkGeometryValid(vertices, indices, triangle_materials);

    GigaVoxelChunkHandle & old_h = hit->second;
    auto & meta = mit->second;

    struct Entry {
        uint32_t subchunk_index {};
        bool opaque {};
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
        meta.subchunks.push_back(s);
    }
    meta.subchunks_device = new_subchunks_device;
    meta.materials_device = new_materials;
    meta.last_update_frame = RHI::Get().GetFrameIndex();
    UploadSubchunkMetadata(meta, queue);
    heap->UpdateChunkHeader(new_h, meta.subchunks_device.Raw(),
                            meta.materials_device.Raw(), &queue);

    hit->second = new_h;

    auto cit = chunk_coords_.find(id);
    if (cit != chunk_coords_.end()) {
        AABB & local = chunk_aabbs_[id];
        for (const auto & e : entries) {
            if (e.gpu_source) continue;
            for (const auto & v : e.vertices) local.Encapsulate(v.position);
        }
        glm::vec3 origin = GigaVoxelChunkWorldOrigin(cit->second);
        aabb_.Encapsulate(AABB(local.min + origin, local.max + origin));
    }

    chunk_blas_dirty_.insert(id);
    BumpInstancesRevision();
    SetDirty();
    return GigaVoxelUpdateResult::kSuccess;
}

GigaVoxelUpdateResult GigaVoxel::UpdateSubchunk_Async(
    GigaVoxelChunkId id,
    uint32_t subchunk_index,
    bool opaque,
    std::vector<GigaVoxelVertex> vertices,
    std::vector<uint32_t> indices,
    std::vector<uint32_t> triangle_materials) {
    if (vertices.empty() || indices.empty() || indices.size() % 3 != 0 ||
        triangle_materials.size() != indices.size() / 3 ||
        subchunk_index >= GIGA_VOXEL_MAX_SUBCHUNKS_PER_CHUNK) {
        return GigaVoxelUpdateResult::kInvalidArgument;
    }
    DebugAssertSubchunkGeometryValid(vertices, indices, triangle_materials);

    auto hit = chunk_handles_.find(id);
    auto mit = chunk_subchunks_.find(id);
    if (hit == chunk_handles_.end() || mit == chunk_subchunks_.end()) {
        return GigaVoxelUpdateResult::kInvalidArgument;
    }
    if (const auto representation = chunk_representations_.find(id);
        representation != chunk_representations_.end() &&
        representation->second == GigaVoxelChunkRepresentation::kTFC) {
        // TFC stays cold and uses whole-chunk replacement. The VC cold-edit path
        // below deliberately promotes to hot and is therefore not valid here.
        return GigaVoxelUpdateResult::kInvalidArgument;
    }
    // Cold chunks become hot on the first edit. Build the hot layout directly
    // from the cold source; promoting first would allocate a second full layout
    // only to replace it immediately.
    if (hit->second.residency == GigaVoxelChunkResidency::kCold) {
        return RebuildHotChunk(id, subchunk_index, opaque,
                               std::move(vertices), std::move(indices),
                               std::move(triangle_materials));
    }
    auto find_subchunk = [subchunk_index](auto & subchunks) {
        return std::find_if(subchunks.begin(), subchunks.end(),
            [subchunk_index](const auto & s) { return s.subchunk_index == subchunk_index; });
    };
    auto sub_it = find_subchunk(mit->second.subchunks);
    if (sub_it == mit->second.subchunks.end() ||
        vertices.size() > sub_it->subchunk_vertex_capacity ||
        indices.size() > sub_it->subchunk_index_capacity) {
        return RebuildHotChunk(id, subchunk_index, opaque,
                               std::move(vertices), std::move(indices),
                               std::move(triangle_materials));
    }

    GigaVoxelChunkHandle & h = hit->second;
    auto & meta = mit->second;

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
    meta.last_update_frame = RHI::Get().GetFrameIndex();
    UploadSubchunkMetadata(meta, queue);
    heap->UpdateChunkHeader(h, meta.subchunks_device.Raw(),
                            meta.materials_device.Raw(), &queue);

    // Conservative AABB expansion; a shrinking edit leaves a larger bound.
    auto cit = chunk_coords_.find(id);
    if (cit != chunk_coords_.end()) {
        AABB & local = chunk_aabbs_[id];
        for (const auto & v : vertices) local.Encapsulate(v.position);
        glm::vec3 origin = GigaVoxelChunkWorldOrigin(cit->second);
        aabb_.Encapsulate(AABB(local.min + origin, local.max + origin));
    }

    chunk_blas_dirty_.insert(id);
    BumpInstancesRevision();
    SetDirty();
    return GigaVoxelUpdateResult::kSuccess;
}

bool GigaVoxel::DemoteChunkToCold(GigaVoxelChunkId id) {
    auto hit = chunk_handles_.find(id);
    auto mit = chunk_subchunks_.find(id);
    if (hit == chunk_handles_.end() || mit == chunk_subchunks_.end()) return false;
    GigaVoxelChunkHandle & old_h = hit->second;
    auto & meta = mit->second;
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
    chunk_blas_dirty_.insert(id);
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
            auto it = chunk_subchunks_.find(id);
            if (it == chunk_subchunks_.end()) continue;
            if (it->second.last_update_frame < oldest) {
                oldest = it->second.last_update_frame;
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

    // Proactive eviction: retire the oldest hot chunks once the fixed hot region
    // is close to full, keeping headroom for the next uploads (the freed slots
    // come back after the delayed-destruction window).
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
        auto it = chunk_subchunks_.find(id);
        if (it == chunk_subchunks_.end()) continue;
        if (frame < it->second.last_update_frame + kHotChunkIdleFrames) continue;
        if (DemoteChunkToCold(id)) ++cooled;
    }
}

void GigaVoxel::RemoveChunk(GigaVoxelChunkId id) {
    auto it = chunk_handles_.find(id);
    if (it == chunk_handles_.end()) return;
    GetGlobalGeometryHeap()->FreeChunk(it->second);
    chunk_handles_.erase(it);
    chunk_BLAS_.erase(id);
    // World AABB of the removed chunk (local AABB translated by its origin).
    AABB removed_world_aabb = AABB::Empty();
    auto lit = chunk_aabbs_.find(id);
    auto cit = chunk_coords_.find(id);
    if (lit != chunk_aabbs_.end() && cit != chunk_coords_.end()) {
        glm::vec3 origin = GigaVoxelChunkWorldOrigin(cit->second);
        removed_world_aabb = AABB(lit->second.min + origin, lit->second.max + origin);
    }
    ReleaseChunkPartition(id);
    chunk_aabbs_.erase(id);
    chunk_coords_.erase(id);
    chunk_representations_.erase(id);
    chunk_blas_dirty_.erase(id);
    chunk_subchunks_.erase(id);
    {
        // If the removed chunk touched the asset AABB border, we need to check
        // all other chunks to find the new border
        auto min_aabb_border = glm::equal(removed_world_aabb.min, aabb_.min);
        auto max_aabb_border = glm::equal(removed_world_aabb.max, aabb_.max);
        if (glm::any(min_aabb_border) || glm::any(max_aabb_border)) {
            RecomputeAABB(chunk_aabbs_, chunk_coords_, aabb_);
        }
    }
    BumpInstancesRevision();
    SetDirty();
}

void GigaVoxel::ClearAllChunks() {
    for (auto & [id, h] : chunk_handles_) GetGlobalGeometryHeap()->FreeChunk(h);
    chunk_handles_.clear();
    chunk_BLAS_.clear();
    chunk_blas_dirty_.clear();
    chunk_subchunks_.clear();
    chunk_aabbs_.clear();
    chunk_coords_.clear();
    chunk_representations_.clear();
    chunk_partitions_.clear();
    tfc_partition_groups_.clear();
    aabb_ = AABB::Empty();
    BumpInstancesRevision();
    SetDirty();
}

void GigaVoxel::BuildDirtyChunkBLAS_Async(DeviceBindlessResourceAllocator * alloc, RHICommandQueueGraphics & queue) {

    // Nothing to do if no chunk changed AND the device header is already up to
    // date. The header write below is gated on `dirty_` (set by any topology
    // change); the per-chunk BLAS builds are gated on blas_dirty_.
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

    // ---- Build per-chunk BLAS for every dirty chunk ----
    // Each chunk's BLAS references its own vertex/index span (offset+count from
    // the handle). Indices are subchunk-local. The BLAS RHI object is created
    // lazily on the CPU (valid immediately); the build commands are recorded
    // for GPU execution.
    if (ray_traced_) {
        auto gpu_vbuf = GetGlobalGeometryHeap()->GetGPUVertexBuffer();
        auto gpu_ibuf = GetGlobalGeometryHeap()->GetGPUIndexBuffer();
        for (GigaVoxelChunkId id : chunk_blas_dirty_) {
            auto it = chunk_handles_.find(id);
            if (it == chunk_handles_.end()) {
                chunk_BLAS_.erase(id);
                continue;          // was removed
            }
            const GigaVoxelChunkHandle & h = it->second;
            if (!h.valid || h.IsEmpty()) {
                chunk_BLAS_.erase(id);          // was removed
                continue;
            }
            const auto & subchunk_meta = chunk_subchunks_.find(id)->second.subchunks;
            TRef<RHIAccelerationStructure> & blas_slot = chunk_BLAS_[id];
            auto num_subchunks = static_cast<uint32_t>(subchunk_meta.size());
            auto as_geom = queue.Allocate<RHIASGeometry[]>(num_subchunks);
            // Each subchunk is a geometry.
            for (uint32_t i = 0; i < num_subchunks; i++) {
                auto cur_subchunk_meta = subchunk_meta[i];
                as_geom[i] = RHIASGeometry{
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
                                      cur_subchunk_meta.subchunk_index_count * sizeof(uint32_t)},
                        cur_subchunk_meta.subchunk_index_count,
                        RHIIndexType::kUint32
                    }
                };
            }
            auto sizes = RHI::Get().GetAccelerationStructureBuildSizes({
                RHIAccelerationStructureType::kBottomLevel,
                RHIAccelerationStructureBuildFlagBits::kPreferFastTrace,
                std::span<const RHIASGeometry>(as_geom, num_subchunks),
                0
            });
            if (!blas_slot || blas_slot->GetSize() < sizes.acceleration_structure_size) {
                blas_slot = RHI::Get().CreateAccelerationStructure(
                    RHIAccelerationStructureType::kBottomLevel, sizes.acceleration_structure_size);
            }
            auto build_info = RHIAccelerationStructureBuildGeometryInfo{
                RHIAccelerationStructureType::kBottomLevel,
                RHIAccelerationStructureBuildFlagBits::kPreferFastTrace,
                RHIAccelerationStructureBuildMode::kBuild,
                {},
                blas_slot.Raw(),
                {as_geom, num_subchunks}, {}, {}
            };
            auto scratch = RHI::Get().CreateBuffer(sizes.build_scratch_size,
                                                   RHIBufferUsageFlagBits::kAccelerationStructureScratch);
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
    }
    chunk_blas_dirty_.clear();
    // Chunks may have gained/lost their BLAS this build -> bump the revision so
    // attached GigaVoxelInstances lazily rebuild their cached instance list and
    // TLAS gathering sees the up-to-date set.
    BumpInstancesRevision();
    SetDirty(false);
}

void GigaVoxel::UpdateOnDevice(DeviceBindlessResourceAllocator * alloc) {
    auto & queue = RHI::Get().GetGraphicsCommandQueue();
    BuildDirtyChunkBLAS_Async(alloc, queue);
    queue.WaitForIdle("GigaVoxel::UpdateOnDevice");
}

// ============================ GigaVoxelInstance =============================
GigaVoxelInstance::GigaVoxelInstance(Scene * scene)
    : Renderable(RenderableType::kGigaVoxelInstance, scene) {
    // Acquire a slot in the global GigaVoxelInstanceRTHeaderBuffer side table.
    // The high 8 bits of every per-chunk RT InstanceCustomIndex carry this slot
    // index so RT hit shaders can resolve the instance's RenderableIndex +
    // GigaVoxelIndex. Done in the ctor body (after Renderable base init) so
    // GetDeviceAllocator is reachable.
    auto * alloc = Renderer::Get().GetDeviceAllocator();
    rt_header_slot_ = alloc->AllocateGigaVoxelInstanceRTHeaderSlot();
}

GigaVoxelInstance::~GigaVoxelInstance() {
    // Release the RT header slot. GigaVoxelInstance destruction is routed through
    // the renderable delayed-free path (the scene keeps a TRef until the GPU has
    // finished consuming the last frame that referenced this instance), so by the
    // time we get here the GPU is no longer reading our slot row.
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
        return std::move(inst);
    }
    return {};
}

void GigaVoxelInstance::RebuildCachedInstances() {
    cached_instances_.clear();
    // Renderable::aabb_ stays in asset space: chunk origins are included, but
    // Scene::UpdateAABB applies the instance transform exactly once.
    AABB instance_local_aabb = AABB::Empty();
    if (!giga_voxel_) {
        aabb_ = instance_local_aabb;
        return;
    }
    cached_instances_.reserve(giga_voxel_->chunk_handles_.size());
    // The per-chunk RT InstanceCustomIndex encodes:
    //   [rt_header_slot:8 bits 16-23][chunk_header_index:16 bits 0-15]
    // RT hit shaders decode the high 8 bits -> GigaVoxelInstanceRTHeaderBuffer
    // slot (owned by this instance, holds RenderableIndex + GigaVoxelIndex), and
    // the low 16 bits -> GigaVoxelChunkHeaderBuffer row (chunk geometry span).
    // See SharedGigaVoxel.hlsl (GigaVoxelInstanceRTHeader).
    const uint32_t rt_header_slot = rt_header_slot_;
    // Compose the instance's own transform (set via SetTransform) on top of each
    // chunk's local-to-world placement so moving/rotating the GigaVoxelInstance
    // relocates every chunk consistently.
    const Transform & instance_transform = GetTransform();
    for (const auto & [id, h] : giga_voxel_->chunk_handles_) {
        auto bit = giga_voxel_->chunk_BLAS_.find(id);
        if (bit == giga_voxel_->chunk_BLAS_.end() || !bit->second) continue;  // BLAS not built yet
        auto pit = giga_voxel_->chunk_partitions_.find(id);
        auto cit = giga_voxel_->chunk_coords_.find(id);
        auto lit = giga_voxel_->chunk_aabbs_.find(id);
        glm::vec3 origin = (cit != giga_voxel_->chunk_coords_.end())
                               ? GigaVoxelChunkWorldOrigin(cit->second) : glm::vec3(0.0f);
        AABB local_aabb = (lit != giga_voxel_->chunk_aabbs_.end()) ? lit->second : GigaVoxelChunkLocalAABB();
        AABB chunk_local_aabb(local_aabb.min + origin, local_aabb.max + origin);
        instance_local_aabb.Encapsulate(chunk_local_aabb);
        // PTLAS uses world-space bounds. Transform every corner so rotation and
        // scale produce a valid enclosing AABB.
        AABB world_aabb = chunk_local_aabb.Transformed(instance_transform);

        RenderableBLASInstance inst {};
        inst.blas = bit->second.Raw();
        // Vertices are chunk-local: the per-chunk TLAS instance transform carries
        // the chunk's world placement (further transformed by the instance
        // transform). RT hit shaders read it via ObjectToWorld3x4().
        // The chunk origin is a renderable-local offset, so it must pass through
        // the instance rotation/scale before the instance translation is added:
        // world = instance_transform * (Position + origin). Adding the raw origin
        // to the transform translation only matches when the instance has no
        // rotation/scale, and would disagree with the raster/decode composition.
        inst.transform = instance_transform;
        inst.transform.position = instance_transform.TransformPoint(origin);
        // customIndex encodes: [rt_header_slot:8bits][chunk_header_index:16bits].
        // See the layout note at the top of this function.
        mi_assert(rt_header_slot < 256, "GigaVoxelInstanceRTHeader slot exceeds 8-bit encoding.");
        mi_check(h.chunk_header_index < GigaVoxelGeometryHeap::kMaxNumChunkHeaderSlots,
                 "GigaVoxel chunk_header_index exceeds the 16-bit RT encoding.");
        inst.instance_custom_index = (rt_header_slot << 16) | h.chunk_header_index;
        inst.instance_mask = 0xFF;
        inst.instance_contribution_to_hit_group_index =
            GigaVoxelInstance::kClassRegistrator.GetClassIndex();
        // Per-chunk partition: each chunk lives in its own partition (assigned by
        // the GigaVoxel partition allocator). Falls back to partition 0 if a chunk
        // has not yet been assigned one.
        inst.partition_index =
            (pit != giga_voxel_->chunk_partitions_.end()) ? pit->second.id : 0;
        // PTLAS requires a world-space explicit_aabb.
        inst.explicit_aabb = world_aabb;
        cached_instances_.push_back(inst);
    }
    instances_revision_seen_ = giga_voxel_->instances_revision_;
    aabb_ = instance_local_aabb;
}

void GigaVoxelInstance::Update([[maybe_unused]] RendererView * view, [[maybe_unused]] RenderGraphBuilder & builder) {
    aabb_ = giga_voxel_ ? giga_voxel_->GetAABB() : AABB::Empty();

    // Build per-chunk BLAS for any dirty chunks. renderer touches RHI directly
    // (the queue buffers commands in submission order from the render thread),
    // so BLAS build commands land before the TLAS gather later this frame.
    // This runs every frame: the asset is streamed (chunks are uploaded at any
    // time via UploadChunk) and the instance has no way to know in advance which
    // frame the asset changed. HasDirtyBLAS() short-circuits the common case so
    // the per-frame cost is negligible.
    auto * alloc = Renderer::Get().GetDeviceAllocator();
    // Local idle cooling runs before the dirty-BLAS build so a demoted chunk's
    // BLAS rebuild sees the new cold range in the same frame.
    if (giga_voxel_) giga_voxel_->TickChunkResidency();
    if (giga_voxel_ && giga_voxel_->HasDirtyBLAS()) {
        auto & queue = RHI::Get().GetGraphicsCommandQueue();
        giga_voxel_->BuildDirtyChunkBLAS_Async(alloc, queue);
        SetBLASUpdated(true);
    }

    // Rebuild the cached per-chunk BLAS instance list when the asset's chunk
    // topology / BLAS set changed (instances_revision bumped by UploadChunk /
    // RemoveChunk / Compact / BuildDirtyChunkBLAS_Async) OR the instance
    // transform changed. Done here in Update (stable timing, before the TLAS
    // gather) instead of lazily in GetPartitionedBLASInstances. This must run
    // AFTER BuildDirtyChunkBLAS_Async so the revision bump from the build is seen.
    if (giga_voxel_ && (instances_revision_seen_ != giga_voxel_->instances_revision_
                        || IsTransformDirty())) {
        RebuildCachedInstances();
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
    // Intentionally do NOT clear dirty_: the instance stays dirty every frame so
    // Update runs unconditionally (see HasDirtyBLAS note above). The renderer's
    // IsDirty() gate at the Update loop is what selects this; clearing it would
    // break per-chunk BLAS builds after the first frame.
}

std::span<const RenderableBLASInstance> GigaVoxelInstance::GetPartitionedBLASInstances() const {
    // Pure accessor. The cached list is rebuilt in Update() (see the revision /
    // transform-dirty check there) so it is already up to date by the time the
    // TLAS gather calls this.
    return std::span<const RenderableBLASInstance>(cached_instances_);
}

RenderableHeader GigaVoxelInstance::GetDeviceRenderableHeader() const {
    return std::bit_cast<RenderableHeader>(GigaVoxelInstanceHeader{
        giga_voxel_ && giga_voxel_->GetDeviceGigaVoxel() ? giga_voxel_->GetDeviceGigaVoxel()->GetIndex() : 0xFFFFFFFFu,
        0, 0, GetRenderableFlags()
    });
}

RHIAccelerationStructure * GigaVoxelInstance::GetBLAS() const {
    // Per-chunk BLASes are owned by the GigaVoxel asset, not exposed here. A
    // TLAS/PTLAS over those chunk BLASes lands in a later phase; until then the
    // instance contributes no single BLAS to the scene TLAS.
    return nullptr;
}

RayTracedRenderableClassRegistrator<GigaVoxelInstance> GigaVoxelInstance::kClassRegistrator("GigaVoxel", "GigaVoxel");

uint32_t GigaVoxelInstance::GetRayTracedClassIndex() const {
    return kClassRegistrator.GetClassIndex();
}

uint32_t GigaVoxelInstance::GetInstanceCustomIndex() const {
    // Only the legacy single-BLAS path uses this; the partitioned path encodes
    // [RTHeaderIndex:8][chunk_header_index:16] in RebuildCachedInstances. Return
    // the plain RenderableIndex here for consistency with the legacy contract.
    return GetIndex();
}

bool GigaVoxelInstance::IsEmpty() const {
    return !giga_voxel_ || giga_voxel_->IsEmpty();
}

MI_NAMESPACE_END
