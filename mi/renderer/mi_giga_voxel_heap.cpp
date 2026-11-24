/*
 * Created: 2026/06/15
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <renderer/mi_giga_voxel_heap.h>
#include <renderer/mi_giga_voxel_region_arena.h>

#include <algorithm>
#include <limits>
#include <unordered_map>
#include <utility>

#include <rdg/rdg_helper.h>
#include <rhi/rhi.h>
#include <rhi/rhi_buffer.h>

#include <renderer/mi_buffer_heap.h>
#include <renderer/mi_renderer_view.h>
#include <renderer/mi_resource_allocator.h>

MI_NAMESPACE_BEGIN


// Cold chunks are compact and fixed-size while resident; hot chunks carry
// per-subchunk slack, but the arena slot is the whole chunk range, so a 4x
// class ratio would dominate that slack and waste most of the fixed hot budget.
// Both sides use 2x classes; anything above the largest class goes through the
// exact-size free map.
static constexpr std::initializer_list<uint32_t> kColdVertexClasses = {
    32u, 64u, 128u, 256u, 512u, 1024u, 2048u, 4096u, 8192u,
    16384u, 32768u, 65536u, 131072u, 262144u, 524288u, 1048576u
};
static constexpr std::initializer_list<uint32_t> kColdIndexClasses = {
    64u, 128u, 256u, 512u, 1024u, 2048u, 4096u, 8192u,
    16384u, 32768u, 65536u, 131072u, 262144u, 524288u, 1048576u, 2097152u
};
static constexpr std::initializer_list<uint32_t> kHotVertexClasses = {
    256u, 512u, 1024u, 2048u, 4096u, 8192u, 16384u, 32768u,
    65536u, 131072u, 262144u, 524288u, 1048576u, 2097152u, 4194304u
};
static constexpr std::initializer_list<uint32_t> kHotIndexClasses = {
    512u, 1024u, 2048u, 4096u, 8192u, 16384u, 32768u, 65536u,
    131072u, 262144u, 524288u, 1048576u, 2097152u, 4194304u
};

// Grow by 1/2 of the current capacity. Above 2 GB, a single growth is capped at
// 512 MB; a request beyond that cap fails instead of jumping arbitrarily.
static size_t NextGigaVoxelCapacity(size_t current, size_t required, size_t element_size) {
    constexpr size_t kTwoGB = 2ull * 1024 * 1024 * 1024;
    constexpr size_t kMaxExpandBytes = 512ull * 1024 * 1024;
    // Element offsets are uint32 in the handles and shader payload.
    constexpr size_t kMaxElements = std::numeric_limits<uint32_t>::max();
    size_t next = current + current / 2;
    if (next < required) next = required;
    if (current > kTwoGB / element_size) {
        const size_t max_next = current + kMaxExpandBytes / element_size;
        if (next > max_next) next = max_next;
    }
    if (next > kMaxElements) next = kMaxElements;
    return next >= required ? next : 0;
}

// Delays releasing a chunk's geometry ranges until the GPU can no longer read
// them; queues itself through the owning DeviceBindlessResourceAllocator when
// the last handle reference drops.
class GigaVoxelGeometryRangeKeeper final : public DelayedDestructionResource {
public:
    GigaVoxelGeometryRangeKeeper(DeviceBindlessResourceAllocator * owner,
                                 GigaVoxelGeometryHeap * heap,
                                 GigaVoxelRegionArena::Allocation vertex,
                                 GigaVoxelRegionArena::Allocation index)
        : owner_(owner), heap_(heap),
          vertex_(vertex), index_(index) {
        mi_check(owner_ != nullptr, "GigaVoxelGeometryRangeKeeper requires an owner.");
        mi_check(heap_ != nullptr, "GigaVoxelGeometryRangeKeeper requires a heap.");
    }

    void QueueForDestruction() const override {
        owner_->EnqueueForDelayedDestruction(const_cast<GigaVoxelGeometryRangeKeeper *>(this));
    }

protected:
    ~GigaVoxelGeometryRangeKeeper() override {
        heap_->ReleaseChunkGeometryRange(vertex_, index_);
    }

private:
    DeviceBindlessResourceAllocator * owner_ {};
    GigaVoxelGeometryHeap * heap_ {};
    GigaVoxelRegionArena::Allocation vertex_ {};
    GigaVoxelRegionArena::Allocation index_ {};
};

GigaVoxelGeometryHeap::GigaVoxelGeometryHeap(RHIBufferUsageFlags vertex_usage,
                                             RHIBufferUsageFlags index_usage,
                                             size_t vertex_capacity,
                                             size_t index_capacity,
                                             DeviceBindlessResourceAllocator * allocator)
    : vertex_usage_(vertex_usage),
      index_usage_(index_usage),
      allocator_(allocator) {
    mi_check(vertex_capacity >= kGigaVoxelHotVertexElements,
             "GigaVoxel vertex capacity must cover the fixed hot prefix.");
    mi_check(index_capacity >= kGigaVoxelHotIndexElements,
             "GigaVoxel index capacity must cover the fixed hot prefix.");
    hot_vertex_arena_ = std::make_unique<GigaVoxelRegionArena>(
        0, kGigaVoxelHotVertexElements,
        std::vector<uint32_t>(kHotVertexClasses), false);
    cold_vertex_arena_ = std::make_unique<GigaVoxelRegionArena>(
        kGigaVoxelHotVertexElements, vertex_capacity - kGigaVoxelHotVertexElements,
        std::vector<uint32_t>(kColdVertexClasses), true);
    hot_index_arena_ = std::make_unique<GigaVoxelRegionArena>(
        0, kGigaVoxelHotIndexElements,
        std::vector<uint32_t>(kHotIndexClasses), false);
    cold_index_arena_ = std::make_unique<GigaVoxelRegionArena>(
        kGigaVoxelHotIndexElements, index_capacity - kGigaVoxelHotIndexElements,
        std::vector<uint32_t>(kColdIndexClasses), true);
    // The geometry / chunk-header buffers receive streamed uploads through the
    // transfer queue; concurrent sharing keeps that legal when the transfer
    // queue is dedicated. Growth preserves the mode (GrowRHIBufferGPU).
    gpu_vertex_buffer_ = RHI::Get().CreateBuffer(RHIBufferDesc {
        vertex_capacity * sizeof(VertexT), vertex_usage_,
        RHIBufferQueueSharingMode::kConcurrent
    });
    gpu_vertex_buffer_->SetName("GigaVoxelGeometryVertexBuffer");
    gpu_index_buffer_ = RHI::Get().CreateBuffer(RHIBufferDesc {
        index_capacity * sizeof(IndexT), index_usage_,
        RHIBufferQueueSharingMode::kConcurrent
    });
    gpu_index_buffer_->SetName("GigaVoxelGeometryIndexBuffer");
    // Fixed per-chunk header buffer (rows capped by the 16-bit RT custom index;
    // see kMaxNumChunkHeaderSlots).
    gpu_chunk_header_buffer_ = RHI::Get().CreateBuffer(
        {kMaxNumChunkHeaderSlots * sizeof(GigaVoxelChunkHeader),
         RHIBufferUsageFlagBits::kStorage,
         RHIBufferQueueSharingMode::kConcurrent});
    gpu_chunk_header_buffer_->SetName("GigaVoxelGeometryChunkHeaderBuffer");
    mi_check(gpu_vertex_buffer_ && gpu_index_buffer_ && gpu_chunk_header_buffer_,
             "GigaVoxelGeometryHeap: failed to create the backing buffers.");
}

GigaVoxelGeometryHeap::~GigaVoxelGeometryHeap() = default;

// Growth replaces the RHI buffer and copies the old contents at the same
// offsets, so no offset rewrite follows. The copy and its destination barrier
// are recorded back-to-back inside GrowRHIBufferGPU; no offset-consuming
// command is recorded between them. While streaming uploads may still write
// the old buffer, the owning allocator gates the replacement; the growth copy
// is submitted independently and tracked so later growth waits for it.
bool GigaVoxelGeometryHeap::GrowVertexCapacity(size_t required_cold) {
    constexpr size_t kHot = kGigaVoxelHotVertexElements;
    const size_t current_total = cold_vertex_arena_->GetEnd();
    const size_t required_total = kHot + required_cold;
    if (required_total <= current_total) return true;
    const size_t next_total = NextGigaVoxelCapacity(
        current_total, required_total, sizeof(VertexT));
    if (next_total == 0) return false;
    if (allocator_ && !allocator_->CanGrowGigaVoxelStreamingBuffers()) return false;
    RHIQueueCheckpoint growth_checkpoint;
    if (!GrowRHIBufferGPU(gpu_vertex_buffer_, next_total * sizeof(VertexT), vertex_usage_,
                          RHI::Get().GetGraphicsCommandQueue(),
                          "GigaVoxelGeometryVertexBuffer", &growth_checkpoint)) {
        return false;
    }
    if (allocator_) {
        allocator_->TrackGigaVoxelStreamingBufferGrowth(growth_checkpoint);
    }
    cold_vertex_arena_->GrowCapacity(next_total - kHot);
    return true;
}

bool GigaVoxelGeometryHeap::GrowIndexCapacity(size_t required_cold) {
    constexpr size_t kHot = kGigaVoxelHotIndexElements;
    const size_t current_total = cold_index_arena_->GetEnd();
    const size_t required_total = kHot + required_cold;
    if (required_total <= current_total) return true;
    const size_t next_total = NextGigaVoxelCapacity(
        current_total, required_total, sizeof(IndexT));
    if (next_total == 0) return false;
    if (allocator_ && !allocator_->CanGrowGigaVoxelStreamingBuffers()) return false;
    RHIQueueCheckpoint growth_checkpoint;
    if (!GrowRHIBufferGPU(gpu_index_buffer_, next_total * sizeof(IndexT), index_usage_,
                          RHI::Get().GetGraphicsCommandQueue(),
                          "GigaVoxelGeometryIndexBuffer", &growth_checkpoint)) {
        return false;
    }
    if (allocator_) {
        allocator_->TrackGigaVoxelStreamingBufferGrowth(growth_checkpoint);
    }
    cold_index_arena_->GrowCapacity(next_total - kHot);
    return true;
}

bool GigaVoxelGeometryHeap::CanAllocateHot(uint32_t vertex_count,
                                           uint32_t index_count) const {
    // Empty chunks take no range; AllocateChunkGeometry returns a valid empty
    // handle for them regardless of hot pressure.
    if (vertex_count == 0 || index_count == 0) return true;
    return hot_vertex_arena_->CanAllocate(vertex_count) &&
           hot_index_arena_->CanAllocate(index_count);
}

uint32_t GigaVoxelGeometryHeap::AllocateChunkHeaderSlot() {
    return chunk_header_slot_allocator_.AllocateSlot();
}

void GigaVoxelGeometryHeap::ReleaseChunkHeaderSlot(uint32_t slot) {
    if (slot == 0xFFFFFFFFu) return;
    chunk_header_slot_allocator_.FreeSlot(slot);
}

void GigaVoxelGeometryHeap::ReleaseHeaderSlot(DeviceBindlessResourceAllocator * owner, uint32_t slot) {
    // owner is the allocator that owns this heap; it outlives every keeper.
    if (auto * heap = owner->GetGigaVoxelGeometryHeap()) {
        heap->ReleaseChunkHeaderSlot(slot);
    }
}

void GigaVoxelGeometryHeap::AttachHeaderSlotKeeper(GigaVoxelChunkHandle & handle) {
    mi_check(allocator_ != nullptr, "GigaVoxelGeometryHeap requires an owning allocator.");
    handle.header_slot_keeper = TRef<DelayedDestructionResource>(
        new TDelayedReleaseKeeper<DeviceBindlessResourceAllocator>(
            allocator_, handle.chunk_header_index, &GigaVoxelGeometryHeap::ReleaseHeaderSlot));
}

GigaVoxelChunkHandle GigaVoxelGeometryHeap::AllocateChunkGeometry(
    uint32_t vertex_count, uint32_t index_count, GigaVoxelChunkResidency residency) {
    GigaVoxelChunkHandle h {};
    h.residency = residency;
    if (vertex_count == 0 || index_count == 0) {
        // Empty chunk: valid handle, zero-range geometry.
        h.valid = true;
        return h;
    }

    const bool hot = residency == GigaVoxelChunkResidency::kHot;
    GigaVoxelRegionArena * vertex_arena =
        hot ? hot_vertex_arena_.get() : cold_vertex_arena_.get();
    GigaVoxelRegionArena * index_arena =
        hot ? hot_index_arena_.get() : cold_index_arena_.get();

    GigaVoxelRegionArena::Allocation vertex_allocation = vertex_arena->Allocate(vertex_count);
    if (!vertex_allocation.valid) {
        // The hot budget is fixed: a failure is a retryable pressure condition
        // and must never trigger a buffer replacement. Cold grows on demand.
        if (hot) return h;
        const size_t required_cold =
            (cold_vertex_arena_->GetTop() - kGigaVoxelHotVertexElements) +
            cold_vertex_arena_->GetSlotSize(vertex_count);
        if (!GrowVertexCapacity(required_cold)) return h;
        vertex_allocation = cold_vertex_arena_->Allocate(vertex_count);
        if (!vertex_allocation.valid) return h;
    }
    GigaVoxelRegionArena::Allocation index_allocation = index_arena->Allocate(index_count);
    if (!index_allocation.valid) {
        if (hot) {
            vertex_arena->Free(vertex_allocation);
            return h;
        }
        const size_t required_cold =
            (cold_index_arena_->GetTop() - kGigaVoxelHotIndexElements) +
            cold_index_arena_->GetSlotSize(index_count);
        if (!GrowIndexCapacity(required_cold)) {
            vertex_arena->Free(vertex_allocation);
            return h;
        }
        index_allocation = cold_index_arena_->Allocate(index_count);
        if (!index_allocation.valid) {
            vertex_arena->Free(vertex_allocation);
            return h;
        }
    }
    if (vertex_allocation.offset > UINT32_MAX || index_allocation.offset > UINT32_MAX) {
        vertex_arena->Free(vertex_allocation);
        index_arena->Free(index_allocation);
        return h;
    }
    h.vertex_offset = static_cast<uint32_t>(vertex_allocation.offset);
    h.vertex_count = vertex_count;
    h.index_offset = static_cast<uint32_t>(index_allocation.offset);
    h.index_count = index_count;
    h.geometry_range_keeper = TRef<DelayedDestructionResource>(
        new GigaVoxelGeometryRangeKeeper(
            allocator_, this, vertex_allocation, index_allocation));
    h.valid = true;
    return h;
}

GigaVoxelChunkHandle GigaVoxelGeometryHeap::AllocateChunk(
    uint32_t vertex_count, uint32_t index_count, GigaVoxelChunkResidency residency) {
    GigaVoxelChunkHandle h = AllocateChunkGeometry(vertex_count, index_count, residency);
    if (!h.valid) return h;
    // A chunk header slot is allocated even for empty chunks so the handle has
    // a valid chunk_header_index the caller can uniformly track; the row just
    // stores zero counts.
    h.chunk_header_index = AllocateChunkHeaderSlot();
    if (h.chunk_header_index == 0xFFFFFFFFu) {
        // 16-bit header slots exhausted. Drop the range keeper; the ranges are
        // released after the delayed-destruction delay.
        h.geometry_range_keeper = {};
        h.valid = false;
        return h;
    }
    AttachHeaderSlotKeeper(h);
    return h;
}

void GigaVoxelGeometryHeap::UpdateChunk_Async(const GigaVoxelChunkHandle & handle,
                                              std::span<const VertexT> vertices,
                                              std::span<const IndexT> indices,
                                              RHICommandQueueGraphics * queue,
                                              BatchedUploadContext * ctx) {
    mi_assert(handle.valid, "UpdateChunk on invalid handle.");
    if (handle.IsEmpty()) {
        mi_assert(vertices.empty() && indices.empty(), "Empty handle but non-empty data.");
        return;
    }
    mi_assert(vertices.size() == handle.vertex_count, "Vertex span size mismatch.");
    mi_assert(indices.size() == handle.index_count, "Index span size mismatch.");

    // null queue means "use the global graphics queue".
    if (!queue) queue = &RHI::Get().GetGraphicsCommandQueue();

    if (ctx) {
        ctx->AddWithBarrier(
            RHIBufferSpan{gpu_vertex_buffer_.Raw(),
                          handle.vertex_offset * sizeof(VertexT),
                          vertices.size_bytes()},
            vertices.data(), vertices.size_bytes());
        ctx->AddWithBarrier(
            RHIBufferSpan{gpu_index_buffer_.Raw(),
                          handle.index_offset * sizeof(IndexT),
                          indices.size_bytes()},
            indices.data(), indices.size_bytes());
    } else {
        Helpers::Upload_Async(*queue,
            RHIBufferSpan{gpu_vertex_buffer_.Raw(),
                          handle.vertex_offset * sizeof(VertexT),
                          vertices.size_bytes()},
            vertices.data(), vertices.size_bytes());
        Helpers::Upload_Async(*queue,
            RHIBufferSpan{gpu_index_buffer_.Raw(),
                          handle.index_offset * sizeof(IndexT),
                          indices.size_bytes()},
            indices.data(), indices.size_bytes());
    }
}

void GigaVoxelGeometryHeap::FreeChunk(GigaVoxelChunkHandle & handle) {
    if (!handle.valid) return;
    // Drop the range keeper (delayed free); the header slot follows when the
    // handle itself is destroyed.
    handle.geometry_range_keeper = {};
    handle.valid = false;
}

void GigaVoxelGeometryHeap::ReleaseChunkGeometryRange(
    const GigaVoxelRegionArena::Allocation &vertex,
    const GigaVoxelRegionArena::Allocation &index) {
    // Residency is implied by the region an offset falls into. Both regions are
    // fixed / append-only, so this stays valid across cold growth.
    if (vertex.offset < kGigaVoxelHotVertexElements) {
        hot_vertex_arena_->Free(vertex);
    } else {
        cold_vertex_arena_->Free(vertex);
    }
    if (index.offset < kGigaVoxelHotIndexElements) {
        hot_index_arena_->Free(index);
    } else {
        cold_index_arena_->Free(index);
    }
}

size_t GigaVoxelGeometryHeap::GetVertexHighWatermark() const {
    return std::max(hot_vertex_arena_->GetHighWatermark(),
                    cold_vertex_arena_->GetHighWatermark());
}

size_t GigaVoxelGeometryHeap::GetIndexHighWatermark() const {
    return std::max(hot_index_arena_->GetHighWatermark(),
                    cold_index_arena_->GetHighWatermark());
}

GigaVoxelHeapPressure GigaVoxelGeometryHeap::GetPressure() const {
    GigaVoxelHeapPressure pressure {};
    pressure.vertex_total_capacity = cold_vertex_arena_->GetEnd();
    pressure.index_total_capacity = cold_index_arena_->GetEnd();
    pressure.vertex_hot_capacity = hot_vertex_arena_->GetCapacity();
    pressure.index_hot_capacity = hot_index_arena_->GetCapacity();
    pressure.vertex_hot_used = hot_vertex_arena_->GetAllocated();
    pressure.index_hot_used = hot_index_arena_->GetAllocated();
    pressure.vertex_cold_capacity = cold_vertex_arena_->GetCapacity();
    pressure.index_cold_capacity = cold_index_arena_->GetCapacity();
    pressure.vertex_cold_used = cold_vertex_arena_->GetAllocated();
    pressure.index_cold_used = cold_index_arena_->GetAllocated();
    pressure.vertex_cold_top = cold_vertex_arena_->GetTop();
    pressure.index_cold_top = cold_index_arena_->GetTop();
    return pressure;
}

void GigaVoxelGeometryHeap::UpdateChunkHeader(
    const GigaVoxelChunkHandle & handle,
    DeviceUberBufferArrayAllocation * non_empty_subchunk_metadata_allocation,
    DeviceUberBufferArrayAllocation * material_table_allocation,
    RHICommandQueueGraphics * queue,
    BatchedUploadContext * ctx) {
    if (!handle.valid || handle.chunk_header_index == 0xFFFFFFFFu) return;
    mi_check(handle.chunk_header_index < kMaxNumChunkHeaderSlots,
             "GigaVoxel chunk header index exceeds the 16-bit header buffer.");
    // null queue means "use the global graphics queue".
    if (!queue) queue = &RHI::Get().GetGraphicsCommandQueue();
    GigaVoxelChunkHeader row {};
    row.VertexOffset = handle.vertex_offset;
    row.IndexOffset = handle.index_offset;
    row.VertexCount = handle.vertex_count;
    row.IndexCount = handle.index_count;
    // Chunk-local -> world translation. Vertices are chunk-local; the raster /
    // visibility path reads this to place them into world space. (The RT path
    // gets the same placement via the per-chunk TLAS instance transform.)
    row.ChunkOrigin = GigaVoxelChunkWorldOrigin(handle.coord);
    // Referring to non-empty subchunk metadata. Useful for raytracing shader decode.
    // An empty chunk has no metadata allocation; store a 0/0 reference (the
    // chunk is never rasterized or traced, so the reference is never read).
    uint32_t subchunk_meta_offset = 0;
    uint32_t subchunk_meta_count = 0;
    if (non_empty_subchunk_metadata_allocation) {
        subchunk_meta_offset = non_empty_subchunk_metadata_allocation->GetElementOffset();
        subchunk_meta_count = non_empty_subchunk_metadata_allocation->GetElementCount();
    }
    mi_check(subchunk_meta_offset <= 0x7FFFFFu,
             "GigaVoxel subchunk metadata offset exceeds the 23-bit header field.");
    mi_check(subchunk_meta_count <= GIGA_VOXEL_MAX_SUBCHUNKS_PER_CHUNK,
             "GigaVoxel subchunk count exceeds the 16-subchunk chunk capacity.");
    row.NonEmptySubchunkMetadataListOffset_Count =
        PackNonEmptySubchunkMetadataListOffset_Count(subchunk_meta_offset, subchunk_meta_count);
    // Per-triangle material table (chunk index-buffer order). Null for empty
    // chunks; the row then points at element 0, which is never read.
    row.MaterialTableOffset = material_table_allocation
        ? material_table_allocation->GetElementOffset() : 0;
    row.MaterialMode = handle.material_mode;
    if (ctx) {
        ctx->AddWithBarrier(
            RHIBufferSpan{gpu_chunk_header_buffer_.Raw(),
                          handle.chunk_header_index * sizeof(GigaVoxelChunkHeader),
                          sizeof(GigaVoxelChunkHeader)},
            &row, sizeof(row), RHIPipelineStageFlagBits::kAllShader);
    } else {
        Helpers::Upload_Async(*queue,
            RHIBufferSpan{gpu_chunk_header_buffer_.Raw(),
                          handle.chunk_header_index * sizeof(GigaVoxelChunkHeader),
                          sizeof(GigaVoxelChunkHeader)},
            &row, sizeof(row));
    }
}

MI_NAMESPACE_END
