/*
 * Created: 2026/06/15
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MI_GIGA_VOXEL_HEAP_H
#define MI_GIGA_VOXEL_HEAP_H

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include <glm/glm.hpp>

#include <core/base.h>
#include <core/refcounted.h>
#include <core/util/slot_allocator.h>
#include <renderer/mi_aabb.h>
#include <renderer/mi_delayed_destruction.h>
#include <renderer/mi_giga_voxel_region_arena.h>
#include <rhi/rhi_desc.h>
#include <rhi/rhi_types.h>

#include <renderer/../../shaders/shared/SharedGigaVoxel.hlsl>

MI_NAMESPACE_BEGIN

class RHICommandQueueGraphics;
class DeviceBindlessResourceAllocator;
class GigaVoxelGeometryRangeKeeper;

// =============================================================================
// Chunk layout convention (renderer-layer knowledge).
//
// A GigaVoxel chunk occupies a 32x64x32 XYZ cell in the 3D chunk grid. The renderer
// needs these dimensions to turn a chunk coordinate into a world placement,
// because chunk vertices are stored in CHUNK-LOCAL space (local origin = the
// chunk's world corner) and the per-chunk world placement is reconstructed from
// the coordinate here rather than baked into the vertices.
//
// These match the macromc chunk dimensions (32x32 footprint, 64 tall). They
// are renderer-layer compile-time constants so the renderer does NOT depend on
// macromc; the producer (viewer / macromc_app) passes a GigaVoxelChunkCoord and
// the renderer derives the world origin.
//
// Defined in this header (not mi_giga_voxel.h) because GigaVoxelChunkHandle
// below embeds GigaVoxelChunkCoord, and mi_giga_voxel.h includes this file.
// =============================================================================
inline static constexpr uint32_t kGigaVoxelChunkSizeX = 32;
inline static constexpr uint32_t kGigaVoxelChunkSizeY = 64;
inline static constexpr uint32_t kGigaVoxelChunkSizeZ = 32;

// 3D chunk coordinate. This renderer-layer mirror stays independent of macromc.
struct GigaVoxelChunkCoord {
    int32_t x {};
    int32_t y {};
    int32_t z {};
    bool operator == (const GigaVoxelChunkCoord &) const = default;
};

// Integer world base (minimum corner) of a chunk. Vertices are chunk-local.
FORCEINLINE glm::ivec3 GigaVoxelChunkWorldBase(GigaVoxelChunkCoord coord) {
    return {
        coord.x * static_cast<int32_t>(kGigaVoxelChunkSizeX),
        coord.y * static_cast<int32_t>(kGigaVoxelChunkSizeY),
        coord.z * static_cast<int32_t>(kGigaVoxelChunkSizeZ)
    };
}

// World-space origin (minimum corner) of a chunk. Vertices are chunk-local.
FORCEINLINE glm::vec3 GigaVoxelChunkWorldOrigin(GigaVoxelChunkCoord coord) {
    return glm::vec3(GigaVoxelChunkWorldBase(coord));
}

// Chunk-local AABB for a full chunk (the maximal extent a chunk-local vertex
// can reach). Used when the geometry does not need an exact vertex scan.
FORCEINLINE AABB GigaVoxelChunkLocalAABB() {
    return AABB(
        glm::vec3(0.0f, 0.0f, 0.0f),
        glm::vec3(static_cast<float>(kGigaVoxelChunkSizeX),
                  static_cast<float>(kGigaVoxelChunkSizeY),
                  static_cast<float>(kGigaVoxelChunkSizeZ))
    );
}

// Cold: compact, long-lived, rarely updated. Hot: active working set with
// per-subchunk slack. Layout contract: see GigaVoxelGeometryHeap below.
enum class GigaVoxelChunkResidency : uint8_t {
    kCold,
    kHot,
};

// Fixed hot-region budgets. They are process-lifetime constants: resizing the
// hot region would move cold data, which the layout deliberately avoids.
inline static constexpr size_t kGigaVoxelHotVertexBytes = 64ull * 1024 * 1024;
inline static constexpr size_t kGigaVoxelHotIndexBytes = 32ull * 1024 * 1024;
inline static constexpr size_t kGigaVoxelHotVertexElements =
    kGigaVoxelHotVertexBytes / sizeof(GigaVoxelVertex);
inline static constexpr size_t kGigaVoxelHotIndexElements =
    kGigaVoxelHotIndexBytes / sizeof(uint32_t);

// Current pressure view used by the asset-side cooling / eviction policy.
// Capacities and offsets are in elements. Hot usage is checked against the fixed
// hot budget; cold usage grows with the backing buffer.
struct GigaVoxelHeapPressure {
    size_t vertex_total_capacity {};
    size_t index_total_capacity {};
    size_t vertex_hot_capacity {};
    size_t index_hot_capacity {};
    size_t vertex_hot_used {};
    size_t index_hot_used {};
    size_t vertex_cold_capacity {};
    size_t index_cold_capacity {};
    size_t vertex_cold_used {};
    size_t index_cold_used {};
    size_t vertex_cold_top {};
    size_t index_cold_top {};
};

// =============================================================================
// GigaVoxelGeometryHeap
// -----------------------------------------------------------------------------
// Paired vertex/index arenas for GigaVoxel chunk geometry.
//
// Each uber buffer is split into two regions:
//   [0, hot_capacity)                 fixed hot region
//   [hot_capacity, total_capacity)    cold region, grows upward
// Hot allocations come from the fixed prefix; cold allocations come from the
// growable tail. Growing the cold side replaces the RHI buffer and copies the
// old contents at the same offsets. Nothing moves, so hot and cold offsets are
// stable for as long as their chunk keeps the same residency.
//
// A hot allocation never grows the buffer: the hot budget is a hard cap. The
// heap exposes CanAllocateHot so the asset can start eviction and return a
// retryable status before destroying or moving anything.
//
// The heap owns only range metadata and the GPU buffers. It does NOT own vertex
// or index contents, and it does not know the subchunk layout inside a chunk.
// The asset keeps the per-chunk metadata and records the data uploads/copies.
//
// Per-chunk header rows live in a fixed 16-bit-indexed buffer (kMaxNumChunkHeaderSlots).
// The chunk header slot and geometry ranges are retired through delayed keepers,
// because the GPU may still read the old header row / range for a few frames.
// =============================================================================

// Identity of one chunk's geometry inside the heap (element units).
// `chunk_header_index` is a stable global index (0..N) into the per-chunk
// header buffer (GigaVoxelChunkHeaderBuffer). It is assigned once at
// AllocateChunk and released by the handle's header_slot_keeper when the handle
// is dropped, and lets a visibility-buffer pixel / RT hit recover this chunk's
// vertex/index span from the GPU side.
// `coord` is the chunk's 3D grid coordinate; the heap writes the derived world
// origin (GigaVoxelChunkWorldOrigin) into the chunk header so the raster /
// visibility path can place chunk-local vertices into world space.
struct GigaVoxelChunkHandle {
    uint32_t vertex_offset {};  // element offset into the vertex heap
    uint32_t vertex_count  {};
    uint32_t index_offset  {};  // element offset into the index heap
    uint32_t index_count   {};
    uint32_t chunk_header_index {0xFFFFFFFFu};  // index into GigaVoxelChunkHeaderBuffer
    GigaVoxelChunkCoord coord {};               // 3D grid coord -> world origin
    uint32_t material_mode {GIGA_VOXEL_MATERIAL_MODE_ATLAS};
    GigaVoxelChunkResidency residency {GigaVoxelChunkResidency::kCold};
    bool     valid         {false};
    // Keep the header slot / geometry ranges alive until the GPU has finished
    // the frames that can still read them (delayed-destruction keepers).
    TRef<DelayedDestructionResource> header_slot_keeper;
    TRef<DelayedDestructionResource> geometry_range_keeper;

    FORCEINLINE bool IsEmpty() const { return vertex_count == 0 || index_count == 0; }
};

class GigaVoxelGeometryHeap : public NonCopyable, public NonMovable, public RefCounted<> {
public:
    using VertexT = GigaVoxelVertex;
    using IndexT  = uint32_t;

    // The RT InstanceCustomIndex carries a 16-bit chunk header index
    // (GIGA_VOXEL_RT_CHUNK_INDEX_MASK); this caps the header buffer's rows.
    static constexpr uint32_t kMaxNumChunkHeaderSlots = 1u << 16;

    // `vertex_capacity` / `index_capacity` are total element capacities and must
    // cover the fixed hot prefixes (kGigaVoxelHot*Elements); the remainder is the
    // initial cold capacity.
    GigaVoxelGeometryHeap(RHIBufferUsageFlags vertex_usage,
                          RHIBufferUsageFlags index_usage,
                          size_t vertex_capacity,
                          size_t index_capacity,
                          DeviceBindlessResourceAllocator * allocator);
    ~GigaVoxelGeometryHeap() override;

    // True when both requested ranges fit in the CURRENT fixed hot region. The
    // asset checks this before destroying or moving anything; a false result
    // means it should start eviction and return a retryable hot-pressure status.
    bool CanAllocateHot(uint32_t vertex_count, uint32_t index_count) const;

    // Allocate a header slot and a cold/hot range for a new chunk. A hot request
    // never grows the buffer; valid==false means the hot region or the header
    // slot pool is exhausted. A cold request grows the backing buffer on demand,
    // which can fail while the owning allocator gates growth during streaming;
    // treat that as a retryable condition.
    GigaVoxelChunkHandle AllocateChunk(uint32_t vertex_count, uint32_t index_count,
                                       GigaVoxelChunkResidency residency);

    // Allocate only the vertex/index ranges. Used when a chunk already owns a
    // header slot (for example a cold/hot transition). The returned handle has
    // chunk_header_index == 0xFFFFFFFF and no header_slot_keeper; the caller
    // assigns both from the old handle.
    GigaVoxelChunkHandle AllocateChunkGeometry(uint32_t vertex_count, uint32_t index_count,
                                               GigaVoxelChunkResidency residency);

    // Upload a chunk's whole-chunk data into its allocated range. `queue` may be
    // null, in which case the global graphics queue is used. If `ctx` is
    // specified, the upload is batched and delayed to ctx->Fire(). A batched
    // span captures an absolute destination offset: do not grow the heap between
    // recording and Fire().
    void UpdateChunk_Async(const GigaVoxelChunkHandle & handle,
                     std::span<const VertexT> vertices,
                     std::span<const IndexT>  indices,
                     RHICommandQueueGraphics * queue = nullptr,
                     BatchedUploadContext * ctx = nullptr);

    // Queue the chunk's geometry range and header slot for delayed release
    // through their keepers. O(1).
    void FreeChunk(GigaVoxelChunkHandle & handle);

    // ---- GPU access (for BLAS build / visibility buffer binding) ----
    RHIBuffer * GetGPUVertexBuffer() const { return gpu_vertex_buffer_.Raw(); }
    RHIBuffer * GetGPUIndexBuffer()  const { return gpu_index_buffer_.Raw(); }

    // Cold-arena occupancy in elements: the allocation frontier and the
    // capacity, per stream. For diagnostics.
    void GetColdUsage(size_t & vertex_top, size_t & vertex_end,
                      size_t & index_top, size_t & index_end) const {
        vertex_top = cold_vertex_arena_->GetTop();
        vertex_end = cold_vertex_arena_->GetEnd();
        index_top = cold_index_arena_->GetTop();
        index_end = cold_index_arena_->GetEnd();
    }
    // Per-chunk geometry header buffer (GigaVoxelChunkHeader rows), bound as
    // the GigaVoxelChunkHeaderBuffer SRV for visibility decode + RT hits.
    RHIBuffer * GetGPUChunkHeaderBuffer() const { return gpu_chunk_header_buffer_.Raw(); }
    // Highest reachable offset+1 (element units). Growth preserves offsets and
    // only extends capacity, so this stays a useful upper bound for debug
    // tooling.
    size_t GetVertexHighWatermark() const;
    size_t GetIndexHighWatermark() const;
    GigaVoxelHeapPressure GetPressure() const;

    // ---- Per-chunk header update ----
    // Write one chunk's header row. No-op if chunk_header_index is invalid.
    // `material_table_allocation` may be null (empty chunk); its element offset
    // is stored in the header. `queue` / `ctx` semantics as in UpdateChunk_Async.
    void UpdateChunkHeader(
        const GigaVoxelChunkHandle & handle,
        DeviceUberBufferArrayAllocation * non_empty_subchunk_metadata,
        DeviceUberBufferArrayAllocation * material_table_allocation,
        RHICommandQueueGraphics * queue = nullptr,
        BatchedUploadContext * ctx = nullptr
    );

private:
    // Allocate / free a global chunk-header index (slot into the fixed per-chunk
    // header buffer). chunk_header_slot_allocator_ is the sole authority on slot
    // numbering; AllocateSlot returns UINT32_MAX when the 16-bit space is full.
    uint32_t AllocateChunkHeaderSlot();
    // Actual slot release, invoked by the delayed-destruction keeper after the
    // GPU has finished every frame that can still read the header row.
    void ReleaseChunkHeaderSlot(uint32_t slot);
    // TDelayedReleaseKeeper release thunk (owner = DeviceBindlessResourceAllocator).
    static void ReleaseHeaderSlot(DeviceBindlessResourceAllocator * owner, uint32_t slot);
    // Create the delayed-destruction keeper for a freshly allocated header slot.
    void AttachHeaderSlotKeeper(GigaVoxelChunkHandle & handle);

    // Actual range release, invoked by GigaVoxelGeometryRangeKeeper after the GPU
    // has finished every frame that can still read the chunk's header row.
    friend class GigaVoxelGeometryRangeKeeper;
    void ReleaseChunkGeometryRange(const GigaVoxelRegionArena::Allocation &vertex,
                                   const GigaVoxelRegionArena::Allocation &index);

    // Grow the backing RHI buffer and the COLD region. Hot offsets are untouched:
    // the old contents are copied at the same offsets and the cold frontier can
    // advance into the new tail. `required_cold` is a local cold element offset.
    // Returns false when the growth cap would be exceeded.
    bool GrowVertexCapacity(size_t required_cold);
    bool GrowIndexCapacity(size_t required_cold);

    RHIBufferUsageFlags vertex_usage_;
    RHIBufferUsageFlags index_usage_;
    // Allocator that owns the delayed-destruction queue used by the keepers.
    // Non-owning; the heap is owned by the allocator.
    DeviceBindlessResourceAllocator * allocator_ {};

    // Fixed hot prefix + growable cold tail, per stream.
    std::unique_ptr<GigaVoxelRegionArena> hot_vertex_arena_;
    std::unique_ptr<GigaVoxelRegionArena> cold_vertex_arena_;
    std::unique_ptr<GigaVoxelRegionArena> hot_index_arena_;
    std::unique_ptr<GigaVoxelRegionArena> cold_index_arena_;

    TRef<RHIBuffer> gpu_vertex_buffer_;
    TRef<RHIBuffer> gpu_index_buffer_;

    // Per-chunk geometry header buffer (GigaVoxelChunkHeader rows), written
    // individually by UpdateChunkHeader.
    TRef<RHIBuffer> gpu_chunk_header_buffer_;
    // Chunk header slot numbering authority; capped at kMaxNumChunkHeaderSlots.
    SlotAllocator chunk_header_slot_allocator_ {kMaxNumChunkHeaderSlots};
};

MI_NAMESPACE_END

#endif // MI_GIGA_VOXEL_HEAP_H
