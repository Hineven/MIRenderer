/*
 * Created: 2026/06/15
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MI_GIGA_VOXEL_H
#define MI_GIGA_VOXEL_H

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <core/base.h>
#include <core/refcounted.h>
#include <renderer/mi_aabb.h>
#include <renderer/mi_camera.h>
#include <renderer/mi_dirty_tracker.h>
#include <renderer/mi_giga_voxel_heap.h>
#include <renderer/mi_giga_voxel_lod.h>
#include <renderer/mi_partition_allocator.h>
#include <renderer/mi_renderable.h>
#include <renderer/mi_renderer_fwd.h>
#include <renderer/mi_resource_allocator.h>
#include <renderer/mi_rt_instances.h>
#include <renderer/mi_texture.h>
#include <rhi/rhi_bindlesskeeper.h>
#include <rdg/rdg_ray_tracing_registry.h>

#include "../../shaders/shared/SharedGigaVoxel.hlsl"

MI_NAMESPACE_BEGIN

class Scene;
class AsyncStreamRequest;

struct GigaVoxelSubchunkMetadata {
    uint32_t subchunk_index: 31;
    uint32_t opaque : 1;
};

struct GigaVoxelHostMesh {
    std::vector<uint32_t> subchunk_vertex_offsets;
    std::vector<uint32_t> subchunk_index_offsets;
    std::vector<GigaVoxelSubchunkMetadata> subchunk_metadata;
    std::vector<GigaVoxelVertex> vertices;
    std::vector<uint32_t> indices;
    std::vector<uint32_t> triangle_materials;
    AABB local_aabb {};
    uint64_t revision {};

    bool IsEmpty() const { return vertices.empty() || indices.empty(); }
    size_t GetSourceBytes() const;
};

enum class GigaVoxelDeviceStreamState : uint8_t {
    kHostOnly,
    kUploading,
    kResident,
    kEvicting,
};

struct GigaVoxelStreamingConfig {
    bool enable_lod = true;
    float vc_distance = 128.0f;
    float tfc_distance = 512.0f;
    float representation_hysteresis = 32.0f;
    float residency_margin = 128.0f;
    size_t tfc_device_budget_bytes = 2ull * 1024 * 1024 * 1024;
    size_t max_upload_bytes_per_frame = 32 * 1024 * 1024;
    uint32_t max_uploads_per_frame = 8;
    uint32_t max_blas_builds_per_frame = 4;
};

struct GigaVoxelStreamingStats {
    uint32_t host_only_chunks {};
    uint32_t uploading_chunks {};
    uint32_t resident_chunks {};
    uint32_t evicting_chunks {};
    uint32_t resident_vc_chunks {};
    uint32_t resident_tfc_chunks {};
    size_t host_bytes {};
    size_t resident_bytes {};
    size_t pending_bytes {};
    uint32_t uploads_started {};
    uint32_t uploads_published {};
    uint32_t chunks_evicted {};
};

// =============================================================================
// GigaVoxel device-side data layer.
//
// A GigaVoxel asset is the GPU counterpart of a voxel terrain (macromc world).
// It occupies ONE bindless slot (SlotKind::GigaVoxel) and, per the visibility
// buffer design, a single GigaVoxelInstance occupies ONE RenderableIndex slot —
// internal chunk streaming does NOT register thousands of renderables with the
// Scene.
//
// Geometry + per-chunk BLAS ownership:
//   - Vertex/index geometry lives in the GigaVoxelGeometryHeap owned by the
//     GigaVoxel asset (shared across all chunks).
//   - Per-chunk BLASes (one per uploaded chunk) are owned by the GigaVoxel
//     asset, NOT by DeviceGigaVoxel. They are built lazily during the render
//     loop (GigaVoxelInstance::Update) via an RDG pass. TLAS/PTLAS integration
//     lands later; until then GetBLAS() returns null and the per-chunk BLASes
//     are build-verified but not traced against.
//   - A block-texture atlas (layout defined by the content side, shared by all
//     GigaVoxel assets) is a GLOBAL config
//     shared by all GigaVoxel assets, referenced by bindless index through
//     GigaVoxelHeader.AtlasBindlessIndex.
// =============================================================================

// -----------------------------------------------------------------------------
// DeviceGigaVoxel
// -----------------------------------------------------------------------------
// Owns the bindless slot for one GigaVoxel asset. Vertex/index geometry lives
// in the GigaVoxelGeometryHeap owned by the GigaVoxel asset; per-chunk BLASes
// also live on the asset. DeviceGigaVoxel is just the bindless slot keeper.
class DeviceGigaVoxel : public NonCopyable, public NonMovable, public RefCounted<> {
public:
    FORCEINLINE bool IsValid() const { return slot_ && slot_->Get() != UINT32_MAX; }
    FORCEINLINE uint32_t GetIndex() const { return slot_ ? slot_->Get() : UINT32_MAX; }

protected:
    DeviceGigaVoxel(DeviceBindlessResourceAllocator * allocator);
    ~DeviceGigaVoxel() override;

    // Bindless slot keeper (delayed free through the allocator).
    TRef<DeviceBindlessResourceAllocator::SlotKeeper> slot_;

    friend class GigaVoxel;
};

// -----------------------------------------------------------------------------
// GigaVoxel (Asset)
// -----------------------------------------------------------------------------
// Host-side voxel terrain asset, parallel to StaticMesh / VolumeGrid. Accepts
// chunk geometry (already converted to the renderer-layer GigaVoxelVertex),
// uploads + builds device resources on demand. Mirrors the StaticMesh pattern:
// the asset knows nothing about its instances; a GigaVoxelInstance (the Scene
// projection) owns a TRef<GigaVoxel> back-pointer. 1:N is supported (each
// instance contributes its own N per-chunk BLAS instances to the TLAS/PTLAS).
//
// Chunk geometry is managed by a GigaVoxelGeometryHeap (layout contract on its
// class): a chunk's {vertex_offset, index_offset} stays stable while its
// residency does not change. CPU is the source of truth for offsets; the GPU
// buffers mirror them.
//
// Per-chunk BLAS: one BLAS per uploaded chunk, owned here. Indices are
// subchunk-local; each chunk's BLAS references its own vertex/index span
// (offset+count from the handle). Built lazily in BuildDirtyChunkBLAS_Async,
// driven from GigaVoxelInstance::Update via an RDG pass. TLAS/PTLAS wiring is a
// later phase — until then these BLASes are build-verified but not traced.
//
// The block-texture atlas is a GLOBAL config shared by ALL GigaVoxel assets
// (set once via SetGlobalAtlas at app init).
//
// ChunkId identifies a chunk; the caller picks the id space (e.g. a packed
// chunk coord or a monotonic counter). One id maps to at most one live handle.

// Identifier for a chunk inside a GigaVoxel asset. Opaque 64-bit; the caller
// defines the encoding.
using GigaVoxelChunkId = uint64_t;
static constexpr GigaVoxelChunkId kInvalidGigaVoxelChunkId = UINT64_MAX;

// Renderer-side representation tag. Both representations use the same GPU
// geometry, material and hit-decode layouts; the tag only controls update and
// partition ownership policies.
enum class GigaVoxelChunkRepresentation : uint8_t {
    kVC,
    kTFC,
    kLFC,
};

// TFC partitions cover a 4x4x4 chunk cell (128x256x128 meters). Grouping all
// three axes keeps a partition local to the vertical region visible during
// ordinary gameplay while retaining one BLAS and one RT instance per chunk.
inline constexpr int32_t kGigaVoxelTFCPartitionGroupSize = 4;

struct GigaVoxelTFCPartitionGroupCoord {
    int32_t x {};
    int32_t y {};
    int32_t z {};
    bool operator == (const GigaVoxelTFCPartitionGroupCoord &) const = default;
};

struct GigaVoxelTFCPartitionGroupCoordHash {
    size_t operator () (GigaVoxelTFCPartitionGroupCoord coord) const;
};

FORCEINLINE int32_t GigaVoxelTFCPartitionFloorDiv(int32_t value) {
    const int32_t quotient = value / kGigaVoxelTFCPartitionGroupSize;
    const int32_t remainder = value % kGigaVoxelTFCPartitionGroupSize;
    return quotient - (remainder < 0 ? 1 : 0);
}

FORCEINLINE GigaVoxelTFCPartitionGroupCoord GetGigaVoxelTFCPartitionGroupCoord(
    GigaVoxelChunkCoord coord) {
    return {
        GigaVoxelTFCPartitionFloorDiv(coord.x),
        GigaVoxelTFCPartitionFloorDiv(coord.y),
        GigaVoxelTFCPartitionFloorDiv(coord.z),
    };
}

struct GigaVoxelChunkDebugInfo {
    GigaVoxelChunkRepresentation representation {GigaVoxelChunkRepresentation::kVC};
    GigaVoxelChunkResidency residency {GigaVoxelChunkResidency::kCold};
    GigaVoxelDeviceStreamState stream_state {GigaVoxelDeviceStreamState::kHostOnly};
    uint64_t generation {};
    uint64_t host_revision {};
    uint64_t device_revision {};
    AABB local_aabb = AABB::Empty();
    float distance_to_camera {};
    uint32_t partition_id {};
    uint32_t chunk_header_index = UINT32_MAX;
    bool valid {};
    bool device_valid {};
    // LFC empty meshes are valid published versions without a DevicePayload.
    bool device_empty {};
    bool host_valid {};
    bool residency_required {};
};

// Result of a whole-chunk or subchunk upload.
enum class GigaVoxelUpdateResult : uint8_t {
    kSuccess,
    // The fixed hot region cannot hold this update. Eviction of the oldest hot
    // chunks has started; retry after the delayed-destruction window reclaims
    // their ranges.
    kHotPressure,
    // Cold buffer growth or a per-chunk metadata/material allocation failed.
    kOutOfMemory,
    // A shared streaming buffer has to grow before this upload, and the growth
    // waits for the open upload sessions or for an earlier growth to finish.
    kStreamingGrowthBlocked,
    // Another upload of the chunk is in flight, or the streamer has no room.
    kStreamingBusy,
    // Malformed upload data or an unknown chunk id.
    kInvalidArgument,
};

// One raster draw range for a non-empty subchunk. Offsets are relative to the
// chunk handle's vertex/index bases. `subchunk_index` indexes the GPU subchunk
// metadata list (and is carried in the visibility payload for decode).
struct GigaVoxelSubchunkDrawRange {
    uint32_t vertex_offset {};
    uint32_t vertex_count {};
    uint32_t index_offset {};
    uint32_t index_count {};
    uint32_t subchunk_index {};
};

// (Chunk layout convention: size constants, GigaVoxelChunkCoord, and the
//  GigaVoxelChunkWorldOrigin / GigaVoxelChunkLocalAABB helpers are defined in
//  mi_giga_voxel_heap.h, since GigaVoxelChunkHandle embeds GigaVoxelChunkCoord
//  and the heap header is included before this file.)

class GigaVoxel : public NonCopyable, public NonMovable, public RefCounted<> {
public:
    friend class Renderer;
    friend class GigaVoxelInstance;

    static TRef<GigaVoxel> Create();

    // ---- Global atlas (block texture atlas) ----
    // Shared by ALL GigaVoxel assets. Call once at app init with a texture that
    // is already uploaded to the device; this converts it to bindless and caches
    // the bindless index. All GigaVoxelHeaders read from this global index.
    // NOTE: ownership lives on DeviceBindlessResourceAllocator (so it dies before
    // the RHI singleton); these statics are thin delegates to it.
    static void SetGlobalAtlas(TRef<Texture> atlas);
    static uint32_t GetGlobalAtlasBindlessIndex();

    // ---- Global geometry heap (shared vertex/index uber buffer) ----
    // All GigaVoxel assets share ONE GigaVoxelGeometryHeap so that a single SRV
    // (GigaVoxelVertexBuffer / GigaVoxelIndexBuffer) covers every asset. This
    // mirrors the StaticMesh pattern (all StaticMeshes share the allocator's
    // global vertex/index uber buffers). Lazily created on first access.
    // NOTE: ownership lives on DeviceBindlessResourceAllocator (so it dies before
    // the RHI singleton); this static is a thin delegate to it.
    static GigaVoxelGeometryHeap * GetGlobalGeometryHeap();
    static GigaVoxelGeometryHeap * GetGeometryHeap() { return GetGlobalGeometryHeap(); }

    // Chunk non-empty subchunk metadata buffer (per-chunk).
    static DeviceUberBufferArrayInterface * GetChunkNonEmptySubchunkMetadataBuffer ();
    // Chunk per-triangle material table buffer (per-chunk).
    static DeviceUberBufferArrayInterface * GetChunkMaterialBuffer ();

    // ---- TLAS instance gathering (per-chunk BLAS → N instances) ----
    // shellIndex is the dense index of this asset in its GigaVoxelShellRegistry
    // (0..255). It occupies the low 8 bits of instance customIndex. Set once
    // when the registry registers the asset.
    void SetShellIndex(uint8_t shell_index) { shell_index_ = shell_index; }
    // Monotonic revision for chunk topology and BLAS changes. Streaming uses it
    // to invalidate dependent LFC coverage and diagnostic statistics.
    FORCEINLINE uint64_t GetInstancesRevision() const { return instances_revision_; }
    size_t GetChunkCount() const { return chunk_records_.size(); }
    size_t GetTFCPartitionGroupCount() const { return tfc_partition_groups_.size(); }
    const GigaVoxelStreamingStats & GetStreamingStats() const { return streaming_stats_; }
    const GigaVoxelStreamingConfig & GetStreamingConfig() const { return streaming_config_; }
    void SetStreamingConfig(const GigaVoxelStreamingConfig & config) { streaming_config_ = config; }
    bool HasPendingStreaming() const;
    GigaVoxelChunkDebugInfo GetChunkDebugInfo(GigaVoxelChunkId id) const;

    // LFC nodes use their own topology and payload records. MacroMC supplies
    // already-simplified meshes; the renderer never reads voxel ChunkData.
    bool RegisterLFCNode(GigaVoxelLFCNodeKey key, const GigaVoxelLFCNodeDesc & desc);
    GigaVoxelUpdateResult UploadLFC_Async(GigaVoxelLFCNodeKey key, const GigaVoxelHostMesh & mesh);
    // Publishes the description and mesh as one source-revision unit. A stale
    // unit is ignored without changing the currently registered version.
    GigaVoxelUpdateResult UploadLFC_Async(
        GigaVoxelLFCNodeKey key, const GigaVoxelLFCNodeDesc & desc, const GigaVoxelHostMesh & mesh);
    void RemoveLFCNode(GigaVoxelLFCNodeKey key);
    void ClearLFCNodes();
    void EvictLFCHost(GigaVoxelLFCNodeKey key);
    GigaVoxelChunkId GetLFCChunkId(GigaVoxelLFCNodeKey key) const;
    // Returns the LFC level, or -1 for an exact VC/TFC chunk.
    int32_t GetLFCLevel(GigaVoxelChunkId id) const;
    void SetLFCStreamingConfig(const GigaVoxelLFCStreamingConfig & config) {
        lfc_config_ = config;
        ++lfc_streaming_version_;
    }
    const GigaVoxelLFCStreamingConfig & GetLFCStreamingConfig() const { return lfc_config_; }
    const GigaVoxelLFCStreamingStats & GetLFCStreamingStats() const { return lfc_stats_; }
    const std::vector<GigaVoxelLFCNodeKey> & GetLFCRasterSelection() const { return lfc_raster_selection_; }
    const std::vector<GigaVoxelLFCNodeKey> & GetLFCRTSelection() const { return lfc_rt_selection_; }
    // The known empty children of the ideal cut are appended on the first read after a tick.
    const std::vector<GigaVoxelLFCNodeKey> & GetLFCRasterTargetSelection() const {
        CompleteLFCTargetLists();
        return lfc_raster_target_selection_;
    }
    const std::vector<GigaVoxelLFCNodeKey> & GetLFCRTTargetSelection() const {
        CompleteLFCTargetLists();
        return lfc_rt_target_selection_;
    }
    const std::vector<GigaVoxelLFCNodeKey> & GetLFCRasterUnresolved() const { return lfc_raster_unresolved_; }
    const std::vector<GigaVoxelLFCNodeKey> & GetLFCRTUnresolved() const { return lfc_rt_unresolved_; }
    // Coalesced updates include zero-reason cancellations for previously requested
    // nodes. Consuming the snapshot acknowledges all updates returned so far.
    std::vector<GigaVoxelLFCRequest> ConsumeLFCRequests();
    // Enumerates LODTree records with host or device work. The records remain the
    // sole owners of streaming state; this index does not extend their lifetime.
    std::vector<GigaVoxelChunkId> GetLFCDeviceWorkingChunkSet() const;
    bool HasPendingLFCStreaming() const;

    // Chunk handles contain the union of resident VC/TFC/LFC payloads. These
    // selectors keep LFC fallback ancestors out of the wrong coverage set.
    bool IsChunkRasterVisible(GigaVoxelChunkId id) const;
    bool IsChunkRTVisible(GigaVoxelChunkId id) const;

    // ---- Chunk geometry (heap-backed; O(1) alloc/free + incremental upload) ----
    // Add or replace a chunk; failure semantics on GigaVoxelUpdateResult
    // (nothing is destroyed on failure). On success the old version is retired
    // through the delayed geometry keeper and the chunk's BLAS is marked dirty.
    // The data is per-subchunk packed; indices are subchunk-local. `subchunk_meta`
    // supplies each subchunk's linear index and opaque flag; `triangle_materials` is
    // the per-triangle material table (see GigaVoxelChunkHeader.MaterialTableOffset).
    // Uploads are recorded directly on the graphics queue: BatchedUploadContext
    // spans capture an absolute destination offset, which would go stale if the
    // cold buffer grew before the batch fired.
    GigaVoxelUpdateResult UploadChunk_Async(
        GigaVoxelChunkId id,
        GigaVoxelChunkCoord coord,
        const std::vector<uint32_t>& subchunk_vertex_offsets,
        const std::vector<uint32_t>& subchunk_index_offsets,
        const std::vector<GigaVoxelSubchunkMetadata>& subchunk_meta,
        const std::vector<GigaVoxelVertex>& vertices,
        const std::vector<uint32_t>& indices,
        const std::vector<uint32_t>& triangle_materials,
        GigaVoxelChunkResidency residency = GigaVoxelChunkResidency::kCold);

    // Upload a TFC chunk through the same geometry/material path as VC. TFC is
    // always cold and shares a partition with the other chunks in its 4x4x4
    // group. It still owns an independent BLAS and RT instance.
    GigaVoxelUpdateResult UploadTFC_Async(
        GigaVoxelChunkId id,
        GigaVoxelChunkCoord coord,
        const std::vector<uint32_t>& subchunk_vertex_offsets,
        const std::vector<uint32_t>& subchunk_index_offsets,
        const std::vector<GigaVoxelSubchunkMetadata>& subchunk_meta,
        const std::vector<GigaVoxelVertex>& vertices,
        const std::vector<uint32_t>& indices,
        const std::vector<uint32_t>& triangle_materials);

    // Apply one subchunk update. Indices are subchunk-local. A cold VC chunk is
    // rebuilt directly in the hot layout; a hot chunk updates in place when its
    // reserved slot fits and rebuilds otherwise. On failure the chunk keeps its
    // previous contents (see GigaVoxelUpdateResult).
    GigaVoxelUpdateResult UpdateSubchunk_Async(
        GigaVoxelChunkId id,
        uint32_t subchunk_index,
        bool opaque,
        std::vector<GigaVoxelVertex> vertices,
        std::vector<uint32_t> indices,
        std::vector<uint32_t> triangle_materials);

    // Remove a chunk and free its ranges + BLAS. No-op if unknown.
    void RemoveChunk(GigaVoxelChunkId id);
    // Remove all chunks.
    void ClearAllChunks();

    // TODO add batched update commands for UploadChunk & UpdateChunk & RemoveChunk
    // AABB maintenance can be faster.
    // TODO accept BatchedUploadContext as a parameter for these functions
    // batch memory uploads. Making the entire process faster when there're tons of chunks
    // waiting for upload.

    FORCEINLINE DeviceGigaVoxel * GetDeviceGigaVoxel() const { return device_giga_voxel_.Raw(); }
    FORCEINLINE bool IsEmpty() const { return chunk_records_.empty() && lfc_nodes_.empty(); }
    FORCEINLINE AABB GetAABB() const { return aabb_; }

    // Read-only access to the chunk id->handle map. Used by the renderer to
    // build per-chunk raster draw commands (each handle carries the chunk's
    // vertex/index span + global chunk-header index in the global heap).
    const std::unordered_map<GigaVoxelChunkId, GigaVoxelChunkHandle> & GetChunkHandles() const {
        return chunk_handles_;
    }

    // Per-subchunk raster ranges for a chunk, in GPU metadata order. Returns
    // nullptr when the chunk has no live subchunk metadata.
    const std::vector<GigaVoxelSubchunkDrawRange> * GetChunkSubchunkDrawRanges(
        GigaVoxelChunkId id) const;

    // Visit the current payload even when it is outside the published raster coverage.
    template<typename Fn>
    bool WithDeviceChunk(GigaVoxelChunkId id, Fn && fn) const {
        const auto * record = FindChunkRecord(id);
        if (!record || !record->current) return false;
        fn(id, record->current->handle, record->current->subchunks.draw_ranges,
           record->current->subchunks.subchunks);
        return true;
    }

    // The renderer's draw adapter is the single consumer. Dirty ids coalesce until
    // the next sync; a lookup at consumption observes the final payload and selection.
    std::vector<GigaVoxelChunkId> ConsumeRasterDrawDirtyChunks();

    // Calls `fn(id, handle, draw_ranges, subchunks)` for every chunk that the
    // raster pass draws: the exact chunks that no LFC ancestor covers and the
    // LFC nodes of the published raster coverage. `subchunks` is in GPU
    // metadata order like `draw_ranges`, so entry i of the ranges describes
    // subchunks[i], with its opaque flag. The records are read in place;
    // looking each chunk up by its id costs more than building the draw list.
    template<typename Fn>
    void ForEachRasterChunk(Fn && fn) const {
        for (const auto & [id, record] : chunk_records_) {
            if (!record.current || lfc_raster_suppressed_exact_.contains({record.coord, 0})) continue;
            fn(id, record.current->handle, record.current->subchunks.draw_ranges,
               record.current->subchunks.subchunks);
        }
        for (const auto & [key, node] : lfc_nodes_) {
            if (!node.raster_visible || !node.stream.current) continue;
            fn(node.id, node.stream.current->handle, node.stream.current->subchunks.draw_ranges,
               node.stream.current->subchunks.subchunks);
        }
    }

    // True if any chunk's BLAS needs (re)building. Polled by
    // GigaVoxelInstance::Update to decide whether to emit the BLAS-build pass.
    FORCEINLINE bool HasDirtyBLAS() const { return !chunk_blas_dirty_.empty(); }

    // Build the per-chunk BLAS for every dirty chunk. Recording commands go to
    // the given graphics queue; caller is responsible for submission +
    // synchronization. The BLAS RHI objects are created lazily here (CPU side,
    // so GetBLAS-style handles are valid immediately after) and the build
    // commands are recorded for GPU execution. Also refreshes the
    // GigaVoxelHeader. No-op if nothing is dirty.
    void BuildDirtyChunkBLAS_Async(DeviceBindlessResourceAllocator * alloc, RHICommandQueueGraphics & queue,
        RendererViewCpuProfile * cpu_profile = nullptr);
    // Convenience sync wrapper that waits idle.
    void UpdateOnDevice(DeviceBindlessResourceAllocator * alloc);

    FORCEINLINE bool IsDirty() const { return dirty_; }
    void SetDirty(bool dirty = true);

    FORCEINLINE bool IsRayTraced() const { return ray_traced_; }
    FORCEINLINE void SetRayTraced(bool ray_traced) {
        if (ray_traced != ray_traced_) {
            ray_traced_ = ray_traced;
            SetDirty();
        }
    }

protected:
    GigaVoxel();

    // Bump the instances revision after chunk topology or BLAS changes.
    void BumpInstancesRevision();

    GigaVoxelUpdateResult UploadChunkInternal(
        GigaVoxelChunkId id,
        GigaVoxelChunkCoord coord,
        const std::vector<uint32_t>& subchunk_vertex_offsets,
        const std::vector<uint32_t>& subchunk_index_offsets,
        const std::vector<GigaVoxelSubchunkMetadata>& subchunk_meta,
        const std::vector<GigaVoxelVertex>& vertices,
        const std::vector<uint32_t>& indices,
        const std::vector<uint32_t>& triangle_materials,
        GigaVoxelChunkRepresentation representation,
        GigaVoxelChunkResidency residency,
        bool force_representation);

    // Partition lifecycle. TFC members share a group-owned delayed keeper; the
    // group releases its id only after its last member leaves.
    struct ChunkPartition {
        uint32_t id {};
        TRef<DelayedDestructionResource> keeper;
        GigaVoxelChunkRepresentation representation {GigaVoxelChunkRepresentation::kVC};
        GigaVoxelChunkCoord coord {};
    };
    ChunkPartition AllocateChunkPartition();
    void UpdateChunkPartition(GigaVoxelChunkId id, GigaVoxelChunkCoord coord,
                              GigaVoxelChunkRepresentation representation);
    void ReleaseChunkPartition(GigaVoxelChunkId id);
    // Keeps partition_is_tfc of the exact chunk record in step.
    void NoteChunkPartition(GigaVoxelChunkId id, GigaVoxelChunkRepresentation representation);

    // Residency transitions. Synchronous render-thread operations that record GPU
    // copies; the old range is retired through its delayed keeper. Demotion moves
    // a hot chunk into the cold tail and is also the eviction primitive.
    bool DemoteChunkToCold(GigaVoxelChunkId id);
    // Rebuild a chunk in the hot layout, inserting/replacing one subchunk.
    // Existing subchunks are copied on the GPU from whichever region currently
    // holds them; the new/updated subchunk uses the supplied CPU data. Relative
    // subchunk order is preserved. Returns kHotPressure (chunk untouched) when
    // the hot budget cannot hold the new layout.
    GigaVoxelUpdateResult RebuildHotChunk(GigaVoxelChunkId id,
                                          uint32_t subchunk_index,
                                          bool opaque,
                                          std::vector<GigaVoxelVertex> vertices,
                                          std::vector<uint32_t> indices,
                                          std::vector<uint32_t> triangle_materials);
    // Demote up to `max_count` oldest hot chunks (excluding `pinned`). Eviction
    // initiates the copy immediately; the released hot ranges become reusable
    // only after the delayed-destruction window.
    void EvictHotChunks(GigaVoxelChunkId pinned, size_t max_count);
    // Local idle + high-watermark cooling. Global VRAM pressure coordination is a
    // later system; this keeps the fixed hot budget from filling up.
    void TickChunkResidency();
    void TickChunkStreaming(const glm::vec3 & camera_position, const Transform & instance_transform);

    struct ChunkNonEmptySubchunkMetadataList {
        struct ChunkNonEmptySubchunkMetadata {
            uint32_t subchunk_vertex_offset;
            uint32_t subchunk_vertex_count;
            uint32_t subchunk_vertex_capacity;
            uint32_t subchunk_index_offset;
            uint32_t subchunk_index_count;
            uint32_t subchunk_index_capacity;
            uint32_t subchunk_index : 31;
            uint32_t opaque : 1;
        };
        std::vector<ChunkNonEmptySubchunkMetadata> subchunks;
        std::vector<GigaVoxelSubchunkDrawRange> draw_ranges;
        TRef<DeviceUberBufferArrayAllocation> subchunks_device;
        TRef<DeviceUberBufferArrayAllocation> materials_device;
        uint64_t last_update_frame {};
    };

    struct DevicePayload : RefCounted<> {
        GigaVoxelChunkHandle handle;
        ChunkNonEmptySubchunkMetadataList subchunks;
        TRef<RHIAccelerationStructure> blas;
        AABB local_aabb {};
        uint64_t revision {};
        size_t source_bytes {};
    };

    struct ChunkRecord {
        GigaVoxelChunkCoord coord {};
        GigaVoxelHostMesh host;
        GigaVoxelChunkRepresentation target_representation {GigaVoxelChunkRepresentation::kVC};
        // The representation of the chunk's partition, which exists once the
        // chunk is published. The streaming tick reads it instead of looking
        // the partition up.
        bool partition_is_tfc {false};
        GigaVoxelDeviceStreamState stream_state {GigaVoxelDeviceStreamState::kHostOnly};
        uint64_t generation {};
        bool residency_required {false};
        TRef<DevicePayload> current;
        TRef<DevicePayload> pending;
        TRef<AsyncStreamRequest> upload;
        uint64_t pending_generation {};
        float distance_to_camera {};
    };

    struct LFCNodeRecord {
        GigaVoxelLFCNodeDesc desc {};
        GigaVoxelChunkId id = kInvalidGigaVoxelChunkId;
        ChunkRecord stream;
        uint64_t host_source_revision = 0;
        uint64_t pending_source_revision = 0;
        uint64_t current_source_revision = 0;
        uint64_t current_mesh_revision = 0;
        uint64_t last_required_frame = 0;
        // Empty meshes are valid versions; payload size does not imply presence.
        bool host_mesh_valid = false;
        bool current_mesh_valid = false;
        bool current_mesh_empty = false;
        // Children (by geometric child index bit, see child_mask) whose nodes
        // are registered as known empty. The resolve treats them as satisfied
        // and does not visit them.
        uint32_t empty_child_mask = 0;
        // State left by the last LFC streaming tick. The node's mesh is in the
        // published raster / RT coverage, and it is a leaf of the raster / RT
        // ideal cut. IsChunkRasterVisible and the draw list read these instead
        // of looking the node's key up in a selection.
        bool raster_visible = false;
        bool rt_visible = false;
        bool in_raster_target = false;
        bool in_rt_target = false;
        // The ideal cut descends into the children of the node.
        bool refined_raster = false;
        bool refined_rt = false;
        // Either coverage needs the node.
        bool required = false;
        // The request state that the last tick compared against. `request_listed`
        // holds while the node is required and non-empty, the cases that make a
        // request entry.
        bool request_listed = false;
        bool request_payload_pending = false;
        GigaVoxelLFCRequestReasonFlags request_reasons {};
        uint64_t request_revision = 0;
        float request_priority = 0.0f;
    };

    // A table of LFC nodes, {key, record} per entry, and the map from a key
    // to its entry.
    using LFCTable = std::vector<std::pair<GigaVoxelLFCNodeKey, LFCNodeRecord>>;
    using LFCPositions = std::unordered_map<GigaVoxelLFCNodeKey, uint32_t, GigaVoxelLFCNodeKeyHash>;

    ChunkRecord * FindChunkRecord(GigaVoxelChunkId id);
    const ChunkRecord * FindChunkRecord(GigaVoxelChunkId id) const;
    LFCNodeRecord * FindLFCNode(GigaVoxelChunkId id);
    const LFCNodeRecord * FindLFCNode(GigaVoxelChunkId id) const;
    // The node of `key`, in either table.
    LFCNodeRecord * FindLFCNodeByKey(GigaVoxelLFCNodeKey key);
    const LFCNodeRecord * FindLFCNodeByKey(GigaVoxelLFCNodeKey key) const;
    // The node of `key` in the table of the nodes with content (`empty`
    // false) or of the known empty ones, appended when the table has none.
    // The reference lasts until the next insertion or removal.
    std::pair<LFCNodeRecord &, bool> EmplaceLFCNode(GigaVoxelLFCNodeKey key, bool empty);
    // Removes the node of `key` from the table `empty` names.
    void EraseLFCNode(GigaVoxelLFCNodeKey key, bool empty);
    // Removes the entry at `index` of `nodes`: the last entry takes its place.
    static void EraseLFCNodeAt(LFCTable & nodes, LFCPositions & positions, uint32_t index);
    // Moves the node of `key` into the other table.
    void MoveLFCNode(GigaVoxelLFCNodeKey key, bool to_empty);
    // Sets empty_child_mask of the node `key` names from the known empty nodes
    // among its geometric children.
    void RefreshEmptyChildMask(LFCNodeRecord & node, GigaVoxelLFCNodeKey key);
    // The same for the parent of `key`, when it has a node with content.
    void RefreshParentEmptyChildMask(GigaVoxelLFCNodeKey key);
    // Ends the request of a node that is no longer listed to the generator.
    void CancelLFCNodeRequest(LFCNodeRecord & node, GigaVoxelLFCNodeKey key);
    // The work on the registrations that a streaming tick leaves alone. A
    // known empty node is required while the ideal cut descends into its
    // parent, a node with content while the last tick needed it; one that
    // nothing needs leaves after the registration grace.
    void SweepLFCRegistrations(const glm::dvec3 & local_position,
        const std::array<float, kGigaVoxelLFCMaxLevel + 1> & raster_split_distances,
        const std::array<float, kGigaVoxelLFCMaxLevel + 1> & rt_split_distances,
        uint64_t frame, uint32_t interval);
    // Appends the known empty children of the ideal cut to the two target
    // lists. The streaming tick fills the lists with the nodes it visited.
    void CompleteLFCTargetLists() const;
    void TickLFCStreaming(RendererView * view, const Transform & instance_transform);
    void UpdateLFCStats();
    void RetireLFCHost(LFCNodeRecord & node);
    GigaVoxelChunkId AllocateLFCChunkId();
    void FreeLFCChunkId(GigaVoxelChunkId id);

    GigaVoxelUpdateResult StartChunkUpload(GigaVoxelChunkId id, ChunkRecord & record);
    // Leads `candidates` with streaming_growth_waiter_; `get_id` returns the
    // chunk id of a candidate and `lfc_list` tells whether the ids carry the
    // LFC tag. Returns false when the waiter belongs to the other candidate
    // list: that list then starts no upload until the waiter's growth happened.
    template<typename T, typename GetId>
    bool OrderUploadCandidates(std::vector<T> & candidates, GetId get_id, bool lfc_list) {
        if (streaming_growth_waiter_ == kInvalidGigaVoxelChunkId) return true;
        if (((streaming_growth_waiter_ & kLFCChunkIdTag) != 0) != lfc_list) return false;
        const auto lead = std::find_if(candidates.begin(), candidates.end(), [&](const T & candidate) {
            return get_id(candidate) == streaming_growth_waiter_;
        });
        // A waiter that is no candidate any more uploaded or lost its request.
        if (lead == candidates.end()) streaming_growth_waiter_ = kInvalidGigaVoxelChunkId;
        else std::rotate(candidates.begin(), lead, lead + 1);
        return true;
    }
    // Books the result of a candidate's StartChunkUpload: a refusal that waits
    // for growth makes the chunk the waiter, any other result ends its lead.
    void NoteUploadResult(GigaVoxelChunkId id, GigaVoxelUpdateResult result) {
        if (result == GigaVoxelUpdateResult::kStreamingGrowthBlocked) streaming_growth_waiter_ = id;
        else if (streaming_growth_waiter_ == id) streaming_growth_waiter_ = kInvalidGigaVoxelChunkId;
    }
    void PublishDevicePayload(GigaVoxelChunkId id, ChunkRecord & record, TRef<DevicePayload> payload);
    void RetireDevicePayload(GigaVoxelChunkId id, ChunkRecord & record);
    void MarkRasterDrawDirty(GigaVoxelChunkId id);
    void RegisterRTInstance(GigaVoxelInstance * instance);
    void UnregisterRTInstance(GigaVoxelInstance * instance);
    void MarkRTInstanceDirty(GigaVoxelChunkId id);
    void EvictDevice(GigaVoxelChunkId id, ChunkRecord & record);
    void RecomputeAABB();
    void UpdateStreamingStats();
    void ReplaceHostSubchunk(ChunkRecord & record, uint32_t subchunk_index, bool opaque,
                             const std::vector<GigaVoxelVertex> & vertices,
                             const std::vector<uint32_t> & indices,
                             const std::vector<uint32_t> & triangle_materials);
    void UploadSubchunkMetadata(ChunkNonEmptySubchunkMetadataList & meta_list,
                                RHICommandQueueGraphics & queue);

    std::unordered_map<GigaVoxelChunkId, ChunkRecord> chunk_records_;
    GigaVoxelStreamingConfig streaming_config_ {};
    GigaVoxelStreamingStats streaming_stats_ {};
    uint64_t last_streaming_tick_frame_ {static_cast<uint64_t>(-1)};
    // The chunk whose last upload was refused with kStreamingGrowthBlocked.
    // Growth of a shared streaming buffer (the geometry heap, the per-chunk
    // arrays) replaces the buffer, so it waits until every upload session has
    // ended; see DeviceBindlessResourceAllocator::CanGrowGigaVoxelStreamingBuffers.
    // The candidates in front of the one that needs the growth fit without it
    // and open a session every tick before the loop reaches that chunk. The
    // refused chunk therefore leads the attempts of its own streaming tick and
    // keeps the other tick from starting uploads, until its upload started.
    GigaVoxelChunkId streaming_growth_waiter_ = kInvalidGigaVoxelChunkId;
    bool aabb_dirty_ {true};
    TRef<DeviceGigaVoxel> device_giga_voxel_;

    // chunk id -> currently visible handle. Host records and pending payloads
    // live in chunk_records_ and never enter this index before publication.
    std::unordered_map<GigaVoxelChunkId, GigaVoxelChunkHandle> chunk_handles_;
    // Coalesced payload and published-visibility changes for the draw adapter.
    std::vector<GigaVoxelChunkId> raster_draw_dirty_chunks_;
    std::unordered_set<GigaVoxelChunkId> raster_draw_dirty_chunk_set_;
    // Non-owning render-thread subscribers. Each instance keeps its own dirty
    // queue, so consuming events for one instance does not hide them from others.
    std::vector<GigaVoxelInstance *> rt_instance_subscribers_;
    // Chunks of chunk_handles_ in the hot region. Zero lets the residency tick
    // skip its scan over the handles.
    size_t hot_chunk_count_ = 0;
    // chunk ids whose current payload BLAS needs rebuilding this frame.
    std::unordered_set<GigaVoxelChunkId> chunk_blas_dirty_;
    // chunk id -> partition id. VC entries are unique; TFC entries share the
    // keeper owned by their group below.
    std::unordered_map<GigaVoxelChunkId, ChunkPartition> chunk_partitions_;
    uint32_t next_partition_group_id_ = 1;
    struct TFCPartitionGroup {
        ChunkPartition partition;
        std::unordered_set<GigaVoxelChunkId> members;
    };
    std::unordered_map<GigaVoxelTFCPartitionGroupCoord, TFCPartitionGroup,
                       GigaVoxelTFCPartitionGroupCoordHash> tfc_partition_groups_;

    // The LFC nodes with content, one entry of {key, record} per node. The
    // streaming tick walks every node several times per frame; in a hash map
    // that walk follows a pointer per node. lfc_node_positions_ maps a key to
    // its entry, and removing a node moves the last entry into its place.
    LFCTable lfc_nodes_;
    LFCPositions lfc_node_positions_;
    // The nodes registered as known empty. They are coverage proofs without
    // geometry: the resolve treats them as satisfied children of their parent
    // (empty_child_mask), so they stay out of the resolver arrays and of the
    // per-frame pass, and SweepLFCEmptyNodes looks after them.
    LFCTable lfc_empty_nodes_;
    LFCPositions lfc_empty_positions_;
    // Known empty nodes per level, kept as they come and go.
    std::array<uint32_t, kGigaVoxelLFCMaxLevel + 1> lfc_empty_by_level_ {};
    std::unordered_map<GigaVoxelChunkId, GigaVoxelLFCNodeKey> lfc_id_to_key_;
    GigaVoxelLFCStreamingConfig lfc_config_ {};
    GigaVoxelLFCStreamingStats lfc_stats_ {};
    mutable std::vector<GigaVoxelLFCNodeKey> lfc_raster_target_selection_;
    mutable std::vector<GigaVoxelLFCNodeKey> lfc_rt_target_selection_;
    // The target lists hold the visited nodes only until CompleteLFCTargetLists runs.
    mutable bool lfc_target_lists_partial_ = false;
    std::vector<GigaVoxelLFCNodeKey> lfc_raster_selection_;
    std::vector<GigaVoxelLFCNodeKey> lfc_rt_selection_;
    std::unordered_set<GigaVoxelLFCNodeKey, GigaVoxelLFCNodeKeyHash> lfc_raster_suppressed_exact_;
    std::unordered_set<GigaVoxelLFCNodeKey, GigaVoxelLFCNodeKeyHash> lfc_rt_suppressed_exact_;
    std::vector<GigaVoxelLFCNodeKey> lfc_raster_unresolved_;
    std::vector<GigaVoxelLFCNodeKey> lfc_rt_unresolved_;
    std::unordered_map<GigaVoxelLFCNodeKey, GigaVoxelLFCRequest, GigaVoxelLFCNodeKeyHash> lfc_request_outbox_;
    // Request state of the exact leaves and unknown nodes of the ideal cut,
    // which have no LFC node record to keep it. Only keys with a reason stay;
    // a key that is missing from a tick gets its cancellation from the sweep.
    struct LFCUnregisteredRequest {
        GigaVoxelLFCRequestReasonFlags reasons {};
        float priority = 0.0f;
        uint64_t tick = 0;
    };
    std::unordered_map<GigaVoxelLFCNodeKey, LFCUnregisteredRequest, GigaVoxelLFCNodeKeyHash> lfc_unregistered_requests_;
    uint32_t lfc_payload_pending_ = 0;
    uint64_t lfc_tick_serial_ = 0;
    // Every change outside the streaming tick that its result depends on
    // bumps the version. A frame whose view, version and exact chunk revision
    // equal those of the last tick, with no transfer finished, keeps the
    // selections, the residency and the requests of that tick.
    uint64_t lfc_streaming_version_ = 1;
    uint64_t lfc_streaming_version_seen_ = 0;
    // Payload and exact-coverage changes that require a resolver input sync.
    uint64_t lfc_plan_input_revision_ = 1;
    uint64_t lfc_plan_input_revision_seen_ = 0;
    uint64_t lfc_instances_revision_seen_ = 0;
    // A candidate that the last tick could not start waits for the next one.
    bool lfc_streaming_retry_ = false;
    // Transfers of LFC nodes in flight, polled for completion between ticks.
    struct LFCTransfer {
        GigaVoxelLFCNodeKey key {};
        TRef<AsyncStreamRequest> request;
    };
    std::vector<LFCTransfer> lfc_transfers_;
    // The view of the last tick and what it derived from the view.
    Camera lfc_last_camera_ {};
    glm::uvec2 lfc_last_film_size_ {0, 0};
    bool lfc_last_occlusion_enabled_ = false;
    glm::dvec3 lfc_last_local_position_ {0.0};
    std::array<float, kGigaVoxelLFCMaxLevel + 1> lfc_last_raster_split_distances_ {};
    std::array<float, kGigaVoxelLFCMaxLevel + 1> lfc_last_rt_split_distances_ {};
    // Scratch of TickLFCStreaming, reused between frames. A position indexes
    // the resolver arrays: the LFC nodes in the order of lfc_nodes_, then one
    // exact leaf per resident exact chunk whose L0 node is not registered.
    GigaVoxelLFCIncrementalResolver lfc_resolver_;
    std::vector<GigaVoxelLFCResolverNode> lfc_resolver_nodes_;
    enum LFCTickFlagBits : uint32_t {
        kLFCTickRequired = 1u << 6,
        kLFCTickRasterTarget = 1u << 7,
        kLFCTickRTTarget = 1u << 8,
        kLFCTickRasterSelected = 1u << 9,
        kLFCTickRTSelected = 1u << 10,
        kLFCTickRasterRefined = 1u << 11,
        kLFCTickRTRefined = 1u << 12,
        kLFCTickRasterFallback = 1u << 13,
        kLFCTickRTFallback = 1u << 14,
        kLFCTickUnresolvedBelow = 1u << 15,
        kLFCTickOutputMask = ~((1u << 6) - 1),
    };
    // Low bits are the shared resolver inputs; high bits are this tick's labels.
    std::vector<uint32_t> lfc_tick_node_flags_;
    // Exact coverage positions: registered L0 nodes and appended exact leaves.
    std::vector<uint32_t> lfc_tick_exact_leaves_;
    GigaVoxelLFCResolveOutput lfc_raster_resolve_;
    GigaVoxelLFCResolveOutput lfc_rt_resolve_;
    std::vector<GigaVoxelLFCNodeKey> lfc_tick_keys_;
    std::vector<std::pair<GigaVoxelLFCNodeKey, uint32_t>> lfc_tick_unknown_;
    std::vector<LFCNodeRecord *> lfc_tick_candidates_;
    std::vector<LFCNodeRecord *> lfc_tick_victims_;
    std::vector<GigaVoxelLFCNodeKey> lfc_tick_stale_;
    uint64_t lfc_rt_instances_revision_ = 0;
    uint64_t lfc_last_streaming_tick_frame_ = static_cast<uint64_t>(-1);
    Transform lfc_last_occlusion_transform_ {};
    bool lfc_last_occlusion_transform_valid_ = false;
    bool force_lfc_residency_ = false;
    // The high-bit tag keeps internal ids separate from ordinary caller ids.
    // Live slots are recycled after their node and id mapping are removed.
    static constexpr GigaVoxelChunkId kLFCChunkIdTag = 1ull << 63;
    ExtendableSlotAllocator lfc_chunk_id_slots_;

    // Monotonic revision. Bumped whenever the cached per-chunk BLAS instance
    // list would change. Attached GigaVoxelInstances compare against their last
    // seen revision and lazily rebuild.
    uint64_t instances_revision_ {0};
    // Raster visibility and payload changes also require instance-side chunk
    // transforms to be published before the draw registry consumes the dirty set.
    uint64_t raster_draw_revision_ {0};
    uint64_t last_residency_tick_frame_ {static_cast<uint64_t>(-1)};
    // Dense index of this asset in its GigaVoxelShellRegistry (low 8 bits of
    // instance customIndex). Set by the registry.
    uint8_t shell_index_ {0};

    // NOTE: the global atlas + geometry heap previously lived here as class-statics.
    // They moved to DeviceBindlessResourceAllocator (owned there so they die before
    // the RHI singleton). Access via GetGlobalGeometryHeap()/GetGlobalAtlasBindlessIndex(),
    // which delegate to Renderer::Get().GetDeviceAllocator().

    // Asset-space AABB (union of chunk-local bounds translated by chunk origins).
    // GigaVoxelInstance exposes this as its renderable-local bound.
    AABB aabb_ {};
    bool dirty_ {true};
    bool ray_traced_ {true};
    DirtyTracker<GigaVoxel> * tracker_ {};
};

// -----------------------------------------------------------------------------
// GigaVoxelInstance (Scene Object)
// -----------------------------------------------------------------------------
// A GigaVoxel instance in the scene. Occupies a single RenderableIndex slot;
// all internal chunk management is delegated to the GigaVoxel asset. This is
// the ray-tracing / culling entry point for the whole voxel terrain.
//
// Ownership (mirrors StaticMesh / StaticMeshInstance): the instance OWNS a
// TRef<GigaVoxel> to its asset. The asset knows nothing about its instance(s);
// 1:N is supported. When the instance is released (renderable delayed-free),
// its TRef drops the asset, which in turn frees its device resources.
//
// RT instance state is incremental and local to each GigaVoxelInstance. The
// shared asset only broadcasts chunk changes to its subscribed instances.
class GigaVoxelInstance : public Renderable {
public:
    static TRef<GigaVoxelInstance> Create(Scene * scene, TRef<GigaVoxel> giga_voxel, Transform transform = {});

    RenderableHeader GetDeviceRenderableHeader() const override;
    constexpr static RenderableType kRenderableType = RenderableType::kGigaVoxelInstance;

    FORCEINLINE GigaVoxel * GetGigaVoxel() const { return giga_voxel_.Raw(); }
    FORCEINLINE WorldAABB GetWorldAABB() const override { return world_aabb_; }

    void Update(RendererView * view, RenderGraphBuilder & builder) override;
    void SyncRTInstances() override;

    // Diagnostic snapshot of this instance's canonical RT descriptors. The
    // renderer consumes RTInstanceTable directly instead of building this list.
    std::span<const RenderableBLASInstance> GetPartitionedBLASInstances () const;

    RHIAccelerationStructure * GetBLAS() const override;
    uint32_t GetInstanceCustomIndex() const override;
    uint32_t GetRayTracedClassIndex() const override;
    bool IsEmpty() const override;

    static RayTracedRenderableClassRegistrator<GigaVoxelInstance> kClassRegistrator;

protected:
    friend class GigaVoxel;
    GigaVoxelInstance(Scene * scene);
    ~GigaVoxelInstance() override;

    // Recompute the raster culling bounds from the currently visible payloads.
    void RebuildVisibleAABB();

    // Owning. Keeps the asset alive for the instance's lifetime.
    TRef<GigaVoxel> giga_voxel_;

    // Slot in the global GigaVoxelInstanceRTHeaderBuffer side table. Acquired at
    // construction, released (delayed via the renderable free path) at destruction.
    // Encoded into the high 8 bits of every per-chunk RT InstanceCustomIndex so RT
    // hit shaders can reach this instance's RenderableIndex + GigaVoxelIndex.
    uint32_t rt_header_slot_ {0xFFFFFFFFu};

    struct RTChunkInstance {
        RTInstanceHandle handle {};
        uint32_t group = UINT32_MAX;
    };
    struct RTPartitionGroup {
        RTPartitionHandle handle {};
        uint32_t member_count = 0;
    };
    bool BuildRTChunkInstance(GigaVoxelChunkId id,
        RenderableBLASInstance & desc, uint32_t & group) const;
    void SyncRTChunk(GigaVoxelChunkId id);
    RTPartitionHandle AcquireRTPartition(uint32_t group);
    void ReleaseRTPartition(uint32_t group);
    void MarkRTInstanceDirty(GigaVoxelChunkId id);

    std::unordered_map<GigaVoxelChunkId, RTChunkInstance> rt_chunk_instances_;
    std::unordered_map<uint32_t, RTPartitionGroup> rt_partition_groups_;
    std::vector<GigaVoxelChunkId> rt_dirty_chunks_;
    std::unordered_set<GigaVoxelChunkId> rt_dirty_chunk_set_;
    bool rt_sync_all_ = true;
    uint64_t rt_sync_frame_ = UINT64_MAX;

    // Scratch storage for diagnostic RT snapshots.
    mutable std::vector<RenderableBLASInstance> cached_instances_;
    // Computed directly from double chunk origins and the instance transform;
    // the legacy float asset-space AABB never participates in world culling.
    WorldAABB world_aabb_ {};
    uint64_t raster_draw_revision_seen_ {static_cast<uint64_t>(-1)};
};

MI_NAMESPACE_END

#endif // MI_GIGA_VOXEL_H
