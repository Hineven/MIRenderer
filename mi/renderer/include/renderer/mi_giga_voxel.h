/*
 * Created: 2026/06/15
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MI_GIGA_VOXEL_H
#define MI_GIGA_VOXEL_H

#include <algorithm>
#include <cstdint>
#include <deque>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <core/base.h>
#include <core/refcounted.h>
#include <renderer/mi_aabb.h>
#include <renderer/mi_camera.h>
#include <renderer/mi_dirty_tracker.h>
#include <renderer/mi_giga_voxel_cache.h>
#include <renderer/mi_giga_voxel_coverage.h>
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
class RHIAccelerationStructureSerializationQuery;
struct RendererViewCpuProfile;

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
//     loop (GigaVoxelInstance::Update) via an RDG pass and traced through the
//     RT instance table of each instance; GetBLAS() returns null, since no
//     single BLAS stands for the whole asset.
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
// driven from GigaVoxelInstance::Update via an RDG pass, and published to the
// TLAS through the RT instance table of each GigaVoxelInstance.
//
// The block-texture atlas is a GLOBAL config shared by ALL GigaVoxel assets
// (set once via SetGlobalAtlas at app init).
//
// ChunkId identifies a chunk; the caller picks the id space (e.g. a packed
// chunk coord or a monotonic counter). One id maps to at most one live handle.

// Identifier for a chunk inside a GigaVoxel asset. Opaque 64-bit; the caller
// defines the encoding.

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

// The draw groups of the triangles of a subchunk, in the order an application
// stores them. Opaque and masked are resolved by the depth buffer (the binary
// group) and are the only ones in the ray tracing structures. The others are
// drawn after the opaque lighting, each by its own pass.
enum class GigaVoxelDrawGroup : uint32_t {
    kOpaque = 0,
    kMasked,
    kTranslucent,
    kLiquid,
    kCount
};

// One raster draw range: the triangles of one draw group of a non-empty
// subchunk. Offsets are relative to the chunk handle's vertex/index bases.
// The vertex range is that of the whole subchunk: its vertices are welded
// across the groups. `subchunk_index` indexes the GPU subchunk metadata list
// (and is carried in the visibility payload for decode). `first_triangle` is
// the first triangle of the range within the subchunk: the primitive id of a
// draw counts from the first index of the range.
struct GigaVoxelSubchunkDrawRange {
    uint32_t vertex_offset {};
    uint32_t vertex_count {};
    uint32_t index_offset {};
    uint32_t index_count {};
    uint32_t subchunk_index {};
    uint32_t first_triangle {};
    GigaVoxelDrawGroup group {GigaVoxelDrawGroup::kOpaque};
};

inline constexpr uint32_t kGigaVoxelDrawGroupCount =
    static_cast<uint32_t>(GigaVoxelDrawGroup::kCount);
// Opaque and masked, the groups resolved by the depth buffer. Only they go
// into the ray tracing structures and the shadow map.
inline constexpr uint32_t kGigaVoxelBinaryDrawGroupCount =
    static_cast<uint32_t>(GigaVoxelDrawGroup::kMasked) + 1;

// The third word of the binding row of a raster draw, the one the vertex
// shader reads as the subchunk, packs two values: the subchunk in the low
// bits and the first triangle of the range above them. A subchunk index is an
// index into the chunk's subchunk metadata list.
inline constexpr uint32_t kGigaVoxelDrawBindingSubchunkBits = 4;
static_assert((1u << kGigaVoxelDrawBindingSubchunkBits) == GIGA_VOXEL_MAX_SUBCHUNKS_PER_CHUNK);

FORCEINLINE uint32_t PackGigaVoxelDrawRangeBinding(const GigaVoxelSubchunkDrawRange & range) {
    return range.subchunk_index | (range.first_triangle << kGigaVoxelDrawBindingSubchunkBits);
}

// (Chunk layout convention: size constants, GigaVoxelChunkCoord, and the
//  GigaVoxelChunkWorldOrigin / GigaVoxelChunkLocalAABB helpers are defined in
//  mi_giga_voxel_heap.h, since GigaVoxelChunkHandle embeds GigaVoxelChunkCoord
//  and the heap header is included before this file.)

class GigaVoxel : public NonCopyable, public NonMovable, public RefCounted<>,
                  private GigaVoxelLFCCoverageAdapter {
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
    void SetHostCacheConfig(const GigaVoxelHostCacheConfig & config);
    const GigaVoxelHostCacheConfig & GetHostCacheConfig() const { return host_cache_.GetConfig(); }
    const GigaVoxelHostCacheStats & GetHostCacheStats() const { return host_cache_.GetStats(); }
    bool HasPendingStreaming() const;
    GigaVoxelChunkDebugInfo GetChunkDebugInfo(GigaVoxelChunkId id) const;

    // LFC nodes use their own topology and payload records. MacroMC supplies
    // already-simplified meshes; the renderer never reads voxel ChunkData.
    bool RegisterLFCNode(GigaVoxelLFCNodeKey key, const GigaVoxelLFCNodeDesc & desc);
    GigaVoxelUpdateResult UploadLFC_Async(GigaVoxelLFCNodeKey key, const GigaVoxelHostMesh & mesh);
    // Publishes the description and mesh as one mesh-revision unit. A unit at a
    // revision the registry already holds is ignored without changing anything.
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
    }
    const GigaVoxelLFCStreamingConfig & GetLFCStreamingConfig() const { return lfc_config_; }
    const GigaVoxelLFCStreamingStats & GetLFCStreamingStats() const { return lfc_stats_; }
    // Checks the list of evictable nodes against the node tables and returns
    // the number of disagreements. A full scan, for tests and diagnostics.
    uint32_t CountLFCEvictableMismatches() const;
    // Debug lists of the two domains, materialized from the cuts on demand:
    // the cut nodes, the cut nodes the last tick draws or traces, and the cut
    // nodes without a drawable version, which are the holes.
    const std::vector<GigaVoxelLFCNodeKey> & GetLFCRasterCut() const;
    const std::vector<GigaVoxelLFCNodeKey> & GetLFCRTCut() const;
    const std::vector<GigaVoxelLFCNodeKey> & GetLFCRasterVisible() const;
    const std::vector<GigaVoxelLFCNodeKey> & GetLFCRTVisible() const;
    const std::vector<GigaVoxelLFCNodeKey> & GetLFCRasterUnresolved() const;
    const std::vector<GigaVoxelLFCNodeKey> & GetLFCRTUnresolved() const;
    // Coalesced updates include zero-reason cancellations for previously requested
    // nodes. Consuming the snapshot acknowledges all updates returned so far.
    std::vector<GigaVoxelLFCRequest> ConsumeLFCRequests();
    // Enumerates LODTree records with host or device work. The records remain the
    // sole owners of streaming state; this index does not extend their lifetime.
    std::vector<GigaVoxelChunkId> GetLFCDeviceWorkingChunkSet() const;
    bool HasPendingLFCStreaming() const;

    // Whether the raster pass draws a chunk and whether RT traces it. An LFC
    // node carries the visibility of the last streaming tick; an exact chunk
    // is left out while an LFC node covers it.
    bool IsChunkRasterVisible(GigaVoxelChunkId id) const;
    bool IsChunkRTVisible(GigaVoxelChunkId id) const;
    // The bounds of every device payload, aggregated on the LFC key tree. They
    // follow published and retired payloads, not the per-frame visibility.
    AABB GetPayloadBounds() const { return lfc_payload_bounds_tree_.GetBounds(); }

    // ---- Chunk geometry (heap-backed; O(1) alloc/free + incremental upload) ----
    // Add or replace a chunk; failure semantics on GigaVoxelUpdateResult
    // (nothing is destroyed on failure). On success the old version is retired
    // through the delayed geometry keeper and the chunk's BLAS is marked dirty.
    // The data is per-subchunk packed; indices are subchunk-local. `subchunk_meta`
    // supplies each subchunk's linear index, opaque flag and the triangle
    // counts of its draw groups (GigaVoxelSubchunkMetadata); `triangle_materials`
    // is the per-triangle material table (see GigaVoxelChunkHeader.MaterialTableOffset).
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
    // previous contents (see GigaVoxelUpdateResult). `triangle_groups` counts
    // the triangles of the subchunk after the opaque ones, by draw group; they
    // are all zero when `opaque` holds.
    GigaVoxelUpdateResult UpdateSubchunk_Async(
        GigaVoxelChunkId id,
        uint32_t subchunk_index,
        bool opaque,
        GigaVoxelSubchunkTriangleGroups triangle_groups,
        std::vector<GigaVoxelVertex> vertices,
        std::vector<uint32_t> indices,
        std::vector<uint32_t> triangle_materials);

    // Remove a chunk and free its ranges + BLAS. No-op if unknown.
    void RemoveChunk(GigaVoxelChunkId id);

    // TODO add batched update commands for UploadChunk & UpdateChunk & RemoveChunk
    // TODO accept BatchedUploadContext as a parameter for these functions
    // batch memory uploads. Making the entire process faster when there're tons of chunks
    // waiting for upload.

    FORCEINLINE DeviceGigaVoxel * GetDeviceGigaVoxel() const { return device_giga_voxel_.Raw(); }
    FORCEINLINE bool IsEmpty() const { return chunk_records_.empty() && lfc_nodes_.empty(); }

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
    // LFC nodes of the published raster coverage. `draw_ranges` holds one
    // entry per draw group that has a triangle in a subchunk; its
    // `subchunk_index` indexes `subchunks`, which is in GPU metadata order
    // and carries the opaque flag. The records are read in place;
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
                                          GigaVoxelSubchunkTriangleGroups triangle_groups,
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
    void TickChunkStreaming(const glm::vec3 & camera_position, const Transform & instance_transform,
        RendererViewCpuProfile * cpu_profile = nullptr);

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
            // The triangles of the subchunk after the opaque ones, by draw
            // group. All zero when the subchunk is opaque.
            GigaVoxelSubchunkTriangleGroups triangle_groups;
        };
        std::vector<ChunkNonEmptySubchunkMetadata> subchunks;
        std::vector<GigaVoxelSubchunkDrawRange> draw_ranges;
        TRef<DeviceUberBufferArrayAllocation> subchunks_device;
        TRef<DeviceUberBufferArrayAllocation> materials_device;
        uint64_t last_update_frame {};
    };

    // The index count of the binary triangles of a subchunk: the opaque and
    // masked ones, which come first. This is what its BLAS geometry covers.
    static uint32_t BinaryIndexCountOf(const ChunkNonEmptySubchunkMetadataList::ChunkNonEmptySubchunkMetadata & s);

    struct BLASDownload {
        TRef<GigaVoxelHostCacheEntry> entry;
        TRef<RHIAccelerationStructure> blas;
        uint64_t mesh_revision = 0;
        size_t serialization_size = 0;
        TRef<RHIBuffer> readback;
    };

    struct BLASDownloadBatch {
        enum class Stage : uint8_t { kSizeQuery, kSerialize };
        Stage stage = Stage::kSizeQuery;
        std::vector<BLASDownload> downloads;
        TRef<RHIAccelerationStructureSerializationQuery> query;
        TRef<RHIBuffer> size_readback;
        uint64_t frame = 0;
        size_t staging_bytes = 0;
    };

    struct BLASRestoreBatch {
        TRef<RHIBuffer> staging;
        uint64_t frame = 0;
        size_t staging_bytes = 0;
    };

    struct DevicePayload : RefCounted<> {
        GigaVoxelChunkHandle handle;
        ChunkNonEmptySubchunkMetadataList subchunks;
        TRef<RHIAccelerationStructure> blas;
        // Computed from the immutable uploaded metadata. A payload without
        // traced triangles needs no BLAS, but still has raster coverage.
        bool has_traced_triangles = false;
        AABB local_aabb {};
        uint64_t revision {};
        uint64_t blas_restore_frame = UINT64_MAX;
        size_t source_bytes {};
    };

    struct ChunkRecord {
        GigaVoxelChunkCoord coord {};
        TRef<GigaVoxelHostCacheEntry> cache_entry;
        uint64_t host_revision_counter = 0;
        GigaVoxelHostMesh & Host() { return cache_entry->mesh; }
        const GigaVoxelHostMesh & Host() const {
            static const GigaVoxelHostMesh empty;
            return cache_entry ? cache_entry->mesh : empty;
        }
        uint64_t NextHostRevision() { return ++host_revision_counter; }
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

    struct LFCCoverageRequestState {
        bool needed[2] {};
        float priority[2] {};
        uint64_t mesh_revision = kInvalidMeshRevision;
        uint64_t source_fingerprint = 0;
        uint64_t host_mesh_revision = kInvalidMeshRevision;
        uint64_t host_source_fingerprint = 0;
        bool registered = false;
        bool host_valid = false;
        bool non_empty = true;
        bool externally_covered[2] {};
        bool signature_valid = false;
    };

    static constexpr uint32_t kNotLFCEvictable = UINT32_MAX;

    struct LFCNodeRecord {
        GigaVoxelLFCNodeDesc desc {};
        LFCCoverageRequestState coverage_request {};
        GigaVoxelChunkId id = kInvalidGigaVoxelChunkId;
        ChunkRecord stream;
        // The payload revision of each representation. kInvalidMeshRevision
        // means the registry cannot reconstruct the mesh from that one.
        uint64_t host_mesh_revision = kInvalidMeshRevision;
        uint64_t host_source_fingerprint = 0;
        uint64_t pending_mesh_revision = kInvalidMeshRevision;
        uint64_t resident_mesh_revision = kInvalidMeshRevision;
        uint64_t current_host_revision = 0;
        uint32_t external_coverage[2] {};
        // Empty meshes are valid versions; payload size does not imply presence.
        bool host_mesh_valid = false;
        bool current_mesh_valid = false;
        bool current_mesh_empty = false;
        // State left by the last LFC streaming tick. IsChunkRasterVisible and
        // the draw list read these instead of looking the node up in a selection.
        bool raster_visible = false;
        bool rt_visible = false;
        // A visit found the mesh empty and every listed child registered
        // without content: nothing shows at or below the node, until content
        // appears (OnLFCContentAppeared).
        bool effective_empty = false;
        // Whether the node's hole is part of the unresolved statistics of a domain.
        bool counted_unresolved[2] {};
        // The position of the node in lfc_evictable_keys_, or kNotLFCEvictable.
        // It is part of the record, so it survives the moves of the node table.
        uint32_t evictable_index = kNotLFCEvictable;
    };

    // A table of LFC nodes, {key, record} per entry, and the map from a key
    // to its entry.
    using LFCTable = std::deque<std::pair<GigaVoxelLFCNodeKey, LFCNodeRecord>>;
    using LFCPositions = std::unordered_map<GigaVoxelLFCNodeKey, uint32_t, GigaVoxelLFCNodeKeyHash>;

    ChunkRecord * FindChunkRecord(GigaVoxelChunkId id);
    const ChunkRecord * FindChunkRecord(GigaVoxelChunkId id) const;
    LFCNodeRecord * FindLFCNode(GigaVoxelChunkId id);
    const LFCNodeRecord * FindLFCNode(GigaVoxelChunkId id) const;
    // The node of `key`, in either table.
    LFCNodeRecord * FindLFCNodeByKey(GigaVoxelLFCNodeKey key);
    const LFCNodeRecord * FindLFCNodeByKey(GigaVoxelLFCNodeKey key) const;
    // The node of `key` in the table of the nodes with content (`empty`
    // false) or of the nodes registered without content, appended when the
    // table has none.
    // The reference lasts until the next insertion or removal.
    std::pair<LFCNodeRecord &, bool> EmplaceLFCNode(GigaVoxelLFCNodeKey key, bool empty);
    // Removes the node of `key` from the table `empty` names.
    void EraseLFCNode(GigaVoxelLFCNodeKey key, bool empty);
    // Removes the entry at `index` of `nodes`: the last entry takes its place.
    void EraseLFCNodeAt(LFCTable & nodes, LFCPositions & positions, uint32_t index);
    // Moves the node of `key` into the other table.
    void MoveLFCNode(GigaVoxelLFCNodeKey key, bool to_empty);
    // Ends the request of a node that is no longer listed to the generator.
    void CancelLFCNodeRequest(LFCNodeRecord & node, GigaVoxelLFCNodeKey key);
    // One streaming tick. It updates the coverage of both domains and then
    // runs the phases below in order.
    void TickLFCStreaming(RendererView * view, const Transform & instance_transform);
    // No view, or no registered node: nothing is covered until one returns.
    void ResetLFCCoverage();
    // Exact chunks below a cut LFC ancestor leave the draw and instance sets.
    void SyncLFCExactSuppression();
    // Revisits the nodes whose cut membership, request or streaming state
    // changed since the last tick. Every cut node is maintained by the update
    // ring within one of its rounds, so nothing walks the whole cut per frame.
    void RefreshLFCCutResidency(RendererView & view);
    // Polls the nodes whose upload has not settled, publishes the finished
    // ones and collects the nodes that wait for an upload start.
    void PollLFCCoverageUploads();
    // Brings the host bytes back below host_budget_bytes.
    void EvictLFCHostPayloads();
    // Starts the uploads of the candidates of the tick within the per-frame
    // limits. A required upload makes room for itself through
    // EvictLFCDevicePayloads, which counts its retirements in `retirements`.
    void StartLFCCoverageUploads(size_t & device_bytes, uint32_t & retirements);
    void UpdateLFCStats();
    void SyncLFCNodeStats(GigaVoxelLFCNodeKey key);
    void MaterializeLFCDebugLists() const;

    const void * BindCoverageNode(GigaVoxelLFCNodeKey key, bool rt) const override;
    GigaVoxelLFCCoverageInput GetCoverageInput(
        GigaVoxelLFCNodeKey key, bool rt, const void * binding, bool binding_initialized = false) const override;
    float GetCoverageDistance(GigaVoxelLFCNodeKey key, bool rt, const void * binding) const override;
    bool IsCoverageOccluded(GigaVoxelLFCNodeKey key, bool rt) const override;
    void SetCoverageRequest(GigaVoxelLFCNodeKey key, bool rt, bool needed, float priority,
        const void * binding = nullptr, bool binding_initialized = false) override;
    void OnCoverageCutChanged(GigaVoxelLFCNodeKey key, bool rt, bool cut) override;
    void OnCoverageVisited(GigaVoxelLFCNodeKey key, bool rt) override;
    void OnCoverageNodeEmpty(GigaVoxelLFCNodeKey key, bool rt) override;
    // Content appeared in `key`: it registered with content, or its mesh came
    // to hold a face. The nodes up its line that were empty only for that
    // content stop being empty; the topmost of them joins the cut under its
    // refined parent, the rest follow when it asks for them.
    void OnLFCContentAppeared(GigaVoxelLFCNodeKey key);
    // Refreshes the per-domain state of a cut node: residency, raster frustum
    // visibility and the statistics. It runs when the update ring visits the
    // node and when its state changed since the last tick, never over the
    // whole cut.
    void MaintainLFCNode(GigaVoxelLFCNodeKey key, LFCNodeRecord & node, bool rt);
    // Maintains the node in every domain it is cut in.
    void RefreshLFCCutNode(GigaVoxelLFCNodeKey key, LFCNodeRecord & node);
    // Ends what a node contributed to a domain as a cut node: its hole count
    // and its visibility.
    void UnpublishLFCNode(GigaVoxelLFCNodeKey key, LFCNodeRecord & node, bool rt);
    // Moves a node in or out of the hole count of a domain.
    void CountLFCUnresolved(GigaVoxelLFCNodeKey key, LFCNodeRecord & node, bool rt, bool unresolved);
    void SetLFCNodeVisible(GigaVoxelLFCNodeKey key, LFCNodeRecord & node, bool rt, bool visible);
    // True while the device upload of a node has not settled: an upload is in
    // flight, or a required host version is not published yet. Such nodes stay
    // in the active set and are revisited every tick, so children a cut parent
    // waits for survive the per-frame upload budget and keep being polled.
    static bool IsLFCUploadUnsettled(const LFCNodeRecord & node);
    // A node is evictable while it holds a device payload and is neither cut
    // nor requested. The device budget evicts from the list of these nodes,
    // so no eviction walks the nodes. Every change of a payload or of the
    // residency of a node passes here and keeps the list exact.
    void SyncLFCEvictable(GigaVoxelLFCNodeKey key, LFCNodeRecord & node);
    // Removes the entry at `index`. The entry that takes its place is a key,
    // so its node is looked up once to learn the new position.
    void EraseLFCEvictableAt(uint32_t index);
    // The entry farthest from the view among a rotating sample of the list,
    // or kNotLFCEvictable when the list is empty. The sample bounds the work
    // of one choice; the cursor spreads the choices over the whole list.
    uint32_t PickLFCEvictableVictim() const;
    // Retires payloads of evictable nodes, farthest sample first, until
    // `device_bytes` does not exceed `limit`. `evictions` is the count of the
    // frame and stops the loop at max_device_evictions_per_frame. Returns
    // true when the limit is met.
    bool EvictLFCDevicePayloads(size_t & device_bytes, size_t limit, uint32_t & evictions);
    GigaVoxelLFCNodeKey FindRegisteredLFCAncestor(GigaVoxelLFCNodeKey key) const;
    void LinkLFCRegistration(GigaVoxelLFCNodeKey key);
    void UnlinkLFCRegistration(GigaVoxelLFCNodeKey key);
    void SyncExactLFCCoverage(GigaVoxelChunkId id);
    void SyncPayloadBounds(GigaVoxelChunkId id);
    bool IsExactLFCSuppressed(GigaVoxelLFCNodeKey leaf, bool rt) const;
    void RetireLFCHost(LFCNodeRecord & node);
    // An empty version has nothing to upload: it is the current version at
    // once, and no domain needs to keep it resident.
    void SetLFCCurrentVersionEmpty(LFCNodeRecord & node);
    bool TryRestoreLFCHost(LFCNodeRecord & node);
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
    void UpdateStreamingStats();
    void ReplaceHostSubchunk(ChunkRecord & record, uint32_t subchunk_index, bool opaque,
                             GigaVoxelSubchunkTriangleGroups triangle_groups,
                             const std::vector<GigaVoxelVertex> & vertices,
                             const std::vector<uint32_t> & indices,
                             const std::vector<uint32_t> & triangle_materials);
    void OnHostMeshChanged(ChunkRecord & record);
    void TickBLASCache(RendererViewCpuProfile * cpu_profile);
    void QueueBLASDownload(ChunkRecord & record, RHIAccelerationStructure * blas);
    void FinishBLASDownload(BLASDownload & download);
    enum class BLASRestoreStatus : uint8_t { kUnavailable, kDeferred, kReady };
    BLASRestoreStatus CheckBLASRestore(const ChunkRecord & record) const;
    bool TryRestoreBLAS(ChunkRecord & record, DevicePayload & payload);
    bool IsChunkUploadComplete(const ChunkRecord & record) const;
    void UpdateBLASCacheStagingBytes();
    // Uploads the device metadata of the chunk and rebuilds its draw ranges.
    void UploadSubchunkMetadata(ChunkNonEmptySubchunkMetadataList & meta_list,
                                RHICommandQueueGraphics & queue);
    // Replaces the draw ranges of the chunk with one per draw group that has
    // a triangle in a subchunk, in metadata order.
    static void RebuildDrawRanges(ChunkNonEmptySubchunkMetadataList & meta_list);
    // Moves the subchunks that hold binary triangles to the front of the list.
    // The ray tracing hit decode reads the subchunk of a BLAS geometry by the
    // geometry index, and a BLAS holds one geometry per subchunk with binary
    // triangles, in list order.
    static void OrderTracedSubchunksFirst(ChunkNonEmptySubchunkMetadataList & meta_list);

    std::unordered_map<GigaVoxelChunkId, ChunkRecord> chunk_records_;
    GigaVoxelHostCache host_cache_;
    std::vector<BLASDownload> blas_download_queue_;
    std::unordered_map<GigaVoxelHostCacheEntry *, BLASDownload> blas_deferred_downloads_;
    std::vector<std::unique_ptr<BLASDownloadBatch>> blas_download_batches_;
    std::vector<BLASRestoreBatch> blas_restore_batches_;
    uint64_t blas_cache_tick_frame_ = UINT64_MAX;
    size_t blas_download_bytes_this_frame_ = 0;
    size_t blas_restore_bytes_this_frame_ = 0;
    uint32_t blas_download_ops_this_frame_ = 0;
    uint32_t blas_restore_ops_this_frame_ = 0;
    RendererViewCpuProfile * blas_cache_cpu_profile_ = nullptr;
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

    // The LFC nodes with content, one entry of {key, record} per node, in a
    // dense table that the streaming tick addresses by position.
    // lfc_node_positions_ maps a key to its entry; removing a node moves the
    // last entry into its place.
    LFCTable lfc_nodes_;
    LFCPositions lfc_node_positions_;
    // The nodes registered without content. A parent needs nothing over the
    // extent of such a child (see ChildRequired in the coverage), and the
    // node holds no geometry.
    LFCTable lfc_empty_nodes_;
    LFCPositions lfc_empty_positions_;
    std::unordered_map<GigaVoxelChunkId, GigaVoxelLFCNodeKey> lfc_id_to_key_;
    GigaVoxelLFCStreamingConfig lfc_config_ {};
    GigaVoxelLFCStreamingStats lfc_stats_ {};
    // The debug lists of the domains, rebuilt on demand after a tick or a
    // publication marked them stale.
    mutable std::vector<GigaVoxelLFCNodeKey> lfc_raster_cut_;
    mutable std::vector<GigaVoxelLFCNodeKey> lfc_rt_cut_;
    mutable std::vector<GigaVoxelLFCNodeKey> lfc_raster_visible_;
    mutable std::vector<GigaVoxelLFCNodeKey> lfc_rt_visible_;
    mutable std::vector<GigaVoxelLFCNodeKey> lfc_raster_unresolved_;
    mutable std::vector<GigaVoxelLFCNodeKey> lfc_rt_unresolved_;
    mutable bool lfc_debug_lists_dirty_ = true;
    std::unordered_set<GigaVoxelLFCNodeKey, GigaVoxelLFCNodeKeyHash> lfc_raster_suppressed_exact_;
    std::unordered_set<GigaVoxelLFCNodeKey, GigaVoxelLFCNodeKeyHash> lfc_rt_suppressed_exact_;

    // One logical cut feeds both consumers. Raster frustum visibility and RT BLAS
    // readiness remain per-domain projections of this shared coverage.
    GigaVoxelLFCCoverage lfc_coverage_;
    std::unordered_set<GigaVoxelLFCNodeKey, GigaVoxelLFCNodeKeyHash> lfc_root_set_;
    std::vector<GigaVoxelLFCNodeKey> lfc_roots_scratch_;
    std::unordered_map<GigaVoxelLFCNodeKey, GigaVoxelLFCNodeKey, GigaVoxelLFCNodeKeyHash> lfc_registered_parent_;
    using LFCKeySet = std::unordered_set<GigaVoxelLFCNodeKey, GigaVoxelLFCNodeKeyHash>;
    std::unordered_map<GigaVoxelLFCNodeKey, LFCKeySet, GigaVoxelLFCNodeKeyHash> lfc_registered_children_;

    std::unordered_map<GigaVoxelLFCNodeKey, LFCCoverageRequestState, GigaVoxelLFCNodeKeyHash> lfc_coverage_requests_;
    std::unordered_map<GigaVoxelLFCNodeKey, GigaVoxelLFCRequest, GigaVoxelLFCNodeKeyHash> lfc_request_states_;
    std::unordered_map<GigaVoxelLFCNodeKey, GigaVoxelLFCRequest, GigaVoxelLFCNodeKeyHash> lfc_request_outbox_;
    uint32_t lfc_payload_pending_ = 0;

    // Exact payload coverage is aggregated at every ancestor key. Cut changes
    // use the reverse bucket to dirty only exact chunks below the changed node.
    std::unordered_map<GigaVoxelLFCNodeKey, uint32_t, GigaVoxelLFCNodeKeyHash> lfc_exact_coverage_counts_[2];
    std::unordered_map<GigaVoxelLFCNodeKey, std::unordered_set<GigaVoxelChunkId>, GigaVoxelLFCNodeKeyHash> lfc_exact_ids_by_node_;
    std::unordered_map<GigaVoxelChunkId, std::array<bool, 2>> lfc_exact_coverage_state_;
    std::unordered_set<GigaVoxelChunkId> lfc_exact_dirty_chunks_[2];
    // The chunk ids in the payload bounds tree. A chunk joins when its device
    // payload is published and leaves when the payload is retired.
    std::unordered_set<GigaVoxelChunkId> lfc_payload_bounds_members_;
    GigaVoxelLFCBoundsTree lfc_payload_bounds_tree_;
    bool lfc_payload_bounds_dirty_ = true;
    LFCKeySet lfc_streaming_state_dirty_;

    // The view of the last streaming tick; nodes maintained outside a tick
    // (payload publication, BLAS completion) test against it.
    GigaVoxelLFCView lfc_local_view_ {};
    glm::dvec3 lfc_local_view_position_ {};
    struct LFCStatsRecord {
        uint8_t level = 0;
        bool registered = false;
        bool host = false;
        bool uploading = false;
        bool ready_uploading = false;
        bool stale_uploading = false;
        bool required_uploading = false;
        bool resident = false;
        bool empty = false;
        size_t host_bytes = 0;
        size_t pending_bytes = 0;
        size_t resident_bytes = 0;
    };
    std::unordered_map<GigaVoxelLFCNodeKey, LFCStatsRecord, GigaVoxelLFCNodeKeyHash> lfc_stats_records_;
    // LFC nodes whose device upload has not settled: a required host version
    // waiting for an upload start within the per-frame budget, or an upload in
    // flight. The tick revisits them until they settle, so requested nodes
    // outside the cut are never dropped when a budget runs out.
    LFCKeySet lfc_streaming_active_;
    std::vector<LFCNodeRecord *> lfc_tick_publish_;
    LFCKeySet lfc_host_payload_keys_;
    std::vector<LFCNodeRecord *> lfc_tick_candidates_;
    std::vector<LFCNodeRecord *> lfc_tick_victims_;
    // Nodes whose device payload may be evicted, in no particular order.
    // LFCNodeRecord::evictable_index is the position of a node.
    std::vector<GigaVoxelLFCNodeKey> lfc_evictable_keys_;
    uint32_t lfc_evictable_cursor_ = 0;
    uint64_t lfc_rt_instances_revision_ = 0;
    uint64_t lfc_last_streaming_tick_frame_ = static_cast<uint64_t>(-1);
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
