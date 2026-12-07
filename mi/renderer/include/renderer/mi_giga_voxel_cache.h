/*
 * Created: 2026/11/30
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MI_GIGA_VOXEL_CACHE_H
#define MI_GIGA_VOXEL_CACHE_H

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include <core/refcounted.h>
#include <renderer/mi_giga_voxel_lod.h>

MI_NAMESPACE_BEGIN

using GigaVoxelChunkId = uint64_t;
static constexpr GigaVoxelChunkId kInvalidGigaVoxelChunkId = UINT64_MAX;

// The triangles of a subchunk after the opaque ones, counted by the draw group
// they take (GigaVoxelDrawGroup in mi_giga_voxel.h). An application stores the
// triangles of a subchunk group by group, in the order opaque, masked,
// translucent, liquid; the opaque group is what remains. The first two groups
// are drawn into the depth buffer and go into the ray tracing structures, the
// other two are drawn after the opaque lighting.
struct GigaVoxelSubchunkTriangleGroups {
    uint32_t masked {0};
    uint32_t translucent {0};
    uint32_t liquid {0};

    bool IsAllZero() const { return masked == 0 && translucent == 0 && liquid == 0; }

    // Whether the counts describe the triangles of a subchunk: an opaque
    // subchunk has no group after the opaque one, and in the others the
    // translucent and the liquid triangles are part of the subchunk.
    bool Fits(bool opaque, uint32_t triangle_count) const {
        if (opaque) return IsAllZero();
        return translucent <= triangle_count && liquid <= triangle_count - translucent;
    }
};

// What the renderer needs to know about a subchunk of an uploaded mesh.
// `opaque` holds when every triangle of the subchunk is opaque; then
// `triangle_groups` is all zero.
struct GigaVoxelSubchunkMetadata {
    uint32_t subchunk_index: 31;
    uint32_t opaque : 1;
    GigaVoxelSubchunkTriangleGroups triangle_groups {};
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
    size_t GetMemoryBytes() const;
};

struct GigaVoxelHostCacheKey {
    enum class Type : uint8_t { kExact, kLFC };
    Type type = Type::kExact;
    GigaVoxelChunkId exact_id = kInvalidGigaVoxelChunkId;
    GigaVoxelLFCNodeKey lfc_key {};

    static GigaVoxelHostCacheKey Exact(GigaVoxelChunkId id) {
        GigaVoxelHostCacheKey key;
        key.exact_id = id;
        return key;
    }
    static GigaVoxelHostCacheKey LFC(GigaVoxelLFCNodeKey node) {
        GigaVoxelHostCacheKey key;
        key.type = Type::kLFC;
        key.lfc_key = node;
        return key;
    }
    bool operator ==(const GigaVoxelHostCacheKey &) const = default;
};

struct GigaVoxelHostCacheKeyHash {
    size_t operator ()(const GigaVoxelHostCacheKey & key) const;
};

class GigaVoxelHostCacheEntry : public RefCounted<> {
public:
    const GigaVoxelHostCacheKey key;
    GigaVoxelHostMesh mesh;
    uint64_t source_revision = 0;
    uint64_t source_fingerprint = 0;
    bool source_valid = false;

    // A serialized BLAS is usable only for the exact mesh revision below.
    uint64_t blas_mesh_revision = 0;
    size_t blas_storage_size = 0;
    std::vector<std::byte> serialized_blas;
    bool blas_download_pending = false;
    bool blas_download_dirty = false;

    bool HasReadyBLAS() const {
        return !blas_download_pending && !serialized_blas.empty()
            && blas_mesh_revision == mesh.revision;
    }

private:
    friend class GigaVoxelHostCache;
    explicit GigaVoxelHostCacheEntry(GigaVoxelHostCacheKey key) : key(key) {}
    GigaVoxelHostCacheEntry * lru_previous = nullptr;
    GigaVoxelHostCacheEntry * lru_next = nullptr;
    size_t accounted_mesh_bytes = 0;
    size_t accounted_blas_bytes = 0;
};

struct GigaVoxelHostCacheConfig {
    bool enabled = true;
    size_t budget_bytes = 2ull * 1024 * 1024 * 1024;
    size_t staging_budget_bytes = 256ull * 1024 * 1024;
    size_t max_download_bytes_per_frame = 32ull * 1024 * 1024;
    size_t max_restore_bytes_per_frame = 32ull * 1024 * 1024;
    uint32_t max_download_ops_per_frame = 32;
    uint32_t max_restore_ops_per_frame = 32;
    size_t max_entry_count = 65536;
    uint32_t max_evictions_per_frame = 16;
};

struct GigaVoxelHostCacheStats {
    size_t entry_count = 0;
    size_t geometry_bytes = 0;
    size_t blas_bytes = 0;
    size_t staging_bytes = 0;
    uint64_t evictions = 0;
    uint64_t invalidations = 0;
    uint64_t revision_invalidations = 0;
    uint64_t geometry_cache_hits = 0;
    uint64_t blas_downloads = 0;
    uint64_t blas_downloaded_bytes = 0;
    uint64_t blas_restores = 0;
    uint64_t blas_restored_bytes = 0;
    uint32_t pending_downloads = 0;
};

// Render-thread-owned host payload cache. The map holds one reference per
// retained entry. Records and in-flight operations pin entries with TRef; only
// cache-owned entries may be retired by the LRU trim.
class GigaVoxelHostCache : public NonCopyable, public NonMovable {
public:
    GigaVoxelHostCache() = default;
    ~GigaVoxelHostCache();

    void SetConfig(const GigaVoxelHostCacheConfig & config);
    const GigaVoxelHostCacheConfig & GetConfig() const { return config_; }
    bool IsEnabled() const { return config_.enabled; }

    // Acquire creates an entry when absent. With caching disabled, or when the
    // cache is full of pinned entries, the returned entry is owned only by its
    // caller and disappears when the record drops it.
    TRef<GigaVoxelHostCacheEntry> Acquire(GigaVoxelHostCacheKey key);
    // Retains an existing entry when capacity allows, under the same contract.
    void Admit(const TRef<GigaVoxelHostCacheEntry> & entry);
    TRef<GigaVoxelHostCacheEntry> Find(GigaVoxelHostCacheKey key);
    void Touch(GigaVoxelHostCacheEntry & entry);
    void Invalidate(GigaVoxelHostCacheKey key);
    void Clear();

    // Re-read the entry's retained mesh/BLAS allocation sizes after a mutation.
    void RefreshAccounting(GigaVoxelHostCacheEntry & entry);
    void DiscardAccounting(GigaVoxelHostCacheEntry & entry);
    // Each call visits a bounded number of LRU entries. Skipped pinned entries
    // rotate toward MRU so later calls can reach the rest of the list.
    void TrimToBudget();
    void SetStagingBytes(size_t bytes) { stats_.staging_bytes = bytes; }
    GigaVoxelHostCacheStats & GetStats() { return stats_; }
    const GigaVoxelHostCacheStats & GetStats() const { return stats_; }

private:
    using EntryMap = std::unordered_map<GigaVoxelHostCacheKey,
        TRef<GigaVoxelHostCacheEntry>, GigaVoxelHostCacheKeyHash>;

    void LinkMRU(GigaVoxelHostCacheEntry & entry);
    void Unlink(GigaVoxelHostCacheEntry & entry);
    bool IsRetained(const GigaVoxelHostCacheEntry & entry) const;
    uint32_t EvictLRUEntries(uint32_t max_evictions, bool require_budget_pressure);

    GigaVoxelHostCacheConfig config_ {};
    GigaVoxelHostCacheStats stats_ {};
    EntryMap entries_;
    GigaVoxelHostCacheEntry * lru_head_ = nullptr;
    GigaVoxelHostCacheEntry * lru_tail_ = nullptr;
};

MI_NAMESPACE_END

#endif // MI_GIGA_VOXEL_CACHE_H
