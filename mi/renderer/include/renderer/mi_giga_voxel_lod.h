/*
 * Created: 2026/11/23
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MI_GIGA_VOXEL_LOD_H
#define MI_GIGA_VOXEL_LOD_H

#include <array>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

#include <core/types.h>
#include <renderer/mi_aabb.h>
#include <renderer/mi_giga_voxel_heap.h>

MI_NAMESPACE_BEGIN

inline constexpr uint8_t kGigaVoxelLFCMaxLevel = 12;
// L0 is 64 m high. At L6 a node covers the full 4096 m world height; higher
// levels split only horizontally.
inline constexpr uint8_t kGigaVoxelLFCFullHeightLevel = 6;

struct GigaVoxelLFCNodeKey {
    GigaVoxelChunkCoord base_leaf_coord {};
    uint8_t level = 0;

    bool operator == (const GigaVoxelLFCNodeKey &) const = default;
};

struct GigaVoxelLFCNodeKeyHash {
    size_t operator () (const GigaVoxelLFCNodeKey & key) const;
};

uint32_t GetGigaVoxelLFCLevelScale(uint8_t level);
glm::vec3 GetGigaVoxelLFCNodeExtent(uint8_t level);
AABB GetGigaVoxelLFCNodeLocalAABB(GigaVoxelLFCNodeKey key);
GigaVoxelLFCNodeKey GetGigaVoxelLFCParentKey(GigaVoxelLFCNodeKey child);
GigaVoxelLFCNodeKey GetGigaVoxelLFCChildKey(GigaVoxelLFCNodeKey parent, uint32_t child_index);
uint32_t GetGigaVoxelLFCChildIndex(GigaVoxelLFCNodeKey parent, GigaVoxelLFCNodeKey child);

// A child index packs its octant as bit 0 = X, bit 1 = Y, bit 2 = Z, and a
// child_mask holds one such bit per child. Once a parent covers the full world
// height (level > kGigaVoxelLFCFullHeightLevel) it no longer splits Y, so only
// the four Y-bit-clear children (indices 0, 1, 4, 5) exist.
inline constexpr uint32_t kGigaVoxelLFCChildCount = 8;
inline constexpr uint32_t kGigaVoxelLFCChildYBit = 1u << 1;
inline constexpr uint32_t kGigaVoxelLFCEmptyChildMask = 0;
inline constexpr uint32_t kGigaVoxelLFCAllChildrenMask = 0xFF;
inline constexpr uint32_t kGigaVoxelLFCHorizontalChildMask = 0x33;

// The full set of geometric children a parent level may have, derived from the
// same Y-split rule as GetGigaVoxelLFCChildKey. Use it instead of hard-coding
// 0xFF / 0x33 when validating or enumerating children.
uint32_t GetGigaVoxelLFCFullChildMask(uint8_t level);

// Visit each geometric child index of a parent level (the bits of its full
// child mask). Centralizes the full-height Y-split rule so callers never repeat
// the `child < 8` loop plus a manual Y-bit skip.
template<typename Fn>
void ForEachGigaVoxelLFCChild(uint8_t level, Fn && fn) {
    const uint32_t mask = GetGigaVoxelLFCFullChildMask(level);
    for (uint32_t child = 0; child < kGigaVoxelLFCChildCount; ++child) {
        if ((mask & (1u << child)) != 0) fn(child);
    }
}

// The union of the node bounds of a set of LFC keys, maintained on the key tree
// instead of rescanned. An entry is the union of the bounds of the members at
// its key and of its children's entries, and exists only while its subtree has
// members. Inserting climbs to the nearest ancestor that already encloses the
// bounds. Removing recomputes the ancestors until their bounds stop changing.
// The level-12 tiles are the roots whose union GetBounds returns.
class GigaVoxelLFCBoundsTree {
public:
    void Insert(GigaVoxelLFCNodeKey key);
    void Remove(GigaVoxelLFCNodeKey key);
    void Clear();
    AABB GetBounds() const;
    uint32_t GetMemberCount() const { return member_count_; }

private:
    struct Entry {
        AABB bounds = AABB::Empty();
        // Members at exactly this key. An exact chunk and an L0 node share one.
        uint32_t members = 0;
    };

    std::unordered_map<GigaVoxelLFCNodeKey, Entry, GigaVoxelLFCNodeKeyHash> entries_;
    std::vector<GigaVoxelLFCNodeKey> roots_;
    uint32_t member_count_ = 0;
};

// RGB occupies bits 0..23 and bit 31 is the opaque flag. Atlas entries remain
// unchanged for VC/TFC.
FORCEINLINE uint32_t PackGigaVoxelLFCDirectColor(uint32_t r, uint32_t g, uint32_t b, bool opaque = true) {
    return (r & 0xFFu) | ((g & 0xFFu) << 8) | ((b & 0xFFu) << 16)
        | (opaque ? 0x80000000u : 0u);
}

struct GigaVoxelLFCNodeDesc {
    // Parent-side topology summary: bit i marks geometric child i (X/Y/Z bit
    // layout, see kGigaVoxelLFCChildYBit) as possibly non-empty. A child whose
    // bit is clear is definitively empty: the coverage cut neither visits,
    // requests nor registers it, which keeps the sparse tree from
    // materializing air.
    // Valid bits are exactly GetGigaVoxelLFCFullChildMask(level). This describes
    // the CHILDREN; non_empty below describes this node's own content.
    uint32_t child_mask = 0;
    // Version of this node's meshing inputs. Equal revisions carry equal
    // geometry; provisional data always carries 0.
    uint64_t mesh_revision = 0;
    uint64_t source_fingerprint = 0;
    // Whether this node's own logical coverage is empty (independent of whether
    // its mesh has triangles). A registered node can become empty via a same-key
    // revision update; that KnownEmpty version is a coverage proof. Distinct from
    // child_mask, which never registers mask-0 children at all.
    bool non_empty = true;
};

// The registry holds no payload for the node. Older than every real revision.
static constexpr uint64_t kInvalidMeshRevision = UINT64_MAX;

// Whether a payload at rev may replace one at held. An invalid held accepts
// anything, including a provisional payload at revision 0.
FORCEINLINE bool IsNewerMeshRevision(uint64_t rev, uint64_t held) {
    return held == kInvalidMeshRevision || rev > held;
}

enum class GigaVoxelLFCRequestReasonFlagBits : uint32_t {
    kRaster = 1u << 0,
    kRT = 1u << 1,
};
MAKE_FLAGS(GigaVoxelLFCRequestReason);

struct GigaVoxelLFCRequest {
    GigaVoxelLFCNodeKey key {};
    float priority = 0.0f;
    GigaVoxelLFCRequestReasonFlags reason_mask {};
    // Selection reasons keep generation state alive; this bit additionally
    // requests a host payload upload or re-upload after renderer-side eviction.
    bool needs_payload = false;
};

struct GigaVoxelLFCStreamingConfig {
    // The shared cut splits when either the projected-area raster rule or the
    // distance-driven RT rule requests it. Their thresholds are combined with max.
    std::array<float, kGigaVoxelLFCMaxLevel + 1> raster_split_distances {
        64, 128, 256, 512, 1024, 2048, 4096,
        8192, 16384, 32768, 65536, 131072, 262144
    };
    std::array<float, kGigaVoxelLFCMaxLevel + 1> rt_split_distances {
        32, 64, 128, 256, 512, 1024, 2048,
        4096, 8192, 16384, 32768, 65536, 131072
    };
    // Screen-space subdivision raises the fixed thresholds so that a node's
    // 32-cell horizontal width covers about this many pixels before its children
    // are requested. Both predicates feed the same shared cut.
    // Zero disables this adjustment.
    float raster_node_screen_size = 128.0f;
    float rt_node_screen_size = 256.0f;
    float raster_hysteresis = 16.0f;
    float rt_hysteresis = 16.0f;
    size_t host_budget_bytes = 2ull * 1024 * 1024 * 1024;
    size_t device_budget_bytes = 2ull * 1024 * 1024 * 1024;
    size_t max_upload_bytes_per_frame = 32 * 1024 * 1024;
    uint32_t max_uploads_per_frame = 8;
    uint32_t max_blas_builds_per_frame = 4;
    uint32_t max_host_evictions_per_frame = 16;
    // Bounds the payload retirements of one tick, for the budget limit and
    // for the room an upload needs alike. A retirement costs several
    // microseconds on the render thread.
    uint32_t max_device_evictions_per_frame = 256;
    // Each domain revisits a bounded deterministic ring of its published cut.
    // The cut update costs about half a microsecond per visit, and one round
    // over a cut takes its size divided by this many frames.
    uint32_t max_cut_visits_per_frame = 1000;
    // Larger errors may publish incomplete children or parents immediately.
    uint32_t forced_lod_gap = 2;
};

struct GigaVoxelLFCStreamingStats {
    uint32_t registered_nodes {};
    uint32_t host_nodes {};
    uint32_t uploading_nodes {};
    uint32_t resident_nodes {};
    // Resident nodes that are neither cut nor requested: the device budget
    // evicts from them. device_evictions counts the last streaming tick.
    uint32_t evictable_nodes {};
    uint32_t device_evictions {};
    // Valid empty current versions satisfy coverage without device payloads.
    uint32_t empty_nodes {};
    uint32_t ready_uploading_nodes {};
    uint32_t stale_uploading_nodes {};
    uint32_t required_uploading_nodes {};
    // Cut nodes that the last tick draws (raster) or traces (RT).
    uint32_t raster_nodes {};
    uint32_t rt_nodes {};
    // Cut nodes without a drawable version: the holes of a domain.
    uint32_t raster_unresolved_nodes {};
    uint32_t rt_unresolved_nodes {};
    uint32_t pending_requests {};
    uint64_t payload_requests_emitted {};
    uint32_t raster_cut_nodes {};
    // Legacy split-occlusion counters. HiZ is a draw-only filter now, so these
    // cut-maintenance counters stay zero.
    uint32_t raster_occlusion_queries {};
    uint32_t raster_occluded_nodes {};
    uint32_t raster_occlusion_unknown_nodes {};
    uint64_t raster_depth_frame_index = UINT64_MAX;
    uint64_t raster_depth_frame_age = UINT64_MAX;
    size_t host_bytes {};
    size_t resident_bytes {};
    size_t pending_bytes {};
    uint64_t rt_instances_revision {};
    std::array<uint32_t, kGigaVoxelLFCMaxLevel + 1> registered_by_level {};
    std::array<uint32_t, kGigaVoxelLFCMaxLevel + 1> resident_by_level {};
    std::array<uint32_t, kGigaVoxelLFCMaxLevel + 1> raster_by_level {};
    std::array<uint32_t, kGigaVoxelLFCMaxLevel + 1> rt_by_level {};
    std::array<uint32_t, kGigaVoxelLFCMaxLevel + 1> raster_unresolved_by_level {};
    std::array<uint32_t, kGigaVoxelLFCMaxLevel + 1> rt_unresolved_by_level {};
};

struct GigaVoxelLFCDepthBoundsView {
    std::span<const std::vector<glm::vec2>> pyramid;
    glm::uvec2 dimensions {};
    glm::dmat4 world_to_ndc_reversed_z {1.0};
};

bool IsGigaVoxelLFCAABBFullyOccluded(
    const WorldAABB & world_aabb, const GigaVoxelLFCDepthBoundsView & depth);

class GigaVoxelLFCOcclusionQuery {
public:
    virtual ~GigaVoxelLFCOcclusionQuery() = default;
    virtual bool IsFullyOccluded(const AABB & local_aabb) const = 0;
};

struct GigaVoxelLFCView {
    glm::dvec3 position {};
    glm::vec3 forward {0.0f, 0.0f, -1.0f};
    glm::vec3 up {0.0f, 1.0f, 0.0f};
    float tan_half_fov_y = 0.5f;
    float aspect_ratio = 1.0f;
    float near_plane = 0.1f;
    float far_plane = 1000.0f;
    bool enable_frustum = false;
    // Prepared once per tick instead of being rebuilt for every node.
    glm::vec3 frustum_forward {0.0f, 0.0f, -1.0f};
    glm::vec3 frustum_right {1.0f, 0.0f, 0.0f};
    glm::vec3 frustum_up {0.0f, 1.0f, 0.0f};
    bool frustum_basis_valid = false;
};

GigaVoxelLFCView PrepareGigaVoxelLFCView(const GigaVoxelLFCView & view);
bool IsGigaVoxelLFCAABBVisible(const AABB & box, const GigaVoxelLFCView & view);

MI_NAMESPACE_END

#endif // MI_GIGA_VOXEL_LOD_H
