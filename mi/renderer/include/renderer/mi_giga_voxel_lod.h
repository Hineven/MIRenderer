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

// Bit 0 is X, bit 1 is Y and bit 2 is Z. Once a parent covers the full world
// height, its Y bit is zero for all four children.
inline constexpr uint32_t kGigaVoxelLFCEmptyChildMask = 0;
inline constexpr uint32_t kGigaVoxelLFCAllChildrenMask = 0xFF;

// RGB occupies bits 0..23 and bit 31 is the opaque flag. Atlas entries remain
// unchanged for VC/TFC.
FORCEINLINE uint32_t PackGigaVoxelLFCDirectColor(uint32_t r, uint32_t g, uint32_t b, bool opaque = true) {
    return (r & 0xFFu) | ((g & 0xFFu) << 8) | ((b & 0xFFu) << 16)
        | (opaque ? 0x80000000u : 0u);
}

enum class GigaVoxelLFCSourceKind : uint8_t {
    kChunkDerived,
    kFallback,
    kProvisional,
};

struct GigaVoxelLFCNodeDesc {
    uint32_t child_mask = 0;
    GigaVoxelLFCSourceKind source_kind = GigaVoxelLFCSourceKind::kChunkDerived;
    uint64_t source_revision = 0;
    uint64_t source_fingerprint = 0;
    bool non_empty = true;
};

enum class GigaVoxelLFCRequestReasonFlagBits : uint32_t {
    kRaster = 1u << 0,
    kRT = 1u << 1,
    kFallback = 1u << 2,
};
MAKE_FLAGS(GigaVoxelLFCRequestReason);

struct GigaVoxelLFCRequest {
    GigaVoxelLFCNodeKey key {};
    uint64_t minimum_revision = 0;
    float priority = 0.0f;
    GigaVoxelLFCRequestReasonFlags reason_mask {};
};

struct GigaVoxelLFCStreamingConfig {
    // A node splits below the threshold for its own level. Separate thresholds
    // allow RT to retain a coarser, more stable instance set than raster.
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
    // are requested. RT uses the same distance computation with a larger target
    // to retain coarser geometry. Zero disables this adjustment.
    float raster_node_screen_size = 128.0f;
    float rt_node_screen_size = 256.0f;
    float raster_hysteresis = 16.0f;
    float rt_hysteresis = 16.0f;
    float residency_margin = 64.0f;
    size_t host_budget_bytes = 2ull * 1024 * 1024 * 1024;
    size_t device_budget_bytes = 2ull * 1024 * 1024 * 1024;
    size_t max_upload_bytes_per_frame = 32 * 1024 * 1024;
    uint32_t max_uploads_per_frame = 8;
    uint32_t max_blas_builds_per_frame = 4;
    uint32_t max_host_evictions_per_frame = 16;
};

struct GigaVoxelLFCStreamingStats {
    uint32_t registered_nodes {};
    uint32_t host_nodes {};
    uint32_t uploading_nodes {};
    uint32_t resident_nodes {};
    uint32_t ready_uploading_nodes {};
    uint32_t stale_uploading_nodes {};
    uint32_t required_uploading_nodes {};
    uint32_t raster_nodes {};
    uint32_t rt_nodes {};
    uint32_t raster_fallback_nodes {};
    uint32_t rt_fallback_nodes {};
    uint32_t pending_requests {};
    size_t host_bytes {};
    size_t resident_bytes {};
    size_t pending_bytes {};
    uint64_t rt_instances_revision {};
};

// Pure resolver input. The renderer converts its node records to this compact
// view; logic tests can exercise coverage and hysteresis without a GPU.
struct GigaVoxelLFCResolverNode {
    GigaVoxelLFCNodeKey key {};
    AABB local_aabb {};
    uint32_t child_mask = 0;
    bool non_empty = true;
    bool ready = false;
    // A ready exact VC/TFC leaf covers this L0 node for the current coverage set.
    bool externally_covered = false;
    // Ancestors refine around exact leaves instead of drawing over them.
    bool has_external_coverage = false;
};

struct GigaVoxelLFCView {
    glm::vec3 position {};
    glm::vec3 forward {0.0f, 0.0f, -1.0f};
    glm::vec3 up {0.0f, 1.0f, 0.0f};
    float tan_half_fov_y = 0.5f;
    float aspect_ratio = 1.0f;
    float near_plane = 0.1f;
    float far_plane = 1000.0f;
    bool enable_frustum = false;
};

struct GigaVoxelLFCResolveResult {
    std::vector<GigaVoxelLFCNodeKey> selected;
    // Ready descendants withheld by an incomplete sibling group. Their payloads
    // must stay resident so the group can finish its atomic switch next frame.
    std::vector<GigaVoxelLFCNodeKey> retained;
    // Ideal nodes that could not be covered by their own payload. The renderer
    // turns these into host requests only when no current host data can satisfy them.
    std::vector<GigaVoxelLFCNodeKey> unresolved;
};

GigaVoxelLFCResolveResult ResolveGigaVoxelLFCCoverage(
    std::span<const GigaVoxelLFCResolverNode> nodes,
    std::span<const GigaVoxelLFCNodeKey> previous_selection,
    const std::array<float, kGigaVoxelLFCMaxLevel + 1> & split_distances,
    float hysteresis, const GigaVoxelLFCView & view);

MI_NAMESPACE_END

#endif // MI_GIGA_VOXEL_LOD_H
