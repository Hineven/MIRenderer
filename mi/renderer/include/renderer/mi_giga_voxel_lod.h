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

// RGB occupies bits 0..23 and bit 31 is the opaque flag. Atlas entries remain
// unchanged for VC/TFC.
FORCEINLINE uint32_t PackGigaVoxelLFCDirectColor(uint32_t r, uint32_t g, uint32_t b, bool opaque = true) {
    return (r & 0xFFu) | ((g & 0xFFu) << 8) | ((b & 0xFFu) << 16)
        | (opaque ? 0x80000000u : 0u);
}

struct GigaVoxelLFCNodeDesc {
    // Parent-side topology summary: bit i marks geometric child i (X/Y/Z bit
    // layout, see kGigaVoxelLFCChildYBit) as possibly non-empty. A child whose
    // bit is clear is definitively empty: the resolver neither visits, requests
    // nor registers it, which keeps the sparse tree from materializing air.
    // Valid bits are exactly GetGigaVoxelLFCFullChildMask(level). This describes
    // the CHILDREN; non_empty below describes this node's own content.
    uint32_t child_mask = 0;
    uint64_t source_revision = 0;
    uint64_t source_fingerprint = 0;
    // Whether this node's own logical coverage is empty (independent of whether
    // its mesh has triangles). A registered node can become empty via a same-key
    // revision update; that KnownEmpty version is a coverage proof. Distinct from
    // child_mask, which never registers mask-0 children at all.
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
    // Selection reasons keep generation state alive; this bit additionally
    // requests a host payload upload or re-upload after renderer-side eviction.
    bool needs_payload = false;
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
    uint32_t registration_grace_frames = 600;
    uint32_t max_registration_removals_per_frame = 16;
};

struct GigaVoxelLFCStreamingStats {
    uint32_t registered_nodes {};
    uint32_t host_nodes {};
    uint32_t uploading_nodes {};
    uint32_t resident_nodes {};
    // Valid empty current versions satisfy coverage without device payloads.
    uint32_t empty_nodes {};
    uint32_t ready_uploading_nodes {};
    uint32_t stale_uploading_nodes {};
    uint32_t required_uploading_nodes {};
    uint32_t raster_nodes {};
    uint32_t rt_nodes {};
    uint32_t raster_fallback_nodes {};
    uint32_t rt_fallback_nodes {};
    uint32_t pending_requests {};
    uint32_t raster_target_nodes {};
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

// Per-position state for a shared Raster/RT resolver array. The low three bit
// pairs are inputs; a workspace reads one column selected by SetDomainState.
enum GigaVoxelLFCNodeStateFlagBits : uint32_t {
    kGigaVoxelLFCNodeRasterExact = 1u << 0,
    kGigaVoxelLFCNodeRTExact = 1u << 1,
    kGigaVoxelLFCNodeRasterReady = 1u << 2,
    kGigaVoxelLFCNodeRTReady = 1u << 3,
    kGigaVoxelLFCNodeRasterHasExact = 1u << 4,
    kGigaVoxelLFCNodeRTHasExact = 1u << 5,
};

// Pure resolver input. The renderer converts its node records to this compact
// view; logic tests can exercise coverage and hysteresis without a GPU.
struct GigaVoxelLFCResolverNode {
    GigaVoxelLFCNodeKey key {};
    AABB local_aabb {};
    // Same topology summary as GigaVoxelLFCNodeDesc::child_mask: bit i = child i
    // possibly non-empty; mask-0 children are definitively empty and skipped.
    uint32_t child_mask = 0;
    bool non_empty = true;
    bool ready = false;
    // A ready exact VC/TFC leaf covers this L0 node for the current coverage set.
    bool externally_covered = false;
    // Ancestors refine around exact leaves instead of drawing over them.
    bool has_external_coverage = false;
    // A ready version can be a valid empty mesh. Such a version satisfies
    // coverage without producing a draw.
    bool drawable = true;
    // Children that are registered as known empty. They satisfy a split of
    // this node like mask-0 children do: the resolve does not visit them and
    // its results do not list them. A node of the array with non_empty false
    // counts as a known empty child of its parent as well.
    uint32_t empty_child_mask = 0;
    // Camera distance prepared by the streaming tick. Negative values ask the
    // resolver to compute it from local_aabb, which keeps standalone users simple.
    float distance_to_view = -1.0f;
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
    const GigaVoxelLFCOcclusionQuery * occlusion_query = nullptr;
    // Prepared once per resolve instead of being rebuilt for every node.
    glm::vec3 frustum_forward {0.0f, 0.0f, -1.0f};
    glm::vec3 frustum_right {1.0f, 0.0f, 0.0f};
    glm::vec3 frustum_up {0.0f, 1.0f, 0.0f};
    bool frustum_basis_valid = false;
};

struct GigaVoxelLFCTargetPlan {
    // The ideal LOD cut. Revisions, readiness and fallback are derived from the
    // LOD tree rather than stored in the target.
    std::vector<GigaVoxelLFCNodeKey> selection;
};

struct GigaVoxelLFCResolveResult {
    std::vector<GigaVoxelLFCNodeKey> selected;
    // Ready payloads needed to preserve the current split: visible descendants
    // withheld by an incomplete sibling group, plus off-screen siblings whose
    // readiness is still required even though they produce no draw this frame.
    std::vector<GigaVoxelLFCNodeKey> retained;
    // Ideal nodes that could not be covered by their own payload. The renderer
    // turns these into host requests only when no current host data can satisfy them.
    std::vector<GigaVoxelLFCNodeKey> unresolved;
    // Exact L0 leaves withheld while a ready ancestor covers their whole sibling
    // group. This keeps exact and LFC publication atomic without overlapping draws.
    std::vector<GigaVoxelLFCNodeKey> suppressed_external;
    // Every node state needed to prove the published coverage, including empty
    // children and fully expanded ancestors that produce no draw or retained payload.
    std::vector<GigaVoxelLFCNodeKey> dependencies;
};

GigaVoxelLFCTargetPlan ResolveGigaVoxelLFCTargetCoverage(
    std::span<const GigaVoxelLFCResolverNode> nodes,
    std::span<const GigaVoxelLFCNodeKey> previous_target,
    const std::array<float, kGigaVoxelLFCMaxLevel + 1> & split_distances,
    float hysteresis, const GigaVoxelLFCView & view);

GigaVoxelLFCResolveResult ResolveGigaVoxelLFCPublishedCoverage(
    const GigaVoxelLFCTargetPlan & target,
    std::span<const GigaVoxelLFCResolverNode> nodes,
    const GigaVoxelLFCView & view);

GigaVoxelLFCResolveResult ResolveGigaVoxelLFCCoverage(
    std::span<const GigaVoxelLFCResolverNode> nodes,
    std::span<const GigaVoxelLFCNodeKey> previous_selection,
    const std::array<float, kGigaVoxelLFCMaxLevel + 1> & split_distances,
    float hysteresis, const GigaVoxelLFCView & view);

// Outputs of one resolve over a node array, by position. `unresolved` holds
// keys: a node of the ideal cut can be missing from the array. The children of
// an array node that are known empty are left out; AppendKnownEmptyChildren
// adds them for callers that need them listed.
struct GigaVoxelLFCResolveOutput {
    // ResolveTarget: the leaves of the ideal cut.
    std::vector<uint32_t> target;
    std::vector<GigaVoxelLFCNodeKey> target_unregistered;
    // ResolveTarget: the nodes whose children the ideal cut descends into.
    std::vector<uint32_t> refined;
    // ResolvePublished. `selected` is in visit order; `unresolved_positions`
    // holds the positions of the registered part of `unresolved`.
    std::vector<uint32_t> selected;
    std::vector<uint32_t> retained;
    std::vector<uint32_t> dependencies;
    std::vector<uint32_t> suppressed_external;
    std::vector<uint32_t> unresolved_positions;
    std::vector<GigaVoxelLFCNodeKey> unresolved;
};

// Position of a node that the indexed array lacks.
inline constexpr uint32_t kInvalidGigaVoxelLFCPosition = UINT32_MAX;

// Scratch of the LFC resolvers. The streaming tick resolves four times per
// frame over one node array of about ten thousand nodes. A resolve with this
// workspace allocates nothing, finds a node by its key in one probe and marks
// nodes by position, where the key based functions above build a hash table
// per set and per call.
class GigaVoxelLFCResolverWorkspace {
public:
    // Indexes the keys of the array and links every node to the position of
    // its parent. The array is read through the span until the next call.
    void SetNodes(std::span<const GigaVoxelLFCResolverNode> nodes);
    // Selects Raster or RT bits in a shared per-position state array. An empty
    // span restores the bool fields of GigaVoxelLFCResolverNode.
    void SetDomainState(std::span<const uint32_t> states, bool rt,
        std::span<const uint32_t> exact_positions = {});
    // Marks the positions of the previous target. A key that the array lacks
    // is ignored.
    void MarkPreviousTarget(std::span<const GigaVoxelLFCNodeKey> previous_target);
    // Position form used when SetNodes found the same topology as the last tick.
    void MarkPreviousTargetPositions(std::span<const uint32_t> previous_target);
    bool TopologyChanged() const { return topology_changed_; }
    // Marks by position, one byte per node. ResolveTarget reads them; a caller
    // that keeps the marks itself writes them here.
    std::span<uint8_t> GetPreviousTargetMarks() { return in_previous_target_; }
    uint32_t Find(GigaVoxelLFCNodeKey key) const;
    // The nearest node of the array strictly above `position`, or
    // kInvalidGigaVoxelLFCPosition. Levels without a node are stepped over, as
    // a walk by key does.
    uint32_t GetAncestor(uint32_t position) const { return ancestors_[position]; }

    // Both functions read `nodes`, which must list the keys of SetNodes in the
    // same order. ResolveTarget fills the target of `output`.
    void ResolveTarget(std::span<const GigaVoxelLFCResolverNode> nodes,
        const std::array<float, kGigaVoxelLFCMaxLevel + 1> & split_distances,
        float hysteresis, const GigaVoxelLFCView & view);
    // Fills the published part of `output` for `target`, the positions of the
    // ideal cut.
    void ResolvePublished(std::span<const uint32_t> target,
        std::span<const GigaVoxelLFCResolverNode> nodes, const GigaVoxelLFCView & view);
    // Runs the same Target/Published logic in one tree walk. The output vectors
    // have the same contents and visit order as the two separate calls.
    void ResolveTargetAndPublished(std::span<const GigaVoxelLFCResolverNode> nodes,
        const std::array<float, kGigaVoxelLFCMaxLevel + 1> & split_distances,
        float hysteresis, const GigaVoxelLFCView & view, bool with_frustum = true);
    // Appends to `positions` every node of the array that is known empty and
    // whose parent the last resolves refined (`by_refinement` true) or
    // expanded in the target (`by_refinement` false). The resolves skip these
    // nodes; a caller that lists them calls this afterwards.
    void AppendKnownEmptyChildren(std::vector<uint32_t> & positions, bool by_refinement) const;

    // The results of the last calls. Swap it out to keep one resolve's results
    // while the workspace runs the next.
    GigaVoxelLFCResolveOutput output;

private:
    void ResolveTargetNode(uint32_t position, GigaVoxelLFCNodeKey key, bool required_by_parent);
    bool ResolveTargetAndPublishedNode(uint32_t position, GigaVoxelLFCNodeKey key, bool required_by_parent);
    bool PublishNode(uint32_t position, GigaVoxelLFCNodeKey key, bool required_by_parent);
    uint32_t FindChild(uint32_t position, uint32_t child);
    GigaVoxelLFCView PrepareResolveView(const GigaVoxelLFCView & view);
    bool IsVisible(uint32_t position, GigaVoxelLFCNodeKey key);
    bool IsReady(uint32_t position) const;
    bool IsExternallyCovered(uint32_t position) const;
    bool HasExternalCoverage(uint32_t position) const;
    void AppendSuppressedExternal();

    std::vector<GigaVoxelLFCNodeKey> indexed_keys_;
    std::vector<GigaVoxelLFCNodeKey> table_keys_;
    std::vector<uint32_t> table_positions_;
    // The high byte of a slot's hash plus one; zero marks an empty slot.
    std::vector<uint8_t> table_control_;
    size_t table_mask_ = 0;
    bool topology_changed_ = true;
    // Position of the direct parent, when the array has it: a node without
    // one is a root of the resolve.
    std::vector<uint32_t> parents_;
    std::vector<uint32_t> ancestors_;
    std::vector<uint32_t> roots_;
    // Child lookups are shared by Target/Published and Raster/RT resolves over
    // the same key array. Cache hits and misses; SetNodes invalidates all of them.
    std::vector<uint32_t> child_positions_;
    std::vector<uint32_t> child_cache_mask_;
    // Known empty children of a node, by geometric child index bit.
    std::vector<uint32_t> empty_children_;
    std::vector<uint8_t> in_previous_target_;
    std::vector<uint8_t> expanded_before_;
    std::vector<uint8_t> target_expanded_;
    std::vector<uint8_t> selected_;
    std::vector<uint8_t> refined_;
    // Positions marked by the current domain. Clearing these lists avoids four
    // full-array fills per combined resolve.
    std::vector<uint32_t> expanded_before_marks_;
    std::vector<uint32_t> target_expanded_marks_;
    std::vector<uint32_t> selected_marks_;
    std::vector<uint32_t> refined_marks_;
    // Frustum results are shared by Target/Published and Raster/RT resolves.
    std::vector<uint8_t> visibility_;
    std::vector<uint8_t> visibility_cached_;
    GigaVoxelLFCView visibility_view_ {};
    bool visibility_view_valid_ = false;
    std::span<const uint32_t> domain_states_;
    std::span<const uint32_t> domain_exact_positions_;
    uint32_t domain_exact_mask_ = 0;
    uint32_t domain_ready_mask_ = 0;
    uint32_t domain_has_exact_mask_ = 0;
    // Inputs of the resolve in progress.
    std::span<const GigaVoxelLFCResolverNode> nodes_;
    const std::array<float, kGigaVoxelLFCMaxLevel + 1> * split_distances_ = nullptr;
    float hysteresis_ = 0.0f;
    const GigaVoxelLFCView * view_ = nullptr;
    bool published_without_frustum_ = false;
};

// Persistent Target/Published plans over stable tree nodes. SetNodes refreshes
// the payload view and current input positions; plan identity and hysteresis
// survive vector reordering and unregistered placeholders.
class GigaVoxelLFCIncrementalResolver {
public:
    void SetNodes(std::span<const GigaVoxelLFCResolverNode> nodes,
        std::span<const uint32_t> domain_states = {});
    void ResetTargets();
    void Resolve(bool rt, const std::array<float, kGigaVoxelLFCMaxLevel + 1> & split_distances,
        float hysteresis, const GigaVoxelLFCView & view, bool with_frustum);
    uint32_t Find(GigaVoxelLFCNodeKey key) const;
    uint32_t GetAncestor(uint32_t input_position) const;

    GigaVoxelLFCResolveOutput output;
    // Last resolve breakdown for render-thread telemetry and dirty-set tuning.
    float target_ms = 0.0f;
    float published_ms = 0.0f;
    float emit_ms = 0.0f;
    uint32_t target_visits = 0;
    uint32_t published_visits = 0;
    uint32_t emitted_nodes = 0;

private:
    enum class TargetState : uint8_t { kNone, kLeaf, kRefined };
    struct DomainPlan {
        TargetState target = TargetState::kNone;
        bool ready = false;
        bool satisfied = false;
        bool complete = false;
        bool selected = false;
        bool retained = false;
        bool dependency = false;
        bool unresolved = false;
        bool suppressed = false;
        uint32_t required_children = 0;
        uint32_t satisfied_children = 0;
    };
    struct TargetCache {
        std::vector<uint32_t> target;
        std::vector<GigaVoxelLFCNodeKey> target_unregistered;
        std::vector<uint32_t> refined;
        std::vector<uint8_t> root_visibility;
        std::array<float, kGigaVoxelLFCMaxLevel + 1> split_distances {};
        glm::dvec3 view_position {0.0};
        float hysteresis = 0.0f;
        bool enable_frustum = false;
        bool valid = false;
    };
    struct Node {
        GigaVoxelLFCResolverNode data;
        uint32_t parent = kInvalidGigaVoxelLFCPosition;
        std::array<uint32_t, kGigaVoxelLFCChildCount> children {
            kInvalidGigaVoxelLFCPosition, kInvalidGigaVoxelLFCPosition,
            kInvalidGigaVoxelLFCPosition, kInvalidGigaVoxelLFCPosition,
            kInvalidGigaVoxelLFCPosition, kInvalidGigaVoxelLFCPosition,
            kInvalidGigaVoxelLFCPosition, kInvalidGigaVoxelLFCPosition
        };
        std::array<DomainPlan, 2> domains {};
        std::array<uint32_t, 2> external_descendants {};
        std::array<bool, 2> exact_state {};
        uint32_t input_position = kInvalidGigaVoxelLFCPosition;
        uint32_t seen_serial = 0;
        uint32_t visibility_serial = 0;
        uint32_t distance_serial = 0;
        double distance_squared = 0.0;
        bool visible = false;
        bool registered = false;
    };

    uint32_t FindNode(GigaVoxelLFCNodeKey key) const;
    uint32_t FindOrCreateNode(GigaVoxelLFCNodeKey key);
    uint32_t FindOrCreateChild(uint32_t parent, uint32_t child);
    void RebuildTopology();
    void UpdateTarget(uint32_t id, bool root);
    void ClearTargetSubtree(uint32_t id);
    bool UpdatePublished(uint32_t id, bool published_root);
    void EmitPublished(uint32_t id, bool blocked, bool selected_ancestor, bool published_root);
    bool IsReady(uint32_t id) const;
    bool IsExternal(uint32_t id) const;
    bool IsExternalForDomain(uint32_t id, uint32_t domain) const;
    bool HasExternal(uint32_t id) const;
    bool IsVisible(uint32_t id);
    void AppendPosition(std::vector<uint32_t> & positions, uint32_t id) const;

    std::vector<Node> nodes_;
    std::unordered_map<GigaVoxelLFCNodeKey, uint32_t, GigaVoxelLFCNodeKeyHash> lookup_;
    std::vector<uint32_t> roots_;
    std::array<TargetCache, 2> target_caches_ {};
    std::vector<uint32_t> input_to_id_;
    std::vector<uint32_t> previous_input_to_id_;
    std::span<const uint32_t> domain_states_;
    const std::array<float, kGigaVoxelLFCMaxLevel + 1> * split_distances_ = nullptr;
    const GigaVoxelLFCView * view_ = nullptr;
    GigaVoxelLFCView prepared_view_ {};
    uint32_t serial_ = 0;
    uint32_t visibility_serial_ = 0;
    uint32_t distance_serial_ = 0;
    glm::dvec3 distance_view_position_ {0.0};
    bool distance_view_position_valid_ = false;
    float hysteresis_ = 0.0f;
    bool rt_ = false;
    bool published_without_frustum_ = false;
};

MI_NAMESPACE_END

#endif // MI_GIGA_VOXEL_LOD_H
