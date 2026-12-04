/*
 * Created: 2026/12/01
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MI_GIGA_VOXEL_COVERAGE_H
#define MI_GIGA_VOXEL_COVERAGE_H

#include <array>
#include <cstdint>
#include <deque>
#include <span>
#include <unordered_map>
#include <vector>

#include <renderer/mi_giga_voxel_lod.h>

MI_NAMESPACE_BEGIN

enum class GigaVoxelLFCCoverageState : uint8_t {
    kInactive,
    kCut,
    kRefined,
};

// Domain-specific inputs of one tree key. Readiness describes the current source
// revision; drawable describes the device payload that can be drawn right now.
struct GigaVoxelLFCCoverageInput {
    bool registered = false;
    bool non_empty = true;
    uint32_t child_mask = 0;
    bool ready = false;
    bool drawable = false;
    // The node's own mesh is known and holds no face.
    bool mesh_empty = false;
    bool externally_covered = false;
    bool has_external_coverage = false;
    float distance_to_view = 0.0f;
};

class GigaVoxelLFCCoverageAdapter {
public:
    virtual ~GigaVoxelLFCCoverageAdapter() = default;
    virtual const void * BindCoverageNode(GigaVoxelLFCNodeKey, bool) const { return nullptr; }
    virtual GigaVoxelLFCCoverageInput GetCoverageInput(
        GigaVoxelLFCNodeKey key, bool rt, const void * binding, bool binding_initialized = false) const = 0;
    virtual float GetCoverageDistance(GigaVoxelLFCNodeKey key, bool rt, const void * binding) const {
        return GetCoverageInput(key, rt, binding).distance_to_view;
    }
    virtual bool IsCoverageOccluded(GigaVoxelLFCNodeKey, bool) const { return false; }
    virtual void SetCoverageRequest(GigaVoxelLFCNodeKey key, bool rt, bool needed, float priority,
        const void * binding = nullptr, bool binding_initialized = false) = 0;
    virtual void OnCoverageCutChanged(GigaVoxelLFCNodeKey key, bool rt, bool cut) = 0;
    // The update ring reached a node that stayed cut. The visit doubles as the
    // node's maintenance slot, so that slot is bounded by the visit budget.
    virtual void OnCoverageVisited(GigaVoxelLFCNodeKey, bool) {}
    // A visit found the node empty: its mesh holds no face and every child its
    // mask lists is registered without content. Reported on every such visit.
    virtual void OnCoverageNodeEmpty(GigaVoxelLFCNodeKey, bool) {}
};

struct GigaVoxelLFCCoverageFrameStats {
    uint32_t cut_visits = 0;
    uint32_t merge_candidates = 0;
    uint32_t split_transactions = 0;
    uint32_t merge_transactions = 0;
    uint32_t forced_split_transactions = 0;
    uint32_t forced_merge_transactions = 0;
};

// A persistent published coverage cut. Cut nodes are published even without a
// current device payload; such nodes are holes until streaming catches up.
// Only cut nodes rotate through the update queue. Refined nodes are visited
// solely as merge candidates collected from their cut children.
class GigaVoxelLFCCoverage {
public:
    void Reset();
    void Remove(GigaVoxelLFCNodeKey key, bool rt, GigaVoxelLFCCoverageAdapter & adapter);
    // Publishes a node that gained content under a refined parent, which no
    // longer visits it. The node becomes a cut child of the parent, a hole
    // until its payload arrives. Nothing happens under a parent of any other
    // state.
    void Cover(GigaVoxelLFCNodeKey key, bool rt, GigaVoxelLFCCoverageAdapter & adapter);
    // The opposite: a cut node that lost its content leaves the cut under a
    // refined parent, which needs no leaf over an extent that shows nothing.
    void Uncover(GigaVoxelLFCNodeKey key, bool rt, GigaVoxelLFCCoverageAdapter & adapter);

    void Update(std::span<const GigaVoxelLFCNodeKey> roots,
        const std::array<float, kGigaVoxelLFCMaxLevel + 1> & split_distances,
        float hysteresis, uint32_t max_cut_visits, uint32_t forced_lod_gap,
        bool rt, GigaVoxelLFCCoverageAdapter & adapter);

    GigaVoxelLFCCoverageState GetState(GigaVoxelLFCNodeKey key) const;
    void ClearBinding(GigaVoxelLFCNodeKey key);
    bool IsCut(GigaVoxelLFCNodeKey key) const { return GetState(key) == GigaVoxelLFCCoverageState::kCut; }
    size_t GetCutSize() const { return cut_ids_.size(); }
    const std::array<uint32_t, kGigaVoxelLFCMaxLevel + 1> & GetCutByLevel() const { return cut_by_level_; }
    const GigaVoxelLFCCoverageFrameStats & GetFrameStats() const { return frame_stats_; }

    template<typename Fn>
    void ForEachCut(Fn && fn) const {
        for (const uint32_t id : cut_ids_) fn(nodes_[id].key);
    }

    template<typename Fn>
    void ForEachCutWithBinding(Fn && fn) const {
        for (const uint32_t id : cut_ids_) fn(nodes_[id].key, nodes_[id].binding);
    }

private:
    static constexpr uint32_t kInvalidNode = UINT32_MAX;

    struct Node {
        GigaVoxelLFCNodeKey key {};
        uint32_t parent = kInvalidNode;
        std::array<uint32_t, kGigaVoxelLFCChildCount> children {
            kInvalidNode, kInvalidNode, kInvalidNode, kInvalidNode,
            kInvalidNode, kInvalidNode, kInvalidNode, kInvalidNode
        };
        GigaVoxelLFCCoverageState state = GigaVoxelLFCCoverageState::kInactive;
        uint32_t cut_index = kInvalidNode;
        uint32_t merge_candidate_serial = 0;
        bool scheduled = false;
        bool children_requested = false;
        bool root = false;
        mutable const void * binding = nullptr;
        mutable bool binding_initialized = false;
        mutable uint32_t input_serial = 0;
        mutable GigaVoxelLFCCoverageInput input {};
        mutable std::array<uint32_t, 2> split_decision_serial {};
        mutable std::array<bool, 2> split_decision {};
        mutable uint32_t occlusion_serial = 0;
        mutable bool occluded = false;
    };

    uint32_t Find(GigaVoxelLFCNodeKey key) const;
    GigaVoxelLFCCoverageInput GetInput(uint32_t id, bool rt,
        const GigaVoxelLFCCoverageAdapter & adapter) const;
    bool IsOccluded(uint32_t id, bool rt, const GigaVoxelLFCCoverageAdapter & adapter) const;
    uint32_t EnsureNode(GigaVoxelLFCNodeKey key);
    uint32_t EnsureChild(uint32_t parent, uint32_t child_index);
    uint32_t EnsureParent(uint32_t child);
    void Schedule(uint32_t id);
    void SetCut(uint32_t id, bool rt, GigaVoxelLFCCoverageAdapter & adapter);
    void EraseCut(uint32_t id);
    void SetRefined(uint32_t id, bool rt, GigaVoxelLFCCoverageAdapter & adapter);
    void DeactivateSubtree(uint32_t id, bool rt, GigaVoxelLFCCoverageAdapter & adapter);
    // True when the parent's mask lists a child and every listed child is
    // registered without content of its own.
    bool ChildrenKnownEmpty(uint32_t id, const GigaVoxelLFCCoverageInput & parent, bool rt,
        const GigaVoxelLFCCoverageAdapter & adapter) const;
    void UpdateNode(uint32_t id, bool rt, GigaVoxelLFCCoverageAdapter & adapter);
    bool WantsSplit(uint32_t id, bool refined, bool rt,
        const GigaVoxelLFCCoverageAdapter & adapter,
        const GigaVoxelLFCCoverageInput * prepared = nullptr) const;
    uint8_t DesiredLevel(uint32_t id, bool rt, const GigaVoxelLFCCoverageAdapter & adapter);
    bool RequestChildren(uint32_t id, bool rt, bool needed, GigaVoxelLFCCoverageAdapter & adapter,
        uint32_t * required_count = nullptr);
    void Split(uint32_t id, bool rt, GigaVoxelLFCCoverageAdapter & adapter);
    void Merge(uint32_t id, bool rt, GigaVoxelLFCCoverageAdapter & adapter);
    bool CanPublish(uint32_t id, bool rt, const GigaVoxelLFCCoverageAdapter & adapter) const;
    float Priority(uint32_t id, bool rt, const GigaVoxelLFCCoverageAdapter & adapter) const;

    std::vector<Node> nodes_;
    std::unordered_map<GigaVoxelLFCNodeKey, uint32_t, GigaVoxelLFCNodeKeyHash> lookup_;
    std::vector<uint32_t> cut_ids_;
    std::deque<uint32_t> queue_;
    std::vector<uint32_t> merge_candidates_;
    std::array<uint32_t, kGigaVoxelLFCMaxLevel + 1> cut_by_level_ {};
    const std::array<float, kGigaVoxelLFCMaxLevel + 1> * split_distances_ = nullptr;
    uint32_t input_serial_ = 1;
    float hysteresis_ = 0.0f;
    uint32_t forced_lod_gap_ = 2;
    GigaVoxelLFCCoverageFrameStats frame_stats_ {};
};

MI_NAMESPACE_END

#endif // MI_GIGA_VOXEL_COVERAGE_H
