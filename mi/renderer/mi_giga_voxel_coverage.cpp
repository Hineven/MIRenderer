/*
 * Created: 2026/12/01
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <renderer/mi_giga_voxel_coverage.h>

#include <algorithm>

MI_NAMESPACE_BEGIN

void GigaVoxelLFCCoverage::Reset() {
    nodes_.clear();
    lookup_.clear();
    cut_ids_.clear();
    queue_.clear();
    merge_candidates_.clear();
    cut_by_level_.fill(0);
    input_serial_ = 1;
    frame_stats_ = {};
}

uint32_t GigaVoxelLFCCoverage::Find(GigaVoxelLFCNodeKey key) const {
    const auto it = lookup_.find(key);
    return it == lookup_.end() ? kInvalidNode : it->second;
}

GigaVoxelLFCCoverageInput GigaVoxelLFCCoverage::GetInput(
    uint32_t id, bool rt, const GigaVoxelLFCCoverageAdapter & adapter) const {
    const auto & node = nodes_[id];
    if (node.input_serial == input_serial_) return node.input;
    if (!node.binding_initialized) {
        node.binding = adapter.BindCoverageNode(node.key, rt);
        node.binding_initialized = true;
    }
    node.input = adapter.GetCoverageInput(node.key, rt, node.binding, node.binding_initialized);
    node.input_serial = input_serial_;
    return node.input;
}

bool GigaVoxelLFCCoverage::IsOccluded(
    uint32_t id, bool rt, const GigaVoxelLFCCoverageAdapter & adapter) const {
    const auto & node = nodes_[id];
    if (node.occlusion_serial == input_serial_) return node.occluded;
    node.occluded = adapter.IsCoverageOccluded(node.key, rt);
    node.occlusion_serial = input_serial_;
    return node.occluded;
}

void GigaVoxelLFCCoverage::ClearBinding(GigaVoxelLFCNodeKey key) {
    if (const uint32_t id = Find(key); id != kInvalidNode) {
        nodes_[id].binding = nullptr;
        nodes_[id].binding_initialized = false;
        nodes_[id].input_serial = 0;
    }
}

uint32_t GigaVoxelLFCCoverage::EnsureNode(GigaVoxelLFCNodeKey key) {
    if (const uint32_t existing = Find(key); existing != kInvalidNode) return existing;
    const uint32_t id = static_cast<uint32_t>(nodes_.size());
    auto & node = nodes_.emplace_back();
    node.key = key;
    lookup_.emplace(key, id);
    return id;
}

uint32_t GigaVoxelLFCCoverage::EnsureChild(uint32_t parent, uint32_t child_index) {
    if (nodes_[parent].children[child_index] != kInvalidNode) return nodes_[parent].children[child_index];
    const auto child_key = GetGigaVoxelLFCChildKey(nodes_[parent].key, child_index);
    const uint32_t child = EnsureNode(child_key);
    nodes_[child].parent = parent;
    nodes_[parent].children[child_index] = child;
    return child;
}

uint32_t GigaVoxelLFCCoverage::EnsureParent(uint32_t child) {
    if (nodes_[child].parent != kInvalidNode) return nodes_[child].parent;
    const auto child_key = nodes_[child].key;
    if (child_key.level >= kGigaVoxelLFCMaxLevel) return kInvalidNode;
    const auto parent_key = GetGigaVoxelLFCParentKey(child_key);
    const uint32_t parent = EnsureNode(parent_key);
    nodes_[child].parent = parent;
    const uint32_t child_index = GetGigaVoxelLFCChildIndex(parent_key, child_key);
    nodes_[parent].children[child_index] = child;
    return parent;
}

void GigaVoxelLFCCoverage::Remove(
    GigaVoxelLFCNodeKey key, bool rt, GigaVoxelLFCCoverageAdapter & adapter) {
    const uint32_t id = Find(key);
    if (id == kInvalidNode) return;
    nodes_[id].root = false;
    if (nodes_[id].state == GigaVoxelLFCCoverageState::kInactive) return;
    const uint32_t parent = nodes_[id].parent;
    DeactivateSubtree(id, rt, adapter);
    if (parent != kInvalidNode && nodes_[parent].state == GigaVoxelLFCCoverageState::kRefined) {
        SetCut(parent, rt, adapter);
    }
}

void GigaVoxelLFCCoverage::Schedule(uint32_t id) {
    auto & node = nodes_[id];
    if (node.state != GigaVoxelLFCCoverageState::kCut || node.scheduled) return;
    node.scheduled = true;
    queue_.push_back(id);
}

void GigaVoxelLFCCoverage::Cover(
    GigaVoxelLFCNodeKey key, bool rt, GigaVoxelLFCCoverageAdapter & adapter) {
    if (key.level >= kGigaVoxelLFCMaxLevel) return;
    const GigaVoxelLFCNodeKey parent_key = GetGigaVoxelLFCParentKey(key);
    const uint32_t parent = Find(parent_key);
    // Only a refined parent left the child to itself. A cut parent visits
    // its children's requests, and an inactive parent covers the extent.
    if (parent == kInvalidNode || nodes_[parent].state != GigaVoxelLFCCoverageState::kRefined) return;
    const uint32_t id = EnsureChild(parent, GetGigaVoxelLFCChildIndex(parent_key, key));
    if (nodes_[id].state != GigaVoxelLFCCoverageState::kInactive) return;
    // The child's request now hangs from the parent, like those of a split.
    nodes_[parent].children_requested = true;
    SetCut(id, rt, adapter);
}

void GigaVoxelLFCCoverage::Uncover(
    GigaVoxelLFCNodeKey key, bool rt, GigaVoxelLFCCoverageAdapter & adapter) {
    const uint32_t id = Find(key);
    if (id == kInvalidNode || nodes_[id].state != GigaVoxelLFCCoverageState::kCut) return;
    // A refined parent does not cover the extent itself and needs no leaf
    // there: the node has nothing to show. A root covers its extent.
    const uint32_t parent = nodes_[id].parent;
    if (parent == kInvalidNode || nodes_[parent].state != GigaVoxelLFCCoverageState::kRefined) return;
    DeactivateSubtree(id, rt, adapter);
}

void GigaVoxelLFCCoverage::SetCut(uint32_t id, bool rt, GigaVoxelLFCCoverageAdapter & adapter) {
    auto & node = nodes_[id];
    if (node.state == GigaVoxelLFCCoverageState::kCut) {
        Schedule(id);
        return;
    }
    node.state = GigaVoxelLFCCoverageState::kCut;
    node.cut_index = static_cast<uint32_t>(cut_ids_.size());
    cut_ids_.push_back(id);
    ++cut_by_level_[node.key.level];
    adapter.OnCoverageCutChanged(node.key, rt, true);
    const float priority = Priority(id, rt, adapter);
    adapter.SetCoverageRequest(node.key, rt, true, priority, node.binding, node.binding_initialized);
    Schedule(id);
}

void GigaVoxelLFCCoverage::EraseCut(uint32_t id) {
    auto & node = nodes_[id];
    mi_assert(node.cut_index < cut_ids_.size() && cut_ids_[node.cut_index] == id,
        "LFC cut index is inconsistent.");
    const uint32_t moved = cut_ids_.back();
    cut_ids_[node.cut_index] = moved;
    nodes_[moved].cut_index = node.cut_index;
    cut_ids_.pop_back();
    node.cut_index = kInvalidNode;
}

void GigaVoxelLFCCoverage::SetRefined(uint32_t id, bool rt, GigaVoxelLFCCoverageAdapter & adapter) {
    auto & node = nodes_[id];
    if (node.state != GigaVoxelLFCCoverageState::kCut) return;
    node.state = GigaVoxelLFCCoverageState::kRefined;
    EraseCut(id);
    mi_assert(cut_by_level_[node.key.level] > 0, "LFC cut level count underflow.");
    --cut_by_level_[node.key.level];
    adapter.OnCoverageCutChanged(node.key, rt, false);
    adapter.SetCoverageRequest(node.key, rt, false, 0.0f, node.binding, node.binding_initialized);
}

void GigaVoxelLFCCoverage::DeactivateSubtree(
    uint32_t id, bool rt, GigaVoxelLFCCoverageAdapter & adapter) {
    auto & node = nodes_[id];
    if (node.state == GigaVoxelLFCCoverageState::kCut) {
        node.state = GigaVoxelLFCCoverageState::kInactive;
        EraseCut(id);
        mi_assert(cut_by_level_[node.key.level] > 0, "LFC cut level count underflow.");
        --cut_by_level_[node.key.level];
        adapter.OnCoverageCutChanged(node.key, rt, false);
        adapter.SetCoverageRequest(node.key, rt, false, 0.0f, node.binding, node.binding_initialized);
    } else {
        node.state = GigaVoxelLFCCoverageState::kInactive;
    }
    if (node.children_requested) {
        RequestChildren(id, rt, false, adapter);
    }
    for (const uint32_t child : node.children) {
        if (child != kInvalidNode) DeactivateSubtree(child, rt, adapter);
    }
}

float GigaVoxelLFCCoverage::Priority(
    uint32_t id, bool rt, const GigaVoxelLFCCoverageAdapter & adapter) const {
    const auto input = GetInput(id, rt, adapter);
    return 1.0f / (1.0f + std::max(0.0f, input.distance_to_view));
}

bool GigaVoxelLFCCoverage::WantsSplit(
    uint32_t id, bool refined, bool rt, const GigaVoxelLFCCoverageAdapter & adapter,
    const GigaVoxelLFCCoverageInput * prepared) const {
    auto & node = nodes_[id];
    const uint32_t decision_slot = refined ? 1 : 0;
    if (node.split_decision_serial[decision_slot] == input_serial_) {
        return node.split_decision[decision_slot];
    }
    bool result = false;
    const auto & key = node.key;
    if (key.level != 0) {
        const auto input = prepared ? *prepared : GetInput(id, rt, adapter);
        if (!input.externally_covered && input.non_empty) {
            if (input.has_external_coverage) {
                result = true;
            } else if (input.child_mask != 0) {
                const float threshold = (*split_distances_)[key.level]
                    + (refined ? hysteresis_ : -hysteresis_);
                result = threshold > 0.0f && input.distance_to_view < threshold
                    && !IsOccluded(id, rt, adapter);
            }
        }
    }
    node.split_decision_serial[decision_slot] = input_serial_;
    node.split_decision[decision_slot] = result;
    return result;
}

uint8_t GigaVoxelLFCCoverage::DesiredLevel(
    uint32_t id, bool rt, const GigaVoxelLFCCoverageAdapter & adapter) {
    const auto start_key = nodes_[id].key;
    const auto start_input = GetInput(id, rt, adapter);
    if (start_input.externally_covered || !start_input.non_empty) return start_key.level;
    if (start_input.has_external_coverage) return 0;

    if (WantsSplit(id, false, rt, adapter, &start_input)) {
        uint8_t level = start_key.level;
        auto key = start_key;
        while (level > 0) {
            const float threshold = (*split_distances_)[level] - hysteresis_;
            const float distance = key == start_key ? start_input.distance_to_view
                : adapter.GetCoverageDistance(key, rt, nullptr);
            if (threshold <= 0.0f || distance >= threshold) break;
            --level;
            key = GetGigaVoxelLFCChildKey(key, 0);
        }
        return level;
    }

    uint32_t current = id;
    uint8_t desired = start_key.level;
    while (nodes_[current].key.level < kGigaVoxelLFCMaxLevel) {
        if (nodes_[current].root) return desired;
        current = EnsureParent(current);
        if (current == kInvalidNode || !GetInput(current, rt, adapter).registered) return desired;
        if (WantsSplit(current, true, rt, adapter)) return desired;
        desired = nodes_[current].key.level;
    }
    return desired;
}

namespace {

// An unregistered parent carries no topology; every geometric child may hold
// content. A registered child whose payload says it has nothing to show is
// satisfied without entering the cut, whatever the parent's topology says,
// unless an exact payload covers it and needs the leaf published. It re-enters
// through Cover when content appears.
bool ChildRequired(const GigaVoxelLFCCoverageInput & parent, const GigaVoxelLFCCoverageInput & child,
    uint32_t child_index) {
    if (!parent.registered) return true;
    if (child.registered && !child.non_empty) return child.externally_covered;
    return (parent.child_mask & (1u << child_index)) != 0;
}

} // namespace

bool GigaVoxelLFCCoverage::RequestChildren(
    uint32_t id, bool rt, bool needed, GigaVoxelLFCCoverageAdapter & adapter, uint32_t * required_count) {
    auto & node = nodes_[id];
    if (needed) {
        const auto node_key = nodes_[id].key;
        const auto parent_input = GetInput(id, rt, adapter);
        bool ready = true;
        uint32_t required_children = 0;
        ForEachGigaVoxelLFCChild(node_key.level, [&](uint32_t child_index) {
            const auto child_key = GetGigaVoxelLFCChildKey(node_key, child_index);
            uint32_t child = nodes_[id].children[child_index];
            const auto input = child != kInvalidNode ? GetInput(child, rt, adapter)
                : adapter.GetCoverageInput(child_key, rt, adapter.BindCoverageNode(child_key, rt), true);
            if (!ChildRequired(parent_input, input, child_index)) {
                // A child the parent's topology leaves out, or one that lost
                // its content, is not asked for any more.
                if (child != kInvalidNode) {
                    adapter.SetCoverageRequest(child_key, rt, false, 0.0f,
                        nodes_[child].binding, nodes_[child].binding_initialized);
                }
                return;
            }
            ++required_children;
            if (child == kInvalidNode) child = EnsureChild(id, child_index);
            adapter.SetCoverageRequest(child_key, rt, true,
                1.0f / (1.0f + std::max(0.0f, input.distance_to_view)),
                nodes_[child].binding, nodes_[child].binding_initialized);
            ready &= !input.non_empty || input.externally_covered || input.ready;
        });
        nodes_[id].children_requested = true;
        if (required_count) *required_count = required_children;
        return ready;
    }
    if (!node.children_requested) return true;
    for (const uint32_t child : node.children) {
        if (child == kInvalidNode || nodes_[child].state == GigaVoxelLFCCoverageState::kCut) continue;
        adapter.SetCoverageRequest(nodes_[child].key, rt, false, 0.0f,
            nodes_[child].binding, nodes_[child].binding_initialized);
    }
    node.children_requested = false;
    return true;
}

bool GigaVoxelLFCCoverage::CanPublish(
    uint32_t id, bool rt, const GigaVoxelLFCCoverageAdapter & adapter) const {
    const auto input = GetInput(id, rt, adapter);
    return !input.non_empty || input.externally_covered || input.ready;
}

void GigaVoxelLFCCoverage::Split(uint32_t id, bool rt, GigaVoxelLFCCoverageAdapter & adapter) {
    const auto key = nodes_[id].key;
    const auto parent_input = GetInput(id, rt, adapter);
    SetRefined(id, rt, adapter);
    ForEachGigaVoxelLFCChild(key.level, [&](uint32_t child_index) {
        const auto child_key = GetGigaVoxelLFCChildKey(key, child_index);
        const uint32_t existing = nodes_[id].children[child_index];
        const auto input = existing != kInvalidNode ? GetInput(existing, rt, adapter)
            : adapter.GetCoverageInput(child_key, rt, adapter.BindCoverageNode(child_key, rt), true);
        if (!ChildRequired(parent_input, input, child_index)) {
            if (existing != kInvalidNode) DeactivateSubtree(existing, rt, adapter);
            return;
        }
        const uint32_t child = existing != kInvalidNode ? existing : EnsureChild(id, child_index);
        SetCut(child, rt, adapter);
    });
    nodes_[id].children_requested = false;
    ++frame_stats_.split_transactions;
}

void GigaVoxelLFCCoverage::Merge(uint32_t id, bool rt, GigaVoxelLFCCoverageAdapter & adapter) {
    for (const uint32_t child : nodes_[id].children) {
        if (child != kInvalidNode) DeactivateSubtree(child, rt, adapter);
    }
    SetCut(id, rt, adapter);
    ++frame_stats_.merge_transactions;
}

bool GigaVoxelLFCCoverage::ChildrenKnownEmpty(
    uint32_t id, const GigaVoxelLFCCoverageInput & parent, bool rt,
    const GigaVoxelLFCCoverageAdapter & adapter) const {
    bool listed = false;
    bool all_empty = true;
    ForEachGigaVoxelLFCChild(nodes_[id].key.level, [&](uint32_t child_index) {
        if ((parent.child_mask & (1u << child_index)) == 0) return;
        const auto child_key = GetGigaVoxelLFCChildKey(nodes_[id].key, child_index);
        const uint32_t child = nodes_[id].children[child_index];
        const auto input = child != kInvalidNode ? GetInput(child, rt, adapter)
            : adapter.GetCoverageInput(child_key, rt, adapter.BindCoverageNode(child_key, rt), true);
        // An exact payload over a child covers part of the extent.
        if (!input.registered || input.non_empty || input.externally_covered) {
            all_empty = false;
            return;
        }
        listed = true;
    });
    return listed && all_empty;
}

void GigaVoxelLFCCoverage::UpdateNode(
    uint32_t id, bool rt, GigaVoxelLFCCoverageAdapter & adapter) {
    ++frame_stats_.cut_visits;
    const auto key = nodes_[id].key;
    const auto input = GetInput(id, rt, adapter);
    adapter.SetCoverageRequest(key, rt, true,
        1.0f / (1.0f + std::max(0.0f, input.distance_to_view)),
        nodes_[id].binding, nodes_[id].binding_initialized);
    if (WantsSplit(id, false, rt, adapter, &input)) {
        uint32_t required_children = 0;
        const bool children_ready = RequestChildren(id, rt, true, adapter, &required_children);
        uint8_t desired = key.level;
        if (key.level > forced_lod_gap_) desired = DesiredLevel(id, rt, adapter);
        const bool forced = uint32_t(key.level) > uint32_t(desired) + forced_lod_gap_;
        if (required_children != 0 && (forced || children_ready)) {
            Split(id, rt, adapter);
            frame_stats_.forced_split_transactions += forced;
        } else if (required_children == 0 && input.mesh_empty && !input.externally_covered
                   && ChildrenKnownEmpty(id, input, rt, adapter)) {
            // The topology still lists children, but the node has no face and
            // none of them has content: nothing shows at or below it. It
            // leaves the cut under its refined parent, like a node that
            // registered empty, and joins again when content appears.
            adapter.OnCoverageNodeEmpty(key, rt);
            Uncover(key, rt, adapter);
        }
        return;
    }
    RequestChildren(id, rt, false, adapter);
    if (nodes_[id].root) return;
    const uint32_t parent = EnsureParent(id);
    if (parent != kInvalidNode && !WantsSplit(parent, true, rt, adapter)) {
        auto & parent_node = nodes_[parent];
        if (parent_node.merge_candidate_serial != input_serial_) {
            parent_node.merge_candidate_serial = input_serial_;
            merge_candidates_.push_back(parent);
        }
    }
}

void GigaVoxelLFCCoverage::Update(std::span<const GigaVoxelLFCNodeKey> roots,
    const std::array<float, kGigaVoxelLFCMaxLevel + 1> & split_distances,
    float hysteresis, uint32_t max_cut_visits, uint32_t forced_lod_gap,
    bool rt, GigaVoxelLFCCoverageAdapter & adapter) {
    split_distances_ = &split_distances;
    if (++input_serial_ == 0) ++input_serial_;
    hysteresis_ = hysteresis;
    forced_lod_gap_ = forced_lod_gap;
    frame_stats_ = {};
    merge_candidates_.clear();
    for (const auto key : roots) {
        const uint32_t id = EnsureNode(key);
        nodes_[id].root = true;
        if (nodes_[id].state == GigaVoxelLFCCoverageState::kInactive) {
            // Root activation goes through the same transition path as split/merge.
            SetCut(id, rt, adapter);
        } else {
            Schedule(id);
        }
    }

    // Entries appended by requeueing, splits and merges belong to later frames.
    // A frame visits each entry that was queued at its start at most once.
    const size_t entries = std::min<size_t>(max_cut_visits, queue_.size());
    for (size_t visits = 0; visits < entries; ++visits) {
        const uint32_t id = queue_.front();
        queue_.pop_front();
        nodes_[id].scheduled = false;
        if (nodes_[id].state != GigaVoxelLFCCoverageState::kCut) continue;
        UpdateNode(id, rt, adapter);
        if (nodes_[id].state == GigaVoxelLFCCoverageState::kCut) {
            adapter.OnCoverageVisited(nodes_[id].key, rt);
            Schedule(id);
        }
    }

    frame_stats_.merge_candidates = static_cast<uint32_t>(merge_candidates_.size());
    for (const uint32_t id : merge_candidates_) {
        if (nodes_[id].state != GigaVoxelLFCCoverageState::kRefined
            || WantsSplit(id, true, rt, adapter)) continue;
        bool forced = false;
        for (const uint32_t child : nodes_[id].children) {
            if (child == kInvalidNode || nodes_[child].state != GigaVoxelLFCCoverageState::kCut) continue;
            const uint8_t desired = DesiredLevel(child, rt, adapter);
            forced |= uint32_t(desired) > uint32_t(nodes_[child].key.level) + forced_lod_gap_;
        }
        if (!forced && !CanPublish(id, rt, adapter)) continue;
        Merge(id, rt, adapter);
        frame_stats_.forced_merge_transactions += forced;
    }
}

GigaVoxelLFCCoverageState GigaVoxelLFCCoverage::GetState(GigaVoxelLFCNodeKey key) const {
    const uint32_t id = Find(key);
    return id == kInvalidNode ? GigaVoxelLFCCoverageState::kInactive : nodes_[id].state;
}

MI_NAMESPACE_END
