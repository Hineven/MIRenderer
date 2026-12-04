/*
 * Created: 2026/11/23
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <renderer/mi_giga_voxel_lod.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <functional>
#include <limits>
#include <unordered_set>

MI_NAMESPACE_BEGIN

namespace {

int32_t FloorDiv(int32_t value, int32_t divisor) {
    const int32_t quotient = value / divisor;
    const int32_t remainder = value % divisor;
    return quotient - (remainder < 0 ? 1 : 0);
}

bool KeyLess(const GigaVoxelLFCNodeKey & a, const GigaVoxelLFCNodeKey & b) {
    if (a.level != b.level) return a.level > b.level;
    if (a.base_leaf_coord.y != b.base_leaf_coord.y) return a.base_leaf_coord.y < b.base_leaf_coord.y;
    if (a.base_leaf_coord.z != b.base_leaf_coord.z) return a.base_leaf_coord.z < b.base_leaf_coord.z;
    return a.base_leaf_coord.x < b.base_leaf_coord.x;
}

float DistanceToAABB(const AABB & box, const glm::dvec3 & point) {
    const glm::dvec3 delta = glm::max(glm::max(glm::dvec3(box.min) - point,
        point - glm::dvec3(box.max)), glm::dvec3(0.0));
    return static_cast<float>(glm::length(delta));
}

double DistanceSquaredToAABB(const AABB & box, const glm::dvec3 & point) {
    const glm::dvec3 delta = glm::max(glm::max(glm::dvec3(box.min) - point,
        point - glm::dvec3(box.max)), glm::dvec3(0.0));
    return glm::dot(delta, delta);
}

GigaVoxelLFCView PrepareViewForResolve(GigaVoxelLFCView view) {
    view.frustum_basis_valid = false;
    if (glm::dot(view.forward, view.forward) < 1e-8f) return view;
    view.frustum_forward = glm::normalize(view.forward);
    view.frustum_right = glm::cross(view.frustum_forward, view.up);
    if (glm::dot(view.frustum_right, view.frustum_right) < 1e-8f) {
        view.frustum_right = glm::cross(view.frustum_forward, glm::vec3(0.0f, 0.0f, 1.0f));
    }
    view.frustum_right = glm::normalize(view.frustum_right);
    view.frustum_up = glm::normalize(glm::cross(view.frustum_right, view.frustum_forward));
    view.frustum_basis_valid = true;
    return view;
}

bool IsAABBVisible(const AABB & box, const GigaVoxelLFCView & view) {
    if (!view.enable_frustum || !view.frustum_basis_valid) return true;
    const glm::vec3 & forward = view.frustum_forward;
    const glm::vec3 & right = view.frustum_right;
    const glm::vec3 & up = view.frustum_up;

    const glm::vec3 center = glm::vec3(
        (glm::dvec3(box.min) + glm::dvec3(box.max)) * 0.5 - view.position);
    const glm::vec3 extent = (box.max - box.min) * 0.5f;
    const auto projected_radius = [&](const glm::vec3 & axis) {
        return extent.x * glm::abs(axis.x) + extent.y * glm::abs(axis.y) + extent.z * glm::abs(axis.z);
    };
    const float depth = glm::dot(center, forward);
    const float depth_radius = projected_radius(forward);
    if (depth + depth_radius < view.near_plane || depth - depth_radius > view.far_plane) return false;

    const float x = glm::dot(center, right);
    const float x_radius = projected_radius(right);
    const float y = glm::dot(center, up);
    const float y_radius = projected_radius(up);
    const float tan_x = view.tan_half_fov_y * view.aspect_ratio;
    const float depth_for_x = depth * tan_x;
    const float depth_x_radius = depth_radius * glm::abs(tan_x);
    if (x + x_radius < -depth_for_x - depth_x_radius || x - x_radius > depth_for_x + depth_x_radius) return false;
    const float depth_for_y = depth * view.tan_half_fov_y;
    const float depth_y_radius = depth_radius * glm::abs(view.tan_half_fov_y);
    if (y + y_radius < -depth_for_y - depth_y_radius || y - y_radius > depth_for_y + depth_y_radius) return false;
    return true;
}

} // namespace

size_t GigaVoxelLFCNodeKeyHash::operator () (const GigaVoxelLFCNodeKey & key) const {
    size_t hash = std::hash<int32_t> {}(key.base_leaf_coord.x);
    const auto combine = [&hash](size_t value) {
        hash ^= value + static_cast<size_t>(0x9E3779B9u) + (hash << 6) + (hash >> 2);
    };
    combine(std::hash<int32_t> {}(key.base_leaf_coord.y));
    combine(std::hash<int32_t> {}(key.base_leaf_coord.z));
    combine(std::hash<uint8_t> {}(key.level));
    return hash;
}

uint32_t GetGigaVoxelLFCLevelScale(uint8_t level) {
    mi_check(level <= kGigaVoxelLFCMaxLevel, "GigaVoxel LFC level exceeds the supported range.");
    return 1u << level;
}

glm::vec3 GetGigaVoxelLFCNodeExtent(uint8_t level) {
    const uint32_t horizontal_scale = GetGigaVoxelLFCLevelScale(level);
    const uint32_t vertical_scale = GetGigaVoxelLFCLevelScale(
        std::min(level, kGigaVoxelLFCFullHeightLevel));
    return {
        kGigaVoxelChunkSizeX * horizontal_scale,
        kGigaVoxelChunkSizeY * vertical_scale,
        kGigaVoxelChunkSizeZ * horizontal_scale
    };
}

AABB GetGigaVoxelLFCNodeLocalAABB(GigaVoxelLFCNodeKey key) {
    const glm::vec3 origin = GigaVoxelChunkWorldOrigin(key.base_leaf_coord);
    return {origin, origin + GetGigaVoxelLFCNodeExtent(key.level)};
}

GigaVoxelLFCNodeKey GetGigaVoxelLFCParentKey(GigaVoxelLFCNodeKey child) {
    mi_check(child.level < kGigaVoxelLFCMaxLevel, "GigaVoxel LFC root has no representable parent.");
    const int32_t child_scale = static_cast<int32_t>(GetGigaVoxelLFCLevelScale(child.level));
    const int32_t parent_span = child_scale * 2;
    GigaVoxelLFCNodeKey parent {child.base_leaf_coord, static_cast<uint8_t>(child.level + 1)};
    parent.base_leaf_coord.x = FloorDiv(parent.base_leaf_coord.x, parent_span) * parent_span;
    parent.base_leaf_coord.z = FloorDiv(parent.base_leaf_coord.z, parent_span) * parent_span;
    if (parent.level < kGigaVoxelLFCFullHeightLevel) {
        parent.base_leaf_coord.y = FloorDiv(parent.base_leaf_coord.y, parent_span) * parent_span;
    } else {
        parent.base_leaf_coord.y = 0;
    }
    return parent;
}

GigaVoxelLFCNodeKey GetGigaVoxelLFCChildKey(GigaVoxelLFCNodeKey parent, uint32_t child_index) {
    mi_check(parent.level > 0 && child_index < kGigaVoxelLFCChildCount, "Invalid GigaVoxel LFC child.");
    const uint8_t child_level = static_cast<uint8_t>(parent.level - 1);
    const int32_t child_scale = static_cast<int32_t>(GetGigaVoxelLFCLevelScale(child_level));
    GigaVoxelLFCNodeKey child {parent.base_leaf_coord, child_level};
    child.base_leaf_coord.x += static_cast<int32_t>(child_index & 1u) * child_scale;
    if (parent.level <= kGigaVoxelLFCFullHeightLevel) {
        child.base_leaf_coord.y += static_cast<int32_t>((child_index >> 1) & 1u) * child_scale;
    } else {
        child.base_leaf_coord.y = 0;
    }
    child.base_leaf_coord.z += static_cast<int32_t>((child_index >> 2) & 1u) * child_scale;
    return child;
}

uint32_t GetGigaVoxelLFCChildIndex(GigaVoxelLFCNodeKey parent, GigaVoxelLFCNodeKey child) {
    mi_check(parent.level > 0 && child.level + 1 == parent.level, "LFC nodes are not immediate relatives.");
    const int32_t scale = static_cast<int32_t>(GetGigaVoxelLFCLevelScale(child.level));
    const uint32_t x = static_cast<uint32_t>((child.base_leaf_coord.x - parent.base_leaf_coord.x) / scale);
    const uint32_t y = parent.level <= kGigaVoxelLFCFullHeightLevel
        ? static_cast<uint32_t>((child.base_leaf_coord.y - parent.base_leaf_coord.y) / scale) : 0;
    const uint32_t z = static_cast<uint32_t>((child.base_leaf_coord.z - parent.base_leaf_coord.z) / scale);
    mi_check(x < 2 && y < 2 && z < 2, "LFC child lies outside its parent.");
    return x | (y << 1) | (z << 2);
}

uint32_t GetGigaVoxelLFCFullChildMask(uint8_t level) {
    if (level == 0) return kGigaVoxelLFCEmptyChildMask;
    if (level <= kGigaVoxelLFCFullHeightLevel) return kGigaVoxelLFCAllChildrenMask;
    return kGigaVoxelLFCHorizontalChildMask;
}

namespace {

    FORCEINLINE bool SameBounds(const AABB & a, const AABB & b) {
        return a.min == b.min && a.max == b.max;
    }

    FORCEINLINE bool Encloses(const AABB & outer, const AABB & inner) {
        return glm::all(glm::greaterThanEqual(inner.min, outer.min))
            && glm::all(glm::lessThanEqual(inner.max, outer.max));
    }

} // namespace

void GigaVoxelLFCBoundsTree::Insert(GigaVoxelLFCNodeKey key) {
    const AABB added = GetGigaVoxelLFCNodeLocalAABB(key);
    ++member_count_;
    // The first pass inserts the member itself. The later ones aggregate it.
    for (bool member = true;; member = false) {
        const auto [entry, created] = entries_.try_emplace(key);
        if (created) {
            if (key.level == kGigaVoxelLFCMaxLevel) roots_.push_back(key);
        } else if (!member && Encloses(entry->second.bounds, added)) {
            // An existing entry has its ancestors, and they enclose it in turn.
            break;
        }
        entry->second.members += member;
        entry->second.bounds.Encapsulate(added);
        if (key.level >= kGigaVoxelLFCMaxLevel) break;
        key = GetGigaVoxelLFCParentKey(key);
    }
}

void GigaVoxelLFCBoundsTree::Remove(GigaVoxelLFCNodeKey key) {
    auto entry = entries_.find(key);
    mi_check(entry != entries_.end() && entry->second.members > 0,
        "LFC bounds tree removes an absent member.");
    if (entry == entries_.end() || entry->second.members == 0) return;
    --member_count_;
    // The other members of the key keep its bounds, so no ancestor changes.
    if (--entry->second.members > 0) return;
    for (;;) {
        AABB bounds = entry->second.members > 0 ? GetGigaVoxelLFCNodeLocalAABB(key) : AABB::Empty();
        ForEachGigaVoxelLFCChild(key.level, [&](uint32_t index) {
            const auto child = entries_.find(GetGigaVoxelLFCChildKey(key, index));
            if (child != entries_.end()) bounds.Encapsulate(child->second.bounds);
        });
        const bool same = SameBounds(bounds, entry->second.bounds);
        if (bounds.IsValid()) {
            entry->second.bounds = bounds;
        } else {
            if (key.level == kGigaVoxelLFCMaxLevel) std::erase(roots_, key);
            entries_.erase(entry);
        }
        if (same || key.level >= kGigaVoxelLFCMaxLevel) break;
        key = GetGigaVoxelLFCParentKey(key);
        entry = entries_.find(key);
        mi_check(entry != entries_.end(), "LFC bounds tree entry has no parent entry.");
        if (entry == entries_.end()) break;
    }
}

void GigaVoxelLFCBoundsTree::Clear() {
    entries_.clear();
    roots_.clear();
    member_count_ = 0;
}

AABB GigaVoxelLFCBoundsTree::GetBounds() const {
    AABB bounds = AABB::Empty();
    for (const auto root : roots_) bounds.Encapsulate(entries_.at(root).bounds);
    return bounds;
}

bool IsGigaVoxelLFCAABBFullyOccluded(
    const WorldAABB & world_aabb, const GigaVoxelLFCDepthBoundsView & depth) {
    if (!world_aabb.IsValid() || depth.dimensions.x == 0 || depth.dimensions.y == 0
        || depth.pyramid.empty()) return false;
    const size_t base_texel_count = static_cast<size_t>(depth.dimensions.x) * depth.dimensions.y;
    if (depth.pyramid[0].size() != base_texel_count) return false;

    glm::dvec2 ndc_min {std::numeric_limits<double>::infinity()};
    glm::dvec2 ndc_max {-std::numeric_limits<double>::infinity()};
    double nearest_z = -std::numeric_limits<double>::infinity();
    for (uint32_t corner = 0; corner < 8; ++corner) {
        const glm::dvec3 point {
            (corner & 1u) ? static_cast<double>(world_aabb.max.x) : static_cast<double>(world_aabb.min.x),
            (corner & 2u) ? static_cast<double>(world_aabb.max.y) : static_cast<double>(world_aabb.min.y),
            (corner & 4u) ? static_cast<double>(world_aabb.max.z) : static_cast<double>(world_aabb.min.z)
        };
        const glm::dvec4 clip = depth.world_to_ndc_reversed_z * glm::dvec4(point, 1.0);
        if (!std::isfinite(clip.x) || !std::isfinite(clip.y) || !std::isfinite(clip.z)
            || !std::isfinite(clip.w) || clip.w <= 0.0) return false;
        const glm::dvec3 ndc = glm::dvec3(clip) / clip.w;
        if (!std::isfinite(ndc.x) || !std::isfinite(ndc.y) || !std::isfinite(ndc.z)
            || ndc.x < -1.0 || ndc.x > 1.0 || ndc.y < -1.0 || ndc.y > 1.0
            || ndc.z < 0.0 || ndc.z > 1.0) return false;
        ndc_min = glm::min(ndc_min, glm::dvec2(ndc));
        ndc_max = glm::max(ndc_max, glm::dvec2(ndc));
        nearest_z = std::max(nearest_z, ndc.z);
    }

    const glm::dvec2 pixel_min {
        (ndc_min.x * 0.5 + 0.5) * static_cast<double>(depth.dimensions.x),
        (0.5 - ndc_max.y * 0.5) * static_cast<double>(depth.dimensions.y)
    };
    const glm::dvec2 pixel_max {
        (ndc_max.x * 0.5 + 0.5) * static_cast<double>(depth.dimensions.x),
        (0.5 - ndc_min.y * 0.5) * static_cast<double>(depth.dimensions.y)
    };
    if (pixel_max.x - pixel_min.x < 2.0 || pixel_max.y - pixel_min.y < 2.0) return false;

    int32_t x_begin = std::max(0, static_cast<int32_t>(std::floor(pixel_min.x)) - 1);
    int32_t y_begin = std::max(0, static_cast<int32_t>(std::floor(pixel_min.y)) - 1);
    int32_t x_end = std::min(static_cast<int32_t>(depth.dimensions.x),
        static_cast<int32_t>(std::ceil(pixel_max.x)) + 1);
    int32_t y_end = std::min(static_cast<int32_t>(depth.dimensions.y),
        static_cast<int32_t>(std::ceil(pixel_max.y)) + 1);
    if (x_begin >= x_end || y_begin >= y_end) return false;

    uint32_t level = 0;
    glm::uvec2 dimensions = depth.dimensions;
    while (level + 1 < depth.pyramid.size() && (x_end - x_begin > 2 || y_end - y_begin > 2)) {
        x_begin /= 2;
        y_begin /= 2;
        x_end = (x_end + 1) / 2;
        y_end = (y_end + 1) / 2;
        dimensions = glm::uvec2((dimensions.x + 1) / 2, (dimensions.y + 1) / 2);
        ++level;
    }
    const auto & texels = depth.pyramid[level];
    if (texels.size() != static_cast<size_t>(dimensions.x) * dimensions.y) return false;

    float region_low_z = 1.0f;
    for (int32_t y = y_begin; y < y_end; ++y) {
        for (int32_t x = x_begin; x < x_end; ++x) {
            const glm::vec2 bounds = texels[static_cast<size_t>(y) * dimensions.x + x];
            if (!std::isfinite(bounds.x) || !std::isfinite(bounds.y) || bounds.y <= 0.0f) return false;
            region_low_z = std::min(region_low_z, bounds.y);
        }
    }
    return nearest_z < region_low_z;
}

// =============================================================================
// Resolver workspace
// =============================================================================

void GigaVoxelLFCResolverWorkspace::SetNodes(std::span<const GigaVoxelLFCResolverNode> nodes) {
    const bool same_topology = !table_control_.empty() && nodes.size() == indexed_keys_.size()
        && std::equal(nodes.begin(), nodes.end(), indexed_keys_.begin(),
            [](const auto & node, const auto & key) { return node.key == key; });
    topology_changed_ = !same_topology;
    if (!same_topology) {
        // At most half full: a lookup passes only a few other keys before it
        // reaches an empty slot.
        const size_t capacity = std::bit_ceil(std::max<size_t>(8, nodes.size() * 2 + 2));
        if (capacity != table_control_.size()) {
            table_keys_.resize(capacity);
            table_positions_.resize(capacity);
            table_control_.assign(capacity, 0);
        } else {
            std::fill(table_control_.begin(), table_control_.end(), 0);
        }
        table_mask_ = capacity - 1;
        indexed_keys_.clear();
        indexed_keys_.reserve(nodes.size());
        const GigaVoxelLFCNodeKeyHash hash;
        for (uint32_t position = 0; position < nodes.size(); ++position) {
            const auto key = nodes[position].key;
            indexed_keys_.push_back(key);
            const size_t digest = hash(key);
            size_t slot = digest & table_mask_;
            while (table_control_[slot] != 0) slot = (slot + 1) & table_mask_;
            table_keys_[slot] = key;
            table_positions_[slot] = position;
            table_control_[slot] = static_cast<uint8_t>((digest >> 56) | 1);
        }
        parents_.resize(nodes.size());
        ancestors_.resize(nodes.size());
        for (uint32_t position = 0; position < nodes.size(); ++position) {
            const auto key = nodes[position].key;
            parents_[position] = kInvalidGigaVoxelLFCPosition;
            ancestors_[position] = kInvalidGigaVoxelLFCPosition;
            if (key.level >= kGigaVoxelLFCMaxLevel) continue;
            auto ancestor_key = GetGigaVoxelLFCParentKey(key);
            while (true) {
                const uint32_t ancestor = Find(ancestor_key);
                if (ancestor != kInvalidGigaVoxelLFCPosition) {
                    ancestors_[position] = ancestor;
                    if (ancestor_key.level == key.level + 1) parents_[position] = ancestor;
                    break;
                }
                if (ancestor_key.level >= kGigaVoxelLFCMaxLevel) break;
                ancestor_key = GetGigaVoxelLFCParentKey(ancestor_key);
            }
        }
        roots_.clear();
        for (uint32_t position = 0; position < nodes.size(); ++position) {
            if (parents_[position] == kInvalidGigaVoxelLFCPosition) roots_.push_back(position);
        }
    }
    child_positions_.resize(nodes.size() * kGigaVoxelLFCChildCount);
    child_cache_mask_.assign(nodes.size(), 0);
    // A known empty child satisfies the split of its parent like a mask-0 one.
    // The resolve skips it, so it costs neither a lookup nor a visit.
    empty_children_.resize(nodes.size());
    for (uint32_t position = 0; position < nodes.size(); ++position) {
        empty_children_[position] = nodes[position].empty_child_mask;
    }
    for (uint32_t position = 0; position < nodes.size(); ++position) {
        const uint32_t parent = parents_[position];
        if (nodes[position].non_empty || parent == kInvalidGigaVoxelLFCPosition) continue;
        empty_children_[parent] |= 1u << GetGigaVoxelLFCChildIndex(nodes[parent].key, nodes[position].key);
    }
    in_previous_target_.assign(nodes.size(), 0);
    expanded_before_.assign(nodes.size(), 0);
    target_expanded_.assign(nodes.size(), 0);
    selected_.assign(nodes.size(), 0);
    refined_.assign(nodes.size(), 0);
    expanded_before_marks_.clear();
    target_expanded_marks_.clear();
    selected_marks_.clear();
    refined_marks_.clear();
    visibility_.resize(nodes.size());
    visibility_cached_.assign(nodes.size(), 0);
    domain_states_ = {};
    domain_exact_positions_ = {};
}

void GigaVoxelLFCResolverWorkspace::SetDomainState(std::span<const uint32_t> states, bool rt,
    std::span<const uint32_t> exact_positions) {
    domain_states_ = states;
    domain_exact_positions_ = exact_positions;
    domain_exact_mask_ = rt ? kGigaVoxelLFCNodeRTExact : kGigaVoxelLFCNodeRasterExact;
    domain_ready_mask_ = rt ? kGigaVoxelLFCNodeRTReady : kGigaVoxelLFCNodeRasterReady;
    domain_has_exact_mask_ = rt ? kGigaVoxelLFCNodeRTHasExact : kGigaVoxelLFCNodeRasterHasExact;
}

void GigaVoxelLFCResolverWorkspace::MarkPreviousTarget(
    std::span<const GigaVoxelLFCNodeKey> previous_target) {
    for (const auto key : previous_target) {
        const uint32_t position = Find(key);
        if (position != kInvalidGigaVoxelLFCPosition) in_previous_target_[position] = 1;
    }
}

void GigaVoxelLFCResolverWorkspace::MarkPreviousTargetPositions(
    std::span<const uint32_t> previous_target) {
    for (const uint32_t position : previous_target) in_previous_target_[position] = 1;
}

uint32_t GigaVoxelLFCResolverWorkspace::Find(GigaVoxelLFCNodeKey key) const {
    const size_t digest = GigaVoxelLFCNodeKeyHash {}(key);
    const uint8_t control = static_cast<uint8_t>((digest >> 56) | 1);
    size_t slot = digest & table_mask_;
    while (table_control_[slot] != 0) {
        if (table_control_[slot] == control && table_keys_[slot] == key) return table_positions_[slot];
        slot = (slot + 1) & table_mask_;
    }
    return kInvalidGigaVoxelLFCPosition;
}

uint32_t GigaVoxelLFCResolverWorkspace::FindChild(uint32_t position, uint32_t child) {
    const size_t cache_index = static_cast<size_t>(position) * kGigaVoxelLFCChildCount + child;
    const uint32_t cache_bit = 1u << child;
    if ((child_cache_mask_[position] & cache_bit) != 0) return child_positions_[cache_index];
    const auto child_key = GetGigaVoxelLFCChildKey(nodes_[position].key, child);
    const uint32_t child_position = Find(child_key);
    child_positions_[cache_index] = child_position;
    child_cache_mask_[position] |= cache_bit;
    return child_position;
}

GigaVoxelLFCView GigaVoxelLFCResolverWorkspace::PrepareResolveView(const GigaVoxelLFCView & view) {
    auto prepared = PrepareViewForResolve(view);
    if (prepared.enable_frustum && prepared.frustum_basis_valid) {
        std::fill(visibility_cached_.begin(), visibility_cached_.end(), 0);
    }
    return prepared;
}

bool GigaVoxelLFCResolverWorkspace::IsVisible(uint32_t position, GigaVoxelLFCNodeKey key) {
    if (position == kInvalidGigaVoxelLFCPosition) {
        return IsAABBVisible(GetGigaVoxelLFCNodeLocalAABB(key), *view_);
    }
    if (!view_->enable_frustum || !view_->frustum_basis_valid) return true;
    if (visibility_cached_[position]) return visibility_[position] != 0;
    const bool visible = IsAABBVisible(nodes_[position].local_aabb, *view_);
    visibility_[position] = visible ? 1 : 0;
    visibility_cached_[position] = 1;
    return visible;
}

bool GigaVoxelLFCResolverWorkspace::IsReady(uint32_t position) const {
    return domain_states_.empty() ? nodes_[position].ready
        : (domain_states_[position] & domain_ready_mask_) != 0;
}

bool GigaVoxelLFCResolverWorkspace::IsExternallyCovered(uint32_t position) const {
    return domain_states_.empty() ? nodes_[position].externally_covered
        : (domain_states_[position] & domain_exact_mask_) != 0;
}

bool GigaVoxelLFCResolverWorkspace::HasExternalCoverage(uint32_t position) const {
    return domain_states_.empty() ? nodes_[position].has_external_coverage
        : (domain_states_[position] & domain_has_exact_mask_) != 0;
}

void GigaVoxelLFCResolverWorkspace::AppendSuppressedExternal() {
    const auto append = [&](uint32_t position) {
        if (!IsExternallyCovered(position)) return;
        for (uint32_t ancestor = ancestors_[position]; ancestor != kInvalidGigaVoxelLFCPosition;
             ancestor = ancestors_[ancestor]) {
            if (selected_[ancestor]) {
                output.suppressed_external.push_back(position);
                break;
            }
        }
    };
    if (domain_states_.empty()) {
        for (uint32_t position = 0; position < nodes_.size(); ++position) append(position);
    } else {
        for (const uint32_t position : domain_exact_positions_) append(position);
    }
}

void GigaVoxelLFCResolverWorkspace::ResolveTarget(
    std::span<const GigaVoxelLFCResolverNode> nodes,
    const std::array<float, kGigaVoxelLFCMaxLevel + 1> & split_distances,
    float hysteresis, const GigaVoxelLFCView & view) {
    output.target.clear();
    output.target_unregistered.clear();
    output.refined.clear();
    nodes_ = nodes;
    split_distances_ = &split_distances;
    hysteresis_ = hysteresis;
    const auto prepared_view = PrepareResolveView(view);
    view_ = &prepared_view;
    // Every ancestor of a node of the previous target was expanded. The walk
    // stops at the first marked ancestor: the walk that marked it went on to
    // the root, so the ancestors above are marked as well.
    std::fill(expanded_before_.begin(), expanded_before_.end(), 0);
    std::fill(refined_.begin(), refined_.end(), 0);
    for (uint32_t position = 0; position < nodes.size(); ++position) {
        if (!in_previous_target_[position]) continue;
        for (uint32_t ancestor = ancestors_[position]; ancestor != kInvalidGigaVoxelLFCPosition;
             ancestor = ancestors_[ancestor]) {
            if (expanded_before_[ancestor]) break;
            expanded_before_[ancestor] = 1;
            expanded_before_marks_.push_back(ancestor);
        }
    }
    for (const uint32_t position : roots_) {
        ResolveTargetNode(position, nodes[position].key, false);
    }
}

void GigaVoxelLFCResolverWorkspace::ResolveTargetNode(
    uint32_t position, GigaVoxelLFCNodeKey key, bool required_by_parent) {
    const bool visible = IsVisible(position, key);
    if (!visible && !required_by_parent) return;
    if (position == kInvalidGigaVoxelLFCPosition) {
        // An unknown node is still part of the ideal cut. Publication turns
        // it into a data request without changing the desired LOD.
        output.target_unregistered.push_back(key);
        return;
    }
    const auto & node = nodes_[position];
    if (IsExternallyCovered(position) || !node.non_empty) {
        output.target.push_back(position);
        return;
    }

    const float distance = node.distance_to_view >= 0.0f
        ? node.distance_to_view : DistanceToAABB(node.local_aabb, view_->position);
    const float threshold = (*split_distances_)[key.level];
    bool should_refine = key.level > 0 && (node.child_mask != 0 || HasExternalCoverage(position));
    if (HasExternalCoverage(position)) {
        should_refine = true;
    } else if (should_refine) {
        if (in_previous_target_[position]) {
            should_refine = distance < threshold - hysteresis_;
        } else {
            should_refine = expanded_before_[position]
                ? distance < threshold + hysteresis_ : distance < threshold;
        }
    }

    if (should_refine && visible && view_->enable_frustum && view_->occlusion_query
        && !HasExternalCoverage(position) && view_->occlusion_query->IsFullyOccluded(node.local_aabb)) {
        // Keep the occluded parent in the cut. Its descendants stop consuming
        // generation bandwidth while the parent remains available for fallback.
        should_refine = false;
    }

    if (should_refine) {
        refined_[position] = 1;
        refined_marks_.push_back(position);
        output.refined.push_back(position);
        ForEachGigaVoxelLFCChild(key.level, [&](uint32_t child) {
            if ((empty_children_[position] & (1u << child)) != 0) return;
            const uint32_t child_position = FindChild(position, child);
            const bool external = child_position != kInvalidGigaVoxelLFCPosition
                && IsExternallyCovered(child_position);
            // A mask-0 child without external coverage is definitively empty:
            // skip it entirely (no visit, request or registration).
            if ((node.child_mask & (1u << child)) == 0 && !external) return;
            ResolveTargetNode(child_position,
                child_position != kInvalidGigaVoxelLFCPosition
                    ? nodes_[child_position].key : GetGigaVoxelLFCChildKey(key, child), true);
        });
        return;
    }
    output.target.push_back(position);
}

void GigaVoxelLFCResolverWorkspace::ResolvePublished(
    std::span<const uint32_t> target, std::span<const GigaVoxelLFCResolverNode> nodes,
    const GigaVoxelLFCView & view) {
    output.selected.clear();
    output.retained.clear();
    output.dependencies.clear();
    output.suppressed_external.clear();
    output.unresolved_positions.clear();
    output.unresolved.clear();
    nodes_ = nodes;
    const auto prepared_view = PrepareResolveView(view);
    view_ = &prepared_view;
    published_without_frustum_ = false;
    // The ancestors of the target were expanded; see ResolveTarget.
    std::fill(target_expanded_.begin(), target_expanded_.end(), 0);
    std::fill(selected_.begin(), selected_.end(), 0);
    for (const uint32_t position : target) {
        for (uint32_t ancestor = ancestors_[position]; ancestor != kInvalidGigaVoxelLFCPosition;
             ancestor = ancestors_[ancestor]) {
            if (target_expanded_[ancestor]) break;
            target_expanded_[ancestor] = 1;
        }
    }
    for (const uint32_t position : roots_) {
        PublishNode(position, nodes[position].key, false);
    }
    // Suppression is derived only from the final selection. An ancestor that
    // was selected tentatively and then rolled back cannot hide exact geometry.
    AppendSuppressedExternal();
}

void GigaVoxelLFCResolverWorkspace::ResolveTargetAndPublished(
    std::span<const GigaVoxelLFCResolverNode> nodes,
    const std::array<float, kGigaVoxelLFCMaxLevel + 1> & split_distances,
    float hysteresis, const GigaVoxelLFCView & view, bool with_frustum) {
    output.target.clear();
    output.target_unregistered.clear();
    output.refined.clear();
    output.selected.clear();
    output.retained.clear();
    output.dependencies.clear();
    output.suppressed_external.clear();
    output.unresolved_positions.clear();
    output.unresolved.clear();
    nodes_ = nodes;
    split_distances_ = &split_distances;
    hysteresis_ = hysteresis;
    auto target_view = view;
    if (!with_frustum) {
        target_view.enable_frustum = false;
        target_view.occlusion_query = nullptr;
    }
    const auto prepared_view = PrepareResolveView(target_view);
    view_ = &prepared_view;
    published_without_frustum_ = !with_frustum;
    for (const uint32_t position : expanded_before_marks_) expanded_before_[position] = 0;
    for (const uint32_t position : target_expanded_marks_) target_expanded_[position] = 0;
    for (const uint32_t position : selected_marks_) selected_[position] = 0;
    for (const uint32_t position : refined_marks_) refined_[position] = 0;
    expanded_before_marks_.clear();
    target_expanded_marks_.clear();
    selected_marks_.clear();
    refined_marks_.clear();
    for (uint32_t position = 0; position < nodes.size(); ++position) {
        if (!in_previous_target_[position]) continue;
        for (uint32_t ancestor = ancestors_[position]; ancestor != kInvalidGigaVoxelLFCPosition;
             ancestor = ancestors_[ancestor]) {
            if (expanded_before_[ancestor]) break;
            expanded_before_[ancestor] = 1;
            expanded_before_marks_.push_back(ancestor);
        }
    }
    for (const uint32_t position : roots_) {
        ResolveTargetAndPublishedNode(position, nodes[position].key, false);
    }
    for (const uint32_t position : output.refined) {
        target_expanded_[position] = 1;
        target_expanded_marks_.push_back(position);
    }
    AppendSuppressedExternal();
}

bool GigaVoxelLFCResolverWorkspace::ResolveTargetAndPublishedNode(
    uint32_t position, GigaVoxelLFCNodeKey key, bool required_by_parent) {
    const bool visible = IsVisible(position, key);
    if (!visible && !required_by_parent) {
        // Frustum-limited coverage skips an off-screen root entirely.
        return true;
    }
    if (position == kInvalidGigaVoxelLFCPosition) {
        output.target_unregistered.push_back(key);
        output.unresolved.push_back(key);
        return false;
    }
    const auto & node = nodes_[position];
    if (IsExternallyCovered(position) || !node.non_empty) {
        output.target.push_back(position);
        return PublishNode(position, key, required_by_parent);
    }

    const float distance = node.distance_to_view >= 0.0f
        ? node.distance_to_view : DistanceToAABB(node.local_aabb, view_->position);
    const float threshold = (*split_distances_)[key.level];
    bool should_refine = key.level > 0 && (node.child_mask != 0 || HasExternalCoverage(position));
    if (HasExternalCoverage(position)) {
        should_refine = true;
    } else if (should_refine) {
        if (in_previous_target_[position]) {
            should_refine = distance < threshold - hysteresis_;
        } else {
            should_refine = expanded_before_[position]
                ? distance < threshold + hysteresis_ : distance < threshold;
        }
    }
    if (should_refine && visible && view_->enable_frustum && view_->occlusion_query
        && !HasExternalCoverage(position) && view_->occlusion_query->IsFullyOccluded(node.local_aabb)) {
        should_refine = false;
    }

    if (should_refine) {
        refined_[position] = 1;
        refined_marks_.push_back(position);
        output.refined.push_back(position);
        const size_t selected_begin = output.selected.size();
        bool complete = true;
        ForEachGigaVoxelLFCChild(key.level, [&](uint32_t child) {
            if ((empty_children_[position] & (1u << child)) != 0) return;
            const uint32_t child_position = FindChild(position, child);
            const bool external = child_position != kInvalidGigaVoxelLFCPosition
                && IsExternallyCovered(child_position);
            if ((node.child_mask & (1u << child)) == 0 && !external) return;
            if (!ResolveTargetAndPublishedNode(child_position,
                    child_position != kInvalidGigaVoxelLFCPosition
                        ? nodes_[child_position].key : GetGigaVoxelLFCChildKey(key, child), true)) {
                complete = false;
            }
        });
        if (complete) {
            output.dependencies.push_back(position);
            return true;
        }
        for (size_t i = selected_begin; i < output.selected.size(); ++i) {
            selected_[output.selected[i]] = 0;
        }
        output.retained.insert(output.retained.end(), output.selected.begin() + selected_begin,
                               output.selected.end());
        output.selected.resize(selected_begin);
    } else {
        output.target.push_back(position);
    }
    // An incomplete split publishes this node as the fallback. It is not part
    // of the ideal target, matching the separate Published traversal.
    return PublishNode(position, key, required_by_parent);
}

bool GigaVoxelLFCResolverWorkspace::PublishNode(
    uint32_t position, GigaVoxelLFCNodeKey key, bool required_by_parent) {
    const bool visible = published_without_frustum_ || IsVisible(position, key);
    if (!visible && !required_by_parent) return true;
    if (position == kInvalidGigaVoxelLFCPosition) {
        output.unresolved.push_back(key);
        return false;
    }
    const auto & node = nodes_[position];
    if (IsExternallyCovered(position)) return true;
    if (!node.non_empty) {
        // Empty is a coverage proof. Losing this registration would turn a
        // satisfied child back into an unknown one.
        output.dependencies.push_back(position);
        return true;
    }

    if (target_expanded_[position]) {
        // `selected` ends with the nodes selected below this one, and it holds
        // exactly the nodes that are selected at the moment.
        const size_t selected_begin = output.selected.size();
        bool complete = true;
        ForEachGigaVoxelLFCChild(key.level, [&](uint32_t child) {
            if ((empty_children_[position] & (1u << child)) != 0) return;
            const uint32_t child_position = FindChild(position, child);
            const bool external = child_position != kInvalidGigaVoxelLFCPosition
                && IsExternallyCovered(child_position);
            // mask-0 children are definitively empty and already satisfied.
            if ((node.child_mask & (1u << child)) == 0 && !external) return;
            if (!PublishNode(child_position,
                    child_position != kInvalidGigaVoxelLFCPosition
                        ? nodes_[child_position].key : GetGigaVoxelLFCChildKey(key, child), true)) {
                complete = false;
            }
        });
        if (complete) {
            // An expanded ancestor is still needed for topology, hysteresis
            // and a later fallback even though its own mesh is not drawn.
            output.dependencies.push_back(position);
            return true;
        }
        // The split is not published. The nodes selected below stay withheld.
        for (size_t i = selected_begin; i < output.selected.size(); ++i) {
            selected_[output.selected[i]] = 0;
        }
        output.retained.insert(output.retained.end(), output.selected.begin() + selected_begin,
                               output.selected.end());
        output.selected.resize(selected_begin);
    }

    if (IsReady(position)) {
        output.dependencies.push_back(position);
        if (visible && node.drawable) {
            if (!selected_[position]) {
                selected_[position] = 1;
                selected_marks_.push_back(position);
                output.selected.push_back(position);
            }
        } else if (!visible) {
            output.retained.push_back(position);
        }
        return true;
    }
    output.unresolved.push_back(key);
    output.unresolved_positions.push_back(position);
    return false;
}

void GigaVoxelLFCResolverWorkspace::AppendKnownEmptyChildren(
    std::vector<uint32_t> & positions, bool by_refinement) const {
    const auto & marks = by_refinement ? refined_ : target_expanded_;
    for (uint32_t position = 0; position < nodes_.size(); ++position) {
        const uint32_t parent = parents_[position];
        if (nodes_[position].non_empty || parent == kInvalidGigaVoxelLFCPosition) continue;
        if (marks[parent]) positions.push_back(position);
    }
}

// =============================================================================
// Key based interface
// =============================================================================

GigaVoxelLFCView PrepareGigaVoxelLFCView(const GigaVoxelLFCView & view) {
    return PrepareViewForResolve(view);
}

bool IsGigaVoxelLFCAABBVisible(const AABB & box, const GigaVoxelLFCView & view) {
    return IsAABBVisible(box, view);
}

GigaVoxelLFCTargetPlan ResolveGigaVoxelLFCTargetCoverage(
    std::span<const GigaVoxelLFCResolverNode> nodes,
    std::span<const GigaVoxelLFCNodeKey> previous_target,
    const std::array<float, kGigaVoxelLFCMaxLevel + 1> & split_distances,
    float hysteresis, const GigaVoxelLFCView & view) {
    GigaVoxelLFCResolverWorkspace workspace;
    workspace.SetNodes(nodes);
    workspace.MarkPreviousTarget(previous_target);
    workspace.ResolveTarget(nodes, split_distances, hysteresis, view);
    // The ideal cut ends at the known empty children as well.
    std::vector<uint32_t> target(workspace.output.target);
    workspace.AppendKnownEmptyChildren(target, true);
    GigaVoxelLFCTargetPlan result;
    result.selection.reserve(target.size() + workspace.output.target_unregistered.size());
    for (const uint32_t position : target) result.selection.push_back(nodes[position].key);
    result.selection.insert(result.selection.end(), workspace.output.target_unregistered.begin(),
                            workspace.output.target_unregistered.end());
    std::sort(result.selection.begin(), result.selection.end(), KeyLess);
    return result;
}

GigaVoxelLFCResolveResult ResolveGigaVoxelLFCPublishedCoverage(
    const GigaVoxelLFCTargetPlan & target,
    std::span<const GigaVoxelLFCResolverNode> nodes,
    const GigaVoxelLFCView & view) {
    GigaVoxelLFCResolverWorkspace workspace;
    workspace.SetNodes(nodes);
    std::vector<uint32_t> target_positions;
    target_positions.reserve(target.selection.size());
    for (const auto & key : target.selection) {
        const uint32_t position = workspace.Find(key);
        if (position != kInvalidGigaVoxelLFCPosition) target_positions.push_back(position);
    }
    workspace.ResolvePublished(target_positions, nodes, view);
    GigaVoxelLFCResolveResult result;
    const auto & out = workspace.output;
    const auto keys_of = [&](std::vector<uint32_t> positions) {
        std::vector<GigaVoxelLFCNodeKey> keys;
        keys.reserve(positions.size());
        for (const uint32_t position : positions) keys.push_back(nodes[position].key);
        std::sort(keys.begin(), keys.end(), KeyLess);
        return keys;
    };
    // The known empty children of an expanded node prove its coverage.
    std::vector<uint32_t> dependencies(out.dependencies);
    workspace.AppendKnownEmptyChildren(dependencies, false);
    result.selected = keys_of(out.selected);
    result.retained = keys_of(out.retained);
    result.unresolved = out.unresolved;
    result.suppressed_external = keys_of(out.suppressed_external);
    result.dependencies = keys_of(dependencies);
    std::sort(result.unresolved.begin(), result.unresolved.end(), KeyLess);
    return result;
}

GigaVoxelLFCResolveResult ResolveGigaVoxelLFCCoverage(
    std::span<const GigaVoxelLFCResolverNode> nodes,
    std::span<const GigaVoxelLFCNodeKey> previous_selection,
    const std::array<float, kGigaVoxelLFCMaxLevel + 1> & split_distances,
    float hysteresis, const GigaVoxelLFCView & view) {
    GigaVoxelLFCResolverWorkspace workspace;
    workspace.SetNodes(nodes);
    workspace.MarkPreviousTarget(previous_selection);
    workspace.ResolveTargetAndPublished(nodes, split_distances, hysteresis, view);

    GigaVoxelLFCResolveResult result;
    const auto & out = workspace.output;
    const auto keys_of = [&](std::vector<uint32_t> positions, bool known_empty) {
        if (known_empty) workspace.AppendKnownEmptyChildren(positions, false);
        std::vector<GigaVoxelLFCNodeKey> keys;
        keys.reserve(positions.size());
        for (const uint32_t position : positions) keys.push_back(nodes[position].key);
        std::sort(keys.begin(), keys.end(), KeyLess);
        return keys;
    };
    result.selected = keys_of(out.selected, false);
    result.retained = keys_of(out.retained, false);
    result.unresolved = out.unresolved;
    result.suppressed_external = keys_of(out.suppressed_external, false);
    result.dependencies = keys_of(out.dependencies, true);
    std::sort(result.unresolved.begin(), result.unresolved.end(), KeyLess);
    return result;
}

// =============================================================================
// Full resolver workspace retained for reference and logic tests
// =============================================================================

MI_NAMESPACE_END
