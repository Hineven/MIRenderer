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
    visibility_view_valid_ = false;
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
        const bool same_view = visibility_view_valid_
            && visibility_view_.position == prepared.position
            && visibility_view_.frustum_forward == prepared.frustum_forward
            && visibility_view_.frustum_right == prepared.frustum_right
            && visibility_view_.frustum_up == prepared.frustum_up
            && visibility_view_.tan_half_fov_y == prepared.tan_half_fov_y
            && visibility_view_.aspect_ratio == prepared.aspect_ratio
            && visibility_view_.near_plane == prepared.near_plane
            && visibility_view_.far_plane == prepared.far_plane;
        if (!same_view) std::fill(visibility_cached_.begin(), visibility_cached_.end(), 0);
        visibility_view_ = prepared;
        visibility_view_valid_ = true;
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
// Incremental resolver
// =============================================================================

uint32_t GigaVoxelLFCIncrementalResolver::FindNode(GigaVoxelLFCNodeKey key) const {
    const auto it = lookup_.find(key);
    return it == lookup_.end() ? kInvalidGigaVoxelLFCPosition : it->second;
}

uint32_t GigaVoxelLFCIncrementalResolver::FindOrCreateNode(GigaVoxelLFCNodeKey key) {
    if (const uint32_t existing = FindNode(key); existing != kInvalidGigaVoxelLFCPosition) return existing;
    const uint32_t id = static_cast<uint32_t>(nodes_.size());
    auto & node = nodes_.emplace_back();
    node.data.key = key;
    node.data.local_aabb = GetGigaVoxelLFCNodeLocalAABB(key);
    lookup_.emplace(key, id);
    return id;
}

uint32_t GigaVoxelLFCIncrementalResolver::FindOrCreateChild(uint32_t parent, uint32_t child) {
    const auto child_key = GetGigaVoxelLFCChildKey(nodes_[parent].data.key, child);
    const uint32_t id = FindOrCreateNode(child_key);
    auto & child_node = nodes_[id];
    if (child_node.parent != parent) {
        child_node.parent = parent;
        nodes_[parent].children[child] = id;
        for (uint32_t domain = 0; domain < 2; ++domain) {
            const bool external = IsExternalForDomain(id, domain);
            const uint32_t delta = child_node.external_descendants[domain] + (external ? 1u : 0u);
            for (uint32_t ancestor = parent; ancestor != kInvalidGigaVoxelLFCPosition;
                 ancestor = nodes_[ancestor].parent) {
                nodes_[ancestor].external_descendants[domain] += delta;
            }
        }
    }
    return id;
}

void GigaVoxelLFCIncrementalResolver::SetNodes(
    std::span<const GigaVoxelLFCResolverNode> nodes, std::span<const uint32_t> domain_states) {
    ++serial_;
    for (auto & cache : target_caches_) cache.valid = false;
    domain_states_ = domain_states;
    input_to_id_.swap(previous_input_to_id_);
    input_to_id_.assign(nodes.size(), kInvalidGigaVoxelLFCPosition);
    bool topology_same = previous_input_to_id_.size() == nodes.size();
    for (uint32_t position = 0; position < nodes.size(); ++position) {
        uint32_t id = kInvalidGigaVoxelLFCPosition;
        if (position < previous_input_to_id_.size()) {
            const uint32_t candidate = previous_input_to_id_[position];
            if (candidate != kInvalidGigaVoxelLFCPosition && candidate < nodes_.size()
                && nodes_[candidate].data.key == nodes[position].key) {
                id = candidate;
            }
        }
        if (id == kInvalidGigaVoxelLFCPosition) {
            id = FindOrCreateNode(nodes[position].key);
            topology_same = false;
        }
        auto & node = nodes_[id];
        if (!node.registered) topology_same = false;
        node.data = nodes[position];
        node.input_position = position;
        node.seen_serial = serial_;
        node.registered = true;
        input_to_id_[position] = id;
    }
    for (auto & node : nodes_) {
        if (!node.registered || node.seen_serial == serial_) continue;
        const auto key = node.data.key;
        node.data = {};
        node.data.key = key;
        node.data.local_aabb = GetGigaVoxelLFCNodeLocalAABB(key);
        node.input_position = kInvalidGigaVoxelLFCPosition;
        node.registered = false;
        topology_same = false;
    }
    if (!topology_same) {
        RebuildTopology();
        return;
    }
    for (uint32_t id = 0; id < nodes_.size(); ++id) {
        auto & node = nodes_[id];
        if (!node.registered) continue;
        for (uint32_t domain = 0; domain < 2; ++domain) {
            const bool external = IsExternalForDomain(id, domain);
            if (external == node.exact_state[domain]) continue;
            for (uint32_t ancestor = node.parent; ancestor != kInvalidGigaVoxelLFCPosition;
                 ancestor = nodes_[ancestor].parent) {
                auto & count = nodes_[ancestor].external_descendants[domain];
                if (external) ++count;
                else --count;
            }
            node.exact_state[domain] = external;
        }
    }
}

void GigaVoxelLFCIncrementalResolver::ResetTargets() {
    for (auto & node : nodes_) {
        for (auto & plan : node.domains) plan = {};
    }
    for (auto & cache : target_caches_) cache.valid = false;
}

void GigaVoxelLFCIncrementalResolver::RebuildTopology() {
    for (auto & node : nodes_) {
        node.parent = kInvalidGigaVoxelLFCPosition;
        node.children.fill(kInvalidGigaVoxelLFCPosition);
        node.external_descendants = {};
    }
    for (uint32_t id = 0; id < nodes_.size(); ++id) {
        auto & node = nodes_[id];
        if (!node.registered || node.data.key.level >= kGigaVoxelLFCMaxLevel) continue;
        const uint32_t parent = FindNode(GetGigaVoxelLFCParentKey(node.data.key));
        if (parent == kInvalidGigaVoxelLFCPosition || !nodes_[parent].registered) continue;
        node.parent = parent;
        nodes_[parent].children[GetGigaVoxelLFCChildIndex(nodes_[parent].data.key, node.data.key)] = id;
    }
    // Placeholders retain their plan links. They never become roots by themselves.
    for (uint32_t id = 0; id < nodes_.size(); ++id) {
        auto & node = nodes_[id];
        if (node.registered || node.data.key.level >= kGigaVoxelLFCMaxLevel) continue;
        const uint32_t parent = FindNode(GetGigaVoxelLFCParentKey(node.data.key));
        if (parent == kInvalidGigaVoxelLFCPosition) continue;
        node.parent = parent;
        nodes_[parent].children[GetGigaVoxelLFCChildIndex(nodes_[parent].data.key, node.data.key)] = id;
    }
    roots_.clear();
    for (uint32_t id = 0; id < nodes_.size(); ++id) {
        if (nodes_[id].registered && nodes_[id].parent == kInvalidGigaVoxelLFCPosition) roots_.push_back(id);
    }
    std::sort(roots_.begin(), roots_.end(), [&](uint32_t a, uint32_t b) {
        return nodes_[a].input_position < nodes_[b].input_position;
    });
    for (uint32_t id = 0; id < nodes_.size(); ++id) {
        for (uint32_t domain = 0; domain < 2; ++domain) {
            const auto & node = nodes_[id];
            const bool external = IsExternalForDomain(id, domain);
            nodes_[id].exact_state[domain] = external;
            if (!external) continue;
            for (uint32_t ancestor = node.parent; ancestor != kInvalidGigaVoxelLFCPosition;
                 ancestor = nodes_[ancestor].parent) {
                ++nodes_[ancestor].external_descendants[domain];
            }
        }
    }
}

uint32_t GigaVoxelLFCIncrementalResolver::Find(GigaVoxelLFCNodeKey key) const {
    const uint32_t id = FindNode(key);
    return id == kInvalidGigaVoxelLFCPosition ? kInvalidGigaVoxelLFCPosition : nodes_[id].input_position;
}

uint32_t GigaVoxelLFCIncrementalResolver::GetAncestor(uint32_t input_position) const {
    if (input_position >= input_to_id_.size()) return kInvalidGigaVoxelLFCPosition;
    uint32_t ancestor = nodes_[input_to_id_[input_position]].parent;
    while (ancestor != kInvalidGigaVoxelLFCPosition && !nodes_[ancestor].registered) {
        ancestor = nodes_[ancestor].parent;
    }
    return ancestor == kInvalidGigaVoxelLFCPosition
        ? kInvalidGigaVoxelLFCPosition : nodes_[ancestor].input_position;
}

bool GigaVoxelLFCIncrementalResolver::IsReady(uint32_t id) const {
    const auto & node = nodes_[id];
    if (!node.registered) return false;
    if (domain_states_.empty()) return node.data.ready;
    const uint32_t mask = rt_ ? kGigaVoxelLFCNodeRTReady : kGigaVoxelLFCNodeRasterReady;
    return (domain_states_[node.input_position] & mask) != 0;
}

bool GigaVoxelLFCIncrementalResolver::IsExternal(uint32_t id) const {
    return IsExternalForDomain(id, rt_ ? 1u : 0u);
}

bool GigaVoxelLFCIncrementalResolver::IsExternalForDomain(uint32_t id, uint32_t domain) const {
    const auto & node = nodes_[id];
    if (!node.registered) return false;
    if (domain_states_.empty()) return node.data.externally_covered;
    const uint32_t mask = domain ? kGigaVoxelLFCNodeRTExact : kGigaVoxelLFCNodeRasterExact;
    return (domain_states_[node.input_position] & mask) != 0;
}

bool GigaVoxelLFCIncrementalResolver::HasExternal(uint32_t id) const {
    if (nodes_[id].external_descendants[rt_ ? 1 : 0] != 0) return true;
    return domain_states_.empty() && nodes_[id].data.has_external_coverage;
}

bool GigaVoxelLFCIncrementalResolver::IsVisible(uint32_t id) {
    if (!prepared_view_.enable_frustum || !prepared_view_.frustum_basis_valid) return true;
    auto & node = nodes_[id];
    if (node.visibility_serial == visibility_serial_) return node.visible;
    node.visibility_serial = visibility_serial_;
    node.visible = IsAABBVisible(node.data.local_aabb, prepared_view_);
    return node.visible;
}

void GigaVoxelLFCIncrementalResolver::AppendPosition(
    std::vector<uint32_t> & positions, uint32_t id) const {
    if (nodes_[id].input_position != kInvalidGigaVoxelLFCPosition) {
        positions.push_back(nodes_[id].input_position);
    }
}

void GigaVoxelLFCIncrementalResolver::ClearTargetSubtree(uint32_t id) {
    auto & plan = nodes_[id].domains[rt_ ? 1 : 0];
    // A leaf of the persistent Target has already detached its descendants.
    // Do not walk the registered subtree below it again on every camera tick.
    if (plan.target == TargetState::kNone) return;
    const bool had_target_children = plan.target == TargetState::kRefined;
    plan = {};
    if (!had_target_children) return;
    for (const uint32_t child : nodes_[id].children) {
        if (child != kInvalidGigaVoxelLFCPosition) ClearTargetSubtree(child);
    }
}

void GigaVoxelLFCIncrementalResolver::UpdateTarget(uint32_t id, bool root) {
    ++target_visits;
    auto & node = nodes_[id];
    auto & plan = node.domains[rt_ ? 1 : 0];
    // Only roots and nodes tested against the occlusion pyramid need Target
    // visibility here. Published leaves query it during emission instead.
    const bool needs_visibility = root || prepared_view_.occlusion_query != nullptr;
    const bool visible = !needs_visibility || IsVisible(id);
    if (root && !visible) {
        ClearTargetSubtree(id);
        return;
    }
    if (!node.registered && node.data.non_empty) {
        if (plan.target == TargetState::kRefined) {
            for (const uint32_t child : node.children) {
                if (child != kInvalidGigaVoxelLFCPosition) ClearTargetSubtree(child);
            }
        }
        plan.target = TargetState::kLeaf;
        output.target_unregistered.push_back(node.data.key);
        return;
    }
    if (IsExternal(id) || !node.data.non_empty) {
        if (plan.target == TargetState::kRefined) {
            for (const uint32_t child : node.children) {
                if (child != kInvalidGigaVoxelLFCPosition) ClearTargetSubtree(child);
            }
        }
        plan.target = TargetState::kLeaf;
        if (node.data.non_empty) AppendPosition(output.target, id);
        return;
    }

    if (node.distance_serial != distance_serial_) {
        node.distance_serial = distance_serial_;
        node.distance_squared = DistanceSquaredToAABB(node.data.local_aabb, prepared_view_.position);
    }
    const double distance_squared = node.distance_squared;
    const float threshold = (*split_distances_)[node.data.key.level];
    const bool has_external = HasExternal(id);
    bool should_refine = node.data.key.level > 0 && (node.data.child_mask != 0 || has_external);
    if (has_external) {
        should_refine = node.data.key.level > 0;
    } else if (should_refine) {
        const float split_distance = plan.target == TargetState::kLeaf ? threshold - hysteresis_
            : plan.target == TargetState::kRefined ? threshold + hysteresis_ : threshold;
        const double split_distance_squared = double(split_distance) * double(split_distance);
        should_refine = split_distance > 0.0f && distance_squared < split_distance_squared;
    }
    if (should_refine && visible && prepared_view_.enable_frustum && prepared_view_.occlusion_query
        && !has_external && prepared_view_.occlusion_query->IsFullyOccluded(node.data.local_aabb)) {
        should_refine = false;
    }
    if (!should_refine) {
        if (plan.target == TargetState::kRefined) {
            for (const uint32_t child : node.children) {
                if (child != kInvalidGigaVoxelLFCPosition) ClearTargetSubtree(child);
            }
        }
        plan.target = TargetState::kLeaf;
        AppendPosition(output.target, id);
        return;
    }

    plan.target = TargetState::kRefined;
    AppendPosition(output.refined, id);
    const auto key = node.data.key;
    const uint32_t child_mask = node.data.child_mask;
    const uint32_t empty_child_mask = node.data.empty_child_mask;
    ForEachGigaVoxelLFCChild(key.level, [&](uint32_t child) {
        const auto child_key = GetGigaVoxelLFCChildKey(key, child);
        uint32_t child_id = nodes_[id].children[child];
        if (child_id == kInvalidGigaVoxelLFCPosition) child_id = FindNode(child_key);
        const bool known_empty = (empty_child_mask & (1u << child)) != 0
            || (child_id != kInvalidGigaVoxelLFCPosition && nodes_[child_id].registered
                && !nodes_[child_id].data.non_empty);
        const bool external = child_id != kInvalidGigaVoxelLFCPosition && IsExternal(child_id);
        if (!known_empty && (child_mask & (1u << child)) == 0 && !external) {
            if (child_id != kInvalidGigaVoxelLFCPosition) ClearTargetSubtree(child_id);
            return;
        }
        if (child_id == kInvalidGigaVoxelLFCPosition) {
            if (known_empty) return;
            child_id = FindOrCreateChild(id, child);
        }
        if (!nodes_[child_id].registered) nodes_[child_id].data.non_empty = !known_empty;
        UpdateTarget(child_id, false);
    });
}

bool GigaVoxelLFCIncrementalResolver::UpdatePublished(uint32_t id, bool published_root) {
    ++published_visits;
    auto & node = nodes_[id];
    auto & plan = node.domains[rt_ ? 1 : 0];
    plan.required_children = plan.satisfied_children = 0;
    plan.complete = false;
    if (IsExternal(id) || !node.data.non_empty) {
        plan.ready = false;
        plan.satisfied = true;
        return true;
    }
    plan.ready = IsReady(id);
    if (plan.target == TargetState::kNone) {
        plan.satisfied = published_root && plan.ready;
        return plan.satisfied;
    }
    if (plan.target == TargetState::kLeaf) {
        plan.satisfied = plan.ready;
        return plan.satisfied;
    }
    for (const uint32_t child : node.children) {
        if (child == kInvalidGigaVoxelLFCPosition
            || nodes_[child].domains[rt_ ? 1 : 0].target == TargetState::kNone) continue;
        ++plan.required_children;
        plan.satisfied_children += UpdatePublished(child, false) ? 1u : 0u;
    }
    plan.complete = plan.required_children == plan.satisfied_children;
    plan.satisfied = plan.complete || plan.ready;
    return plan.satisfied;
}

void GigaVoxelLFCIncrementalResolver::EmitPublished(
    uint32_t id, bool blocked, bool selected_ancestor, bool published_root) {
    ++emitted_nodes;
    auto & node = nodes_[id];
    auto & plan = node.domains[rt_ ? 1 : 0];
    plan.selected = plan.retained = plan.dependency = plan.unresolved = plan.suppressed = false;
    if (IsExternal(id)) {
        if (selected_ancestor) {
            plan.suppressed = true;
            AppendPosition(output.suppressed_external, id);
        }
        return;
    }
    if (!node.data.non_empty) {
        plan.dependency = true;
        AppendPosition(output.dependencies, id);
        return;
    }
    if (plan.target == TargetState::kNone && !published_root) return;
    if (plan.target == TargetState::kRefined && plan.complete) {
        for (const uint32_t child : node.children) {
            if (child != kInvalidGigaVoxelLFCPosition
                && nodes_[child].domains[rt_ ? 1 : 0].target != TargetState::kNone) {
                EmitPublished(child, blocked, selected_ancestor, false);
            }
        }
        plan.dependency = true;
        AppendPosition(output.dependencies, id);
        return;
    }

    const bool ready = plan.ready;
    const bool visible = published_without_frustum_ || IsVisible(id);
    const bool selects = ready && visible && node.data.drawable && !blocked;
    if (plan.target == TargetState::kRefined) {
        for (const uint32_t child : node.children) {
            if (child != kInvalidGigaVoxelLFCPosition
                && nodes_[child].domains[rt_ ? 1 : 0].target != TargetState::kNone) {
                EmitPublished(child, true, selected_ancestor || selects, false);
            }
        }
    }
    if (ready) {
        plan.dependency = true;
        AppendPosition(output.dependencies, id);
        if (visible && node.data.drawable) {
            if (blocked) {
                plan.retained = true;
                AppendPosition(output.retained, id);
            } else {
                plan.selected = true;
                AppendPosition(output.selected, id);
            }
        } else if (!visible) {
            plan.retained = true;
            AppendPosition(output.retained, id);
        }
        return;
    }
    plan.unresolved = true;
    output.unresolved.push_back(node.data.key);
    AppendPosition(output.unresolved_positions, id);
}

void GigaVoxelLFCIncrementalResolver::Resolve(
    bool rt, const std::array<float, kGigaVoxelLFCMaxLevel + 1> & split_distances,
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
    rt_ = rt;
    split_distances_ = &split_distances;
    hysteresis_ = hysteresis;
    view_ = &view;
    prepared_view_ = PrepareViewForResolve(view);
    published_without_frustum_ = !with_frustum;
    if (published_without_frustum_) {
        // RT coverage is view-independent: neither its Target cut nor its
        // Published selection may collapse when a root leaves the frustum.
        prepared_view_.enable_frustum = false;
        prepared_view_.occlusion_query = nullptr;
    }
    ++visibility_serial_;
    if (!distance_view_position_valid_ || distance_view_position_ != view.position) {
        distance_view_position_ = view.position;
        distance_view_position_valid_ = true;
        ++distance_serial_;
    }
    target_visits = published_visits = emitted_nodes = 0;
    const auto target_start = std::chrono::steady_clock::now();
    auto & target_cache = target_caches_[rt ? 1 : 0];
    bool reuse_target = target_cache.valid && prepared_view_.occlusion_query == nullptr
        && target_cache.view_position == view.position
        && target_cache.split_distances == split_distances
        && target_cache.hysteresis == hysteresis
        && target_cache.enable_frustum == prepared_view_.enable_frustum
        && target_cache.root_visibility.size() == roots_.size();
    if (reuse_target) {
        for (size_t i = 0; i < roots_.size(); ++i) {
            if (target_cache.root_visibility[i] != uint8_t{IsVisible(roots_[i])}) {
                reuse_target = false;
                break;
            }
        }
    }
    if (reuse_target) {
        output.target = target_cache.target;
        output.target_unregistered = target_cache.target_unregistered;
        output.refined = target_cache.refined;
    } else {
        for (const uint32_t root : roots_) UpdateTarget(root, true);
        target_cache.target = output.target;
        target_cache.target_unregistered = output.target_unregistered;
        target_cache.refined = output.refined;
        target_cache.root_visibility.resize(roots_.size());
        for (size_t i = 0; i < roots_.size(); ++i) {
            target_cache.root_visibility[i] = uint8_t{IsVisible(roots_[i])};
        }
        target_cache.view_position = view.position;
        target_cache.split_distances = split_distances;
        target_cache.hysteresis = hysteresis;
        target_cache.enable_frustum = prepared_view_.enable_frustum;
        // Depth occlusion can change without changing any cache key.
        target_cache.valid = prepared_view_.occlusion_query == nullptr;
    }
    const auto published_start = std::chrono::steady_clock::now();
    for (const uint32_t root : roots_) UpdatePublished(root, published_without_frustum_);
    const auto emit_start = std::chrono::steady_clock::now();
    for (const uint32_t root : roots_) EmitPublished(root, false, false, published_without_frustum_);
    const auto end = std::chrono::steady_clock::now();
    target_ms = std::chrono::duration<float, std::milli>(published_start - target_start).count();
    published_ms = std::chrono::duration<float, std::milli>(emit_start - published_start).count();
    emit_ms = std::chrono::duration<float, std::milli>(end - emit_start).count();
}

MI_NAMESPACE_END
