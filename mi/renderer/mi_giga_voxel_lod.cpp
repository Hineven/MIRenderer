/*
 * Created: 2026/11/23
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <renderer/mi_giga_voxel_lod.h>

#include <algorithm>
#include <functional>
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

bool IsAncestor(GigaVoxelLFCNodeKey ancestor, GigaVoxelLFCNodeKey node) {
    if (ancestor.level <= node.level) return false;
    auto parent = GetGigaVoxelLFCParentKey(node);
    while (parent.level < ancestor.level) parent = GetGigaVoxelLFCParentKey(parent);
    return parent == ancestor;
}

float DistanceToAABB(const AABB & box, const glm::vec3 & point) {
    const glm::vec3 delta = glm::max(glm::max(box.min - point, point - box.max), glm::vec3(0.0f));
    return glm::length(delta);
}

bool IsAABBVisible(const AABB & box, const GigaVoxelLFCView & view) {
    if (!view.enable_frustum) return true;
    glm::vec3 forward = view.forward;
    if (glm::dot(forward, forward) < 1e-8f) return true;
    forward = glm::normalize(forward);
    glm::vec3 right = glm::cross(forward, view.up);
    if (glm::dot(right, right) < 1e-8f) right = glm::cross(forward, glm::vec3(0.0f, 0.0f, 1.0f));
    right = glm::normalize(right);
    const glm::vec3 up = glm::normalize(glm::cross(right, forward));

    const glm::vec3 center = (box.min + box.max) * 0.5f - view.position;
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
    if (parent.level <= kGigaVoxelLFCFullHeightLevel) {
        parent.base_leaf_coord.y = FloorDiv(parent.base_leaf_coord.y, parent_span) * parent_span;
    } else {
        parent.base_leaf_coord.y = 0;
    }
    return parent;
}

GigaVoxelLFCNodeKey GetGigaVoxelLFCChildKey(GigaVoxelLFCNodeKey parent, uint32_t child_index) {
    mi_check(parent.level > 0 && child_index < 8, "Invalid GigaVoxel LFC child.");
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

GigaVoxelLFCResolveResult ResolveGigaVoxelLFCCoverage(
    std::span<const GigaVoxelLFCResolverNode> nodes,
    std::span<const GigaVoxelLFCNodeKey> previous_selection,
    const std::array<float, kGigaVoxelLFCMaxLevel + 1> & split_distances,
    float hysteresis, const GigaVoxelLFCView & view) {
    using Key = GigaVoxelLFCNodeKey;
    std::unordered_map<Key, size_t, GigaVoxelLFCNodeKeyHash> lookup;
    std::unordered_set<Key, GigaVoxelLFCNodeKeyHash> previous;
    for (size_t i = 0; i < nodes.size(); ++i) lookup.emplace(nodes[i].key, i);
    previous.reserve(previous_selection.size());
    for (const auto & key : previous_selection) previous.insert(key);

    std::vector<Key> roots;
    roots.reserve(nodes.size());
    for (const auto & node : nodes) {
        if (node.key.level == kGigaVoxelLFCMaxLevel
            || !lookup.contains(GetGigaVoxelLFCParentKey(node.key))) {
            roots.push_back(node.key);
        }
    }
    std::sort(roots.begin(), roots.end(), KeyLess);

    GigaVoxelLFCResolveResult result;
    std::unordered_set<Key, GigaVoxelLFCNodeKeyHash> selected;
    std::unordered_set<Key, GigaVoxelLFCNodeKeyHash> retained;
    std::unordered_set<Key, GigaVoxelLFCNodeKeyHash> unresolved;
    std::unordered_set<Key, GigaVoxelLFCNodeKeyHash> visited;
    std::function<bool(Key)> resolve = [&](Key key) -> bool {
        if (!IsAABBVisible(GetGigaVoxelLFCNodeLocalAABB(key), view)) return true;
        const auto it = lookup.find(key);
        if (it == lookup.end()) {
            unresolved.insert(key);
            return false;
        }
        const auto & node = nodes[it->second];
        if (node.externally_covered) return true;
        if (!node.non_empty) return true;

        const float distance = DistanceToAABB(node.local_aabb, view.position);
        const float threshold = split_distances[key.level];
        bool should_refine = key.level > 0 && (node.child_mask != 0 || node.has_external_coverage);
        if (node.has_external_coverage) {
            should_refine = true;
        } else if (should_refine) {
            if (previous.contains(key)) {
                should_refine = distance < threshold - hysteresis;
            } else {
                bool was_expanded = false;
                for (const auto & old : previous) {
                    if (IsAncestor(key, old)) {
                        was_expanded = true;
                        break;
                    }
                }
                should_refine = was_expanded ? distance < threshold + hysteresis : distance < threshold;
            }
        }

        if (should_refine) {
            bool complete = true;
            for (uint32_t child = 0; child < 8; ++child) {
                if (key.level > kGigaVoxelLFCFullHeightLevel && (child & 2u) != 0) continue;
                const auto child_key = GetGigaVoxelLFCChildKey(key, child);
                const auto child_it = lookup.find(child_key);
                const bool external = child_it != lookup.end()
                    && nodes[child_it->second].externally_covered;
                if ((node.child_mask & (1u << child)) == 0 && !external) continue;
                if (!resolve(child_key)) complete = false;
            }
            if (complete) return true;
            if (node.has_external_coverage) {
                // Exact leaves already cover their part of this subtree. Keep any
                // resolved LFC siblings and leave unresolved siblings pending;
                // selecting the parent would draw a second copy over exact geometry.
                return false;
            }
            // A partially resolved sibling group cannot be published together
            // with its parent fallback. Retain the unresolved requests, but roll
            // back descendant draws before selecting this node.
            for (auto selected_it = selected.begin(); selected_it != selected.end();) {
                if (IsAncestor(key, *selected_it)) {
                    retained.insert(*selected_it);
                    selected_it = selected.erase(selected_it);
                } else ++selected_it;
            }
        }

        if (node.ready && visited.insert(key).second) {
            selected.insert(key);
            return true;
        }
        unresolved.insert(key);
        return false;
    };
    for (const auto & root : roots) resolve(root);

    result.selected.assign(selected.begin(), selected.end());
    result.retained.assign(retained.begin(), retained.end());
    result.unresolved.assign(unresolved.begin(), unresolved.end());
    std::sort(result.selected.begin(), result.selected.end(), KeyLess);
    std::sort(result.retained.begin(), result.retained.end(), KeyLess);
    std::sort(result.unresolved.begin(), result.unresolved.end(), KeyLess);
    return result;
}

MI_NAMESPACE_END
