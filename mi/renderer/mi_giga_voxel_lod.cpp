/*
 * Created: 2026/11/23
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <renderer/mi_giga_voxel_lod.h>

#include <algorithm>
#include <cmath>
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
    const AABB & world_aabb, const GigaVoxelLFCDepthBoundsView & depth) {
    if (!world_aabb.IsValid() || depth.dimensions.x == 0 || depth.dimensions.y == 0
        || depth.pyramid.empty()) return false;
    const size_t base_texel_count = static_cast<size_t>(depth.dimensions.x) * depth.dimensions.y;
    if (depth.pyramid[0].size() != base_texel_count) return false;

    glm::vec2 ndc_min {INFINITY};
    glm::vec2 ndc_max {-INFINITY};
    float nearest_z = -INFINITY;
    for (uint32_t corner = 0; corner < 8; ++corner) {
        const glm::vec3 point {
            (corner & 1u) ? world_aabb.max.x : world_aabb.min.x,
            (corner & 2u) ? world_aabb.max.y : world_aabb.min.y,
            (corner & 4u) ? world_aabb.max.z : world_aabb.min.z
        };
        const glm::vec4 clip = depth.world_to_ndc_reversed_z * glm::vec4(point, 1.0f);
        if (!std::isfinite(clip.x) || !std::isfinite(clip.y) || !std::isfinite(clip.z)
            || !std::isfinite(clip.w) || clip.w <= 0.0f) return false;
        const glm::vec3 ndc = glm::vec3(clip) / clip.w;
        if (!std::isfinite(ndc.x) || !std::isfinite(ndc.y) || !std::isfinite(ndc.z)
            || ndc.x < -1.0f || ndc.x > 1.0f || ndc.y < -1.0f || ndc.y > 1.0f
            || ndc.z < 0.0f || ndc.z > 1.0f) return false;
        ndc_min = glm::min(ndc_min, glm::vec2(ndc));
        ndc_max = glm::max(ndc_max, glm::vec2(ndc));
        nearest_z = std::max(nearest_z, ndc.z);
    }

    const glm::vec2 pixel_min {
        (ndc_min.x * 0.5f + 0.5f) * float(depth.dimensions.x),
        (0.5f - ndc_max.y * 0.5f) * float(depth.dimensions.y)
    };
    const glm::vec2 pixel_max {
        (ndc_max.x * 0.5f + 0.5f) * float(depth.dimensions.x),
        (0.5f - ndc_min.y * 0.5f) * float(depth.dimensions.y)
    };
    if (pixel_max.x - pixel_min.x < 2.0f || pixel_max.y - pixel_min.y < 2.0f) return false;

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

GigaVoxelLFCTargetPlan ResolveGigaVoxelLFCTargetCoverage(
    std::span<const GigaVoxelLFCResolverNode> nodes,
    std::span<const GigaVoxelLFCNodeKey> previous_target,
    const std::array<float, kGigaVoxelLFCMaxLevel + 1> & split_distances,
    float hysteresis, const GigaVoxelLFCView & view) {
    using Key = GigaVoxelLFCNodeKey;
    std::unordered_map<Key, size_t, GigaVoxelLFCNodeKeyHash> lookup;
    std::unordered_set<Key, GigaVoxelLFCNodeKeyHash> previous;
    std::unordered_set<Key, GigaVoxelLFCNodeKeyHash> previously_expanded;
    for (size_t i = 0; i < nodes.size(); ++i) lookup.emplace(nodes[i].key, i);
    previous.reserve(previous_target.size());
    for (const auto & key : previous_target) previous.insert(key);
    for (const auto & key : previous_target) {
        if (key.level >= kGigaVoxelLFCMaxLevel) continue;
        auto ancestor = GetGigaVoxelLFCParentKey(key);
        while (true) {
            previously_expanded.insert(ancestor);
            if (ancestor.level >= kGigaVoxelLFCMaxLevel) break;
            ancestor = GetGigaVoxelLFCParentKey(ancestor);
        }
    }

    std::vector<Key> roots;
    roots.reserve(nodes.size());
    for (const auto & node : nodes) {
        if (node.key.level == kGigaVoxelLFCMaxLevel
            || !lookup.contains(GetGigaVoxelLFCParentKey(node.key))) {
            roots.push_back(node.key);
        }
    }
    std::sort(roots.begin(), roots.end(), KeyLess);

    std::unordered_set<Key, GigaVoxelLFCNodeKeyHash> selected;
    std::function<void(Key, bool)> resolve = [&](Key key, bool required_by_parent) {
        const bool visible = IsAABBVisible(GetGigaVoxelLFCNodeLocalAABB(key), view);
        if (!visible && !required_by_parent) return;
        const auto it = lookup.find(key);
        if (it == lookup.end()) {
            // An unknown node is still part of the ideal cut. Publication turns
            // it into a data request without changing the desired LOD.
            selected.insert(key);
            return;
        }
        const auto & node = nodes[it->second];
        if (node.externally_covered || !node.non_empty) {
            selected.insert(key);
            return;
        }

        const float distance = DistanceToAABB(node.local_aabb, view.position);
        const float threshold = split_distances[key.level];
        bool should_refine = key.level > 0 && (node.child_mask != 0 || node.has_external_coverage);
        if (node.has_external_coverage) {
            should_refine = true;
        } else if (should_refine) {
            if (previous.contains(key)) {
                should_refine = distance < threshold - hysteresis;
            } else {
                should_refine = previously_expanded.contains(key)
                    ? distance < threshold + hysteresis : distance < threshold;
            }
        }

        if (should_refine && visible && view.enable_frustum && view.occlusion_query
            && !node.has_external_coverage && view.occlusion_query->IsFullyOccluded(node.local_aabb)) {
            // Keep the occluded parent in the cut. Its descendants stop consuming
            // generation bandwidth while the parent remains available for fallback.
            should_refine = false;
        }

        if (should_refine) {
            ForEachGigaVoxelLFCChild(key.level, [&](uint32_t child) {
                const auto child_key = GetGigaVoxelLFCChildKey(key, child);
                const auto child_it = lookup.find(child_key);
                const bool external = child_it != lookup.end()
                    && nodes[child_it->second].externally_covered;
                // A mask-0 child without external coverage is definitively empty:
                // skip it entirely (no visit, request or registration).
                if ((node.child_mask & (1u << child)) == 0 && !external) return;
                resolve(child_key, true);
            });
            return;
        }
        selected.insert(key);
    };
    for (const auto & root : roots) resolve(root, false);

    GigaVoxelLFCTargetPlan result;
    result.selection.assign(selected.begin(), selected.end());
    std::sort(result.selection.begin(), result.selection.end(), KeyLess);
    return result;
}

GigaVoxelLFCResolveResult ResolveGigaVoxelLFCPublishedCoverage(
    const GigaVoxelLFCTargetPlan & target,
    std::span<const GigaVoxelLFCResolverNode> nodes,
    const GigaVoxelLFCView & view) {
    using Key = GigaVoxelLFCNodeKey;
    std::unordered_map<Key, size_t, GigaVoxelLFCNodeKeyHash> lookup;
    std::unordered_set<Key, GigaVoxelLFCNodeKeyHash> target_expanded;
    for (size_t i = 0; i < nodes.size(); ++i) lookup.emplace(nodes[i].key, i);
    for (const auto & key : target.selection) {
        if (key.level >= kGigaVoxelLFCMaxLevel) continue;
        auto ancestor = GetGigaVoxelLFCParentKey(key);
        while (true) {
            target_expanded.insert(ancestor);
            if (ancestor.level >= kGigaVoxelLFCMaxLevel) break;
            ancestor = GetGigaVoxelLFCParentKey(ancestor);
        }
    }

    std::vector<Key> roots;
    roots.reserve(nodes.size());
    for (const auto & node : nodes) {
        if (node.key.level == kGigaVoxelLFCMaxLevel
            || !lookup.contains(GetGigaVoxelLFCParentKey(node.key))) {
            roots.push_back(node.key);
        }
    }
    std::sort(roots.begin(), roots.end(), KeyLess);

    std::unordered_map<Key, std::vector<Key>, GigaVoxelLFCNodeKeyHash> external_by_ancestor;
    for (const auto & node : nodes) {
        if (!node.externally_covered) continue;
        auto ancestor = node.key;
        while (ancestor.level < kGigaVoxelLFCMaxLevel) {
            ancestor = GetGigaVoxelLFCParentKey(ancestor);
            if (lookup.contains(ancestor)) external_by_ancestor[ancestor].push_back(node.key);
        }
    }

    GigaVoxelLFCResolveResult result;
    std::unordered_set<Key, GigaVoxelLFCNodeKeyHash> selected;
    std::unordered_set<Key, GigaVoxelLFCNodeKeyHash> retained;
    std::unordered_set<Key, GigaVoxelLFCNodeKeyHash> unresolved;
    std::unordered_set<Key, GigaVoxelLFCNodeKeyHash> dependencies;
    std::unordered_set<Key, GigaVoxelLFCNodeKeyHash> visited;
    std::function<bool(Key, bool)> publish = [&](Key key, bool required_by_parent) -> bool {
        const bool visible = IsAABBVisible(GetGigaVoxelLFCNodeLocalAABB(key), view);
        if (!visible && !required_by_parent) return true;
        const auto it = lookup.find(key);
        if (it == lookup.end()) {
            unresolved.insert(key);
            return false;
        }
        const auto & node = nodes[it->second];
        if (node.externally_covered) return true;
        if (!node.non_empty) {
            // Empty is a coverage proof. Losing this registration would turn a
            // satisfied child back into an unknown one.
            dependencies.insert(key);
            return true;
        }

        if (target_expanded.contains(key)) {
            bool complete = true;
            ForEachGigaVoxelLFCChild(key.level, [&](uint32_t child) {
                const auto child_key = GetGigaVoxelLFCChildKey(key, child);
                const auto child_it = lookup.find(child_key);
                const bool external = child_it != lookup.end()
                    && nodes[child_it->second].externally_covered;
                // mask-0 children are definitively empty and already satisfied.
                if ((node.child_mask & (1u << child)) == 0 && !external) return;
                if (!publish(child_key, true)) complete = false;
            });
            if (complete) {
                // An expanded ancestor is still needed for topology, hysteresis
                // and a later fallback even though its own mesh is not drawn.
                dependencies.insert(key);
                return true;
            }
            for (auto selected_it = selected.begin(); selected_it != selected.end();) {
                if (IsAncestor(key, *selected_it)) {
                    retained.insert(*selected_it);
                    selected_it = selected.erase(selected_it);
                } else ++selected_it;
            }
        }

        if (node.ready) {
            dependencies.insert(key);
            if (visible && node.drawable) {
                if (visited.insert(key).second) selected.insert(key);
            } else if (!visible) {
                retained.insert(key);
            }
            return true;
        }
        unresolved.insert(key);
        return false;
    };
    for (const auto & root : roots) publish(root, false);

    std::unordered_set<Key, GigaVoxelLFCNodeKeyHash> suppressed_external;
    // Suppression is derived only from the final selection. An ancestor that was
    // selected tentatively and then rolled back cannot hide exact geometry.
    for (const auto & key : selected) {
        const auto external = external_by_ancestor.find(key);
        if (external != external_by_ancestor.end()) {
            suppressed_external.insert(external->second.begin(), external->second.end());
        }
    }

    result.selected.assign(selected.begin(), selected.end());
    result.retained.assign(retained.begin(), retained.end());
    result.unresolved.assign(unresolved.begin(), unresolved.end());
    result.suppressed_external.assign(suppressed_external.begin(), suppressed_external.end());
    result.dependencies.assign(dependencies.begin(), dependencies.end());
    std::sort(result.selected.begin(), result.selected.end(), KeyLess);
    std::sort(result.retained.begin(), result.retained.end(), KeyLess);
    std::sort(result.unresolved.begin(), result.unresolved.end(), KeyLess);
    std::sort(result.suppressed_external.begin(), result.suppressed_external.end(), KeyLess);
    std::sort(result.dependencies.begin(), result.dependencies.end(), KeyLess);
    return result;
}

GigaVoxelLFCResolveResult ResolveGigaVoxelLFCCoverage(
    std::span<const GigaVoxelLFCResolverNode> nodes,
    std::span<const GigaVoxelLFCNodeKey> previous_selection,
    const std::array<float, kGigaVoxelLFCMaxLevel + 1> & split_distances,
    float hysteresis, const GigaVoxelLFCView & view) {
    const auto target = ResolveGigaVoxelLFCTargetCoverage(
        nodes, previous_selection, split_distances, hysteresis, view);
    return ResolveGigaVoxelLFCPublishedCoverage(target, nodes, view);
}

MI_NAMESPACE_END
