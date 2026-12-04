/*
 * Created: 2026/11/23
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <renderer/mi_giga_voxel_lod.h>

#include <algorithm>
#include <cmath>
#include <limits>

MI_NAMESPACE_BEGIN

namespace {

int32_t FloorDiv(int32_t value, int32_t divisor) {
    const int32_t quotient = value / divisor;
    const int32_t remainder = value % divisor;
    return quotient - (remainder < 0 ? 1 : 0);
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
// Frustum view preparation and test
// =============================================================================

GigaVoxelLFCView PrepareGigaVoxelLFCView(const GigaVoxelLFCView & view) {
    GigaVoxelLFCView prepared = view;
    prepared.frustum_basis_valid = false;
    if (glm::dot(view.forward, view.forward) < 1e-8f) return prepared;
    prepared.frustum_forward = glm::normalize(view.forward);
    prepared.frustum_right = glm::cross(prepared.frustum_forward, view.up);
    if (glm::dot(prepared.frustum_right, prepared.frustum_right) < 1e-8f) {
        prepared.frustum_right = glm::cross(prepared.frustum_forward, glm::vec3(0.0f, 0.0f, 1.0f));
    }
    prepared.frustum_right = glm::normalize(prepared.frustum_right);
    prepared.frustum_up = glm::normalize(glm::cross(prepared.frustum_right, prepared.frustum_forward));
    prepared.frustum_basis_valid = true;
    return prepared;
}

bool IsGigaVoxelLFCAABBVisible(const AABB & box, const GigaVoxelLFCView & view) {
    return IsAABBVisible(box, view);
}

MI_NAMESPACE_END
