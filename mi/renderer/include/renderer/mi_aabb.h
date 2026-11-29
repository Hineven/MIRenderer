/*
 * Created: 2025/7/30
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MI_AABB_H
#define MI_AABB_H
#include <renderer/mi_renderer_fwd.h>
#include <renderer/mi_transform.h>
MI_NAMESPACE_BEGIN

struct WorldAABB;

// Local or render-space bounds. Authoritative world bounds use WorldAABB so
// their magnitude is not rounded to float before culling or reprojection.
struct AABB {
    glm::vec3 min {INFINITY};
    glm::vec3 max {-INFINITY};

    AABB() = default;
    AABB(const glm::vec3 &min, const glm::vec3 &max) : min(min), max(max) {}

    FORCEINLINE bool IsValid() const {
        return min.x <= max.x && min.y <= max.y && min.z <= max.z;
    }

    FORCEINLINE glm::vec3 GetCenter() const {
        return (min + max) * 0.5f;
    }

    FORCEINLINE static AABB Empty() {
        return {};
    }

    FORCEINLINE static AABB Merge (const AABB &a, const AABB &b) {
        return AABB(
            glm::min(a.min, b.min),
            glm::max(a.max, b.max)
        );
    }

    FORCEINLINE static AABB FromCenterAndHalfSize(const glm::vec3 &center, const glm::vec3 &half_size) {
        return AABB(
            center - half_size,
            center + half_size
        );
    }

    FORCEINLINE AABB Transformed (const glm::mat4x3 & matrix) const {
        glm::vec3 corners[8] = {
            {min.x, min.y, min.z},
            {min.x, min.y, max.z},
            {min.x, max.y, min.z},
            {min.x, max.y, max.z},
            {max.x, min.y, min.z},
            {max.x, min.y, max.z},
            {max.x, max.y, min.z},
            {max.x, max.y, max.z},
        };
        AABB result = Empty();
        for (int i=0;i<8;i++) {
            glm::vec3 transformed_corner = matrix * glm::vec4(corners[i], 1.0f);
            result.Encapsulate(transformed_corner);
        }
        return result;
    }

    FORCEINLINE WorldAABB Transformed (const Transform & transform) const;

    FORCEINLINE void Encapsulate (const glm::vec3 & point) {
        min = glm::min(min, point);
        max = glm::max(max, point);
    }
    FORCEINLINE void Encapsulate (const AABB & box) {
        min = glm::min(min, box.min);
        max = glm::max(max, box.max);
    }
};

struct WorldAABB {
    glm::dvec3 min {INFINITY};
    glm::dvec3 max {-INFINITY};

    WorldAABB() = default;
    WorldAABB(const glm::dvec3 & min, const glm::dvec3 & max) : min(min), max(max) {}
    FORCEINLINE WorldAABB(const AABB & bounds)
        : min(glm::dvec3(bounds.min)), max(glm::dvec3(bounds.max)) {}

    FORCEINLINE bool IsValid() const {
        return min.x <= max.x && min.y <= max.y && min.z <= max.z;
    }

    FORCEINLINE glm::dvec3 GetCenter() const {
        return (min + max) * 0.5;
    }

    FORCEINLINE static WorldAABB Empty() {
        return {};
    }

    FORCEINLINE static WorldAABB Merge(const WorldAABB & a, const WorldAABB & b) {
        return {glm::min(a.min, b.min), glm::max(a.max, b.max)};
    }

    FORCEINLINE WorldAABB Transformed(const glm::dmat4x3 & matrix) const {
        const glm::dvec3 corners[8] = {
            {min.x, min.y, min.z},
            {min.x, min.y, max.z},
            {min.x, max.y, min.z},
            {min.x, max.y, max.z},
            {max.x, min.y, min.z},
            {max.x, min.y, max.z},
            {max.x, max.y, min.z},
            {max.x, max.y, max.z},
        };
        WorldAABB result = Empty();
        for (const auto & corner : corners) {
            result.Encapsulate(matrix * glm::dvec4(corner, 1.0));
        }
        return result;
    }

    FORCEINLINE WorldAABB Transformed(const Transform & transform) const {
        return Transformed(transform.GetToWorldTransformMatrix());
    }

    FORCEINLINE WorldAABB Translated(const glm::dvec3 & translation) const {
        return {min + translation, max + translation};
    }

    // Subtract in double before narrowing into the GPU's render-space bounds.
    FORCEINLINE AABB ToRender(const glm::dvec3 & render_origin) const {
        return {glm::vec3(min - render_origin), glm::vec3(max - render_origin)};
    }

    FORCEINLINE AABB ToRender(const glm::ivec3 & render_base) const {
        return ToRender(glm::dvec3(render_base));
    }

    FORCEINLINE void Encapsulate(const glm::dvec3 & point) {
        min = glm::min(min, point);
        max = glm::max(max, point);
    }

    FORCEINLINE void Encapsulate(const WorldAABB & box) {
        min = glm::min(min, box.min);
        max = glm::max(max, box.max);
    }
};

FORCEINLINE WorldAABB AABB::Transformed(const Transform & transform) const {
    return WorldAABB(*this).Transformed(transform);
}

MI_NAMESPACE_END
#endif //MI_AABB_H
