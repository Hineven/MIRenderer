/*
 * Created: 2025/4/13
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MI_TRANSFORM_H
#define MI_TRANSFORM_H
#include <glm/glm.hpp>
#include <glm/trigonometric.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/geometric.hpp>
#include <glm/gtc/quaternion.hpp>

#include <core/common.h>
MI_NAMESPACE_BEGIN

// Authoritative object-to-world transform. World translation remains double
// precision; the small linear part uses float because rotation and scale do not
// carry the large-world magnitude.
struct Transform {
    glm::dvec3 position {};
    // Axis angles (in radians)
    glm::vec3 rotation {};
    glm::vec3 scale {1.f};

    FORCEINLINE void Translate (const glm::dvec3 & translation) {
        position += translation;
    }

    FORCEINLINE Transform Translated (const glm::dvec3 & translation) const {
        Transform result = *this;
        result.position += translation;
        return result;
    }

    FORCEINLINE void Scale (const glm::vec3 & ext_scale) {
        this->scale *= ext_scale;
    }

    FORCEINLINE Transform Scaled (const glm::vec3 & ext_scale) const {
        Transform result = *this;
        result.scale *= ext_scale;
        return result;
    }

    // Integer world anchor. The supported world range is int32 meters.
    FORCEINLINE glm::ivec3 GetWorldBase() const {
        return glm::ivec3(glm::floor(position));
    }

    FORCEINLINE glm::mat4x3 GetToBaseTransformMatrix() const {
        const glm::mat4 scale_matrix = glm::scale(glm::mat4(1.0f), scale);
        const auto quat = glm::quat(rotation);
        glm::mat4 rotation_matrix = glm::mat3_cast(quat);
        rotation_matrix[3][3] = 1.f;
        const glm::vec3 residual(position - glm::dvec3(GetWorldBase()));
        return glm::mat4x3(glm::translate(glm::mat4(1.0f), residual)
            * rotation_matrix * scale_matrix);
    }

    FORCEINLINE glm::dmat4x3 GetToWorldTransformMatrix() const {
        const glm::dmat4 scale_matrix = glm::scale(glm::dmat4(1.0), glm::dvec3(scale));
        const auto quat = glm::quat(rotation);
        glm::dmat4 rotation_matrix = glm::dmat4(glm::mat3_cast(quat));
        rotation_matrix[3][3] = 1.0;
        const glm::dmat4 translation_matrix = glm::translate(glm::dmat4(1.0), position);
        return glm::dmat4x3(translation_matrix * rotation_matrix * scale_matrix);
    }

    FORCEINLINE glm::dmat4x3 GetToLocalTransformMatrix() const {
        const glm::dmat4 scale_matrix = glm::scale(glm::dmat4(1.0), 1.0 / glm::dvec3(scale));
        const auto quat = glm::quat(rotation);
        const glm::quat inv_quat = glm::conjugate(quat);
        glm::dmat4 rotation_matrix = glm::dmat4(glm::mat3_cast(inv_quat));
        rotation_matrix[3][3] = 1.0;
        const glm::dmat4 translation_matrix = glm::translate(glm::dmat4(1.0), -position);
        return glm::dmat4x3(scale_matrix * rotation_matrix * translation_matrix);
    }

    FORCEINLINE void Rotate (const glm::vec3 & euler_angles) {
        rotation += euler_angles;
    }

    FORCEINLINE Transform Rotated (const glm::vec3 & euler_angles) const {
        Transform result = *this;
        result.rotation += euler_angles;
        return result;
    }

    FORCEINLINE void RotateAbout (float angle, const glm::vec3 & axis) {
        glm::quat q = glm::angleAxis(angle, glm::normalize(axis));
        auto current = glm::quat(rotation);
        glm::quat result = q * current;
        rotation = glm::eulerAngles(result);
    }

    FORCEINLINE Transform RotatedAbout (float angle, const glm::vec3 & axis) const {
        glm::quat q = glm::angleAxis(angle, glm::normalize(axis));
        auto current = glm::quat(rotation);
        glm::quat result = q * current;
        Transform t = *this;
        t.rotation = glm::eulerAngles(result);
        return t;
    }

    FORCEINLINE static Transform Identity () {
        return Transform();
    }

    FORCEINLINE glm::dvec3 TransformPoint (const glm::dvec3 & point) const {
        const glm::dmat4x3 mat = GetToWorldTransformMatrix();
        return mat * glm::dvec4(point, 1.0);
    }

    static Transform FromMatrix (const glm::dmat4 & matrix);
    FORCEINLINE static Transform FromMatrix (const glm::mat4 & matrix) {
        return FromMatrix(glm::dmat4(matrix));
    }
};

// A renderable or chunk transform split at an integer world anchor. Subtracting
// world bases in int32 removes the large magnitude before any float conversion.
struct WorldBaseTransform {
    glm::ivec3 world_base {};
    glm::mat4x3 to_base_transform {1.0f};

    FORCEINLINE static WorldBaseTransform FromTransform(const Transform & transform) {
        return {transform.GetWorldBase(), transform.GetToBaseTransformMatrix()};
    }

    FORCEINLINE glm::mat4x3 GetToRenderTransformMatrix(const glm::ivec3 & render_base) const {
        glm::mat4x3 result = to_base_transform;
        result[3] += glm::vec3(world_base - render_base);
        return result;
    }

    bool operator == (const WorldBaseTransform &) const = default;
};

MI_NAMESPACE_END
#endif //MI_TRANSFORM_H
