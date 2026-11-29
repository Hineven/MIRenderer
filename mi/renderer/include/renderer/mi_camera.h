/*
 * Created: 2025/4/14
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MI_CAMERA_H
#define MI_CAMERA_H
#include "renderer/mi_renderer_fwd.h"
MI_NAMESPACE_BEGIN

struct Camera {
    glm::dvec3 position {};
    glm::dvec3 direction {0.0, 0.0, -1.0};
    glm::dvec3 up {0.0, 1.0, 0.0};

    // Radians
    double fov_Y {1.0};
    double near_plane {0.1};
    double far_plane {1000.0};

    FORCEINLINE bool operator == (const Camera & other) const {
        return position == other.position &&
               direction == other.direction &&
               up == other.up &&
               fov_Y == other.fov_Y &&
               near_plane == other.near_plane &&
               far_plane == other.far_plane;
    }

    FORCEINLINE glm::dvec3 GetRight () const {
        return glm::normalize(glm::cross(direction, up));
    }

    FORCEINLINE glm::dvec3 GetScaledRight (double aspect_ratio) const {
        return GetRight() * aspect_ratio * glm::tan(fov_Y * 0.5);
    }

    // Different from the 'up' member (which is essentially an indicator for up direction),
    // ortho_up is always perpendicular to direction and right.
    FORCEINLINE glm::dvec3 GetOrthoUp () const {
        return glm::normalize(glm::cross(GetRight(), direction));
    }

    // Returns ortho_up scaled by tan(fov_Y * 0.5)
    FORCEINLINE glm::dvec3 GetScaledUp () const {
        return GetOrthoUp() * glm::tan(fov_Y * 0.5);
    }

    // Map (film space) NDC to a direction in world space
    FORCEINLINE glm::dvec3 NDC2ToCameraDirectionUnnormalized (glm::dvec2 NDC2, double aspect) const {
        glm::dvec3 UnnormalizedDirection = GetScaledRight(aspect) * NDC2.x + GetScaledUp() * NDC2.y + direction;
        return UnnormalizedDirection;
    }

    FORCEINLINE double ZDepthToLinearDepth(double z) const
    {
        return far_plane * near_plane / (far_plane - z * (far_plane - near_plane));
    }

    FORCEINLINE double ReversedZDepthToLinearDepth(double reversed_z) const
    {
        return ZDepthToLinearDepth(1.0 - reversed_z);
    }

    FORCEINLINE glm::dvec3 RecoverWorldPositionNDC2(glm::dvec2 NDC2, double linear_depth, double aspect) const
    {
        return position + NDC2ToCameraDirectionUnnormalized(NDC2, aspect) * linear_depth;
    }
};

MI_NAMESPACE_END
#endif //MI_CAMERA_H
