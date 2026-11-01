/*
 * Created: 2026/11/01
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_GAMEPLAY_ENTITY_H
#define MACROMC_GAMEPLAY_ENTITY_H

#include <cmath>
#include <cstdint>

#include <glm/glm.hpp>

#include "macromc/macromc.h"

MACROMC_NAMESPACE_BEGIN
namespace gameplay {

using EntityId = uint32_t;
inline constexpr EntityId kInvalidEntityId = 0;

// =============================================================================
// Entity: the minimal spatial thing gameplay can own.
//
// Position is world-space and double-precision (large worlds; the renderer
// converts to float when building the camera snapshot). Rotation is a
// yaw/pitch pair: enough for a camera or a block-game character, which never
// rolls. Yaw is around +Y and 0 faces -Z; pitch is positive looking up.
//
// This is deliberately not an ECS. Derive from it when a concrete entity type
// needs behavior; keep the state here so movement, saving and replication all
// read one representation.
// =============================================================================
class Entity {
public:
    Entity() = default;
    explicit Entity(EntityId id) : id_(id) {}
    virtual ~Entity() = default;

    EntityId GetId() const { return id_; }

    const glm::dvec3& GetPosition() const { return position_; }
    void SetPosition(const glm::dvec3& position) { position_ = position; }

    float GetYaw() const { return yaw_; }
    float GetPitch() const { return pitch_; }
    void SetRotation(float yaw, float pitch) {
        yaw_ = yaw;
        pitch_ = pitch;
    }

    // Unit basis derived from the yaw/pitch rotation. Right is horizontal.
    glm::vec3 GetForward() const {
        const float cp = std::cos(pitch_);
        return glm::vec3(cp * std::sin(yaw_), std::sin(pitch_), -cp * std::cos(yaw_));
    }
    glm::vec3 GetRight() const {
        return glm::vec3(std::cos(yaw_), 0.0f, std::sin(yaw_));
    }

protected:
    EntityId id_ = kInvalidEntityId;
    glm::dvec3 position_ {0.0};
    float yaw_ = 0.0f;
    float pitch_ = 0.0f;
};

} // namespace gameplay
MACROMC_NAMESPACE_END

#endif // MACROMC_GAMEPLAY_ENTITY_H
