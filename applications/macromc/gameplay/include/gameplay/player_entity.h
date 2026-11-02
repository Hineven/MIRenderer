/*
 * Created: 2026/11/01
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_GAMEPLAY_PLAYER_ENTITY_H
#define MACROMC_GAMEPLAY_PLAYER_ENTITY_H

#include "gameplay/entity.h"
#include "gameplay/player_intent.h"

MACROMC_NAMESPACE_BEGIN
namespace gameplay {

// =============================================================================
// PlayerEntity: fly-camera player for the bring-up phase.
//
// No physics: ApplyIntent() applies mouse look and free 6-DOF movement directly.
// Controls: Move = horizontal fly, vertical > 0 = up, vertical < 0 = down,
// sprint = speed multiplier. Driven per rendered frame by the caller.
// =============================================================================
class PlayerEntity : public Entity {
public:
    struct Config {
        float fly_speed = 12.0f;          // m/s
        float sprint_multiplier = 3.0f;
        float look_sensitivity = 0.0025f; // radians per mouse pixel
        float max_pitch = glm::radians(89.0f);
    };

    PlayerEntity() = default;
    explicit PlayerEntity(EntityId id) : Entity(id) {}
    PlayerEntity(EntityId id, const Config& config) : Entity(id), config_(config) {}

    const Config& GetConfig() const { return config_; }
    void SetConfig(const Config& config) { config_ = config; }

    // Applies the held part of `intent` for `dt` seconds. Call once per fixed
    // tick; records the previous position for render interpolation. Events
    // (press/release edges, scroll) are for the gameplay simulation, not the
    // fly camera.
    void ApplyIntent(const PlayerIntent& intent, float dt);

    // Teleports without interpolation.
    void SnapTo(const glm::dvec3& position);

    const glm::dvec3& GetPreviousPosition() const { return previous_position_; }
    // Position between the previous and current tick, alpha in [0, 1].
    glm::dvec3 GetInterpolatedPosition(float alpha) const;

    // Applies raw mouse displacement since the previous call.
    void ApplyLook(glm::vec2 look_pixels);

    // Entity::SetRotation with the pitch clamp applied.
    void SetViewAngles(float yaw, float pitch);

private:
    Config config_ {};
    glm::dvec3 previous_position_ {0.0};
};

} // namespace gameplay
MACROMC_NAMESPACE_END

#endif // MACROMC_GAMEPLAY_PLAYER_ENTITY_H
