/*
 * Created: 2026/11/01
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_GAMEPLAY_PLAYER_ENTITY_H
#define MACROMC_GAMEPLAY_PLAYER_ENTITY_H

#include "gameplay/entity.h"
#include "input/gameplay_action.h"

MACROMC_NAMESPACE_BEGIN
namespace gameplay {

// =============================================================================
// PlayerEntity: fly-camera player for the bring-up phase.
//
// No physics yet: Update() applies mouse look and free 6-DOF movement directly.
// Controls come from semantic actions:
//   Move action  -> horizontal fly (WASD)
//   Jump action  -> up (Space)
//   Sneak action -> down (LeftShift)
//   Sprint action-> speed multiplier (LeftCtrl)
//
// Update() is frame-rate driven (the caller decides when and how often), so the
// camera stays responsive and does not depend on the tick rate. When a real
// simulated player lands, this class can keep the state and delegate the input
// to a tick-driven controller.
// =============================================================================
class PlayerEntity : public Entity {
public:
    struct Config {
        float fly_speed = 12.0f;          // m/s
        float sprint_multiplier = 3.0f;
        float look_sensitivity = 0.0025f; // radians per mouse pixel
        float max_pitch = 1.5533430f;     // 89 degrees
    };

    PlayerEntity() = default;
    explicit PlayerEntity(EntityId id) : Entity(id) {}
    PlayerEntity(EntityId id, const Config& config) : Entity(id), config_(config) {}

    const Config& GetConfig() const { return config_; }
    void SetConfig(const Config& config) { config_ = config; }

    // Applies mouse look + movement for `dt` seconds. `look_pixels` is the raw
    // mouse displacement accumulated since the previous call.
    void Update(const input::ActionState& actions, glm::vec2 look_pixels, float dt);

    void ApplyLook(glm::vec2 look_pixels);

    // Same as Entity::SetRotation but clamps pitch to the camera limit so the
    // view cannot flip over.
    void SetViewAngles(float yaw, float pitch);

private:
    Config config_ {};
};

} // namespace gameplay
MACROMC_NAMESPACE_END

#endif // MACROMC_GAMEPLAY_PLAYER_ENTITY_H
