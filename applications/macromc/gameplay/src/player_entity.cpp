/*
 * Created: 2026/11/01
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "gameplay/player_entity.h"

#include <algorithm>
#include <cmath>

#include <glm/geometric.hpp>

MACROMC_NAMESPACE_BEGIN
namespace gameplay {

namespace {
constexpr float kTwoPi = 6.28318530718f;
constexpr float kMaxUpdateDt = 0.1f;  // a long hitch must not teleport the camera
} // namespace

void PlayerEntity::ApplyLook(glm::vec2 look_pixels) {
    const float sensitivity = config_.look_sensitivity;
    yaw_ += look_pixels.x * sensitivity;
    // Keep yaw bounded so command output and saved state stay readable.
    yaw_ = std::remainder(yaw_, kTwoPi);
    pitch_ -= look_pixels.y * sensitivity;
    pitch_ = std::clamp(pitch_, -config_.max_pitch, config_.max_pitch);
}

void PlayerEntity::SetViewAngles(float yaw, float pitch) {
    yaw_ = std::remainder(yaw, kTwoPi);
    pitch_ = std::clamp(pitch, -config_.max_pitch, config_.max_pitch);
}

void PlayerEntity::Update(const input::ActionState& actions, glm::vec2 look_pixels, float dt) {
    ApplyLook(look_pixels);

    const glm::vec2 move = actions.GetAxis(input::GameplayAction::kMove);
    const float vertical =
        (actions.IsDown(input::GameplayAction::kJump) ? 1.0f : 0.0f) -
        (actions.IsDown(input::GameplayAction::kSneak) ? 1.0f : 0.0f);

    glm::vec3 direction = GetForward() * move.y + GetRight() * move.x;
    direction.y += vertical;
    if (glm::dot(direction, direction) < 1e-12f) return;

    direction = glm::normalize(direction);
    const bool sprint = actions.IsDown(input::GameplayAction::kSprint);
    const float speed = config_.fly_speed * (sprint ? config_.sprint_multiplier : 1.0f);
    const float clamped_dt = std::clamp(dt, 0.0f, kMaxUpdateDt);
    position_ += glm::dvec3(direction) * static_cast<double>(speed * clamped_dt);
}

} // namespace gameplay
MACROMC_NAMESPACE_END
