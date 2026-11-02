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

void PlayerEntity::ApplyIntent(const PlayerIntent& intent, float dt) {
    previous_position_ = position_;

    glm::vec3 direction =
        GetForward() * intent.held.move.y + GetRight() * intent.held.move.x;
    direction.y += intent.held.vertical;
    if (glm::dot(direction, direction) < 1e-12f) return;

    direction = glm::normalize(direction);
    const float speed =
        config_.fly_speed * (intent.held.sprint ? config_.sprint_multiplier : 1.0f);
    const float clamped_dt = std::clamp(dt, 0.0f, kMaxUpdateDt);
    position_ += glm::dvec3(direction) * static_cast<double>(speed * clamped_dt);
}

void PlayerEntity::SnapTo(const glm::dvec3& position) {
    position_ = position;
    previous_position_ = position;
}

glm::dvec3 PlayerEntity::GetInterpolatedPosition(float alpha) const {
    const double t = std::clamp(static_cast<double>(alpha), 0.0, 1.0);
    return previous_position_ + (position_ - previous_position_) * t;
}

} // namespace gameplay
MACROMC_NAMESPACE_END
