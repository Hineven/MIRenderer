/*
 * Created: 2026/11/01
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <cmath>
#include <initializer_list>

#include <gtest/gtest.h>

#include "gameplay/player_entity.h"

using namespace macromc;
using namespace macromc::gameplay;
using namespace macromc::input;

namespace {

ActionState MakeActions(std::initializer_list<Key> held) {
    const ActionMap map = ActionMap::CreateDefault();
    GameplayInput input;
    for (Key key : held) {
        input.keys_down[static_cast<size_t>(key)] = true;
    }
    ActionState state;
    state.Update(input, map);
    return state;
}

constexpr float kDt = 0.1f;  // PlayerEntity clamps large dt; keep tests inside it

} // namespace

TEST(PlayerEntityTest, LookUpdatesYawAndPitch) {
    PlayerEntity player(1);
    const auto sensitivity = player.GetConfig().look_sensitivity;

    player.ApplyLook(glm::vec2(100.0f, 0.0f));
    EXPECT_NEAR(player.GetYaw(), 100.0f * sensitivity, 1e-6f);
    EXPECT_NEAR(player.GetPitch(), 0.0f, 1e-6f);

    player.ApplyLook(glm::vec2(0.0f, 100.0f));
    EXPECT_NEAR(player.GetPitch(), -100.0f * sensitivity, 1e-6f);
}

TEST(PlayerEntityTest, PitchIsClamped) {
    PlayerEntity player(1);
    const float max_pitch = player.GetConfig().max_pitch;

    player.ApplyLook(glm::vec2(0.0f, 100000.0f));
    EXPECT_NEAR(player.GetPitch(), -max_pitch, 1e-6f);

    player.ApplyLook(glm::vec2(0.0f, -200000.0f));
    EXPECT_NEAR(player.GetPitch(), max_pitch, 1e-6f);

    player.SetViewAngles(0.0f, 10.0f);
    EXPECT_NEAR(player.GetPitch(), max_pitch, 1e-6f);
}

TEST(PlayerEntityTest, ForwardAndRightFollowYaw) {
    PlayerEntity player(1);

    player.SetViewAngles(0.0f, 0.0f);
    EXPECT_NEAR(player.GetForward().x, 0.0f, 1e-6f);
    EXPECT_NEAR(player.GetForward().y, 0.0f, 1e-6f);
    EXPECT_NEAR(player.GetForward().z, -1.0f, 1e-6f);
    EXPECT_NEAR(player.GetRight().x, 1.0f, 1e-6f);
    EXPECT_NEAR(player.GetRight().z, 0.0f, 1e-6f);

    player.SetViewAngles(glm::radians(90.0f), 0.0f);
    EXPECT_NEAR(player.GetForward().x, 1.0f, 1e-6f);
    EXPECT_NEAR(player.GetForward().z, 0.0f, 1e-6f);
    EXPECT_NEAR(player.GetRight().x, 0.0f, 1e-6f);
    EXPECT_NEAR(player.GetRight().z, 1.0f, 1e-6f);
}

TEST(PlayerEntityTest, MoveForwardAndStrafe) {
    PlayerEntity player(1);
    const float distance = player.GetConfig().fly_speed * kDt;

    player.SetViewAngles(0.0f, 0.0f);
    player.Update(MakeActions({Key::kW}), glm::vec2(0.0f), kDt);
    EXPECT_NEAR(player.GetPosition().z, -distance, 1e-5f);
    EXPECT_NEAR(player.GetPosition().x, 0.0f, 1e-6f);

    player.SetPosition(glm::dvec3(0.0));
    player.Update(MakeActions({Key::kD}), glm::vec2(0.0f), kDt);
    EXPECT_NEAR(player.GetPosition().x, distance, 1e-5f);
    EXPECT_NEAR(player.GetPosition().z, 0.0f, 1e-6f);
}

TEST(PlayerEntityTest, VerticalMovement) {
    PlayerEntity player(1);
    const float distance = player.GetConfig().fly_speed * kDt;

    player.Update(MakeActions({Key::kSpace}), glm::vec2(0.0f), kDt);
    EXPECT_NEAR(player.GetPosition().y, distance, 1e-5f);

    player.SetPosition(glm::dvec3(0.0));
    player.Update(MakeActions({Key::kLeftShift}), glm::vec2(0.0f), kDt);
    EXPECT_NEAR(player.GetPosition().y, -distance, 1e-5f);
}

TEST(PlayerEntityTest, SprintMultipliesSpeed) {
    PlayerEntity player(1);
    const float distance =
        player.GetConfig().fly_speed * player.GetConfig().sprint_multiplier * kDt;

    player.Update(MakeActions({Key::kW, Key::kLeftCtrl}), glm::vec2(0.0f), kDt);
    EXPECT_NEAR(player.GetPosition().z, -distance, 1e-5f);
}

TEST(PlayerEntityTest, DiagonalMovementIsNormalized) {
    PlayerEntity player(1);
    const float distance = player.GetConfig().fly_speed * kDt;

    player.Update(MakeActions({Key::kW, Key::kD}), glm::vec2(0.0f), kDt);
    const double travelled = glm::length(player.GetPosition());
    EXPECT_NEAR(travelled, distance, 1e-5f);
}

TEST(PlayerEntityTest, ZeroInputKeepsPlayerStill) {
    PlayerEntity player(1);
    player.SetPosition(glm::dvec3(3.0, 4.0, 5.0));
    player.Update(MakeActions({}), glm::vec2(0.0f), kDt);
    EXPECT_EQ(player.GetPosition(), glm::dvec3(3.0, 4.0, 5.0));
}

TEST(PlayerEntityTest, LargeDtIsClamped) {
    PlayerEntity player(1);
    // 1 second would be speed * 1.0; the clamp caps it at 0.1 s of travel.
    player.Update(MakeActions({Key::kW}), glm::vec2(0.0f), 1.0f);
    const double clamped = player.GetConfig().fly_speed * 0.1f;
    EXPECT_NEAR(std::abs(player.GetPosition().z), clamped, 1e-4f);
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
