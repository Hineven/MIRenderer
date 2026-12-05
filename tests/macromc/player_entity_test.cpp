/*
 * Created: 2026/11/01
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <cmath>
#include <initializer_list>

#include <gtest/gtest.h>

#include "gameplay/hand_selector.h"
#include "gameplay/player_entity.h"

using namespace macromc;
using namespace macromc::gameplay;

namespace {

PlayerIntent MoveIntent(float right, float forward, bool sprint = false) {
    PlayerIntent intent;
    intent.held.move = glm::vec2(right, forward);
    intent.held.sprint = sprint;
    return intent;
}

PlayerIntent VerticalIntent(float vertical) {
    PlayerIntent intent;
    intent.held.vertical = vertical;
    return intent;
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
    player.ApplyIntent(MoveIntent(0.0f, 1.0f), kDt);
    EXPECT_NEAR(player.GetPosition().z, -distance, 1e-5f);
    EXPECT_NEAR(player.GetPosition().x, 0.0f, 1e-6f);

    player.SetPosition(glm::dvec3(0.0));
    player.ApplyIntent(MoveIntent(1.0f, 0.0f), kDt);
    EXPECT_NEAR(player.GetPosition().x, distance, 1e-5f);
    EXPECT_NEAR(player.GetPosition().z, 0.0f, 1e-6f);
}

TEST(PlayerEntityTest, VerticalMovement) {
    PlayerEntity player(1);
    const float distance = player.GetConfig().fly_speed * kDt;

    player.ApplyIntent(VerticalIntent(1.0f), kDt);
    EXPECT_NEAR(player.GetPosition().y, distance, 1e-5f);

    player.SetPosition(glm::dvec3(0.0));
    player.ApplyIntent(VerticalIntent(-1.0f), kDt);
    EXPECT_NEAR(player.GetPosition().y, -distance, 1e-5f);
}

TEST(PlayerEntityTest, SprintMultipliesSpeed) {
    PlayerEntity player(1);
    const float distance =
        player.GetConfig().fly_speed * player.GetConfig().sprint_multiplier * kDt;

    player.ApplyIntent(MoveIntent(0.0f, 1.0f, true), kDt);
    EXPECT_NEAR(player.GetPosition().z, -distance, 1e-5f);
}

TEST(PlayerEntityTest, DiagonalMovementIsNormalized) {
    PlayerEntity player(1);
    const float distance = player.GetConfig().fly_speed * kDt;

    player.ApplyIntent(MoveIntent(1.0f, 1.0f), kDt);
    const double travelled = glm::length(player.GetPosition());
    EXPECT_NEAR(travelled, distance, 1e-5f);
}

TEST(PlayerEntityTest, ZeroInputKeepsPlayerStill) {
    PlayerEntity player(1);
    player.SetPosition(glm::dvec3(3.0, 4.0, 5.0));
    player.ApplyIntent(PlayerIntent{}, kDt);
    EXPECT_EQ(player.GetPosition(), glm::dvec3(3.0, 4.0, 5.0));
}

TEST(PlayerEntityTest, LargeDtIsClamped) {
    PlayerEntity player(1);
    // 1 second would be speed * 1.0; the clamp caps it at 0.1 s of travel.
    player.ApplyIntent(MoveIntent(0.0f, 1.0f), 1.0f);
    const double clamped = player.GetConfig().fly_speed * 0.1f;
    EXPECT_NEAR(std::abs(player.GetPosition().z), clamped, 1e-4f);
}

// The hand holds one block of a list. The first one is held, a block joins by
// name through Select, and a block outside the list is refused.
TEST(HandSelectorTest, HoldsOneBlockOfItsList) {
    HandSelector hand({3u, 11u});
    EXPECT_EQ(hand.Current(), 3u);
    EXPECT_EQ(hand.Index(), 0u);
    EXPECT_TRUE(hand.Select(11u));
    EXPECT_EQ(hand.Current(), 11u);
    EXPECT_EQ(hand.Index(), 1u);
    EXPECT_FALSE(hand.Select(1u));
    EXPECT_EQ(hand.Current(), 11u);
}

// Stepping wraps around at both ends.
TEST(HandSelectorTest, StepWrapsAround) {
    HandSelector hand({3u, 11u, 1u});
    hand.Step(1);
    EXPECT_EQ(hand.Current(), 11u);
    hand.Step(-2);
    EXPECT_EQ(hand.Current(), 1u);
    hand.Step(7);
    EXPECT_EQ(hand.Current(), 3u);
}

// A wheel notch steps once. A fraction of a notch waits for the rest, and a
// notch back undoes a notch forward.
TEST(HandSelectorTest, ScrollStepsOncePerNotch) {
    HandSelector hand({3u, 11u, 1u});
    hand.Scroll(0.5f);
    EXPECT_EQ(hand.Current(), 3u);
    hand.Scroll(0.25f);
    EXPECT_EQ(hand.Current(), 3u);
    hand.Scroll(0.25f);
    EXPECT_EQ(hand.Current(), 11u);
    hand.Scroll(-1.0f);
    EXPECT_EQ(hand.Current(), 3u);
    hand.Scroll(2.5f);
    EXPECT_EQ(hand.Current(), 1u);
    hand.Scroll(0.5f);
    EXPECT_EQ(hand.Current(), 3u);
}

// An empty list holds nothing: the hand reads as air, which a placement
// refuses, and neither the wheel nor a step changes anything.
TEST(HandSelectorTest, AnEmptyListHoldsNothing) {
    HandSelector hand;
    EXPECT_EQ(hand.Current(), 0u);
    hand.Scroll(3.0f);
    hand.Step(1);
    EXPECT_EQ(hand.Current(), 0u);
    hand.SetBlocks({5u});
    EXPECT_EQ(hand.Current(), 5u);
    hand.Step(1);
    EXPECT_EQ(hand.Current(), 5u);
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
