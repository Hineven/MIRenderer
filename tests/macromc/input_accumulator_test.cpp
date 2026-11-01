/*
 * Created: 2026/11/01
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <gtest/gtest.h>

#include "input/input_accumulator.h"

using namespace macromc;
using namespace macromc::input;

TEST(InputAccumulatorTest, HeldStatePersistsAcrossEmptyConsume) {
    InputAccumulator acc;
    acc.PushKey(Key::kW, true);

    auto first = acc.ConsumeGameplay();
    EXPECT_TRUE(first.KeyDown(Key::kW));
    EXPECT_TRUE(first.KeyPressed(Key::kW));
    ASSERT_EQ(first.key_events.size(), 1u);

    // No new events, key still physically down: held state must persist and no
    // press edge may be fabricated.
    auto second = acc.ConsumeGameplay();
    EXPECT_TRUE(second.KeyDown(Key::kW));
    EXPECT_FALSE(second.KeyPressed(Key::kW));
    EXPECT_TRUE(second.key_events.empty());

    acc.PushKey(Key::kW, false);
    auto release = acc.ConsumeGameplay();
    EXPECT_FALSE(release.KeyDown(Key::kW));
    EXPECT_TRUE(release.KeyReleased(Key::kW));
    EXPECT_FALSE(release.KeyPressed(Key::kW));
}

TEST(InputAccumulatorTest, PressAndReleaseBetweenConsumesAreDeliveredOnce) {
    InputAccumulator acc;
    acc.PushKey(Key::kSpace, true);
    acc.PushKey(Key::kSpace, false);

    auto tick = acc.ConsumeGameplay();
    EXPECT_TRUE(tick.KeyPressed(Key::kSpace));
    EXPECT_TRUE(tick.KeyReleased(Key::kSpace));
    EXPECT_FALSE(tick.KeyDown(Key::kSpace));
    ASSERT_EQ(tick.key_events.size(), 2u);

    auto next = acc.ConsumeGameplay();
    EXPECT_TRUE(next.key_events.empty());
    EXPECT_FALSE(next.KeyPressed(Key::kSpace));
}

TEST(InputAccumulatorTest, AutoRepeatIsNotAPressEdge) {
    InputAccumulator acc;
    acc.PushKey(Key::kW, true, false);
    acc.PushKey(Key::kW, true, true);

    auto tick = acc.ConsumeGameplay();
    EXPECT_TRUE(tick.KeyDown(Key::kW));
    EXPECT_TRUE(tick.KeyPressed(Key::kW));
    ASSERT_EQ(tick.key_events.size(), 2u);
    EXPECT_FALSE(tick.key_events[0].repeat);
    EXPECT_TRUE(tick.key_events[1].repeat);
}

TEST(InputAccumulatorTest, ViewDeltaAccumulatesAndResets) {
    InputAccumulator acc;
    acc.PushLookDelta(glm::vec2(3.0f, 4.0f));
    acc.PushLookDelta(glm::vec2(1.0f, -1.0f));

    auto frame = acc.ConsumeViewDelta();
    EXPECT_EQ(frame.look, glm::vec2(4.0f, 3.0f));

    auto next = acc.ConsumeViewDelta();
    EXPECT_EQ(next.look, glm::vec2(0.0f));
}

TEST(InputAccumulatorTest, ViewAndGameplayChannelsAreIndependent) {
    InputAccumulator acc;
    acc.PushLookDelta(glm::vec2(10.0f, 0.0f));
    acc.PushKey(Key::kA, true);

    // Consuming one channel must not steal from the other.
    auto tick = acc.ConsumeGameplay();
    EXPECT_TRUE(tick.KeyDown(Key::kA));
    EXPECT_EQ(acc.ConsumeViewDelta().look, glm::vec2(10.0f, 0.0f));
}

TEST(InputAccumulatorTest, ScrollIsDeliveredToGameplay) {
    InputAccumulator acc;
    acc.PushScroll(glm::vec2(0.0f, 1.0f));
    acc.PushScroll(glm::vec2(0.0f, 2.0f));

    auto tick = acc.ConsumeGameplay();
    EXPECT_EQ(tick.scroll, glm::vec2(0.0f, 3.0f));

    auto next = acc.ConsumeGameplay();
    EXPECT_EQ(next.scroll, glm::vec2(0.0f));
}

TEST(InputAccumulatorTest, ButtonsTrackHeldStateAndEdges) {
    InputAccumulator acc;
    acc.PushButton(MouseButton::kRight, true);

    auto press = acc.ConsumeGameplay();
    EXPECT_TRUE(press.ButtonDown(MouseButton::kRight));
    EXPECT_TRUE(press.ButtonPressed(MouseButton::kRight));
    ASSERT_EQ(press.button_events.size(), 1u);

    auto held = acc.ConsumeGameplay();
    EXPECT_TRUE(held.ButtonDown(MouseButton::kRight));
    EXPECT_FALSE(held.ButtonPressed(MouseButton::kRight));

    acc.PushButton(MouseButton::kRight, false);
    auto release = acc.ConsumeGameplay();
    EXPECT_FALSE(release.ButtonDown(MouseButton::kRight));
    EXPECT_TRUE(release.ButtonReleased(MouseButton::kRight));
}

TEST(InputAccumulatorTest, DisabledGameplayDropsEdgesButKeepsPhysicalState) {
    InputAccumulator acc;
    acc.PushKey(Key::kW, true);
    acc.PushButton(MouseButton::kLeft, true);
    acc.PushScroll(glm::vec2(0.0f, 1.0f));

    acc.SetGameplayEnabled(false);
    auto ignored = acc.ConsumeGameplay();
    EXPECT_TRUE(ignored.Empty());
    EXPECT_TRUE(ignored.key_events.empty());
    EXPECT_TRUE(ignored.button_events.empty());
    EXPECT_FALSE(ignored.KeyDown(Key::kW));

    // Physical state is still tracked for raw queries.
    EXPECT_TRUE(acc.IsKeyDown(Key::kW));
    EXPECT_TRUE(acc.IsButtonDown(MouseButton::kLeft));

    acc.SetGameplayEnabled(true);
    auto resumed = acc.ConsumeGameplay();
    // Held state is truthful, but the press made in UI mode must not replay.
    EXPECT_TRUE(resumed.KeyDown(Key::kW));
    EXPECT_TRUE(resumed.ButtonDown(MouseButton::kLeft));
    EXPECT_FALSE(resumed.KeyPressed(Key::kW));
    EXPECT_FALSE(resumed.ButtonPressed(MouseButton::kLeft));
    EXPECT_TRUE(resumed.key_events.empty());
    EXPECT_TRUE(resumed.button_events.empty());
    EXPECT_EQ(resumed.scroll, glm::vec2(0.0f));
}

TEST(InputAccumulatorTest, FocusLostClearsEverything) {
    InputAccumulator acc;
    acc.PushKey(Key::kW, true);
    acc.PushButton(MouseButton::kLeft, true);
    acc.PushScroll(glm::vec2(0.0f, 1.0f));
    acc.PushLookDelta(glm::vec2(5.0f, 5.0f));

    acc.OnFocusLost();

    auto tick = acc.ConsumeGameplay();
    EXPECT_TRUE(tick.Empty());
    EXPECT_FALSE(tick.KeyDown(Key::kW));
    EXPECT_FALSE(tick.ButtonDown(MouseButton::kLeft));
    EXPECT_EQ(acc.ConsumeViewDelta().look, glm::vec2(0.0f));
    EXPECT_FALSE(acc.IsKeyDown(Key::kW));
}

TEST(InputAccumulatorTest, UnknownKeysAreIgnored) {
    InputAccumulator acc;
    acc.PushKey(Key::kUnknown, true);
    acc.PushButton(MouseButton::kCount, true);

    auto tick = acc.ConsumeGameplay();
    EXPECT_TRUE(tick.Empty());
    EXPECT_TRUE(tick.key_events.empty());
    EXPECT_TRUE(tick.button_events.empty());
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
