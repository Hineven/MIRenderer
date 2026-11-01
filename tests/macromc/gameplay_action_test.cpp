/*
 * Created: 2026/11/01
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <gtest/gtest.h>

#include "input/gameplay_action.h"

using namespace macromc;
using namespace macromc::input;

namespace {

GameplayInput KeyDownEvent(Key key) {
    GameplayInput input;
    input.keys_down[static_cast<size_t>(key)] = true;
    input.key_events.push_back(KeyEvent{key, true, false});
    return input;
}

GameplayInput KeyHeld(Key key) {
    GameplayInput input;
    input.keys_down[static_cast<size_t>(key)] = true;
    return input;
}

GameplayInput KeyUpEvent(Key key) {
    GameplayInput input;
    input.key_events.push_back(KeyEvent{key, false, false});
    return input;
}

GameplayInput MouseDownEvent(MouseButton button) {
    GameplayInput input;
    input.buttons_down[static_cast<size_t>(button)] = true;
    input.button_events.push_back(ButtonEvent{button, true});
    return input;
}

} // namespace

TEST(GameplayActionTest, ValueTypes) {
    const ActionMap map = ActionMap::CreateDefault();
    EXPECT_EQ(map.GetValueType(GameplayAction::kMove), ActionValueType::kAxis2D);
    EXPECT_EQ(map.GetValueType(GameplayAction::kJump), ActionValueType::kDigital);
}

TEST(GameplayActionTest, DefaultMoveAxis) {
    const ActionMap map = ActionMap::CreateDefault();
    ActionState state;

    state.Update(KeyHeld(Key::kD), map);
    EXPECT_EQ(state.GetAxis(GameplayAction::kMove), glm::vec2(1.0f, 0.0f));

    GameplayInput diagonal = KeyHeld(Key::kD);
    diagonal.keys_down[static_cast<size_t>(Key::kW)] = true;
    state.Update(diagonal, map);
    EXPECT_EQ(state.GetAxis(GameplayAction::kMove), glm::vec2(1.0f, 1.0f));
    EXPECT_TRUE(state.IsDown(GameplayAction::kMove));

    // Opposite keys cancel the axis but the action still reads as held.
    GameplayInput cancel = KeyHeld(Key::kW);
    cancel.keys_down[static_cast<size_t>(Key::kS)] = true;
    state.Update(cancel, map);
    EXPECT_EQ(state.GetAxis(GameplayAction::kMove), glm::vec2(0.0f));
    EXPECT_TRUE(state.IsDown(GameplayAction::kMove));
}

TEST(GameplayActionTest, JumpPressIsAnEdge) {
    const ActionMap map = ActionMap::CreateDefault();
    ActionState state;

    state.Update(KeyDownEvent(Key::kSpace), map);
    EXPECT_TRUE(state.IsDown(GameplayAction::kJump));
    EXPECT_TRUE(state.WasPressed(GameplayAction::kJump));
    EXPECT_FALSE(state.WasReleased(GameplayAction::kJump));

    // Held across a tick without new events: down, but no repeated press.
    state.Update(KeyHeld(Key::kSpace), map);
    EXPECT_TRUE(state.IsDown(GameplayAction::kJump));
    EXPECT_FALSE(state.WasPressed(GameplayAction::kJump));

    state.Update(KeyUpEvent(Key::kSpace), map);
    EXPECT_FALSE(state.IsDown(GameplayAction::kJump));
    EXPECT_TRUE(state.WasReleased(GameplayAction::kJump));
    EXPECT_FALSE(state.WasPressed(GameplayAction::kJump));
}

TEST(GameplayActionTest, AutoRepeatDoesNotPressAgain) {
    const ActionMap map = ActionMap::CreateDefault();
    ActionState state;

    GameplayInput repeat;
    repeat.keys_down[static_cast<size_t>(Key::kSpace)] = true;
    repeat.key_events.push_back(KeyEvent{Key::kSpace, true, true});
    state.Update(repeat, map);
    EXPECT_TRUE(state.IsDown(GameplayAction::kJump));
    EXPECT_FALSE(state.WasPressed(GameplayAction::kJump));
}

TEST(GameplayActionTest, RebindReplacesOldKey) {
    ActionMap map = ActionMap::CreateDefault();
    ActionState state;

    map.Bind(GameplayAction::kJump, PhysicalInput::FromKey(Key::kJ));
    ASSERT_EQ(map.GetBindings(GameplayAction::kJump).size(), 1u);

    state.Update(KeyDownEvent(Key::kSpace), map);
    EXPECT_FALSE(state.IsDown(GameplayAction::kJump));

    state.Update(KeyDownEvent(Key::kJ), map);
    EXPECT_TRUE(state.IsDown(GameplayAction::kJump));
    EXPECT_TRUE(state.WasPressed(GameplayAction::kJump));
}

TEST(GameplayActionTest, AlternativeBindingsAndSlots) {
    ActionMap map = ActionMap::CreateDefault();
    ActionState state;

    map.AddBinding(GameplayAction::kJump, PhysicalInput::FromKey(Key::kUp));
    ASSERT_EQ(map.GetBindings(GameplayAction::kJump).size(), 2u);

    state.Update(KeyDownEvent(Key::kUp), map);
    EXPECT_TRUE(state.IsDown(GameplayAction::kJump));

    map.SetBindingInput(GameplayAction::kJump, 1, PhysicalInput::FromKey(Key::kPageUp));
    EXPECT_EQ(map.GetBindings(GameplayAction::kJump)[1].input,
              PhysicalInput::FromKey(Key::kPageUp));
    state.Update(KeyDownEvent(Key::kUp), map);
    EXPECT_FALSE(state.IsDown(GameplayAction::kJump));

    map.RemoveBinding(GameplayAction::kJump, 0);  // drop Space
    map.RemoveBinding(GameplayAction::kJump, 0);  // drop PageUp
    EXPECT_TRUE(map.GetBindings(GameplayAction::kJump).empty());
    state.Update(KeyDownEvent(Key::kPageUp), map);
    EXPECT_FALSE(state.IsDown(GameplayAction::kJump));
}

TEST(GameplayActionTest, MouseButtonsDriveActions) {
    const ActionMap map = ActionMap::CreateDefault();
    ActionState state;

    state.Update(MouseDownEvent(MouseButton::kLeft), map);
    EXPECT_TRUE(state.IsDown(GameplayAction::kAttack));
    EXPECT_TRUE(state.WasPressed(GameplayAction::kAttack));
    EXPECT_FALSE(state.IsDown(GameplayAction::kUse));

    state.Update(MouseDownEvent(MouseButton::kRight), map);
    EXPECT_TRUE(state.IsDown(GameplayAction::kUse));
    EXPECT_FALSE(state.IsDown(GameplayAction::kAttack));
}

TEST(GameplayActionTest, UnboundActionIsInert) {
    ActionMap map = ActionMap::CreateDefault();
    ActionState state;

    map.UnbindAll(GameplayAction::kUse);
    state.Update(MouseDownEvent(MouseButton::kRight), map);
    EXPECT_FALSE(state.IsDown(GameplayAction::kUse));
    EXPECT_FALSE(state.WasPressed(GameplayAction::kUse));
}

TEST(GameplayActionTest, OutOfRangeEditsAreNoOps) {
    ActionMap map = ActionMap::CreateDefault();
    EXPECT_NO_THROW(map.RemoveBinding(GameplayAction::kJump, 99));
    EXPECT_NO_THROW(map.SetBindingInput(GameplayAction::kJump, 99, PhysicalInput::FromKey(Key::kJ)));
    EXPECT_EQ(map.GetBindings(GameplayAction::kJump).size(), 1u);
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
