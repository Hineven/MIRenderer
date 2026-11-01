/*
 * Created: 2026/11/01
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "input/gameplay_action.h"

MACROMC_NAMESPACE_BEGIN
namespace input {

namespace {
size_t Index(GameplayAction action) {
    return static_cast<size_t>(action);
}
bool Valid(GameplayAction action) {
    return static_cast<size_t>(action) < kGameplayActionCount;
}
} // namespace

// =============================================================================
// PhysicalInput
// =============================================================================

bool PhysicalInput::IsDown(const GameplayInput& input) const {
    if (device == Device::kKey) return input.KeyDown(key);
    return input.ButtonDown(button);
}

bool PhysicalInput::IsPressed(const GameplayInput& input) const {
    if (device == Device::kKey) return input.KeyPressed(key);
    return input.ButtonPressed(button);
}

bool PhysicalInput::IsReleased(const GameplayInput& input) const {
    if (device == Device::kKey) return input.KeyReleased(key);
    return input.ButtonReleased(button);
}

// =============================================================================
// ActionMap
// =============================================================================

ActionMap::ActionMap() {
    types_.fill(ActionValueType::kDigital);
    types_[Index(GameplayAction::kMove)] = ActionValueType::kAxis2D;
}

ActionMap ActionMap::CreateDefault() {
    ActionMap map;

    // Move = (right, forward). Diagonals sum to (1,1); the consumer normalizes.
    map.AddBinding(GameplayAction::kMove, PhysicalInput::FromKey(Key::kW), glm::vec2(0.0f, 1.0f));
    map.AddBinding(GameplayAction::kMove, PhysicalInput::FromKey(Key::kS), glm::vec2(0.0f, -1.0f));
    map.AddBinding(GameplayAction::kMove, PhysicalInput::FromKey(Key::kA), glm::vec2(-1.0f, 0.0f));
    map.AddBinding(GameplayAction::kMove, PhysicalInput::FromKey(Key::kD), glm::vec2(1.0f, 0.0f));

    map.AddBinding(GameplayAction::kJump, PhysicalInput::FromKey(Key::kSpace));
    map.AddBinding(GameplayAction::kSneak, PhysicalInput::FromKey(Key::kLeftShift));
    map.AddBinding(GameplayAction::kSprint, PhysicalInput::FromKey(Key::kLeftCtrl));
    map.AddBinding(GameplayAction::kAttack, PhysicalInput::FromMouse(MouseButton::kLeft));
    map.AddBinding(GameplayAction::kUse, PhysicalInput::FromMouse(MouseButton::kRight));
    return map;
}

void ActionMap::Bind(GameplayAction action, PhysicalInput input, glm::vec2 scale) {
    if (!Valid(action)) return;
    auto& list = bindings_[Index(action)];
    list.clear();
    list.push_back(ActionBinding{input, scale});
}

void ActionMap::AddBinding(GameplayAction action, PhysicalInput input, glm::vec2 scale) {
    if (!Valid(action)) return;
    bindings_[Index(action)].push_back(ActionBinding{input, scale});
}

void ActionMap::RemoveBinding(GameplayAction action, size_t index) {
    if (!Valid(action)) return;
    auto& list = bindings_[Index(action)];
    if (index >= list.size()) return;
    list.erase(list.begin() + static_cast<std::ptrdiff_t>(index));
}

void ActionMap::SetBindingInput(GameplayAction action, size_t index, PhysicalInput input) {
    if (!Valid(action)) return;
    auto& list = bindings_[Index(action)];
    if (index >= list.size()) return;
    list[index].input = input;
}

void ActionMap::UnbindAll(GameplayAction action) {
    if (!Valid(action)) return;
    bindings_[Index(action)].clear();
}

void ActionMap::Clear() {
    for (auto& list : bindings_) list.clear();
}

// =============================================================================
// ActionState
// =============================================================================

void ActionState::Reset() {
    entries_.fill(Entry{});
}

void ActionState::Update(const GameplayInput& input, const ActionMap& map) {
    entries_.fill(Entry{});
    for (size_t i = 0; i < kGameplayActionCount; ++i) {
        const auto action = static_cast<GameplayAction>(i);
        Entry& entry = entries_[i];
        for (const auto& binding : map.GetBindings(action)) {
            if (binding.input.IsDown(input)) {
                entry.down = true;
                entry.axis += binding.scale;
            }
            if (binding.input.IsPressed(input)) entry.pressed = true;
            if (binding.input.IsReleased(input)) entry.released = true;
        }
    }
}

bool ActionState::IsDown(GameplayAction action) const {
    return Valid(action) && entries_[Index(action)].down;
}

bool ActionState::WasPressed(GameplayAction action) const {
    return Valid(action) && entries_[Index(action)].pressed;
}

bool ActionState::WasReleased(GameplayAction action) const {
    return Valid(action) && entries_[Index(action)].released;
}

glm::vec2 ActionState::GetAxis(GameplayAction action) const {
    if (!Valid(action)) return glm::vec2(0.0f);
    return entries_[Index(action)].axis;
}

} // namespace input
MACROMC_NAMESPACE_END
