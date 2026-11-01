/*
 * Created: 2026/11/01
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_INPUT_GAMEPLAY_ACTION_H
#define MACROMC_INPUT_GAMEPLAY_ACTION_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <glm/glm.hpp>

#include "input/input_types.h"

MACROMC_NAMESPACE_BEGIN
namespace input {

// =============================================================================
// Gameplay action layer.
//
// Gameplay code reads semantic actions (Move / Jump / Attack ...) and never a
// physical key. The mapping lives in ActionMap and is fully replaceable at
// runtime, which is what a rebinding UI edits.
//
// This is a deliberately small subset of Unreal's Enhanced Input: semantic
// actions + an editable binding table. No mapping contexts / priorities (the
// UI gate in InputAdapter already arbitrates), no modifier or trigger chains.
// Add those only when a concrete feature needs them.
// =============================================================================

// Append new actions at the end: the numeric value indexes the per-action state
// arrays and will be the stable id for saved bindings.
enum class GameplayAction : uint8_t {
    kMove = 0,   // Axis2D: .x = right, .y = forward
    kJump,
    kSneak,
    kSprint,
    kAttack,
    kUse,
    kCount
};

inline constexpr size_t kGameplayActionCount = static_cast<size_t>(GameplayAction::kCount);

enum class ActionValueType : uint8_t {
    kDigital,   // read with IsDown / WasPressed / WasReleased
    kAxis2D,    // read with GetAxis (digital actions also accumulate an axis, unused)
};

// One physical source. Keys and mouse buttons are kept distinct so a rebinding
// UI can present them side by side without a separate action type.
struct PhysicalInput {
    enum class Device : uint8_t { kKey, kMouseButton };

    Device device = Device::kKey;
    Key key = Key::kUnknown;
    MouseButton button = MouseButton::kLeft;

    static PhysicalInput FromKey(Key key) {
        PhysicalInput in;
        in.device = Device::kKey;
        in.key = key;
        return in;
    }
    static PhysicalInput FromMouse(MouseButton button) {
        PhysicalInput in;
        in.device = Device::kMouseButton;
        in.button = button;
        return in;
    }

    bool IsDown(const GameplayInput& input) const;
    bool IsPressed(const GameplayInput& input) const;
    bool IsReleased(const GameplayInput& input) const;

    bool operator==(const PhysicalInput&) const = default;
};

struct ActionBinding {
    PhysicalInput input;
    // Contribution while the physical input is held. Axis actions sum these;
    // digital actions only test "any binding down".
    glm::vec2 scale {1.0f, 0.0f};
};

// =============================================================================
// ActionMap: the rebindable table. Bindings are grouped per action so a UI can
// list/replace one slot at a time.
// =============================================================================
class ActionMap {
public:
    ActionMap();
    ~ActionMap() = default;

    // MC-like defaults: WASD / Space / Shift / Ctrl / LMB / RMB.
    static ActionMap CreateDefault();

    ActionValueType GetValueType(GameplayAction action) const {
        return types_[static_cast<size_t>(action)];
    }

    const std::vector<ActionBinding>& GetBindings(GameplayAction action) const {
        return bindings_[static_cast<size_t>(action)];
    }

    // Replace every binding of `action` with this single one.
    void Bind(GameplayAction action, PhysicalInput input, glm::vec2 scale = {1.0f, 0.0f});
    // Add an alternative binding (e.g. arrow keys next to WASD).
    void AddBinding(GameplayAction action, PhysicalInput input, glm::vec2 scale = {1.0f, 0.0f});
    // Remove the i-th binding of `action`. Out-of-range is a no-op.
    void RemoveBinding(GameplayAction action, size_t index);
    // Change the physical input of an existing slot, keeping its scale.
    void SetBindingInput(GameplayAction action, size_t index, PhysicalInput input);
    void UnbindAll(GameplayAction action);
    void Clear();

private:
    std::array<ActionValueType, kGameplayActionCount> types_ {};
    std::array<std::vector<ActionBinding>, kGameplayActionCount> bindings_ {};
};

// =============================================================================
// ActionState: one evaluation per gameplay tick.
//
// Call Update() with the exact GameplayInput snapshot the tick consumed, right
// after InputAdapter::ConsumeGameplay(). Edges are only valid for that tick.
// =============================================================================
class ActionState {
public:
    void Update(const GameplayInput& input, const ActionMap& map);
    void Reset();

    bool IsDown(GameplayAction action) const;
    bool WasPressed(GameplayAction action) const;
    bool WasReleased(GameplayAction action) const;
    // Raw axis sum of the bound scales. Move with W+D yields (1,1); the
    // consumer decides whether to normalize.
    glm::vec2 GetAxis(GameplayAction action) const;

private:
    struct Entry {
        bool down = false;
        bool pressed = false;
        bool released = false;
        glm::vec2 axis {0.0f};
    };
    std::array<Entry, kGameplayActionCount> entries_ {};
};

} // namespace input
MACROMC_NAMESPACE_END

#endif // MACROMC_INPUT_GAMEPLAY_ACTION_H
