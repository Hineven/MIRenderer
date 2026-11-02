/*
 * Created: 2026/11/01
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_INPUT_INPUT_TYPES_H
#define MACROMC_INPUT_INPUT_TYPES_H

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <glm/glm.hpp>

#include "macromc/macromc.h"

MACROMC_NAMESPACE_BEGIN
namespace input {

// =============================================================================
// Backend-neutral input types.
//
// The adapter (input_adapter.h) maps GLFW events onto these types; gameplay
// and view code use only these. Another backend (gamepad, replay) produces the
// same events.
// =============================================================================

// Physical key identity. Letters / digits / function keys must stay contiguous
// in this order: the GLFW mapping uses arithmetic on the code ranges.
enum class Key : uint8_t {
    kUnknown = 0,
    kA, kB, kC, kD, kE, kF, kG, kH, kI, kJ, kK, kL, kM,
    kN, kO, kP, kQ, kR, kS, kT, kU, kV, kW, kX, kY, kZ,
    kDigit0, kDigit1, kDigit2, kDigit3, kDigit4,
    kDigit5, kDigit6, kDigit7, kDigit8, kDigit9,
    kF1, kF2, kF3, kF4, kF5, kF6, kF7, kF8, kF9, kF10, kF11, kF12,
    kSpace, kEnter, kTab, kEscape, kBackspace, kDelete,
    kLeft, kRight, kUp, kDown, kHome, kEnd, kPageUp, kPageDown,
    // Modifiers are reported as ordinary keys; consumers combine them.
    kLeftShift, kRightShift, kLeftCtrl, kRightCtrl, kLeftAlt, kRightAlt,
    kGrave,
    kCount
};

inline constexpr size_t kKeyCount = static_cast<size_t>(Key::kCount);

enum class MouseButton : uint8_t {
    kLeft = 0,
    kRight,
    kMiddle,
    kButton4,
    kButton5,
    kCount
};

inline constexpr size_t kMouseButtonCount = static_cast<size_t>(MouseButton::kCount);

struct KeyEvent {
    Key key = Key::kUnknown;
    bool pressed = false;
    // OS auto-repeat. Not a fresh physical press: `GameplayInput::KeyPressed`
    // excludes these so held-key actions do not retrigger.
    bool repeat = false;
};

struct ButtonEvent {
    MouseButton button = MouseButton::kLeft;
    bool pressed = false;
};

// =============================================================================
// GameplayInput: held state + press/release edges + scroll accumulated since
// the previous consume. Consumed by the player input controller (frame thread).
// =============================================================================
struct GameplayInput {
    std::array<bool, kKeyCount> keys_down {};
    std::array<bool, kMouseButtonCount> buttons_down {};
    std::vector<KeyEvent> key_events;
    std::vector<ButtonEvent> button_events;
    glm::vec2 scroll {0.0f};

    bool KeyDown(Key key) const {
        const auto i = static_cast<size_t>(key);
        return i < kKeyCount && keys_down[i];
    }
    bool KeyPressed(Key key) const {
        for (const auto& e : key_events) {
            if (e.key == key && e.pressed && !e.repeat) return true;
        }
        return false;
    }
    bool KeyReleased(Key key) const {
        for (const auto& e : key_events) {
            if (e.key == key && !e.pressed) return true;
        }
        return false;
    }
    bool ButtonDown(MouseButton button) const {
        const auto i = static_cast<size_t>(button);
        return i < kMouseButtonCount && buttons_down[i];
    }
    bool ButtonPressed(MouseButton button) const {
        for (const auto& e : button_events) {
            if (e.button == button && e.pressed) return true;
        }
        return false;
    }
    bool ButtonReleased(MouseButton button) const {
        for (const auto& e : button_events) {
            if (e.button == button && !e.pressed) return true;
        }
        return false;
    }
    bool Empty() const {
        return key_events.empty() && button_events.empty() &&
               scroll == glm::vec2(0.0f) &&
               !std::any_of(keys_down.begin(), keys_down.end(), [](bool v) { return v; }) &&
               !std::any_of(buttons_down.begin(), buttons_down.end(), [](bool v) { return v; });
    }
};

// =============================================================================
// ViewInputDelta: mouse look, consumed once per rendered frame by the view
// controller. Kept separate from gameplay input.
// =============================================================================
struct ViewInputDelta {
    glm::vec2 look {0.0f};   // raw mouse displacement (pixels / counts)
};

} // namespace input
MACROMC_NAMESPACE_END

#endif // MACROMC_INPUT_INPUT_TYPES_H
