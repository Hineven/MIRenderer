/*
 * Created: 2026/11/01
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_INPUT_INPUT_ACCUMULATOR_H
#define MACROMC_INPUT_INPUT_ACCUMULATOR_H

#include <array>

#include "input/input_types.h"

MACROMC_NAMESPACE_BEGIN
namespace input {

// =============================================================================
// Backend-independent input state. The platform adapter pushes events; the
// frame thread consumes them on two channels:
//   - ConsumeViewDelta()   mouse look, once per frame
//   - ConsumeGameplay()    held + edges + scroll, once per frame
//
// Frame-thread-only: GLFW delivers callbacks on the thread that polls events,
// and both consumers run there. No internal locking.
// =============================================================================
class InputAccumulator {
public:
    // --- Producer ---

    void PushKey(Key key, bool pressed, bool repeat = false);
    void PushButton(MouseButton button, bool pressed);
    // Mouse motion in pixels/counts. Only pushed while the mouse is captured.
    void PushLookDelta(glm::vec2 delta);
    void PushScroll(glm::vec2 delta);

    // Drops held state and anything pending. Called when the window loses
    // focus so keys cannot get stuck down while the OS is routing input
    // elsewhere.
    void OnFocusLost();

    // --- View consumer (frame thread, once per frame) ---
    ViewInputDelta ConsumeViewDelta();

    // --- Gameplay consumer (frame thread, once per frame) ---
    // Held state + press/release edges + scroll accumulated since the previous
    // frame.
    GameplayInput ConsumeGameplay();

    // UI gate: while disabled ConsumeGameplay returns empty and drops pending
    // edges; held state keeps tracking.
    void SetGameplayEnabled(bool enabled);
    bool IsGameplayEnabled() const;

    // Raw physical state for app-level shortcuts (Esc, debug keys). Reads the
    // same state gameplay consumes.
    bool IsKeyDown(Key key) const;
    bool IsButtonDown(MouseButton button) const;

private:
    GameplayInput pending_;
    ViewInputDelta pending_view_;
    bool gameplay_enabled_ = true;
};

} // namespace input
MACROMC_NAMESPACE_END

#endif // MACROMC_INPUT_INPUT_ACCUMULATOR_H
