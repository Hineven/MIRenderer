/*
 * Created: 2026/11/01
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_INPUT_INPUT_ACCUMULATOR_H
#define MACROMC_INPUT_INPUT_ACCUMULATOR_H

#include <array>
#include <mutex>

#include "input/input_types.h"

MACROMC_NAMESPACE_BEGIN
namespace input {

// =============================================================================
// InputAccumulator: backend-independent input state machine.
//
// Producers (the platform adapter, tests, future replay/netcode) push events.
// There are two consumers with different rates, and they must never split the
// same data:
//
//   - ConsumeViewDelta()      main thread, once per rendered frame. Mouse look.
//   - ConsumeGameplay()       gameplay thread, once per tick. Held keys and
//                             press/release edges.
//
// The gameplay side is mutex-protected because producer (main) and consumer
// (gameplay) run on different threads. The critical section is a few boolean
// writes / vector moves per event batch, so the lock never shows up in a
// profile. The view side stays main-thread-only and lock-free.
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
    // elsewhere. Main-thread-only.
    void OnFocusLost();

    // --- View consumer (main thread, once per frame) ---
    ViewInputDelta ConsumeViewDelta();

    // --- Gameplay consumer (gameplay thread, once per tick) ---
    GameplayInput ConsumeGameplay();

    // Gate for UI/console ownership of the keyboard and mouse. While disabled,
    // ConsumeGameplay returns an empty struct and pending edges/scroll are
    // discarded, so re-enabling cannot replay clicks made in the UI. Physical
    // held state keeps tracking; a key still held at re-enable time reads as
    // down (without a press edge). Main-thread-only.
    void SetGameplayEnabled(bool enabled);
    bool IsGameplayEnabled() const;

    // Raw physical state for main-thread shortcuts (Esc to release the mouse,
    // debug keys). Reads the same state gameplay consumes.
    bool IsKeyDown(Key key) const;
    bool IsButtonDown(MouseButton button) const;

private:
    mutable std::mutex mu_;
    GameplayInput pending_;
    ViewInputDelta pending_view_;   // main thread only
    bool gameplay_enabled_ = true;
};

} // namespace input
MACROMC_NAMESPACE_END

#endif // MACROMC_INPUT_INPUT_ACCUMULATOR_H
