/*
 * Created: 2026/11/01
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_INPUT_INPUT_ADAPTER_H
#define MACROMC_INPUT_INPUT_ADAPTER_H

#include "input/input_accumulator.h"

struct GLFWwindow;

MACROMC_NAMESPACE_BEGIN
namespace input {

// GLFW callback signatures, mirrored here so this header does not pull in
// <GLFW/glfw3.h>: macromc_app.cpp includes GLFW separately with Vulkan support,
// and an early plain GLFW include would block that variant via the header guard.
using KeyCallbackFn = void (*)(GLFWwindow*, int, int, int, int);
using CursorPosCallbackFn = void (*)(GLFWwindow*, double, double);
using MouseButtonCallbackFn = void (*)(GLFWwindow*, int, int, int);
using ScrollCallbackFn = void (*)(GLFWwindow*, double, double);
using WindowFocusCallbackFn = void (*)(GLFWwindow*, int);

// =============================================================================
// InputAdapter: the single place where macromc talks to GLFW input.
//
// Wire it once after the window is created (before or after the ImGui backend;
// GLFW callbacks are chained either way) and drive it from the main thread:
//
//   main thread, every frame:   ConsumeViewDelta()  -> camera look
//   gameplay thread, every tick: ConsumeGameplay()   -> player/intent
//
// The camera is intentionally NOT derived from the gameplay tick: look input is
// consumed at render rate, so it stays responsive and keeps moving when a tick
// overruns. Gameplay only receives held keys / edges / scroll.
//
// Threading:
//   - All GLFW calls, SetGameplayEnabled, SetMouseCaptured, ConsumeViewDelta
//     and IsKeyDown/IsButtonDown are main-thread-only.
//   - ConsumeGameplay is safe from the gameplay thread.
// =============================================================================
class InputAdapter {
public:
    InputAdapter() = default;
    ~InputAdapter();

    InputAdapter(const InputAdapter&) = delete;
    InputAdapter& operator=(const InputAdapter&) = delete;

    bool Initialize(GLFWwindow* window);
    void Shutdown();
    bool IsInitialized() const { return window_ != nullptr; }

    // --- Consumers ---
    ViewInputDelta ConsumeViewDelta();
    GameplayInput ConsumeGameplay();

    // --- State / gates ---
    void SetGameplayEnabled(bool enabled);
    bool IsGameplayEnabled() const;
    bool IsKeyDown(Key key) const;
    bool IsButtonDown(MouseButton button) const;

    // Raw key-press edges for app-level shortcuts (Esc releases the mouse,
    // function keys), independent of the UI and gameplay gates. Call
    // BeginFrame() once per rendered frame BEFORE glfwPollEvents(); edges are
    // valid until the next BeginFrame(). Main thread only.
    void BeginFrame();
    bool WasKeyPressed(Key key) const;

    // Capture hides the cursor and enables raw mouse motion (when supported)
    // so view deltas are unaccelerated. Releasing restores the normal cursor.
    void SetMouseCaptured(bool captured);
    bool IsMouseCaptured() const { return mouse_captured_; }

private:
    static InputAdapter* FromWindow(GLFWwindow* window);

    static void KeyCallback(GLFWwindow* window, int key, int scancode, int action, int mods);
    static void CursorPosCallback(GLFWwindow* window, double xpos, double ypos);
    static void MouseButtonCallback(GLFWwindow* window, int button, int action, int mods);
    static void ScrollCallback(GLFWwindow* window, double xoffset, double yoffset);
    static void WindowFocusCallback(GLFWwindow* window, int focused);

    void HandleCursorPos(double xpos, double ypos);
    void HandleFocus(int focused);
    void ApplyCaptureMode();

    GLFWwindow* window_ = nullptr;
    InputAccumulator accumulator_;
    // App-level edges (main thread only; no lock needed).
    std::array<bool, kKeyCount> raw_pressed_ {};
    bool mouse_captured_ = false;
    bool has_cursor_ = false;
    double last_cursor_x_ = 0.0;
    double last_cursor_y_ = 0.0;

    // Chained callbacks (ImGui installs its own; we must forward to them).
    KeyCallbackFn prev_key_cb_ = nullptr;
    CursorPosCallbackFn prev_cursor_pos_cb_ = nullptr;
    MouseButtonCallbackFn prev_mouse_button_cb_ = nullptr;
    ScrollCallbackFn prev_scroll_cb_ = nullptr;
    WindowFocusCallbackFn prev_window_focus_cb_ = nullptr;
};

} // namespace input
MACROMC_NAMESPACE_END

#endif // MACROMC_INPUT_INPUT_ADAPTER_H
