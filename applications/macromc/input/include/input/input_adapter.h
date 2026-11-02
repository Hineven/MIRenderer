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

// GLFW callback signatures, mirrored here to keep <GLFW/glfw3.h> out of this
// header (macromc_app.cpp includes it with GLFW_INCLUDE_VULKAN).
using KeyCallbackFn = void (*)(GLFWwindow*, int, int, int, int);
using CursorPosCallbackFn = void (*)(GLFWwindow*, double, double);
using MouseButtonCallbackFn = void (*)(GLFWwindow*, int, int, int);
using ScrollCallbackFn = void (*)(GLFWwindow*, double, double);
using WindowFocusCallbackFn = void (*)(GLFWwindow*, int);

// =============================================================================
// InputAdapter: the single place where macromc talks to GLFW input.
//
// Wire it after the window is created; GLFW callbacks are chained, so either
// init order relative to ImGui works.
//
//   frame thread, every frame:  ConsumeViewDelta() + ConsumeGameplay()
//   gameplay thread:            receives PlayerIntent
//
// Threading: all GLFW calls, gates and consumption are frame-thread-only.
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
    // Player input controller (frame thread, once per frame).
    GameplayInput ConsumeGameplay();

    // --- State / gates ---
    void SetGameplayEnabled(bool enabled);
    bool IsGameplayEnabled() const;
    bool IsKeyDown(Key key) const;
    bool IsButtonDown(MouseButton button) const;

    // Raw key-press edges for app-level shortcuts (Esc toggles the menu,
    // function keys), independent of the UI and gameplay gates. Call
    // BeginFrame() once per rendered frame BEFORE glfwPollEvents(); edges are
    // valid until the next BeginFrame().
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
    // App-level edges (frame thread only).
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
