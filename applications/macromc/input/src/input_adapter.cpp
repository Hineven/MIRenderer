/*
 * Created: 2026/11/01
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "input/input_adapter.h"

#include <GLFW/glfw3.h>

#include <unordered_map>

#include "macromc/macromc.h"

MACROMC_NAMESPACE_BEGIN
namespace input {

namespace {

// FromGlfwKey maps contiguous GLFW ranges with arithmetic; keep the Key enum
// layout in lockstep.
static_assert(static_cast<int>(Key::kZ) - static_cast<int>(Key::kA) ==
                  GLFW_KEY_Z - GLFW_KEY_A,
              "Key::kA..kZ must stay contiguous and in GLFW order");
static_assert(static_cast<int>(Key::kDigit9) - static_cast<int>(Key::kDigit0) ==
                  GLFW_KEY_9 - GLFW_KEY_0,
              "Key::kDigit0..kDigit9 must stay contiguous and in GLFW order");
static_assert(static_cast<int>(Key::kF12) - static_cast<int>(Key::kF1) ==
                  GLFW_KEY_F12 - GLFW_KEY_F1,
              "Key::kF1..kF12 must stay contiguous and in GLFW order");

// Single adapter per window; callbacks run on the frame thread, so a plain map
// is enough. Adapter pointers are removed on Shutdown so a stale thunk becomes
// a no-op instead of dereferencing a destroyed object.
std::unordered_map<GLFWwindow*, InputAdapter*>& Instances() {
    static std::unordered_map<GLFWwindow*, InputAdapter*> instances;
    return instances;
}

Key FromGlfwKey(int key) {
    if (key >= GLFW_KEY_A && key <= GLFW_KEY_Z) {
        return static_cast<Key>(static_cast<int>(Key::kA) + (key - GLFW_KEY_A));
    }
    if (key >= GLFW_KEY_0 && key <= GLFW_KEY_9) {
        return static_cast<Key>(static_cast<int>(Key::kDigit0) + (key - GLFW_KEY_0));
    }
    if (key >= GLFW_KEY_F1 && key <= GLFW_KEY_F12) {
        return static_cast<Key>(static_cast<int>(Key::kF1) + (key - GLFW_KEY_F1));
    }
    switch (key) {
        case GLFW_KEY_SPACE: return Key::kSpace;
        case GLFW_KEY_ENTER: return Key::kEnter;
        case GLFW_KEY_TAB: return Key::kTab;
        case GLFW_KEY_ESCAPE: return Key::kEscape;
        case GLFW_KEY_BACKSPACE: return Key::kBackspace;
        case GLFW_KEY_DELETE: return Key::kDelete;
        case GLFW_KEY_LEFT: return Key::kLeft;
        case GLFW_KEY_RIGHT: return Key::kRight;
        case GLFW_KEY_UP: return Key::kUp;
        case GLFW_KEY_DOWN: return Key::kDown;
        case GLFW_KEY_HOME: return Key::kHome;
        case GLFW_KEY_END: return Key::kEnd;
        case GLFW_KEY_PAGE_UP: return Key::kPageUp;
        case GLFW_KEY_PAGE_DOWN: return Key::kPageDown;
        case GLFW_KEY_LEFT_SHIFT: return Key::kLeftShift;
        case GLFW_KEY_RIGHT_SHIFT: return Key::kRightShift;
        case GLFW_KEY_LEFT_CONTROL: return Key::kLeftCtrl;
        case GLFW_KEY_RIGHT_CONTROL: return Key::kRightCtrl;
        case GLFW_KEY_LEFT_ALT: return Key::kLeftAlt;
        case GLFW_KEY_RIGHT_ALT: return Key::kRightAlt;
        case GLFW_KEY_GRAVE_ACCENT: return Key::kGrave;
        default: return Key::kUnknown;
    }
}

MouseButton FromGlfwButton(int button) {
    switch (button) {
        case GLFW_MOUSE_BUTTON_LEFT: return MouseButton::kLeft;
        case GLFW_MOUSE_BUTTON_RIGHT: return MouseButton::kRight;
        case GLFW_MOUSE_BUTTON_MIDDLE: return MouseButton::kMiddle;
        case GLFW_MOUSE_BUTTON_4: return MouseButton::kButton4;
        case GLFW_MOUSE_BUTTON_5: return MouseButton::kButton5;
        default: return MouseButton::kCount;
    }
}

} // namespace

InputAdapter::~InputAdapter() {
    Shutdown();
}

bool InputAdapter::Initialize(GLFWwindow* window) {
    if (!window || window_) return false;

    window_ = window;
    Instances()[window] = this;

    prev_key_cb_ = glfwSetKeyCallback(window, &InputAdapter::KeyCallback);
    prev_cursor_pos_cb_ = glfwSetCursorPosCallback(window, &InputAdapter::CursorPosCallback);
    prev_mouse_button_cb_ = glfwSetMouseButtonCallback(window, &InputAdapter::MouseButtonCallback);
    prev_scroll_cb_ = glfwSetScrollCallback(window, &InputAdapter::ScrollCallback);
    prev_window_focus_cb_ = glfwSetWindowFocusCallback(window, &InputAdapter::WindowFocusCallback);
    return true;
}

void InputAdapter::Shutdown() {
    if (!window_) return;

    // Drop the instance first: any thunk that still fires after this point
    // forwards without recording.
    Instances().erase(window_);

    SetMouseCaptured(false);

    // Only restore callbacks that were installed before us. If prev is null we
    // were the first installer; a later backend (ImGui) has chained onto our
    // thunk, and replacing the window callback here would remove it.
    if (prev_key_cb_) glfwSetKeyCallback(window_, prev_key_cb_);
    if (prev_cursor_pos_cb_) glfwSetCursorPosCallback(window_, prev_cursor_pos_cb_);
    if (prev_mouse_button_cb_) glfwSetMouseButtonCallback(window_, prev_mouse_button_cb_);
    if (prev_scroll_cb_) glfwSetScrollCallback(window_, prev_scroll_cb_);
    if (prev_window_focus_cb_) glfwSetWindowFocusCallback(window_, prev_window_focus_cb_);

    prev_key_cb_ = nullptr;
    prev_cursor_pos_cb_ = nullptr;
    prev_mouse_button_cb_ = nullptr;
    prev_scroll_cb_ = nullptr;
    prev_window_focus_cb_ = nullptr;
    window_ = nullptr;
}

ViewInputDelta InputAdapter::ConsumeViewDelta() {
    return accumulator_.ConsumeViewDelta();
}

GameplayInput InputAdapter::ConsumeGameplay() {
    return accumulator_.ConsumeGameplay();
}

void InputAdapter::SetGameplayEnabled(bool enabled) {
    accumulator_.SetGameplayEnabled(enabled);
}

bool InputAdapter::IsGameplayEnabled() const {
    return accumulator_.IsGameplayEnabled();
}

bool InputAdapter::IsKeyDown(Key key) const {
    return accumulator_.IsKeyDown(key);
}

bool InputAdapter::IsButtonDown(MouseButton button) const {
    return accumulator_.IsButtonDown(button);
}

void InputAdapter::BeginFrame() {
    raw_pressed_.fill(false);
}

bool InputAdapter::WasKeyPressed(Key key) const {
    const auto index = static_cast<size_t>(key);
    return key != Key::kUnknown && index < kKeyCount && raw_pressed_[index];
}

void InputAdapter::SetMouseCaptured(bool captured) {
    if (!window_ || captured == mouse_captured_) return;
    mouse_captured_ = captured;
    // Reseed on the next cursor event so the first delta cannot contain the
    // jump from wherever the cursor was to the capture position.
    has_cursor_ = false;
    ApplyCaptureMode();
}

void InputAdapter::ApplyCaptureMode() {
    if (!window_) return;
    if (mouse_captured_) {
        glfwSetInputMode(window_, GLFW_CURSOR, GLFW_CURSOR_DISABLED);
        if (glfwRawMouseMotionSupported()) {
            glfwSetInputMode(window_, GLFW_RAW_MOUSE_MOTION, GLFW_TRUE);
        }
    } else {
        if (glfwRawMouseMotionSupported()) {
            glfwSetInputMode(window_, GLFW_RAW_MOUSE_MOTION, GLFW_FALSE);
        }
        glfwSetInputMode(window_, GLFW_CURSOR, GLFW_CURSOR_NORMAL);
    }
}

void InputAdapter::HandleCursorPos(double xpos, double ypos) {
    if (!mouse_captured_) {
        has_cursor_ = false;
        return;
    }
    if (!has_cursor_) {
        last_cursor_x_ = xpos;
        last_cursor_y_ = ypos;
        has_cursor_ = true;
        return;
    }
    accumulator_.PushLookDelta(glm::vec2(
        static_cast<float>(xpos - last_cursor_x_),
        static_cast<float>(ypos - last_cursor_y_)));
    last_cursor_x_ = xpos;
    last_cursor_y_ = ypos;
}

void InputAdapter::HandleFocus(int focused) {
    if (!focused) {
        // Clear held state on focus loss.
        accumulator_.OnFocusLost();
        has_cursor_ = false;
    } else {
        // Regaining focus always reseeds the cursor before producing deltas.
        has_cursor_ = false;
        // GLFW may restore the cursor when the window is deactivated.
        if (mouse_captured_) ApplyCaptureMode();
    }
}

InputAdapter* InputAdapter::FromWindow(GLFWwindow* window) {
    auto& instances = Instances();
    auto it = instances.find(window);
    return it == instances.end() ? nullptr : it->second;
}

void InputAdapter::KeyCallback(GLFWwindow* window, int key, int scancode, int action, int mods) {
    InputAdapter* self = FromWindow(window);
    const Key mapped = FromGlfwKey(key);
    if (self && mapped != Key::kUnknown) {
        if (action == GLFW_PRESS) {
            self->accumulator_.PushKey(mapped, true, false);
            self->raw_pressed_[static_cast<size_t>(mapped)] = true;
        } else if (action == GLFW_REPEAT) {
            self->accumulator_.PushKey(mapped, true, true);
        } else if (action == GLFW_RELEASE) {
            self->accumulator_.PushKey(mapped, false, false);
        }
    }
    if (self && self->prev_key_cb_) self->prev_key_cb_(window, key, scancode, action, mods);
}

void InputAdapter::CursorPosCallback(GLFWwindow* window, double xpos, double ypos) {
    InputAdapter* self = FromWindow(window);
    if (self) self->HandleCursorPos(xpos, ypos);
    if (self && self->prev_cursor_pos_cb_) self->prev_cursor_pos_cb_(window, xpos, ypos);
}

void InputAdapter::MouseButtonCallback(GLFWwindow* window, int button, int action, int mods) {
    InputAdapter* self = FromWindow(window);
    const MouseButton mapped = FromGlfwButton(button);
    if (self && mapped != MouseButton::kCount && action != GLFW_REPEAT) {
        self->accumulator_.PushButton(mapped, action == GLFW_PRESS);
    }
    if (self && self->prev_mouse_button_cb_) self->prev_mouse_button_cb_(window, button, action, mods);
}

void InputAdapter::ScrollCallback(GLFWwindow* window, double xoffset, double yoffset) {
    InputAdapter* self = FromWindow(window);
    if (self) {
        self->accumulator_.PushScroll(glm::vec2(
            static_cast<float>(xoffset), static_cast<float>(yoffset)));
    }
    if (self && self->prev_scroll_cb_) self->prev_scroll_cb_(window, xoffset, yoffset);
}

void InputAdapter::WindowFocusCallback(GLFWwindow* window, int focused) {
    InputAdapter* self = FromWindow(window);
    if (self) self->HandleFocus(focused);
    if (self && self->prev_window_focus_cb_) self->prev_window_focus_cb_(window, focused);
}

} // namespace input
MACROMC_NAMESPACE_END
