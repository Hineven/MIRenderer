/*
 * Created: 2026/11/01
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "input/input_accumulator.h"

MACROMC_NAMESPACE_BEGIN
namespace input {

namespace {
template <class T>
bool InRange(T v, size_t count) {
    return static_cast<size_t>(v) < count;
}
} // namespace

void InputAccumulator::PushKey(Key key, bool pressed, bool repeat) {
    if (key == Key::kUnknown || !InRange(key, kKeyCount)) return;
    std::lock_guard<std::mutex> lock(mu_);
    pending_.keys_down[static_cast<size_t>(key)] = pressed;
    pending_.key_events.push_back(KeyEvent{key, pressed, repeat});
}

void InputAccumulator::PushButton(MouseButton button, bool pressed) {
    if (!InRange(button, kMouseButtonCount)) return;
    std::lock_guard<std::mutex> lock(mu_);
    pending_.buttons_down[static_cast<size_t>(button)] = pressed;
    pending_.button_events.push_back(ButtonEvent{button, pressed});
}

void InputAccumulator::PushLookDelta(glm::vec2 delta) {
    // Main-thread-only: deliberately not under mu_ (the gameplay consumer never
    // touches the view channel).
    pending_view_.look += delta;
}

void InputAccumulator::PushScroll(glm::vec2 delta) {
    std::lock_guard<std::mutex> lock(mu_);
    pending_.scroll += delta;
}

void InputAccumulator::OnFocusLost() {
    std::lock_guard<std::mutex> lock(mu_);
    pending_.keys_down.fill(false);
    pending_.buttons_down.fill(false);
    pending_.key_events.clear();
    pending_.button_events.clear();
    pending_.scroll = glm::vec2(0.0f);
    pending_view_ = ViewInputDelta{};
}

ViewInputDelta InputAccumulator::ConsumeViewDelta() {
    ViewInputDelta out = pending_view_;
    pending_view_ = ViewInputDelta{};
    return out;
}

GameplayInput InputAccumulator::ConsumeGameplay() {
    std::lock_guard<std::mutex> lock(mu_);

    GameplayInput out;
    if (!gameplay_enabled_) {
        // Discard edges so a later re-enable cannot replay UI interactions.
        pending_.key_events.clear();
        pending_.button_events.clear();
        pending_.scroll = glm::vec2(0.0f);
        return out;
    }

    out.keys_down = pending_.keys_down;
    out.buttons_down = pending_.buttons_down;
    out.key_events = std::move(pending_.key_events);
    out.button_events = std::move(pending_.button_events);
    out.scroll = pending_.scroll;

    pending_.key_events.clear();
    pending_.button_events.clear();
    pending_.scroll = glm::vec2(0.0f);
    return out;
}

void InputAccumulator::SetGameplayEnabled(bool enabled) {
    std::lock_guard<std::mutex> lock(mu_);
    if (gameplay_enabled_ == enabled) return;
    gameplay_enabled_ = enabled;
    if (!enabled) {
        pending_.key_events.clear();
        pending_.button_events.clear();
        pending_.scroll = glm::vec2(0.0f);
        pending_view_ = ViewInputDelta{};
    }
}

bool InputAccumulator::IsGameplayEnabled() const {
    std::lock_guard<std::mutex> lock(mu_);
    return gameplay_enabled_;
}

bool InputAccumulator::IsKeyDown(Key key) const {
    if (key == Key::kUnknown || !InRange(key, kKeyCount)) return false;
    std::lock_guard<std::mutex> lock(mu_);
    return pending_.keys_down[static_cast<size_t>(key)];
}

bool InputAccumulator::IsButtonDown(MouseButton button) const {
    if (!InRange(button, kMouseButtonCount)) return false;
    std::lock_guard<std::mutex> lock(mu_);
    return pending_.buttons_down[static_cast<size_t>(button)];
}

} // namespace input
MACROMC_NAMESPACE_END
