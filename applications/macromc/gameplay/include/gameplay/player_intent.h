/*
 * Created: 2026/11/01
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_GAMEPLAY_PLAYER_INTENT_H
#define MACROMC_GAMEPLAY_PLAYER_INTENT_H

#include <glm/glm.hpp>

MACROMC_NAMESPACE_BEGIN
namespace gameplay {

// Held movement state. Frame-thread only: the local player is integrated from
// this state on the frame thread.
struct PlayerHeldState {
    glm::vec2 move {0.0f};   // (right, forward), not normalized
    float vertical = 0.0f;   // +up (Jump held), -down (Sneak held)
    bool sprint = false;     // Sprint held

    bool operator==(const PlayerHeldState&) const = default;
};

// Discrete actions produced by the frame-thread controller and consumed by the
// gameplay thread. Carries no player pose or held movement state.
struct PlayerActionEvents {
    glm::vec2 scroll {0.0f}; // accumulated since the last tick

    bool jump_pressed = false;
    bool jump_released = false;
    bool attack_pressed = false;
    bool attack_released = false;
    bool use_pressed = false;
    bool use_released = false;
};

// Edges accumulate; scroll sums.
inline void MergePlayerActionEvents(PlayerActionEvents& acc,
                                    const PlayerActionEvents& next) {
    acc.scroll += next.scroll;
    acc.jump_pressed |= next.jump_pressed;
    acc.jump_released |= next.jump_released;
    acc.attack_pressed |= next.attack_pressed;
    acc.attack_released |= next.attack_released;
    acc.use_pressed |= next.use_pressed;
    acc.use_released |= next.use_released;
}

inline bool HasPlayerActionEvents(const PlayerActionEvents& events) {
    return events.scroll != glm::vec2(0.0f) ||
           events.jump_pressed || events.jump_released ||
           events.attack_pressed || events.attack_released ||
           events.use_pressed || events.use_released;
}

// The frame-thread controller's per-frame output. Held state drives the local
// player on this thread; action events are forwarded to gameplay.
struct PlayerIntent {
    PlayerHeldState held;
    PlayerActionEvents actions;
};

} // namespace gameplay
MACROMC_NAMESPACE_END

#endif // MACROMC_GAMEPLAY_PLAYER_INTENT_H
