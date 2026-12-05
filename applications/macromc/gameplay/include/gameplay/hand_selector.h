/*
 * Created: 2026/12/05
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_GAMEPLAY_HAND_SELECTOR_H
#define MACROMC_GAMEPLAY_HAND_SELECTOR_H

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "macromc/macromc.h"

MACROMC_NAMESPACE_BEGIN
namespace gameplay {

// The block the player places: one entry of a fixed list, in block ids. The
// wheel steps through the list. Gameplay thread only.
class HandSelector {
public:
    HandSelector() = default;
    explicit HandSelector(std::vector<uint16_t> blocks) : blocks_(std::move(blocks)) {}

    // The blocks to choose from, in wheel order. The first one is held.
    void SetBlocks(std::vector<uint16_t> blocks) {
        blocks_ = std::move(blocks);
        index_ = 0;
        scroll_ = 0.0f;
    }

    // Feeds a wheel delta in notches, positive away from the player. Every
    // whole notch steps once; a fraction is kept for the next call, so a
    // device that reports less than a notch per event still steps.
    void Scroll(float delta) {
        scroll_ += delta;
        while (scroll_ >= 1.0f) {
            Step(1);
            scroll_ -= 1.0f;
        }
        while (scroll_ <= -1.0f) {
            Step(-1);
            scroll_ += 1.0f;
        }
    }

    // Moves the hand through the list, wrapping around at both ends.
    void Step(int steps) {
        if (blocks_.empty()) return;
        const int count = static_cast<int>(blocks_.size());
        const int moved = (static_cast<int>(index_) + steps % count + count) % count;
        index_ = static_cast<size_t>(moved);
    }

    // Holds `block`. False when the list does not have it.
    bool Select(uint16_t block) {
        for (size_t i = 0; i < blocks_.size(); ++i) {
            if (blocks_[i] == block) {
                index_ = i;
                return true;
            }
        }
        return false;
    }

    // The block in hand. 0, air, when the list is empty: the caller refuses
    // to place it.
    uint16_t Current() const { return blocks_.empty() ? 0 : blocks_[index_]; }
    size_t Index() const { return index_; }
    const std::vector<uint16_t>& Blocks() const { return blocks_; }

private:
    std::vector<uint16_t> blocks_;
    size_t index_ = 0;
    float scroll_ = 0.0f;
};

} // namespace gameplay
MACROMC_NAMESPACE_END

#endif // MACROMC_GAMEPLAY_HAND_SELECTOR_H
