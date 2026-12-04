/*
 * Created: 2026/06/13
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "world/sub_chunk.h"
#include <cstring>

MACROMC_WORLD_NAMESPACE_BEGIN

SubChunk::SubChunk() = default;

SubChunk::SubChunk(uint8_t section_y)
    : section_y_(section_y) {
}

SubChunk::SubChunk(SubChunk&& other) noexcept = default;

SubChunk& SubChunk::operator=(SubChunk&& other) noexcept = default;

uint8_t SubChunk::GetIndex(uint32_t lx, uint32_t sub_ly, uint32_t lz) const {
    switch (state_) {
    case SubChunkState::kEmpty:
        return 0;  // Air palette index
    case SubChunkState::kUniform:
        return uniform_index_;
    case SubChunkState::kMixed:
        return indices_[GetLocalIndex(lx, sub_ly, lz)];
    default:
        return 0;
    }
}

void SubChunk::SetIndex(uint32_t lx, uint32_t sub_ly, uint32_t lz, uint8_t palette_index) {
    const size_t idx = GetLocalIndex(lx, sub_ly, lz);

    switch (state_) {
    case SubChunkState::kEmpty:
        if (palette_index == 0) {
            return;  // Already air
        }
        // One block in air is mixed content: allocate and set that block.
        indices_ = std::make_unique<uint8_t[]>(kBlocksPerSubChunk);
        std::memset(indices_.get(), 0, kBlocksPerSubChunk);
        state_ = SubChunkState::kMixed;
        single_index_ = palette_index;
        single_count_ = 0;
        single_valid_ = true;
        break;

    case SubChunkState::kUniform:
        if (palette_index == uniform_index_) {
            return;  // Same value, no-op
        }
        // Upgrade to mixed: allocate, fill with uniform value. WriteMixed
        // then sets the target.
        indices_ = std::make_unique<uint8_t[]>(kBlocksPerSubChunk);
        std::memset(indices_.get(), uniform_index_, kBlocksPerSubChunk);
        state_ = SubChunkState::kMixed;
        single_index_ = uniform_index_;
        single_count_ = static_cast<uint16_t>(kBlocksPerSubChunk);
        single_valid_ = true;
        break;

    case SubChunkState::kMixed:
        break;
    }
    WriteMixed(idx, palette_index);
}

void SubChunk::WriteMixed(size_t idx, uint8_t palette_index) {
    const uint8_t previous = indices_[idx];
    indices_[idx] = palette_index;
    if (previous == palette_index || !single_valid_) return;
    // While the tracking holds, a cell that is not air holds `single_index_`.
    if (previous != 0) {
        --single_count_;
        if (palette_index != 0) {
            if (single_count_ == 0) {
                // This cell is now the only one that is not air.
                single_index_ = palette_index;
                single_count_ = 1;
            } else {
                single_valid_ = false;
            }
        }
    } else if (palette_index != 0) {
        if (single_count_ == 0) {
            single_index_ = palette_index;
            single_count_ = 1;
        } else if (palette_index == single_index_) {
            ++single_count_;
        } else {
            single_valid_ = false;
        }
    }
    CollapseIfUniform();
}

void SubChunk::CollapseIfUniform() {
    if (!single_valid_ || single_count_ != kBlocksPerSubChunk) return;
    uniform_index_ = single_index_;
    indices_.reset();
    state_ = SubChunkState::kUniform;
}

void SubChunk::Fill(uint8_t palette_index) {
    if (palette_index == 0) {
        // All air -> empty, release memory
        Release();
        return;
    }

    // Uniform: store single index, release array if allocated
    uniform_index_ = palette_index;
    indices_.reset();
    state_ = SubChunkState::kUniform;
}

void SubChunk::Release() {
    indices_.reset();
    uniform_index_ = 0;
    state_ = SubChunkState::kEmpty;
}

void SubChunk::Allocate() {
    if (state_ == SubChunkState::kMixed) {
        return;  // Already allocated
    }

    indices_ = std::make_unique<uint8_t[]>(kBlocksPerSubChunk);

    if (state_ == SubChunkState::kUniform) {
        // Fill with uniform value
        std::memset(indices_.get(), uniform_index_, kBlocksPerSubChunk);
        single_index_ = uniform_index_;
        single_count_ = static_cast<uint16_t>(kBlocksPerSubChunk);
    } else {
        // Fill with air (0)
        std::memset(indices_.get(), 0, kBlocksPerSubChunk);
        single_count_ = 0;
    }
    single_valid_ = true;
    state_ = SubChunkState::kMixed;
}

SubChunk SubChunk::Clone() const {
    SubChunk copy(section_y_);
    copy.state_ = state_;
    copy.uniform_index_ = uniform_index_;
    copy.single_index_ = single_index_;
    copy.single_count_ = single_count_;
    copy.single_valid_ = single_valid_;
    if (indices_) {
        copy.indices_ = std::make_unique<uint8_t[]>(kBlocksPerSubChunk);
        std::memcpy(copy.indices_.get(), indices_.get(), kBlocksPerSubChunk);
    }
    return copy;
}

uint8_t* SubChunk::GetMutableIndices() {
    // The caller may write any cell, so nothing is known about the content
    // until RecomputeState reads it.
    single_valid_ = false;
    return indices_.get();
}

void SubChunk::RecomputeState() {
    if (state_ != SubChunkState::kMixed || !indices_) {
        return;
    }

    // Check if all air
    bool all_air = true;
    for (size_t i = 0; i < kBlocksPerSubChunk; ++i) {
        if (indices_[i] != 0) {
            all_air = false;
            break;
        }
    }

    if (all_air) {
        Release();
        return;
    }

    // Check if all uniform
    uint8_t first = indices_[0];
    bool all_same = true;
    for (size_t i = 1; i < kBlocksPerSubChunk; ++i) {
        if (indices_[i] != first) {
            all_same = false;
            break;
        }
    }

    if (all_same) {
        uniform_index_ = first;
        indices_.reset();
        state_ = SubChunkState::kUniform;
        return;
    }

    // Mixed content: start the tracking over from what the array holds.
    single_valid_ = true;
    single_count_ = 0;
    for (size_t i = 0; i < kBlocksPerSubChunk; ++i) {
        const uint8_t index = indices_[i];
        if (index == 0) continue;
        if (single_count_ == 0) {
            single_index_ = index;
        } else if (index != single_index_) {
            single_valid_ = false;
            break;
        }
        ++single_count_;
    }
}

MACROMC_WORLD_NAMESPACE_END
