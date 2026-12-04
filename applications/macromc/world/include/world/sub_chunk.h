/*
 * Created: 2026/06/13
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_WORLD_SUB_CHUNK_H
#define MACROMC_WORLD_SUB_CHUNK_H

#include "world/common.h"
#include "world/types.h"
#include "registry/types.h"
#include <memory>
#include <cstdint>

MACROMC_WORLD_NAMESPACE_BEGIN

// SubChunk: A 16x16x16 block section within a Chunk.
// This is the fundamental memory organization unit for voxel data.
//
// Storage optimization:
//   - kEmpty:   No memory allocated (all air), used by above-terrain sections.
//   - kUniform: Single palette index stored (all same block type). No array allocated.
//   - kMixed:   Full 4096-byte index array allocated.
//
// A subchunk is kUniform whenever its cells all hold one index, however it was
// written: SetIndex releases the array on the write that makes the content
// uniform. Sections and LOD nodes are built cell by cell, and their solid part
// is one block type over whole subchunks.
//
// Note: This class stores palette INDICES, not BlockIds.
// To resolve actual BlockIds, use ChunkData which pairs SubChunk with Palette.
class SubChunk {
public:
    SubChunk();
    explicit SubChunk(uint8_t section_y);

    // Non-copyable, movable
    SubChunk(const SubChunk&) = delete;
    SubChunk& operator=(const SubChunk&) = delete;
    SubChunk(SubChunk&& other) noexcept;
    SubChunk& operator=(SubChunk&& other) noexcept;

    // --- Accessors ---

    // Get the palette index at (lx, sub_ly, lz). All coordinates are 0~15.
    uint8_t GetIndex(uint32_t lx, uint32_t sub_ly, uint32_t lz) const;

    // Set the palette index at (lx, sub_ly, lz).
    // Upgrades kEmpty to kMixed and kUniform to kMixed when the index differs.
    // A kMixed subchunk whose cells then all hold one index becomes kUniform.
    void SetIndex(uint32_t lx, uint32_t sub_ly, uint32_t lz, uint8_t palette_index);

    // Fill all 4096 positions with a single palette index.
    // Optimizes state: air index -> kEmpty, otherwise -> kUniform.
    void Fill(uint8_t palette_index);

    // --- State queries ---

    SubChunkState GetState() const { return state_; }
    bool IsEmpty() const { return state_ == SubChunkState::kEmpty; }
    bool IsUniform() const { return state_ == SubChunkState::kUniform; }
    bool IsMixed() const { return state_ == SubChunkState::kMixed; }

    uint8_t GetSectionY() const { return section_y_; }
    void SetSectionY(uint8_t y) { section_y_ = y; }

    // Get the uniform palette index (only valid when IsUniform()).
    uint8_t GetUniformIndex() const { return uniform_index_; }

    // Direct access to the index array (only valid when IsMixed()).
    const uint8_t* GetIndices() const { return indices_.get(); }
    // The caller may write any cell. Follow the writes with RecomputeState().
    uint8_t* GetMutableIndices();

    // --- State management ---

    // Release all data and reset to kEmpty state.
    void Release();

    // Allocate the 4096-byte index array (transitions to kMixed), holding the
    // content the subchunk had.
    void Allocate();

    // Recompute state from actual index data (scans the array).
    // Call this after external modifications to the index array.
    void RecomputeState();

    // An independent copy with the same state and content. ChunkData::Clone
    // builds an edited chunk from copies of its subchunks.
    SubChunk Clone() const;

private:
    uint8_t section_y_ = 0;
    SubChunkState state_ = SubChunkState::kEmpty;
    uint8_t uniform_index_ = 0;  // Valid when state_ == kUniform
    std::unique_ptr<uint8_t[]> indices_;  // Valid when state_ == kMixed (4096 bytes)

    // While `single_valid_` holds for a kMixed subchunk, every non-air cell
    // has the index `single_index_`, and `single_count_` cells have it. The
    // count reaches kBlocksPerSubChunk exactly when the content is uniform.
    // Any other content ends the tracking; RecomputeState starts it again.
    uint8_t single_index_ = 0;
    uint16_t single_count_ = 0;
    bool single_valid_ = true;

    static size_t GetLocalIndex(uint32_t lx, uint32_t sub_ly, uint32_t lz) {
        return GetBlockIndexInSubChunk(lx, sub_ly, lz);
    }

    // Writes one cell of a kMixed subchunk and keeps the tracking current.
    void WriteMixed(size_t index, uint8_t palette_index);
    // Releases the array when the tracked content has become uniform.
    void CollapseIfUniform();
};

MACROMC_WORLD_NAMESPACE_END

#endif // MACROMC_WORLD_SUB_CHUNK_H
