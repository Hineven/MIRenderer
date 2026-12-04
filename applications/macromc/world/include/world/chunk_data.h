/*
 * Created: 2026/03/08
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_WORLD_CHUNK_DATA_H
#define MACROMC_WORLD_CHUNK_DATA_H

#include "world/common.h"
#include "world/types.h"
#include "world/palette.h"
#include "world/sub_chunk.h"
#include "core/refcounted.h"

MACROMC_WORLD_NAMESPACE_BEGIN

// ChunkData: Pure data container for a chunk.
//
// Architecture:
//   Chunk = Palette + SubChunk[16]
//   - Palette maps compact 8-bit indices to actual BlockIds (shared across all SubChunks)
//   - Each SubChunk is 16x16x16 blocks, storing palette indices
//   - Empty SubChunks consume no block-index array
//   - Uniform SubChunks store a single index (no array allocated)
//
// Chunk dimensions: 32 x 64 x 32 = 65,536 blocks
//
// Writes: a resident chunk belongs to the gameplay thread, which edits it in
// place through SetBlock / Fill. Every such write advances the content
// version, so a reader that left the gameplay thread can tell whether the copy
// it works on (Clone, see ChunkReadStage) still matches the chunk. The mutable
// GetSubChunk / GetPalette are for filling a chunk before it is published; they
// do not advance the version.
class ChunkData : public mi::RefCounted<> {
public:
    explicit ChunkData(ChunkCoord coord);
    ~ChunkData() override;

    // Non-copyable
    ChunkData(const ChunkData&) = delete;
    ChunkData& operator=(const ChunkData&) = delete;

    // --- Coordinate access ---
    ChunkCoord GetCoord() const { return coord_; }

    // --- Block access (local coordinates within chunk) ---
    // lx: 0~31, ly: 0~63, lz: 0~31

    // Get the full block identity {id, state} at the position (resolves palette).
    BlockData GetBlock(uint32_t lx, uint32_t ly, uint32_t lz) const;
    // Convenience: just the id.
    MACROMC_REGISTRY_NAMESPACE::BlockId GetBlockId(uint32_t lx, uint32_t ly, uint32_t lz) const {
        return GetBlock(lx, ly, lz).id;
    }

    // Set the block at the specified position (auto-updates palette if needed).
    // BlockData overload carries state; BlockId overload defaults state to 0.
    void SetBlock(uint32_t lx, uint32_t ly, uint32_t lz, BlockData block);
    void SetBlock(uint32_t lx, uint32_t ly, uint32_t lz,
                  MACROMC_REGISTRY_NAMESPACE::BlockId block_id) {
        SetBlock(lx, ly, lz, BlockData{block_id, 0});
    }

    // Fill the entire chunk with a single block identity.
    void Fill(BlockData block);
    void Fill(MACROMC_REGISTRY_NAMESPACE::BlockId block_id) {
        Fill(BlockData{block_id, 0});
    }

    // --- SubChunk access ---
    SubChunk& GetSubChunk(uint8_t subchunk_index);
    const SubChunk& GetSubChunk(uint8_t subchunk_index) const;

    // --- Palette access ---
    Palette& GetPalette() { return palette_; }
    const Palette& GetPalette() const { return palette_; }

    // Note: presence / sim state (ChunkPresence / ChunkSim) is NOT stored here.
    // ChunkData is a pure data container. Lifecycle + participation state lives
    // in ChunkRegistry's per-entry record, so a chunk referenced by multiple
    // shells never has ambiguous state. See chunk_registry.h.

    // --- Statistics ---

    // Count the number of non-empty SubChunks.
    size_t CountNonEmptySubChunks() const;

    // Advances with every SetBlock / Fill. Two states of a chunk with the same
    // version have the same blocks.
    uint64_t GetContentVersion() const { return content_version_; }

    // An independent deep copy on a new object: the same palette, subchunk
    // contents and content version. It is the copy asynchronous readers work
    // on; they never read the chunk itself.
    mi::TRef<ChunkData> Clone() const;

private:
    ChunkCoord coord_;
    Palette palette_;
    SubChunk sub_chunks_[kSubChunksPerChunk];
    uint64_t content_version_ = 0;

    // Initialize chunk-local Y section values.
    void InitSubChunks();
};

MACROMC_WORLD_NAMESPACE_END

#endif // MACROMC_WORLD_CHUNK_DATA_H
