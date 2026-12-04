/*
 * Created: 2026/03/08
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "world/chunk_data.h"
#include "world/chunk_coord.h"

#include <cassert>

MACROMC_WORLD_NAMESPACE_BEGIN

ChunkData::ChunkData(ChunkCoord coord)
    : coord_(coord) {
    InitSubChunks();
}

ChunkData::~ChunkData() = default;

void ChunkData::InitSubChunks() {
    for (size_t i = 0; i < kSubChunksPerChunk; ++i) {
        const auto origin = SubChunkIndexToChunkLocalOrigin(static_cast<uint8_t>(i));
        sub_chunks_[i].SetSectionY(static_cast<uint8_t>(origin.y / kSubChunkSize));
    }
}

BlockData ChunkData::GetBlock(uint32_t lx, uint32_t ly, uint32_t lz) const {
    assert(lx < kChunkSizeX && ly < kChunkSizeY && lz < kChunkSizeZ);
    const uint8_t index = ChunkLocalToSubChunkIndex(lx, ly, lz);
    const glm::ivec3 origin = SubChunkIndexToChunkLocalOrigin(index);
    const uint8_t palette_index = sub_chunks_[index].GetIndex(
        lx - origin.x, ly - origin.y, lz - origin.z);
    return palette_.GetBlockData(palette_index);
}

void ChunkData::SetBlock(uint32_t lx, uint32_t ly, uint32_t lz, BlockData block) {
    assert(lx < kChunkSizeX && ly < kChunkSizeY && lz < kChunkSizeZ);
    const uint8_t index = ChunkLocalToSubChunkIndex(lx, ly, lz);
    const glm::ivec3 origin = SubChunkIndexToChunkLocalOrigin(index);

    // Ensure {id, state} is in the palette (add if needed)
    uint8_t palette_index = palette_.FindOrAdd(block);

    // Set the palette index in the subchunk
    sub_chunks_[index].SetIndex(
        lx - origin.x, ly - origin.y, lz - origin.z, palette_index);
    ++content_version_;
}

void ChunkData::Fill(BlockData block) {
    uint8_t palette_index = palette_.FindOrAdd(block);

    for (size_t i = 0; i < kSubChunksPerChunk; ++i) {
        sub_chunks_[i].Fill(palette_index);
    }
    ++content_version_;
}

SubChunk& ChunkData::GetSubChunk(uint8_t subchunk_index) {
    assert(subchunk_index < kSubChunksPerChunk);
    return sub_chunks_[subchunk_index];
}

const SubChunk& ChunkData::GetSubChunk(uint8_t subchunk_index) const {
    assert(subchunk_index < kSubChunksPerChunk);
    return sub_chunks_[subchunk_index];
}

size_t ChunkData::CountNonEmptySubChunks() const {
    size_t count = 0;
    for (size_t i = 0; i < kSubChunksPerChunk; ++i) {
        if (!sub_chunks_[i].IsEmpty()) {
            ++count;
        }
    }
    return count;
}

mi::TRef<ChunkData> ChunkData::Clone() const {
    auto copy = mi::TRef<ChunkData>(new ChunkData(coord_));
    copy->palette_ = palette_;
    for (size_t i = 0; i < kSubChunksPerChunk; ++i) {
        copy->sub_chunks_[i] = sub_chunks_[i].Clone();
    }
    copy->content_version_ = content_version_;
    return copy;
}

MACROMC_WORLD_NAMESPACE_END
