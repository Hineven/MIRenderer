/*
 * Created: 2026/06/13
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_WORLD_CHUNK_COORD_H
#define MACROMC_WORLD_CHUNK_COORD_H

#include "world/common.h"
#include "world/types.h"
#include <array>
#include <glm/glm.hpp>

MACROMC_WORLD_NAMESPACE_BEGIN

// =============================================================================
// Coordinate conversion utilities
// Centralizes all block <-> chunk <-> subchunk coordinate transformations.
// =============================================================================

// Floor division for world-to-grid conversion, including negative coordinates.
FORCEINLINE int FloorDiv(int value, int divisor) {
    return (value >= 0) ? value / divisor : (value + 1) / divisor - 1;
}

// Convert a world-space block position to the ChunkCoord that contains it.
FORCEINLINE ChunkCoord BlockWorldToChunkCoord(const glm::ivec3& block_world_pos) {
    return ChunkCoord(
        FloorDiv(block_world_pos.x, static_cast<int>(kChunkSizeX)),
        FloorDiv(block_world_pos.y, static_cast<int>(kChunkSizeY)),
        FloorDiv(block_world_pos.z, static_cast<int>(kChunkSizeZ))
    );
}

// Convert a world-space block position to local coordinates within its chunk.
FORCEINLINE glm::ivec3 BlockWorldToLocal(const glm::ivec3& block_world_pos) {
    ChunkCoord cc = BlockWorldToChunkCoord(block_world_pos);
    return glm::ivec3(
        block_world_pos.x - cc.x * static_cast<int>(kChunkSizeX),
        block_world_pos.y - cc.y * static_cast<int>(kChunkSizeY),
        block_world_pos.z - cc.z * static_cast<int>(kChunkSizeZ)
    );
}

// Convert a ChunkCoord to the world-space block position of its minimum corner.
FORCEINLINE glm::ivec3 ChunkCoordToBlockOrigin(const ChunkCoord& chunk_coord) {
    return glm::ivec3(
        chunk_coord.x * static_cast<int>(kChunkSizeX),
        chunk_coord.y * static_cast<int>(kChunkSizeY),
        chunk_coord.z * static_cast<int>(kChunkSizeZ)
    );
}

// The six chunks sharing a face with a chunk. Edge and corner neighbors do not
// participate in boundary-face culling.
static constexpr std::array<ChunkCoord, 6> kFaceNeighborChunkOffsets = {
    ChunkCoord{1, 0, 0}, ChunkCoord{-1, 0, 0},
    ChunkCoord{0, 1, 0}, ChunkCoord{0, -1, 0},
    ChunkCoord{0, 0, 1}, ChunkCoord{0, 0, -1},
};

// Convert a local Y coordinate (0~63) to the Y section index (0~3).
FORCEINLINE uint8_t LocalYToSubChunkIndex(uint32_t ly) {
    return static_cast<uint8_t>(ly / kSubChunkSize);
}

// Convert a Y section index (0~3) to the local Y start of that SubChunk.
FORCEINLINE uint32_t SubChunkIndexToLocalY(uint8_t subchunk_y) {
    return static_cast<uint32_t>(subchunk_y) * kSubChunkSize;
}

// Linear subchunk layout shared by storage, meshing and render handoff:
// sx + 2 * sz + 4 * sy.
FORCEINLINE uint8_t ChunkLocalToSubChunkIndex(uint32_t lx, uint32_t ly, uint32_t lz) {
    return static_cast<uint8_t>(
        lx / kSubChunkSize +
        (lz / kSubChunkSize) * kSubChunksPerChunkX +
        (ly / kSubChunkSize) * kSubChunksPerChunkX * kSubChunksPerChunkZ);
}

FORCEINLINE glm::ivec3 SubChunkIndexToChunkLocalOrigin(uint8_t index) {
    const uint32_t sx = index % kSubChunksPerChunkX;
    const uint32_t sz = (index / kSubChunksPerChunkX) % kSubChunksPerChunkZ;
    const uint32_t sy = index / (kSubChunksPerChunkX * kSubChunksPerChunkZ);
    return glm::ivec3(sx, sy, sz) * static_cast<int>(kSubChunkSize);
}

// Convert a world-space block position to SubChunk world-space coordinates.
FORCEINLINE SubChunkCoord BlockWorldToSubChunkCoord(const glm::ivec3& block_world_pos) {
    return SubChunkCoord(
        FloorDiv(block_world_pos.x, static_cast<int>(kSubChunkSize)),
        FloorDiv(block_world_pos.y, static_cast<int>(kSubChunkSize)),
        FloorDiv(block_world_pos.z, static_cast<int>(kSubChunkSize))
    );
}

// Get the opposite face (used for neighbor queries in meshing).
FORCEINLINE BlockFace OppositeFace(BlockFace face) {
    // Pairs: PosX<->NegX, PosY<->NegY, PosZ<->NegZ (even<->odd)
    return static_cast<BlockFace>(static_cast<uint8_t>(face) ^ 1);
}

// =============================================================================
// Region coordinates.
// A region is a kRegionSize x kRegionSize group of chunk columns in the XZ
// plane. Regions remain 2D event-routing work units even though chunks are 3D.
// =============================================================================
static constexpr int kRegionSize = 8;

// Convert to the XZ region coordinate. Y is fixed to zero so every vertical
// chunk in the same column maps to the same EventBus inbox.
FORCEINLINE ChunkCoord ChunkToRegionCoord(const ChunkCoord& cc) {
    return ChunkCoord(
        FloorDiv(cc.x, kRegionSize),
        0,
        FloorDiv(cc.z, kRegionSize)
    );
}

MACROMC_WORLD_NAMESPACE_END

#endif // MACROMC_WORLD_CHUNK_COORD_H
