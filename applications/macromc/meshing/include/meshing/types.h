/*
 * Created: 2026/06/15
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_MESHING_TYPES_H
#define MACROMC_MESHING_TYPES_H

#include <cstdint>
#include <vector>

#include "meshing/common.h"
#include "registry/types.h"   // BlockId
#include "world/types.h"      // BlockFace, kSubChunkSize, kSubChunksPerChunkY

#include <glm/glm.hpp>

MACROMC_MESHING_NAMESPACE_BEGIN

// =============================================================================
// Block texture atlas model (CPU side).
//
// The atlas is ONE 2D texture split into a grid of square block tiles. Two
// knobs define it; the texture dimensions are derived from them:
//
//   atlas width  = kAtlasTilesPerRow * kAtlasTileTexelSize
//   atlas height = kAtlasTilesPerCol * kAtlasTileTexelSize
//
// Nothing downstream should assume concrete numbers: the tile -> UV mapping is
// derived from these constants, and the shader side mirrors tiles-per-row as
// GIGA_VOXEL_ATLAS_TILES_PER_ROW (SharedGigaVoxel.hlsl) and derives its UV
// extent from it. Keep the two values in sync; keep tiles-per-row a power of
// two so the UV extent is exact in float.
//
// UV convention: a block with texture_index t occupies grid cell
//   tileX = t % kAtlasTilesPerRow, tileY = t / kAtlasTilesPerRow
// whose atlas-space origin (bottom-left of the tile, in 0..1 atlas UV) is
//   uvBase = (tileX, tileY) * kAtlasTileUVExtent
//
// A greedy quad spanning N blocks of the same type repeats its tile N times.
// No per-vertex UV is stored: the shader derives the tile-local coordinate from
// the chunk-local position and the face normal, then tiles with frac().
// Chunk-local positions are integers at block corners, so the phase is exact
// and independent of how the quad was merged.
//
// This CPU-side module only computes uv_base and the tile index; atlas GPU
// upload is a separate task.
// =============================================================================

// Atlas layout knobs. Everything else is derived.
static constexpr uint32_t kAtlasTileTexelSize = 16;          // tile edge, in texels
static constexpr uint32_t kAtlasTilesPerRow   = 256;         // grid cells across
static constexpr uint32_t kAtlasTilesPerCol   = 256;         // grid cells down
static constexpr uint32_t kAtlasTileCount     = kAtlasTilesPerRow * kAtlasTilesPerCol;

// Derived atlas texel dimensions.
static constexpr uint32_t kAtlasWidthTexels  = kAtlasTilesPerRow * kAtlasTileTexelSize;
static constexpr uint32_t kAtlasHeightTexels = kAtlasTilesPerCol * kAtlasTileTexelSize;

// One grid cell in 0..1 atlas UV.
static constexpr float kAtlasTileUVExtent = 1.0f / static_cast<float>(kAtlasTilesPerRow);

static_assert((kAtlasTilesPerRow & (kAtlasTilesPerRow - 1)) == 0,
              "kAtlasTilesPerRow must be a power of two so the tile UV extent is exact in float");
static_assert(kAtlasTileCount <= 65536,
              "tile ids are stored as uint16_t in block definitions");

// Compute the atlas-space origin (bottom-left) of a tile by its index.
// Returns UV in 0..1 atlas space. `tile_index` is an atlas tile index, NOT a
// BlockId (several blocks may reference the same tile).
FORCEINLINE glm::vec2 AtlasTileOriginUV(uint32_t tile_index) {
    uint32_t t = tile_index;
    uint32_t tileX = t % kAtlasTilesPerRow;
    uint32_t tileY = t / kAtlasTilesPerRow;
    return glm::vec2(tileX * kAtlasTileUVExtent, tileY * kAtlasTileUVExtent);
}

// =============================================================================
// VoxelVertex: greedy-meshed vertex format.
//
// Carries uv_base + texture_index so the shader can locate the block's atlas
// tile; the per-pixel tiling coordinate is derived from `position` (chunk-local)
// and `normal` instead of being stored per vertex.
//
// Extensibility: PBR channels (normal/ORM/emissive maps) and per-face tiles
// can be added here without changing the greedy-meshing algorithm.
// =============================================================================

struct VoxelVertex {
    glm::vec3 position;        // chunk-local vertex position (meters; world = chunk world origin + position)
    glm::vec3 normal;          // face normal (one of ±X/±Y/±Z)
    glm::vec2 uv_base;         // atlas-space origin (bottom-left) of the block's tile
    uint32_t  texture_index;   // per-face tile index (from BlockDefinition::GetFaceTexture)

    VoxelVertex() = default;
    VoxelVertex(glm::vec3 pos, glm::vec3 nrm, glm::vec2 base, uint32_t tex)
        : position(pos), normal(nrm), uv_base(base), texture_index(tex) {}
};

// VoxelMesh: output of greedy meshing for one meshing unit (per subchunk by default).
// Pure host data; handed to a render-thread upload path in a later task.
struct VoxelMesh {
    std::vector<VoxelVertex>  vertices;
    std::vector<uint32_t>     indices;
    bool opaque {true}; // true if all quads are opaque (no alpha testing)

    void Clear() {
        vertices.clear();
        indices.clear();
    }

    bool IsEmpty() const { return indices.empty(); }

    uint32_t GetTriangleCount() const {
        return static_cast<uint32_t>(indices.size()) / 3;
    }
};

// Result of meshing a whole chunk: one VoxelMesh per subchunk (0..kSubChunksPerChunkY-1).
// Null entry means the subchunk produced no geometry (was empty / all culled).
struct VoxelMeshJobResult {
    std::vector<VoxelMesh> subchunk_meshes;   // size == kSubChunksPerChunkY

    void Init() {
        subchunk_meshes.resize(MACROMC_WORLD_NAMESPACE::kSubChunksPerChunkY);
    }

    void Clear() {
        for (auto& m : subchunk_meshes) m.Clear();
    }

    uint32_t GetTotalTriangleCount() const {
        uint32_t total = 0;
        for (const auto& m : subchunk_meshes) total += m.GetTriangleCount();
        return total;
    }
};

MACROMC_MESHING_NAMESPACE_END

#endif // MACROMC_MESHING_TYPES_H
