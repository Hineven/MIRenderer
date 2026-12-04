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
#include "world/types.h"      // BlockFace, kSubChunkSize, kSubChunksPerChunk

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
// Position only: the normal comes from the triangle winding and the material
// from VoxelMesh::triangle_materials, so a position welds into one vertex
// regardless of how many quads/materials share it.
// =============================================================================

struct VoxelVertex {
    glm::vec3 position;        // chunk-local vertex position (meters; world = chunk world origin + position)

    VoxelVertex() = default;
    explicit VoxelVertex(glm::vec3 pos) : position(pos) {}
};

// VoxelMesh: output of greedy meshing for one meshing unit (per subchunk by default).
// Pure host data; handed to a render-thread upload path in a later task.
//
// The triangles are grouped by the class of the block they mesh, in BlockClass
// enum order: the triangles of class c are
// [GetFirstTriangle(c), GetFirstTriangle(c) + GetTriangleCount(c)).
struct VoxelMesh {
    std::vector<VoxelVertex>  vertices;
    std::vector<uint32_t>     indices;
    // One entry per triangle (indices.size() / 3), in the same order as the
    // index buffer. Low 16 bits are the atlas tile index; high 16 bits are
    // reserved for material flags.
    std::vector<uint32_t>     triangle_materials;
    uint32_t triangle_class_counts[static_cast<int>(BlockClass::kCount)] = {};
    bool opaque {true}; // true if all triangles are opaque (no alpha testing)

    void Clear() {
        vertices.clear();
        indices.clear();
        triangle_materials.clear();
        for (uint32_t& count : triangle_class_counts) {
            count = 0;
        }
    }

    bool IsEmpty() const { return indices.empty(); }

    uint32_t GetTriangleCount() const {
        return static_cast<uint32_t>(indices.size()) / 3;
    }

    uint32_t GetTriangleCount(BlockClass cls) const {
        return triangle_class_counts[static_cast<int>(cls)];
    }

    // Index of the first triangle of the class.
    uint32_t GetFirstTriangle(BlockClass cls) const {
        uint32_t first = 0;
        for (int c = 0; c < static_cast<int>(cls); ++c) {
            first += triangle_class_counts[c];
        }
        return first;
    }
};

// Result of meshing a whole chunk: one VoxelMesh per linear subchunk index.
// Empty entries produced no geometry (were empty / fully culled).
struct VoxelMeshJobResult {
    std::vector<VoxelMesh> subchunk_meshes;   // size == kSubChunksPerChunk

    void Init() {
        subchunk_meshes.resize(MACROMC_WORLD_NAMESPACE::kSubChunksPerChunk);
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
