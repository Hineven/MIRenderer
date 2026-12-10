/*
 * Created: 2026/06/15
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_MESHING_GREEDY_MESHER_H
#define MACROMC_MESHING_GREEDY_MESHER_H

#include <cstdint>
#include <unordered_map>

#include "meshing/common.h"
#include "meshing/types.h"
#include "core/refcounted.h"
#include "registry/block_def.h"     // BlockDefinition
#include "registry/block_registry.h"// BlockRegistry
#include "world/chunk_data.h"       // ChunkData
#include "world/chunk_coord.h"
#include "world/types.h"

#include <glm/glm.hpp>

MACROMC_MESHING_NAMESPACE_BEGIN

// A read-only voxel accessor that can cross chunk boundaries.
// The greedy mesher queries block ids via this interface so that boundary
// faces (which touch neighbor chunks / neighbor subchunks) can be culled
// correctly. Returning kAirBlockId ("air") for out-of-range or unloaded
// positions yields a conservative mesh: boundary faces are kept when the
// neighbor is unknown, matching the streaming design in PLAN.md §3.4.
//
// Implementations:
//   - SingleChunkVoxelSource: only the center chunk is known; everything
//     outside is treated as air (conservative boundary faces).
//   - NeighborAwareVoxelSource (in ChunkMeshingContext): resolves neighboring
//     chunks through an immutable TRef snapshot.
class VoxelSource {
public:
    virtual ~VoxelSource() = default;

    // Get the BlockId at world-space block coordinates (bx, by, bz).
    // Must be safe to call from worker threads. Out-of-loaded-range queries
    // return kAirBlockId (air) -> conservative meshing.
    virtual MACROMC_REGISTRY_NAMESPACE::BlockId GetBlockIdAtWorld(int32_t bx, int32_t by, int32_t bz) const = 0;
};

// Conservative single-chunk source: knows only one chunk, treats everything
// outside it as air. Useful for unit-testing the algorithm in isolation and
// as the fallback when neighbors are not loaded.
class SingleChunkVoxelSource : public VoxelSource {
public:
    // chunk_origin = world-space block origin (0,0,0 corner) of the chunk.
    explicit SingleChunkVoxelSource(const MACROMC_WORLD_NAMESPACE::ChunkData& chunk,
                                    const MACROMC_WORLD_NAMESPACE::ChunkCoord& chunk_coord);

    MACROMC_REGISTRY_NAMESPACE::BlockId GetBlockIdAtWorld(int32_t bx, int32_t by, int32_t bz) const override;

private:
    const MACROMC_WORLD_NAMESPACE::ChunkData& chunk_;
    MACROMC_WORLD_NAMESPACE::ChunkCoord chunk_coord_;
    glm::ivec3 origin_;   // world-space block origin of the chunk
};

// How the mesher treats a block whose texture has an alpha mask.
enum class GreedyMaskedBlockMode : uint8_t {
    // Cutout: the block hides no face of the blocks in front of it, and a
    // mesh that holds one is flagged as not opaque, for alpha testing.
    kCutout,
    // Opaque: the block hides faces like a solid one and the mesh is opaque.
    kOpaque,
    // Non-liquid blocks are opaque; liquid keeps its class and its own draw group.
    kOpaqueExceptLiquid,
};

// How the mesher draws a block with a shape set (BlockDefinition::shape_set).
enum class GreedyModelMode : uint8_t {
    // Model: the block takes the shape its shape key selects, and the cell
    // is no cube.
    kModel,
    // Unit cube: the block is a cube that fills its cell and hides faces like
    // a solid one. For an LFC node of a folded level: the fold kept the block
    // and dropped its shape. A liquid cell fills its cell in this mode too.
    kUnitCube,
};

// The shape of a liquid cell (BlockClass::kLiquid).
enum class LiquidCell : uint8_t {
    kNone = 0, // not a liquid block
    kFull,     // a liquid above it: the cell is filled
    kSurface,  // no liquid above it: BlockDefinition::liquid_surface_height tall
};

// GreedyMesher: stateless greedy meshing over a 16x16x16 subchunk or a whole
// chunk.
//
// Algorithm (per the design in gigavoxel_lod_definition.md §3.1 / §7.3):
//   - Iterate the 6 face directions independently.
//   - For each direction, build a mask of "visible face" flags: a face of
//     block B is visible iff B renders that face AND the block across does
//     not hide it. A face-solid block hides it (stone); so does a block of
//     B's own kind when B is mergeable (leaves, water, glass against their
//     own kind). Air, water and leaves hide no face of another kind: the face
//     behind shows through their holes.
//   - Greedily merge contiguous visible faces of one block type that show the
//     same atlas tile on that face. An axis-oriented block picks its tile by
//     its state, so two logs along different axes stay apart.
//   - Vertices are position-only and welded by chunk-local position within the
//     mesh unit; each triangle records its atlas tile in
//     VoxelMesh::triangle_materials. The shader derives the face normal and
//     per-block tiling coordinate from the positions, so the pattern phase is
//     independent of how quads were merged. Greedy quad borders are split at
//     every grid corner on them, keeping adjacent edge segments identical.
//   - A triangle belongs to the class of the block it meshes. The triangles
//     of a mesh are grouped by class in BlockClass enum order (see VoxelMesh).
//   - A block with a shape set is no cube. In the model mode, MeshBlockModels
//     emits the faces of the shape its neighbours select, at fractional
//     positions and unwelded. A face on the cell boundary is left out when
//     the neighbor in front of it hides it. In the unit cube mode the block
//     takes the cube path like a solid block.
//   - A liquid has two shapes (LiquidCell). The top face and the upper edge
//     of the side faces of a surface cell lie at liquid_surface_height; the
//     block of the shore next to it shows its own side above them. Cells of
//     different shapes never merge. A full cell that has a surface cell of
//     the same liquid at its side shows the strip of its side face above it.
//     The top of a surface cell and the strip at the level above it can meet
//     at one corner of the grid a cell apart in height: their vertices are
//     welded each with the faces of its own cell only.
//
// The mesher is constructed with the BlockRegistry (to resolve per-face
// solid/render flags and texture indices, also by block state) and reused
// across many subchunks. The masked block mode is that of the representation
// the mesh is for: cutout for the exact chunks (VC and TFC), opaque except
// liquid for LFC. The model mode is the model mode everywhere but the LFC
// nodes of folded levels.
class GreedyMesher : public mi::RefCounted<> {
public:
    explicit GreedyMesher(const MACROMC_REGISTRY_NAMESPACE::BlockRegistry& registry,
                          GreedyMaskedBlockMode masked_blocks = GreedyMaskedBlockMode::kCutout,
                          GreedyModelMode model_blocks = GreedyModelMode::kModel);

    // Mesh one subchunk of `chunk` into `out_mesh`.
    //   chunk_coord : (shell) world-space chunk coordinate of `chunk` (for neighbor lookup).
    //   subchunk_index  : linear subchunk index within the chunk (0..15).
    //   source      : voxel accessor for neighbor queries (crosses chunk boundary).
    void MeshSubChunk(const MACROMC_WORLD_NAMESPACE::ChunkData& chunk,
                      const MACROMC_WORLD_NAMESPACE::ChunkCoord& chunk_coord,
                      uint8_t subchunk_index,
                      const VoxelSource& source,
                      VoxelMesh& out_mesh) const;

    // Mesh the whole chunk as one mesh (cross-subchunk merging + welding), for
    // far-chunk modes without per-subchunk culling. The VC path uses
    // MeshSubChunk.
    void MeshChunk(const MACROMC_WORLD_NAMESPACE::ChunkData& chunk,
                   const MACROMC_WORLD_NAMESPACE::ChunkCoord& chunk_coord,
                   const VoxelSource& source,
                   VoxelMesh& out_mesh) const;

private:
    struct GreedyQuad {
        int d, u, v;
        int depth;
        int u0, v0, w, h;
        int8_t normal_sign;
        MACROMC_REGISTRY_NAMESPACE::BlockId owner;
        uint32_t texture;
        BlockClass mesh_class;
        uint8_t extent;
    };

    // Where MeshFaceDirection appends to. Until GroupTrianglesByClass runs,
    // `triangle_classes` holds the class of every triangle of `mesh`.
    struct MeshSink {
        VoxelMesh& mesh;
        std::vector<uint8_t> triangle_classes;
        std::vector<GreedyQuad> greedy_quads;
    };

    const MACROMC_REGISTRY_NAMESPACE::BlockRegistry& registry_;
    GreedyMaskedBlockMode masked_blocks_;
    GreedyModelMode model_blocks_;

    // Resolve the atlas tile index for a face of a block in `state`. Air returns 0.
    uint32_t GetTextureIndex(MACROMC_REGISTRY_NAMESPACE::BlockId block_id,
                             uint16_t state,
                             MACROMC_WORLD_NAMESPACE::BlockFace face) const;

    // Is `block_id`'s `face` solid (culls the neighbor's opposing face)? A
    // block with an alpha mask is solid while `masked_opaque` holds, and so
    // is a block with a shape set in the unit cube mode.
    bool IsFaceSolid(MACROMC_REGISTRY_NAMESPACE::BlockId block_id,
                     MACROMC_WORLD_NAMESPACE::BlockFace face,
                     bool masked_opaque) const;

    // Does the block `front` hide the face of `owner` that looks at it
    // through `front_face`, the face of `front` that looks back? A solid
    // front does, and so does the owner's own kind when the owner merges
    // with it.
    bool HidesFace(MACROMC_REGISTRY_NAMESPACE::BlockId owner,
                   MACROMC_REGISTRY_NAMESPACE::BlockId front,
                   MACROMC_WORLD_NAMESPACE::BlockFace front_face,
                       bool masked_opaque) const;

    // Should this block be rendered at all?
    bool IsRenderable(MACROMC_REGISTRY_NAMESPACE::BlockId block_id) const;

    // The block at `local`, which may lie outside of the chunk.
    MACROMC_REGISTRY_NAMESPACE::BlockId BlockAt(const ChunkData& chunk,
                                                const VoxelSource& source,
                                                const glm::ivec3& local) const;

    // The shape of the liquid cell at `local`, which may lie outside of the
    // chunk; kNone for every block that is no liquid.
    LiquidCell LiquidCellAt(const ChunkData& chunk,
                            const VoxelSource& source,
                            const glm::ivec3& local) const;

    // The side face of a full liquid cell shows above a surface cell of the
    // same liquid: the face between the two is lower than the full cell.
    // `owner_shape` is the shape of the cell that owns the face, `front_cell`
    // the cell in front of it, at its side.
    bool ShowsLiquidStrip(const ChunkData& chunk,
                          const VoxelSource& source,
                          MACROMC_REGISTRY_NAMESPACE::BlockId owner,
                          LiquidCell owner_shape,
                          MACROMC_REGISTRY_NAMESPACE::BlockId front,
                          const glm::ivec3& front_cell) const;

    // True when a uniform subchunk cannot contribute a face: its block shows
    // none of the six faces, or every cell across each face it does show is
    // face-solid. Mirrors the per-cell rule of MeshFaceDirection exactly.
    bool IsUniformSubchunkHidden(const MACROMC_WORLD_NAMESPACE::ChunkData& chunk,
                                 uint8_t subchunk_index,
                                 const VoxelSource& source,
                                 bool masked_opaque) const;

    // Meshing primitive for one axis direction.
    // d            : axis index 0=X, 1=Y, 2=Z (sweep along this axis).
    // u, v         : the two transverse axes.
    // u_base/count, v_base/count : transverse ranges in chunk-local block coords.
    // sweep_base/count : sweep range along d, in chunk-local block coords.
    // normal_sign  : +1 (positive face) or -1 (negative face).
    // sink         : receives the merged quads for border stitching and emission.
    void MeshFaceDirection(const ChunkData& chunk,
                           const VoxelSource& source,
                           int d, int u, int v,
                           int u_base, int u_count,
                           int v_base, int v_count,
                           int sweep_base, int sweep_count,
                           int8_t normal_sign,
                           bool masked_opaque,
                           MeshSink& sink) const;

    // Split quad borders at their grid corners, then emit triangles through weld_map.
    void EmitGreedyQuads(MeshSink& sink,
                         std::unordered_map<uint32_t, uint32_t>& weld_map) const;

    // Emits the blocks with a shape set in the block range [origin, origin +
    // size) of the chunk, chunk-local. The shape of a cell follows its four
    // horizontal neighbors: read from the chunk, or through the source
    // outside of it. Nothing is emitted when the palette of the chunk holds
    // no such block, and the call is skipped in the unit cube mode.
    void MeshBlockModels(const ChunkData& chunk,
                         const VoxelSource& source,
                         const glm::ivec3& origin,
                         const glm::ivec3& size,
                         bool masked_opaque,
                         MeshSink& sink) const;

    // The class of the triangles a face of the block becomes. The masked mode
    // folds non-liquid blocks into the opaque class when it requests opaque
    // geometry; kOpaqueExceptLiquid also keeps liquid in its own class.
    BlockClass GetMeshClass(BlockId block_id, bool masked_opaque) const;

    // Groups the triangles of `sink.mesh` by class in BlockClass enum order
    // and derives its class counts and `opaque` flag from them. Every triangle
    // must have its class in `sink.triangle_classes`; the list is emptied.
    static void GroupTrianglesByClass(MeshSink& sink);
};

MACROMC_MESHING_NAMESPACE_END

#endif // MACROMC_MESHING_GREEDY_MESHER_H
