/*
 * Created: 2026/11/23
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_LOD_LOD_H
#define MACROMC_LOD_LOD_H

#include <array>
#include <cstdint>
#include <span>
#include <vector>

#include "meshing/greedy_mesher.h"
#include "world/chunk_data.h"

MACROMC_NAMESPACE_BEGIN

inline constexpr uint8_t kLodMaxLevel = 12;
inline constexpr uint8_t kLodFullHeightLevel = 6;
inline constexpr uint32_t kLodSimplifierVersion = 6; // Used for database fingerprinting.

// Child index packs its octant as bit 0 = X, bit 1 = Y, bit 2 = Z; child_mask
// holds one such bit per child. Above kLodFullHeightLevel a parent no longer
// splits Y, so only the four Y-bit-clear children (0, 1, 4, 5) exist. These
// mirror the renderer's kGigaVoxelLFC* constants and must stay in sync.
inline constexpr uint32_t kLodChildCount = 8;
inline constexpr uint32_t kLodChildYBit = 1u << 1;
inline constexpr uint32_t kLodAllChildrenMask = 0xFF;
inline constexpr uint32_t kLodHorizontalChildMask = 0x33;

// One bit per boundary cell records whether any finest descendant on that
// contact face is air. Parent masks fold only the child cells on the same face,
// so the metadata survives every simplification step without the interior voxels.
class LodBoundaryAirMask {
public:
    static constexpr size_t kWordCount = kLodBoundaryAirMaskWords;

    static uint32_t GetFaceCellCount(BlockFace face);
    static glm::ivec3 GetFaceCell(BlockFace face, uint32_t index);
    // Face-cell bit layout of `words`: the face occupies GetFaceWordCount(face)
    // words from GetFaceWordOffset(face), one bit per cell in row-major order
    // with GetFaceUSize(face) cells per row. Readers that test many cells at
    // once use these to mask whole bit ranges.
    static uint32_t GetFaceWordOffset(BlockFace face);
    static uint32_t GetFaceWordCount(BlockFace face);
    static uint32_t GetFaceUSize(BlockFace face);
    static uint32_t GetFaceVSize(BlockFace face);
    bool IsFaceValid(BlockFace face) const;
    bool ContainsAir(BlockFace face, uint32_t x, uint32_t y, uint32_t z) const;
    void SetContainsAir(BlockFace face, uint32_t x, uint32_t y, uint32_t z, bool contains_air);
    void SetFaceFromChunk(BlockFace face, const ChunkData & chunk);

    uint32_t valid_faces = 0;
    std::array<uint64_t, kWordCount> words {};
};

enum class LodSourceKind : uint8_t {
    kChunkDerived,
    kFallback,
    kProvisional,
};

struct LodNodeKey {
    ChunkCoord base_leaf_coord {};
    uint8_t level = 0;
    bool operator == (const LodNodeKey &) const = default;
};

struct LodNodeKeyHash {
    size_t operator () (const LodNodeKey & key) const;
};

class LodHierarchy {
public:
    static uint32_t GetLevelScale(uint8_t level);
    static LodNodeKey GetParentKey(LodNodeKey child);
    static LodNodeKey GetChildKey(LodNodeKey parent, uint32_t child_index);
    static uint32_t GetChildIndex(LodNodeKey parent, LodNodeKey child);
    // Full set of geometric children a level may have, from the same Y-split rule
    // as GetChildKey. Use instead of hard-coding 0xFF / 0x33.
    static uint32_t GetFullChildMask(uint8_t level);
    // Whether a node of `level` touches a neighbour in `direction` (0..5: -X,
    // +X, -Y, +Y, -Z, +Z). From the full-height level on a node spans the whole
    // world column and has none above or below.
    static bool HasContactDirection(uint8_t level, uint32_t direction) {
        return level < kLodFullHeightLevel || direction < 2 || direction > 3;
    }
};

struct LodNodeData {
    LodNodeKey key {};
    TRef<ChunkData> chunk {};
    // Producer-side topology summary: bit i marks geometric child i (X/Y/Z bit
    // layout) as non-empty, set by BuildParent from the actual children. The
    // renderer reads it to skip definitively-empty (mask-0) children without
    // requesting or registering them. Valid bits: LodHierarchy::GetFullChildMask.
    // Provisional nodes conservatively set the full mask (no per-child occupancy).
    uint32_t child_mask = 0;
    // Bit i marks child i of child_mask as solid throughout: it holds no air
    // cell, so a mesh of the child shows nothing from inside it. Whether the
    // child shows anything then depends on the air across the parent's side next
    // to it (LodSimplifier::SelectMeshChildren). Set by BuildParent; 0 for
    // provisional data.
    uint32_t solid_child_mask = 0;
    LodSourceKind source_kind = LodSourceKind::kChunkDerived;
    // Version of the meshing inputs that produced this data. Leaves take it
    // from the world's mesh revision counter; a parent carries the newest
    // revision among its children. Equal revisions mean equal meshes.
    uint64_t mesh_revision = 0;
    uint64_t source_fingerprint = 0;
    LodBoundaryAirMask boundary_air {};

    bool IsEmpty() const;
};

class LodSimplifier {
public:
    // Children may include empty entries, but every entry's key must be an
    // immediate child of parent. The parent's 32x64x32 lattice covers the
    // union of the children's volumes: horizontal resolution always halves,
    // and vertical resolution halves up to kLodFullHeightLevel (a single node
    // spans the full world height beyond it). Each parent cell folds the
    // 2x2x2 (or 2x1x2 above full height) child cells it covers inside its one
    // owning child. Selection is deterministic: among the folded non-air
    // cells, the block of the highest rank wins (BlockDefinition::lod_opacity),
    // and equal ranks go to the positive Y/Z/X corner. Air takes no part: a
    // fold of nothing but low-ranked blocks, such as fences, keeps one of
    // them, a cell that the mesh of a folded level draws as a cube.
    static LodNodeData BuildParent(LodNodeKey parent, std::span<const LodNodeData> children);

    // The children of `parent` that a mesh can show, as a subset of
    // `child_mask`. A child that holds air has a face of its own. One that is
    // solid throughout (solid_child_mask) has a face only where the region
    // across the parent's side next to it holds air: `contacts[d]` is the
    // boundary mask of the neighbour in direction d, on its face d, the one
    // that looks back at the parent. A null entry, or one whose face is not
    // valid, keeps every child of that side: the contact is unknown.
    static uint32_t SelectMeshChildren(LodNodeKey parent, uint32_t child_mask, uint32_t solid_child_mask,
                                        const std::array<const LodBoundaryAirMask *, 6> & contacts);

    // Face mask of the final `parent` on `face`, folded from the children that
    // lie on that face. This is the fold BuildParent applies, so the result
    // equals that face of a parent built from all of its children: a reader
    // holding either the parent or its children computes the same mask.
    // The caller passes every child on the face.
    static LodBoundaryAirMask FoldFace(LodNodeKey parent, BlockFace face,
                                        std::span<const LodNodeData> face_children);
};

class LodMesher {
public:
    explicit LodMesher(const BlockRegistry & registry);

    // Mesh in the node's unit LOD-block lattice, then scale positions to meters
    // (2^level blocks per cell horizontally and 2^min(level, kLodFullHeightLevel)
    // vertically). Neighbors may be exact, same-level or different-level nodes.
    // A boundary face is culled only when every finest contact cell is non-air;
    // missing data and invalid masks conservatively keep the face. Overlapping
    // exact-region and LFC coverage is merged so air in one representation does
    // not hide solid contact in another. Neighbor chunks are optional when their
    // boundary masks carry the required occupancy. Blocks with an alpha mask
    // are drawn as solid cubes. So is a block with a shape set on a folded
    // level, which kept the block and dropped its shape; on level 0, whose
    // cells are still single blocks, it keeps its shape.
    VoxelMeshJobResult Mesh(const LodNodeData & node,
                            std::span<const LodNodeData> neighbors) const;

private:
    TRef<GreedyMesher> exact_mesher_;
    TRef<GreedyMesher> folded_mesher_;
};

MACROMC_NAMESPACE_END

#endif // MACROMC_LOD_LOD_H
