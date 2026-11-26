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
inline constexpr uint32_t kLodSimplifierVersion = 4; // Used for database fingerprinting.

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
    LodSourceKind source_kind = LodSourceKind::kChunkDerived;
    uint64_t source_revision = 0;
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
    // cells, selection follows Voxy's mip rule: highest opacity first, then the
    // positive Y/Z/X corner. The current opaque-only merge gives every non-air
    // block equal opacity, so upper surface blocks win over buried blocks.
    static LodNodeData BuildParent(LodNodeKey parent, std::span<const LodNodeData> children);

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
    // are drawn as solid cubes.
    VoxelMeshJobResult Mesh(const LodNodeData & node,
                            std::span<const LodNodeData> neighbors) const;

private:
    TRef<GreedyMesher> mesher_;
};

MACROMC_NAMESPACE_END

#endif // MACROMC_LOD_LOD_H
