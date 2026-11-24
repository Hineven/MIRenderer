/*
 * Created: 2026/11/23
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_LOD_LOD_H
#define MACROMC_LOD_LOD_H

#include <cstdint>
#include <span>
#include <vector>

#include "meshing/greedy_mesher.h"
#include "world/chunk_data.h"

MACROMC_NAMESPACE_BEGIN

inline constexpr uint8_t kLodMaxLevel = 12;
inline constexpr uint8_t kLodFullHeightLevel = 6;
inline constexpr uint32_t kLodSimplifierVersion = 2;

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
};

struct LodNodeData {
    LodNodeKey key {};
    TRef<ChunkData> chunk {};
    uint32_t child_mask = 0;
    LodSourceKind source_kind = LodSourceKind::kChunkDerived;
    uint64_t source_revision = 0;
    uint64_t source_fingerprint = 0;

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
};

class LodMesher {
public:
    explicit LodMesher(const BlockRegistry & registry);

    // Mesh in the node's unit LOD-block lattice, then scale positions to meters
    // (2^level blocks per cell horizontally, 2^min(level, kLodFullHeightLevel)
    // vertically). Materials remain atlas tile ids for the bridge's
    // direct-color conversion. `same_level_neighbors` are adjacent nodes at the
    // same level; boundary faces shared with a provided neighbor are culled.
    // Missing neighbors are treated as air (conservative boundary faces).
    VoxelMeshJobResult Mesh(const LodNodeData & node,
                            std::span<const LodNodeData> same_level_neighbors) const;

private:
    TRef<GreedyMesher> mesher_;
};

MACROMC_NAMESPACE_END

#endif // MACROMC_LOD_LOD_H
