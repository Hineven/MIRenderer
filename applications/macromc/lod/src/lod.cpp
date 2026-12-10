/*
 * Created: 2026/11/23
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "lod/lod.h"

#include <algorithm>
#include <array>
#include <unordered_map>

#include <xxhash.h>

#include "core/infra.h"
#include "world/chunk_codec.h"
#include "world/chunk_coord.h"
#include "world/shell_data.h"

MACROMC_NAMESPACE_BEGIN

namespace {

// Floor division that stays correct for negative lattice coordinates.
int FloorDivLod(int32_t value, int32_t divisor) {
    const int32_t quotient = value / divisor;
    const int32_t remainder = value % divisor;
    return quotient - (remainder < 0 ? 1 : 0);
}

uint64_t ComputeNodeFingerprint(const LodNodeData & node) {
    const auto encoded = EncodeChunk(*node.chunk);
    const uint64_t payload_hash = ComputeChunkPayloadHash(encoded);
    const int32_t coord[3] {node.key.base_leaf_coord.x, node.key.base_leaf_coord.y, node.key.base_leaf_coord.z};
    // One-shot XXH64 with seed chaining; the streaming state API would need
    // XXH_STATIC_LINKING_ONLY and is avoided here on purpose.
    uint64_t hash = payload_hash;
    hash = XXH64(coord, sizeof(coord), hash);
    hash = XXH64(&node.key.level, sizeof(node.key.level), hash);
    return XXH64(&node.mesh_revision, sizeof(node.mesh_revision), hash);
}

struct FaceLayout {
    uint32_t word_offset;
    uint32_t word_count;
    uint32_t u_size;
    uint32_t v_size;
};

FaceLayout GetFaceLayout(BlockFace face) {
    switch (face) {
        case BlockFace::kPosX: return {0, 32, kChunkSizeZ, kChunkSizeY};
        case BlockFace::kNegX: return {32, 32, kChunkSizeZ, kChunkSizeY};
        case BlockFace::kPosY: return {64, 16, kChunkSizeX, kChunkSizeZ};
        case BlockFace::kNegY: return {80, 16, kChunkSizeX, kChunkSizeZ};
        case BlockFace::kPosZ: return {96, 32, kChunkSizeX, kChunkSizeY};
        case BlockFace::kNegZ: return {128, 32, kChunkSizeX, kChunkSizeY};
        default: mi_check(false, "Invalid LOD boundary face.");
    }
    return {};
}

uint32_t GetFaceAxis(BlockFace face) {
    return static_cast<uint32_t>(face) / 2;
}

bool IsPositiveFace(BlockFace face) {
    return (static_cast<uint32_t>(face) & 1u) == 0;
}

glm::ivec3 MakeFaceCell(BlockFace face, uint32_t u, uint32_t v) {
    glm::ivec3 local(0);
    const uint32_t axis = GetFaceAxis(face);
    const uint32_t u_axis = axis == 0 ? 2 : 0;
    const uint32_t v_axis = axis == 1 ? 2 : 1;
    const glm::ivec3 dimensions(kChunkSizeX, kChunkSizeY, kChunkSizeZ);
    local[axis] = IsPositiveFace(face) ? dimensions[axis] - 1 : 0;
    local[u_axis] = static_cast<int32_t>(u);
    local[v_axis] = static_cast<int32_t>(v);
    return local;
}

uint32_t GetFaceCellIndex(BlockFace face, uint32_t x, uint32_t y, uint32_t z) {
    const glm::ivec3 local(x, y, z);
    const uint32_t axis = GetFaceAxis(face);
    const uint32_t u_axis = axis == 0 ? 2 : 0;
    const uint32_t v_axis = axis == 1 ? 2 : 1;
    const auto layout = GetFaceLayout(face);
    return static_cast<uint32_t>(local[v_axis]) * layout.u_size
        + static_cast<uint32_t>(local[u_axis]);
}

glm::ivec3 GetLodCellSize(uint8_t level) {
    const int32_t horizontal = static_cast<int32_t>(LodHierarchy::GetLevelScale(level));
    const int32_t vertical = static_cast<int32_t>(LodHierarchy::GetLevelScale(
        std::min(level, kLodFullHeightLevel)));
    return {horizontal, vertical, horizontal};
}

// True when the chunk holds no air cell. A uniform subchunk is decided by its
// palette index; a mixed one is scanned for an air index, since veins of other
// blocks make mixed subchunks common inside solid rock.
bool IsSolidThroughout(const ChunkData & chunk) {
    // Air by palette index, resolved once instead of once per cell.
    // Slot 0 is air by the palette's invariant.
    const Palette & palette = chunk.GetPalette();
    std::array<uint64_t, 4> air_by_index {};
    for (uint32_t index = 0; index < palette.GetSize(); ++index) {
        if (palette.GetEntries()[index].id == kAirBlockId) {
            air_by_index[index >> 6] |= 1ull << (index & 63u);
        }
    }
    const auto is_air = [&air_by_index](uint8_t index) {
        return ((air_by_index[index >> 6] >> (index & 63u)) & 1u) != 0;
    };
    constexpr uint32_t cells_per_subchunk = kSubChunkSize * kSubChunkSize * kSubChunkSize;
    for (uint32_t subchunk = 0; subchunk < kSubChunksPerChunk; ++subchunk) {
        const SubChunk & sub = chunk.GetSubChunk(static_cast<uint8_t>(subchunk));
        if (sub.IsEmpty()) return false;
        if (sub.IsUniform()) {
            if (is_air(sub.GetUniformIndex())) return false;
            continue;
        }
        const uint8_t * indices = sub.GetIndices();
        for (uint32_t cell = 0; cell < cells_per_subchunk; ++cell) {
            if (is_air(indices[cell])) return false;
        }
    }
    return true;
}

// Face `face` of `parent` from the masks of its children on that face. A cell
// of the face holds air when any of the child cells it covers on the same
// face does. A missing child counts as air. Only the children on the face are
// read; the other entries of `by_index` may be null.
void FoldFaceMask(LodNodeKey parent, BlockFace face,
                  const std::array<const LodNodeData *, kLodChildCount> & by_index,
                  LodBoundaryAirMask & out) {
    const bool vertical_merge = parent.level <= kLodFullHeightLevel;
    constexpr uint32_t kChildHalfX = static_cast<uint32_t>(kChunkSizeX / 2);
    constexpr uint32_t kChildHalfY = static_cast<uint32_t>(kChunkSizeY / 2);
    constexpr uint32_t kChildHalfZ = static_cast<uint32_t>(kChunkSizeZ / 2);
    const auto layout = GetFaceLayout(face);
    const uint32_t normal_axis = GetFaceAxis(face);
    const uint32_t u_axis = normal_axis == 0 ? 2 : 0;
    const uint32_t v_axis = normal_axis == 1 ? 2 : 1;
    const uint32_t v_fold = v_axis == 1 && !vertical_merge ? 1 : 2;
    const glm::ivec3 dimensions(kChunkSizeX, kChunkSizeY, kChunkSizeZ);
    for (uint32_t v = 0; v < layout.v_size; ++v) {
        for (uint32_t u = 0; u < layout.u_size; ++u) {
            const auto parent_local = MakeFaceCell(face, u, v);
            const uint32_t child_index = (parent_local.x / kChildHalfX)
                | ((vertical_merge ? parent_local.y / kChildHalfY : 0u) << 1)
                | ((parent_local.z / kChildHalfZ) << 2);
            const auto * child = by_index[child_index];
            bool contains_air = child == nullptr;
            for (uint32_t dv = 0; dv < v_fold && !contains_air; ++dv) {
                for (uint32_t du = 0; du < 2 && !contains_air; ++du) {
                    auto child_local = parent_local;
                    child_local[normal_axis] = IsPositiveFace(face)
                        ? dimensions[normal_axis] - 1 : 0;
                    child_local[u_axis] = (parent_local[u_axis] % (dimensions[u_axis] / 2)) * 2 + du;
                    if (v_fold == 2) {
                        child_local[v_axis] = (parent_local[v_axis] % (dimensions[v_axis] / 2)) * 2 + dv;
                    }
                    contains_air = !child->boundary_air.IsFaceValid(face)
                        || child->boundary_air.ContainsAir(
                            face, child_local.x, child_local.y, child_local.z);
                }
            }
            out.SetContainsAir(
                face, parent_local.x, parent_local.y, parent_local.z, contains_air);
        }
    }
    out.valid_faces |= 1u << static_cast<uint32_t>(face);
}

} // namespace

uint32_t LodBoundaryAirMask::GetFaceCellCount(BlockFace face) {
    const auto layout = GetFaceLayout(face);
    return layout.u_size * layout.v_size;
}

uint32_t LodBoundaryAirMask::GetFaceWordOffset(BlockFace face) {
    return GetFaceLayout(face).word_offset;
}

uint32_t LodBoundaryAirMask::GetFaceWordCount(BlockFace face) {
    return GetFaceLayout(face).word_count;
}

uint32_t LodBoundaryAirMask::GetFaceUSize(BlockFace face) {
    return GetFaceLayout(face).u_size;
}

uint32_t LodBoundaryAirMask::GetFaceVSize(BlockFace face) {
    return GetFaceLayout(face).v_size;
}

glm::ivec3 LodBoundaryAirMask::GetFaceCell(BlockFace face, uint32_t index) {
    const auto layout = GetFaceLayout(face);
    mi_check(index < layout.u_size * layout.v_size, "LOD boundary cell index is out of range.");
    return MakeFaceCell(face, index % layout.u_size, index / layout.u_size);
}

bool LodBoundaryAirMask::IsFaceValid(BlockFace face) const {
    return (valid_faces & (1u << static_cast<uint32_t>(face))) != 0;
}

bool LodBoundaryAirMask::ContainsAir(
    BlockFace face, uint32_t x, uint32_t y, uint32_t z) const {
    if (!IsFaceValid(face)) return true;
    const auto layout = GetFaceLayout(face);
    const uint32_t index = GetFaceCellIndex(face, x, y, z);
    return (words[layout.word_offset + index / 64] & (1ull << (index % 64))) != 0;
}

void LodBoundaryAirMask::SetContainsAir(
    BlockFace face, uint32_t x, uint32_t y, uint32_t z, bool contains_air) {
    const auto layout = GetFaceLayout(face);
    const uint32_t index = GetFaceCellIndex(face, x, y, z);
    auto & word = words[layout.word_offset + index / 64];
    const uint64_t bit = 1ull << (index % 64);
    if (contains_air) word |= bit;
    else word &= ~bit;
}

// Cell (u, v) of a face reads the block at the face's outermost block layer,
// at local[u_axis] = u and local[v_axis] = v (see MakeFaceCell). The face
// cuts through a grid of 16x16 subchunk faces. Terrain chunks are mostly
// empty or uniform subchunks, so each subchunk face is classified once and
// only mixed subchunks pay a per-block lookup. This runs for every leaf of
// every LOD reduction; the per-block form through ChunkData::GetBlockId cost
// about as much as generating the chunk.
void LodBoundaryAirMask::SetFaceFromChunk(BlockFace face, const ChunkData & chunk) {
    const auto layout = GetFaceLayout(face);
    const uint32_t axis = GetFaceAxis(face);
    const uint32_t u_axis = axis == 0 ? 2u : 0u;
    const uint32_t v_axis = axis == 1 ? 2u : 1u;
    const bool positive = IsPositiveFace(face);
    std::fill_n(words.begin() + layout.word_offset, layout.word_count, 0);

    // Air by palette index, resolved once per face instead of once per block.
    // Slot 0 is air by the palette's invariant.
    const Palette & palette = chunk.GetPalette();
    std::array<uint64_t, 4> air_by_index {};
    for (uint32_t index = 0; index < palette.GetSize(); ++index) {
        if (palette.GetEntries()[index].id == kAirBlockId) {
            air_by_index[index >> 6] |= 1ull << (index & 63u);
        }
    }
    const auto is_air = [&air_by_index](uint8_t index) {
        return ((air_by_index[index >> 6] >> (index & 63u)) & 1u) != 0;
    };

    // A 16-cell row of a subchunk face starts at bit v * u_size + u0. With
    // 32 cells per row and 64-bit words such a row never straddles a word.
    static_assert(kChunkSizeX == 32 && kChunkSizeZ == 32,
                  "Subchunk face rows must sit inside one mask word.");
    constexpr uint32_t n = kSubChunkSize;
    uint32_t chunk_local[3] {};
    chunk_local[axis] = positive
        ? (axis == 1 ? static_cast<uint32_t>(kChunkSizeY) : static_cast<uint32_t>(kChunkSizeX)) - 1u
        : 0u;
    // Block coordinate inside the subchunk along the face normal.
    const uint32_t fixed = positive ? n - 1u : 0u;
    for (uint32_t sv = 0; sv < layout.v_size / n; ++sv) {
        chunk_local[v_axis] = sv * n;
        for (uint32_t su = 0; su < layout.u_size / n; ++su) {
            chunk_local[u_axis] = su * n;
            const SubChunk & sub = chunk.GetSubChunk(
                ChunkLocalToSubChunkIndex(chunk_local[0], chunk_local[1], chunk_local[2]));
            const bool all_air = sub.IsEmpty() || (sub.IsUniform() && is_air(sub.GetUniformIndex()));
            const uint8_t * indices = (!all_air && !sub.IsUniform()) ? sub.GetIndices() : nullptr;
            for (uint32_t j = 0; j < n; ++j) {
                uint32_t row = 0;
                if (all_air) {
                    row = (1u << n) - 1u;
                } else if (indices) {
                    for (uint32_t i = 0; i < n; ++i) {
                        const uint32_t lx = axis == 0 ? fixed : i;
                        const uint32_t ly = axis == 1 ? fixed : j;
                        const uint32_t lz = axis == 2 ? fixed : (axis == 0 ? i : j);
                        row |= static_cast<uint32_t>(is_air(indices[GetBlockIndexInSubChunk(lx, ly, lz)])) << i;
                    }
                }
                if (row == 0) continue;
                const uint32_t bit = (sv * n + j) * layout.u_size + su * n;
                words[layout.word_offset + bit / 64] |= static_cast<uint64_t>(row) << (bit % 64);
            }
        }
    }
    valid_faces |= 1u << static_cast<uint32_t>(face);
}

namespace {

// VoxelSource over a center LOD node and exact, same-level or different-level
// neighbors. Contact masks make a finer neighbor conservative over a coarse
// face and let one coarse mask satisfy several finer faces.
class LodVoxelSource final : public VoxelSource {
public:
    LodVoxelSource(const LodNodeData & center, std::span<const LodNodeData> nodes)
        : center_(center),
          center_cell_size_(GetLodCellSize(center.key.level)),
          pseudo_origin_(ChunkCoordToBlockOrigin(center.chunk->GetCoord())) {
        for (const auto & node : nodes) {
            if (node.key.level > kLodMaxLevel) continue;
            by_level_[node.key.level].emplace(node.key.base_leaf_coord, &node);
        }
    }

    BlockId GetBlockIdAtWorld(int32_t bx, int32_t by, int32_t bz) const override {
        const glm::ivec3 local(bx, by, bz);
        const glm::ivec3 cell = local - pseudo_origin_;
        const glm::ivec3 dimensions(kChunkSizeX, kChunkSizeY, kChunkSizeZ);
        if (glm::all(glm::greaterThanEqual(cell, glm::ivec3(0)))
            && glm::all(glm::lessThan(cell, dimensions))) {
            return center_.chunk->GetBlockId(cell.x, cell.y, cell.z);
        }

        BlockFace neighbor_face = BlockFace::kPosX;
        uint32_t outside_axis = 0;
        if (cell.x < 0) neighbor_face = BlockFace::kPosX;
        else if (cell.x >= dimensions.x) neighbor_face = BlockFace::kNegX;
        else if (cell.y < 0) { neighbor_face = BlockFace::kPosY; outside_axis = 1; }
        else if (cell.y >= dimensions.y) { neighbor_face = BlockFace::kNegY; outside_axis = 1; }
        else if (cell.z < 0) { neighbor_face = BlockFace::kPosZ; outside_axis = 2; }
        else if (cell.z >= dimensions.z) { neighbor_face = BlockFace::kNegZ; outside_axis = 2; }
        else return kAirBlockId;

        const glm::ivec3 world = pseudo_origin_ + cell * center_cell_size_;
        // Exact-region masks can overlap finer LFC coverage near the exact
        // envelope. Air in one representation does not hide solid contact in
        // another, so keep looking through the available levels.
        for (uint32_t level = center_.key.level; level <= kLodMaxLevel; ++level) {
            // Most levels hold nothing for a given mesh; hashing the lookup
            // key for them dominated the boundary probes of low-level nodes.
            if (by_level_[level].empty()) continue;
            const BlockId id = ReadContactAtLevel(level, neighbor_face, world);
            if (id != kAirBlockId) return id;
        }

        // Evaluate each finer representation independently. Air or missing
        // coverage keeps that representation conservative, while another
        // overlapping representation can still establish a solid contact.
        for (int32_t level = static_cast<int32_t>(center_.key.level) - 1; level >= 0; --level) {
            if (by_level_[level].empty()) continue;
            const auto fine_size = GetLodCellSize(static_cast<uint8_t>(level));
            bool contact_solid = true;
            for (int32_t z = 0; z < center_cell_size_.z && contact_solid; z += fine_size.z) {
                for (int32_t y = 0; y < center_cell_size_.y && contact_solid; y += fine_size.y) {
                    for (int32_t x = 0; x < center_cell_size_.x && contact_solid; x += fine_size.x) {
                        if ((outside_axis == 0 && x != 0) || (outside_axis == 1 && y != 0)
                            || (outside_axis == 2 && z != 0)) continue;
                        const glm::ivec3 fine_world = world + glm::ivec3(x, y, z);
                        if (ReadContactAtLevel(level, neighbor_face, fine_world) == kAirBlockId) {
                            contact_solid = false;
                        }
                    }
                }
            }
            if (contact_solid) return BuiltinBlocks::kStoneId;
        }
        return kAirBlockId;
    }

private:
    BlockId ReadContactAtLevel(uint32_t level, BlockFace face, const glm::ivec3 & world) const {
        const auto cell_size = GetLodCellSize(static_cast<uint8_t>(level));
        const auto level_scale = static_cast<int32_t>(LodHierarchy::GetLevelScale(static_cast<uint8_t>(level)));
        const glm::ivec3 extent(kChunkSizeX * cell_size.x,
            kChunkSizeY * cell_size.y, kChunkSizeZ * cell_size.z);
        ChunkCoord base {
            FloorDivLod(world.x, extent.x) * level_scale,
            0,
            FloorDivLod(world.z, extent.z) * level_scale
        };
        if (level <= kLodFullHeightLevel) {
            base.y = FloorDivLod(world.y, extent.y) * level_scale;
        }
        const auto & nodes = by_level_[level];
        const auto [begin, end] = nodes.equal_range(base);
        for (auto it = begin; it != end; ++it) {
            const BlockId id = ReadContactCell(*it->second, face, world);
            if (id != kAirBlockId) return id;
        }
        return kAirBlockId;
    }

    BlockId ReadContactCell(
        const LodNodeData & node, BlockFace face, const glm::ivec3 & world) const {
        const auto cell_size = GetLodCellSize(node.key.level);
        const glm::ivec3 origin = ChunkCoordToBlockOrigin(node.key.base_leaf_coord);
        const glm::ivec3 relative = world - origin;
        const glm::ivec3 local(
            FloorDivLod(relative.x, cell_size.x),
            FloorDivLod(relative.y, cell_size.y),
            FloorDivLod(relative.z, cell_size.z));
        if (glm::any(glm::lessThan(local, glm::ivec3(0)))
            || local.x >= static_cast<int32_t>(kChunkSizeX)
            || local.y >= static_cast<int32_t>(kChunkSizeY)
            || local.z >= static_cast<int32_t>(kChunkSizeZ)) return kAirBlockId;
        if (node.key.level == 0 && node.chunk) {
            return node.chunk->GetBlockId(local.x, local.y, local.z);
        }
        if (node.boundary_air.ContainsAir(face, local.x, local.y, local.z)) return kAirBlockId;
        if (!node.chunk) return BuiltinBlocks::kStoneId;
        const BlockId id = node.chunk->GetBlockId(local.x, local.y, local.z);
        return id != kAirBlockId ? id : kAirBlockId;
    }

    const LodNodeData & center_;
    glm::ivec3 center_cell_size_;
    glm::ivec3 pseudo_origin_;
    std::array<std::unordered_multimap<ChunkCoord, const LodNodeData *, ChunkCoordHash>,
        kLodMaxLevel + 1> by_level_ {};
};

} // namespace

size_t LodNodeKeyHash::operator () (const LodNodeKey & key) const {
    size_t hash = ChunkCoordHash {}(key.base_leaf_coord);
    hash ^= std::hash<uint8_t> {}(key.level) + static_cast<size_t>(0x9E3779B9u)
        + (hash << 6) + (hash >> 2);
    return hash;
}

uint32_t LodHierarchy::GetLevelScale(uint8_t level) {
    mi_check(level <= kLodMaxLevel, "MacroMC LOD level exceeds the supported range.");
    return 1u << level;
}

LodNodeKey LodHierarchy::GetParentKey(LodNodeKey child) {
    mi_check(child.level < kLodMaxLevel, "MacroMC LOD root has no representable parent.");
    const int32_t child_scale = static_cast<int32_t>(GetLevelScale(child.level));
    const int32_t parent_span = child_scale * 2;
    LodNodeKey parent {child.base_leaf_coord, static_cast<uint8_t>(child.level + 1)};
    parent.base_leaf_coord.x = FloorDivLod(parent.base_leaf_coord.x, parent_span) * parent_span;
    parent.base_leaf_coord.z = FloorDivLod(parent.base_leaf_coord.z, parent_span) * parent_span;
    if (parent.level < kLodFullHeightLevel) {
        parent.base_leaf_coord.y = FloorDivLod(parent.base_leaf_coord.y, parent_span) * parent_span;
    } else {
        // Above the full-height level every node spans the whole world column,
        // so all children collapse onto the world bottom.
        parent.base_leaf_coord.y = 0;
    }
    return parent;
}

LodNodeKey LodHierarchy::GetChildKey(LodNodeKey parent, uint32_t child_index) {
    mi_check(parent.level > 0 && child_index < kLodChildCount, "Invalid MacroMC LOD child.");
    const uint8_t child_level = static_cast<uint8_t>(parent.level - 1);
    const int32_t child_scale = static_cast<int32_t>(GetLevelScale(child_level));
    LodNodeKey child {parent.base_leaf_coord, child_level};
    child.base_leaf_coord.x += static_cast<int32_t>(child_index & 1u) * child_scale;
    if (parent.level <= kLodFullHeightLevel) {
        child.base_leaf_coord.y += static_cast<int32_t>((child_index >> 1) & 1u) * child_scale;
    } else {
        child.base_leaf_coord.y = 0;
    }
    child.base_leaf_coord.z += static_cast<int32_t>((child_index >> 2) & 1u) * child_scale;
    return child;
}

uint32_t LodHierarchy::GetChildIndex(LodNodeKey parent, LodNodeKey child) {
    mi_check(parent.level > 0 && child.level + 1 == parent.level, "LOD nodes are not immediate relatives.");
    const int32_t scale = static_cast<int32_t>(GetLevelScale(child.level));
    const uint32_t x = static_cast<uint32_t>((child.base_leaf_coord.x - parent.base_leaf_coord.x) / scale);
    const uint32_t y = parent.level <= kLodFullHeightLevel
        ? static_cast<uint32_t>((child.base_leaf_coord.y - parent.base_leaf_coord.y) / scale) : 0;
    const uint32_t z = static_cast<uint32_t>((child.base_leaf_coord.z - parent.base_leaf_coord.z) / scale);
    mi_check(x < 2 && y < 2 && z < 2, "LOD child lies outside its parent.");
    return x | (y << 1) | (z << 2);
}

uint32_t LodHierarchy::GetFullChildMask(uint8_t level) {
    if (level == 0) return 0;
    if (level <= kLodFullHeightLevel) return kLodAllChildrenMask;
    return kLodHorizontalChildMask;
}

bool LodNodeData::IsEmpty() const {
    return !chunk || chunk->CountNonEmptySubChunks() == 0;
}

LodNodeData LodSimplifier::BuildParent(LodNodeKey parent, std::span<const LodNodeData> children) {
    mi_check(parent.level > 0, "An LOD parent must have a positive level.");
    const bool vertical_merge = parent.level <= kLodFullHeightLevel;
    constexpr uint32_t kChildHalfX = static_cast<uint32_t>(kChunkSizeX / 2);
    constexpr uint32_t kChildHalfY = static_cast<uint32_t>(kChunkSizeY / 2);
    constexpr uint32_t kChildHalfZ = static_cast<uint32_t>(kChunkSizeZ / 2);

    std::array<const LodNodeData *, kLodChildCount> by_index {};
    std::array<bool, kLodChildCount> nonempty {};
    LodNodeData result;
    result.key = parent;
    result.chunk = mi::Create<ChunkData>(parent.base_leaf_coord);
    result.chunk->Fill(kAirBlockId);
    result.source_kind = LodSourceKind::kChunkDerived;
    for (const auto & child : children) {
        const uint32_t index = LodHierarchy::GetChildIndex(parent, child.key);
        by_index[index] = &child;
        result.mesh_revision = std::max(result.mesh_revision, child.mesh_revision);
        if (child.source_kind != LodSourceKind::kChunkDerived) result.source_kind = LodSourceKind::kFallback;
    }
    // A parent's content is its children's content: the newest input revision
    // is the parent's revision, so equal numbers mean equal meshes everywhere.
    // Resolve emptiness once per child: IsEmpty() walks the subchunk table and
    // must not be repeated from the per-cell fold loop below.
    for (uint32_t child_index = 0; child_index < kLodChildCount; ++child_index) {
        nonempty[child_index] = by_index[child_index] != nullptr && !by_index[child_index]->IsEmpty();
    }

    // A child that is solid throughout has no face of its own. Whether a mesh
    // shows anything of it depends on the air across the parent's sides, which
    // SelectMeshChildren decides from the contacts of the moment.
    for (uint32_t child_index = 0; child_index < kLodChildCount; ++child_index) {
        if (nonempty[child_index] && IsSolidThroughout(*by_index[child_index]->chunk)) {
            result.solid_child_mask |= 1u << child_index;
        }
    }

    // Each parent cell folds the child cells it covers inside its one owning
    // child: the child index bits select which half of the parent volume the
    // cell lies in, they are not offsets within a child. Horizontal resolution
    // always halves; vertical resolution halves only up to the full-height
    // level, where one parent row already equals one child row.
    for (uint32_t z = 0; z < kChunkSizeZ; ++z) {
        for (uint32_t y = 0; y < kChunkSizeY; ++y) {
            for (uint32_t x = 0; x < kChunkSizeX; ++x) {
                const uint32_t child_index = (x / kChildHalfX)
                    | ((vertical_merge ? y / kChildHalfY : 0u) << 1)
                    | ((z / kChildHalfZ) << 2);
                if (!nonempty[child_index]) continue;
                const ChunkData & child_chunk = *by_index[child_index]->chunk;
                const uint32_t fold_x = (x % kChildHalfX) * 2;
                const uint32_t fold_y = vertical_merge ? (y % kChildHalfY) * 2 : y;
                const uint32_t fold_z = (z % kChildHalfZ) * 2;
                BlockData selected {};
                uint32_t selected_score = 0;
                bool have_candidate = false;
                for (uint32_t fold = 0; fold < 8; ++fold) {
                    if (!vertical_merge && (fold & 2u) != 0) continue; // no vertical fold above full height
                    const uint32_t sx = fold_x + (fold & 1u);
                    const uint32_t sy = fold_y + ((fold >> 1) & 1u);
                    const uint32_t sz = fold_z + ((fold >> 2) & 1u);
                    const BlockData candidate = child_chunk.GetBlock(sx, sy, sz);
                    if (candidate.id == kAirBlockId) continue;
                    // The rank of the block first, then the +Y/+Z/+X corner.
                    // Air takes no part, so a fold of nothing but low-ranked
                    // blocks keeps one of them.
                    const uint32_t corner = (fold & 1u) | ((fold & 4u) >> 1) | ((fold & 2u) << 1);
                    const uint32_t score =
                        (GetGlobalBlockRegistry().GetLodOpacity(candidate.id) << 3) | corner;
                    if (!have_candidate || score > selected_score) {
                        selected = candidate;
                        selected_score = score;
                        have_candidate = true;
                    }
                }
                if (have_candidate) result.chunk->SetBlock(x, y, z, selected);
            }
        }
    }

    for (uint32_t face_index = 0; face_index < 6; ++face_index) {
        FoldFaceMask(parent, static_cast<BlockFace>(face_index), by_index, result.boundary_air);
    }

    for (uint32_t child_index = 0; child_index < kLodChildCount; ++child_index) {
        if (!nonempty[child_index]) continue;
        result.child_mask |= 1u << child_index;
        const auto encoded = EncodeChunk(*by_index[child_index]->chunk);
        const uint64_t child_hash = ComputeChunkPayloadHash(encoded);
        const uint64_t mesh_revision = by_index[child_index]->mesh_revision;
        // Fixed ascending child order keeps the chained fingerprint
        // deterministic regardless of the input `children` order.
        result.source_fingerprint = XXH64(&child_index, sizeof(child_index), result.source_fingerprint);
        result.source_fingerprint = XXH64(&mesh_revision, sizeof(mesh_revision), result.source_fingerprint);
        result.source_fingerprint = XXH64(&child_hash, sizeof(child_hash), result.source_fingerprint);
    }
    if (result.source_fingerprint == 0 && !result.IsEmpty()) result.source_fingerprint = ComputeNodeFingerprint(result);
    if (!result.IsEmpty()) {
        result.source_fingerprint = XXH64(&result.boundary_air.valid_faces,
            sizeof(result.boundary_air.valid_faces), result.source_fingerprint);
        result.source_fingerprint = XXH64(result.boundary_air.words.data(),
            sizeof(result.boundary_air.words), result.source_fingerprint);
    }
    return result;
}

LodBoundaryAirMask LodSimplifier::FoldFace(
    LodNodeKey parent, BlockFace face, std::span<const LodNodeData> face_children) {
    mi_check(parent.level > 0, "An LOD parent must have a positive level.");
    std::array<const LodNodeData *, kLodChildCount> by_index {};
    for (const auto & child : face_children) {
        by_index[LodHierarchy::GetChildIndex(parent, child.key)] = &child;
    }
    LodBoundaryAirMask result;
    FoldFaceMask(parent, face, by_index, result);
    return result;
}

uint32_t LodSimplifier::SelectMeshChildren(LodNodeKey parent, uint32_t child_mask, uint32_t solid_child_mask,
                                            const std::array<const LodBoundaryAirMask *, 6> & contacts) {
    // Every face has rows of kChunkSizeX cells, so a half row of a child sits
    // inside one mask word.
    constexpr uint32_t half = kChunkSizeX / 2;
    static_assert(kChunkSizeX % 2 == 0 && kChunkSizeY % half == 0,
                  "A child's half of a face must be whole rows of cells.");
    const bool vertical_merge = parent.level <= kLodFullHeightLevel;
    uint32_t result = child_mask;
    for (uint32_t child = 0; child < kLodChildCount; ++child) {
        const uint32_t bit = 1u << child;
        if ((child_mask & bit) == 0 || (solid_child_mask & bit) == 0) continue;
        bool keep = false;
        for (uint32_t direction = 0; direction < 6 && !keep; ++direction) {
            if (!LodHierarchy::HasContactDirection(parent.level, direction)) continue;
            // An even direction is the negative side of its axis; child bit
            // `axis` tells the side the child lies on.
            const uint32_t axis = direction / 2;
            if (((child >> axis) & 1u) != (direction & 1u)) continue;
            const LodBoundaryAirMask * contact = contacts[direction];
            const BlockFace face = static_cast<BlockFace>(direction);
            if (contact == nullptr || !contact->IsFaceValid(face)) {
                keep = true;
                break;
            }
            const uint32_t u_axis = axis == 0 ? 2u : 0u;
            const uint32_t v_axis = axis == 1 ? 2u : 1u;
            // Along the face normal's tangential axes the child covers half
            // the face, except for the height of a parent that no longer
            // splits Y.
            const uint32_t u0 = ((child >> u_axis) & 1u) * half;
            uint32_t v0 = 0;
            uint32_t v_count = 0;
            if (v_axis == 1) {
                v0 = vertical_merge ? ((child >> 1) & 1u) * (kChunkSizeY / 2) : 0;
                v_count = vertical_merge ? kChunkSizeY / 2 : kChunkSizeY;
            } else {
                v0 = ((child >> 2) & 1u) * half;
                v_count = half;
            }
            const uint32_t word_offset = LodBoundaryAirMask::GetFaceWordOffset(face);
            for (uint32_t v = v0; v < v0 + v_count; ++v) {
                const uint32_t first_bit = v * kChunkSizeX + u0;
                if ((contact->words[word_offset + first_bit / 64] >> (first_bit % 64)) & ((1u << half) - 1u)) {
                    keep = true;
                    break;
                }
            }
        }
        if (!keep) result &= ~bit;
    }
    return result;
}

// GreedyMesher stores a registry reference, so it is constructed from a raw
// pointer (mi::Create would copy the non-copyable registry into its arg pack).
// An LFC node draws non-liquid blocks opaque and keeps liquid in its own group.
// The cells of a level 0 node are still single blocks, so a block with a shape
// set keeps its shape there. A folded level kept the block of a cell and
// dropped its shape: there the block is a cube.
LodMesher::LodMesher(const BlockRegistry & registry)
    : exact_mesher_(new GreedyMesher(registry, GreedyMaskedBlockMode::kOpaqueExceptLiquid,
                                     GreedyModelMode::kModel)),
      folded_mesher_(new GreedyMesher(registry, GreedyMaskedBlockMode::kOpaqueExceptLiquid,
                                      GreedyModelMode::kUnitCube)) {}

VoxelMeshJobResult LodMesher::Mesh(
    const LodNodeData & node, std::span<const LodNodeData> neighbors) const {
    VoxelMeshJobResult result;
    result.Init();
    if (!node.chunk) return result;
    std::vector<LodNodeData> storage;
    storage.reserve(neighbors.size() + 1);
    storage.push_back(node);
    storage.insert(storage.end(), neighbors.begin(), neighbors.end());
    LodVoxelSource source(storage.front(), storage);
    const GreedyMesher & mesher = node.key.level == 0 ? *exact_mesher_ : *folded_mesher_;
    for (uint8_t subchunk = 0; subchunk < kSubChunksPerChunk; ++subchunk) {
        if (node.chunk->GetSubChunk(subchunk).IsEmpty()) continue;
        mesher.MeshSubChunk(*node.chunk, node.chunk->GetCoord(), subchunk, source,
            result.subchunk_meshes[subchunk]);
    }
    // LOD cells are meshed as unit blocks; scale vertex positions to meters.
    // A cell spans 2^level blocks horizontally and 2^level blocks vertically
    // up to the full-height level, beyond which vertical resolution stops
    // halving and stays at 2^kLodFullHeightLevel blocks per row.
    const float horizontal_scale = static_cast<float>(LodHierarchy::GetLevelScale(node.key.level));
    const float vertical_scale = static_cast<float>(LodHierarchy::GetLevelScale(
        std::min(node.key.level, kLodFullHeightLevel)));
    const glm::vec3 scale(horizontal_scale, vertical_scale, horizontal_scale);
    for (auto & subchunk : result.subchunk_meshes) {
        for (auto & vertex : subchunk.vertices) vertex.position *= scale;
    }
    return result;
}

MACROMC_NAMESPACE_END
