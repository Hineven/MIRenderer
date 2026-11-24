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
    return XXH64(&node.source_revision, sizeof(node.source_revision), hash);
}

// VoxelSource over one LOD node (the meshing center) plus its same-level
// neighbors.
//
// GreedyMesher probes neighbor positions at pseudo-world coordinates
// ChunkCoordToBlockOrigin(chunk.GetCoord()) + local: it treats every LOD cell
// as one block and offsets by the node's base leaf chunk. Two same-level nodes
// 2^level chunks apart are NOT adjacent in that space, so probes are first
// translated onto the shared level-`level` lattice, where one LOD cell really
// is 2^level blocks and adjacent nodes are adjacent:
//
//   shared = lattice_origin(center) + (probe - pseudo_origin(center))
//
// with lattice_origin = (base_leaf_coord / node_step) * (32, 64, 32). The node
// step is 2^level chunks horizontally, and 2^level chunks vertically up to
// kLodFullHeightLevel with a single full-height node step beyond it (nodes at
// those levels all start at world bottom). Queries that miss every provided
// node return air, keeping boundary faces (conservative), matching the
// VoxelSource contract.
class LodVoxelSource final : public VoxelSource {
public:
    LodVoxelSource(const LodNodeData & center, std::span<const LodNodeData> nodes)
        : horizontal_step_(static_cast<int32_t>(LodHierarchy::GetLevelScale(center.key.level))),
          vertical_step_(static_cast<int32_t>(LodHierarchy::GetLevelScale(
              std::min(center.key.level, kLodFullHeightLevel)))),
          pseudo_origin_(ChunkCoordToBlockOrigin(center.chunk->GetCoord())),
          lattice_origin_(ChunkCoordToBlockOrigin(LatticeKeyOf(center.key))) {
        for (const auto & node : nodes) {
            if (!node.chunk) continue;
            lookup_.emplace(LatticeKeyOf(node.key), &node);
        }
    }

    BlockId GetBlockIdAtWorld(int32_t bx, int32_t by, int32_t bz) const override {
        const int32_t shared_x = lattice_origin_.x + (bx - pseudo_origin_.x);
        const int32_t shared_y = lattice_origin_.y + (by - pseudo_origin_.y);
        const int32_t shared_z = lattice_origin_.z + (bz - pseudo_origin_.z);
        const ChunkCoord node_key {
            FloorDivLod(shared_x, static_cast<int32_t>(kChunkSizeX)),
            FloorDivLod(shared_y, static_cast<int32_t>(kChunkSizeY)),
            FloorDivLod(shared_z, static_cast<int32_t>(kChunkSizeZ))
        };
        const auto it = lookup_.find(node_key);
        if (it == lookup_.end()) return kAirBlockId;
        const uint32_t lx = static_cast<uint32_t>(
            shared_x - it->first.x * static_cast<int32_t>(kChunkSizeX));
        const uint32_t ly = static_cast<uint32_t>(
            shared_y - it->first.y * static_cast<int32_t>(kChunkSizeY));
        const uint32_t lz = static_cast<uint32_t>(
            shared_z - it->first.z * static_cast<int32_t>(kChunkSizeZ));
        return it->second->chunk->GetBlockId(lx, ly, lz);
    }

private:
    // A node's base leaf chunk coordinate expressed in same-level node steps;
    // two adjacent nodes differ by exactly one step on this grid.
    ChunkCoord LatticeKeyOf(const LodNodeKey & key) const {
        return ChunkCoord {
            FloorDivLod(key.base_leaf_coord.x, horizontal_step_),
            FloorDivLod(key.base_leaf_coord.y, vertical_step_),
            FloorDivLod(key.base_leaf_coord.z, horizontal_step_)
        };
    }

    int32_t horizontal_step_;
    int32_t vertical_step_;
    glm::ivec3 pseudo_origin_;
    glm::ivec3 lattice_origin_;
    std::unordered_map<ChunkCoord, const LodNodeData *, ChunkCoordHash> lookup_;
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
    if (parent.level <= kLodFullHeightLevel) {
        parent.base_leaf_coord.y = FloorDivLod(parent.base_leaf_coord.y, parent_span) * parent_span;
    } else {
        // Above the full-height level every node spans the whole world column,
        // so all children collapse onto the world bottom.
        parent.base_leaf_coord.y = 0;
    }
    return parent;
}

LodNodeKey LodHierarchy::GetChildKey(LodNodeKey parent, uint32_t child_index) {
    mi_check(parent.level > 0 && child_index < 8, "Invalid MacroMC LOD child.");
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

bool LodNodeData::IsEmpty() const {
    return !chunk || chunk->CountNonEmptySubChunks() == 0;
}

LodNodeData LodSimplifier::BuildParent(LodNodeKey parent, std::span<const LodNodeData> children) {
    mi_check(parent.level > 0, "An LOD parent must have a positive level.");
    const bool vertical_merge = parent.level <= kLodFullHeightLevel;
    constexpr uint32_t kChildHalfX = static_cast<uint32_t>(kChunkSizeX / 2);
    constexpr uint32_t kChildHalfY = static_cast<uint32_t>(kChunkSizeY / 2);
    constexpr uint32_t kChildHalfZ = static_cast<uint32_t>(kChunkSizeZ / 2);

    std::array<const LodNodeData *, 8> by_index {};
    std::array<bool, 8> nonempty {};
    LodNodeData result;
    result.key = parent;
    result.chunk = mi::Create<ChunkData>(parent.base_leaf_coord);
    result.chunk->Fill(kAirBlockId);
    result.source_kind = LodSourceKind::kChunkDerived;
    for (const auto & child : children) {
        const uint32_t index = LodHierarchy::GetChildIndex(parent, child.key);
        by_index[index] = &child;
        result.source_revision = std::max(result.source_revision, child.source_revision);
        if (child.source_kind != LodSourceKind::kChunkDerived) result.source_kind = LodSourceKind::kFallback;
    }
    // Resolve emptiness once per child: IsEmpty() walks the subchunk table and
    // must not be repeated from the per-cell fold loop below.
    for (uint32_t child_index = 0; child_index < 8; ++child_index) {
        nonempty[child_index] = by_index[child_index] != nullptr && !by_index[child_index]->IsEmpty();
    }
    if (result.source_revision != UINT64_MAX) ++result.source_revision;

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
                    // Voxy's mip rule: opacity first, then the +Y/+Z/+X corner.
                    // All non-air blocks are opaque in the current merge model.
                    const uint32_t score = (fold & 1u) | ((fold & 4u) >> 1) | ((fold & 2u) << 1);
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

    for (uint32_t child_index = 0; child_index < 8; ++child_index) {
        if (!nonempty[child_index]) continue;
        result.child_mask |= 1u << child_index;
        const auto encoded = EncodeChunk(*by_index[child_index]->chunk);
        const uint64_t child_hash = ComputeChunkPayloadHash(encoded);
        const uint64_t source_revision = by_index[child_index]->source_revision;
        // Fixed ascending child order keeps the chained fingerprint
        // deterministic regardless of the input `children` order.
        result.source_fingerprint = XXH64(&child_index, sizeof(child_index), result.source_fingerprint);
        result.source_fingerprint = XXH64(&source_revision, sizeof(source_revision), result.source_fingerprint);
        result.source_fingerprint = XXH64(&child_hash, sizeof(child_hash), result.source_fingerprint);
    }
    if (result.source_fingerprint == 0 && !result.IsEmpty()) result.source_fingerprint = ComputeNodeFingerprint(result);
    return result;
}

// GreedyMesher stores a registry reference, so it is constructed from a raw
// pointer (mi::Create would copy the non-copyable registry into its arg pack).
LodMesher::LodMesher(const BlockRegistry & registry)
    : mesher_(new GreedyMesher(registry)) {}

VoxelMeshJobResult LodMesher::Mesh(
    const LodNodeData & node, std::span<const LodNodeData> same_level_neighbors) const {
    VoxelMeshJobResult result;
    result.Init();
    if (!node.chunk) return result;
    std::vector<LodNodeData> storage;
    storage.reserve(same_level_neighbors.size() + 1);
    storage.push_back(node);
    storage.insert(storage.end(), same_level_neighbors.begin(), same_level_neighbors.end());
    LodVoxelSource source(storage.front(), storage);
    for (uint8_t subchunk = 0; subchunk < kSubChunksPerChunk; ++subchunk) {
        if (node.chunk->GetSubChunk(subchunk).IsEmpty()) continue;
        mesher_->MeshSubChunk(*node.chunk, node.chunk->GetCoord(), subchunk, source,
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
