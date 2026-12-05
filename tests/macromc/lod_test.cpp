/*
 * Created: 2026/11/23
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <span>
#include <vector>

#include "lod/lod.h"
#include "registry/block_def.h"
#include "registry/block_registry.h"
#include "world/chunk_codec.h"
#include "world/chunk_data.h"
#include "world/chunk_coord.h"
#include "world/types.h"

using namespace macromc;

namespace {

class LodTest : public ::testing::Test {
protected:
    void SetUp() override {
        GetGlobalBlockRegistry().RegisterBuiltinBlocks();
    }
};

// A node backed by an (initially all-air) chunk at `base`. ChunkData keeps the
// base leaf chunk coordinate; the node key carries the level.
LodNodeData MakeNode(ChunkCoord base, uint8_t level) {
    LodNodeData node;
    node.key = LodNodeKey{base, level};
    node.chunk = mi::Create<ChunkData>(base);
    node.source_kind = LodSourceKind::kChunkDerived;
    node.source_revision = 1;
    return node;
}

void BuildOwnBoundaryMask(LodNodeData & node) {
    for (uint32_t face = 0; face < 6; ++face) {
        node.boundary_air.SetFaceFromChunk(static_cast<BlockFace>(face), *node.chunk);
    }
}

} // namespace

// ============================================================================
// Hierarchy: level scales, negative coordinates, full-height collapse.
// ============================================================================

TEST_F(LodTest, LevelScaleAndFullHeightInvariant) {
    EXPECT_EQ(LodHierarchy::GetLevelScale(0), 1u);
    EXPECT_EQ(LodHierarchy::GetLevelScale(1), 2u);
    EXPECT_EQ(LodHierarchy::GetLevelScale(kLodMaxLevel), 1u << kLodMaxLevel);
    // The full-height level is where one node spans the whole world column.
    EXPECT_EQ(1u << kLodFullHeightLevel, static_cast<uint32_t>(kWorldChunkCountY));
}

TEST_F(LodTest, HierarchyNegativeCoordinates) {
    // An unaligned negative leaf: its parent must floor-align onto the 2x2x2
    // chunk block that contains it.
    const LodNodeKey leaf {ChunkCoord{-3, -5, -2}, 0};
    const LodNodeKey parent = LodHierarchy::GetParentKey(leaf);
    EXPECT_EQ(parent.level, 1u);
    EXPECT_EQ(parent.base_leaf_coord, ChunkCoord(-4, -6, -2));

    for (uint32_t index = 0; index < 8; ++index) {
        const LodNodeKey child = LodHierarchy::GetChildKey(parent, index);
        EXPECT_EQ(child.level, 0u);
        EXPECT_EQ(LodHierarchy::GetChildIndex(parent, child), index);
        EXPECT_EQ(LodHierarchy::GetParentKey(child), parent);
    }
    EXPECT_EQ(LodHierarchy::GetChildKey(parent, 3), leaf); // (+x, +y, -z) octant
}

TEST_F(LodTest, HierarchyRoundTripAcrossLevels) {
    for (uint8_t level = 1; level <= kLodMaxLevel; ++level) {
        const int32_t scale = static_cast<int32_t>(LodHierarchy::GetLevelScale(level));
        const LodNodeKey parent {ChunkCoord{-4 * scale, 0, -8 * scale}, level};
        // Above the full-height level children only span X/Z (4 distinct
        // positions); below it all 8 octants exist.
        const std::vector<uint32_t> indices = (level > kLodFullHeightLevel)
            ? std::vector<uint32_t>{0u, 1u, 4u, 5u}
            : std::vector<uint32_t>{0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u};
        for (const uint32_t index : indices) {
            const LodNodeKey child = LodHierarchy::GetChildKey(parent, index);
            ASSERT_EQ(child.level, level - 1);
            EXPECT_EQ(LodHierarchy::GetChildIndex(parent, child), index);
            EXPECT_EQ(LodHierarchy::GetParentKey(child), parent);
        }
    }
}

TEST_F(LodTest, FullHeightHierarchyCollapsesVerticalAxis) {
    // A level-6 node already spans the full 64-chunk world height.
    const LodNodeKey full_height {ChunkCoord{64, 0, -64}, 6};
    const LodNodeKey parent = LodHierarchy::GetParentKey(full_height);
    EXPECT_EQ(parent.level, 7u);
    // X/Z floor-align to the 128-chunk parent span; Y collapses to world bottom.
    EXPECT_EQ(parent.base_leaf_coord, ChunkCoord(0, 0, -128));

    EXPECT_EQ(LodHierarchy::GetChildKey(parent, 0).base_leaf_coord, ChunkCoord(0, 0, -128));
    EXPECT_EQ(LodHierarchy::GetChildKey(parent, 1).base_leaf_coord, ChunkCoord(64, 0, -128));
    EXPECT_EQ(LodHierarchy::GetChildKey(parent, 5).base_leaf_coord, ChunkCoord(64, 0, -64));
    for (const uint32_t index : {0u, 1u, 4u, 5u}) {
        const LodNodeKey child = LodHierarchy::GetChildKey(parent, index);
        EXPECT_EQ(child.level, 6u);
        EXPECT_EQ(child.base_leaf_coord.y, 0);
        EXPECT_EQ(LodHierarchy::GetChildIndex(parent, child), index);
    }
    // Y child bits are ignored above the full-height level.
    EXPECT_EQ(LodHierarchy::GetChildKey(parent, 2), LodHierarchy::GetChildKey(parent, 0));
    EXPECT_EQ(LodHierarchy::GetChildKey(parent, 3), LodHierarchy::GetChildKey(parent, 1));
    EXPECT_EQ(LodHierarchy::GetChildKey(parent, 7), LodHierarchy::GetChildKey(parent, 5));

    for (const int32_t y : {-64, -32, 0, 32, 64}) {
        const LodNodeKey child {ChunkCoord{0, y, 0}, 5};
        const LodNodeKey full_height_parent = LodHierarchy::GetParentKey(child);
        EXPECT_EQ(full_height_parent.level, 6u);
        EXPECT_EQ(full_height_parent.base_leaf_coord, ChunkCoord(0, 0, 0));
    }
}

// ============================================================================
// Simplifier: fold geometry, Voxy opacity/corner pick, deterministic order.
// ============================================================================

TEST_F(LodTest, SimplifierMapsChildCellsToOwnerParentCells) {
    // Parent level 1 over chunks [-4,-3] x [-6,-5] x [-2,-1] (negative base).
    const LodNodeKey parent_key {ChunkCoord{-4, -6, -2}, 1};
    std::vector<LodNodeData> children;
    children.push_back(MakeNode(ChunkCoord{-4, -6, -2}, 0)); // child index 0
    children.push_back(MakeNode(ChunkCoord{-3, -6, -2}, 0)); // child index 1 (+X)
    children.push_back(MakeNode(ChunkCoord{-4, -5, -2}, 0)); // child index 2 (+Y)
    children.push_back(MakeNode(ChunkCoord{-4, -6, -1}, 0)); // child index 4 (+Z)

    // Child cells fold into their owning parent half; one marker each.
    children[0].chunk->SetBlock(5, 9, 3, BuiltinBlocks::kStoneId);   // -> (2, 4, 1)
    children[1].chunk->SetBlock(0, 0, 0, BuiltinBlocks::kDirtId);    // -> (16, 0, 0)
    children[2].chunk->SetBlock(0, 0, 0, BuiltinBlocks::kGrassId);   // -> (0, 32, 0)
    children[3].chunk->SetBlock(0, 0, 0, BuiltinBlocks::kBedrockId); // -> (0, 0, 16)

    const LodNodeData parent = LodSimplifier::BuildParent(parent_key, children);
    EXPECT_EQ(parent.chunk->GetBlockId(2, 4, 1), BuiltinBlocks::kStoneId);
    EXPECT_EQ(parent.chunk->GetBlockId(16, 0, 0), BuiltinBlocks::kDirtId);
    EXPECT_EQ(parent.chunk->GetBlockId(0, 32, 0), BuiltinBlocks::kGrassId);
    EXPECT_EQ(parent.chunk->GetBlockId(0, 0, 16), BuiltinBlocks::kBedrockId);
    // Nothing leaks into cells owned by other (air) children.
    EXPECT_EQ(parent.chunk->GetBlockId(0, 0, 0), kAirBlockId);
    EXPECT_EQ(parent.chunk->GetBlockId(1, 4, 1), kAirBlockId);
    EXPECT_EQ(parent.chunk->GetBlockId(15, 31, 15), kAirBlockId);
    EXPECT_EQ(parent.chunk->GetBlockId(16, 32, 16), kAirBlockId);
}

TEST_F(LodTest, SimplifierUsesVoxyCornerOrder) {
    const LodNodeKey parent_key {ChunkCoord{0, 0, 0}, 1};
    std::vector<LodNodeData> children{MakeNode(ChunkCoord{0, 0, 0}, 0)};
    // Equal-opacity cells prefer the positive-X corner within the same row.
    children[0].chunk->SetBlock(0, 0, 0, BuiltinBlocks::kDirtId);
    children[0].chunk->SetBlock(1, 0, 0, BuiltinBlocks::kStoneId);
    children[0].chunk->SetBlock(2, 0, 0, BuiltinBlocks::kStoneId);

    const LodNodeData parent = LodSimplifier::BuildParent(parent_key, children);
    EXPECT_EQ(parent.chunk->GetBlockId(0, 0, 0), BuiltinBlocks::kStoneId);
    EXPECT_EQ(parent.chunk->GetBlockId(1, 0, 0), BuiltinBlocks::kStoneId);
    EXPECT_EQ(parent.chunk->GetBlockId(2, 0, 0), kAirBlockId);
}

TEST_F(LodTest, SimplifierKeepsGrassAboveBuriedStone) {
    const LodNodeKey parent_key {ChunkCoord{0, 0, 0}, 1};
    std::vector<LodNodeData> children{MakeNode(ChunkCoord{0, 0, 0}, 0)};
    for (uint32_t z = 0; z < 2; ++z) {
        for (uint32_t x = 0; x < 2; ++x) {
            children[0].chunk->SetBlock(x, 1, z, BuiltinBlocks::kStoneId);
            children[0].chunk->SetBlock(x, 2, z, BuiltinBlocks::kStoneId);
            children[0].chunk->SetBlock(x, 3, z, BuiltinBlocks::kGrassId);
        }
    }
    const LodNodeData parent = LodSimplifier::BuildParent(parent_key, children);
    EXPECT_EQ(parent.chunk->GetBlockId(0, 1, 0), BuiltinBlocks::kGrassId);
}

TEST_F(LodTest, SimplifierTieBreakPrefersPositiveXCorner) {
    const LodNodeKey parent_key {ChunkCoord{0, 0, 0}, 1};
    std::vector<LodNodeData> children{MakeNode(ChunkCoord{0, 0, 0}, 0)};
    // Voxy uses the positive corner rather than the first fold position.
    children[0].chunk->SetBlock(0, 0, 0, BuiltinBlocks::kDirtId);
    children[0].chunk->SetBlock(1, 0, 0, BuiltinBlocks::kStoneId);

    const LodNodeData parent = LodSimplifier::BuildParent(parent_key, children);
    EXPECT_EQ(parent.chunk->GetBlockId(0, 0, 0), BuiltinBlocks::kStoneId);
}

TEST_F(LodTest, BuildParentIsDeterministicAcrossChildOrder) {
    const LodNodeKey parent_key {ChunkCoord{-4, -6, -2}, 1};
    std::vector<LodNodeData> children;
    for (int32_t cz = 0; cz < 2; ++cz) {
        for (int32_t cy = 0; cy < 2; ++cy) {
            for (int32_t cx = 0; cx < 2; ++cx) {
                children.push_back(MakeNode(ChunkCoord{-4 + cx, -6 + cy, -2 + cz}, 0));
            }
        }
    }
    // Push order above is cx + cy * 2 + cz * 4 == child index.
    children[0].chunk->SetBlock(4, 4, 4, BuiltinBlocks::kStoneId);
    children[0].chunk->SetBlock(5, 4, 4, BuiltinBlocks::kStoneId);
    children[3].chunk->SetBlock(10, 20, 30, BuiltinBlocks::kDirtId);
    children[5].chunk->SetBlock(31, 63, 31, BuiltinBlocks::kGrassId);
    children[6].chunk->SetBlock(7, 8, 9, BuiltinBlocks::kSandId);
    // children[1], [2], [4], [7] stay all air.

    const LodNodeData a = LodSimplifier::BuildParent(parent_key, children);
    const std::vector<LodNodeData> shuffled(children.rbegin(), children.rend());
    const LodNodeData b = LodSimplifier::BuildParent(parent_key, shuffled);

    EXPECT_EQ(a.source_revision, b.source_revision);
    EXPECT_EQ(a.source_kind, b.source_kind);
    EXPECT_EQ(a.child_mask, b.child_mask);
    EXPECT_EQ(a.source_fingerprint, b.source_fingerprint);
    for (uint32_t z = 0; z < kChunkSizeZ; ++z) {
        for (uint32_t y = 0; y < kChunkSizeY; ++y) {
            for (uint32_t x = 0; x < kChunkSizeX; ++x) {
                ASSERT_EQ(a.chunk->GetBlock(x, y, z), b.chunk->GetBlock(x, y, z))
                    << "cells differ at " << x << "," << y << "," << z;
            }
        }
    }

    // Only the four non-empty children set mask bits; air children never do.
    EXPECT_EQ(a.child_mask, (1u << 0) | (1u << 3) | (1u << 5) | (1u << 6));
}

TEST_F(LodTest, BuildParentOfEmptyChildrenIsEmpty) {
    const LodNodeKey parent_key {ChunkCoord{0, 0, 0}, 1};
    std::vector<LodNodeData> children;
    children.push_back(MakeNode(ChunkCoord{0, 0, 0}, 0));
    children.push_back(MakeNode(ChunkCoord{1, 0, 0}, 0));
    // A chunkless entry still has a valid immediate-child key.
    LodNodeData chunkless;
    chunkless.key = LodNodeKey{ChunkCoord{0, 1, 0}, 0};
    children.push_back(chunkless);

    const LodNodeData parent = LodSimplifier::BuildParent(parent_key, children);
    EXPECT_TRUE(parent.IsEmpty());
    EXPECT_EQ(parent.child_mask, 0u);
    EXPECT_EQ(parent.source_fingerprint, 0u);
}

TEST_F(LodTest, FullHeightSimplificationMergesHorizontallyOnly) {
    // Level-7 parent over the four level-6 children covering chunks
    // [0,128) x full height x [0,128).
    const LodNodeKey parent_key {ChunkCoord{0, 0, 0}, 7};
    std::vector<LodNodeData> children;
    children.push_back(MakeNode(ChunkCoord{0, 0, 0}, 6));   // child index 0
    children.push_back(MakeNode(ChunkCoord{64, 0, 0}, 6));  // child index 1
    children.push_back(MakeNode(ChunkCoord{0, 0, 64}, 6));  // child index 4
    children.push_back(MakeNode(ChunkCoord{64, 0, 64}, 6)); // child index 5
    const uint32_t expected_indices[] = {0u, 1u, 4u, 5u};
    for (uint32_t index = 0; index < children.size(); ++index) {
        EXPECT_EQ(LodHierarchy::GetChildIndex(parent_key, children[index].key), expected_indices[index]);
    }

    // Vertical resolution passes through: child rows 40 and 41 land in
    // distinct parent rows.
    children[1].chunk->SetBlock(3, 40, 5, BuiltinBlocks::kStoneId);
    children[1].chunk->SetBlock(3, 41, 5, BuiltinBlocks::kStoneId);
    // Horizontal fold: cells (10,7,6) and (11,7,6) of child 0 both fold into
    // parent (5,7,3); the positive-X cell (11,7,6) wins.
    children[0].chunk->SetBlock(10, 7, 6, BuiltinBlocks::kStoneId);
    children[0].chunk->SetBlock(11, 7, 6, BuiltinBlocks::kDirtId);

    const LodNodeData parent = LodSimplifier::BuildParent(parent_key, children);
    EXPECT_EQ(parent.chunk->GetBlockId(17, 40, 2), BuiltinBlocks::kStoneId);
    EXPECT_EQ(parent.chunk->GetBlockId(17, 41, 2), BuiltinBlocks::kStoneId);
    EXPECT_EQ(parent.chunk->GetBlockId(5, 7, 3), BuiltinBlocks::kDirtId);
    // Children 4 and 5 carry no blocks, so they stay out of the mask.
    EXPECT_EQ(parent.child_mask, (1u << 0) | (1u << 1));
}

// ============================================================================
// Topology of what a mesh can show: solid children and their selection.
// ============================================================================

TEST_F(LodTest, BuildParentMarksChildrenSolidThroughout) {
    const LodNodeKey parent_key {ChunkCoord{0, 0, 0}, 1};
    std::vector<LodNodeData> children;
    // Child 0: one block type everywhere. Child 1: the same, with a single
    // air block. Child 2: stone with a dirt vein, no air. Child 3: no blocks.
    for (uint32_t index = 0; index < 4; ++index) {
        children.push_back(MakeNode(LodHierarchy::GetChildKey(parent_key, index).base_leaf_coord, 0));
    }
    children[0].chunk->Fill(BuiltinBlocks::kStoneId);
    children[1].chunk->Fill(BuiltinBlocks::kStoneId);
    children[1].chunk->SetBlock(7, 20, 9, kAirBlockId);
    children[2].chunk->Fill(BuiltinBlocks::kStoneId);
    children[2].chunk->SetBlock(1, 2, 3, BuiltinBlocks::kDirtId);

    const LodNodeData parent = LodSimplifier::BuildParent(parent_key, children);
    EXPECT_EQ(parent.child_mask, (1u << 0) | (1u << 1) | (1u << 2));
    EXPECT_EQ(parent.solid_child_mask, (1u << 0) | (1u << 2));
}

TEST_F(LodTest, SelectMeshChildrenFollowsTheAirAcrossTheParentsSides) {
    const LodNodeKey parent_key {ChunkCoord{0, 0, 0}, 1};
    constexpr uint32_t all = kLodAllChildrenMask;
    // A mask with no air bit anywhere, on all six faces.
    LodBoundaryAirMask solid;
    solid.valid_faces = 0x3F;
    std::array<const LodBoundaryAirMask *, 6> contacts {};

    // Unknown contacts keep every child.
    EXPECT_EQ(LodSimplifier::SelectMeshChildren(parent_key, all, all, contacts), all);
    // A child holding air is never dropped.
    for (uint32_t direction = 0; direction < 6; ++direction) contacts[direction] = &solid;
    EXPECT_EQ(LodSimplifier::SelectMeshChildren(parent_key, all, 0, contacts), all);
    // Solid children enclosed by solid ground have no face.
    EXPECT_EQ(LodSimplifier::SelectMeshChildren(parent_key, all, all, contacts), 0u);
    // A contact whose face is missing counts as unknown: the -X side stays.
    LodBoundaryAirMask invalid;
    contacts[0] = &invalid;
    EXPECT_EQ(LodSimplifier::SelectMeshChildren(parent_key, all, all, contacts), 0x55u);

    // Direction d reads face d of the neighbour in that direction, the face
    // that looks back at the parent: air across +X at (y 40, z 20) lies in the
    // (+X, +Y, +Z) child alone.
    LodBoundaryAirMask air_pos_x = solid;
    air_pos_x.SetContainsAir(BlockFace::kNegX, 0, 40, 20, true);
    contacts[0] = &solid;
    contacts[1] = &air_pos_x;
    EXPECT_EQ(LodSimplifier::SelectMeshChildren(parent_key, all, all, contacts), 1u << 7);
    // Air across -Y at (x 4, z 4) lies in the child at the origin alone.
    LodBoundaryAirMask air_neg_y = solid;
    air_neg_y.SetContainsAir(BlockFace::kPosY, 4, 63, 4, true);
    contacts[1] = &solid;
    contacts[2] = &air_neg_y;
    EXPECT_EQ(LodSimplifier::SelectMeshChildren(parent_key, all, all, contacts), 1u << 0);
    // Both sides: two children.
    contacts[1] = &air_pos_x;
    EXPECT_EQ(LodSimplifier::SelectMeshChildren(parent_key, all, all, contacts), (1u << 0) | (1u << 7));
    // The selection never adds a child the occupancy left out.
    EXPECT_EQ(LodSimplifier::SelectMeshChildren(parent_key, 1u << 7, all, contacts), 1u << 7);
}

TEST_F(LodTest, SelectMeshChildrenAboveFullHeightHasNoVerticalContact) {
    const LodNodeKey parent_key {ChunkCoord{0, 0, 0}, 7};
    constexpr uint32_t all = kLodHorizontalChildMask;
    LodBoundaryAirMask solid;
    solid.valid_faces = 0x3F;
    std::array<const LodBoundaryAirMask *, 6> contacts {};
    for (uint32_t direction = 0; direction < 6; ++direction) contacts[direction] = &solid;
    EXPECT_EQ(LodSimplifier::SelectMeshChildren(parent_key, all, all, contacts), 0u);

    // Air above the parent keeps nothing: the world column ends there.
    LodBoundaryAirMask air_above = solid;
    air_above.SetContainsAir(BlockFace::kPosY, 4, 63, 4, true);
    contacts[3] = &air_above;
    EXPECT_EQ(LodSimplifier::SelectMeshChildren(parent_key, all, all, contacts), 0u);
    // Air across +Z keeps the child of that side whose x half holds it,
    // wherever along the height it lies.
    LodBoundaryAirMask air_pos_z = solid;
    air_pos_z.SetContainsAir(BlockFace::kNegZ, 20, 50, 0, true);
    contacts[3] = &solid;
    contacts[5] = &air_pos_z;
    EXPECT_EQ(LodSimplifier::SelectMeshChildren(parent_key, all, all, contacts), 1u << 5);
    air_pos_z.SetContainsAir(BlockFace::kNegZ, 4, 0, 0, true);
    EXPECT_EQ(LodSimplifier::SelectMeshChildren(parent_key, all, all, contacts), (1u << 4) | (1u << 5));
}

// ============================================================================
// Codec roundtrip of simplified nodes.
// ============================================================================

TEST_F(LodTest, SimplifiedNodeSurvivesChunkCodecRoundtrip) {
    const LodNodeKey parent_key {ChunkCoord{-4, -6, -2}, 1};
    std::vector<LodNodeData> children;
    for (int32_t cz = 0; cz < 2; ++cz) {
        for (int32_t cy = 0; cy < 2; ++cy) {
            for (int32_t cx = 0; cx < 2; ++cx) {
                children.push_back(MakeNode(ChunkCoord{-4 + cx, -6 + cy, -2 + cz}, 0));
            }
        }
    }
    children[0].chunk->SetBlock(4, 4, 4, BuiltinBlocks::kStoneId);
    children[0].chunk->SetBlock(5, 4, 4, BuiltinBlocks::kDirtId);
    children[5].chunk->SetBlock(31, 63, 31, BuiltinBlocks::kGrassId);
    children[6].chunk->SetBlock(7, 40, 9, BuiltinBlocks::kSandId);
    const LodNodeData parent = LodSimplifier::BuildParent(parent_key, children);
    ASSERT_FALSE(parent.IsEmpty());

    const auto record = EncodeChunk(*parent.chunk);
    ChunkData decoded(parent.chunk->GetCoord());
    ASSERT_EQ(DecodeChunk(record, decoded), ChunkCodecStatus::kOk);
    EXPECT_EQ(decoded.GetCoord(), parent.chunk->GetCoord());
    for (uint32_t z = 0; z < kChunkSizeZ; ++z) {
        for (uint32_t y = 0; y < kChunkSizeY; ++y) {
            for (uint32_t x = 0; x < kChunkSizeX; ++x) {
                ASSERT_EQ(decoded.GetBlock(x, y, z), parent.chunk->GetBlock(x, y, z))
                    << "cells differ at " << x << "," << y << "," << z;
            }
        }
    }

    // A coordinate mismatch and a truncated record are both rejected.
    ChunkData wrong_coord(ChunkCoord{1, 1, 1});
    EXPECT_EQ(DecodeChunk(record, wrong_coord), ChunkCodecStatus::kInvalidArgument);
    const auto truncated = std::span<const uint8_t>(record).subspan(0, record.size() - 1);
    ChunkData unused(parent.chunk->GetCoord());
    EXPECT_EQ(DecodeChunk(truncated, unused), ChunkCodecStatus::kCorrupt);
}

// ============================================================================
// LOD meshing: vertex scaling and same-level neighbor face culling.
// ============================================================================

TEST_F(LodTest, Level1MeshScalesVerticesToMeters) {
    LodNodeData node = MakeNode(ChunkCoord{0, 0, 0}, 1);
    // One isolated cell in subchunk 0 and one in subchunk 11.
    node.chunk->SetBlock(3, 9, 5, BuiltinBlocks::kStoneId);
    node.chunk->SetBlock(20, 40, 17, BuiltinBlocks::kDirtId);

    LodMesher mesher(GetGlobalBlockRegistry());
    const VoxelMeshJobResult result = mesher.Mesh(node, {});
    // Two isolated cells: 6 faces each, no culling, no merging.
    ASSERT_EQ(result.GetTotalTriangleCount(), 24u);
    for (const auto & subchunk : result.subchunk_meshes) {
        for (const auto & vertex : subchunk.vertices) {
            for (int axis = 0; axis < 3; ++axis) {
                const float v = vertex.position[axis];
                // Every LOD cell is 2 world blocks at level 1.
                EXPECT_FLOAT_EQ(v, 2.0f * std::round(v / 2.0f)) << "axis " << axis;
                EXPECT_GE(v, 0.0f);
            }
            EXPECT_LE(vertex.position.x, static_cast<float>(kChunkSizeX * 2));
            EXPECT_LE(vertex.position.y, static_cast<float>(kChunkSizeY * 2));
            EXPECT_LE(vertex.position.z, static_cast<float>(kChunkSizeZ * 2));
        }
    }
}

TEST_F(LodTest, FullHeightMeshStopsVerticalScalingAtFullHeightLevel) {
    LodNodeData node = MakeNode(ChunkCoord{0, 0, 0}, 7);
    node.chunk->SetBlock(3, 40, 5, BuiltinBlocks::kStoneId);

    LodMesher mesher(GetGlobalBlockRegistry());
    const VoxelMeshJobResult result = mesher.Mesh(node, {});
    ASSERT_EQ(result.GetTotalTriangleCount(), 12u);
    for (const auto & subchunk : result.subchunk_meshes) {
        for (const auto & vertex : subchunk.vertices) {
            // Horizontal cells span 2^7 blocks; vertical cells stay at 2^6.
            EXPECT_FLOAT_EQ(vertex.position.x, 128.0f * std::round(vertex.position.x / 128.0f));
            EXPECT_FLOAT_EQ(vertex.position.z, 128.0f * std::round(vertex.position.z / 128.0f));
            EXPECT_FLOAT_EQ(vertex.position.y, 64.0f * std::round(vertex.position.y / 64.0f));
        }
    }
}

TEST_F(LodTest, SameLevelNeighborCullsSharedFaces) {
    // Adjacent level-1 nodes sit two chunks apart; their boundary cells must
    // cull the shared face across that gap.
    LodNodeData west = MakeNode(ChunkCoord{-2, 0, 0}, 1);
    LodNodeData east = MakeNode(ChunkCoord{0, 0, 0}, 1);
    west.chunk->SetBlock(31, 0, 0, BuiltinBlocks::kStoneId);
    east.chunk->SetBlock(0, 0, 0, BuiltinBlocks::kStoneId);
    BuildOwnBoundaryMask(west);
    BuildOwnBoundaryMask(east);

    LodMesher mesher(GetGlobalBlockRegistry());
    const VoxelMeshJobResult isolated = mesher.Mesh(west, {});
    ASSERT_EQ(isolated.GetTotalTriangleCount(), 12u); // 6 faces, conservative

    const LodNodeData east_neighbors[] = {east};
    const VoxelMeshJobResult merged = mesher.Mesh(west, east_neighbors);
    EXPECT_EQ(merged.GetTotalTriangleCount(), 10u); // +X face culled
}

TEST_F(LodTest, SameLevelFineAirMaskKeepsContactFace) {
    LodNodeData west = MakeNode(ChunkCoord{-2, 0, 0}, 1);
    LodNodeData east = MakeNode(ChunkCoord{0, 0, 0}, 1);
    west.chunk->SetBlock(31, 0, 0, BuiltinBlocks::kStoneId);
    east.chunk->SetBlock(0, 0, 0, BuiltinBlocks::kStoneId);
    BuildOwnBoundaryMask(west);
    BuildOwnBoundaryMask(east);
    // Fine-contact air conservatively preserves the face at the same level.
    east.boundary_air.SetContainsAir(BlockFace::kNegX, 0, 0, 0, true);

    LodMesher mesher(GetGlobalBlockRegistry());
    const LodNodeData east_neighbors[] = {east};
    EXPECT_EQ(mesher.Mesh(west, east_neighbors).GetTotalTriangleCount(), 12u);
}

TEST_F(LodTest, SameLevelVerticalNeighborCullsSharedFaces) {
    LodNodeData bottom = MakeNode(ChunkCoord{0, 0, 0}, 1);
    LodNodeData top = MakeNode(ChunkCoord{0, 2, 0}, 1);
    bottom.chunk->SetBlock(0, 63, 0, BuiltinBlocks::kStoneId);
    top.chunk->SetBlock(0, 0, 0, BuiltinBlocks::kStoneId);
    BuildOwnBoundaryMask(bottom);
    BuildOwnBoundaryMask(top);

    LodMesher mesher(GetGlobalBlockRegistry());
    const VoxelMeshJobResult isolated = mesher.Mesh(bottom, {});
    ASSERT_EQ(isolated.GetTotalTriangleCount(), 12u);

    const LodNodeData top_neighbors[] = {top};
    const VoxelMeshJobResult merged = mesher.Mesh(bottom, top_neighbors);
    EXPECT_EQ(merged.GetTotalTriangleCount(), 10u); // +Y face culled
}

TEST_F(LodTest, SameLevelNeighborCullingWorksWithNegativeCoordinates) {
    // Level-2 nodes are four chunks apart; keep the pair on the negative axes.
    LodNodeData west = MakeNode(ChunkCoord{-8, 0, -8}, 2);
    LodNodeData east = MakeNode(ChunkCoord{-4, 0, -8}, 2);
    west.chunk->SetBlock(31, 5, 3, BuiltinBlocks::kStoneId);
    east.chunk->SetBlock(0, 5, 3, BuiltinBlocks::kStoneId);
    BuildOwnBoundaryMask(west);
    BuildOwnBoundaryMask(east);

    LodMesher mesher(GetGlobalBlockRegistry());
    const VoxelMeshJobResult isolated = mesher.Mesh(west, {});
    ASSERT_EQ(isolated.GetTotalTriangleCount(), 12u);

    const LodNodeData east_neighbors[] = {east};
    const VoxelMeshJobResult merged = mesher.Mesh(west, east_neighbors);
    EXPECT_EQ(merged.GetTotalTriangleCount(), 10u);
}

TEST_F(LodTest, ExactContactAirControlsCrossLevelCulling) {
    auto west = MakeNode(ChunkCoord{-2, 0, 0}, 1);
    west.chunk->SetBlock(31, 0, 0, BuiltinBlocks::kStoneId);
    auto exact = MakeNode(ChunkCoord{0, 0, 0}, 0);
    exact.chunk->Fill(BuiltinBlocks::kStoneId);
    exact.boundary_air.SetFaceFromChunk(BlockFace::kNegX, *exact.chunk);
    exact.chunk = nullptr;

    LodMesher mesher(GetGlobalBlockRegistry());
    const LodNodeData solid_neighbors[] = {exact};
    EXPECT_EQ(mesher.Mesh(west, solid_neighbors).GetTotalTriangleCount(), 10u);

    auto with_air = MakeNode(ChunkCoord{0, 0, 0}, 0);
    with_air.chunk->Fill(BuiltinBlocks::kStoneId);
    with_air.chunk->SetBlock(0, 0, 0, kAirBlockId);
    with_air.boundary_air.SetFaceFromChunk(BlockFace::kNegX, *with_air.chunk);
    with_air.chunk = nullptr;
    const LodNodeData air_neighbors[] = {with_air};
    EXPECT_EQ(mesher.Mesh(west, air_neighbors).GetTotalTriangleCount(), 12u);
}

TEST_F(LodTest, CoarseNeighborMaskControlsFineContactFaces) {
    auto west = MakeNode(ChunkCoord{-2, 0, 0}, 1);
    west.chunk->SetBlock(31, 0, 0, BuiltinBlocks::kStoneId);
    auto coarse = MakeNode(ChunkCoord{0, 0, 0}, 2);
    coarse.chunk->Fill(BuiltinBlocks::kStoneId);
    coarse.boundary_air.SetFaceFromChunk(BlockFace::kNegX, *coarse.chunk);
    coarse.chunk = nullptr;

    LodMesher mesher(GetGlobalBlockRegistry());
    const LodNodeData solid_neighbors[] = {coarse};
    EXPECT_EQ(mesher.Mesh(west, solid_neighbors).GetTotalTriangleCount(), 10u);
    coarse.boundary_air.SetContainsAir(BlockFace::kNegX, 0, 0, 0, true);
    const LodNodeData air_neighbors[] = {coarse};
    EXPECT_EQ(mesher.Mesh(west, air_neighbors).GetTotalTriangleCount(), 12u);
}

TEST_F(LodTest, MixedCoverageUsesSolidContactFromSameLevelNode) {
    auto west = MakeNode(ChunkCoord{-2, 0, 0}, 1);
    west.chunk->SetBlock(31, 0, 0, BuiltinBlocks::kStoneId);
    auto exact_region = MakeNode(ChunkCoord{0, 0, 0}, 1);
    BuildOwnBoundaryMask(exact_region);
    exact_region.chunk = nullptr;
    auto lfc = MakeNode(ChunkCoord{0, 0, 0}, 1);
    lfc.chunk->Fill(BuiltinBlocks::kStoneId);
    BuildOwnBoundaryMask(lfc);

    LodMesher mesher(GetGlobalBlockRegistry());
    const LodNodeData neighbors[] = {exact_region, lfc};
    EXPECT_EQ(mesher.Mesh(west, neighbors).GetTotalTriangleCount(), 10u);
    const LodNodeData reversed[] = {lfc, exact_region};
    EXPECT_EQ(mesher.Mesh(west, reversed).GetTotalTriangleCount(), 10u);
}

TEST_F(LodTest, MixedCoverageUsesSolidContactFromFinerNode) {
    auto west = MakeNode(ChunkCoord{-2, 0, 0}, 1);
    west.chunk->SetBlock(31, 0, 0, BuiltinBlocks::kStoneId);
    auto coarse = MakeNode(ChunkCoord{0, 0, 0}, 2);
    BuildOwnBoundaryMask(coarse);
    coarse.chunk = nullptr;
    auto middle = MakeNode(ChunkCoord{0, 0, 0}, 1);
    BuildOwnBoundaryMask(middle);
    auto exact = MakeNode(ChunkCoord{0, 0, 0}, 0);
    exact.chunk->Fill(BuiltinBlocks::kStoneId);
    BuildOwnBoundaryMask(exact);

    LodMesher mesher(GetGlobalBlockRegistry());
    const LodNodeData neighbors[] = {coarse, middle, exact};
    EXPECT_EQ(mesher.Mesh(west, neighbors).GetTotalTriangleCount(), 10u);
}

TEST_F(LodTest, BoundaryAirMaskPropagatesUpTheLodChain) {
    const LodNodeKey l1_key {{2, 0, 0}, 1};
    std::vector<LodNodeData> exact_children;
    for (uint32_t index = 0; index < 8; ++index) {
        auto child = MakeNode(LodHierarchy::GetChildKey(l1_key, index).base_leaf_coord, 0);
        child.chunk->Fill(BuiltinBlocks::kStoneId);
        BuildOwnBoundaryMask(child);
        exact_children.push_back(std::move(child));
    }
    exact_children[1].chunk->SetBlock(31, 2, 3, kAirBlockId);
    BuildOwnBoundaryMask(exact_children[1]);
    auto l1 = LodSimplifier::BuildParent(l1_key, exact_children);
    EXPECT_TRUE(l1.boundary_air.ContainsAir(BlockFace::kPosX, 31, 1, 1));
    EXPECT_FALSE(l1.boundary_air.ContainsAir(BlockFace::kPosX, 31, 0, 0));

    const LodNodeKey l2_key {{0, 0, 0}, 2};
    std::vector<LodNodeData> l1_children;
    for (uint32_t index = 0; index < 8; ++index) {
        auto child = MakeNode(LodHierarchy::GetChildKey(l2_key, index).base_leaf_coord, 1);
        BuildOwnBoundaryMask(child);
        l1_children.push_back(std::move(child));
    }
    l1_children[1] = l1;
    const auto l2 = LodSimplifier::BuildParent(l2_key, l1_children);
    EXPECT_TRUE(l2.boundary_air.ContainsAir(BlockFace::kPosX, 31, 0, 0));
    EXPECT_FALSE(l2.boundary_air.ContainsAir(BlockFace::kPosX, 31, 2, 2));
}

// SetFaceFromChunk classifies whole subchunk faces when it can. The smoke test
// puts empty, uniform and mixed subchunks in one chunk and compares the result
// with a per-block reference on every face.
TEST_F(LodTest, BoundaryAirMaskMatchesPerBlockReferenceOnEveryFace) {
    auto node = MakeNode(ChunkCoord{3, 2, -5}, 0);
    const ChunkData* chunk = node.chunk.Raw();
    // Mixed subchunks: a scattered pattern with pockets of air.
    for (uint32_t y = 0; y < kChunkSizeY; ++y) {
        for (uint32_t z = 0; z < kChunkSizeZ; ++z) {
            for (uint32_t x = 0; x < kChunkSizeX; ++x) {
                const uint32_t pattern = (x * 7 + y * 13 + z * 3 + ((x * y) ^ (z * 5))) % 11;
                if (pattern < 3) node.chunk->SetBlock(x, y, z, BuiltinBlocks::kStoneId);
            }
        }
    }
    // A uniform region, and a fully solid block that touches the chunk shell.
    for (uint32_t y = 32; y < 48; ++y) {
        for (uint32_t z = 16; z < 32; ++z) {
            for (uint32_t x = 16; x < 32; ++x) node.chunk->SetBlock(x, y, z, BuiltinBlocks::kStoneId);
        }
    }
    for (uint32_t y = 0; y < 16; ++y) {
        for (uint32_t z = 0; z < 32; ++z) {
            for (uint32_t x = 0; x < 32; ++x) node.chunk->SetBlock(x, y, z, BuiltinBlocks::kStoneId);
        }
    }
    for (uint32_t face = 0; face < 6; ++face) {
        LodBoundaryAirMask mask;
        mask.SetFaceFromChunk(static_cast<BlockFace>(face), *chunk);
        const uint32_t count = LodBoundaryAirMask::GetFaceCellCount(static_cast<BlockFace>(face));
        for (uint32_t index = 0; index < count; ++index) {
            const glm::ivec3 local = LodBoundaryAirMask::GetFaceCell(static_cast<BlockFace>(face), index);
            EXPECT_EQ(mask.ContainsAir(static_cast<BlockFace>(face), local.x, local.y, local.z),
                      chunk->GetBlockId(local.x, local.y, local.z) == kAirBlockId)
                << "face " << face << " cell " << index;
        }
    }
}

// The generation service folds a neighbour's face from the children on that
// face when the neighbour itself holds no final data. That mask has to be the
// one the built neighbour carries, so a mesh reads the same contact whether
// the same-level node or the finer level is at hand.
TEST_F(LodTest, FoldFaceMatchesTheFaceOfTheBuiltParent) {
    const LodNodeKey l2_key {{0, 0, 0}, 2};
    std::vector<LodNodeData> l1_children;
    for (uint32_t index = 0; index < 8; ++index) {
        const LodNodeKey l1_key = LodHierarchy::GetChildKey(l2_key, index);
        std::vector<LodNodeData> exact_children;
        for (uint32_t leaf = 0; leaf < 8; ++leaf) {
            auto child = MakeNode(LodHierarchy::GetChildKey(l1_key, leaf).base_leaf_coord, 0);
            for (uint32_t y = 0; y < kChunkSizeY; ++y) {
                for (uint32_t z = 0; z < kChunkSizeZ; ++z) {
                    for (uint32_t x = 0; x < kChunkSizeX; ++x) {
                        const uint32_t pattern = (x * 7 + y * 13 + z * 3 + ((x * y) ^ (z * 5))) % 11;
                        if (pattern < 6) child.chunk->SetBlock(x, y, z, BuiltinBlocks::kStoneId);
                    }
                }
            }
            BuildOwnBoundaryMask(child);
            exact_children.push_back(std::move(child));
        }
        l1_children.push_back(LodSimplifier::BuildParent(l1_key, exact_children));
    }
    const LodNodeData l2 = LodSimplifier::BuildParent(l2_key, l1_children);
    for (uint32_t face = 0; face < 6; ++face) {
        // Child index bits: 0 for X, 1 for Y, 2 for Z; an even face is the
        // positive one.
        const uint32_t axis_bit = 1u << (face / 2);
        const bool positive = (face & 1u) == 0;
        std::vector<LodNodeData> face_children;
        for (uint32_t index = 0; index < 8; ++index) {
            if (((index & axis_bit) != 0) == positive) face_children.push_back(l1_children[index]);
        }
        const LodBoundaryAirMask folded = LodSimplifier::FoldFace(
            l2_key, static_cast<BlockFace>(face), face_children);
        EXPECT_EQ(folded.valid_faces, 1u << face) << "face " << face;
        const uint32_t offset = LodBoundaryAirMask::GetFaceWordOffset(static_cast<BlockFace>(face));
        const uint32_t count = LodBoundaryAirMask::GetFaceWordCount(static_cast<BlockFace>(face));
        EXPECT_TRUE(std::equal(folded.words.begin() + offset, folded.words.begin() + offset + count,
                               l2.boundary_air.words.begin() + offset))
            << "face " << face;
    }
}

// ============================================================================
// The fold ranks the block before the corner. A block with a shape set in a
// node.
// ============================================================================

// A level 1 parent over the level 0 children, all empty.
static std::vector<LodNodeData> MakeEmptyChildren(const LodNodeKey& parent_key) {
    std::vector<LodNodeData> children;
    for (uint32_t index = 0; index < kLodChildCount; ++index) {
        children.push_back(MakeNode(LodHierarchy::GetChildKey(parent_key, index).base_leaf_coord, 0));
    }
    return children;
}

// A fold keeps the block of the highest rank whatever corner it lies on: a
// fence or water at the favoured corner loses to a solid block. Equal ranks
// still go to the positive corner.
TEST_F(LodTest, FoldRanksTheBlockBeforeTheCorner) {
    const LodNodeKey parent_key {ChunkCoord{0, 0, 0}, 1};
    std::vector<LodNodeData> children = MakeEmptyChildren(parent_key);
    ChunkData& child = *children[0].chunk;
    // In child 0, the cells (x, x, x) and (x + 1, x + 1, x + 1) share a fold.
    child.SetBlock(0, 0, 0, BuiltinBlocks::kStoneId);
    child.SetBlock(1, 1, 1, BuiltinBlocks::kOakFenceId);  // folds into (0, 0, 0)
    child.SetBlock(2, 2, 2, BuiltinBlocks::kStoneId);
    child.SetBlock(3, 3, 3, BuiltinBlocks::kWaterId);     // folds into (1, 1, 1)
    child.SetBlock(4, 4, 4, BuiltinBlocks::kDirtId);
    child.SetBlock(5, 5, 5, BuiltinBlocks::kGrassId);     // folds into (2, 2, 2)
    child.SetBlock(8, 8, 8, BuiltinBlocks::kOakFenceId);
    child.SetBlock(9, 9, 9, BuiltinBlocks::kWaterId);     // folds into (4, 4, 4)

    const LodNodeData parent = LodSimplifier::BuildParent(parent_key, children);
    EXPECT_EQ(parent.chunk->GetBlockId(0, 0, 0), BuiltinBlocks::kStoneId);
    EXPECT_EQ(parent.chunk->GetBlockId(1, 1, 1), BuiltinBlocks::kStoneId);
    EXPECT_EQ(parent.chunk->GetBlockId(2, 2, 2), BuiltinBlocks::kGrassId);
    EXPECT_EQ(parent.chunk->GetBlockId(4, 4, 4), BuiltinBlocks::kWaterId);
    EXPECT_EQ(parent.chunk->GetBlockId(3, 3, 3), kAirBlockId);
}

// Air takes no part in a fold. A fold of nothing but fences keeps a fence and
// one of nothing but water keeps the water: both stay cells of their block.
TEST_F(LodTest, AFoldOfLowRankedBlocksAloneKeepsTheBlock) {
    const LodNodeKey parent_key {ChunkCoord{0, 0, 0}, 1};
    std::vector<LodNodeData> children = MakeEmptyChildren(parent_key);
    children[0].chunk->SetBlock(0, 0, 0, BuiltinBlocks::kOakFenceId);
    children[0].chunk->SetBlock(5, 9, 2, BuiltinBlocks::kWaterId);

    const LodNodeData parent = LodSimplifier::BuildParent(parent_key, children);
    EXPECT_EQ(parent.chunk->GetBlockId(0, 0, 0), BuiltinBlocks::kOakFenceId);
    EXPECT_EQ(parent.chunk->GetBlockId(2, 4, 1), BuiltinBlocks::kWaterId);
    EXPECT_FALSE(parent.IsEmpty());
    EXPECT_EQ(parent.solid_child_mask, 0u);
}

// Do all vertices of the meshes lie on integer coordinates, each a multiple of
// `multiple`?
static bool VerticesLieOnLattice(const VoxelMeshJobResult& result, uint32_t multiple) {
    for (const auto& subchunk : result.subchunk_meshes) {
        for (const auto& vertex : subchunk.vertices) {
            for (int axis = 0; axis < 3; ++axis) {
                const float units = vertex.position[axis] / static_cast<float>(multiple);
                if (std::abs(units - std::round(units)) > 1e-5f) return false;
            }
        }
    }
    return true;
}

// The cells of a level 0 node are single blocks: a fence keeps its shape and
// two of them attach to each other. A folded level kept the block of a cell
// and dropped its shape: there a fence is a cube of the cell size.
TEST_F(LodTest, Level0NodeKeepsTheFenceShapeAndAFoldedLevelDrawsACube) {
    LodMesher mesher(GetGlobalBlockRegistry());

    LodNodeData exact = MakeNode(ChunkCoord{0, 0, 0}, 0);
    exact.chunk->SetBlock(3, 3, 3, BuiltinBlocks::kOakFenceId);
    exact.chunk->SetBlock(4, 3, 3, BuiltinBlocks::kOakFenceId);
    const VoxelMeshJobResult exact_result = mesher.Mesh(exact, {});
    // Two posts and one arm of two bars each, the ends of the bars included.
    EXPECT_EQ(exact_result.GetTotalTriangleCount(), 64u);
    EXPECT_FALSE(VerticesLieOnLattice(exact_result, 1));

    LodNodeData folded = MakeNode(ChunkCoord{0, 0, 0}, 1);
    folded.chunk->SetBlock(3, 3, 3, BuiltinBlocks::kOakFenceId);
    folded.chunk->SetBlock(4, 3, 3, BuiltinBlocks::kOakFenceId);
    const VoxelMeshJobResult folded_result = mesher.Mesh(folded, {});
    // The two cells of 2 m are cubes that merge into one box of 4 x 2 x 2 m.
    EXPECT_EQ(folded_result.GetTotalTriangleCount(), 12u);
    EXPECT_TRUE(VerticesLieOnLattice(folded_result, 2));
}
