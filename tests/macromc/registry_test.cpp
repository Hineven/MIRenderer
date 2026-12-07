/*
 * Created: 2026/03/08
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <array>
#include <gtest/gtest.h>
#include "registry/atlas_tiles.h"
#include "registry/block_model.h"
#include "registry/block_registry.h"

using namespace macromc;

class BlockRegistryTest : public ::testing::Test {
protected:
    void SetUp() override {
        GetGlobalBlockRegistry().RegisterBuiltinBlocks();
    }
};

TEST_F(BlockRegistryTest, BuiltinBlocksRegistered) {
    auto& reg = GetGlobalBlockRegistry();
    EXPECT_EQ(reg.GetBlockId("air"), BuiltinBlocks::kAirId);
    EXPECT_EQ(reg.GetBlockId("stone"), BuiltinBlocks::kStoneId);
    EXPECT_EQ(reg.GetBlockId("dirt"), BuiltinBlocks::kDirtId);
    EXPECT_EQ(reg.GetBlockId("grass"), BuiltinBlocks::kGrassId);
    EXPECT_EQ(reg.GetBlockId("bedrock"), BuiltinBlocks::kBedrockId);
}

TEST_F(BlockRegistryTest, GetDefinitionById) {
    auto& reg = GetGlobalBlockRegistry();
    auto* stone_def = reg.GetDefinition(BuiltinBlocks::kStoneId);
    ASSERT_NE(stone_def, nullptr);
    EXPECT_EQ(stone_def->id, BuiltinBlocks::kStoneId);
    EXPECT_EQ(stone_def->name, std::string("stone"));
    EXPECT_TRUE(stone_def->solid);
    EXPECT_FALSE(stone_def->transparent);
    EXPECT_TRUE(stone_def->render);
}

TEST_F(BlockRegistryTest, GetDefinitionByName) {
    auto& reg = GetGlobalBlockRegistry();
    auto* grass_def = reg.GetDefinition(std::string("grass"));
    ASSERT_NE(grass_def, nullptr);
    EXPECT_EQ(grass_def->id, BuiltinBlocks::kGrassId);
}

TEST_F(BlockRegistryTest, InvalidBlockReturnsNull) {
    auto& reg = GetGlobalBlockRegistry();
    auto* def = reg.GetDefinition(static_cast<BlockId>(9999));
    EXPECT_EQ(def, nullptr);
}

TEST_F(BlockRegistryTest, NonexistentNameReturnsInvalidId) {
    auto& reg = GetGlobalBlockRegistry();
    BlockId id = reg.GetBlockId(std::string("nonexistent_block"));
    EXPECT_EQ(id, kInvalidBlockId);
}

TEST_F(BlockRegistryTest, BlockDefinitionPerFaceTexture) {
    auto& reg = GetGlobalBlockRegistry();

    // Grass uses a top/side/bottom split (SetTopSideBottom(6,7,1)).
    auto* grass_def = reg.GetDefinition(BuiltinBlocks::kGrassId);
    ASSERT_NE(grass_def, nullptr);
    EXPECT_EQ(grass_def->GetFaceTexture(BlockFace::kPosY), 6);  // top
    EXPECT_EQ(grass_def->GetFaceTexture(BlockFace::kNegY), 1);  // bottom == dirt
    EXPECT_EQ(grass_def->GetFaceTexture(BlockFace::kPosX), 7);  // side
    EXPECT_EQ(grass_def->GetFaceTexture(BlockFace::kNegX), 7);  // side
    EXPECT_EQ(grass_def->GetFaceTexture(BlockFace::kPosZ), 7);  // side
    EXPECT_EQ(grass_def->GetFaceTexture(BlockFace::kNegZ), 7);  // side

    // Stone uses SetUniformTexture(0): every face the same tile.
    auto* stone_def = reg.GetDefinition(BuiltinBlocks::kStoneId);
    ASSERT_NE(stone_def, nullptr);
    for (int i = 0; i < static_cast<int>(BlockFace::kCount); ++i) {
        EXPECT_EQ(stone_def->face_textures[i], 0);
    }
}

TEST_F(BlockRegistryTest, SandstoneTopSideBottomMapping) {
    auto& reg = GetGlobalBlockRegistry();
    auto* def = reg.GetDefinition(BuiltinBlocks::kSandstoneId);
    ASSERT_NE(def, nullptr);

    // Sandstone uses the vanilla top/side/bottom split: smooth top, carved
    // side, flat bottom. Tile ids must be the appended ones; older ids are
    // not renumbered.
    EXPECT_EQ(def->GetFaceTexture(BlockFace::kPosY), AtlasTiles::kSandstoneTop);
    EXPECT_EQ(def->GetFaceTexture(BlockFace::kNegY), AtlasTiles::kSandstoneBottom);
    EXPECT_EQ(def->GetFaceTexture(BlockFace::kPosX), AtlasTiles::kSandstoneSide);
    EXPECT_EQ(def->GetFaceTexture(BlockFace::kNegX), AtlasTiles::kSandstoneSide);
    EXPECT_EQ(def->GetFaceTexture(BlockFace::kPosZ), AtlasTiles::kSandstoneSide);
    EXPECT_EQ(def->GetFaceTexture(BlockFace::kNegZ), AtlasTiles::kSandstoneSide);

    // Appended ids keep the legacy slots stable and grow the builtin count
    // (the oak log and leaves tiles took 13 to 15, oak planks took 16, glass
    // took 17, and white stained glass took 18).
    EXPECT_EQ(AtlasTiles::kSandstone, 9);
    EXPECT_EQ(AtlasTiles::kSandstoneTop, 10);
    EXPECT_EQ(AtlasTiles::kSandstoneSide, 11);
    EXPECT_EQ(AtlasTiles::kSandstoneBottom, 12);
    EXPECT_EQ(AtlasTiles::kGlass, 17);
    EXPECT_EQ(AtlasTiles::kWhiteStainedGlass, 18);
    EXPECT_EQ(AtlasTiles::kBuiltinTileCount, 19);
}

// A log picks its tile by the axis in its state: end grain on the two faces
// along the axis, bark on the other four. The default state is upright.
TEST_F(BlockRegistryTest, LogTexturesFollowTheAxisOfTheState) {
    auto& reg = GetGlobalBlockRegistry();
    const auto* log = reg.GetDefinition(BuiltinBlocks::kOakLogId);
    ASSERT_NE(log, nullptr);
    for (const BlockFace along_x : {BlockFace::kPosX, BlockFace::kNegX}) {
        EXPECT_EQ(log->GetFaceTexture(along_x, MakeBlockAxisState(BlockAxis::kX)), AtlasTiles::kOakLogTop);
        EXPECT_EQ(log->GetFaceTexture(along_x, MakeBlockAxisState(BlockAxis::kY)), AtlasTiles::kOakLog);
        EXPECT_EQ(log->GetFaceTexture(along_x, MakeBlockAxisState(BlockAxis::kZ)), AtlasTiles::kOakLog);
    }
    EXPECT_EQ(log->GetFaceTexture(BlockFace::kPosY), AtlasTiles::kOakLogTop);
    EXPECT_EQ(log->GetFaceTexture(BlockFace::kNegY), AtlasTiles::kOakLogTop);
    EXPECT_EQ(log->GetFaceTexture(BlockFace::kPosZ, MakeBlockAxisState(BlockAxis::kZ)), AtlasTiles::kOakLogTop);
    EXPECT_TRUE(reg.IsBlockOpaque(BuiltinBlocks::kOakLogId, BlockFace::kPosY));
}

// Leaves carry an alpha mask and merge with leaves. Their faces hide no face
// of another block in front of them, and they are not opaque. Water carries
// no alpha mask, merges with water, and its top cell is 8/9 of a block tall.
TEST_F(BlockRegistryTest, LeavesAreAMergeableAlphaMaskThatHidesNoFace) {
    auto& reg = GetGlobalBlockRegistry();
    const auto* leaves = reg.GetDefinition(BuiltinBlocks::kOakLeavesId);
    ASSERT_NE(leaves, nullptr);
    EXPECT_TRUE(leaves->alpha_mask);
    EXPECT_TRUE(leaves->mergeable);
    for (int face = 0; face < static_cast<int>(BlockFace::kCount); ++face) {
        EXPECT_EQ(leaves->GetFaceTexture(static_cast<BlockFace>(face)), AtlasTiles::kOakLeaves);
        EXPECT_FALSE(leaves->IsFaceSolid(static_cast<BlockFace>(face)));
        EXPECT_FALSE(reg.IsBlockOpaque(BuiltinBlocks::kOakLeavesId, static_cast<BlockFace>(face)));
    }
    const auto* water = reg.GetDefinition(BuiltinBlocks::kWaterId);
    ASSERT_NE(water, nullptr);
    EXPECT_FALSE(water->alpha_mask);
    EXPECT_TRUE(water->mergeable);
    // The top cell of a body of water is as tall as a vanilla source block.
    EXPECT_FLOAT_EQ(water->liquid_surface_height, 8.0f / 9.0f);
}

// Stone is the opaque class, leaves the masked solid one and water the liquid
// one. Opaque, masked and translucent solid block movement, so a default ray
// query tests them; water does not. The two classes that are resolved by the
// depth buffer come first, as one contiguous range.
TEST_F(BlockRegistryTest, BuiltinBlocksDeclareTheirClass) {
    auto& reg = GetGlobalBlockRegistry();
    EXPECT_EQ(reg.GetDefinition(BuiltinBlocks::kStoneId)->block_class, BlockClass::kOpaque);
    EXPECT_EQ(reg.GetDefinition(BuiltinBlocks::kOakLeavesId)->block_class, BlockClass::kMaskedSolid);
    EXPECT_EQ(reg.GetDefinition(BuiltinBlocks::kGlassId)->block_class, BlockClass::kMaskedSolid);
    EXPECT_EQ(reg.GetDefinition(BuiltinBlocks::kWaterId)->block_class, BlockClass::kLiquid);
    EXPECT_TRUE(BlocksMovement(BlockClass::kOpaque));
    EXPECT_TRUE(BlocksMovement(BlockClass::kMaskedSolid));
    EXPECT_TRUE(BlocksMovement(BlockClass::kTranslucentSolid));
    EXPECT_FALSE(BlocksMovement(BlockClass::kLiquid));
    EXPECT_EQ(kSolidBlockClassMask, MakeBlockClassMask(BlockClass::kOpaque)
                                | MakeBlockClassMask(BlockClass::kMaskedSolid)
                                | MakeBlockClassMask(BlockClass::kTranslucentSolid));
    EXPECT_EQ(kSolidBlockClassMask, 0x7u);
    EXPECT_EQ(kBinaryBlockClassCount, 2);
    EXPECT_TRUE(IsBinaryBlockClass(BlockClass::kOpaque));
    EXPECT_TRUE(IsBinaryBlockClass(BlockClass::kMaskedSolid));
    EXPECT_FALSE(IsBinaryBlockClass(BlockClass::kTranslucentSolid));
    EXPECT_FALSE(IsBinaryBlockClass(BlockClass::kLiquid));
}

// Glass is appended after the oak fence. It is a cutout like leaves: an alpha
// mask, no solid face, and it merges with glass. It blocks movement and
// dampens light by one step, like water.
TEST_F(BlockRegistryTest, GlassIsAMaskedCutoutThatMergesWithGlass) {
    auto& reg = GetGlobalBlockRegistry();
    const auto* glass = reg.GetDefinition(BuiltinBlocks::kGlassId);
    ASSERT_NE(glass, nullptr);
    EXPECT_EQ(BuiltinBlocks::kGlassId, 12);
    EXPECT_EQ(reg.GetBlockId(std::string("glass")), BuiltinBlocks::kGlassId);
    EXPECT_EQ(glass->block_class, BlockClass::kMaskedSolid);
    EXPECT_TRUE(glass->alpha_mask);
    EXPECT_TRUE(glass->mergeable);
    EXPECT_EQ(reg.GetLodOpacity(BuiltinBlocks::kGlassId), 1);
    for (int face = 0; face < static_cast<int>(BlockFace::kCount); ++face) {
        const auto block_face = static_cast<BlockFace>(face);
        EXPECT_EQ(glass->GetFaceTexture(block_face), AtlasTiles::kGlass);
        EXPECT_FALSE(glass->IsFaceSolid(block_face));
        EXPECT_TRUE(glass->IsFaceRendered(block_face));
        EXPECT_FALSE(reg.IsBlockOpaque(BuiltinBlocks::kGlassId, block_face));
    }
}

TEST_F(BlockRegistryTest, WhiteStainedGlassIsATranslucentSolid) {
    auto& reg = GetGlobalBlockRegistry();
    const auto* glass = reg.GetDefinition(BuiltinBlocks::kWhiteStainedGlassId);
    ASSERT_NE(glass, nullptr);
    EXPECT_EQ(BuiltinBlocks::kWhiteStainedGlassId, 13);
    EXPECT_EQ(reg.GetBlockId(std::string("white_stained_glass")), BuiltinBlocks::kWhiteStainedGlassId);
    EXPECT_EQ(glass->name, "white_stained_glass");
    EXPECT_FALSE(glass->solid);
    EXPECT_TRUE(glass->transparent);
    EXPECT_TRUE(glass->render);
    EXPECT_EQ(glass->block_class, BlockClass::kTranslucentSolid);
    EXPECT_FALSE(glass->alpha_mask);
    EXPECT_TRUE(glass->mergeable);
    EXPECT_EQ(reg.GetLodOpacity(BuiltinBlocks::kWhiteStainedGlassId), 1);
    for (int face = 0; face < static_cast<int>(BlockFace::kCount); ++face) {
        const auto block_face = static_cast<BlockFace>(face);
        EXPECT_EQ(glass->GetFaceTexture(block_face), AtlasTiles::kWhiteStainedGlass);
        EXPECT_FALSE(glass->IsFaceSolid(block_face));
        EXPECT_TRUE(glass->IsFaceRendered(block_face));
        EXPECT_FALSE(reg.IsBlockOpaque(BuiltinBlocks::kWhiteStainedGlassId, block_face));
    }
}

// The oak fence is a block with a shape set. No face of its cell is solid, it
// merges with nothing, it is drawn opaque, and it dampens no light. A unit
// cube has no model.
TEST_F(BlockRegistryTest, OakFenceIsAModelThatHidesNoFace) {
    auto& reg = GetGlobalBlockRegistry();
    const auto* fence = reg.GetDefinition(BuiltinBlocks::kOakFenceId);
    ASSERT_NE(fence, nullptr);
    EXPECT_EQ(reg.GetBlockId(std::string("oak_fence")), BuiltinBlocks::kOakFenceId);
    EXPECT_NE(fence->shape_set, kNoBlockShapeSet);
    EXPECT_TRUE(reg.IsModelled(BuiltinBlocks::kOakFenceId));
    EXPECT_TRUE(reg.HasModelledBlocks());
    EXPECT_FALSE(reg.IsModelled(BuiltinBlocks::kStoneId));
    EXPECT_EQ(fence->block_class, BlockClass::kOpaque);
    EXPECT_FALSE(fence->mergeable);
    EXPECT_EQ(fence->GetFaceTexture(BlockFace::kPosY), AtlasTiles::kOakPlanks);
    for (int face = 0; face < static_cast<int>(BlockFace::kCount); ++face) {
        EXPECT_FALSE(fence->IsFaceSolid(static_cast<BlockFace>(face)));
        EXPECT_TRUE(fence->IsFaceRendered(static_cast<BlockFace>(face)));
    }
    EXPECT_EQ(reg.GetBlockModel(BuiltinBlocks::kStoneId, 0), nullptr);
    EXPECT_NE(reg.GetBlockModel(BuiltinBlocks::kOakFenceId, 0), nullptr);
}

// The rank in an LFC fold is the light a block dampens, with leaves counted as
// opaque: a block that fills its cell ranks 15, water 1, a fence 0. Air and an
// unknown block rank nothing.
TEST_F(BlockRegistryTest, LodOpacityIsTheDampenedLight) {
    auto& reg = GetGlobalBlockRegistry();
    for (const BlockId full : {BuiltinBlocks::kStoneId, BuiltinBlocks::kDirtId, BuiltinBlocks::kGrassId,
                               BuiltinBlocks::kBedrockId, BuiltinBlocks::kSandId, BuiltinBlocks::kSnowId,
                               BuiltinBlocks::kSandstoneId, BuiltinBlocks::kOakLogId,
                               BuiltinBlocks::kOakLeavesId}) {
        EXPECT_EQ(reg.GetLodOpacity(full), kLodOpacityFull) << "block " << full;
    }
    EXPECT_EQ(reg.GetLodOpacity(BuiltinBlocks::kWaterId), 1);
    EXPECT_EQ(reg.GetLodOpacity(BuiltinBlocks::kOakFenceId), 0);
    EXPECT_EQ(reg.GetLodOpacity(BuiltinBlocks::kAirId), 0);
    EXPECT_EQ(reg.GetLodOpacity(static_cast<BlockId>(9999)), 0);
}

// A fence attaches to its own kind and to a neighbour whose face towards it is
// solid. It attaches to nothing else, and a block without a connection group
// attaches to nothing.
TEST_F(BlockRegistryTest, AFenceAttachesToItsKindAndToSolidFaces) {
    auto& reg = GetGlobalBlockRegistry();
    const BlockId fence = BuiltinBlocks::kOakFenceId;
    EXPECT_TRUE(reg.Connects(fence, fence, BlockFace::kNegZ));
    EXPECT_TRUE(reg.Connects(fence, BuiltinBlocks::kStoneId, BlockFace::kPosX));
    EXPECT_TRUE(reg.Connects(fence, BuiltinBlocks::kOakLogId, BlockFace::kPosZ));
    EXPECT_FALSE(reg.Connects(fence, BuiltinBlocks::kOakLeavesId, BlockFace::kPosZ));
    EXPECT_FALSE(reg.Connects(fence, BuiltinBlocks::kWaterId, BlockFace::kNegX));
    EXPECT_FALSE(reg.Connects(fence, BuiltinBlocks::kAirId, BlockFace::kNegZ));
    EXPECT_FALSE(reg.Connects(BuiltinBlocks::kStoneId, BuiltinBlocks::kStoneId, BlockFace::kNegZ));
}

// The shape key of a fence has one bit per neighbour it attaches to: north 1,
// east 2, south 4, west 8. A block without a shape set always keys 0.
TEST_F(BlockRegistryTest, ShapeKeyHasOneBitPerAttachedNeighbour) {
    auto& reg = GetGlobalBlockRegistry();
    const BlockId fence = BuiltinBlocks::kOakFenceId;
    const BlockId air = BuiltinBlocks::kAirId;
    const BlockId stone = BuiltinBlocks::kStoneId;
    const BlockId leaves = BuiltinBlocks::kOakLeavesId;
    EXPECT_EQ(reg.ComputeShapeKey(fence, air, air, air, air), 0);
    EXPECT_EQ(reg.ComputeShapeKey(fence, stone, air, air, air), kConnectNorth);
    EXPECT_EQ(reg.ComputeShapeKey(fence, air, fence, air, air), kConnectEast);
    EXPECT_EQ(reg.ComputeShapeKey(fence, air, air, stone, air), kConnectSouth);
    EXPECT_EQ(reg.ComputeShapeKey(fence, air, air, air, fence), kConnectWest);
    EXPECT_EQ(reg.ComputeShapeKey(fence, leaves, fence, stone, fence), kConnectEast | kConnectSouth | kConnectWest);
    EXPECT_EQ(reg.ComputeShapeKey(stone, stone, stone, stone, stone), 0);
}

// The shapes of the cross collision family: a post and, towards each attached
// direction, two bars. The end of a bar buried in the post is left out, so a
// direction adds ten faces however many directions are attached. Every quad
// runs counterclockwise seen from its front and stays inside the cell; the
// bars of a direction end on the cell boundary facing that direction.
TEST_F(BlockRegistryTest, CrossCollisionShapesDropTheFacesBuriedInThePost) {
    auto& reg = GetGlobalBlockRegistry();
    const BlockId fence = BuiltinBlocks::kOakFenceId;
    EXPECT_EQ(reg.GetBlockModel(fence, 0)->quads.size(), 6u);
    for (const uint8_t key : {uint8_t(kConnectNorth), uint8_t(kConnectNorth | kConnectEast),
                              uint8_t(kConnectNorth | kConnectSouth), uint8_t(kConnectEast | kConnectWest)}) {
        const int arms = (key & 1 ? 1 : 0) + (key & 2 ? 1 : 0) + (key & 4 ? 1 : 0) + (key & 8 ? 1 : 0);
        EXPECT_EQ(reg.GetBlockModel(fence, key)->quads.size(), 6u + 10u * arms)
            << "key " << static_cast<int>(key);
    }
    EXPECT_EQ(reg.GetBlockModel(fence, 15)->quads.size(), 46u);

    const auto difference = [](const std::array<uint8_t, 3>& p, const std::array<uint8_t, 3>& q) {
        return std::array<int, 3> {static_cast<int>(p[0]) - static_cast<int>(q[0]),
                                   static_cast<int>(p[1]) - static_cast<int>(q[1]),
                                   static_cast<int>(p[2]) - static_cast<int>(q[2])};
    };
    // Towards the north alone, the bars end inside the post: no face looks
    // south from z = 9.
    for (const BlockModelQuad& quad : reg.GetBlockModel(fence, kConnectNorth)->quads) {
        EXPECT_FALSE(quad.face == BlockFace::kPosZ && quad.corners[0][2] == 9);
    }
    for (int key = 0; key < kHorizontalConnectionKeyCount; ++key) {
        const BlockModel* model = reg.GetBlockModel(fence, static_cast<uint8_t>(key));
        ASSERT_NE(model, nullptr);
        // Faces on the cell boundary, per direction.
        int boundary[6] {};
        for (const BlockModelQuad& quad : model->quads) {
            EXPECT_EQ(quad.texture, AtlasTiles::kOakPlanks);
            for (const std::array<uint8_t, 3>& corner : quad.corners) {
                for (int c = 0; c < 3; ++c) EXPECT_LE(corner[c], kBlockModelUnits);
            }
            // The triangle (0, 1, 2) looks towards the face of the quad.
            const std::array<int, 3> e1 = difference(quad.corners[1], quad.corners[0]);
            const std::array<int, 3> e2 = difference(quad.corners[2], quad.corners[0]);
            const int normal[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2],
                                   e1[0] * e2[1] - e1[1] * e2[0]};
            const int axis = static_cast<int>(quad.face) / 2;
            const int sign = (static_cast<int>(quad.face) & 1) ? -1 : 1;
            for (int c = 0; c < 3; ++c) {
                if (c == axis) EXPECT_EQ(normal[c] > 0, sign > 0);
                else EXPECT_EQ(normal[c], 0);
            }
            const uint8_t plane = quad.corners[0][axis];
            if (plane == 0 || plane == kBlockModelUnits) ++boundary[static_cast<int>(quad.face)];
        }
        // Each direction has two bars, each with its end on the boundary.
        EXPECT_EQ(boundary[static_cast<int>(BlockFace::kNegZ)], (key & kConnectNorth) ? 2 : 0);
        EXPECT_EQ(boundary[static_cast<int>(BlockFace::kPosX)], (key & kConnectEast) ? 2 : 0);
        EXPECT_EQ(boundary[static_cast<int>(BlockFace::kPosZ)], (key & kConnectSouth) ? 2 : 0);
        EXPECT_EQ(boundary[static_cast<int>(BlockFace::kNegX)], (key & kConnectWest) ? 2 : 0);
        // The ends of the post lie on the boundary too.
        EXPECT_EQ(boundary[static_cast<int>(BlockFace::kPosY)], 1);
        EXPECT_EQ(boundary[static_cast<int>(BlockFace::kNegY)], 1);
    }
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
