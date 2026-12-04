/*
 * Created: 2026/03/08
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <gtest/gtest.h>
#include "registry/atlas_tiles.h"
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
    // (the oak log and leaves tiles took 13 to 15).
    EXPECT_EQ(AtlasTiles::kSandstone, 9);
    EXPECT_EQ(AtlasTiles::kSandstoneTop, 10);
    EXPECT_EQ(AtlasTiles::kSandstoneSide, 11);
    EXPECT_EQ(AtlasTiles::kSandstoneBottom, 12);
    EXPECT_EQ(AtlasTiles::kBuiltinTileCount, 16);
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
// of another block in front of them, and they are not opaque. Water shows a
// face on both sides of the boundary between two water blocks.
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
    EXPECT_FALSE(water->mergeable);
}

// Stone is the opaque class, leaves the masked solid one and water the liquid
// one. The first two block movement, so a default ray query tests them; water
// does not.
TEST_F(BlockRegistryTest, BuiltinBlocksDeclareTheirClass) {
    auto& reg = GetGlobalBlockRegistry();
    EXPECT_EQ(reg.GetDefinition(BuiltinBlocks::kStoneId)->block_class, BlockClass::kOpaque);
    EXPECT_EQ(reg.GetDefinition(BuiltinBlocks::kOakLeavesId)->block_class, BlockClass::kMaskedSolid);
    EXPECT_EQ(reg.GetDefinition(BuiltinBlocks::kWaterId)->block_class, BlockClass::kLiquid);
    EXPECT_TRUE(BlocksMovement(BlockClass::kOpaque));
    EXPECT_TRUE(BlocksMovement(BlockClass::kMaskedSolid));
    EXPECT_FALSE(BlocksMovement(BlockClass::kLiquid));
    EXPECT_EQ(kSolidBlockClassMask, MakeBlockClassMask(BlockClass::kOpaque) | MakeBlockClassMask(BlockClass::kMaskedSolid));
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
