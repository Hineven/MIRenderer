/*
 * Created: 2026/11/05
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <gtest/gtest.h>

#include <renderer/mi_giga_voxel.h>

using namespace mi;

TEST(GigaVoxelTFCPartition, FloorDivisionHandlesNegativeCoordinates) {
    EXPECT_EQ(GigaVoxelTFCPartitionFloorDiv(0), 0);
    EXPECT_EQ(GigaVoxelTFCPartitionFloorDiv(3), 0);
    EXPECT_EQ(GigaVoxelTFCPartitionFloorDiv(4), 1);
    EXPECT_EQ(GigaVoxelTFCPartitionFloorDiv(-1), -1);
    EXPECT_EQ(GigaVoxelTFCPartitionFloorDiv(-4), -1);
    EXPECT_EQ(GigaVoxelTFCPartitionFloorDiv(-5), -2);
}

TEST(GigaVoxelTFCPartition, GroupsFourLayersOnEveryAxis) {
    const auto base = GetGigaVoxelTFCPartitionGroupCoord({3, 3, 3});
    for (int32_t y = 0; y < 4; ++y) {
        for (int32_t z = 0; z < 4; ++z) {
            for (int32_t x = 0; x < 4; ++x) {
                EXPECT_EQ(GetGigaVoxelTFCPartitionGroupCoord({x, y, z}), base);
            }
        }
    }
    EXPECT_NE(GetGigaVoxelTFCPartitionGroupCoord({4, 3, 3}), base);
    EXPECT_NE(GetGigaVoxelTFCPartitionGroupCoord({3, 4, 3}), base);
    EXPECT_NE(GetGigaVoxelTFCPartitionGroupCoord({3, 3, 4}), base);
}

TEST(GigaVoxelTFCPartition, NegativeCellsStayInTheirOwnGroups) {
    const auto negative = GetGigaVoxelTFCPartitionGroupCoord({-1, -1, -1});
    EXPECT_EQ(GetGigaVoxelTFCPartitionGroupCoord({-4, -4, -4}), negative);
    EXPECT_NE(GetGigaVoxelTFCPartitionGroupCoord({-5, -1, -1}), negative);
    EXPECT_NE(GetGigaVoxelTFCPartitionGroupCoord({-1, -5, -1}), negative);
    EXPECT_NE(GetGigaVoxelTFCPartitionGroupCoord({-1, -1, -5}), negative);
    EXPECT_NE(GetGigaVoxelTFCPartitionGroupCoord({0, 0, 0}), negative);
}

int main(int argc, char ** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
