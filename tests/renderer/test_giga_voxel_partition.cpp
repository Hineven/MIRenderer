/*
 * Created: 2026/11/05
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <gtest/gtest.h>

#include <set>
#include <vector>

#include <renderer/mi_giga_voxel.h>
#include <renderer/mi_partition_allocator.h>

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

TEST(PartitionAllocatorTest, AllocatesUniqueLiveIds) {
    PartitionAllocator allocator;
    std::set<uint32_t> seen;
    for (int i = 0; i < 64; ++i) {
        const uint32_t id = allocator.AllocatePartition();
        EXPECT_TRUE(allocator.IsLive(id));
        EXPECT_TRUE(seen.insert(id).second);
    }
    EXPECT_EQ(64, allocator.GetLiveCount());
    EXPECT_EQ(0, allocator.GetFreeCount());
}

TEST(PartitionAllocatorTest, RecyclesFreedIds) {
    PartitionAllocator allocator;
    const uint32_t a = allocator.AllocatePartition();
    const uint32_t b = allocator.AllocatePartition();
    allocator.FreePartition(a);
    EXPECT_FALSE(allocator.IsLive(a));
    EXPECT_EQ(1, allocator.GetFreeCount());
    // Most recently freed id comes back first; no new id is minted.
    EXPECT_EQ(a, allocator.AllocatePartition());
    EXPECT_EQ(0, allocator.GetFreeCount());
    EXPECT_TRUE(allocator.IsLive(a));
    // Minting resumes after the free list drains.
    EXPECT_EQ(b + 1, allocator.AllocatePartition());
}

TEST(PartitionAllocatorTest, RecycledIdIsDirtyAgain) {
    PartitionAllocator allocator;
    const uint32_t id = allocator.AllocatePartition();
    auto first_dirty = allocator.ConsumeDirty();
    EXPECT_EQ(1, first_dirty.count(id));
    allocator.FreePartition(id);
    EXPECT_TRUE(allocator.ConsumeDirty().empty());
    EXPECT_EQ(id, allocator.AllocatePartition());
    auto second_dirty = allocator.ConsumeDirty();
    EXPECT_EQ(1, second_dirty.count(id));
}

TEST(PartitionAllocatorTest, DoubleFreeDoesNotDuplicateRecycling) {
    PartitionAllocator allocator;
    const uint32_t id = allocator.AllocatePartition();
    allocator.FreePartition(id);
    allocator.FreePartition(id);  // Unknown id: ignored.
    EXPECT_EQ(1, allocator.GetFreeCount());
    EXPECT_EQ(id, allocator.AllocatePartition());
    // The stale entry must not resurrect a live id.
    EXPECT_TRUE(allocator.IsLive(id));
    EXPECT_EQ(1, allocator.GetLiveCount());
    EXPECT_EQ(0, allocator.GetFreeCount());
}

TEST(PartitionAllocatorTest, LiveIdsNeverCollideAcrossRecycling) {
    PartitionAllocator allocator;
    std::set<uint32_t> live;
    for (int round = 0; round < 8; ++round) {
        std::vector<uint32_t> ids;
        for (int i = 0; i < 16; ++i) {
            const uint32_t id = allocator.AllocatePartition();
            EXPECT_TRUE(live.insert(id).second);
            ids.push_back(id);
        }
        for (int i = 0; i < 8; ++i) {
            allocator.FreePartition(ids[i]);
            live.erase(ids[i]);
        }
    }
    EXPECT_EQ(64, allocator.GetLiveCount());
}

int main(int argc, char ** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
