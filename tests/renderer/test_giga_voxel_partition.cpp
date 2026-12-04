/*
 * Created: 2026/11/05
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <gtest/gtest.h>

#include <limits>
#include <set>
#include <vector>

#include <renderer/mi_giga_voxel.h>
#include <renderer/mi_giga_voxel_lod.h>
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

TEST(GigaVoxelLFCHierarchy, NegativeCoordinatesAndFullHeightSplit) {
    const GigaVoxelLFCNodeKey child {{-3, -2, -1}, 0};
    const auto parent = GetGigaVoxelLFCParentKey(child);
    EXPECT_EQ(parent.base_leaf_coord, GigaVoxelChunkCoord(-4, -2, -2));
    EXPECT_EQ(parent.level, 1);
    EXPECT_EQ(GetGigaVoxelLFCChildKey(parent, GetGigaVoxelLFCChildIndex(parent, child)), child);

    const GigaVoxelLFCNodeKey high {{6, 63, 8}, kGigaVoxelLFCFullHeightLevel};
    const auto horizontal_parent = GetGigaVoxelLFCParentKey(high);
    EXPECT_EQ(horizontal_parent.base_leaf_coord, GigaVoxelChunkCoord(0, 0, 0));
    for (uint32_t index = 0; index < 8; ++index) {
        const auto horizontal_child = GetGigaVoxelLFCChildKey(horizontal_parent, index);
        EXPECT_EQ(horizontal_child.base_leaf_coord.y, 0);
    }
    EXPECT_EQ(GetGigaVoxelLFCNodeExtent(6), glm::vec3(2048.0f, 4096.0f, 2048.0f));
    EXPECT_EQ(GetGigaVoxelLFCNodeExtent(7), glm::vec3(4096.0f, 4096.0f, 4096.0f));
    for (const int32_t y : {-64, -32, 0, 32, 64}) {
        const GigaVoxelLFCNodeKey full_height_child {{0, y, 0}, 5};
        const auto full_height_parent = GetGigaVoxelLFCParentKey(full_height_child);
        EXPECT_EQ(full_height_parent.level, 6);
        EXPECT_EQ(full_height_parent.base_leaf_coord, GigaVoxelChunkCoord(0, 0, 0));
    }
}

namespace {

// One pyramid level of 64x64 depth-bound texels, all at (0.95, 0.9).
GigaVoxelLFCDepthBoundsView MakeDepthBounds(std::vector<std::vector<glm::vec2>> & pyramid) {
    pyramid.assign(1, std::vector<glm::vec2>(64 * 64, glm::vec2(0.95f, 0.9f)));
    const glm::mat4 view = glm::lookAt(glm::vec3(0.0f), glm::vec3(0.0f, 0.0f, -1.0f),
        glm::vec3(0.0f, 1.0f, 0.0f));
    auto projection = glm::perspectiveRH_ZO(glm::radians(90.0f), 1.0f, 0.1f, 1000.0f);
    projection[2][2] = 0.1f / (1000.0f - 0.1f);
    projection[3][2] = 1000.0f * 0.1f / (1000.0f - 0.1f);
    return {pyramid, {64, 64}, projection * view};
}

} // namespace {

TEST(GigaVoxelLFCDepthBounds, ConservativeLowZRejectsSkyHolesAndDepthOverlap) {
    std::vector<std::vector<glm::vec2>> pyramid;
    auto depth = MakeDepthBounds(pyramid);
    const AABB behind {{-4.0f, -4.0f, -20.0f}, {4.0f, 4.0f, -10.0f}};
    EXPECT_TRUE(IsGigaVoxelLFCAABBFullyOccluded(behind, depth));

    pyramid[0][32 * 64 + 32].y = 0.0f;
    EXPECT_FALSE(IsGigaVoxelLFCAABBFullyOccluded(behind, depth));
    pyramid[0][32 * 64 + 32].y = 0.001f;
    EXPECT_FALSE(IsGigaVoxelLFCAABBFullyOccluded(behind, depth));
    pyramid[0][32 * 64 + 32].y = std::numeric_limits<float>::quiet_NaN();
    EXPECT_FALSE(IsGigaVoxelLFCAABBFullyOccluded(behind, depth));
}

TEST(GigaVoxelLFCDepthBounds, UnsafeProjectionsRetainRefinement) {
    std::vector<std::vector<glm::vec2>> pyramid;
    auto depth = MakeDepthBounds(pyramid);
    EXPECT_FALSE(IsGigaVoxelLFCAABBFullyOccluded(
        {{-4.0f, -4.0f, -20.0f}, {4.0f, 4.0f, -0.05f}}, depth));
    EXPECT_FALSE(IsGigaVoxelLFCAABBFullyOccluded(
        {{-100.0f, -4.0f, -20.0f}, {-4.0f, 4.0f, -10.0f}}, depth));
    EXPECT_FALSE(IsGigaVoxelLFCAABBFullyOccluded(
        {{-0.01f, -0.01f, -100.0f}, {0.01f, 0.01f, -99.0f}}, depth));
    EXPECT_FALSE(IsGigaVoxelLFCAABBFullyOccluded(
        {{-4.0f, -4.0f, -20.0f}, {4.0f, 4.0f, -10.0f}}, {}));
}

int main(int argc, char ** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
