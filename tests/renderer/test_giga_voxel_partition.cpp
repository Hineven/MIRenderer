/*
 * Created: 2026/11/05
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <gtest/gtest.h>

#include <algorithm>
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
}

namespace {

GigaVoxelLFCResolverNode MakeLFCResolveNode(
    GigaVoxelLFCNodeKey key, bool ready, uint32_t child_mask = 0) {
    return {key, GetGigaVoxelLFCNodeLocalAABB(key), child_mask, true, ready};
}

std::array<float, kGigaVoxelLFCMaxLevel + 1> UniformSplitDistances(float distance) {
    std::array<float, kGigaVoxelLFCMaxLevel + 1> result {};
    result.fill(distance);
    return result;
}

std::vector<GigaVoxelLFCResolverNode> MakeL1Family(bool root_ready = true) {
    const GigaVoxelLFCNodeKey root {{0, 0, 0}, 1};
    std::vector<GigaVoxelLFCResolverNode> nodes;
    nodes.push_back(MakeLFCResolveNode(root, root_ready, 0x0F));
    for (uint32_t bit = 0; bit < 4; ++bit) {
        nodes.push_back(MakeLFCResolveNode(GetGigaVoxelLFCChildKey(root, bit), true));
    }
    return nodes;
}

} // namespace

TEST(GigaVoxelLFCResolver, MissingSiblingKeepsParentWithoutOverlap) {
    auto nodes = MakeL1Family();
    nodes.erase(nodes.begin() + 2);
    const GigaVoxelLFCNodeKey root {{0, 0, 0}, 1};
    GigaVoxelLFCView view {};
    const auto result = ResolveGigaVoxelLFCCoverage(
        nodes, {}, UniformSplitDistances(1000.0f), 0.0f, view);
    ASSERT_EQ(result.selected.size(), 1u);
    EXPECT_EQ(result.selected[0], root);
    ASSERT_EQ(result.unresolved.size(), 1u);
    EXPECT_EQ(result.unresolved[0], GetGigaVoxelLFCChildKey(root, 1));
    ASSERT_EQ(result.retained.size(), 3u);
    EXPECT_TRUE(std::ranges::none_of(result.retained, [&](const auto & key) {
        return key == GetGigaVoxelLFCChildKey(root, 1);
    }));
}

TEST(GigaVoxelLFCResolver, ReadySiblingsRefineAndEmptyChildrenAreSatisfied) {
    auto nodes = MakeL1Family();
    GigaVoxelLFCView view {};
    auto result = ResolveGigaVoxelLFCCoverage(
        nodes, {}, UniformSplitDistances(1000.0f), 0.0f, view);
    EXPECT_EQ(result.selected.size(), 4u);
    EXPECT_TRUE(result.unresolved.empty());

    nodes.erase(nodes.begin() + 2, nodes.end());
    nodes[0].child_mask = 1;
    result = ResolveGigaVoxelLFCCoverage(
        nodes, {}, UniformSplitDistances(1000.0f), 0.0f, view);
    ASSERT_EQ(result.selected.size(), 1u);
    EXPECT_EQ(result.selected[0].level, 0);
}

TEST(GigaVoxelLFCResolver, HysteresisRetainsCurrentLevelAtThreshold) {
    auto nodes = MakeL1Family();
    const GigaVoxelLFCNodeKey root {{0, 0, 0}, 1};
    const std::vector<GigaVoxelLFCNodeKey> previous_root {root};
    const auto previous_children = ResolveGigaVoxelLFCCoverage(
        nodes, {}, UniformSplitDistances(1000.0f), 0.0f, GigaVoxelLFCView{}).selected;
    GigaVoxelLFCView view {};
    view.position = {164.0f, 0.0f, 0.0f}; // 100 m from the root AABB.
    const auto coarse = ResolveGigaVoxelLFCCoverage(
        nodes, previous_root, UniformSplitDistances(100.0f), 10.0f, view);
    ASSERT_EQ(coarse.selected.size(), 1u);
    EXPECT_EQ(coarse.selected[0], root);
    const auto fine = ResolveGigaVoxelLFCCoverage(
        nodes, previous_children, UniformSplitDistances(100.0f), 10.0f, view);
    EXPECT_EQ(fine.selected.size(), 4u);
}

TEST(GigaVoxelLFCResolver, RasterAndRTUseIndependentViewAndThresholds) {
    auto nodes = MakeL1Family();
    nodes.push_back(MakeLFCResolveNode({{8, 0, 0}, 0}, true));
    nodes.push_back(MakeLFCResolveNode({{-8, 0, 0}, 0}, true));
    GigaVoxelLFCView raster_view {};
    raster_view.enable_frustum = true;
    raster_view.position = {-200.0f, 64.0f, 0.0f};
    raster_view.forward = {1.0f, 0.0f, 0.0f};
    raster_view.far_plane = 10000.0f;
    const auto raster = ResolveGigaVoxelLFCCoverage(
        nodes, {}, UniformSplitDistances(1000.0f), 0.0f, raster_view);
    EXPECT_EQ(raster.selected.size(), 5u);
    EXPECT_FALSE(std::ranges::find(raster.selected, GigaVoxelLFCNodeKey{{-8, 0, 0}, 0}) != raster.selected.end());

    GigaVoxelLFCView rt_view = raster_view;
    rt_view.enable_frustum = false;
    const auto rt = ResolveGigaVoxelLFCCoverage(
        nodes, {}, UniformSplitDistances(0.0f), 0.0f, rt_view);
    EXPECT_EQ(rt.selected.size(), 3u);
    EXPECT_TRUE(std::ranges::find(rt.selected, GigaVoxelLFCNodeKey{{0, 0, 0}, 1}) != rt.selected.end());
    EXPECT_TRUE(std::ranges::find(rt.selected, GigaVoxelLFCNodeKey{{-8, 0, 0}, 0}) != rt.selected.end());
}

TEST(GigaVoxelLFCResolver, ExactCoverageSuppressesLODOverlap) {
    auto nodes = MakeL1Family();
    nodes[0].child_mask = 0x0E;
    nodes[0].has_external_coverage = true;
    nodes[1].externally_covered = true;
    const GigaVoxelLFCNodeKey root {{0, 0, 0}, 1};
    const auto result = ResolveGigaVoxelLFCCoverage(
        nodes, {}, UniformSplitDistances(0.0f), 0.0f, GigaVoxelLFCView{});
    ASSERT_EQ(result.selected.size(), 3u);
    EXPECT_TRUE(result.unresolved.empty());
    EXPECT_TRUE(std::ranges::none_of(result.selected, [&](const auto & key) {
        return key == root || key.level == 0 && key.base_leaf_coord.x == 0
            && key.base_leaf_coord.y == 0 && key.base_leaf_coord.z == 0;
    }));
}

TEST(GigaVoxelLFCResolver, ExactCoverageKeepsReadySiblingsDuringFallback) {
    auto nodes = MakeL1Family();
    nodes[0].child_mask = 0x0E;
    nodes[0].has_external_coverage = true;
    nodes[1].externally_covered = true;
    nodes.erase(nodes.begin() + 3);
    const GigaVoxelLFCNodeKey root {{0, 0, 0}, 1};
    const auto result = ResolveGigaVoxelLFCCoverage(
        nodes, {}, UniformSplitDistances(1000.0f), 0.0f, GigaVoxelLFCView{});
    EXPECT_EQ(result.selected.size(), 2u);
    EXPECT_TRUE(std::ranges::none_of(result.selected, [&](const auto & key) { return key == root; }));
    ASSERT_EQ(result.unresolved.size(), 1u);
    EXPECT_EQ(result.unresolved[0], GetGigaVoxelLFCChildKey(root, 2));
}

TEST(GigaVoxelLFCResolver, ExternalCoverageDoesNotFallbackAcrossMissingIntermediates) {
    const GigaVoxelLFCNodeKey root {{0, 0, 0}, 2};
    auto root_node = MakeLFCResolveNode(root, true, 0x0F);
    root_node.has_external_coverage = true;
    auto exact = MakeLFCResolveNode({{0, 0, 0}, 0}, false);
    exact.externally_covered = true;
    const std::vector<GigaVoxelLFCResolverNode> nodes {root_node, exact};
    const auto result = ResolveGigaVoxelLFCCoverage(
        nodes, {}, UniformSplitDistances(1000.0f), 0.0f, GigaVoxelLFCView{});
    EXPECT_TRUE(std::ranges::none_of(result.selected, [&](const auto & key) { return key == root; }));
    EXPECT_FALSE(result.unresolved.empty());
}

int main(int argc, char ** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
