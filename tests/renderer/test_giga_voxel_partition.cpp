/*
 * Created: 2026/11/05
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <gtest/gtest.h>

#include <algorithm>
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

bool ContainsKey(std::span<const GigaVoxelLFCNodeKey> keys, GigaVoxelLFCNodeKey key) {
    return std::ranges::find(keys, key) != keys.end();
}

bool IsAncestorKey(GigaVoxelLFCNodeKey ancestor, GigaVoxelLFCNodeKey node) {
    if (ancestor.level <= node.level) return false;
    auto parent = GetGigaVoxelLFCParentKey(node);
    while (parent.level < ancestor.level) parent = GetGigaVoxelLFCParentKey(parent);
    return parent == ancestor;
}

void ExpectNoAncestorOverlap(std::span<const GigaVoxelLFCNodeKey> selection) {
    for (const auto & a : selection) {
        for (const auto & b : selection) {
            EXPECT_FALSE(IsAncestorKey(a, b)) << "ancestor and descendant share one selection";
        }
    }
}

void SortLFCKeys(std::vector<GigaVoxelLFCNodeKey> & keys) {
    std::sort(keys.begin(), keys.end(), [](const auto & a, const auto & b) {
        if (a.level != b.level) return a.level > b.level;
        if (a.base_leaf_coord.y != b.base_leaf_coord.y) return a.base_leaf_coord.y < b.base_leaf_coord.y;
        if (a.base_leaf_coord.z != b.base_leaf_coord.z) return a.base_leaf_coord.z < b.base_leaf_coord.z;
        return a.base_leaf_coord.x < b.base_leaf_coord.x;
    });
}

GigaVoxelLFCResolveOutput ExpectIncrementalMatches(
    const std::vector<GigaVoxelLFCResolverNode> & nodes, GigaVoxelLFCIncrementalResolver & incremental,
    std::span<const GigaVoxelLFCNodeKey> previous_target,
    const std::array<float, kGigaVoxelLFCMaxLevel + 1> & split_distances,
    float hysteresis, const GigaVoxelLFCView & view, bool published_with_frustum = true,
    bool refresh_nodes = true) {
    GigaVoxelLFCResolverWorkspace full;
    full.SetNodes(nodes);
    full.MarkPreviousTarget(previous_target);
    if (published_with_frustum) {
        full.ResolveTargetAndPublished(nodes, split_distances, hysteresis, view);
    } else {
        auto target_view = view;
        target_view.enable_frustum = false;
        target_view.occlusion_query = nullptr;
        full.ResolveTarget(nodes, split_distances, hysteresis, target_view);
        auto published_view = target_view;
        full.ResolvePublished(full.output.target, nodes, published_view);
    }
    full.AppendKnownEmptyChildren(full.output.dependencies, false);

    if (refresh_nodes) incremental.SetNodes(nodes);
    incremental.Resolve(false, split_distances, hysteresis, view, published_with_frustum);
    const auto compare_positions = [](const char * name, std::vector<uint32_t> a, std::vector<uint32_t> b) {
        SCOPED_TRACE(name);
        std::sort(a.begin(), a.end());
        std::sort(b.begin(), b.end());
        EXPECT_EQ(a, b);
    };
    compare_positions("target", full.output.target, incremental.output.target);
    compare_positions("refined", full.output.refined, incremental.output.refined);
    compare_positions("selected", full.output.selected, incremental.output.selected);
    compare_positions("retained", full.output.retained, incremental.output.retained);
    compare_positions("dependencies", full.output.dependencies, incremental.output.dependencies);
    compare_positions("suppressed", full.output.suppressed_external, incremental.output.suppressed_external);
    compare_positions("unresolved_positions", full.output.unresolved_positions, incremental.output.unresolved_positions);
    SortLFCKeys(full.output.target_unregistered);
    SortLFCKeys(incremental.output.target_unregistered);
    EXPECT_EQ(full.output.target_unregistered, incremental.output.target_unregistered);
    SortLFCKeys(full.output.unresolved);
    SortLFCKeys(incremental.output.unresolved);
    EXPECT_EQ(full.output.unresolved, incremental.output.unresolved);
    return full.output;
}

std::vector<GigaVoxelLFCNodeKey> TargetKeys(
    const std::vector<GigaVoxelLFCResolverNode> & nodes, const GigaVoxelLFCResolveOutput & output) {
    std::vector<GigaVoxelLFCNodeKey> keys;
    for (const uint32_t position : output.target) keys.push_back(nodes[position].key);
    keys.insert(keys.end(), output.target_unregistered.begin(), output.target_unregistered.end());
    return keys;
}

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

class AlwaysOccludedLFCQuery final : public GigaVoxelLFCOcclusionQuery {
public:
    bool IsFullyOccluded(const AABB &) const override {
        ++calls;
        return true;
    }
    mutable uint32_t calls = 0;
};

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

TEST(GigaVoxelLFCTargetPlan, OcclusionStopsRefinementButKeepsParentCoverage) {
    auto nodes = MakeL1Family();
    const GigaVoxelLFCNodeKey root {{0, 0, 0}, 1};
    AlwaysOccludedLFCQuery query;
    GigaVoxelLFCView view {};
    view.enable_frustum = true;
    view.position = {64.0f, 64.0f, -200.0f};
    view.forward = {0.0f, 0.0f, 1.0f};
    view.far_plane = 10000.0f;
    view.occlusion_query = &query;
    const auto target = ResolveGigaVoxelLFCTargetCoverage(
        nodes, {}, UniformSplitDistances(1000.0f), 0.0f, view);
    ASSERT_EQ(target.selection.size(), 1u);
    EXPECT_EQ(target.selection[0], root);
    EXPECT_EQ(query.calls, 1u);
    const auto published = ResolveGigaVoxelLFCPublishedCoverage(target, nodes, view);
    ASSERT_EQ(published.selected.size(), 1u);
    EXPECT_EQ(published.selected[0], root);
    EXPECT_TRUE(published.unresolved.empty());

    view.enable_frustum = false;
    const auto rt_target = ResolveGigaVoxelLFCTargetCoverage(
        nodes, {}, UniformSplitDistances(1000.0f), 0.0f, view);
    EXPECT_EQ(rt_target.selection.size(), 4u);
    EXPECT_EQ(query.calls, 1u);
}

TEST(GigaVoxelLFCTargetPlan, ExactCoverageBypassesOcclusion) {
    auto nodes = MakeL1Family();
    nodes[0].has_external_coverage = true;
    nodes[0].child_mask = 0x0E;
    nodes[1].externally_covered = true;
    AlwaysOccludedLFCQuery query;
    GigaVoxelLFCView view {};
    view.enable_frustum = true;
    view.position = {64.0f, 64.0f, -200.0f};
    view.forward = {0.0f, 0.0f, 1.0f};
    view.far_plane = 10000.0f;
    view.occlusion_query = &query;
    const auto target = ResolveGigaVoxelLFCTargetCoverage(
        nodes, {}, UniformSplitDistances(0.0f), 0.0f, view);
    // The root refines although it is occluded; the externally covered leaf is
    // part of the cut, so all four children are selected.
    EXPECT_EQ(target.selection.size(), 4u);
    EXPECT_TRUE(ContainsKey(target.selection, GetGigaVoxelLFCChildKey({{0, 0, 0}, 1}, 0)));
    EXPECT_EQ(query.calls, 0u);
}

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

TEST(GigaVoxelLFCResolver, OffscreenSiblingMustBeReadyBeforeAtomicSplit) {
    auto nodes = MakeL1Family();
    nodes[0].child_mask = 0x03;
    nodes.resize(3);
    nodes[2].ready = false;
    const GigaVoxelLFCNodeKey root {{0, 0, 0}, 1};
    const auto offscreen_child = GetGigaVoxelLFCChildKey(root, 1);
    GigaVoxelLFCView view {};
    view.enable_frustum = true;
    view.position = {20.0f, 50.0f, -100.0f};
    view.forward = {0.0f, 0.0f, 1.0f};
    view.tan_half_fov_y = 0.05f;
    view.far_plane = 10000.0f;

    auto result = ResolveGigaVoxelLFCCoverage(
        nodes, {}, UniformSplitDistances(1000.0f), 0.0f, view);
    ASSERT_EQ(result.selected.size(), 1u);
    EXPECT_EQ(result.selected[0], root);
    ASSERT_EQ(result.unresolved.size(), 1u);
    EXPECT_EQ(result.unresolved[0], offscreen_child);

    nodes[2].ready = true;
    result = ResolveGigaVoxelLFCCoverage(
        nodes, {}, UniformSplitDistances(1000.0f), 0.0f, view);
    ASSERT_EQ(result.selected.size(), 1u);
    EXPECT_EQ(result.selected[0], GetGigaVoxelLFCChildKey(root, 0));
    ASSERT_EQ(result.retained.size(), 1u);
    EXPECT_EQ(result.retained[0], offscreen_child);
    EXPECT_TRUE(result.unresolved.empty());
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
    EXPECT_TRUE(result.suppressed_external.empty());
}

TEST(GigaVoxelLFCResolver, ExactCoverageDoesNotPublishPartialSiblingGroup) {
    auto nodes = MakeL1Family();
    nodes[0].child_mask = 0x0E;
    nodes[0].has_external_coverage = true;
    nodes[1].externally_covered = true;
    nodes.erase(nodes.begin() + 3);
    const GigaVoxelLFCNodeKey root {{0, 0, 0}, 1};
    const auto result = ResolveGigaVoxelLFCCoverage(
        nodes, {}, UniformSplitDistances(1000.0f), 0.0f, GigaVoxelLFCView{});
    ASSERT_EQ(result.selected.size(), 1u);
    EXPECT_EQ(result.selected[0], root);
    EXPECT_EQ(result.retained.size(), 2u);
    ASSERT_EQ(result.unresolved.size(), 1u);
    EXPECT_EQ(result.unresolved[0], GetGigaVoxelLFCChildKey(root, 2));
    ASSERT_EQ(result.suppressed_external.size(), 1u);
    EXPECT_EQ(result.suppressed_external[0], GetGigaVoxelLFCChildKey(root, 0));
}

TEST(GigaVoxelLFCResolver, ExternalCoverageFallbackSuppressesExactDescendants) {
    const GigaVoxelLFCNodeKey root {{0, 0, 0}, 2};
    auto root_node = MakeLFCResolveNode(root, true, 0x0F);
    root_node.has_external_coverage = true;
    auto exact = MakeLFCResolveNode({{0, 0, 0}, 0}, false);
    exact.externally_covered = true;
    const std::vector<GigaVoxelLFCResolverNode> nodes {root_node, exact};
    const auto result = ResolveGigaVoxelLFCCoverage(
        nodes, {}, UniformSplitDistances(1000.0f), 0.0f, GigaVoxelLFCView{});
    ASSERT_EQ(result.selected.size(), 1u);
    EXPECT_EQ(result.selected[0], root);
    EXPECT_FALSE(result.unresolved.empty());
    ASSERT_EQ(result.suppressed_external.size(), 1u);
    EXPECT_EQ(result.suppressed_external[0], exact.key);
}

TEST(GigaVoxelLFCTargetPlan, IdealCutDoesNotDependOnReadiness) {
    auto nodes = MakeL1Family();
    for (size_t i = 1; i < nodes.size(); ++i) nodes[i].ready = false;
    const auto target = ResolveGigaVoxelLFCTargetCoverage(
        nodes, {}, UniformSplitDistances(1000.0f), 0.0f, GigaVoxelLFCView{});
    ASSERT_EQ(target.selection.size(), 4u);
    ExpectNoAncestorOverlap(target.selection);
}

TEST(GigaVoxelLFCTargetPlan, PublishedFallbackDoesNotChangeTargetHysteresis) {
    auto nodes = MakeL1Family();
    for (size_t i = 1; i < nodes.size(); ++i) nodes[i].ready = false;
    const auto initial = ResolveGigaVoxelLFCTargetCoverage(
        nodes, {}, UniformSplitDistances(1000.0f), 0.0f, GigaVoxelLFCView{});
    GigaVoxelLFCView view {};
    view.position = {164.0f, 0.0f, 0.0f};
    const auto target = ResolveGigaVoxelLFCTargetCoverage(
        nodes, initial.selection, UniformSplitDistances(100.0f), 10.0f, view);
    ASSERT_EQ(target.selection.size(), 4u);
    const auto published = ResolveGigaVoxelLFCPublishedCoverage(target, nodes, view);
    const GigaVoxelLFCNodeKey root {{0, 0, 0}, 1};
    ASSERT_EQ(published.selected.size(), 1u);
    EXPECT_EQ(published.selected[0], root);
    const auto next_target = ResolveGigaVoxelLFCTargetCoverage(
        nodes, target.selection, UniformSplitDistances(100.0f), 10.0f, view);
    EXPECT_EQ(next_target.selection, target.selection);
}

TEST(GigaVoxelLFCPublishedPlan, EmptyChildrenAndExpandedAncestorsAreDependencies) {
    auto nodes = MakeL1Family();
    const GigaVoxelLFCNodeKey root {{0, 0, 0}, 1};
    const auto empty_child = GetGigaVoxelLFCChildKey(root, 1);
    nodes[2].non_empty = false;
    const auto target = ResolveGigaVoxelLFCTargetCoverage(
        nodes, {}, UniformSplitDistances(1000.0f), 0.0f, GigaVoxelLFCView{});
    const auto published = ResolveGigaVoxelLFCPublishedCoverage(target, nodes, GigaVoxelLFCView{});
    EXPECT_EQ(published.selected.size(), 3u);
    EXPECT_TRUE(published.unresolved.empty());
    EXPECT_EQ(published.dependencies.size(), 5u);
    EXPECT_TRUE(ContainsKey(published.dependencies, root));
    EXPECT_TRUE(ContainsKey(published.dependencies, empty_child));
    ExpectNoAncestorOverlap(published.selected);
}

TEST(GigaVoxelLFCPublishedPlan, ReadyEmptyMeshSatisfiesCoverageWithoutDraw) {
    auto nodes = MakeL1Family();
    const GigaVoxelLFCNodeKey root {{0, 0, 0}, 1};
    const auto empty_mesh_child = GetGigaVoxelLFCChildKey(root, 0);
    nodes[1].drawable = false;
    const auto target = ResolveGigaVoxelLFCTargetCoverage(
        nodes, {}, UniformSplitDistances(1000.0f), 0.0f, GigaVoxelLFCView{});
    const auto published = ResolveGigaVoxelLFCPublishedCoverage(target, nodes, GigaVoxelLFCView{});
    EXPECT_EQ(published.selected.size(), 3u);
    EXPECT_FALSE(ContainsKey(published.selected, empty_mesh_child));
    EXPECT_TRUE(published.unresolved.empty());
    EXPECT_TRUE(ContainsKey(published.dependencies, empty_mesh_child));
}

TEST(GigaVoxelLFCPublishedPlan, OffscreenEmptyChildRemainsACoverageDependency) {
    auto nodes = MakeL1Family();
    nodes[0].child_mask = 0x03;
    nodes.resize(3);
    nodes[2].non_empty = false;
    const GigaVoxelLFCNodeKey root {{0, 0, 0}, 1};
    const auto offscreen_child = GetGigaVoxelLFCChildKey(root, 1);
    GigaVoxelLFCView view {};
    view.enable_frustum = true;
    view.position = {20.0f, 50.0f, -100.0f};
    view.forward = {0.0f, 0.0f, 1.0f};
    view.tan_half_fov_y = 0.05f;
    view.far_plane = 10000.0f;
    const auto target = ResolveGigaVoxelLFCTargetCoverage(
        nodes, {}, UniformSplitDistances(1000.0f), 0.0f, view);
    const auto published = ResolveGigaVoxelLFCPublishedCoverage(target, nodes, view);
    ASSERT_EQ(published.selected.size(), 1u);
    EXPECT_TRUE(published.unresolved.empty());
    EXPECT_TRUE(ContainsKey(published.dependencies, offscreen_child));
}

TEST(GigaVoxelLFCPublishedPlan, SuppressionComesOnlyFromFinalSelection) {
    const GigaVoxelLFCNodeKey root {{0, 0, 0}, 2};
    auto root_node = MakeLFCResolveNode(root, false, 0x03);
    root_node.has_external_coverage = true;
    const auto l1_key = GetGigaVoxelLFCChildKey(root, 0);
    auto l1_node = MakeLFCResolveNode(l1_key, true, 0x03);
    l1_node.has_external_coverage = true;
    auto exact = MakeLFCResolveNode(GetGigaVoxelLFCChildKey(l1_key, 0), false);
    exact.externally_covered = true;
    const std::vector<GigaVoxelLFCResolverNode> nodes {root_node, l1_node, exact};
    const auto target = ResolveGigaVoxelLFCTargetCoverage(
        nodes, {}, UniformSplitDistances(1000.0f), 0.0f, GigaVoxelLFCView{});
    const auto published = ResolveGigaVoxelLFCPublishedCoverage(target, nodes, GigaVoxelLFCView{});
    EXPECT_TRUE(published.selected.empty());
    EXPECT_TRUE(published.suppressed_external.empty());
    EXPECT_TRUE(ContainsKey(published.retained, l1_key));
    EXPECT_FALSE(published.unresolved.empty());
}

TEST(GigaVoxelLFCIncrementalResolver, SplitPublishMergeAndMissingSibling) {
    auto nodes = MakeL1Family();
    for (size_t i = 1; i < nodes.size(); ++i) nodes[i].ready = false;
    GigaVoxelLFCIncrementalResolver incremental;
    GigaVoxelLFCView view {};
    SCOPED_TRACE("initial unresolved children");
    auto output = ExpectIncrementalMatches(
        nodes, incremental, {}, UniformSplitDistances(1000.0f), 0.0f, view);
    auto previous = TargetKeys(nodes, output);

    for (size_t i = 1; i < nodes.size(); ++i) nodes[i].ready = true;
    SCOPED_TRACE("children ready");
    output = ExpectIncrementalMatches(
        nodes, incremental, previous, UniformSplitDistances(1000.0f), 0.0f, view);
    previous = TargetKeys(nodes, output);

    view.position = {200.0f, 0.0f, 0.0f};
    SCOPED_TRACE("merge");
    output = ExpectIncrementalMatches(
        nodes, incremental, previous, UniformSplitDistances(100.0f), 10.0f, view);
    previous = TargetKeys(nodes, output);

    nodes.erase(nodes.begin() + 2);
    SCOPED_TRACE("missing sibling");
    view.position = {};
    output = ExpectIncrementalMatches(
        nodes, incremental, previous, UniformSplitDistances(1000.0f), 0.0f, view);
    previous = TargetKeys(nodes, output);

    nodes[0].child_mask &= ~1u;
    nodes[0].has_external_coverage = true;
    nodes[1].externally_covered = true;
    SCOPED_TRACE("external coverage");
    output = ExpectIncrementalMatches(
        nodes, incremental, previous, UniformSplitDistances(0.0f), 0.0f, view);
    EXPECT_FALSE(output.selected.empty());
}

TEST(GigaVoxelLFCIncrementalResolver, RTPublishesOffscreenRoots) {
    auto nodes = MakeL1Family();
    nodes.push_back(MakeLFCResolveNode({{-8, 0, 0}, 0}, true));
    GigaVoxelLFCIncrementalResolver incremental;
    GigaVoxelLFCView view {};
    view.enable_frustum = true;
    view.position = {-200.0f, 64.0f, 0.0f};
    view.forward = {1.0f, 0.0f, 0.0f};
    view.far_plane = 10000.0f;
    ExpectIncrementalMatches(
        nodes, incremental, {}, UniformSplitDistances(0.0f), 0.0f, view, false);
}

TEST(GigaVoxelLFCIncrementalResolver, TargetCacheTracksViewChangesWithoutInputRefresh) {
    auto nodes = MakeL1Family();
    GigaVoxelLFCIncrementalResolver incremental;
    GigaVoxelLFCView view {};
    view.enable_frustum = true;
    view.position = {0.0f, 64.0f, -200.0f};
    view.forward = {0.0f, 0.0f, 1.0f};
    view.far_plane = 10000.0f;
    const auto split_distances = UniformSplitDistances(1000.0f);
    auto output = ExpectIncrementalMatches(
        nodes, incremental, {}, split_distances, 10.0f, view);
    auto previous = TargetKeys(nodes, output);

    view.forward = {0.0f, 0.0f, -1.0f};
    SCOPED_TRACE("root leaves the frustum");
    output = ExpectIncrementalMatches(
        nodes, incremental, previous, split_distances, 10.0f, view, true, false);
    previous = TargetKeys(nodes, output);

    view.forward = {0.0f, 0.0f, 1.0f};
    SCOPED_TRACE("root enters the frustum");
    output = ExpectIncrementalMatches(
        nodes, incremental, previous, split_distances, 10.0f, view, true, false);
    previous = TargetKeys(nodes, output);

    view.forward = glm::normalize(glm::vec3 {0.1f, 0.0f, 1.0f});
    SCOPED_TRACE("visible root reuses the distance-dependent cut");
    output = ExpectIncrementalMatches(
        nodes, incremental, previous, split_distances, 10.0f, view, true, false);
    previous = TargetKeys(nodes, output);
    EXPECT_EQ(incremental.target_visits, 0u);

    AlwaysOccludedLFCQuery query;
    view.occlusion_query = &query;
    SCOPED_TRACE("occlusion bypasses the cache");
    ExpectIncrementalMatches(
        nodes, incremental, previous, split_distances, 10.0f, view, true, false);
    EXPECT_GT(incremental.target_visits, 0u);
}

TEST(GigaVoxelLFCIncrementalResolver, RTSelectionDoesNotDependOnViewDirection) {
    auto nodes = MakeL1Family();
    GigaVoxelLFCIncrementalResolver incremental;
    incremental.SetNodes(nodes);
    GigaVoxelLFCView view {};
    view.enable_frustum = true;
    view.position = {0.0f, 64.0f, -200.0f};
    view.forward = {0.0f, 0.0f, 1.0f};
    view.far_plane = 10000.0f;
    const auto split_distances = UniformSplitDistances(1000.0f);
    const auto resolve = [&] {
        incremental.Resolve(true, split_distances, 10.0f, view, false);
        return std::pair {incremental.output.target, incremental.output.selected};
    };
    const auto initial = resolve();
    for (const glm::vec3 forward : {glm::vec3 {0.0f, 0.0f, -1.0f},
             glm::vec3 {1.0f, 0.0f, 0.0f}, glm::vec3 {0.0f, 0.0f, 1.0f}}) {
        view.forward = forward;
        SCOPED_TRACE("fixed-position RT rotation");
        EXPECT_EQ(resolve(), initial);
        EXPECT_EQ(incremental.target_visits, 0u);
    }
}

int main(int argc, char ** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
