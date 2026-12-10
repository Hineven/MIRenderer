/*
 * Created: 2026/12/01
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <gtest/gtest.h>

#include <unordered_map>

#include <renderer/mi_giga_voxel_coverage.h>

using namespace mi;

namespace {

class CoverageAdapter final : public GigaVoxelLFCCoverageAdapter {
public:
    GigaVoxelLFCCoverageInput GetCoverageInput(
        GigaVoxelLFCNodeKey key, bool rt, const void *, bool) const override {
        ++input_reads[rt][key];
        const auto it = inputs.find(key);
        auto result = it == inputs.end() ? GigaVoxelLFCCoverageInput {} : it->second;
        result.distance_to_view = distance;
        return result;
    }

    void SetCoverageRequest(
        GigaVoxelLFCNodeKey key, bool rt, bool needed, float, const void *, bool) override {
        requested[rt][key] = needed;
        if (needed) ++request_visits[rt][key];
    }

    void OnCoverageCutChanged(GigaVoxelLFCNodeKey key, bool rt, bool cut) override {
        cut_changes[rt][key] = cut;
    }

    bool IsCoverageOccluded(GigaVoxelLFCNodeKey key, bool rt) const override {
        ++occlusion_queries[rt][key];
        return occlude_all;
    }

    std::unordered_map<GigaVoxelLFCNodeKey, GigaVoxelLFCCoverageInput, GigaVoxelLFCNodeKeyHash> inputs;
    std::unordered_map<GigaVoxelLFCNodeKey, bool, GigaVoxelLFCNodeKeyHash> requested[2];
    std::unordered_map<GigaVoxelLFCNodeKey, uint32_t, GigaVoxelLFCNodeKeyHash> request_visits[2];
    mutable std::unordered_map<GigaVoxelLFCNodeKey, uint32_t, GigaVoxelLFCNodeKeyHash> input_reads[2];
    std::unordered_map<GigaVoxelLFCNodeKey, bool, GigaVoxelLFCNodeKeyHash> cut_changes[2];
    mutable std::unordered_map<GigaVoxelLFCNodeKey, uint32_t, GigaVoxelLFCNodeKeyHash> occlusion_queries[2];
    float distance = 0.0f;
    bool occlude_all = false;
};

struct CoverageFixture {
    CoverageFixture() {
        distances.fill(0.0f);
    }

    void Tick(uint32_t budget = 5000, float hysteresis = 0.0f) {
        coverage.Update(roots, distances, hysteresis, budget, 2, false, adapter);
    }

    GigaVoxelLFCCoverage coverage;
    CoverageAdapter adapter;
    std::array<float, kGigaVoxelLFCMaxLevel + 1> distances {};
    std::vector<GigaVoxelLFCNodeKey> roots;
};

GigaVoxelLFCCoverageInput & NodeInput(CoverageAdapter & adapter, GigaVoxelLFCNodeKey key) {
    auto & input = adapter.inputs[key];
    input.registered = true;
    input.ready = true;
    input.drawable = true;
    return input;
}

} // namespace

TEST(GigaVoxelLFCCoverage, OrdinarySplitWaitsForChildren) {
    CoverageFixture fixture;
    const GigaVoxelLFCNodeKey root {{0, 0, 0}, 3};
    const auto child = GetGigaVoxelLFCChildKey(root, 0);
    fixture.roots = {root};
    fixture.distances[3] = 100.0f;
    fixture.distances[2] = 0.0f;
    auto & root_input = NodeInput(fixture.adapter, root);
    root_input.child_mask = 1;
    auto & child_input = NodeInput(fixture.adapter, child);
    child_input.ready = false;

    fixture.Tick();
    EXPECT_TRUE(fixture.coverage.IsCut(root));
    EXPECT_TRUE(fixture.adapter.requested[0][child]);

    child_input.ready = true;
    fixture.Tick();
    EXPECT_EQ(fixture.coverage.GetState(root), GigaVoxelLFCCoverageState::kRefined);
    EXPECT_TRUE(fixture.coverage.IsCut(child));
}

TEST(GigaVoxelLFCCoverage, LargeErrorPublishesIncompleteChildren) {
    CoverageFixture fixture;
    const GigaVoxelLFCNodeKey root {{0, 0, 0}, 5};
    const auto child = GetGigaVoxelLFCChildKey(root, 0);
    fixture.roots = {root};
    fixture.distances.fill(1000.0f);
    auto & root_input = NodeInput(fixture.adapter, root);
    root_input.child_mask = 1;
    auto & child_input = NodeInput(fixture.adapter, child);
    child_input.ready = false;
    child_input.drawable = false;

    fixture.Tick();
    EXPECT_EQ(fixture.coverage.GetState(root), GigaVoxelLFCCoverageState::kRefined);
    EXPECT_TRUE(fixture.coverage.IsCut(child));
    EXPECT_EQ(fixture.coverage.GetFrameStats().forced_split_transactions, 1u);
    EXPECT_TRUE(fixture.adapter.requested[0][child]);
}

TEST(GigaVoxelLFCCoverage, UnreadyMergeCandidateDoesNotRequestParent) {
    CoverageFixture fixture;
    const GigaVoxelLFCNodeKey root {{0, 0, 0}, 1};
    const auto child = GetGigaVoxelLFCChildKey(root, 0);
    fixture.roots = {root};
    fixture.distances[1] = 100.0f;
    auto & root_input = NodeInput(fixture.adapter, root);
    root_input.child_mask = 1;
    NodeInput(fixture.adapter, child);
    fixture.Tick();
    ASSERT_EQ(fixture.coverage.GetState(root), GigaVoxelLFCCoverageState::kRefined);
    ASSERT_TRUE(fixture.coverage.IsCut(child));

    root_input.ready = false;
    fixture.adapter.distance = 1000.0f;
    const uint32_t parent_requests = fixture.adapter.request_visits[0][root];
    fixture.Tick();
    EXPECT_TRUE(fixture.coverage.IsCut(child));
    EXPECT_EQ(fixture.coverage.GetFrameStats().merge_candidates, 1u);
    EXPECT_EQ(fixture.coverage.GetFrameStats().merge_transactions, 0u);
    EXPECT_EQ(fixture.adapter.request_visits[0][root], parent_requests);
    EXPECT_FALSE(fixture.adapter.requested[0][root]);
}

TEST(GigaVoxelLFCCoverage, RingVisitsEveryCutWithoutStarvation) {
    CoverageFixture fixture;
    for (int32_t x = 0; x < 8; ++x) {
        const GigaVoxelLFCNodeKey root {{x, 0, 0}, 0};
        fixture.roots.push_back(root);
        NodeInput(fixture.adapter, root);
    }
    for (uint32_t frame = 0; frame < 8; ++frame) {
        fixture.Tick(1);
        EXPECT_EQ(fixture.coverage.GetFrameStats().cut_visits, 1u);
    }
    for (const auto root : fixture.roots) {
        EXPECT_EQ(fixture.adapter.request_visits[0][root], 2u);
    }
}

TEST(GigaVoxelLFCCoverage, LargeErrorMergesThroughUnreadyParent) {
    CoverageFixture fixture;
    const GigaVoxelLFCNodeKey root {{0, 0, 0}, 4};
    fixture.roots = {root};
    fixture.distances.fill(1000.0f);
    auto key = root;
    while (key.level > 0) {
        auto & input = NodeInput(fixture.adapter, key);
        input.child_mask = 1;
        key = GetGigaVoxelLFCChildKey(key, 0);
        NodeInput(fixture.adapter, key);
    }
    for (uint32_t frame = 0; frame < 4; ++frame) fixture.Tick();
    ASSERT_TRUE(fixture.coverage.IsCut(key));
    ASSERT_EQ(key.level, 0);

    for (auto & [node_key, input] : fixture.adapter.inputs) {
        if (node_key.level != 0) input.ready = false;
    }
    fixture.adapter.distance = 1000000.0f;
    fixture.Tick();
    EXPECT_EQ(fixture.coverage.GetFrameStats().forced_merge_transactions, 1u);
    const auto parent = GetGigaVoxelLFCParentKey(key);
    EXPECT_TRUE(fixture.coverage.IsCut(parent));
    EXPECT_TRUE(fixture.adapter.requested[0][parent]);
}

TEST(GigaVoxelLFCCoverage, SmallCutIsVisitedOnlyOncePerFrame) {
    CoverageFixture fixture;
    const GigaVoxelLFCNodeKey root {{0, 0, 0}, 0};
    fixture.roots = {root};
    NodeInput(fixture.adapter, root);
    fixture.Tick();
    EXPECT_EQ(fixture.coverage.GetFrameStats().cut_visits, 1u);
    fixture.Tick();
    EXPECT_EQ(fixture.coverage.GetFrameStats().cut_visits, 1u);
}

TEST(GigaVoxelLFCCoverage, RefinedNodeIsNotScheduled) {
    CoverageFixture fixture;
    const GigaVoxelLFCNodeKey root {{0, 0, 0}, 1};
    const auto child = GetGigaVoxelLFCChildKey(root, 0);
    fixture.roots = {root};
    fixture.distances[1] = 100.0f;
    auto & root_input = NodeInput(fixture.adapter, root);
    root_input.child_mask = 1;
    NodeInput(fixture.adapter, child);
    fixture.Tick();
    ASSERT_EQ(fixture.coverage.GetState(root), GigaVoxelLFCCoverageState::kRefined);
    const uint32_t parent_requests = fixture.adapter.request_visits[0][root];
    fixture.Tick();
    fixture.Tick();
    EXPECT_EQ(fixture.adapter.request_visits[0][root], parent_requests);
    EXPECT_EQ(fixture.coverage.GetState(root), GigaVoxelLFCCoverageState::kRefined);
}

TEST(GigaVoxelLFCCoverage, UnregisteredCutWithExactCoverageRefinesIntoRequestedChildren) {
    CoverageFixture fixture;
    const GigaVoxelLFCNodeKey root {{0, 0, 0}, 6};
    fixture.roots = {root};
    fixture.distances.fill(1000.0f);
    auto & root_input = NodeInput(fixture.adapter, root);
    root_input.child_mask = 1;
    // A forced split publishes the child as an unregistered hole. Exact chunks
    // are loaded under its first grandchild all the way down to a leaf.
    std::vector<GigaVoxelLFCNodeKey> column;
    auto key = GetGigaVoxelLFCChildKey(root, 0);
    for (; key.level > 0; key = GetGigaVoxelLFCChildKey(key, 0)) {
        fixture.adapter.inputs[key].has_external_coverage = true;
        column.push_back(key);
    }
    const auto leaf = key;
    fixture.adapter.inputs[leaf].has_external_coverage = true;
    fixture.adapter.inputs[leaf].externally_covered = true;

    for (uint32_t frame = 0; frame < 8; ++frame) fixture.Tick();
    // Levels beyond the forced LOD gap refine into requested holes. The level
    // at the gap boundary requests its children and waits like an ordinary split.
    const std::array<uint32_t, 4> cut_children_by_level {7, 7, 8, 0};
    for (size_t i = 0; i < 4; ++i) {
        const auto node = column[i];
        uint32_t cut_children = 0;
        uint32_t requested_children = 0;
        ForEachGigaVoxelLFCChild(node.level, [&](uint32_t index) {
            const auto child_key = GetGigaVoxelLFCChildKey(node, index);
            cut_children += fixture.coverage.IsCut(child_key);
            requested_children += fixture.adapter.requested[0][child_key];
        });
        EXPECT_EQ(cut_children, cut_children_by_level[i]) << int(node.level);
        EXPECT_EQ(requested_children, i < 2 ? 7u : 8u) << int(node.level);
        EXPECT_EQ(fixture.coverage.GetState(node), i < 3 ? GigaVoxelLFCCoverageState::kRefined
                                                         : GigaVoxelLFCCoverageState::kCut)
            << int(node.level);
    }
    EXPECT_EQ(fixture.coverage.GetCutSize(), 22u);
    EXPECT_EQ(fixture.coverage.GetState(column.back()), GigaVoxelLFCCoverageState::kInactive);

    // Streaming publishes one level per step and the descent follows it.
    for (size_t i = 3; i < column.size(); ++i) {
        ForEachGigaVoxelLFCChild(column[i].level, [&](uint32_t index) {
            auto & input = NodeInput(fixture.adapter, GetGigaVoxelLFCChildKey(column[i], index));
            input.child_mask = index == 0 ? 0xff : 0;
            input.has_external_coverage = index == 0;
            input.externally_covered = column[i].level == 1 && index == 0;
        });
        fixture.Tick();
        EXPECT_EQ(fixture.coverage.GetState(column[i]), GigaVoxelLFCCoverageState::kRefined)
            << int(column[i].level);
    }
    EXPECT_TRUE(fixture.coverage.IsCut(leaf));
    EXPECT_EQ(fixture.coverage.GetCutSize(), 36u);
}

TEST(GigaVoxelLFCCoverage, CutWithoutRequiredChildrenNeverRefines) {
    CoverageFixture fixture;
    const GigaVoxelLFCNodeKey root {{0, 0, 0}, 3};
    fixture.roots = {root};
    fixture.distances.fill(1000.0f);
    auto & root_input = NodeInput(fixture.adapter, root);
    root_input.child_mask = 0;
    // Exact chunks exist under a node whose reduce produced no child.
    root_input.has_external_coverage = true;

    for (uint32_t frame = 0; frame < 4; ++frame) fixture.Tick();
    EXPECT_TRUE(fixture.coverage.IsCut(root));
    EXPECT_EQ(fixture.coverage.GetCutSize(), 1u);
    EXPECT_EQ(fixture.coverage.GetFrameStats().split_transactions, 0u);
}

TEST(GigaVoxelLFCCoverage, OcclusionStopsRefinementUnlessExactCoverageLiesBelow) {
    CoverageFixture fixture;
    const GigaVoxelLFCNodeKey root {{0, 0, 0}, 1};
    const auto child = GetGigaVoxelLFCChildKey(root, 0);
    fixture.roots = {root};
    fixture.distances[1] = 100.0f;
    fixture.adapter.distance = 50.0f;
    auto & root_input = NodeInput(fixture.adapter, root);
    root_input.child_mask = 1;
    NodeInput(fixture.adapter, child);

    // A node the depth bounds hide stays cut and asks for nothing below.
    fixture.adapter.occlude_all = true;
    fixture.Tick();
    EXPECT_EQ(fixture.coverage.GetState(root), GigaVoxelLFCCoverageState::kCut);
    EXPECT_FALSE(fixture.adapter.requested[0][child]);
    EXPECT_EQ(fixture.adapter.occlusion_queries[0][root], 1u);

    // Exact chunks below the node refine it without consulting the bounds.
    root_input.has_external_coverage = true;
    fixture.Tick();
    EXPECT_EQ(fixture.coverage.GetState(root), GigaVoxelLFCCoverageState::kRefined);
    EXPECT_TRUE(fixture.coverage.IsCut(child));
    EXPECT_EQ(fixture.adapter.occlusion_queries[0][root], 1u);
}

TEST(GigaVoxelLFCCoverage, HysteresisKeepsTheCurrentLevelAroundTheThreshold) {
    CoverageFixture fixture;
    const GigaVoxelLFCNodeKey root {{0, 0, 0}, 1};
    const auto child = GetGigaVoxelLFCChildKey(root, 0);
    fixture.roots = {root};
    fixture.distances[1] = 100.0f;
    auto & root_input = NodeInput(fixture.adapter, root);
    root_input.child_mask = 1;
    NodeInput(fixture.adapter, child);

    // A cut node splits only inside the threshold minus the hysteresis.
    fixture.adapter.distance = 90.0f;
    fixture.Tick(5000, 10.0f);
    EXPECT_EQ(fixture.coverage.GetState(root), GigaVoxelLFCCoverageState::kCut);
    fixture.adapter.distance = 89.0f;
    fixture.Tick(5000, 10.0f);
    ASSERT_EQ(fixture.coverage.GetState(root), GigaVoxelLFCCoverageState::kRefined);

    // A refined node stays refined until the threshold plus the hysteresis.
    for (const float distance : {95.0f, 109.0f}) {
        fixture.adapter.distance = distance;
        fixture.Tick(5000, 10.0f);
        EXPECT_EQ(fixture.coverage.GetState(root), GigaVoxelLFCCoverageState::kRefined) << distance;
    }
    fixture.adapter.distance = 110.0f;
    fixture.Tick(5000, 10.0f);
    EXPECT_EQ(fixture.coverage.GetState(root), GigaVoxelLFCCoverageState::kCut);
    EXPECT_FALSE(fixture.coverage.IsCut(child));
    EXPECT_EQ(fixture.coverage.GetFrameStats().merge_transactions, 1u);
}

TEST(GigaVoxelLFCCoverage, IndependentInstancesKeepIndependentCuts) {
    // The generic coverage type does not impose an application-wide cut. Two
    // instances may apply different thresholds to the same adapter state.
    CoverageAdapter adapter;
    std::array<float, kGigaVoxelLFCMaxLevel + 1> fine_distances {};
    std::array<float, kGigaVoxelLFCMaxLevel + 1> coarse_distances {};
    fine_distances.fill(100.0f);
    GigaVoxelLFCCoverage fine, coarse;
    const GigaVoxelLFCNodeKey root {{0, 0, 0}, 1};
    const std::vector<GigaVoxelLFCNodeKey> roots {root};
    const auto child = GetGigaVoxelLFCChildKey(root, 0);
    NodeInput(adapter, root).child_mask = 1;
    NodeInput(adapter, child);

    fine.Update(roots, fine_distances, 0.0f, 5000, 2, false, adapter);
    coarse.Update(roots, coarse_distances, 0.0f, 5000, 2, true, adapter);
    EXPECT_EQ(fine.GetState(root), GigaVoxelLFCCoverageState::kRefined);
    EXPECT_TRUE(fine.IsCut(child));
    EXPECT_EQ(coarse.GetState(root), GigaVoxelLFCCoverageState::kCut);
    EXPECT_EQ(coarse.GetCutSize(), 1u);
    EXPECT_TRUE(adapter.requested[0][child]);
    EXPECT_FALSE(adapter.requested[0][root]);
    EXPECT_TRUE(adapter.requested[1][root]);
    EXPECT_FALSE(adapter.requested[1][child]);
}
