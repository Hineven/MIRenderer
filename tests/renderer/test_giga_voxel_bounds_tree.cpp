/*
 * Created: 2026/12/03
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <gtest/gtest.h>

#include <random>
#include <unordered_map>
#include <unordered_set>

#include <renderer/mi_giga_voxel_lod.h>

using namespace mi;

namespace {

bool SameBounds(const AABB & a, const AABB & b) {
    return a.min == b.min && a.max == b.max;
}

AABB BruteForceBounds(const std::unordered_map<GigaVoxelLFCNodeKey, uint32_t, GigaVoxelLFCNodeKeyHash> & members) {
    AABB bounds = AABB::Empty();
    for (const auto & [key, count] : members) {
        if (count != 0) bounds.Encapsulate(GetGigaVoxelLFCNodeLocalAABB(key));
    }
    return bounds;
}

GigaVoxelLFCNodeKey Ancestor(GigaVoxelLFCNodeKey key, uint8_t level) {
    while (key.level < level) key = GetGigaVoxelLFCParentKey(key);
    return key;
}

}

TEST(GigaVoxelLFCBoundsTree, EmptyTreeHasNoBounds) {
    GigaVoxelLFCBoundsTree tree;
    EXPECT_FALSE(tree.GetBounds().IsValid());
    EXPECT_EQ(tree.GetMemberCount(), 0u);
}

TEST(GigaVoxelLFCBoundsTree, RemoveShrinksToTheRemainingMembers) {
    GigaVoxelLFCBoundsTree tree;
    const GigaVoxelLFCNodeKey near_a {{10, 4, 10}, 0};
    const GigaVoxelLFCNodeKey near_b {{11, 4, 11}, 0};
    const GigaVoxelLFCNodeKey far {{-300, 2, 700}, 0};
    tree.Insert(near_a);
    tree.Insert(near_b);
    tree.Insert(far);
    AABB expected = AABB::Empty();
    expected.Encapsulate(GetGigaVoxelLFCNodeLocalAABB(near_a));
    expected.Encapsulate(GetGigaVoxelLFCNodeLocalAABB(near_b));
    expected.Encapsulate(GetGigaVoxelLFCNodeLocalAABB(far));
    EXPECT_TRUE(SameBounds(tree.GetBounds(), expected));

    tree.Remove(far);
    expected = AABB::Empty();
    expected.Encapsulate(GetGigaVoxelLFCNodeLocalAABB(near_a));
    expected.Encapsulate(GetGigaVoxelLFCNodeLocalAABB(near_b));
    EXPECT_TRUE(SameBounds(tree.GetBounds(), expected));

    tree.Remove(near_a);
    EXPECT_TRUE(SameBounds(tree.GetBounds(), GetGigaVoxelLFCNodeLocalAABB(near_b)));
    tree.Remove(near_b);
    EXPECT_FALSE(tree.GetBounds().IsValid());
    EXPECT_EQ(tree.GetMemberCount(), 0u);
}

TEST(GigaVoxelLFCBoundsTree, TwoMembersOfOneKeyLeaveOneAfterTheOther) {
    GigaVoxelLFCBoundsTree tree;
    // An exact chunk and an L0 node share a key.
    const GigaVoxelLFCNodeKey key {{5, 3, 5}, 0};
    tree.Insert(key);
    tree.Insert(key);
    tree.Remove(key);
    EXPECT_EQ(tree.GetMemberCount(), 1u);
    EXPECT_TRUE(SameBounds(tree.GetBounds(), GetGigaVoxelLFCNodeLocalAABB(key)));
    tree.Remove(key);
    EXPECT_FALSE(tree.GetBounds().IsValid());
}

TEST(GigaVoxelLFCBoundsTree, MemberOfACoarseLevelKeepsItsOwnBounds) {
    GigaVoxelLFCBoundsTree tree;
    // Level-7 keys are multiples of 128 chunks in X and Z.
    const GigaVoxelLFCNodeKey coarse {{-128, 0, 128}, 7};
    const GigaVoxelLFCNodeKey leaf = GetGigaVoxelLFCChildKey(GetGigaVoxelLFCChildKey(coarse, 0), 1);
    const auto leaf_bounds = GetGigaVoxelLFCNodeLocalAABB(leaf);
    const auto coarse_bounds = GetGigaVoxelLFCNodeLocalAABB(coarse);
    ASSERT_LT(leaf.level, coarse.level);

    // A member below a coarse member adds nothing once the coarse one is in.
    tree.Insert(leaf);
    EXPECT_TRUE(SameBounds(tree.GetBounds(), leaf_bounds));
    tree.Insert(coarse);
    EXPECT_TRUE(SameBounds(tree.GetBounds(), coarse_bounds));
    tree.Remove(leaf);
    EXPECT_TRUE(SameBounds(tree.GetBounds(), coarse_bounds));
    EXPECT_EQ(tree.GetMemberCount(), 1u);

    // The order of the removals does not matter.
    tree.Insert(leaf);
    tree.Remove(coarse);
    EXPECT_TRUE(SameBounds(tree.GetBounds(), leaf_bounds));
    tree.Remove(leaf);
    EXPECT_FALSE(tree.GetBounds().IsValid());
}

TEST(GigaVoxelLFCBoundsTree, RootsSpanSeveralTopLevelTiles) {
    GigaVoxelLFCBoundsTree tree;
    // Negative and positive coordinates round to different level-12 tiles.
    const GigaVoxelLFCNodeKey west {{-4096, 0, 0}, 11};
    const GigaVoxelLFCNodeKey east {{4096, 0, 0}, 11};
    ASSERT_NE(Ancestor(west, kGigaVoxelLFCMaxLevel), Ancestor(east, kGigaVoxelLFCMaxLevel));
    tree.Insert(west);
    tree.Insert(east);
    AABB expected = AABB::Empty();
    expected.Encapsulate(GetGigaVoxelLFCNodeLocalAABB(west));
    expected.Encapsulate(GetGigaVoxelLFCNodeLocalAABB(east));
    EXPECT_TRUE(SameBounds(tree.GetBounds(), expected));

    tree.Remove(west);
    EXPECT_TRUE(SameBounds(tree.GetBounds(), GetGigaVoxelLFCNodeLocalAABB(east)));

    // A top-level member is its own root.
    const auto root = Ancestor(west, kGigaVoxelLFCMaxLevel);
    tree.Insert(root);
    expected = AABB::Empty();
    expected.Encapsulate(GetGigaVoxelLFCNodeLocalAABB(root));
    expected.Encapsulate(GetGigaVoxelLFCNodeLocalAABB(east));
    EXPECT_TRUE(SameBounds(tree.GetBounds(), expected));
    tree.Remove(root);
    tree.Remove(east);
    EXPECT_FALSE(tree.GetBounds().IsValid());
}

TEST(GigaVoxelLFCBoundsTree, ClearDropsEveryMember) {
    GigaVoxelLFCBoundsTree tree;
    tree.Insert({{3, 0, 3}, 0});
    tree.Insert({{900, 0, -700}, 4});
    tree.Clear();
    EXPECT_FALSE(tree.GetBounds().IsValid());
    EXPECT_EQ(tree.GetMemberCount(), 0u);
    tree.Insert({{3, 0, 3}, 0});
    EXPECT_TRUE(tree.GetBounds().IsValid());
}

TEST(GigaVoxelLFCBoundsTree, MatchesBruteForceOverRandomOperations) {
    GigaVoxelLFCBoundsTree tree;
    std::unordered_map<GigaVoxelLFCNodeKey, uint32_t, GigaVoxelLFCNodeKeyHash> members;
    std::mt19937 rng(20261203);
    // A compact cluster with a sparse far tail, at mixed levels.
    const auto pick = [&]() {
        const GigaVoxelLFCNodeKey leaf {{static_cast<int32_t>(rng() % 96) - 48,
                                         static_cast<int32_t>(rng() % 8),
                                         static_cast<int32_t>(rng() % 96) - 48}, 0};
        const uint8_t level = rng() % 100 < 15 ? static_cast<uint8_t>(rng() % 8) : 0;
        return Ancestor(leaf, level);
    };
    for (uint32_t step = 0; step < 20000; ++step) {
        const auto key = pick();
        const uint32_t count = members[key];
        if (count == 0 || rng() % 100 < 45) {
            tree.Insert(key);
            members[key] = count + 1;
        } else {
            tree.Remove(key);
            members[key] = count - 1;
        }
        ASSERT_TRUE(SameBounds(tree.GetBounds(), BruteForceBounds(members)))
            << "step " << step << " key (" << key.base_leaf_coord.x << "," << key.base_leaf_coord.y
            << "," << key.base_leaf_coord.z << ") level " << int(key.level);
        uint32_t total = 0;
        for (const auto & [member_key, member_count] : members) total += member_count;
        ASSERT_EQ(tree.GetMemberCount(), total) << "step " << step;
    }
}
