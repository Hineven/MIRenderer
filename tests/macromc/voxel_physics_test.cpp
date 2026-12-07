/*
 * Created: 2026/12/04
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <gtest/gtest.h>
#include <memory>

#include <glm/glm.hpp>

#include "core/infra.h"
#include "infra_impl/infra.h"
#include "meshing/greedy_mesher.h"
#include "physics/voxel_physics_world.h"
#include "registry/block_def.h"
#include "registry/block_registry.h"
#include "world/chunk_data.h"
#include "world/chunk_coord.h"

using namespace macromc;

namespace {

glm::dvec3 WorldOrigin(const ChunkCoord& coord) {
    const glm::ivec3 origin = ChunkCoordToBlockOrigin(coord);
    return glm::dvec3(origin.x, origin.y, origin.z);
}

// The world coordinates of a block of the chunk, by chunk-local position.
glm::ivec3 WorldBlock(const ChunkCoord& coord, int x, int y, int z) {
    return ChunkCoordToBlockOrigin(coord) + glm::ivec3(x, y, z);
}

// A chunk with a stone floor at y = 0, a stone pillar at x = 3, z = 3 up to
// y = 3, a block of leaves at (6, 1, 3) and a pool of water, two blocks deep,
// over x = 10..12, z = 10..12.
mi::TRef<ChunkData> MakeChunk(const ChunkCoord& coord) {
    auto chunk = mi::Create<ChunkData>(coord);
    for (int z = 0; z < static_cast<int>(kChunkSizeZ); ++z) {
        for (int x = 0; x < static_cast<int>(kChunkSizeX); ++x) {
            chunk->SetBlock(x, 0, z, BuiltinBlocks::kStoneId);
        }
    }
    for (int y = 1; y <= 3; ++y) chunk->SetBlock(3, y, 3, BuiltinBlocks::kStoneId);
    chunk->SetBlock(6, 1, 3, BuiltinBlocks::kOakLeavesId);
    for (int y = 1; y <= 2; ++y) {
        for (int z = 10; z <= 12; ++z) {
            for (int x = 10; x <= 12; ++x) chunk->SetBlock(x, y, z, BuiltinBlocks::kWaterId);
        }
    }
    return chunk;
}

VoxelMeshJobResult MeshChunk(const ChunkCoord& coord, const ChunkData& chunk) {
    const GreedyMesher mesher(GetGlobalBlockRegistry(), GreedyMaskedBlockMode::kCutout);
    const SingleChunkVoxelSource source(chunk, coord);
    VoxelMeshJobResult result;
    result.Init();
    for (uint32_t s = 0; s < kSubChunksPerChunk; ++s) {
        mesher.MeshSubChunk(chunk, coord, static_cast<uint8_t>(s), source, result.subchunk_meshes[s]);
    }
    return result;
}

// A distance is computed in single precision inside Jolt.
constexpr float kDistanceTolerance = 1e-4f;

constexpr BlockClassMask kLiquidOnly = MakeBlockClassMask(BlockClass::kLiquid);
constexpr BlockClassMask kEverything = kSolidBlockClassMask | kLiquidOnly;

class VoxelPhysicsTest : public ::testing::Test {
protected:
    void SetUp() override {
        GetGlobalBlockRegistry().RegisterBuiltinBlocks();
        world_ = VoxelPhysicsWorld::Create();
        ASSERT_TRUE(world_);
    }

    void TearDown() override {
        world_ = nullptr;
    }

    bool Cast(const glm::dvec3& origin, const glm::vec3& direction, float max_distance, BlockClassMask classes,
              VoxelPickHit* hit = nullptr) {
        VoxelPickHit local;
        const bool reached = world_->RayCast(origin, direction, max_distance, classes, local);
        if (hit != nullptr) *hit = local;
        return reached;
    }

    // The floor under (5, *, 5) of the chunk, seen from above: the block on
    // top of the floor, its top face.
    void ExpectFloorTop(const ChunkCoord& coord) {
        VoxelPickHit hit;
        ASSERT_TRUE(Cast(WorldOrigin(coord) + glm::dvec3(5.5, 10.0, 5.5), glm::vec3(0, -1, 0), 20.0f,
                         kSolidBlockClassMask, &hit));
        EXPECT_EQ(hit.block, WorldBlock(coord, 5, 0, 5));
        EXPECT_EQ(hit.normal, glm::ivec3(0, 1, 0));
        EXPECT_EQ(hit.block_class, BlockClass::kOpaque);
        EXPECT_NEAR(hit.distance, 9.0f, kDistanceTolerance);
    }

    mi::TRef<VoxelPhysicsWorld> world_;
};

// A ray from above lands on the floor block and reports the face it came
// through. The reach counts from the ray origin.
TEST_F(VoxelPhysicsTest, DownRayHitsTheFloorTop) {
    const ChunkCoord coord {0, 0, 0};
    world_->SetChunkMesh(coord, MeshChunk(coord, *MakeChunk(coord)));
    EXPECT_EQ(world_->GetChunkCount(), 1u);
    EXPECT_GT(world_->GetBodyCount(), 0u);

    ExpectFloorTop(coord);

    // Too short a reach, or the open sky: nothing.
    EXPECT_FALSE(Cast(WorldOrigin(coord) + glm::dvec3(5.5, 10.0, 5.5), glm::vec3(0, -1, 0), 5.0f,
                      kSolidBlockClassMask));
    EXPECT_FALSE(Cast(WorldOrigin(coord) + glm::dvec3(5.5, 10.0, 5.5), glm::vec3(0, 1, 0), 100.0f,
                      kSolidBlockClassMask));
}

// A side face reports its own normal, and so does the underside of the floor.
TEST_F(VoxelPhysicsTest, SideAndUndersideFacesReportTheirNormal) {
    const ChunkCoord coord {0, 0, 0};
    world_->SetChunkMesh(coord, MeshChunk(coord, *MakeChunk(coord)));

    VoxelPickHit pillar;
    ASSERT_TRUE(Cast(WorldOrigin(coord) + glm::dvec3(0.5, 2.5, 3.5), glm::vec3(1, 0, 0), 10.0f,
                     kSolidBlockClassMask, &pillar));
    EXPECT_EQ(pillar.block, WorldBlock(coord, 3, 2, 3));
    EXPECT_EQ(pillar.normal, glm::ivec3(-1, 0, 0));
    EXPECT_NEAR(pillar.distance, 2.5f, kDistanceTolerance);

    VoxelPickHit underside;
    ASSERT_TRUE(Cast(WorldOrigin(coord) + glm::dvec3(5.5, -2.0, 5.5), glm::vec3(0, 1, 0), 10.0f,
                     kSolidBlockClassMask, &underside));
    EXPECT_EQ(underside.block, WorldBlock(coord, 5, 0, 5));
    EXPECT_EQ(underside.normal, glm::ivec3(0, -1, 0));
    EXPECT_NEAR(underside.distance, 2.0f, kDistanceTolerance);
}

// A face is hit from the side it looks at only: a ray that starts inside the
// pillar leaves it through its far face without a hit.
TEST_F(VoxelPhysicsTest, BackFacesAreIgnored) {
    const ChunkCoord coord {0, 0, 0};
    world_->SetChunkMesh(coord, MeshChunk(coord, *MakeChunk(coord)));
    EXPECT_FALSE(Cast(WorldOrigin(coord) + glm::dvec3(3.5, 2.5, 3.5), glm::vec3(1, 0, 0), 5.0f,
                      kSolidBlockClassMask));
}

// Leaves block movement: the default classes reach them, in their own class.
TEST_F(VoxelPhysicsTest, LeavesAreHitByTheDefaultClasses) {
    const ChunkCoord coord {0, 0, 0};
    world_->SetChunkMesh(coord, MeshChunk(coord, *MakeChunk(coord)));
    VoxelPickHit hit;
    ASSERT_TRUE(Cast(WorldOrigin(coord) + glm::dvec3(6.5, 5.5, 3.5), glm::vec3(0, -1, 0), 10.0f,
                     kSolidBlockClassMask, &hit));
    EXPECT_EQ(hit.block, WorldBlock(coord, 6, 1, 3));
    EXPECT_EQ(hit.normal, glm::ivec3(0, 1, 0));
    EXPECT_EQ(hit.block_class, BlockClass::kMaskedSolid);
    EXPECT_NEAR(hit.distance, 3.5f, kDistanceTolerance);
}

// Glass blocks movement like leaves: the default classes reach it, in the
// masked class.
TEST_F(VoxelPhysicsTest, GlassIsHitByTheDefaultClasses) {
    const ChunkCoord coord {3, 0, -1};
    auto chunk = mi::Create<ChunkData>(coord);
    chunk->SetBlock(5, 4, 5, BuiltinBlocks::kGlassId);
    world_->SetChunkMesh(coord, MeshChunk(coord, *chunk));
    VoxelPickHit hit;
    ASSERT_TRUE(Cast(WorldOrigin(coord) + glm::dvec3(5.5, 10.0, 5.5), glm::vec3(0, -1, 0), 20.0f,
                     kSolidBlockClassMask, &hit));
    EXPECT_EQ(hit.block, WorldBlock(coord, 5, 4, 5));
    EXPECT_EQ(hit.normal, glm::ivec3(0, 1, 0));
    EXPECT_EQ(hit.block_class, BlockClass::kMaskedSolid);
    EXPECT_NEAR(hit.distance, 5.0f, kDistanceTolerance);
}

// Water does not block movement. The default classes pass through the pool
// and land on the floor under it; a query naming the liquid class stops on
// the water surface, and one naming both takes the nearer of the two.
TEST_F(VoxelPhysicsTest, WaterIsReachedOnlyByAQueryThatNamesIt) {
    const ChunkCoord coord {0, 0, 0};
    world_->SetChunkMesh(coord, MeshChunk(coord, *MakeChunk(coord)));
    const glm::dvec3 origin = WorldOrigin(coord) + glm::dvec3(11.5, 6.5, 11.5);
    const glm::vec3 down(0, -1, 0);

    VoxelPickHit floor;
    ASSERT_TRUE(Cast(origin, down, 10.0f, kSolidBlockClassMask, &floor));
    EXPECT_EQ(floor.block, WorldBlock(coord, 11, 0, 11));
    EXPECT_EQ(floor.block_class, BlockClass::kOpaque);
    EXPECT_NEAR(floor.distance, 5.5f, kDistanceTolerance);

    // The top block of the pool is a surface cell: its top lies at 8/9 of the block.
    const float surface_height = GetGlobalBlockRegistry()
        .GetDefinition(BuiltinBlocks::kWaterId)->liquid_surface_height;
    const float distance_to_surface = 6.5f - (2.0f + surface_height);

    VoxelPickHit surface;
    ASSERT_TRUE(Cast(origin, down, 10.0f, kLiquidOnly, &surface));
    EXPECT_EQ(surface.block, WorldBlock(coord, 11, 2, 11));
    EXPECT_EQ(surface.normal, glm::ivec3(0, 1, 0));
    EXPECT_EQ(surface.block_class, BlockClass::kLiquid);
    EXPECT_NEAR(surface.distance, distance_to_surface, kDistanceTolerance);

    VoxelPickHit nearest;
    ASSERT_TRUE(Cast(origin, down, 10.0f, kEverything, &nearest));
    EXPECT_EQ(nearest.block, WorldBlock(coord, 11, 2, 11));
    EXPECT_NEAR(nearest.distance, distance_to_surface, kDistanceTolerance);

    EXPECT_FALSE(Cast(origin, down, 10.0f, 0));
    // Where there is no water, the liquid class has nothing to hit.
    EXPECT_FALSE(Cast(WorldOrigin(coord) + glm::dvec3(5.5, 10.0, 5.5), down, 20.0f, kLiquidOnly));
}

// The block of a hit is right far from the world origin too.
TEST_F(VoxelPhysicsTest, FarChunkCoordinatesStillNameTheRightBlock) {
    const ChunkCoord coord {4687, 7, -2195};
    world_->SetChunkMesh(coord, MeshChunk(coord, *MakeChunk(coord)));
    ExpectFloorTop(coord);
}

// Rays a few millimetres from a block edge stay on their side 250 km from
// the world origin. A single precision Jolt puts both of them on the edge.
TEST_F(VoxelPhysicsTest, RaysNearABlockEdgeKeepTheirSideFarFromTheWorldOrigin) {
    const ChunkCoord coord {7812, 0, 0};
    world_->SetChunkMesh(coord, MeshChunk(coord, *MakeChunk(coord)));
    const double west_edge = 249984.0;  // the chunk's first block column
    const glm::vec3 down(0, -1, 0);

    VoxelPickHit inside;
    ASSERT_TRUE(Cast(glm::dvec3(west_edge + 0.001, 10.0, 0.5), down, 20.0f, kSolidBlockClassMask, &inside));
    EXPECT_EQ(inside.block, WorldBlock(coord, 0, 0, 0));
    // No chunk west of this one: the ray leaves the world.
    EXPECT_FALSE(Cast(glm::dvec3(west_edge - 0.001, 10.0, 0.5), down, 20.0f, kSolidBlockClassMask));
    EXPECT_FALSE(Cast(glm::dvec3(west_edge - 0.005, 10.0, 0.5), down, 20.0f, kSolidBlockClassMask));
}

// A ray exactly over a block edge or corner names one of the blocks that
// share it. A teleport to whole coordinates puts the eye on such a line.
TEST_F(VoxelPhysicsTest, RayOverABlockEdgeStillHits) {
    const ChunkCoord coord {0, 0, 0};
    world_->SetChunkMesh(coord, MeshChunk(coord, *MakeChunk(coord)));
    const glm::vec3 down(0, -1, 0);
    // Subchunk edges, the chunk's own west edge, and a corner of four subchunks.
    const glm::dvec2 lines[] = {glm::dvec2(16.0, 5.5), glm::dvec2(5.5, 16.0), glm::dvec2(0.0, 5.5),
                                glm::dvec2(32.0, 5.5), glm::dvec2(16.0, 16.0)};
    for (const glm::dvec2& line : lines) {
        VoxelPickHit hit;
        ASSERT_TRUE(Cast(glm::dvec3(line.x, 10.0, line.y), down, 20.0f, kSolidBlockClassMask, &hit))
            << "over (" << line.x << ", " << line.y << ")";
        EXPECT_EQ(hit.normal, glm::ivec3(0, 1, 0));
        EXPECT_LE(std::abs(hit.block.x + 0.5 - line.x), 0.5 + 1e-9);
        EXPECT_LE(std::abs(hit.block.z + 0.5 - line.y), 0.5 + 1e-9);
        EXPECT_EQ(hit.block.y, 0);
    }
}

// Bodies wait for the broad phase optimization; a pass that optimizes
// nothing leaves the geometry as it is.
TEST_F(VoxelPhysicsTest, MaintainKeepsTheHits) {
    const ChunkCoord coord {0, 0, 0};
    world_->SetChunkMesh(coord, MeshChunk(coord, *MakeChunk(coord)));
    EXPECT_EQ(world_->GetUnoptimizedBodyCount(), world_->GetBodyCount());
    world_->Maintain();
    EXPECT_EQ(world_->GetUnoptimizedBodyCount(), world_->GetBodyCount());
    ExpectFloorTop(coord);
}

TEST_F(VoxelPhysicsTest, RemovedChunkIsNotHit) {
    const ChunkCoord coord {0, 0, 0};
    world_->SetChunkMesh(coord, MeshChunk(coord, *MakeChunk(coord)));
    world_->RemoveChunk(coord);
    EXPECT_EQ(world_->GetChunkCount(), 0u);
    EXPECT_EQ(world_->GetBodyCount(), 0u);
    EXPECT_FALSE(Cast(WorldOrigin(coord) + glm::dvec3(5.5, 10.0, 5.5), glm::vec3(0, -1, 0), 20.0f,
                      kSolidBlockClassMask));
    // Removing a chunk the world does not hold is harmless.
    world_->RemoveChunk(coord);
}

// A new mesh of a chunk replaces the old geometry: with a floor block gone,
// a ray through that block reaches nothing, and its neighbour is still hit.
TEST_F(VoxelPhysicsTest, NewMeshReplacesTheOldBodies) {
    const ChunkCoord coord {0, 0, 0};
    auto chunk = MakeChunk(coord);
    world_->SetChunkMesh(coord, MeshChunk(coord, *chunk));
    const uint32_t bodies_before = world_->GetBodyCount();

    chunk->SetBlock(5, 0, 5, kAirBlockId);
    world_->SetChunkMesh(coord, MeshChunk(coord, *chunk));
    EXPECT_EQ(world_->GetChunkCount(), 1u);
    // Bodies are one per subchunk and class; one floor block less leaves
    // every body in place.
    EXPECT_EQ(world_->GetBodyCount(), bodies_before);
    EXPECT_FALSE(Cast(WorldOrigin(coord) + glm::dvec3(5.5, 10.0, 5.5), glm::vec3(0, -1, 0), 20.0f,
                      kSolidBlockClassMask));
    VoxelPickHit neighbour;
    ASSERT_TRUE(Cast(WorldOrigin(coord) + glm::dvec3(6.5, 10.0, 5.5), glm::vec3(0, -1, 0), 20.0f,
                     kSolidBlockClassMask, &neighbour));
    EXPECT_EQ(neighbour.block, WorldBlock(coord, 6, 0, 5));
}

// Jolt registers process-wide: a world created after another one was
// destroyed works the same.
TEST(VoxelPhysicsWorldLifecycle, WorldsCanFollowEachOther) {
    GetGlobalBlockRegistry().RegisterBuiltinBlocks();
    for (int round = 0; round < 2; ++round) {
        auto world = VoxelPhysicsWorld::Create();
        ASSERT_TRUE(world);
        const ChunkCoord coord {0, 0, 0};
        world->SetChunkMesh(coord, MeshChunk(coord, *MakeChunk(coord)));
        VoxelPickHit hit;
        EXPECT_TRUE(world->RayCast(glm::dvec3(5.5, 10.0, 5.5), glm::vec3(0, -1, 0), 20.0f, kSolidBlockClassMask,
                                   hit)) << "round " << round;
        EXPECT_EQ(hit.block, glm::ivec3(5, 0, 5));
    }
}

} // namespace

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    mi::TransferInfra(std::make_unique<mi::MyInfra>(true));
    mi::GetInfra().Init();
    const int result = RUN_ALL_TESTS();
    mi::GetInfra().Shutdown();
    return result;
}
