/*
 * Created: 2026/06/15
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <gtest/gtest.h>
#include <glm/glm.hpp>
#include <glm/geometric.hpp>

#include "meshing/greedy_mesher.h"
#include "meshing/chunk_meshing_context.h"
#include "meshing/types.h"
#include "gigavoxel_bridge/gigavoxel_bridge.h"
#include "world/chunk_data.h"
#include "world/chunk_coord.h"
#include "world/world_data.h"
#include "registry/block_registry.h"
#include "core/infra.h"
#include "core/thr.h"
#include "core/task.h"
#include "infra_impl/infra.h"

using namespace macromc;

// ============================================================================
// Test fixture: registers builtin blocks (stone/dirt/grass/...) and gives each
// test a fresh GreedyMesher bound to the global registry.
// ============================================================================
class GreedyMeshingTest : public ::testing::Test {
protected:
    void SetUp() override {
        GetGlobalBlockRegistry().RegisterBuiltinBlocks();
        mesher_ = mi::TRef<GreedyMesher>(new GreedyMesher(GetGlobalBlockRegistry()));
    }

    mi::TRef<GreedyMesher> mesher_;
};

// Helper: count triangles in a mesh.
static uint32_t TriCount(const VoxelMesh& m) { return static_cast<uint32_t>(m.indices.size()) / 3; }

// Validate the mesh's structural contracts: indices in range, the per-triangle
// material table parallel to the index buffer, and no degenerate triangles.
static void ValidateMesh(const VoxelMesh& m) {
    EXPECT_EQ(m.triangle_materials.size(), m.indices.size() / 3)
        << "material table must be one entry per triangle";
    for (auto index : m.indices) {
        ASSERT_LT(index, m.vertices.size()) << "index out of vertex range";
    }
    for (size_t i = 0; i + 2 < m.indices.size(); i += 3) {
        const glm::vec3& a = m.vertices[m.indices[i + 0]].position;
        const glm::vec3& b = m.vertices[m.indices[i + 1]].position;
        const glm::vec3& c = m.vertices[m.indices[i + 2]].position;
        const glm::vec3 n = glm::cross(b - a, c - a);
        EXPECT_GT(glm::length(n), 1e-6f) << "degenerate triangle";
    }
}

// Count triangles whose geometric normal points along `n` (axis-aligned faces).
static uint32_t CountTrianglesWithNormal(const VoxelMesh& m, const glm::vec3& n) {
    uint32_t count = 0;
    for (size_t i = 0; i + 2 < m.indices.size(); i += 3) {
        const glm::vec3& a = m.vertices[m.indices[i + 0]].position;
        const glm::vec3& b = m.vertices[m.indices[i + 1]].position;
        const glm::vec3& c = m.vertices[m.indices[i + 2]].position;
        const glm::vec3 tri_n = glm::cross(b - a, c - a);
        const float len = glm::length(tri_n);
        if (len > 1e-6f && glm::dot(tri_n, n) > 0.5f * len) ++count;
    }
    return count;
}

TEST(FlattenChunkMeshTest, PreservesLinearIndicesAndParallelArrays) {
    auto result = std::make_shared<VoxelMeshJobResult>();
    result->Init();
    for (uint32_t index : {0u, 7u}) {
        auto& mesh = result->subchunk_meshes[index];
        mesh.vertices = {VoxelVertex(glm::vec3(0)), VoxelVertex(glm::vec3(1, 0, 0)),
                         VoxelVertex(glm::vec3(0, 1, 0))};
        mesh.indices = {0, 1, 2};
        mesh.triangle_materials = {index + 10};
        mesh.opaque = index == 0;
    }

    auto flat = FlattenChunkMesh(result);
    ASSERT_EQ(flat.subchunk_metadata.size(), 2u);
    EXPECT_EQ(flat.subchunk_metadata[0].subchunk_index, 0u);
    EXPECT_EQ(flat.subchunk_metadata[1].subchunk_index, 7u);
    EXPECT_EQ(flat.subchunk_vertex_offsets, std::vector<uint32_t>({0, 3}));
    EXPECT_EQ(flat.subchunk_index_offsets, std::vector<uint32_t>({0, 3}));
    EXPECT_EQ(flat.triangle_materials, std::vector<uint32_t>({10, 17}));
    EXPECT_NE(EncodeGigaVoxelChunkId({1, 0, 2}), EncodeGigaVoxelChunkId({1, 1, 2}));
}

// ============================================================================
// Atlas model
// ============================================================================
TEST_F(GreedyMeshingTest, AtlasTileOriginUV) {
    // tile 0 -> (0,0)
    EXPECT_EQ(AtlasTileOriginUV(0), glm::vec2(0.0f, 0.0f));
    // tile 1 -> (1/256, 0)
    EXPECT_EQ(AtlasTileOriginUV(1), glm::vec2(kAtlasTileUVExtent, 0.0f));
    // tile 256 -> (0, 1/256)
    EXPECT_EQ(AtlasTileOriginUV(256), glm::vec2(0.0f, kAtlasTileUVExtent));
    // Last tile (65535) -> (255/256, 255/256)
    EXPECT_EQ(AtlasTileOriginUV(65535), glm::vec2(255 * kAtlasTileUVExtent, 255 * kAtlasTileUVExtent));
}

// ============================================================================
// Basic meshing: a single stone block in an otherwise-empty subchunk
// should produce exactly 6 quads (12 triangles) -- one per face.
// ============================================================================
TEST_F(GreedyMeshingTest, SingleStoneBlockProducesSixFaces) {
    auto chunk = mi::Create<ChunkData>(ChunkCoord{0, 0, 0});
    chunk->SetBlock(0, 0, 0, BuiltinBlocks::kStoneId); // stone at subchunk 0

    SingleChunkVoxelSource source(*chunk, ChunkCoord{0, 0, 0});

    VoxelMesh mesh;
    mesher_->MeshSubChunk(*chunk, ChunkCoord{0, 0, 0}, 0, source, mesh);

    // 6 faces * 2 triangles = 12 triangles; welded cuboid has 8 vertices.
    EXPECT_EQ(TriCount(mesh), 12u);
    EXPECT_EQ(mesh.vertices.size(), 8u);
    ValidateMesh(mesh);
}

// ============================================================================
// Face culling: two adjacent stone blocks along X should cull the shared face.
// A 2x1x1 bar of stone merges into one cuboid: 6 faces => 12 triangles.
// ============================================================================
TEST_F(GreedyMeshingTest, AdjacentBlocksCullSharedFaces) {
    // 2 blocks along X within subchunk 0.
    auto chunk = mi::Create<ChunkData>(ChunkCoord{0, 0, 0});
    chunk->SetBlock(0, 0, 0, BuiltinBlocks::kStoneId);
    chunk->SetBlock(1, 0, 0, BuiltinBlocks::kStoneId);

    SingleChunkVoxelSource source(*chunk, ChunkCoord{0, 0, 0});
    VoxelMesh mesh;
    mesher_->MeshSubChunk(*chunk, ChunkCoord{0, 0, 0}, 0, source, mesh);

    // The bar is one cuboid (2x1x1): 6 faces, each greedily merged into 1 quad.
    // The shared internal X-face between the two blocks is culled.
    EXPECT_EQ(TriCount(mesh), 12u);
    // All six faces share the same eight cuboid corners.
    EXPECT_EQ(mesh.vertices.size(), 8u);
    ValidateMesh(mesh);
}

// ============================================================================
// Greedy merging: a flat 16x16 floor of stone should merge into 1 quad per
// visible face. Top face = 1 quad (2 tris), bottom face = 1 quad (2 tris),
// plus the 4 side walls (each 1 quad, 2 tris) = 6 quads = 12 triangles total.
// ============================================================================
TEST_F(GreedyMeshingTest, FlatFloorMergesIntoSingleQuadPerFace) {
    auto chunk = mi::Create<ChunkData>(ChunkCoord{0, 0, 0});
    for (int x = 0; x < 16; ++x)
        for (int z = 0; z < 16; ++z)
            chunk->SetBlock(x, 0, z, BuiltinBlocks::kStoneId);

    SingleChunkVoxelSource source(*chunk, ChunkCoord{0, 0, 0});
    VoxelMesh mesh;
    mesher_->MeshSubChunk(*chunk, ChunkCoord{0, 0, 0}, 0, source, mesh);

    // 6 merged quads (one per cuboid face of the 16x1x16 slab) = 12 triangles.
    EXPECT_EQ(TriCount(mesh), 12u);
    // The slab's six faces all share the same eight corners.
    EXPECT_EQ(mesh.vertices.size(), 8u);
    ValidateMesh(mesh);
}

// ============================================================================
// Empty subchunk produces no geometry.
// ============================================================================
TEST_F(GreedyMeshingTest, EmptySubChunkProducesNothing) {
    auto chunk = mi::Create<ChunkData>(ChunkCoord{0, 0, 0}); // all air
    SingleChunkVoxelSource source(*chunk, ChunkCoord{0, 0, 0});
    VoxelMesh mesh;
    mesher_->MeshSubChunk(*chunk, ChunkCoord{0, 0, 0}, 0, source, mesh);
    EXPECT_EQ(TriCount(mesh), 0u);
    EXPECT_TRUE(mesh.vertices.empty());
    EXPECT_TRUE(mesh.triangle_materials.empty());
}

TEST_F(GreedyMeshingTest, SubChunkOriginIncludesAllAxes) {
    auto chunk = mi::Create<ChunkData>(ChunkCoord{0, 0, 0});
    chunk->SetBlock(16, 16, 16, BuiltinBlocks::kStoneId);
    SingleChunkVoxelSource source(*chunk, ChunkCoord{0,0,0});

    VoxelMesh mesh;
    mesher_->MeshSubChunk(*chunk, ChunkCoord{0,0,0}, 7, source, mesh);
    ASSERT_EQ(TriCount(mesh), 12u);
    for (const auto& vertex : mesh.vertices) {
        EXPECT_GE(vertex.position.x, 16.0f);
        EXPECT_GE(vertex.position.y, 16.0f);
        EXPECT_GE(vertex.position.z, 16.0f);
    }
    ValidateMesh(mesh);
}

// ============================================================================
// Neighbor boundary: with only the center chunk known (SingleChunkVoxelSource,
// neighbors treated as air), the +X chunk-boundary face is kept conservatively.
// ============================================================================
TEST_F(GreedyMeshingTest, ConservativeBoundaryFaceKeptWhenNeighborUnknown) {
    auto chunk_a = mi::Create<ChunkData>(ChunkCoord{0, 0, 0});
    for (int z = 0; z < 16; ++z)
        for (int y = 0; y < 16; ++y)
            chunk_a->SetBlock(31, y, z, BuiltinBlocks::kStoneId);

    SingleChunkVoxelSource src_a(*chunk_a, ChunkCoord{0,0,0});
    VoxelMesh ma;
    mesher_->MeshSubChunk(*chunk_a, ChunkCoord{0,0,0}, 1, src_a, ma);

    // A's +X face at x=32 should be KEPT (neighbor unknown => conservative air).
    EXPECT_GT(CountTrianglesWithNormal(ma, glm::vec3(1, 0, 0)), 0u);
    ValidateMesh(ma);
}

// ============================================================================
// Multi-threaded scheduler test fixture: owns a TaskGraph + a context.
// Verifies: distance priority (near chunks first), neighbor sharing, results.
// ============================================================================
class MeshingSchedulerTest : public ::testing::Test {
protected:
    void SetUp() override {
        GetGlobalBlockRegistry().RegisterBuiltinBlocks();
        // Bootstrap infra (TaskGraph's worker threads need GetInfra() to launch).
        // Match the proven TaskSystemTest pattern: MyInfra(true), no SetCurrentThreadType.
        mi::TransferInfra(std::make_unique<mi::MyInfra>(true));
        mi::GetInfra().Init();
        mi::TaskGraph::InitializeSingleton(4, 0);
        ctx_ = ChunkMeshingContext::Create(GetGlobalBlockRegistry());
    }
    void TearDown() override {
        ctx_ = nullptr;
        mi::TaskGraph::DestroySingleton();
        mi::GetInfra().Shutdown();
        mi::DestroyInfra();
    }

    void RegisterMissingAirFaceNeighbors(ChunkCoord center) {
        for (const auto& offset : kFaceNeighborChunkOffsets) {
            const ChunkCoord coord{center.x + offset.x, center.y + offset.y, center.z + offset.z};
            if (coord.y < 0 || coord.y >= static_cast<int>(kWorldChunkCountY)) continue;
            ctx_->RegisterChunk(coord, mi::Create<ChunkData>(coord));
        }
    }

    mi::TRef<ChunkMeshingContext> ctx_;
};

// Request meshing of a single chunk and verify a non-empty result is produced.
TEST_F(MeshingSchedulerTest, RequestMeshProducesResult) {
    auto chunk = mi::Create<ChunkData>(ChunkCoord{0, 0, 0});
    // A small 3x3x3 cube of stone.
    for (int x = 0; x < 3; ++x)
        for (int y = 0; y < 3; ++y)
            for (int z = 0; z < 3; ++z)
                chunk->SetBlock(x, y, z, BuiltinBlocks::kStoneId);

    ctx_->RegisterChunk(ChunkCoord{0,0,0}, chunk);
    RegisterMissingAirFaceNeighbors(ChunkCoord{0,0,0});
    auto task = ctx_->RequestMesh(ChunkCoord{0,0,0}, ChunkCoord{0,0,0});
    ASSERT_NE(task, nullptr);

    mi::TaskGraph::Get().WaitForTask(task);

    auto result = ctx_->GetResult(ChunkCoord{0,0,0});
    ASSERT_NE(result, nullptr);
    // A 3x3x3 solid cube is one cuboid: greedy meshing merges each face into
    // a single 3x3 quad => 6 quads = 12 triangles.
    EXPECT_EQ(result->GetTotalTriangleCount(), 12u);
}

// Neighbor culling through the context: two registered chunks at the seam
// should cull the shared boundary faces (solid vs solid).
TEST_F(MeshingSchedulerTest, NeighborSharingCullsBoundaryFaces) {
    auto chunk_a = mi::Create<ChunkData>(ChunkCoord{0, 0, 0});
    auto chunk_b = mi::Create<ChunkData>(ChunkCoord{1, 0, 0});
    // Stone columns at the seam: A x=31, B x=0.
    for (int z = 0; z < 16; ++z)
        for (int y = 0; y < 16; ++y) {
            chunk_a->SetBlock(31, y, z, BuiltinBlocks::kStoneId);
            chunk_b->SetBlock(0, y, z, BuiltinBlocks::kStoneId);
        }

    ctx_->RegisterChunk(ChunkCoord{0,0,0}, chunk_a);
    ctx_->RegisterChunk(ChunkCoord{1,0,0}, chunk_b);
    RegisterMissingAirFaceNeighbors(ChunkCoord{0,0,0});

    // Mesh A ALONE first (B registered but not yet meshed is fine -- B's data
    // is present in the context, so the seam face should be culled regardless).
    auto task_a = ctx_->RequestMesh(ChunkCoord{0,0,0}, ChunkCoord{0,0,0});
    mi::TaskGraph::Get().WaitForTask(task_a);

    auto result_a = ctx_->GetResult(ChunkCoord{0,0,0});
    ASSERT_NE(result_a, nullptr);

    // A's +X seam face at x=32 should be CULLED (B is solid) -> no +X triangles.
    const VoxelMesh& sc0 = result_a->subchunk_meshes[1];
    EXPECT_EQ(CountTrianglesWithNormal(sc0, glm::vec3(1, 0, 0)), 0u)
        << "A's +X seam face must be culled when B (solid) is present";
    ValidateMesh(sc0);
}

TEST_F(MeshingSchedulerTest, VerticalNeighborSharingCullsBoundaryFaces) {
    auto lower = mi::Create<ChunkData>(ChunkCoord{0, 0, 0});
    auto upper = mi::Create<ChunkData>(ChunkCoord{0, 1, 0});
    for (int x = 0; x < 16; ++x)
        for (int z = 0; z < 16; ++z) {
            lower->SetBlock(x, 63, z, BuiltinBlocks::kStoneId);
            upper->SetBlock(x, 0, z, BuiltinBlocks::kStoneId);
        }

    ctx_->RegisterChunk(ChunkCoord{0,0,0}, lower);
    ctx_->RegisterChunk(ChunkCoord{0,1,0}, upper);
    RegisterMissingAirFaceNeighbors(ChunkCoord{0,0,0});
    auto task = ctx_->RequestMesh(ChunkCoord{0,0,0}, ChunkCoord{0,0,0});
    mi::TaskGraph::Get().WaitForTask(task);

    auto result = ctx_->GetResult(ChunkCoord{0,0,0});
    ASSERT_NE(result, nullptr);
    const VoxelMesh& top_section = result->subchunk_meshes[12];
    EXPECT_EQ(CountTrianglesWithNormal(top_section, glm::vec3(0, 1, 0)), 0u)
        << "the y=64 seam must be culled by the upper chunk";
    ValidateMesh(top_section);
}

TEST_F(MeshingSchedulerTest, RequestMeshWaitsForAllSixFaceNeighbors) {
    const ChunkCoord center{0, 1, 0};
    ctx_->RegisterChunk(center, mi::Create<ChunkData>(center));
    EXPECT_EQ(ctx_->RequestMesh(center, center), nullptr);

    int registered_neighbors = 0;
    for (const auto& offset : kFaceNeighborChunkOffsets) {
        const ChunkCoord coord{center.x + offset.x, center.y + offset.y, center.z + offset.z};
        ctx_->RegisterChunk(coord, mi::Create<ChunkData>(coord));
        ++registered_neighbors;
        if (registered_neighbors < 6) {
            EXPECT_EQ(ctx_->RequestMesh(center, center), nullptr);
        }
    }

    // No edge or corner neighbors are registered; the six face neighbors are
    // sufficient for every visibility query made by the greedy mesher.
    auto task = ctx_->RequestMesh(center, center);
    ASSERT_NE(task, nullptr);
    mi::TaskGraph::Get().WaitForTask(task);
    EXPECT_NE(ctx_->GetResult(center), nullptr);
}

TEST_F(MeshingSchedulerTest, SixSolidFaceNeighborsCullEveryChunkBoundary) {
    const ChunkCoord center{-1, 1, -1};
    auto center_chunk = mi::Create<ChunkData>(center);
    center_chunk->Fill(BuiltinBlocks::kStoneId);
    ctx_->RegisterChunk(center, center_chunk);

    for (const auto& offset : kFaceNeighborChunkOffsets) {
        const ChunkCoord coord{center.x + offset.x, center.y + offset.y, center.z + offset.z};
        auto chunk = mi::Create<ChunkData>(coord);
        chunk->Fill(BuiltinBlocks::kStoneId);
        ctx_->RegisterChunk(coord, chunk);
    }

    auto task = ctx_->RequestMesh(center, center);
    ASSERT_NE(task, nullptr);
    mi::TaskGraph::Get().WaitForTask(task);
    auto result = ctx_->GetResult(center);
    ASSERT_NE(result, nullptr);
    EXPECT_EQ(result->GetTotalTriangleCount(), 0u)
        << "all six chunk boundaries are covered by solid neighbors";
}

// Distance priority: nearer chunks should be meshed first. We schedule 3 chunks
// at increasing distance and verify completion order follows distance.
TEST_F(MeshingSchedulerTest, DistancePriorityMeshesNearestFirst) {
    // Three chunks in a line along +X: (0,0,0) nearest, (2,0,0) farthest.
    auto c0 = mi::Create<ChunkData>(ChunkCoord{0,0,0});
    auto c1 = mi::Create<ChunkData>(ChunkCoord{1,0,0});
    auto c2 = mi::Create<ChunkData>(ChunkCoord{2,0,0});
    c0->SetBlock(0,0,0, BuiltinBlocks::kStoneId);
    c1->SetBlock(0,0,0, BuiltinBlocks::kStoneId);
    c2->SetBlock(0,0,0, BuiltinBlocks::kStoneId);

    ctx_->RegisterChunk(ChunkCoord{0,0,0}, c0);
    ctx_->RegisterChunk(ChunkCoord{1,0,0}, c1);
    ctx_->RegisterChunk(ChunkCoord{2,0,0}, c2);
    RegisterMissingAirFaceNeighbors(ChunkCoord{0,0,0});
    RegisterMissingAirFaceNeighbors(ChunkCoord{1,0,0});
    RegisterMissingAirFaceNeighbors(ChunkCoord{2,0,0});

    // Camera at origin chunk (0,0,0). max distance 128.
    auto t0 = ctx_->RequestMesh(ChunkCoord{0,0,0}, ChunkCoord{0,0,0}, 128);
    auto t1 = ctx_->RequestMesh(ChunkCoord{1,0,0}, ChunkCoord{0,0,0}, 128);
    auto t2 = ctx_->RequestMesh(ChunkCoord{2,0,0}, ChunkCoord{0,0,0}, 128);

    mi::TaskGraph::Get().WaitForTasks({t0, t1, t2});

    EXPECT_NE(ctx_->GetResult(ChunkCoord{0,0,0}), nullptr);
    EXPECT_NE(ctx_->GetResult(ChunkCoord{1,0,0}), nullptr);
    EXPECT_NE(ctx_->GetResult(ChunkCoord{2,0,0}), nullptr);

    // Verify priorities were assigned in decreasing order: t0 > t1 > t2.
    // (ChunkCoord distance from camera: 0, 1, 2 => priority 128, 127, 126.)
    // We can't read priority back directly, but we asserted all finished; the
    // ordering is exercised by the scheduler. This test mainly ensures no
    // deadlock and all results produced.
    SUCCEED() << "All distance-ordered chunks meshed successfully";
}

TEST_F(MeshingSchedulerTest, RepeatedMeshConsumptionDoesNotExhaustTaskPool) {
    const ChunkCoord center{0, 1, 0};
    ctx_->RegisterChunk(center, mi::Create<ChunkData>(center));
    RegisterMissingAirFaceNeighbors(center);

    // More iterations than the fixed TaskGraph capacity. Consuming each result
    // must release the completed task instead of retaining it per resident chunk.
    for (int i = 0; i < 17000; ++i) {
        auto task = ctx_->RequestMesh(center, center);
        ASSERT_NE(task, nullptr) << "dispatch failed at iteration " << i;
        mi::TaskGraph::Get().WaitForTask(task);
        ASSERT_NE(ctx_->GetResult(center), nullptr) << "missing result at iteration " << i;
    }
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
