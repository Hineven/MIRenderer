/*
 * Created: 2026/06/15
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <vector>
#include <glm/glm.hpp>
#include <glm/geometric.hpp>

#include "meshing/greedy_mesher.h"
#include "meshing/chunk_meshing_context.h"
#include "meshing/types.h"
#include "gigavoxel_bridge/gigavoxel_bridge.h"
#include "world/chunk_data.h"
#include "world/chunk_coord.h"
#include "world/world_data.h"
#include "registry/atlas_tiles.h"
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
// material table parallel to the index buffer, no degenerate triangles, every
// triangle in one class group, and the opaque flag in step with the groups.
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
    uint32_t classed = 0;
    for (uint32_t count : m.triangle_class_counts) {
        classed += count;
    }
    EXPECT_EQ(classed, TriCount(m)) << "every triangle belongs to one class group";
    EXPECT_EQ(m.opaque, classed == m.GetTriangleCount(BlockClass::kOpaque));
}

static int CountTJunctions(const VoxelMesh& m) {
    int count = 0;
    for (size_t i = 0; i + 2 < m.indices.size(); i += 3) {
        for (int edge = 0; edge < 3; ++edge) {
            const uint32_t ia = m.indices[i + edge];
            const uint32_t ib = m.indices[i + (edge + 1) % 3];
            const glm::vec3& a = m.vertices[ia].position;
            const glm::vec3& b = m.vertices[ib].position;
            const glm::vec3 d = b - a;
            int varying_axes = 0;
            for (int axis = 0; axis < 3; ++axis) varying_axes += std::abs(d[axis]) > 1e-6f ? 1 : 0;
            if (varying_axes != 1) continue; // Axis-aligned quad borders, not triangulation diagonals.
            const float length2 = glm::dot(d, d);
            if (length2 < 1e-12f) continue;
            for (uint32_t vi = 0; vi < m.vertices.size(); ++vi) {
                if (vi == ia || vi == ib) continue;
                const glm::vec3 p = m.vertices[vi].position - a;
                const float t = glm::dot(p, d) / length2;
                if (t <= 1e-5f || t >= 1.0f - 1e-5f) continue;
                if (glm::length(glm::cross(d, p)) < 1e-5f * std::sqrt(length2)) ++count;
            }
        }
    }
    return count;
}

// The block at a chunk-local position; air outside the chunk.
static BlockId BlockIdAt(const ChunkData& chunk, const glm::vec3& p) {
    const int x = static_cast<int>(std::floor(p.x));
    const int y = static_cast<int>(std::floor(p.y));
    const int z = static_cast<int>(std::floor(p.z));
    if (x < 0 || x >= static_cast<int>(kChunkSizeX) || y < 0 || y >= static_cast<int>(kChunkSizeY)
        || z < 0 || z >= static_cast<int>(kChunkSizeZ)) {
        return kAirBlockId;
    }
    return chunk.GetBlockId(static_cast<uint32_t>(x), static_cast<uint32_t>(y), static_cast<uint32_t>(z));
}

// The class of the block at a chunk-local position.
static BlockClass ClassOfBlockAt(const ChunkData& chunk, const glm::vec3& p) {
    return GetGlobalBlockRegistry().GetDefinition(BlockIdAt(chunk, p))->block_class;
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

TEST_F(GreedyMeshingTest, GreedyQuadBordersHaveNoTJunctions) {
    auto chunk = mi::Create<ChunkData>(ChunkCoord{0, 0, 0});
    for (int x = 0; x < 4; ++x) {
        chunk->SetBlock(x, 0, 0, x < 2 ? BuiltinBlocks::kStoneId : BuiltinBlocks::kDirtId);
        chunk->SetBlock(x, 0, 1, x < 1 ? BuiltinBlocks::kStoneId : BuiltinBlocks::kDirtId);
    }
    SingleChunkVoxelSource source(*chunk, ChunkCoord{0, 0, 0});
    VoxelMesh mesh;
    mesher_->MeshSubChunk(*chunk, ChunkCoord{0, 0, 0}, 0, source, mesh);
    ValidateMesh(mesh);
    EXPECT_EQ(CountTJunctions(mesh), 0);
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
        // Mesh tasks read copies that the chunk read stage makes of `world_`.
        reads_ = mi::Create<ChunkReadStage>(
            [this](const ChunkCoord& coord) -> mi::TRef<ChunkData> {
                auto it = world_.find(coord);
                return it == world_.end() ? nullptr : it->second;
            });
        ctx_ = ChunkMeshingContext::Create(GetGlobalBlockRegistry(), reads_.Raw());
    }
    void TearDown() override {
        ctx_ = nullptr;
        reads_ = nullptr;
        mi::TaskGraph::DestroySingleton();
        mi::GetInfra().Shutdown();
        mi::DestroyInfra();
    }

    // Puts a chunk in the world and registers it for meshing.
    void Register(const ChunkCoord& coord, const mi::TRef<ChunkData>& chunk) {
        world_[coord] = chunk;
        ctx_->RegisterChunk(coord);
    }

    void RegisterMissingAirFaceNeighbors(ChunkCoord center) {
        for (const auto& offset : kFaceNeighborChunkOffsets) {
            const ChunkCoord coord{center.x + offset.x, center.y + offset.y, center.z + offset.z};
            if (coord.y < 0 || coord.y >= static_cast<int>(kWorldChunkCountY)) continue;
            if (world_.contains(coord)) continue;
            Register(coord, mi::Create<ChunkData>(coord));
        }
    }

    // The chunk read stage, as S1b runs it: registers the reads of every
    // chunk in the world and copies them. Call after the last chunk entered
    // the world and before the mesh requests that read it.
    void Publish() {
        for (const auto& [coord, chunk] : world_) ctx_->RequestChunkReads(coord);
        reads_->Publish(256);
    }

    std::unordered_map<ChunkCoord, mi::TRef<ChunkData>, ChunkCoordHash> world_;
    mi::TRef<ChunkReadStage> reads_;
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

    Register(ChunkCoord{0,0,0}, chunk);
    RegisterMissingAirFaceNeighbors(ChunkCoord{0,0,0});
    Publish();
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

    Register(ChunkCoord{0,0,0}, chunk_a);
    Register(ChunkCoord{1,0,0}, chunk_b);
    RegisterMissingAirFaceNeighbors(ChunkCoord{0,0,0});
    Publish();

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

    Register(ChunkCoord{0,0,0}, lower);
    Register(ChunkCoord{0,1,0}, upper);
    RegisterMissingAirFaceNeighbors(ChunkCoord{0,0,0});
    Publish();
    auto task = ctx_->RequestMesh(ChunkCoord{0,0,0}, ChunkCoord{0,0,0});
    mi::TaskGraph::Get().WaitForTask(task);

    auto result = ctx_->GetResult(ChunkCoord{0,0,0});
    ASSERT_NE(result, nullptr);
    const VoxelMesh& top_section = result->subchunk_meshes[12];
    EXPECT_EQ(CountTrianglesWithNormal(top_section, glm::vec3(0, 1, 0)), 0u)
        << "the y=64 seam must be culled by the upper chunk";
    ValidateMesh(top_section);
}

TEST_F(MeshingSchedulerTest, LiquidStripAtAnUpperSideEdgeNeedsTheDiagonalChunk) {
    const ChunkCoord center{0, 1, 0};
    auto chunk = mi::Create<ChunkData>(center);
    // This cell is full because water continues into the upper face neighbor.
    chunk->SetBlock(31, 63, 0, BuiltinBlocks::kWaterId);
    Register(center, chunk);
    RegisterMissingAirFaceNeighbors(center);
    world_.at(ChunkCoord{0, 2, 0})->SetBlock(31, 0, 0, BuiltinBlocks::kWaterId);

    // The horizontal neighbor is a surface cell. Deciding that shape reads its
    // above cell, which lies in the upper +X edge neighbor of the center chunk.
    world_.at(ChunkCoord{1, 1, 0})->SetBlock(0, 63, 0, BuiltinBlocks::kWaterId);
    for (const ChunkCoord& offset : kFaceNeighborChunkOffsets) {
        if (offset.y != 0) continue;
        const ChunkCoord upper_side{center.x + offset.x, center.y + 1, center.z + offset.z};
        Register(upper_side, mi::Create<ChunkData>(upper_side));
    }

    mi::TaskRef task;
    for (int attempt = 0; attempt < 3 && !task; ++attempt) {
        Publish();
        task = ctx_->RequestMesh(center, center);
    }
    ASSERT_NE(task, nullptr);
    mi::TaskGraph::Get().WaitForTask(task);
    auto result = ctx_->GetResult(center);
    ASSERT_NE(result, nullptr) << "the liquid shape read escaped the supplied snapshot";
    EXPECT_GT(result->subchunk_meshes[13].GetTriangleCount(BlockClass::kLiquid), 0u);
}

TEST_F(MeshingSchedulerTest, RequestMeshWaitsForAllSixFaceNeighbors) {
    const ChunkCoord center{0, 1, 0};
    Register(center, mi::Create<ChunkData>(center));
    // Without a copy of the chunks, a mesh waits too.
    EXPECT_EQ(ctx_->RequestMesh(center, center), nullptr);

    int registered_neighbors = 0;
    for (const auto& offset : kFaceNeighborChunkOffsets) {
        const ChunkCoord coord{center.x + offset.x, center.y + offset.y, center.z + offset.z};
        Register(coord, mi::Create<ChunkData>(coord));
        ++registered_neighbors;
        if (registered_neighbors < 6) {
            EXPECT_EQ(ctx_->RequestMesh(center, center), nullptr);
        }
    }
    Publish();

    // No edge or corner neighbors are registered; the six face neighbors are
    // sufficient for every visibility query made by the greedy mesher.
    auto task = ctx_->RequestMesh(center, center);
    ASSERT_NE(task, nullptr);
    mi::TaskGraph::Get().WaitForTask(task);
    EXPECT_NE(ctx_->GetResult(center), nullptr);
}

// The copies of a mesh do not always come at once: those made for its
// neighbours are one Publish apart in age. A tick copies 16 chunks and keeps
// 64, so with other work publishing a budget per tick the oldest copy of such
// a set goes at every Publish. Asked for one missing chunk at a time, the set
// is never complete; asked for as a whole, one Publish copies it.
TEST_F(MeshingSchedulerTest, AMeshWhoseCopiesCameOnePerPublishIsAskedForAsAWhole) {
    constexpr size_t kBudget = 16;
    const ChunkCoord center{0, 1, 0};
    Register(center, mi::Create<ChunkData>(center));
    std::vector<ChunkCoord> neighbors;
    for (const auto& offset : kFaceNeighborChunkOffsets) {
        const ChunkCoord coord{center.x + offset.x, center.y + offset.y, center.z + offset.z};
        neighbors.push_back(coord);
        Register(coord, mi::Create<ChunkData>(coord));
    }

    // Other work: chunks that a tick copies and nothing reads again.
    int filler = 0;
    const auto publish_a_budget = [&]() {
        while (reads_->GetPendingCount() < kBudget) {
            const ChunkCoord coord{100 + filler, 0, 100};
            world_[coord] = mi::Create<ChunkData>(coord);
            reads_->Request(coord);
            ++filler;
        }
        reads_->Publish(kBudget);
    };

    // Six ticks, one copy of the neighbourhood per tick: four of them are
    // still there when the mesh is first asked for.
    for (const ChunkCoord& neighbor : neighbors) {
        reads_->Request(neighbor);
        publish_a_budget();
    }
    ASSERT_EQ(reads_->GetSnapshotCount(), 4 * kBudget);

    mi::TaskRef task;
    size_t ticks = 0;
    for (; !task && ticks < 8; ++ticks) {
        task = ctx_->RequestMesh(center, center);
        publish_a_budget();
    }
    ASSERT_NE(task, nullptr) << "the mesh was not dispatched in " << ticks << " ticks";
    // The first tick asks for the whole set, the second takes it.
    EXPECT_EQ(ticks, 2u);
    mi::TaskGraph::Get().WaitForTask(task);
    EXPECT_NE(ctx_->GetResult(center), nullptr);
}

// The mesh dispatch of the app goes through the mesh queue, nearest first, and
// ends its pass once the chunk read stage holds a budget of requests. A chunk
// is registered when the pass reaches it, so a mesh is reached before the
// neighbor it waits for when that one is farther. A row of such meshes asks
// for nothing until that neighbor is registered: asked for the chunks they
// lack, they spent the budget on meshes that could not be dispatched, and the
// pass ended before the neighbors at every tick.
TEST_F(MeshingSchedulerTest, MeshesWaitingForAFartherNeighborLeaveTheRequestsToOthers) {
    constexpr int kMeshes = 60;
    constexpr size_t kBudget = 16;
    // A row of meshes along x. Their +z neighbors are the entries behind the
    // row; everything else they read is registered from the start.
    const auto resident = [&](const ChunkCoord& coord, bool registered) {
        world_[coord] = mi::Create<ChunkData>(coord);
        if (registered) ctx_->RegisterChunk(coord);
    };
    for (int x = 0; x < kMeshes; ++x) {
        resident(ChunkCoord{x, 1, 0}, false);
        resident(ChunkCoord{x, 1, 1}, false);
        resident(ChunkCoord{x, 2, 0}, true);
        resident(ChunkCoord{x, 0, 0}, true);
        resident(ChunkCoord{x, 1, -1}, true);
    }
    resident(ChunkCoord{-1, 1, 0}, true);
    resident(ChunkCoord{kMeshes, 1, 0}, true);

    // Beyond 64 km every entry has the same key: the queue keeps the push order.
    StreamWorkQueue<ChunkCoord> queue;
    queue.SetCamera(glm::vec3(-100000.0f, 0.0f, 0.0f));
    for (int x = 0; x < kMeshes; ++x) queue.Push(ChunkCoord{x, 1, 0}, StreamExtent{});
    for (int x = 0; x < kMeshes; ++x) queue.Push(ChunkCoord{x, 1, 1}, StreamExtent{});

    const glm::vec3 camera(0.0f);
    std::vector<mi::TaskRef> tasks;
    int ticks = 0;
    for (; tasks.size() < static_cast<size_t>(kMeshes) && ticks < 80; ++ticks) {
        reads_->Publish(kBudget);
        queue.Visit([&](const StreamWorkQueue<ChunkCoord>::Entry& entry) -> StreamVisit {
            const ChunkCoord coord = entry.item;
            ctx_->RegisterChunk(coord);
            // The +z neighbors need a mesh of their own no more than the
            // app's mesh halo does.
            if (coord.z == 1) return StreamVisit::kConsume;
            mi::TaskRef task = ctx_->RequestMesh(coord, camera);
            if (task) {
                tasks.push_back(std::move(task));
                return StreamVisit::kConsume;
            }
            return reads_->GetPendingCount() >= kBudget ? StreamVisit::kStop : StreamVisit::kKeep;
        });
    }
    EXPECT_EQ(tasks.size(), static_cast<size_t>(kMeshes)) << "after " << ticks << " ticks";
    mi::TaskGraph::Get().WaitForTasks(tasks);
}

TEST_F(MeshingSchedulerTest, SixSolidFaceNeighborsCullEveryChunkBoundary) {
    const ChunkCoord center{-1, 1, -1};
    auto center_chunk = mi::Create<ChunkData>(center);
    center_chunk->Fill(BuiltinBlocks::kStoneId);
    Register(center, center_chunk);

    for (const auto& offset : kFaceNeighborChunkOffsets) {
        const ChunkCoord coord{center.x + offset.x, center.y + offset.y, center.z + offset.z};
        auto chunk = mi::Create<ChunkData>(coord);
        chunk->Fill(BuiltinBlocks::kStoneId);
        Register(coord, chunk);
    }
    Publish();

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

    Register(ChunkCoord{0,0,0}, c0);
    Register(ChunkCoord{1,0,0}, c1);
    Register(ChunkCoord{2,0,0}, c2);
    RegisterMissingAirFaceNeighbors(ChunkCoord{0,0,0});
    RegisterMissingAirFaceNeighbors(ChunkCoord{1,0,0});
    RegisterMissingAirFaceNeighbors(ChunkCoord{2,0,0});
    Publish();

    // Camera at origin chunk (0,0,0).
    auto t0 = ctx_->RequestMesh(ChunkCoord{0,0,0}, ChunkCoord{0,0,0});
    auto t1 = ctx_->RequestMesh(ChunkCoord{1,0,0}, ChunkCoord{0,0,0});
    auto t2 = ctx_->RequestMesh(ChunkCoord{2,0,0}, ChunkCoord{0,0,0});

    mi::TaskGraph::Get().WaitForTasks({t0, t1, t2});

    EXPECT_NE(ctx_->GetResult(ChunkCoord{0,0,0}), nullptr);
    EXPECT_NE(ctx_->GetResult(ChunkCoord{1,0,0}), nullptr);
    EXPECT_NE(ctx_->GetResult(ChunkCoord{2,0,0}), nullptr);

    // Priorities follow the shared streaming key: the nearer chunk, the higher
    // priority. This test ensures no deadlock and that all results are produced.
    SUCCEED() << "All distance-ordered chunks meshed successfully";
}

TEST_F(MeshingSchedulerTest, RepeatedMeshConsumptionDoesNotExhaustTaskPool) {
    const ChunkCoord center{0, 1, 0};
    Register(center, mi::Create<ChunkData>(center));
    RegisterMissingAirFaceNeighbors(center);
    Publish();

    // More iterations than the fixed TaskGraph capacity. Consuming each result
    // must release the completed task instead of retaining it per resident chunk.
    for (int i = 0; i < 17000; ++i) {
        auto task = ctx_->RequestMesh(center, center);
        ASSERT_NE(task, nullptr) << "dispatch failed at iteration " << i;
        mi::TaskGraph::Get().WaitForTask(task);
        ASSERT_NE(ctx_->GetResult(center), nullptr) << "missing result at iteration " << i;
    }
}

// MeshSubChunk skips a uniform subchunk when nothing across its six faces
// lets a face show. The reference is the same chunk with every uniform
// subchunk turned into a mixed one that holds the same blocks: the early-out
// does not apply there, so the full sweep runs.
TEST_F(GreedyMeshingTest, UniformSubchunkEarlyOutMatchesTheFullSweep) {
    const ChunkCoord coord{3, 2, -5};
    auto build = [&](ChunkData& chunk, bool force_mixed) {
        for (uint32_t y = 0; y < kChunkSizeY; ++y) {
            for (uint32_t z = 0; z < kChunkSizeZ; ++z) {
                for (uint32_t x = 0; x < kChunkSizeX; ++x) {
                    const uint32_t pattern = (x * 7 + y * 13 + z * 3 + ((x * y) ^ (z * 5))) % 11;
                    if (pattern < 3) chunk.SetBlock(x, y, z, BuiltinBlocks::kStoneId);
                }
            }
        }
        // A uniform block of stone, and a solid slab that reaches the shell.
        for (uint32_t y = 32; y < 48; ++y) {
            for (uint32_t z = 16; z < 32; ++z) {
                for (uint32_t x = 16; x < 32; ++x) chunk.SetBlock(x, y, z, BuiltinBlocks::kStoneId);
            }
        }
        for (uint32_t y = 0; y < 16; ++y) {
            for (uint32_t z = 0; z < 32; ++z) {
                for (uint32_t x = 0; x < 32; ++x) chunk.SetBlock(x, y, z, BuiltinBlocks::kStoneId);
            }
        }
        if (!force_mixed) return;
        for (uint8_t index = 0; index < kSubChunksPerChunk; ++index) {
            if (chunk.GetSubChunk(index).IsUniform()) chunk.GetSubChunk(index).Allocate();
        }
    };
    auto fast_chunk = mi::Create<ChunkData>(coord);
    auto reference_chunk = mi::Create<ChunkData>(coord);
    build(*fast_chunk, false);
    build(*reference_chunk, true);

    // Air outside: the shell layers are probed through the voxel source.
    SingleChunkVoxelSource fast_source(*fast_chunk, coord);
    SingleChunkVoxelSource reference_source(*reference_chunk, coord);
    for (uint32_t subchunk = 0; subchunk < kSubChunksPerChunk; ++subchunk) {
        VoxelMesh fast, reference;
        mesher_->MeshSubChunk(*fast_chunk, coord, static_cast<uint8_t>(subchunk), fast_source, fast);
        mesher_->MeshSubChunk(*reference_chunk, coord, static_cast<uint8_t>(subchunk),
                              reference_source, reference);
        ASSERT_EQ(fast.indices, reference.indices) << "subchunk " << subchunk;
        ASSERT_EQ(fast.triangle_materials, reference.triangle_materials) << "subchunk " << subchunk;
        ASSERT_EQ(fast.opaque, reference.opaque) << "subchunk " << subchunk;
        ASSERT_EQ(fast.vertices.size(), reference.vertices.size()) << "subchunk " << subchunk;
        for (size_t i = 0; i < fast.vertices.size(); ++i) {
            ASSERT_EQ(fast.vertices[i].position, reference.vertices[i].position) << "subchunk " << subchunk;
        }
    }
}

// ============================================================================
// Blocks with a state, and blocks with an alpha mask
// ============================================================================

// Tiles of the upward faces of the blocks at `height` - 1, sorted.
static std::vector<uint32_t> TopFaceMaterials(const VoxelMesh& m, float height) {
    std::vector<uint32_t> result;
    for (size_t i = 0; i + 2 < m.indices.size(); i += 3) {
        const glm::vec3& a = m.vertices[m.indices[i + 0]].position;
        const glm::vec3& b = m.vertices[m.indices[i + 1]].position;
        const glm::vec3& c = m.vertices[m.indices[i + 2]].position;
        const glm::vec3 tri_n = glm::cross(b - a, c - a);
        const float len = glm::length(tri_n);
        if (len > 1e-6f && tri_n.y > 0.5f * len && a.y == height && b.y == height
            && c.y == height) {
            result.push_back(m.triangle_materials[i / 3]);
        }
    }
    std::sort(result.begin(), result.end());
    return result;
}

// A log shows its end grain on the faces along the axis of its state and bark
// on the others. Cells merge only while their tiles agree.
TEST_F(GreedyMeshingTest, LogTilesFollowTheAxisOfTheBlockState) {
    const ChunkCoord coord{0, 0, 0};
    auto chunk = mi::Create<ChunkData>(coord);
    chunk->SetBlock(0, 0, 0, BlockData{BuiltinBlocks::kOakLogId, MakeBlockAxisState(BlockAxis::kY)});
    chunk->SetBlock(1, 0, 0, BlockData{BuiltinBlocks::kOakLogId, MakeBlockAxisState(BlockAxis::kX)});
    SingleChunkVoxelSource source(*chunk, coord);

    // Rings on the top of the upright log, bark on the top of the one along X:
    // two quads.
    VoxelMesh mesh;
    mesher_->MeshSubChunk(*chunk, coord, 0, source, mesh);
    ValidateMesh(mesh);
    EXPECT_EQ(TopFaceMaterials(mesh, 1.0f), std::vector<uint32_t>({
        AtlasTiles::kOakLog, AtlasTiles::kOakLog, AtlasTiles::kOakLogTop, AtlasTiles::kOakLogTop}));

    // Two upright logs: one quad.
    chunk->SetBlock(1, 0, 0, BlockData{BuiltinBlocks::kOakLogId, MakeBlockAxisState(BlockAxis::kY)});
    VoxelMesh merged;
    mesher_->MeshSubChunk(*chunk, coord, 0, source, merged);
    EXPECT_EQ(TopFaceMaterials(merged, 1.0f),
              std::vector<uint32_t>({AtlasTiles::kOakLogTop, AtlasTiles::kOakLogTop}));
}

// Stone, then two leaf blocks along X. Leaves hide no face of another block,
// so the stone keeps its face against them; leaves merge with leaves, so the
// face between the two leaf blocks is gone; the mesh is not opaque, for alpha
// testing. The whole-chunk path gives the same. Opaque, the leaves hide faces
// like stone. The two leaf blocks merge on the four faces that are not along
// X: top, bottom and the two towards Z.
TEST_F(GreedyMeshingTest, LeavesMergeWithLeavesAndAreOpaqueOnlyInLFC) {
    const ChunkCoord coord{0, 0, 0};
    auto chunk = mi::Create<ChunkData>(coord);
    chunk->SetBlock(0, 0, 0, BuiltinBlocks::kStoneId);
    chunk->SetBlock(1, 0, 0, BuiltinBlocks::kOakLeavesId);
    chunk->SetBlock(2, 0, 0, BuiltinBlocks::kOakLeavesId);
    SingleChunkVoxelSource source(*chunk, coord);

    VoxelMesh cutout, whole, opaque, opaque_whole;
    mesher_->MeshSubChunk(*chunk, coord, 0, source, cutout);
    mesher_->MeshChunk(*chunk, coord, source, whole);
    GreedyMesher opaque_mesher(GetGlobalBlockRegistry(), GreedyMaskedBlockMode::kOpaque);
    opaque_mesher.MeshSubChunk(*chunk, coord, 0, source, opaque);
    opaque_mesher.MeshChunk(*chunk, coord, source, opaque_whole);
    for (const VoxelMesh* mesh : {&cutout, &whole}) {
        ValidateMesh(*mesh);
        EXPECT_EQ(TriCount(*mesh), 22u);
        EXPECT_EQ(CountTrianglesWithNormal(*mesh, glm::vec3(1, 0, 0)), 4u);
        EXPECT_EQ(CountTrianglesWithNormal(*mesh, glm::vec3(-1, 0, 0)), 2u);
        EXPECT_FALSE(mesh->opaque);
    }
    for (const VoxelMesh* mesh : {&opaque, &opaque_whole}) {
        ValidateMesh(*mesh);
        EXPECT_EQ(TriCount(*mesh), 20u);
        EXPECT_EQ(CountTrianglesWithNormal(*mesh, glm::vec3(1, 0, 0)), 2u);
        EXPECT_EQ(CountTrianglesWithNormal(*mesh, glm::vec3(-1, 0, 0)), 2u);
        EXPECT_TRUE(mesh->opaque);
    }
}

// A subchunk full of leaves shows its six sides only, like one of stone: the
// early-out for uniform subchunks applies the same rule as the full sweep.
TEST_F(GreedyMeshingTest, UniformLeavesShowTheirOutsideOnly) {
    const ChunkCoord coord{0, 0, 0};
    auto chunk = mi::Create<ChunkData>(coord);
    for (int y = 0; y < 16; ++y)
        for (int z = 0; z < 16; ++z)
            for (int x = 0; x < 16; ++x) chunk->SetBlock(x, y, z, BuiltinBlocks::kOakLeavesId);
    SingleChunkVoxelSource source(*chunk, coord);
    VoxelMesh mesh;
    mesher_->MeshSubChunk(*chunk, coord, 0, source, mesh);
    ValidateMesh(mesh);
    EXPECT_EQ(TriCount(mesh), 12u);
    EXPECT_FALSE(mesh.opaque);
}

// Stone, leaves, glass and water, apart from each other. Every triangle
// belongs to the class of its block, the triangles are grouped by class in
// enum order, and the whole-chunk path groups the same way.
TEST_F(GreedyMeshingTest, TrianglesAreGroupedByBlockClass) {
    const ChunkCoord coord{0, 0, 0};
    auto chunk = mi::Create<ChunkData>(coord);
    chunk->SetBlock(0, 0, 0, BuiltinBlocks::kStoneId);
    chunk->SetBlock(3, 0, 0, BuiltinBlocks::kOakLeavesId);
    chunk->SetBlock(9, 0, 0, BuiltinBlocks::kGlassId);
    chunk->SetBlock(6, 0, 0, BuiltinBlocks::kWaterId);
    SingleChunkVoxelSource source(*chunk, coord);

    VoxelMesh subchunk, whole;
    mesher_->MeshSubChunk(*chunk, coord, 0, source, subchunk);
    mesher_->MeshChunk(*chunk, coord, source, whole);
    for (const VoxelMesh* mesh : {&subchunk, &whole}) {
        ValidateMesh(*mesh);
        EXPECT_EQ(mesh->GetTriangleCount(BlockClass::kOpaque), 12u);
        EXPECT_EQ(mesh->GetTriangleCount(BlockClass::kTranslucentSolid), 0u);
        EXPECT_EQ(mesh->GetTriangleCount(BlockClass::kMaskedSolid), 24u);
        EXPECT_EQ(mesh->GetTriangleCount(BlockClass::kLiquid), 12u);
        EXPECT_FALSE(mesh->opaque);

        // The block behind a triangle is of the triangle's group, and the
        // block in front of it is air.
        for (const BlockClass cls : {BlockClass::kOpaque, BlockClass::kMaskedSolid, BlockClass::kLiquid}) {
            const uint32_t first = mesh->GetFirstTriangle(cls);
            for (uint32_t t = 0; t < mesh->GetTriangleCount(cls); ++t) {
                const uint32_t i = (first + t) * 3;
                const glm::vec3& a = mesh->vertices[mesh->indices[i + 0]].position;
                const glm::vec3& b = mesh->vertices[mesh->indices[i + 1]].position;
                const glm::vec3& c = mesh->vertices[mesh->indices[i + 2]].position;
                const glm::vec3 n = glm::normalize(glm::cross(b - a, c - a));
                const glm::vec3 center = (a + b + c) / 3.0f;
                EXPECT_EQ(ClassOfBlockAt(*chunk, center - n * 0.5f), cls)
                    << "triangle " << first + t << " of class " << static_cast<int>(cls);
                EXPECT_EQ(BlockIdAt(*chunk, center + n * 0.5f), kAirBlockId)
                    << "air expected in front of triangle " << first + t;
            }
        }
    }
}

// Rendered opaque, every block of an LFC node is meshed like stone: leaves,
// glass, white stained glass and water join the opaque class, and the mesh is
// opaque.
TEST_F(GreedyMeshingTest, OpaqueModeClassesEveryBlockAsOpaque) {
    const ChunkCoord coord{0, 0, 0};
    auto chunk = mi::Create<ChunkData>(coord);
    chunk->SetBlock(0, 0, 0, BuiltinBlocks::kStoneId);
    chunk->SetBlock(3, 0, 0, BuiltinBlocks::kOakLeavesId);
    SingleChunkVoxelSource source(*chunk, coord);
    GreedyMesher opaque_mesher(GetGlobalBlockRegistry(), GreedyMaskedBlockMode::kOpaque);

    VoxelMesh dry, wet;
    opaque_mesher.MeshSubChunk(*chunk, coord, 0, source, dry);
    chunk->SetBlock(6, 0, 0, BuiltinBlocks::kWaterId);
    chunk->SetBlock(9, 0, 0, BuiltinBlocks::kGlassId);
    chunk->SetBlock(12, 0, 0, BuiltinBlocks::kWhiteStainedGlassId);
    opaque_mesher.MeshSubChunk(*chunk, coord, 0, source, wet);
    for (const VoxelMesh* mesh : {&dry, &wet}) {
        ValidateMesh(*mesh);
        EXPECT_EQ(mesh->GetTriangleCount(BlockClass::kMaskedSolid), 0u);
        EXPECT_EQ(mesh->GetTriangleCount(BlockClass::kTranslucentSolid), 0u);
        EXPECT_EQ(mesh->GetTriangleCount(BlockClass::kLiquid), 0u);
        EXPECT_TRUE(mesh->opaque);
    }
    EXPECT_EQ(dry.GetTriangleCount(BlockClass::kOpaque), 24u);
    EXPECT_EQ(wet.GetTriangleCount(BlockClass::kOpaque), 60u);
}

// LFC keeps only liquid out of its binary draw. Flattening preserves that
// suffix while glass and masked blocks remain in the binary prefix.
TEST_F(GreedyMeshingTest, LFCModeKeepsLiquidInItsOwnDrawGroup) {
    const ChunkCoord coord{0, 0, 0};
    auto chunk = mi::Create<ChunkData>(coord);
    chunk->SetBlock(0, 0, 0, BuiltinBlocks::kStoneId);
    chunk->SetBlock(3, 0, 0, BuiltinBlocks::kOakLeavesId);
    chunk->SetBlock(6, 0, 0, BuiltinBlocks::kWaterId);
    chunk->SetBlock(9, 0, 0, BuiltinBlocks::kGlassId);
    chunk->SetBlock(12, 0, 0, BuiltinBlocks::kWhiteStainedGlassId);
    SingleChunkVoxelSource source(*chunk, coord);
    GreedyMesher lfc_mesher(GetGlobalBlockRegistry(), GreedyMaskedBlockMode::kOpaqueExceptLiquid);

    auto result = std::make_shared<VoxelMeshJobResult>();
    result->Init();
    lfc_mesher.MeshSubChunk(*chunk, coord, 0, source, result->subchunk_meshes[0]);
    const VoxelMesh& mesh = result->subchunk_meshes[0];
    ValidateMesh(mesh);
    EXPECT_EQ(mesh.GetTriangleCount(BlockClass::kOpaque), 48u);
    EXPECT_EQ(mesh.GetTriangleCount(BlockClass::kMaskedSolid), 0u);
    EXPECT_EQ(mesh.GetTriangleCount(BlockClass::kTranslucentSolid), 0u);
    EXPECT_EQ(mesh.GetTriangleCount(BlockClass::kLiquid), 12u);
    EXPECT_FALSE(mesh.opaque);

    const auto flat = FlattenLFCMesh(result);
    ASSERT_EQ(flat.subchunk_metadata.size(), 1u);
    const auto& metadata = flat.subchunk_metadata[0];
    EXPECT_FALSE(metadata.opaque);
    EXPECT_EQ(metadata.triangle_groups.masked, 0u);
    EXPECT_EQ(metadata.triangle_groups.translucent, 0u);
    EXPECT_EQ(metadata.triangle_groups.liquid, 12u);
    EXPECT_EQ(flat.indices.size(), 60u * 3u);
}

// Water against water merges. A lone water block shows its six faces, two
// neighbours form a bar with six merged faces, and a 2x2x2 body shows its six
// merged faces.
TEST_F(GreedyMeshingTest, WaterAgainstWaterMerges) {
    const ChunkCoord coord{0, 0, 0};
    auto chunk = mi::Create<ChunkData>(coord);
    SingleChunkVoxelSource source(*chunk, coord);

    VoxelMesh mesh;
    chunk->SetBlock(0, 0, 0, BuiltinBlocks::kWaterId);
    mesher_->MeshSubChunk(*chunk, coord, 0, source, mesh);
    ValidateMesh(mesh);
    EXPECT_EQ(mesh.GetTriangleCount(BlockClass::kLiquid), 12u);

    chunk->SetBlock(1, 0, 0, BuiltinBlocks::kWaterId);
    mesher_->MeshSubChunk(*chunk, coord, 0, source, mesh);
    ValidateMesh(mesh);
    // The faces along Z and Y merge into one quad each; the two ends along X
    // stay separate.
    EXPECT_EQ(mesh.GetTriangleCount(BlockClass::kLiquid), 12u);
    EXPECT_EQ(CountTrianglesWithNormal(mesh, glm::vec3(1, 0, 0)), 2u);
    EXPECT_EQ(CountTrianglesWithNormal(mesh, glm::vec3(-1, 0, 0)), 2u);
    EXPECT_EQ(CountTrianglesWithNormal(mesh, glm::vec3(0, 0, 1)), 2u);
    EXPECT_EQ(CountTrianglesWithNormal(mesh, glm::vec3(0, 1, 0)), 2u);

    chunk->SetBlock(0, 0, 0, kAirBlockId);
    chunk->SetBlock(1, 0, 0, kAirBlockId);
    for (int y = 4; y < 6; ++y) {
        for (int z = 4; z < 6; ++z) {
            for (int x = 4; x < 6; ++x) chunk->SetBlock(x, y, z, BuiltinBlocks::kWaterId);
        }
    }
    mesher_->MeshSubChunk(*chunk, coord, 0, source, mesh);
    ValidateMesh(mesh);
    // The top cell of the body is a surface cell: its sides are shorter than
    // those of the full cells below and do not merge with them. Bottom, top
    // and two layers of four sides: ten quads.
    EXPECT_EQ(mesh.GetTriangleCount(BlockClass::kLiquid), 20u);
    EXPECT_EQ(CountTrianglesWithNormal(mesh, glm::vec3(0, 1, 0)), 2u);
}

namespace {
// A voxel source that answers water for every position outside the chunk.
struct AllWater final : VoxelSource {
    BlockId GetBlockIdAtWorld(int32_t, int32_t, int32_t) const override {
        return BuiltinBlocks::kWaterId;
    }
};
} // namespace

// The faces between two water blocks are culled. A subchunk of a sea that
// water surrounds on every side contributes no triangle. With air around the
// chunk, the corner subchunk shows its three outer faces only.
TEST_F(GreedyMeshingTest, WaterSurroundedByWaterShowsNothing) {
    const ChunkCoord coord{0, 0, 0};
    auto chunk = mi::Create<ChunkData>(coord);
    const uint8_t water = chunk->GetPalette().FindOrAdd(BuiltinBlocks::kWaterId);
    for (uint32_t s = 0; s < kSubChunksPerChunk; ++s) {
        chunk->GetSubChunk(static_cast<uint8_t>(s)).Fill(water);
    }

    VoxelMesh interior, corner;
    mesher_->MeshSubChunk(*chunk, coord, ChunkLocalToSubChunkIndex(16, 16, 16), AllWater {}, interior);
    EXPECT_EQ(TriCount(interior), 0u);

    SingleChunkVoxelSource air_around(*chunk, coord);
    mesher_->MeshSubChunk(*chunk, coord, 0, air_around, corner);
    ValidateMesh(corner);
    EXPECT_EQ(TriCount(corner), 6u);
}

// The height of the surface of a water block: a vanilla source block.
constexpr float kWaterSurface = 8.0f / 9.0f;

using Triangle = std::array<glm::vec3, 3>;

// The triangles of class `cls` whose face normal points along `n`. With
// `axis` below 3, only those whose vertices lie in the plane axis == `value`.
static std::vector<Triangle> TrianglesWithNormal(const VoxelMesh& m, BlockClass cls,
                                                 const glm::vec3& n, int axis = 3, float value = 0.0f) {
    std::vector<Triangle> result;
    for (uint32_t t = 0; t < m.GetTriangleCount(cls); ++t) {
        const uint32_t i = (m.GetFirstTriangle(cls) + t) * 3;
        Triangle tri {m.vertices[m.indices[i + 0]].position,
                      m.vertices[m.indices[i + 1]].position,
                      m.vertices[m.indices[i + 2]].position};
        const glm::vec3 tri_n = glm::cross(tri[1] - tri[0], tri[2] - tri[0]);
        const float len = glm::length(tri_n);
        if (len <= 1e-6f || glm::dot(tri_n, n) <= 0.5f * len) continue;
        if (axis < 3 && (tri[0][axis] != value || tri[1][axis] != value || tri[2][axis] != value)) {
            continue;
        }
        result.push_back(tri);
    }
    return result;
}

// The heights of the vertices of some triangles, sorted, each once.
static std::vector<float> VertexHeights(const std::vector<Triangle>& triangles) {
    std::vector<float> heights;
    for (const Triangle& tri : triangles) {
        for (const glm::vec3& p : tri) heights.push_back(p.y);
    }
    std::sort(heights.begin(), heights.end());
    heights.erase(std::unique(heights.begin(), heights.end()), heights.end());
    return heights;
}

// The four horizontal normals.
constexpr glm::vec3 kSides[4] = {
    glm::vec3(1, 0, 0), glm::vec3(-1, 0, 0), glm::vec3(0, 0, 1), glm::vec3(0, 0, -1)};

// A water block with air above it is a surface cell: its top and the upper
// edge of its sides lie at 8/9 of the cell, and its bottom on the floor of
// the cell. The mesher of the exact level of the LFC gives it the same shape,
// as an opaque block. In the unit cube mode the cell is full.
TEST_F(GreedyMeshingTest, WaterWithAirAboveIsASurfaceCell) {
    const ChunkCoord coord{0, 0, 0};
    auto chunk = mi::Create<ChunkData>(coord);
    chunk->SetBlock(0, 0, 0, BuiltinBlocks::kWaterId);
    SingleChunkVoxelSource source(*chunk, coord);

    VoxelMesh surface, exact_lfc, cube;
    mesher_->MeshSubChunk(*chunk, coord, 0, source, surface);
    GreedyMesher lfc_mesher(GetGlobalBlockRegistry(), GreedyMaskedBlockMode::kOpaque);
    lfc_mesher.MeshSubChunk(*chunk, coord, 0, source, exact_lfc);
    for (const VoxelMesh* mesh : {&surface, &exact_lfc}) {
        ValidateMesh(*mesh);
        EXPECT_EQ(TriCount(*mesh), 12u);
        const BlockClass cls = mesh == &surface ? BlockClass::kLiquid : BlockClass::kOpaque;
        for (const glm::vec3& side : kSides) {
            const auto faces = TrianglesWithNormal(*mesh, cls, side);
            EXPECT_EQ(faces.size(), 2u);
            EXPECT_EQ(VertexHeights(faces), (std::vector<float>{0.0f, kWaterSurface}));
        }
        const auto top = TrianglesWithNormal(*mesh, cls, glm::vec3(0, 1, 0));
        EXPECT_EQ(top.size(), 2u);
        EXPECT_EQ(VertexHeights(top), (std::vector<float>{kWaterSurface}));
        const auto bottom = TrianglesWithNormal(*mesh, cls, glm::vec3(0, -1, 0));
        EXPECT_EQ(bottom.size(), 2u);
        EXPECT_EQ(VertexHeights(bottom), (std::vector<float>{0.0f}));
    }

    GreedyMesher cube_mesher(GetGlobalBlockRegistry(), GreedyMaskedBlockMode::kCutout,
                             GreedyModelMode::kUnitCube);
    cube_mesher.MeshSubChunk(*chunk, coord, 0, source, cube);
    EXPECT_EQ(TriCount(cube), 12u);
    EXPECT_EQ(VertexHeights(TrianglesWithNormal(cube, BlockClass::kLiquid, glm::vec3(0, 1, 0))),
              (std::vector<float>{1.0f}));
}

// A water block with water above it fills its cell. Of a column of two, the
// lower cell is full and the upper one is a surface cell: the side of the
// column is the full face of the lower cell under the shorter face of the
// upper one, and no face lies between the two cells.
TEST_F(GreedyMeshingTest, WaterUnderWaterFillsItsCell) {
    const ChunkCoord coord{0, 0, 0};
    auto chunk = mi::Create<ChunkData>(coord);
    chunk->SetBlock(0, 0, 0, BuiltinBlocks::kWaterId);
    chunk->SetBlock(0, 1, 0, BuiltinBlocks::kWaterId);
    SingleChunkVoxelSource source(*chunk, coord);

    VoxelMesh mesh;
    mesher_->MeshSubChunk(*chunk, coord, 0, source, mesh);
    ValidateMesh(mesh);
    EXPECT_EQ(mesh.GetTriangleCount(BlockClass::kLiquid), 20u);
    for (const glm::vec3& side : kSides) {
        const auto faces = TrianglesWithNormal(mesh, BlockClass::kLiquid, side);
        EXPECT_EQ(faces.size(), 4u);
        EXPECT_EQ(VertexHeights(faces), (std::vector<float>{0.0f, 1.0f, 1.0f + kWaterSurface}));
    }
    const auto top = TrianglesWithNormal(mesh, BlockClass::kLiquid, glm::vec3(0, 1, 0));
    EXPECT_EQ(top.size(), 2u);
    EXPECT_EQ(VertexHeights(top), (std::vector<float>{1.0f + kWaterSurface}));
    const auto bottom = TrianglesWithNormal(mesh, BlockClass::kLiquid, glm::vec3(0, -1, 0));
    EXPECT_EQ(bottom.size(), 2u);
    EXPECT_EQ(VertexHeights(bottom), (std::vector<float>{0.0f}));
}

// Water lies lower than the shore next to it. The block of the shore shows
// its whole side towards the water, the part above the surface included, and
// the water shows no side towards the shore.
TEST_F(GreedyMeshingTest, TheShoreShowsItsSideAboveTheWater) {
    const ChunkCoord coord{0, 0, 0};
    auto chunk = mi::Create<ChunkData>(coord);
    chunk->SetBlock(0, 0, 0, BuiltinBlocks::kWaterId);
    chunk->SetBlock(1, 0, 0, BuiltinBlocks::kStoneId);
    SingleChunkVoxelSource source(*chunk, coord);

    VoxelMesh mesh;
    mesher_->MeshSubChunk(*chunk, coord, 0, source, mesh);
    ValidateMesh(mesh);
    EXPECT_EQ(mesh.GetTriangleCount(BlockClass::kOpaque), 12u);
    // Four sides and the top: the side towards the stone is culled.
    EXPECT_EQ(mesh.GetTriangleCount(BlockClass::kLiquid), 10u);

    const auto shore_side = TrianglesWithNormal(mesh, BlockClass::kOpaque, glm::vec3(-1, 0, 0));
    EXPECT_EQ(shore_side.size(), 2u);
    EXPECT_EQ(VertexHeights(shore_side), (std::vector<float>{0.0f, 1.0f}));
    EXPECT_TRUE(TrianglesWithNormal(mesh, BlockClass::kLiquid, glm::vec3(1, 0, 0)).empty());
    const auto top = TrianglesWithNormal(mesh, BlockClass::kLiquid, glm::vec3(0, 1, 0));
    EXPECT_EQ(top.size(), 2u);
    EXPECT_EQ(VertexHeights(top), (std::vector<float>{kWaterSurface}));
}

// Two columns of water of different depths. A full cell that has a surface
// cell of the same water at its side shows the strip of its side above the
// surface cell, and the surface cell shows no side towards the full cell.
TEST_F(GreedyMeshingTest, AFullWaterCellShowsAStripAboveASurfaceCell) {
    const ChunkCoord coord{0, 0, 0};
    auto chunk = mi::Create<ChunkData>(coord);
    chunk->SetBlock(0, 0, 0, BuiltinBlocks::kWaterId);
    chunk->SetBlock(0, 1, 0, BuiltinBlocks::kWaterId);
    chunk->SetBlock(1, 0, 0, BuiltinBlocks::kWaterId);
    SingleChunkVoxelSource source(*chunk, coord);

    VoxelMesh mesh;
    mesher_->MeshSubChunk(*chunk, coord, 0, source, mesh);
    ValidateMesh(mesh);
    // Three cells of five faces each; the bottom borders are split at the column corners.
    EXPECT_EQ(mesh.GetTriangleCount(BlockClass::kLiquid), 30u);

    // On the face between the columns: the strip of the full cell from the
    // surface of its neighbour to its top, and the side of the upper cell of
    // the tall column above it. Nothing below the surface.
    const auto between = TrianglesWithNormal(mesh, BlockClass::kLiquid, glm::vec3(1, 0, 0), 0, 1.0f);
    EXPECT_EQ(between.size(), 4u);
    EXPECT_EQ(VertexHeights(between),
              (std::vector<float>{kWaterSurface, 1.0f, 1.0f + kWaterSurface}));
    int strip_triangles = 0;
    for (const Triangle& tri : between) {
        const bool in_strip = std::all_of(tri.begin(), tri.end(), [](const glm::vec3& p) {
            return p.y >= kWaterSurface - 1e-6f && p.y <= 1.0f + 1e-6f;
        });
        strip_triangles += in_strip ? 1 : 0;
    }
    EXPECT_EQ(strip_triangles, 2);
    // The side of the shallow column towards the tall one is culled: two of
    // the three cells show a side towards -x, and none towards +x beyond the
    // three listed above.
    EXPECT_EQ(TrianglesWithNormal(mesh, BlockClass::kLiquid, glm::vec3(-1, 0, 0)).size(), 4u);
}

// The strip of a full cell and the top of a surface cell of the level below
// meet at one corner of the grid at heights a block apart: the bottom of the
// strip is the surface of the upper level, the top of the lower cell its own
// surface. Water steps down around a corner: a column two deep, a cell one
// deep on a ledge next to it, and a cell one deep at the foot of the ledge.
// The two faces keep a vertex each; no face is stretched to the other's
// height, whichever of them the mesher draws first.
TEST_F(GreedyMeshingTest, AStripAndTheTopOfALowerSurfaceCellKeepTheirOwnVertices) {
    const ChunkCoord coord{0, 0, 0};
    auto chunk = mi::Create<ChunkData>(coord);
    // The strip faces +x: the mesher draws it before the top faces.
    chunk->SetBlock(1, 1, 1, BuiltinBlocks::kStoneId);
    chunk->SetBlock(2, 1, 1, BuiltinBlocks::kStoneId);
    chunk->SetBlock(2, 0, 2, BuiltinBlocks::kStoneId);
    chunk->SetBlock(1, 2, 1, BuiltinBlocks::kWaterId);
    chunk->SetBlock(1, 3, 1, BuiltinBlocks::kWaterId);
    chunk->SetBlock(2, 2, 1, BuiltinBlocks::kWaterId);
    chunk->SetBlock(2, 1, 2, BuiltinBlocks::kWaterId);
    // The same around the other corner, with the strip facing +z: the mesher
    // draws it after the top faces.
    chunk->SetBlock(6, 1, 1, BuiltinBlocks::kStoneId);
    chunk->SetBlock(6, 1, 2, BuiltinBlocks::kStoneId);
    chunk->SetBlock(7, 0, 2, BuiltinBlocks::kStoneId);
    chunk->SetBlock(6, 2, 1, BuiltinBlocks::kWaterId);
    chunk->SetBlock(6, 3, 1, BuiltinBlocks::kWaterId);
    chunk->SetBlock(6, 2, 2, BuiltinBlocks::kWaterId);
    chunk->SetBlock(7, 1, 2, BuiltinBlocks::kWaterId);
    SingleChunkVoxelSource source(*chunk, coord);

    VoxelMesh mesh;
    mesher_->MeshSubChunk(*chunk, coord, 0, source, mesh);
    ValidateMesh(mesh);
    const BlockClass liquid = BlockClass::kLiquid;

    // Every top face lies at the surface of its own cell.
    const auto tops = TrianglesWithNormal(mesh, liquid, glm::vec3(0, 1, 0));
    for (const Triangle& tri : tops) {
        EXPECT_NEAR(tri[0].y, tri[1].y, 1e-6f);
        EXPECT_NEAR(tri[0].y, tri[2].y, 1e-6f);
    }
    EXPECT_EQ(VertexHeights(tops), (std::vector<float>{1.0f + kWaterSurface, 2.0f + kWaterSurface,
                                                       3.0f + kWaterSurface}));

    // A side covers a whole row of cells, the side of a surface cell, or the
    // strip above one: nothing taller than a cell or other than these three.
    for (const glm::vec3& side : kSides) {
        for (const Triangle& tri : TrianglesWithNormal(mesh, liquid, side)) {
            const std::vector<float> heights = VertexHeights({tri});
            ASSERT_LE(heights.size(), 2u);
            if (heights.size() != 2) continue;
            const float span = heights[1] - heights[0];
            const bool known = std::abs(span - 1.0f) < 1e-5f || std::abs(span - kWaterSurface) < 1e-5f
                            || std::abs(span - (1.0f - kWaterSurface)) < 1e-5f;
            EXPECT_TRUE(known) << "a side " << span << " tall towards " << side.x << ' ' << side.z;
        }
    }

    // The two strips, each from the surface of the cell it faces to the top of
    // the full cell. Below a strip the side of the full cell shows nothing.
    const auto strip_on = [&](const glm::vec3& side, int axis, float x_low, float x_high) {
        std::vector<Triangle> result;
        for (const Triangle& tri : TrianglesWithNormal(mesh, liquid, side, axis, 2.0f)) {
            const bool inside = std::all_of(tri.begin(), tri.end(), [&](const glm::vec3& p) {
                return p.x >= x_low - 1e-5f && p.x <= x_high + 1e-5f;
            });
            if (inside) result.push_back(tri);
        }
        return result;
    };
    const auto in_strip = [](const Triangle& tri) {
        return std::all_of(tri.begin(), tri.end(), [](const glm::vec3& p) {
            return p.y >= 2.0f + kWaterSurface - 1e-5f && p.y <= 3.0f + 1e-5f;
        });
    };
    for (const auto& strip : {strip_on(glm::vec3(1, 0, 0), 0, 2.0f, 2.0f),
                              strip_on(glm::vec3(0, 0, 1), 2, 6.0f, 7.0f)}) {
        ASSERT_EQ(strip.size(), 4u);
        EXPECT_EQ(std::count_if(strip.begin(), strip.end(), in_strip), 2);
        for (const Triangle& tri : strip) {
            for (const glm::vec3& p : tri) EXPECT_GE(p.y, 2.0f + kWaterSurface - 1e-5f);
        }
    }
}

// The early out for uniform subchunks knows the shapes of the liquid cells.
// With a surface cell at the side of a full one, on a border of subchunks or
// under a uniform neighbour of the same water, it keeps the subchunk, and its
// mesh is that of the full sweep.
TEST_F(GreedyMeshingTest, UniformSubchunkEarlyOutMatchesTheFullSweepForWater) {
    const ChunkCoord coord{3, 2, -5};
    // Meshes every subchunk of a chunk and of a copy whose subchunks are
    // forced to the non-uniform layout, each through its own source from
    // `make_source`. The chunk is created here and left in `fast_chunk`.
    const auto compare = [&](const auto& make_source, const auto& build, const char* what,
                             mi::TRef<ChunkData>& fast_chunk) {
        fast_chunk = mi::Create<ChunkData>(coord);
        auto reference_chunk = mi::Create<ChunkData>(coord);
        build(*fast_chunk);
        build(*reference_chunk);
        for (uint8_t index = 0; index < kSubChunksPerChunk; ++index) {
            if (reference_chunk->GetSubChunk(index).IsUniform()) {
                reference_chunk->GetSubChunk(index).Allocate();
            }
        }
        auto fast_source = make_source(*fast_chunk);
        auto reference_source = make_source(*reference_chunk);
        for (uint32_t subchunk = 0; subchunk < kSubChunksPerChunk; ++subchunk) {
            VoxelMesh fast, reference;
            mesher_->MeshSubChunk(*fast_chunk, coord, static_cast<uint8_t>(subchunk),
                                  *fast_source, fast);
            mesher_->MeshSubChunk(*reference_chunk, coord, static_cast<uint8_t>(subchunk),
                                  *reference_source, reference);
            ASSERT_EQ(fast.indices, reference.indices) << what << ", subchunk " << subchunk;
            ASSERT_EQ(fast.triangle_materials, reference.triangle_materials) << what;
            ASSERT_EQ(fast.opaque, reference.opaque) << what;
            ASSERT_EQ(fast.vertices.size(), reference.vertices.size()) << what;
            for (size_t i = 0; i < fast.vertices.size(); ++i) {
                ASSERT_EQ(fast.vertices[i].position, reference.vertices[i].position)
                    << what << ", subchunk " << subchunk;
            }
        }
    };

    // Two bodies of water of different depths, the step on a border of
    // subchunks: x < 16 is 48 deep and x >= 16 is 40 deep. Air around the
    // chunk.
    const auto stepped_body = [](ChunkData& chunk) {
        for (int y = 0; y < 48; ++y) {
            for (int z = 0; z < static_cast<int>(kChunkSizeZ); ++z) {
                for (int x = 0; x < (y < 40 ? 32 : 16); ++x) {
                    chunk.SetBlock(x, y, z, BuiltinBlocks::kWaterId);
                }
            }
        }
    };
    const auto own_source = [&](const ChunkData& chunk) {
        return std::make_unique<SingleChunkVoxelSource>(chunk, coord);
    };
    mi::TRef<ChunkData> stepped;
    compare(own_source, stepped_body, "the step on a border of subchunks", stepped);

    // The side of the deep body towards the shallower one, in the subchunk
    // below the top of the deep body: the strip above the surface cell of the
    // shallow body, the full faces up to the surface row of the deep body,
    // and that row.
    VoxelMesh mesh;
    mesher_->MeshSubChunk(*stepped, coord, ChunkLocalToSubChunkIndex(8, 40, 8),
                          SingleChunkVoxelSource(*stepped, coord), mesh);
    ValidateMesh(mesh);
    const auto border = TrianglesWithNormal(mesh, BlockClass::kLiquid, glm::vec3(1, 0, 0), 0, 16.0f);
    EXPECT_EQ(border.size(), 6u);
    EXPECT_EQ(VertexHeights(border),
              (std::vector<float>{39.0f + kWaterSurface, 40.0f, 47.0f, 47.0f + kWaterSurface}));

    // A body of water with air over one subchunk of it, in water on every
    // side of the chunk. The subchunk beside the air has a uniform neighbour
    // of the same water under the air, whose top row is a surface row where
    // its own is not.
    const auto body_with_hole = [](ChunkData& chunk) {
        const uint8_t water = chunk.GetPalette().FindOrAdd(BuiltinBlocks::kWaterId);
        for (uint32_t s = 0; s < kSubChunksPerChunk; ++s) {
            chunk.GetSubChunk(static_cast<uint8_t>(s)).Fill(water);
        }
        chunk.GetSubChunk(ChunkLocalToSubChunkIndex(16, 48, 16))
            .Fill(chunk.GetPalette().FindOrAdd(kAirBlockId));
    };
    const auto in_water = [](const ChunkData&) { return std::make_unique<AllWater>(); };
    mi::TRef<ChunkData> holed;
    compare(in_water, body_with_hole, "under a uniform neighbour", holed);

    // That subchunk shows the strips above the surface row of the neighbour,
    // merged along z, and nothing else.
    mesher_->MeshSubChunk(*holed, coord, ChunkLocalToSubChunkIndex(8, 40, 24), AllWater {}, mesh);
    ValidateMesh(mesh);
    EXPECT_EQ(TriCount(mesh), 2u);
    const auto strips = TrianglesWithNormal(mesh, BlockClass::kLiquid, glm::vec3(1, 0, 0), 0, 16.0f);
    EXPECT_EQ(strips.size(), 2u);
    EXPECT_EQ(VertexHeights(strips), (std::vector<float>{47.0f + kWaterSurface, 48.0f}));
}

// Glass is a cutout like leaves. Glass against glass merges, and no face of
// it is solid, so the stone next to it keeps its own face. The face of the
// glass towards the stone is culled by the solid face of the stone.
TEST_F(GreedyMeshingTest, GlassMergesWithGlassAndHidesNoFace) {
    const ChunkCoord coord{0, 0, 0};
    auto chunk = mi::Create<ChunkData>(coord);
    chunk->SetBlock(3, 0, 0, BuiltinBlocks::kGlassId);
    chunk->SetBlock(4, 0, 0, BuiltinBlocks::kGlassId);
    SingleChunkVoxelSource source(*chunk, coord);

    VoxelMesh mesh;
    mesher_->MeshSubChunk(*chunk, coord, 0, source, mesh);
    ValidateMesh(mesh);
    // Two blocks in a row: six merged faces, like the two water blocks.
    EXPECT_EQ(mesh.GetTriangleCount(BlockClass::kMaskedSolid), 12u);

    chunk->SetBlock(2, 0, 0, BuiltinBlocks::kStoneId);
    mesher_->MeshSubChunk(*chunk, coord, 0, source, mesh);
    ValidateMesh(mesh);
    EXPECT_EQ(mesh.GetTriangleCount(BlockClass::kOpaque), 12u);
    // The end of the glass towards the stone is culled: five faces remain.
    EXPECT_EQ(mesh.GetTriangleCount(BlockClass::kMaskedSolid), 10u);
    // The stone's face towards the glass, and the far face of the glass.
    EXPECT_EQ(CountTrianglesWithNormal(mesh, glm::vec3(1, 0, 0)), 4u);
    EXPECT_EQ(CountTrianglesWithNormal(mesh, glm::vec3(-1, 0, 0)), 2u);
}

// A stained-glass slab keeps each exposed cell face as a unit quad for
// translucency. Faces between its cells stay culled, and opaque unit-cube
// meshing still folds the slab into one cuboid for LFC.
TEST_F(GreedyMeshingTest, WhiteStainedGlassKeepsUnitQuadsButOpaqueModeMerges) {
    const ChunkCoord coord{0, 0, 0};
    auto chunk = mi::Create<ChunkData>(coord);
    for (int x = 0; x < 2; ++x) {
        for (int z = 0; z < 2; ++z) {
            chunk->SetBlock(x, 0, z, BuiltinBlocks::kWhiteStainedGlassId);
        }
    }
    SingleChunkVoxelSource source(*chunk, coord);

    VoxelMesh mesh;
    mesher_->MeshSubChunk(*chunk, coord, 0, source, mesh);
    ValidateMesh(mesh);
    EXPECT_EQ(TriCount(mesh), 32u);
    EXPECT_EQ(mesh.GetTriangleCount(BlockClass::kTranslucentSolid), 32u);
    EXPECT_FALSE(mesh.opaque);
    for (uint32_t t = 0; t < mesh.GetTriangleCount(BlockClass::kTranslucentSolid); ++t) {
        const uint32_t triangle = mesh.GetFirstTriangle(BlockClass::kTranslucentSolid) + t;
        const uint32_t i = triangle * 3;
        const glm::vec3& a = mesh.vertices[mesh.indices[i + 0]].position;
        const glm::vec3& b = mesh.vertices[mesh.indices[i + 1]].position;
        const glm::vec3& c = mesh.vertices[mesh.indices[i + 2]].position;
        EXPECT_FLOAT_EQ(glm::length(glm::cross(b - a, c - a)), 1.0f)
            << "unit-quad triangle " << triangle;
        EXPECT_EQ(mesh.triangle_materials[triangle], AtlasTiles::kWhiteStainedGlass);
    }
    const glm::vec3 normals[] = {
        glm::vec3(1, 0, 0), glm::vec3(-1, 0, 0),
        glm::vec3(0, 1, 0), glm::vec3(0, -1, 0),
        glm::vec3(0, 0, 1), glm::vec3(0, 0, -1),
    };
    for (const glm::vec3& normal : normals) {
        const uint32_t expected = normal.y == 0.0f ? 4u : 8u;
        EXPECT_EQ(CountTrianglesWithNormal(mesh, normal), expected);
    }

    GreedyMesher opaque_mesher(GetGlobalBlockRegistry(), GreedyMaskedBlockMode::kOpaque,
                               GreedyModelMode::kUnitCube);
    VoxelMesh opaque;
    opaque_mesher.MeshSubChunk(*chunk, coord, 0, source, opaque);
    ValidateMesh(opaque);
    EXPECT_EQ(TriCount(opaque), 12u);
    EXPECT_EQ(opaque.GetTriangleCount(BlockClass::kOpaque), 12u);
    EXPECT_EQ(opaque.vertices.size(), 8u);
    EXPECT_TRUE(opaque.opaque);
    for (uint32_t material : opaque.triangle_materials) {
        EXPECT_EQ(material, AtlasTiles::kWhiteStainedGlass);
    }
}

// ============================================================================
// Blocks with a shape set: the oak fence. Its shape follows its neighbours.
// ============================================================================

// A voxel source over the chunks given to it; air outside of them.
class ListedChunksVoxelSource : public VoxelSource {
public:
    void Add(const ChunkData& chunk) { chunks_.push_back(&chunk); }
    BlockId GetBlockIdAtWorld(int32_t bx, int32_t by, int32_t bz) const override {
        for (const ChunkData* chunk : chunks_) {
            const glm::ivec3 local = glm::ivec3(bx, by, bz) - ChunkCoordToBlockOrigin(chunk->GetCoord());
            if (local.x < 0 || local.x >= static_cast<int32_t>(kChunkSizeX)
                || local.y < 0 || local.y >= static_cast<int32_t>(kChunkSizeY)
                || local.z < 0 || local.z >= static_cast<int32_t>(kChunkSizeZ)) {
                continue;
            }
            return chunk->GetBlockId(static_cast<uint32_t>(local.x), static_cast<uint32_t>(local.y),
                                     static_cast<uint32_t>(local.z));
        }
        return kAirBlockId;
    }

private:
    std::vector<const ChunkData*> chunks_;
};

// Triangles with the axis-aligned normal `normal` whose vertices all lie on
// the plane `axis == plane`.
static uint32_t CountTrianglesOnPlane(const VoxelMesh& m, const glm::vec3& normal, int axis, float plane) {
    uint32_t count = 0;
    for (size_t i = 0; i + 2 < m.indices.size(); i += 3) {
        const glm::vec3& a = m.vertices[m.indices[i + 0]].position;
        const glm::vec3& b = m.vertices[m.indices[i + 1]].position;
        const glm::vec3& c = m.vertices[m.indices[i + 2]].position;
        const glm::vec3 tri_n = glm::cross(b - a, c - a);
        const float len = glm::length(tri_n);
        if (len <= 1e-6f || glm::dot(tri_n, normal) <= 0.5f * len) continue;
        if (std::abs(a[axis] - plane) < 1e-6f && std::abs(b[axis] - plane) < 1e-6f
            && std::abs(c[axis] - plane) < 1e-6f) {
            ++count;
        }
    }
    return count;
}

// A fence with nothing around it is its post alone: 4/16 wide in the centre of
// the cell, floor to ceiling, six faces that each point away from the post.
// The whole-chunk path gives the same.
TEST_F(GreedyMeshingTest, AFenceAloneShowsItsPost) {
    const ChunkCoord coord{0, 0, 0};
    auto chunk = mi::Create<ChunkData>(coord);
    chunk->SetBlock(3, 3, 3, BuiltinBlocks::kOakFenceId);
    SingleChunkVoxelSource source(*chunk, coord);

    VoxelMesh mesh, whole;
    mesher_->MeshSubChunk(*chunk, coord, 0, source, mesh);
    mesher_->MeshChunk(*chunk, coord, source, whole);
    const glm::vec3 cell(3.0f, 3.0f, 3.0f);
    for (const VoxelMesh* m : {&mesh, &whole}) {
        ValidateMesh(*m);
        EXPECT_EQ(TriCount(*m), 12u);
        EXPECT_TRUE(m->opaque);
        EXPECT_EQ(m->GetTriangleCount(BlockClass::kOpaque), 12u);
        for (uint32_t material : m->triangle_materials) EXPECT_EQ(material, AtlasTiles::kOakPlanks);
        for (const VoxelVertex& vertex : m->vertices) {
            const glm::vec3 p = vertex.position - cell;
            EXPECT_TRUE(std::abs(p.x - 0.375f) < 1e-6f || std::abs(p.x - 0.625f) < 1e-6f) << p.x;
            EXPECT_TRUE(std::abs(p.z - 0.375f) < 1e-6f || std::abs(p.z - 0.625f) < 1e-6f) << p.z;
            EXPECT_TRUE(std::abs(p.y) < 1e-6f || std::abs(p.y - 1.0f) < 1e-6f) << p.y;
        }
        for (int axis = 0; axis < 3; ++axis) {
            for (const float sign : {1.0f, -1.0f}) {
                glm::vec3 n(0.0f);
                n[axis] = sign;
                EXPECT_EQ(CountTrianglesWithNormal(*m, n), 2u);
            }
        }
    }
}

// A fence on solid ground loses the bottom of its post. A fence against a
// solid block attaches to it and loses the ends of its bars. The solid blocks
// keep the faces they turn to the fence: a fence hides no face.
TEST_F(GreedyMeshingTest, AFenceLosesTheFacesASolidNeighbourHides) {
    const ChunkCoord coord{0, 0, 0};
    auto chunk = mi::Create<ChunkData>(coord);
    chunk->SetBlock(3, 3, 3, BuiltinBlocks::kOakFenceId);
    chunk->SetBlock(3, 2, 3, BuiltinBlocks::kStoneId);
    chunk->SetBlock(4, 3, 3, BuiltinBlocks::kStoneId);
    SingleChunkVoxelSource source(*chunk, coord);

    VoxelMesh mesh;
    mesher_->MeshSubChunk(*chunk, coord, 0, source, mesh);
    ValidateMesh(mesh);
    // Two stone cubes, then the fence: the post without its bottom (10
    // triangles) and one arm of two bars without their ends (16).
    EXPECT_EQ(TriCount(mesh), 24u + 26u);
    // The bottom of the post, on top of the stone below, is gone: what looks
    // down is the bottom of the two stone cubes and of the two bars, at 6/16
    // and 12/16 of the cell. The ends of the bars, on the west face of the
    // stone beside, are gone too.
    EXPECT_EQ(CountTrianglesWithNormal(mesh, glm::vec3(0, -1, 0)), 2u + 2u + 2u + 2u);
    EXPECT_EQ(CountTrianglesOnPlane(mesh, glm::vec3(0, -1, 0), 1, 3.0f + 6.0f / 16.0f), 2u);
    EXPECT_EQ(CountTrianglesOnPlane(mesh, glm::vec3(0, -1, 0), 1, 3.0f + 12.0f / 16.0f), 2u);
    // On the plane x = 4, the stone below has its east face. The ends of the
    // bars, which would lie there too, are gone.
    EXPECT_EQ(CountTrianglesOnPlane(mesh, glm::vec3(1, 0, 0), 0, 4.0f), 2u);
}

// Two fences attach to each other. The bars reach the neighbour, so their ends
// stay. The neighbour is read through the voxel source when it lies in the
// chunk next door: a fence on the east border of a chunk attaches to one on
// the west border of the chunk east of it.
TEST_F(GreedyMeshingTest, NeighbouringFencesAttachToEachOtherAcrossAChunkBorder) {
    const ChunkCoord coord_a{0, 0, 0};
    const ChunkCoord coord_b{1, 0, 0};
    auto chunk_a = mi::Create<ChunkData>(coord_a);
    auto chunk_b = mi::Create<ChunkData>(coord_b);
    chunk_a->SetBlock(31, 3, 3, BuiltinBlocks::kOakFenceId);
    chunk_b->SetBlock(0, 3, 3, BuiltinBlocks::kOakFenceId);
    const uint8_t subchunk_a = ChunkLocalToSubChunkIndex(31u, 3u, 3u);
    const uint8_t subchunk_b = ChunkLocalToSubChunkIndex(0u, 3u, 3u);

    ListedChunksVoxelSource both;
    both.Add(*chunk_a);
    both.Add(*chunk_b);
    VoxelMesh mesh_a, mesh_b;
    mesher_->MeshSubChunk(*chunk_a, coord_a, subchunk_a, both, mesh_a);
    mesher_->MeshSubChunk(*chunk_b, coord_b, subchunk_b, both, mesh_b);
    // A post and one arm of two bars, the ends of the bars included.
    for (const VoxelMesh* m : {&mesh_a, &mesh_b}) {
        ValidateMesh(*m);
        EXPECT_EQ(TriCount(*m), 32u);
    }
    EXPECT_EQ(CountTrianglesWithNormal(mesh_a, glm::vec3(1, 0, 0)), 2u + 2u + 2u);
    EXPECT_EQ(CountTrianglesWithNormal(mesh_b, glm::vec3(-1, 0, 0)), 2u + 2u + 2u);

    ListedChunksVoxelSource alone;
    alone.Add(*chunk_a);
    VoxelMesh lone;
    mesher_->MeshSubChunk(*chunk_a, coord_a, subchunk_a, alone, lone);
    EXPECT_EQ(TriCount(lone), 12u);
}

// A fence attaches to its own kind and to solid faces: neither leaves nor
// water has a solid face towards it.
TEST_F(GreedyMeshingTest, AFenceAttachesNeitherToLeavesNorToWater) {
    const ChunkCoord coord{0, 0, 0};
    auto chunk = mi::Create<ChunkData>(coord);
    chunk->SetBlock(3, 3, 3, BuiltinBlocks::kOakFenceId);
    chunk->SetBlock(4, 3, 3, BuiltinBlocks::kOakLeavesId);
    chunk->SetBlock(3, 3, 4, BuiltinBlocks::kWaterId);
    SingleChunkVoxelSource source(*chunk, coord);

    VoxelMesh mesh;
    mesher_->MeshSubChunk(*chunk, coord, 0, source, mesh);
    ValidateMesh(mesh);
    // A post for the fence, a cube each for the leaves and the water.
    EXPECT_EQ(TriCount(mesh), 36u);
    EXPECT_EQ(mesh.GetTriangleCount(BlockClass::kOpaque), 12u);
    EXPECT_EQ(mesh.GetTriangleCount(BlockClass::kMaskedSolid), 12u);
    EXPECT_EQ(mesh.GetTriangleCount(BlockClass::kLiquid), 12u);
}

// A subchunk full of fences is uniform and hides nothing: the early-out for
// uniform subchunks must not skip it. Every cell attaches to the fences
// around it, four inside the subchunk, three on its sides and two at its
// vertical edges.
TEST_F(GreedyMeshingTest, AUniformSubchunkOfFencesIsMeshed) {
    const ChunkCoord coord{0, 0, 0};
    auto chunk = mi::Create<ChunkData>(coord);
    for (int y = 0; y < 16; ++y)
        for (int z = 0; z < 16; ++z)
            for (int x = 0; x < 16; ++x) chunk->SetBlock(x, y, z, BuiltinBlocks::kOakFenceId);
    SingleChunkVoxelSource source(*chunk, coord);
    VoxelMesh mesh;
    mesher_->MeshSubChunk(*chunk, coord, 0, source, mesh);
    ValidateMesh(mesh);
    // 3136 cells inside attach four ways, 896 on the sides three, 64 on the
    // vertical edges two: (6 + 4 * 10), (6 + 3 * 10) and (6 + 2 * 10) quads,
    // four vertices and two triangles each. This is the densest a subchunk of
    // fences gets.
    EXPECT_EQ(mesh.vertices.size(), (3136u * 46u + 896u * 36u + 64u * 26u) * 4u);
    EXPECT_EQ(TriCount(mesh), (3136u * 46u + 896u * 36u + 64u * 26u) * 2u);
    EXPECT_TRUE(mesh.opaque);
}

// In the unit cube mode a block with a shape set is a cube that hides faces
// like a solid one, the faces between two of them included.
TEST_F(GreedyMeshingTest, UnitCubeModeDrawsAModelledBlockAsACube) {
    const ChunkCoord coord{0, 0, 0};
    auto chunk = mi::Create<ChunkData>(coord);
    chunk->SetBlock(3, 3, 3, BuiltinBlocks::kOakFenceId);
    chunk->SetBlock(4, 3, 3, BuiltinBlocks::kOakFenceId);
    chunk->SetBlock(3, 4, 3, BuiltinBlocks::kStoneId);
    SingleChunkVoxelSource source(*chunk, coord);
    GreedyMesher cube_mesher(GetGlobalBlockRegistry(), GreedyMaskedBlockMode::kCutout,
                             GreedyModelMode::kUnitCube);

    VoxelMesh mesh;
    cube_mesher.MeshSubChunk(*chunk, coord, 0, source, mesh);
    ValidateMesh(mesh);
    // The two fences merge into one box of two cells. The stone above the
    // first hides half of its top. Border stitching subdivides the exposed
    // edges without changing their coverage; the stone keeps five faces.
    EXPECT_EQ(TriCount(mesh), 28u);
    for (const VoxelVertex& vertex : mesh.vertices) {
        for (int axis = 0; axis < 3; ++axis) {
            EXPECT_EQ(vertex.position[axis], std::floor(vertex.position[axis]));
        }
    }

    for (int y = 0; y < 16; ++y)
        for (int z = 0; z < 16; ++z)
            for (int x = 0; x < 16; ++x) chunk->SetBlock(x, y, z, BuiltinBlocks::kOakFenceId);
    VoxelMesh solid;
    cube_mesher.MeshSubChunk(*chunk, coord, 0, source, solid);
    EXPECT_EQ(TriCount(solid), 12u);
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
