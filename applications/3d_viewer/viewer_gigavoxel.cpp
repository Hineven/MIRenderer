/*
 * Created: 2026/06/15
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "viewer_gigavoxel.h"

#include <algorithm>
#include <vector>

#include "gigavoxel_bridge/gigavoxel_bridge.h"
#include "renderer/mi_giga_voxel.h"
#include "renderer/mi_renderer.h"
#include "renderer/mi_texture.h"
#include "rhi/rhi.h"

#include "registry/block_registry.h"
#include "world/types.h"
#include "world/world_data.h"
#include "worldgen/simple_terrain_worldgen.h"
#include "meshing/chunk_meshing_context.h"
#include "meshing/types.h"

#include <core/pixel_format.h>
#include <core/task.h>

MI_NAMESPACE_BEGIN

namespace {

// ---- Config for the bring-up terrain --------------------------------------
// A small XZ grid with two rendered vertical layers, enough to cover the simple
// terrain generator's default 64 +/- 32m height range. Generate a one-chunk halo
// so every rendered chunk has the six face neighbors required for meshing.
constexpr int kBringUpChunkRadius = 7;
constexpr int kBringUpChunkCountY = 2;
constexpr int kBringUpGenerationRadius = kBringUpChunkRadius + 1;
constexpr int kBringUpGenerationCountY = kBringUpChunkCountY + 1;

} // namespace

mi::TRef<GigaVoxelInstance> CreateGigaVoxelBringUp(
    Scene * scene,
    DeviceBindlessResourceAllocator * allocator
) {
    if (!scene || !allocator) return {};

    // macromc modules all live in the single macromc:: namespace now.
    using namespace macromc;

    // 1. Ensure builtin blocks are registered (idempotent enough for bring-up).
    MACROMC_REGISTRY_NAMESPACE::GetGlobalBlockRegistry().RegisterBuiltinBlocks();

    // 2. Build a small voxel world with the simple terrain worldgen.
    WorldData world;
    auto shell = world.CreateShell(ShellCategory::kTerrain);
    world.SetPrimaryShell(shell->GetId());

    SimpleTerrainWorldgen worldgen(1337u);
    ChunkCoord camera_chunk {0, 0, 0};
    for (int cy = 0; cy < kBringUpGenerationCountY; ++cy) {
        for (int cz = -kBringUpGenerationRadius; cz <= kBringUpGenerationRadius; ++cz) {
            for (int cx = -kBringUpGenerationRadius; cx <= kBringUpGenerationRadius; ++cx) {
                ChunkCoord coord {cx, cy, cz};
                auto chunk = mi::Create<ChunkData>(coord);
                worldgen.GenerateChunk(shell.Raw(), coord, chunk.Raw());
                shell->SetChunk(coord, chunk);
            }
        }
    }

    // 3. Mesh every registered chunk through the neighbor-aware context.
    //    The viewer's TaskGraph runs with 0 worker threads, so RequestMesh
    //    executes synchronously on the current thread; WaitForTask is a no-op
    //    but keeps the pattern explicit.
    auto ctx = ChunkMeshingContext::Create(MACROMC_REGISTRY_NAMESPACE::GetGlobalBlockRegistry());
    for (const auto & [coord, chunk] : shell->GetAllChunks()) {
        ctx->RegisterChunk(coord, chunk);
    }
    for (const auto & [coord, chunk] : shell->GetAllChunks()) {
        if (coord.y >= kBringUpChunkCountY ||
            coord.x < -kBringUpChunkRadius || coord.x > kBringUpChunkRadius ||
            coord.z < -kBringUpChunkRadius || coord.z > kBringUpChunkRadius) {
            continue;
        }
        auto task = ctx->RequestMesh(coord, camera_chunk);
        if (task) mi::TaskGraph::Get().WaitForTask(task);
    }

    // 4. Build the placeholder atlas and the GigaVoxel asset.
    //    The atlas is a global config shared by all GigaVoxel assets; set it
    //    once here (app init would do this in the real macromc app).
    auto atlas = macromc::BuildPlaceholderAtlas();
    GigaVoxel::SetGlobalAtlas(atlas);
    auto gv = GigaVoxel::Create();

    // 5. Flatten each chunk's mesh and upload it to the asset as a heap-backed
    //    chunk (O(1) alloc + incremental GPU upload). Chunk id = packed coord.
    for (const auto & [coord, chunk] : shell->GetAllChunks()) {
        auto result = ctx->GetResult(coord);
        if (!result) continue;
        auto flat = macromc::FlattenChunkMesh(result);
        if (flat.vertices.empty() || flat.indices.empty()) continue;
        auto chunk_id = macromc::EncodeGigaVoxelChunkId(coord);
        mi::GigaVoxelChunkCoord gv_coord{coord.x, coord.y, coord.z};
        gv->UploadChunk_Async(
            chunk_id, gv_coord,
            std::move(flat.subchunk_vertex_offsets),
            std::move(flat.subchunk_index_offsets),
            std::move(flat.subchunk_metadata),
            std::move(flat.vertices),
            std::move(flat.indices),
            std::move(flat.triangle_materials)
        );
    }


    if (gv->IsEmpty()) {
        MI_WARN("GigaVoxel bring-up produced no geometry; skipping instance creation.");
        return {};
    }

    // 6. Build per-chunk BLAS + refresh header (sync wrapper for bring-up).
    gv->UpdateOnDevice(allocator);

    const int grid_extent = 2 * kBringUpChunkRadius + 1;
    const uint32_t vtx_count = gv->GetGeometryHeap() ? static_cast<uint32_t>(gv->GetGeometryHeap()->GetVertexHighWatermark()) : 0u;
    const uint32_t idx_count = gv->GetGeometryHeap() ? static_cast<uint32_t>(gv->GetGeometryHeap()->GetIndexHighWatermark()) : 0u;

    // 7. Build the instance (owns the asset) and register it into the scene.
    auto inst = GigaVoxelInstance::Create(scene, gv, Transform{});
    if (!inst) {
        MI_WARN("GigaVoxelInstance creation failed during bring-up.");
        return {};
    }
    MI_INFO("GigaVoxel bring-up: created terrain over {}x{}x{} chunks, {} vertices / {} indices.",
            grid_extent, kBringUpChunkCountY, grid_extent, vtx_count, idx_count);
    return inst;
}

MI_NAMESPACE_END
