/*
 * Created: 2026/06/15
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "viewer_gigavoxel.h"

#include <algorithm>
#include <unordered_map>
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
    DeviceBindlessResourceAllocator * allocator,
    bool use_tfc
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
    //    The mesh tasks read copies that the chunk read stage makes of the
    //    shell. The viewer's TaskGraph runs with 0 worker threads, so
    //    RequestMesh executes synchronously on the current thread; WaitForTask is a
    //    no-op but keeps the pattern explicit.
    auto reads = mi::Create<ChunkReadStage>(
        [&shell](const ChunkCoord & coord) { return shell->GetChunk(coord); });
    auto ctx = ChunkMeshingContext::Create(MACROMC_REGISTRY_NAMESPACE::GetGlobalBlockRegistry(), reads.Raw());
    for (const auto & [coord, chunk] : shell->GetAllChunks()) {
        ctx->RegisterChunk(coord);
    }
    // A mesh is asked for with its whole neighbourhood, so every chunk is
    // registered first.
    for (const auto & [coord, chunk] : shell->GetAllChunks()) {
        ctx->RequestChunkReads(coord);
    }
    // Every chunk of the scene is copied before the first mesh reads one.
    reads->Publish(shell->GetChunkCount() + 1);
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
        if (use_tfc) {
            gv->UploadTFC_Async(
                chunk_id, gv_coord,
                flat.subchunk_vertex_offsets,
                flat.subchunk_index_offsets,
                flat.subchunk_metadata,
                flat.vertices,
                flat.indices,
                flat.triangle_materials
            );
        } else {
            gv->UploadChunk_Async(
                chunk_id, gv_coord,
                flat.subchunk_vertex_offsets,
                flat.subchunk_index_offsets,
                flat.subchunk_metadata,
                flat.vertices,
                flat.indices,
                flat.triangle_materials
            );
        }
    }


    if (gv->IsEmpty()) {
        MI_WARN("GigaVoxel bring-up produced no geometry; skipping instance creation.");
        return {};
    }

    // 6. Build per-chunk BLAS + refresh header (sync wrapper for bring-up).
    gv->UpdateOnDevice(allocator);

    if (use_tfc) {
        std::unordered_map<uint32_t, uint32_t> partition_members;
        bool valid = true;
        for (const auto & [id, handle] : gv->GetChunkHandles()) {
            const auto info = gv->GetChunkDebugInfo(id);
            if (!info.valid || info.representation != GigaVoxelChunkRepresentation::kTFC ||
                info.residency != GigaVoxelChunkResidency::kCold) {
                MI_WARN("Invalid TFC debug state for chunk {}.", id);
                valid = false;
                continue;
            }
            ++partition_members[info.partition_id];
        }
        for (const auto & [partition, count] : partition_members) {
            if (count > 64) {
                MI_WARN("TFC partition {} contains {} chunks (maximum is 64).", partition, count);
                valid = false;
            }
        }
        if (!valid || partition_members.size() != gv->GetTFCPartitionGroupCount()) {
            MI_WARN("TFC partition diagnostics do not match the live group set.");
            return {};
        }
    }

    const int grid_extent = 2 * kBringUpChunkRadius + 1;
    const uint32_t vtx_count = gv->GetGeometryHeap() ? static_cast<uint32_t>(gv->GetGeometryHeap()->GetVertexHighWatermark()) : 0u;
    const uint32_t idx_count = gv->GetGeometryHeap() ? static_cast<uint32_t>(gv->GetGeometryHeap()->GetIndexHighWatermark()) : 0u;

    // 7. Build the instance (owns the asset) and register it into the scene.
    auto inst = GigaVoxelInstance::Create(scene, gv, Transform{});
    if (!inst) {
        MI_WARN("GigaVoxelInstance creation failed during bring-up.");
        return {};
    }
    MI_INFO("GigaVoxel bring-up ({}): created terrain over {}x{}x{} chunks, {} vertices / {} indices, {} TFC partition groups.",
            use_tfc ? "TFC" : "VC", grid_extent, kBringUpChunkCountY, grid_extent,
            vtx_count, idx_count, use_tfc ? gv->GetTFCPartitionGroupCount() : 0);
    return inst;
}

mi::TRef<GigaVoxelInstance> CreateGigaVoxelLFCTest(
    Scene * scene, DeviceBindlessResourceAllocator * allocator) {
    if (!scene || !allocator) return {};

    const auto make_cube = [](const glm::vec3 & extent, uint32_t rgb) {
        GigaVoxelHostMesh mesh;
        mesh.subchunk_vertex_offsets = {0};
        mesh.subchunk_index_offsets = {0};
        mesh.subchunk_metadata = {{0u, 1u}};
        const float x = extent.x, y = extent.y, z = extent.z;
        mesh.vertices = {
            {glm::vec3(0, 0, 0)}, {glm::vec3(x, 0, 0)}, {glm::vec3(x, y, 0)}, {glm::vec3(0, y, 0)},
            {glm::vec3(0, 0, z)}, {glm::vec3(x, 0, z)}, {glm::vec3(x, y, z)}, {glm::vec3(0, y, z)}
        };
        mesh.indices = {
            0, 5, 4, 0, 1, 5, // -Y
            2, 7, 6, 2, 3, 7, // +Y
            0, 2, 1, 0, 3, 2, // -Z
            4, 5, 6, 4, 6, 7, // +Z
            0, 4, 7, 0, 7, 3, // -X
            1, 2, 6, 1, 6, 5  // +X
        };
        mesh.triangle_materials.assign(12, PackGigaVoxelLFCDirectColor(
            (rgb >> 16) & 0xFFu, (rgb >> 8) & 0xFFu, rgb & 0xFFu));
        return mesh;
    };

    auto gv = GigaVoxel::Create();
    GigaVoxelLFCStreamingConfig config;
    config.raster_split_distances.fill(0.0f);
    config.rt_split_distances.fill(0.0f);
    config.raster_node_screen_size = config.rt_node_screen_size = 0.0f;
    config.raster_split_distances[2] = 180.0f;
    config.raster_split_distances[1] = 90.0f;
    config.rt_split_distances[2] = 100.0f;
    config.rt_split_distances[1] = 50.0f;
    config.raster_hysteresis = config.rt_hysteresis = 12.0f;
    gv->SetLFCStreamingConfig(config);

    const auto add_node = [&](GigaVoxelLFCNodeKey key, uint32_t child_mask,
                              const glm::vec3 & extent, uint32_t color) {
        GigaVoxelLFCNodeDesc desc;
        desc.child_mask = child_mask;
        desc.source_revision = 1;
        if (!gv->RegisterLFCNode(key, desc)) return false;
        return gv->UploadLFC_Async(key, make_cube(extent, color)) == GigaVoxelUpdateResult::kSuccess;
    };

    for (int z = 0; z < 4; ++z) {
        for (int x = 0; x < 4; ++x) {
            if (!add_node({{x, 0, z}, 0}, 0, {32, 64, 32}, 0x50B060)) return {};
        }
    }
    for (int z = 0; z < 2; ++z) {
        for (int x = 0; x < 2; ++x) {
            if (!add_node({{x * 2, 0, z * 2}, 1}, 0x33, {64, 64, 64}, 0xD09040)) return {};
        }
    }
    if (!add_node({{0, 0, 0}, 2}, 0x33, {128, 64, 128}, 0x8060C0)) return {};
    // This node sits behind the initial camera. It must remain in the RT set.
    if (!add_node({{0, 0, -8}, 0}, 0, {32, 64, 32}, 0xC05050)) return {};

    auto instance = GigaVoxelInstance::Create(scene, gv, Transform{});
    if (!instance) return {};
    MI_INFO("GigaVoxel LFC test: 16 leaves, 4 parents, 1 root and 1 off-axis RT node created.");
    return instance;
}

MI_NAMESPACE_END
