/*
 * Created: 2026/11/10
 * Author:  hineven
 * See LICENSE for licensing.
 */

// =============================================================================
// macro_terrain_worldgen.h — Layer 3 of 3: voxel chunk generator.
//
// Implements the existing Worldgen interface on top of the meso tile cache:
// each 32x32x64 chunk reads its 32x32 column samples (surface height, water
// level) from the shared 512m tile, resolves the strata (bedrock / lithology /
// soil / surface cover), and fills only the vertical intersection. Fully
// submerged, fully underground and fully airborne sections take the ChunkData
// Fill fast path, so the common vertical chunks cost one palette write.
//
// Contract:
//   - GenerateChunk runs on worker threads; it only writes out_data and reads
//     immutable macro data plus the thread-safe tile cache.
//   - The macro data must be ready before the first call. The app gates this
//     with MacroTerrainWorldgen::WaitReady(); calling GenerateChunk earlier
//     blocks until the shared data is published.
//   - Deterministic: identical (seed, coord) always yields identical blocks.
// =============================================================================

#ifndef MACROMC_WORLDGEN_MACRO_TERRAIN_WORLDGEN_H
#define MACROMC_WORLDGEN_MACRO_TERRAIN_WORLDGEN_H

#include "worldgen/worldgen.h"
#include "worldgen/macro_terrain.h"
#include "worldgen/meso_tile.h"
#include "registry/block_registry.h"
#include <chrono>
#include <future>
#include <memory>
#include <mutex>

MACROMC_WORLDGEN_NAMESPACE_BEGIN

class ChunkArchive;

class MacroTerrainWorldgen : public Worldgen {
public:
    // Takes ownership of pre-generated macro data (offline tool / cache load).
    explicit MacroTerrainWorldgen(std::shared_ptr<const MacroTerrainData> macro,
                                  size_t tile_cache_capacity = 256);

    // Deferred startup for app members constructed before the TaskGraph exists:
    // call Initialize once the task system is up. It kicks generation (or cache
    // load) on the TaskGraph; GenerateChunk blocks until the data is published.
    MacroTerrainWorldgen() = default;
    // The archive is the world save: macro terrain is loaded from it (validated
    // by config hash) or generated and saved back. nullptr disables persistence
    // (generation only). The archive must already be open.
    void Initialize(const MacroTerrainConfig& config, ChunkArchive* archive,
                    size_t tile_cache_capacity = 256);

    ~MacroTerrainWorldgen() override;

    void GenerateChunk(MACROMC_WORLD_NAMESPACE::WorldShellData* shell,
                       const MACROMC_WORLD_NAMESPACE::ChunkCoord& coord,
                       MACROMC_WORLD_NAMESPACE::ChunkData* out_data) override;

    // Placeholder structure: one oak tree with its trunk on the ground at the
    // world origin, written into every chunk that intersects it. The ground
    // height comes from the height field, so each chunk derives the same tree
    // on its own.
    void GenerateOriginTree(const MACROMC_WORLD_NAMESPACE::ChunkCoord& coord,
                            MACROMC_WORLD_NAMESPACE::ChunkData* out_data);

    // Provisional coarse geometry for LFCGenerationService's far-field LOD
    // nodes. Fills out_data's standard 32x64x32 lattice as one level-
    // `lod_level` node anchored at `base_leaf_coord`, the minimum-corner leaf
    // chunk of the region: horizontal cells are 2^lod_level meters, vertical
    // cells 2^min(lod_level, full-height level) meters, where the full-height
    // level (6 for the current 4096m world) is derived from world constants.
    // From that level on a node spans the whole world column and
    // base_leaf_coord.y must be 0. Negative X/Z coordinates are valid.
    //
    // Contract:
    //   - Derived preview only, never chunk truth: exact GenerateChunk data
    //     always supersedes it, and nothing gameplay-facing may read it.
    //   - Same MacroTerrain/Meso data and material/strata rules as
    //     GenerateChunk, but sampled once per cell center, with slope
    //     differenced at the cell scale. Strata thinner than one cell
    //     collapse: the cell containing a column's top solid block keeps the
    //     surface material (matching the LOD mip rule), deeper cells resolve
    //     soil/stone by their vertical midpoint.
    //   - Deterministic for (seed, base_leaf_coord, lod_level). Runs on
    //     worker threads like GenerateChunk and blocks until the macro data
    //     is ready; leaves out_data empty on failure / out-of-world nodes.
    void GenerateProvisionalChunk(const MACROMC_WORLD_NAMESPACE::ChunkCoord& base_leaf_coord,
                                  uint8_t lod_level,
                                  MACROMC_WORLD_NAMESPACE::ChunkData* out_data);

    MACROMC_WORLD_NAMESPACE::ShellCategory GetCategory() const override {
        return MACROMC_WORLD_NAMESPACE::ShellCategory::kTerrain;
    }

    // Block until the macro data is available. Returns false if generation
    // failed (invalid config / task system down); callers must not stream then.
    bool WaitReady();

    // Null until ready.
    std::shared_ptr<const MacroTerrainData> GetMacroData() const;
    // Non-blocking probe for the game thread: publishes the data if the async
    // task already finished, returns nullptr while generation is still running.
    std::shared_ptr<const MacroTerrainData> TryGetMacroData();
    MesoTileCache& GetTileCache() { return *tile_cache_; }

    // Surface cover decision shared with the meso diagnostic exports. Slope is
    // tan(angle); temperature in C; precip in mm/yr.
    static SurfaceMaterial ChooseSurfaceMaterial(float slope, float temperature,
                                                 float precipitation,
                                                 Landform landform, float height,
                                                 float sea_level);

private:
    // One vertical column's resolved strata, shared by the exact and the
    // provisional generators: resolved once per horizontal sample and reused
    // by all vertical cells covering that column.
    struct ColumnStrata {
        int height = 0;        // top solid block y (clamped to world bounds)
        int water_level = 0;   // height of the water surface: the blocks below
                               // it and above the ground are water. 0 = dry
        int soil_line = 0;     // first soil block y (height - soil_depth)
        MACROMC_REGISTRY_NAMESPACE::BlockId stone = 0;
        MACROMC_REGISTRY_NAMESPACE::BlockId soil = 0;
        MACROMC_REGISTRY_NAMESPACE::BlockId surface = 0;
    };

    // Shared strata rules: resolve one column's material stack from a meso
    // sample (height / water level) plus the macro climate, lithology and
    // soil planes at world position (wx, wz). `slope` is tan(slope angle).
    void ResolveColumnStrata(const MesoSample& sample, float slope,
                             float wx, float wz, ColumnStrata& out);

    // Material of the block cell spanning world y in [y0, y1]. The exact
    // per-block path passes y0 == y1; `y_mid` is the cell's vertical center
    // used by the coarse resolution decisions (water / soil midpoint tests).
    MACROMC_REGISTRY_NAMESPACE::BlockId StrataBlockAt(const ColumnStrata& col,
                                                      int64_t y0, int64_t y1,
                                                      float y_mid) const;

    void EnsureBlockIds();
    void StartAsync(const MacroTerrainConfig& config, ChunkArchive* archive);

    std::shared_ptr<const MacroTerrainData> macro_;
    std::shared_future<std::shared_ptr<const MacroTerrainData>> pending_;
    std::unique_ptr<MesoTileCache> tile_cache_;
    size_t tile_cache_capacity_ = 256;
    // Guards the one-time publication of macro_ / tile_cache_ in WaitReady.
    std::mutex ready_mutex_;

    // Resolved once on first use (the registry registers builtin blocks after
    // the app constructs its worldgen members).
    bool block_ids_ready_ = false;
    MACROMC_REGISTRY_NAMESPACE::BlockId air_id_ = 0;
    MACROMC_REGISTRY_NAMESPACE::BlockId stone_id_ = 0;
    MACROMC_REGISTRY_NAMESPACE::BlockId sandstone_id_ = 0;
    MACROMC_REGISTRY_NAMESPACE::BlockId dirt_id_ = 0;
    MACROMC_REGISTRY_NAMESPACE::BlockId grass_id_ = 0;
    MACROMC_REGISTRY_NAMESPACE::BlockId sand_id_ = 0;
    MACROMC_REGISTRY_NAMESPACE::BlockId water_id_ = 0;
    MACROMC_REGISTRY_NAMESPACE::BlockId bedrock_id_ = 0;
    MACROMC_REGISTRY_NAMESPACE::BlockId snow_id_ = 0;
    MACROMC_REGISTRY_NAMESPACE::BlockId oak_log_id_ = 0;
    MACROMC_REGISTRY_NAMESPACE::BlockId oak_leaves_id_ = 0;
};

MACROMC_WORLDGEN_NAMESPACE_END

#endif // MACROMC_WORLDGEN_MACRO_TERRAIN_WORLDGEN_H