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

class MacroTerrainWorldgen : public Worldgen {
public:
    // Takes ownership of pre-generated macro data (offline tool / cache load).
    explicit MacroTerrainWorldgen(std::shared_ptr<const MacroTerrainData> macro,
                                  size_t tile_cache_capacity = 256);

    // Deferred startup for app members constructed before the TaskGraph exists:
    // call Initialize once the task system is up. It kicks generation (or cache
    // load) on the TaskGraph; GenerateChunk blocks until the data is published.
    MacroTerrainWorldgen() = default;
    void Initialize(const MacroTerrainConfig& config, std::string cache_path,
                    size_t tile_cache_capacity = 256);

    ~MacroTerrainWorldgen() override;

    void GenerateChunk(MACROMC_WORLD_NAMESPACE::WorldShellData* shell,
                       const MACROMC_WORLD_NAMESPACE::ChunkCoord& coord,
                       MACROMC_WORLD_NAMESPACE::ChunkData* out_data) override;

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
    void EnsureBlockIds();
    void StartAsync(const MacroTerrainConfig& config, std::string cache_path);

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
};

MACROMC_WORLDGEN_NAMESPACE_END

#endif // MACROMC_WORLDGEN_MACRO_TERRAIN_WORLDGEN_H