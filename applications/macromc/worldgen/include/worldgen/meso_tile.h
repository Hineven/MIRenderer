/*
 * Created: 2026/11/10
 * Author:  hineven
 * See LICENSE for licensing.
 */

// =============================================================================
// meso_tile.h — Layer 2 of 3: 512m refinement tiles.
//
// A tile covers 512x512m (16x16 horizontal chunks) with one height + water
// level sample per meter, aligned to block column centers. The meso height is
// a pure function of world position (macro bicubic base + detail noise +
// sub-grid river carving), so tiles are a cache, not a generation boundary:
// adjacent tiles agree on their shared edge by construction.
//
// Threading: MesoTileCache is safe for concurrent Acquire from any number of
// worker threads. The first requester generates a tile while others wait on
// the entry's condition variable. Eviction is LRU among entries no worker
// still holds (use_count == 1); the cache may temporarily exceed capacity
// when every entry is in flight, which is bounded by the worker count.
// =============================================================================

#ifndef MACROMC_WORLDGEN_MESO_TILE_H
#define MACROMC_WORLDGEN_MESO_TILE_H

#include "worldgen/macro_terrain.h"
#include "world/types.h"
#include <array>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <unordered_map>

MACROMC_WORLDGEN_NAMESPACE_BEGIN

inline constexpr int kMesoTileSizeM = 512;             // tile edge in meters
inline constexpr int kMesoTileSamples = kMesoTileSizeM; // 1m sampling grid
inline constexpr int kMesoChunksPerTileEdge =
    kMesoTileSizeM / static_cast<int>(kChunkSizeX);

struct MesoSample {
    float height = 0.0f;       // surface elevation (m)
    float water_level = 0.0f;  // static water surface above this column, 0 = dry
};

class MesoTile;
using MesoTileRef = std::shared_ptr<MesoTile>;

class MesoTile {
public:
    MesoTile(int tile_i, int tile_j) : tile_i_(tile_i), tile_j_(tile_j) {}

    int TileI() const { return tile_i_; }
    int TileJ() const { return tile_j_; }
    int OriginX() const { return tile_i_ * kMesoTileSizeM; }
    int OriginZ() const { return tile_j_ * kMesoTileSizeM; }

    // Local sample coordinates 0..511; sample (u,v) sits at world
    // (OriginX + u + 0.5, OriginZ + v + 0.5) — the center of block column (u,v).
    const MesoSample& Sample(int u, int v) const {
        return samples_[static_cast<size_t>(v) * kMesoTileSamples + u];
    }
    MesoSample& MutableSample(int u, int v) {
        return samples_[static_cast<size_t>(v) * kMesoTileSamples + u];
    }

private:
    friend class MesoTileCache;
    int tile_i_;
    int tile_j_;
    bool ready_ = false;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::array<MesoSample, kMesoTileSamples * kMesoTileSamples> samples_;
};

// Deterministic meso height field over the macro data. Immutable after
// construction; safe to sample from any thread.
class MesoHeightField {
public:
    explicit MesoHeightField(const MacroTerrainData& macro);

    MesoSample Evaluate(float world_x, float world_z) const;
    void FillTile(MesoTile& tile) const;

    const MacroTerrainData& GetMacro() const { return macro_; }

private:
    const MacroTerrainData& macro_;
    // Detail-noise channels, seeded from the world seed.
    struct Noise;
    std::unique_ptr<Noise> noise_;

    float DetailAmplitude(float world_x, float world_z, float base_height) const;
    // Sub-grid river carving around a sample. Returns the carved height;
    // out_river_water is the local river water level (0 = no influence) and
    // out_in_channel marks samples inside the channel cross-section (the bed
    // must stay below the water surface there, so bank clamping is skipped).
    float CarveRivers(float world_x, float world_z, float height,
                      float& out_river_water, bool& out_in_channel) const;
};

class MesoTileCache {
public:
    explicit MesoTileCache(std::shared_ptr<const MacroTerrainData> macro,
                           size_t capacity_tiles = 256);
    ~MesoTileCache();

    // Get (generating on miss) the tile containing a horizontal chunk coord.
    MesoTileRef AcquireForChunk(int chunk_x, int chunk_z);
    MesoTileRef Acquire(int tile_i, int tile_j);

    size_t CachedCount() const;
    size_t GenerationCount() const;
    const MesoHeightField& GetHeightField() const { return *field_; }

private:
    struct Entry {
        MesoTileRef tile;
        uint64_t lru = 0;
    };

    void EvictLocked();

    std::shared_ptr<const MacroTerrainData> macro_;
    std::unique_ptr<MesoHeightField> field_;
    size_t capacity_;
    mutable std::mutex mutex_;
    std::unordered_map<uint64_t, Entry> entries_;
    uint64_t lru_clock_ = 0;
    uint64_t generation_count_ = 0;
};

MACROMC_WORLDGEN_NAMESPACE_END

#endif // MACROMC_WORLDGEN_MESO_TILE_H