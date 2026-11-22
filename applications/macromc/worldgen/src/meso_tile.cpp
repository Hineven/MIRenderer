/*
 * Created: 2026/11/10
 * Author:  hineven
 * See LICENSE for licensing.
 */

// =============================================================================
// meso_tile.cpp — Meso height field evaluation and the thread-safe tile cache.
//
// Height composition at a world position:
//   1. Catmull-Rom bicubic base from the 100m macro grid (C1 across cells).
//   2. Detail noise: fBm / ridged blend weighted by a continuous "mountainness"
//      derived from elevation, so amplitude never jumps at class boundaries.
//   3. Sub-grid river carving: parabolic channel around each nearby river
//      cell's flow axis, with banks clamped above the water surface.
//   4. Water bodies keep their macro water level; dry land is clamped above
//      any nearby river water level so noise cannot create false ponds.
//
// Every term is a pure function of (seed, world position): tile boundaries are
// cache artifacts, not seams.
// =============================================================================

#include "worldgen/meso_tile.h"
#include "worldgen/terrain_noise.h"
#include "macro_terrain_internal.h"
#include "world/chunk_coord.h"
#include <algorithm>
#include <cmath>

MACROMC_WORLDGEN_NAMESPACE_BEGIN

namespace {

// Catmull-Rom cubic weights.
inline float CubicWeight(float t, float w0, float w1, float w2, float w3) {
    return w0 + t * (w1 + t * (w2 + t * w3));
}

float CatmullRom(float p0, float p1, float p2, float p3, float t) {
    // Standard Catmull-Rom: interpolates p1..p2, tangents from p0 / p3.
    float a = -0.5f * p0 + 1.5f * p1 - 1.5f * p2 + 0.5f * p3;
    float b = p0 - 2.5f * p1 + 2.0f * p2 - 0.5f * p3;
    float c = -0.5f * p0 + 0.5f * p2;
    return CubicWeight(t, p1, c, b, a);
}

constexpr float kRiverInfluenceMarginM = 40.0f;  // bank shaping beyond half-width
constexpr float kBankFreeboardM = 0.5f;          // banks sit this far above ws

} // namespace

// =============================================================================
// MesoHeightField
// =============================================================================

struct MesoHeightField::Noise {
    TerrainNoise smooth;
    TerrainNoise ridged;
    TerrainNoise warp;
    explicit Noise(uint64_t seed)
        : smooth(seed, 30), ridged(seed, 31), warp(seed, 32) {}
};

MesoHeightField::MesoHeightField(const MacroTerrainData& macro)
    : macro_(macro), noise_(std::make_unique<Noise>(macro.GetConfig().seed)) {}

float MesoHeightField::DetailAmplitude(float world_x, float world_z,
                                       float base_height) const {
    // Continuous mountainness: elevation-driven, smoothed by the macro grid
    // itself (base_height is already interpolated). Sea floor gets moderate
    // bathymetric detail; land scales from 2m (plains) to 60m (high ranges).
    const float sea = macro_.GetConfig().sea_level_m;
    if (base_height < sea) return 8.0f;
    float t = Smoothstep(sea, 3000.0f, base_height);
    float amp = Lerpf(2.0f, 60.0f, t * t);
    // Mild spatial variation so flats are not uniformly flat.
    amp *= 0.75f + 0.5f * (0.5f + 0.5f * noise_->smooth.Fbm(world_x / 700.0f,
                                                           world_z / 700.0f, 2));
    return amp;
}

float MesoHeightField::CarveRivers(float world_x, float world_z, float height,
                                   float& out_river_water, bool& out_in_channel) const {
    out_river_water = 0.0f;
    out_in_channel = false;
    const auto& cfg = macro_.GetConfig();
    const float cell = cfg.cell_size_m;
    const float half = cfg.domain_extent_m * 0.5f;
    float gi = (world_x - cfg.domain_center_x_m + half) / cell - 0.5f;
    float gj = (world_z - cfg.domain_center_z_m + half) / cell - 0.5f;
    int ci = static_cast<int>(std::lround(gi));
    int cj = static_cast<int>(std::lround(gj));
    const int w = macro_.GetWidth();
    const int hh = macro_.GetHeight();
    if (ci < -1 || ci > w || cj < -1 || cj > hh) return height;

    const auto& widths = macro_.RiverWidth();
    const auto& depths = macro_.RiverDepth();
    const auto& dirs = macro_.RiverDirection();
    const auto& water = macro_.WaterLevel();

    float best_channel_ratio = 1.0e9f;
    float channel_bed = height;
    float channel_ws = 0.0f;
    float bank_ws = 0.0f;
    float best_bank_dist = 1.0e9f;

    // 3x3 neighborhood covers every channel whose influence can reach here:
    // max half-width 40m + margin 40m < one 100m cell.
    for (int dj = -1; dj <= 1; ++dj) {
        for (int di = -1; di <= 1; ++di) {
            int i = ci + di, j = cj + dj;
            if (i < 0 || i >= w || j < 0 || j >= hh) continue;
            size_t idx = static_cast<size_t>(j) * w + i;
            float width = widths[idx];
            if (width <= 0.0f) continue;

            float cx = cfg.domain_center_x_m - half + (i + 0.5f) * cell;
            float cz = cfg.domain_center_z_m - half + (j + 0.5f) * cell;
            float ws = water[idx];
            float depth = depths[idx];
            float half_w = width * 0.5f;
            float influence = half_w + kRiverInfluenceMarginM;

            // Channel axis: through the cell center along the D8 flow direction.
            float ax = 1.0f, az = 0.0f;
            uint8_t dir = dirs[idx];
            if (dir < 8) {
                ax = static_cast<float>(kD8OffsetI[dir]);
                az = static_cast<float>(kD8OffsetJ[dir]);
                float inv = 1.0f / std::sqrt(ax * ax + az * az);
                ax *= inv;
                az *= inv;
            }
            float rx = world_x - cx;
            float rz = world_z - cz;
            float along = rx * ax + rz * az;
            float perp_x = rx - along * ax;
            float perp_z = rz - along * az;
            float dist = std::sqrt(perp_x * perp_x + perp_z * perp_z);
            if (dist > influence) continue;

            if (dist <= half_w) {
                // Use one channel's bed and water level as a pair. Combining
                // the deepest bed with another channel's higher bank water
                // creates a cliff when the sample leaves the deeper channel.
                float ratio = dist / half_w;
                if (ratio < best_channel_ratio) {
                    best_channel_ratio = ratio;
                    channel_ws = ws;
                    channel_bed = std::min(height, ws - depth * (1.0f - ratio * ratio));
                }
            } else if (dist - half_w < best_bank_dist) {
                best_bank_dist = dist - half_w;
                bank_ws = ws;
            }
        }
    }

    if (channel_ws > 0.0f) {
        out_river_water = channel_ws;
        out_in_channel = true;
        return channel_bed;
    }
    if (bank_ws <= 0.0f) return height;
    out_river_water = bank_ws;

    // Bank zone: blend the natural terrain up to the water surface + freeboard
    // so the channel reads as a clean watercourse with dry banks.
    float bank_target = bank_ws + kBankFreeboardM;
    if (height < bank_target) {
        float t = Smoothstep(0.0f, kRiverInfluenceMarginM, best_bank_dist);
        height = Lerpf(bank_target, std::max(height, bank_target), t);
        height = std::max(height, bank_target);
    }
    return height;
}

MesoSample MesoHeightField::Evaluate(float world_x, float world_z) const {
    const auto& cfg = macro_.GetConfig();
    const float cell = cfg.cell_size_m;
    const float half = cfg.domain_extent_m * 0.5f;
    const int w = macro_.GetWidth();
    const int hh = macro_.GetHeight();
    const auto& height_plane = macro_.Height();

    // --- Bicubic base (clamped grid; outside uses the macro edge extension) ---
    float base;
    float gi = (world_x - cfg.domain_center_x_m + half) / cell - 0.5f;
    float gj = (world_z - cfg.domain_center_z_m + half) / cell - 0.5f;
    if (gi < 0.0f || gj < 0.0f || gi > w - 1 || gj > hh - 1) {
        base = macro_.SampleHeight(world_x, world_z);
    } else {
        int i1 = static_cast<int>(std::floor(gi));
        int j1 = static_cast<int>(std::floor(gj));
        float tx = gi - i1;
        float tz = gj - j1;
        auto cell_h = [&](int i, int j) -> float {
            i = std::clamp(i, 0, w - 1);
            j = std::clamp(j, 0, hh - 1);
            return height_plane[static_cast<size_t>(j) * w + i];
        };
        float rows[4];
        for (int m = -1; m <= 2; ++m) {
            rows[m + 1] = CatmullRom(cell_h(i1 - 1, j1 + m), cell_h(i1, j1 + m),
                                     cell_h(i1 + 1, j1 + m), cell_h(i1 + 2, j1 + m), tx);
        }
        base = CatmullRom(rows[0], rows[1], rows[2], rows[3], tz);
    }

    // --- Detail noise ---
    float amp = DetailAmplitude(world_x, world_z, base);
    float wx, wz;
    noise_->warp.Warp(world_x, world_z, 260.0f, 45.0f, wx, wz);
    float mountainness = Smoothstep(cfg.sea_level_m + 200.0f, 2600.0f, base);
    float smooth_sig = noise_->smooth.Fbm(wx / 140.0f, wz / 140.0f, 4);
    float ridged_sig = noise_->ridged.Ridged(wx / 110.0f, wz / 110.0f, 4) * 2.0f - 1.0f;
    float detail = Lerpf(smooth_sig, ridged_sig, mountainness) * amp;
    float height = base + detail;

    // --- Rivers and water bodies ---
    float river_ws = 0.0f;
    bool in_channel = false;
    height = CarveRivers(world_x, world_z, height, river_ws, in_channel);

    MesoSample sample;
    float macro_water = macro_.SampleWaterLevel(world_x, world_z);
    Landform lf = macro_.SampleLandform(world_x, world_z);
    bool water_body = (lf == Landform::kOcean || lf == Landform::kLake);
    if (water_body) {
        // Bed topography under a standing water body; the voxel layer fills to
        // the macro water level.
        sample.water_level = macro_water;
    } else if (river_ws > 0.0f) {
        sample.water_level = river_ws;
        if (!in_channel) {
            // Dry banks stay dry: outside the channel the surface sits above
            // the water surface (CarveRivers already shaped the bank zone).
            height = std::max(height, river_ws + kBankFreeboardM * 0.5f);
        }
    } else {
        sample.water_level = 0.0f;
        // Noise must not pond water on dry land next to a mapped water body.
        if (macro_water > 0.0f && height < macro_water) {
            height = macro_water + kBankFreeboardM;
        }
    }
    sample.height = height;
    return sample;
}

void MesoHeightField::FillTile(MesoTile& tile) const {
    // Serial within the calling thread: FillTile runs on TaskGraph workers (via
    // chunk generation), and spawning nested row tasks + WaitForTasks from a
    // worker starves the pool when many workers miss tiles at once. Core
    // utilization comes from the outer chunk-level parallelism instead.
    const float ox = static_cast<float>(tile.OriginX());
    const float oz = static_cast<float>(tile.OriginZ());
    for (int v = 0; v < kMesoTileSamples; ++v) {
        for (int u = 0; u < kMesoTileSamples; ++u) {
            tile.MutableSample(u, v) = Evaluate(ox + u + 0.5f, oz + v + 0.5f);
        }
    }
}

// =============================================================================
// MesoTileCache
// =============================================================================

namespace {

uint64_t TileKey(int tile_i, int tile_j) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(tile_i)) << 32) |
           static_cast<uint32_t>(tile_j);
}

} // namespace

MesoTileCache::MesoTileCache(std::shared_ptr<const MacroTerrainData> macro,
                             size_t capacity_tiles)
    : macro_(std::move(macro)),
      field_(std::make_unique<MesoHeightField>(*macro_)),
      capacity_(std::max<size_t>(capacity_tiles, 16)) {}

MesoTileCache::~MesoTileCache() = default;

MesoTileRef MesoTileCache::AcquireForChunk(int chunk_x, int chunk_z) {
    return Acquire(FloorDiv(chunk_x, kMesoChunksPerTileEdge),
                   FloorDiv(chunk_z, kMesoChunksPerTileEdge));
}

MesoTileRef MesoTileCache::Acquire(int tile_i, int tile_j) {
    uint64_t key = TileKey(tile_i, tile_j);
    MesoTileRef tile;
    bool generate = false;
    {
        std::unique_lock lock(mutex_);
        auto it = entries_.find(key);
        if (it == entries_.end()) {
            Entry entry;
            entry.tile = std::make_shared<MesoTile>(tile_i, tile_j);
            entry.lru = ++lru_clock_;
            it = entries_.emplace(key, std::move(entry)).first;
            generate = true;
            ++generation_count_;
        }
        it->second.lru = ++lru_clock_;
        tile = it->second.tile;
    }

    // Generate outside the map lock; waiters block on the entry itself.
    std::unique_lock entry_lock(tile->mutex_);
    if (generate) {
        entry_lock.unlock();
        field_->FillTile(*tile);
        entry_lock.lock();
        tile->ready_ = true;
        tile->cv_.notify_all();
    } else {
        while (!tile->ready_) tile->cv_.wait(entry_lock);
    }
    entry_lock.unlock();

    std::lock_guard lock(mutex_);
    EvictLocked();
    return tile;
}

void MesoTileCache::EvictLocked() {
    if (entries_.size() <= capacity_) return;
    // Collect eviction candidates: entries only the cache itself holds.
    // In-flight tiles (workers still reading) are left alone; the overshoot is
    // bounded by concurrent workers.
    std::vector<std::pair<uint64_t, uint64_t>> candidates;  // (lru, key)
    for (const auto& [key, entry] : entries_) {
        if (entry.tile.use_count() == 1) {
            candidates.emplace_back(entry.lru, key);
        }
    }
    std::sort(candidates.begin(), candidates.end());
    size_t to_remove = entries_.size() - capacity_;
    for (size_t k = 0; k < candidates.size() && to_remove > 0; ++k, --to_remove) {
        entries_.erase(candidates[k].second);
    }
}

size_t MesoTileCache::CachedCount() const {
    std::lock_guard lock(mutex_);
    return entries_.size();
}

size_t MesoTileCache::GenerationCount() const {
    std::lock_guard lock(mutex_);
    return static_cast<size_t>(generation_count_);
}

MACROMC_WORLDGEN_NAMESPACE_END