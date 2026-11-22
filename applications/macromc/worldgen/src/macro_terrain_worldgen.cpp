/*
 * Created: 2026/11/10
 * Author:  hineven
 * See LICENSE for licensing.
 */

// =============================================================================
// macro_terrain_worldgen.cpp — Voxel strata fill from meso column samples.
//
// Column model (bottom to top): bedrock at y=0, lithology stone up to the soil
// line, soil (dirt / sand) up to H-1, surface cover at H, water from H+1 to the
// static water level. Vertical chunk sections that fall entirely inside one
// material take the ChunkData::Fill fast path; only sections crossing the
// surface or water line do per-block writes.
// =============================================================================

#include "worldgen/macro_terrain_worldgen.h"
#include "world/chunk_coord.h"
#include "core/task.h"
#include "core/infra.h"
#include <algorithm>
#include <cmath>

MACROMC_WORLDGEN_NAMESPACE_BEGIN

using MACROMC_REGISTRY_NAMESPACE::BlockId;

namespace {

// One vertical column's strata, resolved once per horizontal chunk and reused
// by all 64 vertical chunks sharing the column.
struct ColumnStrata {
    int height = 0;        // top solid block y (clamped to world bounds)
    int water_level = 0;   // top water block y, 0 = dry
    int soil_line = 0;     // first soil block y (height - soil_depth)
    BlockId stone = 0;
    BlockId soil = 0;
    BlockId surface = 0;
};

constexpr float kSteepSlopeTan = 0.78f;  // ~38 degrees: bedrock exposure

} // namespace

SurfaceMaterial MacroTerrainWorldgen::ChooseSurfaceMaterial(
    float slope, float temperature, float precipitation,
    Landform landform, float height, float sea_level) {
    if (height < sea_level) return SurfaceMaterial::kSand;  // submerged bed
    if (landform == Landform::kBeach) return SurfaceMaterial::kSand;
    if (slope > kSteepSlopeTan) return SurfaceMaterial::kStone;
    if (temperature < -2.0f || height > 3300.0f) return SurfaceMaterial::kSnow;
    if (precipitation < 250.0f) return SurfaceMaterial::kSand;
    return SurfaceMaterial::kGrass;
}

MacroTerrainWorldgen::MacroTerrainWorldgen(
    std::shared_ptr<const MacroTerrainData> macro, size_t tile_cache_capacity)
    : macro_(std::move(macro)) {
    if (macro_) {
        tile_cache_ = std::make_unique<MesoTileCache>(macro_, tile_cache_capacity);
    }
}

void MacroTerrainWorldgen::Initialize(const MacroTerrainConfig& config,
                                      std::string cache_path,
                                      size_t tile_cache_capacity) {
    tile_cache_capacity_ = tile_cache_capacity;
    StartAsync(config, std::move(cache_path));
}

MacroTerrainWorldgen::~MacroTerrainWorldgen() {
    // The async task captures `this`; make sure it finished before teardown.
    if (pending_.valid()) pending_.wait();
}

void MacroTerrainWorldgen::StartAsync(const MacroTerrainConfig& config,
                                      std::string cache_path) {
    auto promise = std::make_shared<
        std::promise<std::shared_ptr<const MacroTerrainData>>>();
    pending_ = promise->get_future().share();
    // Done() fires the task immediately (single enqueue path via Fire).
    // The promise is settled on every path, including exceptions: waiters must
    // never hang on a broken generation.
    mi::TaskGraph::Get().CreateTask(
        [this, config, cache_path = std::move(cache_path), promise]() {
            std::shared_ptr<const MacroTerrainData> data;
            try {
                if (!cache_path.empty()) {
                    data = MacroTerrainGenerator::Load(cache_path, config);
                    if (data) {
                        MI_INFO("MacroTerrain: loaded cache '{}'", cache_path);
                    }
                }
                if (!data) {
                    data = MacroTerrainGenerator::Generate(
                        config, [](float fraction, const char* stage) {
                            MI_INFO("MacroTerrain: {} {:.0f}%", stage, fraction * 100.0f);
                        });
                    if (data && !cache_path.empty()) {
                        MacroTerrainGenerator::Save(*data, cache_path);
                    }
                }
            } catch (const std::exception& e) {
                MI_WARN("MacroTerrain: generation failed: {}", e.what());
                data.reset();
            }
            promise->set_value(std::move(data));
        }).Done();
}

bool MacroTerrainWorldgen::WaitReady() {
    if (macro_) return true;
    std::lock_guard lock(ready_mutex_);
    if (macro_) return true;
    if (!pending_.valid()) return false;
    auto data = pending_.get();
    if (!data) {
        MI_WARN("MacroTerrainWorldgen: macro generation failed");
        return false;
    }
    macro_ = std::move(data);
    tile_cache_ = std::make_unique<MesoTileCache>(macro_, tile_cache_capacity_);
    return true;
}

std::shared_ptr<const MacroTerrainData> MacroTerrainWorldgen::GetMacroData() const {
    // const_cast: the gate publishes once; callers treat the result immutable.
    auto* self = const_cast<MacroTerrainWorldgen*>(this);
    return self->WaitReady() ? self->macro_ : nullptr;
}

std::shared_ptr<const MacroTerrainData> MacroTerrainWorldgen::TryGetMacroData() {
    if (macro_) return macro_;
    if (pending_.valid() &&
        pending_.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
        return WaitReady() ? macro_ : nullptr;
    }
    return nullptr;
}

void MacroTerrainWorldgen::EnsureBlockIds() {
    if (block_ids_ready_) return;
    auto& reg = MACROMC_REGISTRY_NAMESPACE::GetGlobalBlockRegistry();
    air_id_ = reg.GetBlockId("air");
    stone_id_ = reg.GetBlockId("stone");
    sandstone_id_ = reg.GetBlockId("sandstone");
    dirt_id_ = reg.GetBlockId("dirt");
    grass_id_ = reg.GetBlockId("grass");
    sand_id_ = reg.GetBlockId("sand");
    water_id_ = reg.GetBlockId("water");
    bedrock_id_ = reg.GetBlockId("bedrock");
    snow_id_ = reg.GetBlockId("snow");
    block_ids_ready_ = true;
}

void MacroTerrainWorldgen::GenerateChunk(MACROMC_WORLD_NAMESPACE::WorldShellData* /*shell*/,
                                         const MACROMC_WORLD_NAMESPACE::ChunkCoord& coord,
                                         MACROMC_WORLD_NAMESPACE::ChunkData* out_data) {
    using namespace MACROMC_WORLD_NAMESPACE;
    if (coord.y < 0 || coord.y >= static_cast<int>(kWorldChunkCountY)) return;
    if (!WaitReady()) return;
    EnsureBlockIds();

    const auto& cfg = macro_->GetConfig();
    MesoTileRef tile = tile_cache_->AcquireForChunk(coord.x, coord.z);

    // Chunk-local column offset inside the tile (FloorDiv keeps negatives right).
    int tile_i = FloorDiv(coord.x, kMesoChunksPerTileEdge);
    int tile_j = FloorDiv(coord.z, kMesoChunksPerTileEdge);
    int u0 = (coord.x - tile_i * kMesoChunksPerTileEdge) * static_cast<int>(kChunkSizeX);
    int v0 = (coord.z - tile_j * kMesoChunksPerTileEdge) * static_cast<int>(kChunkSizeZ);
    int base_x = coord.x * static_cast<int>(kChunkSizeX);
    int base_y = coord.y * static_cast<int>(kChunkSizeY);
    int base_z = coord.z * static_cast<int>(kChunkSizeZ);

    // Resolve the 32x32 column strata once for this horizontal chunk.
    ColumnStrata columns[kChunkSizeX * kChunkSizeZ];
    for (uint32_t lz = 0; lz < kChunkSizeZ; ++lz) {
        for (uint32_t lx = 0; lx < kChunkSizeX; ++lx) {
            int u = u0 + static_cast<int>(lx);
            int v = v0 + static_cast<int>(lz);
            const MesoSample& s = tile->Sample(u, v);
            ColumnStrata& col = columns[lz * kChunkSizeX + lx];

            float wx = static_cast<float>(base_x) + lx + 0.5f;
            float wz = static_cast<float>(base_z) + lz + 0.5f;
            col.height = std::clamp(static_cast<int>(std::lround(s.height)),
                                    0, static_cast<int>(kWorldHeightY) - 1);
            col.water_level = s.water_level > 0.0f
                ? std::clamp(static_cast<int>(std::lround(s.water_level)),
                             0, static_cast<int>(kWorldHeightY) - 1)
                : 0;

            // Slope from the tile's neighboring samples (1m spacing).
            float hl = tile->Sample(std::max(u - 1, 0), v).height;
            float hr = tile->Sample(std::min(u + 1, kMesoTileSamples - 1), v).height;
            float hu = tile->Sample(u, std::max(v - 1, 0)).height;
            float hd = tile->Sample(u, std::min(v + 1, kMesoTileSamples - 1)).height;
            float dx = (u > 0 && u < kMesoTileSamples - 1) ? 2.0f : 1.0f;
            float dz = (v > 0 && v < kMesoTileSamples - 1) ? 2.0f : 1.0f;
            float sx = (hr - hl) / dx;
            float sz = (hd - hu) / dz;
            float slope = std::sqrt(sx * sx + sz * sz);

            Landform lf = macro_->SampleLandform(wx, wz);
            float temperature = macro_->SampleTemperature(wx, wz);
            float precip = macro_->SamplePrecipitation(wx, wz);
            SurfaceMaterial mat = ChooseSurfaceMaterial(
                slope, temperature, precip, lf, s.height, cfg.sea_level_m);
            switch (mat) {
                case SurfaceMaterial::kGrass: col.surface = grass_id_; break;
                case SurfaceMaterial::kSand: col.surface = sand_id_; break;
                case SurfaceMaterial::kStone: col.surface = stone_id_; break;
                case SurfaceMaterial::kSnow: col.surface = snow_id_; break;
                default: col.surface = dirt_id_; break;
            }

            Lithology rock = macro_->SampleLithology(wx, wz);
            col.stone = rock == Lithology::kSandstone ? sandstone_id_ : stone_id_;
            bool arid = precip < 250.0f || lf == Landform::kBeach;
            col.soil = arid ? sand_id_ : dirt_id_;

            float soil_depth = macro_->SampleSoilDepth(wx, wz);
            col.soil_line = col.height -
                std::max(1, static_cast<int>(std::lround(soil_depth)));
        }
    }

    // Fill the vertical intersection, one 16-block section at a time.
    for (uint8_t sy = 0; sy < kSubChunksPerChunkY; ++sy) {
        int sec_y0 = base_y + static_cast<int>(sy) * static_cast<int>(kSubChunkSize);
        int sec_y1 = sec_y0 + static_cast<int>(kSubChunkSize) - 1;

        bool uniform_air = true, uniform_water = true, uniform_stone = true;
        BlockId first_stone = 0;
        for (const auto& col : columns) {
            if (sec_y0 <= col.height || sec_y0 <= col.water_level) uniform_air = false;
            bool water_here = col.water_level > col.height &&
                              sec_y0 > col.height && sec_y1 <= col.water_level;
            if (!water_here) uniform_water = false;
            bool stone_here = sec_y1 < col.soil_line && sec_y0 > 0;
            if (!stone_here) uniform_stone = false;
            else if (first_stone == 0) first_stone = col.stone;
            else if (first_stone != col.stone) uniform_stone = false;
        }

        // A vertical section spans 2x2 horizontal subchunks; uniform fills must
        // cover all four. Layout: sx + 2*sz + 4*sy.
        uint8_t section_base = static_cast<uint8_t>(sy * kSubChunksPerChunkX * kSubChunksPerChunkZ);
        if (uniform_air) {
            // Fresh chunks start empty; keep the section allocation-free.
            continue;
        }
        if (uniform_water) {
            uint8_t idx = out_data->GetPalette().FindOrAdd(water_id_);
            for (uint8_t sxz = 0; sxz < kSubChunksPerChunkX * kSubChunksPerChunkZ; ++sxz) {
                out_data->GetSubChunk(static_cast<uint8_t>(section_base + sxz)).Fill(idx);
            }
            continue;
        }
        if (uniform_stone && first_stone != 0) {
            uint8_t idx = out_data->GetPalette().FindOrAdd(first_stone);
            for (uint8_t sxz = 0; sxz < kSubChunksPerChunkX * kSubChunksPerChunkZ; ++sxz) {
                out_data->GetSubChunk(static_cast<uint8_t>(section_base + sxz)).Fill(idx);
            }
            continue;
        }

        // Mixed section: per-block strata lookup.
        for (uint32_t lz = 0; lz < kChunkSizeZ; ++lz) {
            for (uint32_t lx = 0; lx < kChunkSizeX; ++lx) {
                const ColumnStrata& col = columns[lz * kChunkSizeX + lx];
                for (uint32_t ly = 0; ly < kSubChunkSize; ++ly) {
                    int y = sec_y0 + static_cast<int>(ly);
                    BlockId id;
                    if (y > col.height) {
                        id = (y <= col.water_level) ? water_id_ : air_id_;
                    } else if (y == 0) {
                        id = bedrock_id_;
                    } else if (y == col.height) {
                        id = col.surface;
                    } else if (y >= col.soil_line) {
                        id = col.soil;
                    } else {
                        id = col.stone;
                    }
                    if (id == air_id_) continue;
                    out_data->SetBlock(lx, static_cast<uint32_t>(y - base_y), lz, id);
                }
            }
        }
    }
}

MACROMC_WORLDGEN_NAMESPACE_END