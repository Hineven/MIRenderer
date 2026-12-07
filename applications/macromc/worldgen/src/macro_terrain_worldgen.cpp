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
//
// GenerateProvisionalChunk reuses the same column model at LOD scale for the
// far-field impostor nodes of LFCGenerationService (see the header contract).
// =============================================================================

#include "worldgen/macro_terrain_worldgen.h"
#include "archive/archive.h"
#include "world/chunk_coord.h"
#include "core/task.h"
#include "core/infra.h"
#include <algorithm>
#include <bit>
#include <cmath>

MACROMC_WORLDGEN_NAMESPACE_BEGIN

using MACROMC_REGISTRY_NAMESPACE::BlockData;
using MACROMC_REGISTRY_NAMESPACE::BlockId;

namespace {

constexpr float kSteepSlopeTan = 0.78f;  // ~38 degrees: bedrock exposure

// Shape and place of the placeholder tree: a trunk of kOriginTreeTrunk logs
// on the ground of the column (kOriginTreeX, kOriginTreeZ), a canopy two
// blocks wider than the trunk on the two layers around the trunk top, and
// two smaller layers above it.
constexpr int32_t kOriginTreeX = 0;
constexpr int32_t kOriginTreeZ = 0;
constexpr int32_t kOriginTreeTrunk = 5;
constexpr int32_t kOriginTreeRadius = 2;

// Vertical LOD cells stop doubling once one node spans the full world height.
// Derived from world constants so this module stays independent of the lod
// module (which depends on worldgen; a reverse include would be a cycle).
// With kWorldHeightY = 4096 and kChunkSizeY = 64 this is level 6.
constexpr uint32_t kProvisionalFullHeightChunks =
    static_cast<uint32_t>(kWorldHeightY / kChunkSizeY);
static_assert((kProvisionalFullHeightChunks &
               (kProvisionalFullHeightChunks - 1)) == 0,
               "World chunk span must be a power of two for LOD level math");
constexpr uint8_t kProvisionalFullHeightLevel =
    static_cast<uint8_t>(std::countr_zero(kProvisionalFullHeightChunks));
// Shift-safety bound only; the LOD service's level range is far below this.
constexpr uint8_t kProvisionalMaxLodLevel = 30;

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
                                      ChunkArchive* archive,
                                      size_t tile_cache_capacity) {
    tile_cache_capacity_ = tile_cache_capacity;
    StartAsync(config, archive);
}

MacroTerrainWorldgen::~MacroTerrainWorldgen() {
    // The async task captures `this`; make sure it finished before teardown.
    if (pending_.valid()) pending_.wait();
}

void MacroTerrainWorldgen::StartAsync(const MacroTerrainConfig& config,
                                      ChunkArchive* archive) {
    auto promise = std::make_shared<
        std::promise<std::shared_ptr<const MacroTerrainData>>>();
    pending_ = promise->get_future().share();
    // Done() fires the task immediately (single enqueue path via Fire).
    // The promise is settled on every path, including exceptions: waiters must
    // never hang on a broken generation.
    mi::TaskGraph::Get().CreateTask(
        [this, config, archive, promise]() {
            std::shared_ptr<const MacroTerrainData> data;
            const bool persist = archive && archive->IsOpen();
            try {
                if (persist) {
                    std::optional<ArchiveMacroTerrain> record;
                    // kNotFound and kVersionMismatch mean this world holds no
                    // macro terrain for the current config; generation is then
                    // the intended path. Any other status costs a full
                    // regeneration without a known cause, so it is reported.
                    const uint64_t config_hash = MacroTerrainGenerator::ConfigHash(config);
                    const auto status = archive->LoadMacroTerrain(config_hash, record);
                    if (status != ArchiveStatus::kOk
                        && status != ArchiveStatus::kNotFound
                        && status != ArchiveStatus::kVersionMismatch) {
                        MI_WARN("MacroTerrain: archive load failed ({}): {}",
                            static_cast<int>(status), archive->GetLastError());
                    } else if (status != ArchiveStatus::kOk) {
                        MI_INFO("MacroTerrain: no macro terrain for config {} in the world archive ({}), generating",
                            config_hash, static_cast<int>(status));
                    }
                    if (status == ArchiveStatus::kOk && record) {
                        SerializedMacroTerrain serialized;
                        serialized.seed = record->seed;
                        serialized.config_hash = record->config_hash;
                        serialized.width = record->width;
                        serialized.height = record->height;
                        serialized.plane_format_version = record->plane_format_version;
                        serialized.codec = record->codec;
                        serialized.planes = std::move(record->planes);
                        data = MacroTerrainGenerator::Deserialize(serialized, config);
                        if (data) MI_INFO("MacroTerrain: loaded from world archive");
                    }
                }
                if (!data) {
                    data = MacroTerrainGenerator::Generate(
                        config, [](float fraction, const char* stage) {
                            MI_INFO("MacroTerrain: {} {:.0f}%", stage, fraction * 100.0f);
                        });
                    if (data && persist) {
                        auto serialized = MacroTerrainGenerator::Serialize(*data);
                        ArchiveMacroTerrain record;
                        record.seed = serialized.seed;
                        record.config_hash = serialized.config_hash;
                        record.width = serialized.width;
                        record.height = serialized.height;
                        record.plane_format_version = serialized.plane_format_version;
                        record.codec = serialized.codec;
                        record.planes = std::move(serialized.planes);
                        const auto status = archive->SaveMacroTerrain(record);
                        if (status != ArchiveStatus::kOk) {
                            MI_WARN("MacroTerrain: archive save failed ({})",
                                static_cast<int>(status));
                        }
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
    oak_log_id_ = reg.GetBlockId("oak_log");
    oak_leaves_id_ = reg.GetBlockId("oak_leaves");
    block_ids_ready_ = true;
}

void MacroTerrainWorldgen::ResolveColumnStrata(const MesoSample& s, float slope,
                                               float wx, float wz,
                                               ColumnStrata& out) {
    const auto& cfg = macro_->GetConfig();
    out.height = std::clamp(static_cast<int>(std::lround(s.height)),
                            0, static_cast<int>(kWorldHeightY) - 1);
    out.water_level = s.water_level > 0.0f
        ? std::clamp(static_cast<int>(std::lround(s.water_level)),
                     0, static_cast<int>(kWorldHeightY) - 1)
        : 0;

    Landform lf = macro_->SampleLandform(wx, wz);
    float temperature = macro_->SampleTemperature(wx, wz);
    float precip = macro_->SamplePrecipitation(wx, wz);
    SurfaceMaterial mat = ChooseSurfaceMaterial(
        slope, temperature, precip, lf, s.height, cfg.sea_level_m);
    switch (mat) {
        case SurfaceMaterial::kGrass: out.surface = grass_id_; break;
        case SurfaceMaterial::kSand: out.surface = sand_id_; break;
        case SurfaceMaterial::kStone: out.surface = stone_id_; break;
        case SurfaceMaterial::kSnow: out.surface = snow_id_; break;
        default: out.surface = dirt_id_; break;
    }

    Lithology rock = macro_->SampleLithology(wx, wz);
    out.stone = rock == Lithology::kSandstone ? sandstone_id_ : stone_id_;
    bool arid = precip < 250.0f || lf == Landform::kBeach;
    out.soil = arid ? sand_id_ : dirt_id_;

    float soil_depth = macro_->SampleSoilDepth(wx, wz);
    out.soil_line = out.height -
        std::max(1, static_cast<int>(std::lround(soil_depth)));
}

BlockId MacroTerrainWorldgen::StrataBlockAt(const ColumnStrata& col,
                                            int64_t y0, int64_t y1,
                                            float y_mid) const {
    // Precedence mirrors the exact per-block rule (y0 == y1 there):
    // air/water above the surface, then bedrock floor, surface cover, soil,
    // stone. Coarse cells additionally give the surface material to the one
    // cell containing the column's top solid block (the LOD mip rule keeps
    // upper surface blocks too) and test the soil at the cell midpoint.
    if (y0 > col.height) {
        // A cell is water when its midpoint lies below the water surface,
        // which is its height in metres: the cell covers [y0, y1 + 1). A
        // block is water when its top does, so the water ends one block below
        // ColumnStrata::water_level. The sea surface is at a power of two,
        // which every LFC cell size divides: no cell of any level straddles
        // it, and a fold never lifts the sea.
        const float cell_mid_height = static_cast<float>(y0 + y1 + 1) * 0.5f;
        return cell_mid_height <= static_cast<float>(col.water_level) ? water_id_
                                                                      : air_id_;
    }
    if (y0 <= 0) return bedrock_id_;
    if (static_cast<int64_t>(col.height) <= y1) return col.surface;
    if (y_mid >= static_cast<float>(col.soil_line)) return col.soil;
    return col.stone;
}

void MacroTerrainWorldgen::GenerateChunk(MACROMC_WORLD_NAMESPACE::WorldShellData* /*shell*/,
                                         const MACROMC_WORLD_NAMESPACE::ChunkCoord& coord,
                                         MACROMC_WORLD_NAMESPACE::ChunkData* out_data) {
    using namespace MACROMC_WORLD_NAMESPACE;
    if (coord.y < 0 || coord.y >= static_cast<int>(kWorldChunkCountY)) return;
    if (!WaitReady()) return;
    EnsureBlockIds();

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

            float wx = static_cast<float>(base_x) + lx + 0.5f;
            float wz = static_cast<float>(base_z) + lz + 0.5f;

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

            ResolveColumnStrata(s, slope, wx, wz, columns[lz * kChunkSizeX + lx]);
        }
    }

    // Fill the vertical intersection, one 16-block section at a time.
    for (uint8_t sy = 0; sy < kSubChunksPerChunkY; ++sy) {
        int sec_y0 = base_y + static_cast<int>(sy) * static_cast<int>(kSubChunkSize);
        int sec_y1 = sec_y0 + static_cast<int>(kSubChunkSize) - 1;

        bool uniform_air = true, uniform_water = true, uniform_stone = true;
        BlockId first_stone = 0;
        // The section covers [sec_y0, sec_y1 + 1); the water surface is at
        // col.water_level (see StrataBlockAt).
        for (const auto& col : columns) {
            if (sec_y0 <= col.height || sec_y0 < col.water_level) uniform_air = false;
            bool water_here = col.water_level > col.height &&
                              sec_y0 > col.height && sec_y1 + 1 <= col.water_level;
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
                    BlockId id = StrataBlockAt(col, y, y, static_cast<float>(y));
                    if (id == air_id_) continue;
                    out_data->SetBlock(lx, static_cast<uint32_t>(y - base_y), lz, id);
                }
            }
        }
    }

    GenerateOriginTree(coord, out_data);
}

void MacroTerrainWorldgen::GenerateOriginTree(const ChunkCoord& coord, ChunkData* out_data) {
    using namespace MACROMC_WORLD_NAMESPACE;
    const int32_t base_x = coord.x * static_cast<int32_t>(kChunkSizeX);
    const int32_t base_y = coord.y * static_cast<int32_t>(kChunkSizeY);
    const int32_t base_z = coord.z * static_cast<int32_t>(kChunkSizeZ);
    if (base_x > kOriginTreeX + kOriginTreeRadius
        || base_x + static_cast<int32_t>(kChunkSizeX) - 1 < kOriginTreeX - kOriginTreeRadius
        || base_z > kOriginTreeZ + kOriginTreeRadius
        || base_z + static_cast<int32_t>(kChunkSizeZ) - 1 < kOriginTreeZ - kOriginTreeRadius) {
        return;
    }

    // The trunk stands on the ground block of the tree's column.
    const MesoSample ground = tile_cache_->GetHeightField().Evaluate(
        static_cast<float>(kOriginTreeX) + 0.5f, static_cast<float>(kOriginTreeZ) + 0.5f);
    const int32_t ground_y = std::clamp(static_cast<int32_t>(std::lround(ground.height)),
                                        0, static_cast<int32_t>(kWorldHeightY) - 1);
    const int32_t trunk_bottom = ground_y + 1;
    const int32_t trunk_top = trunk_bottom + kOriginTreeTrunk - 1;
    const int32_t canopy_top = trunk_top + 2;
    if (canopy_top >= static_cast<int32_t>(kWorldHeightY)) return;
    if (base_y > canopy_top || base_y + static_cast<int32_t>(kChunkSizeY) <= ground_y) return;

    // Writes the block of this chunk only, at an offset from the tree's
    // column; the tree spans up to four chunks.
    const auto place = [&](int32_t dx, int32_t y, int32_t dz, BlockData block) {
        const int32_t lx = kOriginTreeX + dx - base_x;
        const int32_t ly = y - base_y;
        const int32_t lz = kOriginTreeZ + dz - base_z;
        if (lx < 0 || lx >= static_cast<int32_t>(kChunkSizeX)
            || ly < 0 || ly >= static_cast<int32_t>(kChunkSizeY)
            || lz < 0 || lz >= static_cast<int32_t>(kChunkSizeZ)) {
            return;
        }
        out_data->SetBlock(static_cast<uint32_t>(lx), static_cast<uint32_t>(ly),
                           static_cast<uint32_t>(lz), block);
    };
    const BlockData log {oak_log_id_, MACROMC_REGISTRY_NAMESPACE::MakeBlockAxisState(
                                           MACROMC_REGISTRY_NAMESPACE::BlockAxis::kY)};
    const BlockData leaves {oak_leaves_id_, 0};
    const auto at = [](int32_t value, int32_t magnitude) {
        return value == magnitude || value == -magnitude;
    };

    // Vanilla replaces the ground block under a trunk with dirt.
    place(0, ground_y, 0, BlockData {dirt_id_, 0});
    for (int32_t y = trunk_bottom; y <= trunk_top; ++y) place(0, y, 0, log);

    for (int32_t dz = -kOriginTreeRadius; dz <= kOriginTreeRadius; ++dz) {
        for (int32_t dx = -kOriginTreeRadius; dx <= kOriginTreeRadius; ++dx) {
            // The trunk holds the middle of the two lower layers; the corners
            // stay out for a round crown.
            const bool corner = at(dx, kOriginTreeRadius) && at(dz, kOriginTreeRadius);
            if ((dx == 0 && dz == 0) || corner) continue;
            for (int32_t y = trunk_top - 1; y <= trunk_top; ++y) place(dx, y, dz, leaves);
        }
    }
    for (int32_t dz = -1; dz <= 1; ++dz) {
        for (int32_t dx = -1; dx <= 1; ++dx) {
            if (at(dx, 1) && at(dz, 1)) continue;
            place(dx, trunk_top + 1, dz, leaves);
        }
    }
    place(0, canopy_top, 0, leaves);
    place(1, canopy_top, 0, leaves);
    place(-1, canopy_top, 0, leaves);
    place(0, canopy_top, 1, leaves);
    place(0, canopy_top, -1, leaves);
}

void MacroTerrainWorldgen::GenerateProvisionalChunk(
    const MACROMC_WORLD_NAMESPACE::ChunkCoord& base_leaf_coord, uint8_t lod_level,
    MACROMC_WORLD_NAMESPACE::ChunkData* out_data) {
    using namespace MACROMC_WORLD_NAMESPACE;
    if (out_data == nullptr || lod_level > kProvisionalMaxLodLevel) return;
    if (!WaitReady()) return;
    EnsureBlockIds();

    // Node cell geometry: 2^level meters per horizontal cell, vertical cells
    // double only up to the full-height level, from which one node covers the
    // whole world column (base_leaf_coord.y == 0 there by construction).
    // base_leaf_coord is the minimum-corner leaf chunk, so its block origin
    // already carries the level scale.
    const int64_t cell_h = static_cast<int64_t>(1) << lod_level;
    const int64_t cell_v = static_cast<int64_t>(1) <<
        std::min<uint32_t>(lod_level, kProvisionalFullHeightLevel);
    const int64_t base_x = static_cast<int64_t>(base_leaf_coord.x) *
        static_cast<int64_t>(kChunkSizeX);
    const int64_t base_z = static_cast<int64_t>(base_leaf_coord.z) *
        static_cast<int64_t>(kChunkSizeZ);
    const int64_t base_y = static_cast<int64_t>(base_leaf_coord.y) *
        static_cast<int64_t>(kChunkSizeY);
    if (base_y >= static_cast<int64_t>(kWorldHeightY) ||
        base_y + static_cast<int64_t>(kChunkSizeY) * cell_v <= 0) {
        return;  // node entirely outside the world column: leave it empty
    }

    // World y span of each of the 64 vertical cells.
    int64_t cell_y0[kChunkSizeY], cell_y1[kChunkSizeY];
    float cell_ym[kChunkSizeY];
    for (uint32_t ly = 0; ly < kChunkSizeY; ++ly) {
        cell_y0[ly] = base_y + static_cast<int64_t>(ly) * cell_v;
        cell_y1[ly] = cell_y0[ly] + cell_v - 1;
        cell_ym[ly] = static_cast<float>(cell_y0[ly] + cell_y1[ly]) * 0.5f;
    }

    // One strata column per horizontal cell, evaluated at the cell center via
    // the shared meso height field (tiles are a cache of the same pure
    // function; a node may span many tiles). Slope uses central differences
    // at the cell scale: the 1m tile gradient would read as uniformly steep
    // walls at LOD resolutions.
    const MesoHeightField& field = tile_cache_->GetHeightField();
    const float fh = static_cast<float>(cell_h);
    ColumnStrata columns[kChunkSizeX * kChunkSizeZ];
    for (uint32_t lz = 0; lz < kChunkSizeZ; ++lz) {
        for (uint32_t lx = 0; lx < kChunkSizeX; ++lx) {
            float wx = static_cast<float>(base_x) + (static_cast<float>(lx) + 0.5f) * fh;
            float wz = static_cast<float>(base_z) + (static_cast<float>(lz) + 0.5f) * fh;
            MesoSample sample = field.Evaluate(wx, wz);
            float sx = (field.Evaluate(wx + fh, wz).height -
                        field.Evaluate(wx - fh, wz).height) / (2.0f * fh);
            float sz = (field.Evaluate(wx, wz + fh).height -
                        field.Evaluate(wx, wz - fh).height) / (2.0f * fh);
            float slope = std::sqrt(sx * sx + sz * sz);
            ResolveColumnStrata(sample, slope, wx, wz, columns[lz * kChunkSizeX + lx]);
        }
    }

    // Fill one 16-cell vertical section at a time; uniform sections take the
    // SubChunk::Fill fast path, only surface-crossing sections pay per-cell
    // writes (air cells stay unwritten to keep sections allocation-free).
    for (uint32_t sy = 0; sy < kSubChunksPerChunkY; ++sy) {
        const uint32_t ly0 = sy * kSubChunkSize;
        const uint32_t ly1 = ly0 + kSubChunkSize;

        BlockId first = StrataBlockAt(columns[0], cell_y0[ly0], cell_y1[ly0],
                                      cell_ym[ly0]);
        bool uniform = true;
        for (uint32_t lz = 0; lz < kChunkSizeZ && uniform; ++lz) {
            for (uint32_t lx = 0; lx < kChunkSizeX && uniform; ++lx) {
                const ColumnStrata& col = columns[lz * kChunkSizeX + lx];
                for (uint32_t ly = ly0; ly < ly1; ++ly) {
                    if (StrataBlockAt(col, cell_y0[ly], cell_y1[ly],
                                      cell_ym[ly]) != first) {
                        uniform = false;
                        break;
                    }
                }
            }
        }
        if (uniform && first == air_id_) continue;
        if (uniform) {
            uint8_t idx = out_data->GetPalette().FindOrAdd(first);
            uint8_t section_base = static_cast<uint8_t>(
                sy * kSubChunksPerChunkX * kSubChunksPerChunkZ);
            for (uint8_t sxz = 0;
                 sxz < kSubChunksPerChunkX * kSubChunksPerChunkZ; ++sxz) {
                out_data->GetSubChunk(static_cast<uint8_t>(section_base + sxz)).Fill(idx);
            }
            continue;
        }

        for (uint32_t lz = 0; lz < kChunkSizeZ; ++lz) {
            for (uint32_t lx = 0; lx < kChunkSizeX; ++lx) {
                const ColumnStrata& col = columns[lz * kChunkSizeX + lx];
                for (uint32_t ly = ly0; ly < ly1; ++ly) {
                    BlockId id = StrataBlockAt(col, cell_y0[ly], cell_y1[ly],
                                               cell_ym[ly]);
                    if (id == air_id_) continue;
                    out_data->SetBlock(lx, ly, lz, id);
                }
            }
        }
    }
}

MACROMC_WORLDGEN_NAMESPACE_END