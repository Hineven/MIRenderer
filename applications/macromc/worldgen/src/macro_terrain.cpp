/*
 * Created: 2026/11/10
 * Author:  hineven
 * See LICENSE for licensing.
 */

// =============================================================================
// macro_terrain.cpp — MacroTerrainData storage / sampling and the pipeline
// driver (Generate / Save / Load). Stage implementations live in
// macro_terrain_synthesis.cpp, macro_terrain_erosion.cpp, macro_terrain_maps.cpp.
//
// Cache format (little-endian, raw planes, no compression):
//   header: magic u32, version u32, seed u64, config_hash u64, w i32, h i32
//   planes in the order listed in kPlaneOrder below, f32 or u8 per plane.
// Load validates magic / version / seed / config hash / sizes; any mismatch or
// short read returns nullptr so the caller regenerates.
// =============================================================================

#include "worldgen/macro_terrain.h"
#include "worldgen/terrain_noise.h"
#include "macro_terrain_internal.h"
#include "core/infra.h"
#include <xxhash.h>
#include <zstd.h>
#include <algorithm>
#include <array>
#include <new>
#include <vector>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

MACROMC_WORLDGEN_NAMESPACE_BEGIN

namespace {

constexpr uint32_t kCacheMagic = 0x4D435445;  // "MCTE"
constexpr uint32_t kCacheVersion = 2;

// zstd level for archive persistence: a one-time startup save, so favor ratio.
constexpr int kArchiveZstdLevel = 6;

struct PlaneDesc {
    const char* name;
    size_t offset;
    bool is_u8;
};

// Generation allocates these planes on entry to M2. Cache loading uses the same
// sizes before deserializing the raw planes; flow accumulation is allocated
// earlier because the erosion loop consumes it.
void AllocateDerivedPlanes(MacroTerrainData& data) {
    const size_t cells = data.GetCellCount();
    data.WaterLevel().resize(cells);
    data.LandformMap().resize(cells);
    data.SoilDepth().resize(cells);
    data.RiverWidth().resize(cells);
    data.RiverDepth().resize(cells);
    data.RiverDirection().resize(cells);
    data.Temperature().resize(cells);
    data.Precipitation().resize(cells);
    data.Vegetation().resize(cells);
    data.Albedo().resize(cells);
    data.Evaporation().resize(cells);
}

// Plane order is part of the file format; bump kCacheVersion when it changes.
#define TERRAIN_PLANES(X) \
    X(height, float) \
    X(water_level, float) \
    X(flow_acc, float) \
    X(landform, uint8_t) \
    X(lithology, uint8_t) \
    X(soil_depth, float) \
    X(river_width, float) \
    X(river_depth, float) \
    X(river_dir, uint8_t) \
    X(temperature, float) \
    X(precipitation, float) \
    X(vegetation, float) \
    X(albedo, float) \
    X(evaporation, float) \
    X(erosion_thickness, float)

#define COUNT_PLANE(name, type) +1
constexpr size_t kPlaneCount = 0 TERRAIN_PLANES(COUNT_PLANE);
#undef COUNT_PLANE

} // namespace

// The config constructor and destructor live in macro_terrain_synthesis.cpp
// where SynthesisNoise is complete (unique_ptr cleanup needs the full type).

int MacroTerrainData::ClampI(int i) const {
    return std::clamp(i, 0, grid_width_ - 1);
}

int MacroTerrainData::ClampJ(int j) const {
    return std::clamp(j, 0, grid_height_ - 1);
}

void MacroTerrainData::WorldToGrid(float world_x, float world_z,
                                   float& out_i, float& out_j) const {
    float half = config_.domain_extent_m * 0.5f;
    out_i = (world_x - config_.domain_center_x_m + half) / config_.cell_size_m - 0.5f;
    out_j = (world_z - config_.domain_center_z_m + half) / config_.cell_size_m - 0.5f;
}

float MacroTerrainData::SampleHeight(float world_x, float world_z) const {
    float gi, gj;
    WorldToGrid(world_x, world_z, gi, gj);
    float max_i = static_cast<float>(grid_width_ - 1);
    float max_j = static_cast<float>(grid_height_ - 1);

    // Outside the domain: C0 edge extension. The boundary value carries the
    // eroded terrain; the synthesis difference continues the large-scale shape.
    if (gi < 0.0f || gi > max_i || gj < 0.0f || gj > max_j) {
        float ci = std::clamp(gi, 0.0f, max_i);
        float cj = std::clamp(gj, 0.0f, max_j);
        float half = config_.domain_extent_m * 0.5f;
        float bx = config_.domain_center_x_m - half + (ci + 0.5f) * config_.cell_size_m;
        float bz = config_.domain_center_z_m - half + (cj + 0.5f) * config_.cell_size_m;
        float boundary = height_[Index(ClampI(static_cast<int>(std::lround(ci))),
                                       ClampJ(static_cast<int>(std::lround(cj))))];
        return boundary + SynthesisHeight(world_x, world_z) - SynthesisHeight(bx, bz);
    }

    // Bilinear interpolation between cell centers.
    int i0 = static_cast<int>(std::floor(gi));
    int j0 = static_cast<int>(std::floor(gj));
    int i1 = std::min(i0 + 1, grid_width_ - 1);
    int j1 = std::min(j0 + 1, grid_height_ - 1);
    float fx = gi - i0;
    float fz = gj - j0;
    float h00 = height_[Index(i0, j0)];
    float h10 = height_[Index(i1, j0)];
    float h01 = height_[Index(i0, j1)];
    float h11 = height_[Index(i1, j1)];
    return Lerpf(Lerpf(h00, h10, fx), Lerpf(h01, h11, fx), fz);
}

namespace {

template <typename T>
T SampleNearest(const std::vector<T>& plane, int w, int h,
                float gi, float gj) {
    int i = std::clamp(static_cast<int>(std::lround(gi)), 0, w - 1);
    int j = std::clamp(static_cast<int>(std::lround(gj)), 0, h - 1);
    return plane[static_cast<size_t>(j) * w + i];
}

} // namespace

float MacroTerrainData::SampleWaterLevel(float world_x, float world_z) const {
    float gi, gj;
    WorldToGrid(world_x, world_z, gi, gj);
    return SampleNearest(water_level_, grid_width_, grid_height_, gi, gj);
}

Landform MacroTerrainData::SampleLandform(float world_x, float world_z) const {
    float gi, gj;
    WorldToGrid(world_x, world_z, gi, gj);
    return static_cast<Landform>(SampleNearest(landform_, grid_width_, grid_height_, gi, gj));
}

Lithology MacroTerrainData::SampleLithology(float world_x, float world_z) const {
    float gi, gj;
    WorldToGrid(world_x, world_z, gi, gj);
    return static_cast<Lithology>(SampleNearest(lithology_, grid_width_, grid_height_, gi, gj));
}

float MacroTerrainData::SampleSoilDepth(float world_x, float world_z) const {
    float gi, gj;
    WorldToGrid(world_x, world_z, gi, gj);
    return SampleNearest(soil_depth_, grid_width_, grid_height_, gi, gj);
}

float MacroTerrainData::SampleTemperature(float world_x, float world_z) const {
    float gi, gj;
    WorldToGrid(world_x, world_z, gi, gj);
    return SampleNearest(temperature_, grid_width_, grid_height_, gi, gj);
}

float MacroTerrainData::SamplePrecipitation(float world_x, float world_z) const {
    float gi, gj;
    WorldToGrid(world_x, world_z, gi, gj);
    return SampleNearest(precipitation_, grid_width_, grid_height_, gi, gj);
}

float MacroTerrainData::SampleVegetation(float world_x, float world_z) const {
    float gi, gj;
    WorldToGrid(world_x, world_z, gi, gj);
    return SampleNearest(vegetation_, grid_width_, grid_height_, gi, gj);
}

float MacroTerrainData::CellSlope(int i, int j) const {
    i = ClampI(i);
    j = ClampJ(j);
    float dx = config_.cell_size_m;
    float l = height_[Index(ClampI(i - 1), j)];
    float r = height_[Index(ClampI(i + 1), j)];
    float u = height_[Index(i, ClampJ(j - 1))];
    float d = height_[Index(i, ClampJ(j + 1))];
    float dzdx = (r - l) / (2.0f * dx);
    float dzdz = (d - u) / (2.0f * dx);
    return std::sqrt(dzdx * dzdx + dzdz * dzdz);
}

bool MacroTerrainData::FindSpawn(float center_x, float center_z, float search_radius_m,
                                 float& out_x, float& out_y, float& out_z) const {
    // Expanding square rings at 100m steps; first suitable column wins. The
    // order is deterministic, so the same world always yields the same spawn.
    float step = 100.0f;
    int max_ring = static_cast<int>(search_radius_m / step);
    for (int ring = 0; ring <= max_ring; ++ring) {
        float r = ring * step;
        int samples = std::max(1, ring * 8);
        for (int s = 0; s < samples; ++s) {
            float angle = 6.28318530718f * s / samples;
            float x = center_x + r * std::cos(angle);
            float z = center_z + r * std::sin(angle);
            float h = SampleHeight(x, z);
            if (h < config_.sea_level_m + 20.0f) continue;
            Landform lf = SampleLandform(x, z);
            if (lf == Landform::kRiver || lf == Landform::kLake ||
                lf == Landform::kOcean || lf == Landform::kExtremeMountain) {
                continue;
            }
            float gi, gj;
            WorldToGrid(x, z, gi, gj);
            if (CellSlope(static_cast<int>(std::lround(gi)),
                          static_cast<int>(std::lround(gj))) > 0.35f) {
                continue;
            }
            out_x = x;
            out_y = h + 2.0f;
            out_z = z;
            return true;
        }
    }
    return false;
}

// =============================================================================
// Pipeline driver
// =============================================================================

std::unique_ptr<MacroTerrainData> MacroTerrainGenerator::Generate(
    const MacroTerrainConfig& config, const MacroTerrainProgressFn& progress,
    MacroTerrainProfile* profile, MacroTerrainTrace* trace) {
    if (profile) *profile = {};
    int w = config.GridWidth();
    if (w < 4 || config.cell_size_m <= 0.0f || config.erosion_iterations < 0 ||
        config.fault_segment_length_m <= 0.0f ||
        config.stratigraphic_layer_thickness_m <= 0.0f) {
        MI_WARN("MacroTerrainGenerator: invalid config (grid width {})", w);
        return nullptr;
    }
    auto data = std::make_unique<MacroTerrainData>(config);
    data->FlowAccumulation().resize(data->GetCellCount());
    TerrainScratch scratch;
    scratch.Resize(data->GetCellCount());
    if (trace) {
        trace->Reset(data->GetCellCount());
        scratch.trace = trace;
    }

    if (progress) progress(0.0f, "synthesis");
    {
        TerrainStageTimer timer(profile ? &profile->synthesis_seconds : nullptr);
        TerrainSynthesize(*data, scratch);
    }
    if (trace) {
        trace->initial_height_m = data->Height();
        const float years = static_cast<float>(config.erosion_iterations) *
                            config.time_step_years;
        for (int j = 0; j < data->GetHeight(); ++j) {
            for (int i = 0; i < data->GetWidth(); ++i) {
                const size_t idx = static_cast<size_t>(j) * data->GetWidth() + i;
                const bool boundary = i == 0 || j == 0 ||
                                      i == data->GetWidth() - 1 ||
                                      j == data->GetHeight() - 1;
                trace->integrated_uplift_m[idx] = boundary ? 0.0f : scratch.uplift[idx] * years;
            }
        }
    }
    if (progress) progress(0.10f, "synthesis done");

    TerrainEvolveErosion(*data, scratch, progress, profile);
    if (trace) {
        trace->evolved_height_m = data->Height();
        trace->erosion_receiver = scratch.receiver;
    }
    // Transient elevations may exceed the voxel column during orogeny. Keeping
    // those gradients intact lets rivers continue incising; clipping during the
    // loop would create flat pits that the SPL deliberately skips. Map the final
    // DEM through a monotone soft ceiling instead: even transient peaks far above
    // the world height retain finite relief and cannot become artificial flat lakes.
    const float h_max = config.world_height_m - 1.0f;
    const float knee = h_max * 0.7f;
    const float range = h_max - knee;
    for (float& height : data->Height()) {
        if (height > knee) height = knee + range * std::tanh((height - knee) / range);
    }
    AllocateDerivedPlanes(*data);
    TerrainDeriveMaps(*data, scratch, progress, profile);
    return data;
}

namespace {

// Offsets of the padding bytes of MacroTerrainConfig.
//
// ConfigHash hashes the object representation, so equal values must also
// produce equal padding. `MacroTerrainConfig config {}` aggregate-initializes
// the members and leaves padding holding whatever was at that address, and
// MSVC implements the copy of this trivially copyable struct as memcpy, which
// carries that padding along. The padding is therefore found here instead:
// default construction over storage filled with two different patterns writes
// the members only, so the bytes that still differ between the two are
// padding.
std::vector<size_t> DetectConfigPadding() {
    constexpr size_t size = sizeof(MacroTerrainConfig);
    alignas(MacroTerrainConfig) unsigned char storage[size];
    std::array<std::array<unsigned char, size>, 2> representations;
    for (const unsigned char fill : {0x00, 0xFF}) {
        std::memset(storage, fill, size);
        const auto& object = *::new (static_cast<void*>(storage)) MacroTerrainConfig {};
        std::memcpy(representations[fill ? 1 : 0].data(), &object, size);
    }
    std::vector<size_t> padding;
    for (size_t offset = 0; offset < size; ++offset) {
        if (representations[0][offset] != representations[1][offset]) padding.push_back(offset);
    }
    return padding;
}

// The padding ConfigHash writes, little-endian in offset order.
//
// Archives on disk were written while the padding was uninitialized. On the
// usual startup path it held this value, so the macro terrain record, and
// every exact chunk and LOD node keyed by the config hash, were stored under
// the hash of this representation. Pinning the padding to it keeps them
// valid. Changing it invalidates every archive.
constexpr uint32_t kConfigHashPadding = 0x00007FFFu;
// Algorithm changes that alter generated terrain must also change archive identities.
constexpr uint64_t kGenerationVersion = 2;

} // namespace

uint64_t MacroTerrainGenerator::ConfigHash(const MacroTerrainConfig& config) {
    static const std::vector<size_t> padding = DetectConfigPadding();
    MacroTerrainConfig canonical = config;
    auto* bytes = reinterpret_cast<unsigned char*>(&canonical);
    for (size_t index = 0; index < padding.size(); ++index) {
        bytes[padding[index]] = static_cast<unsigned char>(kConfigHashPadding >> (8 * (index & 3)));
    }
    const uint64_t config_hash = XXH64(&canonical, sizeof(canonical), 0x5EED);
    return XXH64(&kGenerationVersion, sizeof(kGenerationVersion), config_hash);
}

uint64_t MacroTerrainGenerator::HeightHash(const MacroTerrainData& data) {
    return XXH64(data.Height().data(), data.Height().size() * sizeof(float), 0);
}

uint64_t MacroTerrainGenerator::DataHash(const MacroTerrainData& data) {
    XXH64_state_t* state = XXH64_createState();
    XXH64_reset(state, 0);
    data.VisitPlanes([&](const void* ptr, size_t size) {
        XXH64_update(state, ptr, size);
    });
    uint64_t result = XXH64_digest(state);
    XXH64_freeState(state);
    return result;
}

// =============================================================================
// Serialization
// =============================================================================

void MacroTerrainData::VisitPlanes(const PlaneVisitor& fn) const {
    size_t cells = GetCellCount();
#define VISIT_PLANE(name, type) \
    fn(name##_.data(), cells * sizeof(type));
    TERRAIN_PLANES(VISIT_PLANE)
#undef VISIT_PLANE
}

void MacroTerrainData::VisitPlanesMutable(const MutablePlaneVisitor& fn) {
    size_t cells = GetCellCount();
#define VISIT_PLANE(name, type) \
    fn(name##_.data(), cells * sizeof(type));
    TERRAIN_PLANES(VISIT_PLANE)
#undef VISIT_PLANE
}

bool MacroTerrainGenerator::Save(const MacroTerrainData& data, const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) {
        MI_WARN("MacroTerrain Save: cannot open '{}' for writing", path);
        return false;
    }
    bool ok = true;
    auto write = [&](const void* ptr, size_t size) {
        if (ok && std::fwrite(ptr, 1, size, f) != size) ok = false;
    };

    uint32_t magic = kCacheMagic, version = kCacheVersion;
    uint64_t seed = data.GetConfig().seed;
    uint64_t hash = ConfigHash(data.GetConfig());
    int32_t w = data.GetWidth(), h = data.GetHeight();
    write(&magic, 4);
    write(&version, 4);
    write(&seed, 8);
    write(&hash, 8);
    write(&w, 4);
    write(&h, 4);
    data.VisitPlanes(write);

    if (std::fclose(f) != 0) ok = false;
    if (!ok) {
        MI_WARN("MacroTerrain Save: write failed for '{}'", path);
        std::remove(path.c_str());
    }
    return ok;
}

std::unique_ptr<MacroTerrainData> MacroTerrainGenerator::Load(
    const std::string& path, const MacroTerrainConfig& config) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return nullptr;  // missing cache is normal: caller regenerates
    bool ok = true;
    auto read = [&](void* ptr, size_t size) {
        if (ok && std::fread(ptr, 1, size, f) != size) ok = false;
    };

    uint32_t magic = 0, version = 0;
    uint64_t seed = 0, hash = 0;
    int32_t w = 0, h = 0;
    read(&magic, 4);
    read(&version, 4);
    read(&seed, 8);
    read(&hash, 8);
    read(&w, 4);
    read(&h, 4);
    if (!ok || magic != kCacheMagic || version != kCacheVersion ||
        seed != config.seed || hash != ConfigHash(config) ||
        w != config.GridWidth() || h != config.GridWidth()) {
        std::fclose(f);
        return nullptr;
    }

    auto data = std::make_unique<MacroTerrainData>(config);
    data->FlowAccumulation().resize(data->GetCellCount());
    AllocateDerivedPlanes(*data);
    data->VisitPlanesMutable(read);

    std::fclose(f);
    if (!ok) {
        MI_WARN("MacroTerrain Load: corrupt cache '{}', will regenerate", path);
        return nullptr;
    }
    return data;
}

SerializedMacroTerrain MacroTerrainGenerator::Serialize(const MacroTerrainData& data) {
    SerializedMacroTerrain out;
    out.seed = data.GetConfig().seed;
    out.config_hash = ConfigHash(data.GetConfig());
    out.width = data.GetWidth();
    out.height = data.GetHeight();
    out.plane_format_version = kCacheVersion;
    out.codec = kMacroTerrainCodecZstd;
    out.planes.reserve(kPlaneCount);
    data.VisitPlanes([&](const void* ptr, size_t size) {
        std::vector<uint8_t> compressed(ZSTD_compressBound(size));
        const size_t written = ZSTD_compress(compressed.data(), compressed.size(),
            ptr, size, kArchiveZstdLevel);
        if (ZSTD_isError(written)) {
            throw std::runtime_error(std::string("MacroTerrain Serialize: zstd failed: ")
                + ZSTD_getErrorName(written));
        }
        compressed.resize(written);
        out.planes.push_back(std::move(compressed));
    });
    return out;
}

std::unique_ptr<MacroTerrainData> MacroTerrainGenerator::Deserialize(
    const SerializedMacroTerrain& serialized, const MacroTerrainConfig& config) {
    if (serialized.codec != kMacroTerrainCodecZstd
        || serialized.plane_format_version != kCacheVersion
        || serialized.seed != config.seed
        || serialized.config_hash != ConfigHash(config)
        || serialized.width != config.GridWidth()
        || serialized.height != config.GridWidth()
        || serialized.planes.size() != kPlaneCount) {
        MI_WARN("MacroTerrain Deserialize: record does not match the config "
            "(codec {}, format {}, seed {}, config hash {}, {}x{}, {} planes), will regenerate",
            serialized.codec, serialized.plane_format_version, serialized.seed,
            serialized.config_hash, serialized.width, serialized.height,
            serialized.planes.size());
        return nullptr;
    }
    auto data = std::make_unique<MacroTerrainData>(config);
    data->FlowAccumulation().resize(data->GetCellCount());
    AllocateDerivedPlanes(*data);
    size_t plane_index = 0;
    bool ok = true;
    data->VisitPlanesMutable([&](void* ptr, size_t size) {
        if (!ok || plane_index >= serialized.planes.size()) { ok = false; return; }
        const auto& compressed = serialized.planes[plane_index++];
        const size_t written = ZSTD_decompress(ptr, size, compressed.data(), compressed.size());
        if (ZSTD_isError(written) || written != size) ok = false;
    });
    if (!ok) {
        MI_WARN("MacroTerrain Deserialize: corrupt compressed planes, will regenerate");
        return nullptr;
    }
    return data;
}

MACROMC_WORLDGEN_NAMESPACE_END