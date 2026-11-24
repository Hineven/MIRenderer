/*
 * Created: 2026/11/10
 * Author:  hineven
 * See LICENSE for licensing.
 */

// =============================================================================
// macro_terrain_synthesis.cpp — M0 stage: reduced tectonic forcing fields.
//
// A low-relief continental surface evolves under uplift, horizontal advection
// and erosion. Curved convergent boundaries define two-sided orogenic wedges;
// they control forcing geometry without prescribing drainage divides or ridges.
// All fields are deterministic functions of world position and seed so local
// experiment domains and edge extension sample the same tectonic world.
// =============================================================================

#include "macro_terrain_internal.h"
#include "worldgen/terrain_noise.h"
#include <algorithm>
#include <cmath>
#include <iterator>

MACROMC_WORLDGEN_NAMESPACE_BEGIN

struct MacroTerrainData::SynthesisNoise {
    TerrainNoise continental;
    TerrainNoise uplift_broad;
    TerrainNoise lithology;
    TerrainNoise ocean_floor;
    TerrainNoise land_undulation;

    explicit SynthesisNoise(uint64_t seed)
        : continental(seed, 1), uplift_broad(seed, 7), lithology(seed, 8),
          ocean_floor(seed, 9), land_undulation(seed, 10) {}
};

void MacroTerrainData::InitSynthesisNoise() {
    synthesis_noise_ = std::make_unique<SynthesisNoise>(config_.seed);
}

MacroTerrainData::MacroTerrainData(const MacroTerrainConfig& config)
    : config_(config) {
    grid_width_ = config.GridWidth();
    grid_height_ = grid_width_;  // square domain
    size_t cells = GetCellCount();
    height_.resize(cells);
    lithology_.resize(cells);
    erosion_thickness_.resize(cells);
    InitSynthesisNoise();
}

MacroTerrainData::~MacroTerrainData() = default;

const char* LandformName(Landform landform) {
    switch (landform) {
        case Landform::kOcean: return "ocean";
        case Landform::kLake: return "lake";
        case Landform::kRiver: return "river";
        case Landform::kBeach: return "beach";
        case Landform::kPlain: return "plain";
        case Landform::kHill: return "hill";
        case Landform::kMountain: return "mountain";
        case Landform::kExtremeMountain: return "extreme_mountain";
        case Landform::kPlateau: return "plateau";
        default: return "unknown";
    }
}

const char* LithologyName(Lithology lithology) {
    switch (lithology) {
        case Lithology::kShale: return "shale";
        case Lithology::kSandstone: return "sandstone";
        case Lithology::kLimestone: return "limestone";
        case Lithology::kGranite: return "granite";
        case Lithology::kBasalt: return "basalt";
        case Lithology::kGneiss: return "gneiss";
        default: return "unknown";
    }
}

float LithologyErodibilityFactor(Lithology lithology) {
    switch (lithology) {
        case Lithology::kShale: return 2.0f;
        case Lithology::kSandstone: return 1.2f;
        case Lithology::kLimestone: return 0.9f;
        case Lithology::kGranite: return 0.55f;
        case Lithology::kBasalt: return 0.7f;
        case Lithology::kGneiss: return 0.45f;
        default: return 1.0f;
    }
}

namespace {

float EvaluateContinent(const MacroTerrainConfig& cfg,
                        const MacroTerrainData::SynthesisNoise& n,
                        float x, float z) {
    float wx, wz;
    n.continental.Warp(x, z, 90000.0f, 30000.0f, wx, wz);
    float c = n.continental.Fbm(wx / 180000.0f, wz / 180000.0f, 4);
    return Smoothstep(-0.12f + cfg.ocean_fraction_bias,
                      0.22f + cfg.ocean_fraction_bias, c);
}

float EvaluateBaseHeight(const MacroTerrainConfig& cfg,
                         const MacroTerrainData::SynthesisNoise& n,
                         float x, float z, float continent) {
    float ocean_t = 0.5f + 0.5f * n.ocean_floor.Fbm(
        x / 60000.0f, z / 60000.0f, 3);
    float ocean_h = Lerpf(150.0f, 460.0f, ocean_t);
    float land_t = 0.5f + 0.5f * n.land_undulation.Fbm(
        x / 45000.0f, z / 45000.0f, 3);
    float land_h = Lerpf(cfg.sea_level_m + 5.0f,
                         cfg.sea_level_m + cfg.initial_land_relief_m, land_t);
    // Inherited low-amplitude roughness seeds tributary initiation. It is an
    // initial condition, not a mountain mask: tectonics still supplies all of
    // the large-scale relief and the drainage network remains free to evolve.
    float detail = n.land_undulation.Fbm(x / 2600.0f, z / 2600.0f, 4)
                 + 0.25f * n.ocean_floor.Fbm(x / 650.0f, z / 650.0f, 2);
    land_h += cfg.initial_land_detail_m * detail;
    return Lerpf(ocean_h, land_h, continent);
}

// A boundary is expressed in its strike/normal frame. The small curvature
// approximation is valid because the along-strike wavelength is much longer
// than the wedge width. Each belt has a broad pro side and a narrow retro side.
struct OrogenSpec {
    float center_x;
    float center_z;
    float angle;
    float length;
    float bend;
    float phase;
    float kinematic_scale;
};

constexpr OrogenSpec kOrogens[] = {
    {-170000.0f, 125000.0f, 0.38f, 620000.0f, 65000.0f, 1.7f, 1.0f},
    {155000.0f, -85000.0f, 1.62f, 540000.0f, -52000.0f, 4.2f, 0.30f},
    {125000.0f, 255000.0f, -0.42f, 410000.0f, 38000.0f, 7.1f, 0.65f},
};

// Stable integer mixing gives every fault-bounded segment independent offsets
// and slip directions without adding another spatial noise field.
float SegmentRandom(uint64_t seed, int orogen_index, int segment, uint64_t channel) {
    uint64_t h = seed ^ (channel * 0x9E3779B97F4A7C15ULL)
               ^ (static_cast<uint64_t>(orogen_index + 1) * 0xD1B54A32D192ED03ULL);
    h ^= static_cast<uint64_t>(static_cast<int64_t>(segment))
       + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27;
    h *= 0x94D049BB133111EBULL;
    h ^= h >> 31;
    return static_cast<float>((h >> 40) & 0xFFFFFFULL) / 8388607.5f - 1.0f;
}

struct TectonicSample {
    float uplift = 0.0f;
    float velocity_x = 0.0f;
    float velocity_z = 0.0f;
    float stratigraphic_offset = 0.0f;
};

void EvaluateOrogen(const OrogenSpec& spec, int orogen_index,
                    const MacroTerrainConfig& cfg,
                    const MacroTerrainData::SynthesisNoise& noise,
                    float x, float z, TectonicSample& sample) {
    float cs = std::cos(spec.angle);
    float sn = std::sin(spec.angle);
    float qx = x - spec.center_x;
    float qz = z - spec.center_z;
    float s = qx * cs + qz * sn;
    float half_length = spec.length * 0.5f;
    if (std::abs(s) >= half_length) return;

    float normalized_s = s / spec.length;
    constexpr float kPi = 3.14159265358979323846f;
    float wave = kPi * normalized_s;
    float secondary = 3.0f * normalized_s + spec.phase;
    float bend = spec.bend * (std::sin(wave) + 0.12f * std::sin(secondary));
    float bend_derivative = spec.bend * (
        kPi * std::cos(wave) + 0.36f * std::cos(secondary)) / spec.length;

    float boundary_x = spec.center_x + cs * s - sn * bend;
    float boundary_z = spec.center_z + sn * s + cs * bend;
    float tx = cs - sn * bend_derivative;
    float tz = sn + cs * bend_derivative;
    float inv_length = 1.0f / std::sqrt(tx * tx + tz * tz);
    tx *= inv_length;
    tz *= inv_length;
    float nx = -tz;
    float nz = tx;
    float d = (x - boundary_x) * nx + (z - boundary_z) * nz;

    float width = d < 0.0f ? cfg.orogen_pro_width_m : cfg.orogen_retro_width_m;
    if (width <= 0.0f) return;
    // Uplift peaks at the convergent boundary and tapers throughout both wedges.
    // A broad full-rate core would become an un-dissected plateau before channels
    // can establish; the linear taper also gives each flank an initial downslope
    // direction without prescribing any channel or ridge geometry.
    float cross = std::max(0.0f, 1.0f - std::abs(d) / width);
    float end = 1.0f - Smoothstep(0.68f, 1.0f, std::abs(s) / half_length);
    float envelope = cross * end;
    if (envelope <= 0.0f) return;

    // Two-dimensional perturbations produce non-periodic, curved fault traces.
    // Faults offset the stratigraphic column only. Explicit shear and convergent
    // slowdown bands were rejected: non-conservative advection turned both into
    // conspicuous linear ridges and closed basins instead of natural ranges.
    float segment_length = cfg.fault_segment_length_m;
    float segment_s = s + segment_length * (
        0.18f * noise.uplift_broad.Fbm(s / 180000.0f, spec.phase + 9.1f, 2)
        + 0.12f * noise.lithology.Fbm(x / 24000.0f, z / 24000.0f, 2));
    float segment_coordinate = (segment_s + half_length) / segment_length;
    int segment = static_cast<int>(std::floor(segment_coordinate));

    float modulation = noise.uplift_broad.Fbm(
        s / 125000.0f, spec.phase, 2);
    float along = std::clamp(
        1.0f + cfg.orogen_uplift_variation * modulation, 0.05f, 1.35f);
    float activity = spec.kinematic_scale * envelope * along;
    if (cfg.orogen_uplift_detail_amplitude != 0.0f
        && cfg.orogen_uplift_detail_wavelength_m > 0.0f) {
        const float wavelength = cfg.orogen_uplift_detail_wavelength_m;
        float detail = noise.uplift_broad.Fbm(
            s / wavelength + 0.37f * spec.phase,
            d / (0.45f * wavelength) - 0.61f * spec.phase, 3);
        activity *= std::clamp(
            1.0f + cfg.orogen_uplift_detail_amplitude * detail, 0.10f, 2.0f);
    }
    float uplift = cfg.tectonic_uplift_max * activity;
    if (uplift <= sample.uplift) return;

    // The strongest local boundary owns both the kinematic field and its fault
    // offset. Overlapping belts never blend unrelated stratigraphic columns.
    sample.uplift = uplift;
    sample.stratigraphic_offset = 2.4f * SegmentRandom(
        cfg.seed, orogen_index, segment, 0xA24BAED4963EE407ULL);
    float velocity = cfg.tectonic_advection_speed * activity;
    sample.velocity_x = nx * velocity;
    sample.velocity_z = nz * velocity;
}

TectonicSample EvaluateTectonics(const MacroTerrainConfig& cfg,
                                 const MacroTerrainData::SynthesisNoise& noise,
                                 float x, float z, float continent) {
    TectonicSample sample;
    for (int k = 0; k < static_cast<int>(std::size(kOrogens)); ++k) {
        EvaluateOrogen(kOrogens[k], k, cfg, noise, x, z, sample);
    }
    sample.uplift *= continent;
    sample.velocity_x *= continent;
    sample.velocity_z *= continent;
    return sample;
}

} // namespace

void TerrainUpdateLithology(MacroTerrainData& data, TerrainScratch& scratch) {
    const auto& cfg = data.GetConfig();
    const int cells = static_cast<int>(data.GetCellCount());
    const float inv_thickness = 1.0f / cfg.stratigraphic_layer_thickness_m;
    constexpr Lithology kColumn[] = {
        Lithology::kShale, Lithology::kSandstone, Lithology::kLimestone,
        Lithology::kGranite, Lithology::kBasalt, Lithology::kGneiss,
    };
    constexpr int kUnitCount = static_cast<int>(std::size(kColumn));
    const auto& denudation = data.ErosionThickness();
    TerrainParallelFor(cells, [&](int kb, int ke) {
        for (int k = kb; k < ke; ++k) {
            size_t idx = static_cast<size_t>(k);
            float coordinate = scratch.stratigraphy[idx]
                             + denudation[idx] * inv_thickness;
            int64_t layer = static_cast<int64_t>(std::floor(coordinate));
            int unit = static_cast<int>((layer % kUnitCount + kUnitCount) % kUnitCount);
            Lithology rock = kColumn[unit];
            if (data.Height()[idx] < cfg.sea_level_m) {
                // The submarine reference column alternates sediment cover and
                // basaltic basement. It enters the same exhumation coordinate as
                // land instead of retaining an unrelated static noise patch.
                rock = (unit & 1) ? Lithology::kShale : Lithology::kBasalt;
            }
            data.LithologyMap()[idx] = static_cast<uint8_t>(rock);
            scratch.erodibility[idx] = cfg.spl_k_base * LithologyErodibilityFactor(rock);
        }
    });
}

float MacroTerrainData::SynthesisHeight(float world_x, float world_z) const {
    float continent = EvaluateContinent(config_, *synthesis_noise_, world_x, world_z);
    return EvaluateBaseHeight(config_, *synthesis_noise_, world_x, world_z, continent);
}

void TerrainSynthesize(MacroTerrainData& data, TerrainScratch& scratch) {
    const auto& cfg = data.GetConfig();
    const int w = data.GetWidth();
    const int h = data.GetHeight();
    const float half = cfg.domain_extent_m * 0.5f;
    const float cell = cfg.cell_size_m;
    const auto& noise = *data.synthesis_noise_;

    TerrainParallelRows(h, [&](int jb, int je) {
        for (int j = jb; j < je; ++j) {
            float z = cfg.domain_center_z_m - half + (j + 0.5f) * cell;
            for (int i = 0; i < w; ++i) {
                float x = cfg.domain_center_x_m - half + (i + 0.5f) * cell;
                size_t idx = static_cast<size_t>(j) * w + i;
                float continent = EvaluateContinent(cfg, noise, x, z);
                data.Height()[idx] = EvaluateBaseHeight(cfg, noise, x, z, continent);

                TectonicSample tectonics = EvaluateTectonics(
                    cfg, noise, x, z, continent);
                scratch.uplift[idx] = tectonics.uplift + 0.00002f * continent;
                scratch.velocity_x[idx] = tectonics.velocity_x;
                scratch.velocity_z[idx] = tectonics.velocity_z;

                // A tilted, domain-warped reference column supplies continuous
                // layer coordinates rather than a finished surface-rock map.
                // Denudation later exposes deeper units, and advection transports
                // the entire coordinate field with the owning tectonic block.
                float wx, wz;
                noise.lithology.Warp(x, z, 90000.0f, 28000.0f, wx, wz);
                float fold = 2.0f * noise.lithology.Fbm(
                    x / 72000.0f, z / 72000.0f, 3);
                scratch.stratigraphy[idx] =
                    (0.8660254038f * wx + 0.5f * wz) / 24000.0f
                    + fold + tectonics.stratigraphic_offset;
            }
        }
    });
    TerrainUpdateLithology(data, scratch);
}

MACROMC_WORLDGEN_NAMESPACE_END
