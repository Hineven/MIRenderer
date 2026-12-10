/*
 * Created: 2026/11/10
 * Author:  hineven
 * See LICENSE for licensing.
 */

// =============================================================================
// macro_terrain.h — Macro-scale terrain data and generator (Layer 1 of 3).
//
// Pre-generates a 500x500km domain at 100m resolution via tectonic uplift
// synthesis + stream-power fluvial erosion + hillslope diffusion, then derives
// hydrology, landform, geology and climate-proxy maps from the evolved DEM.
// The maps feed both the meso/voxel layers and the future weather simulation.
//
// Design: applications/macromc/planning/TERRAIN_PIPELINE_DESIGN.md
//
// Contract:
//   - All heights are absolute elevations in meters. The ocean surface is set by
//     MacroTerrainConfig::sea_level_m (512m by default). Surviving lake surfaces
//     are flattened down to 64m multiples, with their flooded basins moved too.
//   - Grid cell (i,j) center sits at world (x,z) =
//     (center_x-extent/2 + (i+0.5)*cell,
//      center_z-extent/2 + (j+0.5)*cell); row-major j*W+i.
//   - Generation is deterministic for a given config. At runtime the result is
//     persisted inside the world archive (compressed per plane, keyed by config
//     hash); the offline tool uses a standalone raw .bin cache (Save/Load).
//   - Sampling outside the domain uses C0 edge extension (boundary value plus
//     the continuation of the un-eroded synthesis field).
//   - Generate() may run on any thread; it uses the TaskGraph for row-parallel
//     passes when the singleton is initialized, and runs serially otherwise.
// =============================================================================

#ifndef MACROMC_WORLDGEN_MACRO_TERRAIN_H
#define MACROMC_WORLDGEN_MACRO_TERRAIN_H

#include "worldgen/common.h"
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

MACROMC_WORLDGEN_NAMESPACE_BEGIN

// Pipeline scratch (macro_terrain_internal.h); named here for the friend
// declaration of the synthesis stage.
struct TerrainScratch;

// Landform classes (Meybeck-style relief classification + water bodies).
enum class Landform : uint8_t {
    kOcean = 0,
    kLake,
    kRiver,
    kBeach,
    kPlain,
    kHill,
    kMountain,
    kExtremeMountain,
    kPlateau,
    kCount
};

const char* LandformName(Landform landform);

// Surface rock classes. The erodibility multiplier of each class feeds the
// stream-power solver, so lithology controls differential erosion.
enum class Lithology : uint8_t {
    kShale = 0,     // soft
    kSandstone,
    kLimestone,
    kGranite,       // hard
    kBasalt,
    kGneiss,        // hardest
    kCount
};

const char* LithologyName(Lithology lithology);
float LithologyErodibilityFactor(Lithology lithology);

// Surface cover material decided by the meso layer, consumed by the voxel
// layer as the top block of each column.
enum class SurfaceMaterial : uint8_t {
    kGrass = 0,
    kDirt,
    kSand,
    kStone,
    kSnow,
    kCount
};

// Plain-old-data on purpose: the whole struct is hashed for cache invalidation.
struct MacroTerrainConfig {
    uint64_t seed = 12345;
    float domain_extent_m = 500000.0f;   // square domain edge length
    // Domain center in world coordinates. Synthesis always samples global
    // coordinates, so experiment crops share the deployment world's noise.
    float domain_center_x_m = 0.0f;
    float domain_center_z_m = 0.0f;
    float cell_size_m = 100.0f;
    // The sea surface lies at a power of two. The cells of every LFC level
    // are aligned to powers of two, so no fold lifts the surface to the top
    // of its cell: the sea stays flat where the exact chunks end.
    float sea_level_m = 512.0f;
    float world_height_m = 4096.0f;      // voxel column height; final DEM is softly mapped below it

    // Erosion loop.
    int erosion_iterations = 80;
    float time_step_years = 30000.0f;
    // Recompute priority-flood routing every N iterations; between updates the
    // receiver / accumulation are reused (they evolve slowly). The SPL skips
    // pit cells, so stale routing only stalls incision briefly.
    int routing_stride = 2;
    float spl_k_base = 2.0e-6f;          // bedrock erodibility, m^(1-2m)/yr
    float spl_area_exponent = 0.5f;      // m in E = K A^m S^n (n fixed at 1)
    float diffusion_number = 0.005f;     // mountain bedrock creep D*dt/dx^2 per substep;
                                         // low value preserves 1-3 km fluvial dissection
    int diffusion_substeps = 3;
    // Lowland creep number for spatially adaptive diffusion (thick soil smooths
    // faster than bedrock). 0 = uniform diffusion_number everywhere. When >0,
    // cells below ~700m use this value, blending to diffusion_number by ~1200m.
    // Must stay < 0.25 for explicit stability.
    float diffusion_plain_number = 0.1f;
    // Nonlinear hillslope transport (Roering 1999): face flux is amplified by
    // 1/(1-(S/S_c)^2) as the face slope S approaches the critical slope S_c,
    // pinning steep hillslopes near S_c while gentle slopes keep linear creep.
    // 0 disables the nonlinearity and uses linear diffusion. Stability requires
    // diffusion_number / (1-0.81) < 0.25 with the 0.9*S_c amplification cap.
    float hillslope_critical_slope = 0.0f;  // tan(angle); 0.7 ~ 35 deg
    // Smooth noise added to the D8 priority-flood key (not to the DEM). On gentle
    // planar slopes the flood tie-break otherwise locks into fixed grid
    // directions and carves straight 45-degree rills; the jitter makes channel
    // initiation meander. Amplitude in meters. The wavelength also seeds the
    // first-order valley spacing: ~400m gives fine rills, ~1500m gives the
    // km-scale valleys of real range DEMs.
    float flow_routing_jitter_m = 2.0f;
    float flow_routing_jitter_wavelength_m = 400.0f;
    // Experimental erosion routing: 0 = priority-flood single-receiver D8,
    // 1 = Tarboton D-infinity split between two adjacent receivers,
    // 2 = distance-normalized steepest-descent D8 on the filled surface,
    // 3 = slope-weighted multiple-flow direction on the filled surface (default).
    // Final hydrology always uses exact keys. Full D-infinity ignores jitter.
    int erosion_flow_mode = 3;
    // Holmgren-style slope exponent for MFD. Larger values concentrate more
    // discharge into the steepest receivers; 1 is the broadest distribution.
    float mfd_slope_exponent = 2.0f;
    // Initial continental surface and reduced tectonic kinematics. Mountains
    // emerge from uplift, horizontal advection and erosion on this low-relief
    // surface; no initial mountain or plateau height mask is applied.
    float ocean_fraction_bias = 0.0f;    // shifts the continental mask threshold
    float initial_land_relief_m = 120.0f;
    float initial_land_detail_m = 60.0f; // inherited 0.6-3km roughness, m
    float tectonic_uplift_max = 0.0045f; // peak rock uplift, m/yr
    float tectonic_advection_speed = 0.0050f; // horizontal rock speed, m/yr
    int advection_stride = 4;             // erosion iterations per semi-Lagrangian step
    // 0 = bilinear comparison, 1 = Catmull-Rom clamped to the source footprint.
    int advection_interpolation = 1;
    // Asymmetric two-sided orogenic wedge widths. The pro-wedge is broader;
    // advection carries topography toward the narrower retro-wedge.
    float orogen_pro_width_m = 90000.0f;
    float orogen_retro_width_m = 55000.0f;
    // Along-strike uplift modulation. This varies forcing rather than drawing
    // ridge geometry, so drainage remains free to reorganize across the belt.
    float orogen_uplift_variation = 1.2f;
    // Secondary 2D forcing inside each wedge. Zero disables it and preserves
    // the baseline exactly; positive values create belt-scale uplift corridors
    // where trunk valleys and subsidiary divides can localize during erosion.
    float orogen_uplift_detail_amplitude = 0.25f;
    float orogen_uplift_detail_wavelength_m = 40000.0f;
    // Curved fault-bounded segments displace the initial stratigraphic column.
    // They do not insert height steps or independent uplift / shear bands.
    float fault_segment_length_m = 90000.0f;
    // Thickness of one unit in the six-rock reference stratigraphic column.
    // Cumulative denudation divided by this value advances the exposed unit.
    float stratigraphic_layer_thickness_m = 500.0f;

    // Hydrology / classification.
    float river_threshold_area_m2 = 6.0e6f;  // base channel-initiation area
    float lake_min_depth_m = 2.0f;
    float lake_min_area_m2 = 4.0e5f;     // smaller ponds drain back to land
    // First-order lacustrine sedimentation cap over the erosion window: closed
    // basin floors rise by up to this much before classification, so shallow
    // basins become lacustrine plains and only deep basins keep lakes. Real
    // rates (0.01-0.1 mm/yr) give 24-240 m per 2.4 Myr; 20 m is conservative.
    float basin_infill_m = 20.0f;
    float relief_window_cells = 10;      // half-window for local relief (1km)

    // Climate proxies.
    float temperature_south_c = 24.0f;   // sea-level annual mean at south edge
    float temperature_north_c = 10.0f;   // ... at north edge
    float lapse_rate_c_per_km = 6.5f;
    float precip_base_mm = 900.0f;
    float snow_cover_temp_c = -2.0f;     // annual mean below => permanent snow

    int GridWidth() const {
        return static_cast<int>(domain_extent_m / cell_size_m);
    }
};

// Progress callback: fraction in [0,1] plus a stage label. Called from the
// generating thread; keep it cheap (logging / UI progress only).
using MacroTerrainProgressFn = std::function<void(float fraction, const char* stage)>;

// Optional wall-clock breakdown for generation experiments. Each field
// accumulates across all iterations; Generate resets the struct on entry.
struct MacroTerrainProfile {
    double synthesis_seconds = 0.0;
    double routing_seconds = 0.0;
    double stream_power_seconds = 0.0;
    double diffusion_seconds = 0.0;
    double advection_seconds = 0.0;
    double uplift_seconds = 0.0;
    double hydrology_seconds = 0.0;
    double relief_seconds = 0.0;
    double surface_maps_seconds = 0.0;
    int routing_calls = 0;
};

// Optional generation-only evolution trace. These planes are experiment outputs,
// never serialized and empty unless explicitly requested from Generate.
struct MacroTerrainTrace {
    std::vector<float> initial_height_m;
    std::vector<float> integrated_uplift_m;
    std::vector<float> advection_net_m;
    std::vector<float> advection_absolute_m;
    std::vector<float> last_advection_before_m;
    std::vector<float> last_advection_after_m;
    std::vector<float> evolved_height_m;
    // Last jittered erosion receiver, captured before exact final hydrology.
    std::vector<int32_t> erosion_receiver;
    int advection_steps = 0;

    void Reset(size_t cells) {
        initial_height_m.assign(cells, 0.0f);
        integrated_uplift_m.assign(cells, 0.0f);
        advection_net_m.assign(cells, 0.0f);
        advection_absolute_m.assign(cells, 0.0f);
        last_advection_before_m.assign(cells, 0.0f);
        last_advection_after_m.assign(cells, 0.0f);
        evolved_height_m.assign(cells, 0.0f);
        erosion_receiver.assign(cells, -1);
        advection_steps = 0;
    }
};

// =============================================================================
// MacroTerrainData — persistent map planes plus sampling helpers.
//
// Plane inventory (all W*H, row-major):
//   height          f32  evolved surface elevation (m)
//   water_level     f32  unified static water surface: ocean=sea level,
//                        lake=fill level, river=channel water surface, 0=dry
//   flow_acc        f32  upstream drainage area (m^2), for debug / weather
//   landform        u8   Landform
//   lithology       u8   Lithology (surface bedrock)
//   soil_depth      f32  regolith thickness (m)
//   river_width     f32  channel top width (m), 0 where no river
//   river_depth     f32  channel bankfull depth (m)
//   river_dir       u8   D8 flow direction 0..7 (E,NE,N,NW,W,SW,S,SE), 255=none
//   temperature     f32  annual mean 2m temperature (C)
//   precipitation   f32  annual precipitation (mm)
//   vegetation      f32  vegetation cover fraction [0,1]
//   albedo          f32  broadband surface albedo [0,1]
//   evaporation     f32  annual actual evaporation proxy (mm)
//   erosion_thickness f32 cumulative denudation (m), geological exhumation proxy
// =============================================================================
class MacroTerrainData {
public:
    // Opaque synthesis noise state, defined in macro_terrain_synthesis.cpp.
    // Public so the synthesis stage helpers can name the type; the instance
    // itself stays private.
    struct SynthesisNoise;

    MacroTerrainData() = default;
    explicit MacroTerrainData(const MacroTerrainConfig& config);
    // Out-of-line: SynthesisNoise is incomplete in consumer TUs.
    ~MacroTerrainData();

    const MacroTerrainConfig& GetConfig() const { return config_; }
    int GetWidth() const { return grid_width_; }
    int GetHeight() const { return grid_height_; }
    size_t GetCellCount() const {
        return static_cast<size_t>(grid_width_) * grid_height_;
    }
    float GetCellSize() const { return config_.cell_size_m; }

    // Plane access. Mutable access is for the generator stages only; consumers
    // treat the data as immutable once generation completes.
    std::vector<float>& Height() { return height_; }
    const std::vector<float>& Height() const { return height_; }
    std::vector<float>& WaterLevel() { return water_level_; }
    const std::vector<float>& WaterLevel() const { return water_level_; }
    std::vector<float>& FlowAccumulation() { return flow_acc_; }
    const std::vector<float>& FlowAccumulation() const { return flow_acc_; }
    std::vector<uint8_t>& LandformMap() { return landform_; }
    const std::vector<uint8_t>& LandformMap() const { return landform_; }
    std::vector<uint8_t>& LithologyMap() { return lithology_; }
    const std::vector<uint8_t>& LithologyMap() const { return lithology_; }
    std::vector<float>& SoilDepth() { return soil_depth_; }
    const std::vector<float>& SoilDepth() const { return soil_depth_; }
    std::vector<float>& RiverWidth() { return river_width_; }
    const std::vector<float>& RiverWidth() const { return river_width_; }
    std::vector<float>& RiverDepth() { return river_depth_; }
    const std::vector<float>& RiverDepth() const { return river_depth_; }
    std::vector<uint8_t>& RiverDirection() { return river_dir_; }
    const std::vector<uint8_t>& RiverDirection() const { return river_dir_; }
    std::vector<float>& Temperature() { return temperature_; }
    const std::vector<float>& Temperature() const { return temperature_; }
    std::vector<float>& Precipitation() { return precipitation_; }
    const std::vector<float>& Precipitation() const { return precipitation_; }
    std::vector<float>& Vegetation() { return vegetation_; }
    const std::vector<float>& Vegetation() const { return vegetation_; }
    std::vector<float>& Albedo() { return albedo_; }
    const std::vector<float>& Albedo() const { return albedo_; }
    std::vector<float>& Evaporation() { return evaporation_; }
    const std::vector<float>& Evaporation() const { return evaporation_; }
    std::vector<float>& ErosionThickness() { return erosion_thickness_; }
    const std::vector<float>& ErosionThickness() const { return erosion_thickness_; }

    // --- Sampling (world coordinates in meters) ---

    // Grid coordinates of a world position (fractional, cell centers at +0.5).
    void WorldToGrid(float world_x, float world_z, float& out_i, float& out_j) const;

    // Bilinear height sample with C0 edge extension outside the domain.
    float SampleHeight(float world_x, float world_z) const;
    // Nearest-cell plane samples (clamped to the domain).
    float SampleWaterLevel(float world_x, float world_z) const;
    Landform SampleLandform(float world_x, float world_z) const;
    Lithology SampleLithology(float world_x, float world_z) const;
    float SampleSoilDepth(float world_x, float world_z) const;
    float SampleTemperature(float world_x, float world_z) const;
    float SamplePrecipitation(float world_x, float world_z) const;
    float SampleVegetation(float world_x, float world_z) const;

    // Central-difference slope magnitude (tan of slope angle) at a cell.
    float CellSlope(int i, int j) const;

    // Find a spawn column near (center_x, center_z): land above sea level +
    // margin, gentle slope, not a river. Returns false if nothing suitable is
    // found within the search radius. out_y is the surface elevation + 2m.
    bool FindSpawn(float center_x, float center_z, float search_radius_m,
                   float& out_x, float& out_y, float& out_z) const;

    // Un-eroded synthesis elevation, defined everywhere (used for edge
    // extension outside the domain). Implemented in macro_terrain_synthesis.
    float SynthesisHeight(float world_x, float world_z) const;

private:
    friend class MacroTerrainGenerator;
    friend void TerrainSynthesize(MacroTerrainData& data, TerrainScratch& scratch);

    // Plane serialization helpers: invoke fn(ptr, byte_size) for every plane
    // in file order. Defined in macro_terrain.cpp; keeps the plane list in one
    // place while letting Save/Load stay in the generator.
    using PlaneVisitor = std::function<void(const void*, size_t)>;
    using MutablePlaneVisitor = std::function<void(void*, size_t)>;
    void VisitPlanes(const PlaneVisitor& fn) const;
    void VisitPlanesMutable(const MutablePlaneVisitor& fn);

    MacroTerrainConfig config_;
    int grid_width_ = 0;
    int grid_height_ = 0;

    std::vector<float> height_;
    std::vector<float> water_level_;
    std::vector<float> flow_acc_;
    std::vector<uint8_t> landform_;
    std::vector<uint8_t> lithology_;
    std::vector<float> soil_depth_;
    std::vector<float> river_width_;
    std::vector<float> river_depth_;
    std::vector<uint8_t> river_dir_;
    std::vector<float> temperature_;
    std::vector<float> precipitation_;
    std::vector<float> vegetation_;
    std::vector<float> albedo_;
    std::vector<float> evaporation_;
    std::vector<float> erosion_thickness_;

    // Synthesis noise state (deterministic from seed; kept for edge extension).
    std::unique_ptr<SynthesisNoise> synthesis_noise_;
    void InitSynthesisNoise();

    int ClampI(int i) const;
    int ClampJ(int j) const;
    size_t Index(int i, int j) const {
        return static_cast<size_t>(j) * grid_width_ + i;
    }
};

// Codec ids for the compressed archive serialization (independent of the raw
// offline .bin cache format).
inline constexpr uint32_t kMacroTerrainCodecZstd = 1;

// Compressed, per-plane serialization used to persist macro terrain inside the
// world archive. Each plane is zstd-compressed independently so no single blob
// approaches SQLite's 1 GB limit. Plane order matches VisitPlanes; the raw
// offline .bin cache (Save/Load) keeps its own uncompressed format.
struct SerializedMacroTerrain {
    uint64_t seed = 0;
    uint64_t config_hash = 0;
    int32_t width = 0;
    int32_t height = 0;
    uint32_t plane_format_version = 0;
    uint32_t codec = 0;
    std::vector<std::vector<uint8_t>> planes;
};

// =============================================================================
// MacroTerrainGenerator — offline / startup pipeline driver.
// =============================================================================
class MacroTerrainGenerator {
public:
    // Run the full pipeline. Returns nullptr on invalid config. Profile and trace
    // are optional outputs; generation itself does not depend on instrumentation.
    static std::unique_ptr<MacroTerrainData> Generate(
        const MacroTerrainConfig& config,
        const MacroTerrainProgressFn& progress = nullptr,
        MacroTerrainProfile* profile = nullptr,
        MacroTerrainTrace* trace = nullptr);

    // Binary cache. Save returns false on I/O failure. Load returns nullptr on
    // missing file, version mismatch, or seed/config-hash mismatch (the caller
    // then regenerates). A corrupt payload also yields nullptr.
    static bool Save(const MacroTerrainData& data, const std::string& path);
    static std::unique_ptr<MacroTerrainData> Load(
        const std::string& path, const MacroTerrainConfig& config);

    // Compressed per-plane (de)serialization for archive persistence. Serialize
    // throws std::runtime_error on compression failure. Deserialize returns
    // nullptr on codec/version/seed/config-hash/dimension mismatch or corruption.
    static SerializedMacroTerrain Serialize(const MacroTerrainData& data);
    static std::unique_ptr<MacroTerrainData> Deserialize(
        const SerializedMacroTerrain& serialized, const MacroTerrainConfig& config);

    static uint64_t ConfigHash(const MacroTerrainConfig& config);
    // Content hashes make bit-exact optimization checks directly comparable
    // across runs. DataHash covers every serialized plane in file order.
    static uint64_t HeightHash(const MacroTerrainData& data);
    static uint64_t DataHash(const MacroTerrainData& data);
};

MACROMC_WORLDGEN_NAMESPACE_END

#endif // MACROMC_WORLDGEN_MACRO_TERRAIN_H