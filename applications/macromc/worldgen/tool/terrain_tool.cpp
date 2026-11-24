/*
 * Created: 2026/11/10
 * Author:  hineven
 * See LICENSE for licensing.
 */

// =============================================================================
// terrain_tool.cpp — Offline driver for the macro terrain pipeline.
//
// CPU-only smoke / inspection tool (not a gtest target): generates or loads the
// macro world, prints landform statistics, exports inspection PNGs, and runs
// determinism / cache-roundtrip / tile-seam / chunk-consistency checks plus a
// multi-core chunk throughput benchmark.
//
// Usage:
//   macromc_terrain_tool [--preset local|full|final] [--seed N] [--iterations N]
//                        [--extent M] [--cell M] [--center-x M] [--center-z M]
//                        [--cache PATH | --no-cache] [--export DIR]
//                        [--checks] [--bench] [--threads N]
//
// Defaults: seed 12345, extent 500000m, cell 100m, 80 erosion iterations,
// cache at cache/macro_terrain_<seed>.bin. Run from the output directory.
// =============================================================================

#include "worldgen/macro_terrain.h"
#include "worldgen/meso_tile.h"
#include "worldgen/macro_terrain_worldgen.h"
#include "world/chunk_data.h"
#include "world/chunk_coord.h"
#include "registry/block_registry.h"
#include "core/task.h"
#include "core/infra.h"
#include <infra_impl/infra.h>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#endif

using namespace macromc;
namespace fs = std::filesystem;

namespace {

struct Options {
    MacroTerrainConfig config;
    std::string cache_path;
    bool use_cache = true;
    std::string export_dir;
    bool checks = false;
    bool bench = false;
    bool diagnose = false;
    int threads = 0;  // 0 = auto
};

bool ParseArgs(int argc, char** argv, Options& opt) {
    auto need_value = [&](int& i) -> const char* {
        if (i + 1 >= argc) {
            std::fprintf(stderr, "missing value for %s\n", argv[i]);
            return nullptr;
        }
        return argv[++i];
    };
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        const char* v = nullptr;
        if (arg == "--preset") {
            if (!(v = need_value(i))) return false;
            std::string preset = v;
            if (preset == "local") {
                opt.config.domain_extent_m = 100000.0f;
                opt.config.cell_size_m = 100.0f;
                opt.config.routing_stride = 8;
                opt.use_cache = false;
            } else if (preset == "full") {
                opt.config.domain_extent_m = 500000.0f;
                opt.config.cell_size_m = 500.0f;
                opt.config.routing_stride = 8;
                opt.use_cache = false;
            } else if (preset == "final") {
                opt.config.domain_extent_m = 500000.0f;
                opt.config.cell_size_m = 100.0f;
                opt.config.routing_stride = 2;
                opt.use_cache = true;
            } else {
                std::fprintf(stderr, "unknown preset: %s (expected local, full, final)\n", v);
                return false;
            }
        } else if (arg == "--seed") {
            if (!(v = need_value(i))) return false;
            opt.config.seed = std::strtoull(v, nullptr, 10);
        } else if (arg == "--iterations") {
            if (!(v = need_value(i))) return false;
            opt.config.erosion_iterations = std::atoi(v);
        } else if (arg == "--dt") {
            if (!(v = need_value(i))) return false;
            opt.config.time_step_years = static_cast<float>(std::atof(v));
        } else if (arg == "--stride") {
            if (!(v = need_value(i))) return false;
            opt.config.routing_stride = std::atoi(v);
        } else if (arg == "--diffusion-substeps") {
            if (!(v = need_value(i))) return false;
            opt.config.diffusion_substeps = std::atoi(v);
        } else if (arg == "--diffusion") {
            if (!(v = need_value(i))) return false;
            opt.config.diffusion_number = static_cast<float>(std::atof(v));
        } else if (arg == "--dplain") {
            if (!(v = need_value(i))) return false;
            opt.config.diffusion_plain_number = static_cast<float>(std::atof(v));
        } else if (arg == "--sc") {
            if (!(v = need_value(i))) return false;
            opt.config.hillslope_critical_slope = static_cast<float>(std::atof(v));
        } else if (arg == "--jitter") {
            if (!(v = need_value(i))) return false;
            opt.config.flow_routing_jitter_m = static_cast<float>(std::atof(v));
        } else if (arg == "--jitter-wl") {
            if (!(v = need_value(i))) return false;
            opt.config.flow_routing_jitter_wavelength_m = static_cast<float>(std::atof(v));
        } else if (arg == "--flow-mode") {
            if (!(v = need_value(i))) return false;
            std::string mode = v;
            if (mode == "d8") opt.config.erosion_flow_mode = 0;
            else if (mode == "dinf") opt.config.erosion_flow_mode = 1;
            else if (mode == "sd8") opt.config.erosion_flow_mode = 2;
            else if (mode == "mfd") opt.config.erosion_flow_mode = 3;
            else {
                std::fprintf(stderr, "unknown flow mode: %s (expected d8, dinf, sd8 or mfd)\n", v);
                return false;
            }
        } else if (arg == "--mfd-exp") {
            if (!(v = need_value(i))) return false;
            opt.config.mfd_slope_exponent = static_cast<float>(std::atof(v));
        } else if (arg == "--k") {
            if (!(v = need_value(i))) return false;
            opt.config.spl_k_base = static_cast<float>(std::atof(v));
        } else if (arg == "--uplift") {
            if (!(v = need_value(i))) return false;
            opt.config.tectonic_uplift_max = static_cast<float>(std::atof(v));
        } else if (arg == "--advection") {
            if (!(v = need_value(i))) return false;
            opt.config.tectonic_advection_speed = static_cast<float>(std::atof(v));
        } else if (arg == "--advection-stride") {
            if (!(v = need_value(i))) return false;
            opt.config.advection_stride = std::atoi(v);
        } else if (arg == "--advection-bilinear") {
            opt.config.advection_interpolation = 0;
        } else if (arg == "--pro-width") {
            if (!(v = need_value(i))) return false;
            opt.config.orogen_pro_width_m = static_cast<float>(std::atof(v));
        } else if (arg == "--retro-width") {
            if (!(v = need_value(i))) return false;
            opt.config.orogen_retro_width_m = static_cast<float>(std::atof(v));
        } else if (arg == "--uplift-variation") {
            if (!(v = need_value(i))) return false;
            opt.config.orogen_uplift_variation = static_cast<float>(std::atof(v));
        } else if (arg == "--uplift-detail") {
            if (!(v = need_value(i))) return false;
            opt.config.orogen_uplift_detail_amplitude = static_cast<float>(std::atof(v));
        } else if (arg == "--uplift-detail-wl") {
            if (!(v = need_value(i))) return false;
            opt.config.orogen_uplift_detail_wavelength_m = static_cast<float>(std::atof(v));
        } else if (arg == "--fault-segment") {
            if (!(v = need_value(i))) return false;
            opt.config.fault_segment_length_m = static_cast<float>(std::atof(v));
        } else if (arg == "--layer-thickness") {
            if (!(v = need_value(i))) return false;
            opt.config.stratigraphic_layer_thickness_m = static_cast<float>(std::atof(v));
        } else if (arg == "--initial-detail") {
            if (!(v = need_value(i))) return false;
            opt.config.initial_land_detail_m = static_cast<float>(std::atof(v));
        } else if (arg == "--river-area") {
            if (!(v = need_value(i))) return false;
            opt.config.river_threshold_area_m2 = static_cast<float>(std::atof(v));
        } else if (arg == "--extent") {
            if (!(v = need_value(i))) return false;
            opt.config.domain_extent_m = static_cast<float>(std::atof(v));
        } else if (arg == "--cell") {
            if (!(v = need_value(i))) return false;
            opt.config.cell_size_m = static_cast<float>(std::atof(v));
        } else if (arg == "--center-x") {
            if (!(v = need_value(i))) return false;
            opt.config.domain_center_x_m = static_cast<float>(std::atof(v));
        } else if (arg == "--center-z") {
            if (!(v = need_value(i))) return false;
            opt.config.domain_center_z_m = static_cast<float>(std::atof(v));
        } else if (arg == "--cache") {
            if (!(v = need_value(i))) return false;
            opt.cache_path = v;
        } else if (arg == "--no-cache") {
            opt.use_cache = false;
        } else if (arg == "--export") {
            if (!(v = need_value(i))) return false;
            opt.export_dir = v;
        } else if (arg == "--checks") {
            opt.checks = true;
        } else if (arg == "--bench") {
            opt.bench = true;
        } else if (arg == "--diagnose") {
            opt.diagnose = true;
        } else if (arg == "--threads") {
            if (!(v = need_value(i))) return false;
            opt.threads = std::atoi(v);
        } else if (arg == "--help" || arg == "-h") {
            std::printf("usage: macromc_terrain_tool [--preset local|full|final] "
                        "[--seed N] [--iterations N] "
                        "[--dt YEARS] [--stride N] [--diffusion-substeps N] "
                        "[--diffusion F] [--sc F] [--flow-mode d8|dinf|sd8|mfd] [--mfd-exp F] [--jitter M] [--jitter-wl M] "
                        "[--k F] [--uplift F] [--advection F] [--advection-stride N] [--advection-bilinear] "
                        "[--pro-width M] [--retro-width M] [--uplift-variation F] "
                        "[--uplift-detail F] [--uplift-detail-wl M] "
                        "[--fault-segment M] [--layer-thickness M] "
                        "[--initial-detail M] [--river-area M2] [--extent M] [--cell M] "
                        "[--center-x M] [--center-z M] [--cache PATH|--no-cache] "
                        "[--export DIR] [--checks] [--bench] [--diagnose] [--threads N]\n"
                        "presets: local=100km/100m/stride8, full=500km/500m/stride8, "
                        "final=500km/100m/stride2; later options override presets\n");
            return false;
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", arg.c_str());
            return false;
        }
    }
    if (opt.use_cache && opt.cache_path.empty()) {
        opt.cache_path = "cache/macro_terrain_" + std::to_string(opt.config.seed) + ".bin";
    }
    return true;
}

using Clock = std::chrono::steady_clock;

double SecondsSince(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

void PrintProfile(const MacroTerrainProfile& profile) {
    std::printf("\n=== generation profile (seconds) ===\n");
    std::printf("  synthesis     %8.3f\n", profile.synthesis_seconds);
    std::printf("  routing       %8.3f (%d calls, including final hydrology)\n",
                profile.routing_seconds, profile.routing_calls);
    std::printf("  stream power  %8.3f\n", profile.stream_power_seconds);
    std::printf("  diffusion     %8.3f\n", profile.diffusion_seconds);
    std::printf("  advection     %8.3f\n", profile.advection_seconds);
    std::printf("  uplift        %8.3f\n", profile.uplift_seconds);
    std::printf("  hydrology     %8.3f (routing excluded)\n", profile.hydrology_seconds);
    std::printf("  relief        %8.3f\n", profile.relief_seconds);
    std::printf("  surface maps  %8.3f\n", profile.surface_maps_seconds);
}

void PrintMemoryStats() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX counters{};
    if (GetProcessMemoryInfo(GetCurrentProcess(),
                             reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters),
                             sizeof(counters))) {
        constexpr double kMiB = 1024.0 * 1024.0;
        std::printf("memory: working set %.1f MiB, peak %.1f MiB\n",
                    counters.WorkingSetSize / kMiB,
                    counters.PeakWorkingSetSize / kMiB);
    }
#endif
}

// ---------------------------------------------------------------------------
// Statistics
// ---------------------------------------------------------------------------

void PrintStats(const MacroTerrainData& data) {
    const auto& cfg = data.GetConfig();
    size_t cells = data.GetCellCount();
    size_t landform_counts[static_cast<size_t>(Landform::kCount)] = {};
    float h_min = 1e9f, h_max = -1e9f;
    double h_sum = 0.0;
    size_t river_cells = 0;
    std::vector<float> highland_slopes;
    std::vector<float> core_slopes;
    highland_slopes.reserve(cells / 4);
    core_slopes.reserve(cells / 8);
    const int w = data.GetWidth();
    for (size_t k = 0; k < cells; ++k) {
        float h = data.Height()[k];
        h_min = std::min(h_min, h);
        h_max = std::max(h_max, h);
        h_sum += h;
        uint8_t lf = data.LandformMap()[k];
        if (lf < static_cast<size_t>(Landform::kCount)) landform_counts[lf]++;
        if (data.RiverWidth()[k] > 0.0f) river_cells++;
        if (h >= 1200.0f && lf != static_cast<uint8_t>(Landform::kOcean) &&
            lf != static_cast<uint8_t>(Landform::kLake) &&
            lf != static_cast<uint8_t>(Landform::kRiver)) {
            float slope = data.CellSlope(static_cast<int>(k % w), static_cast<int>(k / w));
            highland_slopes.push_back(slope);
            if (h >= 2200.0f) core_slopes.push_back(slope);
        }
    }
    double cell_km2 = cfg.cell_size_m * cfg.cell_size_m / 1e6;
    std::printf("\n=== macro terrain statistics ===\n");
    std::printf("grid: %dx%d @ %.0fm, extent %.0fkm, center (%.0f, %.0f)m, seed %llu\n",
                data.GetWidth(), data.GetHeight(), cfg.cell_size_m,
                cfg.domain_extent_m / 1000.0f,
                cfg.domain_center_x_m, cfg.domain_center_z_m,
                static_cast<unsigned long long>(cfg.seed));
    std::printf("elevation: min %.1fm, max %.1fm, mean %.1fm (sea level %.0fm)\n",
                h_min, h_max, h_sum / cells, cfg.sea_level_m);
    std::printf("river cells: %zu (~%.0f km of channel network)\n",
                river_cells, river_cells * cfg.cell_size_m / 1000.0f);
    for (int c = 0; c < static_cast<int>(Landform::kCount); ++c) {
        std::printf("  %-18s %6.2f%%  (%8.0f km2)\n",
                    LandformName(static_cast<Landform>(c)),
                    100.0 * landform_counts[c] / cells,
                    landform_counts[c] * cell_km2);
    }
    auto print_slope_stats = [](const char* name, std::vector<float>& slopes) {
        if (slopes.empty()) return;
        std::sort(slopes.begin(), slopes.end());
        constexpr float kRadToDeg = 57.2957795f;
        constexpr float kTan25Deg = 0.4663077f;
        size_t steep = static_cast<size_t>(std::count_if(
            slopes.begin(), slopes.end(), [](float s) { return s >= kTan25Deg; }));
        std::printf("%s slope: p50 %.1f deg, p90 %.1f deg, >25 deg %.1f%% (%zu cells)\n",
                    name, slopes[slopes.size() / 2] * kRadToDeg,
                    slopes[std::min(slopes.size() - 1, slopes.size() * 9 / 10)] * kRadToDeg,
                    100.0 * steep / slopes.size(), slopes.size());
    };
    print_slope_stats("highland (>1200m)", highland_slopes);
    print_slope_stats("core (>2200m)", core_slopes);
    std::printf("hashes: height %016llx, all planes %016llx\n",
                static_cast<unsigned long long>(MacroTerrainGenerator::HeightHash(data)),
                static_cast<unsigned long long>(MacroTerrainGenerator::DataHash(data)));
}

// ---------------------------------------------------------------------------
// Joint elevation / drainage / erosion diagnostics. These are experiment-only
// CSV products; no transient solver fields or cache-format changes are needed.
// ---------------------------------------------------------------------------

float DiagnosticQuantile(std::vector<float> values, float q) {
    if (values.empty()) return 0.0f;
    size_t at = static_cast<size_t>(q * static_cast<float>(values.size() - 1));
    std::nth_element(values.begin(), values.begin() + at, values.end());
    return values[at];
}

void ExportDiagnostics(const MacroTerrainData& data, const std::string& dir) {
    struct Band {
        const char* name;
        float low;
        float high;
        size_t count = 0;
        size_t river = 0;
        size_t lake = 0;
        double height = 0.0;
        double erosion = 0.0;
        size_t lithology[static_cast<size_t>(Lithology::kCount)] = {};
        std::vector<float> slopes;
        std::vector<float> accumulation;
        std::vector<float> denudation;
    };
    Band bands[] = {
        {"below_500", -1e9f, 500.0f}, {"500_1200", 500.0f, 1200.0f},
        {"1200_2200", 1200.0f, 2200.0f}, {"2200_3200", 2200.0f, 3200.0f},
        {"above_3200", 3200.0f, 1e9f},
    };
    const auto& cfg = data.GetConfig();
    const int w = data.GetWidth();
    const int h = data.GetHeight();
    const float half = cfg.domain_extent_m * 0.5f;
    size_t river_directions[8] = {};
    size_t aspect_directions[8] = {};
    for (size_t idx = 0; idx < data.GetCellCount(); ++idx) {
        const float elevation = data.Height()[idx];
        const uint8_t landform = data.LandformMap()[idx];
        const bool dry = landform != static_cast<uint8_t>(Landform::kOcean) &&
                         landform != static_cast<uint8_t>(Landform::kLake) &&
                         landform != static_cast<uint8_t>(Landform::kRiver);
        for (Band& band : bands) {
            if (elevation < band.low || elevation >= band.high) continue;
            ++band.count;
            band.height += elevation;
            band.erosion += data.ErosionThickness()[idx];
            band.accumulation.push_back(data.FlowAccumulation()[idx]);
            band.denudation.push_back(data.ErosionThickness()[idx]);
            const uint8_t rock = data.LithologyMap()[idx];
            if (rock < static_cast<uint8_t>(Lithology::kCount)) ++band.lithology[rock];
            if (landform == static_cast<uint8_t>(Landform::kRiver)) ++band.river;
            if (landform == static_cast<uint8_t>(Landform::kLake)) ++band.lake;
            if (dry) {
                const int i = static_cast<int>(idx % w);
                const int j = static_cast<int>(idx / w);
                const float slope = data.CellSlope(i, j);
                band.slopes.push_back(slope);
                if (slope > 0.03f) {
                    const int il = std::max(0, i - 1), ir = std::min(w - 1, i + 1);
                    const int ju = std::max(0, j - 1), jd = std::min(h - 1, j + 1);
                    const float dx = (data.Height()[static_cast<size_t>(j) * w + ir] -
                                      data.Height()[static_cast<size_t>(j) * w + il]) /
                                     (static_cast<float>(ir - il) * cfg.cell_size_m);
                    const float dz = (data.Height()[static_cast<size_t>(jd) * w + i] -
                                      data.Height()[static_cast<size_t>(ju) * w + i]) /
                                     (static_cast<float>(jd - ju) * cfg.cell_size_m);
                    int direction = static_cast<int>(std::lround(
                        -std::atan2(-dz, -dx) / (0.25f * 3.14159265358979323846f)));
                    ++aspect_directions[((direction % 8) + 8) % 8];
                }
            }
            break;
        }
        const uint8_t direction = data.RiverDirection()[idx];
        if (direction < 8) ++river_directions[direction];
    }

    fs::create_directories(dir);
    const std::string csv_path = (fs::path(dir) / "elevation_bands.csv").string();
    if (FILE* file = std::fopen(csv_path.c_str(), "w")) {
        std::fprintf(file, "band,cells,height_mean_m,slope_p50_deg,slope_p90_deg,"
                           "drainage_p50_m2,drainage_p90_m2,drainage_p99_m2,"
                           "denudation_mean_m,denudation_p90_m,river_pct,lake_pct");
        for (int rock = 0; rock < static_cast<int>(Lithology::kCount); ++rock) {
            std::fprintf(file, ",%s_pct", LithologyName(static_cast<Lithology>(rock)));
        }
        std::fprintf(file, "\n");
        std::printf("\n=== elevation-band diagnostics ===\n");
        std::printf("band        cells   slope50 slope90   flow90(Mm2) denud90  river%% lake%%\n");
        for (const Band& band : bands) {
            const float divisor = band.count ? static_cast<float>(band.count) : 1.0f;
            const float slope50 = DiagnosticQuantile(band.slopes, 0.5f) * 57.2957795f;
            const float slope90 = DiagnosticQuantile(band.slopes, 0.9f) * 57.2957795f;
            const float flow50 = DiagnosticQuantile(band.accumulation, 0.5f);
            const float flow90 = DiagnosticQuantile(band.accumulation, 0.9f);
            const float flow99 = DiagnosticQuantile(band.accumulation, 0.99f);
            const float denud90 = DiagnosticQuantile(band.denudation, 0.9f);
            std::printf("%-11s %7zu   %6.1f   %6.1f   %10.1f %7.1f  %5.2f %5.2f\n",
                        band.name, band.count, slope50, slope90, flow90 / 1e6f,
                        denud90, 100.0f * band.river / divisor, 100.0f * band.lake / divisor);
            std::fprintf(file, "%s,%zu,%.4f,%.6f,%.6f,%.2f,%.2f,%.2f,%.4f,%.4f,%.6f,%.6f",
                         band.name, band.count, band.height / divisor, slope50, slope90,
                         flow50, flow90, flow99, band.erosion / divisor, denud90,
                         100.0f * band.river / divisor, 100.0f * band.lake / divisor);
            for (size_t count : band.lithology) {
                std::fprintf(file, ",%.6f", 100.0f * count / divisor);
            }
            std::fprintf(file, "\n");
        }
        std::fclose(file);
    } else {
        std::fprintf(stderr, "could not write diagnostics: %s\n", csv_path.c_str());
    }

    const std::string profile_path = (fs::path(dir) / "center_profiles.csv").string();
    if (FILE* file = std::fopen(profile_path.c_str(), "w")) {
        std::fprintf(file, "axis,x_m,z_m,height_m,slope_tan,drainage_m2,"
                           "denudation_m,lithology,landform\n");
        auto write_sample = [&](char axis, int i, int j) {
            const size_t idx = static_cast<size_t>(j) * w + i;
            const float x = cfg.domain_center_x_m - half + (i + 0.5f) * cfg.cell_size_m;
            const float z = cfg.domain_center_z_m - half + (j + 0.5f) * cfg.cell_size_m;
            const int rock = data.LithologyMap()[idx];
            const int landform = data.LandformMap()[idx];
            std::fprintf(file, "%c,%.1f,%.1f,%.4f,%.8f,%.2f,%.4f,%s,%s\n",
                         axis, x, z, data.Height()[idx], data.CellSlope(i, j),
                         data.FlowAccumulation()[idx], data.ErosionThickness()[idx],
                         LithologyName(static_cast<Lithology>(rock)),
                         LandformName(static_cast<Landform>(landform)));
        };
        for (int i = 0; i < w; ++i) write_sample('x', i, h / 2);
        for (int j = 0; j < h; ++j) write_sample('z', w / 2, j);
        std::fclose(file);
    }
    auto print_directions = [](const char* name, const size_t counts[8]) {
        size_t total = 0;
        for (int d = 0; d < 8; ++d) total += counts[d];
        std::printf("%s (E NE N NW W SW S SE, %%):", name);
        for (int d = 0; d < 8; ++d) {
            std::printf(" %.1f", total ? 100.0 * counts[d] / total : 0.0);
        }
        std::printf("\n");
    };
    print_directions("river directions", river_directions);
    print_directions("hillslope aspects", aspect_directions);
    std::printf("diagnostic CSVs: %s\n", dir.c_str());
}

// ---------------------------------------------------------------------------
// PNG exports (8-bit RGB, inspection quality)
// ---------------------------------------------------------------------------

struct Rgb { uint8_t r, g, b; };

Rgb Lerpc(Rgb a, Rgb b, float t) {
    t = std::clamp(t, 0.0f, 1.0f);
    return {static_cast<uint8_t>(a.r + (b.r - a.r) * t),
            static_cast<uint8_t>(a.g + (b.g - a.g) * t),
            static_cast<uint8_t>(a.b + (b.b - a.b) * t)};
}

Rgb Hypsometric(float h, float sea) {
    if (h < sea - 250.0f) return {18, 45, 100};
    if (h < sea) return Lerpc({18, 45, 100}, {60, 120, 170}, (h - (sea - 250.0f)) / 250.0f);
    if (h < sea + 10.0f) return {210, 200, 150};
    if (h < 800.0f) return Lerpc({90, 140, 70}, {120, 150, 80}, (h - sea) / (800.0f - sea));
    if (h < 1600.0f) return Lerpc({120, 150, 80}, {150, 135, 95}, (h - 800.0f) / 800.0f);
    if (h < 2600.0f) return Lerpc({150, 135, 95}, {160, 150, 145}, (h - 1600.0f) / 1000.0f);
    return Lerpc({160, 150, 145}, {242, 246, 250}, (h - 2600.0f) / 1200.0f);
}

Rgb LandformColor(uint8_t lf) {
    switch (static_cast<Landform>(lf)) {
        case Landform::kOcean: return {25, 60, 120};
        case Landform::kLake: return {50, 100, 160};
        case Landform::kRiver: return {80, 150, 220};
        case Landform::kBeach: return {220, 205, 150};
        case Landform::kPlain: return {110, 160, 80};
        case Landform::kHill: return {165, 155, 95};
        case Landform::kMountain: return {150, 130, 110};
        case Landform::kExtremeMountain: return {232, 236, 242};
        case Landform::kPlateau: return {205, 125, 80};
        default: return {255, 0, 255};
    }
}

Rgb LithologyColor(uint8_t rock) {
    switch (static_cast<Lithology>(rock)) {
        case Lithology::kShale: return {90, 90, 100};
        case Lithology::kSandstone: return {200, 170, 110};
        case Lithology::kLimestone: return {185, 185, 165};
        case Lithology::kGranite: return {200, 120, 120};
        case Lithology::kBasalt: return {70, 70, 80};
        case Lithology::kGneiss: return {150, 110, 150};
        default: return {255, 0, 255};
    }
}

bool WritePng(const std::string& path, int w, int h, const std::vector<Rgb>& pixels) {
    return stbi_write_png(path.c_str(), w, h, 3, pixels.data(), w * 3) != 0;
}

void ExportHeight(const MacroTerrainData& data, const std::string& dir) {
    int w = data.GetWidth(), h = data.GetHeight();
    const auto& height = data.Height();
    const auto& water = data.WaterLevel();
    float sea = data.GetConfig().sea_level_m;
    float dx = data.GetConfig().cell_size_m;
    std::vector<Rgb> px(static_cast<size_t>(w) * h);
    for (int j = 0; j < h; ++j) {
        for (int i = 0; i < w; ++i) {
            size_t idx = static_cast<size_t>(j) * w + i;
            float hh = height[idx];
            Rgb c = Hypsometric(hh, sea);
            if (water[idx] > 0.0f && hh < water[idx]) {
                // Standing water: depth-tinted blue, no hillshade.
                float depth = std::min((water[idx] - hh) / 300.0f, 1.0f);
                c = Lerpc({70, 130, 180}, {15, 40, 90}, depth);
            } else {
                // Hillshade from the northwest.
                float l = height[static_cast<size_t>(j) * w + std::max(i - 1, 0)];
                float r = height[static_cast<size_t>(j) * w + std::min(i + 1, w - 1)];
                float u = height[static_cast<size_t>(std::max(j - 1, 0)) * w + i];
                float d = height[static_cast<size_t>(std::min(j + 1, h - 1)) * w + i];
                float dzdx = (r - l) / (2.0f * dx);
                float dzdz = (d - u) / (2.0f * dx);
                float shade = std::clamp(0.85f - 1.6f * (dzdx + dzdz), 0.45f, 1.30f);
                c = {static_cast<uint8_t>(std::min(255.0f, c.r * shade)),
                     static_cast<uint8_t>(std::min(255.0f, c.g * shade)),
                     static_cast<uint8_t>(std::min(255.0f, c.b * shade))};
            }
            px[idx] = c;
        }
    }
    WritePng(dir + "/height_hillshade.png", w, h, px);
}

void ExportHeightGray(const MacroTerrainData& data, const std::string& dir) {
    int w = data.GetWidth(), h = data.GetHeight();
    const auto& height = data.Height();
    // Linear over [min, max]: faithful elevations, no shading or water tint.
    float lo = *std::min_element(height.begin(), height.end());
    float hi = *std::max_element(height.begin(), height.end());
    if (hi <= lo) hi = lo + 1.0f;
    std::printf("  height_gray: range [%.2f, %.2f]\n", lo, hi);
    std::vector<Rgb> px(height.size());
    for (size_t k = 0; k < height.size(); ++k) {
        uint8_t g = static_cast<uint8_t>(
            std::clamp((height[k] - lo) / (hi - lo), 0.0f, 1.0f) * 255.0f);
        px[k] = {g, g, g};
    }
    WritePng(dir + "/height_gray.png", w, h, px);
}

void ExportClassMap(const MacroTerrainData& data, const std::string& dir,
                    const std::vector<uint8_t>& plane,
                    Rgb (*color)(uint8_t), const char* name) {
    int w = data.GetWidth(), h = data.GetHeight();
    std::vector<Rgb> px(plane.size());
    for (size_t k = 0; k < plane.size(); ++k) px[k] = color(plane[k]);
    WritePng(dir + "/" + name + ".png", w, h, px);
}

void ExportRivers(const MacroTerrainData& data, const std::string& dir) {
    int w = data.GetWidth(), h = data.GetHeight();
    const auto& acc = data.FlowAccumulation();
    const auto& river_w = data.RiverWidth();
    float max_acc = *std::max_element(acc.begin(), acc.end());
    float log_max = std::log(std::max(max_acc, 1.0f));
    std::vector<Rgb> px(acc.size());
    for (size_t k = 0; k < acc.size(); ++k) {
        float t = std::log(std::max(acc[k], 1.0f)) / log_max;
        uint8_t g = static_cast<uint8_t>(30 + 60 * t);
        px[k] = {g, g, static_cast<uint8_t>(g + 10)};
        if (river_w[k] > 0.0f) px[k] = {90, 170, 240};
    }
    WritePng(dir + "/rivers.png", w, h, px);
}

void ExportScalar(const MacroTerrainData& data, const std::string& dir,
                  const std::vector<float>& plane, const char* name,
                  Rgb low, Rgb high) {
    int w = data.GetWidth(), h = data.GetHeight();
    // 2nd / 98th percentile normalization keeps outliers from flattening contrast.
    std::vector<float> sorted = plane;
    std::sort(sorted.begin(), sorted.end());
    float lo = sorted[sorted.size() / 50];
    float hi = sorted[sorted.size() - sorted.size() / 50 - 1];
    if (hi <= lo) hi = lo + 1.0f;
    std::printf("  %s: range [%.2f, %.2f], display [%.2f, %.2f]\n",
                name, sorted.front(), sorted.back(), lo, hi);
    std::vector<Rgb> px(plane.size());
    for (size_t k = 0; k < plane.size(); ++k) {
        px[k] = Lerpc(low, high, (plane[k] - lo) / (hi - lo));
    }
    WritePng(dir + "/" + name + ".png", w, h, px);
}

void ExportAll(const MacroTerrainData& data, const std::string& dir) {
    fs::create_directories(dir);
    auto t0 = Clock::now();
    ExportHeight(data, dir);
    ExportHeightGray(data, dir);
    ExportClassMap(data, dir, data.LandformMap(), LandformColor, "landform");
    ExportClassMap(data, dir, data.LithologyMap(), LithologyColor, "lithology");
    ExportRivers(data, dir);
    ExportScalar(data, dir, data.Temperature(), "temperature", {30, 60, 160}, {200, 60, 40});
    ExportScalar(data, dir, data.Precipitation(), "precipitation", {160, 130, 80}, {40, 80, 170});
    ExportScalar(data, dir, data.Albedo(), "albedo", {20, 20, 20}, {240, 240, 240});
    ExportScalar(data, dir, data.Evaporation(), "evaporation", {200, 190, 120}, {180, 60, 30});
    ExportScalar(data, dir, data.ErosionThickness(), "erosion_thickness", {30, 30, 30}, {220, 180, 90});
    std::printf("exported maps to %s (%.1fs)\n", dir.c_str(), SecondsSince(t0));
}

void ExportDivergingScalar(const MacroTerrainData& data, const std::string& dir,
                           const std::vector<float>& plane, const char* name) {
    std::vector<float> magnitudes;
    magnitudes.reserve(plane.size());
    for (float value : plane) magnitudes.push_back(std::abs(value));
    const float limit = std::max(0.001f, DiagnosticQuantile(magnitudes, 0.98f));
    std::vector<Rgb> px(plane.size());
    for (size_t idx = 0; idx < plane.size(); ++idx) {
        const float t = std::clamp(plane[idx] / limit, -1.0f, 1.0f);
        px[idx] = t < 0.0f ? Lerpc({195, 195, 190}, {45, 100, 180}, -t)
                           : Lerpc({195, 195, 190}, {190, 75, 45}, t);
    }
    WritePng(dir + "/" + name + ".png", data.GetWidth(), data.GetHeight(), px);
    std::printf("  %s: symmetric display +/-%.2f\n", name, limit);
}

void ExportTraceDiagnostics(const MacroTerrainData& data, const MacroTerrainTrace& trace,
                            const std::string& dir) {
    struct TraceBand {
        const char* name;
        float low;
        float high;
        std::vector<float> uplift;
        std::vector<float> advection_net;
        std::vector<float> advection_absolute;
        std::vector<float> denudation;
        double last_squared = 0.0;
        size_t count = 0;
    };
    TraceBand bands[] = {
        {"below_500", -1e9f, 500.0f}, {"500_1200", 500.0f, 1200.0f},
        {"1200_2200", 1200.0f, 2200.0f}, {"2200_3200", 2200.0f, 3200.0f},
        {"above_3200", 3200.0f, 1e9f},
    };
    const int w = data.GetWidth();
    const auto& cfg = data.GetConfig();
    const float half = cfg.domain_extent_m * 0.5f;
    size_t directions[2][8] = {};
    std::vector<float> last_delta(data.GetCellCount());
    for (size_t idx = 0; idx < data.GetCellCount(); ++idx) {
        const float elevation = data.Height()[idx];
        last_delta[idx] = trace.last_advection_after_m[idx] -
                          trace.last_advection_before_m[idx];
        for (TraceBand& band : bands) {
            if (elevation < band.low || elevation >= band.high) continue;
            ++band.count;
            band.uplift.push_back(trace.integrated_uplift_m[idx]);
            band.advection_net.push_back(trace.advection_net_m[idx]);
            band.advection_absolute.push_back(trace.advection_absolute_m[idx]);
            band.denudation.push_back(data.ErosionThickness()[idx]);
            band.last_squared += static_cast<double>(last_delta[idx]) * last_delta[idx];
            break;
        }
        if (elevation < cfg.sea_level_m) continue;
        const int receiver = trace.erosion_receiver[idx];
        if (receiver < 0) continue;
        const int di = receiver % w - static_cast<int>(idx % w);
        const int dj = receiver / w - static_cast<int>(idx / w);
        int d = static_cast<int>(std::lround(
            -std::atan2(static_cast<float>(dj), static_cast<float>(di)) /
            (0.25f * 3.14159265358979323846f)));
        d = ((d % 8) + 8) % 8;
        ++directions[0][d];
        if (elevation >= 2200.0f) ++directions[1][d];
    }

    fs::create_directories(dir);
    const std::string path = (fs::path(dir) / "evolution_bands.csv").string();
    if (FILE* file = std::fopen(path.c_str(), "w")) {
        std::fprintf(file, "band,cells,uplift_mean_m,uplift_p90_m,denudation_mean_m,"
                           "advection_net_mean_m,advection_net_p10_m,advection_net_p90_m,"
                           "advection_absolute_p50_m,advection_absolute_p90_m,"
                           "last_advection_rms_m\n");
        std::printf("\n=== evolution diagnostics (%d advection steps) ===\n",
                    trace.advection_steps);
        std::printf("band        upliftMean denudMean advAbs50 advNetMean lastRms\n");
        for (const TraceBand& band : bands) {
            const double divisor = band.count ? static_cast<double>(band.count) : 1.0;
            double uplift_sum = 0.0, denudation_sum = 0.0, net_sum = 0.0;
            for (float value : band.uplift) uplift_sum += value;
            for (float value : band.denudation) denudation_sum += value;
            for (float value : band.advection_net) net_sum += value;
            const float uplift90 = DiagnosticQuantile(band.uplift, 0.9f);
            const float net10 = DiagnosticQuantile(band.advection_net, 0.1f);
            const float net90 = DiagnosticQuantile(band.advection_net, 0.9f);
            const float absolute50 = DiagnosticQuantile(band.advection_absolute, 0.5f);
            const float absolute90 = DiagnosticQuantile(band.advection_absolute, 0.9f);
            const float last_rms = static_cast<float>(std::sqrt(band.last_squared / divisor));
            std::printf("%-11s %10.1f %9.1f %8.1f %10.1f %7.2f\n", band.name,
                        uplift_sum / divisor, denudation_sum / divisor, absolute50,
                        net_sum / divisor, last_rms);
            std::fprintf(file, "%s,%zu,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.6f\n",
                         band.name, band.count, uplift_sum / divisor, uplift90,
                         denudation_sum / divisor, net_sum / divisor, net10, net90,
                         absolute50, absolute90, last_rms);
        }
        std::fclose(file);
    }

    const std::string profile_path = (fs::path(dir) / "center_evolution.csv").string();
    if (FILE* file = std::fopen(profile_path.c_str(), "w")) {
        std::fprintf(file, "axis,x_m,z_m,initial_m,uplift_m,evolved_m,final_m,denudation_m,"
                           "advection_net_m,advection_absolute_m,last_before_m,last_after_m,"
                           "erosion_receiver\n");
        auto write_sample = [&](char axis, int i, int j) {
            const size_t idx = static_cast<size_t>(j) * w + i;
            const float x = cfg.domain_center_x_m - half + (i + 0.5f) * cfg.cell_size_m;
            const float z = cfg.domain_center_z_m - half + (j + 0.5f) * cfg.cell_size_m;
            std::fprintf(file, "%c,%.1f,%.1f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%d\n",
                         axis, x, z, trace.initial_height_m[idx], trace.integrated_uplift_m[idx],
                         trace.evolved_height_m[idx], data.Height()[idx],
                         data.ErosionThickness()[idx], trace.advection_net_m[idx],
                         trace.advection_absolute_m[idx], trace.last_advection_before_m[idx],
                         trace.last_advection_after_m[idx], trace.erosion_receiver[idx]);
        };
        for (int i = 0; i < w; ++i) write_sample('x', i, data.GetHeight() / 2);
        for (int j = 0; j < data.GetHeight(); ++j) write_sample('z', w / 2, j);
        std::fclose(file);
    }
    auto print_directions = [](const char* name, const size_t counts[8]) {
        size_t total = 0;
        for (int d = 0; d < 8; ++d) total += counts[d];
        std::printf("%s (E NE N NW W SW S SE, %%):", name);
        for (int d = 0; d < 8; ++d) {
            std::printf(" %.1f", total ? 100.0 * counts[d] / total : 0.0);
        }
        std::printf("\n");
    };
    print_directions("erosion receivers", directions[0]);
    print_directions("core erosion receivers", directions[1]);
    ExportScalar(data, dir, trace.integrated_uplift_m, "integrated_uplift",
                 {35, 45, 60}, {220, 170, 80});
    ExportScalar(data, dir, trace.advection_absolute_m, "advection_absolute",
                 {35, 45, 60}, {220, 170, 80});
    ExportDivergingScalar(data, dir, trace.advection_net_m, "advection_net");
    ExportDivergingScalar(data, dir, last_delta, "last_advection_delta");
}

// ---------------------------------------------------------------------------
// Smoke checks
// ---------------------------------------------------------------------------

bool CheckDeterminismAndCache(const MacroTerrainConfig& base_config) {
    // Small domain, few iterations: regenerate twice and compare bit-exact,
    // then roundtrip through the binary cache.
    MacroTerrainConfig cfg = base_config;
    cfg.domain_extent_m = 25600.0f;
    cfg.erosion_iterations = 15;
    auto a = MacroTerrainGenerator::Generate(cfg);
    auto b = MacroTerrainGenerator::Generate(cfg);
    if (!a || !b) {
        std::printf("[FAIL] determinism: generation returned null\n");
        return false;
    }
    size_t bytes = a->GetCellCount() * sizeof(float);
    bool same = std::memcmp(a->Height().data(), b->Height().data(), bytes) == 0 &&
                std::memcmp(a->WaterLevel().data(), b->WaterLevel().data(), bytes) == 0 &&
                std::memcmp(a->LandformMap().data(), b->LandformMap().data(),
                            a->GetCellCount()) == 0;
    std::printf("[%s] determinism: two generations bit-identical\n", same ? "PASS" : "FAIL");

    std::string tmp = "cache/terrain_check_roundtrip.bin";
    fs::create_directories("cache");
    bool saved = MacroTerrainGenerator::Save(*a, tmp);
    auto loaded = saved ? MacroTerrainGenerator::Load(tmp, cfg) : nullptr;
    bool roundtrip = loaded &&
        std::memcmp(a->Height().data(), loaded->Height().data(), bytes) == 0 &&
        std::memcmp(a->Albedo().data(), loaded->Albedo().data(), bytes) == 0;
    std::printf("[%s] cache roundtrip: save/load bit-identical\n", roundtrip ? "PASS" : "FAIL");

    // Config change must invalidate the cache.
    auto stale = MacroTerrainGenerator::Load(tmp, base_config);
    bool invalidated = !stale;
    std::printf("[%s] cache invalidation: different config rejected\n",
                invalidated ? "PASS" : "FAIL");
    std::error_code ec;
    fs::remove(tmp, ec);
    return same && roundtrip && invalidated;
}

bool CheckTileSeams(MesoTileCache& cache, float spawn_x, float spawn_z) {
    // Adjacent tiles share no samples (1m grid, 512m tiles); continuity means
    // neighboring 1m samples across the seam differ by a plausible slope step,
    // not a discontinuity. Compare the seam columns around the spawn tile.
    int ti = FloorDiv(static_cast<int>(spawn_x), kMesoTileSizeM);
    int tj = FloorDiv(static_cast<int>(spawn_z), kMesoTileSizeM);
    auto left = cache.Acquire(ti, tj);
    auto right = cache.Acquire(ti + 1, tj);
    double sum = 0.0;
    float max_delta = 0.0f;
    int max_v = 0;
    float max_left_step = 0.0f, max_right_step = 0.0f;
    MesoSample max_left{}, max_right{};
    for (int v = 0; v < kMesoTileSamples; ++v) {
        MesoSample l = left->Sample(kMesoTileSamples - 1, v);
        MesoSample r = right->Sample(0, v);
        float d = std::abs(l.height - r.height);
        sum += d;
        if (d > max_delta) {
            max_delta = d;
            max_v = v;
            max_left = l;
            max_right = r;
            max_left_step = std::abs(left->Sample(kMesoTileSamples - 2, v).height - l.height);
            max_right_step = std::abs(right->Sample(1, v).height - r.height);
        }
    }
    double mean = sum / kMesoTileSamples;
    // 1m horizontal step; even steep mountain slopes stay under ~4m/m, and
    // detail noise adds a bounded gradient. 8m is a generous seam bound.
    bool ok = max_delta < 8.0f;
    std::printf("[%s] tile seam: mean |dh| %.3fm, max %.3fm over 512 samples\n",
                ok ? "PASS" : "FAIL", mean, max_delta);
    if (!ok) {
        std::printf("  max at x=%.1f z=%.1f: left h/w=%.3f/%.3f, right h/w=%.3f/%.3f\n",
                    static_cast<double>(right->OriginX()) + 0.5,
                    static_cast<double>(right->OriginZ()) + max_v + 0.5,
                    max_left.height, max_left.water_level,
                    max_right.height, max_right.water_level);
        std::printf("  adjacent 1m steps: left %.3fm, seam %.3fm, right %.3fm\n",
                    max_left_step, max_delta, max_right_step);
    }
    return ok;
}

bool CheckChunkConsistency(MacroTerrainWorldgen& gen, const MacroTerrainData& macro,
                           float spawn_x, float spawn_z) {
    auto& reg = GetGlobalBlockRegistry();
    BlockId air = reg.GetBlockId("air");
    BlockId water = reg.GetBlockId("water");

    int cx = FloorDiv(static_cast<int>(spawn_x), static_cast<int>(kChunkSizeX));
    int cz = FloorDiv(static_cast<int>(spawn_z), static_cast<int>(kChunkSizeZ));
    float surface = macro.SampleHeight(spawn_x, spawn_z);
    int cy = FloorDiv(static_cast<int>(surface), static_cast<int>(kChunkSizeY));

    auto chunk = mi::Create<ChunkData>(ChunkCoord(cx, cy, cz));
    gen.GenerateChunk(nullptr, ChunkCoord(cx, cy, cz), chunk.Raw());

    // The meso height can differ from the macro bilinear sample by the detail
    // amplitude; locate the actual top solid block per column and check that
    // everything above it is air or water, and the column is not empty.
    int checked = 0, failed = 0;
    float max_err = 0.0f;
    auto tile = gen.GetTileCache().AcquireForChunk(cx, cz);
    int u0 = (cx - FloorDiv(cx, kMesoChunksPerTileEdge) * kMesoChunksPerTileEdge) *
             static_cast<int>(kChunkSizeX);
    int v0 = (cz - FloorDiv(cz, kMesoChunksPerTileEdge) * kMesoChunksPerTileEdge) *
             static_cast<int>(kChunkSizeZ);
    int base_y = cy * static_cast<int>(kChunkSizeY);
    for (uint32_t lz = 0; lz < kChunkSizeZ; ++lz) {
        for (uint32_t lx = 0; lx < kChunkSizeX; ++lx) {
            float expected = tile->Sample(u0 + lx, v0 + lz).height;
            // This invocation generated only one vertical chunk. High-relief
            // columns whose surface lies in another vertical chunk are outside
            // this test's generated volume, not consistency failures.
            if (expected < base_y || expected >= base_y + kChunkSizeY) continue;
            int top = -1;
            for (int y = static_cast<int>(kChunkSizeY) - 1; y >= 0; --y) {
                BlockId id = chunk->GetBlockId(lx, y, lz);
                if (id != air && id != water) {
                    top = y;
                    break;
                }
            }
            if (top < 0) {
                // Column surface may sit in another vertical chunk; only flag
                // when the meso sample says the surface is inside this one.
                if (expected >= base_y && expected < base_y + kChunkSizeY) failed++;
                continue;
            }
            float err = std::abs((base_y + top) - expected);
            max_err = std::max(max_err, err);
            if (err > 1.0f) failed++;
            // Above the top solid: only air or water.
            for (int y = top + 1; y < static_cast<int>(kChunkSizeY); ++y) {
                BlockId id = chunk->GetBlockId(lx, y, lz);
                if (id != air && id != water) {
                    failed++;
                    break;
                }
            }
            checked++;
        }
    }
    bool ok = failed == 0 && checked > 0;
    std::printf("[%s] chunk consistency: %d columns, %d failures, max |voxel - meso| %.2fm\n",
                ok ? "PASS" : "FAIL", checked, failed, max_err);
    return ok;
}

// ---------------------------------------------------------------------------
// Benchmark
// ---------------------------------------------------------------------------

void RunBenchmark(MacroTerrainWorldgen& gen, const MacroTerrainData& macro,
                  float spawn_x, float spawn_z) {
    // Cold tile latency.
    auto& cache = gen.GetTileCache();
    int ti = FloorDiv(static_cast<int>(spawn_x), kMesoTileSizeM) + 50;
    int tj = FloorDiv(static_cast<int>(spawn_z), kMesoTileSizeM) + 50;
    auto t0 = Clock::now();
    auto tile = cache.Acquire(ti, tj);
    double tile_ms = SecondsSince(t0) * 1000.0;
    std::printf("bench: cold tile generation %.1fms (512x512 samples)\n", tile_ms);
    tile.reset();

    // Multi-core chunk throughput: 32x32 horizontal chunks x 3 vertical chunks
    // around the spawn surface, one task per 64-chunk batch.
    int cx0 = FloorDiv(static_cast<int>(spawn_x), static_cast<int>(kChunkSizeX)) - 16;
    int cz0 = FloorDiv(static_cast<int>(spawn_z), static_cast<int>(kChunkSizeZ)) - 16;
    int cy = FloorDiv(static_cast<int>(macro.SampleHeight(spawn_x, spawn_z)),
                      static_cast<int>(kChunkSizeY));
    constexpr int kGrid = 32;
    constexpr int kVertical = 3;
    constexpr int kTotal = kGrid * kGrid * kVertical;
    std::vector<ChunkCoord> coords;
    coords.reserve(kTotal);
    for (int dz = 0; dz < kGrid; ++dz) {
        for (int dx = 0; dx < kGrid; ++dx) {
            for (int dy = 0; dy < kVertical; ++dy) {
                coords.emplace_back(cx0 + dx, cy - 1 + dy, cz0 + dz);
            }
        }
    }
    std::atomic<size_t> solid_blocks{0};
    t0 = Clock::now();
    auto tasks = mi::TaskGraph::Get().ForEachBlockedRange(
        size_t{0}, coords.size(), [&](size_t b, size_t e) {
            size_t local = 0;
            for (size_t k = b; k < e; ++k) {
                auto chunk = mi::Create<ChunkData>(coords[k]);
                gen.GenerateChunk(nullptr, coords[k], chunk.Raw());
                local += chunk->CountNonEmptySubChunks();
            }
            solid_blocks += local;
        });
    mi::TaskGraph::Get().WaitForTasks(tasks);
    double sec = SecondsSince(t0);
    std::printf("bench: %d chunks in %.2fs -> %.0f chunks/s (%.2f ms/chunk avg, %zu non-empty subchunks)\n",
                kTotal, sec, kTotal / sec, sec * 1000.0 / kTotal, solid_blocks.load());
}

} // namespace

int main(int argc, char** argv) {
    Options opt;
    if (!ParseArgs(argc, argv, opt)) return 1;

    try {
        mi::TransferInfra(std::make_unique<mi::MyInfra>(false));
        mi::GetInfra().Init();
        int threads = opt.threads > 0 ? opt.threads
            : std::max(1u, std::thread::hardware_concurrency() - 2);
        threads = std::min(threads, static_cast<int>(mi::C::kMaxTaskGraphThreadCount));
        mi::TaskGraph::InitializeSingleton(0, threads);
        GetGlobalBlockRegistry().RegisterBuiltinBlocks();
        std::printf("terrain tool: %d worker threads\n", threads);

        // Load or generate.
        std::shared_ptr<const MacroTerrainData> data;
        MacroTerrainProfile profile;
        MacroTerrainTrace trace;
        double cache_load_seconds = 0.0;
        double cache_save_seconds = 0.0;
        auto t0 = Clock::now();
        if (opt.use_cache) {
            auto load_start = Clock::now();
            data = MacroTerrainGenerator::Load(opt.cache_path, opt.config);
            cache_load_seconds = SecondsSince(load_start);
            if (data) std::printf("loaded cache: %s\n", opt.cache_path.c_str());
        }
        if (!data) {
            // Stage wall times: print the elapsed time of a stage when the
            // progress label changes, to locate the generation bottleneck.
            struct StageTimer {
                Clock::time_point stage_start = Clock::now();
                std::string last;
            };
            auto timer = std::make_shared<StageTimer>();
            auto generated = MacroTerrainGenerator::Generate(
                opt.config, [timer](float fraction, const char* stage) {
                    if (timer->last != stage) {
                        if (!timer->last.empty()) {
                            std::printf("  [%s %.1fs]\n", timer->last.c_str(),
                                        SecondsSince(timer->stage_start));
                        }
                        timer->last = stage;
                        timer->stage_start = Clock::now();
                    }
                    std::printf("  %-14s %5.1f%%\n", stage, fraction * 100.0f);
                }, &profile, opt.diagnose ? &trace : nullptr);
            if (!generated) {
                std::fprintf(stderr, "generation failed (invalid config?)\n");
                mi::TaskGraph::DestroySingleton();
                return 1;
            }
            std::printf("generated in %.1fs\n", SecondsSince(t0));
            PrintProfile(profile);
            if (opt.use_cache) {
                fs::create_directories(fs::path(opt.cache_path).parent_path());
                auto save_start = Clock::now();
                if (MacroTerrainGenerator::Save(*generated, opt.cache_path)) {
                    cache_save_seconds = SecondsSince(save_start);
                    std::printf("saved cache: %s\n", opt.cache_path.c_str());
                }
            }
            data = std::move(generated);
        }
        if (opt.use_cache) {
            std::printf("cache I/O: load %.3fs, save %.3fs\n",
                        cache_load_seconds, cache_save_seconds);
        }

        PrintStats(*data);
        PrintMemoryStats();

        float spawn_x = 0.0f, spawn_y = 0.0f, spawn_z = 0.0f;
        const float spawn_radius = std::min(50000.0f, opt.config.domain_extent_m * 0.5f);
        bool spawn_ok = data->FindSpawn(opt.config.domain_center_x_m,
                                        opt.config.domain_center_z_m,
                                        spawn_radius, spawn_x, spawn_y, spawn_z);
        if (spawn_ok) {
            std::printf("spawn: (%.0f, %.1f, %.0f), landform %s\n",
                        spawn_x, spawn_y, spawn_z,
                        LandformName(data->SampleLandform(spawn_x, spawn_z)));
        } else {
            std::printf("[WARN] no suitable spawn found within %.0fkm of domain center\n",
                        spawn_radius / 1000.0f);
        }

        if (!opt.export_dir.empty()) ExportAll(*data, opt.export_dir);
        if (opt.diagnose) {
            const std::string dir = opt.export_dir.empty() ? "diagnostics" : opt.export_dir;
            ExportDiagnostics(*data, dir);
            if (trace.integrated_uplift_m.size() == data->GetCellCount()) {
                ExportTraceDiagnostics(*data, trace, dir);
            } else {
                std::printf("evolution trace requires generation with --no-cache\n");
            }
        }

        bool all_ok = true;
        if (opt.checks) {
            std::printf("\n=== smoke checks ===\n");
            all_ok &= CheckDeterminismAndCache(opt.config);
            MacroTerrainWorldgen gen(data);
            if (spawn_ok) {
                all_ok &= CheckTileSeams(gen.GetTileCache(), spawn_x, spawn_z);
                all_ok &= CheckChunkConsistency(gen, *data, spawn_x, spawn_z);
            }
        }
        if (opt.bench && spawn_ok) {
            std::printf("\n=== benchmark ===\n");
            MacroTerrainWorldgen gen(data);
            RunBenchmark(gen, *data, spawn_x, spawn_z);
        }

        mi::TaskGraph::DestroySingleton();
        mi::GetInfra().Shutdown();
        mi::DestroyInfra();
        return all_ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "terrain tool failed: %s\n", e.what());
        return 1;
    }
}