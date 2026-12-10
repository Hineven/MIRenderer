/*
 * Created: 2026/11/10
 * Author:  hineven
 * See LICENSE for licensing.
 */

// =============================================================================
// macro_terrain_maps.cpp — M2 stage: hydrology finalization and derived maps.
//
// Runs after the erosion loop. Produces the unified water-level plane (ocean /
// lake / river), the sub-grid river channel attributes consumed by the meso
// layer, Meybeck-style landform classes, and the static climate proxies
// (temperature, orographic precipitation, vegetation, albedo, evaporation)
// that the future weather module will use as lower-boundary fields.
// =============================================================================

#include "macro_terrain_internal.h"
#include "worldgen/terrain_noise.h"
#include <algorithm>
#include <cmath>
#include <deque>

MACROMC_WORLDGEN_NAMESPACE_BEGIN

namespace {

// Horn 3x3 slope magnitude (tan of the slope angle). Edge cells mirror.
float HornSlope(const std::vector<float>& h, int w, int hh, int i, int j, float dx) {
    auto at = [&](int ii, int jj) -> float {
        ii = std::clamp(ii, 0, w - 1);
        jj = std::clamp(jj, 0, hh - 1);
        return h[static_cast<size_t>(jj) * w + ii];
    };
    float a = at(i - 1, j - 1), b = at(i, j - 1), c = at(i + 1, j - 1);
    float d = at(i - 1, j),                     f = at(i + 1, j);
    float g = at(i - 1, j + 1), hgt = at(i, j + 1), k = at(i + 1, j + 1);
    float dzdx = ((c + 2.0f * f + k) - (a + 2.0f * d + g)) / (8.0f * dx);
    float dzdy = ((g + 2.0f * hgt + k) - (a + 2.0f * b + c)) / (8.0f * dx);
    return std::sqrt(dzdx * dzdx + dzdy * dzdy);
}

// Separable sliding max/min window relief: O(N) per axis with a monotone deque.
// The window is clipped at grid edges, keeping boundary relief well-defined
// without padding.
void WindowRelief(const std::vector<float>& h, int w, int hh, int radius,
                  std::vector<float>& out) {
    std::vector<float> tmp(static_cast<size_t>(w) * hh);
    // Horizontal pass: each row is a line with stride 1. The window for output
    // position pos is [pos-radius, pos+radius]; at scan step t = pos+radius the
    // left edge is t-2*radius.
    for (int j = 0; j < hh; ++j) {
        const float* row = h.data() + static_cast<size_t>(j) * w;
        float* dst = tmp.data() + static_cast<size_t>(j) * w;
        std::deque<int> dq;
        for (int t = 0; t < w + radius; ++t) {
            while (!dq.empty() && dq.front() < t - 2 * radius) dq.pop_front();
            if (t < w) {
                while (!dq.empty() && row[dq.back()] <= row[t]) dq.pop_back();
                dq.push_back(t);
            }
            int pos = t - radius;
            if (pos >= 0 && pos < w) dst[pos] = row[dq.front()];
        }
    }
    // Vertical pass over the horizontal extrema, one deque pair per column.
    std::vector<float> col_max(static_cast<size_t>(w) * hh);
    std::vector<float> col_min(static_cast<size_t>(w) * hh);
    std::vector<float> tmp_min(static_cast<size_t>(w) * hh);
    // Horizontal minima.
    for (int j = 0; j < hh; ++j) {
        const float* row = h.data() + static_cast<size_t>(j) * w;
        float* dst = tmp_min.data() + static_cast<size_t>(j) * w;
        std::deque<int> dq;
        for (int t = 0; t < w + radius; ++t) {
            while (!dq.empty() && dq.front() < t - 2 * radius) dq.pop_front();
            if (t < w) {
                while (!dq.empty() && row[dq.back()] >= row[t]) dq.pop_back();
                dq.push_back(t);
            }
            int pos = t - radius;
            if (pos >= 0 && pos < w) dst[pos] = row[dq.front()];
        }
    }
    // Vertical pass (stride w over the row-major buffers).
    for (int i = 0; i < w; ++i) {
        std::deque<int> dq_max, dq_min;
        for (int t = 0; t < hh + radius; ++t) {
            while (!dq_max.empty() && dq_max.front() < t - 2 * radius) dq_max.pop_front();
            while (!dq_min.empty() && dq_min.front() < t - 2 * radius) dq_min.pop_front();
            if (t < hh) {
                size_t idx = static_cast<size_t>(t) * w + i;
                while (!dq_max.empty() &&
                       tmp[static_cast<size_t>(dq_max.back()) * w + i] <= tmp[idx]) {
                    dq_max.pop_back();
                }
                dq_max.push_back(t);
                while (!dq_min.empty() &&
                       tmp_min[static_cast<size_t>(dq_min.back()) * w + i] >= tmp_min[idx]) {
                    dq_min.pop_back();
                }
                dq_min.push_back(t);
            }
            int pos = t - radius;
            if (pos >= 0 && pos < hh) {
                size_t idx = static_cast<size_t>(pos) * w + i;
                col_max[idx] = tmp[static_cast<size_t>(dq_max.front()) * w + i];
                col_min[idx] = tmp_min[static_cast<size_t>(dq_min.front()) * w + i];
            }
        }
    }
    for (size_t k = 0; k < col_max.size(); ++k) {
        out[k] = col_max[k] - col_min[k];
    }
}

} // namespace

void TerrainAlignLakeBasins(MacroTerrainData& data, std::vector<float>& filled) {
    constexpr float alignment_m = 64.0f;
    const int w = data.GetWidth();
    const int h = data.GetHeight();
    const size_t cells = data.GetCellCount();
    auto& height = data.Height();
    auto& water = data.WaterLevel();
    auto& landform = data.LandformMap();
    const uint8_t ocean_id = static_cast<uint8_t>(Landform::kOcean);
    const uint8_t lake_id = static_cast<uint8_t>(Landform::kLake);
    const uint8_t river_id = static_cast<uint8_t>(Landform::kRiver);

    // Priority-flood grades a flat lake by 1 cm per step. Flood the whole basin
    // instead of grouping exact levels so one lake cannot split at a 64 m boundary.
    std::vector<uint8_t> seen(cells, 0);
    std::vector<int32_t> queue;
    auto in_basin = [&](size_t idx) {
        return landform[idx] != ocean_id && filled[idx] > height[idx];
    };
    for (size_t start = 0; start < cells; ++start) {
        if (seen[start] || landform[start] != lake_id || !in_basin(start)) continue;
        queue.clear();
        queue.push_back(static_cast<int32_t>(start));
        seen[start] = 1;
        float minimum_level = filled[start];
        for (size_t head = 0; head < queue.size(); ++head) {
            int32_t idx = queue[head];
            minimum_level = std::min(minimum_level, filled[idx]);
            int i = idx % w, j = idx / w;
            for (int d = 0; d < 8; ++d) {
                int ni = i + kD8OffsetI[d], nj = j + kD8OffsetJ[d];
                if (ni < 0 || ni >= w || nj < 0 || nj >= h) continue;
                int32_t nidx = nj * w + ni;
                if (!seen[nidx] && in_basin(static_cast<size_t>(nidx))) {
                    seen[nidx] = 1;
                    queue.push_back(nidx);
                }
            }
        }

        const float aligned_level = std::floor(minimum_level / alignment_m) * alignment_m;
        // Water level zero is the dry-column sentinel, so very low lakes retain
        // their original level rather than being flattened onto it.
        if (aligned_level <= 0.0f) continue;
        for (int32_t idx : queue) {
            const size_t cell = static_cast<size_t>(idx);
            const float delta = aligned_level - filled[cell];
            height[cell] += delta;
            filled[cell] = aligned_level;
            if (landform[cell] == lake_id) {
                water[cell] = aligned_level;
            } else if (landform[cell] == river_id) {
                water[cell] = height[cell];
            }
        }
    }
}

void TerrainDeriveMaps(MacroTerrainData& data, TerrainScratch& scratch,
                       const MacroTerrainProgressFn& progress,
                       MacroTerrainProfile* profile) {
    const auto& cfg = data.GetConfig();
    const int w = data.GetWidth();
    const int h = data.GetHeight();
    const size_t cells = data.GetCellCount();
    const float dx = cfg.cell_size_m;
    const float sea = cfg.sea_level_m;
    const float half = cfg.domain_extent_m * 0.5f;
    std::vector<float>& height = data.Height();
    std::vector<float>& water = data.WaterLevel();
    std::vector<float>& river_w = data.RiverWidth();
    std::vector<float>& river_d = data.RiverDepth();
    std::vector<uint8_t>& river_dir = data.RiverDirection();
    std::vector<uint8_t>& landform = data.LandformMap();
    TerrainNoise precip_noise(cfg.seed, 20);
    TerrainNoise temp_noise(cfg.seed, 21);

    // --- Final hydrology: filled DEM for lake levels, D8 for river axes ---
    // Exact priority key: lake levels must be true spill elevations. The
    // jittered key is only used inside the erosion loop to shape the terrain.
    {
        TerrainStageTimer timer(profile ? &profile->routing_seconds : nullptr);
        TerrainRouteFlow(data, scratch, false);
        if (profile) ++profile->routing_calls;
    }
    {
        TerrainStageTimer timer(profile ? &profile->hydrology_seconds : nullptr);
        std::vector<float>& filled = scratch.filled;
    const std::vector<int32_t>& receiver = scratch.receiver;
    const std::vector<float>& acc = data.FlowAccumulation();

    // Lacustrine infill: raise closed-basin floors by up to basin_infill_m.
    // Spill elevations (filled) are untouched, so surviving lakes keep true
    // levels; basins shallower than the cap dry out into lacustrine plains.
    // basin_floor marks former depression cells: their flat floors must not
    // get channel classification (the exact-key routing tie-breaks on flats
    // would draw straight grid-aligned channels across the playa).
    std::vector<uint8_t> basin_floor(cells, 0);
    if (cfg.basin_infill_m > 0.0f) {
        TerrainParallelFor(static_cast<int>(cells), [&](int kb, int ke) {
            for (int k = kb; k < ke; ++k) {
                size_t idx = static_cast<size_t>(k);
                float depth = filled[idx] - height[idx];
                if (depth > cfg.lake_min_depth_m) {
                    basin_floor[idx] = 1;
                    height[idx] = std::min(cfg.world_height_m - 1.0f,
                        height[idx] + std::min(cfg.basin_infill_m, depth));
                }
            }
        });
    }

    // --- Water level + river attributes (sequential: cheap) ---
    std::fill(river_dir.begin(), river_dir.end(), 255);

    // Dry land / river assignment, shared by the initial pass and by the
    // ocean-connectivity and pond-size corrections below.
    auto assign_land = [&](size_t idx) {
        water[idx] = 0.0f;
        landform[idx] = static_cast<uint8_t>(Landform::kPlain);  // provisional
        // Dry lacustrine floors stay channel-free endorheic playas.
        if (basin_floor[idx]) return;

        // Channel initiation: area threshold grows in dry climates (less
        // runoff per unit area needed to sustain a perennial channel).
        int i = static_cast<int>(idx % w);
        int j = static_cast<int>(idx / w);
        float x = cfg.domain_center_x_m - half + (i + 0.5f) * dx;
        float z = cfg.domain_center_z_m - half + (j + 0.5f) * dx;
        float p_noise = 0.5f + 0.5f * precip_noise.Fbm(x / 80000.0f, z / 80000.0f, 3);
        float precip_early = cfg.precip_base_mm * Lerpf(0.45f, 1.6f, p_noise);
        float dryness = std::clamp(1.6f - precip_early / 1000.0f, 0.5f, 2.5f);
        float threshold = cfg.river_threshold_area_m2 * dryness;
        if (acc[idx] < threshold) return;

        // Hydraulic geometry: width ~ Q^0.5, depth ~ Q^0.4, Q from area x runoff.
        float runoff = std::clamp(precip_early / 1500.0f, 0.15f, 0.8f);
        float q = acc[idx] * runoff / 3.156e7f;  // m^3/s
        river_w[idx] = std::clamp(3.5f * std::pow(q, 0.5f), 4.0f, 80.0f);
        river_d[idx] = std::clamp(0.35f * std::pow(q, 0.4f), 0.8f, 12.0f);
        water[idx] = height[idx];  // channel water surface follows the DEM profile
        landform[idx] = static_cast<uint8_t>(Landform::kRiver);

        int32_t r = receiver[idx];
        if (r >= 0) {
            int ri = r % w, rj = r / w;
            for (int d = 0; d < 8; ++d) {
                if (i + kD8OffsetI[d] == ri && j + kD8OffsetJ[d] == rj) {
                    river_dir[idx] = static_cast<uint8_t>(d);
                    break;
                }
            }
        }
    };

    for (size_t idx = 0; idx < cells; ++idx) {
        float hgt = height[idx];
        if (hgt < sea) {
            water[idx] = sea;
            landform[idx] = static_cast<uint8_t>(Landform::kOcean);  // provisional
            continue;
        }
        if (filled[idx] - hgt > cfg.lake_min_depth_m) {
            water[idx] = filled[idx];
            landform[idx] = static_cast<uint8_t>(Landform::kLake);
            continue;
        }
        assign_land(idx);
    }

    // Ocean must connect to the domain boundary. Enclosed sub-sea-level
    // basins are lakes (Caspian-style); labeling them ocean puts sea-colored
    // holes inside inland lake bodies.
    std::vector<uint8_t> seen(cells, 0);
    std::vector<int32_t> queue;
    queue.reserve(cells / 4);
    auto enqueue_ocean = [&](int32_t idx) {
        if (!seen[idx] && height[idx] < sea) {
            seen[idx] = 1;
            queue.push_back(idx);
        }
    };
    for (int i = 0; i < w; ++i) {
        enqueue_ocean(i);
        enqueue_ocean(static_cast<int32_t>((h - 1) * w + i));
    }
    for (int j = 0; j < h; ++j) {
        enqueue_ocean(static_cast<int32_t>(j * w));
        enqueue_ocean(static_cast<int32_t>(j * w + w - 1));
    }
    for (size_t head = 0; head < queue.size(); ++head) {
        int32_t idx = queue[head];
        int i = idx % w, j = idx / w;
        for (int d = 0; d < 8; ++d) {
            int ni = i + kD8OffsetI[d], nj = j + kD8OffsetJ[d];
            if (ni < 0 || ni >= w || nj < 0 || nj >= h) continue;
            enqueue_ocean(nj * w + ni);
        }
    }
    for (size_t idx = 0; idx < cells; ++idx) {
        if (landform[idx] != static_cast<uint8_t>(Landform::kOcean) || seen[idx]) {
            continue;
        }
        if (filled[idx] - height[idx] > cfg.lake_min_depth_m) {
            water[idx] = filled[idx];
            landform[idx] = static_cast<uint8_t>(Landform::kLake);
        } else {
            assign_land(idx);  // dry enclosed basin floor
        }
    }

    // Drain ponds below the minimum mappable area; at 100m cells they read as
    // pixel noise rather than water bodies.
    const size_t min_lake_cells =
        static_cast<size_t>(cfg.lake_min_area_m2 / (dx * dx));
    std::fill(seen.begin(), seen.end(), 0);
    const uint8_t lake_id = static_cast<uint8_t>(Landform::kLake);
    for (size_t start = 0; start < cells; ++start) {
        if (seen[start] || landform[start] != lake_id) continue;
        queue.clear();
        queue.push_back(static_cast<int32_t>(start));
        seen[start] = 1;
        for (size_t head = 0; head < queue.size(); ++head) {
            int32_t idx = queue[head];
            int i = idx % w, j = idx / w;
            for (int d = 0; d < 8; ++d) {
                int ni = i + kD8OffsetI[d], nj = j + kD8OffsetJ[d];
                if (ni < 0 || ni >= w || nj < 0 || nj >= h) continue;
                int32_t nidx = nj * w + ni;
                if (!seen[nidx] && landform[nidx] == lake_id) {
                    seen[nidx] = 1;
                    queue.push_back(nidx);
                }
            }
        }
        if (queue.size() < min_lake_cells) {
            for (int32_t idx : queue) assign_land(static_cast<size_t>(idx));
        }
    }
    TerrainAlignLakeBasins(data, filled);
    if (progress) progress(0.75f, "hydrology");
    }

    // --- Slope + local relief ---
    std::vector<float> slope(cells);
    std::vector<float> relief(cells);
    {
        TerrainStageTimer timer(profile ? &profile->relief_seconds : nullptr);
        TerrainParallelRows(h, [&](int jb, int je) {
            for (int j = jb; j < je; ++j) {
                for (int i = 0; i < w; ++i) {
                    size_t idx = static_cast<size_t>(j) * w + i;
                    slope[idx] = HornSlope(height, w, h, i, j, dx);
                }
            }
        });
        WindowRelief(height, w, h, static_cast<int>(cfg.relief_window_cells), relief);
    }
    if (progress) progress(0.80f, "relief");

    // --- Landform classification (water classes already assigned) ---
    {
        TerrainStageTimer timer(profile ? &profile->surface_maps_seconds : nullptr);
        TerrainParallelRows(h, [&](int jb, int je) {
        for (int j = jb; j < je; ++j) {
            for (int i = 0; i < w; ++i) {
                size_t idx = static_cast<size_t>(j) * w + i;
                Landform lf = static_cast<Landform>(landform[idx]);
                if (lf == Landform::kOcean || lf == Landform::kLake ||
                    lf == Landform::kRiver) {
                    continue;
                }
                float hgt = height[idx];
                float rel = relief[idx];
                float sl = slope[idx];

                // Beach: narrow coastal band adjacent to ocean.
                bool coastal = false;
                if (std::abs(hgt - sea) < 6.0f) {
                    for (int d = 0; d < 8 && !coastal; ++d) {
                        int ni = i + kD8OffsetI[d], nj = j + kD8OffsetJ[d];
                        if (ni < 0 || ni >= w || nj < 0 || nj >= h) continue;
                        coastal = height[static_cast<size_t>(nj) * w + ni] < sea;
                    }
                }
                if (coastal) {
                    lf = Landform::kBeach;
                } else if (hgt > 1200.0f && rel < 120.0f && sl < 0.07f) {
                    lf = Landform::kPlateau;
                } else if (hgt > 2800.0f || rel > 900.0f) {
                    lf = Landform::kExtremeMountain;
                } else if (rel > 300.0f) {
                    lf = Landform::kMountain;
                } else if (rel > 60.0f) {
                    lf = Landform::kHill;
                } else {
                    lf = Landform::kPlain;
                }
                landform[idx] = static_cast<uint8_t>(lf);
            }
        }
    });
    if (progress) progress(0.85f, "landform");

    // --- Climate proxies + surface properties ---
    // Precipitation gets an orographic scan along the prevailing westerly
    // (+x): rising terrain depletes a notional moisture reservoir, producing
    // windward enhancement and a lee-side rain shadow that recovers with
    // distance. Rows are independent.
    TerrainParallelRows(h, [&](int jb, int je) {
        for (int j = jb; j < je; ++j) {
            float z = cfg.domain_center_z_m - half + (j + 0.5f) * dx;
            float lat_t = static_cast<float>(j) / static_cast<float>(h - 1);
            float t_base = Lerpf(cfg.temperature_south_c, cfg.temperature_north_c, lat_t);
            float barrier = 0.0f;
            float prev_h = height[static_cast<size_t>(j) * w];
            for (int i = 0; i < w; ++i) {
                size_t idx = static_cast<size_t>(j) * w + i;
                float x = cfg.domain_center_x_m - half + (i + 0.5f) * dx;
                float hgt = height[idx];

                // Temperature: latitude baseline + elevation lapse, mild noise.
                float t = t_base - cfg.lapse_rate_c_per_km * (hgt - sea) / 1000.0f;
                t += 1.5f * temp_noise.Fbm(x / 60000.0f, z / 60000.0f, 2);
                data.Temperature()[idx] = t;

                // Precipitation: base noise field x orographic factor.
                float pn = 0.5f + 0.5f * precip_noise.Fbm(x / 80000.0f, z / 80000.0f, 3);
                float rise = std::max(0.0f, hgt - prev_h);
                barrier = barrier * 0.985f + rise * 0.004f;
                barrier = std::min(barrier, 2.0f);
                float orographic = std::clamp(1.0f + rise * 0.002f - 0.55f * barrier,
                                              0.25f, 1.8f);
                float precip = cfg.precip_base_mm * Lerpf(0.45f, 1.6f, pn) * orographic;
                data.Precipitation()[idx] = precip;
                prev_h = hgt;

                // Whittaker-style vegetation from temperature x precipitation.
                float veg;
                if (t < -4.0f) veg = 0.0f;
                else if (t < 2.0f) veg = 0.15f;              // tundra
                else if (precip < 250.0f) veg = 0.05f;       // desert
                else if (precip < 600.0f) veg = 0.45f;       // grassland
                else veg = 0.85f;                            // forest
                Landform lf = static_cast<Landform>(landform[idx]);
                if (lf == Landform::kOcean || lf == Landform::kLake ||
                    lf == Landform::kRiver || lf == Landform::kBeach) {
                    veg = 0.0f;
                }
                data.Vegetation()[idx] = veg;

                // Albedo: soil / vegetation blend plus permanent snow cover.
                bool water_body = water[idx] > 0.0f;
                float albedo;
                if (water_body) {
                    albedo = 0.06f;
                } else {
                    albedo = Lerpf(0.28f, 0.13f, veg);
                    if (t < cfg.snow_cover_temp_c) {
                        albedo = Lerpf(albedo, 0.70f, 0.9f);
                    }
                }
                data.Albedo()[idx] = albedo;

                // Evaporation: Hamon-style potential, moisture-limited on land.
                float e_pot = 40.0f * std::pow(std::max(0.0f, t), 1.3f);
                e_pot = std::min(e_pot, 1600.0f);
                float evap;
                if (water_body) {
                    evap = e_pot;
                } else {
                    float supply = std::clamp(precip / std::max(e_pot, 1.0f), 0.0f, 1.0f);
                    evap = e_pot * supply * Lerpf(0.5f, 1.0f, veg);
                }
                data.Evaporation()[idx] = evap;

                // Soil depth: thin on steep slopes and hard rock, thick on
                // gentle sedimentary terrain.
                float rock_factor =
                    1.0f / LithologyErodibilityFactor(
                        static_cast<Lithology>(data.LithologyMap()[idx]));
                float soil = (0.4f + 2.8f * std::exp(-slope[idx] * 4.0f)) *
                             Lerpf(0.6f, 1.3f, std::clamp(rock_factor - 0.5f, 0.0f, 1.0f));
                if (lf == Landform::kBeach) soil = 3.0f;
                if (water_body) soil = std::min(soil, 1.5f);
                data.SoilDepth()[idx] = soil;
            }
        }
        });
    }
    if (progress) progress(1.0f, "done");
}

MACROMC_WORLDGEN_NAMESPACE_END