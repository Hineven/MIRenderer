/*
 * Created: 2026/11/10
 * Author:  hineven
 * See LICENSE for licensing.
 */

// =============================================================================
// macro_terrain_erosion.cpp — M1 stage: fluvial erosion evolution loop.
//
// Per iteration:
//   1. Semi-Lagrangian horizontal tectonic advection, every advection_stride
//      iterations, carrying topography, stratigraphic coordinates and material
//      denudation with the same local velocity and backtrace.
//   2. Resolve exposed lithology from stratigraphy + denudation, then run
//      Priority-Flood (bucket queue, 1cm quantization) -> filled DEM and
//      downstream-first pop order. Default D8 uses one receiver; experimental
//      Tarboton D-infinity splits accumulation between two adjacent receivers.
//   3. Semi-implicit stream power incision (Braun & Willett 2013, n=1):
//        h_i' = (h_i + alpha * h_r_old) / (1 + alpha),
//        alpha = dt * K_i * A_i^m / dx
//      h_r_old is the receiver height at iteration start, so cells are
//      independent and the pass runs row-parallel on the TaskGraph. D-infinity
//      uses the weighted mean of its two receiver heights. The convex
//      combination keeps n=1 unconditionally stable; the one-iteration receiver
//      lag only affects transient knickpoint migration, not the fixed point.
//   4. Explicit hillslope diffusion (double buffer, row-parallel).
//   5. Tectonic uplift h += U*dt without a transient world-height clip.
//
// Domain boundary cells are fixed base level. Ocean cells (h < sea level)
// receive no fluvial incision. Closed depressions erode only once their outlet
// drops, which leaves realistic endorheic basins where uplift is too slow.
//
// The bucket queue is O(N): quantized elevations index buckets directly and the
// scan cursor only advances, because flooded neighbors are inserted at
// max(own elevation, current + epsilon) with epsilon = one quantum. The bucket
// key adds a smooth jitter (flow_routing_jitter_m) to the true height so that
// tie-breaks on planar slopes meander instead of locking to grid directions;
// filled levels stay within the jitter amplitude of the exact spill.
// =============================================================================

#include "macro_terrain_internal.h"
#include "worldgen/terrain_noise.h"
#include "core/infra.h"
#include <algorithm>
#include <cmath>

MACROMC_WORLDGEN_NAMESPACE_BEGIN

namespace {

constexpr float kHeightQuantum = 0.01f;  // 1cm buckets
constexpr int kInvalidReceiver = -1;

inline int Quantize(float h) {
    return std::max(0, static_cast<int>(h / kHeightQuantum));
}

} // namespace

void TerrainRouteFlow(MacroTerrainData& data, TerrainScratch& scratch,
                      bool jitter_priority, bool force_d8) {
    const auto& cfg = data.GetConfig();
    const int w = data.GetWidth();
    const int h = data.GetHeight();
    const size_t cells = data.GetCellCount();
    const float cell = cfg.cell_size_m;
    const float sea = cfg.sea_level_m;
    const std::vector<float>& height = data.Height();
    const bool use_dinf = jitter_priority && cfg.erosion_flow_mode == 1 && !force_d8;
    const bool use_mfd = jitter_priority && cfg.erosion_flow_mode == 3 && !force_d8;

    // With jitter_priority, key = true height + smooth micro-noise. On gentle
    // planar slopes the exact-height flood tie-break locks into fixed grid
    // directions and carves straight 45-degree rills; the jittered key makes
    // channel initiation meander while erosion carves the terrain. The DEM
    // itself is untouched, so diffusion cannot smooth the jitter away. The
    // final hydrology pass uses the exact key for true spill levels. Full
    // D-infinity resolves its own continuous aspect and uses exact flood keys.
    // MFD also needs exact keys so every downhill edge precedes its donor in
    // the reverse accumulation order.
    if (!use_dinf && !use_mfd && !scratch.routing_jitter_ready) {
        TerrainNoise jitter_noise(cfg.seed, 11);
        const float half = cfg.domain_extent_m * 0.5f;
        TerrainParallelRows(h, [&](int jb, int je) {
            for (int j = jb; j < je; ++j) {
                float z = cfg.domain_center_z_m - half + (j + 0.5f) * cell;
                for (int i = 0; i < w; ++i) {
                    float x = cfg.domain_center_x_m - half + (i + 0.5f) * cell;
                    scratch.routing_jitter[static_cast<size_t>(j) * w + i] =
                        cfg.flow_routing_jitter_m *
                        jitter_noise.Fbm(x / cfg.flow_routing_jitter_wavelength_m,
                                         z / cfg.flow_routing_jitter_wavelength_m, 2);
                }
            }
        });
        scratch.routing_jitter_ready = true;
    }
    const std::vector<float>& jitter = scratch.routing_jitter;
    auto key = [&](size_t idx) {
        return height[idx] + (jitter_priority && !use_dinf && !use_mfd ? jitter[idx] : 0.0f);
    };

    std::vector<float>& filled = scratch.filled;
    std::vector<int32_t>& receiver = scratch.receiver;
    std::vector<int32_t>& order = scratch.pop_order;
    std::vector<uint8_t> closed(cells, 0);

    // Size the bucket domain from the transient DEM. Orogenic peaks are allowed
    // above the final voxel height during evolution, so a fixed 4096m queue would
    // overflow exactly where continued incision is most important.
    int bucket_count = 2;
    for (size_t idx = 0; idx < cells; ++idx) {
        bucket_count = std::max(bucket_count, Quantize(key(idx)) + 2);
    }

    // Bucket queue. Vectors are cleared (capacity kept) between iterations.
    // Contiguous indices within a bucket avoid the per-cell next-pointer reads
    // required by an intrusive linked-list representation.
    static thread_local std::vector<std::vector<int32_t>> buckets;
    if (static_cast<int>(buckets.size()) < bucket_count) buckets.resize(bucket_count);
    // Clear retained overflow buckets too; a later, lower DEM may reuse them.
    for (auto& bucket : buckets) bucket.clear();

    int cursor = bucket_count;
    auto push = [&](int32_t idx, int bucket) {
        // Crossing a large exactly flat region can raise the spill key by more
        // than the initial two epsilon buckets. Grow on demand instead of
        // imposing an arbitrary flat-size limit or allocating O(N) empty buckets.
        if (bucket >= bucket_count) {
            buckets.resize(bucket + 1);
            bucket_count = bucket + 1;
        }
        buckets[bucket].push_back(idx);
        if (bucket < cursor) cursor = bucket;
    };

    // Seed all boundary cells: they drain out of the domain (base level).
    for (int i = 0; i < w; ++i) {
        for (int j : {0, h - 1}) {
            int32_t idx = static_cast<int32_t>(j * w + i);
            if (closed[idx]) continue;
            closed[idx] = 1;
            filled[idx] = height[idx];
            receiver[idx] = kInvalidReceiver;
            push(idx, Quantize(key(idx)));
        }
    }
    for (int j = 1; j < h - 1; ++j) {
        for (int i : {0, w - 1}) {
            int32_t idx = static_cast<int32_t>(j * w + i);
            if (closed[idx]) continue;
            closed[idx] = 1;
            filled[idx] = height[idx];
            receiver[idx] = kInvalidReceiver;
            push(idx, Quantize(key(idx)));
        }
    }

    size_t popped = 0;
    while (popped < cells) {
        while (cursor < bucket_count && buckets[cursor].empty()) ++cursor;
        if (cursor >= bucket_count) break;  // unreachable for a seeded grid
        int32_t idx = buckets[cursor].back();
        buckets[cursor].pop_back();
        order[popped++] = idx;

        int i = idx % w;
        int j = idx / w;
        // Flooded neighbors sit at least one quantum above the current cell so
        // flats drain and the bucket cursor stays monotonic.
        int nb = cursor + 1;
        for (int d = 0; d < 8; ++d) {
            int ni = i + kD8OffsetI[d];
            int nj = j + kD8OffsetJ[d];
            if (ni < 0 || ni >= w || nj < 0 || nj >= h) continue;
            int32_t nidx = nj * w + ni;
            if (closed[nidx]) continue;
            closed[nidx] = 1;
            filled[nidx] = std::max(height[nidx], filled[idx] + kHeightQuantum);
            receiver[nidx] = idx;
            push(nidx, std::max(Quantize(key(nidx)), nb));
        }
    }

    if (cfg.erosion_flow_mode == 2) {
        // Priority-flood visitation selects the lowest visited neighbor, not the
        // steepest slope: a diagonal drop is compared without its sqrt(2) longer
        // travel distance. Reassign receivers on the filled surface using true
        // D8 steepest descent. Filled-height ordering preserves the pop-order
        // topology, including across epsilon-graded flats and depression spills.
        const float diagonal = cell * 1.4142135623730951f;
        TerrainParallelRows(h, [&](int jb, int je) {
            for (int j = jb; j < je; ++j) {
                for (int i = 0; i < w; ++i) {
                    const size_t idx = static_cast<size_t>(j) * w + i;
                    if (i == 0 || i == w - 1 || j == 0 || j == h - 1) continue;
                    float best_slope = -1.0f;
                    int32_t best = receiver[idx];
                    for (int d = 0; d < 8; ++d) {
                        const int ni = i + kD8OffsetI[d];
                        const int nj = j + kD8OffsetJ[d];
                        const size_t nidx = static_cast<size_t>(nj) * w + ni;
                        const float drop = filled[idx] - filled[nidx];
                        const float slope = drop / ((d & 1) ? diagonal : cell);
                        if (slope > best_slope ||
                            (slope == best_slope && static_cast<int32_t>(nidx) == receiver[idx])) {
                            best_slope = slope;
                            best = static_cast<int32_t>(nidx);
                        }
                    }
                    receiver[idx] = best;
                }
            }
        });
    }

    if (use_dinf) {
        // Tarboton D-infinity: each triangular facet contains one cardinal and
        // one adjacent diagonal neighbor. Select the steepest facet aspect and
        // apportion flow by its angle between those two receivers. Depressions
        // retain the priority-flood outlet, whose filled surface defines the
        // only valid downhill path through a flat.
        scratch.secondary_receiver.resize(cells);
        scratch.secondary_weight.resize(cells);
        std::vector<int32_t>& secondary = scratch.secondary_receiver;
        std::vector<float>& weight = scratch.secondary_weight;
        constexpr float kFacetAngle = 0.7853981633974483f;
        const float diagonal = cell * 1.4142135623730951f;
        TerrainParallelRows(h, [&](int jb, int je) {
            for (int j = jb; j < je; ++j) {
                for (int i = 0; i < w; ++i) {
                    size_t idx = static_cast<size_t>(j) * w + i;
                    secondary[idx] = kInvalidReceiver;
                    weight[idx] = 0.0f;
                    if (i == 0 || i == w - 1 || j == 0 || j == h - 1) continue;
                    float best_slope = 0.0f;
                    int32_t best_primary = kInvalidReceiver;
                    int32_t best_secondary = kInvalidReceiver;
                    float best_weight = 0.0f;
                    float c = filled[idx];
                    for (int cardinal = 0; cardinal < 8; cardinal += 2) {
                        for (int side : {-1, 1}) {
                            int diagonal_dir = (cardinal + side + 8) & 7;
                            int ci = i + kD8OffsetI[cardinal];
                            int cj = j + kD8OffsetJ[cardinal];
                            int di = i + kD8OffsetI[diagonal_dir];
                            int dj = j + kD8OffsetJ[diagonal_dir];
                            size_t cardinal_idx = static_cast<size_t>(cj) * w + ci;
                            size_t diagonal_idx = static_cast<size_t>(dj) * w + di;
                            float s1 = (c - filled[cardinal_idx]) / cell;
                            float s2 = (filled[cardinal_idx] - filled[diagonal_idx]) / cell;
                            float angle = std::atan2(s2, s1);
                            float slope;
                            if (angle < 0.0f) {
                                angle = 0.0f;
                                slope = s1;
                            } else if (angle > kFacetAngle) {
                                angle = kFacetAngle;
                                slope = (c - filled[diagonal_idx]) / diagonal;
                            } else {
                                slope = std::sqrt(s1 * s1 + s2 * s2);
                            }
                            if (slope > best_slope) {
                                best_slope = slope;
                                best_primary = static_cast<int32_t>(cardinal_idx);
                                best_secondary = static_cast<int32_t>(diagonal_idx);
                                best_weight = angle / kFacetAngle;
                            }
                        }
                    }
                    if (best_primary >= 0) {
                        receiver[idx] = best_primary;
                        secondary[idx] = best_secondary;
                        weight[idx] = best_weight;
                    }
                }
            }
        });
    }

    if (use_mfd) {
        // Multiple-flow direction spreads discharge over every downhill neighbor
        // in proportion to slope. Depression cells retain the priority-flood
        // outlet, so flow still crosses filled flats and spills deterministically.
        scratch.flow_weights.assign(cells * 8, 0.0f);
        const float diagonal = cell * 1.4142135623730951f;
        TerrainParallelRows(h, [&](int jb, int je) {
            for (int j = jb; j < je; ++j) {
                for (int i = 0; i < w; ++i) {
                    const size_t idx = static_cast<size_t>(j) * w + i;
                    if (i == 0 || i == w - 1 || j == 0 || j == h - 1) continue;
                    float total = 0.0f;
                    for (int d = 0; d < 8; ++d) {
                        const int ni = i + kD8OffsetI[d];
                        const int nj = j + kD8OffsetJ[d];
                        const size_t nidx = static_cast<size_t>(nj) * w + ni;
                        const float distance = (d & 1) ? diagonal : cell;
                        const float slope = (filled[idx] - filled[nidx]) / distance;
                        if (slope <= 0.0f) continue;
                        float weight = slope;
                        if (cfg.mfd_slope_exponent == 2.0f) weight = slope * slope;
                        else if (cfg.mfd_slope_exponent != 1.0f) {
                            weight = std::pow(slope, cfg.mfd_slope_exponent);
                        }
                        scratch.flow_weights[idx * 8 + d] = weight;
                        total += weight;
                    }
                    if (total > 0.0f) {
                        for (int d = 0; d < 8; ++d) {
                            scratch.flow_weights[idx * 8 + d] /= total;
                        }
                    } else if (receiver[idx] >= 0) {
                        for (int d = 0; d < 8; ++d) {
                            const int ni = i + kD8OffsetI[d];
                            const int nj = j + kD8OffsetJ[d];
                            if (static_cast<int32_t>(nj * w + ni) == receiver[idx]) {
                                scratch.flow_weights[idx * 8 + d] = 1.0f;
                                break;
                            }
                        }
                    }
                }
            }
        });
    }

    // Accumulation in reverse pop order (upstream first). Ocean cells do not
    // forward drainage: the land water network terminates at the coast.
    std::vector<float>& acc = data.FlowAccumulation();
    const float cell_area = cell * cell;
    for (size_t k = 0; k < cells; ++k) acc[k] = cell_area;
    for (size_t k = cells; k-- > 0;) {
        int32_t idx = order[k];
        int32_t r = receiver[idx];
        if (r < 0 || height[idx] < sea) continue;
        if (use_dinf) {
            int32_t r2 = scratch.secondary_receiver[idx];
            float w2 = scratch.secondary_weight[idx];
            acc[r] += acc[idx] * (1.0f - w2);
            if (r2 >= 0 && w2 > 0.0f) acc[r2] += acc[idx] * w2;
        } else if (use_mfd) {
            const int i = idx % w;
            const int j = idx / w;
            for (int d = 0; d < 8; ++d) {
                const float weight = scratch.flow_weights[static_cast<size_t>(idx) * 8 + d];
                if (weight <= 0.0f) continue;
                const int ni = i + kD8OffsetI[d];
                const int nj = j + kD8OffsetJ[d];
                acc[static_cast<size_t>(nj) * w + ni] += acc[idx] * weight;
            }
        } else {
            acc[r] += acc[idx];
        }
    }
}

namespace {

void TerrainAdvectField(std::vector<float>& field, TerrainScratch& scratch,
                        int w, int h, float cell, float years, int interpolation) {
    std::copy(field.begin(), field.end(), scratch.spl_snapshot.begin());
    const std::vector<float>& snapshot = scratch.spl_snapshot;
    auto cubic = [](float p0, float p1, float p2, float p3, float t) {
        return p1 + 0.5f * t * (p2 - p0 + t * (
            2.0f * p0 - 5.0f * p1 + 4.0f * p2 - p3 + t * (
            3.0f * (p1 - p2) + p3 - p0)));
    };

    // All material fields use the same backtrace. Reusing the snapshot avoids
    // allocating three additional full-domain planes during coupled advection.
    TerrainParallelRows(h, [&](int jb, int je) {
        for (int j = jb; j < je; ++j) {
            if (j == 0 || j == h - 1) continue;
            for (int i = 1; i < w - 1; ++i) {
                size_t idx = static_cast<size_t>(j) * w + i;
                float si = std::clamp(
                    i - scratch.velocity_x[idx] * years / cell, 0.0f, w - 1.0f);
                float sj = std::clamp(
                    j - scratch.velocity_z[idx] * years / cell, 0.0f, h - 1.0f);
                int i0 = static_cast<int>(si);
                int j0 = static_cast<int>(sj);
                int i1 = std::min(i0 + 1, w - 1);
                int j1 = std::min(j0 + 1, h - 1);
                float fi = si - i0;
                float fj = sj - j0;
                float v00 = snapshot[static_cast<size_t>(j0) * w + i0];
                float v10 = snapshot[static_cast<size_t>(j0) * w + i1];
                float v01 = snapshot[static_cast<size_t>(j1) * w + i0];
                float v11 = snapshot[static_cast<size_t>(j1) * w + i1];
                float value = Lerpf(Lerpf(v00, v10, fi), Lerpf(v01, v11, fi), fj);
                if (interpolation == 1) {
                    // Bounded Catmull-Rom reduces repeated bilinear diffusion.
                    // Clamping to the bilinear source footprint prevents new
                    // extrema in height, stratigraphy and material denudation.
                    auto at = [&](int ii, int jj) {
                        ii = std::clamp(ii, 0, w - 1);
                        jj = std::clamp(jj, 0, h - 1);
                        return snapshot[static_cast<size_t>(jj) * w + ii];
                    };
                    float rows[4];
                    for (int r = 0; r < 4; ++r) {
                        const int jj = j0 - 1 + r;
                        rows[r] = cubic(at(i0 - 1, jj), at(i0, jj),
                                        at(i1, jj), at(i0 + 2, jj), fi);
                    }
                    value = std::clamp(cubic(rows[0], rows[1], rows[2], rows[3], fj),
                                       std::min({v00, v10, v01, v11}),
                                       std::max({v00, v10, v01, v11}));
                }
                field[idx] = value;
            }
        }
    });
}

void TerrainAdvect(MacroTerrainData& data, TerrainScratch& scratch, float years) {
    const auto& cfg = data.GetConfig();
    const int w = data.GetWidth();
    const int h = data.GetHeight();
    MacroTerrainTrace* trace = scratch.trace;
    if (trace) {
        std::copy(data.Height().begin(), data.Height().end(),
                  trace->last_advection_before_m.begin());
    }
    // Semi-Lagrangian backtracing is stable for geological displacements spanning
    // multiple cells. Edge extension supplies the incoming material. Denudation
    // is a material exhumation coordinate here; subsequent local incision keeps
    // accumulating on the advected column.
    TerrainAdvectField(data.Height(), scratch, w, h, cfg.cell_size_m, years, cfg.advection_interpolation);
    TerrainAdvectField(scratch.stratigraphy, scratch, w, h, cfg.cell_size_m, years, cfg.advection_interpolation);
    TerrainAdvectField(data.ErosionThickness(), scratch, w, h, cfg.cell_size_m, years, cfg.advection_interpolation);
    if (trace) {
        ++trace->advection_steps;
        std::copy(data.Height().begin(), data.Height().end(),
                  trace->last_advection_after_m.begin());
        for (size_t idx = 0; idx < data.GetCellCount(); ++idx) {
            const float delta = trace->last_advection_after_m[idx] -
                                trace->last_advection_before_m[idx];
            trace->advection_net_m[idx] += delta;
            trace->advection_absolute_m[idx] += std::abs(delta);
        }
    }
}

} // namespace

void TerrainEvolveErosion(MacroTerrainData& data, TerrainScratch& scratch,
                          const MacroTerrainProgressFn& progress,
                          MacroTerrainProfile* profile) {
    const auto& cfg = data.GetConfig();
    const int w = data.GetWidth();
    const int h = data.GetHeight();
    const size_t cells = data.GetCellCount();
    const float dx = cfg.cell_size_m;
    const float dt = cfg.time_step_years;
    const float sea = cfg.sea_level_m;
    const float m_exp = cfg.spl_area_exponent;

    std::vector<float>& height = data.Height();
    std::vector<float>& denudation = data.ErosionThickness();
    std::fill(denudation.begin(), denudation.end(), 0.0f);

    const int stride = std::max(1, cfg.routing_stride);
    const int advection_stride = std::max(1, cfg.advection_stride);
    for (int iter = 0; iter < cfg.erosion_iterations; ++iter) {
        if (iter % advection_stride == 0) {
            TerrainStageTimer timer(profile ? &profile->advection_seconds : nullptr);
            float years = dt * std::min(advection_stride, cfg.erosion_iterations - iter);
            TerrainAdvect(data, scratch, years);
        }
        if (iter % stride == 0) {
            TerrainStageTimer timer(profile ? &profile->routing_seconds : nullptr);
            // Exhumation advances through the advected stratigraphic column.
            // Keep K fixed between routing updates, just like the flow field.
            TerrainUpdateLithology(data, scratch);
            TerrainRouteFlow(data, scratch);
            if (profile) ++profile->routing_calls;
        }

        // Semi-implicit SPL, parallel in linear cell order. The receiver height
        // is read from a start-of-iteration snapshot (one-iteration lag), which
        // removes the downstream-first serial dependency: every cell writes
        // only itself and reads immutable inputs. Linear traversal avoids the
        // scattered pop-order reads while preserving the same per-cell update.
        // The convex combination keeps n=1 unconditionally stable, and the fixed
        // point coincides with the fully implicit scheme.
        {
            TerrainStageTimer timer(profile ? &profile->stream_power_seconds : nullptr);
            const std::vector<int32_t>& receiver = scratch.receiver;
            const std::vector<float>& acc = data.FlowAccumulation();
            std::vector<float>& snapshot = scratch.spl_snapshot;
            std::copy(height.begin(), height.end(), snapshot.begin());
            TerrainParallelFor(static_cast<int>(cells), [&](int kb, int ke) {
                for (int k = kb; k < ke; ++k) {
                    size_t idx = static_cast<size_t>(k);
                    int32_t r = receiver[idx];
                    if (r < 0) continue;                    // boundary: fixed base level
                    if (height[idx] < sea) continue;        // submarine: no rivers
                    float receiver_h = snapshot[r];
                    if (cfg.erosion_flow_mode == 1) {
                        int32_t r2 = scratch.secondary_receiver[idx];
                        if (r2 >= 0) {
                            float w2 = scratch.secondary_weight[idx];
                            receiver_h += w2 * (snapshot[r2] - receiver_h);
                        }
                    } else if (cfg.erosion_flow_mode == 3) {
                        const int i = k % w;
                        const int j = k / w;
                        float weighted_h = 0.0f;
                        float total_weight = 0.0f;
                        for (int d = 0; d < 8; ++d) {
                            const float weight = scratch.flow_weights[idx * 8 + d];
                            if (weight <= 0.0f) continue;
                            const int ni = i + kD8OffsetI[d];
                            const int nj = j + kD8OffsetJ[d];
                            weighted_h += weight * snapshot[static_cast<size_t>(nj) * w + ni];
                            total_weight += weight;
                        }
                        if (total_weight > 0.0f) receiver_h = weighted_h / total_weight;
                    }
                    if (height[idx] <= receiver_h) continue; // lake / pit floor
                    // m = 0.5 is the common case; sqrt avoids the general pow cost.
                    float area_term = m_exp == 0.5f ? std::sqrt(acc[idx])
                                                    : std::pow(acc[idx], m_exp);
                    float alpha = dt * scratch.erodibility[idx] * area_term / dx;
                    float new_h = (height[idx] + alpha * receiver_h) / (1.0f + alpha);
                    denudation[idx] += height[idx] - new_h;
                    height[idx] = new_h;
                }
            });
        }

        // Hillslope diffusion: h += number * laplacian(h), Neumann boundary
        // (edge cells copy the neighbor => zero flux across the domain edge).
        // With hillslope_critical_slope > 0 each face's flux is amplified by
        // 1/(1-(S/S_c)^2) (Roering 1999), so steep faces shed material faster
        // and hillslopes pin near S_c; gentle faces keep linear creep.
        const float sc = cfg.hillslope_critical_slope;
        const float inv_k2 = sc > 0.0f ? 1.0f / ((dx * sc) * (dx * sc)) : 0.0f;
        const float amp_cap = 1.0f / (1.0f - 0.81f);  // S capped at 0.9*S_c
        // Spatially adaptive creep: lowlands (thick soil) smooth faster than
        // bedrock mountains (thin soil), so plains stay clean while mountains
        // keep their dissection. diffusion_plain_number=0 keeps it uniform.
        const float d_plain = cfg.diffusion_plain_number;
        const bool adaptive = d_plain > 0.0f;
        auto eff_number = [&](float c) {
            if (!adaptive) return cfg.diffusion_number;
            float t = (c - 700.0f) / 500.0f;
            t = t < 0.0f ? 0.0f : (t > 1.0f ? 1.0f : t);
            t = t * t * (3.0f - 2.0f * t);
            return d_plain + (cfg.diffusion_number - d_plain) * t;
        };
        {
            TerrainStageTimer timer(profile ? &profile->diffusion_seconds : nullptr);
            for (int s = 0; s < cfg.diffusion_substeps; ++s) {
                std::vector<float>& out = scratch.diffused;
            if (sc > 0.0f) {
                TerrainParallelRows(h, [&](int jb, int je) {
                    for (int j = jb; j < je; ++j) {
                        for (int i = 0; i < w; ++i) {
                            size_t idx = static_cast<size_t>(j) * w + i;
                            float c = height[idx];
                            float l = i > 0 ? height[idx - 1] : c;
                            float r = i + 1 < w ? height[idx + 1] : c;
                            float u = j > 0 ? height[idx - w] : c;
                            float d = j + 1 < h ? height[idx + w] : c;
                            float sum = 0.0f;
                            const float dh[4] = {l - c, r - c, u - c, d - c};
                            for (int f = 0; f < 4; ++f) {
                                float ratio = dh[f] * dh[f] * inv_k2;
                                float amp = ratio < 0.81f ? 1.0f / (1.0f - ratio)
                                                          : amp_cap;
                                sum += amp * dh[f];
                            }
                            out[idx] = c + eff_number(c) * sum;
                        }
                    }
                });
            } else {
                TerrainParallelRows(h, [&](int jb, int je) {
                    for (int j = jb; j < je; ++j) {
                        for (int i = 0; i < w; ++i) {
                            size_t idx = static_cast<size_t>(j) * w + i;
                            float c = height[idx];
                            float l = i > 0 ? height[idx - 1] : c;
                            float r = i + 1 < w ? height[idx + 1] : c;
                            float u = j > 0 ? height[idx - w] : c;
                            float d = j + 1 < h ? height[idx + w] : c;
                            out[idx] = c + eff_number(c) * (l + r + u + d - 4.0f * c);
                        }
                    }
                });
            }
            height.swap(out);
            }
        }

        // Uplift. Boundary cells stay fixed as the erosion base level. Do not clip
        // transient peaks here: their slopes must remain available to erosion.
        // Generate applies the voxel-height limit after the final evolution step.
        {
            TerrainStageTimer timer(profile ? &profile->uplift_seconds : nullptr);
            TerrainParallelRows(h, [&](int jb, int je) {
                for (int j = jb; j < je; ++j) {
                    bool boundary_row = (j == 0 || j == h - 1);
                    for (int i = 0; i < w; ++i) {
                        if (boundary_row || i == 0 || i == w - 1) continue;
                        size_t idx = static_cast<size_t>(j) * w + i;
                        height[idx] += scratch.uplift[idx] * dt;
                    }
                }
            });
        }

        if (progress && (iter % 10 == 0 || iter + 1 == cfg.erosion_iterations)) {
            progress(0.10f + 0.60f * static_cast<float>(iter + 1) / cfg.erosion_iterations,
                     "erosion");
        }
    }
    // Include incision since the last routing update in the final outcrop map.
    TerrainUpdateLithology(data, scratch);
}

MACROMC_WORLDGEN_NAMESPACE_END