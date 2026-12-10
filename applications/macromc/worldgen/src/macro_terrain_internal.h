/*
 * Created: 2026/11/10
 * Author:  hineven
 * See LICENSE for licensing.
 */

// =============================================================================
// macro_terrain_internal.h — Stage interfaces shared by the pipeline TUs.
// Not part of the public API; only macro_terrain*.cpp include this.
// =============================================================================

#ifndef MACROMC_WORLDGEN_MACRO_TERRAIN_INTERNAL_H
#define MACROMC_WORLDGEN_MACRO_TERRAIN_INTERNAL_H

#include "worldgen/macro_terrain.h"
#include "core/task.h"
#include <chrono>
#include <utility>

MACROMC_WORLDGEN_NAMESPACE_BEGIN

// Accumulates one scope into an optional profile field. The steady clock keeps
// measurements independent of system time adjustments.
class TerrainStageTimer {
public:
    explicit TerrainStageTimer(double* output)
        : output_(output), start_(std::chrono::steady_clock::now()) {}
    ~TerrainStageTimer() {
        if (output_) {
            *output_ += std::chrono::duration<double>(
                std::chrono::steady_clock::now() - start_).count();
        }
    }

private:
    double* output_;
    std::chrono::steady_clock::time_point start_;
};

// Row-parallel pass with serial fallback when the TaskGraph is not up (offline
// tools may generate before initializing it). `fn(row_begin, row_end)` processes
// a half-open row range; rows are independent in every pass that uses this.
template <typename F>
inline void TerrainParallelFor(int count, F&& fn) {
    if (mi::TaskGraph::IsInitialized() && count > 1) {
        auto tasks = mi::TaskGraph::Get().ForEachBlockedRange(0, count, fn);
        mi::TaskGraph::Get().WaitForTasks(tasks);
    } else {
        fn(0, count);
    }
}

template <typename F>
inline void TerrainParallelRows(int row_count, F&& fn) {
    TerrainParallelFor(row_count, std::forward<F>(fn));
}

// Scratch buffers for the erosion loop and final hydrology. Allocated once per
// generation, reused across iterations.
struct TerrainScratch {
    std::vector<float> filled;        // depression-filled elevation (m)
    std::vector<int32_t> receiver;    // D8 receiver cell index, -1 = domain edge
    std::vector<int32_t> pop_order;   // priority-flood pop order (downstream first)
    std::vector<float> erodibility;   // K field (spl_k_base * lithology factor)
    std::vector<float> uplift;        // U field (m/yr)
    std::vector<float> velocity_x;    // horizontal tectonic velocity (m/yr)
    std::vector<float> velocity_z;
    std::vector<float> diffused;      // diffusion double buffer
    // Continuous stratigraphic coordinate at the initial surface, in layer
    // units. Tectonic advection carries it with the rock; cumulative denudation
    // selects the currently exposed unit. Generation-only, never serialized.
    std::vector<float> stratigraphy;
    std::vector<float> routing_jitter; // priority-flood key noise (m), see config
    bool routing_jitter_ready = false;
    // Optional D-infinity second receiver and its fraction; primary carries
    // the complement. Allocated only by the experimental erosion routing mode.
    std::vector<int32_t> secondary_receiver;
    std::vector<float> secondary_weight;
    // Eight slope-weighted fractions per cell for the experimental MFD router.
    std::vector<float> flow_weights;
    std::vector<float> spl_snapshot;  // start-of-iteration height for parallel SPL
    MacroTerrainTrace* trace = nullptr; // optional generation-only diagnostics

    void Resize(size_t cells) {
        filled.resize(cells);
        receiver.resize(cells);
        pop_order.resize(cells);
        erodibility.resize(cells);
        uplift.resize(cells);
        velocity_x.resize(cells);
        velocity_z.resize(cells);
        diffused.resize(cells);
        stratigraphy.resize(cells);
        routing_jitter.resize(cells);
        routing_jitter_ready = false;
        spl_snapshot.resize(cells);
    }
};

// D8 neighbor offsets in direction order 0..7 = E, NE, N, NW, W, SW, S, SE.
// "North" is -z here (grid row j grows toward +z/south); directions are only
// used for channel axis orientation, so the naming is conventional.
inline constexpr int kD8OffsetI[8] = {1, 1, 0, -1, -1, -1, 0, 1};
inline constexpr int kD8OffsetJ[8] = {0, -1, -1, -1, 0, 1, 1, 1};

// M0: synthesis fields (height, uplift, velocity, stratigraphy).
void TerrainSynthesize(MacroTerrainData& data, TerrainScratch& scratch);

// Resolve the exposed rock unit from advected stratigraphy and denudation.
// Updates both the serialized lithology map and the SPL erodibility field.
void TerrainUpdateLithology(MacroTerrainData& data, TerrainScratch& scratch);

// M1: erosion evolution loop.
void TerrainEvolveErosion(MacroTerrainData& data, TerrainScratch& scratch,
                          const MacroTerrainProgressFn& progress,
                          MacroTerrainProfile* profile);

// Priority-flood (bucket queue, 1cm quantization) + D8 + accumulation.
// Fills scratch.filled / receiver / pop_order; writes data.FlowAccumulation()
// in m^2. Returns the number of popped cells (== cell count).
// jitter_priority adds the routing jitter to the bucket key (erosion loop, to
// break grid-direction tie-breaks); the final hydrology pass uses the exact
// key so filled levels are true spill elevations.
void TerrainRouteFlow(MacroTerrainData& data, TerrainScratch& scratch,
                      bool jitter_priority = true, bool force_d8 = false);

// Align surviving lake surfaces and their flooded basins to the 64 m LFC grid.
// Landform and water assignment, including ocean connectivity and pond draining,
// must already be final. Rivers in a shifted basin follow their modified DEM.
void TerrainAlignLakeBasins(MacroTerrainData& data, std::vector<float>& filled);

// M2: final water bodies, landform, geology and climate maps.
void TerrainDeriveMaps(MacroTerrainData& data, TerrainScratch& scratch,
                       const MacroTerrainProgressFn& progress,
                       MacroTerrainProfile* profile);

MACROMC_WORLDGEN_NAMESPACE_END

#endif // MACROMC_WORLDGEN_MACRO_TERRAIN_INTERNAL_H