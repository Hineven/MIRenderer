/*
 * Created: 2026/11/27
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_UI_TERRAIN_MAP_H
#define MACROMC_UI_TERRAIN_MAP_H

// Private to the ui module: a top-down image of the macro terrain. Pure CPU
// code over MacroTerrainData, no ImGui.

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "ui/image.h"
#include "worldgen/macro_terrain.h"

namespace macromc::ui {

class TerrainMap {
public:
    enum class Layer : uint8_t {
        kRelief,        // shaded elevation with water and rivers
        kSurface,       // the surface material the voxel layer chooses
        kLandform,
        kLithology,
        kElevation,
        kSlope,
        kWater,         // water depth
        kFlow,          // upstream drainage area
        kTemperature,
        kPrecipitation,
        kVegetation,
        kSoil,          // regolith thickness
        kDenudation,    // cumulative erosion thickness
        kCount,
    };
    static constexpr int kLayerCount = static_cast<int>(Layer::kCount);
    static const char* LayerName(Layer layer);
    // The layers by the names `mc map layer` takes, lower case.
    static std::span<const char* const> LayerNames();
    static std::optional<Layer> ParseLayer(std::string_view name);

    // Everything the readout of the map shows at one world position.
    struct Sample {
        // Inside the terrain domain; outside, the values extend the edge.
        bool inside = false;
        // Grid coordinates of the full-resolution cells, cell centers at
        // whole numbers.
        float grid_i = 0.0f;
        float grid_j = 0.0f;
        float height_m = 0.0f;
        float water_level_m = 0.0f;
        float water_depth_m = 0.0f;
        float slope_tan = 0.0f;
        float flow_area_m2 = 0.0f;
        float soil_depth_m = 0.0f;
        float temperature_c = 0.0f;
        float precipitation_mm = 0.0f;
        float vegetation = 0.0f;
        float denudation_m = 0.0f;
        Landform landform = Landform::kOcean;
        Lithology lithology = Lithology::kShale;
        SurfaceMaterial surface = SurfaceMaterial::kGrass;
    };

    // One line of the readout of a sample.
    struct SampleValue {
        const char* label = "";
        std::string value;
        const char* tooltip = "";
    };
    // The values of `sample`, formatted, in the order of the readout.
    static std::vector<SampleValue> SampleValues(const Sample& sample);

    // Starts building the reduced copies of the planes on a worker thread.
    explicit TerrainMap(std::shared_ptr<const MacroTerrainData> terrain);
    ~TerrainMap();
    TerrainMap(const TerrainMap&) = delete;
    TerrainMap& operator=(const TerrainMap&) = delete;

    // True once the reduced copies are ready. Until then the map reads the
    // full-resolution planes only, which shimmers when zoomed out.
    bool IsReady() const { return ready_.load(std::memory_order_acquire); }

    // Draws `layer` over the view into the image. The view spans `width_m`
    // meters of world x across the width of the image; its height follows
    // the aspect ratio of the image. North, which is -z, is up. The caller
    // publishes the image.
    void Render(UiImage& image, Layer layer, double center_x, double center_z, double width_m);

    Sample SampleAt(double world_x, double world_z) const;
    // The same for any macro terrain. Reads its planes only, so it runs on
    // any thread.
    static Sample SampleTerrain(const MacroTerrainData& terrain, double world_x, double world_z);

    // Elevation range and largest denudation of the terrain, for the ramps.
    // Valid once IsReady().
    float MinHeight() const { return min_height_; }
    float MaxHeight() const { return max_height_; }
    float MaxDenudation() const { return max_denudation_; }

    // The legend of a layer. The continuous layers have a ramp from a low to
    // a high value: `RampColor` returns its `index`th of `count` colors and
    // `RangeText` the two ends. The categorical layers are listed by
    // `EntryName` and `EntryColor`, `EntryCount` entries.
    static bool HasRamp(Layer layer);
    uint32_t RampColor(Layer layer, int index, int count) const;
    void RangeText(Layer layer, std::string& low, std::string& high) const;
    static int EntryCount(Layer layer);
    static const char* EntryName(Layer layer, int index);
    static uint32_t EntryColor(Layer layer, int index);

private:
    // Reduced copies of a plane. Level 0 is the plane itself, in full
    // resolution cells. Level 2 holds 4x4 cells of it, level 3 holds 2x2
    // cells of level 2.
    struct Pyramid {
        std::vector<float> level2;
        std::vector<float> level3;
        int width2 = 0;
        int height2 = 0;
        int width3 = 0;
        int height3 = 0;
    };

    void Build();
    // The plane of a pyramid at one level, bilinear.
    float AtLevel(const Pyramid& pyramid, const std::vector<float>& plane, int level,
                  float grid_i, float grid_j) const;
    // The height at `grid_i`, `grid_j`, blended between the two levels that
    // match the current scale.
    float HeightAt(float grid_i, float grid_j) const;
    // The color of one pixel. `slope_tan` and the two gradients describe the
    // height field at the scale of the view.
    uint32_t ColorAt(Layer layer, float grid_i, float grid_j, float height, float slope_tan,
                     float dzdx, float dzdz) const;

    std::shared_ptr<const MacroTerrainData> terrain_;
    std::thread builder_;
    std::atomic<bool> ready_ {false};
    Pyramid height_;
    Pyramid water_;
    Pyramid flow_;  // log10(1 + drainage area)
    float min_height_ = 0.0f;
    float max_height_ = 1.0f;
    float max_denudation_ = 1.0f;

    // Scale of the view being rendered: the two levels blended and how.
    int level_a_ = 0;
    int level_b_ = 2;
    float level_blend_ = 0.0f;
    float sea_level_ = 500.0f;
    float river_threshold_m2_ = 0.0f;
    // Row caches of the height field, one extra column for the slope.
    std::vector<float> row_a_;
    std::vector<float> row_b_;
};

} // namespace macromc::ui

#endif // MACROMC_UI_TERRAIN_MAP_H
