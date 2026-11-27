/*
 * Created: 2026/11/27
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "terrain_map.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <format>

#include "worldgen/macro_terrain_worldgen.h"

namespace macromc::ui {

namespace {

// Full-resolution cells that make one cell of level 2, and level-2 cells that
// make one cell of level 3.
constexpr int kLevel2Stride = 4;
constexpr int kLevel3Stride = 2;
// Offset of the center of a coarse cell, in cells of the level below it.
constexpr float kLevel2Center = static_cast<float>(kLevel2Stride - 1) * 0.5f;
constexpr float kLevel3Center = static_cast<float>(kLevel3Stride - 1) * 0.5f;

// Channel initiation area is a threshold; the map fades rivers in over a
// factor of this many decades of drainage area above it.
constexpr float kRiverFadeDecades = 1.2f;

uint32_t Rgba(int red, int green, int blue) {
    return PackRgba(std::clamp(red, 0, 255), std::clamp(green, 0, 255), std::clamp(blue, 0, 255));
}

uint32_t Mix(uint32_t a, uint32_t b, float t) {
    const float inverse = 1.0f - t;
    const int red = static_cast<int>((a & 0xff) * inverse + (b & 0xff) * t);
    const int green = static_cast<int>(((a >> 8) & 0xff) * inverse + ((b >> 8) & 0xff) * t);
    const int blue = static_cast<int>(((a >> 16) & 0xff) * inverse + ((b >> 16) & 0xff) * t);
    return PackRgba(red, green, blue);
}

// Multiplies the color channels by `factor`.
uint32_t Scale(uint32_t color, float factor) {
    return PackRgba(static_cast<int>((color & 0xff) * factor),
                    static_cast<int>(((color >> 8) & 0xff) * factor),
                    static_cast<int>(((color >> 16) & 0xff) * factor));
}

// Interpolates a list of color stops, `t` in [0, 1].
uint32_t Ramp(const uint32_t* stops, int count, float t) {
    const float position = std::clamp(t, 0.0f, 1.0f) * static_cast<float>(count - 1);
    const int index = std::min<int>(static_cast<int>(position), count - 2);
    return Mix(stops[index], stops[index + 1], position - static_cast<float>(index));
}

float Bilinear(const std::vector<float>& plane, int width, int height, float x, float y) {
    x = std::clamp(x, 0.0f, static_cast<float>(width - 1));
    y = std::clamp(y, 0.0f, static_cast<float>(height - 1));
    const int x0 = static_cast<int>(x);
    const int y0 = static_cast<int>(y);
    const int x1 = std::min(x0 + 1, width - 1);
    const int y1 = std::min(y0 + 1, height - 1);
    const float fx = x - static_cast<float>(x0);
    const float fy = y - static_cast<float>(y0);
    const float top = plane[static_cast<size_t>(y0) * width + x0] +
        (plane[static_cast<size_t>(y0) * width + x1] - plane[static_cast<size_t>(y0) * width + x0]) * fx;
    const float bottom = plane[static_cast<size_t>(y1) * width + x0] +
        (plane[static_cast<size_t>(y1) * width + x1] - plane[static_cast<size_t>(y1) * width + x0]) * fx;
    return top + (bottom - top) * fy;
}

// The box averages of a plane, `stride` cells of the source to a cell. With
// `logarithmic`, each cell holds the mean of log10(1 + value) instead.
std::vector<float> BoxAverage(const std::vector<float>& source, int width, int height, int stride,
                              bool logarithmic, int& out_width, int& out_height) {
    out_width = std::max(width / stride, 1);
    out_height = std::max(height / stride, 1);
    std::vector<float> out(static_cast<size_t>(out_width) * out_height);
    const float count = static_cast<float>(stride * stride);
    for (int j = 0; j < out_height; ++j) {
        for (int i = 0; i < out_width; ++i) {
            float sum = 0.0f;
            for (int v = 0; v < stride; ++v) {
                const int source_y = j * stride + v;
                for (int u = 0; u < stride; ++u) {
                    const float value = source[static_cast<size_t>(source_y) * width + i * stride + u];
                    sum += logarithmic ? std::log10(1.0f + std::max(value, 0.0f)) : value;
                }
            }
            out[static_cast<size_t>(j) * out_width + i] = sum / count;
        }
    }
    return out;
}

// Colors. Land and water forms follow the enums of macro_terrain.h.
const uint32_t kLandformColors[static_cast<int>(Landform::kCount)] = {
    Rgba(28, 58, 112), Rgba(54, 110, 166), Rgba(80, 152, 198), Rgba(222, 208, 160),
    Rgba(124, 172, 92), Rgba(152, 164, 84), Rgba(152, 124, 92), Rgba(164, 122, 112),
    Rgba(186, 144, 114),
};
const uint32_t kLithologyColors[static_cast<int>(Lithology::kCount)] = {
    Rgba(92, 96, 106), Rgba(202, 172, 122), Rgba(204, 204, 192), Rgba(174, 144, 134),
    Rgba(72, 72, 82), Rgba(142, 122, 152),
};
const uint32_t kSurfaceColors[static_cast<int>(SurfaceMaterial::kCount)] = {
    Rgba(98, 160, 72), Rgba(136, 98, 62), Rgba(220, 205, 158), Rgba(130, 130, 132),
    Rgba(240, 244, 248),
};
const uint32_t kElevationStops[] = {
    Rgba(68, 1, 84), Rgba(59, 82, 139), Rgba(33, 145, 140), Rgba(94, 201, 98), Rgba(253, 231, 37),
};
const uint32_t kSlopeStops[] = {Rgba(236, 244, 230), Rgba(253, 174, 97), Rgba(215, 48, 39),
                                Rgba(110, 8, 28)};
const uint32_t kWaterStops[] = {Rgba(120, 180, 220), Rgba(40, 90, 160), Rgba(10, 26, 66)};
const uint32_t kFlowStops[] = {Rgba(20, 20, 26), Rgba(0, 120, 160), Rgba(176, 242, 250)};
const uint32_t kTemperatureStops[] = {
    Rgba(40, 60, 160), Rgba(150, 172, 222), Rgba(240, 240, 230), Rgba(250, 210, 90),
    Rgba(220, 70, 40),
};
const uint32_t kPrecipitationStops[] = {
    Rgba(190, 150, 90), Rgba(232, 232, 164), Rgba(90, 170, 110), Rgba(30, 90, 160),
};
const uint32_t kVegetationStops[] = {
    Rgba(226, 200, 150), Rgba(140, 180, 90), Rgba(40, 110, 50), Rgba(20, 70, 35),
};
const uint32_t kSoilStops[] = {Rgba(190, 190, 190), Rgba(172, 142, 100), Rgba(110, 75, 45)};
const uint32_t kDenudationStops[] = {Rgba(26, 26, 32), Rgba(182, 92, 42), Rgba(250, 222, 124)};
// Land by elevation, from just above the sea to the highest peaks.
const uint32_t kLandStops[] = {
    Rgba(86, 146, 78), Rgba(124, 160, 82), Rgba(168, 156, 96), Rgba(150, 126, 106),
    Rgba(208, 208, 210),
};
const uint32_t kWaterShallow = Rgba(62, 124, 170);
const uint32_t kWaterDeep = Rgba(12, 30, 72);
const uint32_t kRiver = Rgba(58, 128, 190);
const uint32_t kDryLand = Rgba(34, 34, 38);

// Direction to the light of the shaded relief: from the upper left, so that
// slopes that face north-west are lit.
constexpr float kLightX = -0.6f;
constexpr float kLightY = 0.75f;
constexpr float kLightZ = -0.6f;
const float kLightLength = std::sqrt(kLightX * kLightX + kLightY * kLightY + kLightZ * kLightZ);

// 0 for a slope that faces away from the light, 1 for one that faces it.
float Hillshade(float dzdx, float dzdz) {
    // The normal of the height field is (-dzdx, 1, -dzdz).
    const float dot = -dzdx * kLightX + kLightY - dzdz * kLightZ;
    const float length = std::sqrt(dzdx * dzdx + 1.0f + dzdz * dzdz);
    return std::max(dot / (length * kLightLength), 0.0f);
}

// The color stops of a continuous layer, null for the others.
const uint32_t* StopsOf(TerrainMap::Layer layer, int& count) {
    switch (layer) {
    case TerrainMap::Layer::kElevation: count = 5; return kElevationStops;
    case TerrainMap::Layer::kSlope: count = 4; return kSlopeStops;
    case TerrainMap::Layer::kWater: count = 3; return kWaterStops;
    case TerrainMap::Layer::kFlow: count = 3; return kFlowStops;
    case TerrainMap::Layer::kTemperature: count = 5; return kTemperatureStops;
    case TerrainMap::Layer::kPrecipitation: count = 4; return kPrecipitationStops;
    case TerrainMap::Layer::kVegetation: count = 4; return kVegetationStops;
    case TerrainMap::Layer::kSoil: count = 3; return kSoilStops;
    case TerrainMap::Layer::kDenudation: count = 3; return kDenudationStops;
    default: count = 0; return nullptr;
    }
}

} // namespace

std::span<const char* const> TerrainMap::LayerNames() {
    static constexpr const char* kNames[] = {
        "relief", "surface", "landform", "lithology", "elevation", "slope", "water",
        "drainage", "temperature", "precipitation", "vegetation", "soil", "denudation",
    };
    static_assert(std::size(kNames) == static_cast<size_t>(kLayerCount));
    return kNames;
}

// Stays in the build with the UI off, as the commands complete the layers.
std::span<const char* const> TerrainMapLayerNames() {
    return TerrainMap::LayerNames();
}

const char* TerrainMap::LayerName(Layer layer) {
    static constexpr const char* kLabels[] = {
        "Relief", "Surface material", "Landform", "Lithology", "Elevation", "Slope",
        "Water depth", "Drainage area", "Temperature", "Precipitation", "Vegetation",
        "Soil depth", "Denudation",
    };
    static_assert(std::size(kLabels) == static_cast<size_t>(kLayerCount));
    const int index = static_cast<int>(layer);
    return index >= 0 && index < kLayerCount ? kLabels[index] : "";
}

std::optional<TerrainMap::Layer> TerrainMap::ParseLayer(std::string_view name) {
    const auto iequal = [](char a, char b) {
        return std::tolower(static_cast<unsigned char>(a)) ==
               std::tolower(static_cast<unsigned char>(b));
    };
    const auto names = LayerNames();
    for (size_t i = 0; i < names.size(); ++i) {
        const std::string_view key = names[i];
        if (key.size() == name.size() &&
            std::equal(key.begin(), key.end(), name.begin(), iequal)) {
            return static_cast<Layer>(i);
        }
    }
    return std::nullopt;
}

std::vector<TerrainMap::SampleValue> TerrainMap::SampleValues(const Sample& sample) {
    const int surface = static_cast<int>(sample.surface);
    return {
        {"elevation", std::format("{:.1f} m", sample.height_m),
         "Elevation of the height field, interpolated between the cell centers."},
        {"water", sample.water_depth_m > 0.0f
                      ? std::format("surface {:.1f} m, {:.1f} m deep", sample.water_level_m,
                                    sample.water_depth_m)
                      : std::string("none"),
         "Surface of the ocean, a lake or a river above the ground. None on dry land."},
        {"slope", std::format("{:.1f} deg", std::atan(sample.slope_tan) * 57.29578f),
         "Slope of the cell, from its neighbors one cell apart."},
        {"landform", LandformName(sample.landform), "Relief class of the cell."},
        {"lithology", LithologyName(sample.lithology), "Surface bedrock of the cell."},
        {"surface", EntryName(Layer::kSurface, surface),
         "The material the voxel layer puts on top of the column. The meso layer\n"
         "decides it from slope, climate, landform and elevation."},
        {"soil", std::format("{:.2f} m", sample.soil_depth_m), "Regolith thickness."},
        {"temperature", std::format("{:.1f} C", sample.temperature_c),
         "Annual mean 2 m temperature."},
        {"precipitation", std::format("{:.0f} mm", sample.precipitation_mm),
         "Annual precipitation."},
        {"vegetation", std::format("{:.2f}", sample.vegetation),
         "Vegetation cover fraction."},
        {"drainage", std::format("{:.3g} m2", sample.flow_area_m2),
         "Upstream drainage area of the cell. Rivers start at the channel threshold."},
        {"denudation", std::format("{:.1f} m", sample.denudation_m),
         "Cumulative erosion of the column."},
    };
}

TerrainMap::TerrainMap(std::shared_ptr<const MacroTerrainData> terrain)
    : terrain_(std::move(terrain)) {
    if (terrain_) builder_ = std::thread([this] { Build(); });
}

TerrainMap::~TerrainMap() {
    if (builder_.joinable()) builder_.join();
}

void TerrainMap::Build() {
    const int width = terrain_->GetWidth();
    const int height = terrain_->GetHeight();
    const std::vector<float>& height_plane = terrain_->Height();
    const std::vector<float>& water_plane = terrain_->WaterLevel();

    height_.level2 = BoxAverage(height_plane, width, height, kLevel2Stride, false,
                                height_.width2, height_.height2);
    height_.level3 = BoxAverage(height_.level2, height_.width2, height_.height2, kLevel3Stride,
                                false, height_.width3, height_.height3);
    water_.level2 = BoxAverage(water_plane, width, height, kLevel2Stride, false,
                               water_.width2, water_.height2);
    water_.level3 = BoxAverage(water_.level2, water_.width2, water_.height2, kLevel3Stride,
                               false, water_.width3, water_.height3);
    flow_.level2 = BoxAverage(terrain_->FlowAccumulation(), width, height, kLevel2Stride, true,
                              flow_.width2, flow_.height2);
    flow_.level3 = BoxAverage(flow_.level2, flow_.width2, flow_.height2, kLevel3Stride, false,
                              flow_.width3, flow_.height3);

    min_height_ = height_plane.front();
    max_height_ = height_plane.front();
    for (const float value : height_plane) {
        min_height_ = std::min(min_height_, value);
        max_height_ = std::max(max_height_, value);
    }
    max_denudation_ = 1.0f;
    for (const float value : terrain_->ErosionThickness()) {
        max_denudation_ = std::max(max_denudation_, value);
    }
    ready_.store(true, std::memory_order_release);
}

float TerrainMap::AtLevel(const Pyramid& pyramid, const std::vector<float>& plane, int level,
                          float grid_i, float grid_j) const {
    if (level == 0) {
        return Bilinear(plane, terrain_->GetWidth(), terrain_->GetHeight(), grid_i, grid_j);
    }
    const float x = (grid_i - kLevel2Center) / static_cast<float>(kLevel2Stride);
    const float y = (grid_j - kLevel2Center) / static_cast<float>(kLevel2Stride);
    if (level == 2) {
        return Bilinear(pyramid.level2, pyramid.width2, pyramid.height2, x, y);
    }
    return Bilinear(pyramid.level3, pyramid.width3, pyramid.height3,
                    (x - kLevel3Center) / static_cast<float>(kLevel3Stride),
                    (y - kLevel3Center) / static_cast<float>(kLevel3Stride));
}

float TerrainMap::HeightAt(float grid_i, float grid_j) const {
    const float a = AtLevel(height_, terrain_->Height(), level_a_, grid_i, grid_j);
    if (level_blend_ <= 0.0f) return a;
    const float b = AtLevel(height_, terrain_->Height(), level_b_, grid_i, grid_j);
    return a + (b - a) * level_blend_;
}

uint32_t TerrainMap::ColorAt(Layer layer, float grid_i, float grid_j, float height,
                             float slope_tan, float dzdx, float dzdz) const {
    const int width = terrain_->GetWidth();
    const int height_count = terrain_->GetHeight();
    // The categorical planes are read from the nearest full-resolution cell.
    const int i = std::clamp(static_cast<int>(std::lround(grid_i)), 0, width - 1);
    const int j = std::clamp(static_cast<int>(std::lround(grid_j)), 0, height_count - 1);
    const size_t cell = static_cast<size_t>(j) * width + i;

    switch (layer) {
    case Layer::kLandform: return kLandformColors[terrain_->LandformMap()[cell]];
    case Layer::kLithology: return kLithologyColors[terrain_->LithologyMap()[cell]];
    case Layer::kTemperature:
        return Ramp(kTemperatureStops, 5, (terrain_->Temperature()[cell] + 25.0f) / 60.0f);
    case Layer::kPrecipitation:
        return Ramp(kPrecipitationStops, 4, terrain_->Precipitation()[cell] / 3000.0f);
    case Layer::kVegetation:
        return Ramp(kVegetationStops, 4, terrain_->Vegetation()[cell]);
    case Layer::kSoil:
        return Ramp(kSoilStops, 3, terrain_->SoilDepth()[cell] / 6.0f);
    case Layer::kDenudation:
        return Ramp(kDenudationStops, 3,
                    terrain_->ErosionThickness()[cell] / std::max(max_denudation_, 0.01f));
    case Layer::kElevation: {
        const float span = std::max(max_height_ - min_height_, 0.01f);
        return Ramp(kElevationStops, 5, (height - min_height_) / span);
    }
    case Layer::kSlope:
        return Ramp(kSlopeStops, 4, std::atan(slope_tan) * 57.29578f / 60.0f);
    default:
        break;
    }

    // The layers that need the water surface or the drainage network.
    const auto water_at = [&](int level) {
        return AtLevel(water_, terrain_->WaterLevel(), level, grid_i, grid_j);
    };
    const float water = level_blend_ <= 0.0f
        ? water_at(level_a_)
        : water_at(level_a_) + (water_at(level_b_) - water_at(level_a_)) * level_blend_;
    const bool flooded = water > height + 0.01f;
    switch (layer) {
    case Layer::kWater:
        if (!flooded) return kDryLand;
        return Ramp(kWaterStops, 3, (water - height) / 300.0f);
    case Layer::kFlow: {
        const auto flow_at = [&](int level) {
            return AtLevel(flow_, terrain_->FlowAccumulation(), level, grid_i, grid_j);
        };
        const float log_flow = level_blend_ <= 0.0f
            ? flow_at(level_a_)
            : flow_at(level_a_) + (flow_at(level_b_) - flow_at(level_a_)) * level_blend_;
        uint32_t color = Ramp(kFlowStops, 3, std::max(log_flow, 0.0f) / 9.5f);
        if (flooded) color = Mix(color, kWaterShallow, 0.6f);
        return color;
    }
    default:
        break;
    }

    // Relief and surface material: what the voxel layer puts on top, shaded
    // by the slope at the scale of the view.
    const float temperature = terrain_->Temperature()[cell];
    const float precipitation = terrain_->Precipitation()[cell];
    const Landform landform = static_cast<Landform>(terrain_->LandformMap()[cell]);
    const float light = Hillshade(dzdx, dzdz);
    uint32_t color = 0;
    if (flooded) {
        color = Mix(kWaterShallow, kWaterDeep, std::clamp((water - height) / 400.0f, 0.0f, 1.0f));
        if (layer == Layer::kRelief) color = Scale(color, 0.85f + 0.3f * light);
    } else {
        const SurfaceMaterial surface = MacroTerrainWorldgen::ChooseSurfaceMaterial(
            slope_tan, temperature, precipitation, landform, height, sea_level_);
        if (layer == Layer::kSurface) {
            color = kSurfaceColors[static_cast<int>(surface)];
            color = Scale(color, 0.8f + 0.35f * light);
        } else {
            color = surface == SurfaceMaterial::kGrass || surface == SurfaceMaterial::kDirt
                ? Ramp(kLandStops, 5, (height - sea_level_) / 2400.0f)
                : kSurfaceColors[static_cast<int>(surface)];
            color = Scale(color, 0.6f + 0.65f * light);
            // Rivers: cells whose drainage area passes the channel threshold.
            const auto flow_at = [&](int level) {
                return AtLevel(flow_, terrain_->FlowAccumulation(), level, grid_i, grid_j);
            };
            const float log_flow = level_blend_ <= 0.0f
                ? flow_at(level_a_)
                : flow_at(level_a_) + (flow_at(level_b_) - flow_at(level_a_)) * level_blend_;
            const float threshold = std::log10(1.0f + river_threshold_m2_);
            const float river = std::clamp((log_flow - threshold) / kRiverFadeDecades, 0.0f, 1.0f);
            if (river > 0.0f) color = Mix(color, kRiver, 0.65f * river);
        }
    }
    return color;
}

void TerrainMap::Render(UiImage& image, Layer layer, double center_x, double center_z,
                        double width_m) {
    const int width = image.GetWidth();
    const int height = image.GetHeight();
    if (!terrain_ || width <= 0 || height <= 0 || !(width_m > 0.0)) return;
    const MacroTerrainConfig& config = terrain_->GetConfig();
    const int grid_width = terrain_->GetWidth();
    const int grid_height = terrain_->GetHeight();
    uint32_t* pixels = image.Pixels();

    // The world rectangle of the view: `width_m` across, the height from the
    // aspect ratio of the image.
    const double meters_per_px = width_m / static_cast<double>(width);
    const double view_height_m = meters_per_px * height;
    const double left = center_x - width_m * 0.5;
    const double top = center_z - view_height_m * 0.5;
    const float cell_origin_x = config.domain_center_x_m - config.domain_extent_m * 0.5f;
    const float cell_origin_z = config.domain_center_z_m - config.domain_extent_m * 0.5f;
    const float inverse_cell = 1.0f / config.cell_size_m;

    // Full-resolution cells per pixel pick the levels to blend.
    const double cells_per_px = meters_per_px / config.cell_size_m;
    // The reduced copies are not blended in before they are ready.
    const float level = ready_.load(std::memory_order_acquire)
        ? static_cast<float>(std::clamp(std::log2(std::max(cells_per_px, 1.0)), 0.0, 3.0))
        : 0.0f;
    level_a_ = level <= 2.0f ? 0 : 2;
    level_b_ = level <= 2.0f ? 2 : 3;
    level_blend_ = level <= 2.0f ? static_cast<float>(level) * 0.5f : static_cast<float>(level) - 2.0f;
    sea_level_ = config.sea_level_m;
    river_threshold_m2_ = config.river_threshold_area_m2;

    // Grid coordinates of a world position, cell centers at whole numbers.
    const auto grid_i_of = [&](double world_x) {
        return (static_cast<float>(world_x) - cell_origin_x) * inverse_cell - 0.5f;
    };
    const auto grid_j_of = [&](double world_z) {
        return (static_cast<float>(world_z) - cell_origin_z) * inverse_cell - 0.5f;
    };
    // One row of the height field, with one extra column for the slope.
    const auto fill_row = [&](int py, std::vector<float>& row) {
        row.resize(static_cast<size_t>(width) + 1);
        const float grid_j = grid_j_of(top + (py + 0.5) * meters_per_px);
        for (int px = 0; px <= width; ++px) {
            row[static_cast<size_t>(px)] =
                HeightAt(grid_i_of(left + (px + 0.5) * meters_per_px), grid_j);
        }
    };
    fill_row(0, row_a_);
    fill_row(1, row_b_);

    const float step_m = static_cast<float>(meters_per_px);
    const float grid_limit_i = static_cast<float>(grid_width) - 0.5f;
    const float grid_limit_j = static_cast<float>(grid_height) - 0.5f;
    for (int py = 0; py < height; ++py) {
        const float grid_j = grid_j_of(top + (py + 0.5) * meters_per_px);
        const bool inside_row = grid_j >= -0.5f && grid_j <= grid_limit_j;
        uint32_t* out = pixels + static_cast<size_t>(py) * width;
        for (int px = 0; px < width; ++px) {
            const float grid_i = grid_i_of(left + (px + 0.5) * meters_per_px);
            const float current = row_a_[static_cast<size_t>(px)];
            // The slope from the neighbors to the right and below, one pixel
            // away each.
            const float dzdx = (row_a_[static_cast<size_t>(px) + 1] - current) / step_m;
            const float dzdz = (row_b_[static_cast<size_t>(px)] - current) / step_m;
            uint32_t color = ColorAt(layer, grid_i, grid_j, current,
                                     std::sqrt(dzdx * dzdx + dzdz * dzdz), dzdx, dzdz);
            // Outside the domain the planes repeat their edge: dim that.
            if (!(inside_row && grid_i >= -0.5f && grid_i <= grid_limit_i)) {
                color = Scale(color, 0.45f);
            }
            out[px] = color;
        }
        std::swap(row_a_, row_b_);
        if (py + 2 < height) fill_row(py + 2, row_b_);
    }
}

TerrainMap::Sample TerrainMap::SampleAt(double world_x, double world_z) const {
    Sample sample;
    if (!terrain_) return sample;
    return SampleTerrain(*terrain_, world_x, world_z);
}

TerrainMap::Sample TerrainMap::SampleTerrain(const MacroTerrainData& terrain, double world_x,
                                             double world_z) {
    Sample sample;
    const float x = static_cast<float>(world_x);
    const float z = static_cast<float>(world_z);
    terrain.WorldToGrid(x, z, sample.grid_i, sample.grid_j);
    const bool inside_i = sample.grid_i >= -0.5f &&
                          sample.grid_i <= static_cast<float>(terrain.GetWidth()) - 0.5f;
    const bool inside_j = sample.grid_j >= -0.5f &&
                          sample.grid_j <= static_cast<float>(terrain.GetHeight()) - 0.5f;
    sample.inside = inside_i && inside_j;
    sample.height_m = terrain.SampleHeight(x, z);
    sample.water_level_m = terrain.SampleWaterLevel(x, z);
    sample.water_depth_m = std::max(sample.water_level_m - sample.height_m, 0.0f);
    const int cell_i = std::clamp(static_cast<int>(std::lround(sample.grid_i)), 0,
                                  terrain.GetWidth() - 1);
    const int cell_j = std::clamp(static_cast<int>(std::lround(sample.grid_j)), 0,
                                  terrain.GetHeight() - 1);
    sample.slope_tan = terrain.CellSlope(cell_i, cell_j);
    sample.landform = terrain.SampleLandform(x, z);
    sample.lithology = terrain.SampleLithology(x, z);
    sample.soil_depth_m = terrain.SampleSoilDepth(x, z);
    sample.temperature_c = terrain.SampleTemperature(x, z);
    sample.precipitation_mm = terrain.SamplePrecipitation(x, z);
    sample.vegetation = terrain.SampleVegetation(x, z);
    const size_t cell = static_cast<size_t>(cell_j) * terrain.GetWidth() + cell_i;
    sample.flow_area_m2 = terrain.FlowAccumulation()[cell];
    sample.denudation_m = terrain.ErosionThickness()[cell];
    const MacroTerrainConfig& config = terrain.GetConfig();
    sample.surface = MacroTerrainWorldgen::ChooseSurfaceMaterial(
        sample.slope_tan, sample.temperature_c, sample.precipitation_mm, sample.landform,
        sample.height_m, config.sea_level_m);
    return sample;
}

std::string DescribeMacroTerrain(const MacroTerrainData& terrain, double x, double z) {
    const TerrainMap::Sample sample = TerrainMap::SampleTerrain(terrain, x, z);
    std::string text = std::format("x {:.1f}, z {:.1f}, cell {}, {}", x, z,
                                   std::lround(sample.grid_i), std::lround(sample.grid_j));
    if (!sample.inside) text += " (outside the domain)";
    for (const TerrainMap::SampleValue& value : TerrainMap::SampleValues(sample)) {
        text += std::format("\n{}: {}", value.label, value.value);
    }
    return text;
}

bool TerrainMap::HasRamp(Layer layer) {
    int count = 0;
    return StopsOf(layer, count) != nullptr;
}

uint32_t TerrainMap::RampColor(Layer layer, int index, int count) const {
    int stop_count = 0;
    const uint32_t* stops = StopsOf(layer, stop_count);
    if (!stops || count <= 0) return 0;
    return Ramp(stops, stop_count, static_cast<float>(index) / static_cast<float>(count - 1));
}

void TerrainMap::RangeText(Layer layer, std::string& low, std::string& high) const {
    switch (layer) {
    case Layer::kElevation:
        low = std::format("{:.0f} m", min_height_);
        high = std::format("{:.0f} m", max_height_);
        break;
    case Layer::kSlope:
        low = "0 deg";
        high = "60 deg";
        break;
    case Layer::kWater:
        low = "0 m";
        high = "300 m";
        break;
    case Layer::kFlow:
        low = "1 m2";
        high = "3.2e9 m2";
        break;
    case Layer::kTemperature:
        low = "-25 C";
        high = "35 C";
        break;
    case Layer::kPrecipitation:
        low = "0 mm";
        high = "3000 mm";
        break;
    case Layer::kVegetation:
        low = "0";
        high = "1";
        break;
    case Layer::kSoil:
        low = "0 m";
        high = "6 m";
        break;
    case Layer::kDenudation:
        low = "0 m";
        high = std::format("{:.0f} m", max_denudation_);
        break;
    default:
        low.clear();
        high.clear();
        break;
    }
}

int TerrainMap::EntryCount(Layer layer) {
    switch (layer) {
    case Layer::kLandform: return static_cast<int>(Landform::kCount);
    case Layer::kLithology: return static_cast<int>(Lithology::kCount);
    case Layer::kSurface: return static_cast<int>(SurfaceMaterial::kCount);
    default: return 0;
    }
}

const char* TerrainMap::EntryName(Layer layer, int index) {
    switch (layer) {
    case Layer::kLandform:
        return index >= 0 && index < static_cast<int>(Landform::kCount)
            ? LandformName(static_cast<Landform>(index)) : "";
    case Layer::kLithology:
        return index >= 0 && index < static_cast<int>(Lithology::kCount)
            ? LithologyName(static_cast<Lithology>(index)) : "";
    case Layer::kSurface: {
        static const char* kNames[] = {"Grass", "Dirt", "Sand", "Stone", "Snow"};
        return index >= 0 && index < static_cast<int>(SurfaceMaterial::kCount) ? kNames[index] : "";
    }
    default:
        return "";
    }
}

uint32_t TerrainMap::EntryColor(Layer layer, int index) {
    switch (layer) {
    case Layer::kLandform:
        return index >= 0 && index < static_cast<int>(Landform::kCount) ? kLandformColors[index] : 0;
    case Layer::kLithology:
        return index >= 0 && index < static_cast<int>(Lithology::kCount) ? kLithologyColors[index] : 0;
    case Layer::kSurface:
        return index >= 0 && index < static_cast<int>(SurfaceMaterial::kCount) ? kSurfaceColors[index] : 0;
    default:
        return 0;
    }
}

} // namespace macromc::ui
