/*
 * Created: 2026/11/23
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <gtest/gtest.h>

#include <vector>

#include "../../applications/macromc/worldgen/src/macro_terrain_internal.h"

using namespace macromc;

TEST(MacroTerrainRouting, DefaultMfdPreservesDownstreamAccumulationOrder) {
    MacroTerrainConfig config {};
    config.domain_extent_m = 1000.0f;
    config.cell_size_m = 100.0f;
    config.sea_level_m = -10000.0f;
    config.flow_routing_jitter_m = 20.0f;
    ASSERT_EQ(config.erosion_flow_mode, 3);

    MacroTerrainData data(config);
    data.FlowAccumulation().resize(data.GetCellCount());
    const int width = data.GetWidth();
    const int height = data.GetHeight();
    for (int z = 0; z < height; ++z) {
        for (int x = 0; x < width; ++x) {
            data.Height()[static_cast<size_t>(z) * width + x] =
                1000.0f - 2.0f * static_cast<float>(x + z);
        }
    }
    TerrainScratch scratch;
    scratch.Resize(data.GetCellCount());
    TerrainRouteFlow(data, scratch, true);

    std::vector<size_t> position(data.GetCellCount());
    for (size_t i = 0; i < scratch.pop_order.size(); ++i) {
        position[static_cast<size_t>(scratch.pop_order[i])] = i;
    }
    for (int z = 1; z + 1 < height; ++z) {
        for (int x = 1; x + 1 < width; ++x) {
            const size_t index = static_cast<size_t>(z) * width + x;
            float weight_sum = 0.0f;
            for (int direction = 0; direction < 8; ++direction) {
                const float weight = scratch.flow_weights[index * 8 + direction];
                if (weight <= 0.0f) continue;
                weight_sum += weight;
                const size_t neighbor = static_cast<size_t>(z + kD8OffsetJ[direction]) * width
                    + static_cast<size_t>(x + kD8OffsetI[direction]);
                EXPECT_LT(position[neighbor], position[index])
                    << "MFD donor at " << x << ", " << z
                    << " accumulates through a downstream cell visited too late";
            }
            EXPECT_NEAR(weight_sum, 1.0f, 1.0e-5f);
        }
    }
}
