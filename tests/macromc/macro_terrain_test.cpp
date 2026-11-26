/*
 * Created: 2026/11/23
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

#include "core/infra.h"
#include "core/task.h"
#include "infra_impl/infra.h"
#include "registry/block_registry.h"
#include "world/chunk_coord.h"
#include "world/chunk_data.h"
#include "worldgen/macro_terrain_worldgen.h"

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

// A provisional node describes its own region: every column is non-air up to
// the cell that holds the height sampled at the column's centre.
// base_leaf_coord is a leaf chunk coordinate and already carries the level
// scale, so the node's block origin is base_leaf_coord times the chunk size.
TEST(MacroTerrainWorldgen, ProvisionalNodeSamplesItsOwnRegion) {
    GetGlobalBlockRegistry().RegisterBuiltinBlocks();
    mi::TransferInfra(std::make_unique<mi::MyInfra>(true));
    mi::GetInfra().Init();
    mi::TaskGraph::InitializeSingleton(0, 4);

    // Real terrain within 3.2 km of the origin. The nodes lie inside it, far
    // enough that coordinates scaled once more leave the domain.
    MacroTerrainConfig config {};
    config.domain_extent_m = 6400.0f;
    std::shared_ptr<const MacroTerrainData> macro = MacroTerrainGenerator::Generate(config);
    ASSERT_NE(macro, nullptr);
    MacroTerrainWorldgen worldgen(std::move(macro));
    ASSERT_TRUE(worldgen.WaitReady());
    const MesoHeightField& field = worldgen.GetTileCache().GetHeightField();

    for (uint8_t level = 1; level <= 4; ++level) {
        const int32_t scale = static_cast<int32_t>(1u << level);
        for (const ChunkCoord horizontal : {ChunkCoord {-26, 0, 60}, ChunkCoord {40, 0, -61}}) {
            const MesoSample centre = field.Evaluate(
                static_cast<float>(horizontal.x * static_cast<int>(kChunkSizeX) + 16 * scale),
                static_cast<float>(horizontal.z * static_cast<int>(kChunkSizeZ) + 16 * scale));
            const ChunkCoord base {horizontal.x,
                FloorDiv(static_cast<int>(std::lround(centre.height) / static_cast<int64_t>(kChunkSizeY)),
                         scale) * scale,
                horizontal.z};
            auto chunk = mi::Create<ChunkData>(base);
            worldgen.GenerateProvisionalChunk(base, level, chunk.Raw());
            const int64_t origin_y = static_cast<int64_t>(base.y) * static_cast<int64_t>(kChunkSizeY);
            for (uint32_t lz = 0; lz < kChunkSizeZ; ++lz) {
                for (uint32_t lx = 0; lx < kChunkSizeX; ++lx) {
                    const MesoSample sample = field.Evaluate(
                        static_cast<float>(horizontal.x * static_cast<int>(kChunkSizeX))
                            + (static_cast<float>(lx) + 0.5f) * static_cast<float>(scale),
                        static_cast<float>(horizontal.z * static_cast<int>(kChunkSizeZ))
                            + (static_cast<float>(lz) + 0.5f) * static_cast<float>(scale));
                    // The column model of ResolveColumnStrata: solid up to the
                    // height, water up to the water level.
                    const int64_t top = static_cast<int64_t>(kWorldHeightY) - 1;
                    const int64_t height = std::clamp(
                        static_cast<int64_t>(std::lround(sample.height)), int64_t {0}, top);
                    const int64_t water = sample.water_level > 0.0f
                        ? std::clamp(static_cast<int64_t>(std::lround(sample.water_level)),
                                     int64_t {0}, top)
                        : 0;
                    int32_t expected = -1;
                    int32_t actual = -1;
                    for (uint32_t ly = 0; ly < kChunkSizeY; ++ly) {
                        const int64_t y0 = origin_y + static_cast<int64_t>(ly) * scale;
                        const float y_mid = static_cast<float>(y0) + static_cast<float>(scale - 1) * 0.5f;
                        if (y0 <= height || y_mid <= static_cast<float>(water)) {
                            expected = static_cast<int32_t>(ly);
                        }
                        if (chunk->GetBlockId(lx, ly, lz) != kAirBlockId) actual = static_cast<int32_t>(ly);
                    }
                    EXPECT_EQ(actual, expected) << "level " << static_cast<int>(level)
                        << ", node (" << base.x << ", " << base.y << ", " << base.z << ")"
                        << ", column (" << lx << ", " << lz << ")";
                }
            }
        }
    }

    mi::TaskGraph::DestroySingleton();
    mi::GetInfra().Shutdown();
    mi::DestroyInfra();
}
