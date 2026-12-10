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
#include "world/chunk_codec.h"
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

TEST(MacroTerrainRouting, LakeBasinsAlignDownTo64WithoutSplittingGradedLevels) {
    MacroTerrainConfig config {};
    config.domain_extent_m = 1200.0f;
    config.cell_size_m = 100.0f;
    MacroTerrainData data(config);
    const int width = data.GetWidth();
    const size_t cells = data.GetCellCount();
    const uint8_t plain = static_cast<uint8_t>(Landform::kPlain);
    const uint8_t lake = static_cast<uint8_t>(Landform::kLake);
    const uint8_t river = static_cast<uint8_t>(Landform::kRiver);
    data.Height().assign(cells, 200.0f);
    data.WaterLevel().assign(cells, 0.0f);
    data.LandformMap().assign(cells, plain);
    std::vector<float> filled = data.Height();
    auto index = [&](int x, int z) { return static_cast<size_t>(z) * width + x; };
    auto set_basin_cell = [&](size_t idx, float level, float depth, uint8_t landform) {
        filled[idx] = level;
        data.Height()[idx] = level - depth;
        data.LandformMap()[idx] = landform;
        data.WaterLevel()[idx] = landform == lake ? level
            : (landform == river ? data.Height()[idx] : 0.0f);
    };

    // The 1 cm Priority-Flood gradient crosses 1536 m. The whole basin must use
    // one target instead of splitting into 1472 m and 1536 m regions.
    const size_t deep_a = index(2, 2);
    const size_t shore = index(2, 3);
    const size_t deep_b = index(2, 4);
    const size_t outlet_river = index(2, 5);
    set_basin_cell(deep_a, 1535.99f, 4.5f, lake);
    set_basin_cell(shore, 1536.01f, 1.0f, plain);
    set_basin_cell(deep_b, 1536.02f, 3.0f, lake);
    set_basin_cell(outlet_river, 1536.03f, 0.5f, river);

    const size_t second_lake = index(8, 8);
    set_basin_cell(second_lake, 900.25f, 3.25f, lake);
    const size_t aligned_lake = index(9, 2);
    set_basin_cell(aligned_lake, 1024.0f, 4.0f, lake);

    const size_t ocean = index(3, 3);
    set_basin_cell(ocean, 1600.0f, 1100.0f, static_cast<uint8_t>(Landform::kOcean));
    data.WaterLevel()[ocean] = config.sea_level_m;
    const size_t small_depression = index(6, 6);
    set_basin_cell(small_depression, 701.0f, 1.0f, plain);

    TerrainAlignLakeBasins(data, filled);
    for (size_t idx : {deep_a, shore, deep_b, outlet_river}) {
        EXPECT_FLOAT_EQ(filled[idx], 1472.0f);
    }
    EXPECT_NEAR(filled[deep_a] - data.Height()[deep_a], 4.5f, 2.0e-4f);
    EXPECT_NEAR(filled[shore] - data.Height()[shore], 1.0f, 2.0e-4f);
    EXPECT_NEAR(filled[deep_b] - data.Height()[deep_b], 3.0f, 2.0e-4f);
    EXPECT_NEAR(filled[outlet_river] - data.Height()[outlet_river], 0.5f, 2.0e-4f);
    EXPECT_FLOAT_EQ(data.WaterLevel()[deep_a], 1472.0f);
    EXPECT_FLOAT_EQ(data.WaterLevel()[deep_b], 1472.0f);
    EXPECT_FLOAT_EQ(data.WaterLevel()[shore], 0.0f);
    EXPECT_FLOAT_EQ(data.WaterLevel()[outlet_river], data.Height()[outlet_river]);

    EXPECT_FLOAT_EQ(filled[second_lake], 896.0f);
    EXPECT_FLOAT_EQ(data.WaterLevel()[second_lake], 896.0f);
    EXPECT_NEAR(filled[second_lake] - data.Height()[second_lake], 3.25f, 2.0e-4f);
    EXPECT_FLOAT_EQ(filled[aligned_lake], 1024.0f);
    EXPECT_FLOAT_EQ(data.Height()[aligned_lake], 1020.0f);
    EXPECT_FLOAT_EQ(data.WaterLevel()[aligned_lake], 1024.0f);

    EXPECT_FLOAT_EQ(filled[ocean], 1600.0f);
    EXPECT_FLOAT_EQ(data.Height()[ocean], 500.0f);
    EXPECT_FLOAT_EQ(data.WaterLevel()[ocean], config.sea_level_m);
    EXPECT_FLOAT_EQ(filled[small_depression], 701.0f);
    EXPECT_FLOAT_EQ(data.Height()[small_depression], 700.0f);
    EXPECT_FLOAT_EQ(data.WaterLevel()[small_depression], 0.0f);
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
                    // height, and water in the cells whose midpoint lies below
                    // the water surface. A cell of `scale` blocks covers
                    // [y0, y0 + scale).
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
                        const float y_mid = static_cast<float>(y0) + static_cast<float>(scale) * 0.5f;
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

// The placeholder tree: an upright trunk on the ground block of the column at
// the origin with leaves around its top, nothing of it farther away, and the
// same blocks from every chunk that holds a part of it.
TEST(MacroTerrainWorldgen, OriginTreeStandsOnTheGroundAtTheOrigin) {
    GetGlobalBlockRegistry().RegisterBuiltinBlocks();
    mi::TransferInfra(std::make_unique<mi::MyInfra>(true));
    mi::GetInfra().Init();
    mi::TaskGraph::InitializeSingleton(0, 4);

    MacroTerrainConfig config {};
    config.domain_extent_m = 6400.0f;
    std::shared_ptr<const MacroTerrainData> macro = MacroTerrainGenerator::Generate(config);
    ASSERT_NE(macro, nullptr);
    MacroTerrainWorldgen worldgen(std::move(macro));
    ASSERT_TRUE(worldgen.WaitReady());
    const int32_t ground = static_cast<int32_t>(std::lround(
        worldgen.GetTileCache().GetHeightField().Evaluate(0.5f, 0.5f).height));

    // The block at a world position, read from a chunk generated on its own.
    const auto generate = [&](ChunkCoord coord) {
        auto chunk = mi::Create<ChunkData>(coord);
        worldgen.GenerateChunk(nullptr, coord, chunk.Raw());
        return chunk;
    };
    const auto at = [&](int32_t x, int32_t y, int32_t z) {
        const ChunkCoord coord {FloorDiv(x, static_cast<int32_t>(kChunkSizeX)),
                                FloorDiv(y, static_cast<int32_t>(kChunkSizeY)),
                                FloorDiv(z, static_cast<int32_t>(kChunkSizeZ))};
        const auto chunk = generate(coord);
        return chunk->GetBlock(static_cast<uint32_t>(x - coord.x * static_cast<int32_t>(kChunkSizeX)),
                               static_cast<uint32_t>(y - coord.y * static_cast<int32_t>(kChunkSizeY)),
                               static_cast<uint32_t>(z - coord.z * static_cast<int32_t>(kChunkSizeZ)));
    };
    const BlockData log {BuiltinBlocks::kOakLogId, MakeBlockAxisState(BlockAxis::kY)};
    const BlockData leaves {BuiltinBlocks::kOakLeavesId, 0};

    // The column at the origin lies under water in this configuration: the
    // tree stands in a lake, and water fills what the crown leaves out.
    EXPECT_EQ(at(0, ground, 0).id, BuiltinBlocks::kDirtId);
    for (int32_t y = ground + 1; y <= ground + 5; ++y) EXPECT_EQ(at(0, y, 0), log);
    // The wide layers around the trunk top, without their corners.
    EXPECT_EQ(at(-2, ground + 4, 0), leaves);
    EXPECT_EQ(at(0, ground + 5, 2), leaves);
    EXPECT_EQ(at(-1, ground + 5, -1), leaves);
    EXPECT_EQ(at(2, ground + 5, 2).id, BuiltinBlocks::kWaterId);
    // The two layers above the trunk: a 3x3 without corners, then a cross.
    EXPECT_EQ(at(1, ground + 6, 0), leaves);
    EXPECT_NE(at(1, ground + 6, 1).id, BuiltinBlocks::kOakLeavesId);
    EXPECT_EQ(at(0, ground + 7, 0), leaves);
    EXPECT_EQ(at(1, ground + 7, 0), leaves);
    EXPECT_NE(at(1, ground + 7, 1).id, BuiltinBlocks::kOakLeavesId);
    EXPECT_NE(at(0, ground + 8, 0).id, BuiltinBlocks::kOakLeavesId);

    // Nothing of the tree outside its chunks.
    const ChunkCoord far {1, FloorDiv(ground, static_cast<int32_t>(kChunkSizeY)), 1};
    const auto far_chunk = generate(far);
    for (uint16_t i = 0; i < far_chunk->GetPalette().GetSize(); ++i) {
        EXPECT_NE(far_chunk->GetPalette().GetEntries()[i].id, BuiltinBlocks::kOakLogId);
        EXPECT_NE(far_chunk->GetPalette().GetEntries()[i].id, BuiltinBlocks::kOakLeavesId);
    }

    // Deterministic for a chunk.
    const ChunkCoord origin {0, FloorDiv(ground, static_cast<int32_t>(kChunkSizeY)), 0};
    EXPECT_EQ(EncodeChunk(*generate(origin)), EncodeChunk(*generate(origin)));

    mi::TaskGraph::DestroySingleton();
    mi::GetInfra().Shutdown();
    mi::DestroyInfra();
}
