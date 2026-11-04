/*
 * Created: 2026/06/13
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "worldgen/simple_terrain_worldgen.h"
#include "registry/block_registry.h"
#include "world/types.h"
#include <algorithm>

MACROMC_WORLDGEN_NAMESPACE_BEGIN

SimpleTerrainWorldgen::SimpleTerrainWorldgen(uint64_t seed)
    : noise_(seed) {
}

void SimpleTerrainWorldgen::GenerateChunk(WorldShellData* shell,
                                          const ChunkCoord& coord,
                                          ChunkData* out_data) {
    // Get block IDs from registry
    auto& reg = MACROMC_REGISTRY_NAMESPACE::GetGlobalBlockRegistry();
    auto bedrock_id = reg.GetBlockId("bedrock");
    auto stone_id = reg.GetBlockId("stone");
    auto dirt_id = reg.GetBlockId("dirt");
    auto grass_id = reg.GetBlockId("grass");

    if (coord.y < 0 || coord.y >= static_cast<int>(kWorldChunkCountY)) return;

    // Chunk base world position
    const int chunk_base_x = coord.x * static_cast<int>(kChunkSizeX);
    const int chunk_base_y = coord.y * static_cast<int>(kChunkSizeY);
    const int chunk_base_z = coord.z * static_cast<int>(kChunkSizeZ);

    // Generate terrain for each column
    for (uint32_t lx = 0; lx < kChunkSizeX; ++lx) {
        for (uint32_t lz = 0; lz < kChunkSizeZ; ++lz) {
            float world_x = static_cast<float>(chunk_base_x) + static_cast<float>(lx);
            float world_z = static_cast<float>(chunk_base_z) + static_cast<float>(lz);

            // Sample height using octave noise
            float height_sample = SampleHeight(world_x, world_z);
            int terrain_height = static_cast<int>(base_height_ + height_sample * height_variation_);
            terrain_height = std::clamp(terrain_height, 1, static_cast<int>(kWorldHeightY) - 1);

            // Air is the default value. Fill only the intersection between this
            // vertical chunk and the terrain column; other layers stay empty.
            const int y_end = std::min(terrain_height, chunk_base_y + static_cast<int>(kChunkSizeY) - 1);
            for (int world_y = chunk_base_y; world_y <= y_end; ++world_y) {
                MACROMC_REGISTRY_NAMESPACE::BlockId block_id;

                if (world_y == 0) {
                    block_id = bedrock_id;
                } else if (world_y < terrain_height - 4) {
                    block_id = stone_id;
                } else if (world_y < terrain_height) {
                    block_id = dirt_id;
                } else {  // world_y == terrain_height (surface)
                    block_id = grass_id;
                }

                out_data->SetBlock(lx, static_cast<uint32_t>(world_y - chunk_base_y), lz, block_id);
            }
        }
    }
    // Presence / sim state is now owned by ChunkRegistry; the generator only
    // fills voxel data and returns.
}

float SimpleTerrainWorldgen::SampleHeight(float world_x, float world_z) const {
    return noise_.SampleOctaves2D(world_x * frequency_, world_z * frequency_,
                                  octaves_);
}

MACROMC_WORLDGEN_NAMESPACE_END
