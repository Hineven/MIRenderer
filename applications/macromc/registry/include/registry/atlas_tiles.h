/*
 * Created: 2026/11/02
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_REGISTRY_ATLAS_TILES_H
#define MACROMC_REGISTRY_ATLAS_TILES_H

#include <cstdint>

#include "registry/common.h"

MACROMC_REGISTRY_NAMESPACE_BEGIN

// Atlas tile slots used by the builtin block definitions. Tile ids identify
// atlas cells, not blocks; several blocks may share one tile.
namespace AtlasTiles {
    inline constexpr uint16_t kStone = 0;
    inline constexpr uint16_t kDirt = 1;
    inline constexpr uint16_t kLegacyGrass = 2;
    inline constexpr uint16_t kBedrock = 3;
    inline constexpr uint16_t kSand = 4;
    inline constexpr uint16_t kWater = 5;
    inline constexpr uint16_t kGrassTop = 6;
    inline constexpr uint16_t kGrassSide = 7;
    inline constexpr uint16_t kSnow = 8;
    inline constexpr uint16_t kSandstone = 9;
    inline constexpr uint16_t kBuiltinTileCount = 10;
} // namespace AtlasTiles

MACROMC_REGISTRY_NAMESPACE_END

#endif // MACROMC_REGISTRY_ATLAS_TILES_H
