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
// Do NOT renumber existing ids: baked atlas layouts and debug tooling rely on
// slot stability. Append new tiles before kBuiltinTileCount.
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
    // Legacy uniform sandstone slot from the placeholder-atlas era; kept for
    // id stability, no builtin block references it anymore.
    inline constexpr uint16_t kSandstone = 9;
    inline constexpr uint16_t kSandstoneTop = 10;
    inline constexpr uint16_t kSandstoneSide = 11;
    inline constexpr uint16_t kSandstoneBottom = 12;
    inline constexpr uint16_t kOakLog = 13;
    inline constexpr uint16_t kOakLogTop = 14;
    inline constexpr uint16_t kOakLeaves = 15;
    inline constexpr uint16_t kOakPlanks = 16;
    // Glass keeps the alpha of its texture: the frame streaks are opaque and
    // the interior is fully transparent.
    inline constexpr uint16_t kGlass = 17;
    inline constexpr uint16_t kWhiteStainedGlass = 18;
    inline constexpr uint16_t kBuiltinTileCount = 19;
} // namespace AtlasTiles

MACROMC_REGISTRY_NAMESPACE_END

#endif // MACROMC_REGISTRY_ATLAS_TILES_H
