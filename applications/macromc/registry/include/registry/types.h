/*
 * Created: 2026/03/08
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_REGISTRY_TYPES_H
#define MACROMC_REGISTRY_TYPES_H

#include "registry/common.h"
#include <cstdint>

MACROMC_REGISTRY_NAMESPACE_BEGIN

// Block ID type
using BlockId = uint16_t;

// Invalid and Air block IDs
static constexpr BlockId kInvalidBlockId = 0;
static constexpr BlockId kAirBlockId = 0;

// Maximum number of block types
static constexpr size_t kMaxBlockTypes = 65536;

// Block face enumeration (world-space face identification).
// Shared across registry/world/meshing; Pos/Neg pairs are interleaved so
// OppositeFace == face ^ 1.
enum class BlockFace : uint8_t {
    kPosX = 0,  // East  (+X)
    kNegX = 1,  // West  (-X)
    kPosY = 2,  // Up    (+Y)
    kNegY = 3,  // Down  (-Y)
    kPosZ = 4,  // South (+Z)
    kNegZ = 5,  // North (-Z)
    kCount = 6
};

// The axis a block is turned along. The state of an axis-oriented block (see
// BlockDefinition::axis_oriented) holds one of these values. Y comes first, so
// the default state 0 is an upright block.
enum class BlockAxis : uint16_t {
    kY = 0,
    kX = 1,
    kZ = 2,
};

// The axis a face looks along.
constexpr BlockAxis GetBlockFaceAxis(BlockFace face) {
    if (face == BlockFace::kPosX || face == BlockFace::kNegX) return BlockAxis::kX;
    if (face == BlockFace::kPosY || face == BlockFace::kNegY) return BlockAxis::kY;
    return BlockAxis::kZ;
}

// The state of an axis-oriented block turned along `axis`.
constexpr uint16_t MakeBlockAxisState(BlockAxis axis) {
    return static_cast<uint16_t>(axis);
}

MACROMC_REGISTRY_NAMESPACE_END

#endif // MACROMC_REGISTRY_TYPES_H
