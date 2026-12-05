/*
 * Created: 2026/03/08
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_REGISTRY_TYPES_H
#define MACROMC_REGISTRY_TYPES_H

#include <cstdint>
#include <iterator>
#include <string_view>

#include "registry/common.h"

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

// The shape set of a unit cube block (see BlockDefinition::shape_set).
static constexpr uint16_t kNoBlockShapeSet = 0;

// The rank of a block that fills its cell when LFC cells fold into coarser
// ones (see BlockDefinition::lod_opacity).
static constexpr uint8_t kLodOpacityFull = 15;

// The class of a block: how the mesher groups its faces, whether it blocks
// movement, and which ray queries reach it. Every block declares one (see
// BlockDefinition::block_class). The classes that block movement come first.
enum class BlockClass : uint8_t {
    // Drawn fully opaque. Blocks movement.
    kOpaque = 0,
    // Drawn with an alpha mask and blocks movement anyway, such as leaves.
    kMaskedSolid,
    // A liquid. It renders, does not block movement, and only a ray query
    // that names it reaches it.
    kLiquid,
    kCount
};

// A set of block classes, one bit per BlockClass.
using BlockClassMask = uint32_t;

constexpr BlockClassMask MakeBlockClassMask(BlockClass cls) {
    return BlockClassMask {1} << static_cast<int>(cls);
}

// The classes whose blocks block movement. A ray query tests them unless it
// names other classes.
constexpr BlockClassMask kSolidBlockClassMask =
    MakeBlockClassMask(BlockClass::kOpaque) | MakeBlockClassMask(BlockClass::kMaskedSolid);

// True for a class whose blocks block movement.
constexpr bool BlocksMovement(BlockClass cls) {
    return (kSolidBlockClassMask & MakeBlockClassMask(cls)) != 0;
}

// The name of a class, as logs and commands print it.
inline constexpr const char* kBlockClassNames[] = {"opaque", "masked_solid", "liquid"};
static_assert(std::size(kBlockClassNames) == static_cast<size_t>(BlockClass::kCount));

constexpr std::string_view BlockClassName(BlockClass cls) {
    return kBlockClassNames[static_cast<int>(cls)];
}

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
