/*
 * Created: 2026/12/05
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_REGISTRY_BLOCK_MODEL_H
#define MACROMC_REGISTRY_BLOCK_MODEL_H

#include <array>
#include <cstdint>
#include <vector>

#include "registry/common.h"
#include "registry/types.h"

MACROMC_REGISTRY_NAMESPACE_BEGIN

// A block model is authored in sixteenths of a block: a cell spans
// kBlockModelUnits.
inline constexpr uint32_t kBlockModelUnits = 16;

// An axis-aligned box of a block model, in kBlockModelUnits and relative to
// the cell. min is inclusive and max exclusive, both inside the cell.
struct BlockModelBox {
    std::array<uint8_t, 3> min {};
    std::array<uint8_t, 3> max {};
};

// One face of a box of a block model. The corners are in kBlockModelUnits,
// cell-local, and run counterclockwise seen from the front: the triangle
// (0, 1, 2) looks towards `face`. A corner is on the cell boundary exactly
// where a quad touches the neighbour in that direction.
struct BlockModelQuad {
    std::array<std::array<uint8_t, 3>, 4> corners {};
    BlockFace face = BlockFace::kPosX;
    uint16_t texture = 0;
};

// One shape a block can take: the visible faces of the union of its boxes.
struct BlockModel {
    std::vector<BlockModelQuad> quads;
};

// How a modelled block picks its shape. The shape key of a cell selects the
// variant of the shape set of its block.
enum class BlockShapeKeyKind : uint8_t {
    // The block has a single shape.
    kSingle,
    // The block attaches to horizontal neighbours. The key has one bit per
    // direction (see kConnect*).
    kHorizontalConnections,
};

// The bits of a kHorizontalConnections shape key.
inline constexpr uint8_t kConnectNorth = 1;  // -Z
inline constexpr uint8_t kConnectEast = 2;   // +X
inline constexpr uint8_t kConnectSouth = 4;  // +Z
inline constexpr uint8_t kConnectWest = 8;   // -X
inline constexpr uint8_t kHorizontalConnectionKeyCount = 16;

// The shapes of one kind of block. The variant count follows the key kind: 1
// for kSingle, kHorizontalConnectionKeyCount for kHorizontalConnections.
struct BlockShapeSet {
    BlockShapeKeyKind key_kind = BlockShapeKeyKind::kSingle;
    std::vector<BlockModel> variants;
};

// The parameters of the cross collision family: fences, walls, panes and bars.
// A cell shows `post` and, towards each neighbour it attaches to, `bars`. The
// bars are authored towards the north (-Z) and turned for the other
// directions. An empty post (min == max) gives a block of bars only.
struct CrossCollisionShape {
    BlockModelBox post;
    std::vector<BlockModelBox> bars;
    uint16_t texture = 0;
};

// The kHorizontalConnectionKeyCount shapes of a cross collision block,
// indexed by the connection key. A face that another box of the same shape
// lies in front of is left out: the end of a bar buried in the post.
BlockShapeSet MakeCrossCollisionShapes(const CrossCollisionShape& shape);

MACROMC_REGISTRY_NAMESPACE_END

#endif // MACROMC_REGISTRY_BLOCK_MODEL_H
