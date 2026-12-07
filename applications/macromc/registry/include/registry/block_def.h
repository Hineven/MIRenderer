/*
 * Created: 2026/03/08
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_REGISTRY_BLOCK_DEF_H
#define MACROMC_REGISTRY_BLOCK_DEF_H

#include "registry/common.h"
#include "registry/types.h"
#include <string>

MACROMC_REGISTRY_NAMESPACE_BEGIN

// Block definition: static properties of a block type
struct BlockDefinition {
    BlockId id = kInvalidBlockId;
    std::string name;           // e.g. "macromc:stone"
    bool solid = true;          // Whether the block is solid
    bool transparent = false;   // Whether the block is transparent (for rendering culling)
    bool render = true;         // Whether the block should be rendered

    // Per-face texture indices into the atlas. Indexed by BlockFace.
    // A block can have up to 6 different textures (one per face); most blocks
    // reuse the same tile on all faces (use SetUniformTexture) or use a
    // top/side/bottom split (use SetTopSideBottom).
    // Not read for an axis-oriented block; see GetFaceTexture.
    uint16_t face_textures[static_cast<int>(BlockFace::kCount)] = {0, 0, 0, 0, 0, 0};

    // The textures carry an alpha mask. Rendered with alpha testing, the
    // texels below the cutoff are cut out and what is behind them shows.
    // Rendered opaque, the block is a solid cube.
    bool alpha_mask = false;

    // Faces between two blocks of this kind are culled, as between two solid
    // blocks, so a mesh merges them. It matters for a block whose faces hide
    // no face: a mergeable one shows its faces towards other kinds only
    // (leaves, water, glass). The rule compares the block kinds only. Water
    // has a single state today; levels or flow directions in the state need
    // the rule to compare the state as well.
    bool mergeable = false;

    // The class of the block (see BlockClass): how the mesher groups its
    // faces, how they are drawn, whether the block blocks movement, and
    // which ray queries reach it.
    BlockClass block_class = BlockClass::kOpaque;

    // The height of a liquid block (BlockClass::kLiquid) that has no liquid
    // above it: the top cell of a body of liquid. Its top face and the upper
    // edge of its side faces lie at this height, so a gap stays open between
    // the surface and the shore. A cell with a liquid above it fills its cell.
    // The unit cube mode of the mesher draws every cell full. A vanilla source
    // block is 8/9 of a block.
    float liquid_surface_height = 8.0f / 9.0f;

    // An axis-oriented block, such as a log. The state holds a BlockAxis: the
    // two faces along that axis show axis_end_texture, the other four
    // axis_side_texture.
    bool axis_oriented = false;
    uint16_t axis_end_texture = 0;
    uint16_t axis_side_texture = 0;

    // Per-face properties (for greedy meshing and face culling)
    // Default: all faces match the block-level solid/render properties
    bool face_solid[static_cast<int>(BlockFace::kCount)] = {true, true, true, true, true, true};
    bool face_render[static_cast<int>(BlockFace::kCount)] = {true, true, true, true, true, true};

    // A block that is not a unit cube. The mesher emits the shape of its shape
    // set instead of a cube; kNoBlockShapeSet is a unit cube. The shape of a
    // cell follows its shape key (see BlockRegistry::ComputeShapeKey), so a
    // cell stores nothing about it. face_solid still says which faces of the
    // cell it covers: a fence covers none, so no face of the block in front
    // of it is culled.
    uint16_t shape_set = kNoBlockShapeSet;

    // How a block of a shape set with connection keys attaches to its
    // horizontal neighbours. Blocks of one connection group attach to each
    // other. A block that connects to solid faces also attaches to a
    // neighbour whose face towards it is solid.
    uint16_t connection_group = 0;
    bool connects_to_solid_faces = false;

    // The rank of the block when LFC cells fold into coarser ones: the highest
    // rank wins, air takes no part. It is the light the block dampens, with
    // leaves counted as opaque, as Voxy does: a block that fills its cell is
    // kLodOpacityFull, water 1, a fence 0.
    uint8_t lod_opacity = kLodOpacityFull;

    // Texture index of a face of the block in `state`.
    uint16_t GetFaceTexture(BlockFace face, uint16_t state = 0) const {
        if (axis_oriented) {
            return GetBlockFaceAxis(face) == static_cast<BlockAxis>(state & 0x3u)
                ? axis_end_texture : axis_side_texture;
        }
        return face_textures[static_cast<int>(face)];
    }

    // Convenience: check if a specific face is solid
    bool IsFaceSolid(BlockFace face) const {
        return face_solid[static_cast<int>(face)];
    }

    // Convenience: check if a specific face should be rendered
    bool IsFaceRendered(BlockFace face) const {
        return face_render[static_cast<int>(face)];
    }

    // Set all faces to solid (cube-like block)
    void SetAllFacesSolid() {
        for (int i = 0; i < static_cast<int>(BlockFace::kCount); ++i) {
            face_solid[i] = true;
            face_render[i] = true;
        }
    }

    // Texture helpers.
    // Set the same atlas tile on all 6 faces.
    void SetUniformTexture(uint16_t t) {
        for (int i = 0; i < static_cast<int>(BlockFace::kCount); ++i) {
            face_textures[i] = t;
        }
    }
    // Top/side/bottom split: +Y face gets `top`, -Y face gets `bottom`,
    // the four side faces (±X, ±Z) all get `side`. (MC-style.)
    void SetTopSideBottom(uint16_t top, uint16_t side, uint16_t bottom) {
        face_textures[static_cast<int>(BlockFace::kPosY)] = top;
        face_textures[static_cast<int>(BlockFace::kNegY)] = bottom;
        face_textures[static_cast<int>(BlockFace::kPosX)] = side;
        face_textures[static_cast<int>(BlockFace::kNegX)] = side;
        face_textures[static_cast<int>(BlockFace::kPosZ)] = side;
        face_textures[static_cast<int>(BlockFace::kNegZ)] = side;
    }
    // Bark and end grain: the faces along the axis of the block state show
    // `end`, the other four `side`.
    void SetAxisTextures(uint16_t end, uint16_t side) {
        axis_oriented = true;
        axis_end_texture = end;
        axis_side_texture = side;
    }

};

// Builtin block IDs (Phase 1). IDs must match the registration order in
// BlockRegistry::RegisterBuiltinBlocks (sequential allocation from 1).
namespace BuiltinBlocks {
    static constexpr BlockId kAirId = 0;
    static constexpr BlockId kStoneId = 1;
    static constexpr BlockId kDirtId = 2;
    static constexpr BlockId kGrassId = 3;
    static constexpr BlockId kBedrockId = 4;
    static constexpr BlockId kSandId = 5;
    static constexpr BlockId kWaterId = 6;
    static constexpr BlockId kSnowId = 7;
    static constexpr BlockId kSandstoneId = 8;
    static constexpr BlockId kOakLogId = 9;
    static constexpr BlockId kOakLeavesId = 10;
    static constexpr BlockId kOakFenceId = 11;
    static constexpr BlockId kGlassId = 12;
    static constexpr BlockId kWhiteStainedGlassId = 13;
}

// The connection groups of the builtin blocks (BlockDefinition::connection_group).
namespace BuiltinConnectionGroups {
    static constexpr uint16_t kWoodFence = 1;
}

MACROMC_REGISTRY_NAMESPACE_END

#endif // MACROMC_REGISTRY_BLOCK_DEF_H
