/*
 * Created: 2026/03/08
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "registry/block_registry.h"
#include "registry/atlas_tiles.h"

MACROMC_REGISTRY_NAMESPACE_BEGIN

BlockRegistry::BlockRegistry() {
    // Reserve slot 0 for Air
    definitions_.resize(1);
    definitions_[0].id = BuiltinBlocks::kAirId;
    definitions_[0].name = "air";
    definitions_[0].solid = false;
    definitions_[0].transparent = true;
    definitions_[0].render = false;
    // Air has no solid faces (so it never culls a neighbor's exposed face
    // during greedy meshing). The default face_solid[] is all-true, so reset.
    for (int i = 0; i < static_cast<int>(BlockFace::kCount); ++i) {
        definitions_[0].face_solid[i] = false;
    }
    definitions_[0].lod_opacity = 0;
    name_to_id_["air"] = BuiltinBlocks::kAirId;
    // Shape set 0 is the one of a unit cube and holds no shapes.
    shape_sets_.emplace_back();
}

BlockRegistry::~BlockRegistry() = default;

BlockId BlockRegistry::RegisterBlock(const std::string& name, BlockDefinition def) {
    if (name_to_id_.find(name) != name_to_id_.end()) {
        return name_to_id_[name];  // Already registered
    }
    
    BlockId id = next_id_++;
    def.id = id;
    has_modelled_blocks_ |= def.shape_set != kNoBlockShapeSet;
    
    if (definitions_.size() <= id) {
        definitions_.resize(id + 1);
    }
    definitions_[id] = std::move(def);
    name_to_id_[name] = id;
    
    return id;
}

uint16_t BlockRegistry::RegisterShapeSet(BlockShapeSet shapes) {
    shape_sets_.push_back(std::move(shapes));
    return static_cast<uint16_t>(shape_sets_.size() - 1);
}

bool BlockRegistry::IsModelled(BlockId id) const {
    const BlockDefinition* def = GetDefinition(id);
    return def && def->shape_set != kNoBlockShapeSet;
}

const BlockModel* BlockRegistry::GetBlockModel(BlockId id, uint8_t shape_key) const {
    const BlockDefinition* def = GetDefinition(id);
    if (!def || def->shape_set >= shape_sets_.size()) return nullptr;
    const BlockShapeSet& shapes = shape_sets_[def->shape_set];
    if (shapes.variants.empty()) return nullptr;
    return &shapes.variants[shape_key % shapes.variants.size()];
}

bool BlockRegistry::Connects(BlockId block, BlockId neighbour, BlockFace face) const {
    const BlockDefinition* def = GetDefinition(block);
    const BlockDefinition* front = GetDefinition(neighbour);
    if (!def || !front) return false;
    if (def->connection_group != 0 && front->connection_group == def->connection_group) return true;
    // BlockFace lists each positive face before its negative one.
    const BlockFace front_face = static_cast<BlockFace>(static_cast<uint8_t>(face) ^ 1u);
    return def->connects_to_solid_faces && front->IsFaceSolid(front_face);
}

uint8_t BlockRegistry::ComputeShapeKey(BlockId block, BlockId north, BlockId east, BlockId south,
                                        BlockId west) const {
    const BlockDefinition* def = GetDefinition(block);
    if (!def || def->shape_set >= shape_sets_.size()) return 0;
    if (shape_sets_[def->shape_set].key_kind != BlockShapeKeyKind::kHorizontalConnections) return 0;
    uint8_t key = 0;
    if (Connects(block, north, BlockFace::kNegZ)) key |= kConnectNorth;
    if (Connects(block, east, BlockFace::kPosX)) key |= kConnectEast;
    if (Connects(block, south, BlockFace::kPosZ)) key |= kConnectSouth;
    if (Connects(block, west, BlockFace::kNegX)) key |= kConnectWest;
    return key;
}

uint8_t BlockRegistry::GetLodOpacity(BlockId id) const {
    const BlockDefinition* def = GetDefinition(id);
    return def ? def->lod_opacity : 0;
}

const BlockDefinition* BlockRegistry::GetDefinition(BlockId id) const {
    if (id >= definitions_.size()) {
        return nullptr;
    }
    return &definitions_[id];
}

const BlockDefinition* BlockRegistry::GetDefinition(const std::string& name) const {
    auto it = name_to_id_.find(name);
    if (it == name_to_id_.end()) {
        return nullptr;
    }
    return GetDefinition(it->second);
}

BlockId BlockRegistry::GetBlockId(const std::string& name) const {
    auto it = name_to_id_.find(name);
    if (it == name_to_id_.end()) {
        return kInvalidBlockId;
    }
    return it->second;
}

bool BlockRegistry::IsBlockOpaque(BlockId id, BlockFace face) const {
    const BlockDefinition* def = GetDefinition(id);
    if (!def) return false;  // unknown => not opaque (conservative)
    if (!def->solid || def->transparent) return false;
    // kCount means "block-level" (any face); indexing face_solid with it would
    // read past the array.
    if (face == BlockFace::kCount) return true;
    return def->IsFaceSolid(face);
}

bool BlockRegistry::IsValidBlockId(BlockId id) const {
    return id < definitions_.size();
}

void BlockRegistry::RegisterBuiltinBlocks() {
    // Stone
    BlockDefinition stone;
    stone.id = BuiltinBlocks::kStoneId;
    stone.name = "stone";
    stone.solid = true;
    stone.transparent = false;
    stone.render = true;
    stone.SetUniformTexture(AtlasTiles::kStone);
    stone.SetAllFacesSolid();
    RegisterBlock("stone", stone);

    // Dirt
    BlockDefinition dirt;
    dirt.id = BuiltinBlocks::kDirtId;
    dirt.name = "dirt";
    dirt.solid = true;
    dirt.transparent = false;
    dirt.render = true;
    dirt.SetUniformTexture(AtlasTiles::kDirt);
    dirt.SetAllFacesSolid();
    RegisterBlock("dirt", dirt);

    // Grass: top/side/bottom split.
    BlockDefinition grass;
    grass.id = BuiltinBlocks::kGrassId;
    grass.name = "grass";
    grass.solid = true;
    grass.transparent = false;
    grass.render = true;
    grass.SetTopSideBottom(AtlasTiles::kGrassTop, AtlasTiles::kGrassSide,
                           AtlasTiles::kDirt);
    grass.SetAllFacesSolid();
    RegisterBlock("grass", grass);

    // Bedrock
    BlockDefinition bedrock;
    bedrock.id = BuiltinBlocks::kBedrockId;
    bedrock.name = "bedrock";
    bedrock.solid = true;
    bedrock.transparent = false;
    bedrock.render = true;
    bedrock.SetUniformTexture(AtlasTiles::kBedrock);
    bedrock.SetAllFacesSolid();
    RegisterBlock("bedrock", bedrock);

    // Sand
    BlockDefinition sand;
    sand.id = BuiltinBlocks::kSandId;
    sand.name = "sand";
    sand.solid = true;
    sand.transparent = false;
    sand.render = true;
    sand.SetUniformTexture(AtlasTiles::kSand);
    sand.SetAllFacesSolid();
    RegisterBlock("sand", sand);

    // Water
    BlockDefinition water;
    water.id = BuiltinBlocks::kWaterId;
    water.name = "water";
    water.solid = false;
    water.transparent = true;
    water.render = true;
    water.block_class = BlockClass::kLiquid;
    water.SetUniformTexture(AtlasTiles::kWater);
    // No face of water is solid, so it hides no face of the blocks in front
    // of it. Water against water merges: the faces between two water blocks
    // are culled, as between two blocks of one fluid in Minecraft.
    water.mergeable = true;
    for (int i = 0; i < static_cast<int>(BlockFace::kCount); ++i) {
        water.face_solid[i] = false;
        water.face_render[i] = true;
    }
    // Water dampens light by one step.
    water.lod_opacity = 1;
    RegisterBlock("water", water);

    // Snow: permanent cover on cold / high terrain.
    BlockDefinition snow;
    snow.id = BuiltinBlocks::kSnowId;
    snow.name = "snow";
    snow.solid = true;
    snow.transparent = false;
    snow.render = true;
    snow.SetUniformTexture(AtlasTiles::kSnow);
    snow.SetAllFacesSolid();
    RegisterBlock("snow", snow);

    // Sandstone: sedimentary strata from the terrain lithology map.
    // Vanilla-style top/side/bottom split (smooth top, carved side, flat bottom).
    BlockDefinition sandstone;
    sandstone.id = BuiltinBlocks::kSandstoneId;
    sandstone.name = "sandstone";
    sandstone.solid = true;
    sandstone.transparent = false;
    sandstone.render = true;
    sandstone.SetTopSideBottom(AtlasTiles::kSandstoneTop, AtlasTiles::kSandstoneSide,
                               AtlasTiles::kSandstoneBottom);
    sandstone.SetAllFacesSolid();
    RegisterBlock("sandstone", sandstone);

    // Oak log: bark on the four faces along its axis, rings on the two ends.
    BlockDefinition oak_log;
    oak_log.id = BuiltinBlocks::kOakLogId;
    oak_log.name = "oak_log";
    oak_log.solid = true;
    oak_log.transparent = false;
    oak_log.render = true;
    oak_log.SetAxisTextures(AtlasTiles::kOakLogTop, AtlasTiles::kOakLog);
    oak_log.SetAllFacesSolid();
    RegisterBlock("oak_log", oak_log);

    // Oak leaves: a cutout texture. What is in front of a face shows through
    // the holes, so no face of the block hides the face of its neighbour.
    // Leaves against leaves merge.
    BlockDefinition oak_leaves;
    oak_leaves.id = BuiltinBlocks::kOakLeavesId;
    oak_leaves.name = "oak_leaves";
    oak_leaves.solid = false;
    oak_leaves.transparent = true;
    oak_leaves.render = true;
    oak_leaves.alpha_mask = true;
    oak_leaves.mergeable = true;
    oak_leaves.block_class = BlockClass::kMaskedSolid;
    oak_leaves.SetUniformTexture(AtlasTiles::kOakLeaves);
    for (int i = 0; i < static_cast<int>(BlockFace::kCount); ++i) {
        oak_leaves.face_solid[i] = false;
        oak_leaves.face_render[i] = true;
    }
    RegisterBlock("oak_leaves", oak_leaves);

    // Oak fence: a post with two bars towards each neighbour it attaches to,
    // its own kind and any block whose face towards it is solid. The shape
    // follows the neighbours when the cell is meshed. Nothing of a fence
    // covers a face of its cell, so it hides no face of a neighbour. It
    // dampens no light, so it loses an LFC fold against any block that does.
    if (GetBlockId("oak_fence") == kInvalidBlockId) {
        BlockDefinition oak_fence;
        oak_fence.id = BuiltinBlocks::kOakFenceId;
        oak_fence.name = "oak_fence";
        oak_fence.solid = false;
        oak_fence.transparent = false;
        oak_fence.render = true;
        oak_fence.SetUniformTexture(AtlasTiles::kOakPlanks);
        oak_fence.mergeable = false;
        oak_fence.connection_group = BuiltinConnectionGroups::kWoodFence;
        oak_fence.connects_to_solid_faces = true;
        oak_fence.lod_opacity = 0;
        for (int i = 0; i < static_cast<int>(BlockFace::kCount); ++i) {
            oak_fence.face_solid[i] = false;
            oak_fence.face_render[i] = true;
        }
        CrossCollisionShape fence_shape;
        fence_shape.texture = AtlasTiles::kOakPlanks;
        fence_shape.post = BlockModelBox {{6, 0, 6}, {10, 16, 10}};
        fence_shape.bars = {
            BlockModelBox {{7, 12, 0}, {9, 15, 9}},  // upper bar
            BlockModelBox {{7, 6, 0}, {9, 9, 9}},    // lower bar
        };
        oak_fence.shape_set = RegisterShapeSet(MakeCrossCollisionShapes(fence_shape));
        RegisterBlock("oak_fence", oak_fence);
    }

    // Glass: a cutout texture, like leaves. Its frame streaks are opaque and
    // its interior is fully transparent. No face is solid, so a block in
    // front shows through the transparent texels, and glass against glass
    // merges. It blocks movement, and dampens light by one step, like water.
    BlockDefinition glass;
    glass.id = BuiltinBlocks::kGlassId;
    glass.name = "glass";
    glass.solid = false;
    glass.transparent = true;
    glass.render = true;
    glass.alpha_mask = true;
    glass.mergeable = true;
    glass.block_class = BlockClass::kMaskedSolid;
    glass.SetUniformTexture(AtlasTiles::kGlass);
    for (int i = 0; i < static_cast<int>(BlockFace::kCount); ++i) {
        glass.face_solid[i] = false;
        glass.face_render[i] = true;
    }
    glass.lod_opacity = 1;
    RegisterBlock("glass", glass);

    // White stained glass blends its straight RGBA texture in the translucent
    // pass. Like glass, it has no solid faces and culls the faces between
    // cells of its own kind.
    BlockDefinition white_stained_glass;
    white_stained_glass.id = BuiltinBlocks::kWhiteStainedGlassId;
    white_stained_glass.name = "white_stained_glass";
    white_stained_glass.solid = false;
    white_stained_glass.transparent = true;
    white_stained_glass.render = true;
    white_stained_glass.alpha_mask = false;
    white_stained_glass.mergeable = true;
    white_stained_glass.block_class = BlockClass::kTranslucentSolid;
    white_stained_glass.SetUniformTexture(AtlasTiles::kWhiteStainedGlass);
    for (int i = 0; i < static_cast<int>(BlockFace::kCount); ++i) {
        white_stained_glass.face_solid[i] = false;
        white_stained_glass.face_render[i] = true;
    }
    white_stained_glass.lod_opacity = 1;
    RegisterBlock("white_stained_glass", white_stained_glass);
}

// Global registry singleton
BlockRegistry& GetGlobalBlockRegistry() {
    static BlockRegistry instance;
    return instance;
}

MACROMC_REGISTRY_NAMESPACE_END
