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
    name_to_id_["air"] = BuiltinBlocks::kAirId;
}

BlockRegistry::~BlockRegistry() = default;

BlockId BlockRegistry::RegisterBlock(const std::string& name, BlockDefinition def) {
    if (name_to_id_.find(name) != name_to_id_.end()) {
        return name_to_id_[name];  // Already registered
    }
    
    BlockId id = next_id_++;
    def.id = id;
    
    if (definitions_.size() <= id) {
        definitions_.resize(id + 1);
    }
    definitions_[id] = std::move(def);
    name_to_id_[name] = id;
    
    return id;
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
    // Water faces are not solid (allows seeing through adjacent water)
    for (int i = 0; i < static_cast<int>(BlockFace::kCount); ++i) {
        water.face_solid[i] = false;
        water.face_render[i] = true;
    }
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
}

// Global registry singleton
BlockRegistry& GetGlobalBlockRegistry() {
    static BlockRegistry instance;
    return instance;
}

MACROMC_REGISTRY_NAMESPACE_END
