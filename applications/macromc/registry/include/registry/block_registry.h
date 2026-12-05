/*
 * Created: 2026/03/08
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_REGISTRY_BLOCK_REGISTRY_H
#define MACROMC_REGISTRY_BLOCK_REGISTRY_H

#include "registry/common.h"
#include "registry/types.h"
#include "registry/block_def.h"
#include "registry/block_model.h"
#include <vector>
#include <unordered_map>
#include <string>

MACROMC_REGISTRY_NAMESPACE_BEGIN

// BlockRegistry: Block type registration system
class BlockRegistry {
public:
    BlockRegistry();
    ~BlockRegistry();
    
    // Non-copyable
    BlockRegistry(const BlockRegistry&) = delete;
    BlockRegistry& operator=(const BlockRegistry&) = delete;
    
    // Register a block type
    BlockId RegisterBlock(const std::string& name, BlockDefinition def);

    // Register the shapes of one kind of block. Returns the index a
    // BlockDefinition names in its shape_set.
    uint16_t RegisterShapeSet(BlockShapeSet shapes);

    // True when `id` is a block with a shape set, which the mesher draws
    // instead of a cube.
    bool IsModelled(BlockId id) const;

    // True when any registered block has a shape set.
    bool HasModelledBlocks() const { return has_modelled_blocks_; }

    // The shape of a modelled block in a cell of the given shape key. Null
    // for a unit cube or an unknown block.
    const BlockModel* GetBlockModel(BlockId id, uint8_t shape_key) const;

    // Does `block` attach to the neighbour it looks at through `face`? A
    // block attaches to its own connection group, and to a neighbour whose
    // face towards it is solid when it connects to solid faces.
    bool Connects(BlockId block, BlockId neighbour, BlockFace face) const;

    // The shape key of `block` in a cell whose north (-Z), east (+X), south
    // (+Z) and west (-X) neighbours are given. 0 for a unit cube.
    uint8_t ComputeShapeKey(BlockId block, BlockId north, BlockId east, BlockId south,
                            BlockId west) const;

    // The rank of the block in an LFC fold (BlockDefinition::lod_opacity).
    // Air and unknown blocks rank 0.
    uint8_t GetLodOpacity(BlockId id) const;
    
    // Query methods
    const BlockDefinition* GetDefinition(BlockId id) const;
    const BlockDefinition* GetDefinition(const std::string& name) const;
    BlockId GetBlockId(const std::string& name) const;

    // Check if a block is opaque. Set `face` to a face to check specifically for a face.
    bool IsBlockOpaque(BlockId id, BlockFace face = BlockFace::kCount) const;
    
    // Check if a block ID is valid
    bool IsValidBlockId(BlockId id) const;
    
    // Register builtin blocks
    void RegisterBuiltinBlocks();
    
private:
    std::vector<BlockDefinition> definitions_;
    std::unordered_map<std::string, BlockId> name_to_id_;
    BlockId next_id_ = 1;  // 0 is reserved for Air
    // Index 0 is empty: it is kNoBlockShapeSet.
    std::vector<BlockShapeSet> shape_sets_;
    bool has_modelled_blocks_ = false;
};

// Global registry access
BlockRegistry& GetGlobalBlockRegistry();

MACROMC_REGISTRY_NAMESPACE_END

#endif // MACROMC_REGISTRY_BLOCK_REGISTRY_H
