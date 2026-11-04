/*
 * Created: 2026/11/02
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_GIGAVOXEL_BRIDGE_H
#define MACROMC_GIGAVOXEL_BRIDGE_H

#include <cstdint>
#include <memory>
#include <vector>

#include "core/refcounted.h"
#include "meshing/types.h"
#include "renderer/mi_giga_voxel.h"
#include "renderer/mi_texture.h"

MACROMC_NAMESPACE_BEGIN

// =============================================================================
// Bridge from macromc's CPU meshing output to the renderer-layer GigaVoxel
// format. Shared by macromc_app and 3d_viewer so the conversion and the
// placeholder atlas exist once.
// =============================================================================

// A whole chunk's meshes merged into one vertex/index pair. Indices stay
// subchunk-local: the renderer adds the subchunk vertex base, so a cold/hot
// relocation never rewrites index data. Vertices are position-only;
// triangle_materials concatenates the per-subchunk tables in triangle order.
struct FlattenedChunkMesh {
    std::vector<uint32_t> subchunk_vertex_offsets;
    std::vector<uint32_t> subchunk_index_offsets;
    std::vector<mi::GigaVoxelSubchunkMetadata> subchunk_metadata;
    std::vector<mi::GigaVoxelVertex> vertices;
    std::vector<uint32_t> indices;
    std::vector<uint32_t> triangle_materials;
};

FlattenedChunkMesh FlattenChunkMesh(
    const std::shared_ptr<MACROMC_MESHING_NAMESPACE::VoxelMeshJobResult> & result);

// Placeholder block atlas: solid colors per builtin atlas tile, with the tile
// ids taken from the block registry's named slots. Real atlas baking replaces
// this; dimensions come from the meshing atlas layout constants.
mi::TRef<mi::Texture> BuildPlaceholderAtlas();

MACROMC_NAMESPACE_END

#endif // MACROMC_GIGAVOXEL_BRIDGE_H
