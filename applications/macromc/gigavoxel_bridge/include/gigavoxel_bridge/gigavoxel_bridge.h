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

// Stable opaque ID shared by MacroMC and viewer bring-up. X/Z keep their
// original 24-bit fields; Y occupies the upper 16 bits.
FORCEINLINE mi::GigaVoxelChunkId EncodeGigaVoxelChunkId(
    const MACROMC_WORLD_NAMESPACE::ChunkCoord& c) {
    return (static_cast<mi::GigaVoxelChunkId>(static_cast<uint32_t>(c.x) & 0xFFFFFFu) << 24)
         | (static_cast<mi::GigaVoxelChunkId>(static_cast<uint32_t>(c.y) & 0xFFFFu) << 48)
         |  static_cast<mi::GigaVoxelChunkId>(static_cast<uint32_t>(c.z) & 0xFFFFFFu);
}

FlattenedChunkMesh FlattenChunkMesh(
    const std::shared_ptr<MACROMC_MESHING_NAMESPACE::VoxelMeshJobResult> & result);

// Representative color of one atlas tile as a packed GigaVoxel LFC direct
// color (mi::PackGigaVoxelLFCDirectColor). Building the real atlas updates the
// builtin tiles to their average baked RGB; missing and non-builtin tiles use
// the placeholder gray. The input is the raw meshing triangle_material value:
// its low 16 bits are the tile index and reserved high flag bits are ignored.
uint32_t GetTileRepresentativeDirectColor(uint32_t tile_material);

// LFC flavor of FlattenChunkMesh: same flattened layout, but each triangle
// material is replaced with its tile's representative direct RGB8 color for
// UploadLFC_Async (atlas-free LFC shading). FlattenChunkMesh and the VC/TFC
// paths keep emitting atlas tile indices.
FlattenedChunkMesh FlattenLFCMesh(
    const std::shared_ptr<MACROMC_MESHING_NAMESPACE::VoxelMeshJobResult> & result);

// Placeholder block atlas: solid colors per builtin atlas tile, with the tile
// ids taken from the block registry's named slots. Real atlas baking replaces
// this; dimensions come from the meshing atlas layout constants.
mi::TRef<mi::Texture> BuildPlaceholderAtlas();

// Bake the real block atlas from the vanilla textures extracted under
// applications/macromc/assets/textures/blocks (resource-relative path; see
// TextureLoader / Infra resource lookup). Same 4096x4096 RGBA8 single-mip
// layout as the placeholder. Grass top and the grass side overlay are tinted
// with the vanilla plains green; the grass side composes the untinted base
// with the tinted overlay; water_still bakes its first animation frame with
// the PNG alpha preserved. Tiles whose assets are missing or invalid keep the
// placeholder colors, with a warning.
mi::TRef<mi::Texture> BuildBlockAtlas();

MACROMC_NAMESPACE_END

#endif // MACROMC_GIGAVOXEL_BRIDGE_H
