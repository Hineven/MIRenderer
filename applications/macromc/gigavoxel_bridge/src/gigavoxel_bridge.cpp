/*
 * Created: 2026/11/02
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "gigavoxel_bridge/gigavoxel_bridge.h"

#include <array>
#include <cassert>
#include <cstddef>
#include <ranges>
#include <utility>

#include "core/pixel_format.h"
#include "registry/atlas_tiles.h"

MACROMC_NAMESPACE_BEGIN

namespace {

// meshing/types.h and SharedGigaVoxel.hlsl each define the atlas grid width;
// the vertex UV derivation and the shader tile mapping must agree.
static_assert(MACROMC_MESHING_NAMESPACE::kAtlasTilesPerRow ==
                  GIGA_VOXEL_ATLAS_TILES_PER_ROW,
              "Atlas tiles-per-row differs between meshing/types.h and SharedGigaVoxel.hlsl");

mi::GigaVoxelVertex ToGigaVoxelVertex(const MACROMC_MESHING_NAMESPACE::VoxelVertex & v) {
    mi::GigaVoxelVertex out;
    out.position = v.position;
    return out;
}

struct Color {
    uint8_t r, g, b, a;
};

struct NamedTileColor {
    uint16_t tile;
    Color color;
};

// Placeholder colors for the builtin atlas tiles. Keyed by the named tile ids
// shared with BlockRegistry, not by raw indices.
constexpr std::array<NamedTileColor, MACROMC_REGISTRY_NAMESPACE::AtlasTiles::kBuiltinTileCount>
    kBuiltinTileColors = {{
        {MACROMC_REGISTRY_NAMESPACE::AtlasTiles::kStone, {128, 128, 128, 255}},
        {MACROMC_REGISTRY_NAMESPACE::AtlasTiles::kDirt, {120, 80, 50, 255}},
        {MACROMC_REGISTRY_NAMESPACE::AtlasTiles::kLegacyGrass, {90, 160, 70, 255}},
        {MACROMC_REGISTRY_NAMESPACE::AtlasTiles::kBedrock, {40, 40, 40, 255}},
        {MACROMC_REGISTRY_NAMESPACE::AtlasTiles::kSand, {220, 200, 140, 255}},
        {MACROMC_REGISTRY_NAMESPACE::AtlasTiles::kWater, {60, 110, 200, 255}},
        {MACROMC_REGISTRY_NAMESPACE::AtlasTiles::kGrassTop, {110, 180, 80, 255}},
        {MACROMC_REGISTRY_NAMESPACE::AtlasTiles::kGrassSide, {130, 100, 60, 255}},
        {MACROMC_REGISTRY_NAMESPACE::AtlasTiles::kSnow, {235, 240, 245, 255}},
        {MACROMC_REGISTRY_NAMESPACE::AtlasTiles::kSandstone, {190, 160, 100, 255}},
    }};

constexpr Color kDefaultTileColor {128, 128, 128, 255};

} // namespace

FlattenedChunkMesh FlattenChunkMesh(
    const std::shared_ptr<MACROMC_MESHING_NAMESPACE::VoxelMeshJobResult> & result) {
    FlattenedChunkMesh out;
    if (!result) return out;
    for (const auto & [subchunk_index, sub] : std::views::enumerate(result->subchunk_meshes)) {
        if (sub.IsEmpty()) continue;
        out.subchunk_vertex_offsets.push_back(static_cast<uint32_t>(out.vertices.size()));
        out.subchunk_index_offsets.push_back(static_cast<uint32_t>(out.indices.size()));
        out.subchunk_metadata.emplace_back(static_cast<uint32_t>(subchunk_index), sub.opaque);
        for (const auto & v : sub.vertices) out.vertices.push_back(ToGigaVoxelVertex(v));
        for (auto index : sub.indices) out.indices.push_back(index);
        assert(sub.triangle_materials.size() == sub.indices.size() / 3
               && "subchunk triangle material table must be parallel to its index buffer");
        for (auto material : sub.triangle_materials) out.triangle_materials.push_back(material);
    }
    return out;
}

mi::TRef<mi::Texture> BuildPlaceholderAtlas() {
    auto atlas = mi::Texture::Create(mi::PixelFormatType::kR8G8B8A8_UNORM,
        MACROMC_MESHING_NAMESPACE::kAtlasWidthTexels,
        MACROMC_MESHING_NAMESPACE::kAtlasHeightTexels, 1, 1);
    atlas->SetName("GigaVoxelAtlasPlaceholder");

    // The constructor pre-allocates a zero-filled CPU mirror; GetBinaryMutable
    // marks it as meaningful data and dirty for upload.
    auto & data = atlas->GetBinaryMutable();
    const uint32_t atlas_width = atlas->GetWidth();
    const uint32_t tile_size = MACROMC_MESHING_NAMESPACE::kAtlasTileTexelSize;
    const uint32_t tiles_per_row = MACROMC_MESHING_NAMESPACE::kAtlasTilesPerRow;

    auto paint_tile = [&](uint16_t tile_index, Color color) {
        const uint32_t tile_x = tile_index % tiles_per_row;
        const uint32_t tile_y = tile_index / tiles_per_row;
        for (uint32_t dy = 0; dy < tile_size; ++dy) {
            for (uint32_t dx = 0; dx < tile_size; ++dx) {
                const uint32_t x = tile_x * tile_size + dx;
                const uint32_t y = tile_y * tile_size + dy;
                const size_t offset = (static_cast<size_t>(y) * atlas_width + x) * 4;
                data[offset + 0] = color.r;
                data[offset + 1] = color.g;
                data[offset + 2] = color.b;
                data[offset + 3] = color.a;
            }
        }
    };

    // Unassigned tiles get the default color so stray indices stay sane.
    for (uint32_t y = 0; y < atlas->GetHeight(); ++y) {
        for (uint32_t x = 0; x < atlas_width; ++x) {
            const size_t offset = (static_cast<size_t>(y) * atlas_width + x) * 4;
            data[offset + 0] = kDefaultTileColor.r;
            data[offset + 1] = kDefaultTileColor.g;
            data[offset + 2] = kDefaultTileColor.b;
            data[offset + 3] = kDefaultTileColor.a;
        }
    }
    for (const auto & entry : kBuiltinTileColors) {
        paint_tile(entry.tile, entry.color);
    }

    atlas->UpdateOnDevice();
    atlas->ConvertToBindless();
    return atlas;
}

MACROMC_NAMESPACE_END
