/*
 * Created: 2026/11/02
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "gigavoxel_bridge/gigavoxel_bridge.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <filesystem>
#include <optional>
#include <ranges>
#include <utility>
#include <vector>

#include "core/infra.h"
#include "core/pixel_format.h"
#include "registry/atlas_tiles.h"
#include "util/texture_loader.h"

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
// shared with BlockRegistry, not by raw indices. The real atlas baker uses
// these as the fallback for tiles whose source PNG is missing.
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
        {MACROMC_REGISTRY_NAMESPACE::AtlasTiles::kSandstoneTop, {216, 203, 155, 255}},
        {MACROMC_REGISTRY_NAMESPACE::AtlasTiles::kSandstoneSide, {213, 200, 152, 255}},
        {MACROMC_REGISTRY_NAMESPACE::AtlasTiles::kSandstoneBottom, {223, 211, 164, 255}},
        {MACROMC_REGISTRY_NAMESPACE::AtlasTiles::kOakLog, {109, 85, 50, 255}},
        {MACROMC_REGISTRY_NAMESPACE::AtlasTiles::kOakLogTop, {151, 121, 73, 255}},
        {MACROMC_REGISTRY_NAMESPACE::AtlasTiles::kOakLeaves, {67, 95, 26, 255}},
        {MACROMC_REGISTRY_NAMESPACE::AtlasTiles::kGlass, {190, 215, 225, 255}},
        {MACROMC_REGISTRY_NAMESPACE::AtlasTiles::kWhiteStainedGlass, {255, 255, 255, 128}},
    }};

constexpr Color kDefaultTileColor {128, 128, 128, 255};

auto MakePlaceholderDirectColors() {
    std::array<Color, MACROMC_REGISTRY_NAMESPACE::AtlasTiles::kBuiltinTileCount> colors;
    colors.fill(kDefaultTileColor);
    for (const auto & entry : kBuiltinTileColors) colors[entry.tile] = entry.color;
    return colors;
}

// Atlas baking publishes representative colors before any LFC worker starts.
// Afterwards this table is read-only and shared by all generation workers.
auto g_direct_tile_colors = MakePlaceholderDirectColors();

Color LookupTileColor(uint16_t tile) {
    for (const auto & entry : kBuiltinTileColors) {
        if (entry.tile == tile) return entry.color;
    }
    return kDefaultTileColor;
}

} // namespace

FlattenedChunkMesh FlattenChunkMesh(
    const std::shared_ptr<MACROMC_MESHING_NAMESPACE::VoxelMeshJobResult> & result) {
    FlattenedChunkMesh out;
    if (!result) return out;
    for (const auto & [subchunk_index, sub] : std::views::enumerate(result->subchunk_meshes)) {
        if (sub.IsEmpty()) continue;
        out.subchunk_vertex_offsets.push_back(static_cast<uint32_t>(out.vertices.size()));
        out.subchunk_index_offsets.push_back(static_cast<uint32_t>(out.indices.size()));
        mi::GigaVoxelSubchunkMetadata metadata {static_cast<uint32_t>(subchunk_index), sub.opaque};
        // The triangles of a mesh are stored by block class, in BlockClass
        // order. The renderer splits them into its draw groups: the opaque and
        // the masked triangles go into the depth buffer, the others follow.
        metadata.triangle_groups = {
            sub.GetTriangleCount(BlockClass::kMaskedSolid),
            sub.GetTriangleCount(BlockClass::kTranslucentSolid),
            sub.GetTriangleCount(BlockClass::kLiquid)};
        out.subchunk_metadata.push_back(metadata);
        for (const auto & v : sub.vertices) out.vertices.push_back(ToGigaVoxelVertex(v));
        for (auto index : sub.indices) out.indices.push_back(index);
        assert(sub.triangle_materials.size() == sub.indices.size() / 3
               && "subchunk triangle material table must be parallel to its index buffer");
        for (auto material : sub.triangle_materials) out.triangle_materials.push_back(material);
    }
    return out;
}

uint32_t GetTileRepresentativeDirectColor(uint32_t tile_material) {
    // The meshing material's low 16 bits are the atlas tile index; the high
    // half holds reserved material flags that do not affect the color.
    const uint16_t tile = static_cast<uint16_t>(tile_material & 0xFFFFu);
    const Color color = tile < g_direct_tile_colors.size()
        ? g_direct_tile_colors[tile] : kDefaultTileColor;
    return mi::PackGigaVoxelLFCDirectColor(color.r, color.g, color.b, true);
}

FlattenedChunkMesh FlattenLFCMesh(
    const std::shared_ptr<MACROMC_MESHING_NAMESPACE::VoxelMeshJobResult> & result) {
    // Same layout as the VC/TFC flattening; only the material payload differs,
    // so reuse FlattenChunkMesh and rewrite the material table in place.
    FlattenedChunkMesh out = FlattenChunkMesh(result);
    for (auto & material : out.triangle_materials) {
        material = GetTileRepresentativeDirectColor(material);
    }
    // Non-liquid triangles stay in the binary draw. Liquid keeps its suffix so
    // the same surface resolve, reflection and refraction passes run for LFC.
    for (auto & metadata : out.subchunk_metadata) {
        const uint32_t liquid = metadata.triangle_groups.liquid;
        metadata.opaque = liquid == 0;
        metadata.triangle_groups = {0, 0, liquid};
    }
    return out;
}

mi::TRef<mi::Texture> BuildPlaceholderAtlas() {
    g_direct_tile_colors = MakePlaceholderDirectColors();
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

// =============================================================================
// Real atlas baking from the extracted vanilla block textures
// =============================================================================

namespace {

// Vanilla plains biome grass tint (grass colormap lookup, sRGB 0x91BD59).
// grass_block_top is grayscale and grass_block_side_overlay is a grayscale
// overlay; both get multiplied by this color at bake time.
constexpr uint32_t kGrassTint = 0x91BD59u;

// Vanilla plains biome foliage tint (foliage colormap lookup, sRGB 0x77AB2F).
// oak_leaves is grayscale with an alpha mask and gets multiplied by this color
// at bake time.
constexpr uint32_t kFoliageTint = 0x77AB2Fu;

// Vanilla plains biome water color (the water color of the biome, sRGB 0x3F76E4).
// water_still is grayscale with a per-texel alpha; its RGB gets multiplied by
// this color at bake time and the alpha is kept: the liquid layer composites
// the tile by it.
constexpr uint32_t kWaterTint = 0x3F76E4u;

// Resource-relative directory of the extracted vanilla block PNGs. Resolved
// against Infra's resource directory: the source tree via MI_PROJECT_ROOT in
// Debug / RelWithDebInfo, and the add_resources copy under <build>/resources
// in Release. Keep in sync with the add_resources glob in
// applications/macromc/CMakeLists.txt.
constexpr const char * kBlockTextureResourceDir = "applications/macromc/assets/textures/blocks";

// A decoded block texture: top-down rows (PNG order), straight (non-premultiplied) RGBA.
struct RGBAImage {
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint8_t> rgba;
};

// Decode one block PNG into an RGBAImage. Handles the channel variants stb
// produces for vanilla assets: grayscale (grass top), gray+alpha, RGB (palette
// expanded, alpha padded) and RGBA. Returns nullopt when missing / unreadable;
// TextureLoader::LoadFromFile has already logged the detailed reason then.
std::optional<RGBAImage> LoadBlockPNG(const char * file_name) {
    const std::filesystem::path path = std::filesystem::path(kBlockTextureResourceDir) / file_name;
    auto texture = mi::TextureLoader::LoadFromFile(file_name, path);
    if (!texture.Raw()) return std::nullopt;

    const uint32_t num_channels = mi::GetPixelFormatNumChannels(texture->GetFormat());
    if (mi::GetPixelFormatNumBytesPerChannel(texture->GetFormat()) != 1
        || (num_channels != 1 && num_channels != 2 && num_channels != 4)) {
        MI_WARN("MacroMC atlas: {} has an unsupported pixel format ({} channels); "
                "expected 8-bit gray / gray+alpha / RGBA.",
                file_name, num_channels);
        return std::nullopt;
    }

    RGBAImage image;
    image.width = texture->GetWidth();
    image.height = texture->GetHeight();
    image.rgba.resize(static_cast<size_t>(image.width) * image.height * 4);
    const auto & src = texture->GetBinary();
    const size_t texel_count = static_cast<size_t>(image.width) * image.height;
    for (size_t i = 0; i < texel_count; ++i) {
        const uint8_t * p = src.data() + i * num_channels;
        uint8_t * q = image.rgba.data() + i * 4;
        switch (num_channels) {
            case 1:  // grayscale
                q[0] = q[1] = q[2] = p[0];
                q[3] = 255;
                break;
            case 2:  // grayscale + alpha
                q[0] = q[1] = q[2] = p[0];
                q[3] = p[1];
                break;
            default:  // RGBA
                q[0] = p[0];
                q[1] = p[1];
                q[2] = p[2];
                q[3] = p[3];
                break;
        }
    }
    return image;
}

// Multiply RGB by an sRGB tint color (vanilla colormap multiply), keep alpha.
void TintImage(RGBAImage & image, uint32_t tint) {
    const uint8_t tr = static_cast<uint8_t>((tint >> 16) & 0xFFu);
    const uint8_t tg = static_cast<uint8_t>((tint >> 8) & 0xFFu);
    const uint8_t tb = static_cast<uint8_t>(tint & 0xFFu);
    for (size_t i = 0; i < image.rgba.size() / 4; ++i) {
        uint8_t * q = image.rgba.data() + i * 4;
        q[0] = static_cast<uint8_t>((static_cast<uint16_t>(q[0]) * tr + 127) / 255);
        q[1] = static_cast<uint8_t>((static_cast<uint16_t>(q[1]) * tg + 127) / 255);
        q[2] = static_cast<uint8_t>((static_cast<uint16_t>(q[2]) * tb + 127) / 255);
    }
}

// Composite `overlay` over `base` with straight alpha, tinting only the overlay
// RGB (vanilla grass side: untinted dirt base + tinted grayscale overlay).
// Vanilla assets are 16x16 and aligned; sizes are validated by the caller.
void OverlayImage(RGBAImage & base, const RGBAImage & overlay, uint32_t tint) {
    assert(base.width == overlay.width && base.height == overlay.height);
    const size_t texel_count = static_cast<size_t>(base.width) * base.height;
    const uint8_t tr = static_cast<uint8_t>((tint >> 16) & 0xFFu);
    const uint8_t tg = static_cast<uint8_t>((tint >> 8) & 0xFFu);
    const uint8_t tb = static_cast<uint8_t>(tint & 0xFFu);
    for (size_t i = 0; i < texel_count; ++i) {
        const uint8_t * o = overlay.rgba.data() + i * 4;
        uint8_t * b = base.rgba.data() + i * 4;
        // Tinted overlay color; premultiplied by overlay alpha for the blend.
        const uint16_t or_ = (static_cast<uint16_t>(o[0]) * tr + 127) / 255;
        const uint16_t og = (static_cast<uint16_t>(o[1]) * tg + 127) / 255;
        const uint16_t ob = (static_cast<uint16_t>(o[2]) * tb + 127) / 255;
        const uint16_t oa = o[3];
        const uint16_t inv = 255 - oa;
        // 'over' with straight alpha. Vanilla side bases are opaque, so the
        // result alpha stays 255; the general form keeps it correct otherwise.
        const uint32_t out_a = oa + (static_cast<uint32_t>(b[3]) * inv + 127) / 255;
        for (int c = 0; c < 3; ++c) {
            const uint16_t oc = c == 0 ? or_ : (c == 1 ? og : ob);
            const uint32_t v = static_cast<uint32_t>(oc) * oa
                             + (static_cast<uint32_t>(b[c]) * static_cast<uint32_t>(b[3]) * inv
                                + 127) / 255;
            b[c] = out_a == 0 ? 0 : static_cast<uint8_t>((v + out_a / 2) / out_a);
        }
        b[3] = static_cast<uint8_t>(out_a);
    }
}

// Crop the top `rows` rows (animated strips stack frames top-down, so frame 0
// is the topmost 16x16 block).
RGBAImage CropTopRows(const RGBAImage & image, uint32_t rows) {
    RGBAImage out;
    out.width = image.width;
    out.height = rows;
    out.rgba.assign(image.rgba.begin(), image.rgba.begin() + static_cast<size_t>(image.width) * rows * 4);
    return out;
}

} // namespace

mi::TRef<mi::Texture> BuildBlockAtlas() {
    g_direct_tile_colors = MakePlaceholderDirectColors();
    namespace reg = MACROMC_REGISTRY_NAMESPACE;
    using MACROMC_MESHING_NAMESPACE::kAtlasTileTexelSize;
    using MACROMC_MESHING_NAMESPACE::kAtlasTilesPerRow;

    // Same layout and upload path as the placeholder atlas: one RGBA8 4096x4096
    // layer with a single mip (the shader samples with PointWrapSampler, so no
    // additional mips are ever requested).
    auto atlas = mi::Texture::Create(mi::PixelFormatType::kR8G8B8A8_UNORM,
        MACROMC_MESHING_NAMESPACE::kAtlasWidthTexels,
        MACROMC_MESHING_NAMESPACE::kAtlasHeightTexels, 1, 1);
    atlas->SetName("GigaVoxelAtlasVanilla");
    auto & data = atlas->GetBinaryMutable();
    const uint32_t atlas_width = atlas->GetWidth();

    // Stray indices outside the baked tiles stay the neutral default, exactly
    // like the placeholder atlas.
    for (uint32_t y = 0; y < atlas->GetHeight(); ++y) {
        for (uint32_t x = 0; x < atlas_width; ++x) {
            const size_t offset = (static_cast<size_t>(y) * atlas_width + x) * 4;
            data[offset + 0] = kDefaultTileColor.r;
            data[offset + 1] = kDefaultTileColor.g;
            data[offset + 2] = kDefaultTileColor.b;
            data[offset + 3] = kDefaultTileColor.a;
        }
    }

    // Blit a validated 16x16 top-down image into tile `tile`. PNG rows are
    // top-down while the shader's tile V axis points up (V = +Y on vertical
    // faces and V = 0 is the tile's bottom edge), so each tile is flipped
    // vertically here.
    const auto blit_tile = [&](uint16_t tile, const RGBAImage & image) {
        assert(image.width == kAtlasTileTexelSize && image.height == kAtlasTileTexelSize);
        const uint32_t tile_x = tile % kAtlasTilesPerRow;
        const uint32_t tile_y = tile / kAtlasTilesPerRow;
        uint64_t color_sum[3] {};
        uint32_t color_count = 0;
        for (uint32_t dy = 0; dy < kAtlasTileTexelSize; ++dy) {
            const uint32_t src_row = kAtlasTileTexelSize - 1 - dy;  // vertical flip
            for (uint32_t dx = 0; dx < kAtlasTileTexelSize; ++dx) {
                const size_t src = (static_cast<size_t>(src_row) * image.width + dx) * 4;
                const size_t dst = (static_cast<size_t>(tile_y * kAtlasTileTexelSize + dy)
                                        * atlas_width + tile_x * kAtlasTileTexelSize + dx) * 4;
                for (uint32_t channel = 0; channel < 3; ++channel) {
                    data[dst + channel] = image.rgba[src + channel];
                }
                data[dst + 3] = image.rgba[src + 3];
                // The representative color is that of the texels a cutout keeps.
                if (image.rgba[src + 3] >= 128) {
                    for (uint32_t channel = 0; channel < 3; ++channel) {
                        color_sum[channel] += image.rgba[src + channel];
                    }
                    ++color_count;
                }
            }
        }
        if (tile < g_direct_tile_colors.size()) {
            const uint32_t divisor = std::max(color_count, 1u);
            g_direct_tile_colors[tile] = {
                static_cast<uint8_t>((color_sum[0] + divisor / 2) / divisor),
                static_cast<uint8_t>((color_sum[1] + divisor / 2) / divisor),
                static_cast<uint8_t>((color_sum[2] + divisor / 2) / divisor), 255
            };
        }
    };

    // Fallback for tiles whose assets are missing or invalid: placeholder
    // color plus a warning naming the tile.
    const auto fallback = [&](uint16_t tile, const char * what) {
    const Color color = LookupTileColor(tile);
    if (tile < g_direct_tile_colors.size()) g_direct_tile_colors[tile] = color;
    const uint32_t tile_x = tile % kAtlasTilesPerRow;

        const uint32_t tile_y = tile / kAtlasTilesPerRow;
        for (uint32_t dy = 0; dy < kAtlasTileTexelSize; ++dy) {
            for (uint32_t dx = 0; dx < kAtlasTileTexelSize; ++dx) {
                const size_t offset = (static_cast<size_t>(tile_y * kAtlasTileTexelSize + dy)
                                           * atlas_width + tile_x * kAtlasTileTexelSize + dx) * 4;
                data[offset + 0] = color.r;
                data[offset + 1] = color.g;
                data[offset + 2] = color.b;
                data[offset + 3] = color.a;
            }
        }
        MI_WARN("MacroMC atlas: {} unavailable; tile {} falls back to the placeholder color.",
                what, static_cast<uint32_t>(tile));
    };

    // Load and validate a plain 16x16 tile; blits or falls back.
    const auto bake_direct = [&](uint16_t tile, const char * file_name) {
        auto image = LoadBlockPNG(file_name);
        if (image && image->width == kAtlasTileTexelSize && image->height == kAtlasTileTexelSize) {
            blit_tile(tile, *image);
        } else {
            if (image) {
                MI_WARN("MacroMC atlas: {} is {}x{}, expected {}x{}; tile {} uses the placeholder.",
                        file_name, image->width, image->height, kAtlasTileTexelSize,
                        kAtlasTileTexelSize, static_cast<uint32_t>(tile));
            }
            fallback(tile, file_name);
        }
    };

    // Untinted vanilla textures map straight onto their tiles.
    bake_direct(reg::AtlasTiles::kStone, "stone.png");
    bake_direct(reg::AtlasTiles::kDirt, "dirt.png");
    bake_direct(reg::AtlasTiles::kBedrock, "bedrock.png");
    bake_direct(reg::AtlasTiles::kSand, "sand.png");
    bake_direct(reg::AtlasTiles::kSnow, "snow.png");
    bake_direct(reg::AtlasTiles::kSandstoneTop, "sandstone_top.png");
    bake_direct(reg::AtlasTiles::kSandstoneSide, "sandstone.png");
    bake_direct(reg::AtlasTiles::kSandstoneBottom, "sandstone_bottom.png");
    bake_direct(reg::AtlasTiles::kOakLog, "oak_log.png");
    bake_direct(reg::AtlasTiles::kOakLogTop, "oak_log_top.png");
    // The oak fence is made of planks.
    bake_direct(reg::AtlasTiles::kOakPlanks, "oak_planks.png");
    // Glass: the per-texel alpha is kept, and the masked raster pass and the
    // RT any-hit shaders cut the texels below the alpha threshold.
    bake_direct(reg::AtlasTiles::kGlass, "glass.png");
    // Stained glass uses the same straight RGBA source path; the translucent
    // pass blends its fractional alpha instead of applying a cutout.
    bake_direct(reg::AtlasTiles::kWhiteStainedGlass, "white_stained_glass.png");

    // Oak leaves: grayscale cutout texture with the plains foliage tint. The
    // per-texel alpha is kept; the VC raster pass and the RT any-hit shaders
    // cut the texels below the alpha threshold.
    if (auto oak_leaves = LoadBlockPNG("oak_leaves.png");
        oak_leaves && oak_leaves->width == kAtlasTileTexelSize
        && oak_leaves->height == kAtlasTileTexelSize) {
        TintImage(*oak_leaves, kFoliageTint);
        blit_tile(reg::AtlasTiles::kOakLeaves, *oak_leaves);
    } else {
        if (oak_leaves) {
            MI_WARN("MacroMC atlas: oak_leaves.png is {}x{}, expected {}x{}.",
                    oak_leaves->width, oak_leaves->height, kAtlasTileTexelSize,
                    kAtlasTileTexelSize);
        }
        fallback(reg::AtlasTiles::kOakLeaves, "oak_leaves.png");
    }

    // Grass top: grayscale texture multiplied by the plains grass tint.
    if (auto grass_top = LoadBlockPNG("grass_block_top.png");
        grass_top && grass_top->width == kAtlasTileTexelSize
        && grass_top->height == kAtlasTileTexelSize) {
        TintImage(*grass_top, kGrassTint);
        blit_tile(reg::AtlasTiles::kGrassTop, *grass_top);
    } else {
        if (grass_top) {
            MI_WARN("MacroMC atlas: grass_block_top.png is {}x{}, expected {}x{}.",
                    grass_top->width, grass_top->height, kAtlasTileTexelSize, kAtlasTileTexelSize);
        }
        fallback(reg::AtlasTiles::kGrassTop, "grass_block_top.png");
    }

    // Grass side: untinted dirt base with the tinted grayscale overlay
    // composited over it (vanilla renders side = base + tinted overlay).
    auto grass_side = LoadBlockPNG("grass_block_side.png");
    auto grass_overlay = LoadBlockPNG("grass_block_side_overlay.png");
    if (grass_side && grass_overlay
        && grass_side->width == kAtlasTileTexelSize && grass_side->height == kAtlasTileTexelSize
        && grass_overlay->width == kAtlasTileTexelSize
        && grass_overlay->height == kAtlasTileTexelSize) {
        OverlayImage(*grass_side, *grass_overlay, kGrassTint);
        blit_tile(reg::AtlasTiles::kGrassSide, *grass_side);
    } else {
        fallback(reg::AtlasTiles::kGrassSide, "grass_block_side(+overlay).png");
    }

    // Water: an animated vertical strip (16x(16*N)); bake frame 0 (the top
    // 16x16 rows), tinted. The PNG carries a per-texel alpha which is
    // preserved as-is: it is the coverage of the liquid layer.
    if (auto water = LoadBlockPNG("water_still.png");
        water && water->width == kAtlasTileTexelSize
        && water->height >= kAtlasTileTexelSize
        && water->height % kAtlasTileTexelSize == 0) {
        RGBAImage frame = CropTopRows(*water, kAtlasTileTexelSize);
        TintImage(frame, kWaterTint);
        blit_tile(reg::AtlasTiles::kWater, frame);
    } else {
        if (water) {
            MI_WARN("MacroMC atlas: water_still.png is {}x{}, expected 16x(16*N).",
                    water->width, water->height);
        }
        fallback(reg::AtlasTiles::kWater, "water_still.png");
    }

    // kLegacyGrass has no vanilla source; it keeps the placeholder color.

    atlas->UpdateOnDevice();
    atlas->ConvertToBindless();
    return atlas;
}

MACROMC_NAMESPACE_END
