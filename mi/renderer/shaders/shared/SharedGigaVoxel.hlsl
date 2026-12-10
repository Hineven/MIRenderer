// This file is shared between shaders and C++ code.
#ifndef MI_RENDERER_SHADERS_SHARED_GIGA_VOXEL_HLSL
#define MI_RENDERER_SHADERS_SHARED_GIGA_VOXEL_HLSL
#include "SharedCommon.hlsl"

MI_SHARED_HLSL_BEGIN

// =============================================================================
// GigaVoxel device-side header (per-asset).
//
// One GigaVoxel asset occupies a single bindless slot in the
// DeviceBindlessResourceAllocator; this header (stored in the
// GigaVoxelHeaderBuffer, indexed by the slot) carries the asset-level
// block-texture atlas bindless index (the atlas is process-global, shared by
// ALL GigaVoxel assets, like an MC resource pack). Per-chunk geometry
// addressing lives in GigaVoxelChunkHeader (one row per chunk, indexed by a
// global chunk index).
// =============================================================================
struct GigaVoxelHeader {
    uint AtlasBindlessIndex;  // Bindless descriptor index of the global block atlas (SRV)
    uint3 _Padding;
};

// =============================================================================
// GigaVoxelChunkHeader (per-chunk, geometry addressing + world placement).
//
// One row per chunk, stored in the global GigaVoxelChunkHeaderBuffer (owned by
// GigaVoxelGeometryHeap), indexed by a stable global chunk index assigned at
// AllocateChunk time. This is what lets a visibility-buffer pixel / RT hit
// recover the chunk's vertex/index span in the global uber buffers from just a
// chunk index — the RT instance_custom_index low 16 bits carry the
// chunk_header_index ([RTHeaderIndex:8][chunk_header_index:16], see
// GigaVoxelInstanceRTHeader below), and the visibility-buffer payload y stores
// the same global chunk index.
//
// Offsets follow the same convention as elsewhere:
//   - VertexOffset is measured in elements (sizeof(GigaVoxelVertex) units).
//   - IndexOffset  is measured in elements (sizeof(uint32) units).
//
// ChunkOrigin is the chunk-local -> world translation: vertices are stored in
// CHUNK-LOCAL space (origin at the chunk's min corner), and ChunkOrigin is the
// world position of that corner. The RT path gets this automatically via
// ObjectToWorld3x4() (the per-chunk TLAS instance transform); the raster /
// visibility path reads the DrawItemId-indexed GigaVoxelChunkBaseTransform.
//
// Atlas is intentionally NOT here: the block atlas is process-global (one
// MC-resource-pack), carried per-asset in GigaVoxelHeader.AtlasBindlessIndex.
// =============================================================================
struct GigaVoxelChunkHeader {
    uint VertexOffset;        // Offset into the vertex uber buffer (in elements)
    uint IndexOffset;         // Offset into the index  uber buffer (in elements)
    uint VertexCount;
    uint IndexCount;
    float3 ChunkOrigin;       // World position of the chunk's local-space origin
    // Offset (in elements) into the per-chunk non-empty subchunk metadata list,
    // and count of entries (23 + 9 bits; a chunk has at most 16 subchunks).
    uint NonEmptySubchunkMetadataListOffset_Count;
    // Offset (in elements) into the global per-triangle material table
    // (GigaVoxelMaterialBuffer). Triangle i of this chunk reads entry
    // MaterialTableOffset + i. The table lives in chunk index-buffer order, so
    // the raster path uses MaterialTableOffset + PrimitiveIndex and the RT path
    // uses MaterialTableOffset + SubchunkIndexOffset/3 + PrimitiveIndex.
    uint MaterialTableOffset;
    // 0: atlas tile entries. 1: direct RGB8 + opaque flag (LFC).
    uint MaterialMode;
};

struct GigaVoxelChunkBaseTransform {
#ifdef __cplusplus
    glm::mat4x3 ToBaseTransform;
#else
    float3x4 ToBaseTransform;
#endif
    int3 WorldBase;
    uint ChunkHeaderIndex;
};
#ifdef __cplusplus
static_assert(sizeof(GigaVoxelChunkBaseTransform) == 64);
#else
float3x4 GetGigaVoxelChunkToRenderTransform(
    GigaVoxelChunkBaseTransform Transform, int3 RenderBase) {
    float3x4 Result = Transform.ToBaseTransform;
    const float3 Delta = float3(Transform.WorldBase - RenderBase);
    Result[0][3] += Delta.x;
    Result[1][3] += Delta.y;
    Result[2][3] += Delta.z;
    return Result;
}

// Legacy GI and shading consumers still request absolute world positions.
// RenderSpace users must use GetGigaVoxelChunkToRenderTransform instead.
float3x4 GetGigaVoxelChunkToWorldTransform(GigaVoxelChunkBaseTransform Transform) {
    float3x4 Result = Transform.ToBaseTransform;
    const float3 Base = float3(Transform.WorldBase);
    Result[0][3] += Base.x;
    Result[1][3] += Base.y;
    Result[2][3] += Base.z;
    return Result;
}
#endif

#define GIGA_VOXEL_MATERIAL_MODE_ATLAS 0u
#define GIGA_VOXEL_MATERIAL_MODE_DIRECT_RGB8 1u
#define GIGA_VOXEL_DIRECT_COLOR_OPAQUE_MASK 0x80000000u

#ifdef __cplusplus
static_assert(sizeof(GigaVoxelChunkHeader) == 40);
#endif

// A 32x32x64 chunk has 16 subchunks. The packed count field remains 9 bits so
// the GPU layout is unchanged by the chunk-size migration.
#define GIGA_VOXEL_MAX_SUBCHUNKS_PER_CHUNK 16u

// The third word of the binding row of a GigaVoxel raster draw (the
// RenderableIndexAndChunkIndexBuffer.z the vertex shader reads) packs two
// values: the subchunk, an index into the chunk's subchunk metadata list, in
// the low bits, and the first triangle of the drawn range above them. A draw
// covers one range, so its primitive id counts from that triangle.
#define GIGA_VOXEL_DRAW_BINDING_SUBCHUNK_BITS 4u
#define GIGA_VOXEL_DRAW_BINDING_SUBCHUNK_MASK 0xFu

FORCEINLINE uint PackNonEmptySubchunkMetadataListOffset_Count(uint Offset, uint Count) {
    return ((Count & 0x1FFu) << 23) | (Offset & 0x7FFFFFu);
}
#ifndef __cplusplus
void UnpackNonEmptySubchunkMetadataListOffset_Count(uint Packed, out uint Offset, out uint Count) {
    Offset = Packed & 0x7FFFFFu;
    Count  = (Packed >> 23) & 0x1FFu;
}
#endif

// =============================================================================
// Block atlas layout. Mirrors macromc::meshing::kAtlasTilesPerRow (see
// applications/macromc/meshing/include/meshing/types.h); the atlas dimensions
// and the per-tile UV extent are derived from this, never written out by hand.
// =============================================================================
#define GIGA_VOXEL_ATLAS_TILES_PER_ROW 256u
#define GIGA_VOXEL_ATLAS_TILE_UV_EXTENT (1.0f / float(GIGA_VOXEL_ATLAS_TILES_PER_ROW))

// =============================================================================
// GigaVoxelVertex: GPU-friendly vertex format for VC (Vanilla Chunk) geometry.
//
// Position only: the normal comes from the triangle winding and the material
// from the per-triangle table (GigaVoxelMaterialBuffer), so one spatial
// position is one vertex shared by every triangle touching it.
//
// Positions are chunk-local (origin = the chunk's min corner); world position
// = ChunkOrigin + position, carried by the TLAS instance transform in RT and
// by the DrawItem transform row in the raster / visibility path.
//
// Atlas UV: the vertex carries no UV. A greedy quad tiles exactly one atlas
// tile per block, so the tile-local coordinate is derived from the chunk-local
// position and the face normal at shading time (GigaVoxelFaceTileUV); the tile
// origin comes from the per-triangle material entry. This keeps the tiling
// phase identical no matter how blocks were merged into quads.
// =============================================================================
struct GigaVoxelVertex {
    float3 position;        // chunk-local vertex position (meters; world = ChunkOrigin + position)
};

// =============================================================================
// GigaVoxelInstanceRTHeader (per-instance, RT-only side table).
//
// GigaVoxel is the only renderable type that packs type-specific data into the
// RT InstanceCustomIndex: the high 8 bits carry an index into this fixed-size
// (256-entry) side table, owned by the DeviceBindlessResourceAllocator. Each
// entry holds the GigaVoxelInstance's scene-level RenderableIndex (so RT hit
// shaders can still reach scene-level per-renderable buffers like Hash /
// PrevTransform) and the asset-level GigaVoxelIndex (so they can reach
// GigaVoxelHeaderBuffer for the atlas bindless index).
//
// This decouples the RT InstanceCustomIndex contract from every other
// renderable type (StaticMesh / VolumeGrid use the full 24 bits for the plain
// RenderableIndex). The RT shader decode path is:
//   InstanceCustomIndex -> [header_idx:8][chunk_header_idx:16]
//   GigaVoxelInstanceRTHeaderBuffer[header_idx] -> { RenderableIndex, GigaVoxelIndex }
//
// (The visibility-buffer raster path does NOT use this table: it already has
// the RenderableIndex from its per-draw upload and resolves the GigaVoxelIndex
// via RenderableHeaderBuffer[RenderableIndex], as for other renderable types.)
// =============================================================================
struct GigaVoxelInstanceRTHeader {
    uint RenderableIndex;  // -> RenderableHeaderBuffer / Hash / PrevTransform (scene-level)
    uint GigaVoxelIndex;   // -> GigaVoxelHeaderBuffer (asset-level atlas)
};
#ifdef __cplusplus
static_assert(sizeof(GigaVoxelInstanceRTHeader) == 8);
#endif

// Bit layout for the GigaVoxel RT InstanceCustomIndex.
// [GigaVoxelInstanceRTHeaderIndex:8 bits 16-23][chunk_header_index:16 bits 0-15].
// These constants are shared between C++ (packing) and HLSL (unpacking).
#define GIGA_VOXEL_RT_HEADER_INDEX_SHIFT 16u
#define GIGA_VOXEL_RT_HEADER_INDEX_MASK  (0xFFu << GIGA_VOXEL_RT_HEADER_INDEX_SHIFT)
#define GIGA_VOXEL_RT_CHUNK_INDEX_MASK   0xFFFFu

// Metadata for a non-empty 16x16 subchunk within a chunk
struct GigaVoxelChunkNonEmptySubchunkMetadata {
    uint32_t SubchunkVertexOffset;
    uint32_t SubchunkVertexCount;
    uint32_t SubchunkIndexOffset;
    uint32_t SubchunkIndexCount;
//     uint32_t SubchunkY;
//     uint32_t Opaque; // 0 or 1
};

// A pixel that the raster passes of the chunks left empty although the centre
// of the pixel lies on a triangle, with what the pixel is filled with: the
// clip positions of the triangle and the visibility of the pixel. The repair
// is in the Visibility holes section of DrawGigaVoxel.hlsl.
struct GigaVoxelVisibilityHole {
    float4 ClipPosition[3];
    uint4 Visibility;
    uint2 Pixel;
    uint2 _Padding;
};
// The records of one frame. A frame with more holes keeps them.
#define GIGA_VOXEL_MAX_VISIBILITY_HOLES 16384u
#ifdef __cplusplus
static_assert(sizeof(GigaVoxelVisibilityHole) == 80);
#endif

#ifndef __cplusplus
// Decode a GigaVoxel RT InstanceCustomIndex into (header_idx, chunk_idx).
// Shader-only: HLSL `out` parameters have no C++ equivalent.
void DecodeGigaVoxelRTInstanceCustomIndex(uint IC, out uint HeaderIdx, out uint ChunkIdx) {
    HeaderIdx = (IC >> GIGA_VOXEL_RT_HEADER_INDEX_SHIFT) & 0xFFu;
    ChunkIdx  = IC & GIGA_VOXEL_RT_CHUNK_INDEX_MASK;
}

// =============================================================================
// Atlas UV derivation for GigaVoxel block faces.
//
// Vertices carry no per-vertex UV. Blocks are unit cubes and the chunk origin
// is block-aligned, so the tile-local coordinate is a pure function of the
// CHUNK-LOCAL position and the face normal: one atlas tile per block face, with
// the phase independent of how the greedy mesher merged quads.
//
// The per-face (U,V) basis is chosen so that
//   - cross(U, V) == face normal (consistent, non-mirrored orientation),
//   - vertical faces have V = +Y (textures stand upright),
//   - horizontal faces have U = +X.
//
//   face   U    V
//   +X    -Z   +Y
//   -X    +Z   +Y
//   +Y    +X   -Z
//   -Y    +X   +Z
//   +Z    +X   +Y
//   -Z    -X   +Y
//
// The raster pass of the alpha-masked subchunks (DrawGigaVoxel.hlsl) and the
// material evaluation (GigaVoxelResources.hlsl) both read a texel through
// these, so a pixel is tested on the texel that is shaded later.
// =============================================================================
float2 GigaVoxelFaceTileUV(float3 ChunkLocalPosition, float3 FaceNormal) {
    // Normals are exactly axis-aligned; pick the dominant axis defensively.
    float3 N = FaceNormal;
    float ax = abs(N.x), ay = abs(N.y), az = abs(N.z);
    if (ax >= ay && ax >= az) {
        return (N.x > 0.0) ? float2(-ChunkLocalPosition.z, ChunkLocalPosition.y)
                           : float2( ChunkLocalPosition.z, ChunkLocalPosition.y);
    }
    if (ay >= az) {
        return (N.y > 0.0) ? float2(ChunkLocalPosition.x, -ChunkLocalPosition.z)
                           : float2(ChunkLocalPosition.x,  ChunkLocalPosition.z);
    }
    return (N.z > 0.0) ? float2( ChunkLocalPosition.x, ChunkLocalPosition.y)
                       : float2(-ChunkLocalPosition.x, ChunkLocalPosition.y);
}

// Map a tile index to the atlas-space origin (bottom-left) of the tile.
float2 GigaVoxelAtlasTileOriginUV(uint TileIndex) {
    uint2 TileXY = uint2(TileIndex % GIGA_VOXEL_ATLAS_TILES_PER_ROW,
                         TileIndex / GIGA_VOXEL_ATLAS_TILES_PER_ROW);
    return float2(TileXY) * GIGA_VOXEL_ATLAS_TILE_UV_EXTENT;
}

// Map a tile-local coordinate (block units, one tile per unit) into the atlas
// tile whose origin is UvBase. frac() keeps the sample inside the tile.
float2 GigaVoxelAtlasUV(float2 TileUV, float2 UvBase) {
    return UvBase + frac(TileUV) * GIGA_VOXEL_ATLAS_TILE_UV_EXTENT;
}

// A pixel of a block with an alpha mask is drawn when the opacity of its atlas
// texel is at least this. A mask of full and empty texels gives the same result
// in the RT any-hit shaders, which treat the opacity as the probability of a hit.
#define GIGA_VOXEL_ALPHA_MASK_CUTOFF 0.5f
#endif // __cplusplus

MI_SHARED_HLSL_END

#endif
