#ifndef GIGA_VOXEL_RESOURCES_HLSL
#define GIGA_VOXEL_RESOURCES_HLSL

// Relies on renderable resources to work.
#include "CommonSamplerResources.hlsl"
#include "BindlessTextureResources.hlsl"
#include "RenderableResources.hlsl"

#include "../shared/SharedGigaVoxel.hlsl"
#include "../shared/SharedRenderable.hlsl"
#include "../headers/Intersection.hlsl"
#include "../headers/Transform.hlsl"


// Global GigaVoxel vertex/index uber buffers (shared by ALL GigaVoxel assets,
// analogous to the StaticMesh VertexBuffer/IndexBuffer in GeometryResources.hlsl).
// Per-chunk geometry addressing lives in GigaVoxelChunkHeaderBuffer.
StructuredBuffer<GigaVoxelVertex>      GigaVoxelVertexBuffer;
StructuredBuffer<uint>                 GigaVoxelIndexBuffer;
StructuredBuffer<GigaVoxelHeader>      GigaVoxelHeaderBuffer;
// Per-chunk geometry header (one row per chunk). Indexed by the chunk_header_index
// in the low 16 bits of the RT instance_custom_index / visibility payload y.
// Carries ChunkOrigin: the chunk-local -> world translation for chunk-local verts.
StructuredBuffer<GigaVoxelChunkHeader> GigaVoxelChunkHeaderBuffer;
// Per-instance RT header side table (256 entries). Indexed by the high 8 bits of
// a GigaVoxel RT instance_custom_index; each row holds the instance's
// RenderableIndex + GigaVoxelIndex. See SharedGigaVoxel.hlsl.
StructuredBuffer<GigaVoxelInstanceRTHeader> GigaVoxelInstanceRTHeaderBuffer;

// Per-subchunk metadata (one row per non-empty subchunk). Subchunks of the same chunk
// are contiguous in this buffer, and the chunk's GigaVoxelChunkHeader carries the
// offset/count of its subchunks in this buffer.
StructuredBuffer<GigaVoxelChunkNonEmptySubchunkMetadata> GigaVoxelChunkNonEmptySubchunkMetadataBuffer;

// Per-triangle material table (one uint per triangle, chunk index-buffer order).
// Atlas mode uses the low 16 bits as a tile index. Direct RGB8 mode stores R,
// G and B in bits 0..23 and the opaque flag in bit 31.
StructuredBuffer<uint> GigaVoxelMaterialBuffer;

// =============================================================================
// Decode a GigaVoxel RT instance_custom_index into (RTHeaderIndex, ChunkIndex).
//
// Layout (set in GigaVoxelInstance::RebuildCachedInstances):
//   [RTHeaderIndex:8bits 16-23][chunk_header_index:16bits 0-15]
// RTHeaderIndex indexes GigaVoxelInstanceRTHeaderBuffer above.
// =============================================================================
void DecodeGigaVoxelInstanceCustomIndex(uint InstanceCustomIndex,
                                        out uint RTHeaderIndex,
                                        out uint ChunkIndex) {
    RTHeaderIndex = (InstanceCustomIndex >> 16) & 0xFFu;
    ChunkIndex    = InstanceCustomIndex & 0xFFFFu;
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

// Sample the global block atlas for one block face. Returns (albedo.rgb,
// opacity); a missing atlas yields opaque white.
float4 SampleGigaVoxelBlockAtlas(
    GigaVoxelHeader GV,
    float3 ChunkLocalPosition,
    float3 FaceNormal,
    float2 UvBase
) {
    if (GV.AtlasBindlessIndex == 0xFFFFFFFFu) return float4(1.0, 1.0, 1.0, 1.0);
    float2 AtlasUV =
        GigaVoxelAtlasUV(GigaVoxelFaceTileUV(ChunkLocalPosition, FaceNormal), UvBase);
    return GetBindlessSRV(GV.AtlasBindlessIndex).SampleLevel(PointWrapSampler, AtlasUV, 0);
}

float4 SampleGigaVoxelChunkMaterial(
    GigaVoxelHeader GV,
    GigaVoxelChunkHeader CH,
    uint MaterialEntry,
    float3 ChunkLocalPosition,
    float3 FaceNormal
) {
    if (CH.MaterialMode == GIGA_VOXEL_MATERIAL_MODE_DIRECT_RGB8) {
        float3 Color = float3(MaterialEntry & 0xFFu,
                              (MaterialEntry >> 8) & 0xFFu,
                              (MaterialEntry >> 16) & 0xFFu) / 255.0;
        float Opacity = (MaterialEntry & GIGA_VOXEL_DIRECT_COLOR_OPAQUE_MASK) != 0 ? 1.0 : 0.0;
        return float4(Color, Opacity);
    }
    return SampleGigaVoxelBlockAtlas(
        GV, ChunkLocalPosition, FaceNormal, GigaVoxelAtlasTileOriginUV(MaterialEntry & 0xFFFFu));
}

// =============================================================================
// Evaluate a GigaVoxel RT hit into an IntersectionMaterial.
//
// `InstanceCustomIndex` is the raw InstanceID() value (not pre-masked): it
// encodes [RTHeaderIndex:8][chunk_header_index:16] (see
// DecodeGigaVoxelInstanceCustomIndex). `PrimitiveIndex` is the RT builtin
// (geometry-local, 0-based). The caller passes ObjectToWorld3x4() /
// WorldToObject3x4() (RT builtins, valid only at the hit-shader entry point).
// =============================================================================
IntersectionMaterial EvaluateGigaVoxelRenderableIntersectionMaterial (
    uint InstanceCustomIndex, // raw InstanceID() (encodes RenderableIndex + ChunkIndex)
    uint GeometryIndex,       // geometry description index (RT builtin GeometryIndex())
    uint PrimitiveIndex,      // geometry-local triangle index (RT builtin)
    float2 Barycentrics,      // intersection barycentrics
    float3x4 ObjectToWorld,   // chunk-local -> world (RT builtin ObjectToWorld3x4())
    float3x3 NormalTransform  // world-space normal basis = transpose(WorldToObject3x4())
) {
    IntersectionMaterial Intersection = (IntersectionMaterial)0;

    uint RTHeaderIndex, ChunkIndex;
    DecodeGigaVoxelInstanceCustomIndex(InstanceCustomIndex, RTHeaderIndex, ChunkIndex);

    // Asset-level: atlas bindless index. RTHeaderBuffer carries this instance's
    // GigaVoxelIndex directly (no detour through RenderableHeaderBuffer, unlike
    // the visibility path).
    GigaVoxelInstanceRTHeader RT = GigaVoxelInstanceRTHeaderBuffer[RTHeaderIndex];
    GigaVoxelHeader GV = GigaVoxelHeaderBuffer[RT.GigaVoxelIndex];

    // Chunk-level: geometry span in the global uber buffers.
    GigaVoxelChunkHeader CH = GigaVoxelChunkHeaderBuffer[ChunkIndex];

    // Resolve the triangle's 3 indices (PrimitiveIndex is geometry-local, 0-based;
    // CH.IndexOffset rebases it into the global index uber buffer).
    uint ChunkSubchunkMetadataOffset, ChunkSubchunkMetadataCount;
    UnpackNonEmptySubchunkMetadataListOffset_Count(
        CH.NonEmptySubchunkMetadataListOffset_Count, ChunkSubchunkMetadataOffset, ChunkSubchunkMetadataCount
    );
    GigaVoxelChunkNonEmptySubchunkMetadata Subchunk =
        GigaVoxelChunkNonEmptySubchunkMetadataBuffer[ChunkSubchunkMetadataOffset + GeometryIndex];
    uint SubchunkIndexOffset = Subchunk.SubchunkIndexOffset;
    uint SubchunkPrimitiveIndex = PrimitiveIndex;
    // PrimitiveIndex is geometry-local; the material table is in chunk
    // index-slot order.
    uint MaterialEntry = GigaVoxelMaterialBuffer[
        CH.MaterialTableOffset + SubchunkIndexOffset / 3 + PrimitiveIndex];
    uint IndexOffset = CH.IndexOffset + SubchunkIndexOffset + SubchunkPrimitiveIndex * 3;
    // Index values are subchunk-local; add both vertex bases.
    uint VertexBase = CH.VertexOffset + Subchunk.SubchunkVertexOffset;
    uint IA = VertexBase + GigaVoxelIndexBuffer[IndexOffset + 0];
    uint IB = VertexBase + GigaVoxelIndexBuffer[IndexOffset + 1];
    uint IC = VertexBase + GigaVoxelIndexBuffer[IndexOffset + 2];


    GigaVoxelVertex VA = GigaVoxelVertexBuffer[IA];
    GigaVoxelVertex VB = GigaVoxelVertexBuffer[IB];
    GigaVoxelVertex VC = GigaVoxelVertexBuffer[IC];

    // Barycentric interpolation (weights: A=1-bary.x-bary.y, B=bary.x, C=bary.y).
    float w0 = 1.0 - Barycentrics.x - Barycentrics.y;
    float w1 = Barycentrics.x;
    float w2 = Barycentrics.y;

    // Vertices are chunk-local; ObjectToWorld (per-chunk TLAS instance transform)
    // maps them to world space.
    float3 LocalPosition = VA.position * w0 + VB.position * w1 + VC.position * w2;
    // Local position in the intersection is relative to the renderable
    Intersection.LocalPosition = LocalPosition + CH.ChunkOrigin;
    // LocalPosition is chunk local. And ObejctToWorld is Chunk->World transform (not RenderableTransform(shell->world))
    Intersection.WorldPosition = TransformPoint(ObjectToWorld, LocalPosition);

    // Geometry normal from the triangle winding (axis-aligned faces -> exact
    // flat normal). This is also the shading normal: with a per-triangle
    // material there is no per-vertex normal to interpolate.
    float3 LocalGeoNormal = normalize(cross(VB.position - VA.position, VC.position - VA.position));
    Intersection.GeometryNormal = normalize(TransformVector(NormalTransform, LocalGeoNormal));
    Intersection.ShadingNormal  = Intersection.GeometryNormal;

    // One atlas tile per block, derived from the chunk-local position and face
    // normal; the tile index comes from the per-triangle material table.
    float4 AlbedoOpacity = SampleGigaVoxelChunkMaterial(
        GV, CH, MaterialEntry, LocalPosition, LocalGeoNormal);
    Intersection.Albedo = AlbedoOpacity.rgb;
    Intersection.Opacity = AlbedoOpacity.a;

    // GigaVoxel blocks: no emission, no PBR metalness (treat as diffuse dielectric).
    Intersection.Emission = 0;
    Intersection.MetallicRoughness = float2(0.0, 1.0);
    Intersection.bDoubleSided = true;

    return Intersection;
}

IntersectionMaterial EvaluateGigaVoxelRenderableIntersectionMaterial (
    uint InstanceCustomIndex, // raw InstanceID() (encodes RenderableIndex + ChunkIndex)
    uint GeometryIndex,       // geometry description index (RT builtin GeometryIndex())
    uint PrimitiveIndex,      // geometry-local triangle index (RT builtin)
    float2 Barycentrics       // intersection barycentrics
) {
    IntersectionMaterial Intersection = (IntersectionMaterial)0;

    uint RTHeaderIndex, ChunkIndex;
    DecodeGigaVoxelInstanceCustomIndex(InstanceCustomIndex, RTHeaderIndex, ChunkIndex);

    // Asset-level: atlas bindless index. RTHeaderBuffer carries this instance's
    // GigaVoxelIndex directly (no detour through RenderableHeaderBuffer, unlike
    // the visibility path).
    GigaVoxelInstanceRTHeader RT = GigaVoxelInstanceRTHeaderBuffer[RTHeaderIndex];
    GigaVoxelHeader GV = GigaVoxelHeaderBuffer[RT.GigaVoxelIndex];

    // Chunk-level: geometry span in the global uber buffers.
    GigaVoxelChunkHeader CH = GigaVoxelChunkHeaderBuffer[ChunkIndex];

    // Resolve the triangle's 3 indices (PrimitiveIndex is geometry-local, 0-based;
    // CH.IndexOffset rebases it into the global index uber buffer).
    uint ChunkSubchunkMetadataOffset, ChunkSubchunkMetadataCount;
    UnpackNonEmptySubchunkMetadataListOffset_Count(
        CH.NonEmptySubchunkMetadataListOffset_Count, ChunkSubchunkMetadataOffset, ChunkSubchunkMetadataCount
    );
    GigaVoxelChunkNonEmptySubchunkMetadata Subchunk =
        GigaVoxelChunkNonEmptySubchunkMetadataBuffer[ChunkSubchunkMetadataOffset + GeometryIndex];
    uint SubchunkIndexOffset = Subchunk.SubchunkIndexOffset;
    uint SubchunkPrimitiveIndex = PrimitiveIndex;
    // PrimitiveIndex is geometry-local; the material table is in chunk
    // index-slot order.
    uint MaterialEntry = GigaVoxelMaterialBuffer[
        CH.MaterialTableOffset + SubchunkIndexOffset / 3 + PrimitiveIndex];
    uint IndexOffset = CH.IndexOffset + SubchunkIndexOffset + SubchunkPrimitiveIndex * 3;
    // Index values are subchunk-local; add both vertex bases.
    uint VertexBase = CH.VertexOffset + Subchunk.SubchunkVertexOffset;
    uint IA = VertexBase + GigaVoxelIndexBuffer[IndexOffset + 0];
    uint IB = VertexBase + GigaVoxelIndexBuffer[IndexOffset + 1];
    uint IC = VertexBase + GigaVoxelIndexBuffer[IndexOffset + 2];

    GigaVoxelVertex VA = GigaVoxelVertexBuffer[IA];
    GigaVoxelVertex VB = GigaVoxelVertexBuffer[IB];
    GigaVoxelVertex VC = GigaVoxelVertexBuffer[IC];

    // Barycentric interpolation (weights: A=1-bary.x-bary.y, B=bary.x, C=bary.y).
    float w0 = 1.0 - Barycentrics.x - Barycentrics.y;
    float w1 = Barycentrics.x;
    float w2 = Barycentrics.y;

    // Vertices are chunk-local; ObjectToWorld (per-chunk TLAS instance transform)
    // maps them to world space.
    float3 LocalPosition = VA.position * w0 + VB.position * w1 + VC.position * w2;
    Intersection.LocalPosition = LocalPosition + CH.ChunkOrigin;
    float3x4 ShellToWorld = RenderableTransformBuffer[RT.RenderableIndex];
    Intersection.WorldPosition = TransformPoint(ShellToWorld, Intersection.LocalPosition);

    // Geometry normal from the triangle winding; also the shading normal.
    float3x3 NormalTransform = RenderableNormalTransformBuffer[RT.RenderableIndex];
    float3 LocalGeoNormal = normalize(cross(VB.position - VA.position, VC.position - VA.position));
    Intersection.GeometryNormal = normalize(TransformVector(NormalTransform, LocalGeoNormal));
    Intersection.ShadingNormal  = Intersection.GeometryNormal;

    // One atlas tile per block; the tile index comes from the per-triangle table.
    float4 AlbedoOpacity = SampleGigaVoxelChunkMaterial(
        GV, CH, MaterialEntry, LocalPosition, LocalGeoNormal);
    Intersection.Albedo = AlbedoOpacity.rgb;
    Intersection.Opacity = AlbedoOpacity.a;

    // GigaVoxel blocks: no emission, no PBR metalness (treat as diffuse dielectric).
    Intersection.Emission = 0;
    Intersection.MetallicRoughness = float2(0.0, 1.0);
    Intersection.bDoubleSided = true;

    return Intersection;
}


// =============================================================================
// Evaluate a GigaVoxel visibility-buffer pixel into an IntersectionMaterial.
//
// Visibility payload (GigaVoxel VC, per gigavoxel_visibility_buffer.md §3.2):
//   x[19:0]  RenderableIndex, x[31:20] RenderableType (= kGigaVoxel)
//   y        GlobalChunkIndex
//   z[15:0]  ChunkPrimitiveIndex (subchunk-local), z[31:16] = f16(Bary.y)
//   w[15:0]  f16(Bary.z), w[31:16] = SubchunkIndex
//
// Bary.x = 1 - Bary.y - Bary.z (derived). This mirrors the RT path but resolves
// the chunk from the payload's GlobalChunkIndex instead of InstanceID().
//
// =============================================================================
IntersectionMaterial EvaluateGigaVoxelVisibilityIntersectionMaterial (
    uint RenderableIndex,
    uint GlobalChunkIndex,
    uint SubchunkIndex,
    uint ChunkPrimitiveIndex, // subchunk-local
    float2 Barycentrics    // (.y, .z); .x derived
) {
    IntersectionMaterial Intersection = (IntersectionMaterial)0;

    // Asset-level: atlas bindless index.
    uint GigaVoxelIndex = GetGigaVoxelInstanceHeader(RenderableHeaderBuffer[RenderableIndex]).GigaVoxelIndex;
    GigaVoxelHeader GV = GigaVoxelHeaderBuffer[GigaVoxelIndex];

    // Chunk-level: geometry span in the global uber buffers.
    GigaVoxelChunkHeader CH = GigaVoxelChunkHeaderBuffer[GlobalChunkIndex];

    // Resolve this subchunk's metadata. The raster path draws one subchunk at a
    // time, so the payload's primitive index is subchunk-local.
    uint ChunkSubchunkMetadataOffset, ChunkSubchunkMetadataCount;
    UnpackNonEmptySubchunkMetadataListOffset_Count(
        CH.NonEmptySubchunkMetadataListOffset_Count, ChunkSubchunkMetadataOffset, ChunkSubchunkMetadataCount
    );
    GigaVoxelChunkNonEmptySubchunkMetadata Subchunk =
        GigaVoxelChunkNonEmptySubchunkMetadataBuffer[ChunkSubchunkMetadataOffset + SubchunkIndex];

    // Per-triangle material. The table is stored in chunk index-slot order.
    uint MaterialEntry = GigaVoxelMaterialBuffer[
        CH.MaterialTableOffset + Subchunk.SubchunkIndexOffset / 3 + ChunkPrimitiveIndex];

    // Resolve the triangle's 3 indices. Index values are subchunk-local; add
    // both the chunk and subchunk vertex bases.
    uint IndexOffset = CH.IndexOffset + Subchunk.SubchunkIndexOffset + ChunkPrimitiveIndex * 3;
    uint VertexBase = CH.VertexOffset + Subchunk.SubchunkVertexOffset;
    uint IA = VertexBase + GigaVoxelIndexBuffer[IndexOffset + 0];
    uint IB = VertexBase + GigaVoxelIndexBuffer[IndexOffset + 1];
    uint IC = VertexBase + GigaVoxelIndexBuffer[IndexOffset + 2];

    GigaVoxelVertex VA = GigaVoxelVertexBuffer[IA];
    GigaVoxelVertex VB = GigaVoxelVertexBuffer[IB];
    GigaVoxelVertex VC = GigaVoxelVertexBuffer[IC];

    // Barycentric interpolation (weights: A=1-bary.x-bary.y, B=bary.x, C=bary.y).
    float w0 = 1.0 - Barycentrics.x - Barycentrics.y;
    float w1 = Barycentrics.x;
    float w2 = Barycentrics.y;

    // Chunk-local position
    float3 LocalPosition = VA.position * w0 + VB.position * w1 + VC.position * w2;
    // Local position in the intersection is relative to the renderable
    Intersection.LocalPosition = LocalPosition + CH.ChunkOrigin;
    // world = RenderableTransform * (chunk-local + ChunkOrigin).
    float3x4 ShellToWorldTransform = RenderableTransformBuffer[RenderableIndex];
    Intersection.WorldPosition = TransformPoint(ShellToWorldTransform, Intersection.LocalPosition);

    float3 LocalGeoNormal = normalize(cross(VB.position - VA.position, VC.position - VA.position));
    // Transform to world space.
    float3x3 NormalTransform = RenderableNormalTransformBuffer[RenderableIndex];
    float3 GeometryNormal = normalize(TransformVector(NormalTransform, LocalGeoNormal));
    Intersection.GeometryNormal = GeometryNormal;
    Intersection.ShadingNormal  = GeometryNormal;

    float4 AlbedoOpacity = SampleGigaVoxelChunkMaterial(
        GV, CH, MaterialEntry, LocalPosition, LocalGeoNormal);
    Intersection.Albedo = AlbedoOpacity.rgb;
    Intersection.Opacity = AlbedoOpacity.a;

    Intersection.Emission = 0;
    Intersection.MetallicRoughness = float2(0.0, 1.0);
    Intersection.bDoubleSided = true;

    return Intersection;
}

#endif
