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
// in the low 16 bits of the RT instance_custom_index. Raster visibility instead
// carries a DrawItemId whose transform row stores the same chunk header index.
// Carries ChunkOrigin: the chunk-local -> world translation for chunk-local verts.
StructuredBuffer<GigaVoxelChunkHeader> GigaVoxelChunkHeaderBuffer;
// DrawItemId-indexed placement used by raster and visibility decode.
StructuredBuffer<GigaVoxelChunkBaseTransform> GigaVoxelChunkTransformBuffer;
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
// The atlas UV derivation of a block face (GigaVoxelFaceTileUV,
// GigaVoxelAtlasTileOriginUV, GigaVoxelAtlasUV) lives in SharedGigaVoxel.hlsl:
// the raster pass of the alpha-masked subchunks needs it without the resources
// of this header.
// =============================================================================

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

    // ObjectToWorld maps chunk-local vertices into the current PTLAS render
    // space. Legacy GI consumers recover their float world position from it.
    float3 LocalPosition = VA.position * w0 + VB.position * w1 + VC.position * w2;
    Intersection.LocalPosition = LocalPosition + CH.ChunkOrigin;
    Intersection.RenderPosition = TransformPoint(ObjectToWorld, LocalPosition);
    Intersection.WorldPosition = Intersection.RenderPosition + View.SnapPosition;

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

    // This overload runs outside a hit shader, so it uses the legacy renderable
    // world transform and the asset-space origin carried by the chunk header.
    float3 LocalPosition = VA.position * w0 + VB.position * w1 + VC.position * w2;
    Intersection.LocalPosition = LocalPosition + CH.ChunkOrigin;
    const float3x4 ShellToWorld = GetRenderableToWorldTransform(RT.RenderableIndex);
    Intersection.WorldPosition = TransformPoint(ShellToWorld, Intersection.LocalPosition);
    Intersection.RenderPosition = Intersection.WorldPosition - View.SnapPosition;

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
//   y        DrawItemIndex (the transform row stores GlobalChunkIndex)
//   z[15:0]  ChunkPrimitiveIndex (subchunk-local), z[31:16] = f16(Bary.y)
//   w[15:0]  f16(Bary.z), w[31:16] = SubchunkIndex
//
// Bary.x = 1 - Bary.y - Bary.z (derived). This mirrors the RT path but resolves
// the DrawItemId and its transform row instead of InstanceID().
//
// =============================================================================
IntersectionMaterial EvaluateGigaVoxelVisibilityIntersectionMaterial (
    uint RenderableIndex,
    uint DrawItemIndex,
    uint SubchunkIndex,
    uint ChunkPrimitiveIndex, // subchunk-local
    float2 Barycentrics,   // (.y, .z); .x derived
    int3 RenderBase
) {
    IntersectionMaterial Intersection = (IntersectionMaterial)0;

    // Asset-level: atlas bindless index.
    uint GigaVoxelIndex = GetGigaVoxelInstanceHeader(RenderableHeaderBuffer[RenderableIndex]).GigaVoxelIndex;
    GigaVoxelHeader GV = GigaVoxelHeaderBuffer[GigaVoxelIndex];

    // Chunk-level: geometry span in the global uber buffers. The visibility
    // payload carries a DrawItemId; its transform row stores the heap index.
    const GigaVoxelChunkBaseTransform ChunkTransform = GigaVoxelChunkTransformBuffer[DrawItemIndex];
    const uint GlobalChunkIndex = ChunkTransform.ChunkHeaderIndex;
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
    Intersection.LocalPosition = LocalPosition;
    Intersection.WorldPosition = TransformPoint(
        GetGigaVoxelChunkToWorldTransform(ChunkTransform), LocalPosition);
    Intersection.RenderPosition = TransformPoint(
        GetGigaVoxelChunkToRenderTransform(ChunkTransform, RenderBase), LocalPosition);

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
