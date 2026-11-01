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

// Map a tile-local coordinate (block units, one tile per unit) into the atlas
// tile whose origin is UvBase. frac() keeps the sample inside the tile.
float2 GigaVoxelAtlasUV(float2 TileUV, float2 UvBase) {
    return UvBase + frac(TileUV) * GIGA_VOXEL_ATLAS_TILE_UV_EXTENT;
}

// =============================================================================
// Evaluate a GigaVoxel RT hit into an IntersectionMaterial.
//
// `InstanceCustomIndex` is the raw InstanceID() value (NOT pre-masked): it
// encodes [RTHeaderIndex:8][chunk_header_index:16] (see
// DecodeGigaVoxelInstanceCustomIndex). The helper:
//   1. Resolves the asset via RenderableIndex -> RenderableHeader -> GigaVoxel
//      -> per-asset GigaVoxelHeader (carries the global atlas bindless index).
//   2. Resolves the chunk geometry via ChunkIndex -> GigaVoxelChunkHeaderBuffer
//      -> {vertex_offset, index_offset} in the global uber buffers.
//   3. Reads the chunk-local triangle (PrimitiveIndex is 0-based per BLAS) and
//      barycentrically interpolates, then samples the block atlas.
//
// `PrimitiveIndex` is the RT builtin (chunk-local, 0-based). Vertices are in
// CHUNK-LOCAL space; the per-chunk TLAS instance transform (set in
// GigaVoxelInstance::RebuildCachedInstances = the chunk world origin) maps them
// to world space. The caller passes ObjectToWorld3x4() / WorldToObject3x4()
// (RT builtins, valid only at the hit-shader entry point). Atlas UV is derived
// per block from the chunk-local position + face normal (GigaVoxelFaceTileUV).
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
    uint SubchunkIndexOffset = GigaVoxelChunkNonEmptySubchunkMetadataBuffer[ChunkSubchunkMetadataOffset + GeometryIndex].SubchunkIndexOffset;
    uint SubchunkPrimitiveIndex = PrimitiveIndex;
    uint IndexOffset = CH.IndexOffset + SubchunkIndexOffset + SubchunkPrimitiveIndex * 3;
    // Within the index buffer, the 3 indices are relative to the chunk's vertex span (CH.VertexOffset).
    // No extra subchunk vertex offset is needed (currently).
    uint IA = CH.VertexOffset + GigaVoxelIndexBuffer[IndexOffset + 0];
    uint IB = CH.VertexOffset + GigaVoxelIndexBuffer[IndexOffset + 1];
    uint IC = CH.VertexOffset + GigaVoxelIndexBuffer[IndexOffset + 2];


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

    // Geometry normal from the face (axis-aligned face normal from greedy mesh).
    // Transform to world via the caller-supplied normal basis (a pure
    // translation leaves the normal unchanged).
    float3 LocalGeoNormal = normalize(cross(VB.position - VA.position, VC.position - VA.position));
    Intersection.GeometryNormal = normalize(TransformVector(NormalTransform, LocalGeoNormal));
    float3 LocalShadingNormal = normalize(VA.normal * w0 + VB.normal * w1 + VC.normal * w2);
    Intersection.ShadingNormal = normalize(TransformVector(NormalTransform, LocalShadingNormal));

    // No per-vertex UV: derive one tile per block from the chunk-local position
    // and the face normal. uv_base is uniform across the quad.
    float2 AtlasUV = GigaVoxelAtlasUV(GigaVoxelFaceTileUV(LocalPosition, VA.normal), VA.uv_base);

    // Sample the block atlas (global bindless texture). RGB = albedo, A = opacity.
    Intersection.Albedo = 1.0;
    Intersection.Opacity = 1.0;
    if (GV.AtlasBindlessIndex != 0xFFFFFFFFu) {
        float4 AlbedoOpacity = GetBindlessSRV(GV.AtlasBindlessIndex).SampleLevel(PointWrapSampler, AtlasUV, 0);
        Intersection.Albedo = AlbedoOpacity.rgb;
        Intersection.Opacity = AlbedoOpacity.a;
    }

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
    uint SubchunkIndexOffset = GigaVoxelChunkNonEmptySubchunkMetadataBuffer[ChunkSubchunkMetadataOffset + GeometryIndex].SubchunkIndexOffset;
    uint SubchunkPrimitiveIndex = PrimitiveIndex;
    uint IndexOffset = CH.IndexOffset + SubchunkIndexOffset + SubchunkPrimitiveIndex * 3;
    // Within the index buffer, the 3 indices are relative to the chunk's vertex span (CH.VertexOffset).
    // No extra subchunk vertex offset is needed (currently).
    uint IA = CH.VertexOffset + GigaVoxelIndexBuffer[IndexOffset + 0];
    uint IB = CH.VertexOffset + GigaVoxelIndexBuffer[IndexOffset + 1];
    uint IC = CH.VertexOffset + GigaVoxelIndexBuffer[IndexOffset + 2];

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

    // Geometry normal from the face (axis-aligned face normal from greedy mesh).
    // Transform to world via the caller-supplied normal basis (a pure
    // translation leaves the normal unchanged).
    float3x3 NormalTransform = transpose(RenderableNormalTransformBuffer[RT.RenderableIndex]);
    float3 LocalGeoNormal = normalize(cross(VB.position - VA.position, VC.position - VA.position));
    float3 LocalShadingNormal   = normalize(VA.normal * w0 + VB.normal * w1 + VC.normal * w2);
    Intersection.GeometryNormal = normalize(TransformVector(NormalTransform, LocalGeoNormal));
    Intersection.ShadingNormal  = normalize(TransformVector(NormalTransform, LocalShadingNormal));

    // No per-vertex UV: derive one tile per block from the chunk-local position
    // and the face normal. uv_base is uniform across the quad.
    float2 AtlasUV = GigaVoxelAtlasUV(GigaVoxelFaceTileUV(LocalPosition, VA.normal), VA.uv_base);

    // Sample the block atlas (global bindless texture). RGB = albedo, A = opacity.
    Intersection.Albedo = 1.0;
    Intersection.Opacity = 1.0;
    if (GV.AtlasBindlessIndex != 0xFFFFFFFFu) {
        float4 AlbedoOpacity = GetBindlessSRV(GV.AtlasBindlessIndex).SampleLevel(PointWrapSampler, AtlasUV, 0);
        Intersection.Albedo = AlbedoOpacity.rgb;
        Intersection.Opacity = AlbedoOpacity.a;
    }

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
//   z[15:0]  ChunkPrimitiveIndex (chunk-local), z[31:16] reserved
//   w        Barycentrics.z (f32, NON-NaN -> VC branch; NaN would mean LFC)
//
// Bary.x = 1 - Bary.y - Bary.z (derived). This mirrors the RT path but resolves
// the chunk from the payload's GlobalChunkIndex instead of InstanceID().
//
// =============================================================================
IntersectionMaterial EvaluateGigaVoxelVisibilityIntersectionMaterial (
    uint RenderableIndex,
    uint GlobalChunkIndex,
    uint ChunkPrimitiveIndex,
    float2 Barycentrics    // (.y, .z); .x derived
) {
    IntersectionMaterial Intersection = (IntersectionMaterial)0;

    // Asset-level: atlas bindless index.
    uint GigaVoxelIndex = GetGigaVoxelInstanceHeader(RenderableHeaderBuffer[RenderableIndex]).GigaVoxelIndex;
    GigaVoxelHeader GV = GigaVoxelHeaderBuffer[GigaVoxelIndex];

    // Chunk-level: geometry span in the global uber buffers.
    GigaVoxelChunkHeader CH = GigaVoxelChunkHeaderBuffer[GlobalChunkIndex];

    // Resolve the triangle's 3 indices (ChunkPrimitiveIndex is chunk-local, 0-based).
    uint IndexOffset = CH.IndexOffset + ChunkPrimitiveIndex * 3;
    uint IA = CH.VertexOffset + GigaVoxelIndexBuffer[IndexOffset + 0];
    uint IB = CH.VertexOffset + GigaVoxelIndexBuffer[IndexOffset + 1];
    uint IC = CH.VertexOffset + GigaVoxelIndexBuffer[IndexOffset + 2];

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
    // Translate to world space by 1.translate to shell-space (+ChunkOrigin). 2.translate to world-space (RenderableTransform).
    float3x4 ShellToWorldTransform = RenderableTransformBuffer[RenderableIndex];
    Intersection.WorldPosition = TransformPoint(ShellToWorldTransform, Intersection.LocalPosition);

    float3 GeometryNormal = cross(VB.position - VA.position, VC.position - VA.position);
    float3 ShadingNormal = normalize(VA.normal * w0 + VB.normal * w1 + VC.normal * w2);
    // Transform to world space.
    float3x3 NormalTransform = transpose(RenderableNormalTransformBuffer[RenderableIndex]);
    ShadingNormal  = normalize(TransformVector(NormalTransform, ShadingNormal));
    GeometryNormal = normalize(TransformVector(NormalTransform, GeometryNormal));
    Intersection.GeometryNormal = GeometryNormal;
    Intersection.ShadingNormal  = ShadingNormal;

    float2 AtlasUV = GigaVoxelAtlasUV(GigaVoxelFaceTileUV(LocalPosition, VA.normal), VA.uv_base);

    Intersection.Albedo = 1.0;
    Intersection.Opacity = 1.0;
    if (GV.AtlasBindlessIndex != 0xFFFFFFFFu) {
        float4 AlbedoOpacity = GetBindlessSRV(GV.AtlasBindlessIndex).SampleLevel(PointWrapSampler, AtlasUV, 0);
        Intersection.Albedo = AlbedoOpacity.rgb;
        Intersection.Opacity = AlbedoOpacity.a;
    }

    Intersection.Emission = 0;
    Intersection.MetallicRoughness = float2(0.0, 1.0);
    Intersection.bDoubleSided = true;

    return Intersection;
}

#endif
