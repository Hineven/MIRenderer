// GigaVoxel VC chunk visibility-buffer rasterization.
//
// Renders greedy-meshed VC chunk triangles into the shared G_visibility_ +
// G_depth_ targets (kLoad, so it layers on top of the static-mesh deferred
// pass). The PS encodes the unified GigaVoxel VC payload (see
// gigavoxel_visibility_buffer.md §3.2) for the DecodeVisibility pass.
//
// Payload encoding (96bit, y/z/w):
//   y      = GlobalChunkIndex
//   z[15:0]= PrimitiveIndex (subchunk-local), z[31:16] = f16(Bary.y)
//   w[15:0]= f16(Bary.z), w[31:16] = SubchunkIndex
//
// Decode lives in DrawStaticMeshes.hlsl::DecodeVisibility (GigaVoxel branch),
// which calls EvaluateGigaVoxelVisibilityIntersectionMaterial.

#include "shared/SharedView.hlsl"
#include "shared/SharedRenderable.hlsl"
#include "shared/SharedGigaVoxel.hlsl"
#include "headers/Camera.hlsl"
#include "headers/Conventions.hlsl"
#include "headers/Transform.hlsl"
#include "headers/Math.hlsl"
#include "headers/Random.hlsl"
#include "headers/VertexShaderInstanceIndex.hlsl"

// NOTE: this shader intentionally does NOT include GigaVoxelResources.hlsl:
// the raster PS only encodes the payload, and material evaluation happens in
// DecodeVisibility (DrawStaticMeshes.hlsl). Staying free of that header avoids
// requiring RenderableHeaderBuffer / atlas / sampler bindings the raster pass
// doesn't need.

// Per-draw (RenderableIndex, GlobalChunkIndex, SubchunkIndex), indexed by VS
// instance index (analogous to RenderableIndexAndDescriptorIndexBuffer in
// DrawStaticMeshes).
StructuredBuffer<uint4> RenderableIndexAndChunkIndexBuffer;
// Per-chunk geometry header (one row per chunk). The VS reads ChunkOrigin from
// it to place chunk-local vertices into renderable-local space.
StructuredBuffer<GigaVoxelChunkHeader> GigaVoxelChunkHeaderBuffer;
// Per-GigaVoxelInstance transform (renderable-local -> world). The decode path
// applies this same row, and the per-chunk TLAS instance transform includes it
// for RT; the raster VS must match both or depth/visibility diverge from the
// decoded surface.
StructuredBuffer<float3x4> RenderableTransformBuffer;

struct DrawGigaVoxelVCVSOut {
    float4 Position : SV_POSITION;
    uint   RenderableIndexType : TEXCOORD0; // RenderableIndex(20) | RenderableType(12)<<20
    uint   GlobalChunkIndex : TEXCOORD1;
    uint   SubchunkIndex : TEXCOORD2;
};

DrawGigaVoxelVCVSOut DrawGigaVoxelVCVS (
    // Only the position attribute is bound (see SHADER_VERTEX_ATTRIBUTE in
    // r_giga_voxel.cpp). The face normal, atlas tile and UV are resolved at
    // decode time from the triangle and the per-triangle material table, so the
    // raster VS needs nothing else.
    float3 Position SEMANTICS(position),
    VERTEX_SHADER_INSTANCE_INDEX_SV_PARAMS
) {
    uint InstanceIndex = VS_INSTANCE_INDEX;
    uint4 RenderableChunk = RenderableIndexAndChunkIndexBuffer[InstanceIndex];
    uint RenderableIndex = RenderableChunk.x;
    uint GlobalChunkIndex = RenderableChunk.y;
    uint SubchunkIndex = RenderableChunk.z;

    // world = instance transform * (chunk-local position + ChunkOrigin); the
    // decode and RT paths compose the same transform (see the buffers above).
    float3 ChunkOrigin = GigaVoxelChunkHeaderBuffer[GlobalChunkIndex].ChunkOrigin;
    float3x4 ShellToWorld = RenderableTransformBuffer[RenderableIndex];
    float3 WorldPosition = TransformPoint(ShellToWorld, Position + ChunkOrigin);
    float4 PositionW = mul(View.Camera.WorldToNDC_ReversedZ, float4(WorldPosition, 1));

    DrawGigaVoxelVCVSOut Output = (DrawGigaVoxelVCVSOut)0;
    Output.Position = PositionW;
    Output.RenderableIndexType = (RenderableIndex & 0xFFFFFu) | (MI_RENDERABLE_TYPE_GigaVoxel << 20);
    Output.GlobalChunkIndex = GlobalChunkIndex;
    Output.SubchunkIndex = SubchunkIndex;
    return Output;
}

struct DrawGigaVoxelVCPSOut {
    uint4 Visibility : SV_TARGET0;
};

DrawGigaVoxelVCPSOut DrawGigaVoxelVCPS (
    DrawGigaVoxelVCVSOut Input,
    uint ChunkPrimitiveIndex : SV_PrimitiveID,
    float3 Barycentrics : SV_BaryCentrics
) {
    DrawGigaVoxelVCPSOut Output = (DrawGigaVoxelVCPSOut)0;
    // Payload layout: see the header comment.
    uint BaryYF16 = f32tof16(Barycentrics.y) & 0xFFFFu;
    uint BaryZF16 = f32tof16(Barycentrics.z) & 0xFFFFu;
    Output.Visibility = uint4(
        Input.RenderableIndexType,
        Input.GlobalChunkIndex,
        (ChunkPrimitiveIndex & 0xFFFFu) | (BaryYF16 << 16),
        BaryZF16 | (Input.SubchunkIndex << 16)
    );
    return Output;
}
