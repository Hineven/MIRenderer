// GigaVoxel VC chunk visibility-buffer rasterization.
//
// Renders greedy-meshed VC chunk triangles into the shared G_visibility_ +
// G_depth_ targets (kLoad, so it layers on top of the static-mesh deferred
// pass). The PS encodes the unified GigaVoxel VC payload (see
// gigavoxel_visibility_buffer.md §3.2) for the DecodeVisibility pass.
//
// Payload encoding (96bit, y/z/w):
//   y      = DrawItemIndex (transform row; the row stores GlobalChunkIndex)
//   z[15:0]= PrimitiveIndex (subchunk-local), z[31:16] = f16(Bary.y)
//   w[15:0]= f16(Bary.z), w[31:16] = SubchunkIndex
//
// Decode lives in DrawStaticMeshes.hlsl::DecodeVisibility (GigaVoxel branch),
// which calls EvaluateGigaVoxelVisibilityIntersectionMaterial.
//
// Two pixel shaders share the vertex shader. DrawGigaVoxelVCPS draws the
// opaque subchunks. DrawGigaVoxelMaskedPS draws the subchunks that hold a
// non-opaque triangle, without back-face culling: it reads the atlas texel of
// the pixel and discards the pixels the mask cuts out, before the payload and
// the depth are written.
#include "shared/SharedView.hlsl"
#include "shared/SharedRenderable.hlsl"
#include "shared/SharedGigaVoxel.hlsl"
#include "resources/BindlessTextureResources.hlsl"
#include "resources/CommonSamplerResources.hlsl"
#include "headers/Camera.hlsl"
#include "headers/Conventions.hlsl"
#include "headers/Transform.hlsl"
#include "headers/Math.hlsl"
#include "headers/Random.hlsl"
#include "headers/VertexShaderInstanceIndex.hlsl"

// NOTE: this shader intentionally does NOT include GigaVoxelResources.hlsl:
// the raster PS only encodes the payload, and material evaluation happens in
// DecodeVisibility (DrawStaticMeshes.hlsl). Staying free of that header avoids
// requiring the bindings of the whole scene that the decode pass needs. The
// masked PS declares the few buffers it reads itself.

// Per-draw (RenderableIndex, GlobalChunkIndex, SubchunkIndex), indexed by VS
// instance index (analogous to RenderableIndexAndDescriptorIndexBuffer in
// DrawStaticMeshes).
StructuredBuffer<uint4> RenderableIndexAndChunkIndexBuffer;
// Per-chunk geometry header (one row per chunk). The VS reads ChunkOrigin from
// it to place chunk-local vertices into renderable-local space.
StructuredBuffer<GigaVoxelChunkHeader> GigaVoxelChunkHeaderBuffer;
// Renderable asset metadata, used by the masked material path.
StructuredBuffer<RenderableHeader> RenderableHeaderBuffer;
// Ordinary RDG-tracked transform rows indexed by the persistent DrawItemId.
StructuredBuffer<GigaVoxelChunkBaseTransform> GigaVoxelChunkTransformBuffer;

struct DrawGigaVoxelVCVSOut {
    float4 Position : SV_POSITION;
    uint   RenderableIndexType : TEXCOORD0; // RenderableIndex(20) | RenderableType(12)<<20
    uint   GlobalChunkIndex : TEXCOORD1;
    uint   SubchunkIndex : TEXCOORD2;
    uint   DrawItemIndex : TEXCOORD3;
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
    uint DrawItemIndex = RenderableChunk.y;
    uint SubchunkIndex = RenderableChunk.z;
    uint GlobalChunkIndex = RenderableChunk.w;

    // The DrawItem row preserves integer world bases for every chunk and LOD
    // node. Subtract bases before converting the translation to float.
    const GigaVoxelChunkBaseTransform ChunkTransform =
        GigaVoxelChunkTransformBuffer[DrawItemIndex];
    const float3x4 ChunkToRender = GetGigaVoxelChunkToRenderTransform(ChunkTransform, View.RenderBase);
    const float3 RenderPosition = TransformPoint(ChunkToRender, Position);
    const float4 PositionW = mul(View.Camera.RenderToNDC_ReversedZ, float4(RenderPosition, 1));

    DrawGigaVoxelVCVSOut Output = (DrawGigaVoxelVCVSOut)0;
    Output.Position = PositionW;
    Output.RenderableIndexType = (RenderableIndex & 0xFFFFFu) | (MI_RENDERABLE_TYPE_GigaVoxel << 20);
    Output.GlobalChunkIndex = GlobalChunkIndex;
    Output.SubchunkIndex = SubchunkIndex;
    Output.DrawItemIndex = DrawItemIndex;
    return Output;
}

// The visibility payload of one pixel of a VC subchunk.
uint4 EncodeGigaVoxelVCVisibility (
    DrawGigaVoxelVCVSOut Input,
    uint ChunkPrimitiveIndex,
    float3 Barycentrics
) {
    // Payload layout: see the header comment.
    uint BaryYF16 = f32tof16(Barycentrics.y) & 0xFFFFu;
    uint BaryZF16 = f32tof16(Barycentrics.z) & 0xFFFFu;
    return uint4(
        Input.RenderableIndexType,
        Input.DrawItemIndex,
        (ChunkPrimitiveIndex & 0xFFFFu) | (BaryYF16 << 16),
        BaryZF16 | (Input.SubchunkIndex << 16)
    );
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
    Output.Visibility = EncodeGigaVoxelVCVisibility(Input, ChunkPrimitiveIndex, Barycentrics);
    return Output;
}

// =============================================================================
// Alpha-masked subchunks
//
// A subchunk that holds a non-opaque triangle is flagged as not opaque
// (GigaVoxelSubchunkMetadata::opaque) and takes DrawGigaVoxelMaskedPS. The PS
// resolves the triangle, its face and the atlas texel of the pixel the way
// EvaluateGigaVoxelVisibilityIntersectionMaterial does later, and discards a
// pixel whose texel the mask cuts out. A discarded pixel writes neither the
// payload nor the depth, so what is behind the hole shows. The exact chunks
// take this path at every distance; LFC nodes never do, they draw every
// block opaque.
//
// The pass is recorded without back-face culling. The faces between two
// mergeable blocks of one kind are culled at meshing, so a hole in a canopy
// shows the far leaves from their back; DecodeVisibility turns the normal of
// such a pixel to the viewer.
// =============================================================================
StructuredBuffer<GigaVoxelHeader> GigaVoxelHeaderBuffer;
StructuredBuffer<GigaVoxelVertex> GigaVoxelVertexBuffer;
StructuredBuffer<uint> GigaVoxelIndexBuffer;
StructuredBuffer<GigaVoxelChunkNonEmptySubchunkMetadata> GigaVoxelChunkNonEmptySubchunkMetadataBuffer;
StructuredBuffer<uint> GigaVoxelMaterialBuffer;

DrawGigaVoxelVCPSOut DrawGigaVoxelMaskedPS (
    DrawGigaVoxelVCVSOut Input,
    uint ChunkPrimitiveIndex : SV_PrimitiveID,
    float3 Barycentrics : SV_BaryCentrics
) {
    uint RenderableIndex = Input.RenderableIndexType & 0xFFFFFu;
    GigaVoxelHeader GV = GigaVoxelHeaderBuffer[
        GetGigaVoxelInstanceHeader(RenderableHeaderBuffer[RenderableIndex]).GigaVoxelIndex];
    GigaVoxelChunkHeader CH = GigaVoxelChunkHeaderBuffer[Input.GlobalChunkIndex];

    if (CH.MaterialMode == GIGA_VOXEL_MATERIAL_MODE_ATLAS && GV.AtlasBindlessIndex != 0xFFFFFFFFu) {
        uint SubchunkMetadataOffset, SubchunkMetadataCount;
        UnpackNonEmptySubchunkMetadataListOffset_Count(
            CH.NonEmptySubchunkMetadataListOffset_Count, SubchunkMetadataOffset, SubchunkMetadataCount
        );
        GigaVoxelChunkNonEmptySubchunkMetadata Subchunk =
            GigaVoxelChunkNonEmptySubchunkMetadataBuffer[SubchunkMetadataOffset + Input.SubchunkIndex];
        // The material table is in chunk index-buffer order.
        uint MaterialEntry = GigaVoxelMaterialBuffer[
            CH.MaterialTableOffset + Subchunk.SubchunkIndexOffset / 3 + ChunkPrimitiveIndex];
        uint IndexOffset = CH.IndexOffset + Subchunk.SubchunkIndexOffset + ChunkPrimitiveIndex * 3;
        // Index values are subchunk-local; add both vertex bases.
        uint VertexBase = CH.VertexOffset + Subchunk.SubchunkVertexOffset;
        float3 P0 = GigaVoxelVertexBuffer[VertexBase + GigaVoxelIndexBuffer[IndexOffset + 0]].position;
        float3 P1 = GigaVoxelVertexBuffer[VertexBase + GigaVoxelIndexBuffer[IndexOffset + 1]].position;
        float3 P2 = GigaVoxelVertexBuffer[VertexBase + GigaVoxelIndexBuffer[IndexOffset + 2]].position;

        // The payload keeps the barycentrics as f16. Quantize them here as
        // well, so that the decode shades the texel this test decided on.
        float BaryY = f16tof32(f32tof16(Barycentrics.y) & 0xFFFFu);
        float BaryZ = f16tof32(f32tof16(Barycentrics.z) & 0xFFFFu);
        float3 LocalPosition = P0 * (1.0 - BaryY - BaryZ) + P1 * BaryY + P2 * BaryZ;
        // Axis-aligned faces: the triangle winding is the face normal.
        float3 FaceNormal = normalize(cross(P1 - P0, P2 - P0));
        float2 AtlasUV = GigaVoxelAtlasUV(
            GigaVoxelFaceTileUV(LocalPosition, FaceNormal),
            GigaVoxelAtlasTileOriginUV(MaterialEntry & 0xFFFFu));
        float Opacity = GetBindlessSRV(GV.AtlasBindlessIndex).SampleLevel(PointWrapSampler, AtlasUV, 0).a;
        if (Opacity < GIGA_VOXEL_ALPHA_MASK_CUTOFF) {
            discard;
        }
    }

    DrawGigaVoxelVCPSOut Output = (DrawGigaVoxelVCPSOut)0;
    Output.Visibility = EncodeGigaVoxelVCVisibility(Input, ChunkPrimitiveIndex, Barycentrics);
    return Output;
}
