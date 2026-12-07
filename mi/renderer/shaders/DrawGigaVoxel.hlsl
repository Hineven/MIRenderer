// GigaVoxel VC chunk visibility-buffer rasterization, and the raster pass of
// the liquid layer.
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
// A draw covers one range of the triangles of a subchunk, one draw group (see
// GigaVoxelDrawGroup). The third word of its binding row packs the subchunk
// and the first triangle of the range (GIGA_VOXEL_DRAW_BINDING_*): the
// primitive id of the draw counts from that triangle, and the payload stores
// the subchunk-local index that the decode expects.
//
// Two pixel shaders share the vertex shader. DrawGigaVoxelVCPS draws the
// opaque subchunks. DrawGigaVoxelMaskedPS draws the binary triangles (the
// opaque and the masked ones) of the subchunks that hold a non-opaque
// triangle, without back-face culling: it reads the atlas texel of the pixel
// and discards the pixels the mask cuts out, before the payload and the depth
// are written.
//
// The liquid group takes its own pass, DrawGigaVoxelLiquidVS / PS. It draws
// over a copy of the depth of the binary layer and writes the liquid layer of
// the pixel: the color of the liquid times its coverage in rgb, and the
// coverage in alpha. The final image is L.rgb + (1 - L.a) * B. The liquid
// writes no visibility payload, it takes no part in the lighting of the
// binary layer.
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
// PSs that read a texel declare the few buffers they read themselves.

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
    uint   FirstTriangle : TEXCOORD4;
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
    uint SubchunkIndex = RenderableChunk.z & GIGA_VOXEL_DRAW_BINDING_SUBCHUNK_MASK;
    uint FirstTriangle = RenderableChunk.z >> GIGA_VOXEL_DRAW_BINDING_SUBCHUNK_BITS;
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
    Output.FirstTriangle = FirstTriangle;
    return Output;
}

// The visibility payload of one pixel of a VC subchunk.
uint4 EncodeGigaVoxelVCVisibility (
    DrawGigaVoxelVCVSOut Input,
    uint ChunkPrimitiveIndex,
    float3 Barycentrics
) {
    // Payload layout: see the header comment. The primitive index is that of
    // the subchunk, not of the drawn range.
    uint BaryYF16 = f32tof16(Barycentrics.y) & 0xFFFFu;
    uint BaryZF16 = f32tof16(Barycentrics.z) & 0xFFFFu;
    uint SubchunkPrimitiveIndex = Input.FirstTriangle + ChunkPrimitiveIndex;
    return uint4(
        Input.RenderableIndexType,
        Input.DrawItemIndex,
        (SubchunkPrimitiveIndex & 0xFFFFu) | (BaryYF16 << 16),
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

// The triangle under a pixel of a raster draw, for the passes that read the
// texel of the pixel themselves. `PrimitiveIndex` is subchunk-local.
struct GigaVoxelRasterSurface {
    float3 LocalPosition;
    float3 FaceNormal;
    uint MaterialEntry;
};

GigaVoxelRasterSurface ResolveGigaVoxelRasterSurface (
    uint GlobalChunkIndex,
    uint SubchunkIndex,
    uint PrimitiveIndex,
    float3 Barycentrics
) {
    GigaVoxelChunkHeader CH = GigaVoxelChunkHeaderBuffer[GlobalChunkIndex];
    uint SubchunkMetadataOffset, SubchunkMetadataCount;
    UnpackNonEmptySubchunkMetadataListOffset_Count(
        CH.NonEmptySubchunkMetadataListOffset_Count, SubchunkMetadataOffset, SubchunkMetadataCount
    );
    GigaVoxelChunkNonEmptySubchunkMetadata Subchunk =
        GigaVoxelChunkNonEmptySubchunkMetadataBuffer[SubchunkMetadataOffset + SubchunkIndex];
    // The material table is in chunk index-buffer order.
    uint MaterialEntry = GigaVoxelMaterialBuffer[
        CH.MaterialTableOffset + Subchunk.SubchunkIndexOffset / 3 + PrimitiveIndex];
    uint IndexOffset = CH.IndexOffset + Subchunk.SubchunkIndexOffset + PrimitiveIndex * 3;
    // Index values are subchunk-local; add both vertex bases.
    uint VertexBase = CH.VertexOffset + Subchunk.SubchunkVertexOffset;
    float3 P0 = GigaVoxelVertexBuffer[VertexBase + GigaVoxelIndexBuffer[IndexOffset + 0]].position;
    float3 P1 = GigaVoxelVertexBuffer[VertexBase + GigaVoxelIndexBuffer[IndexOffset + 1]].position;
    float3 P2 = GigaVoxelVertexBuffer[VertexBase + GigaVoxelIndexBuffer[IndexOffset + 2]].position;

    // The payload keeps the barycentrics as f16. Quantize them here as well,
    // so that the decode shades the texel this pass decided on.
    float BaryY = f16tof32(f32tof16(Barycentrics.y) & 0xFFFFu);
    float BaryZ = f16tof32(f32tof16(Barycentrics.z) & 0xFFFFu);

    GigaVoxelRasterSurface Surface = (GigaVoxelRasterSurface)0;
    Surface.LocalPosition = P0 * (1.0 - BaryY - BaryZ) + P1 * BaryY + P2 * BaryZ;
    // Axis-aligned faces: the triangle winding is the face normal.
    Surface.FaceNormal = normalize(cross(P1 - P0, P2 - P0));
    Surface.MaterialEntry = MaterialEntry;
    return Surface;
}

// Whether the chunk of a raster draw has a block atlas to read the texels
// from. An LFC node in direct colors has none.
bool GigaVoxelRasterHasAtlas (GigaVoxelHeader GV, GigaVoxelChunkHeader CH) {
    return CH.MaterialMode == GIGA_VOXEL_MATERIAL_MODE_ATLAS && GV.AtlasBindlessIndex != 0xFFFFFFFFu;
}

// The texel of the block atlas under the pixel. The chunk must have an atlas.
float4 SampleGigaVoxelRasterTexel (
    GigaVoxelHeader GV,
    GigaVoxelRasterSurface Surface
) {
    float2 AtlasUV = GigaVoxelAtlasUV(
        GigaVoxelFaceTileUV(Surface.LocalPosition, Surface.FaceNormal),
        GigaVoxelAtlasTileOriginUV(Surface.MaterialEntry & 0xFFFFu));
    return GetBindlessSRV(GV.AtlasBindlessIndex).SampleLevel(PointWrapSampler, AtlasUV, 0);
}

DrawGigaVoxelVCPSOut DrawGigaVoxelMaskedPS (
    DrawGigaVoxelVCVSOut Input,
    uint ChunkPrimitiveIndex : SV_PrimitiveID,
    float3 Barycentrics : SV_BaryCentrics
) {
    uint RenderableIndex = Input.RenderableIndexType & 0xFFFFFu;
    GigaVoxelHeader GV = GigaVoxelHeaderBuffer[
        GetGigaVoxelInstanceHeader(RenderableHeaderBuffer[RenderableIndex]).GigaVoxelIndex];
    GigaVoxelChunkHeader CH = GigaVoxelChunkHeaderBuffer[Input.GlobalChunkIndex];

    if (GigaVoxelRasterHasAtlas(GV, CH)) {
        GigaVoxelRasterSurface Surface = ResolveGigaVoxelRasterSurface(
            Input.GlobalChunkIndex, Input.SubchunkIndex,
            Input.FirstTriangle + ChunkPrimitiveIndex, Barycentrics);
        float Opacity = SampleGigaVoxelRasterTexel(GV, Surface).a;
        if (Opacity < GIGA_VOXEL_ALPHA_MASK_CUTOFF) {
            discard;
        }
    }

    DrawGigaVoxelVCPSOut Output = (DrawGigaVoxelVCPSOut)0;
    Output.Visibility = EncodeGigaVoxelVCVisibility(Input, ChunkPrimitiveIndex, Barycentrics);
    return Output;
}

// =============================================================================
// Liquid
//
// The liquid triangles of a subchunk are drawn after the G-buffer of the
// binary layer, over a copy of its depth: a liquid surface shows in front of
// what the binary layer drew behind it, and hides behind what it drew in
// front. The PS writes the liquid layer of the pixel, a premultiplied layer:
// rgb is the color of the liquid times its coverage, alpha the coverage. Its
// alpha is the mask the shading of the liquid reads. The PS also writes the
// normal of the face the pixel lies on: a chunk places its liquid triangles
// by a translation, so their normal in the chunk is their normal in the
// render space.
//
// The pass is recorded without back-face culling: from below the surface its
// triangles are seen from their back.
// =============================================================================
StructuredBuffer<GigaVoxelChunkBaseTransform> PrevGigaVoxelChunkTransformBuffer;
StructuredBuffer<uint> RenderableHashBuffer;
StructuredBuffer<uint> PrevRenderableHashBuffer;

struct DrawGigaVoxelLiquidVSOut {
    float4 Position : SV_POSITION;
    uint   RenderableIndex : TEXCOORD0;
    uint   GlobalChunkIndex : TEXCOORD1;
    uint   SubchunkIndex : TEXCOORD2;
    uint   FirstTriangle : TEXCOORD3;
    // Chunk-local positions are affine in the barycentrics, so the render
    // space positions interpolate exactly.
    float3 RenderPosition : TEXCOORD4;
    float3 PreviousRenderPosition : TEXCOORD5;
};

DrawGigaVoxelLiquidVSOut DrawGigaVoxelLiquidVS (
    float3 Position SEMANTICS(position),
    VERTEX_SHADER_INSTANCE_INDEX_SV_PARAMS
) {
    uint4 RenderableChunk = RenderableIndexAndChunkIndexBuffer[VS_INSTANCE_INDEX];
    uint DrawItemIndex = RenderableChunk.y;

    const GigaVoxelChunkBaseTransform ChunkTransform = GigaVoxelChunkTransformBuffer[DrawItemIndex];
    const float3 RenderPosition = TransformPoint(
        GetGigaVoxelChunkToRenderTransform(ChunkTransform, View.RenderBase), Position);
    // The motion of the surface goes through the placement the chunk had in
    // the previous frame, the way DecodeVisibility computes it.
    const GigaVoxelChunkBaseTransform PreviousChunkTransform =
        PrevGigaVoxelChunkTransformBuffer[DrawItemIndex];
    const float3 PreviousRenderPosition = TransformPoint(
        GetGigaVoxelChunkToRenderTransform(PreviousChunkTransform, View.RenderBase), Position);

    DrawGigaVoxelLiquidVSOut Output = (DrawGigaVoxelLiquidVSOut)0;
    Output.Position = mul(View.Camera.RenderToNDC_ReversedZ, float4(RenderPosition, 1));
    Output.RenderableIndex = RenderableChunk.x;
    Output.GlobalChunkIndex = RenderableChunk.w;
    Output.SubchunkIndex = RenderableChunk.z & GIGA_VOXEL_DRAW_BINDING_SUBCHUNK_MASK;
    Output.FirstTriangle = RenderableChunk.z >> GIGA_VOXEL_DRAW_BINDING_SUBCHUNK_BITS;
    Output.RenderPosition = RenderPosition;
    Output.PreviousRenderPosition = PreviousRenderPosition;
    return Output;
}

struct DrawGigaVoxelLiquidPSOut {
    float4 Layer : SV_TARGET0;      // rgb = color * coverage, a = coverage
    // xy = motion in NDC. The target is RG32F and takes xy only; the output is
    // a float4 because the RHI only accepts four-component float outputs.
    float4 MotionVector : SV_TARGET1;
    // xyz = the normal of the face in the render space, mapped to 0..1.
    float4 Normal : SV_TARGET2;
};

DrawGigaVoxelLiquidPSOut DrawGigaVoxelLiquidPS (
    DrawGigaVoxelLiquidVSOut Input,
    uint ChunkPrimitiveIndex : SV_PrimitiveID,
    float3 Barycentrics : SV_BaryCentrics
) {
    uint RenderableIndex = Input.RenderableIndex;
    GigaVoxelHeader GV = GigaVoxelHeaderBuffer[
        GetGigaVoxelInstanceHeader(RenderableHeaderBuffer[RenderableIndex]).GigaVoxelIndex];
    GigaVoxelChunkHeader CH = GigaVoxelChunkHeaderBuffer[Input.GlobalChunkIndex];

    GigaVoxelRasterSurface Surface = ResolveGigaVoxelRasterSurface(
        Input.GlobalChunkIndex, Input.SubchunkIndex,
        Input.FirstTriangle + ChunkPrimitiveIndex, Barycentrics);

    // The coverage of the liquid is the alpha of its texel.
    float3 Color = float3(1.0, 1.0, 1.0);
    float Coverage = 1.0;
    if (GigaVoxelRasterHasAtlas(GV, CH)) {
        float4 Texel = SampleGigaVoxelRasterTexel(GV, Surface);
        Color = Texel.rgb;
        Coverage = Texel.a;
    }

    // The motion of the surface between the frames, with the jitter of both
    // removed, as the motion vectors of the binary layer are.
    CameraParameters C = GetActiveCamera();
    float4 PreviousClip = mul(View.PreviousCamera.RenderToNDC, float4(Input.PreviousRenderPosition, 1));
    float2 PreviousNDC = PreviousClip.xy / max(PreviousClip.w, 1e-8f);
    PreviousNDC -= C.PrevJitter;
    float4 CurrentClip = mul(View.Camera.RenderToNDC, float4(Input.RenderPosition, 1));
    float2 CurrentNDC = CurrentClip.xy / max(CurrentClip.w, 1e-8f);
    CurrentNDC -= C.Jitter;
    bool ValidHistory = RenderableHashBuffer[RenderableIndex] == PrevRenderableHashBuffer[RenderableIndex];
    float2 Motion = ValidHistory ? (CurrentNDC - PreviousNDC) : float2(0.0f, 0.0f);

    DrawGigaVoxelLiquidPSOut Output = (DrawGigaVoxelLiquidPSOut)0;
    Output.Layer = float4(Color * Coverage, Coverage);
    Output.MotionVector = float4(Motion, 0.0, 0.0);
    Output.Normal = float4(Surface.FaceNormal * 0.5f + 0.5f, 1.0f);
    return Output;
}
