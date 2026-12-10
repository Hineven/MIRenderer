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
//
// The passes of the last section repair the pixels that the binary raster
// passes left empty although the centre of the pixel lies on a triangle.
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

// The three vertices of a subchunk-local triangle of a chunk, chunk-local.
void LoadGigaVoxelChunkTriangle (
    GigaVoxelChunkHeader CH,
    uint SubchunkIndex,
    uint PrimitiveIndex,
    out float3 P0,
    out float3 P1,
    out float3 P2
) {
    uint SubchunkMetadataOffset, SubchunkMetadataCount;
    UnpackNonEmptySubchunkMetadataListOffset_Count(
        CH.NonEmptySubchunkMetadataListOffset_Count, SubchunkMetadataOffset, SubchunkMetadataCount
    );
    GigaVoxelChunkNonEmptySubchunkMetadata Subchunk =
        GigaVoxelChunkNonEmptySubchunkMetadataBuffer[SubchunkMetadataOffset + SubchunkIndex];
    uint IndexOffset = CH.IndexOffset + Subchunk.SubchunkIndexOffset + PrimitiveIndex * 3;
    // Index values are subchunk-local; add both vertex bases.
    uint VertexBase = CH.VertexOffset + Subchunk.SubchunkVertexOffset;
    P0 = GigaVoxelVertexBuffer[VertexBase + GigaVoxelIndexBuffer[IndexOffset + 0]].position;
    P1 = GigaVoxelVertexBuffer[VertexBase + GigaVoxelIndexBuffer[IndexOffset + 1]].position;
    P2 = GigaVoxelVertexBuffer[VertexBase + GigaVoxelIndexBuffer[IndexOffset + 2]].position;
}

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
    float3 P0, P1, P2;
    LoadGigaVoxelChunkTriangle(CH, SubchunkIndex, PrimitiveIndex, P0, P1, P2);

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

// Whether the alpha mask of the chunk cuts the pixel out. A chunk without an
// atlas, an LFC node in direct colors, cuts nothing.
bool GigaVoxelRasterCutByAlphaMask (
    uint RenderableIndex,
    uint GlobalChunkIndex,
    uint SubchunkIndex,
    uint PrimitiveIndex,
    float3 Barycentrics
) {
    GigaVoxelHeader GV = GigaVoxelHeaderBuffer[
        GetGigaVoxelInstanceHeader(RenderableHeaderBuffer[RenderableIndex]).GigaVoxelIndex];
    GigaVoxelChunkHeader CH = GigaVoxelChunkHeaderBuffer[GlobalChunkIndex];
    if (!GigaVoxelRasterHasAtlas(GV, CH)) return false;
    GigaVoxelRasterSurface Surface = ResolveGigaVoxelRasterSurface(
        GlobalChunkIndex, SubchunkIndex, PrimitiveIndex, Barycentrics);
    return SampleGigaVoxelRasterTexel(GV, Surface).a < GIGA_VOXEL_ALPHA_MASK_CUTOFF;
}

DrawGigaVoxelVCPSOut DrawGigaVoxelMaskedPS (
    DrawGigaVoxelVCVSOut Input,
    uint ChunkPrimitiveIndex : SV_PrimitiveID,
    float3 Barycentrics : SV_BaryCentrics
) {
    if (GigaVoxelRasterCutByAlphaMask(Input.RenderableIndexType & 0xFFFFFu, Input.GlobalChunkIndex,
            Input.SubchunkIndex, Input.FirstTriangle + ChunkPrimitiveIndex, Barycentrics)) {
        discard;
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

// =============================================================================
// Visibility holes
//
// A raster pass leaves a pixel empty now and then although the centre of the
// pixel lies on a triangle: at a T junction between two quads (greedy meshing
// puts one between the quads of two meshing units) the rounding of the vertex
// transform and the snapping of the rasterizer open a crack of a fraction of a
// pixel, and an empty pixel is the sky from DecodeVisibility on.
//
// FindGigaVoxelVisibilityHoles tests an empty pixel against the triangles
// under its eight neighbours. A triangle claims the pixel when the centre of
// the pixel lies inside it, within GIGA_VOXEL_HOLE_INSIDE_TOLERANCE, and the
// texel under the centre passes the alpha mask, whatever pass drew the
// triangle. The triangle nearest to the camera wins, and the record holds the
// payload of the centre of the pixel.
//
// FillGigaVoxelVisibilityHoles draws a quad over the pixel of every record.
// The corners of the quad lie on the plane of the triangle, so the depth that
// is written is the depth of the triangle at the centre of the pixel.
// =============================================================================
StructuredBuffer<GigaVoxelVisibilityHole> GigaVoxelVisibilityHoles;
RWStructuredBuffer<GigaVoxelVisibilityHole> RWGigaVoxelVisibilityHoles;
RWStructuredBuffer<uint> RWGigaVoxelVisibilityHoleCount;

Texture2D<float> DepthTexture;
Texture2D<uint4> VisibilityTexture;

// A centre lies inside a triangle while it is less than this far outside, in
// pixels. The vertex transform of a far triangle and the snapping of the
// rasterizer each move an edge by a few hundredths of a pixel.
#define GIGA_VOXEL_HOLE_INSIDE_TOLERANCE (1.0f / 32.0f)

// The eight neighbours of a pixel.
static const int2 kGigaVoxelHoleNeighborOffsets[8] = {
    int2(-1, -1), int2(0, -1), int2(1, -1),
    int2(-1,  0),              int2(1,  0),
    int2(-1,  1), int2(0,  1), int2(1,  1),
};

// The corners of the pixel, in the order of the two triangles over it.
static const uint2 kGigaVoxelHoleQuadCorners[6] = {
    uint2(0, 0), uint2(1, 0), uint2(0, 1),
    uint2(0, 1), uint2(1, 0), uint2(1, 1),
};

// The z of the cross product of two screen vectors.
float GigaVoxelScreenTurn (float2 A, float2 B) {
    return A.x * B.y - A.y * B.x;
}

// The point of the plane of a triangle, in clip space, that projects to a
// screen position. S0 to S2 are the screen positions of its vertices, in
// pixels. Outputs the barycentrics of the point on the triangle.
float4 GigaVoxelPointOnTrianglePlane (
    float4 ClipPosition[3],
    float2 S0,
    float2 S1,
    float2 S2,
    float2 ScreenPosition,
    out float3 Barycentrics
) {
    float2 E01 = S1 - S0;
    float2 E02 = S2 - S0;
    float2 P = ScreenPosition - S0;
    float InvTwiceArea = 1.0f / GigaVoxelScreenTurn(E01, E02);
    // The barycentrics of the screen, weighed by w for the perspective.
    float L1 = GigaVoxelScreenTurn(P, E02) * InvTwiceArea;
    float L2 = GigaVoxelScreenTurn(E01, P) * InvTwiceArea;
    float3 InverseW = float3((1.0f - L1 - L2) / ClipPosition[0].w,
                             L1 / ClipPosition[1].w, L2 / ClipPosition[2].w);
    Barycentrics = InverseW / (InverseW.x + InverseW.y + InverseW.z);
    return ClipPosition[0] * Barycentrics.x
         + ClipPosition[1] * Barycentrics.y
         + ClipPosition[2] * Barycentrics.z;
}

// Whether the triangle of a visibility payload claims an empty pixel: the
// centre of the pixel lies on the triangle and its texel survives the alpha
// mask. PixelPosition is the centre, in pixels. Outputs the clip positions of
// the triangle, the visibility of the centre of the pixel and its reversed-z
// depth.
bool GigaVoxelTriangleClaimsPixel (
    uint4 Neighbor,
    float2 PixelPosition,
    out float4 ClipPosition[3],
    out uint4 Visibility,
    out float Depth
) {
    Depth = 0.0f;
    Visibility = 0;
    ClipPosition[0] = 0.0f.xxxx;
    ClipPosition[1] = 0.0f.xxxx;
    ClipPosition[2] = 0.0f.xxxx;

    uint DrawItemIndex = Neighbor.y;
    uint SubchunkIndex = Neighbor.w >> 16;
    uint PrimitiveIndex = Neighbor.z & 0xFFFFu;
    uint RenderableIndex = Neighbor.x & 0xFFFFFu;

    // The chunk is placed and projected as in DrawGigaVoxelVCVS.
    const GigaVoxelChunkBaseTransform ChunkTransform = GigaVoxelChunkTransformBuffer[DrawItemIndex];
    const uint GlobalChunkIndex = ChunkTransform.ChunkHeaderIndex;
    const GigaVoxelChunkHeader CH = GigaVoxelChunkHeaderBuffer[GlobalChunkIndex];
    float3 P0, P1, P2;
    LoadGigaVoxelChunkTriangle(CH, SubchunkIndex, PrimitiveIndex, P0, P1, P2);
    const float3x4 ChunkToRender = GetGigaVoxelChunkToRenderTransform(ChunkTransform, View.RenderBase);
    ClipPosition[0] = mul(View.Camera.RenderToNDC_ReversedZ, float4(TransformPoint(ChunkToRender, P0), 1));
    ClipPosition[1] = mul(View.Camera.RenderToNDC_ReversedZ, float4(TransformPoint(ChunkToRender, P1), 1));
    ClipPosition[2] = mul(View.Camera.RenderToNDC_ReversedZ, float4(TransformPoint(ChunkToRender, P2), 1));
    // A vertex in front of the near plane projects to the wrong side of the
    // screen, and the rasterizer clips such a triangle instead.
    if (min(ClipPosition[0].w, min(ClipPosition[1].w, ClipPosition[2].w))
            < View.Camera.NearPlane) return false;

    // The screen positions of the vertices, relative to the centre of the pixel.
    float2 S0 = NDC2ToScreenPosition(View.Camera, ClipPosition[0].xy / ClipPosition[0].w) - PixelPosition;
    float2 S1 = NDC2ToScreenPosition(View.Camera, ClipPosition[1].xy / ClipPosition[1].w) - PixelPosition;
    float2 S2 = NDC2ToScreenPosition(View.Camera, ClipPosition[2].xy / ClipPosition[2].w) - PixelPosition;
    float2 E01 = S1 - S0;
    float2 E12 = S2 - S1;
    float2 E20 = S0 - S2;
    float TwiceArea = GigaVoxelScreenTurn(E01, S2 - S0);
    // The triangle is edge-on.
    if (TwiceArea == 0.0f) return false;
    // The distance of the centre from an edge is positive inside the triangle.
    float Orientation = TwiceArea > 0.0f ? 1.0f : -1.0f;
    float Margin = min(min(
            Orientation * GigaVoxelScreenTurn(E01, -S0) / length(E01),
            Orientation * GigaVoxelScreenTurn(E12, -S1) / length(E12)),
        Orientation * GigaVoxelScreenTurn(E20, -S2) / length(E20));
    if (Margin < -GIGA_VOXEL_HOLE_INSIDE_TOLERANCE) return false;

    float3 Barycentrics;
    float4 Center = GigaVoxelPointOnTrianglePlane(
        ClipPosition, S0, S1, S2, float2(0.0f, 0.0f), Barycentrics);
    Depth = Center.z / Center.w;

    DrawGigaVoxelVCVSOut Input = (DrawGigaVoxelVCVSOut)0;
    Input.RenderableIndexType = Neighbor.x;
    Input.DrawItemIndex = DrawItemIndex;
    Input.SubchunkIndex = SubchunkIndex;
    // A payload counts the primitive in the subchunk.
    Input.FirstTriangle = 0;
    Visibility = EncodeGigaVoxelVCVisibility(Input, PrimitiveIndex, Barycentrics);

    return !GigaVoxelRasterCutByAlphaMask(
        RenderableIndex, GlobalChunkIndex, SubchunkIndex, PrimitiveIndex, Barycentrics);
}

[numthreads(8, 8, 1)]
void FindGigaVoxelVisibilityHoles (uint3 DispatchID : SV_DispatchThreadID) {
    uint2 Pixel = DispatchID.xy;
    uint2 Size = View.Camera.FilmDimensions;
    if (any(Pixel >= Size)) return;
    if (DepthTexture.Load(uint3(Pixel, 0)).x != 0.0f) return;

    float2 PixelPosition = float2(Pixel) + 0.5f.xx;
    // The triangles under the neighbours met so far: a triangle under several
    // of them is tested once.
    uint3 SeenTriangles[8];
    float4 BestClipPosition[3] = {(float4)0, (float4)0, (float4)0};
    uint4 BestVisibility = 0;
    float BestDepth = 0.0f;
    [loop]
    for (uint n = 0; n < 8; n++) {
        int2 NeighborPixel = int2(Pixel) + kGigaVoxelHoleNeighborOffsets[n];
        if (any(NeighborPixel < 0) || any(NeighborPixel >= int2(Size))) continue;
        uint4 Neighbor = VisibilityTexture.Load(uint3(NeighborPixel, 0));
        // An empty pixel, or one of another renderable type.
        if ((Neighbor.x >> 20) != MI_RENDERABLE_TYPE_GigaVoxel) continue;
        uint3 Triangle = uint3(Neighbor.y, Neighbor.w >> 16, Neighbor.z & 0xFFFFu);
        bool Seen = false;
        for (uint m = 0; m < n; m++) Seen = Seen || all(SeenTriangles[m] == Triangle);
        SeenTriangles[n] = Triangle;
        if (Seen) continue;

        float4 ClipPosition[3];
        uint4 Visibility;
        float Depth;
        if (!GigaVoxelTriangleClaimsPixel(Neighbor, PixelPosition, ClipPosition, Visibility, Depth)) continue;
        // Reversed-z: the larger depth is nearer.
        if (Depth <= BestDepth) continue;
        BestDepth = Depth;
        BestVisibility = Visibility;
        BestClipPosition = ClipPosition;
    }
    if (BestDepth == 0.0f) return;

    GigaVoxelVisibilityHole Hole = (GigaVoxelVisibilityHole)0;
    Hole.ClipPosition = BestClipPosition;
    Hole.Visibility = BestVisibility;
    Hole.Pixel = Pixel;
    uint Slot;
    InterlockedAdd(RWGigaVoxelVisibilityHoleCount[0], 1, Slot);
    // A count above the capacity empties the command of the draw.
    if (Slot < GIGA_VOXEL_MAX_VISIBILITY_HOLES) {
        RWGigaVoxelVisibilityHoles[Slot] = Hole;
    }
}

struct FillGigaVoxelVisibilityHolesVSOut {
    float4 Position : SV_POSITION;
    uint4 Visibility : TEXCOORD0;
};

FillGigaVoxelVisibilityHolesVSOut FillGigaVoxelVisibilityHolesVS (
    uint VertexIndex : SV_VertexID,
    VERTEX_SHADER_INSTANCE_INDEX_SV_PARAMS
) {
    GigaVoxelVisibilityHole Hole = GigaVoxelVisibilityHoles[VS_INSTANCE_INDEX];
    // A corner of the pixel of the record.
    float2 CornerPosition = NDC2ToScreenPosition(View.Camera, UVToNDC2(
        float2(Hole.Pixel + kGigaVoxelHoleQuadCorners[VertexIndex]) * View.Camera.InvFilmDimensions));

    FillGigaVoxelVisibilityHolesVSOut Output = (FillGigaVoxelVisibilityHolesVSOut)0;
    float3 Barycentrics;
    Output.Position = GigaVoxelPointOnTrianglePlane(Hole.ClipPosition,
        NDC2ToScreenPosition(View.Camera, Hole.ClipPosition[0].xy / Hole.ClipPosition[0].w),
        NDC2ToScreenPosition(View.Camera, Hole.ClipPosition[1].xy / Hole.ClipPosition[1].w),
        NDC2ToScreenPosition(View.Camera, Hole.ClipPosition[2].xy / Hole.ClipPosition[2].w),
        CornerPosition, Barycentrics);
    Output.Visibility = Hole.Visibility;
    return Output;
}

DrawGigaVoxelVCPSOut FillGigaVoxelVisibilityHolesPS (FillGigaVoxelVisibilityHolesVSOut Input) {
    DrawGigaVoxelVCPSOut Output = (DrawGigaVoxelVCPSOut)0;
    Output.Visibility = Input.Visibility;
    return Output;
}
