/*
 * Created: 2026/12/05
 * Author:  hineven
 * See LICENSE for licensing.
 */

// Outline of the block the crosshair points at, a pass of the forward stage of
// the view. The twelve edges of the block are drawn as bands of a width in
// pixels. There is no vertex buffer: one draw covers 72 vertices, six per edge,
// which form the two triangles of a band.

#include "shared/SharedView.hlsl"

struct SelectionBoxUB {
    // Render space
    float3 BoxMin;
    float Padding0;
    float3 BoxMax;
    float Padding1;
    // Linear RGB and alpha
    float4 Color;
    // Of the color target, in pixels
    uint2 OutputDimensions;
    float HalfWidthPixels;
    float Padding2;
};
ConstantBuffer<SelectionBoxUB> UB;

// An end of an edge that lies behind the camera is moved to this distance in
// front of it.
static const float kClampW = 1e-4;
// How far that end is then moved along the edge, in diagonals of the target.
static const float kClampLength = 4.0;

// Corner i: the bits of x, y and z choose between BoxMin and BoxMax.
float3 Corner (uint index) {
    return lerp(UB.BoxMin, UB.BoxMax, float3(index & 1u, (index >> 1) & 1u, (index >> 2) & 1u));
}

// The ends of the twelve edges: four along each axis.
static const uint2 kEdges[12] = {
    {0, 1}, {2, 3}, {4, 5}, {6, 7},
    {0, 2}, {1, 3}, {4, 6}, {5, 7},
    {0, 4}, {1, 5}, {2, 6}, {3, 7},
};

// A vertex of a band: which end of the edge (0 or 1) and which side of it
// (-1 or 1). In order, the vertices form the triangles (a-, b-, a+) and
// (b-, b+, a+).
static const float2 kVertices[6] = {
    {0, -1}, {1, -1}, {0, 1}, {1, -1}, {1, 1}, {0, 1},
};

// The two ends of an edge as the band uses them. An end in front of the camera
// keeps its clip position. An end behind it has no place on screen: the band
// runs from the other end towards the point on the horizon the edge leads to,
// and stops a little in front of the camera.
// False when the edge has no part in front of the camera, or when it points at
// the camera and is a point on screen. The ends are then the same, and the band
// has no area.
bool ResolveEnds (float4 a, float4 b, out float4 out_a, out float4 out_b) {
    out_a = float4(0, 0, 0, kClampW);
    out_b = out_a;
    if (a.w > kClampW && b.w > kClampW) {
        out_a = a;
        out_b = b;
        return true;
    }
    if (a.w <= kClampW && b.w <= kClampW) return false;
    if (a.w <= kClampW) {
        float4 swap = a;
        a = b;
        b = swap;
    }
    // Where the line on screen through both ends meets the plane of the camera.
    // In NDC units up to a factor, which the normalization below removes.
    float2 to_horizon = a.w * b.xy - b.w * a.xy;
    float2 to_horizon_pixels = to_horizon * (0.5 * float2(UB.OutputDimensions));
    float horizon_distance = length(to_horizon_pixels);
    if (horizon_distance < 1e-6) return false;
    float2 ndc_per_pixel = 2.0 / float2(UB.OutputDimensions);
    float2 direction = to_horizon_pixels / horizon_distance * ndc_per_pixel;
    float reach = kClampLength * length(float2(UB.OutputDimensions));
    out_a = a;
    out_b = float4((a.xy / a.w + direction * reach) * kClampW, kClampW * 0.999, kClampW);
    return true;
}

struct SelectionBoxVSOut {
    float4 Position : SV_POSITION;
    // Signed distance from the centre of the band, in pixels.
    float Offset : TEXCOORD0;
};

SelectionBoxVSOut SelectionBoxVS (uint VertexIndex : SV_VertexID) {
    uint2 edge = kEdges[VertexIndex / 6u];
    float2 vertex = kVertices[VertexIndex % 6u];
    float4 end_a;
    float4 end_b;
    bool visible = ResolveEnds(
        mul(View.Camera.RenderToNDC_ReversedZ, float4(Corner(edge.x), 1)),
        mul(View.Camera.RenderToNDC_ReversedZ, float4(Corner(edge.y), 1)),
        end_a, end_b);

    // The unit normal of the band on screen, in NDC units.
    float2 normal = 0;
    if (visible) {
        float2 to_pixels = 0.5 * float2(UB.OutputDimensions);
        float2 to_ndc = 2.0 / float2(UB.OutputDimensions);
        float2 along = (end_b.xy / end_b.w - end_a.xy / end_a.w) * to_pixels;
        float along_length = length(along);
        if (along_length > 1e-6) {
            normal = float2(-along.y, along.x) / along_length * to_ndc;
        }
    }

    float4 end = vertex.x < 0.5 ? end_a : end_b;
    // The offset grows with w, so that the band keeps its width in pixels.
    float4 position = end;
    position.xy += normal * (UB.HalfWidthPixels * vertex.y * end.w);

    SelectionBoxVSOut output;
    output.Position = position;
    output.Offset = UB.HalfWidthPixels * vertex.y;
    return output;
}

struct SelectionBoxPSOut {
    float4 Color : SV_TARGET0;
};

SelectionBoxPSOut SelectionBoxPS (SelectionBoxVSOut input) {
    // A pixel is covered fully up to the inner half of the band. The coverage
    // fades over one pixel around the edge of the band.
    float coverage = saturate(UB.HalfWidthPixels + 0.5 - abs(input.Offset));

    SelectionBoxPSOut output;
    output.Color = float4(UB.Color.rgb, UB.Color.a * coverage);
    return output;
}
