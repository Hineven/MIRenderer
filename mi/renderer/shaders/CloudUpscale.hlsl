/*
 * Created: 2026/08/10
 * Author:  hineven
 * See LICENSE for licensing.
 */

// Full-resolution cloud reconstruction. Bilinear taps whose first dense sample lies behind
// the current opaque surface are rejected; clear taps remain valid transparent samples.

#include "resources/CommonSamplerResources.hlsl"
#include "shared/SharedView.hlsl"
#include "headers/Camera.hlsl"
#include "Cloud.hlsl"

Texture2D<float4> HalfRadiance;
Texture2D<float2> HalfDepth;       // R=scaled centroid, G=scaled first dense sample

RWTexture2D<float4> FullRadiance;
RWTexture2D<float2> FullDepth;     // R=centroid metres, G=first dense sample metres

[numthreads(8, 8, 1)]
void CloudUpscaleMain (uint2 tid : SV_DispatchThreadID) {
    CameraParameters C = GetActiveCamera();
    if (any(tid >= C.FilmDimensions)) return;

    uint2 HalfDims = uint2(Cloud.HalfFilmDimensions_X, Cloud.HalfFilmDimensions_Y);
    float2 FullUV = (float2(tid) + 0.5f) * C.InvFilmDimensions;
    float GeometryDepth = G_Depth.Load(uint3(tid, 0));
    GeometryDepth = GeometryDepth == 0.0f
        ? 1e9f : ReversedZDepthToLinearDepth(C, GeometryDepth);
    float OcclusionTolerance = max(1.0f, GeometryDepth * 1e-4f);

    float2 Coord = FullUV * float2(HalfDims) - 0.5f;
    int2 Base = int2(floor(Coord));
    float2 Fraction = frac(Coord);
    float4 Sum = 0.0f;
    float WeightSum = 0.0f;
    float BestWeight = -1.0f;
    float2 BestDepth = 0.0f;

    [unroll]
    for (uint i = 0; i < 4; ++i) {
        int2 Offset = int2(i & 1u, i >> 1u);
        int2 Pixel = clamp(Base + Offset, int2(0, 0), int2(HalfDims) - 1);
        float4 Sample = HalfRadiance.Load(uint3(Pixel, 0));
        float2 Depth = HalfDepth.Load(uint3(Pixel, 0));
        float Entry = DecodeCloudDepth(Depth.g);
        // A clear tap is valid on both sides of a silhouette. Only actual cloud
        // contribution can be occluded by the full-resolution opaque surface.
        bool Visible = Sample.a >= 0.999f || Entry <= GeometryDepth + OcclusionTolerance;
        float Bilinear = (Offset.x == 0 ? 1.0f - Fraction.x : Fraction.x)
                       * (Offset.y == 0 ? 1.0f - Fraction.y : Fraction.y);
        float Weight = Visible ? Bilinear : 0.0f;
        Sum += Sample * Weight;
        WeightSum += Weight;
        if (Weight > BestWeight) {
            BestWeight = Weight;
            BestDepth = Depth;
        }
    }

    if (WeightSum > 0.0f) {
        FullRadiance[tid] = Sum / WeightSum;
        FullDepth[tid] = float2(DecodeCloudDepth(BestDepth.r),
                                DecodeCloudDepth(BestDepth.g));
    } else {
        FullRadiance[tid] = float4(0.0f, 0.0f, 0.0f, 1.0f);
        FullDepth[tid] = float2(1e9f, 1e9f);
    }
}
