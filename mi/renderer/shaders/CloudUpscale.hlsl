/*
 * Created: 2026/08/10
 * Author:  hineven
 * See LICENSE for licensing.
 */

// Cloud depth-aware bilateral upscale pass.

#include "resources/CommonSamplerResources.hlsl"
#include "shared/SharedView.hlsl"
#include "headers/Camera.hlsl"
// CloudParameters + the `Cloud` cbuffer + helpers (G_Depth, samplers from Cloud.hlsl).
#include "Cloud.hlsl"

Texture2D<float4> HalfRadiance;  // half-res radiance (RGB) + transmittance (A)
Texture2D<float>  HalfDepth;     // half-res cloud depth (march-exit t distance), .r
// G_Depth (full-res reversed-Z geometry depth) is declared in Cloud.hlsl (included above).

RWTexture2D<float4> FullRadiance; // full-res output consumed by composition
RWTexture2D<float>  FullDepth;    // full-res cloud march depth: aerial perspective for
                                  // cloud-over-sky pixels in LightingComposition (sentinel
                                  // 1e9 where no cloud — composition skips those pixels)

[numthreads(8, 8, 1)]
void CloudUpscaleMain (uint2 tid : SV_DispatchThreadID) {
    CameraParameters C = GetActiveCamera();
    if (any(tid >= C.FilmDimensions)) return;

    uint2 HalfDims = uint2(Cloud.HalfFilmDimensions_X, Cloud.HalfFilmDimensions_Y);

    // Full-res pixel → half-res UV (same [0,1] range).
    float2 FullUV = (float2(tid) + 0.5f) * C.InvFilmDimensions;

    // Geometry depth at this full-res pixel (for bilateral weighting).
    float ReversedZDepth = G_Depth.Load(uint3(tid, 0));
    float GeoLinearDepth = (ReversedZDepth <= 0.0f) ? 1e9f
                        : ReversedZDepthToLinearDepth(C, ReversedZDepth);

    // Bilateral footprint: the 4x4 half-res block around the bilinear position.
    float2 SamplePos = FullUV * float2(HalfDims) - 0.5f;
    int2 BaseTexel = int2(floor(SamplePos));
    float2 FracOffset = SamplePos - float2(BaseTexel);

    // The nearest texel is the reference for the similarity weights.
    float4 NearestSample = HalfRadiance.Load(uint3(clamp(BaseTexel, int2(0,0), int2(HalfDims)-1), 0));
    float NearestLuma = dot(NearestSample.rgb, float3(0.299f, 0.587f, 0.114f));
    // Self-scaling color sigma: 30% of the reference luma (HDR radiance spans ~[0,3]; a
    // fixed absolute sigma would over-blur dark shadows and under-blur bright tops).
    float ColorSigma = max(NearestLuma * 2.0f, Cloud.UpscaleColorSigma);
    float NearestCloudDepth = HalfDepth.Load(uint3(clamp(BaseTexel, int2(0, 0), int2(HalfDims) - 1), 0));

    float4 Acc = 0.0f.xxxx;
    float WeightSum = 0.0f;
    // Cloud depth (for composition's aerial perspective): average the depth over
    // CLOUD-PRESENT neighbors only — the 1e9 sky sentinel must not pollute the average.
    float DepthAcc = 0.0f, DepthWeightSum = 0.0f;
    [loop]
    for (int dy = -1; dy <= 2; dy++) {
        [loop]
        for (int dx = -1; dx <= 2; dx++) {
            int2 Offset = int2(dx, dy);
            uint2 HalfPixel = clamp(BaseTexel + Offset, int2(0, 0), int2(HalfDims) - 1);
            float4 HalfSample = HalfRadiance.Load(uint3(HalfPixel, 0));
            float  CloudDepth = HalfDepth.Load(uint3(HalfPixel, 0));

            // Spatial Gaussian around the sub-texel position (sigma 0.65).
            float2 TexelDist = float2(Offset) - FracOffset;
            float dist2 = dot(TexelDist, TexelDist);
            float SpatialWeight = exp(-dist2 / (2.0f * 0.65f * 0.65f));

            // Color-similarity weight (THE grain killer): jitter residual is high-frequency
            // zero-mean noise, so radiance-similar neighbors average it out; genuine shading
            // structure (larger luma deltas) is preserved.
            float Luma = dot(HalfSample.rgb, float3(0.299f, 0.587f, 0.114f));
            float LumaDiff = Luma - NearestLuma;
            float ColorWeight = exp(-(LumaDiff * LumaDiff) / (2.0f * ColorSigma * ColorSigma));

            // Geometry-depth weight: ONE-SIDED occlusion rejection — suppress ONLY
            // neighbors whose cloud sits BEHIND the geometry at this pixel (occluded
            // cloud must not bleed over silhouettes).
            float DepthWeight = 1.0f - saturate((CloudDepth - GeoLinearDepth) / 100.0f);

            // Alpha-similarity weight (soft anti-bleed): suppress neighbors whose
            // transmittance differs strongly from the nearest texel.
            float AlphaDiff = abs(HalfSample.a - NearestSample.a);
            float AlphaWeight = exp(-AlphaDiff * AlphaDiff / (5.0f * 0.25f * 0.25f));

            // Cloud-depth similarity weight: the term above only rejects cloud texels
            // behind geometry; this one suppresses cloud-to-cloud depth mixing.
            float CloudDepthDiff = CloudDepth - NearestCloudDepth;
            float CloudDepthWeight = exp(-(CloudDepthDiff * CloudDepthDiff) / (2.0f * 2000.0f * 2000.0f));

            float w = SpatialWeight * ColorWeight * DepthWeight * AlphaWeight * CloudDepthWeight;
            Acc += w * HalfSample;
            WeightSum += w;
            if (HalfSample.a < 0.999f && CloudDepth < 1e8f) {
                DepthAcc += w * CloudDepth;
                DepthWeightSum += w;
            }
        }
    }

    if (WeightSum > 1e-6f) {
        FullRadiance[tid] = Acc / WeightSum;
    } else {
        // All neighbors rejected by depth/alpha — fall back to a plain bilinear sample.
        FullRadiance[tid] = HalfRadiance.SampleLevel(LinearEdgeSampler, FullUV, 0);
    }
    // Full-res cloud depth: composition's aerial perspective uses it for cloud-over-sky
    // pixels (pure sky keeps the sentinel — composition skips aerial there, the environment
    // map already integrates the full atmosphere).
    FullDepth[tid] = (DepthWeightSum > 1e-6f) ? DepthAcc / DepthWeightSum : 1e9f;
}
