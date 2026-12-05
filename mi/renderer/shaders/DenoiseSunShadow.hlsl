/*
 * Denoiser of the sun lighting of the independent sun-light path: one ray per pixel toward the
 * solar disk, so a sample is either lit or shadowed and the share of lit samples is the
 * visibility. In the spirit of NRD REBLUR, reduced to what this signal needs.
 *
 * Temporal accumulation: the sun lighting is reprojected into the previous frame and blended into
 * the accumulated history. The history of a pixel is validated by the depth and the normal of its
 * reprojected position, then clipped into the range of the raw sun lighting of its 5 x 5
 * neighbourhood. Fully lit and fully shadowed regions are exactly constant from frame to frame,
 * so a history outside that range is stale: a shadow appeared or vanished on a surface that stayed
 * visible, which no reprojection test can see. The clip also hits penumbra pixels whose
 * neighbourhood sampled uniformly by chance, but only where the true visibility is close to 0 or
 * 1, where the clipped value is close to the truth.
 *
 * Spatial filtering: a-trous passes with an isotropic kernel, one by default (a 3 x 3 cross).
 * The penumbra of the sun is a few pixels wide next to its occluder; a wider kernel blurs thin
 * shadows. The taps are weighted by the normal, the plane distance and the luminance variance,
 * which the second moment in the alpha channel provides.
 */

#include "headers/Conventions.hlsl"
#include "headers/Camera.hlsl"
#include "headers/GeometryBuffers.hlsl"
#include "headers/Math.hlsl"
#include "headers/MathConstants.hlsl"
#include "headers/Random.hlsl"
#include "headers/RadiometryAndColorSpace.hlsl"
#include "resources/CommonSamplerResources.hlsl"

#ifndef TILE_SIZE
#define TILE_SIZE 16
#endif
#ifndef BLUR_PASS
#define BLUR_PASS 0
#endif

// Half the side of the neighbourhood the history is clipped to
static const int kHistoryClampRadius = 2;

struct DenoiseSunShadowUB {
    uint  Reset;                  // 1 when the history cannot be used
    uint  FrameIndex;
    uint  MaxHistoryLength;
    float DepthHistoryThreshold;  // Relative depth threshold of the history reprojection

    float HistoryNormalSigma;     // Softness of the normal test applied to the history
    uint  HistoryClamp;           // 1 when the history is clipped to the range of the raw neighbourhood
    float LuminanceSigmaScale;    // Luminance difference tolerance, in standard deviations
    float MinLuminanceVariance;

    float NormalPower;            // Strictness of the normal weight of the filter taps
    float VarianceHistoryLength;  // Until this history length, a tap keeps the variance of a single sample
};

ConstantBuffer<DenoiseSunShadowUB> UB;

Texture2D<float4>  G_Normal;
Texture2D<float>   G_Depth;

Texture2D<float>   PreviousDepthTexture;
Texture2D<float3>  PreviousNormalTexture;

// The sun lighting of the frame: rgb = irradiance * NdotL * visibility, one sample per pixel
Texture2D<float4>  InRadianceTexture;
Texture2D<float4>  PreviousRadianceTexture;
Texture2D<float>   PreviousHistoryLengthTexture;

SamplerState PointBorder0Sampler;

[[vk::image_format("rgba16f")]]
RWTexture2D<float4> RWTemporalRadianceTexture; // RGB = accumulated radiance, A = luminance second moment
[[vk::image_format("r8")]]
RWTexture2D<float> RWHistoryLengthTexture;

Texture2D<float4>  BlurInputTexture;
Texture2D<float>   HistoryLengthTexture;
[[vk::image_format("rgba16f")]]
RWTexture2D<float4> RWBlurOutputTexture;

bool IsOutOfFilm (int2 PixelCoords) {
    CameraParameters C = GetActiveCamera();
    return any(PixelCoords < 0) || any(PixelCoords >= int2(C.FilmDimensions));
}

// Radiance is linear: so is its luminance.
float Luminance (float3 Radiance) {
    return LinearColorToLuminance(max(Radiance, 0.0f.xxx));
}

// The second moment of the luminance is stored in the A channel.
float GetLuminanceVariance (float4 RadianceMoment) {
    return max(RadianceMoment.a - Squared(Luminance(RadianceMoment.rgb)), 0.0f);
}

// The variance of a filter tap. A history shorter than UB.VarianceHistoryLength frames holds the
// second moment of one or two samples: a tap that sampled lit twice reports no variance while
// sitting in a penumbra. Such a tap keeps the variance of a single lit-or-shadowed sample.
float GetTapVariance (float4 RadianceMoment, float RadianceLuminance, float NormalizedHistoryLength) {
    float HistoryDeficit = 1.0f - saturate(NormalizedHistoryLength * 255.f / UB.VarianceHistoryLength);
    return max(GetLuminanceVariance(RadianceMoment), UB.MinLuminanceVariance)
        + HistoryDeficit * 0.25f * Squared(RadianceLuminance);
}

// What the sun lighting of a pixel depends on.
struct SunShadowPixel {
    bool   bSurface;
    float3 Normal;
    float  LinearDepth;
    float3 WorldPosition;
    float  NdotV;
};

// Same as GetSunShadowPixel, for a pixel of the previous frame.
SunShadowPixel GetPreviousSunShadowPixel (CameraParameters C, int2 PixelCoords, float ZDepth) {
    SunShadowPixel Pixel = (SunShadowPixel)0;
    Pixel.bSurface = ZDepth >= 0.0f && ZDepth < 1.0f;
    if(!Pixel.bSurface) return Pixel;
    float2 UV = (float2(PixelCoords) + 0.5f) * C.InvFilmDimensions;
    float2 NDC2 = UVToNDC2(UV);
    Pixel.Normal = normalize(2.f * PreviousNormalTexture.Load(uint3(PixelCoords, 0)).xyz - 1.f);
    Pixel.LinearDepth = ZDepthToLinearDepth(C, ZDepth);
    Pixel.WorldPosition = RecoverWorldPositionNDC2(C, NDC2, Pixel.LinearDepth);
    Pixel.NdotV = saturate(dot(Pixel.Normal, -NDC2ToCameraDirection(C, NDC2)));
    return Pixel;
}

SunShadowPixel GetSunShadowPixel (CameraParameters C, int2 PixelCoords) {
    SunShadowPixel Pixel = (SunShadowPixel)0;
    Pixel.bSurface = G_Depth.Load(uint3(PixelCoords, 0)).x > 0;
    if(!Pixel.bSurface) return Pixel;
    float2 UV = (float2(PixelCoords) + 0.5f) * C.InvFilmDimensions;
    float2 NDC2 = UVToNDC2(UV);
    Pixel.Normal = normalize(2.f * G_Normal.Load(uint3(PixelCoords, 0)).xyz - 1.f);
    Pixel.LinearDepth = ReversedZDepthToLinearDepth(C, G_Depth.Load(uint3(PixelCoords, 0)).x);
    Pixel.WorldPosition = RecoverWorldPositionNDC2(C, NDC2, Pixel.LinearDepth);
    Pixel.NdotV = saturate(dot(Pixel.Normal, -NDC2ToCameraDirection(C, NDC2)));
    return Pixel;
}

// Raw sun lighting and depth of a tile with the border of the history clamp around it. Each
// thread of the tile reads the neighbourhood of its pixel from here.
groupshared float3 gs_tile_radiance[TILE_SIZE + 2 * kHistoryClampRadius][TILE_SIZE + 2 * kHistoryClampRadius];
groupshared float  gs_tile_depth[TILE_SIZE + 2 * kHistoryClampRadius][TILE_SIZE + 2 * kHistoryClampRadius];

// Accumulate the sun lighting of the frame into the reprojected history.
[numthreads(TILE_SIZE, TILE_SIZE, 1)]
void SunShadowTemporalAccumulate (
    uint2 GroupID : SV_GroupID,
    uint2 LocalID : SV_GroupThreadID,
    uint2 DispatchID : SV_DispatchThreadID)
{
    CameraParameters C = GetActiveCamera();
    CameraParameters PrevC = GetPreviousCamera();

    // The tile is loaded by the whole group before any thread leaves: the barrier needs it.
    const uint TileSide = TILE_SIZE + 2 * kHistoryClampRadius;
    const uint LocalIndex = LocalID.x + LocalID.y * TILE_SIZE;
    [unroll]
    for (uint LoadIndex = LocalIndex; LoadIndex < TileSide * TileSide; LoadIndex += TILE_SIZE * TILE_SIZE) {
        int2 LoadPixel = int2(GroupID * TILE_SIZE) + int2(LoadIndex % TileSide, LoadIndex / TileSide)
            - kHistoryClampRadius.xx;
        // Outside the film there is no surface, which leaves the texel out of the clamp
        float Depth = IsOutOfFilm(LoadPixel) ? 0.0f
            : G_Depth.Load(uint3(clamp(LoadPixel, int2(0, 0), int2(C.FilmDimensions) - 1), 0)).x;
        gs_tile_depth[LoadIndex / TileSide][LoadIndex % TileSide] = Depth;
        gs_tile_radiance[LoadIndex / TileSide][LoadIndex % TileSide] = Depth > 0
            ? InRadianceTexture.Load(uint3(clamp(LoadPixel, int2(0, 0), int2(C.FilmDimensions) - 1), 0)).rgb : 0.0f.xxx;
    }
    GroupMemoryBarrierWithGroupSync();

    if(IsOutOfFilm(DispatchID)) return;
    SunShadowPixel Center = GetSunShadowPixel(C, DispatchID);
    if(!Center.bSurface) {
        RWTemporalRadianceTexture[DispatchID] = 0;
        RWHistoryLengthTexture[DispatchID] = 0;
        return ;
    }
    float CenterReversedZDepth = G_Depth.Load(uint3(DispatchID, 0)).x;

    float4 NewRadianceMoment = float4(InRadianceTexture.Load(uint3(DispatchID, 0)).rgb, 0);
    NewRadianceMoment.a = Squared(Luminance(NewRadianceMoment.rgb));

    // Fetch the history at the reprojected position
    float4 OldRadianceMoment = 0;
    float OldHistoryLength = 0;
    if(UB.Reset == 0) {
        float3 CenterNDC = float3(ScreenCoordsToNDC2(C, DispatchID), 1 - CenterReversedZDepth);
        float3 PreviousNDC = ReprojectToPreviousNDCFromNDC(C, CenterNDC);
        if(all(PreviousNDC.xy >= -1) && all(PreviousNDC.xy <= 1)) {
            float2 PreviousScreenPosition = NDC2ToScreenPosition(PrevC, PreviousNDC.xy);
            // Make sure the bilinear weights are consistent with gathered texels
            float2 HistoryBilinearPos = PreviousScreenPosition - 0.5f;
            float2 HistoryBilinearSubPixel = frac(HistoryBilinearPos);
            float2 HistoryBilinearPixel = floor(HistoryBilinearPos);
            float2 HistoryGatherUV = (HistoryBilinearPixel + 1.f) * PrevC.InvFilmDimensions;
            // Normal Z of the four texels (reversed-Z depth with the far plane at 0)
            float4 HistoryZDepths = 1 - PreviousDepthTexture.GatherRed(PointBorder0Sampler, HistoryGatherUV).wzxy;
            float PrevLinearDepth = ZDepthToLinearDepth(PrevC, PreviousNDC.z);
            float4 HistoryLinearDepths = float4(
                    ZDepthToLinearDepth(PrevC, HistoryZDepths.x),
                    ZDepthToLinearDepth(PrevC, HistoryZDepths.y),
                    ZDepthToLinearDepth(PrevC, HistoryZDepths.z),
                    ZDepthToLinearDepth(PrevC, HistoryZDepths.w)
            );
            float4 DepthDistances = abs(HistoryLinearDepths - PrevLinearDepth);
            float Noise = InterleavedGradientNoise(float2(DispatchID), UB.FrameIndex);
            float4 BaseThresholds = UB.DepthHistoryThreshold * lerp(0.5, 1.5, Noise);
            // Tolerate more depth error on tilted surfaces
            float4 DepthThresholds = BaseThresholds / clamp(Center.NdotV, .1f, 1.0f);
            const float2 TapOffsets[4] = { float2(0, 0), float2(1, 0), float2(0, 1), float2(1, 1) };
            float4 OcclusionWeights = 0;
            [unroll]
            for (uint TapIndex = 0; TapIndex < 4; TapIndex++) {
                // Disocclusion test = raw depth test OR planar-predicted depth test.
                bool bDepthVisible = DepthDistances[TapIndex] < PrevLinearDepth * DepthThresholds[TapIndex];
                float2 TapPixel = HistoryBilinearPixel + TapOffsets[TapIndex];
                SunShadowPixel Tap = (SunShadowPixel)0;
                if(!IsOutOfFilm(int2(TapPixel))) {
                    Tap = GetPreviousSunShadowPixel(PrevC, int2(TapPixel), HistoryZDepths[TapIndex]);
                }
                if(Tap.bSurface) {
                    // The plane test absorbs the normal quantization of the G-buffer
                    float3 TapRay = Tap.WorldPosition - PrevC.Position;
                    float TapRayDotN = dot(TapRay, Center.Normal);
                    if (abs(TapRayDotN) > 1e-6f) {
                        float PlaneT = dot(Center.WorldPosition - PrevC.Position, Center.Normal) / TapRayDotN;
                        bDepthVisible = bDepthVisible || abs(PlaneT - 1.0f) < 4.0f * BaseThresholds[TapIndex];
                    }
                }
                if(bDepthVisible && Tap.bSurface) {
                    // The sun lighting follows the normal through NdotL
                    float NormalWeight = saturate((dot(Center.Normal, Tap.Normal) - 1.0f + UB.HistoryNormalSigma) / UB.HistoryNormalSigma);
                    OcclusionWeights[TapIndex] = NormalWeight;
                }
            }
            float4 BillinearWeights = float4(
                (1.f - HistoryBilinearSubPixel.x) * (1.f - HistoryBilinearSubPixel.y),
                HistoryBilinearSubPixel.x * (1.f - HistoryBilinearSubPixel.y),
                (1.f - HistoryBilinearSubPixel.x) * HistoryBilinearSubPixel.y,
                HistoryBilinearSubPixel.x * HistoryBilinearSubPixel.y
            );
            float4 Weights = OcclusionWeights * BillinearWeights;
            float WeightSum = dot(Weights, 1.f.xxxx);
            if(WeightSum > 1e-4f) {
                Weights /= WeightSum;
                int2 P00 = clamp(int2(HistoryBilinearPixel), int2(0, 0), int2(PrevC.FilmDimensions) - 1);
                int2 P10 = clamp(P00 + int2(1, 0), int2(0, 0), int2(PrevC.FilmDimensions) - 1);
                int2 P01 = clamp(P00 + int2(0, 1), int2(0, 0), int2(PrevC.FilmDimensions) - 1);
                int2 P11 = clamp(P00 + int2(1, 1), int2(0, 0), int2(PrevC.FilmDimensions) - 1);
                OldRadianceMoment = PreviousRadianceTexture.Load(int3(P00, 0)) * Weights.x
                    + PreviousRadianceTexture.Load(int3(P10, 0)) * Weights.y
                    + PreviousRadianceTexture.Load(int3(P01, 0)) * Weights.z
                    + PreviousRadianceTexture.Load(int3(P11, 0)) * Weights.w;
                OldHistoryLength = dot(float4(
                    PreviousHistoryLengthTexture.Load(int3(P00, 0)).r,
                    PreviousHistoryLengthTexture.Load(int3(P10, 0)).r,
                    PreviousHistoryLengthTexture.Load(int3(P01, 0)).r,
                    PreviousHistoryLengthTexture.Load(int3(P11, 0)).r), Weights) * 255.f;
            }
        }
    }

    // Fully lit and fully shadowed regions are exactly constant from frame to frame. A history
    // outside the range of the raw input around the pixel is stale: the shadow changed while the
    // surface stayed visible, which the reprojection tests above cannot see.
    if(UB.HistoryClamp != 0 && OldHistoryLength > 0) {
        const int2 TilePixel = int2(LocalID) + kHistoryClampRadius.xx;
        float3 NeighbourhoodMin = NewRadianceMoment.rgb;
        float3 NeighbourhoodMax = NewRadianceMoment.rgb;
        [unroll]
        for (int OffsetY = -kHistoryClampRadius; OffsetY <= kHistoryClampRadius; OffsetY++) {
            [unroll]
            for (int OffsetX = -kHistoryClampRadius; OffsetX <= kHistoryClampRadius; OffsetX++) {
                int2 Neighbour = TilePixel + int2(OffsetX, OffsetY);
                // Pixels without a surface hold no sun lighting
                if(gs_tile_depth[Neighbour.y][Neighbour.x] <= 0) continue;
                float3 NeighbourRadiance = gs_tile_radiance[Neighbour.y][Neighbour.x];
                NeighbourhoodMin = min(NeighbourhoodMin, NeighbourRadiance);
                NeighbourhoodMax = max(NeighbourhoodMax, NeighbourRadiance);
            }
        }
        OldRadianceMoment.rgb = clamp(OldRadianceMoment.rgb, NeighbourhoodMin, NeighbourhoodMax);
        // The second moment no longer belongs to the clipped mean: keep the variance defined
        OldRadianceMoment.a = max(OldRadianceMoment.a, Squared(Luminance(OldRadianceMoment.rgb)));
    }

    float NewHistoryLength = min(OldHistoryLength + 1, float(UB.MaxHistoryLength));
    float4 OutRadianceMoment = lerp(OldRadianceMoment, NewRadianceMoment, 1 / NewHistoryLength);
    RWTemporalRadianceTexture[DispatchID] = OutRadianceMoment;
    RWHistoryLengthTexture[DispatchID] = NewHistoryLength / 255.f;
}

// One a-trous pass of the spatial filter.
[numthreads(TILE_SIZE, TILE_SIZE, 1)]
void SunShadowAtrousBlur (uint2 DispatchID : SV_DispatchThreadID)
{
    CameraParameters C = GetActiveCamera();
    if(IsOutOfFilm(DispatchID)) return;
    SunShadowPixel Center = GetSunShadowPixel(C, DispatchID);
    if(!Center.bSurface) {
        RWBlurOutputTexture[DispatchID] = 0;
        return ;
    }
    float4 CenterValue = BlurInputTexture.Load(uint3(DispatchID, 0));
    float CenterLuminance = Luminance(CenterValue.rgb);
    float CenterHistoryLength = HistoryLengthTexture.Load(uint3(DispatchID, 0)).r;
    float CenterVariance = GetTapVariance(CenterValue, CenterLuminance, CenterHistoryLength);

    // Each pass doubles the step
    int Step = 1 << BLUR_PASS;
    const int2 Offsets[4] = { int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1) };

    float4 SumValue = CenterValue;
    float SumWeight = 1.0f;
    [unroll] for (uint TapIndex = 0; TapIndex < 4; TapIndex++) {
        int2 SamplePixel = int2(DispatchID) + Offsets[TapIndex] * Step;
        if(IsOutOfFilm(SamplePixel)) continue;
        float SampleHistoryLength = HistoryLengthTexture.Load(uint3(SamplePixel, 0)).r;
        if(SampleHistoryLength <= 0) continue; // No sun lighting known here
        SunShadowPixel Sample = GetSunShadowPixel(C, SamplePixel);
        if(!Sample.bSurface) continue;
        float4 SampleValue = BlurInputTexture.Load(uint3(SamplePixel, 0));

        // The sun lighting follows the orientation of the receiving surface
        float NormalWeight = exp2(-UB.NormalPower * (1.0f - saturate(dot(Center.Normal, Sample.Normal))));
        // Do not mix surfaces at different depths
        float PlaneDistance = dot(Sample.WorldPosition - Center.WorldPosition, Center.Normal) / Center.LinearDepth;
        float DepthWeight = exp2(-2000.0f / Squared(float(Step)) * Squared(PlaneDistance));
        // Variance based filtering
        float SampleLuminance = Luminance(SampleValue.rgb);
        float SampleVariance = GetTapVariance(SampleValue, SampleLuminance, SampleHistoryLength);
        float LuminanceSigma = UB.LuminanceSigmaScale * sqrt(CenterVariance + SampleVariance);
        float LuminanceDifference = (CenterLuminance - SampleLuminance) / max(LuminanceSigma, 1e-6f);
        float LuminanceWeight = exp(-0.5f * Squared(min(abs(LuminanceDifference), 10.f)));
        // A tap counts at most as far as its history reaches the one of the center. A region
        // that was just exposed has one short history everywhere and filters itself as usual.
        // A pixel that alternates between two surfaces under the TAA jitter keeps a short
        // history for good, and would otherwise carry each side into the other.
        float HistoryWeight = saturate(SampleHistoryLength / max(CenterHistoryLength, 1.0f / 255.f));

        float Weight = NormalWeight * DepthWeight * LuminanceWeight * HistoryWeight;
        SumValue += Weight * SampleValue;
        SumWeight += Weight;
    }
    RWBlurOutputTexture[DispatchID] = SumValue / SumWeight;
}
