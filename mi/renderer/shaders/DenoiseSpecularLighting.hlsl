/*
 * Denoiser of the specular indirect lighting (reflections), in the spirit of NRD REBLUR.
 *
 * Temporal accumulation: the reflection is reprojected into the previous frame and blended into
 * the accumulated history. Beyond the depth test of the reprojection, the reflection itself must
 * be comparable: normal, roughness and the angle between normal and view (NdotV) of the history
 * tap have to match the center pixel, otherwise the history is (partially) rejected.
 *
 * Spatial filtering: a-trous passes with a kernel shaped like the footprint of the reflection
 * lobe in screen space. The footprint is an ellipse: it is stretched along the depth contours of
 * the receiving surface (a pixel covers more world space along the tilt direction of the normal),
 * and its size follows the hit distance, as the reflected direction turns with the view.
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

struct DenoiseSpecularLightingUB {
    uint  Reset;                  // 1 when the history cannot be used
    uint  FrameIndex;
    uint  MaxHistoryLength;
    float DepthHistoryThreshold;  // Relative depth threshold of the history reprojection

    float HistoryNormalSigma;     // Softness of the normal test applied to the history
    float HistoryRoughnessSigma;  // ... of the roughness test
    float HistoryViewSigma;       // ... of the NdotV test
    float HistoryLengthForRadius; // The kernel is widened until the history reaches this length

    float LuminanceSigmaScale;    // Luminance difference tolerance, in standard deviations
    float NormalPowerSmooth;      // Strictness of the normal weight for mirrors
    float NormalPowerRough;       // ... for fully rough surfaces
    float RoughnessSigma;         // Roughness difference tolerance of the filter taps

    float ViewSigmaSmooth;        // NdotV difference tolerance for mirrors
    float ViewSigmaRough;         // ... for fully rough surfaces
    float HitDistancePower;       // Strictness of the hit distance weight
    float MinLuminanceVariance;

    float KernelRadiusScale;
    float MaxKernelRadius;        // Pixels
    float MaxAnisotropy;          // Contour / tilt radius ratio of the kernel
    float LobeAngleScale;         // Tangent of the lobe half angle = scale * roughness^2
};

ConstantBuffer<DenoiseSpecularLightingUB> UB;

Texture2D<float4>  G_Normal;
Texture2D<float>   G_Depth;
Texture2D<float2>  G_MetallicRoughness;

Texture2D<float>   PreviousDepthTexture;
Texture2D<float3>  PreviousNormalTexture;
Texture2D<float2>  PreviousMetallicRoughnessTexture;

// The noisy reflection of the frame: RGB = outgoing specular radiance, A = weight of the traced part
Texture2D<float4>  InRadianceTexture;
// R = distance traveled by the reflection ray, G = weight of the traced part
Texture2D<float4>  InRayInfoTexture;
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

// What determines the reflection of a pixel.
struct ReflectionPixel {
    bool   bSurface;
    float3 Normal;
    float  Roughness;
    float  LinearDepth;
    float3 WorldPosition;
    float  NdotV;
};

// Same as GetReflectionPixel, for a pixel of the previous frame.
ReflectionPixel GetPreviousReflectionPixel (CameraParameters C, int2 PixelCoords, float ZDepth) {
    ReflectionPixel Pixel = (ReflectionPixel)0;
    Pixel.bSurface = ZDepth >= 0.0f && ZDepth < 1.0f;
    if(!Pixel.bSurface) return Pixel;
    float2 UV = (float2(PixelCoords) + 0.5f) * C.InvFilmDimensions;
    float2 NDC2 = UVToNDC2(UV);
    Pixel.Normal = normalize(2.f * PreviousNormalTexture.Load(uint3(PixelCoords, 0)).xyz - 1.f);
    Pixel.Roughness = PreviousMetallicRoughnessTexture.Load(uint3(PixelCoords, 0)).y;
    Pixel.LinearDepth = ZDepthToLinearDepth(C, ZDepth);
    Pixel.WorldPosition = RecoverWorldPositionNDC2(C, NDC2, Pixel.LinearDepth);
    Pixel.NdotV = saturate(dot(Pixel.Normal, -NDC2ToCameraDirection(C, NDC2)));
    return Pixel;
}

ReflectionPixel GetReflectionPixel (CameraParameters C, int2 PixelCoords) {
    ReflectionPixel Pixel = (ReflectionPixel)0;
    Pixel.bSurface = G_Depth.Load(uint3(PixelCoords, 0)).x > 0;
    if(!Pixel.bSurface) return Pixel;
    float2 UV = (float2(PixelCoords) + 0.5f) * C.InvFilmDimensions;
    float2 NDC2 = UVToNDC2(UV);
    Pixel.Normal = normalize(2.f * G_Normal.Load(uint3(PixelCoords, 0)).xyz - 1.f);
    Pixel.Roughness = G_MetallicRoughness.Load(uint3(PixelCoords, 0)).y;
    Pixel.LinearDepth = ReversedZDepthToLinearDepth(C, G_Depth.Load(uint3(PixelCoords, 0)).x);
    Pixel.WorldPosition = RecoverWorldPositionNDC2(C, NDC2, Pixel.LinearDepth);
    Pixel.NdotV = saturate(dot(Pixel.Normal, -NDC2ToCameraDirection(C, NDC2)));
    return Pixel;
}

// Accumulate the reflection of the frame into the reprojected history.
[numthreads(TILE_SIZE, TILE_SIZE, 1)]
void SpecularTemporalAccumulate (uint2 DispatchID : SV_DispatchThreadID)
{
    CameraParameters C = GetActiveCamera();
    CameraParameters PrevC = GetPreviousCamera();
    if(IsOutOfFilm(DispatchID)) return;
    ReflectionPixel Center = GetReflectionPixel(C, DispatchID);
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
                ReflectionPixel Tap = (ReflectionPixel)0;
                if(!IsOutOfFilm(int2(TapPixel))) {
                    Tap = GetPreviousReflectionPixel(PrevC, int2(TapPixel), HistoryZDepths[TapIndex]);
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
                    // The reflection depends on the normal, the roughness and the view angle
                    float NormalWeight = saturate((dot(Center.Normal, Tap.Normal) - 1.0f + UB.HistoryNormalSigma) / UB.HistoryNormalSigma);
                    float RoughnessWeight = saturate(1.0f - abs(Center.Roughness - Tap.Roughness) / UB.HistoryRoughnessSigma);
                    float ViewWeight = saturate(1.0f - abs(Center.NdotV - Tap.NdotV) / UB.HistoryViewSigma);
                    OcclusionWeights[TapIndex] = NormalWeight * RoughnessWeight * ViewWeight;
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

    float NewHistoryLength = min(OldHistoryLength + 1, float(UB.MaxHistoryLength));
    float4 OutRadianceMoment = lerp(OldRadianceMoment, NewRadianceMoment, 1 / NewHistoryLength);
    RWTemporalRadianceTexture[DispatchID] = OutRadianceMoment;
    RWHistoryLengthTexture[DispatchID] = NewHistoryLength / 255.f;
}

// One a-trous pass of the spatial filter.
[numthreads(TILE_SIZE, TILE_SIZE, 1)]
void SpecularAtrousBlur (uint2 DispatchID : SV_DispatchThreadID)
{
    CameraParameters C = GetActiveCamera();
    if(IsOutOfFilm(DispatchID)) return;
    ReflectionPixel Center = GetReflectionPixel(C, DispatchID);
    if(!Center.bSurface) {
        RWBlurOutputTexture[DispatchID] = 0;
        return ;
    }
    float4 InRayInfo = InRayInfoTexture.Load(uint3(DispatchID, 0));
    float CenterHitDistance = InRayInfo.r;
    float CenterHistoryLength = HistoryLengthTexture.Load(uint3(DispatchID, 0)).r * 255.f;
    float4 CenterValue = BlurInputTexture.Load(uint3(DispatchID, 0));
    float CenterLuminance = Luminance(CenterValue.rgb);
    float CenterVariance = max(GetLuminanceVariance(CenterValue), UB.MinLuminanceVariance);

    // --- Kernel shape ---
    // Radius of the reflection lobe where it hits the scene. Sky hits (far plane hit distance) saturate it.
    float LobeRadius = CenterHitDistance * UB.LobeAngleScale * Squared(Center.Roughness);
    // World space displacement of the lobe samples between two neighboring pixels: the receiving
    // point moves by the pixel footprint (larger along the tilt of the surface), and the reflected
    // direction turns with the view, moving the hit point proportionally to the hit distance.
    float PixelAngle = C.FilmPixelWorldSize.y;
    float TiltFootprint = Center.LinearDepth / max(Center.NdotV, 0.1f);
    float ViewTurn = 2.0f * CenterHitDistance;
    float RadiusContour = LobeRadius / max(PixelAngle * (Center.LinearDepth + ViewTurn), 1e-6f);
    float RadiusTilt = LobeRadius / max(PixelAngle * (TiltFootprint + ViewTurn), 1e-6f);
    // Pixels with little history (disocclusions) rely on the spatial filter
    float HistoryFade = 1.0f - saturate(CenterHistoryLength / UB.HistoryLengthForRadius);
    RadiusContour = max(RadiusContour, HistoryFade * UB.MaxKernelRadius);
    RadiusTilt = max(RadiusTilt, HistoryFade * UB.MaxKernelRadius * Center.NdotV);
    // Only the traced part is noisy. The screen probe term is smooth and needs little filtering.
    RadiusContour *= UB.KernelRadiusScale * lerp(0.25f, 1.0f, InRayInfo.g);
    RadiusContour = min(RadiusContour, UB.MaxKernelRadius);
    RadiusTilt = clamp(RadiusTilt * UB.KernelRadiusScale * lerp(0.25f, 1.0f, InRayInfo.g),
        RadiusContour / UB.MaxAnisotropy, RadiusContour);
    // Each pass doubles the step, the last pass reaches the kernel radius
    float Step = (1 << BLUR_PASS) / 8.0f;
    // Screen space tilt direction of the normal = direction of the depth gradient on screen
    float2 TiltAxis = mul((float3x3)C.WorldToView, Center.Normal).xy;
    float TiltLength = length(TiltAxis);
    // Facing the camera: no tilt, the kernel is isotropic
    TiltAxis = TiltLength > 1e-4f ? TiltAxis / TiltLength : float2(0, 1);
    float2 ContourAxis = float2(-TiltAxis.y, TiltAxis.x);
    float2 ContourStep = ContourAxis * (Step * RadiusContour);
    float2 TiltStep = TiltAxis * (Step * RadiusTilt);

    // --- Tap weights ---
    // Surfaces of different orientation reflect different radiance. Strict for mirrors.
    float NormalPower = lerp(UB.NormalPowerSmooth, UB.NormalPowerRough, Center.Roughness);
    // The reflection turns with the view: more tolerant for rough surfaces
    float ViewSigma = lerp(UB.ViewSigmaSmooth, UB.ViewSigmaRough, Center.Roughness);
    // Do not mix surfaces at different depths, relaxed with the step size
    float StepPixels = max(Step * RadiusContour, 1.0f);

    float4 SumValue = CenterValue;
    float SumWeight = 1.0f;
    float2 Offsets[4] = { ContourStep, -ContourStep, TiltStep, -TiltStep };
    [unroll] for (uint TapIndex = 0; TapIndex < 4; TapIndex++) {
        int2 SamplePixel = int2(round(float2(DispatchID) + Offsets[TapIndex]));
        if(IsOutOfFilm(SamplePixel)) continue;
        if(HistoryLengthTexture.Load(uint3(SamplePixel, 0)).r <= 0) continue; // No reflection known here
        ReflectionPixel Sample = GetReflectionPixel(C, SamplePixel);
        if(!Sample.bSurface) continue;
        float4 SampleValue = BlurInputTexture.Load(uint3(SamplePixel, 0));

        float NormalWeight = exp2(-NormalPower * (1.0f - saturate(dot(Center.Normal, Sample.Normal))));
        float PlaneDistance = dot(Sample.WorldPosition - Center.WorldPosition, Center.Normal) / Center.LinearDepth;
        float DepthWeight = exp2(-2000.0f / Squared(StepPixels) * Squared(PlaneDistance));
        // The reflection depends on the roughness, the view angle and what the ray hits
        float RoughnessWeight = exp(-abs(Center.Roughness - Sample.Roughness) / UB.RoughnessSigma);
        float ViewWeight = exp(-abs(Center.NdotV - Sample.NdotV) / ViewSigma);
        float SampleHitDistance = InRayInfoTexture.Load(uint3(SamplePixel, 0)).r;
        float HitDistanceDifference = abs(CenterHitDistance - SampleHitDistance)
            / max(max(CenterHitDistance, SampleHitDistance), 1e-3f);
        float HitDistanceWeight = exp2(-UB.HitDistancePower * StepPixels * HitDistanceDifference);
        // Variance based filtering
        float LuminanceSigma = UB.LuminanceSigmaScale
            * sqrt(CenterVariance + GetLuminanceVariance(SampleValue) + UB.MinLuminanceVariance);
        float LuminanceDifference = (CenterLuminance - Luminance(SampleValue.rgb)) / max(LuminanceSigma, 1e-6f);
        float LuminanceWeight = exp(-0.5f * Squared(min(abs(LuminanceDifference), 10.f)));

        float Weight = NormalWeight * DepthWeight * RoughnessWeight * ViewWeight * HitDistanceWeight * LuminanceWeight;
        SumValue += Weight * SampleValue;
        SumWeight += Weight;
    }
    RWBlurOutputTexture[DispatchID] = SumValue / SumWeight;
}

// Pass-through used while the liquid reflection trace is validated on its own.
[numthreads(TILE_SIZE, TILE_SIZE, 1)]
void LiquidReflectionDenoise (uint2 DispatchID : SV_DispatchThreadID)
{
    CameraParameters C = GetActiveCamera();
    if(IsOutOfFilm(DispatchID)) return;
    RWBlurOutputTexture[DispatchID] = InRadianceTexture.Load(uint3(DispatchID, 0));
}
