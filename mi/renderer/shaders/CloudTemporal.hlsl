/*
 * Created: 2026/08/10
 * Author:  hineven
 * See LICENSE for licensing.
 */

// Minimal cloud temporal reconstruction with a bounded effective history. Low-confidence
// current samples receive a spatial prefilter; converged pixels use the raw march estimate
// so spatial filtering does not become permanent feedback blur.
// Samples store in-scattered radiance and transmittance. Cloudy current samples use ordinary
// accumulation; clear ones scale history by its transmittance so cloudy history cannot
// repaint revealed sky. Transport depth is separate from that content rule.

#include "resources/CommonSamplerResources.hlsl"
#include "shared/SharedView.hlsl"
#include "headers/Camera.hlsl"
#include "Cloud.hlsl"

Texture2D<float4> CurrentRadiance;
Texture2D<float2> CurrentDepth;      // R=scaled centroid, G=scaled first dense sample
Texture2D<float4> HistoryRadiance;
Texture2D<float4> HistoryDepth;      // R=centroid, G=first dense sample, B=effective count, A=raw variance

RWTexture2D<float4> OutputRadiance;
RWTexture2D<float4> OutputDepth;

static const float kMaxHistoryCount = 32.0f;
// Static accumulation is deliberately bounded; front-end sampling and reconstruction
// handle the remaining sparse-edge variance instead of relying on a long path history.
static const float kMaxStaticHistoryCount = 64.0f;
static const float kSpatialHistoryCount = 16.0f;
static const float kVarianceUpdateRate = 0.10f;

// Catmull-Rom history reconstruction sharpens subpixel transport without changing the
// temporal confidence. Negative radiance is clamped to the valid output range.
float4 SampleCloudHistoryCatmullRom (float2 uv, float2 texelSize) {
    float2 samplePos = uv / texelSize;
    float2 texPos1 = floor(samplePos - 0.5f) + 0.5f;
    float2 f = samplePos - texPos1;
    float2 w0 = f * (-0.5f + f * (1.0f - 0.5f * f));
    float2 w1 = 1.0f + f * f * (-2.5f + 1.5f * f);
    float2 w2 = f * (0.5f + f * (2.0f - 1.5f * f));
    float2 w3 = f * f * (-0.5f + 0.5f * f);
    float2 w12 = w1 + w2;
    float2 offset12 = w2 / (w1 + w2);
    float2 texPos0 = (texPos1 - 1.0f) * texelSize;
    float2 texPos3 = (texPos1 + 2.0f) * texelSize;
    float2 texPos12 = (texPos1 + offset12) * texelSize;
    float4 result = 0.0f;
    result += HistoryRadiance.SampleLevel(LinearEdgeSampler, float2(texPos0.x, texPos0.y), 0) * w0.x * w0.y;
    result += HistoryRadiance.SampleLevel(LinearEdgeSampler, float2(texPos12.x, texPos0.y), 0) * w12.x * w0.y;
    result += HistoryRadiance.SampleLevel(LinearEdgeSampler, float2(texPos3.x, texPos0.y), 0) * w3.x * w0.y;
    result += HistoryRadiance.SampleLevel(LinearEdgeSampler, float2(texPos0.x, texPos12.y), 0) * w0.x * w12.y;
    result += HistoryRadiance.SampleLevel(LinearEdgeSampler, float2(texPos12.x, texPos12.y), 0) * w12.x * w12.y;
    result += HistoryRadiance.SampleLevel(LinearEdgeSampler, float2(texPos3.x, texPos12.y), 0) * w3.x * w12.y;
    result += HistoryRadiance.SampleLevel(LinearEdgeSampler, float2(texPos0.x, texPos3.y), 0) * w0.x * w3.y;
    result += HistoryRadiance.SampleLevel(LinearEdgeSampler, float2(texPos12.x, texPos3.y), 0) * w12.x * w3.y;
    result += HistoryRadiance.SampleLevel(LinearEdgeSampler, float2(texPos3.x, texPos3.y), 0) * w3.x * w3.y;
    return max(result, 0.0f);
}

float4 FilterCurrentSample (uint2 tid, uint2 HalfDims) {
    float4 Sum = 0.0f;
    float WeightSum = 0.0f;
    [unroll]
    for (int y = -1; y <= 1; ++y) {
        [unroll]
        for (int x = -1; x <= 1; ++x) {
            uint2 Pixel = clamp(int2(tid) + int2(x, y), int2(0, 0), int2(HalfDims) - 1);
            float4 Sample = CurrentRadiance.Load(uint3(Pixel, 0));
            float Weight = (x == 0 ? 2.0f : 1.0f) * (y == 0 ? 2.0f : 1.0f);
            Sum += Sample * Weight;
            WeightSum += Weight;
        }
    }
    return Sum / WeightSum;
}

[numthreads(8, 8, 1)]
void CloudTemporalMain (uint2 tid : SV_DispatchThreadID) {
    CameraParameters C = GetActiveCamera();
    uint2 HalfDims = uint2(Cloud.HalfFilmDimensions_X, Cloud.HalfFilmDimensions_Y);
    if (any(tid >= HalfDims)) return;

    float2 Depth = CurrentDepth.Load(uint3(tid, 0));
    float4 CurrentSample = CurrentRadiance.Load(uint3(tid, 0));
    float CurrentLuma = dot(CurrentSample.rgb, float3(0.2126f, 0.7152f, 0.0722f));
    float CurrentCloudDepth = DecodeCloudDepth(Depth.r);
    float4 HistorySample = 0.0f;
    float HistoryCount = 0.0f;
    float HistoryVariance = 0.0f;
    float Weight = 1.0f;
    bool HasHistory = false;
    bool Identity = false;

    if (Cloud.TemporalReset == 0u) {
        float2 CurrentUV = (float2(tid) + 0.5f) / float2(HalfDims);
        float2 CurrentNDC = UVToNDC2(CurrentUV);
        float2 SampleNDC = CloudSampleNDC(C, CurrentNDC);
        float TransportDepth = CurrentCloudDepth;
        if (CurrentCloudDepth > 1e8f) {
            // A finite layer-exit depth keeps clear pixels on the neighbors' transport scale.
            // CurrentCloudDepth stays infinite and still marks the sample as clear.
            float3 RayOrigin = NDC2ToCameraOrigin(C, SampleNDC);
            float3 RayDirection = NDC2ToCameraDirectionUnnormalized(C, SampleNDC);
            float2 CloudSegments[2];
            uint SegmentCount = IntersectCloudBands(RayOrigin, RayDirection,
                                                    CloudSegments[0], CloudSegments[1]);
            if (SegmentCount > 0u) {
                TransportDepth = min(CloudSegments[0].y,
                                     CloudSegments[0].x + kCloudMaxMarchDistance);
            }
        }
        float2 PreviousUV;
        if (TransportDepth < 1e8f) {
            float PerspectiveDepth = LinearDepthToPerspectiveZDepth(
                C.NearPlane, C.FarPlane, TransportDepth);
            float3 CurrentPointNDC = float3(CurrentNDC, PerspectiveDepth);
            if (dot(Cloud.WindVelocityWorld, Cloud.WindVelocityWorld) > 0.0f) {
                float3 World = RecoverWorldPositionNDC2(C, SampleNDC, TransportDepth);
                World -= Cloud.WindVelocityWorld * Cloud.WindDeltaTime;
                CurrentPointNDC = TransformPoint(C.WorldToNDC, World);
                CurrentPointNDC.xy -= C.Jitter;
            }
            PreviousUV = ReprojectToPreviousUVFromNDC(C, CurrentPointNDC);
        } else {
            PreviousUV = ReprojectToPreviousUVFromDirection(C, CurrentNDC);
        }

        if (all(PreviousUV >= 0.0f) && all(PreviousUV <= 1.0f)) {
            float2 TrackingHop = (PreviousUV - CurrentUV) * float2(HalfDims);
            Identity = length(TrackingHop) < 0.001f;
            HistorySample = Identity
                ? HistoryRadiance.Load(uint3(tid, 0))
                : SampleCloudHistoryCatmullRom(PreviousUV, 1.0f / float2(HalfDims));
            uint2 HistoryPixel = Identity ? tid
                : clamp(uint2(round(PreviousUV * float2(HalfDims) - 0.5f)),
                        uint2(0, 0), HalfDims - 1);
            float4 HistoryMeta = HistoryDepth.Load(uint3(HistoryPixel, 0));
            HistoryVariance = HistoryMeta.a;
            HistoryCount = clamp(HistoryMeta.b, 0.0f,
                                 Identity ? kMaxStaticHistoryCount : kMaxHistoryCount);

            Weight = 1.0f / (HistoryCount + 1.0f);
            // A clear current ray must not inherit opaque cloud radiance merely because
            // its transport lands on a cloudy texel. Cloudy samples keep ordinary history.
            if (CurrentCloudDepth > 1e8f)
                Weight = lerp(1.0f, Weight, saturate(HistorySample.a));
            if (Cloud.TemporalForceBlend >= 0.0f) Weight = saturate(Cloud.TemporalForceBlend);
            HasHistory = true;
        }
    }

    // A content-weighted blend has a shorter effective history than its stored sample
    // count suggests. Use the actual weight for both spatial support and the next count.
    float MaxCount = Identity ? kMaxStaticHistoryCount : kMaxHistoryCount;
    float EffectiveCount = HasHistory
        ? (Weight > 0.0f ? min(1.0f / Weight, MaxCount) : MaxCount)
        : 0.0f;
    float SpatialAmount = 1.0f - saturate(EffectiveCount / kSpatialHistoryCount);
    if (SpatialAmount > 0.0f) {
        float4 Filtered = FilterCurrentSample(tid, HalfDims);
        CurrentSample = lerp(CurrentSample, Filtered, SpatialAmount);
    }

    float4 Result = HasHistory
        ? lerp(HistorySample, CurrentSample, saturate(Weight))
        : CurrentSample;
    float ResultCount = HasHistory ? max(EffectiveCount, 1.0f) : 1.0f;

    OutputRadiance[tid] = Result;
    // Track raw-estimate error at a fixed rate for next-frame adaptive sampling. This
    // metadata does not participate in temporal color blending or history confidence.
    float LumaDelta = HasHistory
        ? CurrentLuma - dot(HistorySample.rgb, float3(0.2126f, 0.7152f, 0.0722f)) : 0.0f;
    float Variance = HasHistory
        ? lerp(HistoryVariance, LumaDelta * LumaDelta, kVarianceUpdateRate) : 0.0f;
    // Depth is always current-frame data. Keeping it out of temporal blending avoids stale
    // cloud distances and prevents the sky sentinel from entering an interpolation.
    OutputDepth[tid] = float4(Depth.r, Depth.g, ResultCount, Variance);
}
