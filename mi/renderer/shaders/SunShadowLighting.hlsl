#include "shared/SharedView.hlsl"
#include "shared/SharedSunShadow.hlsl"
#include "headers/Camera.hlsl"
#include "headers/Transform.hlsl"
#include "headers/Packing.hlsl"
#include "headers/Random.hlsl"
#include "headers/HybridTracing.hlsl"
#include "headers/ScreenSpaceRayTracing.hlsl"
#include "headers/RayTracingHelpers.hlsl"

ConstantBuffer<SunShadowLightingShaderParameters> SunShadow_UB;

struct HybridTracingUB {
    uint SSRT_Disabled;
    float SSRT_RelativeTexelThickness;
    float RayContinuationBackwardBiasFactor;
    float DefaultTMax;
};
ConstantBuffer<HybridTracingUB> HybridTracing_UB;

// Reversed Z tolerance for "the ray reached the surface of the hit pixel inside
// that pixel". It only absorbs the float error of the crossing point.
static const float kSunShadowSSRTHitEntryTolerance = 1.0e-7f;

Texture2D<float> G_DepthTexture;
Texture2D<float4> G_NormalTexture;
Texture2D<uint> G_GeometryNormal;
Texture2D<float4> G_RenderPosition;
Texture2D<float> G_HiZBuffer;
Texture2D<float> G_HistoryDepthTexture;
Texture2D<uint> G_FlagsTexture;
Texture2D<uint> OrFlagsTexture;
SamplerState PointEdgeSampler;
SamplerState PointBorder1Sampler;

RWStructuredBuffer<uint> RWSunShadowRayCount;
StructuredBuffer<uint> SunShadowRayCount;
RWStructuredBuffer<uint> RWSunShadowScreenRayCount;
StructuredBuffer<uint> SunShadowScreenRayCount;
RWStructuredBuffer<uint> RWSunShadowScreenRayListBuffer;
StructuredBuffer<uint> SunShadowScreenRayListBuffer;
RWStructuredBuffer<uint> RWSunShadowRayContinuationCount;
RWStructuredBuffer<uint> RWSunShadowRayContinuationListBuffer;
RWStructuredBuffer<float3> RWSunShadowRayDirectionBuffer;
StructuredBuffer<float3> SunShadowRayDirectionBuffer;
RWStructuredBuffer<float3> RWSunShadowRayOriginBuffer;
RWStructuredBuffer<uint> RWSunShadowRayStateBuffer;
StructuredBuffer<uint> SunShadowRayStateBuffer;
RWStructuredBuffer<uint> RWSunShadowReferenceStateBuffer;
StructuredBuffer<uint> SunShadowReferenceStateBuffer;
RWStructuredBuffer<float> RWSunShadowRayTMaxBuffer;
RWStructuredBuffer<uint> RWSunShadowRayPixelIndexBuffer;
StructuredBuffer<uint> SunShadowRayPixelIndexBuffer;
RWStructuredBuffer<uint> RWSunShadowStats;
RWStructuredBuffer<float4> RWSunShadowMarchDebug;

Texture2DArray<float> SunShadowDepthArray;
StructuredBuffer<SunShadowLevelShaderParameters> SunShadowLevels;

[[vk::image_format("rg16f")]] RWTexture2D<float2> RWSunShadowVisibility;
[[vk::image_format("rgba16f")]] RWTexture2D<float4> RWSunDirectLightingTexture;
[[vk::image_format("rg16f")]] RWTexture2D<float2> RWSunShadowReferenceVisibility;
[[vk::image_format("rgba16f")]] RWTexture2D<float4> RWSunDirectReferenceTexture;

[numthreads(8, 8, 1)]
void SpawnSunShadowRays(uint2 GroupID : SV_GroupID, uint2 LocalID : SV_GroupThreadID) {
    const uint2 PixelIndex = GroupID * 8 + LocalID;
    if (any(PixelIndex >= View.Camera.FilmDimensions)) return;
    const float2 PixelUV = ScreenCoordsToUV(View.Camera, PixelIndex);
    const float ReversedZDepth = G_DepthTexture.SampleLevel(PointEdgeSampler, PixelUV, 0).r;
    if (ReversedZDepth == 0.0f) return;

    const float3 WorldNormal = normalize(
        G_NormalTexture.SampleLevel(PointEdgeSampler, PixelUV, 0).xyz - 0.5f.xxx);
    Random R = MakeRandom(918273645u + PixelIndex.x + PixelIndex.y * 5839u,
        SunShadow_UB.FrameIndex);
    const float2 U = R.rand2();
    const float CosTheta = lerp(SunShadow_UB.CosAngularRadius, 1.0f, U.x);
    const float SinTheta = sqrt(max(0.0f, 1.0f - CosTheta * CosTheta));
    const float Phi = 6.28318530718f * U.y;
    float3 Tangent, Bitangent;
    GetOrthoVectors(SunShadow_UB.ToLightDirection, Tangent, Bitangent);
    const float3 Direction = normalize(
        Tangent * (cos(Phi) * SinTheta)
        + Bitangent * (sin(Phi) * SinTheta)
        + SunShadow_UB.ToLightDirection * CosTheta);
    if (dot(WorldNormal, Direction) <= 0.0f) return;

    const uint Capacity = View.Camera.FilmDimensions.x * View.Camera.FilmDimensions.y;
    uint RayIndex;
    InterlockedAdd(RWSunShadowRayCount[0], 1u, RayIndex);
    if (RayIndex >= Capacity) {
        InterlockedAdd(RWSunShadowStats[SUN_SHADOW_STATS_RAY_OVERFLOW], 1u);
        return;
    }
    const float3 RenderPosition = G_RenderPosition.Load(uint3(PixelIndex, 0)).xyz;
    const float3 GeometryNormal = UnpackGeometryNormal(
        G_GeometryNormal.Load(uint3(PixelIndex, 0)).x);
    const float3 OffsetNormal = dot(GeometryNormal, Direction) >= 0.0f
        ? GeometryNormal : -GeometryNormal;
    const float3 ToReceiver = RenderPosition - View.Camera.RenderPosition;
    const bool CameraNear = dot(ToReceiver, ToReceiver)
        < SunShadow_UB.CameraNearDistance * SunShadow_UB.CameraNearDistance;
    const bool FullRT = (SunShadow_UB.Flags & SUN_SHADOW_LIGHTING_FULL_RT) != 0;
    const bool DualRT = (SunShadow_UB.Flags & SUN_SHADOW_LIGHTING_DUAL_RT) != 0;
    const bool MapNear = (SunShadow_UB.Flags & SUN_SHADOW_LIGHTING_MAP_NEAR) != 0;
    const bool BypassMap = FullRT && !DualRT && !MapNear;
    const bool TraceNear = !BypassMap && CameraNear && !MapNear;
    RWSunShadowRayOriginBuffer[RayIndex] = OffsetRayOrigin(RenderPosition, OffsetNormal);
    RWSunShadowRayDirectionBuffer[RayIndex] = Direction;
    RWSunShadowRayStateBuffer[RayIndex] = PackRayToTraceState(0.0f, false);
    RWSunShadowRayTMaxBuffer[RayIndex] = SunShadow_UB.MaxDistance;
    RWSunShadowRayPixelIndexBuffer[RayIndex] =
        PixelIndex.x + PixelIndex.y * View.Camera.FilmDimensions.x;
    if (DualRT) {
        RWSunShadowReferenceStateBuffer[RayIndex] = PackRayToTraceState(0.0f, false);
    }
    if (TraceNear) {
        uint ScreenRayListIndex;
        InterlockedAdd(RWSunShadowScreenRayCount[0], 1u, ScreenRayListIndex);
        if (ScreenRayListIndex < Capacity) {
            RWSunShadowScreenRayListBuffer[ScreenRayListIndex] = RayIndex;
        } else {
            InterlockedAdd(RWSunShadowStats[SUN_SHADOW_STATS_RAY_OVERFLOW], 1u);
        }
    }
}

[numthreads(64, 1, 1)]
void ScreenSpaceTraceSunShadowRays(uint DispatchID : SV_DispatchThreadID) {
    const uint ScreenRayListIndex = DispatchID.x;
    if (ScreenRayListIndex >= SunShadowScreenRayCount[0]) return;
    const uint RayIndex = SunShadowScreenRayListBuffer[ScreenRayListIndex];
    const uint Capacity = View.Camera.FilmDimensions.x * View.Camera.FilmDimensions.y;

    const uint WaveRayCount = WaveActiveCountBits(true);
    if (WaveIsFirstLane()) {
        InterlockedAdd(RWSunShadowStats[SUN_SHADOW_STATS_SSRT_RAY], WaveRayCount);
    }

    const float3 Origin = RWSunShadowRayOriginBuffer[RayIndex];
    const float3 Direction = RWSunShadowRayDirectionBuffer[RayIndex];
    const float TraceTMax = RWSunShadowRayTMaxBuffer[RayIndex];
    bool Hit = false;
    float HitDistance = 1.0e-4f;
    float3 HitUVZ = 0.0f.xxx;
    float3 LastVisibleUVZ = 0.0f.xxx;
    float3 LastValidUVZ = 0.0f.xxx;
    float HitTileZ = 0.0f;
    if (!HybridTracing_UB.SSRT_Disabled) {
        ScreenSpaceRayTrace(
            View.Camera, G_DepthTexture, G_HiZBuffer, G_FlagsTexture, OrFlagsTexture,
            PointBorder1Sampler, Origin, Direction, TraceTMax,
            40, HybridTracing_UB.SSRT_RelativeTexelThickness, 0, false,
            Hit, HitUVZ, LastVisibleUVZ, HitTileZ, LastValidUVZ, true);
        const float3 HitRenderPosition = RecoverRenderPositionNDC2(View.Camera,
            UVToNDC2(HitUVZ.xy), ReversedZDepthToLinearDepth(View.Camera, HitUVZ.z));
        HitDistance = min(length(HitRenderPosition - Origin), TraceTMax);
        if (Hit) {
            // The ray is only trusted when it reached the surface shown in the hit
            // pixel inside that pixel, which leaves HitTileZ equal to HitUVZ.z. A ray
            // that is already behind that surface when it enters the pixel crossed a
            // silhouette from behind. It may pass beside the occluder within the
            // thickness band, and accepting it draws speckles of false shadow along
            // lit shadow edges. Such rays are left to the hardware continuation, which
            // restarts from the origin and decides exactly.
            if (HitTileZ - HitUVZ.z > kSunShadowSSRTHitEntryTolerance) Hit = false;
        }
        if (Hit) {
            const uint PixelIndex1 = RWSunShadowRayPixelIndexBuffer[RayIndex];
            const uint2 PixelIndex = uint2(PixelIndex1 % View.Camera.FilmDimensions.x,
                PixelIndex1 / View.Camera.FilmDimensions.x);
            const float3 PreviousUVZ = ReprojectToPreviousUVZFromUVZ(
                View.Camera, float3(HitUVZ.xy, 1.0f - HitUVZ.z));
            if (all(PreviousUVZ.xy >= 0.0f.xx) && all(PreviousUVZ.xy < 1.0f.xx)) {
                const float ReversedHistoryZDepth = G_HistoryDepthTexture.SampleLevel(
                    PointEdgeSampler, PreviousUVZ.xy, 0).r;
                const float HistoryZDepth = 1.0f - ReversedHistoryZDepth;
                const float Noise = InterleavedGradientNoise(
                    PixelIndex + 0.5f.xx, SunShadow_UB.FrameIndex);
                Hit = abs(HistoryZDepth - PreviousUVZ.z)
                    < HybridTracing_UB.SSRT_RelativeTexelThickness * 0.5f
                    * lerp(0.5f, 2.0f, Noise);
            }
        }
    }

    // Keep all wave operations in uniform control flow so hit lanes cannot
    // corrupt the continuation indices used by the remaining lanes.
    const bool NeedsContinuation = !Hit;
    const uint WaveHitCount = WaveActiveCountBits(Hit);
    const uint WaveContinuationCount = WaveActiveCountBits(NeedsContinuation);
    const uint WaveContinuationPrefix = WavePrefixCountBits(NeedsContinuation);
    uint WaveContinuationBase = 0;
    if (WaveIsFirstLane()) {
        if (WaveHitCount > 0) {
            InterlockedAdd(RWSunShadowStats[SUN_SHADOW_STATS_SSRT_HIT], WaveHitCount);
        }
        if (WaveContinuationCount > 0) {
            InterlockedAdd(RWSunShadowStats[SUN_SHADOW_STATS_HWRT_RAY], WaveContinuationCount);
            InterlockedAdd(RWSunShadowRayContinuationCount[0],
                WaveContinuationCount, WaveContinuationBase);
        }
    }
    WaveContinuationBase = WaveReadLaneFirst(WaveContinuationBase);

    if (NeedsContinuation) {
        // A screen-space miss does not prove that cutouts and hidden geometry
        // along the traversed segment are empty. Restart the binary shadow ray
        // from its original origin instead of skipping that occlusion interval.
        HitDistance = 1.0e-4f;
        const uint RayListIndex = WaveContinuationBase + WaveContinuationPrefix;
        if (RayListIndex < Capacity) {
            RWSunShadowRayContinuationListBuffer[RayListIndex] = RayIndex;
        } else {
            InterlockedAdd(RWSunShadowStats[SUN_SHADOW_STATS_RAY_OVERFLOW], 1u);
            Hit = true;
        }
    }
    RWSunShadowRayStateBuffer[RayIndex] = PackRayToTraceState(HitDistance, Hit);
}

[numthreads(64, 1, 1)]
void CombineSunShadowRays(uint DispatchID : SV_DispatchThreadID) {
    const uint RayIndex = DispatchID.x;
    const uint Capacity = View.Camera.FilmDimensions.x * View.Camera.FilmDimensions.y;
    if (RayIndex >= SunShadowRayCount[0] || RayIndex >= Capacity) return;

    bool Hit;
    UnpackRayToTraceState(SunShadowRayStateBuffer[RayIndex], Hit);
    const bool DualRT = (SunShadow_UB.Flags & SUN_SHADOW_LIGHTING_DUAL_RT) != 0;
    bool ReferenceHit = Hit;
    if (DualRT) {
        UnpackRayToTraceState(SunShadowReferenceStateBuffer[RayIndex], ReferenceHit);
    }
    const bool MapNear = (SunShadow_UB.Flags & SUN_SHADOW_LIGHTING_MAP_NEAR) != 0;
    const bool BypassMap = (SunShadow_UB.Flags & SUN_SHADOW_LIGHTING_FULL_RT) && !DualRT && !MapNear;
    const float NearRTVisibility = Hit ? 0.0f : 1.0f;
    const float FullRTVisibility = ReferenceHit ? 0.0f : 1.0f;
    if (Hit) InterlockedAdd(RWSunShadowStats[SUN_SHADOW_STATS_RT_HIT], 1u);
    const float3 Direction = SunShadowRayDirectionBuffer[RayIndex];
    const uint PixelIndex1 = SunShadowRayPixelIndexBuffer[RayIndex];
    const uint2 PixelIndex = uint2(PixelIndex1 % View.Camera.FilmDimensions.x,
        PixelIndex1 / View.Camera.FilmDimensions.x);
    const float2 PixelUV = ScreenCoordsToUV(View.Camera, PixelIndex);
    const float3 WorldNormal = normalize(
        G_NormalTexture.SampleLevel(PointEdgeSampler, PixelUV, 0).xyz - 0.5f.xxx);
    const float NoL = saturate(dot(WorldNormal, Direction));
    const float3 RenderPosition = G_RenderPosition.Load(uint3(PixelIndex, 0)).xyz;
    const float3 ToReceiver = RenderPosition - View.Camera.RenderPosition;
    const bool CameraNear = dot(ToReceiver, ToReceiver)
        < SunShadow_UB.CameraNearDistance * SunShadow_UB.CameraNearDistance;
    const bool UseRT = BypassMap || (!MapNear && CameraNear);
    const float NearVisibility = UseRT ? NearRTVisibility : 1.0f;
    float FarVisibility = 1.0f;
    if (!UseRT) {
        FarVisibility = SunShadow_MarchVisibility(SunShadowDepthArray, SunShadowLevels,
            RWSunShadowStats, RWSunShadowMarchDebug, DualRT ? RayIndex : 0xFFFFFFFFu,
            RWSunShadowRayOriginBuffer[RayIndex], Direction,
            0.0f, SunShadow_UB.MaxDistance, NoL,
            SunShadow_UB.MaxMarchSteps, SunShadow_UB.MaxStepsPerLevel,
            SunShadow_UB.RefineSteps, SunShadow_UB.DepthBiasScale);
    }
    const float Visibility = NearVisibility * FarVisibility;
    RWSunShadowVisibility[PixelIndex] = float2(NearVisibility, FarVisibility);
    RWSunDirectLightingTexture[PixelIndex] = float4(
        SunShadow_UB.Irradiance * (NoL * Visibility), 1.0f);
    if (DualRT) {
        RWSunShadowReferenceVisibility[PixelIndex] = float2(FullRTVisibility, 1.0f);
        RWSunDirectReferenceTexture[PixelIndex] = float4(
            SunShadow_UB.Irradiance * (NoL * FullRTVisibility), 1.0f);
    }
}
