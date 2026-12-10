/*
 * Created: 2026/11/28
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef SHARED_SUN_SHADOW_HLSL
#define SHARED_SUN_SHADOW_HLSL

#include "SharedCommon.hlsl"

MI_SHARED_HLSL_BEGIN

struct SunShadowLightShaderParameters {
    float4x4 RenderToNDCReversedZ;
    int3 RenderBase;
    uint Padding;
};

struct SunShadowLevelShaderParameters {
    float4x4 RenderToNDCReversedZ;
    float4 LightOriginAndExtent;
    float4 DepthRangeAndTexelSize;
    uint2 UpdateSerial;
    uint Ready;
    uint Padding;
};

struct SunShadowDebugShaderParameters {
    uint Level;
    uint3 Padding;
};

struct SunShadowLightingShaderParameters {
    float3 ToLightDirection;
    uint FrameIndex;
    float3 Irradiance;
    float CosAngularRadius;
    float CameraNearDistance;
    float MaxDistance;
    uint MaxMarchSteps;
    uint MaxStepsPerLevel;
    uint RefineSteps;
    uint Flags;
    float DepthBiasScale;
    float ShadowStrength;
};

#define SUN_SHADOW_LIGHTING_FULL_RT 1u
#define SUN_SHADOW_LIGHTING_DUAL_RT 2u
#define SUN_SHADOW_LIGHTING_MAP_NEAR 4u
#define SUN_SHADOW_STATS_RAY_OVERFLOW 0u
#define SUN_SHADOW_STATS_MARCH_OVERFLOW 1u
#define SUN_SHADOW_STATS_TOTAL_STEPS 2u
#define SUN_SHADOW_STATS_RT_HIT 3u
#define SUN_SHADOW_STATS_MAP_HIT 4u
#define SUN_SHADOW_STATS_LEVEL_MISS 5u
#define SUN_SHADOW_STATS_SSRT_RAY 6u
#define SUN_SHADOW_STATS_SSRT_HIT 7u
#define SUN_SHADOW_STATS_HWRT_RAY 8u
#define SUN_SHADOW_STATS_COUNT 9u
#define SUN_SHADOW_LEVEL_COUNT 11u
#define SUN_SHADOW_RESOLUTION 2048u

SHADERONLY(ConstantBuffer<SunShadowLightShaderParameters> LightView;)

MI_SHARED_HLSL_END

#ifdef MI_SHADER

#include "../headers/Conversions.hlsl"
#include "../headers/Transform.hlsl"

// A direction towards the solar disk, uniform over the disk: U.x picks the cosine of the angle
// to its centre between CosAngularRadius and 1, U.y the azimuth around it.
float3 SunShadow_SampleDiskDirection(float3 ToLightDirection, float CosAngularRadius, float2 U) {
    const float CosTheta = lerp(CosAngularRadius, 1.0f, U.x);
    const float SinTheta = sqrt(max(0.0f, 1.0f - CosTheta * CosTheta));
    const float Phi = 6.28318530718f * U.y;
    float3 Tangent, Bitangent;
    GetOrthoVectors(ToLightDirection, Tangent, Bitangent);
    return normalize(
        Tangent * (cos(Phi) * SinTheta)
        + Bitangent * (sin(Phi) * SinTheta)
        + ToLightDirection * CosTheta);
}

bool SunShadow_LevelInterval(SunShadowLevelShaderParameters Level,
    float3 Origin, float3 Direction, out float Enter, out float Exit) {
    const float4 Q = mul(Level.RenderToNDCReversedZ, float4(Origin, 1.0f));
    const float4 D = mul(Level.RenderToNDCReversedZ, float4(Direction, 0.0f));
    const float3 Lower = float3(-1.0f, -1.0f, 0.0f);
    const float3 Upper = float3(1.0f, 1.0f, 1.0f);
    Enter = 0.0f;
    Exit = 1.0e30f;
    [unroll]
    for (uint Axis = 0; Axis < 3; ++Axis) {
        if (abs(D[Axis]) < 1.0e-12f) {
            if (Q[Axis] < Lower[Axis] || Q[Axis] > Upper[Axis]) return false;
            continue;
        }
        float A = (Lower[Axis] - Q[Axis]) / D[Axis];
        float B = (Upper[Axis] - Q[Axis]) / D[Axis];
        if (A > B) {
            const float Temp = A;
            A = B;
            B = Temp;
        }
        Enter = max(Enter, A);
        Exit = min(Exit, B);
        if (Exit < Enter) return false;
    }
    return Exit >= 0.0f;
}

float SunShadow_SinglePointVisibility(Texture2DArray<float> DepthArray,
    SunShadowLevelShaderParameters Level, uint LevelIndex,
    float3 Origin, float3 Direction, float T, float BiasNDC) {
    const float3 Q = mul(Level.RenderToNDCReversedZ,
        float4(Origin + Direction * T, 1.0f)).xyz;
    if (any(Q.xy < -1.0f) || any(Q.xy > 1.0f) || Q.z <= 0.0f || Q.z >= 1.0f) return 1.0f;
    const float2 UV = NDC2ToUV(Q.xy);
    const uint2 Texel = uint2(clamp(UV * SUN_SHADOW_RESOLUTION,
        0.0f.xx, (SUN_SHADOW_RESOLUTION - 1.0f).xx));
    const float Depth = DepthArray.Load(uint4(Texel, LevelIndex, 0)).r;
    if (Depth <= 0.0f) return 1.0f;
    return Q.z < Depth - BiasNDC ? 0.0f : 1.0f;
}

void SunShadow_WriteMarchDebug(RWStructuredBuffer<float4> MarchDebug, uint DebugIndex,
    float MinF, float MaxF, float TotalSteps, float T, int CurrentLevel,
    float LastDepth, float ResultKind, float LevelSteps) {
    if (DebugIndex == 0xFFFFFFFFu) return;
    MarchDebug[DebugIndex * 2] = float4(MinF, MaxF, TotalSteps, T);
    MarchDebug[DebugIndex * 2 + 1] = float4(CurrentLevel, LastDepth, ResultKind, LevelSteps);
}

float SunShadow_MarchVisibility(Texture2DArray<float> DepthArray,
    StructuredBuffer<SunShadowLevelShaderParameters> Levels,
    RWStructuredBuffer<uint> Stats, RWStructuredBuffer<float4> MarchDebug, uint DebugIndex,
    float3 Origin, float3 Direction,
    float StartT, float MaxT, float NoL, uint MaxMarchSteps,
    uint MaxStepsPerLevel, uint RefineSteps, float DepthBiasScale) {
    float Enters[SUN_SHADOW_LEVEL_COUNT];
    float Exits[SUN_SHADOW_LEVEL_COUNT];
    [unroll]
    for (uint LevelIndex = 0; LevelIndex < SUN_SHADOW_LEVEL_COUNT; ++LevelIndex) {
        Enters[LevelIndex] = 0.0f;
        Exits[LevelIndex] = -1.0f;
        if (Levels[LevelIndex].Ready) {
            SunShadow_LevelInterval(Levels[LevelIndex], Origin, Direction,
                Enters[LevelIndex], Exits[LevelIndex]);
        }
    }

    float T = StartT;
    int CurrentLevel = -1;
    uint LevelSteps = 0;
    uint TotalSteps = 0;
    bool BudgetExceeded = false;
    float MinF = 1.0e30f;
    float MaxF = -1.0e30f;
    float LastDepth = 0.0f;
    float PreviousExitF = 0.0f;
    float PreviousT = -1.0f;
    int PreviousLevel = -1;
    bool HasPreviousExit = false;
    while (T < MaxT) {
        if (TotalSteps >= MaxMarchSteps) {
            BudgetExceeded = true;
            break;
        }
        CurrentLevel = -1;
        [unroll]
        for (uint LevelIndex = 0; LevelIndex < SUN_SHADOW_LEVEL_COUNT; ++LevelIndex) {
            if (Levels[LevelIndex].Ready && T >= Enters[LevelIndex] - 1.0e-4f
                && T <= Exits[LevelIndex] + 1.0e-4f) {
                CurrentLevel = (int)LevelIndex;
                break;
            }
        }
        if (CurrentLevel < 0) {
            HasPreviousExit = false;
            InterlockedAdd(Stats[SUN_SHADOW_STATS_LEVEL_MISS], 1u);
            float NextT = MaxT;
            bool FoundLevel = false;
            [unroll]
            for (uint LevelIndex = 0; LevelIndex < SUN_SHADOW_LEVEL_COUNT; ++LevelIndex) {
                if (Levels[LevelIndex].Ready && Enters[LevelIndex] > T + 1.0e-4f
                    && Enters[LevelIndex] < NextT) {
                    NextT = Enters[LevelIndex];
                    FoundLevel = true;
                }
            }
            if (!FoundLevel) {
                SunShadow_WriteMarchDebug(MarchDebug, DebugIndex, MinF, MaxF,
                    TotalSteps, T, CurrentLevel, LastDepth, 0.0f, LevelSteps);
                return 1.0f;
            }
            T = NextT + 1.0e-4f;
            LevelSteps = 0;
            continue;
        }
        if (LevelSteps >= MaxStepsPerLevel) {
            BudgetExceeded = true;
            break;
        }

        float SegmentEnd = min(Exits[CurrentLevel], MaxT);
        [unroll]
        for (uint FineLevel = 0; FineLevel < SUN_SHADOW_LEVEL_COUNT; ++FineLevel) {
            if (FineLevel < (uint)CurrentLevel && Levels[FineLevel].Ready
                && Enters[FineLevel] > T + 1.0e-4f) {
                SegmentEnd = min(SegmentEnd, Enters[FineLevel]);
            }
        }
        SegmentEnd = max(SegmentEnd, T);
        const SunShadowLevelShaderParameters Level = Levels[CurrentLevel];
        const float4 Q0 = mul(Level.RenderToNDCReversedZ,
            float4(Origin + Direction * T, 1.0f));
        const float4 QD = mul(Level.RenderToNDCReversedZ, float4(Direction, 0.0f));
        const float2 UV0 = NDC2ToUV(Q0.xy);
        const float2 UVD = float2(0.5f, -0.5f) * QD.xy;
        const float2 TexelPosition = UV0 * SUN_SHADOW_RESOLUTION;
        int2 Texel = int2(floor(TexelPosition));
        // At an exact interior boundary, negative travel enters the previous
        // texel. Keeping floor() there would repeat the old cell and skip it.
        if (UVD.x < 0.0f && abs(TexelPosition.x - round(TexelPosition.x)) < 1.0e-4f) --Texel.x;
        if (UVD.y < 0.0f && abs(TexelPosition.y - round(TexelPosition.y)) < 1.0e-4f) --Texel.y;
        Texel = clamp(Texel, int2(0, 0), int2(SUN_SHADOW_RESOLUTION - 1, SUN_SHADOW_RESOLUTION - 1));
        float2 NextBoundary;
        NextBoundary.x = UVD.x > 0.0f ? float(Texel.x + 1) : float(Texel.x);
        NextBoundary.y = UVD.y > 0.0f ? float(Texel.y + 1) : float(Texel.y);
        NextBoundary /= SUN_SHADOW_RESOLUTION;
        float2 BoundaryDelta = (NextBoundary - UV0) / UVD;
        float TexelDelta = 1.0e30f;
        if (abs(UVD.x) > 1.0e-12f && BoundaryDelta.x > 1.0e-6f) {
            TexelDelta = min(TexelDelta, BoundaryDelta.x);
        }
        if (abs(UVD.y) > 1.0e-12f && BoundaryDelta.y > 1.0e-6f) {
            TexelDelta = min(TexelDelta, BoundaryDelta.y);
        }
        const float StepEnd = min(SegmentEnd, T + TexelDelta);
        const float BiasNDC = DepthBiasScale * Level.DepthRangeAndTexelSize.z
            * (1.0f + 2.0f * (1.0f - saturate(NoL)))
            / max(Level.DepthRangeAndTexelSize.y - Level.DepthRangeAndTexelSize.x, 1.0e-3f);
        const float Depth = DepthArray.Load(uint4(uint2(Texel), CurrentLevel, 0)).r;
        LastDepth = Depth;
        if (Depth > 0.0f) {
            const float Surface = Depth - BiasNDC;
            const float F0 = Q0.z - Surface;
            const float F1 = Q0.z + QD.z * (StepEnd - T) - Surface;
            if (DebugIndex != 0xFFFFFFFFu) {
                MinF = min(MinF, min(F0, F1));
                MaxF = max(MaxF, max(F0, F1));
            }
            const bool BoundaryCrossing = HasPreviousExit && PreviousLevel == CurrentLevel
                && abs(T - PreviousT) < 1.0e-4f && PreviousExitF * F0 <= 0.0f
                && abs(PreviousExitF) + abs(F0) > 1.0e-8f;
            if (BoundaryCrossing) {
                InterlockedAdd(Stats[SUN_SHADOW_STATS_MAP_HIT], 1u);
                InterlockedAdd(Stats[SUN_SHADOW_STATS_TOTAL_STEPS], TotalSteps + 1u);
                SunShadow_WriteMarchDebug(MarchDebug, DebugIndex, MinF, MaxF,
                    TotalSteps + 1u, T, CurrentLevel, LastDepth, 3.0f, LevelSteps + 1u);
                return 0.0f;
            }
            if (F0 * F1 <= 0.0f && abs(F0) + abs(F1) > 1.0e-8f) {
                float A = T;
                float B = StepEnd;
                float FA = F0;
                [loop]
                for (uint Refine = 0; Refine < RefineSteps; ++Refine) {
                    const float Mid = (A + B) * 0.5f;
                    const float FM = Q0.z + QD.z * (Mid - T) - Surface;
                    if (FA * FM <= 0.0f) B = Mid;
                    else {
                        A = Mid;
                        FA = FM;
                    }
                }
                InterlockedAdd(Stats[SUN_SHADOW_STATS_MAP_HIT], 1u);
                InterlockedAdd(Stats[SUN_SHADOW_STATS_TOTAL_STEPS], TotalSteps + 1u);
                SunShadow_WriteMarchDebug(MarchDebug, DebugIndex, MinF, MaxF,
                    TotalSteps + 1u, T, CurrentLevel, LastDepth, 1.0f, LevelSteps + 1u);
                return 0.0f;
            }
        }
        if (Depth > 0.0f) {
            PreviousExitF = Q0.z + QD.z * (StepEnd - T) - (Depth - BiasNDC);
            PreviousT = StepEnd;
            PreviousLevel = CurrentLevel;
            HasPreviousExit = true;
        } else {
            HasPreviousExit = false;
        }
        ++TotalSteps;
        ++LevelSteps;
        if (StepEnd <= T + 1.0e-5f) T += 1.0e-3f;
        else T = StepEnd;
        if (T >= SegmentEnd && StepEnd >= SegmentEnd) LevelSteps = 0;
    }
    InterlockedAdd(Stats[SUN_SHADOW_STATS_TOTAL_STEPS], TotalSteps);
    if (BudgetExceeded && CurrentLevel >= 0) {
        InterlockedAdd(Stats[SUN_SHADOW_STATS_MARCH_OVERFLOW], 1u);
        const SunShadowLevelShaderParameters Level = Levels[CurrentLevel];
        const float BiasNDC = DepthBiasScale * Level.DepthRangeAndTexelSize.z
            * (1.0f + 2.0f * (1.0f - saturate(NoL)))
            / max(Level.DepthRangeAndTexelSize.y - Level.DepthRangeAndTexelSize.x, 1.0e-3f);
        const float Visibility = SunShadow_SinglePointVisibility(
            DepthArray, Level, CurrentLevel, Origin, Direction, T, BiasNDC);
        if (Visibility < 0.5f) InterlockedAdd(Stats[SUN_SHADOW_STATS_MAP_HIT], 1u);
        SunShadow_WriteMarchDebug(MarchDebug, DebugIndex, MinF, MaxF,
            TotalSteps, T, CurrentLevel, LastDepth, 2.0f, LevelSteps);
        return Visibility;
    }
    SunShadow_WriteMarchDebug(MarchDebug, DebugIndex, MinF, MaxF,
        TotalSteps, T, CurrentLevel, LastDepth, 0.0f, LevelSteps);
    return 1.0f;
}

bool SunShadow_HoldsPoint(float4 Q) {
    return all(abs(Q.xy) <= 1.0f) && Q.z > 0.0f && Q.z < 1.0f;
}

// The finest ready level that holds a point, with the point and the direction in its space
// (reversed Z).
bool SunShadow_FinestLevelAt(StructuredBuffer<SunShadowLevelShaderParameters> Levels,
    float3 Point, float3 Direction, out int LevelIndex, out float4 Q, out float4 QD) {
    LevelIndex = -1;
    Q = 0.0f;
    QD = 0.0f;
    [loop]
    for (uint L = 0; L < SUN_SHADOW_LEVEL_COUNT; ++L) {
        if (!Levels[L].Ready) continue;
        const float4x4 RenderToNDC = Levels[L].RenderToNDCReversedZ;
        const float4 P = mul(RenderToNDC, float4(Point, 1.0f));
        if (!SunShadow_HoldsPoint(P)) continue;
        LevelIndex = (int)L;
        Q = P;
        QD = mul(RenderToNDC, float4(Direction, 0.0f));
        return true;
    }
    return false;
}

// The light march of the GI hits, apart from the march of the surfaces above. NumSteps samples
// along the direction, each one in the finest ready level that holds it and against the depth of
// its texel; one occluded sample shadows the point. A step is the larger of StepTexels texels of
// the level and StepGrowth times the distance travelled, so the samples get sparse with the
// distance like the clipmap does, and the first sample lies at a random fraction of the first
// step. The result is 0 or 1. An occluder that covers the column of the hit is found by the first
// sample. One that lies between two samples is found with the probability that a sample falls
// behind it, which is the bias of the march. The accumulation of the cache averages the direction
// and the jitter.
float SunShadow_LightMarchVisibility(Texture2DArray<float> DepthArray,
    StructuredBuffer<SunShadowLevelShaderParameters> Levels,
    RWStructuredBuffer<uint> Stats,
    float3 Origin, float3 Direction, float NoL,
    uint NumSteps, float StepTexels, float StepGrowth, float MaxDistance,
    float DepthBiasScale, float Jitter) {
    int CurrentLevel;
    float4 Q0;
    float4 QD;
    if (!SunShadow_FinestLevelAt(Levels, Origin, Direction, CurrentLevel, Q0, QD)) {
        InterlockedAdd(Stats[SUN_SHADOW_STATS_LEVEL_MISS], 1u);
        return 1.0f;
    }
    float T = Jitter * StepTexels * Levels[CurrentLevel].DepthRangeAndTexelSize.z;
    uint TotalSteps = 0;
    [loop]
    for (uint Step = 0; Step < NumSteps && T < MaxDistance; ++Step) {
        float4 Q = Q0 + T * QD;
        // A sample that left its level continues in the finest one that holds it
        if (!SunShadow_HoldsPoint(Q)) {
            if (!SunShadow_FinestLevelAt(Levels, Origin + Direction * T, Direction,
                CurrentLevel, Q0, QD)) {
                InterlockedAdd(Stats[SUN_SHADOW_STATS_LEVEL_MISS], 1u);
                break;
            }
            Q = Q0 + T * QD;
        }
        const SunShadowLevelShaderParameters Level = Levels[CurrentLevel];
        const float2 UV = NDC2ToUV(Q.xy);
        const uint2 Texel = uint2(clamp(UV * SUN_SHADOW_RESOLUTION,
            0.0f.xx, (SUN_SHADOW_RESOLUTION - 1.0f).xx));
        const float Depth = DepthArray.Load(uint4(Texel, (uint)CurrentLevel, 0)).r;
        ++TotalSteps;
        if (Depth > 0.0f) {
            const float BiasNDC = DepthBiasScale * Level.DepthRangeAndTexelSize.z
                * (1.0f + 2.0f * (1.0f - saturate(NoL)))
                / max(Level.DepthRangeAndTexelSize.y - Level.DepthRangeAndTexelSize.x, 1.0e-3f);
            if (Q.z < Depth - BiasNDC) {
                InterlockedAdd(Stats[SUN_SHADOW_STATS_MAP_HIT], 1u);
                InterlockedAdd(Stats[SUN_SHADOW_STATS_TOTAL_STEPS], TotalSteps);
                return 0.0f;
            }
        }
        T += max(StepTexels * Level.DepthRangeAndTexelSize.z, StepGrowth * T);
    }
    InterlockedAdd(Stats[SUN_SHADOW_STATS_TOTAL_STEPS], TotalSteps);
    return 1.0f;
}

#endif // MI_SHADER

#endif // SHARED_SUN_SHADOW_HLSL
