#ifndef INTERSECTION_HLSL
#define INTERSECTION_HLSL

#include "Material.hlsl"

struct IntersectionMaterial {
    float3 LocalPosition; // Renderable local space position
    float3 WorldPosition; // Legacy absolute world space position for unmigrated GI
    float3 RenderPosition; // Position relative to the current render base
    float3 Albedo;
    float Opacity;
    float3 GeometryNormal;
    float3 ShadingNormal;
    float3 Emission;
    float2 MetallicRoughness;
    bool bDoubleSided;
};

ShadingMaterial GetShadingMaterial(IntersectionMaterial M) {
    ShadingMaterial Result;
    Result.Albedo = M.Albedo;
    Result.Emission = M.Emission;
    Result.Normal = M.ShadingNormal;
    Result.Roughness = M.MetallicRoughness.y;
    Result.Metallic = M.MetallicRoughness.x;
    Result.bDoubleSided = M.bDoubleSided;
    return Result;
}

#endif