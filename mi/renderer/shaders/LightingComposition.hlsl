#include "headers/Camera.hlsl"
#include "headers/Scattering.hlsl"
#include "resources/CommonSamplerResources.hlsl"
#include "resources/EnvironmentLightResource.hlsl"

#ifndef TILE_SIZE
#define TILE_SIZE 16
#endif

struct LightingCompositionUB {
    uint EnableAccumulation;
    uint EnableDiffuseDirect;
    uint EnableDiffuseIndirect;
    uint EnableVolumeDirect;
    uint EnableVolumeIndirect;
    uint EnableVolumeGridDirect;
    float EnvironmentMapLOD;
    uint EnableCloud;
    float3 EnvironmentMapMultiplier;
    // Also switches the diffuse / specular energy split of the metallic-roughness model
    uint EnableSpecularIndirect;
    uint EnableAerialPerspective;
    float3 Padding3; // keep 16-byte alignment (cbuffer size rounds to 64)
};

ConstantBuffer<LightingCompositionUB> UB;

Texture2D<float4> DiffuseDirectLightingTexture;
// Sun lighting of the independent sun-light path: irradiance * NdotL * visibility, before the
// diffuse BRDF. Black on the path that samples the sun with the other lights.
Texture2D<float4> SunDirectLightingTexture;
Texture2D<float4> DiffuseIndirectLightingTexture;
// Outgoing radiance of the specular indirect lighting (reflections), BRDF premultiplied
Texture2D<float4> SpecularIndirectLightingTexture;
Texture2D<float4> VolumeDirectLightingTexture;
Texture2D<float4> VolumeIndirectLightingTexture;
Texture2D<float4> VolumeGridDirectLightingTexture;

// Screen-space marched cloud layer (r_cloud): RGB = in-scattered radiance, A =
// transmittance to the march end (clipped at the geometry depth). Same compositing
// semantics as the volume terms: radiance * transmittance + in-scatter.
Texture2D<float4> CloudRadiance;
// Full-resolution cloud depths in metres: R = radiance centroid for temporal/aerial use,
// G = first dense sample for opaque occlusion. 1e9 marks no cloud.
Texture2D<float2> CloudDepthFull;

Texture2D<float4> G_Albedo;
// X = metallic, Y = roughness
Texture2D<float2> G_MetallicRoughness;
Texture2D<float4> G_Emission;
Texture2D<float>  G_Transmittance;
Texture2D<float>  G_Depth; // reversed-Z depth

// Per-frame aerial perspective LUTs (baked by Sky.hlsl BakeAerialPerspective): RGB =
// in-scattered radiance from the camera to the slice's view depth, and per-channel
// transmittance over the same segment. kAerialPerspectiveLUTSize must match Sky.hlsl.
static const float kAerialPerspectiveLUTSize = 32.0f;
Texture3D<float4> AerialPerspectiveLUT;
Texture3D<float4> AerialPerspectiveTransmittanceLUT;

Texture2D<float4> HistoryRadiance;
[[vk::image_format("rgba16f")]]
RWTexture2D<float4> RWRadiance;
// Diffuse outgoing radiance, reused by the diffuse lighting as the radiance of its ray hits
[[vk::image_format("rgba16f")]]
RWTexture2D<float4> RWShadedRadianceWithoutEmission;
// Diffuse and specular outgoing radiance, reused by the specular lighting (reflections) as the
// radiance of its ray hits
[[vk::image_format("rgba16f")]]
RWTexture2D<float4> RWShadedSurfaceRadiance;
[[vk::image_format("rgba16f")]]
RWTexture2D<float4> RWShadedVolumeRadiance;

[numthreads(TILE_SIZE, TILE_SIZE, 1)]
void LightingComposition(uint2 DispatchID : SV_DispatchThreadID)
{
    uint2 PixelIndex = DispatchID;
    CameraParameters C = GetActiveCamera();
    if (any(PixelIndex >= C.FilmDimensions)) return;

    float2 UV = ScreenCoordsToUV(C, PixelIndex);
    float4 AlbedoAlpha = G_Albedo.SampleLevel(PointEdgeSampler, UV, 0);

    float3 SurfaceRadiance = 0;

    // Emission
    float3 Emission = G_Emission.SampleLevel(PointEdgeSampler, UV, 0).rgb;
    bool bIsSky = false;
    if(AlbedoAlpha.w == 0.f) {
        // Sample the environment map for sky pixels (alpha = 0)
        float3 RayDirection = NDC2ToCameraDirection(C, UVToNDC2(UV));
        float3 EnvironmentColor = EvaluateEnvironmentMap_Raw(-RayDirection, UB.EnvironmentMapLOD, UB.EnvironmentMapMultiplier);
        Emission = EnvironmentColor;
        bIsSky = true;
    }

    // Diffuse direct
    float3 SunDirectLighting = SunDirectLightingTexture.SampleLevel(PointEdgeSampler, UV, 0).rgb;
    float3 VisualizeDiffuseDirectLighting = UB.EnableDiffuseDirect != 0
        ? DiffuseDirectLightingTexture.SampleLevel(PointEdgeSampler, UV, 0).rgb + SunDirectLighting : 0;
    float3 DiffuseDirectLighting = DiffuseDirectLightingTexture.SampleLevel(PointEdgeSampler, UV, 0).rgb + SunDirectLighting;
    // Diffuse indirect
    float3 VisualizeDiffuseIndirectLighting = UB.EnableDiffuseIndirect != 0 ? DiffuseIndirectLightingTexture.SampleLevel(PointEdgeSampler, UV, 0).rgb : 0;
    float3 DiffuseIndirectLighting = DiffuseIndirectLightingTexture.SampleLevel(PointEdgeSampler, UV, 0).rgb;

    // Metallic-roughness energy split: with specular reflections, the diffuse term only carries
    // the response of dielectrics (metals have no diffuse response).
    float2 MetallicRoughness = G_MetallicRoughness.SampleLevel(PointEdgeSampler, UV, 0).xy;
    float3 DiffuseAlbedo = AlbedoAlpha.rgb * (UB.EnableSpecularIndirect != 0 ? (1.0f - MetallicRoughness.x) : 1.0f);
    float3 DiffuseBRDF = EvaluateLambert(DiffuseAlbedo);
    // Specular indirect lighting (reflections): outgoing radiance, the BRDF is already applied
    float3 SpecularIndirectLighting = UB.EnableSpecularIndirect != 0 ? SpecularIndirectLightingTexture.SampleLevel(PointEdgeSampler, UV, 0).rgb : 0;

    // The output is composed from the visualized terms, so the specular has to be part of them
    float3 VisualizeSurfaceRadiance = (VisualizeDiffuseDirectLighting + VisualizeDiffuseIndirectLighting) * DiffuseBRDF
        + SpecularIndirectLighting;

    float3 DiffuseSurfaceRadiance = (DiffuseDirectLighting + DiffuseIndirectLighting) * DiffuseBRDF;
    SurfaceRadiance += DiffuseSurfaceRadiance;
    SurfaceRadiance += SpecularIndirectLighting;

    // Volume direct
    float3 VisualizeVolumeDirectLighting = UB.EnableVolumeDirect != 0 ? VolumeDirectLightingTexture.SampleLevel(PointEdgeSampler, UV, 0).rgb : 0;
    float3 VolumeDirectLighting = VolumeDirectLightingTexture.SampleLevel(PointEdgeSampler, UV, 0).rgb;
    // Volume indirect
    float3 VisualizeVolumeIndirectLighting = UB.EnableVolumeIndirect != 0 ? VolumeIndirectLightingTexture.SampleLevel(PointEdgeSampler, UV, 0).rgb : 0;
    float3 VolumeIndirectLighting = VolumeIndirectLightingTexture.SampleLevel(PointEdgeSampler, UV, 0).rgb;

    float3 VisualizeVolumeLighting = VisualizeVolumeDirectLighting + VisualizeVolumeIndirectLighting;
    float3 VolumeRadiance = VolumeDirectLighting + VolumeIndirectLighting;

    // Volume grid direct
    float3 VisualizeVolumeGridDirectLighting = UB.EnableVolumeGridDirect != 0 ? VolumeGridDirectLightingTexture.SampleLevel(PointEdgeSampler, UV, 0).rgb : 0;
    float3 VolumeGridDirectLighting = VolumeDirectLightingTexture.SampleLevel(PointEdgeSampler, UV, 0).rgb;

    float3 VisualizeVolumeGridLighting = VisualizeVolumeGridDirectLighting;
    float3 VolumeGridRadiance = VolumeGridDirectLighting;

    float Transmittance = G_Transmittance.SampleLevel(PointEdgeSampler, UV, 0);

    // The conservative half-res march may include cloud behind a nearer opaque surface.
    // Reject it at full resolution using the first dense sample; the centroid remains an
    // aerial-perspective reference and must not decide visibility of a thick cloud.
    float4 Cloud = CloudRadiance.SampleLevel(PointEdgeSampler, UV, 0);
    float2 CloudDepth = CloudDepthFull.Load(uint3(PixelIndex, 0));
    float GeometryDepth = bIsSky
        ? 1e9f : ReversedZDepthToLinearDepth(C, G_Depth.Load(uint3(PixelIndex, 0)));
    bool CloudVisible = UB.EnableCloud != 0;
    if (!bIsSky && Cloud.a < 0.999f &&
        CloudDepth.g > GeometryDepth + max(1.0f, GeometryDepth * 1e-4f)) {
        CloudVisible = false;
    }
    float3 CloudRadianceTerm = CloudVisible ? Cloud.rgb : 0.0f;
    float CloudTransmittance = CloudVisible ? Cloud.a : 1.0f;

    float3 VisualizeRadiance = (Emission + VisualizeSurfaceRadiance) * Transmittance * CloudTransmittance + VisualizeVolumeLighting + VisualizeVolumeGridLighting + CloudRadianceTerm;
    float3 Radiance = (Emission + SurfaceRadiance) * Transmittance * CloudTransmittance + VolumeRadiance + VolumeGridRadiance + CloudRadianceTerm;

    // Aerial perspective: atmospheric transmittance and in-scattering between the camera and
    // the surface, from the per-frame LUTs baked by r_sky.
    // - Geometry pixels: fog at the geometry depth (unchanged behavior).
    // - Sky pixels: previously SKIPPED entirely ("their radiance already integrates the full
    //   atmosphere") — correct for pure sky, but cloud-over-sky pixels end at the CLOUD, not
    //   at infinity, and got no fog at all: distant clouds looked pasted onto the sky. Now a
    //   sky pixel covered by cloud (transmittance < 0.999 and a valid cloud depth) is fogged
    //   at the cloud's march depth — WEIGHTED BY CLOUD OPACITY (1 - transmittance): the
    //   first version applied the full inscatter to any pixel under 0.999, which double-fogged
    //   the nearly-pure-sky band around cloud edges (the envmap already integrates the full
    //   atmosphere) and showed as a bright "shell" halo around every cloud.
    // Applied before the accumulation lerp so the history is never fogged twice.
    float AerialLinearDepth = -1.0f; // < 0: skip (pure sky — envmap already integrates atmosphere)
    float AerialWeight = 1.0f;       // geometry: full strength
    if (UB.EnableAerialPerspective != 0) {
        if (!bIsSky) {
            AerialLinearDepth = GeometryDepth;
        } else if (CloudVisible && CloudTransmittance < 0.999f) {
            if (CloudDepth.r < 1e8f) {
                AerialLinearDepth = CloudDepth.r;
                AerialWeight = 1.0f - CloudTransmittance; // 0 at barely-cloudy edges -> 1 for opaque cloud
            }
        }
    }
    if (AerialLinearDepth >= 0.0f) {
        float t = sqrt(saturate((AerialLinearDepth - C.NearPlane) / (C.FarPlane - C.NearPlane)));
        // Slice coordinate: the 3D texture's z axis is normalized [0, 1]. The hardware
        // reconstruction knots sit on the baked slice centers (z + 0.5) / 32, so the raw
        // texel-center coordinate t is used directly - no half-texel offset applies here
        // (unlike the old 2D-array layer indexing).
        float3 LayerUVW = float3(UV, t);
        float3 InScattering = AerialPerspectiveLUT.SampleLevel(LinearEdgeSampler, LayerUVW, 0).rgb;
        float3 AerialTransmittance = AerialPerspectiveTransmittanceLUT.SampleLevel(LinearEdgeSampler, LayerUVW, 0).rgb;
        float3 FoggedVisualize = VisualizeRadiance * AerialTransmittance + InScattering;
        float3 FoggedRadiance = Radiance * AerialTransmittance + InScattering;
        VisualizeRadiance = lerp(VisualizeRadiance, FoggedVisualize, AerialWeight);
        Radiance = lerp(Radiance, FoggedRadiance, AerialWeight);
    }

    float3 OldVisualizeRadiance = HistoryRadiance.SampleLevel(PointEdgeSampler, UV, 0).rgb;
    float LerpFactor = 0.01f;
    if(UB.EnableAccumulation == 0) {
        OldVisualizeRadiance = 0;
        LerpFactor = 1;
    }

    RWRadiance[PixelIndex] = float4(lerp(OldVisualizeRadiance, VisualizeRadiance, LerpFactor), bIsSky ? 0.f : 1.f);

    // Specially for screen space radiance reuse
    RWShadedRadianceWithoutEmission[PixelIndex] = float4(DiffuseSurfaceRadiance, 1);
    RWShadedSurfaceRadiance[PixelIndex] = float4(SurfaceRadiance, 1);
    RWShadedVolumeRadiance[PixelIndex] = float4(VolumeRadiance, 1);
}