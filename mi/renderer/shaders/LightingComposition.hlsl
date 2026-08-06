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
    float Padding2;
    uint EnableAerialPerspective;
    float3 Padding3; // keep 16-byte alignment (cbuffer size rounds to 64)
};

ConstantBuffer<LightingCompositionUB> UB;

Texture2D<float4> DiffuseDirectLightingTexture;
Texture2D<float4> DiffuseIndirectLightingTexture;
Texture2D<float4> VolumeDirectLightingTexture;
Texture2D<float4> VolumeIndirectLightingTexture;
Texture2D<float4> VolumeGridDirectLightingTexture;

// Screen-space marched cloud layer (r_cloud): RGB = in-scattered radiance, A =
// transmittance to the march end (clipped at the geometry depth). Same compositing
// semantics as the volume terms: radiance * transmittance + in-scatter.
Texture2D<float4> CloudRadiance;

Texture2D<float4> G_Albedo;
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
[[vk::image_format("rgba16f")]]
RWTexture2D<float4> RWShadedRadianceWithoutEmission;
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
    float3 VisualizeDiffuseDirectLighting = UB.EnableDiffuseDirect != 0 ? DiffuseDirectLightingTexture.SampleLevel(PointEdgeSampler, UV, 0).rgb : 0;
    float3 DiffuseDirectLighting = DiffuseDirectLightingTexture.SampleLevel(PointEdgeSampler, UV, 0).rgb;
    // Diffuse indirect
    float3 VisualizeDiffuseIndirectLighting = UB.EnableDiffuseIndirect != 0 ? DiffuseIndirectLightingTexture.SampleLevel(PointEdgeSampler, UV, 0).rgb : 0;
    float3 DiffuseIndirectLighting = DiffuseIndirectLightingTexture.SampleLevel(PointEdgeSampler, UV, 0).rgb;

    float3 VisualizeSurfaceRadiance = (VisualizeDiffuseDirectLighting + VisualizeDiffuseIndirectLighting) * EvaluateLambert(AlbedoAlpha.rgb);

    SurfaceRadiance += DiffuseDirectLighting * EvaluateLambert(AlbedoAlpha.rgb);
    SurfaceRadiance += DiffuseIndirectLighting * EvaluateLambert(AlbedoAlpha.rgb);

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

    // Clouds: the march is clipped at the geometry depth (Cloud.hlsl CloudRayMarch), so
    // the transmittance below only attenuates pixels whose ray actually crossed the cloud
    // layer in front of the geometry; sky pixels get the cloud composited over the
    // environment. Kept as a separate channel so a dedicated cloud denoiser can consume
    // it later (denoised_cloud_radiance + a use_denoised switch, mirroring the direct
    // lighting channel).
    float4 Cloud = CloudRadiance.SampleLevel(PointEdgeSampler, UV, 0);
    float3 CloudRadianceTerm = UB.EnableCloud != 0 ? Cloud.rgb : 0.0f;
    float CloudTransmittance = UB.EnableCloud != 0 ? Cloud.a : 1.0f;

    float3 VisualizeRadiance = (Emission + VisualizeSurfaceRadiance) * Transmittance * CloudTransmittance + VisualizeVolumeLighting + VisualizeVolumeGridLighting + CloudRadianceTerm;
    float3 Radiance = (Emission + SurfaceRadiance) * Transmittance * CloudTransmittance + VolumeRadiance + VolumeGridRadiance + CloudRadianceTerm;

    // Aerial perspective: atmospheric transmittance and in-scattering between the camera and
    // the surface, from the per-frame LUTs baked by r_sky. Sky pixels are skipped - their
    // radiance already integrates the full atmosphere to the boundary. Applied before the
    // accumulation lerp so the history is never fogged twice.
    if (UB.EnableAerialPerspective != 0 && !bIsSky) {
        float LinearDepth = ReversedZDepthToLinearDepth(C, G_Depth.Load(uint3(PixelIndex, 0)));
        float t = sqrt(saturate((LinearDepth - C.NearPlane) / (C.FarPlane - C.NearPlane)));
        // Slice coordinate: the 3D texture's z axis is normalized [0, 1]. The hardware
        // reconstruction knots sit on the baked slice centers (z + 0.5) / 32, so the raw
        // texel-center coordinate t is used directly - no half-texel offset applies here
        // (unlike the old 2D-array layer indexing).
        float3 LayerUVW = float3(UV, t);
        float3 InScattering = AerialPerspectiveLUT.SampleLevel(LinearEdgeSampler, LayerUVW, 0).rgb;
        float3 AerialTransmittance = AerialPerspectiveTransmittanceLUT.SampleLevel(LinearEdgeSampler, LayerUVW, 0).rgb;
        VisualizeRadiance = VisualizeRadiance * AerialTransmittance + InScattering;
        Radiance = Radiance * AerialTransmittance + InScattering;
    }

    float3 OldVisualizeRadiance = HistoryRadiance.SampleLevel(PointEdgeSampler, UV, 0).rgb;
    float LerpFactor = 0.01f;
    if(UB.EnableAccumulation == 0) {
        OldVisualizeRadiance = 0;
        LerpFactor = 1;
    }

    RWRadiance[PixelIndex] = float4(lerp(OldVisualizeRadiance, VisualizeRadiance, LerpFactor), bIsSky ? 0.f : 1.f);

    // Specially for screen space radiance reuse
    RWShadedRadianceWithoutEmission[PixelIndex] = float4(SurfaceRadiance, 1);
    RWShadedVolumeRadiance[PixelIndex] = float4(VolumeRadiance, 1);
}