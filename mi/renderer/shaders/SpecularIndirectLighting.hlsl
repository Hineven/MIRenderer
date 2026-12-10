/*
 * Specular indirect lighting (reflections).
 *
 * The reflection of a pixel is split by roughness:
 *   - Traced term: one GGX sampled reflection ray per pixel and frame, traced with the coarse
 *     visibility trace. The radiance at the hit is resolved like a screen probe update ray,
 *     reusing its kernels for the last two layers:
 *       1. Reproject the hit into the previous frame and read the outgoing radiance of its
 *          surface there (this file).
 *       2. Otherwise read the radiance cached for the hit in the world cache (hash grids).
 *       3. Otherwise sample the direct lighting at the hit (Lambertian approximation of the
 *          secondary surface, no further bounce) and accumulate it into the world cache.
 *   - Screen probe term: the lobe is integrated against the radiance recorded by the nearby
 *     screen probes. Both terms use the same Monte Carlo weights and are blended linearly
 *     between TraceMaxRoughness and ProbeMinRoughness.
 *
 * Light sources seen in a reflection (the emission of the hit) are not part of this pass: they
 * belong to the glossy response to direct lighting.
 *
 * The liquid entry points reuse the same ray batch and secondary-hit resolve. They generate a
 * unit-weight perfect-mirror ray from the resolved liquid wave normal and skip the GGX and screen
 * probe terms. Fresnel is applied later by liquid shading.
 */

#include "headers/Conventions.hlsl"
#include "headers/Camera.hlsl"
#include "headers/GeometryBuffers.hlsl"
#include "headers/Packing.hlsl"
#include "headers/Random.hlsl"
#include "headers/RadiometryAndColorSpace.hlsl"
#include "headers/Scattering.hlsl"
#include "headers/Material.hlsl"
#include "headers/OctahedronMapping.hlsl"
#include "headers/AerialPerspectiveLUT.hlsl"
#include "headers/HybridTracing.hlsl"
#include "headers/ScreenProbeAtlas.hlsl"
#include "resources/CommonSamplerResources.hlsl"
#include "resources/EnvironmentLightResource.hlsl"
#include "resources/HashGridCacheResources.hlsl"

// Number of lobe samples integrated against the screen probes for one pixel and frame
#define PROBE_SAMPLE_COUNT 8

// Positions are in the render space of the current frame: relative to View.SnapPosition, which
// keeps their precision far from the world origin. The camera of the previous frame
// (PreviousCamera) is given in the same space.

// --- G-buffer ---
Texture2D<float>   G_Depth;
Texture2D<float3>  G_Normal;
Texture2D<uint>    G_GeometryNormal;
Texture2D<float4>  G_RenderPosition;
Texture2D<float4>  G_Albedo;
Texture2D<float2>  G_MetallicRoughness;

// Liquid reflection inputs. The shared hit resolve below does not read them.
Texture2D<float4>  LiquidLayer;
Texture2D<float4>  LiquidFaceNormal;
// xyz: resolved wave normal; a: liquid coverage.
Texture2D<float4>  LiquidShadingNormal;

// --- Previous frame ---
Texture2D<float>   PreviousDepthTexture;
Texture2D<float3>  PreviousNormalTexture;
// Outgoing surface radiance of the previous frame (diffuse and specular, BRDF premultiplied,
// emission excluded). Unlike the diffuse radiance reused by the diffuse lighting, metallic
// surfaces are not black in it.
Texture2D<float4>  PreviousShadedSurfaceRadiance;

// Sea-level upper-hemisphere aerial perspective for secondary surface hits.
// Environment misses already contain their atmospheric radiance.
Texture3D<float4> LiquidReflectionAerialPerspectiveLUT;
Texture3D<float4> LiquidReflectionAerialPerspectiveTransmittanceLUT;

// --- Screen probes (written by the diffuse indirect lighting) ---
// Atlas of 8x8 hemispheres per screen probe: RGB = radiance, A = hit distance
Texture2D<float4>  ScreenProbeFilteredRadianceDepthTexture;
// Mipmapped probe headers. Higher mips store arbitrary valid probe headers of lower mips.
Texture2D<uint>    TileScreenProbeHeaderTexture;

// --- Reflection rays, indexed by compacted ray index ---
RWStructuredBuffer<uint>   RWReflectionRayCount;
RWStructuredBuffer<float3> RWReflectionRayDirectionBuffer;
// Packed ray-to-trace state: TMin before tracing, hit distance after tracing
RWStructuredBuffer<uint>   RWReflectionRayStateBuffer;
RWStructuredBuffer<float3> RWReflectionRayOriginBuffer; // In the render space
// Packed uint2x16 pixel coordinates of the reflecting pixel
RWStructuredBuffer<uint>   RWReflectionRayOriginPixelBuffer;
// Monte Carlo weight of the traced sample: BRDF * cosine / pdf
RWStructuredBuffer<float3> RWReflectionRayWeightBuffer;
// Lobe of the reflecting pixel: (roughness, weight of the traced part in the pixel result)
RWStructuredBuffer<float2> RWReflectionRayLobeBuffer;
// Coarse visibility trace result: packed CachedHitMaterial (albedo + geometry normal), laid out
// like the screen probe update ray results for the shared secondary hit shading kernels
RWStructuredBuffer<uint2>  RWReflectionRayResultBuffer;
// FP16x4 (radiance, bypass world cache flag), the same layout as the screen probe update ray radiance
RWStructuredBuffer<uint2>  RWReflectionRayRadianceBuffer;
// Hit shading points queued for the shared direct lighting pass (count, shading point -> ray index)
RWStructuredBuffer<uint>   RWReflectionHitShadingPointAllocator;
RWStructuredBuffer<uint>   RWReflectionHitShadingPointListBuffer;
// Ray index of each pixel, INVALID_UINT when the pixel has no reflection ray this frame
[[vk::image_format("r32ui")]]
RWTexture2D<uint> RWReflectionRayIndexTexture;

// --- Results ---
// R = distance traveled by the reflection ray (camera far plane for sky), 0 without a traced ray
// G = weight of the traced part in the result
// B = hit resolve source and screen-history rejection reason (diagnostic)
// A = luminance of the previous shaded surface at the reprojected hit (diagnostic)
[[vk::image_format("rgba16f")]]
RWTexture2D<float4> RWSpecularRayInfoTexture;
// RGB = outgoing specular radiance of the reflection sampled this frame (noisy, one sample per
// pixel for the traced part), A = weight of the traced part in the result
[[vk::image_format("rgba16f")]]
RWTexture2D<float4> RWSpecularRadianceTexture;

struct SpecularIndirectLightingUB {
    float TraceMaxRoughness;   // Pixels at or above this roughness use the screen probe radiance only
    float ProbeMinRoughness;   // Pixels at or below this roughness are traced only (linear blend in between)
    float RadianceClamp;       // Outgoing specular radiance is clamped to this value
    float EnvironmentMapLODBias;

    float EnvironmentMapResolution; // Face resolution of the environment map at mip 0
    float EnvironmentMapMaxLOD;     // Highest mip level available in the environment map
    float EnvironmentMapMultiplierR;
    float EnvironmentMapMultiplierG;

    float EnvironmentMapMultiplierB;
    uint  FrameIndex;
    uint  ResetHistory; // 1 when the previous frame buffers cannot be used
    uint  EnableAerialPerspective;

    // Screen probe atlas layout (see DiffuseIndirectLighting.hlsl)
    uint2 ProbeTileDimensions;
    uint  ProbeHeaderTileDimension;
    uint  ProbeHeaderMipLevelCount;
    float ProbeReprojectionSearchSize;
    float Padding1;
};

ConstantBuffer<SpecularIndirectLightingUB> UB;

// Weight of the traced reflection in a pixel result. Pixels below TraceMaxRoughness are traced
// only, pixels above ProbeMinRoughness rely on the screen probe radiance only.
float GetReflectionTraceWeight (float Roughness) {
    return saturate((UB.ProbeMinRoughness - Roughness) / max(UB.ProbeMinRoughness - UB.TraceMaxRoughness, 1e-4f));
}

// Environment radiance seen along a reflection direction. The mip is matched to the GGX lobe and
// clamped to the available mip chain. Unlike the environment evaluation of the light grid, the
// radiance is not clamped to a low range: reflections must show bright features of the sky.
float3 EvaluateReflectionEnvironmentRadiance (float3 Direction, float Roughness) {
    float AlphaSq = Squared(Squared(max(Roughness, 1e-3f)));
    float LOD = 0.5f * log2(AlphaSq) + log2(max(UB.EnvironmentMapResolution, 1.0f)) + UB.EnvironmentMapLODBias;
    LOD = clamp(LOD, 0.0f, UB.EnvironmentMapMaxLOD);
    return EvaluateEnvironmentMap_Raw(Direction, LOD,
        float3(UB.EnvironmentMapMultiplierR, UB.EnvironmentMapMultiplierG, UB.EnvironmentMapMultiplierB));
}

// The lobe is built on the shading normal, which must face the camera. Falls back to the
// geometry normal (always facing the camera in the G-buffer) when it does not, e.g. for strongly
// tilted normal maps or geometry without usable shading normals.
float3 GetSpecularNormal (float3 Normal, float3 GeometryNormal, float3 ViewDirection) {
    return dot(Normal, ViewDirection) > 0 ? Normal : GeometryNormal;
}

// GGX roughness clamped so that the sampling stays numerically stable for mirrors.
float GetSpecularAlpha (float Roughness) {
    Roughness = max(Roughness, 0.05f);
    return Roughness * Roughness;
}

// Samples the GGX lobe in the local frame of the normal (Z = normal, view in the upper
// hemisphere) and returns the local outgoing direction. The sample weight is the Monte Carlo
// weight BRDF * cosine / pdf, zero for directions below the normal horizon (no energy).
float3 SampleReflectionLobe (float Alpha, float3 LocalView, float2 U, float3 F0, out float3 SampleWeight) {
    // Sampled over the upper hemisphere only: unlike the full sphere sampler of the path
    // tracer, it keeps the Monte Carlo weight bounded by the Fresnel term.
    float3 LocalLight = SampleGGXVNDFUpper(Alpha, LocalView, U);
    float3 LocalHalfVector = normalize(LocalLight + LocalView);
    float DotNH = LocalHalfVector.z;
    float DotNL = LocalLight.z;
    float Pdf = SampleGGXVNDFPDF(Alpha * Alpha, DotNH, LocalView.z);
    SampleWeight = 0;
    if (DotNL > 0 && Pdf > 1e-7f) {
        float3 F;
        float3 BSDF = EvaluateGGX(Alpha, Alpha * Alpha, F0, dot(LocalHalfVector, LocalView), DotNH, DotNL, LocalView.z, F);
        SampleWeight = BSDF * DotNL / Pdf;
    }
    return LocalLight;
}

// The view vector must stay in the upper hemisphere for the samplers.
float3 GetLocalView (float3 Normal, float3 Tangent, float3 Bitangent, float3 ViewDirection) {
    return normalize(float3(dot(ViewDirection, Tangent), dot(ViewDirection, Bitangent), max(dot(Normal, ViewDirection), 1e-3f)));
}

uint2 PackUpdateRayRadianceFlag (float3 Radiance, bool bBypass) {
    return PackFp16x4Safe(float4(Radiance, bBypass));
}

float3 UnpackUpdateRayRadianceFlag (uint2 Packed, out bool bBypass) {
    float4 v = UnpackFp16x4Safe(Packed);
    bBypass = v.w != 0.f;
    return v.xyz;
}

// Compacts one ray per active lane into the shared secondary-hit batch. The
// caller leaves all lanes that have no ray before reaching this function.
void EmitReflectionRay(
    CameraParameters C, uint2 DispatchID, float LinearDepth, float3 RenderPosition,
    float3 GeometryNormal, float3 RayDirection, float3 SampleWeight, float2 Lobe
) {
    uint RayRank = WavePrefixCountBits(true);
    uint WaveRayCount = WaveActiveCountBits(true);
    uint RayIndexBase = 0;
    if(WaveIsFirstLane()) {
        InterlockedAdd(RWReflectionRayCount[0], WaveRayCount, RayIndexBase);
    }
    RayIndexBase = WaveReadLaneFirst(RayIndexBase);
    uint RayIndex = RayIndexBase + RayRank;

    RWReflectionRayDirectionBuffer[RayIndex] = RayDirection;
    RWReflectionRayStateBuffer[RayIndex] = 0;
    RWReflectionRayOriginBuffer[RayIndex] = OffsetWorldPositionFromScreenPixel(
        C, DispatchID, LinearDepth, GeometryNormal, 0.45, RenderPosition);
    RWReflectionRayOriginPixelBuffer[RayIndex] = PackUint2x16(DispatchID);
    RWReflectionRayWeightBuffer[RayIndex] = SampleWeight;
    RWReflectionRayLobeBuffer[RayIndex] = Lobe;
    RWReflectionRayIndexTexture[DispatchID] = RayIndex;
}

// Sample one reflection direction per pixel and compact the rays into the ray buffers.
[numthreads(TILE_SIZE, TILE_SIZE, 1)]
void GenerateReflectionRays (uint2 DispatchID : SV_DispatchThreadID)
{
    CameraParameters C = GetActiveCamera();
    if (any(DispatchID >= C.FilmDimensions)) return;
    RWReflectionRayIndexTexture[DispatchID] = INVALID_UINT;

    float ReversedZDepth = G_Depth.Load(uint3(DispatchID, 0)).x;
    if (ReversedZDepth == 0) return; // Sky, nothing to reflect

    float2 MetallicRoughness = G_MetallicRoughness.Load(uint3(DispatchID, 0)).xy;
    float TraceWeight = GetReflectionTraceWeight(MetallicRoughness.y);
    if (TraceWeight <= 0) return;

    float3 RenderPosition = G_RenderPosition.Load(uint3(DispatchID, 0)).xyz;
    float3 GeometryNormal = UnpackGeometryNormal(G_GeometryNormal.Load(uint3(DispatchID, 0)).x);
    float3 Normal = GetSpecularNormal(normalize(G_Normal.Load(uint3(DispatchID, 0)).xyz * 2 - 1), GeometryNormal,
        normalize(C.RenderPosition - RenderPosition));
    float3 ViewDirection = normalize(C.RenderPosition - RenderPosition);

    float Alpha = GetSpecularAlpha(MetallicRoughness.y);
    float3 F0 = lerp(0.04f.xxx, G_Albedo.Load(uint3(DispatchID, 0)).rgb, MetallicRoughness.x);
    float3 Tangent, Bitangent;
    GetOrthoVectors(Normal, Tangent, Bitangent);
    float3 LocalView = GetLocalView(Normal, Tangent, Bitangent, ViewDirection);
    Random rng = MakeRandom(DispatchID.x + DispatchID.y * 8192u, UB.FrameIndex);
    float3 SampleWeight;
    float3 LocalLight = SampleReflectionLobe(Alpha, LocalView, rng.rand2(), F0, SampleWeight);
    // No contribution to trace
    if (all(SampleWeight == 0)) return;
    float3 RayDirection = LocalLight.x * Tangent + LocalLight.y * Bitangent + LocalLight.z * Normal;

    float LinearDepth = ReversedZDepthToLinearDepth(C, ReversedZDepth);
    EmitReflectionRay(C, DispatchID, LinearDepth, RenderPosition, GeometryNormal,
        RayDirection, SampleWeight, float2(MetallicRoughness.y, TraceWeight));
}

// The liquid surface is a perfect mirror. Its ray direction comes directly
// from the same resolved wave normal that refraction uses, with unit weight.
[numthreads(TILE_SIZE, TILE_SIZE, 1)]
void GenerateLiquidReflectionRays (uint2 DispatchID : SV_DispatchThreadID)
{
    CameraParameters C = GetActiveCamera();
    if (any(DispatchID >= C.FilmDimensions)) return;
    RWReflectionRayIndexTexture[DispatchID] = INVALID_UINT;

    if (LiquidLayer.Load(uint3(DispatchID, 0)).a <= 0.0f) return;
    float ReversedZDepth = G_Depth.Load(uint3(DispatchID, 0)).x;
    if (ReversedZDepth <= 0.0f) return;

    float2 UV = (float2(DispatchID) + 0.5f) * C.InvFilmDimensions;
    float LinearDepth = ReversedZDepthToLinearDepth(C, ReversedZDepth);
    float3 RenderPosition = RecoverRenderPositionNDC2(C, UVToNDC2(UV), LinearDepth);
    float3 View = normalize(RenderPosition - C.RenderPosition);
    float3 Normal = normalize(LiquidShadingNormal.Load(uint3(DispatchID, 0)).xyz);
    if (dot(Normal, -View) <= 0.0f) return;
    float3 RayDirection = reflect(View, Normal);

    // Offset along the raster face rather than the wave normal, matching the
    // glossy path's separation of shading and geometric normals.
    float3 GeometryNormal = normalize(LiquidFaceNormal.Load(uint3(DispatchID, 0)).xyz * 2.0f - 1.0f);
    if (dot(GeometryNormal, View) > 0.0f) GeometryNormal = -GeometryNormal;
    EmitReflectionRay(C, DispatchID, LinearDepth, RenderPosition, GeometryNormal,
        RayDirection, 1.0f.xxx, float2(0.0f, 1.0f));
}

// First layer of the hit resolve: the outgoing radiance of the hit surface, reprojected from the
// previous frame. Hits that cannot be resolved this way are queued for the shared world cache /
// direct lighting passes.
// Dispatched per reflection ray.
[numthreads(WAVE_SIZE, 1, 1)]
void ResolveReflectionHitsFromScreenHistory (uint DispatchID : SV_DispatchThreadID)
{
    uint RayIndex = DispatchID;
    if(RayIndex >= RWReflectionRayCount[0]) return;
    float3 RayOrigin = RWReflectionRayOriginBuffer[RayIndex];
    float3 RayDirection = RWReflectionRayDirectionBuffer[RayIndex];
    bool bHit;
    float RayHitT = UnpackRayToTraceState(RWReflectionRayStateBuffer[RayIndex], bHit);

    // Radiance resolved so far. Whether it is complete and no world cache / direct lighting
    // pass is needed for this ray.
    float3 Radiance = 0;
    bool bResolved = true;
    // Ray-info diagnostic codes: 1 strict history, 2 off-screen, 3 empty history depth,
    // 4 normal mismatch, 5 depth mismatch, 6 reset history, 7 non-surface hit,
    // 8 environment miss, 9 coarse history. Unresolved hits add 20 for direct lighting or 40 for
    // the world cache in the receiver's compose pass.
    float ResolveDiagnostic = 8.0f;
    float HistoryLuminance = -1.0f;
    if(bHit) {
        CachedHitMaterial HitMaterial = UnpackCachedHitMaterial(RWReflectionRayResultBuffer[RayIndex]);
        if(HitMaterial.HitType == CACHED_HIT_MATERIAL_HIT_TYPE_SURFACE) {
            // Reproject the hit point into the previous frame
            float3 HitRenderPosition = RayOrigin + RayDirection * RayHitT;
            CameraParameters PrevC = GetPreviousCamera();
            float4 PreviousHomogeneousW = mul(PrevC.RenderToNDC, float4(HitRenderPosition, 1));
            float3 PreviousHomogeneous = PreviousHomogeneousW.xyz / PreviousHomogeneousW.w;
            PreviousHomogeneous.xy -= PrevC.Jitter; // Remove TAA jitter
            bool bOnScreen = PreviousHomogeneousW.w > 0
                && all(PreviousHomogeneous.xy >= -1) && all(PreviousHomogeneous.xy <= 1)
                && PreviousHomogeneous.z >= 0 && PreviousHomogeneous.z <= 1;
            bool bHistoryVisible = false;
            if(bOnScreen) {
                float2 HistoryScreenPosition = PrevC.FilmDimensions * NDC2ToUV(PreviousHomogeneous.xy);
                // Pixel centers are at integer-plus-half coordinates: floor selects the containing texel.
                int2 HistoryScreenCoords = int2(floor(HistoryScreenPosition));
                float HistoryReversedZDepth = PreviousDepthTexture.Load(int3(HistoryScreenCoords, 0)).x;
                float HitDepth = ZDepthToLinearDepth(PrevC, PreviousHomogeneous.z);
                if(HistoryReversedZDepth > 0) {
                    float3 HistoryNormal = normalize(PreviousNormalTexture.Load(int3(HistoryScreenCoords, 0)).xyz * 2.f - 1.f);
                    float  HistoryDepth = ReversedZDepthToLinearDepth(PrevC, HistoryReversedZDepth);
                    float3 HistoryRadiance = 0.0f.xxx;
                    if (UB.ResetHistory == 0) {
                        HistoryRadiance = PreviousShadedSurfaceRadiance.Load(int3(HistoryScreenCoords, 0)).xyz;
                        HistoryLuminance = dot(HistoryRadiance, float3(0.2126f, 0.7152f, 0.0722f));
                    }
                    bool   bNormalVisible = dot(HistoryNormal, HitMaterial.Normal) > 0.5f;
                    bool   bDepthVisible = abs(HistoryDepth - HitDepth) / max(HitDepth, HistoryDepth) < 5e-2f;
                    bHistoryVisible = bNormalVisible && bDepthVisible && UB.ResetHistory == 0;
                    ResolveDiagnostic = UB.ResetHistory != 0 ? 6.0f
                        : (!bNormalVisible ? 4.0f : (!bDepthVisible ? 5.0f : 1.0f));
                    if(bHistoryVisible) {
                        // The surface radiance has the BRDF premultiplied and needs no further
                        // shading. It is the radiance toward the previous camera: exact for diffuse
                        // surfaces, an approximation (no further bounce) for specular ones.
                        Radiance = HistoryRadiance;
                    } else if (HitMaterial.bCoarseScreenResolve && UB.ResetHistory == 0) {
                        // A coarse RT surface may project onto a closer raster surface with a different
                        // normal. Reuse the same texel when the depth is bounded; distant candidates
                        // still need a compatible normal to limit unrelated-history reuse.
                        float DepthError = abs(HistoryDepth - HitDepth) / max(HitDepth, HistoryDepth);
                        bool bForegroundHistory = HistoryDepth <= HitDepth * 1.1f;
                        bool bCoarseVisible = DepthError < 0.5f && (bForegroundHistory || bNormalVisible);
                        if (bCoarseVisible) {
                            Radiance = HistoryRadiance;
                            ResolveDiagnostic = 9.0f;
                            bHistoryVisible = true;
                        }
                    }
                } else {
                    ResolveDiagnostic = 3.0f;
                }
            } else {
                ResolveDiagnostic = 2.0f;
            }
            bResolved = bHistoryVisible;
        } else {
            // Other hit types have no surface radiance to resolve: stay black
            ResolveDiagnostic = 7.0f;
        }
    } else {
        // The ray reached the sky. The mip is matched to the lobe of the reflecting pixel
        float Roughness = RWReflectionRayLobeBuffer[RayIndex].x;
        Radiance = EvaluateReflectionEnvironmentRadiance(-RayDirection, Roughness);
    }

    if(bResolved) {
        RWReflectionRayRadianceBuffer[RayIndex] = PackUpdateRayRadianceFlag(Radiance, true);
    } else {
        // Queue the hit for direct lighting (world cache / direct lighting passes)
        uint WaveHitCount = WaveActiveCountBits(true);
        uint ShadingPointBase = 0;
        if(WaveIsFirstLane()) {
            InterlockedAdd(RWReflectionHitShadingPointAllocator[0], WaveHitCount, ShadingPointBase);
        }
        ShadingPointBase = WaveReadLaneFirst(ShadingPointBase);
        RWReflectionHitShadingPointListBuffer[ShadingPointBase + WavePrefixCountBits(true)] = RayIndex;
        // Bypass the world cache when the hit is closer than a cache cell (avoid light leaking
        // through cache filtering), the direct lighting pass completes the radiance directly
        bool bBypassCache = RayHitT < HashGrids_GetCellSize(RayOrigin);
        RWReflectionRayRadianceBuffer[RayIndex] = PackUpdateRayRadianceFlag(Radiance, bBypassCache);
    }

    uint2 OriginPixel = UnpackUint2x16(RWReflectionRayOriginPixelBuffer[RayIndex]);
    RWSpecularRayInfoTexture[OriginPixel] = float4(0.0f, 0.0f, ResolveDiagnostic, HistoryLuminance);
}

uint FindClosestScreenProbe (uint2 PixelCoords, int2 Offset = 0) {
    return FindClosestScreenProbeHeader(PixelCoords, Offset, TileScreenProbeHeaderTexture,
        UB.ProbeTileDimensions, UB.ProbeHeaderTileDimension, UB.ProbeHeaderMipLevelCount);
}

// Radiance recorded by a probe along a direction, as seen from a shading point. Each bilinear
// tap reprojects its hit point (probe position + direction * hit distance) onto the shading
// point to correct the parallax between the probe and the shading point. Taps whose reprojected
// direction falls below the shading normal horizon are dropped.
float3 SampleScreenProbeRadiance (
    ScreenProbeHeader Probe, float3 ProbeRenderPosition, float3 ProbeNormal,
    float3 WorldDirection, float3 RenderPosition, float3 Normal
) {
    float3 ProbeTangent, ProbeBitangent;
    GetOrthoVectors(ProbeNormal, ProbeTangent, ProbeBitangent);
    float3 ProbeLocalDirection = float3(
        dot(WorldDirection, ProbeTangent), dot(WorldDirection, ProbeBitangent), dot(WorldDirection, ProbeNormal));
    if(ProbeLocalDirection.z <= 0) return 0; // Outside the hemisphere recorded by the probe
    float2 TexelCoords = UnitVectorToHemiOctahedron01A(ProbeLocalDirection) * TILE_SIZE - 0.5f;
    int2 BaseTexel = int2(floor(TexelCoords));
    float2 Fraction = frac(TexelCoords);
    uint2 AtlasTexelBase = Probe.PixelCoords / TILE_SIZE * TILE_SIZE;
    float4 SumRadianceWeight = 0;
    [unroll] for (int y = 0; y < 2; y++) {
        [unroll] for (int x = 0; x < 2; x++) {
            int2 TexelOffset = int2(x, y);
            uint2 Texel = uint2(clamp(BaseTexel + TexelOffset, 0, TILE_SIZE - 1));
            float4 RadianceDepth = ScreenProbeFilteredRadianceDepthTexture.Load(int3(AtlasTexelBase + Texel, 0));
            float3 TexelLocalDirection = HemiOctahedron01ToUnitVectorA((Texel + 0.5f) / TILE_SIZE);
            float3 TexelWorldDirection = TexelLocalDirection.x * ProbeTangent
                + TexelLocalDirection.y * ProbeBitangent + TexelLocalDirection.z * ProbeNormal;
            float3 ToHit = ProbeRenderPosition + TexelWorldDirection * RadianceDepth.w - RenderPosition;
            float  ToHitLength = length(ToHit);
            float3 ReprojectedDirection = ToHit / max(ToHitLength, 1e-6f);
            float2 BilinearWeight = lerp(1.0f.xx - Fraction, Fraction, float2(TexelOffset));
            float Weight = BilinearWeight.x * BilinearWeight.y * step(0.0f, dot(Normal, ReprojectedDirection));
            SumRadianceWeight += Weight * float4(RadianceDepth.rgb, 1);
        }
    }
    return SumRadianceWeight.xyz / max(SumRadianceWeight.w, 1e-6f);
}

// Integration of the reflection lobe against the radiance recorded by the nearby screen probes.
float3 IntegrateLobeWithScreenProbes (
    uint2 PixelCoords, float3 RenderPosition, float3 Normal, float LinearDepth,
    float3 Tangent, float3 Bitangent, float3 LocalView, float Alpha, float Roughness, float3 F0,
    inout Random rng
) {
    CameraParameters C = GetActiveCamera();
    // Locate the nearby probes (the same search as the diffuse lighting)
    uint4 NearbyProbes;
    NearbyProbes.x = FindClosestScreenProbe(PixelCoords);
    if(IsInvalid(NearbyProbes.x)) return 0; // No probe at all (no diffuse lighting either)
    ScreenProbeHeader MajorHeader = UnpackProbeHeader(NearbyProbes.x);
    int2 PixelProbeOffset = int2(PixelCoords.x < MajorHeader.PixelCoords.x ? -1 : 1, PixelCoords.y < MajorHeader.PixelCoords.y ? -1 : 1);
    NearbyProbes.y = FindClosestScreenProbe(PixelCoords, int2(PixelProbeOffset.x, 0));
    NearbyProbes.z = FindClosestScreenProbe(PixelCoords, int2(0, PixelProbeOffset.y));
    NearbyProbes.w = FindClosestScreenProbe(PixelCoords, PixelProbeOffset);
    if (NearbyProbes.y == NearbyProbes.x) NearbyProbes.y = INVALID_UINT;
    if (NearbyProbes.z == NearbyProbes.y || NearbyProbes.z == NearbyProbes.x) NearbyProbes.z = INVALID_UINT;
    if (NearbyProbes.w == NearbyProbes.z || NearbyProbes.w == NearbyProbes.y || NearbyProbes.w == NearbyProbes.x) NearbyProbes.w = INVALID_UINT;

    float SearchSize = LinearDepth * UB.ProbeReprojectionSearchSize * max(C.FilmPixelWorldSize.x, C.FilmPixelWorldSize.y);
    float4 PlaneWeights = 0;
    float4 NormalWeights = 0;
    float3 ProbePositions[4] = {0.0f.xxx, 0.0f.xxx, 0.0f.xxx, 0.0f.xxx};
    float3 ProbeNormals[4] = {0.0f.xxx, 0.0f.xxx, 0.0f.xxx, 0.0f.xxx};
    [unroll] for (int i = 0; i < 4; i++) {
        ScreenProbeHeader Header = UnpackProbeHeader(NearbyProbes[i]);
        if(Header.bValid) {
            float2 ProbeUV = (Header.PixelCoords + 0.5f) * C.InvFilmDimensions;
            float ProbeReversedZDepth = G_Depth.Load(int3(Header.PixelCoords, 0)).x;
            float ProbeLinearDepth = ReversedZDepthToLinearDepth(C, ProbeReversedZDepth);
            float3 ProbePosition = G_RenderPosition.Load(int3(Header.PixelCoords, 0)).xyz;
            float3 ProbeNormal = normalize(G_Normal.Load(int3(Header.PixelCoords, 0)).xyz * 2 - 1);
            ProbePositions[i] = ProbePosition;
            ProbeNormals[i] = ProbeNormal;
            // A probe on another plane stores radiance for another region: prevent it from
            // leaking radiance into occluded geometry behind it
            float PlaneDistance = abs(dot(ProbePosition - RenderPosition, Normal));
            float RelativeDepthDifference = abs(ProbeLinearDepth - LinearDepth) / max(ProbeLinearDepth, LinearDepth);
            float NormalWeight = pow(saturate(dot(Normal, ProbeNormal)), 8);
            PlaneWeights[i] = (PlaneDistance <= SearchSize) ? exp(-2000 * RelativeDepthDifference * RelativeDepthDifference) * NormalWeight : 0;
            NormalWeights[i] = NormalWeight;
        }
    }
    // Relax the plane constraint (but keep normal compatibility) when no probe passed it
    float4 Weights = dot(PlaneWeights, 1.f.xxxx) > 1e-8f ? PlaneWeights : NormalWeights;
    Weights /= max(dot(Weights, 1.f.xxxx), 1e-8f);

    float3 SumRadiance = 0;
    [unroll] for (int SampleIndex = 0; SampleIndex < PROBE_SAMPLE_COUNT; SampleIndex++) {
        float3 SampleWeight;
        float3 LocalLight = SampleReflectionLobe(Alpha, LocalView, rng.rand2(), F0, SampleWeight);
        if(all(SampleWeight == 0)) continue; // No energy in this direction
        float3 WorldDirection = LocalLight.x * Tangent + LocalLight.y * Bitangent + LocalLight.z * Normal;
        // One probe per sample, selected proportionally to its weight. Neighboring probes
        // record similar radiance, so the selection noise is removed by the denoiser.
        float ProbeSelection = rng.rand();
        float CumulativeWeight = 0;
        float3 SampleRadiance = 0;
        [unroll] for (int i = 0; i < 4; i++) {
            if(!IsValid(NearbyProbes[i])) continue;
            CumulativeWeight += Weights[i];
            if(ProbeSelection <= CumulativeWeight) {
                SampleRadiance = SampleScreenProbeRadiance(UnpackProbeHeader(NearbyProbes[i]),
                    ProbePositions[i], ProbeNormals[i], WorldDirection, RenderPosition, Normal);
                break;
            }
        }
        SumRadiance += SampleWeight * SampleRadiance;
    }
    return SumRadiance / PROBE_SAMPLE_COUNT;
}

// Combine the reflection terms of each pixel into the result textures.
[numthreads(TILE_SIZE, TILE_SIZE, 1)]
void ComposeSpecularIndirect (uint2 DispatchID : SV_DispatchThreadID)
{
    CameraParameters C = GetActiveCamera();
    if (any(DispatchID >= C.FilmDimensions)) return;

    float ReversedZDepth = G_Depth.Load(uint3(DispatchID, 0)).x;
    float2 MetallicRoughness = G_MetallicRoughness.Load(uint3(DispatchID, 0)).xy;
    float TraceWeight = GetReflectionTraceWeight(MetallicRoughness.y);

    float3 Radiance = 0;
    float HitDistance = 0;
    if (ReversedZDepth != 0) {
        // Traced term
        uint RayIndex = RWReflectionRayIndexTexture[DispatchID];
        if(IsValid(RayIndex)) {
            float3 SampleWeight = RWReflectionRayWeightBuffer[RayIndex];
            float2 Lobe = RWReflectionRayLobeBuffer[RayIndex];
            bool bBypass;
            float3 HitRadiance = UnpackUpdateRayRadianceFlag(RWReflectionRayRadianceBuffer[RayIndex], bBypass);
            bool bHit;
            HitDistance = UnpackRayToTraceState(RWReflectionRayStateBuffer[RayIndex], bHit);
            Radiance = TraceWeight * HitRadiance * SampleWeight;
            TraceWeight = Lobe.y;
        }
        // Screen probe term
        if(TraceWeight < 1.0f) {
            float3 RenderPosition = G_RenderPosition.Load(uint3(DispatchID, 0)).xyz;
            float3 GeometryNormal = UnpackGeometryNormal(G_GeometryNormal.Load(uint3(DispatchID, 0)).x);
            float3 ViewDirection = normalize(C.RenderPosition - RenderPosition);
            float3 Normal = GetSpecularNormal(normalize(G_Normal.Load(uint3(DispatchID, 0)).xyz * 2 - 1), GeometryNormal, ViewDirection);
            float3 Tangent, Bitangent;
            GetOrthoVectors(Normal, Tangent, Bitangent);
            float3 LocalView = GetLocalView(Normal, Tangent, Bitangent, ViewDirection);
            float Alpha = GetSpecularAlpha(MetallicRoughness.y);
            float3 F0 = lerp(0.04f.xxx, G_Albedo.Load(uint3(DispatchID, 0)).rgb, MetallicRoughness.x);
            Random rng = MakeRandom(DispatchID.x + DispatchID.y * 8192u + 0x51edu, UB.FrameIndex);
            float LinearDepth = ReversedZDepthToLinearDepth(C, ReversedZDepth);
            float3 ProbeRadiance = IntegrateLobeWithScreenProbes(DispatchID, RenderPosition, Normal, LinearDepth,
                Tangent, Bitangent, LocalView, Alpha, MetallicRoughness.y, F0, rng);
            Radiance += (1.0f - TraceWeight) * ProbeRadiance;
        }
    }
    // The roughness of empty pixels is meaningless: they have no traced part
    float OutTraceWeight = (ReversedZDepth != 0) ? TraceWeight : 0;
    RWSpecularRadianceTexture[DispatchID] = float4(clamp(Radiance, 0.0f.xxx, UB.RadianceClamp.xxx), OutTraceWeight);
    RWSpecularRayInfoTexture[DispatchID] = float4(min(HitDistance, FP16_MAX), OutTraceWeight, 0, 0);
}

// Resolves the mirror reflection without applying Fresnel. Liquid shading
// combines this radiance with transmission after the denoiser.
[numthreads(TILE_SIZE, TILE_SIZE, 1)]
void ComposeLiquidReflection (uint2 DispatchID : SV_DispatchThreadID)
{
    CameraParameters C = GetActiveCamera();
    if (any(DispatchID >= C.FilmDimensions)) return;

    float3 Radiance = 0.0f.xxx;
    float HitDistance = 0.0f;
    float TraceWeight = 0.0f;
    float2 ResolveDiagnostics = 0.0f.xx;
    if (LiquidLayer.Load(uint3(DispatchID, 0)).a > 0.0f) {
        uint RayIndex = RWReflectionRayIndexTexture[DispatchID];
        if (IsValid(RayIndex)) {
            float4 PreviousRayInfo = RWSpecularRayInfoTexture[DispatchID];
            ResolveDiagnostics = float2(PreviousRayInfo.z, PreviousRayInfo.w);
            bool bBypass;
            float3 HitRadiance = UnpackUpdateRayRadianceFlag(RWReflectionRayRadianceBuffer[RayIndex], bBypass);
            float3 SampleWeight = RWReflectionRayWeightBuffer[RayIndex];
            bool bHit;
            HitDistance = UnpackRayToTraceState(RWReflectionRayStateBuffer[RayIndex], bHit);
            float3 RayDirection = RWReflectionRayDirectionBuffer[RayIndex];
            if (bHit && RayDirection.y > 0.0f && UB.EnableAerialPerspective != 0) {
                float2 DirectionUV = EncodeLiquidReflectionAerialDirection(RayDirection);
                float DistanceW = EncodeAerialPerspectiveDistance(HitDistance);
                float3 InScattering = LiquidReflectionAerialPerspectiveLUT.SampleLevel(
                    LinearEdgeSampler, float3(DirectionUV, DistanceW), 0.0f).rgb;
                float3 AerialTransmittance = LiquidReflectionAerialPerspectiveTransmittanceLUT.SampleLevel(
                    LinearEdgeSampler, float3(DirectionUV, DistanceW), 0.0f).rgb;
                HitRadiance = HitRadiance * AerialTransmittance + InScattering;
            }
            Radiance = HitRadiance * SampleWeight;
            TraceWeight = 1.0f;
            if (ResolveDiagnostics.x >= 2.0f && ResolveDiagnostics.x <= 6.0f) {
                ResolveDiagnostics.x += bBypass ? 20.0f : 40.0f;
            }
        }
    }
    RWSpecularRadianceTexture[DispatchID] = float4(clamp(Radiance, 0.0f.xxx, UB.RadianceClamp.xxx), TraceWeight);
    RWSpecularRayInfoTexture[DispatchID] = float4(min(HitDistance, FP16_MAX), TraceWeight, ResolveDiagnostics);
}
