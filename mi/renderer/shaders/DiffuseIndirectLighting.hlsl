#include "shared/SharedDebug.hlsl"
#include "headers/Conventions.hlsl"
#include "headers/Camera.hlsl"
#include "headers/GeometryBuffers.hlsl"
#include "headers/Packing.hlsl"
#include "headers/Random.hlsl"
#include "headers/OctahedronMapping.hlsl"
#include "headers/RadiometryAndColorSpace.hlsl"
#include "headers/Sampling.hlsl"
#include "headers/SphericalHarmonics.hlsl"
#include "headers/HybridTracing.hlsl"
#include "headers/RayTracingHelpers.hlsl"
#include "headers/MaterialEvaluation.hlsl"
#include "headers/CommonIndirectLighting.hlsl"
#include "headers/ScreenProbeAtlas.hlsl"
#include "resources/HashGridCacheResources.hlsl"
#include "resources/CommonSamplerResources.hlsl"
#include "resources/LightGridSampling.hlsl"
#include "shared/SharedSunShadow.hlsl"

// Positions in this file are in the render space of the current frame: relative to
// View.SnapPosition, which keeps their precision far from the world origin. The camera of the
// previous frame (PreviousCamera) is given in the same space. The lights and the light grid are
// world data and are addressed with world positions. The world cache keys its entries by world
// tiles, assembled from the render positions (HashGridCacheResources.hlsl).

// Foreground screen probes
Texture2D<float4> PreviousScreenProbeRadianceDepthTexture;
[[vk::image_format("rgba16f")]]
RWTexture2D<float4> RWScreenProbeRadianceDepthTexture;
[[vk::image_format("rgba16f")]]
RWTexture2D<float4> RWScreenProbeVerticalFilteredRadianceDepthTexture;
[[vk::image_format("rgba16f")]]
RWTexture2D<float4> RWScreenProbeFilteredRadianceDepthTexture; // A standalone spatial filter pass is applied before final shading.

// SH projection of foreground probes
[[vk::image_format("rgba16f")]]
RWTexture2D<float4> RWScreenProbeIrradianceTexture; // UB.TileDimensions
[[vk::image_format("rgba16f")]]
RWTexture2D<float4> RWScreenProbeSHCoefficientsRTexture; // Doubled width ( to store 4 + 4 floats )
[[vk::image_format("rgba16f")]]
RWTexture2D<float4> RWScreenProbeSHCoefficientsGTexture;
[[vk::image_format("rgba16f")]]
RWTexture2D<float4> RWScreenProbeSHCoefficientsBTexture;

// Used for screen space radiance reuse (for probe update rays)
// This radiance has albedo premultiplied, which is different from ordinary
Texture2D<float4> PreviousShadedDiffuseRadianceWithoutEmission;

// Probe cache indexing and updating datastructures
RWStructuredBuffer<uint> RWTileScreenProbeCacheIndexListBuffer;
RWStructuredBuffer<uint> RWTileScreenProbeCacheIndexListLengthsBuffer;
RWStructuredBuffer<uint> RWTileScreenProbeCacheIndexListOffsetsBuffer;
RWStructuredBuffer<uint> RWTileScreenProbeCacheIndexListAllocator; // Used to allocate RWTileScreenProbeCacheIndexListBuffer entries to tiles

// Temporary buffers serving the reprojection of probe cache and rebuilding of the tile index list of cached probes.
RWStructuredBuffer<uint4> RWScreenProbeCacheIndexReprojectionEntryBuffer;
RWStructuredBuffer<uint> RWScreenProbeCacheIndexReprojectionCount;

// A temporary buffer of reconstructed radiance (when sampling update rays) for newly spawned probes. Used for temporal blending.
[[vk::image_format("rgba16f")]]
RWTexture2D<float4> RWScreenProbeReconstructedRadianceDepthTexture;

// Buffers holding the cache entries to update & evict upon probe spawning.
// Indexed with SpawnListIndex
RWStructuredBuffer<uint2> RWScreenProbeSpawnCacheMatchesBuffer;
RWStructuredBuffer<uint> RWScreenProbeCacheMRUQueueBuffer; // A MRU queue of cache entry indices.
RWStructuredBuffer<uint> RWScreenProbeCacheUpdatedMRUQueueBuffer;
RWStructuredBuffer<uint> RWScreenProbeCacheToMRUQueueIndexBuffer; // Inverse of RWScreenProbeCacheMRUQueueBuffer (cache index -> queue index)
RWStructuredBuffer<uint> RWScreenProbeCacheMRUFlagBuffer; // Mark 1 if the i-th queue element is used this frame. Also used as CAS flags for remove overlapping cache writes.
RWStructuredBuffer<uint> RWScreenProbeCacheMRUFlagPrefixSumBuffer; // Prefix sum of the above buffer
RWStructuredBuffer<uint> RWScreenProbeCacheMRUQueueEntryAllocator; // Allocate new entries (overwriting the tail elements of the MRU queue)

// Probe cache (Backup for screen probes. Evicted probes will be stored here)
RWStructuredBuffer<uint4> RWScreenProbeCacheDataBuffer; // Cached data (render position + normal)
struct CacheEntryData {
    bool bAlive;
    // In the render space of the frame that wrote the entry. ReprojectCachedProbes moves it in a
    // frame that changes the origin of the render space.
    float3 RenderPosition;
    float3 Normal;
};

CacheEntryData UnpackCacheEntry (uint4 Data) {
    CacheEntryData Entry;
    Entry.bAlive = Data.w != 0;
    Entry.RenderPosition = asfloat(Data.xyz);
    Entry.Normal = UnpackNormal(Data.w);
    return Entry;
}

uint4 PackCacheEntry (CacheEntryData Entry) {
    uint4 Data;
    Data.xyz = asuint(Entry.RenderPosition);
    Data.w = Entry.bAlive ? PackNormal(Entry.Normal) : 0;
    return Data;
}

[[vk::image_format("rgba16f")]]
RWTexture2D<float4> RWScreenProbeCacheRadianceDepthTexture; // Cached radiance & depth

// A mipmapped texture (of resolution TileDimensions) of the probe headers in each tile
// Higher mip levels store arbitary valid probe headers in lower mips
Texture2D<uint> PreviousTileScreenProbeHeaderTexture;
// Mip 0 of the header index texture in the current frame
RWTexture2D<uint> RWTileScreenProbeHeaderTexture;
// Mipmapped version of the header index texture in the current frame
Texture2D<uint> TileScreenProbeHeaderTexture;

// The list of reprojection occlusion tiles
RWStructuredBuffer<uint> RWReprojectionFailTileCount;
RWStructuredBuffer<uint> RWReprojectionFailTileListBuffer; // uint16x2 packed tile index

// The list of new probes to spawn in this frame
RWStructuredBuffer<uint> RWScreenProbeSpawnCount;
// Packed probe headers to be spawned
RWStructuredBuffer<uint> RWScreenProbeSpawnListBuffer;

// Spawned rays
RWStructuredBuffer<uint>   RWScreenProbeUpdateRayOffsetsBuffer;
RWStructuredBuffer<uint>   RWScreenProbeUpdateRayCountsBuffer;
RWStructuredBuffer<float3> RWScreenProbeUpdateRayDirectionBuffer;
RWStructuredBuffer<uint>   RWScreenProbeUpdateRayStateBuffer;
RWStructuredBuffer<uint>   RWScreenProbeUpdateRayOriginScreenCoordsBuffer;
RWStructuredBuffer<float3> RWScreenProbeUpdateRayOriginBuffer; // In the render space
RWStructuredBuffer<uint>   RWScreenProbeUpdateRayAllocator; // Number of all rays to be traced

// Ray trace results
RWStructuredBuffer<uint2> RWScreenProbeUpdateRayResultBuffer; // Packed CachedHitMaterial
RWStructuredBuffer<uint2> RWScreenProbeUpdateRayRadianceBuffer; // Fp16x4 packed radiance + flag
RWStructuredBuffer<float> RWScreenProbeUpdateRayInvPdfBuffer;
RWStructuredBuffer<uint>  RWScreenProbeUpdateRayHitResolveBucketAndCellOffsetBuffer;

// Shading counters for update rays
RWStructuredBuffer<uint>  RWScreenProbeUpdateRayHitShadingPointAllocator;
RWStructuredBuffer<uint>  RWScreenProbeUpdateRayHitShadingPointListBuffer; // Shading point -> update ray index

// One indirect ray per first-hit shading point.
RWStructuredBuffer<float3> RWIndirectUpdateRayOriginBuffer;
RWStructuredBuffer<float3> RWIndirectUpdateRayDirectionBuffer;
RWStructuredBuffer<uint>   RWIndirectUpdateRayStateBuffer;
RWStructuredBuffer<uint2>  RWIndirectUpdateRayResultBuffer;
RWStructuredBuffer<uint2>  RWIndirectUpdateRayRadianceBuffer;

// Transmittance ray traces
RWStructuredBuffer<uint>   RWShadePointTransmittanceRayAllocator;
RWStructuredBuffer<float3> RWShadePointTransmittanceRayDirectionBuffer;
RWStructuredBuffer<float3> RWShadePointTransmittanceRayOriginBuffer; // In the render space
RWStructuredBuffer<uint>   RWShadePointTransmittanceRayStateBuffer;
RWStructuredBuffer<float>  RWShadePointTransmittanceRayTMaxBuffer;
RWStructuredBuffer<uint>   RWShadePointTransmittanceRaySampledLightIndexBuffer;
StructuredBuffer<float>    ShadePointTransmittanceRayTransmittanceBuffer;

RWStructuredBuffer<uint2>  RWShadePointTransmittanceRayContributionBuffer;
RWStructuredBuffer<uint>   RWShadePointToTransmittanceRayIndexBuffer;
// The sun of each hit shading point, through the shadow maps (FP16x4). It does not depend on the
// light ray of the hit. Written by SampleLightRaysForUpdateRayHits, zero when the sun is a
// candidate of the light sampling.
RWStructuredBuffer<uint2>  RWShadePointSunRadianceBuffer;

// The sun at the hits through the shadow maps, the path of the surface sun lighting
// (SunShadowLighting.hlsl). The clipmap is queried in the render space, like the surface path.
// The uniform buffer, the depth array, the levels and the counters are bound when
// UB.SunThroughShadowMaps is set.
ConstantBuffer<SunShadowLightingShaderParameters> SunShadow_UB;
Texture2DArray<float> SunShadowDepthArray;
StructuredBuffer<SunShadowLevelShaderParameters> SunShadowLevels;
// The counters of the light marches of the hits, in the layout of the surface sun lighting.
// No march debug is written: the ray of the surface pass is the only one that records it.
RWStructuredBuffer<uint> RWSunShadowStats;

// For debugging
RWStructuredBuffer<uint> RWDebugTracedRaysCount;
RWStructuredBuffer<float3> RWDebugTracedRayOrigins;
RWStructuredBuffer<float3> RWDebugTracedRayDirections;
RWStructuredBuffer<uint> RWDebugTracedRayStates;

Texture2D<float> G_Depth;
Texture2D<float3> G_Normal;
Texture2D<uint> G_GeometryNormal;
Texture2D<float4> G_RenderPosition;

Texture2D<float> PreviousDepthTexture;
Texture2D<float3> PreviousNormalTexture;

// Final result
[[vk::image_format("rgba16f")]]
RWTexture2D<float4> RWDiffuseIndirectLightingTexture;

struct DiffuseIndirectLightingUB {
    uint  MaxNumUpdateRays; // Must be a multiple of WAVE_SIZE
    uint  HeaderTileDimension;
    uint2 TileDimensions;

    float2 InvTileDimensions;
    uint  TileCount;
    uint  ResetCache;

    float ProbeReprojectionSearchSize;
    uint  MaxProbesToSpawnPerFrame;
    float2 InvProbeAtlasDimensions;
    
    uint FrameIndex;
    uint ProbeUpdateRaysNoImportanceSampling;
    uint ProbeHeaderIndexMipLevelCount;
    uint ProbeUpdateRaySampleSeed;

    uint ProbeUpdateRaysNoAdaptiveAllocation;
    uint ProbeSpawnSubTileJitterSeed;
    uint TileProbeSpawnSeed;
    uint EnableSpatialProbeFiltering;

    uint NoEnvironmentLight; // For debugging
    float GRF_EmitterIntensityScale;
    uint2 DebugProbeTile; // was Padding

    uint DebugProbeTileEnabled;
    // The sun of the hits goes through the shadow maps and is not a candidate of their light
    // sampling (the path of the surface sun lighting)
    uint SunThroughShadowMaps;
    // The light march of the hits through the clipmap (SunShadow_LightMarchVisibility): samples
    // per march, step in texels of the level, step growth with the distance travelled
    uint SunMarchSteps;
    float SunMarchStepTexels;
    float SunMarchStepGrowth;
    // Shutdown bounce 2+ radiance for world radiance cache
    uint NoSecondaryRadianceForWorldRadianceCache;
};

ConstantBuffer<DiffuseIndirectLightingUB> UB;

uint2 UnpackProbeIndex (uint ProbeIndex) {
    return uint2(ProbeIndex / UB.TileDimensions.x, ProbeIndex % UB.TileDimensions.x);
}

uint GetProbeCacheEntryIndex (uint ProbeIndex1) {
    return ProbeIndex1 - UB.TileCount;
}

// The probe header layout and the probe search are shared with the specular lighting
// (see ScreenProbeAtlas.hlsl).
uint FindClosestScreenProbe(uint2 PixelCoords, int2 Offset = 0)
{
    return FindClosestScreenProbeHeader(PixelCoords, Offset, TileScreenProbeHeaderTexture,
        UB.TileDimensions, UB.HeaderTileDimension, UB.ProbeHeaderIndexMipLevelCount);
}

[numthreads(1, 1, 1)]
void ClearCounters () {
    RWScreenProbeCacheIndexReprojectionCount[0] = 0;
    RWScreenProbeCacheMRUQueueEntryAllocator[0] = 0;
    RWReprojectionFailTileCount[0] = 0;
    RWScreenProbeSpawnCount[0] = 0;
    RWScreenProbeUpdateRayAllocator[0] = 0;
    RWTileScreenProbeCacheIndexListAllocator[0] = 0;
    RWScreenProbeUpdateRayHitShadingPointAllocator[0] = 0;
    RWShadePointTransmittanceRayAllocator[0] = 0;
}

[numthreads(WAVE_SIZE, 1, 1)]
void ClearTileScreenProbeCacheIndexListLengths (uint DispatchID : SV_DispatchThreadID) {
    if(DispatchID >= UB.TileCount) return ;
    RWTileScreenProbeCacheIndexListLengthsBuffer[DispatchID] = 0;
}

[numthreads(WAVE_SIZE, 1, 1)]
void InitializeScreenProbeCache (uint DispatchID : SV_DispatchThreadID) {
    uint QueueIndex = DispatchID;
    if(QueueIndex >= UB.TileCount) return ;
    // Initialize MRU queue
    RWScreenProbeCacheMRUQueueBuffer[QueueIndex] = QueueIndex;
    // Reset flags to no updates
    RWScreenProbeCacheMRUFlagBuffer[QueueIndex] = 0;
    // Empty cache
    uint CacheEntryIndex = QueueIndex; // For clearing, CacheEntryIndex == QueueIndex
    CacheEntryData NoData = (CacheEntryData)0;
    NoData.bAlive = false;
    RWScreenProbeCacheDataBuffer[CacheEntryIndex] = PackCacheEntry(NoData);
}

uint2 GetProbeSpawnSubTileJitter (uint2 ProbeIndex) {
    uint ProbeRank = ProbeIndex.x + ProbeIndex.y * UB.TileDimensions.x;
    // Walk the Halton sequence with a per-cycle shuffled order instead of a fixed
    // linear stride. The previous linear walk (Phase + OddPattern * Seed) had a
    // fixed period (the seed advances once per frame but tiles respawn every other
    // frame, so the effective stride 2*Pattern only visits 32 of the 64 texels and
    // repeats every 64 frames). On tiles covering heterogeneous geometry the probe
    // luminance thus became a coherent periodic signal with power concentrated at
    // ~16-32 frame harmonics — right in the most flicker-sensitive few-Hz band.
    // Here every 64-respawn cycle still enumerates all 64 texels exactly once
    // (stratified coverage, no clustering), but the visiting order is reshuffled
    // per (tile, cycle) with an affine 6-bit permutation, which decorrelates the
    // cycles and spreads the residual variance into broadband noise.
    uint RespawnCounter = UB.ProbeSpawnSubTileJitterSeed >> 1; // advances once per respawn
    uint CycleIndex   = RespawnCounter / TILE_TEXEL_COUNT;
    uint IndexInCycle = RespawnCounter % TILE_TEXEL_COUNT;
    uint Hash = pcgHash(ProbeRank ^ pcgHash(CycleIndex));
    uint MulOdd = Hash | 1u;                            // odd multiplier -> bijection mod 64
    uint XorMask = (Hash >> 8) % TILE_TEXEL_COUNT;      // xor -> bijection on the 6-bit domain
    uint SequenceIndex = ((IndexInCycle * MulOdd) ^ XorMask) % TILE_TEXEL_COUNT;
    return min(CalculateHaltonSequence(SequenceIndex) * TILE_SIZE, TILE_SIZE - 1.0f);
}

bool ShouldSpawnProbe (uint2 TileIndex) {
    // Interleaved spawning
    return ((TileIndex.x + TileIndex.y) % 2) == UB.TileProbeSpawnSeed % 2;
}

groupshared uint SharedScreenProbeMinScore;
groupshared uint SharedReprojectedRadiance[TILE_SIZE * TILE_SIZE * 4];
groupshared uint SharedReprojectedSampleCounts[TILE_SIZE * TILE_SIZE];

// Reproject on-screen probes in the previous frame to the current frame
[numthreads(WAVE_SIZE, 1, 1)]
void ReprojectScreenProbes (uint2 GroupID : SV_GroupID, uint LocalID : SV_GroupThreadID) {
    uint2 TileIndex = GroupID.xy;
    CameraParameters C = GetActiveCamera();
    CameraParameters PrevC = GetPreviousCamera();

    // TODO use motion vectors for better reprojection

    // Clear the reprojected radiance
    for(uint WaveBaseIndex = 0; WaveBaseIndex < TILE_TEXEL_COUNT; WaveBaseIndex += WAVE_SIZE) {
        uint TexelIndex = WaveBaseIndex + LocalID;
        SharedReprojectedRadiance[TexelIndex * 4 + 0] = 0;
        SharedReprojectedRadiance[TexelIndex * 4 + 1] = 0;
        SharedReprojectedRadiance[TexelIndex * 4 + 2] = 0;
        SharedReprojectedRadiance[TexelIndex * 4 + 3] = 0;
        SharedReprojectedSampleCounts[TexelIndex] = 0;
    }

    if(WaveIsFirstLane()) SharedScreenProbeMinScore = 0xFFFFFFFFu;

    GroupMemoryBarrierWithGroupSync();
    
    for(uint WaveBaseIndex = 0; WaveBaseIndex < TILE_TEXEL_COUNT; WaveBaseIndex += WAVE_SIZE) {
        uint TexelIndex = WaveBaseIndex + LocalID;
        uint2 PixelCoords = TileIndex * TILE_SIZE + uint2(TexelIndex % TILE_SIZE, TexelIndex / TILE_SIZE);
        float2 UV = ScreenCoordsToUV(C, PixelCoords);
        float ReversedZDepth = G_Depth.SampleLevel(PointEdgeSampler, UV, 0);
        float3 Normal = normalize(G_Normal.SampleLevel(PointEdgeSampler, UV, 0).rgb * 2 - 1);
        bool bValidPixel = ReversedZDepth > 0;
        float LinearDepth = ReversedZDepthToLinearDepth(C, ReversedZDepth);
        float ZDepth = 1 - ReversedZDepth;
        float3 NDC = float3(UVToNDC2(UV), ZDepth);
        float3 RenderPosition = G_RenderPosition.Load(uint3(PixelCoords, 0)).xyz;

        float SearchSize = LinearDepth * UB.ProbeReprojectionSearchSize 
            * max(C.FilmPixelWorldSize.x, C.FilmPixelWorldSize.y);
        
        uint PreviousProbeHeaderPacked = 0xFFFFFFFFu;
        if(bValidPixel) {
            float3 PreviousNDC = ReprojectToPreviousNDCFromNDC(C, NDC);
            float2 PreviousUV = NDC2ToUV(PreviousNDC.xy); 
            if(all(PreviousUV >= 0) && all(PreviousUV < 1) && UB.ResetCache == 0) {
                uint2 PreviousTile = floor(PreviousUV * UB.TileDimensions);
                PreviousProbeHeaderPacked = PreviousTileScreenProbeHeaderTexture.Load(int3(PreviousTile, 0));
                ScreenProbeHeader PreviousProbe = UnpackProbeHeader(PreviousProbeHeaderPacked);
                // Search the previous tiles for a valid probe with the best score.
                if(PreviousProbe.bValid) {
                    float2 PreviousPixelCoords = PreviousProbe.PixelCoords;
                    float2 PreviousUV = ScreenCoordsToUV(PrevC, PreviousPixelCoords);
                    float PreviousReversedZDepth = PreviousDepthTexture.SampleLevel(PointEdgeSampler, PreviousUV, 0);
                    float3 PreviousProbeRenderPosition = RecoverRenderPositionNDC2(
                        PrevC, UVToNDC2(PreviousUV), 
                        ReversedZDepthToLinearDepth(PrevC, PreviousReversedZDepth)
                    );
                    float3 PreviousProbeWorldNormal = normalize(PreviousNormalTexture.SampleLevel(PointEdgeSampler, PreviousUV, 0).rgb * 2 - 1);

                    if(abs(dot(PreviousProbeRenderPosition - RenderPosition, Normal)) <= SearchSize && dot(PreviousProbeWorldNormal, Normal) > 0.95f) {
                        uint ProbeScore = (f32tof16(distance(PreviousProbeRenderPosition, RenderPosition) / SearchSize) << 16) | TexelIndex;
                        InterlockedMin(SharedScreenProbeMinScore, ProbeScore);
                    }
                }
            }
        }
    }

    GroupMemoryBarrierWithGroupSync();

    uint SelectedSrcProbeThread = SharedScreenProbeMinScore & 0xFFFFu;
    uint2 SelectedPixelCoords = uint2(SelectedSrcProbeThread % TILE_SIZE, SelectedSrcProbeThread / TILE_SIZE) + TileIndex * TILE_SIZE;
    
    if (SelectedSrcProbeThread != 0xFFFFu)
    {
        float SelectedPixelReversedZDepth = G_Depth.Load(int3(SelectedPixelCoords, 0)).x;
        float2 SelectedPixelUV = ScreenCoordsToUV(C, SelectedPixelCoords);
        float3 SelectedPixelRenderPosition = G_RenderPosition.Load(uint3(SelectedPixelCoords, 0)).xyz;
        float3 SelectedPixelWorldNormal = normalize(G_Normal.SampleLevel(PointEdgeSampler, SelectedPixelUV, 0).rgb * 2 - 1);
        // Recovering the results from the selected pixel. No need for boundary checks as we've found it's a valid probe 
        // in the previous step.
        uint PreviousProbeHeaderPacked = 0xFFFFFFFFu;
        {
            float3 SelectedPixelNDC = float3(UVToNDC2(SelectedPixelUV), 1 - SelectedPixelReversedZDepth);
            float3 PreviousNDC = ReprojectToPreviousNDCFromNDC(C, SelectedPixelNDC);
            float2 PreviousUV = NDC2ToUV(PreviousNDC.xy);
            uint2 PreviousTile = floor(PreviousUV * UB.TileDimensions);
            PreviousProbeHeaderPacked = PreviousTileScreenProbeHeaderTexture.Load(int3(PreviousTile, 0));
        }
        ScreenProbeHeader PrevProbeHeader = UnpackProbeHeader(PreviousProbeHeaderPacked);

        float2 PrevProbeUV = ScreenCoordsToUV(PrevC, PrevProbeHeader.PixelCoords);
        float3 PrevProbeNormal = normalize(PreviousNormalTexture.SampleLevel(PointEdgeSampler, PrevProbeUV, 0).rgb * 2 - 1);
        float PrevProbeLinearDepth = ReversedZDepthToLinearDepth(PrevC, PreviousDepthTexture.Load(int3(PrevProbeHeader.PixelCoords, 0)).x);
        float3 PrevProbeRenderPosition = RecoverRenderPositionPixelCoords(PrevC, PrevProbeHeader.PixelCoords, PrevProbeLinearDepth);
        uint2 PrevProbeTile = PrevProbeHeader.PixelCoords / TILE_SIZE;

        float3 PrevProbeTangent, PrevProbeBitangent;
        GetOrthoVectors(PrevProbeNormal, PrevProbeTangent, PrevProbeBitangent);
        float3 CurrProbeTangent, CurrProbeBitangent;
        GetOrthoVectors(SelectedPixelWorldNormal, CurrProbeTangent, CurrProbeBitangent);
        for(uint BaseTexelIndex = 0; BaseTexelIndex < TILE_TEXEL_COUNT; BaseTexelIndex += WAVE_SIZE) {
            uint TileTexelIndex1 = BaseTexelIndex + LocalID;
            uint2 TileTexelOffset = uint2(TileTexelIndex1 % TILE_SIZE, TileTexelIndex1 / TILE_SIZE);
            // Start reprojection
            float2 HistoryRadianceUV    = (PrevProbeTile * TILE_SIZE + TileTexelOffset + 0.5f) * UB.InvProbeAtlasDimensions;
            float4 HistoryRadianceDepth = PreviousScreenProbeRadianceDepthTexture.SampleLevel(PointEdgeSampler, HistoryRadianceUV, 0);
            float3 HistoryRadianceLocalDirection = HemiOctahedron01ToUnitVectorA((TileTexelOffset + 0.5f) / TILE_SIZE);

            float3 HistoryRadianceWorldDirection = 
                PrevProbeTangent * HistoryRadianceLocalDirection.x 
                + PrevProbeBitangent * HistoryRadianceLocalDirection.y
                + PrevProbeNormal * HistoryRadianceLocalDirection.z;

            float3 HistoryHitPoint = PrevProbeRenderPosition + HistoryRadianceWorldDirection * HistoryRadianceDepth.w;
            float3 ReprojectedWorldDirection = HistoryHitPoint - SelectedPixelRenderPosition;
            float  ReprojectedDepth = length(ReprojectedWorldDirection);

            ReprojectedWorldDirection /= max(ReprojectedDepth, 1e-5f);

            if (dot(SelectedPixelWorldNormal, ReprojectedWorldDirection) > 0.0f)
            {
                float3 ReprojectedLocalDirection = 
                    float3(dot(ReprojectedWorldDirection, CurrProbeTangent), 
                        dot(ReprojectedWorldDirection, CurrProbeBitangent), 
                        dot(ReprojectedWorldDirection, SelectedPixelWorldNormal));
                float2 ReprojectedProbeUV = UnitVectorToHemiOctahedron01A(ReprojectedLocalDirection);
                uint2 ReprojectedProbePixelCoords = uint2(ReprojectedProbeUV * TILE_SIZE);
                uint ReprojectedProbeTexelIndex = ReprojectedProbePixelCoords.x + ReprojectedProbePixelCoords.y * TILE_SIZE;
                
                uint4  QuantilizedRadiance   = QuantilizeRadiance(float4(HistoryRadianceDepth.xyz, ReprojectedDepth));

                InterlockedAdd(SharedReprojectedRadiance[(ReprojectedProbeTexelIndex * 4) + 0], QuantilizedRadiance.x);
                InterlockedAdd(SharedReprojectedRadiance[(ReprojectedProbeTexelIndex * 4) + 1], QuantilizedRadiance.y);
                InterlockedAdd(SharedReprojectedRadiance[(ReprojectedProbeTexelIndex * 4) + 2], QuantilizedRadiance.z);
                InterlockedAdd(SharedReprojectedRadiance[(ReprojectedProbeTexelIndex * 4) + 3], QuantilizedRadiance.w);
                InterlockedAdd(SharedReprojectedSampleCounts[ReprojectedProbeTexelIndex], 1);
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Calculate the radiance backup value to be used for unvisited cells
    float4 SumBackupRadiance = 0;
    for(uint BaseTexelIndex = 0; BaseTexelIndex < TILE_TEXEL_COUNT; BaseTexelIndex += WAVE_SIZE) {
        uint TexelIndex = BaseTexelIndex + LocalID;
        float4 Radiance = float4(RecoverRadiance(uint3(SharedReprojectedRadiance[(TexelIndex * 4) + 0],
                                              SharedReprojectedRadiance[(TexelIndex * 4) + 1],
                                              SharedReprojectedRadiance[(TexelIndex * 4) + 2])),
                                              SharedReprojectedSampleCounts[TexelIndex]);
        SumBackupRadiance += Radiance;
    }
    SumBackupRadiance = WaveActiveSum(SumBackupRadiance);

    // 1000 is the magic hit distance for the backup radiance
    float4 BackupRadianceDepth = float4(SumBackupRadiance.xyz / max(SumBackupRadiance.w, 1.0f), 1000);
    if(false) {
        float  EmptyTexelCount = TILE_TEXEL_COUNT - SumBackupRadiance.w;
        // The division is just a hack to make the backup radiance 
        BackupRadianceDepth.xyz = BackupRadianceDepth.xyz / max(EmptyTexelCount, 1.0f);
    }

    // Check if we can spawn a new probe in this tile
    bool bCanSpawnProbe = false;
    {
        uint2 SubTileJitter = GetProbeSpawnSubTileJitter(TileIndex);
        uint2 SpawnPixelCoords = TileIndex * TILE_SIZE + SubTileJitter;
        float2 SpawnUV = ScreenCoordsToUV(C, SpawnPixelCoords);
        float SpawnReversedZDepth = G_Depth.SampleLevel(PointEdgeSampler, SpawnUV, 0);
        if(SpawnReversedZDepth > 0) bCanSpawnProbe = true; // valid pixel to spawn probe on
    }

    
    // No previous probe is found & this tile is not scheduled for probe spawning
    // in that case this is a disocclusion, we need to spawn extra probes for this tile.
    if(IsInvalid(SharedScreenProbeMinScore)) {
        // Clear the probe header in this tile
        if(WaveIsFirstLane()) {
            RWTileScreenProbeHeaderTexture[TileIndex] = INVALID_UINT;
        }
        // Valid for new probe spawning and no ordinary probe is scheduled for spawnning in this tile
        if (bCanSpawnProbe && !ShouldSpawnProbe(TileIndex))
        {
            // Manually schedule the tile for probe spawnning
            if (WaveIsFirstLane()) {
                // Add the tile to the list of projection fail list (prioritized for spawning new probes)
                uint ReprojectionFailListIndex = 0;
                InterlockedAdd(RWReprojectionFailTileCount[0], 1, ReprojectionFailListIndex);   
                RWReprojectionFailTileListBuffer[ReprojectionFailListIndex] = PackUint2x16(TileIndex);
            }
        }
        return; // reprojection failed :'(
    }

    // Inject the probe index
    if(WaveIsFirstLane()) {
        ScreenProbeHeader SelectedProbeHeader = (ScreenProbeHeader)0;
        SelectedProbeHeader.PixelCoords = SelectedPixelCoords;
        SelectedProbeHeader.bValid = true;
        RWTileScreenProbeHeaderTexture[TileIndex] = PackProbeHeader(SelectedProbeHeader);
    }

    // And reproject the radiance
    for(uint BaseTexelIndex = 0; BaseTexelIndex < TILE_TEXEL_COUNT; BaseTexelIndex += WAVE_SIZE) {
        uint TileTexelIndex1 = BaseTexelIndex + LocalID;
        float4 RadianceDepth = RecoverRadiance(uint4(SharedReprojectedRadiance[TileTexelIndex1 * 4 + 0],
                                                    SharedReprojectedRadiance[TileTexelIndex1 * 4 + 1],
                                                    SharedReprojectedRadiance[TileTexelIndex1 * 4 + 2],
                                                    SharedReprojectedRadiance[TileTexelIndex1 * 4 + 3]));

        uint SampleCount = SharedReprojectedSampleCounts[TileTexelIndex1];

        if (SampleCount > 0) RadianceDepth /= SampleCount;
        else RadianceDepth = BackupRadianceDepth;
        uint2 AtlasTexelIndex = TileIndex * TILE_SIZE + uint2(TileTexelIndex1 % TILE_SIZE, TileTexelIndex1 / TILE_SIZE);
        RWScreenProbeRadianceDepthTexture[AtlasTexelIndex] = RadianceDepth;
    }
}

// Reproject the cached probes and allocate storages (probes that are not not on screen but catched by tile LRU buffers in the previous frame)
[numthreads(WAVE_SIZE, 1, 1)]
void ReprojectCachedProbes (uint DispatchID : SV_DispatchThreadID) {
    uint QueueIndex = DispatchID;
    if(QueueIndex >= UB.TileCount) return;
    uint CacheEntryIndex = RWScreenProbeCacheMRUQueueBuffer[QueueIndex];
    CacheEntryData CacheEntry = UnpackCacheEntry(RWScreenProbeCacheDataBuffer[CacheEntryIndex]);
    float3 ProbeRenderPosition = CacheEntry.RenderPosition;

    CameraParameters C = GetActiveCamera();

    // The position is in the render space of the frame that wrote the entry. In a frame that
    // changed the origin, every alive entry moves by the change of the origin. The moved position
    // is written back: the other readers of the cache in this frame do not move it again.
    float3 OriginShift = View.PreviousSnapOffset;
    if (CacheEntry.bAlive && any(OriginShift != 0.0f.xxx))
    {
        ProbeRenderPosition += OriginShift;
        CacheEntry.RenderPosition = ProbeRenderPosition;
        RWScreenProbeCacheDataBuffer[CacheEntryIndex] = PackCacheEntry(CacheEntry);
    }

    if (CacheEntry.bAlive)
    {
        float3 NDC = TransformPoint(C.RenderToNDC, ProbeRenderPosition);
        float2 UV  = NDC2ToUV(NDC.xy);
        if (all(UV > 0.0f) && all(UV < 1.0f))
        {
            uint2 ReprojectedTileIndex = floor(UV * UB.TileDimensions);
            uint2 ReprojectedScreenCoords = floor(UV * C.FilmDimensions);
            uint TileIndex1 = ReprojectedTileIndex.x + ReprojectedTileIndex.y * UB.TileDimensions.x;
            // Append to the tile's MRU list
            uint TileEntryIndex;
            InterlockedAdd(RWTileScreenProbeCacheIndexListLengthsBuffer[TileIndex1], 1, TileEntryIndex);

            // To the global reprojection entry list
            uint ReprojectionEntryIndex;
            InterlockedAdd(RWScreenProbeCacheIndexReprojectionCount[0], 1, ReprojectionEntryIndex);

            RWScreenProbeCacheIndexReprojectionEntryBuffer[ReprojectionEntryIndex] = uint4(TileEntryIndex, PackUint2x16(ReprojectedScreenCoords), CacheEntryIndex, 0);
        }
    }

    // As well as build RWScreenProbeCacheToMRUQueueIndexBuffer (even if the cache entry is not alive)
    // This will be useful when allocating dead cache entries to new probes
    RWScreenProbeCacheToMRUQueueIndexBuffer[CacheEntryIndex] = QueueIndex;
}

[numthreads(WAVE_SIZE, 1, 1)]
void AllocateTileCachedScreenProbeLists (uint DispatchID : SV_DispatchThreadID) {
    uint TileIndex1 = DispatchID;
    if(TileIndex1 >= UB.TileCount) return;

    uint TileEntryBase;
    InterlockedAdd(RWTileScreenProbeCacheIndexListAllocator[0], RWTileScreenProbeCacheIndexListLengthsBuffer[TileIndex1], TileEntryBase);
    RWTileScreenProbeCacheIndexListOffsetsBuffer[TileIndex1] = TileEntryBase;
}

// Scatter the reprojected probes to finish the reprojected cached probe list index for each tile
[numthreads(WAVE_SIZE, 1, 1)]
void ScatterReprojectedCachedProbesToTileList (uint DispatchID : SV_DispatchThreadID) {
    uint ReprojectionEntryIndex = DispatchID;
    if(ReprojectionEntryIndex >= RWScreenProbeCacheIndexReprojectionCount[0]) return;
    uint4 ReprojectionEntry = RWScreenProbeCacheIndexReprojectionEntryBuffer[ReprojectionEntryIndex];
    uint2 ProbeScreenCoords = UnpackUint2x16(ReprojectionEntry.y);
    uint2 TileIndex = ProbeScreenCoords / TILE_SIZE;
    uint  TileIndex1 = TileIndex.x + TileIndex.y * UB.TileDimensions.x;
    uint TileEntryBase = RWTileScreenProbeCacheIndexListOffsetsBuffer[TileIndex1];
    uint TileEntryIndex = ReprojectionEntry.x;
    uint PreviousCacheEntryIndex = ReprojectionEntry.z;
    RWTileScreenProbeCacheIndexListBuffer[TileEntryBase + TileEntryIndex] = PreviousCacheEntryIndex;
}

// Spawn a fraction of new probes for interleaved tiles each frame
[numthreads(WAVE_SIZE, 1, 1)]
void SpawnScreenProbes (uint DispatchID : SV_DispatchThreadID) {
    uint TileIndex1 = DispatchID;
    if(TileIndex1 >= UB.TileCount) return;
    uint2 TileIndex = uint2(TileIndex1 % UB.TileDimensions.x, TileIndex1 / UB.TileDimensions.x);

    // Spawn one probe per tile. This can be adjusted to spawn interleaved probes.
    if(ShouldSpawnProbe(TileIndex)) {
        CameraParameters C = GetActiveCamera();
        uint2 SubTileJitter = GetProbeSpawnSubTileJitter(TileIndex);
        uint2 ScreenCoords  = min(TileIndex * TILE_SIZE + SubTileJitter, C.FilmDimensions - 1);
        float2 UV = ScreenCoords * C.InvFilmDimensions;
        float ReversedZDepth       = G_Depth.SampleLevel(PointEdgeSampler, UV, 0).x;
        
        if (ReversedZDepth > 0)
        {
            uint SpawnListWaveRank = 0;
            SpawnListWaveRank = WavePrefixCountBits(true);
            uint SpawnListWaveSum = WaveActiveCountBits(true);
            uint SpawnListWaveIndexBase = 0;
            if(WaveIsFirstLane()) {
                InterlockedAdd(
                    RWScreenProbeSpawnCount[0],
                    SpawnListWaveSum, SpawnListWaveIndexBase
                );
            }
            SpawnListWaveIndexBase = WaveReadLaneFirst(SpawnListWaveIndexBase);
            uint SpawnListIndex = SpawnListWaveIndexBase + SpawnListWaveRank;
            if(SpawnListIndex < UB.MaxProbesToSpawnPerFrame) {
                ScreenProbeHeader PreviousHeader = UnpackProbeHeader(RWTileScreenProbeHeaderTexture[TileIndex]);
                // Write the header to the spawn list
                ScreenProbeHeader Header = (ScreenProbeHeader)0;
                Header.bValid = true;
                if(!PreviousHeader.bValid) {
                    // We do not have a valid previous probe, so we need to spawn a new probe with aggresive spatial filtering configuration
                    // to supress noise
                    Header.bNeedFiltering = true;
                }
                Header.PixelCoords = ScreenCoords;
                RWScreenProbeSpawnListBuffer[SpawnListIndex] = PackProbeHeader(Header);
            }
        }
    }
}

// Prioritize the spawnning of probes in reprojection fail tiles by substituting them into the spawn list
// Patch holes for reprojection dissoclusions 
[numthreads(WAVE_SIZE, 1, 1)]
void SubstituteScreenProbes (uint DispatchID : SV_DispatchThreadID) {
    uint FailListIndex = DispatchID;
    uint FailTileCount = RWReprojectionFailTileCount[0];
    if(FailListIndex >= FailTileCount) return;
    uint2 FailTileIndex = UnpackUint2x16(RWReprojectionFailTileListBuffer[FailListIndex]);
    uint SpawnProbeCount = min(RWScreenProbeSpawnCount[0], UB.MaxProbesToSpawnPerFrame);
    uint2 SubTileJitter = GetProbeSpawnSubTileJitter(FailTileIndex);
    ScreenProbeHeader Header = (ScreenProbeHeader)0;
    Header.bValid = true;
    Header.bNeedFiltering = true; // Always enable filtering for probes spawned in reprojection fail tiles
    Header.PixelCoords = FailTileIndex * TILE_SIZE + SubTileJitter;
    uint PackedHeader = PackProbeHeader(Header);
    // Firstly try to append to the tail of the spawn list
    if(SpawnProbeCount + FailListIndex < UB.MaxProbesToSpawnPerFrame) {
        // Write the header to the spawn list
        RWScreenProbeSpawnListBuffer[SpawnProbeCount + FailListIndex] = PackedHeader;
    } else {
        // Okay, we have too many probes to spawn, so we'll just substitute a previously spawned probe for update
        // Firstly compute the number of elements to substitute
        uint SubstituteElementCount = SpawnProbeCount + FailListIndex - UB.MaxProbesToSpawnPerFrame;
        // The element we're going to substitute
        uint SubstituteElementIndex = FailListIndex - SubstituteElementCount;
        if(SubstituteElementIndex < UB.MaxProbesToSpawnPerFrame) {
            if(SubstituteElementCount < SpawnProbeCount) {
                // Pick a random probe from the suffix spawn list to substitute
                // Making our substitutions distribute more evenly among the spawn list
                Random rng = MakeRandom(DispatchID, UB.FrameIndex);
                uint RandomElementIndex = SubstituteElementCount + rng.rand() * max(0, SpawnProbeCount - SubstituteElementCount);
                // If the random element is valid, then swap it with the substitute element to 
                // scatter the substitutions
                if(RandomElementIndex < SpawnProbeCount) {
                    uint OriginalValue = 0;
                    InterlockedExchange(
                        RWScreenProbeSpawnListBuffer[RandomElementIndex],
                        RWScreenProbeSpawnListBuffer[SubstituteElementIndex],
                        OriginalValue
                    );
                }
                RWScreenProbeSpawnListBuffer[SubstituteElementIndex] = PackedHeader;
            }
        }
    }
}

[numthreads(1, 1, 1)]
void UpdateScreenProbeSpawnCount () {
    // printf("ProbeCount: %d %d\n", RWScreenProbeSpawnCount[0], RWReprojectionFailTileCount[0]);
    RWScreenProbeSpawnCount[0] = 
        min(
            RWScreenProbeSpawnCount[0] + RWReprojectionFailTileCount[0],
            UB.MaxProbesToSpawnPerFrame
        );
}

float RadianceToSampleWeight (float3 Radiance) {
    return RadianceToLuminance(Radiance) + 1e-6f;
}

#define MAX_NUM_UPDATE_RAYS_PER_PROBE  (2 * TILE_TEXEL_COUNT)

groupshared uint4 SharedProbeBlendedRadiance[TILE_TEXEL_COUNT];
groupshared uint  SharedProbeTexelWeight[TILE_TEXEL_COUNT];
groupshared float SharedProbeOctahedronSampleWeight[TILE_TEXEL_COUNT];
groupshared float SharedProbeOctahedronSampleWeightPrefixSum[TILE_TEXEL_COUNT];
// For each probe to be spawned, reconstruct radiance & sample update rays and locate probe cache entries to update/evict
[numthreads(WAVE_SIZE, 1, 1)]
void ReconstructRadiance_SampleSpawnScreenProbeUpdateRays_LocateCacheEntries (uint GroupID : SV_GroupID, uint LocalID : SV_GroupThreadID) {
    uint SpawnListIndex = GroupID;
    uint SpawnListCount = min(
        RWScreenProbeSpawnCount[0],
        UB.MaxProbesToSpawnPerFrame
    );
    if(SpawnListIndex >= SpawnListCount) return;

    ScreenProbeHeader Header = UnpackProbeHeader(RWScreenProbeSpawnListBuffer[SpawnListIndex]);
    uint2 TileIndex = Header.PixelCoords / TILE_SIZE;
    for(uint BaseTexelIndex = 0; BaseTexelIndex < TILE_TEXEL_COUNT; BaseTexelIndex += WAVE_SIZE) {
        uint TexelIndex1 = BaseTexelIndex + LocalID;
        SharedProbeBlendedRadiance[TexelIndex1] = 0;
        SharedProbeTexelWeight[TexelIndex1] = 0;
    }
    GroupMemoryBarrierWithGroupSync();
    
    CameraParameters C = GetActiveCamera();
    

    // Properties of the newly spawned probe
    float2 UV = (Header.PixelCoords + 0.5f) * C.InvFilmDimensions;
    float LinearDepth = ReversedZDepthToLinearDepth(C, G_Depth.SampleLevel(PointEdgeSampler, UV, 0).x);
    float3 RenderPosition = G_RenderPosition.Load(uint3(Header.PixelCoords, 0)).xyz;
    float3 Normal = normalize(G_Normal.SampleLevel(PointEdgeSampler, UV, 0) * 2 - 1);
    float3 Tangent, Bitangent;
    GetOrthoVectors(Normal, Tangent, Bitangent);

    // Properties of the reprojected probe from last frame (if any) in the same tile
    // (the reprojected probe is going to be evicted by the newly spawned probe)
    uint PackedReprojectedProbeHeader = RWTileScreenProbeHeaderTexture[TileIndex];
    ScreenProbeHeader ReprojectedProbe = UnpackProbeHeader(PackedReprojectedProbeHeader);
    float3 ReprojectedProbeRenderPos = 0;
    float3 ReprojectedProbeNormal = 0;
    if(ReprojectedProbe.bValid) {
        float2 ReprojectedProbeUV = (ReprojectedProbe.PixelCoords + 0.5f) * C.InvFilmDimensions;
        ReprojectedProbeRenderPos = G_RenderPosition.Load(uint3(ReprojectedProbe.PixelCoords, 0)).xyz;
        ReprojectedProbeNormal = normalize(G_Normal.SampleLevel(PointEdgeSampler, ReprojectedProbeUV, 0).rgb * 2 - 1);
    }

    float SearchSize = LinearDepth * UB.ProbeReprojectionSearchSize
            * max(C.FilmPixelWorldSize.x, C.FilmPixelWorldSize.y);
            
    float3 SumRadiance = 0;
    uint  ReusedProbeTexelCount = 0;

    // Recover radiance at the new probe from reprojected probes on neighbor tiles
    for(int dx = -1; dx <= 1; dx++) {
        for(int dy = -1; dy <= 1; dy++) {
            int2 NeighborTileIndex = int2(TileIndex) + int2(dx, dy);
            if(any(NeighborTileIndex < 0) || any(NeighborTileIndex >= UB.TileDimensions)) continue ;
            ScreenProbeHeader NeighborHeader = UnpackProbeHeader(RWTileScreenProbeHeaderTexture[NeighborTileIndex]);
            if(!NeighborHeader.bValid) continue ;
            float2 NeighborProbeUV = (NeighborHeader.PixelCoords + 0.5f) * C.InvFilmDimensions;
            float3 NeighborProbeRenderPos = G_RenderPosition.Load(uint3(NeighborHeader.PixelCoords, 0)).xyz;
            if(abs(dot(NeighborProbeRenderPos - RenderPosition, Normal)) > SearchSize) continue ;
            float3 NeightborProbeNormal = normalize(G_Normal.SampleLevel(PointEdgeSampler, NeighborProbeUV, 0).rgb * 2 - 1);
            float3 NeighborProbeTangent, NeighborProbeBitangent;
            GetOrthoVectors(NeightborProbeNormal, NeighborProbeTangent, NeighborProbeBitangent);
            for(uint BaseTexelIndex = 0; BaseTexelIndex < TILE_TEXEL_COUNT; BaseTexelIndex += WAVE_SIZE) {
                uint TexelIndex1 = BaseTexelIndex + LocalID;
                uint2 ProbeTexelCoords = uint2(TexelIndex1 % TILE_SIZE, TexelIndex1 / TILE_SIZE);
                uint2 AtlasTexelCoords = NeighborTileIndex * TILE_SIZE + ProbeTexelCoords;
                float4 ProbeRadianceDepth = RWScreenProbeRadianceDepthTexture[AtlasTexelCoords];
                float2 ProbeTexelUV = (ProbeTexelCoords + 0.5f) / TILE_SIZE;
                float3 ProbeLocalDirection = HemiOctahedron01ToUnitVectorA(ProbeTexelUV);
                float3 ProbeWorldDirection = ProbeLocalDirection.x * NeighborProbeTangent + ProbeLocalDirection.y * NeighborProbeBitangent + ProbeLocalDirection.z * NeightborProbeNormal;
                float3 HitPosition = NeighborProbeRenderPos + ProbeWorldDirection * ProbeRadianceDepth.w;
                float3 UnnormalizedReprojectedDirection = HitPosition - RenderPosition;
                if(dot(Normal, UnnormalizedReprojectedDirection) > 1e-4f) {
                    float  ReprojectedDepth = length(UnnormalizedReprojectedDirection);
                    float3 ReprojectedWorldDirection = UnnormalizedReprojectedDirection / ReprojectedDepth;
                    float3 ReprojectedLocalDirection = 
                        float3(dot(ReprojectedWorldDirection, Tangent), 
                            dot(ReprojectedWorldDirection, Bitangent), 
                            dot(ReprojectedWorldDirection, Normal));
                    float2 ReprojectedTexelUV = UnitVectorToHemiOctahedron01A(ReprojectedLocalDirection);
                    uint2 ReprojectedTexelCoords = uint2(ReprojectedTexelUV * TILE_SIZE);
                    uint ReprojectedTexelIndex = ReprojectedTexelCoords.x + ReprojectedTexelCoords.y * TILE_SIZE;
                    InterlockedAdd(SharedProbeBlendedRadiance[ReprojectedTexelIndex].x, QuantilizeRadiance(ProbeRadianceDepth.x));
                    InterlockedAdd(SharedProbeBlendedRadiance[ReprojectedTexelIndex].y, QuantilizeRadiance(ProbeRadianceDepth.y));
                    InterlockedAdd(SharedProbeBlendedRadiance[ReprojectedTexelIndex].z, QuantilizeRadiance(ProbeRadianceDepth.z));
                    InterlockedAdd(SharedProbeBlendedRadiance[ReprojectedTexelIndex].w, QuantilizeRadiance(ReprojectedDepth));
                    InterlockedAdd(SharedProbeTexelWeight[ReprojectedTexelIndex], 1);
                    SumRadiance += ProbeRadianceDepth.xyz;
                    ReusedProbeTexelCount ++;
                }
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    // Try to recover radiance at the new probe from cached probes in nearby tiles
    // As well as finding the closest probe to update at the same time in the cache
    float MinUpdateProbeScoreFromCache = 1e+10f;
    uint  MinUpdateProbeScoreCacheEntryIndex = INVALID_UINT;
    // And finding a possible matching cache entry for the existing old probe to evict
    float MinReprojectedProbeScoreFromCache = 1e+10f;
    uint  MinReprojectedProbeScoreCacheEntryIndex = INVALID_UINT;
    for(int dx = -1; dx <= 1; dx++) {
        for(int dy = -1; dy <= 1; dy++) {
            int2 NeighborTileIndex = int2(TileIndex) + int2(dx, dy);
            if(any(NeighborTileIndex < 0) || any(NeighborTileIndex >= UB.TileDimensions)) continue ;
            uint NeighborTileIndex1 = NeighborTileIndex.x + NeighborTileIndex.y * UB.TileDimensions.x;
            uint TileCacheIndexListLenght = RWTileScreenProbeCacheIndexListLengthsBuffer[NeighborTileIndex1];
            uint TileCacheIndexListOffset = RWTileScreenProbeCacheIndexListOffsetsBuffer[NeighborTileIndex1];
            for(uint ProbeMRUListRank = 0; ProbeMRUListRank < TileCacheIndexListLenght; ProbeMRUListRank++) {
                uint TileCacheIndexListIndex = TileCacheIndexListOffset + ProbeMRUListRank;
                uint CacheEntryIndex = RWTileScreenProbeCacheIndexListBuffer[TileCacheIndexListIndex];
                uint4 PackedCacheEntry = RWScreenProbeCacheDataBuffer[CacheEntryIndex];
                CacheEntryData CacheEntry = UnpackCacheEntry(PackedCacheEntry);
                float3 CachedProbeRenderPos = CacheEntry.RenderPosition;
                float3 CachedProbeNormal = CacheEntry.Normal;
                if(abs(dot(CachedProbeRenderPos - RenderPosition, Normal)) < SearchSize) {
                    float3 CachedProbeTangent, CachedProbeBitangent;
                    GetOrthoVectors(CachedProbeNormal, CachedProbeTangent, CachedProbeBitangent);
                    for(uint BaseTexelIndex = 0; BaseTexelIndex < TILE_TEXEL_COUNT; BaseTexelIndex += WAVE_SIZE) {
                        uint TexelIndex1 = BaseTexelIndex + LocalID;
                        uint2 ProbeTexelCoords = int2(TexelIndex1 % TILE_SIZE, TexelIndex1 / TILE_SIZE);
                        uint2 CacheEntryAtlasTile = uint2(CacheEntryIndex % UB.TileDimensions.x, CacheEntryIndex / UB.TileDimensions.x);
                        uint2 CacheAtlasTexelCoords = CacheEntryAtlasTile * TILE_SIZE + ProbeTexelCoords;
                        float4 ProbeRadianceDepth = RWScreenProbeCacheRadianceDepthTexture[CacheAtlasTexelCoords];
                        float2 ProbeTexelUV = (ProbeTexelCoords + 0.5f) / TILE_SIZE;
                        float3 ProbeLocalDirection = HemiOctahedron01ToUnitVectorA(ProbeTexelUV);
                        float3 ProbeWorldDirection = ProbeLocalDirection.x * CachedProbeTangent + ProbeLocalDirection.y * CachedProbeBitangent + ProbeLocalDirection.z * CachedProbeNormal;
                        float3 HitPosition = CachedProbeRenderPos + ProbeWorldDirection * ProbeRadianceDepth.w;
                        float3 UnnormalizedReprojectedDirection = HitPosition - RenderPosition;
                        if(dot(Normal, UnnormalizedReprojectedDirection) > 1e-4f) {
                            float  ReprojectedDepth = length(UnnormalizedReprojectedDirection);
                            float3 ReprojectedWorldDirection = UnnormalizedReprojectedDirection / ReprojectedDepth;
                            float3 ReprojectedLocalDirection = 
                                float3(dot(ReprojectedWorldDirection, Tangent), 
                                    dot(ReprojectedWorldDirection, Bitangent), 
                                    dot(ReprojectedWorldDirection, Normal));
                            float2 ReprojectedTexelUV = UnitVectorToHemiOctahedron01A(ReprojectedLocalDirection);
                            uint2 ReprojectedTexelCoords = uint2(ReprojectedTexelUV * TILE_SIZE);
                            uint ReprojectedTexelIndex = ReprojectedTexelCoords.x + ReprojectedTexelCoords.y * TILE_SIZE;
                            InterlockedAdd(SharedProbeBlendedRadiance[ReprojectedTexelIndex].x, QuantilizeRadiance(ProbeRadianceDepth.x));
                            InterlockedAdd(SharedProbeBlendedRadiance[ReprojectedTexelIndex].y, QuantilizeRadiance(ProbeRadianceDepth.y));
                            InterlockedAdd(SharedProbeBlendedRadiance[ReprojectedTexelIndex].z, QuantilizeRadiance(ProbeRadianceDepth.z));
                            InterlockedAdd(SharedProbeBlendedRadiance[ReprojectedTexelIndex].w, QuantilizeRadiance(ReprojectedDepth));
                            InterlockedAdd(SharedProbeTexelWeight[ReprojectedTexelIndex], 1);
                            SumRadiance += ProbeRadianceDepth.xyz;
                            ReusedProbeTexelCount ++;
                        }
                    }
                    float ProbeScore = distance(CachedProbeRenderPos, RenderPosition);
                    if(dot(Normal, CachedProbeNormal) >= 0.95f && ProbeScore < MinUpdateProbeScoreFromCache) {
                        MinUpdateProbeScoreFromCache = ProbeScore;
                        MinUpdateProbeScoreCacheEntryIndex = CacheEntryIndex;
                    }
                }
                if(abs(dot(CachedProbeRenderPos - ReprojectedProbeRenderPos, Normal)) < SearchSize && ReprojectedProbe.bValid) {
                    float ProbeScore = distance(CachedProbeRenderPos, ReprojectedProbeRenderPos);
                    if(dot(ReprojectedProbeNormal, CachedProbeNormal) >= 0.95f && ProbeScore < MinReprojectedProbeScoreFromCache) {
                        MinReprojectedProbeScoreFromCache = ProbeScore;
                        MinReprojectedProbeScoreCacheEntryIndex = CacheEntryIndex;
                    }
                }
            }
        }
    }
    
    GroupMemoryBarrierWithGroupSync();
    SumRadiance = WaveActiveSum(SumRadiance);
    ReusedProbeTexelCount = WaveActiveSum(ReusedProbeTexelCount);
    float3 BackupRadiance = SumRadiance / max(1, ReusedProbeTexelCount);

    // Write out the cache to substitute & update if the reprojected probe is present
    if(WaveIsFirstLane()) {
        if(ReprojectedProbe.bValid) {
            if(IsValid(MinReprojectedProbeScoreCacheEntryIndex)) {
                // Make sure that we're not starting multiple writes to one cache entry
                uint Original;
                InterlockedCompareExchange(RWScreenProbeCacheMRUFlagBuffer[MinReprojectedProbeScoreCacheEntryIndex], 0, 1, Original);
                if(Original != 0) {
                    // Someone else has taken this cache entry, so we just drop the cache write
                    MinReprojectedProbeScoreCacheEntryIndex = INVALID_UINT;
                }
            }
        }
        if(IsValid(MinUpdateProbeScoreCacheEntryIndex)) {
            // Make sure that we're not starting multiple writes to one cache entry
            uint Original;
            InterlockedCompareExchange(RWScreenProbeCacheMRUFlagBuffer[MinUpdateProbeScoreCacheEntryIndex], 0, 1, Original);
            if(Original != 0) {
                // Someone else has taken this cache entry, so we just drop the cache update
                MinUpdateProbeScoreCacheEntryIndex = INVALID_UINT;
            }
        }
        RWScreenProbeSpawnCacheMatchesBuffer[SpawnListIndex] = uint2(MinReprojectedProbeScoreCacheEntryIndex, MinUpdateProbeScoreCacheEntryIndex);
    }
    // Sample rays
    // We assume that ray count is always a multiple of WAVE_SIZE

    const float Epsilon = 1e-6f;

    float SumSizeOctahedronOriginal = 0.f;
    // Resolve octahedron sample weights
    {
        float SavedPrefixSum = 0.f;
        for(uint BaseProbeTexelIndex = 0; BaseProbeTexelIndex < TILE_TEXEL_COUNT; BaseProbeTexelIndex += WAVE_SIZE) {
            uint  ProbeTexelIndex = BaseProbeTexelIndex + LocalID;
            uint2 ProbeTexelCoords = uint2(ProbeTexelIndex % TILE_SIZE, ProbeTexelIndex / TILE_SIZE);
            float4 RadianceDepthSum = RecoverRadiance(uint4(SharedProbeBlendedRadiance[ProbeTexelIndex].x,
                                                  SharedProbeBlendedRadiance[ProbeTexelIndex].y,
                                                  SharedProbeBlendedRadiance[ProbeTexelIndex].z,
                                                  SharedProbeBlendedRadiance[ProbeTexelIndex].w));
            uint TexelSampleCount = SharedProbeTexelWeight[ProbeTexelIndex];
            // Write out reconstructed radiance to a separate buffer for later blending
            float4 ReconstructedRadianceDepth = (TexelSampleCount > 0) ? (RadianceDepthSum / TexelSampleCount) : float4(BackupRadiance, 1000);
            RWScreenProbeReconstructedRadianceDepthTexture[TileIndex * TILE_SIZE + ProbeTexelCoords] = ReconstructedRadianceDepth;
            float3 Radiance = ReconstructedRadianceDepth.xyz;
            float AreaCorrectionFactor = 1.f;
            float  SampleWeight = RadianceToSampleWeight(Radiance) * AreaCorrectionFactor;
            SharedProbeOctahedronSampleWeight[ProbeTexelIndex] = SampleWeight;
            float PrefixSum = WavePrefixSum(SampleWeight) + SavedPrefixSum;
            SharedProbeOctahedronSampleWeightPrefixSum[ProbeTexelIndex] = PrefixSum;
#if TILE_TEXEL_COUNT % WAVE_SIZE != 0
#error "TILE_TEXEL_COUNT must be a multiple of WAVE_SIZE"
#endif
            SavedPrefixSum = WaveReadLaneAt(PrefixSum + SampleWeight, WAVE_SIZE - 1); 
        }
        SumSizeOctahedronOriginal = SavedPrefixSum;
    }
    GroupMemoryBarrierWithGroupSync();

    uint TileIndex1 = TileIndex.x + TileIndex.y * UB.TileDimensions.x;
    Random rng = MakeRandom((TileIndex1 * WAVE_SIZE + LocalID) ^ 0x718f3a21u, UB.ProbeUpdateRaySampleSeed);
#if MAX_NUM_UPDATE_RAYS_PER_PROBE % WAVE_SIZE != 0
#error "MAX_NUM_UPDATE_RAYS_PER_PROBE must be a multiple of WAVE_SIZE"
#endif
    // Allocate a number of rays to sample the probe octahedron
    int NumProbeOctahedronSamples = TILE_TEXEL_COUNT;
    // Round to a multiple of WAVE_SIZE with russian roulette for maximum wave coherence & occupancy
    {
        float P = saturate(1 - float(ReusedProbeTexelCount) / 128);
        // For the case that we have no history for reuse, double the number of samples
        bool FirstFrame = (UB.ResetCache != 0) || (UB.FrameIndex == 0); // In case we're just starting to render the cache, do not do adaptive balancing
        if(rng.rand() < P && UB.ProbeUpdateRaysNoAdaptiveAllocation == 0 && !FirstFrame) {
            NumProbeOctahedronSamples += TILE_TEXEL_COUNT;
        }
    }
    NumProbeOctahedronSamples = min(NumProbeOctahedronSamples, MAX_NUM_UPDATE_RAYS_PER_PROBE);
    uint UpdateRayIndexBase = 0;
    if(WaveIsFirstLane()) {
        InterlockedAdd(RWScreenProbeUpdateRayAllocator[0], NumProbeOctahedronSamples, UpdateRayIndexBase);
        uint RemainingRayCount = (UB.MaxNumUpdateRays <= UpdateRayIndexBase) ? 0 : UB.MaxNumUpdateRays - UpdateRayIndexBase;
        NumProbeOctahedronSamples = min(NumProbeOctahedronSamples, RemainingRayCount);
        RWScreenProbeUpdateRayCountsBuffer[SpawnListIndex] = NumProbeOctahedronSamples;
        RWScreenProbeUpdateRayOffsetsBuffer[SpawnListIndex] = UpdateRayIndexBase;
    }
    NumProbeOctahedronSamples = WaveReadLaneFirst(NumProbeOctahedronSamples);
    UpdateRayIndexBase = WaveReadLaneFirst(UpdateRayIndexBase);

    // If the probe has adequate samples from radiance reconstruction, mark it as temporal blendable
    if(WaveIsFirstLane()) {
        if(ReusedProbeTexelCount >= 32) {
            RWScreenProbeSpawnListBuffer[SpawnListIndex] = 
                ProbeHeaderMarkTemporalBlendable(RWScreenProbeSpawnListBuffer[SpawnListIndex]); // Mark as temporal blendable
        }
    }

    // Sample probe octahedron
    [unroll(MAX_NUM_UPDATE_RAYS_PER_PROBE / WAVE_SIZE)]
    for(uint RayRankBase = 0; RayRankBase < NumProbeOctahedronSamples; RayRankBase += WAVE_SIZE) {
        // We assume that ray count is always a multiple of WAVE_SIZE
        uint RayRank = RayRankBase + LocalID;
        float  u    = rng.rand();
        float2 u2   = rng.rand2();
        float  U    = u * SumSizeOctahedronOriginal;
        uint L = 0, R = TILE_TEXEL_COUNT;
        for(uint i = 0; i < TILE_TEXEL_COUNT_L2; i++) {
            uint Mid = (L + R) / 2;
            if(SharedProbeOctahedronSampleWeightPrefixSum[Mid] <= U) L = Mid;
            else R = Mid;
        }
        float OctPdf = SharedProbeOctahedronSampleWeight[L] / max(SumSizeOctahedronOriginal, Epsilon) * TILE_TEXEL_COUNT;
        float2 TexelInnerUV = u2;
        uint2   TexelCoords = int2(L % TILE_SIZE, L / TILE_SIZE);
        float2 OctahedronUV = (TexelInnerUV + TexelCoords) * (1.f / TILE_SIZE);
        float3 RayLocalDirection = HemiOctahedron01ToUnitVectorA(OctahedronUV);
        float3 RayWorldDirection = RayLocalDirection.x * Tangent + RayLocalDirection.y * Bitangent + RayLocalDirection.z * Normal;
        // Convert from [0, 1]^2 to H^2
        float AreaCorrectionFactor = 1.f;
        OctPdf = OctPdf * AreaCorrectionFactor * (1.f / TWO_PI);

        float RayPdf = OctPdf;
        if(UB.ProbeUpdateRaysNoImportanceSampling) {
            RayPdf = SampleHemisphereUniformPdf();
            RayLocalDirection = SampleHemisphereUniform(u2);
            RayWorldDirection = normalize(Tangent * RayLocalDirection.x + Bitangent * RayLocalDirection.y + Normal * RayLocalDirection.z);
        }
        // 24.06.23: This must be checked otherwise there're precision issues
        float bValid = dot(RayWorldDirection, Normal) > 0;
        uint RayIndex = RayRank + UpdateRayIndexBase;
		// Setup ray to trace indirection list (for later compound tracing)
#define MIN_PDF_TO_TRACE 4e-3f
		if(RayPdf >= MIN_PDF_TO_TRACE && bValid) {
			// A valid update ray is spawned
			// Queue up for a ray trace
            RWScreenProbeUpdateRayDirectionBuffer[RayIndex] = RayWorldDirection;
            RWScreenProbeUpdateRayStateBuffer[RayIndex] = 0; // Initial state
            RWScreenProbeUpdateRayOriginScreenCoordsBuffer[RayIndex] = PackUint2x16(Header.PixelCoords);
            float3 GeometryNormal = UnpackGeometryNormal(G_GeometryNormal.Load(uint3(Header.PixelCoords, 0)).x);
            RWScreenProbeUpdateRayOriginBuffer[RayIndex] = OffsetWorldPositionFromScreenPixel(
                C, Header.PixelCoords, LinearDepth, GeometryNormal, 0.45, RenderPosition);
			RWScreenProbeUpdateRayResultBuffer[RayIndex] = 0;
			// Keep extra data for later probe update
			float RayInvPdf = 1.f / RayPdf;
            RWScreenProbeUpdateRayInvPdfBuffer[RayIndex] = RayInvPdf;
        } else {
            // Invalid update ray, mark it as invalid to skip tracing
            RWScreenProbeUpdateRayDirectionBuffer[RayIndex] = 0.f.xxx;
            RWScreenProbeUpdateRayStateBuffer[RayIndex] = 0; // Initial state
            RWScreenProbeUpdateRayOriginScreenCoordsBuffer[RayIndex] = 0;
            RWScreenProbeUpdateRayOriginBuffer[RayIndex] = 0;
            RWScreenProbeUpdateRayResultBuffer[RayIndex] = 0;
            RWScreenProbeUpdateRayInvPdfBuffer[RayIndex] = 0.f;
        }
    }
}

[numthreads(WAVE_SIZE, 1, 1)]
void ClipUpdateRayCount () {
    RWScreenProbeUpdateRayAllocator[0] = min(RWScreenProbeUpdateRayAllocator[0], UB.MaxNumUpdateRays);
}

// The sampled rays are traced in separate shaders via hybrid tracing (no written here)
// HWRT trace visibility rays (without indirection ray index list)
// This MUST be consistent with the ray origin that SetUpRayDesc provides: the visibility trace of
// these rays is dispatched with its origins marked as render space ones, which are not shifted.
float3 GetScreenProbeUpdateRayOrigin (int RayIndex) {
    return RWScreenProbeUpdateRayOriginBuffer[RayIndex];
}

uint2 PackUpdateRayRadianceFlag (float3 Radiance, bool bBypass) {
    return PackFp16x4Safe(float4(Radiance, bBypass));
}

float3 UnpackUpdateRayRadianceFlag (uint2 Packed, out bool bBypass) {
    float4 v = UnpackFp16x4Safe(Packed);
    bBypass = v.w != 0.f;
    return v.xyz;
}

// Try to resolve hit lighting from screen space history directly (that spares the effort for further light ray tracing & shading)
// Dispatched per probe update ray, spawn candidate shading points
[numthreads(WAVE_SIZE, 1, 1)]
void ResolveHitLightingFromScreenHistoryAndSpecialEmitter (uint DispatchID : SV_DispatchThreadID) {
	int RayIndex = DispatchID;
    if(RayIndex >= RWScreenProbeUpdateRayAllocator[0]) return ;
    float3 RayOrigin = GetScreenProbeUpdateRayOrigin(RayIndex);
    float3 RayDirection = RWScreenProbeUpdateRayDirectionBuffer[RayIndex];
    uint PackedRayState = RWScreenProbeUpdateRayStateBuffer[RayIndex];
    bool bHit;
    float RayHitT = UnpackRayToTraceState(PackedRayState, bHit);
	CameraParameters C = GetActiveCamera();
	// Whether we should bypass the second level radiance cache. 
	bool bBypass = false;
	if(bHit) {
        uint2  PackedHitResult = RWScreenProbeUpdateRayResultBuffer[RayIndex];
        CachedHitMaterial CM = UnpackCachedHitMaterial(PackedHitResult);
        // Specially, for GRF hits, simply decode color from hit albedo
        if(CM.HitType == CACHED_HIT_MATERIAL_HIT_TYPE_GAUSSIAN) {
            // Use a simple non-linear mapping to approximate radiance
            float3 Radiance = LinearColorToRadiance(CM.Albedo) * UB.GRF_EmitterIntensityScale;
            uint2 Packed = PackUpdateRayRadianceFlag(Radiance, true);
            bBypass = true;
            RWScreenProbeUpdateRayRadianceBuffer[RayIndex] = Packed;
        } else if(CM.HitType == CACHED_HIT_MATERIAL_HIT_TYPE_SURFACE) {
            float3 HitRenderPosition = RayOrigin + RayDirection * RayHitT;
            // For surface hits, we try to reproject the hit point to previous frame to fetch the radiance from history if possible
            CameraParameters PrevC = GetPreviousCamera();
            float4 PreviousHomogeneousW = mul(PrevC.RenderToNDC, float4(HitRenderPosition, 1));
            float3 PreviousHomogeneous = PreviousHomogeneousW.xyz / PreviousHomogeneousW.w;
            PreviousHomogeneous.xy -= PrevC.Jitter; // Remove TAA jitter
            if(PreviousHomogeneousW.w > 0 && all(PreviousHomogeneous.xy >= -1) && all(PreviousHomogeneous.xy <= 1)
            && PreviousHomogeneous.z >= 0 && PreviousHomogeneous.z <= 1) {
                float2 HistoryScreenPosition = PrevC.FilmDimensions * NDC2ToUV(PreviousHomogeneous.xy);
                int2 HistoryScreenCoords = int2(HistoryScreenPosition + 0.5f);
                float3 HistoryNormal = normalize(PreviousNormalTexture.Load(int3(HistoryScreenCoords, 0)).xyz * 2.f - 1.f);
                float3 HitNormal     = CM.Normal;
                float  HistoryReversedZDepth = PreviousDepthTexture.Load(int3(HistoryScreenCoords, 0)).x;
                if(HistoryReversedZDepth > 0) {
                    float  HistoryDepth  = ReversedZDepthToLinearDepth(PrevC, HistoryReversedZDepth);
                    float  PreviousDepth = ZDepthToLinearDepth(PrevC, PreviousHomogeneous.z);
                    bool   bNormalVisible = dot(HistoryNormal, HitNormal) > 0.5f;
                    bool   bDepthVisible  =
                                abs(HistoryDepth - PreviousDepth)
                                / max(PreviousDepth, HistoryDepth) < 5e-2f;
                    if(bNormalVisible && bDepthVisible && UB.ResetCache == 0) {
                        // The irradiance is directly attained from reprojected history radiance
                        // The radiance has been multiplied by BRDF. So no need to do shading again.
                        float3 HistoryRadiance = PreviousShadedDiffuseRadianceWithoutEmission.Load(int3(HistoryScreenCoords, 0)).xyz;
                        bBypass = true;
                        uint2 Packed = PackUpdateRayRadianceFlag(HistoryRadiance, true);
                        RWScreenProbeUpdateRayRadianceBuffer[RayIndex] = Packed;
                    }
                }
            }
        } else if(CM.HitType == CACHED_HIT_MATERIAL_HIT_TYPE_VOLUME) {
            // Volume hit, bypass (black)
            // TODO resolve from screen history & world cache (same as volumetric indirect lighting part)
            bBypass = true;
            RWScreenProbeUpdateRayRadianceBuffer[RayIndex] = PackUpdateRayRadianceFlag(float3(0.f, 0.f, 0.f), true);
        } else {
            // Unknown material type, bypass (black)
            bBypass = true;
            RWScreenProbeUpdateRayRadianceBuffer[RayIndex] = PackUpdateRayRadianceFlag(0.f.xxx, true);
        }
	}
	if(!bBypass) {
		if(bHit) {
            // Queue up all hits that failed in reprojection for world-space direct lighting
			uint HitCountNoBypass = WaveActiveCountBits(true);
			uint HitCountListOffset = 0;
			if(WaveIsFirstLane()) {
				InterlockedAdd(RWScreenProbeUpdateRayHitShadingPointAllocator[0], HitCountNoBypass, HitCountListOffset);
			}
			HitCountListOffset = WaveReadLaneFirst(HitCountListOffset);
			
			uint ShadeHitIndex  = HitCountListOffset + WavePrefixCountBits(true);
			RWScreenProbeUpdateRayHitShadingPointListBuffer[ShadeHitIndex] = RayIndex;

			// According to GI1.0, bypass the cache when the ray length from
			// primary vertex to secondary vertex is less than hash grid cell size.
			// (Avoid light leaking though cache filtering)
			float CellSize = HashGrids_GetCellSize(RayOrigin);
			bool bBypassCache = RayHitT < CellSize;
            RWScreenProbeUpdateRayRadianceBuffer[RayIndex] = PackUpdateRayRadianceFlag(0, bBypassCache);
		} else {
			// A miss indicates that the ray has reached the sky
			// Sample the sky radiance and store it in the result buffer
			// Note: sky radiance is regarded an indirect lighting source
			// due to it's low frequency nature (sun excluded)
            float3 Radiance = EvaluateEnvironmentMap(-RayDirection);
            if(UB.NoEnvironmentLight != 0) Radiance = 0;
            RWScreenProbeUpdateRayRadianceBuffer[RayIndex] = PackUpdateRayRadianceFlag(Radiance, true);
		}
	}
}

uint PackBucketSlotAndCellOffset(uint BucketSlotIndex, uint2 CellOffset) {
    if(!IsValid(BucketSlotIndex)) return INVALID_UINT;
    uint CellOffset1 = CellOffset.x + CellOffset.y * HASHGRIDS_TILE_CELL_WIDTH;
    return (BucketSlotIndex << (HASHGRIDS_TILE_CELL_WIDTH_L2 * 2)) 
    | (CellOffset1 & HASHGRIDS_TILE_CELL_INDEX_MASK);
}

void UnpackBucketSlotAndCellOffset(uint Packed, out uint BucketSlotIndex, out uint2 CellOffset) {
    if(IsInvalid(Packed)) {
        BucketSlotIndex = INVALID_UINT;
        CellOffset = INVALID_UINT;
        return ;
    }
    BucketSlotIndex = Packed >> (HASHGRIDS_TILE_CELL_WIDTH_L2 * 2);
    uint CellOffset1 = Packed & HASHGRIDS_TILE_CELL_INDEX_MASK;
    CellOffset = uint2(
        CellOffset1 % HASHGRIDS_TILE_CELL_WIDTH,
        CellOffset1 / HASHGRIDS_TILE_CELL_WIDTH
    );
}

// Sample light rays for DI calculation using light grid
// Dispatched per shade point

[numthreads(WAVE_SIZE, 1, 1)]
void SampleLightRaysForUpdateRayHits (uint DispatchID : SV_DispatchThreadID) {
    uint ShadePointIndex = DispatchID;
	if(ShadePointIndex >= RWScreenProbeUpdateRayHitShadingPointAllocator[0]) return ;
	uint UpdateRayIndex = RWScreenProbeUpdateRayHitShadingPointListBuffer[ShadePointIndex];
	uint2  UpdateRayOriginScreenCoords = UnpackUint2x16(RWScreenProbeUpdateRayOriginScreenCoordsBuffer[UpdateRayIndex]);
    float3 UpdateRayOrigin    = GetScreenProbeUpdateRayOrigin(UpdateRayIndex);
    bool bUpdateRayHit;
	float  UpdateRayDepth     = UnpackRayToTraceState(RWScreenProbeUpdateRayStateBuffer[UpdateRayIndex], bUpdateRayHit);
	float3 UpdateRayDirection = RWScreenProbeUpdateRayDirectionBuffer[UpdateRayIndex];
	float3 ShadePosition      = UpdateRayDirection * UpdateRayDepth + UpdateRayOrigin;
	float3 ShadeViewDirection = -UpdateRayDirection;
	// Till now rays to be traced have identical indices with the probe update rays
	// After this kernel, rays to be traced will be cleared and re-assigned shadow rays for DI calculation.
	uint2 PackedHitMaterial  = RWScreenProbeUpdateRayResultBuffer[UpdateRayIndex];
	CachedHitMaterial ShadeMaterial = UnpackCachedHitMaterial(PackedHitMaterial);
	float3 ShadeNormal     = ShadeMaterial.Normal;
    CameraParameters C     = GetActiveCamera();

	// Offset the hit position to avoid self-intersection (RTG Ch.6)
	if(ShadeMaterial.IsSurface()) ShadePosition = OffsetRayOrigin(ShadePosition, ShadeNormal);

    Random R = MakeRandom(
        // Make random numbers consistent when freezing update ray seeds.
        (UpdateRayOriginScreenCoords.x + UpdateRayOriginScreenCoords.y * 6472) * MAX_NUM_UPDATE_RAYS_PER_PROBE
        + (asuint(UpdateRayDirection.x) + asuint(UpdateRayDirection.y) + asuint(UpdateRayDirection.z)),
        UB.ProbeUpdateRaySampleSeed
    );
    float  SumResampleWeights = 0;
    uint   NumValidSamples = 0;
    float  LightGridLightListCdf = 0;
    float3 ShadedRadiance = 0.f;
    // With the sun going through the shadow maps, as for the surfaces, it is not a candidate of
    // the light sampling: the sampling is left to the other lights, which the sun used to outvote.
    // The sun is evaluated apart, below, for surfaces.
    // Evaluate skydome through indirect visibility misses instead of NEE.
    const bool bSunThroughShadowMaps = UB.SunThroughShadowMaps != 0 && ShadeMaterial.IsSurface();
    // The lights and the light grid are world data: the light sampling takes the world position.
    // Its sample is a point on a light in the world, or a direction for an infinite light.
    float3 ShadeWorldPosition = ShadePosition + View.SnapPosition;
    LightSample ReservedSample = SampleOneLightSample_RIS(
        ShadeWorldPosition, ShadeNormal, ShadeViewDirection,
        ShadeMaterial.IsSurface(), false, false, !bSunThroughShadowMaps,
        R,
        ShadedRadiance,
        SumResampleWeights, NumValidSamples,
        LightGridLightListCdf
    );

	
	// Allocate an hash grid cache cell for the hit position
	// (Only points outside of the screen are cached in the hash grid cache)
	// Store indirections
    
    uint BucketSlotIndex = INVALID_UINT;
    uint2 CellOffset;
    // The normal of the hit turns the direction that selects the entry towards it
    // (r.world_cache.direction_with_normal)
    uint AllocatedTileIndex = HashGrids_AllocateTile(
        ShadePosition, ShadeViewDirection, UpdateRayDepth,
        BucketSlotIndex, CellOffset,
        ShadeMaterial.IsSurface() ? ShadeNormal : float3(0, 0, 0)
    );
	// Probe update ray results should be resolved from cell within the tile referred by the bucket slot
    // with corresponding cell offset.
	RWScreenProbeUpdateRayHitResolveBucketAndCellOffsetBuffer[UpdateRayIndex]
        = PackBucketSlotAndCellOffset(BucketSlotIndex, CellOffset);

    // The sun of the hit through the shadow maps: one sample of the solar disk, whose visibility
    // is the light march of the hits. The jittered direction, the jittered first sample and the
    // accumulation of the cache give the penumbra. Like the sample of the light sampling, the
    // radiance carries the cosine and is multiplied by the BRDF without one.
    float3 SunRadiance = 0.f;
    if(bSunThroughShadowMaps) {
        float3 SunDirection = SunShadow_SampleDiskDirection(
            SunShadow_UB.ToLightDirection, SunShadow_UB.CosAngularRadius, R.rand2());
        float3 SunBRDF = EvaluateCachedMaterialBRDF_ColorOnly(
            ShadeMaterial, ShadeViewDirection, SunDirection, 0);
        float SunNoL = saturate(dot(ShadeNormal, SunDirection));
        if(SunNoL > 0.f && dot(SunBRDF, 1.f.xxx) > 0.f) {
            float SunVisibility = SunShadow_LightMarchVisibility(SunShadowDepthArray, SunShadowLevels,
                RWSunShadowStats, ShadePosition, SunDirection, SunNoL,
                UB.SunMarchSteps, UB.SunMarchStepTexels, UB.SunMarchStepGrowth,
                SunShadow_UB.MaxDistance, SunShadow_UB.DepthBiasScale, R.rand());
            SunVisibility = lerp(1.0f, SunVisibility, saturate(SunShadow_UB.ShadowStrength));
            SunRadiance = SunShadow_UB.Irradiance * (SunNoL * SunVisibility) * SunBRDF;
        }
    }
    RWShadePointSunRadianceBuffer[ShadePointIndex] = PackFp16x4Safe(float4(SunRadiance, 1.f));

    // Spawn shadow ray
    float3 TransmittanceRayDirection         = 0;
	float TransmittanceRayOcclusionThreshold = 0;
	bool bValidRay = ReservedSample.IsValid() && dot(ShadedRadiance, 1.f.xxx) > 0;
    const float OcclusionEpsilon = 2e-3f; // 25.10.19: a too small value can cause false positives for shadow rays due to precision issues
	if(bValidRay) {

        if(ReservedSample.IsInfiniteLight()) {
            // Infinite light sample, trace to TMax
            TransmittanceRayDirection = ReservedSample.Position;
            TransmittanceRayOcclusionThreshold = C.FarPlane; // Far plane
        } else {
            TransmittanceRayDirection = normalize(ReservedSample.Position - ShadeWorldPosition);
            TransmittanceRayOcclusionThreshold = length(ReservedSample.Position - ShadeWorldPosition);
            // Avoid self-intersection
            // The coordinates are those of the space the ray is traced in
            float CoordinateEpsilon = max(TransmittanceRayOcclusionThreshold, dot(abs(ShadePosition), 1.xxx)) * OcclusionEpsilon;
            TransmittanceRayOcclusionThreshold = max(TransmittanceRayOcclusionThreshold - max(OcclusionEpsilon, CoordinateEpsilon), 0.f);
        }
		// Account for shading
        ShadedRadiance *= EvaluateCachedMaterialBRDF_ColorOnly(
            ShadeMaterial, ShadeViewDirection,
            TransmittanceRayDirection, 0
        );
	}

	// Allocate rays
	int TransmittanceRayIndex = INVALID_UINT;
	if(bValidRay) {
		int TransmittanceRayIndexBase = 0;
		int TransmittanceRayWarpCount = WaveActiveCountBits(1);
		int TransmittanceRayWarpRank  = WavePrefixCountBits(1);
		if(WaveIsFirstLane()) {
			InterlockedAdd(RWShadePointTransmittanceRayAllocator[0], TransmittanceRayWarpCount, TransmittanceRayIndexBase);
		}
		TransmittanceRayIndexBase = WaveReadLaneFirst(TransmittanceRayIndexBase);
		TransmittanceRayIndex = TransmittanceRayIndexBase + TransmittanceRayWarpRank;

	    // Write ray to memory for HWRT
        RWShadePointTransmittanceRayDirectionBuffer[TransmittanceRayIndex] = TransmittanceRayDirection;
        RWShadePointTransmittanceRayOriginBuffer[TransmittanceRayIndex]    = ShadePosition;
        RWShadePointTransmittanceRayStateBuffer[TransmittanceRayIndex]     = 0; // Initial state
        // Keep the occulusion threshold for direct illumination visibility testing
        RWShadePointTransmittanceRayTMaxBuffer[TransmittanceRayIndex]      = TransmittanceRayOcclusionThreshold;
        // Store the sample contribution for direct illumination (if it passed the visibility test)
        RWShadePointTransmittanceRayContributionBuffer[TransmittanceRayIndex] = PackFp16x4Safe(float4(ShadedRadiance, 1.f));
        // Keep sampled light record packed into a single uint.
        RWShadePointTransmittanceRaySampledLightIndexBuffer[TransmittanceRayIndex] = ReservedSample.LightRecord.Packed;
    }
    // Trace results are used to shade the hit of a probe update ray (shade point). Store indirections
    RWShadePointToTransmittanceRayIndexBuffer[ShadePointIndex] = TransmittanceRayIndex;
}

// Trace transmittance rays...

// Resolve direct lighting from transmittance ray (if valid) results, accumulate their contributions to hash grids
// Dispatched per shading point
[numthreads(WAVE_SIZE, 1, 1)]
void ResolveUpdateRayHitsDirectLightingFromTraceResult (uint DispatchID : SV_DispatchThreadID) {
	int ShadePointIndex = DispatchID;
	if(ShadePointIndex >= RWScreenProbeUpdateRayHitShadingPointAllocator[0]) return ;
	CameraParameters C = GetActiveCamera();
	uint UpdateRayIndex = RWScreenProbeUpdateRayHitShadingPointListBuffer[ShadePointIndex];
    uint TransmittanceRayIndex = RWShadePointToTransmittanceRayIndexBuffer[ShadePointIndex];

    // The sun of the hit comes from the shadow maps and does not depend on its light ray
    float3 Radiance = UnpackFp16x4Safe(RWShadePointSunRadianceBuffer[ShadePointIndex]).xyz;
    if(IsValid(TransmittanceRayIndex)) {
        LightSampleSrcLightRecord SampledLightRecord = (LightSampleSrcLightRecord)0;
        SampledLightRecord.Packed = RWShadePointTransmittanceRaySampledLightIndexBuffer[TransmittanceRayIndex];
        const float ShadowStrength = SampledLightRecord.IsDirectionalLight()
            ? GetDirectionalLightShadowStrength() : 1.0f;
        float3 LightRadiance = UnpackFp16x4Safe(RWShadePointTransmittanceRayContributionBuffer[TransmittanceRayIndex]).xyz;
        bool bHit;
        float THit = UnpackRayToTraceState(RWShadePointTransmittanceRayStateBuffer[TransmittanceRayIndex], bHit);
        float Transmittance = bHit ? 0.0f : ShadePointTransmittanceRayTransmittanceBuffer[TransmittanceRayIndex];
        float Visibility = lerp(1.0f, Transmittance, ShadowStrength);
        Radiance += LightRadiance * Visibility;
        float3 RayOrigin = RWShadePointTransmittanceRayOriginBuffer[TransmittanceRayIndex]; // Render space
        float3 RayDirection  = RWShadePointTransmittanceRayDirectionBuffer[TransmittanceRayIndex];
        if(!bHit) {
            // Update light grid visibility for the sampled light
            // The light grid is world data
            LightGrid_UpdateVisibilityForLightRecord(RayOrigin + View.SnapPosition, RayDirection, SampledLightRecord);
        }
	}

	// Accumulate the radiance to the hash grid cell
    uint BucketSlotIndex = INVALID_UINT;
    uint2 CellOffset;
    UnpackBucketSlotAndCellOffset(
        RWScreenProbeUpdateRayHitResolveBucketAndCellOffsetBuffer[UpdateRayIndex],
        BucketSlotIndex, CellOffset
    );
    if(IsValid(BucketSlotIndex)) {
        uint TileIndex = HashGrids_BucketTileIndexBuffer[BucketSlotIndex];
        if(IsValid(TileIndex)) {
            // Update tile timestamp and queue it up for update.
            HashGrids_TouchTile(TileIndex);
            uint CellIndex = HashGrids_GetCellIndex(TileIndex, CellOffset);
            uint CompactCellIndex = HashGrids_CellIndexToCompactCellIndex(CellIndex);
            // Clamp the outliers (due to inadequate light sampling)
            // Radiance = clamp(Radiance, 0, UB.II_SecondaryVertexRadianceClamping);
            // (temporary): use a fixed value (white) to update hash grids. Visualizing the 'hot' cells and tell them from hash grids that have not been updated.
            //Radiance = 1.f.xxx;
            HashGrids_AccumulateSamplesToCell(CompactCellIndex, Radiance, 1);
        }
    }
	// Bypass the hash grid cache for the probe update ray if required
    bool bBypass = false;
	float3 CurrentRadiance = UnpackUpdateRayRadianceFlag(RWScreenProbeUpdateRayRadianceBuffer[UpdateRayIndex], bBypass);
	// Bypass hash grid cache, directly transfer radiance from DI results
    if(bBypass) {
        RWScreenProbeUpdateRayRadianceBuffer[UpdateRayIndex] = PackUpdateRayRadianceFlag(CurrentRadiance + Radiance, true);
	}
}

// Hash grid cache update and filtering...

// Resolve probe update ray radiance results from hash grid cache
// Dispatched per shading point
[numthreads(WAVE_SIZE, 1, 1)]
void ResolveProbeUpdateRayRadianceFromCells (uint DispatchID : SV_DispatchThreadID)
{
    uint ShadingPointIndex = DispatchID;
	if(ShadingPointIndex >= RWScreenProbeUpdateRayHitShadingPointAllocator[0]) return ;
	int UpdateRayIndex = RWScreenProbeUpdateRayHitShadingPointListBuffer[ShadingPointIndex];
    uint BucketSlotIndex = INVALID_UINT;
    uint2 CellOffset;
    UnpackBucketSlotAndCellOffset(
        RWScreenProbeUpdateRayHitResolveBucketAndCellOffsetBuffer[UpdateRayIndex],
        BucketSlotIndex, CellOffset
    );
    if(IsValid(BucketSlotIndex)) {
        uint TileIndex = HashGrids_BucketTileIndexBuffer[BucketSlotIndex];
        if(IsValid(TileIndex)) {
            uint CellIndex  = HashGrids_GetCellIndex(TileIndex, CellOffset);
            float4 Radiance = HashGrids_GetFilteredRadiance(CellIndex);
            bool bBypass;
            float3 OldRadiance = UnpackUpdateRayRadianceFlag(RWScreenProbeUpdateRayRadianceBuffer[UpdateRayIndex], bBypass);
            if(!bBypass) {
                // Resolve radiance from hash grid cache if no bypass is specified
                float3 NewRadiance = Radiance.xyz + OldRadiance;
                uint2 Packed = PackUpdateRayRadianceFlag(NewRadiance, false);
                RWScreenProbeUpdateRayRadianceBuffer[UpdateRayIndex] = Packed;
            }
        }
    }
}

// Generate a cosine-weighted visibility ray for each unresolved surface hit.
[numthreads(WAVE_SIZE, 1, 1)]
void SampleIndirectRaysForUpdateRayHits (uint DispatchID : SV_DispatchThreadID) {
    uint ShadePointIndex = DispatchID;
    if(ShadePointIndex >= RWScreenProbeUpdateRayHitShadingPointAllocator[0]) return;
    uint UpdateRayIndex = RWScreenProbeUpdateRayHitShadingPointListBuffer[ShadePointIndex];

    RWIndirectUpdateRayOriginBuffer[ShadePointIndex] = 0;
    RWIndirectUpdateRayDirectionBuffer[ShadePointIndex] = 0;
    RWIndirectUpdateRayStateBuffer[ShadePointIndex] = 0;
    RWIndirectUpdateRayResultBuffer[ShadePointIndex] = MakePackedInvalidCachedHitMaterial();
    RWIndirectUpdateRayRadianceBuffer[ShadePointIndex] = PackUpdateRayRadianceFlag(0, true);

    bool bHit;
    float HitT = UnpackRayToTraceState(RWScreenProbeUpdateRayStateBuffer[UpdateRayIndex], bHit);
    CachedHitMaterial FirstMaterial = UnpackCachedHitMaterial(
        RWScreenProbeUpdateRayResultBuffer[UpdateRayIndex]);
    if(!bHit || !FirstMaterial.IsSurface()) return;

    float3 FirstDirection = RWScreenProbeUpdateRayDirectionBuffer[UpdateRayIndex];
    float3 FirstPosition = RWScreenProbeUpdateRayOriginBuffer[UpdateRayIndex] + FirstDirection * HitT;
    float3 Normal = FirstMaterial.Normal;
    FirstPosition = OffsetRayOrigin(FirstPosition, Normal);
    float3 Tangent, Bitangent;
    GetOrthoVectors(Normal, Tangent, Bitangent);
    Random R = MakeRandom(UpdateRayIndex * 747796405u + 2891336453u,
        UB.ProbeUpdateRaySampleSeed ^ 0x68bc21ebu);
    float3 LocalDirection = SampleLambert(FirstMaterial.Albedo, R.rand2());
    float Pdf = SampleLambertPDF(LocalDirection.z);
    if(Pdf <= 0) return;
    float3 IndirectDirection = normalize(LocalDirection.x * Tangent
        + LocalDirection.y * Bitangent + LocalDirection.z * Normal);

    RWIndirectUpdateRayOriginBuffer[ShadePointIndex] = FirstPosition;
    RWIndirectUpdateRayDirectionBuffer[ShadePointIndex] = IndirectDirection;
    RWIndirectUpdateRayResultBuffer[ShadePointIndex] = 0;
    RWIndirectUpdateRayRadianceBuffer[ShadePointIndex] = PackUpdateRayRadianceFlag(0, false);
}

// Locate second hits without allocating cache entries. A successful lookup
// refreshes the existing tile to keep indirectly used cache alive.
[numthreads(WAVE_SIZE, 1, 1)]
void LocateIndirectUpdateRayHitsInWorldCache (uint DispatchID : SV_DispatchThreadID) {
    uint ShadingPointIndex = DispatchID;
    if(ShadingPointIndex >= RWScreenProbeUpdateRayHitShadingPointAllocator[0]) return;
    int UpdateRayIndex = RWScreenProbeUpdateRayHitShadingPointListBuffer[ShadingPointIndex];
    RWScreenProbeUpdateRayHitResolveBucketAndCellOffsetBuffer[UpdateRayIndex] = INVALID_UINT;

    bool bHit;
    float HitT = UnpackRayToTraceState(RWScreenProbeUpdateRayStateBuffer[UpdateRayIndex], bHit);
    CachedHitMaterial HitMaterial = UnpackCachedHitMaterial(RWScreenProbeUpdateRayResultBuffer[UpdateRayIndex]);
    if(!bHit || !HitMaterial.IsSurface()) return;
    float3 HitDirection = RWScreenProbeUpdateRayDirectionBuffer[UpdateRayIndex];
    float3 HitPosition = RWScreenProbeUpdateRayOriginBuffer[UpdateRayIndex] + HitDirection * HitT;
    HitPosition = OffsetRayOrigin(HitPosition, HitMaterial.Normal);
    HashGridsKey Key = HashGrids_GetEntryKey(HitPosition, -HitDirection, HitT, HitMaterial.Normal);
    uint BucketSlotIndex = HashGrids_Find(Key.BucketHash);
    if(IsInvalid(BucketSlotIndex)) return;
    uint TileIndex = HashGrids_BucketTileIndexBuffer[BucketSlotIndex];
    if(IsInvalid(TileIndex) || TileIndex >= HashGrids_UB.MaxNumTiles) return;
    HashGrids_TouchTile(TileIndex);
    RWScreenProbeUpdateRayHitResolveBucketAndCellOffsetBuffer[UpdateRayIndex]
        = PackBucketSlotAndCellOffset(BucketSlotIndex, Key.CellOffset);
}

// Apply the first hit's Lambertian albedo to the second hit's radiance.
[numthreads(WAVE_SIZE, 1, 1)]
void AccumulateIndirectUpdateRayHits (uint DispatchID : SV_DispatchThreadID) {
    uint ShadePointIndex = DispatchID;
    if(ShadePointIndex >= RWScreenProbeUpdateRayHitShadingPointAllocator[0]) return;
    uint UpdateRayIndex = RWScreenProbeUpdateRayHitShadingPointListBuffer[ShadePointIndex];
    CachedHitMaterial FirstMaterial = UnpackCachedHitMaterial(
        RWScreenProbeUpdateRayResultBuffer[UpdateRayIndex]);
    if(!FirstMaterial.IsSurface()) return;

    bool bSecondBypass;
    float3 SecondRadiance = UnpackUpdateRayRadianceFlag(
        RWIndirectUpdateRayRadianceBuffer[ShadePointIndex], bSecondBypass);
    if(UB.NoSecondaryRadianceForWorldRadianceCache) return;
    float3 IndirectRadiance = max(FirstMaterial.Albedo * SecondRadiance, 0);
    if(dot(IndirectRadiance, 1.0f.xxx) <= 0) return;

    uint BucketSlotIndex = INVALID_UINT;
    uint2 CellOffset;
    UnpackBucketSlotAndCellOffset(
        RWScreenProbeUpdateRayHitResolveBucketAndCellOffsetBuffer[UpdateRayIndex],
        BucketSlotIndex, CellOffset);
    if(IsValid(BucketSlotIndex)) {
        uint TileIndex = HashGrids_BucketTileIndexBuffer[BucketSlotIndex];
        if(IsValid(TileIndex) && TileIndex < HashGrids_UB.MaxNumTiles) {
            HashGrids_TouchTile(TileIndex);
            uint CellIndex = HashGrids_GetCellIndex(TileIndex, CellOffset);
            uint CompactCellIndex = HashGrids_CellIndexToCompactCellIndex(CellIndex);
            // Add RGB to the direct-light sample without increasing its count.
            HashGrids_AccumulateSamplesToCell(CompactCellIndex, IndirectRadiance, 0);
        }
    }

    bool bBypass;
    float3 CurrentRadiance = UnpackUpdateRayRadianceFlag(
        RWScreenProbeUpdateRayRadianceBuffer[UpdateRayIndex], bBypass);
    if(bBypass) {
        RWScreenProbeUpdateRayRadianceBuffer[UpdateRayIndex]
            = PackUpdateRayRadianceFlag(CurrentRadiance + IndirectRadiance, true);
    }
}

groupshared uint SharedProbeSampleCounts[TILE_SIZE * TILE_SIZE];
[numthreads(WAVE_SIZE, 1, 1)]
void UpdateScreenProbesAndCache (uint GroupID : SV_GroupID, uint LocalID : SV_GroupThreadID) {
    uint SpawnListIndex = GroupID;
    uint SpawnListCount = RWScreenProbeSpawnCount[0];
    if(SpawnListIndex >= SpawnListCount) return;

    // Clear the shared memory for later ray radiance accumulation
    ScreenProbeHeader Header = UnpackProbeHeader(RWScreenProbeSpawnListBuffer[SpawnListIndex]);
    uint2 ProbePixelCoords = Header.PixelCoords;
    CameraParameters C = GetActiveCamera();
    float2 ProbeUV = (ProbePixelCoords + 0.5f) * C.InvFilmDimensions;
    float  ProbeReversedZDepth = G_Depth.SampleLevel(PointEdgeSampler, ProbeUV, 0).x;
    float  ProbeLinearDepth = ReversedZDepthToLinearDepth(C, ProbeReversedZDepth);
    float3 ProbeRenderPos = G_RenderPosition.Load(uint3(ProbePixelCoords, 0)).xyz;
    float3 ProbeNormal = normalize(G_Normal.SampleLevel(PointEdgeSampler, ProbeUV, 0).xyz * 2 - 1);
    float3 ProbeTangent, ProbeBitangent;
    GetOrthoVectors(ProbeNormal, ProbeTangent, ProbeBitangent);
    uint2 TileIndex = Header.PixelCoords / TILE_SIZE;
    for(uint BaseTexelIndex = 0; BaseTexelIndex < TILE_TEXEL_COUNT; BaseTexelIndex += WAVE_SIZE) {
        uint TexelIndex = BaseTexelIndex + LocalID;
        SharedProbeBlendedRadiance[TexelIndex] = 0;
        SharedProbeSampleCounts[TexelIndex] = 0;
    }
    uint PackedReprojectedProbeHeader = RWTileScreenProbeHeaderTexture[TileIndex];
    ScreenProbeHeader ReprojectedProbe = UnpackProbeHeader(PackedReprojectedProbeHeader);
    bool bReprojectedProbeValid = ReprojectedProbe.bValid;
    uint2 ReprojectedProbeIndex = ReprojectedProbe.PixelCoords / TILE_SIZE;
    float2 ReprojectedProbeUV = (ReprojectedProbe.PixelCoords + 0.5f) * C.InvFilmDimensions;

    GroupMemoryBarrierWithGroupSync();

    float SumRayWeight = 0;
    float4 SumRayResult = 0;


    // Accumulate radiance from traced update rays
    uint ProbeUpdateRayBase = RWScreenProbeUpdateRayOffsetsBuffer[SpawnListIndex];
    uint UpdateRayCount = RWScreenProbeUpdateRayCountsBuffer[SpawnListIndex];
    
#ifdef DEBUG_OUTPUT_TRACED_RAY
    {
        uint2 DebugTileIndex = UB.DebugProbeTile; // cvar-selectable: r.diffuse_indirect_lighting.debug.probe_tile
        if(UB.DebugProbeTileEnabled != 0 && UpdateRayCount > 0 && all(TileIndex == DebugTileIndex)) {
            // Clear the dump slots written below (dirs[0..192) + states[0..64)
            // + states[100..164)) so stale values from a previous dump frame
            // never leak into the readback (the backing buffers are persistent).
            for(uint DbgClear = LocalID; DbgClear < 192u; DbgClear += WAVE_SIZE) {
                RWDebugTracedRayDirections[DbgClear] = 0.f.xxx;
            }
            for(uint DbgClearS = LocalID; DbgClearS < 64u; DbgClearS += WAVE_SIZE) {
                RWDebugTracedRayStates[DbgClearS] = 0u;
            }
            for(uint DbgClearS2 = 100u + LocalID; DbgClearS2 < 164u; DbgClearS2 += WAVE_SIZE) {
                RWDebugTracedRayStates[DbgClearS2] = 0u;
            }
            GroupMemoryBarrierWithGroupSync();
            if(WaveIsFirstLane()) {
                RWDebugTracedRaysCount[0] = UpdateRayCount;
                RWDebugTracedRayDirections[251] = float3(-12345.0f, 678.0f, 0.0f); // magic: dump ran this frame
                RWDebugTracedRayDirections[253] = float3(asfloat(UB.FrameIndex), 0.0f, 0.0f); // freshness stamp
                RWDebugTracedRayDirections[248] = ProbeRenderPos + View.SnapPosition; // The dump is in the world space
                RWDebugTracedRayDirections[249] = ProbeNormal;
                RWDebugTracedRayDirections[250] = float3(ProbePixelCoords.x, ProbePixelCoords.y, ProbeLinearDepth);
            }
            for(int BaseRayRank = 0; BaseRayRank < UpdateRayCount; BaseRayRank += WAVE_SIZE) {
                uint RayRank = BaseRayRank + LocalID;
                uint RayIndex = ProbeUpdateRayBase + RayRank;
                if(RayRank < UpdateRayCount) {
                    CachedHitMaterial CM = UnpackCachedHitMaterial(RWScreenProbeUpdateRayResultBuffer[RayIndex]);
                    bool bBypassDbg;
                    float3 RayRadianceDbg = UnpackUpdateRayRadianceFlag(RWScreenProbeUpdateRayRadianceBuffer[RayIndex], bBypassDbg);
                    float3 RayWorldDirDbg = RWScreenProbeUpdateRayDirectionBuffer[RayIndex];
                    float3 RayLocalDirDbg = float3(dot(RayWorldDirDbg, ProbeTangent), dot(RayWorldDirDbg, ProbeBitangent), dot(RayWorldDirDbg, ProbeNormal));
                    float2 OctUVDbg = UnitVectorToHemiOctahedron01A(RayLocalDirDbg);
                    uint2 TexelDbg = clamp(uint2(OctUVDbg * TILE_SIZE), 0u, TILE_SIZE - 1u);
                    uint Slot = TexelDbg.x + TexelDbg.y * TILE_SIZE;
                    RWDebugTracedRayOrigins[Slot] = ProbeRenderPos + View.SnapPosition;
                    RWDebugTracedRayStates[Slot] = RWScreenProbeUpdateRayStateBuffer[RayIndex];
                    RWDebugTracedRayDirections[Slot] = RayWorldDirDbg;
                    RWDebugTracedRayDirections[64 + Slot] = CM.Normal;
                    RWDebugTracedRayDirections[128 + Slot] = RayRadianceDbg;
                    RWDebugTracedRayStates[100 + Slot] = CM.HitType | (bBypassDbg ? 0x200u : 0u);
                }
            }
        }
    }
#endif
    // Assume UpdateRayCount is a multiple of WAVE_SIZE, which is guaranteed by the previous shaders
    for(uint BaseRayRank = 0; BaseRayRank < UpdateRayCount; BaseRayRank += WAVE_SIZE) {
        uint RayRank = BaseRayRank + LocalID;
        uint RayIndex = ProbeUpdateRayBase + RayRank;
        bool bBypass;
        // The hit distance is stored in RWScreenProbeUpdateRayStateBuffer[RayIndex]
        bool bHit;
        float4 RayResult = 
            float4(
                UnpackUpdateRayRadianceFlag(RWScreenProbeUpdateRayRadianceBuffer[RayIndex], bBypass),
                UnpackRayToTraceState(RWScreenProbeUpdateRayStateBuffer[RayIndex], bHit)
            );
        float RayInvPdf = RWScreenProbeUpdateRayInvPdfBuffer[RayIndex];
        bool bValid = RayInvPdf > 0 && RayResult.w > 0;
        if(bValid) {
            float3 RayWorldDirection = RWScreenProbeUpdateRayDirectionBuffer[RayIndex];
            float3 RayLocalDirection = float3(
                dot(RayWorldDirection, ProbeTangent),
                dot(RayWorldDirection, ProbeBitangent),
                dot(RayWorldDirection, ProbeNormal)
            );
            float3 RayRadiance = RayResult.xyz;
            float2 RayOctahedronUV = UnitVectorToHemiOctahedron01A(RayLocalDirection);
            uint2 RayTexelCoords = clamp(uint2(RayOctahedronUV * TILE_SIZE), 0u.xx, (TILE_SIZE - 1).xx);
            uint RayTexelIndex = RayTexelCoords.x + RayTexelCoords.y * TILE_SIZE;
            InterlockedAdd(SharedProbeBlendedRadiance[RayTexelIndex].x, QuantilizeRadiance(RayRadiance.x));
            InterlockedAdd(SharedProbeBlendedRadiance[RayTexelIndex].y, QuantilizeRadiance(RayRadiance.y));
            InterlockedAdd(SharedProbeBlendedRadiance[RayTexelIndex].z, QuantilizeRadiance(RayRadiance.z));
            InterlockedAdd(SharedProbeBlendedRadiance[RayTexelIndex].w, QuantilizeRadiance(RayResult.w));
            InterlockedAdd(SharedProbeSampleCounts[RayTexelIndex], 1);
            SumRayWeight += RayInvPdf;
            SumRayResult += RayResult * RayInvPdf;
        }
    }

    SumRayWeight = WaveActiveSum(SumRayWeight);
    SumRayResult = WaveActiveSum(SumRayResult);
    float4 AverageRayResult = SumRayResult / max(SumRayWeight, 1e-8f);
    
    // if(WaveIsFirstLane() && AverageRayResult.w < 0.01f) printf("AvgRayResult: %.3f %.3f %.3f %.3f, cnt: %d, Alloc: %d\n", AverageRayResult.x, AverageRayResult.y, AverageRayResult.z, AverageRayResult.w, UpdateRayCount, RWScreenProbeUpdateRayAllocator[0]);

    AverageRayResult.w = max(AverageRayResult.w, 0.01f); // Increase stability

    GroupMemoryBarrierWithGroupSync();

    float4 BackupRayResult = AverageRayResult;

    // Decode new radiance values and update
    uint2 CacheMatches = RWScreenProbeSpawnCacheMatchesBuffer[SpawnListIndex];
    uint ProbeToEvictCacheEntryIndex = CacheMatches.x;
    uint ProbeToUpdateCacheEntryIndex = CacheMatches.y;

    if(bReprojectedProbeValid && IsInvalid(ProbeToEvictCacheEntryIndex)) {
        float3 ReprojectedProbeRenderPos = G_RenderPosition.Load(uint3(ReprojectedProbe.PixelCoords, 0)).xyz;
        float3 ReprojectedProbeNormal = normalize(G_Normal.SampleLevel(PointEdgeSampler, ReprojectedProbeUV, 0).rgb * 2 - 1);

        // The reprojected probe have to be allocated a new cache entry
        // Try to allocate a new cache entry
        uint CacheEntryIndex = INVALID_UINT;
        if(WaveIsFirstLane()) {
            uint QueueIndex = 0;
            InterlockedAdd(RWScreenProbeCacheMRUQueueEntryAllocator[0], 1, QueueIndex);
            if(QueueIndex < UB.TileCount) {
                // Use the oldest elements in the MRU queue first.
                CacheEntryIndex = RWScreenProbeCacheMRUQueueBuffer[UB.TileCount - QueueIndex - 1];
                // Write metadata
                CacheEntryData NewCacheEntry = (CacheEntryData)0;
                NewCacheEntry.bAlive = true;
                NewCacheEntry.RenderPosition = ReprojectedProbeRenderPos;
                NewCacheEntry.Normal = ReprojectedProbeNormal;
                RWScreenProbeCacheDataBuffer[CacheEntryIndex] 
                    = PackCacheEntry(NewCacheEntry);
            }
        }
        CacheEntryIndex = WaveReadLaneFirst(CacheEntryIndex);
        if(IsValid(CacheEntryIndex)) {
            // Allocated cache entry to be written to later.
            ProbeToEvictCacheEntryIndex = CacheEntryIndex;
        }
    }

    for(uint BaseTexelIndex = 0; BaseTexelIndex < TILE_TEXEL_COUNT; BaseTexelIndex += WAVE_SIZE) {
        uint TexelIndex = BaseTexelIndex + LocalID;
        uint2 TexelCoords = uint2(TexelIndex % TILE_SIZE, TexelIndex / TILE_SIZE);
        uint2 AtlasTexelCoords = TileIndex * TILE_SIZE + TexelCoords;
        uint4 NewRadianceQuantized = SharedProbeBlendedRadiance[TexelIndex];
        uint   SampleCount = SharedProbeSampleCounts[TexelIndex];
        float4 NewRadiance = RecoverRadiance(NewRadianceQuantized) / float(max(SampleCount, 1));
        if(SampleCount == 0) {
            NewRadiance = BackupRayResult;
        }
        // Temporal blending with the reconstructed radiance from previous frames.
        if (Header.bTemporalBlendable || UpdateRayCount == 0)
        {
            float4 ReconstructedRadiance = RWScreenProbeReconstructedRadianceDepthTexture[AtlasTexelCoords];
            float lumaA = RadianceToLuminance(NewRadiance.xyz);
            float lumaB = RadianceToLuminance(ReconstructedRadiance.xyz);

            // Shadow-preserving biased temporal hysteresis (inspired by: https://www.youtube.com/watch?v=WzpLWzGvFK4&t=630s)
            float temporal_blend = Squared(clamp(max(lumaA - lumaB - min(lumaA, lumaB), 0.0f) / max(max(lumaA, lumaB), 1e-4f), 0.0f, 0.95f));
            // If no any update rays are available this frame, simply copy the previous radiance
            if(UpdateRayCount == 0) {
                temporal_blend = 1.0f;
            }
            NewRadiance = lerp(NewRadiance, ReconstructedRadiance, temporal_blend);
        }

        // Write radiance values of the reprojected probe from previous frame to the evicted cache entry (if any)
        if(bReprojectedProbeValid) {
            if(ProbeToEvictCacheEntryIndex != INVALID_UINT) {
                // Have to evict a cache entry (replaced by the reprojected probe)
                uint2 CacheAtlasIndex = uint2(
                    ProbeToEvictCacheEntryIndex % UB.TileDimensions.x,
                    ProbeToEvictCacheEntryIndex / UB.TileDimensions.x
                );
                uint2 CacheAtlasBaseCoords = CacheAtlasIndex * TILE_SIZE;
                uint2 ProbeAtlasBaseCoords = ReprojectedProbeIndex * TILE_SIZE;
                // Copy the reprojected probe to the cache entry
                uint2 CacheAtlasTexelCoords = CacheAtlasBaseCoords + TexelCoords;
                uint2 ProbeAtlasTexelCoords = ProbeAtlasBaseCoords + TexelCoords;
                RWScreenProbeCacheRadianceDepthTexture[CacheAtlasTexelCoords] = 
                    RWScreenProbeRadianceDepthTexture[ProbeAtlasTexelCoords];
            } else {
                // This should never happen if cache has not been overflown
            }
        }

        // Update the closest cache entry to the current probe (if any)
        if(ProbeToUpdateCacheEntryIndex != INVALID_UINT) {
            // Update an existing cache entry
            uint2 CacheAtlasIndex = uint2(
                ProbeToUpdateCacheEntryIndex % UB.TileDimensions.x,
                ProbeToUpdateCacheEntryIndex / UB.TileDimensions.x
            );
            uint2 CacheAtlasBaseCoords = CacheAtlasIndex * TILE_SIZE;
            uint2 CacheAtlasTexelCoords = CacheAtlasBaseCoords + TexelCoords;
            RWScreenProbeCacheRadianceDepthTexture[CacheAtlasTexelCoords] = NewRadiance;
        }

        // Update foreground radiance weight atlas
        RWScreenProbeRadianceDepthTexture[AtlasTexelCoords] = NewRadiance;
    }

    if(WaveIsFirstLane()) {
        // Finally, update the header for indexing the newly spawned probe
        RWTileScreenProbeHeaderTexture[TileIndex] = PackProbeHeader(Header);
    }
}

[numthreads(TILE_SIZE, TILE_SIZE, 1)]
void FilterScreenProbes(uint2 GroupID : SV_GroupID, uint2 LocalID : SV_GroupThreadID)
{
    uint2 TileIndex = GroupID;
    uint2 AtlasTexelCoords = TileIndex * TILE_SIZE + LocalID;
    ScreenProbeHeader Header = UnpackProbeHeader(TileScreenProbeHeaderTexture.Load(int3(TileIndex, 0)));
    if(!Header.bValid) {
        return;
    }
    CameraParameters C = GetActiveCamera();
    float2 ProbeUV = (Header.PixelCoords + 0.5f) * C.InvFilmDimensions;
    float  ProbeReversedZDepth = G_Depth.SampleLevel(PointEdgeSampler, ProbeUV, 0).x;
    float3 ProbeNormal = normalize(G_Normal.SampleLevel(PointEdgeSampler, ProbeUV, 0).xyz * 2 - 1);
    float  ProbeLinearDepth = ReversedZDepthToLinearDepth(C, ProbeReversedZDepth);
    float3 ProbeRenderPos = G_RenderPosition.Load(uint3(Header.PixelCoords, 0)).xyz;
    
    float  SearchSize = ProbeLinearDepth * UB.ProbeReprojectionSearchSize * max(C.FilmPixelWorldSize.x, C.FilmPixelWorldSize.y);
    float3 ProbeTangent, ProbeBitangent;
    GetOrthoVectors(ProbeNormal, ProbeTangent, ProbeBitangent);
#ifdef FIRST_PASS_VERTICAL_FILTER_DIRECTION
    float4 SelfRadianceDepth = RWScreenProbeRadianceDepthTexture[AtlasTexelCoords];
#else
    float4 SelfRadianceDepth = RWScreenProbeVerticalFilteredRadianceDepthTexture[AtlasTexelCoords];
#endif 
    float2 ProbeTexelUV = (LocalID + 0.5f) / TILE_SIZE;
    float3 LocalTexelDirection = HemiOctahedron01ToUnitVectorA(ProbeTexelUV);
    float3 WorldTexelDirection = LocalTexelDirection.x * ProbeTangent + LocalTexelDirection.y * ProbeBitangent + LocalTexelDirection.z * ProbeNormal;
    float4 SumRadianceDepth = SelfRadianceDepth;
    float  CurrentHitDistance = SelfRadianceDepth.w;
    float  SumWeight = 1.0f;

    float RelaxFactor = 1.f;
    if(!Header.bTemporalBlendable || Header.bNeedFiltering) {
        RelaxFactor = 2.f; // More aggressive search for non-temporal-blendable & filtering required probes
    }

    const int RADIUS = 2;
    const int SIZE   = (RADIUS << 1);

    if(UB.EnableSpatialProbeFiltering != 0)
    for (int i = 0; i < SIZE; ++i)
    {
        int  Sign = (i & 1) ? -1 : 1;
        int  Step = Sign * ((i >> 1) + 1);
#ifdef FIRST_PASS_VERTICAL_FILTER_DIRECTION
        int2 FilterDirection = int2(0, 1);
#else
        int2 FilterDirection = int2(1, 0);
#endif
        uint PackedDestHeader = FindClosestScreenProbe(Header.PixelCoords, Step * FilterDirection);
        ScreenProbeHeader DestHeader = UnpackProbeHeader(PackedDestHeader);
        if (!DestHeader.bValid)
        {
            continue;   // invalid probe
        }
        float2 DestProbeUV = (DestHeader.PixelCoords + 0.5f) * C.InvFilmDimensions;
        float  DestProbeReversedZDepth = G_Depth.SampleLevel(PointEdgeSampler, DestProbeUV, 0).x;
        float  DestProbeLinearDepth = ReversedZDepthToLinearDepth(C, DestProbeReversedZDepth);
        float3 DestProbeRenderPos = G_RenderPosition.Load(uint3(DestHeader.PixelCoords, 0)).xyz;
        float3 DestProbeNormal = normalize(G_Normal.SampleLevel(PointEdgeSampler, DestProbeUV, 0).xyz * 2 - 1);

        if (abs(dot(ProbeRenderPos - DestProbeRenderPos, ProbeNormal)) > SearchSize * RelaxFactor || dot(WorldTexelDirection, DestProbeNormal) < 0.0f)
        {
            continue;   // oriented hemispheres do not overlap
        }

        float3 DestProbeTangent, DestProbeBitangent;
        GetOrthoVectors(DestProbeNormal, DestProbeTangent, DestProbeBitangent);
        float3 DestProbeLocalDirection = float3(
            dot(WorldTexelDirection, DestProbeTangent),
            dot(WorldTexelDirection, DestProbeBitangent),
            dot(WorldTexelDirection, DestProbeNormal)
        );
        float2 DestProbeTexelUV = UnitVectorToHemiOctahedron01A(DestProbeLocalDirection);
        uint2 DestProbeTexelCoords = DestProbeTexelUV * TILE_SIZE;
        uint2 DestProbeTileIndex = DestHeader.PixelCoords / TILE_SIZE;
        uint2 DestProbeAtlasTexelCoords = DestProbeTileIndex * TILE_SIZE + DestProbeTexelCoords;
#ifdef FIRST_PASS_VERTICAL_FILTER_DIRECTION
        float4 DestProbeRadianceDepth = RWScreenProbeRadianceDepthTexture[DestProbeAtlasTexelCoords];
#else
        float4 DestProbeRadianceDepth = RWScreenProbeVerticalFilteredRadianceDepthTexture[DestProbeAtlasTexelCoords];
#endif
        float3 HitPosition = DestProbeRadianceDepth.w * WorldTexelDirection + DestProbeRenderPos;
        float3 ReprojectedDirection = HitPosition - ProbeRenderPos;
        float  HitDistance = length(ReprojectedDirection) + 1e-5f;
        ReprojectedDirection /= HitDistance;
        if(dot(ReprojectedDirection, WorldTexelDirection) < 0.99f) {
            continue;   // skip probes with high angle error after reprojection
        }
        float  ClampedHitDistance = min(HitDistance, CurrentHitDistance);

        float RelativeDepthDifference = abs(ProbeLinearDepth - DestProbeLinearDepth) / max(ProbeLinearDepth, DestProbeLinearDepth);
        float Weight = exp(-2000 * RelativeDepthDifference * RelativeDepthDifference); // From lumen

        SumRadianceDepth += Weight * float4(DestProbeRadianceDepth.rgb, ClampedHitDistance);
        SumWeight += Weight;

        CurrentHitDistance = SumRadianceDepth.w / SumWeight;
    }

#ifdef FIRST_PASS_VERTICAL_FILTER_DIRECTION
    RWScreenProbeVerticalFilteredRadianceDepthTexture[AtlasTexelCoords] = SumRadianceDepth / SumWeight;
#else
    RWScreenProbeFilteredRadianceDepthTexture[AtlasTexelCoords] = SumRadianceDepth / SumWeight;
#endif
}


[numthreads(TILE_SIZE, TILE_SIZE, 1)]
void WriteBackFilteredScreenProbes(uint2 GroupID : SV_GroupID, uint2 LocalID : SV_GroupThreadID)
{
    uint2 TileIndex = GroupID;
    uint2 AtlasTexelCoords = TileIndex * TILE_SIZE + LocalID;
    ScreenProbeHeader Header = UnpackProbeHeader(RWTileScreenProbeHeaderTexture[TileIndex]);
    if(!Header.bValid) {
        return;
    }
    
    // TODO this seems to be causing a lot quality downgrade...
    if(!Header.bTemporalBlendable && Header.bNeedFiltering) { // A strict condition for spatially-reused radiance to be written back (for temporal reuse)
        // Write back filtered radiance to foreground for faster convergence
        RWScreenProbeRadianceDepthTexture[AtlasTexelCoords] = RWScreenProbeFilteredRadianceDepthTexture[AtlasTexelCoords];
    }
}

// A scan-sum is performed on RWScreenProbeCacheMRUFlagBuffer (in external shaders)
// Results are accumulated into RWScreenProbeCacheMRUFlagPrefixSumBuffer

// Update MRU queue, putting recently used entries to the front
[numthreads(WAVE_SIZE, 1, 1)]
void UpdateScreenProbeCacheMRUQueue (uint DispatchID : SV_DispatchThreadID) {
    uint QueueIndex = DispatchID;
    if(QueueIndex >= UB.TileCount) return;
    uint Element = RWScreenProbeCacheMRUQueueBuffer[QueueIndex];
    uint Flag = RWScreenProbeCacheMRUFlagBuffer[QueueIndex];
    uint PrefixSum = RWScreenProbeCacheMRUFlagPrefixSumBuffer[QueueIndex];
    if(Flag) {
        RWScreenProbeCacheUpdatedMRUQueueBuffer[PrefixSum - 1] = Element;
        // Reset the flag for next frame
        RWScreenProbeCacheMRUFlagBuffer[QueueIndex] = 0;
    } else {
        uint AllSum = RWScreenProbeCacheMRUFlagPrefixSumBuffer[UB.TileCount - 1];
        uint Rank = QueueIndex - PrefixSum;
        RWScreenProbeCacheUpdatedMRUQueueBuffer[AllSum + Rank] = Element;
    }
}

RWTexture2D<uint> RWInTileScreenProbeHeaderTexture;
RWTexture2D<uint> RWOutTileScreenProbeHeaderTexture;

// Update the mips of RWTileScreenProbeHeaderTexture
[numthreads(TILE_SIZE, TILE_SIZE, 1)]
void MakeTileScreenProbeHeaderIndex(uint2 DispatchID : SV_DispatchThreadID)
{
    uint2 Dimensions;
    RWInTileScreenProbeHeaderTexture.GetDimensions(Dimensions.x, Dimensions.y);

    if (any((DispatchID << 1) >= Dimensions))
    {
        return; // out of bounds
    }

    uint PackedHeader = INVALID_UINT;

    // Here, we look for a valid probe in the 2x2 region from the upper mip in
    // order to populate the lower mips with as many valid probes as possible.
    for (uint y = 0; y < 2; ++y)
    {
        for (uint x = 0; x < 2; ++x)
        {
            uint2 PixelCoords = (DispatchID << 1) + uint2(x, y);
            PackedHeader = (all(PixelCoords < Dimensions) ? RWInTileScreenProbeHeaderTexture[PixelCoords] : INVALID_UINT);
            if (IsValid(PackedHeader)) break;
        }

        if (IsValid(PackedHeader)) break;
    }

    RWOutTileScreenProbeHeaderTexture[DispatchID] = PackedHeader;
}

void WriteScreenProbeSHCoefficients (uint2 ProbeIndex, float3 SHCoefficients[9]) {
    float4 R1 = float4(SHCoefficients[1].x, SHCoefficients[2].x, SHCoefficients[3].x, SHCoefficients[4].x);
    float4 R2 = float4(SHCoefficients[5].x, SHCoefficients[6].x, SHCoefficients[7].x, SHCoefficients[8].x);
    float4 G1 = float4(SHCoefficients[1].y, SHCoefficients[2].y, SHCoefficients[3].y, SHCoefficients[4].y);
    float4 G2 = float4(SHCoefficients[5].y, SHCoefficients[6].y, SHCoefficients[7].y, SHCoefficients[8].y);
    float4 B1 = float4(SHCoefficients[1].z, SHCoefficients[2].z, SHCoefficients[3].z, SHCoefficients[4].z);
    float4 B2 = float4(SHCoefficients[5].z, SHCoefficients[6].z, SHCoefficients[7].z, SHCoefficients[8].z);
    float3 RGB0 = SHCoefficients[0];
    RWScreenProbeIrradianceTexture[ProbeIndex].xyz = RGB0;
    RWScreenProbeSHCoefficientsRTexture[ProbeIndex] = R1;
    RWScreenProbeSHCoefficientsRTexture[ProbeIndex + int2(UB.TileDimensions.x, 0)] = R2;
    RWScreenProbeSHCoefficientsBTexture[ProbeIndex] = B1;
    RWScreenProbeSHCoefficientsBTexture[ProbeIndex + int2(UB.TileDimensions.x, 0)] = B2;
    RWScreenProbeSHCoefficientsGTexture[ProbeIndex] = G1;
    RWScreenProbeSHCoefficientsGTexture[ProbeIndex + int2(UB.TileDimensions.x, 0)] = G2;
}

void GetScreenProbeSHCoefficients (uint2 ProbeIndex, out float3 ProbeSH[9]) {
    float4 R1 = RWScreenProbeSHCoefficientsRTexture[ProbeIndex];
    float4 R2 = RWScreenProbeSHCoefficientsRTexture[ProbeIndex + int2(UB.TileDimensions.x, 0)];
    float4 G1 = RWScreenProbeSHCoefficientsGTexture[ProbeIndex];
    float4 G2 = RWScreenProbeSHCoefficientsGTexture[ProbeIndex + int2(UB.TileDimensions.x, 0)];
    float4 B1 = RWScreenProbeSHCoefficientsBTexture[ProbeIndex];
    float4 B2 = RWScreenProbeSHCoefficientsBTexture[ProbeIndex + int2(UB.TileDimensions.x, 0)];
    float3 RGB0 = RWScreenProbeIrradianceTexture[ProbeIndex].xyz;
    ProbeSH[0] = RGB0;
    ProbeSH[1] = float3(R1.x, G1.x, B1.x);
    ProbeSH[2] = float3(R1.y, G1.y, B1.y);
    ProbeSH[3] = float3(R1.z, G1.z, B1.z);
    ProbeSH[4] = float3(R1.w, G1.w, B1.w);
    ProbeSH[5] = float3(R2.x, G2.x, B2.x);
    ProbeSH[6] = float3(R2.y, G2.y, B2.y);
    ProbeSH[7] = float3(R2.z, G2.z, B2.z);
    ProbeSH[8] = float3(R2.w, G2.w, B2.w);
}

[numthreads(WAVE_SIZE, 1, 1)]
void ComputeScreenProbeSHCoefficients (uint2 GroupID : SV_GroupID, uint LocalID : SV_GroupThreadID) {
    uint2 TileIndex = GroupID;
    ScreenProbeHeader Header = UnpackProbeHeader(RWTileScreenProbeHeaderTexture[TileIndex]);
    if(!Header.bValid) return;
    CameraParameters C = GetActiveCamera();
    float2 ProbeUV = (Header.PixelCoords + 0.5f) * C.InvFilmDimensions;
    float3 ProbeNormal = normalize(G_Normal.SampleLevel(PointEdgeSampler, ProbeUV, 0).rgb * 2 - 1);
    float3 ProbeTangent, ProbeBitangent;
    GetOrthoVectors(ProbeNormal, ProbeTangent, ProbeBitangent);

    uint2 ProbeAtlasBaseCoords = TileIndex * TILE_SIZE;

    // Clear SH coefficients
    float3 SHCoefficients[9];
    [unroll] for(uint i = 0; i < 9; i++) {
        SHCoefficients[i] = 0;
    }

    // Accumulate SH coefficients
    for(uint BaseTexelIndex = 0; BaseTexelIndex < TILE_TEXEL_COUNT; BaseTexelIndex += WAVE_SIZE) {
        uint TexelIndex = BaseTexelIndex + LocalID;
        uint2 TexelCoords = uint2(TexelIndex % TILE_SIZE, TexelIndex / TILE_SIZE);
        uint2 AtlasTexelCoords = ProbeAtlasBaseCoords + TexelCoords;
        float4 RadianceDepth = RWScreenProbeFilteredRadianceDepthTexture[AtlasTexelCoords];
        float3 Radiance = RadianceDepth.xyz;
        float2 TexelUV = (float2(TexelCoords) + 0.5f) / TILE_SIZE;
        float3 LocalTexelDirection = HemiOctahedron01ToUnitVectorA(TexelUV);
        float3 ProbeWorldTexelDirection = 
            LocalTexelDirection.x * ProbeTangent 
            + LocalTexelDirection.y * ProbeBitangent
            + LocalTexelDirection.z * ProbeNormal;
        
        float AreaCorrectionFactor = 1.f;
        // float Weight = AreaCorrectionFactor * (TWO_PI / TILE_TEXEL_COUNT);
        // Accumulate SH coefficients
        float  Coefficients[9];
        SH_GetCoefficients(ProbeWorldTexelDirection, Coefficients);
        float AreaCorrection = 1.f;
        for(int i = 0; i < 9; i++) {
            SHCoefficients[i] += Coefficients[i] * Radiance * AreaCorrection;
        }
    }
    // Write SH coefficients
    for(uint i = 0; i<9; i++) {
        // Multiply by TWO_PI to monte-carlo integrate to retrieve the coefficients
        // (TWO_PI: Hemispherical integration)
        SHCoefficients[i] = WaveActiveSum(SHCoefficients[i]) * (1.f / TILE_TEXEL_COUNT) * TWO_PI;
    }
    if(WaveIsFirstLane()) {
        WriteScreenProbeSHCoefficients(TileIndex, SHCoefficients);
    }
}

// Modified from GI1.0
// Evaluates the irradiance from the probe's SH representation using a bent cone.
float3 ProbeIntegrateBentCone(float3 Normal, float AO, uint2 TileIndex)
{
    float ClampedCosineSH[9];
    SH_GetCoefficients_ClampedCosine_Cone(Normal, acos(sqrt(saturate(1.0f - AO))), ClampedCosineSH);

    float3 Irradiance = float3(0.0f, 0.0f, 0.0f);
    float3 ProbeSH[9];
    GetScreenProbeSHCoefficients(TileIndex, ProbeSH);
    for (uint i = 0; i < 9; ++i)
    {
        Irradiance += ClampedCosineSH[i] * ProbeSH[i];
    }

    return max(Irradiance, 0.0f);
}

[numthreads(TILE_SIZE, TILE_SIZE, 1)]
void ComputeDiffuseIndirectLighting(uint2 GroupID : SV_GroupID, uint2 LocalID : SV_GroupThreadID)
{
    uint2 PixelCoords = GroupID * TILE_SIZE + LocalID;
    CameraParameters C = GetActiveCamera();
    if (any(PixelCoords >= C.FilmDimensions)) return;
    float  ReversedZDepth = G_Depth.Load(uint3(PixelCoords, 0)).x;
    float3 Normal         = normalize(G_Normal.Load(uint3(PixelCoords, 0)).xyz * 2 - 1);
    if (ReversedZDepth == 0)
    {
        RWDiffuseIndirectLightingTexture[PixelCoords] = 0;
        return; 
    }
    float LinearDepth = ReversedZDepthToLinearDepth(C, ReversedZDepth);
    float3 RenderPosition = G_RenderPosition.Load(uint3(PixelCoords, 0)).xyz;
    float  SearchSize = LinearDepth * UB.ProbeReprojectionSearchSize
            * max(C.FilmPixelWorldSize.x, C.FilmPixelWorldSize.y);

    uint4 NearbyProbes;   // locate nearby probes for interpolation

        NearbyProbes.x = FindClosestScreenProbe(PixelCoords);

    if (IsInvalid(NearbyProbes.x))
    {
        RWDiffuseIndirectLightingTexture[PixelCoords] = float4(0.0f, 0.0f, 0.0f, 1.0f);
        return; // couldn't find any nearby probe...
    }

    ScreenProbeHeader MajorHeader = UnpackProbeHeader(NearbyProbes.x);
    int2 PixelProbeOffset = int2(PixelCoords.x < MajorHeader.PixelCoords.x ? -1 : 1, PixelCoords.y < MajorHeader.PixelCoords.y ? -1 : 1);

    NearbyProbes.y = FindClosestScreenProbe(PixelCoords, int2(PixelProbeOffset.x, 0));
    NearbyProbes.z = FindClosestScreenProbe(PixelCoords, int2(0, PixelProbeOffset.y));
    NearbyProbes.w = FindClosestScreenProbe(PixelCoords, PixelProbeOffset);

    if (NearbyProbes.y == NearbyProbes.x) NearbyProbes.y = INVALID_UINT;
    if (NearbyProbes.z == NearbyProbes.y || NearbyProbes.z == NearbyProbes.x) NearbyProbes.z = INVALID_UINT;
    if (NearbyProbes.w == NearbyProbes.z || NearbyProbes.w == NearbyProbes.y 
    || NearbyProbes.w == NearbyProbes.x) NearbyProbes.w = INVALID_UINT;

    float4 NearbyProbeWeights = 0;  // calculate per-probe blending weights

    float DistantProbeNormalFadeBegin = 2e2f;
    float DistantProbeNormalFadeEnd   = 1e4f;

    for (uint i = 0; i < 4; i++)
    {
        ScreenProbeHeader Header = UnpackProbeHeader(NearbyProbes[i]);
        if (Header.bValid)
        {
            float2 ProbeUV    = (Header.PixelCoords + 0.5f) * C.InvFilmDimensions;
            float  ProbeReversedZDepth = G_Depth.Load(int3(Header.PixelCoords, 0)).x;
            float  ProbeLinearDepth = ReversedZDepthToLinearDepth(C, ProbeReversedZDepth);
            float3 ProbeRenderPosition  = G_RenderPosition.Load(uint3(Header.PixelCoords, 0)).xyz;
            float3 ProbeNormal = normalize(G_Normal.Load(int3(Header.PixelCoords, 0)).xyz * 2 - 1);

            if (abs(dot(ProbeRenderPosition - RenderPosition, Normal)) > SearchSize)
                NearbyProbeWeights[i] = 0.0f;    // prevent probes ahead of pixel plane to leak radiance into occluded background
            else
            {   
                float RelativeDepthDifference = abs(ProbeLinearDepth - LinearDepth) / max(ProbeLinearDepth, LinearDepth);
                float Weight = exp(-2000 * RelativeDepthDifference * RelativeDepthDifference); // From lumen
                float NormalWeightFade = smoothstep(DistantProbeNormalFadeEnd, DistantProbeNormalFadeBegin, ProbeLinearDepth);
                float NormalWeight = pow(saturate(dot(Normal, ProbeNormal)), 0.5f + 7.5f * NormalWeightFade);
                NearbyProbeWeights[i]  = Weight * NormalWeight;
            }
        }
    }

    bool bUseBackup = false;

    if (dot(NearbyProbeWeights, NearbyProbeWeights) < 1e-8f)
    {
        // All probes failed the plane test. Relax the plane constraint but KEEP
        // normal compatibility: a probe on a perpendicular face stores radiance
        // in a hemisphere that does not cover this pixel's normal, so evaluating
        // its SH here extrapolates outside its data and systematically darkens
        // the result (visible as dark seams along block edges, and as flicker
        // when pixels oscillate between the weighted and backup paths).
        for (uint j = 0; j < 4; j++)
        {
            ScreenProbeHeader Header = UnpackProbeHeader(NearbyProbes[j]);
            if (Header.bValid)
            {
                float3 ProbeNormal = normalize(G_Normal.Load(int3(Header.PixelCoords, 0)).xyz * 2 - 1);
                NearbyProbeWeights[j] = pow(saturate(dot(Normal, ProbeNormal)), 8.f);
            }
        }

        // Only when not even a normal-compatible probe exists, fall back to
        // fully uniform weights as the last resort.
        if (dot(NearbyProbeWeights, NearbyProbeWeights) < 1e-8f)
        {
            NearbyProbeWeights = 
                float4(1.0f, 
                    IsValid(NearbyProbes.y) ? 1.0f : 0.0f,
                    IsValid(NearbyProbes.z) ? 1.0f : 0.0f,
                    IsValid(NearbyProbes.w) ? 1.0f : 0.0f);
        }

        bUseBackup = true;  // for 'relaxed' interpolation in failure cases
    }

    NearbyProbeWeights /= dot(NearbyProbeWeights, 1.f.xxxx);

    float3 Irradiance = 0.f;
    for (uint i = 0; i < 4; i++)
    {
        ScreenProbeHeader Header = UnpackProbeHeader(NearbyProbes[i]);
        if(Header.bValid) {
            uint2 CurrentProbeTileIndex = Header.PixelCoords / TILE_SIZE;
            Irradiance += NearbyProbeWeights[i] * ProbeIntegrateBentCone(Normal, 1.f, CurrentProbeTileIndex);
        }
    }

    RWDiffuseIndirectLightingTexture[PixelCoords] = float4(Irradiance, bUseBackup ? 0 : 1);
}
