/*
 * Debug view of the world radiance cache (the hash grid), shown by r.debug.view_mode 2.
 *
 * The pass reads the cache at the visible surface of each pixel, the way a probe update ray
 * ending there reads it: seen from the camera, after the distance to the camera, and turned
 * towards the geometry normal of the pixel, as the cache turns the direction of a hit while
 * r.world_cache.direction_with_normal is on (r.debug.world_cache.population selects the other
 * entries of the same point instead). It only reads. No tile is touched, allocated or queued
 * for update.
 *
 * r.debug.world_cache.mode selects the content:
 *   0 radiance          the value GI reads
 *   1 mip level         the mip the value comes from: green, yellow, orange, red for 0 to 3
 *   2 sample count      samples behind that value, black (0) to white (the maximum)
 *   3 error             luminance of the cache against the shaded radiance of the pixel in the
 *                       previous frame: blue and red at -/+ r.debug.world_cache.error_scale, grey at 0
 *   4 cell size         one color per cell size, lines at the borders of the cells of that mip
 *   5 tile age          frames since the tile was last touched: white (0) to dark red (its life span)
 *   6 direction bin     the quantized direction that selects the entry
 *   7 entries           whether the point has an entry for rays from outside its tile (green),
 *                       from within it (blue), both (white) or neither (magenta)
 *   8 numbers A         R mip level, G sample count of that mip, B log2 of the cell size
 *   9 numbers B         R sample count of mip 0, G tile age, B index of the direction bin
 *  10 numbers C         R luminance of the cache value, G luminance of the reference, B signed
 *                       relative error of the cache against the reference
 *  11 numbers D         over the 27 direction bins at the point: R mip level and G sample count
 *                       of the entry with the most samples, B number of bins that have an entry
 *  12 best entry        the sample count of that entry, as in mode 2
 * In the color modes a pixel without an entry is magenta (r.debug.world_cache.mark_miss) and has
 * 0 in alpha. The number modes have 1 in alpha where an entry was found. The sky is 0.
 *
 * The visible surface is not where GI reads the cache: a hit that is found in the screen of the
 * previous frame takes its radiance from there. The second pass of this file runs over the hits
 * that the screen probes send into the cache and reads, for each of them, the cell that the
 * resolve reads. r.debug.world_cache.rays draws the ones that are visible now over the view:
 * 1 the mip level, 2 the sample count, 3 a ray that started within the tile of the hit (blue) or
 * outside of it (green), 4 the value the ray reads. The pass also counts the hits into
 * "HashGrid Ray Stats" (64 uints, export it by name):
 *   0  update rays traced            1  hits sent into the cache
 *   2  of them bypassing it (closer than a cell)        3 without a tile
 *   4..7   the mip read               8..16 the sample count of that mip, in powers of two
 *   17 rays that started within the tile of the hit, 18 outside of it
 *   19 the sum of log2(1 + count) * 64
 *   20..23 the age of the tile in frames: 0, 1-4, 5-15, 16 and more
 *   24..32 the green channel of the radiance of the sample of the ray (0 when it has none),
 *          per count bucket: the value / 8, at most 256
 *   33..41 the same of the value the ray reads    42 rays without a sample
 *  43..52 the hits by level (log2 of the cell size at the hit + 4, from a 16th of a meter up)
 *  53..62 the bypassing hits by the same levels. A bypassing hit deposits its sample too.
 *  64..73 the hits without a tile by the same levels
 *  74 the hits whose tile is not the one of their slot
 *  80..119 the hits that read mip m of level l: 80 + 4 * l + m
 * 120..129 of them, those that read a cell with the maximum sample count, per level
 * The radiance is compared in its own units, where the cache averages. A mean of
 * radiance converted to luminance is larger than the mean luminance of the samples.
 *
 * The third pass runs over the active tiles of the frame, one thread each, and counts them
 * into "HashGrid Tile Stats" (512 uints, 32 per level, level 0 first):
 *   0 active tiles                             18 allocated in this frame
 *   1..4 by age in frames: touched in this frame, 1-7, 8-31, 32 and more
 *   5..11 by the samples of the whole tile: 0, 1-7, 8-31, 32-127, 128-511, 512-2047, more
 *   12 entries for rays that started within the tile    19 for a negative dominant direction
 *   13..15 by the dominant axis of the entry
 *   16 bit i is set when direction bin i is in use
 *   17 the sum of log2(1 + samples) * 64
 * It also writes "HashGrid Tile List", two uint4 per active tile: the index of the tile, its key
 * hash, the hash of its position and the packed features of its entry; then its age in frames,
 * its samples, whether it was allocated in this frame, and the index of its direction bin.
 * The allocations and the losses of tiles of a frame are counted by the cache itself into
 * "HashGrid Tile Events" (16 uints per level), see HashGridCacheResources.hlsl. "HashGrid Tile
 * Evict Age" (4 uints: the near, mid and far zone) is the age up to which each zone kept its tiles
 * in the frame: its life span, or less when it was over its budget (r.world_cache.*_tile_budget).
 *
 * The ray pass also writes "HashGrid Hit Keys", one uint4 per hit in the order of the hits: the
 * entry that the hit asks of the cache, as the cache keys it (the hash of the position of its
 * tile, and the packed features of the entry), then the tile that the hit resolves to and what the
 * resolve reads back for the slot: the slot of that tile in the hash table above the offset of its
 * cell in the tile (6 bits), INVALID_UINT when it has none. It lets scripts count the
 * entries that the rays ask for, tile or not. Built with HASHGRIDS_TILE_INFO and HIT_KEYS_CAPACITY.
 * The same hits are written to "HashGrid Hit Values", one float2 each: the radiance that the hit
 * reads from the cache and its own sample of the frame, green channel. Bypassing hits read their own
 * sample instead, and hits without a tile are 0. Built with the same macros.
 * The radiance is compared in its own units, where the cache averages. A mean of
 * radiance converted to luminance is larger than the mean luminance of the samples.
 */

#include "shared/SharedView.hlsl"
#include "headers/Conventions.hlsl"
#include "headers/Transform.hlsl"
#include "headers/Packing.hlsl"
#include "headers/Math.hlsl"
#include "headers/RadiometryAndColorSpace.hlsl"
#include "headers/GeometryBuffers.hlsl"
#include "headers/HybridTracing.hlsl"
#include "headers/Material.hlsl"
#include "headers/RayTracingHelpers.hlsl"

#include "resources/HashGridCacheResources.hlsl"

Texture2D<float> G_Depth;
// Geometry normal of the pixel, packed. It selects the entry the way the normal of a hit does,
// unless r.world_cache.direction_with_normal is off.
Texture2D<uint> G_GeometryNormal;
// Shaded radiance of the previous frame without emission. The reference of the error modes.
Texture2D<float4> PreviousShadedDiffuseRadianceWithoutEmission;

struct VisualizeWorldCacheUB {
    uint  Mode;
    uint  MarkMiss;
    float ErrorScale;
    uint  Population; // 0 by the distance to the camera, 1 entries for rays from within the tile, 2 from outside
};
ConstantBuffer<VisualizeWorldCacheUB> UB;

[[vk::image_format("rgba16f")]]
RWTexture2D<float4> RWDebugOutputTexture;

// Any distance above the largest tile size: the entries for rays that started outside of the tile.
#define WORLD_CACHE_FROM_OUTSIDE 1e30f

static const float3 kMissColor = float3(1, 0, 1);
static const float3 kMipColors[4] = {
    float3(0.10, 0.85, 0.10), float3(0.95, 0.90, 0.10), float3(1.00, 0.50, 0.00), float3(0.90, 0.05, 0.05)
};

// Black, purple, red, orange, pale yellow.
float3 HeatMap (float t) {
    t = saturate(t) * 4.0;
    if(t < 1.0) return lerp(float3(0.0, 0.0, 0.0), float3(0.3, 0.0, 0.5), t);
    if(t < 2.0) return lerp(float3(0.3, 0.0, 0.5), float3(0.9, 0.1, 0.1), t - 1.0);
    if(t < 3.0) return lerp(float3(0.9, 0.1, 0.1), float3(1.0, 0.6, 0.0), t - 2.0);
    return lerp(float3(1.0, 0.6, 0.0), float3(1.0, 1.0, 0.8), t - 3.0);
}

// Distinguishable colors along t in [0, 1).
float3 CyclicPalette (float t) {
    return 0.6 + 0.4 * cos(6.2831853 * (t + float3(0.0, 0.33, 0.67)));
}

// Blue at -1, grey at 0, red at 1.
float3 DivergingColor (float x) {
    x = clamp(x, -1.0, 1.0);
    return float3(saturate(0.5 + 0.5 * x), saturate(0.5 - 0.5 * abs(x)), saturate(0.5 - 0.5 * x));
}

struct CacheLookup {
    bool   bFound;
    float4 Radiance; // Of the mip that GI reads. w is its sample count.
    uint   MipLevel;
    float  CountMip0;
    float  Age; // Frames since the tile was last touched
};

// HitNormal: the normal of the surface at RenderPosition, 0 without a surface (HashGrids_GetEntryKey)
CacheLookup LookUpCache (float3 RenderPosition, float3 ViewDirection, float TraveledDistance, float3 HitNormal = 0) {
    CacheLookup Result = (CacheLookup) 0;
    HashGridsKey Key = HashGrids_GetEntryKey(RenderPosition, ViewDirection, TraveledDistance, HitNormal);
    uint BucketSlot = HashGrids_Find(Key.BucketHash);
    if(IsInvalid(BucketSlot)) return Result;
    uint TileIndex = HashGrids_BucketTileIndexBuffer[BucketSlot];
    if(IsInvalid(TileIndex) || TileIndex >= HashGrids_UB.MaxNumTiles) return Result;
    Result.bFound = true;
    Result.Radiance = HashGrids_GetCellRadiance(HashGrids_GetCellIndex(TileIndex, Key.CellOffset, 0));
    Result.CountMip0 = Result.Radiance.w;
    // The same choice as HashGrids_GetFilteredRadiance: the finest mip with enough samples.
    [unroll]
    for(uint Mip = 1; Mip < 4; Mip ++) {
        if(Result.Radiance.w < HashGrids_UB.TargetSampleCount) {
            Result.Radiance = HashGrids_GetCellRadiance(HashGrids_GetCellIndex(TileIndex, Key.CellOffset >> Mip, Mip));
            Result.MipLevel = Mip;
        }
    }
    uint Timestamp = HashGrids_TileTimestampBuffer[TileIndex];
    Result.Age = Timestamp <= HashGrids_UB.FrameIndex + 1 ? float(HashGrids_UB.FrameIndex + 1 - Timestamp) : 0;
    return Result;
}

// The entry with the most samples among the 27 direction bins at this point, and the number of
// bins that have one. The rays of GI arrive from any direction, so this is what the cache holds
// about the point. Each bin is read at the center direction of the bin, turned towards HitNormal
// unless r.world_cache.direction_with_normal is off. With the six faces, the bins of a face share
// their entry.
CacheLookup LookUpBestOverDirections (float3 RenderPosition, float TraveledDistance, float3 HitNormal, out uint NumEntries) {
    CacheLookup Best = (CacheLookup) 0;
    NumEntries = 0;
    [unroll]
    for(uint Bin = 0; Bin < 27; Bin ++) {
        float3 BinCoords = float3(Bin % 3, (Bin / 3) % 3, Bin / 9);
        float3 Direction = normalize((2.0 * BinCoords - 3.0) / 3.0);
        CacheLookup L = LookUpCache(RenderPosition, Direction, TraveledDistance, HitNormal);
        if(L.bFound) {
            NumEntries ++;
            if(!Best.bFound || L.Radiance.w > Best.Radiance.w) Best = L;
        }
    }
    return Best;
}

[numthreads(8, 8, 1)]
void VisualizeWorldCache (uint3 DispatchID : SV_DispatchThreadID) {
    uint2 ScreenCoords = DispatchID.xy;
    CameraParameters C = GetActiveCamera();
    if(any(ScreenCoords >= C.FilmDimensions)) return;
    float ReversedZDepth = G_Depth.Load(int3(ScreenCoords, 0));
    if(ReversedZDepth == 0) {
        RWDebugOutputTexture[ScreenCoords] = 0;
        return;
    }
    float LinearDepth = ReversedZDepthToLinearDepth(C, ReversedZDepth);
        // In the render space, like the positions GI keys the cache with
    float3 RenderPosition = RecoverRenderPositionPixelCoords(C, ScreenCoords, LinearDepth);
    float3 ViewDirection = normalize(C.RenderPosition - RenderPosition);
    float Distance = length(C.RenderPosition - RenderPosition);
    float TraveledDistance = UB.Population == 1 ? 0 : (UB.Population == 2 ? WORLD_CACHE_FROM_OUTSIDE : Distance);
    // The geometry normal of the pixel, as the hit material of a ray carries it
    float3 HitNormal = UnpackGeometryNormal(G_GeometryNormal.Load(uint3(ScreenCoords, 0)).x);

    float4 Out = 0;
    if(UB.Mode == 7) {
        bool bOutside = LookUpCache(RenderPosition, ViewDirection, WORLD_CACHE_FROM_OUTSIDE, HitNormal).bFound;
        bool bWithin = LookUpCache(RenderPosition, ViewDirection, 0, HitNormal).bFound;
        float3 Color = bOutside && bWithin ? float3(1, 1, 1)
            : (bOutside ? float3(0.1, 0.9, 0.1) : (bWithin ? float3(0.2, 0.3, 1.0) : kMissColor));
        Out = float4(Color, bOutside || bWithin);
    } else if(UB.Mode == 11 || UB.Mode == 12) {
        // Over the direction bins: the entry with the most samples.
        uint NumEntries;
        CacheLookup B = LookUpBestOverDirections(RenderPosition, TraveledDistance, HitNormal, NumEntries);
        if(UB.Mode == 11) {
            Out = float4((float) B.MipLevel, B.Radiance.w, (float) NumEntries, B.bFound);
        } else {
            Out = float4(HeatMap(log2(1.0 + B.Radiance.w) / log2(1.0 + HashGrids_UB.MaxNumSamples)), B.bFound);
        }
        if(!B.bFound && UB.MarkMiss != 0) Out = float4(kMissColor, 0);
    } else {
        CacheLookup L = LookUpCache(RenderPosition, ViewDirection, TraveledDistance, HitNormal);
        float CellSize = HashGrids_GetCellSize(RenderPosition);
        // The same quantization as HashGrids_GetEntryKey.
        float3 EntryDirection = HashGrids_GetEntryDirection(ViewDirection, HitNormal);
        uint3 Quantized = uint3(floor(0.5 + 3.0 * (EntryDirection * 0.5 + 0.5)));
        uint DirectionBin = Quantized.x + 3 * Quantized.y + 9 * Quantized.z;
        float4 Reference = PreviousShadedDiffuseRadianceWithoutEmission.Load(int3(ScreenCoords, 0));
        // A negative channel would make the power NaN.
        float CacheLuminance = RadianceToLuminance(max(L.Radiance.rgb, 0));
        float ReferenceLuminance = RadianceToLuminance(max(Reference.rgb, 0));
        // Radiance of surfaces that are lit only faintly is too noisy a reference.
        bool bHasReference = ReferenceLuminance > 1e-4 && LinearDepth < C.FarPlane * 0.999;
        float Error = bHasReference ? (CacheLuminance - ReferenceLuminance) / ReferenceLuminance : 0;

        switch(UB.Mode) {
        case 0:
            Out = float4(L.Radiance.rgb, L.bFound);
            break;
        case 1:
            Out = float4(kMipColors[L.MipLevel], 1);
            break;
        case 2:
            Out = float4(HeatMap(log2(1.0 + L.Radiance.w) / log2(1.0 + HashGrids_UB.MaxNumSamples)), 1);
            break;
        case 3:
            Out = float4(DivergingColor(bHasReference ? Error / max(UB.ErrorScale, 1e-6) : 0), 1);
            break;
        case 4: {
            // Lines at the borders of the cells of the mip that GI reads here.
            float EffectiveCellSize = CellSize * exp2((float) L.MipLevel);
            // The cells are anchored to the world: the remainder of the origin within a cell counts
            // (HashGrids_GetEntryKey)
            int CellShift = max(int(round(log2(EffectiveCellSize))), 0);
            int CellMask = (int(1) << CellShift) - 1;
            float3 CellCoords = RenderPosition / EffectiveCellSize
                + float3(View.RenderBase & CellMask) / float(CellMask + 1);
            float3 Fraction = frac(CellCoords);
            // The world size of a pixel at this depth, in cells. Wider than half a cell: no lines.
            float3 LineWidth = 2.0 * LinearDepth * C.InvFilmDimensions.y / EffectiveCellSize;
            bool3 bLine = bool3(LineWidth < 0.5) & ((Fraction < LineWidth) | (Fraction > 1.0 - LineWidth));
            float3 Color = CyclicPalette(frac(log2(CellSize) / 6.0));
            if(any(bLine)) Color *= 0.3;
            Out = float4(Color, 1);
        } break;
        case 5: {
            // The age against the life span of the zone of the pixel
            uint Level = uint(clamp(int(floor(log2(CellSize))) + 4, 0, HASHGRIDS_MAX_LEVEL - 1));
            float LifeSpan = HashGrids_UB.LifeSpanByZone[HashGrids_GetZone(Level)];
            Out = float4(lerp(float3(1, 1, 1), float3(0.5, 0, 0), saturate(L.Age / LifeSpan)), 1);
        } break;
        case 6:
            Out = float4(CyclicPalette(DirectionBin / 27.0), 1);
            break;
        case 8:
            Out = float4((float) L.MipLevel, L.Radiance.w, log2(CellSize), 1);
            break;
        case 9:
            Out = float4(L.CountMip0, L.Age, (float) DirectionBin, 1);
            break;
        case 10:
            Out = float4(CacheLuminance, ReferenceLuminance, bHasReference ? clamp(Error, -8.0, 8.0) : 0, 1);
            break;
        }
        if(!L.bFound) {
            Out = UB.Mode <= 7 && UB.MarkMiss != 0 ? float4(kMissColor, 0) : 0;
        }
    }
    RWDebugOutputTexture[ScreenCoords] = Out;
}

// ---------------------------------------------------------------------------------------------
// The hits that the screen probes send into the cache. One thread per hit, dispatched indirectly
// by their count.
// ---------------------------------------------------------------------------------------------

StructuredBuffer<uint>    UpdateRayCount;                // Update rays traced
StructuredBuffer<float3>  UpdateRayOrigin;
StructuredBuffer<float3>  UpdateRayDirection;
StructuredBuffer<uint>    UpdateRayState;                // Hit distance and hit flag
StructuredBuffer<uint2>   UpdateRayRadiance;             // FP16x4 (radiance, bypass flag)
StructuredBuffer<uint2>   UpdateRayResult;               // Packed hit material of the hit
StructuredBuffer<uint>    HitShadingPointList;           // Hit -> ray index
StructuredBuffer<uint>    HitShadingPointCount;          // Hits of the frame
StructuredBuffer<uint>    HitResolveBucketAndCellOffset; // Ray -> the cell written for its hit
StructuredBuffer<uint>    ShadingPointToLightRayIndex;   // Hit -> its light ray
StructuredBuffer<uint>    LightRayState;                 // Hit distance and hit flag
StructuredBuffer<float>   LightRayTransmittance;
StructuredBuffer<uint2>   LightRayContribution;          // FP16x4 (shaded radiance, valid flag)
StructuredBuffer<uint2>   LightRaySunRadiance;           // FP16x4: the sun of the hit through the shadow maps

RWStructuredBuffer<uint> RayStats;
// The entry of each hit, and the tile it resolves to. For scripts. At most HIT_KEYS_CAPACITY
// hits, in their order.
RWStructuredBuffer<uint4> HitKeys;
#if defined(HASHGRIDS_TILE_INFO) && defined(HIT_KEYS_CAPACITY)
// What the hit reads from the cache and its own sample of the frame, green channel. For scripts.
RWStructuredBuffer<float2> HitValues;
#endif

#define RAY_STATS_COUNT 256
#define RAY_STAT_TRACED 0
#define RAY_STAT_HITS 1
#define RAY_STAT_BYPASS 2
#define RAY_STAT_NO_TILE 3
#define RAY_STAT_MIP 4
#define RAY_STAT_COUNT_BUCKET 8
#define RAY_STAT_WITHIN 17
#define RAY_STAT_OUTSIDE 18
#define RAY_STAT_LOG_COUNT 19
#define RAY_STAT_AGE 20
#define RAY_STAT_SAMPLE 24
#define RAY_STAT_CACHE 33
#define RAY_STAT_NO_SAMPLE 42
#define RAY_STAT_LEVEL 43
#define RAY_STAT_LEVEL_BYPASS 53
#define RAY_STAT_LEVEL_NO_TILE 64
#define RAY_STAT_WRONG_TILE 74
#define RAY_STAT_LEVEL_MIP 80
#define RAY_STAT_LEVEL_SATURATED 120
#define RAY_STAT_LEVELS 10

// 0, 1, 2-3, 4-7, 8-15, 16-31, 32-63, 64-127, 128 and more
uint CountBucket (float Count) {
    uint Bucket = 0;
    [unroll]
    for(uint Test = 1; Test <= 128; Test <<= 1) {
        if(Count >= Test) Bucket ++;
    }
    return Bucket;
}

// A radiance for the statistics: its value / 8, rounded, and at most 256 so that the sums hold.
uint RadianceForStats (float Radiance) {
    return uint(round(saturate(max(Radiance, 0) / 256.0) * 2048.0));
}

[numthreads(64, 1, 1)]
void VisualizeWorldCacheRays (uint DispatchID : SV_DispatchThreadID) {
    // The dispatch is padded to whole groups: the threads past the last hit read stale list entries.
    if(DispatchID >= min(HitShadingPointCount[0], 0x10000000u)) return;
    if(DispatchID == 0) RayStats[RAY_STAT_TRACED] = UpdateRayCount[0];
    InterlockedAdd(RayStats[RAY_STAT_HITS], 1);
    uint RayIndex = HitShadingPointList[DispatchID];
    bool bBypass = UnpackFp16x4Safe(UpdateRayRadiance[RayIndex]).w != 0;
    if(bBypass) InterlockedAdd(RayStats[RAY_STAT_BYPASS], 1);

    // The sample of the ray: the radiance of its light ray if that reached the light, and the sun
    // that comes through the shadow maps.
    float3 SunRadiance = UnpackFp16x4Safe(LightRaySunRadiance[DispatchID]).xyz;
    float SampleRadiance = SunRadiance.g;
    bool bHasSample = any(SunRadiance != 0.f.xxx);
    {
        uint LightRayIndex = ShadingPointToLightRayIndex[DispatchID];
        if(IsValid(LightRayIndex)) {
            bool bOccluded;
            UnpackRayToTraceState(LightRayState[LightRayIndex], bOccluded);
            if(!bOccluded) {
                float3 Sample = UnpackFp16x4Safe(LightRayContribution[LightRayIndex]).xyz * LightRayTransmittance[LightRayIndex]
                    + SunRadiance;
                SampleRadiance = Sample.g;
                bHasSample = true;
            }
        }
    }

    bool bHit;
    float TraveledDistance = UnpackRayToTraceState(UpdateRayState[RayIndex], bHit);
    float3 HitPosition = UpdateRayOrigin[RayIndex] + UpdateRayDirection[RayIndex] * TraveledDistance;

    uint Level = uint(clamp(int(floor(log2(HashGrids_GetCellSize(HitPosition)))) + 4, 0, RAY_STAT_LEVELS - 1));


    uint Packed = HitResolveBucketAndCellOffset[RayIndex];
    uint CellOffset1 = Packed & HASHGRIDS_TILE_CELL_INDEX_MASK;
    uint2 CellOffset = uint2(CellOffset1 % HASHGRIDS_TILE_CELL_WIDTH, CellOffset1 / HASHGRIDS_TILE_CELL_WIDTH);
    uint TileIndex = INVALID_UINT;
    if(IsValid(Packed)) {
        uint BucketSlot = Packed >> (HASHGRIDS_TILE_CELL_WIDTH_L2 * 2);
        TileIndex = HashGrids_BucketTileIndexBuffer[BucketSlot];
        if(IsInvalid(TileIndex) || TileIndex >= HashGrids_UB.MaxNumTiles) TileIndex = INVALID_UINT;
        // The tile of a slot must hold the key hash of that slot
        else if(HashGrids_TileBucketHashBuffer[TileIndex] != HashGrids_BucketHashBuffer[BucketSlot]) {
            InterlockedAdd(RayStats[RAY_STAT_WRONG_TILE], 1);
        }
    }
#if defined(HASHGRIDS_TILE_INFO) && defined(HIT_KEYS_CAPACITY)
    // The entry of the hit, keyed the way SampleLightRaysForUpdateRayHits does it
    if(DispatchID < HIT_KEYS_CAPACITY) {
        CachedHitMaterial ShadeMaterial = UnpackCachedHitMaterial(UpdateRayResult[RayIndex]);
        float3 ShadePosition = HitPosition;
        if(ShadeMaterial.IsSurface()) ShadePosition = OffsetRayOrigin(ShadePosition, ShadeMaterial.Normal);
        HashGridsKey EntryKey = HashGrids_GetEntryKey(ShadePosition, -UpdateRayDirection[RayIndex], TraveledDistance,
            ShadeMaterial.IsSurface() ? ShadeMaterial.Normal : float3(0, 0, 0));
        uint HitTile = IsValid(Packed) ? HashGrids_BucketTileIndexBuffer[Packed >> (HASHGRIDS_TILE_CELL_WIDTH_L2 * 2)] : INVALID_UINT;
        if(IsInvalid(HitTile) || HitTile >= HashGrids_UB.MaxNumTiles) HitTile = INVALID_UINT;
        // The fourth component is what the resolve reads back for the hit: the slot of the tile in
        // the hash table above the offset of its cell in the tile
        HitKeys[DispatchID] = uint4(EntryKey.PositionHash, EntryKey.Info, HitTile, IsValid(Packed) ? Packed : INVALID_UINT);
        HitValues[DispatchID] = 0;
    }
#endif
    if(IsInvalid(TileIndex)) {
        InterlockedAdd(RayStats[RAY_STAT_NO_TILE], 1);
        InterlockedAdd(RayStats[RAY_STAT_LEVEL_NO_TILE + Level], 1);
        return;
    }
    // What the ray reads: the same cells and the same choice as HashGrids_GetFilteredRadiance.
    float4 Radiance = HashGrids_GetCellRadiance(HashGrids_GetCellIndex(TileIndex, CellOffset, 0));
    uint MipLevel = 0;
    [unroll]
    for(uint Mip = 1; Mip < 4; Mip ++) {
        if(Radiance.w < HashGrids_UB.TargetSampleCount) {
            Radiance = HashGrids_GetCellRadiance(HashGrids_GetCellIndex(TileIndex, CellOffset >> Mip, Mip));
            MipLevel = Mip;
        }
    }

#if defined(HASHGRIDS_TILE_INFO) && defined(HIT_KEYS_CAPACITY)
    if(DispatchID < HIT_KEYS_CAPACITY) HitValues[DispatchID] = float2(SampleRadiance, Radiance.g);
#endif
    bool bWithin = TraveledDistance < HASHGRIDS_TILE_CELL_WIDTH * HashGrids_GetCellSize(HitPosition);
    float3 Color = kMipColors[MipLevel];
    InterlockedAdd(RayStats[(bBypass ? RAY_STAT_LEVEL_BYPASS : RAY_STAT_LEVEL) + Level], 1);
    if(!bBypass) {
        InterlockedAdd(RayStats[RAY_STAT_MIP + MipLevel], 1);
        InterlockedAdd(RayStats[RAY_STAT_LEVEL_MIP + 4 * Level + MipLevel], 1);
        uint Bucket = CountBucket(Radiance.w);
        if(Radiance.w >= HashGrids_UB.MaxNumSamples) InterlockedAdd(RayStats[RAY_STAT_LEVEL_SATURATED + Level], 1);
        InterlockedAdd(RayStats[RAY_STAT_COUNT_BUCKET + Bucket], 1);
        InterlockedAdd(RayStats[RAY_STAT_LOG_COUNT], uint(log2(1.0 + Radiance.w) * 64.0));
        InterlockedAdd(RayStats[bWithin ? RAY_STAT_WITHIN : RAY_STAT_OUTSIDE], 1);
        uint Timestamp = HashGrids_TileTimestampBuffer[TileIndex];
        uint Age = Timestamp <= HashGrids_UB.FrameIndex + 1 ? HashGrids_UB.FrameIndex + 1 - Timestamp : 0;
        InterlockedAdd(RayStats[RAY_STAT_AGE + (Age == 0 ? 0 : (Age <= 4 ? 1 : (Age <= 15 ? 2 : 3)))], 1);
        InterlockedAdd(RayStats[RAY_STAT_CACHE + Bucket], RadianceForStats(Radiance.g));
        // A ray without a sample deposits zero, so it is a sample of zero here too.
        InterlockedAdd(RayStats[RAY_STAT_SAMPLE + Bucket], RadianceForStats(SampleRadiance));
        if(!bHasSample) InterlockedAdd(RayStats[RAY_STAT_NO_SAMPLE], 1);
    }

    // Draw the hit over the per-pixel view when it is on a visible surface now.
    if(UB.Mode < 20) return;
    if(UB.Mode == 21) Color = HeatMap(log2(1.0 + Radiance.w) / log2(1.0 + HashGrids_UB.MaxNumSamples));
    else if(UB.Mode == 22) Color = bWithin ? float3(0.2, 0.3, 1.0) : float3(0.1, 0.9, 0.1);
    else if(UB.Mode == 23) Color = Radiance.rgb;
    CameraParameters C = GetActiveCamera();
    float4 Homogeneous = mul(C.RenderToNDC, float4(HitPosition, 1));
    if(Homogeneous.w <= 0) return;
    float3 NDC = Homogeneous.xyz / Homogeneous.w;
    NDC.xy -= C.Jitter;
    if(any(abs(NDC.xy) > 1) || NDC.z < 0 || NDC.z > 1) return;
    uint2 ScreenCoords = uint2(C.FilmDimensions * NDC2ToUV(NDC.xy));
    if(any(ScreenCoords >= C.FilmDimensions)) return;
    float ReversedZDepth = G_Depth.Load(int3(ScreenCoords, 0));
    if(ReversedZDepth == 0) return;
    float PixelDepth = ReversedZDepthToLinearDepth(C, ReversedZDepth);
    float HitDepth = ZDepthToLinearDepth(C, NDC.z);
    if(abs(PixelDepth - HitDepth) > 0.02 * max(PixelDepth, HitDepth)) return;
    RWDebugOutputTexture[ScreenCoords] = float4(Color, 1);
}

// ---------------------------------------------------------------------------------------------
// The tiles of the cache. One thread per active tile, dispatched indirectly by their count. The
// tiles allocated in this frame follow the ones that were re-inserted from the previous frame.
// ---------------------------------------------------------------------------------------------


RWStructuredBuffer<uint>  TileStats;
RWStructuredBuffer<uint4> TileList; // Two per active tile

#define TILE_STATS_COUNT 512
#define TILE_STAT_STRIDE 32
#define TILE_STAT_ACTIVE 0
#define TILE_STAT_AGE 1            // Touched in this frame, 1-7, 8-29, 30 frames ago
#define TILE_STAT_SAMPLES 5        // 0, 1-7, 8-31, 32-127, 128-511, 512-2047, more
#define TILE_STAT_WITHIN 12
#define TILE_STAT_AXIS 13          // x, y, z
#define TILE_STAT_DIRECTION_BINS 16
#define TILE_STAT_LOG_SAMPLES 17
#define TILE_STAT_NEW 18
#define TILE_STAT_NEGATIVE 19

// The tile information exists only in the variants built with HASHGRIDS_TILE_INFO. The shader
// library builds the other variant at start up, where this entry does nothing.
[numthreads(64, 1, 1)]
void VisualizeWorldCacheTiles (uint DispatchID : SV_DispatchThreadID) {
#ifdef HASHGRIDS_TILE_INFO
    uint Count = min(HashGrids_ActiveTileCount[0], HashGrids_UB.MaxNumTiles);
    uint CountReInserted = min(HashGrids_ActiveTileCountBeforeAllocationBuffer[0], HashGrids_UB.MaxNumTiles);
    if(DispatchID >= Count) return;
    uint TileIndex = HashGrids_ActiveTileListBuffer[DispatchID];
    if(TileIndex >= HashGrids_UB.MaxNumTiles) return;
    uint2 Info = HashGrids_TileInfoBuffer[TileIndex];
    uint Base = (Info.y & HASHGRIDS_TILE_INFO_LEVEL_MASK) * TILE_STAT_STRIDE;
    // The samples of the whole tile are summed in the last mip.
    float4 Mip3 = HashGrids_GetCellRadiance(HashGrids_GetCellIndex(TileIndex, uint2(0, 0), 3));
    uint Timestamp = HashGrids_TileTimestampBuffer[TileIndex];
    uint Age = Timestamp <= HashGrids_UB.FrameIndex + 1 ? HashGrids_UB.FrameIndex + 1 - Timestamp : 0;
    float Samples = max(Mip3.w, 0);

    InterlockedAdd(TileStats[Base + TILE_STAT_ACTIVE], 1);
    InterlockedAdd(TileStats[Base + TILE_STAT_AGE + (Age == 0 ? 0 : (Age < 8 ? 1 : (Age < 32 ? 2 : 3)))], 1);
    uint SampleBucket = Samples < 1 ? 0 : (Samples < 8 ? 1 : (Samples < 32 ? 2 : (Samples < 128 ? 3 : (Samples < 512 ? 4 : (Samples < 2048 ? 5 : 6)))));
    InterlockedAdd(TileStats[Base + TILE_STAT_SAMPLES + SampleBucket], 1);
    if(Info.y & HASHGRIDS_TILE_INFO_WITHIN) InterlockedAdd(TileStats[Base + TILE_STAT_WITHIN], 1);
    if(Info.y & HASHGRIDS_TILE_INFO_NEGATIVE) InterlockedAdd(TileStats[Base + TILE_STAT_NEGATIVE], 1);
    uint Axis = (Info.y >> HASHGRIDS_TILE_INFO_AXIS_SHIFT) & 3u;
    InterlockedAdd(TileStats[Base + TILE_STAT_AXIS + min(Axis, 2u)], 1);
    uint DirectionBin = ((Info.y >> HASHGRIDS_TILE_INFO_DIR_SHIFT) & 3u)
        + 3 * ((Info.y >> (HASHGRIDS_TILE_INFO_DIR_SHIFT + 2)) & 3u)
        + 9 * ((Info.y >> (HASHGRIDS_TILE_INFO_DIR_SHIFT + 4)) & 3u);
    InterlockedOr(TileStats[Base + TILE_STAT_DIRECTION_BINS], 1u << min(DirectionBin, 26u));
    InterlockedAdd(TileStats[Base + TILE_STAT_LOG_SAMPLES], uint(log2(1.0 + Samples) * 64.0));
    uint bNew = DispatchID >= CountReInserted ? 1u : 0u;
    if(bNew != 0) InterlockedAdd(TileStats[Base + TILE_STAT_NEW], 1);

    TileList[2 * DispatchID] = uint4(TileIndex, HashGrids_TileBucketHashBuffer[TileIndex], Info.x, Info.y);
    TileList[2 * DispatchID + 1] = uint4(Age, min(uint(Samples), 8191u), bNew, min(DirectionBin, 26u));
#endif
}
