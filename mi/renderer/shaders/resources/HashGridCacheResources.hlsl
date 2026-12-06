#ifndef HASH_GRID_CACHE_RESOURCES_HLSL
#define HASH_GRID_CACHE_RESOURCES_HLSL

#include "../headers/Hash.hlsl"
#include "../shared/SharedHashGridCache.hlsl"
#include "../shared/SharedView.hlsl"
#include "../headers/Conventions.hlsl"
#include "../headers/Packing.hlsl"

// Generally the same as GI10 hash grid design, each bucket can keep several tiles
// each tile contains 8x8 cells. We have an extra tile allocator to deal with hash
// tiles compared to GI1.0.
//
// The positions the cache is keyed with are given in the render space of the current frame
// (relative to View.SnapPosition), where they keep their precision far from the world origin.
// The tiles are anchored to the world all the same: HashGrids_GetEntryKey assembles the world
// cell coordinate from the position and the origin, so an entry keeps its key when the render
// origin changes.

struct HashGridWorldCacheUB {
    uint MaxNumTiles;
    uint FrameIndex;
    uint MaxNumSamples;
    uint Padding0;
    // The camera, in the render space. The cell size grows with the distance to it.
    float3 Center;
    float InvCascadeRadius;

    float CellSize;
    uint  NumBuckets;
    uint  MaxNumEntriesSearchedPerBucket;
    uint  NumInterleavedEntriesPerBucket;

    uint  TargetSampleCount;
    uint3 Padding;
    // Near, mid and far tiles, by level. A tile that no hit read for that many frames is freed
    uint4 LifeSpanByZone;
    // The most tiles a zone keeps. Above it, its oldest tiles are freed. 0: no limit
    uint4 BudgetByZone;
};

ConstantBuffer<HashGridWorldCacheUB> HashGrids_UB;

// Tile allocator
RWStructuredBuffer<int>  HashGrids_FreeTileCount;
RWStructuredBuffer<uint>  HashGrids_FreeTileListBuffer;

// Hash table for tiles
RWStructuredBuffer<uint> HashGrids_BucketHashBuffer;
RWStructuredBuffer<uint> HashGrids_BucketTileIndexBuffer; // Store indices of tiles in the bucket

// Tile properties
RWStructuredBuffer<uint> HashGrids_TileTimestampBuffer;
RWStructuredBuffer<uint> HashGrids_TileBucketHashBuffer;
// The level of the tile's entry, written when the tile is allocated. Its zone gives the life span
// and the budget of the tile.
RWStructuredBuffer<uint> HashGrids_TileLevelBuffer;
#ifdef HASHGRIDS_TILE_INFO
// Statistics of the tiles, for the world cache debug view (r.debug.world_cache.tile_stats). Only
// the shader variants compiled with HASHGRIDS_TILE_INFO have them.
// Per tile, written when the tile is allocated. x is the hash of its position: the tile index with
// the cell size and the choice for rays from within or from outside the tile. y is the packed
// features of its entry (HASHGRIDS_TILE_INFO_*).
RWStructuredBuffer<uint2> HashGrids_TileInfoBuffer;
// Counters of the tile bookkeeping of the frame, HASHGRIDS_NUM_TILE_EVENTS uints per level. The
// buffer is cleared when the frame starts. See HashGrids_CountTileEvent.
RWStructuredBuffer<uint> HashGrids_TileEventBuffer;
#endif
// Cell values (radiance) cached in hash grids
RWStructuredBuffer<uint> HashGrids_CellValueBuffer; // 2 elements per cell
// This is quantilized and atomic accumulated, and only contains mip0 cells
RWStructuredBuffer<uint> HashGrids_UpdateCellValueXBuffer; // 4 elements per cell
// A list of tiles that should be updated this frame
RWStructuredBuffer<uint> HashGrids_UpdateTileCount;
RWStructuredBuffer<uint> HashGrids_UpdateTileListBuffer;
// A list of active tile indices
RWStructuredBuffer<uint> HashGrids_ActiveTileCountBeforeAllocationBuffer;
RWStructuredBuffer<uint> HashGrids_ActiveTileCount;
RWStructuredBuffer<uint> HashGrids_ActiveTileListBuffer;
RWStructuredBuffer<uint> HashGrids_HistoryActiveTileCount;
RWStructuredBuffer<uint> HashGrids_HistoryActiveTileListBuffer;
// Of the frame. The tiles of the previous frame by age, per zone and per HASHGRIDS_AGE_BIN frames:
// HASHGRIDS_NUM_ZONES * HASHGRIDS_AGE_BINS uints, cleared when the frame starts. Then the age up to
// which each zone keeps its tiles, per zone. See HashGridWorldCache.hlsl.
RWStructuredBuffer<uint> HashGrids_TileAgeHistogram;
RWStructuredBuffer<uint> HashGrids_TileEvictAge;

#define HASHGRIDS_RADIANCE_QUANTILIZATION_MULTIPLIER 2048.f

uint4 HashGrids_QuantilizeRadianceSampleCount (float4 RadianceW) {
    return uint4(
        uint(round(RadianceW.x * HASHGRIDS_RADIANCE_QUANTILIZATION_MULTIPLIER)),
        uint(round(RadianceW.y * HASHGRIDS_RADIANCE_QUANTILIZATION_MULTIPLIER)),
        uint(round(RadianceW.z * HASHGRIDS_RADIANCE_QUANTILIZATION_MULTIPLIER)),
        uint(RadianceW.w)
    );
}

float4 HashGrids_RecoverRadianceSampleCount (uint4 QuantilizedRadiance) {
    return float4(
        QuantilizedRadiance.x / HASHGRIDS_RADIANCE_QUANTILIZATION_MULTIPLIER,
        QuantilizedRadiance.y / HASHGRIDS_RADIANCE_QUANTILIZATION_MULTIPLIER,
        QuantilizedRadiance.z / HASHGRIDS_RADIANCE_QUANTILIZATION_MULTIPLIER,
        QuantilizedRadiance.w
    );
}

float HashGrids_GetCellSize (float3 RenderPosition) {
    float Distance = distance(HashGrids_UB.Center, RenderPosition);
    float CellSize = max(HashGrids_UB.InvCascadeRadius * Distance * HashGrids_UB.CellSize, HashGrids_UB.CellSize);
    int   L2CellSize = int(floor(log2(CellSize)));
    return exp2(L2CellSize);
}

// The level of a cell is log2 of its cell size + 4: level 0 is a 16th of a meter.
// The features of an entry, kept with its tile in HashGrids_TileInfoBuffer.y
#define HASHGRIDS_TILE_INFO_LEVEL_MASK 15u
#define HASHGRIDS_TILE_INFO_WITHIN (1u << 4)
#define HASHGRIDS_TILE_INFO_DIR_SHIFT 5         // The quantized view direction, 2 bits per axis
#define HASHGRIDS_TILE_INFO_AXIS_SHIFT 11       // Its dominant axis: 0, 1, 2
#define HASHGRIDS_TILE_INFO_NEGATIVE (1u << 13) // The dominant component is negative
#define HASHGRIDS_TILE_INFO_LAYER_SHIFT 16      // The cell coordinate along the dominant axis

#ifdef HASHGRIDS_TILE_INFO
// The counters of HashGrids_TileEventBuffer, per level
#define HASHGRIDS_NUM_TILE_EVENTS 16
#define HASHGRIDS_TILE_EVENT_ALLOC_REQUEST 0 // A hit needed an entry that the table did not have
#define HASHGRIDS_TILE_EVENT_ALLOC_OK 1       // ... and a tile was allocated for it
#define HASHGRIDS_TILE_EVENT_ALLOC_NO_TILE 2  // ... and the tile pool was empty
#define HASHGRIDS_TILE_EVENT_ALLOC_NO_SLOT 3  // ... and the hash table had no slot for it
#define HASHGRIDS_TILE_EVENT_EXPIRED 4        // A tile of the previous frame, older than its life span
#define HASHGRIDS_TILE_EVENT_DROPPED 5        // A tile of the previous frame that found no slot
#define HASHGRIDS_TILE_EVENT_KEPT 6           // A tile of the previous frame that was re-inserted
#define HASHGRIDS_TILE_EVENT_BY_BUDGET 7      // A tile within its life span, freed because its zone was over its budget
#define HASHGRIDS_TILE_EVENT_COLLISION 8      // A tile of the previous frame whose hash was taken by another tile

void HashGrids_CountTileEvent (uint Level, uint Event) {
    InterlockedAdd(HashGrids_TileEventBuffer[min(Level, HASHGRIDS_MAX_LEVEL - 1) * HASHGRIDS_NUM_TILE_EVENTS + Event], 1);
}
#endif

// The zone of a level: 0 near, 1 mid, 2 far
uint HashGrids_GetZone (uint Level) {
    return Level < HASHGRIDS_FIRST_MID_LEVEL ? 0u : (Level < HASHGRIDS_FIRST_FAR_LEVEL ? 1u : 2u);
}

// The frames since a tile was last read. 0 when its timestamp is ahead of the frame, which should
// not happen.
uint HashGrids_GetTileAge (uint TileIndex) {
    uint Timestamp = HashGrids_TileTimestampBuffer[TileIndex];
    uint CurrentTimestamp = HashGrids_UB.FrameIndex + 1;
    return Timestamp <= CurrentTimestamp ? CurrentTimestamp - Timestamp : 0;
}

struct HashGridsKey {
    uint BucketHash;
    uint2 CellOffset;
    uint Level; // log2 of the cell size + 4
#ifdef HASHGRIDS_TILE_INFO
    // The parts of the key that the statistics keep with the tile
    uint PositionHash; // Of the tile index with the cell size and the within/outside choice
    uint Info;         // The packed features of its entry, HASHGRIDS_TILE_INFO_*
#endif
};

// The direction that selects the entry of a hit: the mean of ViewDirection and the normal of the
// surface that was hit. With r.world_cache.direction_with_normal off
// (HASHGRIDS_DIRECTION_WITHOUT_NORMAL): ViewDirection alone. The normal is turned to the side the
// ray comes from first, so that the two never cancel. The rays that meet a wall head on and the
// rays that graze it then ask for different entries. HitNormal is 0 for a hit without a surface.
float3 HashGrids_GetEntryDirection (float3 ViewDirection, float3 HitNormal) {
#ifndef HASHGRIDS_DIRECTION_WITHOUT_NORMAL
    if(dot(HitNormal, HitNormal) > 0) {
        float3 N = dot(HitNormal, ViewDirection) < 0 ? -HitNormal : HitNormal;
        return normalize(normalize(N) + ViewDirection);
    }
#endif
    return ViewDirection;
}

// HitNormal is the normal of the surface at RenderPosition, 0 without a surface. It selects the
// entry together with ViewDirection, unless r.world_cache.direction_with_normal is off.
// RenderPosition is in the render space of the current frame.
HashGridsKey HashGrids_GetEntryKey (float3 RenderPosition, float3 ViewDirection, float TraveledDistance = 0, float3 HitNormal = 0) {
    float3 Direction = HashGrids_GetEntryDirection(ViewDirection, HitNormal);
    // Get rid of artifacts along axis-aligned planes that are exactly multiple of tile sizes (due to hash grid quantization)
    RenderPosition += float3(0.00007893f, 0.00008461f, 0.00002847f);
    float CellSize = HashGrids_GetCellSize(RenderPosition);
    float TileSize = HASHGRIDS_TILE_CELL_WIDTH * CellSize;
    int  L2CellSize = int(floor(log2(CellSize))); // Negative for cells smaller than a meter
    // The coordinate of the cell in the world, in cells. The origin of the render space is an
    // integer number of meters (RenderBase) and the cell size is a power of two of a meter, so
    // the cells of the origin split into a count and the remainder of a cell. The count comes from
    // shifts of the integers: it is exact wherever the world is. The remainder is added to the
    // position before the count, so that the sum stays close to the camera, where a float keeps
    // the fraction of a cell.
    int  Shift = max(L2CellSize, 0);
    int3 OriginCells = (View.RenderBase >> Shift) << max(-L2CellSize, 0);
    int  OriginRemainderMask = (int(1) << Shift) - 1;
    float3 CellsInRenderSpace = RenderPosition / CellSize
        + float3(View.RenderBase & OriginRemainderMask) / float(OriginRemainderMask + 1);
    int3 CellCoord = int3(floor(CellsInRenderSpace)) + OriginCells;
    int3 TileIndex = CellCoord >> HASHGRIDS_TILE_CELL_WIDTH_L2;
    float3 CellOffset3 = frac(CellsInRenderSpace)
        + float3(CellCoord & (HASHGRIDS_TILE_CELL_WIDTH - 1));
    // Geometries smaller than a tile may have different radiance responses for queries
    // come from outside of the tile and inside of the tile, so we hash them separately
    // Imagine a box small enough to fit in a tile, light queries from within the box
    // should get different values than queries from outside of the box
    bool bWithinTile = TraveledDistance < TileSize;
    uint4 Features0 = uint4(asuint(TileIndex), uint(max(0, 100 + L2CellSize)) + (bWithinTile ? 200 : 0));
    float3 QuantilizedViewDirection = floor(0.5f + 3 * (Direction * 0.5 + 0.5)); // 3 levels for each dimension
    // Pick a plane with the most normal component
    float3 Normal = abs(Direction);
    float  MaxComponent = max(Normal.x, max(Normal.y, Normal.z));
    uint2 CellOffset;
    uint DroppedAxisCoord; // cell coordinate along the dominant (dropped) axis
    uint DominantAxis;
    if(Normal.x == MaxComponent) {
        CellOffset = uint2(CellOffset3.y, CellOffset3.z);
        DroppedAxisCoord = uint(CellOffset3.x);
        DominantAxis = 0;
    } else if(Normal.y == MaxComponent) {
        CellOffset = uint2(CellOffset3.x, CellOffset3.z);
        DroppedAxisCoord = uint(CellOffset3.y);
        DominantAxis = 1;
    } else {
        CellOffset = uint2(CellOffset3.x, CellOffset3.y);
        DroppedAxisCoord = uint(CellOffset3.z);
        DominantAxis = 2;
    }
#ifdef HASHGRIDS_27_DIRECTION_BINS
    // r.world_cache.six_face_direction off: three levels per axis
    uint3 Features1 = QuantilizedViewDirection;
#else
    // The direction selects one of six entries by its dominant axis and the sign of its component.
    // The rays that arrive within about a quadrant of directions share the entry.
    uint3 Features1 = uint3(DominantAxis * 2u
        + ((DominantAxis == 0 ? Direction.x : (DominantAxis == 1 ? Direction.y : Direction.z)) < 0 ? 1u : 0u), 0u, 0u);
#endif
    // Fold the dropped axis coordinate into the hash: otherwise surfaces at different
    // depths along the dominant view axis (e.g. sun-lit ground and a dark wall base
    // within the same tile) collapse into the same cell and dilute each other.
    uint PositionHash = pcgHash(Features0);
    uint BucketHash = pcgHash(uint4(Features1, PositionHash + DroppedAxisCoord));
    BucketHash = max(BucketHash, 1); // 0 is reserved for empty slot marker
    HashGridsKey Result = (HashGridsKey)0;
    Result.BucketHash  = BucketHash;
    Result.CellOffset = CellOffset;
    Result.Level = uint(clamp(L2CellSize + 4, 0, HASHGRIDS_MAX_LEVEL - 1));
#ifdef HASHGRIDS_TILE_INFO
    Result.PositionHash = PositionHash;
    Result.Info = uint(clamp(L2CellSize + 4, 0, HASHGRIDS_MAX_LEVEL - 1))
        | (bWithinTile ? HASHGRIDS_TILE_INFO_WITHIN : 0u)
        | (uint(QuantilizedViewDirection.x) << HASHGRIDS_TILE_INFO_DIR_SHIFT)
        | (uint(QuantilizedViewDirection.y) << (HASHGRIDS_TILE_INFO_DIR_SHIFT + 2))
        | (uint(QuantilizedViewDirection.z) << (HASHGRIDS_TILE_INFO_DIR_SHIFT + 4))
        | (DominantAxis << HASHGRIDS_TILE_INFO_AXIS_SHIFT)
        | ((DominantAxis == 0 ? Direction.x : (DominantAxis == 1 ? Direction.y : Direction.z)) < 0
            ? HASHGRIDS_TILE_INFO_NEGATIVE : 0u)
        | (min(DroppedAxisCoord, HASHGRIDS_TILE_CELL_WIDTH - 1) << HASHGRIDS_TILE_INFO_LAYER_SHIFT);
#endif
    return Result;
}

uint HashGrids_GetCellIndex (uint TileIndex, uint2 CellOffset, uint MipLevel = 0) {
    uint Offsets[4] = {
        HASHGRIDS_TILE_CELL_MIP_OFFSET_0,
        HASHGRIDS_TILE_CELL_MIP_OFFSET_1,
        HASHGRIDS_TILE_CELL_MIP_OFFSET_2,
        HASHGRIDS_TILE_CELL_MIP_OFFSET_3
    };
    return TileIndex * HASHGRIDS_NUM_CELLS_PER_TILE + Offsets[MipLevel] + CellOffset.x + CellOffset.y * (uint(HASHGRIDS_TILE_CELL_WIDTH) >> MipLevel);
}

// Find and (if not found) allocate a slot in the hash table
// Return the slot index in the hash table.
uint HashGrids_FindAndAllocate (uint BucketHash, out bool bIsNewSlot) {
    uint BucketIndex = BucketHash % HashGrids_UB.NumBuckets;
    int TileRank = 0, BucketSlotIndex = INVALID_UINT;
    uint PrevBucketHash = 0;
    [unroll(HASHGRIDS_MAX_NUM_ENTRIES_SEARCHED_PER_BUCKET)]
    for(; TileRank < HashGrids_UB.MaxNumEntriesSearchedPerBucket; TileRank ++) {
        BucketSlotIndex = BucketIndex * HashGrids_UB.NumInterleavedEntriesPerBucket + TileRank;
        // The search goes on in the slots of the following buckets: it has to stop at the end of the table.
        if(BucketSlotIndex >= int(HashGrids_UB.NumBuckets * HashGrids_UB.NumInterleavedEntriesPerBucket)) break;
        // Try to allocate a tile (if it is empty)
        InterlockedCompareExchange(HashGrids_BucketHashBuffer[BucketSlotIndex], 0, BucketHash, PrevBucketHash);
        if(PrevBucketHash == 0) {
            break; // Allocated a new tile
        }
        if(PrevBucketHash == BucketHash) {
            break; // Found existing tile
        }
    }
    bIsNewSlot = PrevBucketHash == 0;
    if(BucketSlotIndex >= int(HashGrids_UB.NumBuckets * HashGrids_UB.NumInterleavedEntriesPerBucket)
        || TileRank == HashGrids_UB.MaxNumEntriesSearchedPerBucket) {
        return INVALID_UINT; // No more space in the table
    }
    return BucketSlotIndex;
}

// Find a slot in the hash table
// Return the slot index in the hash table.
uint HashGrids_Find (uint BucketHash) {
    uint BucketIndex = BucketHash % HashGrids_UB.NumBuckets;
    uint TileRank = 0, BucketSlotIndex = 0;
    uint PrevBucketHash = 0;
    [unroll(HASHGRIDS_MAX_NUM_ENTRIES_SEARCHED_PER_BUCKET)]
    for(; TileRank < HashGrids_UB.MaxNumEntriesSearchedPerBucket; TileRank ++) {
        BucketSlotIndex = BucketIndex * HashGrids_UB.NumInterleavedEntriesPerBucket + TileRank;
        // The search goes on in the slots of the following buckets: it has to stop at the end of the table.
        if(BucketSlotIndex >= HashGrids_UB.NumBuckets * HashGrids_UB.NumInterleavedEntriesPerBucket) break;
        PrevBucketHash = HashGrids_BucketHashBuffer[BucketSlotIndex];
        if(PrevBucketHash == BucketHash) {
            break; // Found existing tile
        }
        if(PrevBucketHash == 0) {
            break; // Not found, terminate the search
        }
    }
    return (PrevBucketHash == BucketHash) ? BucketSlotIndex : INVALID_UINT;
}

// Return the tile index if the tile is newly allocated. Otherwise return INVALID_UINT.
// The BucketSlotIndex is the slot index with corresponding hash in the hash table
// no matter the tile is newly allocated or not.
// ViewDirection is the view direction "watching" the cell
// HitNormal is the normal of the surface at RenderPosition, 0 without a surface (HashGrids_GetEntryKey).
// RenderPosition is in the render space of the current frame.
uint HashGrids_AllocateTile (
    float3 RenderPosition, float3 ViewDirection, float TraveledDistance,
    inout uint BucketSlotIndex, out uint2 CellOffset, float3 HitNormal = 0) {
    HashGridsKey Key = HashGrids_GetEntryKey(RenderPosition, ViewDirection, TraveledDistance, HitNormal);
    CellOffset = Key.CellOffset;
    bool bIsNewSlot = false;
    BucketSlotIndex = HashGrids_FindAndAllocate(Key.BucketHash, bIsNewSlot);
    if(BucketSlotIndex == INVALID_UINT) {
#ifdef HASHGRIDS_TILE_INFO
        HashGrids_CountTileEvent(Key.Level, HASHGRIDS_TILE_EVENT_ALLOC_NO_SLOT);
#endif
        return INVALID_UINT;
    }
    uint NewTileIndex = INVALID_UINT;
    if(bIsNewSlot) {
#ifdef HASHGRIDS_TILE_INFO
        HashGrids_CountTileEvent(Key.Level, HASHGRIDS_TILE_EVENT_ALLOC_REQUEST);
#endif
        // No previous tile found, allocate a new one
        int TileFreeListIndex = 0;
        InterlockedAdd(HashGrids_FreeTileCount[0], -1, TileFreeListIndex);
        TileFreeListIndex --;
        if(TileFreeListIndex >= 0) {
            // Free tile allocated.
            NewTileIndex = HashGrids_FreeTileListBuffer[TileFreeListIndex];
            // Register the tile to the active list
            uint ActiveListIndex;
            InterlockedAdd(HashGrids_ActiveTileCount[0], 1, ActiveListIndex);
            HashGrids_ActiveTileListBuffer[ActiveListIndex] = NewTileIndex;
            // Keep the key to index the tile for re-insertion
            HashGrids_TileBucketHashBuffer[NewTileIndex] = Key.BucketHash;
            HashGrids_TileLevelBuffer[NewTileIndex] = Key.Level;
#ifdef HASHGRIDS_TILE_INFO
            HashGrids_TileInfoBuffer[NewTileIndex] = uint2(Key.PositionHash, Key.Info);
#endif
            // Record the mapping from bucket slot to tile index for future lookups in this frame
            HashGrids_BucketTileIndexBuffer[BucketSlotIndex] = NewTileIndex;
#ifdef HASHGRIDS_TILE_INFO
            HashGrids_CountTileEvent(Key.Level, HASHGRIDS_TILE_EVENT_ALLOC_OK);
#endif
        }
        else {
            // The slot has been claimed above and its index still belongs to the entry that held the
            // slot in an earlier frame. Without a tile, the later hits of this entry in this frame
            // would deposit into and read that one.
            HashGrids_BucketTileIndexBuffer[BucketSlotIndex] = INVALID_UINT;
#ifdef HASHGRIDS_TILE_INFO
            HashGrids_CountTileEvent(Key.Level, HASHGRIDS_TILE_EVENT_ALLOC_NO_TILE);
#endif
        }
        // TODO overflow handling
    }
    // Initialize the timestamp for new tiles 
    if(IsValid(NewTileIndex)) { 
        uint Timestamp = HashGrids_UB.FrameIndex + 1;
        HashGrids_TileTimestampBuffer[NewTileIndex] = Timestamp;
        // Queue it up for update.
        uint UpdateListIndex = 0;
        InterlockedAdd(HashGrids_UpdateTileCount[0], 1, UpdateListIndex);
        HashGrids_UpdateTileListBuffer[UpdateListIndex] = NewTileIndex;
    }
    return NewTileIndex;
}

void HashGrids_TouchTile (uint TileIndex) {
    if(IsValid(TileIndex)) { 
        uint Timestamp = HashGrids_UB.FrameIndex + 1, PrevTimestamp = 0;
        InterlockedExchange(HashGrids_TileTimestampBuffer[TileIndex], Timestamp, PrevTimestamp);
        if(PrevTimestamp != Timestamp) {
            // This tile is touched (for the first time in this frame), queue it up for update.
            uint UpdateListIndex = 0;
            InterlockedAdd(HashGrids_UpdateTileCount[0], 1, UpdateListIndex);
            HashGrids_UpdateTileListBuffer[UpdateListIndex] = TileIndex;
        }
    }
}

float4 HashGrids_GetCellRadiance (uint CellIndex) {
    return UnpackFp16x4Safe(uint2(HashGrids_CellValueBuffer[CellIndex * 2 + 0],
                              HashGrids_CellValueBuffer[CellIndex * 2 + 1]));
}

float4 HashGrids_GetUpdateCellRadiance (uint CompactCellIndex) {
    return 
        HashGrids_RecoverRadianceSampleCount(uint4(
            HashGrids_UpdateCellValueXBuffer[CompactCellIndex * 4 + 0],
            HashGrids_UpdateCellValueXBuffer[CompactCellIndex * 4 + 1],
            HashGrids_UpdateCellValueXBuffer[CompactCellIndex * 4 + 2],
            HashGrids_UpdateCellValueXBuffer[CompactCellIndex * 4 + 3]
        ));
}

float4 HashGrids_GetFilteredRadiance(uint CellIndexMip0)
{
    uint TileIndex = CellIndexMip0 / HASHGRIDS_NUM_CELLS_PER_TILE;
    uint CellRank = CellIndexMip0 % HASHGRIDS_NUM_CELLS_PER_TILE;
    uint2 CellOffset = uint2(CellRank % HASHGRIDS_TILE_CELL_WIDTH, CellRank / HASHGRIDS_TILE_CELL_WIDTH);
    uint CellIndexMip1 = HashGrids_GetCellIndex(TileIndex, CellOffset / 2, 1);
    uint CellIndexMip2 = HashGrids_GetCellIndex(TileIndex, CellOffset / 4, 2);
    uint CellIndexMip3 = HashGrids_GetCellIndex(TileIndex, CellOffset / 8, 3);
    // Select best mip
    float4 Radiance;

    // Mip 0
    Radiance = HashGrids_GetCellRadiance(CellIndexMip0);
    
    // Mip 1
    Radiance = Radiance.w < HashGrids_UB.TargetSampleCount ?
         HashGrids_GetCellRadiance(CellIndexMip1) : Radiance;
    
    // Mip 2
    Radiance = Radiance.w < HashGrids_UB.TargetSampleCount ?
        HashGrids_GetCellRadiance(CellIndexMip2) : Radiance;
    
    // Mip 3
    Radiance = Radiance.w < HashGrids_UB.TargetSampleCount ?
        HashGrids_GetCellRadiance(CellIndexMip3) : Radiance;

    return Radiance;
}

uint HashGrids_CellIndexToCompactCellIndex (uint CellIndex) {
    uint TileIndex = CellIndex / HASHGRIDS_NUM_CELLS_PER_TILE;
    uint CellRank  = CellIndex % HASHGRIDS_NUM_CELLS_PER_TILE;
    return TileIndex * HASHGRIDS_TILE_CELL_MIP_OFFSET_1 + CellRank;
}


void HashGrids_AccumulateSamplesToCell (uint CompactCellIndex, float3 Radiance, uint SampleCount) {
    uint4 QuantilizedRadiance = HashGrids_QuantilizeRadianceSampleCount(float4(Radiance, SampleCount));
    if(dot(Radiance, 1.f.xxx) > 0) {
        InterlockedAdd(HashGrids_UpdateCellValueXBuffer[CompactCellIndex * 4 + 0], QuantilizedRadiance.x);
        InterlockedAdd(HashGrids_UpdateCellValueXBuffer[CompactCellIndex * 4 + 1], QuantilizedRadiance.y);
        InterlockedAdd(HashGrids_UpdateCellValueXBuffer[CompactCellIndex * 4 + 2], QuantilizedRadiance.z);
    }
    InterlockedAdd(HashGrids_UpdateCellValueXBuffer[CompactCellIndex * 4 + 3], QuantilizedRadiance.w);
}

#endif // HASH_GRID_CACHE_RESOURCES_HLSL