#include "resources/HashGridCacheResources.hlsl"

[numthreads(WAVE_SIZE, 1, 1)]	
void ResetHashGrids (uint DispatchID : SV_DispatchThreadID) {
	if(DispatchID >= HashGrids_UB.MaxNumTiles) return;
	if(DispatchID == 0) {
		HashGrids_HistoryActiveTileCount[0] = 0;
		HashGrids_FreeTileCount[0] = HashGrids_UB.MaxNumTiles;
	}
	HashGrids_FreeTileListBuffer[DispatchID] = HashGrids_UB.MaxNumTiles - DispatchID - 1;
}

[numthreads(1, 1, 1)]
void ClearCounters () {
    HashGrids_ActiveTileCount[0] = 0;
    HashGrids_UpdateTileCount[0] = 0;
}

// The tiles of the previous frame by age: per zone, per HASHGRIDS_AGE_BIN frames. A zone that is
// over its budget cuts its tiles by age, at the first bin that crosses the budget.
[numthreads(WAVE_SIZE, 1, 1)]
void CountHashGridTileAges (uint DispatchID : SV_DispatchThreadID) {
    uint HistoryTileCount = min(HashGrids_HistoryActiveTileCount[0], HashGrids_UB.MaxNumTiles);
    if(DispatchID >= HistoryTileCount) return;
    uint TileIndex = HashGrids_HistoryActiveTileListBuffer[DispatchID];
    if(TileIndex >= HashGrids_UB.MaxNumTiles) return;
    uint Age = HashGrids_GetTileAge(TileIndex);
    uint Zone = HashGrids_GetZone(HashGrids_TileLevelBuffer[TileIndex]);
    uint Bin = min(Age, HASHGRIDS_AGE_BINS * HASHGRIDS_AGE_BIN - 1) / HASHGRIDS_AGE_BIN;
    InterlockedAdd(HashGrids_TileAgeHistogram[Zone * HASHGRIDS_AGE_BINS + Bin], 1);
}

// The age up to which each zone keeps its tiles in this frame: its life span, or less when the
// zone holds more tiles than its budget. It then keeps the newest bins that fit in the budget, so
// it keeps up to one bin more than the budget.
[numthreads(HASHGRIDS_NUM_ZONES, 1, 1)]
void PickHashGridTileEvictAges (uint DispatchID : SV_DispatchThreadID) {
    uint Zone = DispatchID;
    uint LifeSpan = HashGrids_UB.LifeSpanByZone[Zone];
    uint Budget = HashGrids_UB.BudgetByZone[Zone];
    uint EvictAge = LifeSpan;
    if(Budget != 0) {
        uint WithinLifeSpan = 0;
        for(uint Bin = 0; Bin < HASHGRIDS_AGE_BINS && Bin * HASHGRIDS_AGE_BIN <= LifeSpan; Bin ++) {
            WithinLifeSpan += HashGrids_TileAgeHistogram[Zone * HASHGRIDS_AGE_BINS + Bin];
        }
        if(WithinLifeSpan > Budget) {
            uint Count = 0;
            EvictAge = HASHGRIDS_AGE_BIN - 1;
            for(uint Bin = 0; Bin < HASHGRIDS_AGE_BINS; Bin ++) {
                uint Num = HashGrids_TileAgeHistogram[Zone * HASHGRIDS_AGE_BINS + Bin];
                if(Count + Num > Budget) break;
                Count += Num;
                EvictAge = (Bin + 1) * HASHGRIDS_AGE_BIN - 1;
            }
        }
    }
    HashGrids_TileEvictAge[Zone] = EvictAge;
}

[numthreads(WAVE_SIZE, 1, 1)]
void ReInsertHashGridTiles (uint DispatchID : SV_DispatchThreadID) {
    uint HistoryTileCount = min(HashGrids_HistoryActiveTileCount[0], HashGrids_UB.MaxNumTiles);
    if(DispatchID >= HistoryTileCount) return;
    uint TileIndex = HashGrids_HistoryActiveTileListBuffer[DispatchID];
    if(TileIndex >= HashGrids_UB.MaxNumTiles) return;
    uint Level = HashGrids_TileLevelBuffer[TileIndex];
    uint Zone = HashGrids_GetZone(Level);
    uint CurrentTimestamp = HashGrids_UB.FrameIndex + 1;
    uint TileTimestamp = HashGrids_TileTimestampBuffer[TileIndex];
    bool bShouldFreeTile = false;
    // A tile lives as long as hits read it, at most the life span of its zone, and its zone has
    // to be within its budget
    if(TileTimestamp + HashGrids_UB.LifeSpanByZone[Zone] < CurrentTimestamp) {
        bShouldFreeTile = true;
#ifdef HASHGRIDS_TILE_INFO
        HashGrids_CountTileEvent(Level, HASHGRIDS_TILE_EVENT_EXPIRED);
#endif
    } else if(TileTimestamp + HashGrids_TileEvictAge[Zone] < CurrentTimestamp) {
        bShouldFreeTile = true;
#ifdef HASHGRIDS_TILE_INFO
        HashGrids_CountTileEvent(Level, HASHGRIDS_TILE_EVENT_BY_BUDGET);
#endif
    }
    // Keep the tile (and insert to the hash table)
    uint TileBucketHash  = HashGrids_TileBucketHashBuffer[TileIndex];
    bool bIsNewSlot = false;
    uint SlotIndex = INVALID_UINT;
    if(!bShouldFreeTile) {
        // The hash table has been cleared, so just simply re-insert all living tiles
        // Try to insert the tile to the hash table
        SlotIndex = HashGrids_FindAndAllocate(TileBucketHash, bIsNewSlot);
    }
    if(IsInvalid(SlotIndex)) {
        // The hash table is full, we have to drop the tile
        bShouldFreeTile = true;
#ifdef HASHGRIDS_TILE_INFO
        if(TileTimestamp + HashGrids_UB.LifeSpanByZone[Zone] >= CurrentTimestamp) {
            HashGrids_CountTileEvent(Level, HASHGRIDS_TILE_EVENT_DROPPED);
        }
#endif
    }
    if(bShouldFreeTile) {
        // Free the tile
        int FreeListIndex;
        InterlockedAdd(HashGrids_FreeTileCount[0], 1, FreeListIndex);
        HashGrids_FreeTileListBuffer[FreeListIndex] = TileIndex;
        return ;
    }
    // A tile is in the list of the previous frame once, so an existing slot here belongs to
    // another tile: two entries whose hashes are alike. This tile is not reachable any more, the
    // hits of its entry find the slot of the other one. It goes back to the pool.
    if(!bIsNewSlot) {
        int FreeListIndex;
        InterlockedAdd(HashGrids_FreeTileCount[0], 1, FreeListIndex);
        HashGrids_FreeTileListBuffer[FreeListIndex] = TileIndex;
#ifdef HASHGRIDS_TILE_INFO
        HashGrids_CountTileEvent(Level, HASHGRIDS_TILE_EVENT_COLLISION);
#endif
        return ;
    }
#ifdef HASHGRIDS_TILE_INFO
    HashGrids_CountTileEvent(Level, HASHGRIDS_TILE_EVENT_KEPT);
#endif
    // Register the tile on the active list
    int ActiveListIndex;
    InterlockedAdd(HashGrids_ActiveTileCount[0], 1, ActiveListIndex);
    HashGrids_ActiveTileListBuffer[ActiveListIndex] = TileIndex;
    // Insert the tile to the hash table
    HashGrids_BucketTileIndexBuffer[SlotIndex] = TileIndex;
}

struct DispatchIndirectCommand {
    uint ThreadGroupCountX;
    uint ThreadGroupCountY;
    uint ThreadGroupCountZ;
    uint Padding;
};

RWStructuredBuffer<DispatchIndirectCommand> RWClearNewHashGridTileCellsIndirectCommandBuffer;

// Used to clear newly allocated hash grid tile cells
// Only the newly allocated cells should be cleared
[numthreads(1, 1, 1)]
void PrepareDispatchCommandForClearNewHashGridTileCells () {
	// Clip counters
	HashGrids_FreeTileCount[0] = max(HashGrids_FreeTileCount[0], 0);
	DispatchIndirectCommand Command = (DispatchIndirectCommand) 0;
	uint ActiveTileCount = min(HashGrids_ActiveTileCount[0], HashGrids_UB.MaxNumTiles);
	uint ActiveTileCountBeforeAllocation = min(
		HashGrids_ActiveTileCountBeforeAllocationBuffer[0], HashGrids_UB.MaxNumTiles);
	Command.ThreadGroupCountX = ActiveTileCount > ActiveTileCountBeforeAllocation
		? ActiveTileCount - ActiveTileCountBeforeAllocation : 0;
	Command.ThreadGroupCountY = 1;
	Command.ThreadGroupCountZ = 1;
	RWClearNewHashGridTileCellsIndirectCommandBuffer[0] = Command;
}


// Clear the cells of the newly allocated tiles. A tile keeps the radiance of the entry that used it
// before. The samples deposited into the tile in this frame are kept: they wait in
// HashGrids_UpdateCellValueXBuffer for FilterHashGrids and are the first samples of the new entry.
// (A free tile has nothing there: the filter empties it after every update.)
[numthreads(HASHGRIDS_TILE_CELL_MIP_OFFSET_1, 1, 1)]
void ClearNewHashGridTileCells (uint GroupID : SV_GroupID, uint LocalID : SV_GroupThreadID) {
    uint TileIndex = HashGrids_ActiveTileListBuffer[GroupID + HashGrids_ActiveTileCountBeforeAllocationBuffer[0]];
    uint Start = TileIndex * HASHGRIDS_NUM_CELLS_PER_TILE * 2;
    for(uint BaseCellOffset = 0; BaseCellOffset < (HASHGRIDS_NUM_CELLS_PER_TILE * 2);
        BaseCellOffset += HASHGRIDS_TILE_CELL_MIP_OFFSET_1) {
        uint DWordIndex = BaseCellOffset + LocalID;
        if(DWordIndex < (HASHGRIDS_NUM_CELLS_PER_TILE * 2)) {
            HashGrids_CellValueBuffer[Start + DWordIndex] = 0;
        }
    }
}

// Filter hits outside of the screen or without history radiance
groupshared float4 LocalHashGridTileRadiance[HASHGRIDS_TILE_CELL_WIDTH][HASHGRIDS_TILE_CELL_WIDTH];
// Filter hash grids
[numthreads(HASHGRIDS_TILE_CELL_WIDTH, HASHGRIDS_TILE_CELL_WIDTH, 1)]
void FilterHashGrids (uint GroupID : SV_GroupID, uint2 LocalID : SV_GroupThreadID) {
	uint  TileIndex  = HashGrids_UpdateTileListBuffer[GroupID];
	uint2 CellOffset = LocalID;
    // MIP 0
    {
        uint CellIndex     = HashGrids_GetCellIndex(TileIndex, CellOffset, 0);
		uint CompactCellIndex = HashGrids_CellIndexToCompactCellIndex(CellIndex);

        // Temporal accumulation
        float4 OldRadiance = HashGrids_GetCellRadiance(CellIndex);
        float4 NewRadiance = HashGrids_GetUpdateCellRadiance(CompactCellIndex);
        NewRadiance.rgb /= max(NewRadiance.w, 1.0f);
		float  SampleCount = min(OldRadiance.w + NewRadiance.w, HashGrids_UB.MaxNumSamples);
        
		float4 Radiance = float4(
			lerp(OldRadiance.rgb, NewRadiance.rgb, saturate(NewRadiance.w / SampleCount)),
			SampleCount
		);
        
        LocalHashGridTileRadiance[CellOffset.y][CellOffset.x] = float4(Radiance.rgb * SampleCount, SampleCount);
        uint2 PackedValue = PackFp16x4Safe(Radiance);
		HashGrids_CellValueBuffer[CellIndex * 2 + 0] = PackedValue.x;
		HashGrids_CellValueBuffer[CellIndex * 2 + 1] = PackedValue.y;

        // Clear scratch (the buffer is persistent across frames)
        HashGrids_UpdateCellValueXBuffer[4 * CompactCellIndex + 0] = 0;
        HashGrids_UpdateCellValueXBuffer[4 * CompactCellIndex + 1] = 0;
        HashGrids_UpdateCellValueXBuffer[4 * CompactCellIndex + 2] = 0;
        HashGrids_UpdateCellValueXBuffer[4 * CompactCellIndex + 3] = 0;
    }

    // MIP 1
    GroupMemoryBarrierWithGroupSync();
    if(all(CellOffset < HASHGRIDS_TILE_CELL_WIDTH / 2))
    {
        uint CellIndex     = HashGrids_GetCellIndex(TileIndex, CellOffset, 1);

        // Box filter
        float4 Radiance00 = LocalHashGridTileRadiance[2 * CellOffset.y + 0][2 * CellOffset.x + 0];
        float4 Radiance01 = LocalHashGridTileRadiance[2 * CellOffset.y + 0][2 * CellOffset.x + 1];
		float4 Radiance10 = LocalHashGridTileRadiance[2 * CellOffset.y + 1][2 * CellOffset.x + 0];
		float4 Radiance11 = LocalHashGridTileRadiance[2 * CellOffset.y + 1][2 * CellOffset.x + 1];

        float4 Radiance = (Radiance00 + Radiance01 + Radiance10 + Radiance11);

        LocalHashGridTileRadiance[2 * CellOffset.y][2 * CellOffset.x] = Radiance;
		uint2 PackedValue = PackFp16x4Safe(float4(Radiance.rgb / max(Radiance.w, 1), Radiance.w));
        HashGrids_CellValueBuffer[CellIndex * 2 + 0] = PackedValue.x;
		HashGrids_CellValueBuffer[CellIndex * 2 + 1] = PackedValue.y;
    }

    // MIP 2
    GroupMemoryBarrierWithGroupSync();
	if(all(CellOffset < HASHGRIDS_TILE_CELL_WIDTH / 4))
	{
		uint CellIndex     = HashGrids_GetCellIndex(TileIndex, CellOffset, 2);

		// Box filter
		float4 Radiance00 = LocalHashGridTileRadiance[4 * CellOffset.y + 0][4 * CellOffset.x + 0];
		float4 Radiance01 = LocalHashGridTileRadiance[4 * CellOffset.y + 0][4 * CellOffset.x + 2];
		float4 Radiance10 = LocalHashGridTileRadiance[4 * CellOffset.y + 2][4 * CellOffset.x + 0];
		float4 Radiance11 = LocalHashGridTileRadiance[4 * CellOffset.y + 2][4 * CellOffset.x + 2];

		float4 Radiance = (Radiance00 + Radiance01 + Radiance10 + Radiance11);

		LocalHashGridTileRadiance[4 * CellOffset.y][4 * CellOffset.x] = Radiance;
		uint2 PackedValue = PackFp16x4Safe(float4(Radiance.rgb / max(Radiance.w, 1), Radiance.w));
		HashGrids_CellValueBuffer[CellIndex * 2 + 0] = PackedValue.x;
		HashGrids_CellValueBuffer[CellIndex * 2 + 1] = PackedValue.y;
	}

	// MIP 3
	GroupMemoryBarrierWithGroupSync();
	if(all(CellOffset < HASHGRIDS_TILE_CELL_WIDTH / 8))
	{
		uint CellIndex     = HashGrids_GetCellIndex(TileIndex, CellOffset, 3);

		// Box filter
		float4 Radiance00 = LocalHashGridTileRadiance[8 * CellOffset.y + 0][8 * CellOffset.x + 0];
		float4 Radiance01 = LocalHashGridTileRadiance[8 * CellOffset.y + 0][8 * CellOffset.x + 4];
		float4 Radiance10 = LocalHashGridTileRadiance[8 * CellOffset.y + 4][8 * CellOffset.x + 0];
		float4 Radiance11 = LocalHashGridTileRadiance[8 * CellOffset.y + 4][8 * CellOffset.x + 4];

		float4 Radiance = (Radiance00 + Radiance01 + Radiance10 + Radiance11);

		// LocalHashGridTileRadiance[8 * CellOffset.y][8 * CellOffset.x] = Radiance;
		uint2 PackedValue = PackFp16x4Safe(float4(Radiance.rgb / max(Radiance.w, 1), Radiance.w));
		HashGrids_CellValueBuffer[CellIndex * 2 + 0] = PackedValue.x;
		HashGrids_CellValueBuffer[CellIndex * 2 + 1] = PackedValue.y;
	}
}