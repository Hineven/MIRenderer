/*
 * Created: 2025/10/9
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MI_R_WORLD_RADIANCE_CACHE_H
#define MI_R_WORLD_RADIANCE_CACHE_H
#include <renderer/mi_cvar.h>
#include <rdg/rdg_resource.h>
#include "r_persistent.h"
#include "../shaders/shared/SharedHashGridCache.hlsl"

MI_NAMESPACE_BEGIN
// The same struct is in mi/renderer/shaders/resources/HashGridCacheResources.hlsl
struct HashGridWorldCacheUB {
    uint32_t MaxNumTiles;
    uint32_t FrameIndex;
    uint32_t MaxNumSamples;
    uint32_t Padding0;
    // The camera in the render space. The cell size grows with the distance to it, and the cache
    // is keyed with positions of that space.
    glm::vec3 Center;
    float InvCascadeRadius;

    float CellSize;
    uint32_t  NumBuckets;
    uint32_t  MaxNumEntriesSearchedPerBucket;
    uint32_t  NumInterleavedEntriesPerBucket;

    uint32_t  TargetSampleCount;
    glm::uvec3 Padding;
    // Near, mid and far tiles, by level. A tile that no hit read for that many frames is freed
    glm::uvec4 LifeSpanByZone;
    // The most tiles a zone keeps. Above it, its oldest tiles are freed. 0: no limit
    glm::uvec4 BudgetByZone;
};
static_assert(sizeof(HashGridWorldCacheUB) % 16 == 0);

BEGIN_SHADER_PARAMETERS(HashGridCommonParameters)
    // Tile allocator
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_FreeTileCount)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_FreeTileListBuffer)
    // Hash table for tiles
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_BucketHashBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_BucketTileIndexBuffer) // Store indices of tiles in the bucket
    // Tile properties
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_TileTimestampBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_TileBucketHashBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_TileLevelBuffer)
    // Statistics of the tiles. Bound only while r.debug.world_cache.tile_stats is on: the other
    // shader variants do not use them.
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_TileInfoBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_TileEventBuffer)
    // Cell values (radiance) cached in hash grids
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_CellValueBuffer) // 2 elements per cell
    // This is quantilized and atomic accumulated, and only contains mip0 cells
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_UpdateCellValueXBuffer) // 4 elements per cell
    // A list of tiles that should be updated this frame
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_UpdateTileCount)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_UpdateTileListBuffer)
    // A list of active tile indices
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_ActiveTileCountBeforeAllocationBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_ActiveTileCount)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_ActiveTileListBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_HistoryActiveTileCount)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_HistoryActiveTileListBuffer)
    // Of the frame: the ages of the tiles of the previous frame, then the age up to which each
    // zone keeps its tiles
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_TileAgeHistogram)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_TileEvictAge)

    SHADER_UNIFORM_BUFFER(HashGridWorldCacheUB, HashGrids_UB)
END_SHADER_PARAMETERS()

struct HashGridPersistentData : RefCounted<> {
    TRef<RDGBuffer> free_tile_count;
    TRef<RDGBuffer> free_tile_list_buffer;
    TRef<RDGBuffer> tile_timestamp_buffer;
    TRef<RDGBuffer> tile_bucket_hash_buffer;
    // The level of the entry of each tile. Its zone gives the life span and the budget of the tile.
    TRef<RDGBuffer> tile_level_buffer;
    // Statistics of the tiles (r.debug.world_cache.tile_stats). Per tile: the hash of its position
    // and the packed features of its entry. Null while the statistics are off.
    TRef<RDGBuffer> tile_info_buffer;
    TRef<RDGBuffer> cell_value_buffer;
    TRef<RDGBuffer> update_cell_value_x_buffer;

    TRef<RDGBuffer> active_tile_count;
    TRef<RDGBuffer> active_tile_list_buffer;

    // If the buffers need to be reset to inital state (possibly upon first start or buffer
    // reallocation)
    bool need_reset_ {true};

    // The direction key that the entries were created with (r.world_cache.six_face_direction,
    // r.world_cache.direction_with_normal)
    bool six_face_direction {false};
    bool direction_with_normal {false};

    bool MakeSureExists(
        RendererView * view, RenderGraphBuilder & builder
    ) ;

    void FinalUpdate (
        RendererView * view
    ) ;
};

struct WorldRadianceCacheData : RefCounted<> {
    TRef<RDGBuffer> bucket_hash_buffer;
    TRef<RDGBuffer> bucket_tile_index_buffer;
    TRef<RDGBuffer> update_tile_count_buffer;
    TRef<RDGBuffer> update_tile_list_buffer;
    TRef<RDGBuffer> active_tile_count_before_allocation_buffer;
    TRef<RDGBuffer> active_tile_count;
    TRef<RDGBuffer> active_tile_list_buffer;
    // Of the frame: the tiles of the previous frame by age, per zone, and the age up to which each
    // zone keeps its tiles
    TRef<RDGBuffer> tile_age_histogram;
    TRef<RDGBuffer> tile_evict_age;
    // Counters of the tiles of the frame, per level (r.debug.world_cache.tile_stats). Named so that
    // it can be exported. Null while the statistics are off.
    TRef<RDGBuffer> tile_event_buffer;

    void Allocate(
        RenderGraphBuilder & builder
    );
};

// Statistics of the tiles of the cache, for the world cache debug view. While it is off, the
// shader variants that keep the information per tile and count the events of the tiles are neither
// built nor used, and the buffers of the statistics are not created. Turning it on starts the cache
// over: the tiles allocated before carry no information.
extern CVar<bool> CVar_DebugWorldCacheTileStats;
// The macro of those shader variants
constexpr const char *kHashGridTileInfoMacro = "HASHGRIDS_TILE_INFO";

// The two switches of the direction key of the cache. A shader without macros has both, so the
// default variant, which the shader library builds at start up, is the one that GI uses. A switch
// that is off adds its macro, and that variant is built when it is first asked for. Every entry
// changes with either switch: the cache starts over.

// r.world_cache.six_face_direction: the direction selects the entry of the cache by its dominant
// axis and the sign of that component (six faces). Off: by its quantized components (27 bins).
extern CVar<bool> CVar_WorldCacheSixFaceDirection;
constexpr const char *kHashGrid27DirectionBinsMacro = "HASHGRIDS_27_DIRECTION_BINS";

// r.world_cache.direction_with_normal: the direction that selects the entry of a hit is the mean
// of the view direction and the geometry normal of the surface that was hit, before it is
// quantized. Off: the view direction alone.
extern CVar<bool> CVar_WorldCacheDirectionWithNormal;
constexpr const char *kHashGridDirectionWithoutNormalMacro = "HASHGRIDS_DIRECTION_WITHOUT_NORMAL";

struct RDGShaderInitializationInfo;
// The macros of the cache for a shader variant: that of the statistics while it is on, and those
// of the direction keys that are off. For the shaders that take the statistics buffers.
void AddHashGridCacheShaderMacros (RDGShaderInitializationInfo & ini);

constexpr static uint32_t kHashGridMaxNumTiles = 64 * 1024;
constexpr static uint32_t kHashGridMaxNumBuckets = 64 * 1024;
constexpr static uint32_t kHashGridNumElementsPerBucket = 2;
// The counter buffer holds this many uints
constexpr static uint32_t kHashGridTileEventCount = 16 * HASHGRIDS_MAX_LEVEL;

static_assert(kHashGridMaxNumBuckets * kHashGridNumElementsPerBucket  < 1 << std::max(32 - 2 * HASHGRIDS_TILE_CELL_WIDTH_L2, 0),
    "Too many bucket slots. Packing the bucket slot index & tile cell offset in a 32-bit integer won't work."
    "(Which is hard-coded in the shaders PackBucketSlotAndCellOffset)."
);

// TODO make the following two configurable
constexpr static float kHashGridCascadeRadius = 6.4f;
constexpr static float kHashGridCellSize = 0.1f;

template<typename T>
void FillParametersForHashGridCache (RendererView * view, T * params) {
    auto persistent = view->persistent_data_->hash_grid_persistent_data_;
    {
        if constexpr(requires{params->HashGrids_FreeTileCount;}) {
            params->HashGrids_FreeTileCount       = persistent->free_tile_count.Raw();
        }
        if constexpr(requires{params->HashGrids_FreeTileListBuffer;}) {
            params->HashGrids_FreeTileListBuffer  = persistent->free_tile_list_buffer.Raw();
        }
        auto w = view->world_cache_;
        if constexpr(requires{params->HashGrids_BucketHashBuffer;}) {
            params->HashGrids_BucketHashBuffer = w->bucket_hash_buffer.Raw();
        }
        if constexpr(requires{params->HashGrids_BucketTileIndexBuffer;}) {
            params->HashGrids_BucketTileIndexBuffer = w->bucket_tile_index_buffer.Raw();
        }
        if constexpr(requires{params->HashGrids_TileTimestampBuffer;}) {
            params->HashGrids_TileTimestampBuffer = persistent->tile_timestamp_buffer.Raw();
        }
        if constexpr(requires{params->HashGrids_TileBucketHashBuffer;}) {
            params->HashGrids_TileBucketHashBuffer = persistent->tile_bucket_hash_buffer.Raw();
        }
        if constexpr(requires{params->HashGrids_TileLevelBuffer;}) {
            params->HashGrids_TileLevelBuffer = persistent->tile_level_buffer.Raw();
        }
        if constexpr(requires{params->HashGrids_TileInfoBuffer;}) {
            params->HashGrids_TileInfoBuffer = persistent->tile_info_buffer.Raw();
        }
        if constexpr(requires{params->HashGrids_TileEventBuffer;}) {
            params->HashGrids_TileEventBuffer = w->tile_event_buffer.Raw();
        }
        if constexpr(requires{params->HashGrids_CellValueBuffer;}) {
            params->HashGrids_CellValueBuffer = persistent->cell_value_buffer.Raw();
        }
        if constexpr(requires{params->HashGrids_UpdateCellValueXBuffer;}) {
            params->HashGrids_UpdateCellValueXBuffer = persistent->update_cell_value_x_buffer.Raw();
        }
        if constexpr(requires{params->HashGrids_UpdateTileCount;}) {
            params->HashGrids_UpdateTileCount      = w->update_tile_count_buffer.Raw();
        }
        if constexpr(requires{params->HashGrids_UpdateTileListBuffer;}) {
            params->HashGrids_UpdateTileListBuffer = w->update_tile_list_buffer.Raw();
        }
        if constexpr(requires{params->HashGrids_ActiveTileCountBeforeAllocationBuffer;}) {
            params->HashGrids_ActiveTileCountBeforeAllocationBuffer = w->active_tile_count_before_allocation_buffer.Raw();
        }
        if constexpr(requires{params->HashGrids_ActiveTileCount;}) {
            params->HashGrids_ActiveTileCount = w->active_tile_count.Raw();
        }
        if constexpr(requires{params->HashGrids_ActiveTileListBuffer;}) {
            params->HashGrids_ActiveTileListBuffer = w->active_tile_list_buffer.Raw();
        }
        if constexpr(requires{params->HashGrids_HistoryActiveTileCount;}) {
            params->HashGrids_HistoryActiveTileCount = persistent->active_tile_count.Raw();
        }
        if constexpr(requires{params->HashGrids_HistoryActiveTileListBuffer;}) {
            params->HashGrids_HistoryActiveTileListBuffer = persistent->active_tile_list_buffer.Raw();
        }
        if constexpr(requires{params->HashGrids_TileAgeHistogram;}) {
            params->HashGrids_TileAgeHistogram = w->tile_age_histogram.Raw();
        }
        if constexpr(requires{params->HashGrids_TileEvictAge;}) {
            params->HashGrids_TileEvictAge = w->tile_evict_age.Raw();
        }
    }
}

// The life span of a tile in frames, per zone. A tile that no hit read for that many frames is
// freed. Near tiles are the levels below the mid field (32 m), mid tiles the levels below the far
// field (512 m), far tiles the rest.
extern CVar<int> CVar_WorldCacheNearTileLifeSpan;
extern CVar<int> CVar_WorldCacheMidTileLifeSpan;
extern CVar<int> CVar_WorldCacheFarTileLifeSpan;
// The most tiles a zone keeps, 0 for no limit. Above it, the zone frees its oldest tiles at the
// start of each frame, by age in steps of 16 frames.
extern CVar<int> CVar_WorldCacheMidTileBudget;
extern CVar<int> CVar_WorldCacheFarTileBudget;

FORCEINLINE void FillUniformBufferForHashGridCache (RendererView * view, HashGridWorldCacheUB * UB) {
    const uint32_t max_num_tiles = kHashGridMaxNumTiles;
    const uint32_t num_buckets = kHashGridMaxNumBuckets;
    const uint32_t num_elements_per_bucket = kHashGridNumElementsPerBucket;
    const float cascade_radius = kHashGridCascadeRadius;
    const float cell_size = kHashGridCellSize;
    UB->MaxNumTiles = max_num_tiles;
    UB->FrameIndex = view->persistent_data_->frame_index_;
    UB->MaxNumSamples = 128;
    UB->Padding0 = 0;
    UB->Center = view->view_common_params_->Camera.RenderPosition;
    UB->InvCascadeRadius = 1.f / cascade_radius;

    UB->CellSize = cell_size;
    UB->NumBuckets = num_buckets;
    mi_check(num_elements_per_bucket <= HASHGRIDS_MAX_NUM_ENTRIES_SEARCHED_PER_BUCKET, "Too many elements per bucket.");
    UB->MaxNumEntriesSearchedPerBucket = std::min(uint32_t(num_elements_per_bucket * 4), (uint32_t)HASHGRIDS_MAX_NUM_ENTRIES_SEARCHED_PER_BUCKET);
    UB->NumInterleavedEntriesPerBucket = num_elements_per_bucket;

    UB->TargetSampleCount = 64;
    UB->LifeSpanByZone = glm::uvec4(
        std::max(CVar_WorldCacheNearTileLifeSpan.Get(), 0),
        std::max(CVar_WorldCacheMidTileLifeSpan.Get(), 0),
        std::max(CVar_WorldCacheFarTileLifeSpan.Get(), 0),
        0
    );
    UB->BudgetByZone = glm::uvec4(
        0,
        std::max(CVar_WorldCacheMidTileBudget.Get(), 0),
        std::max(CVar_WorldCacheFarTileBudget.Get(), 0),
        0
    );
}

MI_NAMESPACE_END
#endif //MI_R_WORLD_RADIANCE_CACHE_H