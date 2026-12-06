#ifndef SHARED_HASH_GRID_CACHE_HLSL
#define SHARED_HASH_GRID_CACHE_HLSL

#define HASHGRIDS_TILE_CELL_WIDTH 8
#define HASHGRIDS_TILE_CELL_WIDTH_L2 3 // log2(HASHGRIDS_TILE_CELL_WIDTH)
#define HASHGRIDS_TILE_CELL_INDEX_MASK (HASHGRIDS_TILE_CELL_WIDTH * HASHGRIDS_TILE_CELL_WIDTH - 1)
#define HASHGRIDS_MAX_NUM_ENTRIES_SEARCHED_PER_BUCKET 8
#define HASHGRIDS_TILE_CELL_MIP_OFFSET_0 0
#define HASHGRIDS_TILE_CELL_MIP_OFFSET_1 (HASHGRIDS_TILE_CELL_WIDTH * HASHGRIDS_TILE_CELL_WIDTH)
#define HASHGRIDS_TILE_CELL_MIP_OFFSET_2 (HASHGRIDS_TILE_CELL_MIP_OFFSET_1 + (HASHGRIDS_TILE_CELL_MIP_OFFSET_1 / 4))
#define HASHGRIDS_TILE_CELL_MIP_OFFSET_3 (HASHGRIDS_TILE_CELL_MIP_OFFSET_2 + (HASHGRIDS_TILE_CELL_MIP_OFFSET_1 / 16))
#define HASHGRIDS_NUM_CELLS_PER_TILE (HASHGRIDS_TILE_CELL_MIP_OFFSET_3 + 1)
// The levels of the cache. The level of a cell is log2 of its cell size + 4: level 0 is a
// 16th of a meter. The host side sizes the counter buffer of the tiles with it.
#define HASHGRIDS_MAX_LEVEL 16
// The zones of the cache. The near tiles are the levels below HASHGRIDS_FIRST_MID_LEVEL, the mid
// tiles the levels below HASHGRIDS_FIRST_FAR_LEVEL, the far tiles the rest. The life span and the
// budget of a tile are those of its zone.
#define HASHGRIDS_FIRST_MID_LEVEL 3
#define HASHGRIDS_FIRST_FAR_LEVEL 7
#define HASHGRIDS_NUM_ZONES 3
// The ages of the tiles are counted per that many frames. A zone that holds more tiles than its
// budget frees its tiles from the first age that crosses it, so it keeps up to one bin more.
#define HASHGRIDS_AGE_BIN 16
#define HASHGRIDS_AGE_BINS 64

#endif