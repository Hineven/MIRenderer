// This file is shared between shaders and C++ code.
#ifndef MI_RENDERER_SHADERS_SHARED_GIGA_VOXEL_HLSL
#define MI_RENDERER_SHADERS_SHARED_GIGA_VOXEL_HLSL
#include "SharedCommon.hlsl"

MI_SHARED_HLSL_BEGIN

// =============================================================================
// GigaVoxel device-side header (per-asset).
//
// One GigaVoxel asset occupies a single bindless slot in the
// DeviceBindlessResourceAllocator; this header (stored in the
// GigaVoxelHeaderBuffer, indexed by the slot) carries the asset-level
// block-texture atlas bindless index (the atlas is process-global, shared by
// ALL GigaVoxel assets, like an MC resource pack). Per-chunk geometry
// addressing lives in GigaVoxelChunkHeader (one row per chunk, indexed by a
// global chunk index).
// =============================================================================
struct GigaVoxelHeader {
    uint AtlasBindlessIndex;  // Bindless descriptor index of the global block atlas (SRV)
    uint3 _Padding;
};

// =============================================================================
// GigaVoxelChunkHeader (per-chunk, geometry addressing + world placement).
//
// One row per chunk, stored in the global GigaVoxelChunkHeaderBuffer (owned by
// GigaVoxelGeometryHeap), indexed by a stable global chunk index assigned at
// AllocateChunk time. This is what lets a visibility-buffer pixel / RT hit
// recover the chunk's vertex/index span in the global uber buffers from just a
// chunk index — the RT instance_custom_index low 16 bits carry the
// chunk_header_index ([RTHeaderIndex:8][chunk_header_index:16], see
// GigaVoxelInstanceRTHeader below), and the visibility-buffer payload y stores
// the same global chunk index.
//
// Offsets follow the same convention as elsewhere:
//   - VertexOffset is measured in elements (sizeof(GigaVoxelVertex) units).
//   - IndexOffset  is measured in elements (sizeof(uint32) units).
//
// ChunkOrigin is the chunk-local -> world translation: vertices are stored in
// CHUNK-LOCAL space (origin at the chunk's min corner), and ChunkOrigin is the
// world position of that corner. The RT path gets this automatically via
// ObjectToWorld3x4() (the per-chunk TLAS instance transform); the raster /
// visibility path reads ChunkOrigin from here to place chunk-local vertices
// into world space.
//
// Atlas is intentionally NOT here: the block atlas is process-global (one
// MC-resource-pack), carried per-asset in GigaVoxelHeader.AtlasBindlessIndex.
// =============================================================================
struct GigaVoxelChunkHeader {
    uint VertexOffset;        // Offset into the vertex uber buffer (in elements)
    uint IndexOffset;         // Offset into the index  uber buffer (in elements)
    uint VertexCount;
    uint IndexCount;
    float3 ChunkOrigin;       // World position of the chunk's local-space origin
    // Offset (in elements) into the per-chunk non-empty subchunk metadata list, and count of entries (24 + 8 bits)
    uint NonEmptySubchunkMetadataListOffset_Count;
};

FORCEINLINE uint PackNonEmptySubchunkMetadataListOffset_Count(uint Offset, uint Count) {
    return (Count << 24) | (Offset & 0xFFFFFFu);
}
#ifndef __cplusplus
void UnpackNonEmptySubchunkMetadataListOffset_Count(uint Packed, out uint Offset, out uint Count) {
    Offset = Packed & 0xFFFFFFu;
    Count  = (Packed >> 24) & 0xFFu;
}
#endif

// =============================================================================
// Block atlas layout. Mirrors macromc::meshing::kAtlasTilesPerRow (see
// applications/macromc/meshing/include/meshing/types.h); the atlas dimensions
// and the per-tile UV extent are derived from this, never written out by hand.
// =============================================================================
#define GIGA_VOXEL_ATLAS_TILES_PER_ROW 256u
#define GIGA_VOXEL_ATLAS_TILE_UV_EXTENT (1.0f / float(GIGA_VOXEL_ATLAS_TILES_PER_ROW))

// =============================================================================
// GigaVoxelVertex: GPU-friendly vertex format for VC (Vanilla Chunk) geometry.
//
// Mirrors macromc::meshing::VoxelVertex field-for-field but lives in the
// renderer layer (no dependency on macromc). The macromc host code converts
// VoxelVertex -> GigaVoxelVertex at upload time.
//
// Positions are in CHUNK-LOCAL space: the origin is the chunk's min corner, so
// a vertex at local (0,0,0) sits at the chunk's world placement
// (GigaVoxelChunkHeader.ChunkOrigin). World position = ChunkOrigin + position.
// The per-chunk world placement is carried by the TLAS instance transform
// (ObjectToWorld3x4() in RT) and by GigaVoxelChunkHeader.ChunkOrigin in the
// raster / visibility path.
//
// Atlas UV: the vertex carries no per-vertex UV. A greedy quad tiles exactly
// one atlas tile per block, so the tile-local coordinate is recovered from the
// CHUNK-LOCAL position and the face normal at shading time (see
// GigaVoxelFaceTileUV in resources/GigaVoxelResources.hlsl). This keeps the
// tiling phase identical no matter how blocks were merged into quads.
// uv_base is the atlas-space origin (bottom-left) of the block's tile.
// =============================================================================
struct GigaVoxelVertex {
    float3 position;        // chunk-local vertex position (meters; world = ChunkOrigin + position)
    float3 normal;          // axis-aligned face normal (one of +-X/+-Y/+-Z)
    float2 uv_base;         // atlas-space origin (bottom-left) of the block's tile
    uint   texture_index;   // block tile index (== BlockDefinition::texture_index)
};

// =============================================================================
// GigaVoxelInstanceRTHeader (per-instance, RT-only side table).
//
// GigaVoxel is the only renderable type that packs type-specific data into the
// RT InstanceCustomIndex: the high 8 bits carry an index into this fixed-size
// (256-entry) side table, owned by the DeviceBindlessResourceAllocator. Each
// entry holds the GigaVoxelInstance's scene-level RenderableIndex (so RT hit
// shaders can still reach scene-level per-renderable buffers like Hash /
// PrevTransform) and the asset-level GigaVoxelIndex (so they can reach
// GigaVoxelHeaderBuffer for the atlas bindless index).
//
// This decouples the RT InstanceCustomIndex contract from every other
// renderable type (StaticMesh / VolumeGrid use the full 24 bits for the plain
// RenderableIndex). The RT shader decode path is:
//   InstanceCustomIndex -> [header_idx:8][chunk_header_idx:16]
//   GigaVoxelInstanceRTHeaderBuffer[header_idx] -> { RenderableIndex, GigaVoxelIndex }
//
// (The visibility-buffer raster path does NOT use this table: it already has
// the RenderableIndex from its per-draw upload and resolves the GigaVoxelIndex
// via RenderableHeaderBuffer[RenderableIndex], as for other renderable types.)
// =============================================================================
struct GigaVoxelInstanceRTHeader {
    uint RenderableIndex;  // -> RenderableHeaderBuffer / Hash / PrevTransform (scene-level)
    uint GigaVoxelIndex;   // -> GigaVoxelHeaderBuffer (asset-level atlas)
};

// Bit layout for the GigaVoxel RT InstanceCustomIndex.
// [GigaVoxelInstanceRTHeaderIndex:8 bits 16-23][chunk_header_index:16 bits 0-15].
// These constants are shared between C++ (packing) and HLSL (unpacking).
#define GIGA_VOXEL_RT_HEADER_INDEX_SHIFT 16u
#define GIGA_VOXEL_RT_HEADER_INDEX_MASK  (0xFFu << GIGA_VOXEL_RT_HEADER_INDEX_SHIFT)
#define GIGA_VOXEL_RT_CHUNK_INDEX_MASK   0xFFFFu

// Metadata for a non-empty 16x16 subchunk within a chunk
struct GigaVoxelChunkNonEmptySubchunkMetadata {
    uint32_t SubchunkVertexOffset;
    uint32_t SubchunkVertexCount;
    uint32_t SubchunkIndexOffset;
    uint32_t SubchunkIndexCount;
//     uint32_t SubchunkY;
//     uint32_t Opaque; // 0 or 1
};

#ifndef __cplusplus
// Decode a GigaVoxel RT InstanceCustomIndex into (header_idx, chunk_header_idx).
// Shader-only: HLSL `out` parameters have no C++ equivalent.
void DecodeGigaVoxelRTInstanceCustomIndex(uint IC, out uint HeaderIdx, out uint ChunkIdx) {
    HeaderIdx = (IC >> GIGA_VOXEL_RT_HEADER_INDEX_SHIFT) & 0xFFu;
    ChunkIdx  = IC & GIGA_VOXEL_RT_CHUNK_INDEX_MASK;
}
#endif // __cplusplus

MI_SHARED_HLSL_END

#endif
