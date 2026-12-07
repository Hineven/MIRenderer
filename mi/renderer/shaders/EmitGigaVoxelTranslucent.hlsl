// Emits GigaVoxel translucent ranges into the renderer's common per-frame
// primitive records. One wave visits sixteen subchunk ranges; lanes iterate
// the triangles of each range cooperatively, without a prefix expansion pass.
#include "shared/SharedView.hlsl"
#include "shared/SharedRenderable.hlsl"
#include "shared/SharedGigaVoxel.hlsl"
#include "shared/SharedTranslucent.hlsl"
#include "headers/Transform.hlsl"

#ifndef WAVE_SIZE
#error "WAVE_SIZE must be defined"
#endif

struct EmitGigaVoxelTranslucentUB {
    uint FirstCommand;
    uint CommandCapacity;
    uint CommandCountIndex;
    uint PrimitiveCapacity;
};
ConstantBuffer<EmitGigaVoxelTranslucentUB> UB;

struct GigaVoxelDrawIndexedIndirectCommand {
    uint IndexCount;
    uint InstanceCount;
    uint FirstIndex;
    uint VertexOffset;
    uint FirstInstance;
    uint3 Padding;
};

StructuredBuffer<GigaVoxelDrawIndexedIndirectCommand> DrawCommands;
StructuredBuffer<uint> DrawCommandCounts;
StructuredBuffer<uint4> RenderableIndexAndChunkIndexBuffer;
StructuredBuffer<RenderableHeader> RenderableHeaderBuffer;
StructuredBuffer<GigaVoxelHeader> GigaVoxelHeaderBuffer;
StructuredBuffer<GigaVoxelChunkHeader> GigaVoxelChunkHeaderBuffer;
StructuredBuffer<GigaVoxelChunkBaseTransform> GigaVoxelChunkTransformBuffer;
StructuredBuffer<GigaVoxelVertex> GigaVoxelVertexBuffer;
StructuredBuffer<uint> GigaVoxelIndexBuffer;
StructuredBuffer<uint> GigaVoxelMaterialBuffer;

RWStructuredBuffer<TranslucentPrimitive> RWPrimitives;
RWStructuredBuffer<uint> RWRequestedCount;
RWStructuredBuffer<uint> RWOrdinalKeys;
RWStructuredBuffer<uint> RWDepthKeys;
RWStructuredBuffer<uint> RWRecordIndices;

uint TranslucentDepthKey(float depth) {
    // Total ordering for finite floats, then reversed so ascending radix order
    // visits the farthest triangle first. Behind-camera triangles use the same
    // mapping and are clipped by the forward raster pass.
    const uint bits = asuint(depth);
    const uint ordered = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
    return ~ordered;
}

[numthreads(WAVE_SIZE, 1, 1)]
void EmitGigaVoxelTranslucent(
    uint GroupID : SV_GroupID,
    uint Lane : SV_GroupThreadID
) {
    const uint first_range = GroupID * 16;
    for (uint range = 0; range < 16; ++range) {
        const uint command_index = first_range + range;
        if (command_index >= UB.CommandCapacity) return;
#ifdef GIGA_VOXEL_TRANSLUCENT_GPU_CULLING
        if (command_index >= DrawCommandCounts[UB.CommandCountIndex]) return;
#endif
        const GigaVoxelDrawIndexedIndirectCommand command = DrawCommands[UB.FirstCommand + command_index];
        if (command.IndexCount == 0 || command.InstanceCount == 0) continue;
        const uint triangle_count = command.IndexCount / 3;
        const uint4 binding = RenderableIndexAndChunkIndexBuffer[command.FirstInstance];
        const GigaVoxelChunkHeader chunk = GigaVoxelChunkHeaderBuffer[binding.w];
        const GigaVoxelHeader gv = GigaVoxelHeaderBuffer[
            GetGigaVoxelInstanceHeader(RenderableHeaderBuffer[binding.x]).GigaVoxelIndex];
        const float3x4 chunk_to_render = GetGigaVoxelChunkToRenderTransform(
            GigaVoxelChunkTransformBuffer[binding.y], View.RenderBase);

        for (uint triangle_index = Lane; triangle_index < triangle_count; triangle_index += WAVE_SIZE) {
            const uint index_element = command.FirstIndex + triangle_index * 3;
            const uint i0 = GigaVoxelIndexBuffer[index_element + 0];
            const uint i1 = GigaVoxelIndexBuffer[index_element + 1];
            const uint i2 = GigaVoxelIndexBuffer[index_element + 2];
            const float3 p0 = GigaVoxelVertexBuffer[command.VertexOffset + i0].position;
            const float3 p1 = GigaVoxelVertexBuffer[command.VertexOffset + i1].position;
            const float3 p2 = GigaVoxelVertexBuffer[command.VertexOffset + i2].position;
            const float3 normal = normalize(cross(p1 - p0, p2 - p0));

            const uint chunk_triangle = (command.FirstIndex - chunk.IndexOffset) / 3 + triangle_index;
            const uint material = GigaVoxelMaterialBuffer[chunk.MaterialTableOffset + chunk_triangle];
            TranslucentPrimitive primitive = (TranslucentPrimitive)0;
            primitive.Position0 = TransformPoint(chunk_to_render, p0);
            primitive.Position1 = TransformPoint(chunk_to_render, p1);
            primitive.Position2 = TransformPoint(chunk_to_render, p2);
            primitive.BaseColor = float4(1, 1, 1, 1);
            primitive.AlbedoMap = 0xFFFFFFFFu;
            primitive.Flags = TRANSLUCENT_PRIMITIVE_FLAG_POINT_SAMPLED;
            if (chunk.MaterialMode == GIGA_VOXEL_MATERIAL_MODE_ATLAS) {
                const float2 tile_origin = GigaVoxelAtlasTileOriginUV(material & 0xFFFFu);
                const float2 tile_uv0 = GigaVoxelFaceTileUV(p0, normal);
                const float2 tile_uv1 = GigaVoxelFaceTileUV(p1, normal);
                const float2 tile_uv2 = GigaVoxelFaceTileUV(p2, normal);
                // Rebase the unit quad without wrapping its upper endpoint.
                // frac() at a vertex collapses both 0 and 1 to 0, while the
                // chunk-local coordinates alone would address unrelated tiles.
                const float2 uv_base = floor(min(tile_uv0, min(tile_uv1, tile_uv2)));
                primitive.UV0 = tile_origin + (tile_uv0 - uv_base) * GIGA_VOXEL_ATLAS_TILE_UV_EXTENT;
                primitive.UV1 = tile_origin + (tile_uv1 - uv_base) * GIGA_VOXEL_ATLAS_TILE_UV_EXTENT;
                primitive.UV2 = tile_origin + (tile_uv2 - uv_base) * GIGA_VOXEL_ATLAS_TILE_UV_EXTENT;
                primitive.AlbedoMap = gv.AtlasBindlessIndex;
            } else {
                primitive.BaseColor = float4(
                    float(material & 0xFFu),
                    float((material >> 8) & 0xFFu),
                    float((material >> 16) & 0xFFu), 255.0f) / 255.0f;
            }

            uint slot;
            InterlockedAdd(RWRequestedCount[0], 1, slot);
            if (slot >= UB.PrimitiveCapacity) continue;
            RWPrimitives[slot] = primitive;
            // This ordinal is deterministic for the current command layout and
            // unique per range-local triangle. Atomic append only picks storage.
            RWOrdinalKeys[slot] = triangle_index * UB.CommandCapacity + command_index;
            const float3 center = (primitive.Position0 + primitive.Position1 + primitive.Position2) / 3.0f;
            const float view_depth = -mul(View.Camera.RenderToView, float4(center, 1)).z;
            RWDepthKeys[slot] = TranslucentDepthKey(view_depth);
            RWRecordIndices[slot] = slot;
        }
    }
}
