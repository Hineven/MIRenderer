// Depth-only rasterization into one sun-shadow clipmap array layer.

#include "shared/SharedSunShadow.hlsl"
#include "shared/SharedRenderable.hlsl"
#include "shared/SharedVertex.hlsl"
#include "shared/SharedMaterial.hlsl"
#include "shared/SharedGigaVoxel.hlsl"
#include "headers/Conventions.hlsl"
#include "headers/Transform.hlsl"
#include "headers/Math.hlsl"
#include "headers/VertexShaderInstanceIndex.hlsl"
#include "resources/IntersectionEvaluationResources.hlsl"

StructuredBuffer<uint2> RenderableIndexAndDescriptorIndexBuffer;
StructuredBuffer<uint4> RenderableIndexAndChunkIndexBuffer;
StructuredBuffer<GigaVoxelChunkHeader> GigaVoxelChunkHeaderBuffer;
StructuredBuffer<GigaVoxelChunkBaseTransform> GigaVoxelChunkTransformBuffer;
StructuredBuffer<GigaVoxelHeader> GigaVoxelHeaderBuffer;
StructuredBuffer<GigaVoxelVertex> GigaVoxelVertexBuffer;
StructuredBuffer<uint> GigaVoxelIndexBuffer;
StructuredBuffer<GigaVoxelChunkNonEmptySubchunkMetadata> GigaVoxelChunkNonEmptySubchunkMetadataBuffer;
StructuredBuffer<uint> GigaVoxelMaterialBuffer;

struct SunShadowStaticMeshVSOut {
    float4 Position : SV_POSITION;
    uint MaterialIndex : TEXCOORD0;
    float2 UV : TEXCOORD1;
};

SunShadowStaticMeshVSOut SunShadowStaticMeshVS(
    DefaultStaticMeshVertex Vertex,
    VERTEX_SHADER_INSTANCE_INDEX_SV_PARAMS
) {
    uint2 RenderableDescriptor = RenderableIndexAndDescriptorIndexBuffer[VS_INSTANCE_INDEX];
    uint RenderableIndex = RenderableDescriptor.x;
    uint DescriptorIndex = RenderableDescriptor.y;
    float3x4 ToRenderTransform = GetRenderableToRenderTransform(RenderableIndex, LightView.RenderBase);
    float3 RenderPosition = mul(ToRenderTransform, float4(Vertex.Position, 1));

    uint StaticMeshIndex = GetStaticMeshInstanceHeader(RenderableHeaderBuffer[RenderableIndex]).StaticMeshIndex;
    StaticMeshHeader StaticMeshHeader = StaticMeshHeaderBuffer[StaticMeshIndex];
    uint2 GeometryMaterialPair = StaticMeshDescriptionBuffer[
        StaticMeshHeader.DescriptionOffset + DescriptorIndex];

    SunShadowStaticMeshVSOut Output = (SunShadowStaticMeshVSOut)0;
    Output.Position = mul(LightView.RenderToNDCReversedZ, float4(RenderPosition, 1));
    Output.MaterialIndex = GeometryMaterialPair.y;
    Output.UV = Vertex.UV;
    return Output;
}

void SunShadowStaticMeshPS(SunShadowStaticMeshVSOut Input) {
    MaterialHeader Material = MaterialHeaderBuffer[Input.MaterialIndex];
    if ((Material.Flags & MATERIAL_FLAG_OPAQUE) == 0) {
        float Opacity = 1.0f;
        if (IsValid(Material.AlbedoMap)) {
            Opacity = GetBindlessSRV(Material.AlbedoMap).SampleLevel(LinearWrapSampler, Input.UV, 0).a;
        }
        if (Opacity < 0.9f) discard;
    }
}

struct SunShadowGigaVoxelVSOut {
    float4 Position : SV_POSITION;
    uint RenderableIndex : TEXCOORD0;
    uint GlobalChunkIndex : TEXCOORD1;
    uint SubchunkIndex : TEXCOORD2;
    uint FirstTriangle : TEXCOORD3;
};

SunShadowGigaVoxelVSOut SunShadowGigaVoxelVS(
    float3 Position SEMANTICS(position),
    VERTEX_SHADER_INSTANCE_INDEX_SV_PARAMS
) {
    uint4 RenderableChunk = RenderableIndexAndChunkIndexBuffer[VS_INSTANCE_INDEX];
    uint RenderableIndex = RenderableChunk.x;
    uint DrawItemIndex = RenderableChunk.y;
    const GigaVoxelChunkBaseTransform ChunkTransform = GigaVoxelChunkTransformBuffer[DrawItemIndex];
    const float3x4 ChunkToRender = GetGigaVoxelChunkToRenderTransform(ChunkTransform, LightView.RenderBase);
    const float3 RenderPosition = TransformPoint(ChunkToRender, Position);

    SunShadowGigaVoxelVSOut Output = (SunShadowGigaVoxelVSOut)0;
    Output.Position = mul(LightView.RenderToNDCReversedZ, float4(RenderPosition, 1));
    Output.RenderableIndex = RenderableIndex;
    Output.GlobalChunkIndex = RenderableChunk.w;
    // The binding word packs the subchunk and the first triangle of the range
    // the draw covers (see DrawGigaVoxel.hlsl).
    Output.SubchunkIndex = RenderableChunk.z & GIGA_VOXEL_DRAW_BINDING_SUBCHUNK_MASK;
    Output.FirstTriangle = RenderableChunk.z >> GIGA_VOXEL_DRAW_BINDING_SUBCHUNK_BITS;
    return Output;
}

void SunShadowGigaVoxelOpaquePS(SunShadowGigaVoxelVSOut Input) {
}

void SunShadowGigaVoxelMaskedPS(
    SunShadowGigaVoxelVSOut Input,
    uint ChunkPrimitiveIndex : SV_PrimitiveID,
    float3 Barycentrics : SV_BaryCentrics
) {
    uint RenderableIndex = Input.RenderableIndex;
    GigaVoxelHeader GV = GigaVoxelHeaderBuffer[
        GetGigaVoxelInstanceHeader(RenderableHeaderBuffer[RenderableIndex]).GigaVoxelIndex];
    GigaVoxelChunkHeader CH = GigaVoxelChunkHeaderBuffer[Input.GlobalChunkIndex];

    if (CH.MaterialMode == GIGA_VOXEL_MATERIAL_MODE_ATLAS && GV.AtlasBindlessIndex != 0xFFFFFFFFu) {
        uint SubchunkMetadataOffset, SubchunkMetadataCount;
        UnpackNonEmptySubchunkMetadataListOffset_Count(
            CH.NonEmptySubchunkMetadataListOffset_Count, SubchunkMetadataOffset, SubchunkMetadataCount);
        GigaVoxelChunkNonEmptySubchunkMetadata Subchunk =
            GigaVoxelChunkNonEmptySubchunkMetadataBuffer[SubchunkMetadataOffset + Input.SubchunkIndex];
        uint PrimitiveIndex = Input.FirstTriangle + ChunkPrimitiveIndex;
        uint MaterialEntry = GigaVoxelMaterialBuffer[
            CH.MaterialTableOffset + Subchunk.SubchunkIndexOffset / 3 + PrimitiveIndex];
        uint IndexOffset = CH.IndexOffset + Subchunk.SubchunkIndexOffset + PrimitiveIndex * 3;
        uint VertexBase = CH.VertexOffset + Subchunk.SubchunkVertexOffset;
        float3 P0 = GigaVoxelVertexBuffer[VertexBase + GigaVoxelIndexBuffer[IndexOffset + 0]].position;
        float3 P1 = GigaVoxelVertexBuffer[VertexBase + GigaVoxelIndexBuffer[IndexOffset + 1]].position;
        float3 P2 = GigaVoxelVertexBuffer[VertexBase + GigaVoxelIndexBuffer[IndexOffset + 2]].position;

        float BaryY = f16tof32(f32tof16(Barycentrics.y) & 0xFFFFu);
        float BaryZ = f16tof32(f32tof16(Barycentrics.z) & 0xFFFFu);
        float3 LocalPosition = P0 * (1.0 - BaryY - BaryZ) + P1 * BaryY + P2 * BaryZ;
        float3 FaceNormal = normalize(cross(P1 - P0, P2 - P0));
        float2 AtlasUV = GigaVoxelAtlasUV(
            GigaVoxelFaceTileUV(LocalPosition, FaceNormal),
            GigaVoxelAtlasTileOriginUV(MaterialEntry & 0xFFFFu));
        float Opacity = GetBindlessSRV(GV.AtlasBindlessIndex).SampleLevel(PointWrapSampler, AtlasUV, 0).a;
        if (Opacity < GIGA_VOXEL_ALPHA_MASK_CUTOFF) discard;
    }
}
