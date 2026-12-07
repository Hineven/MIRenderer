// Common translucent primitive finalization, stable-sort gather and forward
// vertex pulling. Producers append straight-RGBA records; this shader owns the
// clamped GPU count and premultiplied over blending.
#include "shared/SharedView.hlsl"
#include "shared/SharedTranslucent.hlsl"
#include "resources/BindlessTextureResources.hlsl"
#include "resources/CommonSamplerResources.hlsl"
#include "headers/VertexShaderInstanceIndex.hlsl"

struct TranslucentDrawIndirectCommand {
    uint VertexCount;
    uint InstanceCount;
    uint FirstVertex;
    uint FirstInstance;
};

ConstantBuffer<TranslucentPrimitiveCapacityUB> CapacityUB;
StructuredBuffer<uint> RequestedCount;
RWStructuredBuffer<uint> RWDrawCount;
RWStructuredBuffer<TranslucentPrimitiveReadback> RWReadback;
RWStructuredBuffer<TranslucentDrawIndirectCommand> RWDrawCommand;

[numthreads(1, 1, 1)]
void FinalizeTranslucentPrimitives(uint tid : SV_DispatchThreadID) {
    if (tid != 0) return;
    const uint requested = RequestedCount[0];
    const uint written = min(requested, CapacityUB.Capacity);
    RWDrawCount[0] = written;
    RWReadback[0].Requested = requested;
    RWReadback[0].Written = written;
    RWReadback[0].Overflow = requested - written;
    RWReadback[0].Capacity = CapacityUB.Capacity;
    // Three vertices of one instance share a primitive. This avoids a 3*count
    // vertex-count overflow and leaves the instance count clamped by capacity.
    RWDrawCommand[0].VertexCount = 3;
    RWDrawCommand[0].InstanceCount = written;
    RWDrawCommand[0].FirstVertex = 0;
    RWDrawCommand[0].FirstInstance = 0;
}

StructuredBuffer<uint> OrdinalSortedIndices;
StructuredBuffer<uint> DepthKeys;
RWStructuredBuffer<uint> RWOrderedDepthKeys;

[numthreads(64, 1, 1)]
void GatherTranslucentDepthKeys(uint tid : SV_DispatchThreadID) {
    if (tid >= RWDrawCount[0]) return;
    RWOrderedDepthKeys[tid] = DepthKeys[OrdinalSortedIndices[tid]];
}

StructuredBuffer<TranslucentPrimitive> Primitives;
StructuredBuffer<uint> SortedIndirection;
Texture2D<float> LiquidDepth;

struct DrawTranslucentVSOut {
    float4 Position : SV_POSITION;
    float2 UV : TEXCOORD0;
    nointerpolation uint AlbedoMap : TEXCOORD1;
    nointerpolation uint Flags : TEXCOORD2;
    nointerpolation float4 BaseColor : TEXCOORD3;
};

DrawTranslucentVSOut DrawTranslucentVS(
    uint VertexID : SV_VertexID,
    VERTEX_SHADER_INSTANCE_INDEX_SV_PARAMS
) {
    const uint primitive_index = SortedIndirection[VS_INSTANCE_INDEX];
    const TranslucentPrimitive primitive = Primitives[primitive_index];
    float3 position = primitive.Position0;
    float2 uv = primitive.UV0;
    if (VertexID == 1) {
        position = primitive.Position1;
        uv = primitive.UV1;
    } else if (VertexID == 2) {
        position = primitive.Position2;
        uv = primitive.UV2;
    }
    DrawTranslucentVSOut output = (DrawTranslucentVSOut)0;
    output.Position = mul(View.Camera.RenderToNDC_ReversedZ, float4(position, 1));
    output.UV = uv;
    output.AlbedoMap = primitive.AlbedoMap;
    output.Flags = primitive.Flags;
    output.BaseColor = primitive.BaseColor;
    return output;
}

struct DrawTranslucentPSOut {
    float4 Under : SV_TARGET0;
    float4 Front : SV_TARGET1;
};

DrawTranslucentPSOut DrawTranslucentPS(DrawTranslucentVSOut input) {
    float4 color = input.BaseColor;
    if (input.AlbedoMap != 0xFFFFFFFFu) {
        const bool point_sampled = (input.Flags & TRANSLUCENT_PRIMITIVE_FLAG_POINT_SAMPLED) != 0;
        const float4 texel = point_sampled
            ? GetBindlessSRV(input.AlbedoMap).SampleLevel(PointWrapSampler, input.UV, 0)
            : GetBindlessSRV(input.AlbedoMap).SampleLevel(LinearWrapSampler, input.UV, 0);
        color *= texel;
    }
    if (color.a <= 1e-5f) discard;
    const float4 premultiplied = float4(color.rgb * color.a, color.a);
    const float liquid_depth = LiquidDepth.Load(uint3(uint2(input.Position.xy), 0));
    // Reversed-Z: a larger value is closer. The binary depth attachment has
    // already rejected everything behind it, so the other case is underwater.
    const bool in_front_of_liquid = input.Position.z > liquid_depth;
    DrawTranslucentPSOut output = (DrawTranslucentPSOut)0;
    output.Under = in_front_of_liquid ? 0.0f.xxxx : premultiplied;
    output.Front = in_front_of_liquid ? premultiplied : 0.0f.xxxx;
    return output;
}
