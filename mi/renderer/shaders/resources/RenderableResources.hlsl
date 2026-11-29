#ifndef RENDERABLE_RESOURCES_HLSL
#define RENDERABLE_RESOURCES_HLSL

#include "../shared/SharedRenderable.hlsl"

StructuredBuffer<RenderableHeader> RenderableHeaderBuffer;
// Local-to-base matrices and integer world bases are stored separately so the
// large translation is removed with integer arithmetic before float conversion.
StructuredBuffer<float3x4> RenderableTransformBuffer;
StructuredBuffer<int4> RenderableWorldBaseBuffer;
StructuredBuffer<float3x4> RenderableInverseTransformBuffer;
StructuredBuffer<float3x3> RenderableNormalTransformBuffer; // transpose(inverse(linear transform))
StructuredBuffer<float3x4> PrevRenderableTransformBuffer;
StructuredBuffer<int4> PrevRenderableWorldBaseBuffer;
StructuredBuffer<uint> RenderableHashBuffer;
StructuredBuffer<uint> PrevRenderableHashBuffer;

float3x4 GetRenderableToRenderTransform(uint Index, int3 RenderBase) {
    float3x4 Result = RenderableTransformBuffer[Index];
    const float3 Delta = float3(RenderableWorldBaseBuffer[Index].xyz - RenderBase);
    Result[0][3] += Delta.x;
    Result[1][3] += Delta.y;
    Result[2][3] += Delta.z;
    return Result;
}

float3x4 GetPrevRenderableToRenderTransform(uint Index, int3 RenderBase) {
    float3x4 Result = PrevRenderableTransformBuffer[Index];
    const float3 Delta = float3(PrevRenderableWorldBaseBuffer[Index].xyz - RenderBase);
    Result[0][3] += Delta.x;
    Result[1][3] += Delta.y;
    Result[2][3] += Delta.z;
    return Result;
}

// Compatibility path for systems that have not migrated to RenderSpace.
float3x4 GetRenderableToWorldTransform(uint Index) {
    float3x4 Result = RenderableTransformBuffer[Index];
    const float3 Base = float3(RenderableWorldBaseBuffer[Index].xyz);
    Result[0][3] += Base.x;
    Result[1][3] += Base.y;
    Result[2][3] += Base.z;
    return Result;
}

#endif
