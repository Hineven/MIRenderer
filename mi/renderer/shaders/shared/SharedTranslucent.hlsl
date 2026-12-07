// This file is shared between shaders and C++ code.
#ifndef MI_RENDERER_SHADERS_SHARED_TRANSLUCENT_HLSL
#define MI_RENDERER_SHADERS_SHARED_TRANSLUCENT_HLSL
#include "SharedCommon.hlsl"

MI_SHARED_HLSL_BEGIN

// One independently sorted triangle. Positions and atlas-adjusted UVs are
// producer-neutral; the forward shader owns sampling and premultiplied blending.
struct TranslucentPrimitive {
    float3 Position0;
    float2 UV0;
    float3 Position1;
    float2 UV1;
    float3 Position2;
    float2 UV2;
    float4 BaseColor;
    uint AlbedoMap;
    uint Flags;
    uint2 Padding;
};
#ifdef __cplusplus
static_assert(sizeof(TranslucentPrimitive) == 92);
#endif

struct TranslucentPrimitiveCapacityUB {
    uint Capacity;
    uint3 Padding;
};

// Downloaded two frames later through the renderer's ordinary frame readback
// slots. Requested may exceed Capacity; Written is always clamped.
struct TranslucentPrimitiveReadback {
    uint Requested;
    uint Written;
    uint Overflow;
    uint Capacity;
};
#ifdef __cplusplus
static_assert(sizeof(TranslucentPrimitiveReadback) == 16);
#endif

#define TRANSLUCENT_PRIMITIVE_FLAG_POINT_SAMPLED 0x1u

MI_SHARED_HLSL_END

#endif // MI_RENDERER_SHADERS_SHARED_TRANSLUCENT_HLSL
