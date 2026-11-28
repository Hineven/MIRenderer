/*
 * Created: 2026/11/27
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef SHARED_CULLING_HLSL
#define SHARED_CULLING_HLSL

#include "SharedCommon.hlsl"

MI_SHARED_HLSL_BEGIN

struct CullHistoryShaderParameters {
    float4x4 HistoryWorldToNDCReversedZ;
    uint2 HistoryHZBDimensions;
    uint2 HistoryFilmDimensions;
    uint HistoryValid;
    uint HistoryMipLevels;
    uint2 Padding;
};

struct DrawBatchCullShaderParameters {
    uint RangeCount;
    uint OutputCommandOffset;
    uint OutputFirstInstance;
    uint OutputCapacity;
    uint ItemCount;
    uint MaxIndexCount;
    uint MaxInstanceCount;
    uint PassMask;
};

SHADERONLY(ConstantBuffer<CullHistoryShaderParameters> History;)
SHADERONLY(ConstantBuffer<DrawBatchCullShaderParameters> Batch;)

MI_SHARED_HLSL_END

#endif // SHARED_CULLING_HLSL
