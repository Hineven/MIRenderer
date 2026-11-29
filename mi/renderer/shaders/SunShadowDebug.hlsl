// Copy one sun-shadow array layer through the same sampled Texture2DArray path
// used by later shadow queries.

#include "shared/SharedSunShadow.hlsl"

Texture2DArray<float> SunShadowDepthArray;
[[vk::image_format("r32f")]] RWTexture2D<float> SunShadowDepthCopy;
ConstantBuffer<SunShadowDebugShaderParameters> Debug;

[numthreads(8, 8, 1)]
void CopySunShadowDepthLayer(uint2 DispatchID : SV_DispatchThreadID) {
    uint2 dimensions;
    uint layers;
    SunShadowDepthArray.GetDimensions(dimensions.x, dimensions.y, layers);
    if (any(DispatchID >= dimensions)) return;
    SunShadowDepthCopy[DispatchID] = SunShadowDepthArray.Load(uint4(DispatchID, Debug.Level, 0)).r;
}
