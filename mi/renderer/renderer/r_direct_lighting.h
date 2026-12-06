/*
 * Created: 2025/11/9
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MI_R_DIRECT_LIGHTING_H
#define MI_R_DIRECT_LIGHTING_H
#include <renderer/mi_renderer_fwd.h>
MI_NAMESPACE_BEGIN

struct DirectLightingUB {
    uint32_t FrameIndex;
    float ShadowRayTMax;
    float ShadowRayLengthMultiplier;
    // Whether the surface direct lighting takes the position of a pixel from the decoded
    // position of the visibility buffer instead of recovering it from the depth
    uint32_t UseVisibilityPosition;
    uint32_t EnableSunSampling;
    uint32_t Padding[3];
};

struct HybridTracingUB {
    uint32_t SSRT_Disabled;
    float SSRT_RelativeTexelThickness;
    float RayContinuationBackwardBiasFactor;
    float DefaultTMax;
};


void FillUniformBufferForDirectLighting (RendererView * view, DirectLightingUB * UB) ;
void FillUniformBufferForHybridTracing (RendererView * view, HybridTracingUB * UB) ;

MI_NAMESPACE_END
#endif //MI_R_DIRECT_LIGHTING_H
