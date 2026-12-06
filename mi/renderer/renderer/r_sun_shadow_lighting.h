/*
 * Created: 2026/11/28
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MI_R_SUN_SHADOW_LIGHTING_H
#define MI_R_SUN_SHADOW_LIGHTING_H

#include <core/refcounted.h>
#include <rdg/rdg_fwd.h>
#include <renderer/mi_renderer_fwd.h>

#include "../shaders/shared/SharedSunShadow.hlsl"

MI_NAMESPACE_BEGIN

struct SunShadowLightingData : public RefCounted<> {
    // R = near/full RT visibility, G = far clipmap visibility.
    TRef<RDGTexture> visibility;
    // Directional irradiance * NdotL * visibility, before the diffuse BRDF.
    TRef<RDGTexture> radiance;
    // Same-frame full-distance RT outputs, allocated only for debug dual mode.
    TRef<RDGTexture> reference_visibility;
    TRef<RDGTexture> reference_radiance;

    void Allocate(RenderGraphBuilder & builder, RendererView * view);
};

// Whether the sun reaches the surfaces through the shadow maps in this frame: the path is on, the
// clipmap is ready and the scene has a sun. The hit points of GI take the sun out of their light
// sampling then, and read the shadow maps like the surfaces do.
bool IsSunThroughShadowMaps (RendererView * view);

// The parameters of the sun-shadow queries of the frame: the sun, the limits of the march and the
// depth bias. Every consumer of the clipmap in the frame uses the same ones. For a frame without
// the path (IsSunThroughShadowMaps is false) they are all zero.
void FillSunShadowQueryUniformBuffer (RendererView * view, SunShadowLightingShaderParameters * UB);

MI_NAMESPACE_END

#endif // MI_R_SUN_SHADOW_LIGHTING_H
