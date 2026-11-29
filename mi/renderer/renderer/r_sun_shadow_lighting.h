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

MI_NAMESPACE_END

#endif // MI_R_SUN_SHADOW_LIGHTING_H
