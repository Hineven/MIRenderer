/*
 * Created: 2025/11/9
 * Author:  hineven
 * See LICENSE for licensing.
 */
#include "r_direct_lighting.h"

#include "r_persistent.h"
#include "renderer/mi_renderer_view.h"
MI_NAMESPACE_BEGIN

static CVar<bool> CVar_DebugFreezeFrameSeed(
    "r.direct_lighting.debug.freeze_frame_seed",
    "Freeze the frame seed for debugging purposes.",
    false
);

CVar<bool> CVar_DirectLightingEnableSunSampling(
    "r.direct_lighting.enable_sun_sampling",
    "Include the directional light in surface direct-lighting RIS sampling.",
    true
);

static CVar<float> CVar_ShadowRayLengthMultiplier(
    "r.direct_lighting.shadow_ray_length_multiplier",
    "Multiplier for the shadow ray length for direct lighting occlusion tests.",
    0.998f
);

static CVar<bool> CVar_SSRT_Disabled(
    "r.direct_lighting.ssrt_disabled",
    "Disable screen space ray tracing. (NOTE: SSRT is buggy for now)",
    false
);

static CVar<float> CVar_SSRT_RelativeTexelThickness(
    "r.direct_lighting.ssrt_relative_texel_thickness",
    "Relative texel thickness for SSRT.",
    0.0002f
);

static CVar<bool> CVar_UseVisibilityWorldPosition(
    "r.direct_lighting.use_visibility_world_position",
    "Use exact Visibility-decoded surface positions for direct-lighting ray origins.",
    true
);

void FillUniformBufferForDirectLighting(RendererView * view, DirectLightingUB* DI_UB) {
    if (CVar_DebugFreezeFrameSeed.Get()) DI_UB->FrameIndex = 0;
    else DI_UB->FrameIndex = view->persistent_data_->frame_index_;
    DI_UB->ShadowRayTMax = static_cast<float>(view->camera_.far_plane);
    DI_UB->ShadowRayLengthMultiplier = CVar_ShadowRayLengthMultiplier.Get();
    DI_UB->UseVisibilityWorldPosition = CVar_UseVisibilityWorldPosition.Get() ? 1u : 0u;
    DI_UB->EnableSunSampling = CVar_DirectLightingEnableSunSampling.Get() ? 1u : 0u;
}

void FillUniformBufferForHybridTracing(RendererView *view, HybridTracingUB *UB) {
    UB->SSRT_Disabled = CVar_SSRT_Disabled.Get() ? 1 : 0;
    UB->SSRT_RelativeTexelThickness = CVar_SSRT_RelativeTexelThickness.Get();
    UB->RayContinuationBackwardBiasFactor = 1e-3f;
    UB->DefaultTMax = static_cast<float>(view->camera_.far_plane);
}

MI_NAMESPACE_END