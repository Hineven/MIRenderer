/*
 * Created: 2026/2/27
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MI_R_DIRECTIONAL_LIGHT_H
#define MI_R_DIRECTIONAL_LIGHT_H

#include <renderer/mi_renderer_view.h>

#include "r_sky.h"
#include "../shaders/shared/SharedDirectionalLight.hlsl"

MI_NAMESPACE_BEGIN

FORCEINLINE void FillUniformBufferForDirectionalLight(RendererView *view, DirectionalLightUniform *UB) {
    auto & directional_light = view->scene_->directional_light_;
    auto light_direction = directional_light.direction;
    auto light_direction_len2 = glm::dot(light_direction, light_direction);
    if (directional_light.enabled && light_direction_len2 > 1e-8f) {
        auto to_sun = -glm::normalize(light_direction);
        UB->ToLightDirection = to_sun;
        UB->Enabled = 1;
        // The atmosphere attenuates the shared outer-space irradiance at ground level.
        UB->Irradiance = GetSolarIrradianceTOA(view->scene_)
            * ComputeAtmosphereSunTransmittance(to_sun);
    } else {
        UB->ToLightDirection = glm::vec3(0.f);
        UB->Enabled = 0;
        UB->Irradiance = glm::vec3(0.f);
    }
    UB->ShadowStrength = glm::clamp(directional_light.shadow_strength, 0.0f, 1.0f);
}

MI_NAMESPACE_END

#endif //MI_R_DIRECTIONAL_LIGHT_H
