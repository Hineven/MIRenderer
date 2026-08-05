/*
 * Created: 2025/5/4
 * Author:  hineven
 * See LICENSE for licensing.
 */
#include "r_sky.h"
#include <renderer/mi_scene.h>

#include "../include/renderer/r_geometry_buffer.h"
#include "r_internal_common.h"
#include "r_view_common.h"
#include "renderer/mi_texture.h"
#include "rdg/rdg_builder.h"
#include "rdg/rdg_cmd.h"
#include "rdg/rdg_helper.h"
#include "renderer/mi_cvar.h"

MI_NAMESPACE_BEGIN

CVar<bool> CVar_EnableDynamicSky("r.sky.enable_dynamic_sky", "Enable dynamic sky rendering", true);

struct AtmosphereUB {
    glm::vec3 RayleighScattering; // β_R at sea level
    float RayleighHeight;    // H_R = 8.0e3

    glm::vec3 MieScattering;      // β_M at sea level
    float MieHeight;         // H_M = 1.2e3

    float MieAbsorption;     // α_M
    float MiePhaseG;         // g = 0.76
    glm::vec2 OzoneHeightRange;   // (10e3, 40e3)

    glm::vec3 OzoneAbsorption;    // κ_O3
    float PlanetRadius;      // 6360e3

    glm::vec3 SolarIrradiance;    // 1.0 or TOA spectrum
    float AtmosphereRadius;  // 6460e3 (100km top)

    glm::vec3 SunDirection;
    uint SkyCubeResolution;
};


class DynamicSkyIntegrateShader : public RDGShader {
public:
    DECLARE_SHADER()
    BEGIN_SHADER_PARAMETERS(Parameters)
        SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)
        SHADER_UNIFORM_BUFFER(AtmosphereUB, Atmosphere)
        SHADER_RESOURCE_PARAMETER(SamplerState, LinearWrapSampler)
        SHADER_RESOURCE_PARAMETER(RWTexture2DArray, DynamicSkyOutput)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Parameters)
};

IMPLEMENT_RDG_COMPUTE_SHADER(DynamicSkyIntegrateShader, "mi/renderer/shaders/Sky.hlsl", "DynamicSkyIntegrate")

class DynamicSkyBlurShader : public RDGShader {
public:
    DECLARE_SHADER()
    BEGIN_SHADER_PARAMETERS(Parameters)
        SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)
        SHADER_UNIFORM_BUFFER(AtmosphereUB, Atmosphere)
        SHADER_RESOURCE_PARAMETER(TextureCube, DynamicSkyInput)
        SHADER_RESOURCE_PARAMETER(RWTexture2DArray, DynamicSkyBlurredOutput)
        SHADER_RESOURCE_PARAMETER(SamplerState, LinearWrapSampler)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Parameters)
};

IMPLEMENT_RDG_COMPUTE_SHADER(DynamicSkyBlurShader, "mi/renderer/shaders/Sky.hlsl", "DynamicSkyBlur")

RDGTexture *GetSceneEnvironmentMap(Scene *scene, RendererView *view, RenderGraphBuilder &builder) {
    if (CVar_EnableDynamicSky.Get() && view && view->dynamic_sky_.out_skycube_) {
        return view->dynamic_sky_.out_skycube_.Raw();
    }
    if (scene && scene->GetSkyTexture() && scene->GetSkyTexture()->GetDeviceTexture()) {
        return builder.Import(scene->GetSkyTexture()->GetDeviceTexture());
    }
    return nullptr;
}

uint32_t GetSceneEnvironmentMapMipLevels(Scene *scene, RendererView *view) {
    if (CVar_EnableDynamicSky.Get() && view && view->dynamic_sky_.out_skycube_) {
        return view->dynamic_sky_.out_skycube_->GetDesc().mip_levels;
    }
    if (scene && scene->GetSkyTexture() && scene->GetSkyTexture()->GetDeviceTexture()) {
        return scene->GetSkyTexture()->GetDeviceTexture()->GetDesc().mip_levels;
    }
    return 0;
}

void Renderer::Render_UpdateDynamicSky(RendererView *view, RenderGraphBuilder &builder) {
    if (!CVar_EnableDynamicSky.Get()) return;
    if (!view->dynamic_sky_.raw_skycube_ || !view->dynamic_sky_.out_skycube_) return;

    auto &lib = RDGShaderLibrary::Get();
    auto integrate_shader = lib.GetShader<DynamicSkyIntegrateShader>();
    auto blur_shader = lib.GetShader<DynamicSkyBlurShader>();
    if (!integrate_shader || !blur_shader) return;

    uint32_t face_size = view->dynamic_sky_.raw_skycube_->GetDesc().dimensions.width;
    if (face_size == 0) return;
    auto atmosphere = ctx.dynamic_sky.atmosphere = builder.Allocate<AtmosphereUB>();

    {
        // Direction TOWARD the sun (used by the atmosphere). Note: directional_light_.direction is
        // the light's *travel* direction (the rest of the renderer negates it to get ToLightDirection),
        // so the sun lives in the opposite direction.
        glm::vec3 to_sun = glm::vec3(0.0f, 1.0f, 0.0f);
        glm::vec3 sun_color = glm::vec3(1.0f);
        float sun_intensity = 1.0f;
        if (view->scene_) {
            to_sun = -view->scene_->directional_light_.direction;
            sun_color = view->scene_->directional_light_.color;
            sun_intensity = view->scene_->directional_light_.intensity;
        }
        if (glm::length(to_sun) < 1e-6f) to_sun = glm::vec3(0.0f, 1.0f, 0.0f);
        to_sun = glm::normalize(to_sun);

        // Use fixed constants currently
        atmosphere->RayleighScattering = glm::vec3(5.802e-6f, 13.558e-6f, 33.1e-6f);
        atmosphere->RayleighHeight = 8.0e3f;
        atmosphere->MieScattering = glm::vec3(3.996e-6f);
        atmosphere->MieHeight = 1.2e3f;
        atmosphere->MieAbsorption = 4.4e-6f;
        atmosphere->MiePhaseG = 0.76f;
        atmosphere->OzoneHeightRange = glm::vec2(10.0e3f, 40.0e3f);
        atmosphere->OzoneAbsorption = glm::vec3(0.650e-6f, 1.881e-6f, 0.085e-6f);
        atmosphere->PlanetRadius = 6360.0e3f;
        atmosphere->SolarIrradiance = sun_color * sun_intensity;
        atmosphere->AtmosphereRadius = 6460.0e3f;
        atmosphere->SunDirection = to_sun;
        atmosphere->SkyCubeResolution = view->dynamic_sky_.raw_skycube_->GetDesc().dimensions.width;
    }

    {
        auto params = builder.Allocate<DynamicSkyIntegrateShader::ShaderParameters>();
        params->View = view->view_common_params_;
        params->Atmosphere = atmosphere;
        params->LinearWrapSampler = RHI::Get().GetGlobalSamplers().linear_wrap;
        params->DynamicSkyOutput = view->dynamic_sky_.raw_skycube_.Raw();

        uint32_t groups = DivideAndRoundUp(face_size, 8u);
        Helpers::AddComputePass(builder, integrate_shader, params, groups, groups, 6, RDGPassFlagBits::kNeverCull);
    }

    {
        auto params = builder.Allocate<DynamicSkyBlurShader::ShaderParameters>();
        params->View = view->view_common_params_;
        params->Atmosphere = atmosphere;
        params->DynamicSkyInput = view->dynamic_sky_.raw_skycube_.Raw();
        params->DynamicSkyBlurredOutput = view->dynamic_sky_.out_skycube_.Raw();
        params->LinearWrapSampler = RHI::Get().GetGlobalSamplers().linear_wrap;

        uint32_t out_face_size = view->dynamic_sky_.out_skycube_->GetDesc().dimensions.width;
        uint32_t groups = DivideAndRoundUp(out_face_size, 8u);
        Helpers::AddComputePass(builder, blur_shader, params, groups, groups, 6, RDGPassFlagBits::kNeverCull);
    }

    // TODO mip generation
}

MI_NAMESPACE_END
