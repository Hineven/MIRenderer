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
CVar<bool> CVar_EnableTransmittanceLUT("r.sky.transmittance_lut", "Use the precomputed transmittance LUT for sun transmittance instead of marching", true);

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
    uint UseTransmittanceLUT;
    glm::vec3 Padding; // keep 16-byte alignment (must match the HLSL cbuffer size 112)
};


class DynamicSkyIntegrateShader : public RDGShader {
public:
    DECLARE_SHADER()
    BEGIN_SHADER_PARAMETERS(Parameters)
        SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)
        SHADER_UNIFORM_BUFFER(AtmosphereUB, Atmosphere)
        SHADER_RESOURCE_PARAMETER(SamplerState, LinearWrapSampler)
        SHADER_RESOURCE_PARAMETER(SamplerState, LinearEdgeSampler)
        SHADER_RESOURCE_PARAMETER(Texture2D, TransmittanceLUT)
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

class TransmittanceLUTBakeShader : public RDGShader {
public:
    DECLARE_SHADER()
    BEGIN_SHADER_PARAMETERS(Parameters)
        SHADER_UNIFORM_BUFFER(AtmosphereUB, Atmosphere)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, TransmittanceLUTOutput)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Parameters)
};

IMPLEMENT_RDG_COMPUTE_SHADER(TransmittanceLUTBakeShader, "mi/renderer/shaders/Sky.hlsl", "BakeTransmittanceLUT")

// Fill the per-frame atmosphere parameters shared by all sky / atmosphere passes.
// All constants are fixed for now; they will become CVars when dynamic tuning is needed.
static void FillAtmosphereUB(AtmosphereUB & atmosphere, RendererView *view) {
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
    atmosphere.RayleighScattering = glm::vec3(5.802e-6f, 13.558e-6f, 33.1e-6f);
    atmosphere.RayleighHeight = 8.0e3f;
    atmosphere.MieScattering = glm::vec3(3.996e-6f);
    atmosphere.MieHeight = 1.2e3f;
    atmosphere.MieAbsorption = 4.4e-6f;
    atmosphere.MiePhaseG = 0.76f;
    atmosphere.OzoneHeightRange = glm::vec2(10.0e3f, 40.0e3f);
    atmosphere.OzoneAbsorption = glm::vec3(0.650e-6f, 1.881e-6f, 0.085e-6f);
    atmosphere.PlanetRadius = 6360.0e3f;
    atmosphere.SolarIrradiance = sun_color * sun_intensity;
    atmosphere.AtmosphereRadius = 6460.0e3f;
    atmosphere.SunDirection = to_sun;
    atmosphere.SkyCubeResolution = view->dynamic_sky_.raw_skycube_
        ? view->dynamic_sky_.raw_skycube_->GetDesc().dimensions.width : 0;
    atmosphere.UseTransmittanceLUT = CVar_EnableTransmittanceLUT.Get() ? 1u : 0u;
}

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
    FillAtmosphereUB(*atmosphere, view);

    {
        auto params = builder.Allocate<DynamicSkyIntegrateShader::ShaderParameters>();
        params->View = view->view_common_params_;
        params->Atmosphere = atmosphere;
        params->LinearWrapSampler = RHI::Get().GetGlobalSamplers().linear_wrap;
        params->LinearEdgeSampler = RHI::Get().GetGlobalSamplers().linear_edge;
        params->TransmittanceLUT = view->transmittance_lut_.Raw();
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

// Bake the atmosphere transmittance LUT (256x64 R16G16B16A16_FLOAT, RGB = optical depth).
// The LUT depends only on the (currently fixed) atmosphere parameters and the camera-free
// spherical geometry, so it is re-baked every frame at negligible cost (2048 threads).
// Consumers: GetAtmosphereRadiance (dynamic sky) and later multi-scatter / aerial passes.
void Renderer::Render_UpdateTransmittanceLUT(RendererView *view, RenderGraphBuilder &builder) {
    if (!view->transmittance_lut_) return;
    auto &lib = RDGShaderLibrary::Get();
    auto bake_shader = lib.GetShader<TransmittanceLUTBakeShader>();
    if (!bake_shader) return;

    auto atmosphere = builder.Allocate<AtmosphereUB>();
    FillAtmosphereUB(*atmosphere, view);

    auto params = builder.Allocate<TransmittanceLUTBakeShader::ShaderParameters>();
    params->Atmosphere = atmosphere;
    params->TransmittanceLUTOutput = view->transmittance_lut_.Raw();

    Helpers::AddComputePass(builder, bake_shader, params, 256 / 8, 64 / 8, 1, RDGPassFlagBits::kNeverCull);
}

MI_NAMESPACE_END
