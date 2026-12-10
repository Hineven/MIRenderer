/*
 * Created: 2025/5/4
 * Author:  hineven
 * See LICENSE for licensing.
 */
#include "r_sky.h"
#include <renderer/mi_scene.h>

#include <algorithm>
#include <cmath>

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
CVar<bool> CVar_EnableMultiScatterLUT("r.sky.multiscatter", "Add the precomputed multi-scattering approximation to the dynamic sky", true);
CVar<bool> CVar_EnableAerialPerspective("r.sky.aerial_perspective", "Apply atmospheric transmittance and in-scattering (aerial perspective) to meshes in lighting composition", true);
CVar<bool> CVar_RebakeAerialPerspective(
    "r.sky.aerial_perspective.rebake",
    "Fully rebake both aerial-perspective LUTs for one frame, then reset this flag.",
    false);
// Aerosol (turbidity / humidity) scale: multiplies BOTH the Mie scattering and the Mie
// absorption, on the GPU (AtmosphereUB drives the sky cube, transmittance LUT, multi-
// scatter LUT, aerial perspective) and on the CPU replica (ComputeAtmosphereSunTrans-
// mittance -> the clouds' atmosphere-coupled SunIrradiance). 1.0 = the calibrated clear
// (dry) baseline; ~3 = hazy humid air (dimmer + warmer sun, brighter + whiter sky dome).
// Cloud-lighting generalization: everything downstream (SkyDomeAmbient dome integral,
// SunIrradiance) re-integrates per frame, so no baked constant may depend on this.
CVar<float> CVar_AtmosphereAerosolScale("r.atmosphere.aerosol_scale", "Aerosol/turbidity scale: multiplies Mie scattering + absorption everywhere (sky cube, transmittance, aerial perspective, cloud SunIrradiance CPU replica). 1.0 = dry clear baseline, ~3 = humid hazy.", 1.0f);
CVar<float> CVar_NightSkyRadiance(
    "r.sky.night_sky_radiance",
    "Zenith radiance of the clear moonless night sky, including airglow and unresolved starlight. "
    "Used by celestial environments and integrated into the environment cubemap.",
    0.001f);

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
    uint UseMultiScatterLUT;
    uint UsePreviousMultiScatterLUT;
    uint AerialUpdateSliceOffset;

    glm::vec3 MoonDirection;
    float MoonDirectionPadding;
    glm::vec3 MoonIrradiance;
    float MoonIrradiancePadding;
    glm::vec3 NightSkyRadiance;
    float Padding; // keep 16-byte alignment (must match the HLSL cbuffer size 160)
};
static_assert(sizeof(AtmosphereUB) == 160);


class DynamicSkyIntegrateShader : public RDGShader {
public:
    DECLARE_SHADER()
    BEGIN_SHADER_PARAMETERS(Parameters)
        SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)
        SHADER_UNIFORM_BUFFER(AtmosphereUB, Atmosphere)
        SHADER_RESOURCE_PARAMETER(SamplerState, LinearWrapSampler)
        SHADER_RESOURCE_PARAMETER(SamplerState, LinearEdgeSampler)
        SHADER_RESOURCE_PARAMETER(Texture2D, TransmittanceLUT)
        SHADER_RESOURCE_PARAMETER(Texture3D, MultiScatterLUT)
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

class MultiScatterSourceBakeShader : public RDGShader {
public:
    DECLARE_SHADER()
    BEGIN_SHADER_PARAMETERS(Parameters)
        SHADER_UNIFORM_BUFFER(AtmosphereUB, Atmosphere)
        SHADER_RESOURCE_PARAMETER(Texture2D, TransmittanceLUT)
        SHADER_RESOURCE_PARAMETER(Texture3D, PreviousMultiScatterLUT)
        SHADER_RESOURCE_PARAMETER(SamplerState, LinearEdgeSampler)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, MultiScatterSourceLUTOutput)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Parameters)
};

IMPLEMENT_RDG_COMPUTE_SHADER(MultiScatterSourceBakeShader, "mi/renderer/shaders/Sky.hlsl", "BakeMultiScatterSource")

class MultiScatterLUTBakeShader : public RDGShader {
public:
    DECLARE_SHADER()
    BEGIN_SHADER_PARAMETERS(Parameters)
        SHADER_UNIFORM_BUFFER(AtmosphereUB, Atmosphere)
        SHADER_RESOURCE_PARAMETER(Texture2D, MultiScatterSourceLUT)
        SHADER_RESOURCE_PARAMETER(SamplerState, LinearEdgeSampler)
        SHADER_RESOURCE_PARAMETER(RWTexture3D, MultiScatterLUTOutput)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Parameters)
};

IMPLEMENT_RDG_COMPUTE_SHADER(MultiScatterLUTBakeShader, "mi/renderer/shaders/Sky.hlsl", "BakeMultiScatterLUT")

class AerialPerspectiveLUTBakeShader : public RDGShader {
public:
    DECLARE_SHADER()
    BEGIN_SHADER_PARAMETERS(Parameters)
        SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)
        SHADER_UNIFORM_BUFFER(AtmosphereUB, Atmosphere)
        SHADER_RESOURCE_PARAMETER(Texture2D, TransmittanceLUT)
        SHADER_RESOURCE_PARAMETER(Texture2D, MultiScatterSourceLUT)
        SHADER_RESOURCE_PARAMETER(SamplerState, LinearEdgeSampler)
        SHADER_RESOURCE_PARAMETER(RWTexture3D, AerialPerspectiveLUTOutput)
        SHADER_RESOURCE_PARAMETER(RWTexture3D, AerialPerspectiveTransmittanceLUTOutput)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Parameters)
};

IMPLEMENT_RDG_COMPUTE_SHADER(AerialPerspectiveLUTBakeShader, "mi/renderer/shaders/Sky.hlsl", "BakeAerialPerspective")

class LiquidReflectionAerialPerspectiveLUTBakeShader : public RDGShader {
public:
    DECLARE_SHADER()
    BEGIN_SHADER_PARAMETERS(Parameters)
        SHADER_UNIFORM_BUFFER(AtmosphereUB, Atmosphere)
        SHADER_RESOURCE_PARAMETER(Texture2D, TransmittanceLUT)
        SHADER_RESOURCE_PARAMETER(Texture2D, MultiScatterSourceLUT)
        SHADER_RESOURCE_PARAMETER(SamplerState, LinearEdgeSampler)
        SHADER_RESOURCE_PARAMETER(RWTexture3D, LiquidReflectionAerialPerspectiveLUTOutput)
        SHADER_RESOURCE_PARAMETER(RWTexture3D, LiquidReflectionAerialPerspectiveTransmittanceLUTOutput)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Parameters)
};

IMPLEMENT_RDG_COMPUTE_SHADER(LiquidReflectionAerialPerspectiveLUTBakeShader,
    "mi/renderer/shaders/Sky.hlsl", "BakeLiquidReflectionAerialPerspective")

// --- Atmosphere physical constants (fixed for now; CVars when dynamic tuning is needed) ---
// Must stay in sync with the shader-side physics in Sky.hlsl (GetExtinction / GetScattering
// / the bake kernels) and with the CPU transmittance replica below.
constexpr glm::vec3 kRayleighScattering{5.802e-6f, 13.558e-6f, 33.1e-6f}; // β_R at sea level
constexpr float kRayleighHeight = 8.0e3f;                                 // H_R
constexpr glm::vec3 kMieScattering{3.996e-6f};                            // β_M at sea level
constexpr float kMieHeight = 1.2e3f;                                      // H_M
// α_M: UE's default MieAbsorptionScale is 0.000444 km^-1 (UE SkyAtmosphereComponent.cpp),
// i.e. 4.44e-7 m^-1. (An earlier value of 4.4e-6 was 10x too large; it darkened the
// near-ground/horizon air by turning the Mie single-scattering albedo into ~0.48.)
constexpr float kMieAbsorption = 4.44e-7f;                                // α_M
constexpr float kMiePhaseG = 0.76f;                                       // g
// Ozone tent: UE's default is TipAltitude 25 km, Width 15 km -> base spans 17.5..32.5 km.
constexpr glm::vec2 kOzoneHeightRange{17.5e3f, 32.5e3f};
constexpr glm::vec3 kOzoneAbsorption{0.650e-6f, 1.881e-6f, 0.085e-6f};    // κ_O3
constexpr float kPlanetRadius = 6360.0e3f;
constexpr float kAtmosphereRadius = 6460.0e3f;                            // 100km top

static glm::vec3 OzoneExtinctionAtHeight(float h) {
    // Replica of Sky.hlsl GetOzoneExtinction (tent density between OzoneHeightRange).
    if (h <= kOzoneHeightRange.x || h >= kOzoneHeightRange.y) return glm::vec3(0.0f);
    float mid = 0.5f * (kOzoneHeightRange.x + kOzoneHeightRange.y);
    float density = (h < mid) ? ((h - kOzoneHeightRange.x) / (mid - kOzoneHeightRange.x))
                              : ((kOzoneHeightRange.y - h) / (kOzoneHeightRange.y - mid));
    return kOzoneAbsorption * density;
}

static glm::vec3 ExtinctionAtHeight(float h) {
    // Replica of Sky.hlsl GetExtinction: Rayleigh + Mie scattering + Mie absorption + ozone.
    // The Mie terms carry the aerosol (humidity/turbidity) scale, matching the UB fill.
    const float aerosol = CVar_AtmosphereAerosolScale.Get();
    return kRayleighScattering * std::exp(-h / kRayleighHeight)
         + kMieScattering * aerosol * std::exp(-h / kMieHeight)
         + glm::vec3(kMieAbsorption * aerosol * std::exp(-h / kMieHeight))
         + OzoneExtinctionAtHeight(h);
}

glm::vec3 ComputeAtmosphereSunTransmittance(const glm::vec3 & to_sun, float altitude) {
    // CPU replica of the shader's transmittance-LUT physics for the sun ray: march from the
    // given altitude (default: ground) along the sun direction to the atmosphere top and
    // accumulate the optical depth (32 steps, same midpoint rule as the LUT bake).
    const glm::vec3 dir = glm::normalize(to_sun);
    const glm::vec3 p(0.0f, kPlanetRadius + std::max(altitude, 0.0f), 0.0f);
    const float b = glm::dot(p, dir);
    if (b < 0.0f) return glm::vec3(0.0f); // sun below the local horizon: fully occluded
    const float t_exit = -b + std::sqrt(b * b + kAtmosphereRadius * kAtmosphereRadius - glm::dot(p, p));
    constexpr int kSteps = 32;
    const float dt = t_exit / float(kSteps);
    glm::vec3 optical_depth(0.0f);
    for (int i = 0; i < kSteps; i++) {
        const float t = (float(i) + 0.5f) * dt;
        const glm::vec3 ps = p + dir * t;
        const float hs = glm::length(ps) - kPlanetRadius;
        optical_depth += ExtinctionAtHeight(hs) * dt;
    }
    return glm::exp(-optical_depth);
}

glm::vec3 GetSolarIrradianceTOA(const Scene * scene) {
    if (!scene) return kSolarIrradianceTOA;
    const auto & sun = scene->directional_light_;
    return sun.enabled
        ? kSolarIrradianceTOA * sun.color * std::max(sun.intensity, 0.0f)
        : glm::vec3(0.0f);
}

namespace {

struct SkyLightState {
    glm::vec3 to_sun {0.0f, 1.0f, 0.0f};
    glm::vec3 solar_irradiance {0.0f};
    glm::vec3 to_moon {0.0f, -1.0f, 0.0f};
    glm::vec3 moon_irradiance {0.0f};
};

glm::vec3 NormalizeOr(glm::vec3 direction, glm::vec3 fallback) {
    return glm::dot(direction, direction) > 1e-12f ? glm::normalize(direction) : fallback;
}

glm::vec3 GetNightSkyRadiance(const Scene * scene) {
    if (!scene || !scene->celestial_environment_.enabled) return glm::vec3(0.0f);
    return glm::vec3(0.8f, 0.9f, 1.0f) * std::max(CVar_NightSkyRadiance.Get(), 0.0f);
}

SkyLightState GetSkyLightState(const Scene * scene) {
    SkyLightState state;
    if (!scene) {
        state.solar_irradiance = kSolarIrradianceTOA;
        return state;
    }
    const auto & celestial = scene->celestial_environment_;
    if (celestial.enabled) {
        state.to_sun = NormalizeOr(celestial.sun_direction, state.to_sun);
        state.solar_irradiance = kSolarIrradianceTOA * celestial.sun_color
            * std::max(celestial.sun_intensity, 0.0f);
        state.to_moon = NormalizeOr(celestial.moon_direction, state.to_moon);
        state.moon_irradiance = kSolarIrradianceTOA * celestial.moon_color
            * std::max(celestial.moon_intensity, 0.0f) * glm::clamp(celestial.moon_illumination, 0.0f, 1.0f);
    } else {
        state.to_sun = NormalizeOr(-scene->directional_light_.direction, state.to_sun);
        state.solar_irradiance = GetSolarIrradianceTOA(scene);
    }
    return state;
}

} // namespace

void FillCelestialDiskUB(RendererView * view, CelestialDiskUB * UB) {
    const Scene * scene = view ? view->scene_ : nullptr;
    const SkyLightState state = GetSkyLightState(scene);
    UB->SunDirection = state.to_sun;
    UB->MoonDirection = state.to_moon;
    UB->SunRadiance = glm::vec3(0.0f);
    UB->MoonRadiance = glm::vec3(0.0f);
    UB->SunAngularRadius = 0.004675f;
    UB->MoonAngularRadius = 0.004675f;
    UB->Enabled = 0.0f;
    UB->Padding = 0.0f;
    if (!scene || !scene->celestial_environment_.enabled) return;
    const auto & celestial = scene->celestial_environment_;
    UB->SunAngularRadius = glm::clamp(celestial.sun_angular_radius, 0.0f, 0.25f);
    UB->MoonAngularRadius = glm::clamp(celestial.moon_angular_radius, 0.0f, 0.25f);
    UB->SunRadiance = state.solar_irradiance * 20.0f;
    // The screen-space sphere supplies the phase; atmospheric irradiance above
    // already carries the phase for the diffuse sky contribution.
    UB->MoonRadiance = kSolarIrradianceTOA * celestial.moon_color
        * std::max(celestial.moon_intensity, 0.0f) * 20.0f;
    UB->Enabled = 1.0f;
}

// Fill the per-frame atmosphere parameters shared by all sky / atmosphere passes.
static void FillAtmosphereUB(AtmosphereUB & atmosphere, RendererView *view) {
    const SkyLightState light = GetSkyLightState(view ? view->scene_ : nullptr);

    atmosphere.RayleighScattering = kRayleighScattering;
    atmosphere.RayleighHeight = kRayleighHeight;
    atmosphere.MieScattering = kMieScattering * CVar_AtmosphereAerosolScale.Get();
    atmosphere.MieHeight = kMieHeight;
    atmosphere.MieAbsorption = kMieAbsorption * CVar_AtmosphereAerosolScale.Get();
    atmosphere.MiePhaseG = kMiePhaseG;
    atmosphere.OzoneHeightRange = kOzoneHeightRange;
    atmosphere.OzoneAbsorption = kOzoneAbsorption;
    atmosphere.PlanetRadius = kPlanetRadius;
    // The sky integrates atmospheric attenuation; surface and cloud consumers apply their
    // altitude-specific transmittance to this same outer-space irradiance.
    atmosphere.SolarIrradiance = light.solar_irradiance;
    atmosphere.AtmosphereRadius = kAtmosphereRadius;
    atmosphere.SunDirection = light.to_sun;
    atmosphere.SkyCubeResolution = view->dynamic_sky_.raw_skycube_
        ? view->dynamic_sky_.raw_skycube_->GetDesc().dimensions.width : 0;
    atmosphere.UseTransmittanceLUT = CVar_EnableTransmittanceLUT.Get() ? 1u : 0u;
    atmosphere.UseMultiScatterLUT = CVar_EnableMultiScatterLUT.Get() ? 1u : 0u;
    atmosphere.UsePreviousMultiScatterLUT = 0u; // set per frame by Render_UpdateMultiScatterLUTs
    atmosphere.AerialUpdateSliceOffset = 0u;
    atmosphere.MoonDirection = light.to_moon;
    atmosphere.MoonDirectionPadding = 0.0f;
    atmosphere.MoonIrradiance = light.moon_irradiance;
    atmosphere.MoonIrradiancePadding = 0.0f;
    atmosphere.NightSkyRadiance = GetNightSkyRadiance(view ? view->scene_ : nullptr);
    atmosphere.Padding = 0.0f;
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
    // Multi-scatter fixed-point convergence window: large Sun or atmosphere
    // changes force the integrate for several frames. Small continuous changes
    // request one integration and reuse the existing fixed-point history.
    constexpr uint32_t kWarmupFrames = 8;
    if (!CVar_EnableDynamicSky.Get()) {
        // Force a re-integrate on re-enable; the cubemaps may be stale (or never written).
        if (view) view->dynamic_sky_.warmup_frames_left_ = kWarmupFrames;
        return;
    }
    if (!view->dynamic_sky_.raw_skycube_ || !view->dynamic_sky_.out_skycube_) return;

    // Integrate/blur caching: both passes are camera-independent functions of the
    // atmosphere state only. Skip them when the fingerprint is unchanged AND the
    // multi-scatter cross-frame iteration has had its warmup window to converge.
    auto & sky = view->dynamic_sky_;
    const SkyLightState light = GetSkyLightState(view->scene_);
    const glm::vec3 night_sky_radiance = GetNightSkyRadiance(view->scene_);
    const float aerosol = CVar_AtmosphereAerosolScale.Get();
    const uint32_t lut_flags =
        (CVar_EnableTransmittanceLUT.Get() ? 1u : 0u) | (CVar_EnableMultiScatterLUT.Get() ? 2u : 0u);
    const auto direction_exceeds = [](const glm::vec3 & current, const glm::vec3 & previous, float degrees) {
        if (glm::dot(previous, previous) < 1e-12f) return true;
        const float threshold = std::cos(glm::radians(degrees));
        return glm::dot(NormalizeOr(current, glm::vec3(0.0f, 1.0f, 0.0f)),
            NormalizeOr(previous, glm::vec3(0.0f, 1.0f, 0.0f))) < threshold;
    };
    const auto irradiance_exceeds = [](const glm::vec3 & current, const glm::vec3 & previous,
        float relative, float absolute) {
        const glm::vec3 difference = glm::abs(current - previous);
        const glm::vec3 threshold = glm::max(glm::vec3(absolute), glm::abs(previous) * relative);
        return glm::any(glm::greaterThan(difference, threshold));
    };
    const bool sun_direction_dirty = direction_exceeds(light.to_sun, sky.last_to_sun_, 0.05f);
    const bool sun_direction_jump = direction_exceeds(light.to_sun, sky.last_to_sun_, 2.0f);
    const bool solar_dirty = irradiance_exceeds(light.solar_irradiance, sky.last_solar_irradiance_, 0.005f, 0.001f);
    const bool solar_jump = irradiance_exceeds(light.solar_irradiance, sky.last_solar_irradiance_, 0.1f, 0.05f);
    const bool moon_present = glm::any(glm::greaterThan(light.moon_irradiance, glm::vec3(1e-5f)))
        || glm::any(glm::greaterThan(sky.last_moon_irradiance_, glm::vec3(1e-5f)));
    const bool moon_direction_dirty = moon_present
        && direction_exceeds(light.to_moon, sky.last_to_moon_, 0.05f);
    const bool lunar_dirty = irradiance_exceeds(light.moon_irradiance, sky.last_moon_irradiance_, 0.005f, 0.0001f);
    const bool night_sky_dirty = irradiance_exceeds(
        night_sky_radiance, sky.last_night_sky_radiance_, 0.005f, 0.000001f);
    const bool constants_changed = aerosol != sky.last_aerosol_scale_ || lut_flags != sky.last_lut_flags_;
    const bool dirty = sun_direction_dirty || solar_dirty || moon_direction_dirty || lunar_dirty
        || night_sky_dirty || constants_changed;
    if (dirty) {
        sky.last_to_sun_ = light.to_sun;
        sky.last_solar_irradiance_ = light.solar_irradiance;
        sky.last_to_moon_ = light.to_moon;
        sky.last_moon_irradiance_ = light.moon_irradiance;
        sky.last_night_sky_radiance_ = night_sky_radiance;
        sky.last_aerosol_scale_ = aerosol;
        sky.last_lut_flags_ = lut_flags;
        if (sun_direction_jump || solar_jump || constants_changed) sky.warmup_frames_left_ = kWarmupFrames;
        else sky.warmup_frames_left_ = std::max(sky.warmup_frames_left_, 1u);
    }
    if (sky.warmup_frames_left_ == 0) return; // sky cubemaps already hold this state
    sky.warmup_frames_left_--;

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
        params->TransmittanceLUT = view->persistent_data_->transmittance_lut_.Raw();
        params->MultiScatterLUT = view->persistent_data_->multi_scatter_.lut_[view->persistent_data_->multi_scatter_.lut_write_index_].Raw();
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
    if (!view->persistent_data_->transmittance_lut_) return;
    auto &lib = RDGShaderLibrary::Get();
    auto bake_shader = lib.GetShader<TransmittanceLUTBakeShader>();
    if (!bake_shader) return;

    auto atmosphere = builder.Allocate<AtmosphereUB>();
    FillAtmosphereUB(*atmosphere, view);

    auto params = builder.Allocate<TransmittanceLUTBakeShader::ShaderParameters>();
    params->Atmosphere = atmosphere;
    params->TransmittanceLUTOutput = view->persistent_data_->transmittance_lut_.Raw();

    Helpers::AddComputePass(builder, bake_shader, params, 256 / 8, 64 / 8, 1, RDGPassFlagBits::kNeverCull);
}

// Bake the multi-scattering LUTs: the isotropic source A(h, mu_sun) (2D 64x64) and the
// multi-scattered radiance M(h, mu_sun, mu_view) (32^3 as a 32-layer 2D-array). Depends on
// the transmittance LUT (RDG orders the passes by resource dependency).
// Cross-frame fixed-point iteration: the source term is A_single + A_multi, where A_multi is
// the average over view directions of the PREVIOUS frame's M-LUT (sampled in the shader).
// The two M-LUTs ping-pong; the iteration converges geometrically over a few frames and also
// low-pass filters atmosphere-parameter changes over time.
void Renderer::Render_UpdateMultiScatterLUTs(RendererView *view, RenderGraphBuilder &builder) {
    auto & ms = view->persistent_data_->multi_scatter_;
    if (!ms.source_lut_ || !ms.lut_[0] || !ms.lut_[1]) return;
    auto &lib = RDGShaderLibrary::Get();
    auto source_shader = lib.GetShader<MultiScatterSourceBakeShader>();
    auto lut_shader = lib.GetShader<MultiScatterLUTBakeShader>();
    if (!source_shader || !lut_shader) return;

    // This frame writes the partner of the last frame's write; the source pass reads the
    // last frame's write as iteration history (skipped on the first frame, no history yet).
    uint32_t write_index = 1 - ms.lut_write_index_;

    auto atmosphere = builder.Allocate<AtmosphereUB>();
    FillAtmosphereUB(*atmosphere, view);
    atmosphere->UsePreviousMultiScatterLUT = ms.lut_initialized_ ? 1u : 0u;
    ms.lut_initialized_ = true;

    {
        auto params = builder.Allocate<MultiScatterSourceBakeShader::ShaderParameters>();
        params->Atmosphere = atmosphere;
        params->TransmittanceLUT = view->persistent_data_->transmittance_lut_.Raw();
        params->PreviousMultiScatterLUT = ms.lut_[ms.lut_write_index_].Raw();
        params->LinearEdgeSampler = RHI::Get().GetGlobalSamplers().linear_edge;
        params->MultiScatterSourceLUTOutput = ms.source_lut_.Raw();
        Helpers::AddComputePass(builder, source_shader, params, 64 / 8, 64 / 8, 1, RDGPassFlagBits::kNeverCull);
    }
    {
        auto params = builder.Allocate<MultiScatterLUTBakeShader::ShaderParameters>();
        params->Atmosphere = atmosphere;
        params->MultiScatterSourceLUT = ms.source_lut_.Raw();
        params->LinearEdgeSampler = RHI::Get().GetGlobalSamplers().linear_edge;
        params->MultiScatterLUTOutput = ms.lut_[write_index].Raw();
        Helpers::AddComputePass(builder, lut_shader, params, 32 / 4, 32 / 4, 32 / 4, RDGPassFlagBits::kNeverCull);
    }

    ms.lut_write_index_ = write_index; // the integrate pass samples this frame's write
}

// Bake two distance slices of each aerial-perspective table per frame. The
// camera table uses a full-sphere direction grid centered at the camera; the
// reflection table uses an upper-hemisphere grid at the fixed sea level. Both
// converge over 16 frames and accept gradual atmosphere changes without a
// full-table spike. The one-shot CVar forces a complete bake of both tables.
void Renderer::Render_UpdateAerialPerspectiveLUT(RendererView *view, RenderGraphBuilder &builder) {
    const bool full_rebake = CVar_RebakeAerialPerspective.Get();
    if (!CVar_EnableDynamicSky.Get()) return;
    auto & persistent = *view->persistent_data_;
    if (!persistent.aerial_perspective_lut_ || !persistent.aerial_perspective_transmittance_lut_
        || !persistent.liquid_reflection_aerial_.radiance_lut_
        || !persistent.liquid_reflection_aerial_.transmittance_lut_) return;
    auto &lib = RDGShaderLibrary::Get();
    auto bake_shader = lib.GetShader<AerialPerspectiveLUTBakeShader>();
    auto reflection_shader = lib.GetShader<LiquidReflectionAerialPerspectiveLUTBakeShader>();
    if (!bake_shader || !reflection_shader) return;

    if (!persistent.aerial_luts_initialized_) {
        Helpers::Clear(builder, persistent.aerial_perspective_lut_.Raw(), glm::vec4(0.0f));
        Helpers::Clear(builder, persistent.aerial_perspective_transmittance_lut_.Raw(), glm::vec4(1.0f));
        Helpers::Clear(builder, persistent.liquid_reflection_aerial_.radiance_lut_.Raw(), glm::vec4(0.0f));
        Helpers::Clear(builder, persistent.liquid_reflection_aerial_.transmittance_lut_.Raw(), glm::vec4(1.0f));
        persistent.aerial_luts_initialized_ = true;
    }

    auto atmosphere = builder.Allocate<AtmosphereUB>();
    FillAtmosphereUB(*atmosphere, view);
    atmosphere->AerialUpdateSliceOffset = full_rebake ? 0u : persistent.aerial_update_slice_offset_;
    const uint32_t slice_groups = full_rebake ? 16u : 1u;

    auto params = builder.Allocate<AerialPerspectiveLUTBakeShader::ShaderParameters>();
    params->View = view->view_common_params_;
    params->Atmosphere = atmosphere;
    params->TransmittanceLUT = persistent.transmittance_lut_.Raw();
    params->MultiScatterSourceLUT = persistent.multi_scatter_.source_lut_.Raw();
    params->LinearEdgeSampler = RHI::Get().GetGlobalSamplers().linear_edge;
    params->AerialPerspectiveLUTOutput = persistent.aerial_perspective_lut_.Raw();
    params->AerialPerspectiveTransmittanceLUTOutput = persistent.aerial_perspective_transmittance_lut_.Raw();
    Helpers::AddComputePass(builder, bake_shader, params, 64 / 4, 64 / 4, slice_groups,
        RDGPassFlagBits::kNeverCull);

    auto reflection_params = builder.Allocate<LiquidReflectionAerialPerspectiveLUTBakeShader::ShaderParameters>();
    reflection_params->Atmosphere = atmosphere;
    reflection_params->TransmittanceLUT = persistent.transmittance_lut_.Raw();
    reflection_params->MultiScatterSourceLUT = persistent.multi_scatter_.source_lut_.Raw();
    reflection_params->LinearEdgeSampler = params->LinearEdgeSampler;
    reflection_params->LiquidReflectionAerialPerspectiveLUTOutput =
        persistent.liquid_reflection_aerial_.radiance_lut_.Raw();
    reflection_params->LiquidReflectionAerialPerspectiveTransmittanceLUTOutput =
        persistent.liquid_reflection_aerial_.transmittance_lut_.Raw();
    Helpers::AddComputePass(builder, reflection_shader, reflection_params, 32 / 4, 32 / 4, slice_groups,
        RDGPassFlagBits::kNeverCull);

    persistent.aerial_update_slice_offset_ = full_rebake
        ? 0u : (persistent.aerial_update_slice_offset_ + 2u) % 32u;
    if (full_rebake) CVar_RebakeAerialPerspective.Set(false);
}

MI_NAMESPACE_END
