/*
 * Created: 2025/4/16
 * Author:  hineven
 * See LICENSE for licensing.
 */
#include "r_denoiser.h"
#include "r_diffuse_direct_lighting.h"
#include "r_diffuse_indirect_lighting.h"
#include "r_light_structure.h"
#include "r_sky.h"
#include "../include/renderer/r_geometry_buffer.h"
#include "r_volume_grid_direct_lighting.h"
#include "r_cloud.h"
#include "r_specular_indirect_lighting.h"
#include "r_specular_denoiser.h"
#include "r_sun_shadow_denoiser.h"
#include "r_sun_shadow_lighting.h"
#include "r_auto_exposure.h"
#include "rdg/rdg_shader.h"
#include "rdg/rdg_builder.h"
#include "rdg/rdg_cmd.h"
#include "renderer/mi_cvar.h"
#include "renderer/mi_renderer.h"
#include "r_view_common.h"
#include "rdg/rdg_helper.h"
#include "../renderer/r_persistent.h"
#include "renderer/mi_scene.h"
#include "renderer/mi_texture.h"
MI_NAMESPACE_BEGIN
static CVar<int> CVar_TonemapType(
    "r.output.tonemap_type",
    "Output tone mapper: 0 = ACES (Narkowicz fit), 1 = AMD FidelityFX LPM (Rec.709)",
    1
);

static CVar<bool> CVar_EnableAccumulation(
    "r.composition.enable_accumulation",
    "Enable accumulation for final radiance across frames",
    false
);

static CVar<bool> CVar_UseDenoisedDirectLighting(
    "r.composition.use_denoised_direct_lighting",
    "Use denoised direct lighting for the final composition",
    true
);

static CVar<bool> CVar_UseDenoisedIndirectLighting(
    "r.composition.use_denoised_indirect_lighting",
    "Use denoised indirect (diffuse & volume) lighting in final composition",
    true
);

static CVar<bool> CVar_EnableDiffuseDirect(
    "r.composition.enable_diffuse_direct",
    "Enable diffuse direct contribution in composition",
    true
);
static CVar<bool> CVar_EnableDiffuseIndirect(
    "r.composition.enable_diffuse_indirect",
    "Enable diffuse indirect contribution in composition",
    true
);
static CVar<bool> CVar_EnableVolumeDirect(
    "r.composition.enable_volume_direct",
    "Enable volume direct contribution in composition",
    true
);
static CVar<bool> CVar_EnableVolumeIndirect(
    "r.composition.enable_volume_indirect",
    "Enable volume indirect contribution in composition",
    true
);
static CVar<bool> CVar_EnableVolumeGridDirect(
    "r.composition.enable_volume_grid_direct",
    "Enable volume grid direct contribution in composition",
    true
);
static CVar<bool> CVar_EnableSpecularIndirect(
    "r.composition.enable_specular_indirect",
    "Enable the specular indirect contribution (reflections) in composition. Also enables the "
    "diffuse / specular energy split of the metallic-roughness model.",
    true
);
static CVar<bool> CVar_UseDenoisedSpecularIndirect(
    "r.composition.use_denoised_specular_indirect",
    "Use the denoised specular reflection in the final composition",
    true
);

// TAA debug visualization. 0=off, 1=jitter magnitude (verifies jitter reaches shader),
// 2=current sample raw, 3=history sample raw, 4=NaN/Inf/negative heatmap (finds bad pixels).
static CVar<int> CVar_TAADebugMode("r.taa.debug_mode", "TAA debug visualization mode", 0);

// The shading of the liquid layer (LiquidShading.hlsl).
static CVar<glm::vec3> CVar_LiquidAbsorption(
    "r.liquid.absorption",
    "Absorption coefficient of the liquid per metre, rgb.",
    glm::vec3{0.35f, 0.07f, 0.04f}
);
// TODO move to a lit path (this is unlit).
static CVar<glm::vec3> CVar_LiquidScattering(
    "r.liquid.scattering",
    "Radiance of the light scattered inside the liquid, rgb.",
    glm::vec3{0.02f, 0.10f, 0.16f}
);
static CVar<float> CVar_LiquidWaveStrength(
    "r.liquid.wave_strength",
    "Strength of the waves in the normal of the surface of the liquid.",
    0.04f
);
static CVar<float> CVar_LiquidWaveSpeed(
    "r.liquid.wave_speed",
    "Speed of the waves of the liquid surface, relative to Photon's default. 0 freezes the pattern.",
    1.0f
);
static CVar<float> CVar_LiquidRefractionStrength(
    "r.liquid.refraction_strength",
    "Strength of the refraction through the liquid, as a fraction of the offset of its samples.",
    1.0f
);
static CVar<float> CVar_LiquidRefractionMaxOffset(
    "r.liquid.refraction_max_offset",
    "Largest offset of the samples of the refraction through the liquid, in pixels.",
    256.0f
);
static CVar<float> CVar_LiquidRefractionDepthCap(
    "r.liquid.refraction_depth_cap",
    "Largest water-layer distance used to displace refraction samples, in metres. "
    "Absorption still uses the uncapped distance, matching Photon's silhouette control.",
    8.0f
);
static CVar<float> CVar_LiquidSurfaceThickness(
    "r.liquid.surface_thickness",
    "Thickness taken for a surface of the liquid that is seen from below with nothing behind it, in metres.",
    1.0f
);

class LightingCompositionShader : public RDGShader {
public:
    struct LightingCompositionUB {
        uint32_t EnableAccumulation;
        uint32_t EnableDiffuseDirect;
        uint32_t EnableDiffuseIndirect;
        uint32_t EnableVolumeDirect;
        uint32_t EnableVolumeIndirect;
        uint32_t EnableVolumeGridDirect;
        float  EnvironmentMapLOD;
        uint   EnableCloud;
        float3 EnvironmentMapMultiplier;
        uint   EnableSpecularIndirect;
        uint   EnableAerialPerspective;
        float3 Padding3; // keep 16-byte alignment (cbuffer size rounds to 64)
    };
    BEGIN_SHADER_PARAMETERS(Params)
        SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)
        SHADER_UNIFORM_BUFFER(LightingCompositionUB, UB)
        SHADER_UNIFORM_BUFFER(CelestialDiskUB, Celestial)
        SHADER_RESOURCE_PARAMETER(Texture2D, DiffuseDirectLightingTexture)
        SHADER_RESOURCE_PARAMETER(Texture2D, SunDirectLightingTexture)
        SHADER_RESOURCE_PARAMETER(Texture2D, DiffuseIndirectLightingTexture)
        SHADER_RESOURCE_PARAMETER(Texture2D, SpecularIndirectLightingTexture)
        SHADER_RESOURCE_PARAMETER(Texture2D, VolumeDirectLightingTexture)
        SHADER_RESOURCE_PARAMETER(Texture2D, VolumeIndirectLightingTexture)
        SHADER_RESOURCE_PARAMETER(Texture2D, VolumeGridDirectLightingTexture)
        SHADER_RESOURCE_PARAMETER(Texture2D, CloudRadiance)
        SHADER_RESOURCE_PARAMETER(Texture2D, CloudDepthFull)
        SHADER_RESOURCE_PARAMETER(TextureCube, EnvironmentMap)
        SHADER_RESOURCE_PARAMETER(Texture2D, G_Albedo)
        SHADER_RESOURCE_PARAMETER(Texture2D, G_MetallicRoughness)
        SHADER_RESOURCE_PARAMETER(Texture2D, G_Emission)
        SHADER_RESOURCE_PARAMETER(Texture2D, G_Transmittance)
        SHADER_RESOURCE_PARAMETER(Texture2D, G_Depth)
        SHADER_RESOURCE_PARAMETER(Texture3D, AerialPerspectiveLUT)
        SHADER_RESOURCE_PARAMETER(Texture3D, AerialPerspectiveTransmittanceLUT)
        SHADER_RESOURCE_PARAMETER(Texture2D, HistoryRadiance)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWRadiance)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWShadedRadianceWithoutEmission)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWShadedSurfaceRadiance)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWShadedVolumeRadiance)
        SHADER_RESOURCE_PARAMETER(SamplerState, PointEdgeSampler)
        SHADER_RESOURCE_PARAMETER(SamplerState, LinearWrapSampler)
        SHADER_RESOURCE_PARAMETER(SamplerState, LinearEdgeSampler)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Params)
    DECLARE_SHADER()
    constexpr static uint32_t kTileSize = 16; // 16x16 tiles
    static std::vector<std::string> GetShaderDefaultMacros() {
        return {
            "TILE_SIZE=" + std::to_string(kTileSize)
        };
    }
};

IMPLEMENT_RDG_COMPUTE_SHADER(LightingCompositionShader, "mi/renderer/shaders/LightingComposition.hlsl", "LightingComposition");

void Renderer::Render_LightingComposition(RendererView *view, RenderGraphBuilder &builder) {

    auto & lib = RDGShaderLibrary::Get();
    auto shader = lib.GetShader<LightingCompositionShader>();
    auto params = builder.Allocate<LightingCompositionShader::ShaderParameters>();
    params->View = view->view_common_params_;
    auto UB = builder.Allocate<LightingCompositionShader::LightingCompositionUB>();
    {
        UB->EnableAccumulation     = CVar_EnableAccumulation.Get()     ? 1 : 0;
        UB->EnableDiffuseDirect    = CVar_EnableDiffuseDirect.Get()    ? 1 : 0;
        UB->EnableDiffuseIndirect  = CVar_EnableDiffuseIndirect.Get()  ? 1 : 0;
        UB->EnableVolumeDirect     = CVar_EnableVolumeDirect.Get()     ? 1 : 0;
        UB->EnableVolumeIndirect   = CVar_EnableVolumeIndirect.Get()   ? 1 : 0;
        UB->EnableVolumeGridDirect = CVar_EnableVolumeGridDirect.Get() ? 1 : 0;
        UB->EnableCloud = CVar_EnableCloud.Get() ? 1 : 0;
        UB->EnvironmentMapLOD = CVar_EnvironmentLightEvaluateLOD.Get();
        UB->EnvironmentMapMultiplier = CVar_EnvironmentLightMultiplier.Get();
        UB->EnableAerialPerspective = (CVar_EnableDynamicSky.Get() && CVar_EnableAerialPerspective.Get()) ? 1 : 0;
        UB->EnableSpecularIndirect = (CVar_EnableSpecularIndirect.Get() && IsSpecularIndirectLightingEnabled()) ? 1 : 0;
    }
    params->UB = UB;
    auto celestial = builder.Allocate<CelestialDiskUB>();
    FillCelestialDiskUB(view, celestial);
    params->Celestial = celestial;
    if (!CVar_UseDenoisedDirectLighting.Get()) {
        params->DiffuseDirectLightingTexture = view->diffuse_direct_lighting_->radiance.Raw();
        params->VolumeDirectLightingTexture = nullptr;
        params->VolumeGridDirectLightingTexture = view->volume_grid_direct_lighting_ ? view->volume_grid_direct_lighting_->radiance.Raw() : nullptr;
    } else {
        params->DiffuseDirectLightingTexture = view->denoiser_->denoised_diffuse_direct_lighting.Raw();
        params->VolumeDirectLightingTexture = nullptr;
        params->VolumeGridDirectLightingTexture = view->volume_grid_direct_lighting_ ? view->volume_grid_direct_lighting_->radiance.Raw() : nullptr;
    }
    if (CVar_UseDenoisedIndirectLighting.Get()) {
        params->DiffuseIndirectLightingTexture = view->denoiser_->denoised_diffuse_indirect_lighting.Raw();
        params->VolumeIndirectLightingTexture = nullptr;
    } else {
        params->DiffuseIndirectLightingTexture = view->diffuse_indirect_lighting_->radiance.Raw();
        params->VolumeIndirectLightingTexture = nullptr;
    }
    // The sun lighting has its own denoiser and follows the choice made for the diffuse direct
    // lighting. It is not allocated on the path that samples the sun with the other lights.
    params->SunDirectLightingTexture = !view->sun_shadow_denoiser_ ? nullptr
        : CVar_UseDenoisedDirectLighting.Get() ? view->sun_shadow_denoiser_->denoised_radiance.Raw()
        : view->sun_shadow_lighting_->radiance.Raw();
    params->SpecularIndirectLightingTexture = CVar_UseDenoisedSpecularIndirect.Get()
        ? view->specular_denoiser_->denoised_radiance.Raw()
        : view->specular_indirect_lighting_->radiance.Raw();
    params->EnvironmentMap = GetSceneEnvironmentMap(view->scene_, view, builder);
    params->CloudRadiance = view->cloud_lighting_ ? view->cloud_lighting_->radiance_full.Raw() : nullptr;
    params->CloudDepthFull = view->cloud_lighting_ ? view->cloud_lighting_->depth_full.Raw() : nullptr;
    params->G_Albedo = view->g_buffer_->G_albedo_.Raw();
    params->G_MetallicRoughness = view->g_buffer_->G_metallic_roughness_.Raw();
    params->G_Emission = view->g_buffer_->G_emission_.Raw();
    params->G_Transmittance = view->g_buffer_->G_transmittance_.Raw();
    params->G_Depth = view->g_buffer_->G_depth_.Raw();
    params->AerialPerspectiveLUT = view->persistent_data_->aerial_perspective_lut_.Raw();
    params->AerialPerspectiveTransmittanceLUT = view->persistent_data_->aerial_perspective_transmittance_lut_.Raw();
    params->HistoryRadiance = view->persistent_data_->prev_radiance_.Raw();
    params->RWRadiance = view->radiance_.Raw();
    params->RWShadedRadianceWithoutEmission = view->shaded_radiance_no_emission_.Raw();
    params->RWShadedSurfaceRadiance = view->shaded_surface_radiance_.Raw();
    params->RWShadedVolumeRadiance = view->shaded_volume_radiance_.Raw();
    params->PointEdgeSampler = RHI::Get().GetGlobalSamplers().point_edge;
    params->LinearWrapSampler = RHI::Get().GetGlobalSamplers().linear_wrap;
    params->LinearEdgeSampler = RHI::Get().GetGlobalSamplers().linear_edge;
    auto groups_x = DivideAndRoundUp(view->film_width_, LightingCompositionShader::kTileSize);
    auto groups_y = DivideAndRoundUp(view->film_height_, LightingCompositionShader::kTileSize);
    Helpers::AddComputePass(builder, shader, params, groups_x, groups_y, 1, RDGPassFlagBits::kNeverCull);
}


class DrawToOutputShader : public RDGShader {
public:
    struct DrawToOutputUB {
        glm::vec2 InTextureDimensions;
        float Exposure;
        uint  MappingType;
        uint  OverrideAlphaMaskTo1;
        uint  TonemapType;
        uint  PurkinjeEnabled;
        float PurkinjeAdaptationLuminance;
    };
    BEGIN_SHADER_PARAMETERS(Parameters)
        SHADER_UNIFORM_BUFFER(DrawToOutputUB, UB)
        SHADER_RESOURCE_PARAMETER(Texture2D, InTexture)
        SHADER_RESOURCE_PARAMETER(SamplerState, LinearEdgeSampler)
        SHADER_RENDER_TARGET(PixelFormatType::kB8G8R8A8_SRGB, Output, {RHIBlendOpType::kBlendAdd, RHIBlendFactorType::kSrcAlpha, RHIBlendFactorType::kOneMinusSrcAlpha})
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Parameters)
    DECLARE_SHADER()
};

IMPLEMENT_RDG_GRAPHICS_SHADER(DrawToOutputShader, "mi/renderer/shaders/DrawToOutput.hlsl", "VS_Main", "PS_Main");

// TAA compute shader declared at file scope (cannot be inside a function)
class TAAShader : public RDGShader {
public:
    struct TAAShaderUB {
        glm::vec2 FilmDimensions;
        uint32_t  Reset;     // 1 when history is invalid (first frame, resize, TAA toggled on): skip history blend
        uint32_t  DebugMode; // 0=off, 1=jitter magnitude, 2=current raw, 3=history raw, 4=NaN heatmap
    };
    BEGIN_SHADER_PARAMETERS(P)
        SHADER_UNIFORM_BUFFER(TAAShaderUB, UB)
        SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)
        SHADER_RESOURCE_PARAMETER(Texture2D, CurrentRadianceTexture)
        SHADER_RESOURCE_PARAMETER(Texture2D, PreviousRadianceTexture)
        SHADER_RESOURCE_PARAMETER(Texture2D, G_MotionVector)
        SHADER_RESOURCE_PARAMETER(Texture2D, G_Depth)
        SHADER_RESOURCE_PARAMETER(Texture2D, G_Normal)
        SHADER_RESOURCE_PARAMETER(Texture2D, ReactiveUnderTexture)
        SHADER_RESOURCE_PARAMETER(Texture2D, ReactiveFrontTexture)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWRadianceTexture)
        SHADER_RESOURCE_PARAMETER(SamplerState, PointEdgeSampler)
        SHADER_RESOURCE_PARAMETER(SamplerState, LinearEdgeSampler)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(P)
    DECLARE_SHADER()
};
IMPLEMENT_RDG_COMPUTE_SHADER(TAAShader, "mi/renderer/shaders/TAA.hlsl", "TAA_Main");

// The liquid layer over the radiance behind it. See LiquidComposite.hlsl.
class LiquidCompositeShader : public RDGShader {
public:
    BEGIN_SHADER_PARAMETERS(P)
        SHADER_RESOURCE_PARAMETER(Texture2D, LiquidLayerTexture)
        SHADER_RESOURCE_PARAMETER(Texture2D, RadianceTexture)
        SHADER_RESOURCE_PARAMETER(Texture2D, TranslucentFrontTexture)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWRadianceTexture)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(P)
    DECLARE_SHADER()
};
IMPLEMENT_RDG_COMPUTE_SHADER(LiquidCompositeShader, "mi/renderer/shaders/LiquidComposite.hlsl", "LiquidComposite");

// Scalars and vectors only: shared by the surface resolve and liquid shading.
struct LiquidShadingUB {
    glm::vec4 Absorption;     // xyz: absorption coefficient, per metre
    glm::vec4 Scattering;     // xyz: radiance of the light scattered inside the liquid
    glm::vec4 Waves;          // x: wave strength, y: refraction strength, z: wave time, w: reflection strength
    glm::vec4 Limits;         // x: offset cap; y: underside thickness; z: enable aerial perspective; w: reserved
    glm::vec4 WaveOrigin;     // xy: render-origin wave offset; z: distance cap for the refraction offset
};
static_assert(sizeof(LiquidShadingUB) % 16 == 0, "The uniform buffer of the liquid shading is a multiple of 16 bytes.");

// The shared wave normal and coverage of the liquid surface.
class LiquidSurfaceResolveShader : public RDGShader {
public:
    BEGIN_SHADER_PARAMETERS(Params)
        SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)
        SHADER_UNIFORM_BUFFER(LiquidShadingUB, UB)
        SHADER_RESOURCE_PARAMETER(Texture2D, LayerTexture)
        SHADER_RESOURCE_PARAMETER(Texture2D, LiquidNormalTexture)
        SHADER_RESOURCE_PARAMETER(Texture2D, LiquidDepthTexture)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWLiquidShadingNormalTexture)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Params)
    DECLARE_SHADER()
};
IMPLEMENT_RDG_COMPUTE_SHADER(LiquidSurfaceResolveShader,
    "mi/renderer/shaders/LiquidSurfaceResolve.hlsl", "LiquidSurfaceResolve");

// The liquid of a pixel over the radiance behind it. See LiquidShading.hlsl.
class LiquidShadingShader : public RDGShader {
public:
    BEGIN_SHADER_PARAMETERS(Params)
        SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)
        SHADER_UNIFORM_BUFFER(LiquidShadingUB, UB)
        SHADER_RESOURCE_PARAMETER(Texture2D, LayerTexture)
        SHADER_RESOURCE_PARAMETER(Texture2D, LiquidNormalTexture)
        SHADER_RESOURCE_PARAMETER(Texture2D, LiquidShadingNormalTexture)
        SHADER_RESOURCE_PARAMETER(Texture2D, ReflectionRadianceTexture)
        SHADER_RESOURCE_PARAMETER(Texture2D, LiquidDepthTexture)
        SHADER_RESOURCE_PARAMETER(Texture2D, DepthTexture)
        SHADER_RESOURCE_PARAMETER(Texture2D, RadianceTexture)
        SHADER_RESOURCE_PARAMETER(Texture2D, TranslucentUnderTexture)
        SHADER_RESOURCE_PARAMETER(Texture3D, AerialPerspectiveLUT)
        SHADER_RESOURCE_PARAMETER(Texture3D, AerialPerspectiveTransmittanceLUT)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWShadedTexture)
        SHADER_RESOURCE_PARAMETER(SamplerState, LinearEdgeSampler)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Params)
    DECLARE_SHADER()
};
IMPLEMENT_RDG_COMPUTE_SHADER(LiquidShadingShader, "mi/renderer/shaders/LiquidShading.hlsl", "LiquidShading");

// =============================================================================
// Render_TemporalAntiAliasing
//
// Resolves the composed frame into the TAA texture of the view. The liquid
// G-buffer starts from the binary depth and motion, so its front surface also
// covers pixels without liquid. Translucent layers supply the reactive masks.
// =============================================================================
RDGTexture * Renderer::Render_TemporalAntiAliasing (
    RendererView * view, RenderGraphBuilder & builder, RDGTexture * source
) {
    auto * g_buffer = view->g_buffer_.Raw();
    mi_assert(g_buffer && source, "Temporal anti-aliasing needs a source and the G-buffer of the view.");
    if (!g_buffer || !source) return source;
    const TRef<RDGTexture> previous = view->persistent_data_->prev_taa_radiance_;
    RDGTexture * destination = view->taa_radiance_.Raw();

    // Reset history when it is unusable: first frame (no previous texture) or
    // a dimension change.
    const bool reset = !previous
        || previous->GetDesc().dimensions.width != view->film_width_
        || previous->GetDesc().dimensions.height != view->film_height_;

    auto taa = RDGShaderLibrary::Get().GetShader<TAAShader>();
    auto params = builder.Allocate<TAAShader::ShaderParameters>();
    auto UB = builder.Allocate<TAAShader::TAAShaderUB>();
    UB->FilmDimensions = glm::vec2(view->film_width_, view->film_height_);
    UB->Reset = reset ? 1 : 0;
    UB->DebugMode = static_cast<uint32_t>(std::clamp(CVar_TAADebugMode.Get(), 0, 4));
    params->UB = UB;
    params->View = view->view_common_params_;
    params->CurrentRadianceTexture = source;
    // On reset, bind a valid dummy (current texture) instead of the empty/null history so the
    // SRV is never null. The shader won't read it in the reset branch, but a null SRV can trip
    // validation layers / undefined behavior.
    params->PreviousRadianceTexture = reset ? source : previous.Raw();
    params->G_MotionVector = g_buffer->L_motion_vector_.Raw();
    params->G_Depth = g_buffer->L_depth_.Raw();
    params->G_Normal = g_buffer->G_normal_.Raw();
    params->ReactiveUnderTexture = g_buffer->T_under_.Raw();
    params->ReactiveFrontTexture = g_buffer->T_front_.Raw();
    params->RWRadianceTexture = destination;
    params->PointEdgeSampler = RHI::Get().GetGlobalSamplers().point_edge;
    params->LinearEdgeSampler = RHI::Get().GetGlobalSamplers().linear_edge;
    auto groups_x = DivideAndRoundUp(view->film_width_, 8u);
    auto groups_y = DivideAndRoundUp(view->film_height_, 8u);
    Helpers::AddComputePass(builder, taa, params, groups_x, groups_y, 1, RDGPassFlagBits::kNeverCull);
    return destination;
}

// =============================================================================
// Render_PrepareLiquidLayer
//
// Initializes the liquid G-buffer shared by every renderable. The liquid is
// tested against the binary layer and a pixel without liquid keeps the motion
// of the binary surface behind it. Every liquid raster pass loads its targets;
// none of them owns the initialization of the layer.
// =============================================================================
void Renderer::Render_PrepareLiquidLayer(RendererView * view, RenderGraphBuilder & builder) {
    auto * g_buffer = view->g_buffer_.Raw();
    if (!g_buffer || !g_buffer->L_layer_) return;

    RDGSectionGuard section_guard(builder, "Render_PrepareLiquidLayer");
    Helpers::CopyTexture(builder, g_buffer->G_depth_.Raw(), g_buffer->L_depth_.Raw());
    Helpers::CopyTexture(builder, g_buffer->G_motion_vector_.Raw(), g_buffer->L_motion_vector_.Raw());
    Helpers::Clear(builder, g_buffer->L_layer_.Raw(), glm::vec4(0.0f));
    Helpers::Clear(builder, g_buffer->L_normal_.Raw(), glm::vec4(0.0f));
}

// =============================================================================
// Render_ResolveLiquidSurface
//
// Resolves the wave normal once after every renderable has written its liquid
// surfaces. Reflection and refraction consume the same resolved texture.
// =============================================================================
static LiquidShadingUB * AllocateLiquidShadingUB(
    RendererView * view, RenderGraphBuilder & builder) {
    auto UB = builder.Allocate<LiquidShadingUB>();
    UB->Absorption = glm::vec4(CVar_LiquidAbsorption.Get(), 0.0f);
    UB->Scattering = glm::vec4(CVar_LiquidScattering.Get(), 0.0f);
    // Photon's still-water animation advances at half the configured speed.
    const double wave_time = view->time_seconds_ * 0.5 * CVar_LiquidWaveSpeed.Get();
    UB->Waves = glm::vec4(CVar_LiquidWaveStrength.Get(), CVar_LiquidRefractionStrength.Get(),
                          static_cast<float>(wave_time), GetLiquidReflectionStrength());
    UB->Limits = glm::vec4(std::max(CVar_LiquidRefractionMaxOffset.Get(), 0.0f),
                           std::max(CVar_LiquidSurfaceThickness.Get(), 0.0f),
                           (CVar_EnableDynamicSky.Get() && CVar_EnableAerialPerspective.Get()) ? 1.0f : 0.0f,
                           0.0f);
    // The pattern of the waves repeats every 4096 m in both horizontal axes.
    // Pass the render origin modulo that period: the shader wraps the sum
    // with the render-space position, so world coordinates stay small and
    // the pattern stays continuous when the render origin moves.
    constexpr double wave_period = 4096.0;
    const auto wrap_wave = [](double value) {
        return value - std::floor(value / wave_period) * wave_period;
    };
    UB->WaveOrigin = glm::vec4(static_cast<float>(wrap_wave(view->render_origin_.x)),
                               static_cast<float>(wrap_wave(view->render_origin_.z)),
                               std::max(CVar_LiquidRefractionDepthCap.Get(), 0.0f), 0.0f);
    return UB;
}

void Renderer::Render_ResolveLiquidSurface(RendererView * view, RenderGraphBuilder & builder) {
    auto * g_buffer = view->g_buffer_.Raw();
    if (!g_buffer || !g_buffer->L_layer_) return;
    RDGSectionGuard section_guard(builder, "Render_ResolveLiquidSurface");

    auto shader = RDGShaderLibrary::Get().GetShader<LiquidSurfaceResolveShader>();
    auto params = builder.Allocate<LiquidSurfaceResolveShader::ShaderParameters>();
    params->View = view->view_common_params_;
    params->UB = AllocateLiquidShadingUB(view, builder);
    params->LayerTexture = g_buffer->L_layer_.Raw();
    params->LiquidNormalTexture = g_buffer->L_normal_.Raw();
    params->LiquidDepthTexture = g_buffer->L_depth_.Raw();
    params->RWLiquidShadingNormalTexture = g_buffer->L_shading_normal_.Raw();
    auto groups_x = DivideAndRoundUp(view->film_width_, 8u);
    auto groups_y = DivideAndRoundUp(view->film_height_, 8u);
    Helpers::AddComputePass(builder, shader, params, groups_x, groups_y, 1);
}

// =============================================================================
// Render_LiquidShading
//
// Shades the liquid of every pixel over the current binary radiance into the
// shaded texture of the liquid layer.
// =============================================================================
void Renderer::Render_LiquidShading (
    RendererView * view, RenderGraphBuilder & builder, RDGTexture * binary_radiance
) {
    auto * g_buffer = view->g_buffer_.Raw();
    auto shader = RDGShaderLibrary::Get().GetShader<LiquidShadingShader>();
    auto params = builder.Allocate<LiquidShadingShader::ShaderParameters>();
    params->UB = AllocateLiquidShadingUB(view, builder);
    params->View = view->view_common_params_;
    params->LayerTexture = g_buffer->L_layer_.Raw();
    params->LiquidNormalTexture = g_buffer->L_normal_.Raw();
    params->LiquidShadingNormalTexture = g_buffer->L_shading_normal_.Raw();
    params->ReflectionRadianceTexture = view->liquid_reflection_denoiser_->denoised_radiance.Raw();
    params->LiquidDepthTexture = g_buffer->L_depth_.Raw();
    params->DepthTexture = g_buffer->G_depth_.Raw();
    params->RadianceTexture = binary_radiance;
    params->TranslucentUnderTexture = g_buffer->T_under_.Raw();
    params->AerialPerspectiveLUT = view->persistent_data_->aerial_perspective_lut_.Raw();
    params->AerialPerspectiveTransmittanceLUT = view->persistent_data_->aerial_perspective_transmittance_lut_.Raw();
    params->RWShadedTexture = g_buffer->L_shaded_.Raw();
    params->LinearEdgeSampler = RHI::Get().GetGlobalSamplers().linear_edge;
    auto groups_x = DivideAndRoundUp(view->film_width_, 8u);
    auto groups_y = DivideAndRoundUp(view->film_height_, 8u);
    Helpers::AddComputePass(builder, shader, params, groups_x, groups_y, 1);
}

// =============================================================================
// Render_LiquidLayerOverFrame
//
// Shades liquid over the current binary radiance, composites the sorted
// translucent front, and returns the complete current frame for the final TAA.
// =============================================================================
RDGTexture * Renderer::Render_LiquidLayerOverFrame (
    RendererView * view, RenderGraphBuilder & builder, RDGTexture * binary_radiance
) {
    auto * g_buffer = view->g_buffer_.Raw();
    // The shared layer is allocated with the G-buffer. Its producers fill it
    // after Render_PrepareLiquidLayer; its validity does not depend on any
    // particular renderable type.
    if (!g_buffer || !g_buffer->L_layer_ || !binary_radiance) return binary_radiance;
    Render_LiquidShading(view, builder, binary_radiance);
    auto shader = RDGShaderLibrary::Get().GetShader<LiquidCompositeShader>();
    auto params = builder.Allocate<LiquidCompositeShader::ShaderParameters>();
    params->LiquidLayerTexture = g_buffer->L_shaded_.Raw();
    params->RadianceTexture = binary_radiance;
    params->TranslucentFrontTexture = g_buffer->T_front_.Raw();
    params->RWRadianceTexture = g_buffer->L_radiance_.Raw();
    auto groups_x = DivideAndRoundUp(view->film_width_, 8u);
    auto groups_y = DivideAndRoundUp(view->film_height_, 8u);
    Helpers::AddComputePass(builder, shader, params, groups_x, groups_y, 1);
    return g_buffer->L_radiance_.Raw();
}

void Renderer::Render_DrawToOutput(
    [[maybe_unused]] RendererView * view, RenderGraphBuilder & builder,
    RDGTexture *texture, DrawToOutputMappingType mapping_type,
    PostProcessingFlags flags,
    RDGTexture * output_texture,
    RHILoadOpType output_load_op
) {
    if (!texture) {
        return;
    }
    // Optional TAA pre-pass before tonemapping/mapping
    if ((flags & PostProcessingFlagBits::eEnableTAA)) {
        // Redirect to TAA output for onscreen mapping
        texture = Render_TemporalAntiAliasing(view, builder, texture);
    }
    auto & lib = RDGShaderLibrary::Get();
    auto shader = lib.GetShader<DrawToOutputShader>();
    auto params = builder.Allocate<DrawToOutputShader::ShaderParameters>();
    {
        params->UB = builder.Allocate<DrawToOutputShader::DrawToOutputUB>();
        auto output = output_texture ? output_texture : builder.Import(RHI::Get().GetBackBuffer());
        auto dims = output->GetDesc().dimensions;
        params->UB->InTextureDimensions = glm::vec2(dims.width, dims.height);
        params->UB->Exposure = GetOutputExposure(view);
        params->UB->MappingType = static_cast<uint>(mapping_type);
        params->UB->OverrideAlphaMaskTo1 = (flags & PostProcessingFlagBits::eOverrideAlphaMaskTo1) ? 1 : 0;
        params->UB->TonemapType = static_cast<uint>(std::clamp(CVar_TonemapType.Get(), 0, 1));
        params->UB->PurkinjeEnabled = CVar_PurkinjeEnabled.Get() ? 1 : 0;
        params->UB->PurkinjeAdaptationLuminance = view && view->auto_exposure_
            ? view->auto_exposure_->adapted_luminance : 0.18f;
        params->Output = output;
        params->Output.load_op = output_load_op;
        params->Output.store_op = RHIStoreOpType::kStore;
        params->InTexture = texture;
        params->LinearEdgeSampler = RHI::Get().GetGlobalSamplers().linear_edge;
    }
    builder.AddPass<DrawToOutputShader>(
        {}, shader, params,
        [shader, params](RDGPass * pass, RHICommandQueueGraphics & queue) {
            auto tid = pass->GetParameterTableId();
            RDGCommandHelper::Draw(queue, shader, tid,
                &DrawToOutputShader::GetShaderParamStructInfo()->render_pass_info_, params, 3);
        }
    );
}

MI_NAMESPACE_END
