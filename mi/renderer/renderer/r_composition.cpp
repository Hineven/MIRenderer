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
static CVar<float> CVar_Exposure(
    "r.output.exposure",
    "Natural-log exposure for the final output. "
    "Linear HDR color is multiplied by exp(value) before tone mapping.",
    0.25f
);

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
        glm::uvec2 Padding;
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
        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWRadianceTexture)
        SHADER_RESOURCE_PARAMETER(SamplerState, PointEdgeSampler)
        SHADER_RESOURCE_PARAMETER(SamplerState, LinearEdgeSampler)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(P)
    DECLARE_SHADER()
};
IMPLEMENT_RDG_COMPUTE_SHADER(TAAShader, "mi/renderer/shaders/TAA.hlsl", "TAA_Main");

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
        auto prev_taa = view->persistent_data_->prev_taa_radiance_;
        // Reset history when it is unusable: first frame (empty prev_taa_radiance_),
        // or a dimension change (film resized). On reset the shader bypasses the
        // history texture entirely and just forwards the current sample, which avoids
        // reading uninitialized/recycled GPU memory that otherwise produces NaN/black specks.
        bool reset = !prev_taa
            || prev_taa->GetDesc().dimensions.width != view->film_width_
            || prev_taa->GetDesc().dimensions.height != view->film_height_;
        auto taa = RDGShaderLibrary::Get().GetShader<TAAShader>();
        auto params = builder.Allocate<TAAShader::ShaderParameters>();
        auto UB = builder.Allocate<TAAShader::TAAShaderUB>();
        UB->FilmDimensions = glm::vec2(view->film_width_, view->film_height_);
        UB->Reset = reset ? 1 : 0;
        UB->DebugMode = static_cast<uint32_t>(std::clamp(CVar_TAADebugMode.Get(), 0, 4));
        params->UB = UB;
        params->View = view->view_common_params_;
        params->CurrentRadianceTexture = texture;
        // On reset, bind a valid dummy (current texture) instead of the empty/null history so the
        // SRV is never null. The shader won't read it in the reset branch, but a null SRV can trip
        // validation layers / undefined behavior.
        params->PreviousRadianceTexture = reset ? texture : prev_taa.Raw();
        params->G_MotionVector = view->g_buffer_->G_motion_vector_.Raw();
        params->G_Depth = view->g_buffer_->G_depth_.Raw();
        params->G_Normal = view->g_buffer_->G_normal_.Raw();
        params->RWRadianceTexture = view->taa_radiance_.Raw();
        params->PointEdgeSampler = RHI::Get().GetGlobalSamplers().point_edge;
        params->LinearEdgeSampler = RHI::Get().GetGlobalSamplers().linear_edge;
        auto groups_x = DivideAndRoundUp(view->film_width_, 8u);
        auto groups_y = DivideAndRoundUp(view->film_height_, 8u);
        Helpers::AddComputePass(builder, taa, params, groups_x, groups_y, 1, RDGPassFlagBits::kNeverCull);
        // Redirect to TAA output for onscreen mapping
        texture = view->taa_radiance_.Raw();
    }
    auto & lib = RDGShaderLibrary::Get();
    auto shader = lib.GetShader<DrawToOutputShader>();
    auto params = builder.Allocate<DrawToOutputShader::ShaderParameters>();
    {
        params->UB = builder.Allocate<DrawToOutputShader::DrawToOutputUB>();
        auto output = output_texture ? output_texture : builder.Import(RHI::Get().GetBackBuffer());
        auto dims = output->GetDesc().dimensions;
        params->UB->InTextureDimensions = glm::vec2(dims.width, dims.height);
        params->UB->Exposure = CVar_Exposure.Get();
        params->UB->MappingType = static_cast<uint>(mapping_type);
        params->UB->OverrideAlphaMaskTo1 = (flags & PostProcessingFlagBits::eOverrideAlphaMaskTo1) ? 1 : 0;
        params->UB->TonemapType = static_cast<uint>(std::clamp(CVar_TonemapType.Get(), 0, 1));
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
