/*
 * Created: 2026/11/25
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <algorithm>

#include <rdg/rdg.h>
#include <rdg/rdg_shader.h>
#include <rdg/rdg_builder.h>
#include <rdg/rdg_helper.h>
#include <renderer/mi_cvar.h>
#include <renderer/mi_renderer.h>
#include <renderer/r_geometry_buffer.h>

#include "r_view_common.h"
#include "r_persistent.h"
#include "r_specular_denoiser.h"
#include "r_specular_indirect_lighting.h"
MI_NAMESPACE_BEGIN
static CVar<bool> CVar_ResetSpecularDenoiser(
    "r.specular_denoiser.reset",
    "Reset the specular denoiser history.",
    false
);

static CVar<int> CVar_MaxHistoryLength(
    "r.specular_denoiser.max_history_length",
    "Maximum number of frames accumulated into the reflection history. Reflections depend on the "
    "view angle, so a long history lags behind camera movement.",
    12
);

static CVar<float> CVar_LuminanceSigmaScale(
    "r.specular_denoiser.luminance_sigma_scale",
    "Luminance difference tolerated by the spatial filter between a tap and the center pixel, "
    "in standard deviations of the luminance.",
    1.5f
);

static CVar<float> CVar_KernelRadiusScale(
    "r.specular_denoiser.kernel_radius_scale",
    "Scale applied to the screen space radius of the spatial filter.",
    1.0f
);

static CVar<float> CVar_HistoryLengthForRadius(
    "r.specular_denoiser.history_length_for_radius",
    "The spatial filter is widened on pixels whose history is shorter than this many frames "
    "(disocclusions), where temporal averaging cannot be relied upon.",
    4.0f
);

// Scalars only: keeps the C++ and HLSL layouts identical.
struct DenoiseSpecularLightingUB {
    uint32_t Reset;
    uint32_t FrameIndex;
    uint32_t MaxHistoryLength;
    float DepthHistoryThreshold;

    float HistoryNormalSigma;
    float HistoryRoughnessSigma;
    float HistoryViewSigma;
    float HistoryLengthForRadius;

    float LuminanceSigmaScale;
    float NormalPowerSmooth;
    float NormalPowerRough;
    float RoughnessSigma;

    float ViewSigmaSmooth;
    float ViewSigmaRough;
    float HitDistancePower;
    float MinLuminanceVariance;

    float KernelRadiusScale;
    float MaxKernelRadius;
    float MaxAnisotropy;
    float LobeAngleScale;
};

class SpecularTemporalAccumulateShader : public RDGShader {
public:
    BEGIN_SHADER_PARAMETERS(Params)
        SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)
        SHADER_UNIFORM_BUFFER(DenoiseSpecularLightingUB, UB)
        SHADER_RESOURCE_PARAMETER(Texture2D, G_Normal)
        SHADER_RESOURCE_PARAMETER(Texture2D, G_Depth)
        SHADER_RESOURCE_PARAMETER(Texture2D, G_MetallicRoughness)
        SHADER_RESOURCE_PARAMETER(Texture2D, PreviousDepthTexture)
        SHADER_RESOURCE_PARAMETER(Texture2D, PreviousNormalTexture)
        SHADER_RESOURCE_PARAMETER(Texture2D, PreviousMetallicRoughnessTexture)
        SHADER_RESOURCE_PARAMETER(Texture2D, InRadianceTexture)
        SHADER_RESOURCE_PARAMETER(Texture2D, PreviousRadianceTexture)
        SHADER_RESOURCE_PARAMETER(Texture2D, PreviousHistoryLengthTexture)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWTemporalRadianceTexture)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWHistoryLengthTexture)
        SHADER_RESOURCE_PARAMETER(SamplerState, PointBorder0Sampler)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Params)
    DECLARE_SHADER()
    constexpr static uint32_t kTileSize = 16;
    static std::vector<std::string> GetShaderDefaultMacros() {
        return {
            "TILE_SIZE=" + std::to_string(kTileSize)
        };
    }
};

IMPLEMENT_RDG_COMPUTE_SHADER(SpecularTemporalAccumulateShader,
    "mi/renderer/shaders/DenoiseSpecularLighting.hlsl", "SpecularTemporalAccumulate");

class SpecularAtrousBlurShader : public RDGShader {
public:
    BEGIN_SHADER_PARAMETERS(Params)
        SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)
        SHADER_UNIFORM_BUFFER(DenoiseSpecularLightingUB, UB)
        SHADER_RESOURCE_PARAMETER(Texture2D, G_Normal)
        SHADER_RESOURCE_PARAMETER(Texture2D, G_Depth)
        SHADER_RESOURCE_PARAMETER(Texture2D, G_MetallicRoughness)
        SHADER_RESOURCE_PARAMETER(Texture2D, InRayInfoTexture)
        SHADER_RESOURCE_PARAMETER(Texture2D, BlurInputTexture)
        SHADER_RESOURCE_PARAMETER(Texture2D, HistoryLengthTexture)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWBlurOutputTexture)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Params)
    DECLARE_SHADER()
    constexpr static uint32_t kTileSize = 16;
    constexpr static uint32_t kBlurPassCount = 4;
    static std::vector<std::string> GetShaderDefaultMacros() {
        return {
            "TILE_SIZE=" + std::to_string(kTileSize)
        };
    }
    static std::vector<std::string> GetShaderOptionalMacros() {
        std::vector<std::string> macros;
        for (uint32_t i = 0; i < kBlurPassCount; i++) {
            macros.push_back("BLUR_PASS=" + std::to_string(i));
        }
        return macros;
    }
};

IMPLEMENT_RDG_COMPUTE_SHADER(SpecularAtrousBlurShader,
    "mi/renderer/shaders/DenoiseSpecularLighting.hlsl", "SpecularAtrousBlur");

// Isolation path for liquid reflections: preserve the raw trace exactly until
// its generation and hit resolve have been validated.
class LiquidReflectionDenoiseShader : public RDGShader {
public:
    BEGIN_SHADER_PARAMETERS(Params)
        SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)
        SHADER_RESOURCE_PARAMETER(Texture2D, InRadianceTexture)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWBlurOutputTexture)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Params)
    DECLARE_SHADER()
    constexpr static uint32_t kTileSize = 16;
    static std::vector<std::string> GetShaderDefaultMacros() {
        return {"TILE_SIZE=" + std::to_string(kTileSize)};
    }
};
IMPLEMENT_RDG_COMPUTE_SHADER(LiquidReflectionDenoiseShader,
    "mi/renderer/shaders/DenoiseSpecularLighting.hlsl", "LiquidReflectionDenoise");

static TRef<RDGTexture> CreateRadianceTexture(RenderGraphBuilder &builder, RendererView *view, const char *name) {
    auto texture = builder.CreateTexture2D(
        view->film_width_, view->film_height_, PixelFormatType::kR16G16B16A16_FLOAT,
        RHITextureUsageFlagBits::kUnorderedAccess
        | RHITextureUsageFlagBits::kShaderResource
        | RHITextureUsageFlagBits::kTransfer
    );
    texture->SetName(name);
    return texture;
}

static TRef<RDGTexture> CreateHistoryLengthTexture(RenderGraphBuilder &builder, RendererView *view, const char *name) {
    auto texture = builder.CreateTexture2D(
        view->film_width_, view->film_height_, PixelFormatType::kR8_UNORM,
        RHITextureUsageFlagBits::kUnorderedAccess
        | RHITextureUsageFlagBits::kShaderResource
        | RHITextureUsageFlagBits::kTransfer
    );
    texture->SetName(name);
    return texture;
}

void SpecularDenoiserData::Allocate(RenderGraphBuilder &builder, RendererView *view) {
    denoised_radiance = CreateRadianceTexture(builder, view, "DenoisedSpecularRadiance");
    temporal_radiance = CreateRadianceTexture(builder, view, "SpecularTemporalRadiance");
    blur_temporaries[0] = CreateRadianceTexture(builder, view, "SpecularBlurTemporaryA");
    blur_temporaries[1] = CreateRadianceTexture(builder, view, "SpecularBlurTemporaryB");
    history_length = CreateHistoryLengthTexture(builder, view, "CurrentSpecularHistoryLength");
}

void LiquidReflectionDenoiserData::Allocate(RenderGraphBuilder &builder, RendererView *view) {
    denoised_radiance = CreateRadianceTexture(builder, view, "DenoisedLiquidReflection");
}

bool SpecularDenoiserPersistentData::MakeSureExists(RendererView *view, RenderGraphBuilder &builder) {
    bool created = false;
    if (!prev_radiance) {
        prev_radiance = CreateRadianceTexture(builder, view, "PrevSpecularRadiance");
        created = true;
    }
    if (!prev_history_length) {
        prev_history_length = CreateHistoryLengthTexture(builder, view, "PrevSpecularHistoryLength");
        created = true;
    }
    // A film of another size invalidates the history
    auto dims = prev_radiance->GetDesc().dimensions;
    if (!created && (dims.width != view->film_width_ || dims.height != view->film_height_)) {
        prev_radiance = nullptr;
        prev_history_length = nullptr;
        return MakeSureExists(view, builder);
    }
    return created;
}

void SpecularDenoiserPersistentData::FinalUpdate(RendererView *view) {
    // Update persistent data
    auto denoiser = view->specular_denoiser_.Raw();
    prev_radiance = denoiser->temporal_radiance;
    prev_radiance->SetName("PrevSpecularRadiance");
    prev_radiance->SetExport();

    prev_history_length = denoiser->history_length;
    prev_history_length->SetName("PrevSpecularHistoryLength");
    prev_history_length->SetExport();
}

void Renderer::Render_DenoiseSpecularIndirectLighting(RendererView *view, RenderGraphBuilder &builder) {
    RDGSectionGuard section(builder, "Render_DenoiseSpecularIndirectLighting");
    if (!view->persistent_data_->specular_denoiser_persistent_data_) {
        view->persistent_data_->specular_denoiser_persistent_data_ = new SpecularDenoiserPersistentData();
    }
    // The inputs of the denoiser jump whenever the lighting history is rebuilt
    bool need_reset = view->persistent_data_->specular_denoiser_persistent_data_->MakeSureExists(view, builder);
    need_reset |= CVar_ResetSpecularDenoiser.Get();
    need_reset |= IsSpecularIndirectLightingHistoryResetRequested();

    auto & lib = RDGShaderLibrary::Get();
    auto denoiser = view->specular_denoiser_.Raw();
    auto specular = view->specular_indirect_lighting_.Raw();
    auto & g_buffer = *view->g_buffer_;
    auto & g_buffer_history = *view->persistent_data_->g_buffer_data_;

    auto UB = builder.Allocate<DenoiseSpecularLightingUB>();
    {
        UB->Reset = need_reset;
        UB->FrameIndex = view->persistent_data_->frame_index_;
        UB->MaxHistoryLength = uint32_t(std::max(CVar_MaxHistoryLength.Get(), 1));
        UB->DepthHistoryThreshold = 0.001f;
        // The history is usable where the reflection depends on the same orientation, lobe and view angle
        UB->HistoryNormalSigma = 0.01f;
        UB->HistoryRoughnessSigma = 0.05f;
        UB->HistoryViewSigma = 0.1f;
        UB->HistoryLengthForRadius = glm::max(CVar_HistoryLengthForRadius.Get(), 1.0f);

        UB->LuminanceSigmaScale = glm::max(CVar_LuminanceSigmaScale.Get(), 0.1f);
        UB->NormalPowerSmooth = 256.f;
        UB->NormalPowerRough = 8.f;
        UB->RoughnessSigma = 0.05f;

        UB->ViewSigmaSmooth = 0.02f;
        UB->ViewSigmaRough = 0.25f;
        UB->HitDistancePower = 8.f;
        UB->MinLuminanceVariance = 1e-8f;

        UB->KernelRadiusScale = glm::max(CVar_KernelRadiusScale.Get(), 0.f);
        UB->MaxKernelRadius = 64.f;
        UB->MaxAnisotropy = 8.f;
        UB->LobeAngleScale = 1.5f;
    }
    {
        auto shader = lib.GetShader<SpecularTemporalAccumulateShader>();
        auto params = builder.Allocate<SpecularTemporalAccumulateShader::Params>();
        params->View = view->view_common_params_;
        params->UB = UB;
        params->G_Normal = g_buffer.G_normal_.Raw();
        params->G_Depth = g_buffer.G_depth_.Raw();
        params->G_MetallicRoughness = g_buffer.G_metallic_roughness_.Raw();
        params->PreviousDepthTexture = g_buffer_history.prev_G_depth_.Raw();
        params->PreviousNormalTexture = g_buffer_history.prev_G_normal_.Raw();
        params->PreviousMetallicRoughnessTexture = g_buffer_history.prev_G_metallic_roughness_.Raw();
        params->InRadianceTexture = specular->radiance.Raw();
        params->PreviousRadianceTexture = view->persistent_data_->specular_denoiser_persistent_data_->prev_radiance.Raw();
        params->PreviousHistoryLengthTexture = view->persistent_data_->specular_denoiser_persistent_data_->prev_history_length.Raw();
        params->RWTemporalRadianceTexture = denoiser->temporal_radiance.Raw();
        params->RWHistoryLengthTexture = denoiser->history_length.Raw();
        params->PointBorder0Sampler = RHI::Get().GetGlobalSamplers().point_border_0;
        Helpers::AddComputePass<SpecularTemporalAccumulateShader>(
            builder, shader, params,
            DivideAndRoundUp(view->film_width_, SpecularTemporalAccumulateShader::kTileSize),
            DivideAndRoundUp(view->film_height_, SpecularTemporalAccumulateShader::kTileSize)
        );
    }
    // Spatial filter: a-trous passes with a doubling step
    constexpr uint32_t kBlurPassCount = SpecularAtrousBlurShader::kBlurPassCount;
    TRef<RDGTexture> input_texture = denoiser->temporal_radiance;
    for (uint32_t i = 0; i < kBlurPassCount; i++) {
        auto ini = RDGShaderInitializationInfo{};
        ini.optional_macros.push_back("BLUR_PASS=" + std::to_string(i));
        auto shader = lib.GetShader<SpecularAtrousBlurShader>(ini);
        auto params = builder.Allocate<SpecularAtrousBlurShader::Params>();
        params->View = view->view_common_params_;
        params->UB = UB;
        params->G_Normal = g_buffer.G_normal_.Raw();
        params->G_Depth = g_buffer.G_depth_.Raw();
        params->G_MetallicRoughness = g_buffer.G_metallic_roughness_.Raw();
        params->InRayInfoTexture = specular->ray_info.Raw();
        params->HistoryLengthTexture = denoiser->history_length.Raw();
        params->BlurInputTexture = input_texture.Raw();
        // The last pass writes the result, the others ping-pong between the temporaries
        TRef<RDGTexture> output_texture = (i == kBlurPassCount - 1)
            ? denoiser->denoised_radiance
            : denoiser->blur_temporaries[i % 2];
        params->RWBlurOutputTexture = output_texture.Raw();
        Helpers::AddComputePass<SpecularAtrousBlurShader>(
            builder, shader, params,
            DivideAndRoundUp(view->film_width_, SpecularAtrousBlurShader::kTileSize),
            DivideAndRoundUp(view->film_height_, SpecularAtrousBlurShader::kTileSize)
        );
        input_texture = output_texture;
    }
}

void Renderer::Render_DenoiseLiquidReflection(RendererView * view, RenderGraphBuilder & builder) {
    RDGSectionGuard section(builder, "Render_DenoiseLiquidReflection");
    auto shader = RDGShaderLibrary::Get().GetShader<LiquidReflectionDenoiseShader>();
    auto params = builder.Allocate<LiquidReflectionDenoiseShader::ShaderParameters>();
    params->View = view->view_common_params_;
    params->InRadianceTexture = view->liquid_reflection_->radiance.Raw();
    params->RWBlurOutputTexture = view->liquid_reflection_denoiser_->denoised_radiance.Raw();
    Helpers::AddComputePass(
        builder, shader, params,
        DivideAndRoundUp(view->film_width_, LiquidReflectionDenoiseShader::kTileSize),
        DivideAndRoundUp(view->film_height_, LiquidReflectionDenoiseShader::kTileSize)
    );
}

MI_NAMESPACE_END
