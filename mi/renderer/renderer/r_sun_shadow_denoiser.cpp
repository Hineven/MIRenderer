/*
 * Created: 2026/12/05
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

#include "r_persistent.h"
#include "r_sun_shadow_denoiser.h"
#include "r_sun_shadow_lighting.h"
#include "r_view_common.h"
MI_NAMESPACE_BEGIN
CVar<bool> CVar_SunShadowDenoiserEnable(
    "r.sun_shadow.denoiser.enable",
    "Run the sun shadow denoiser. When off, the raw sun lighting of the frame is composed.",
    true
);

static CVar<bool> CVar_SunShadowDenoiserReset(
    "r.sun_shadow.denoiser.reset",
    "Reset the sun shadow denoiser history.",
    false
);

static CVar<int> CVar_SunShadowDenoiserMaxHistoryLength(
    "r.sun_shadow.denoiser.max_history_length",
    "Maximum number of frames accumulated into the sun lighting history. Only penumbra pixels "
    "carry noise, so the window stays short. A shadow that appears on a surface that stays visible "
    "is answered within a frame by r.sun_shadow.denoiser.history_clamp.",
    8
);

static CVar<int> CVar_SunShadowDenoiserSpatialPasses(
    "r.sun_shadow.denoiser.spatial_passes",
    "Number of a-trous passes of the spatial filter. Each pass has twice the step of the previous "
    "one, starting at one pixel. 0 keeps the temporally accumulated result unfiltered. The penumbra "
    "of the sun is a few pixels wide: a second pass removes little noise and widens it further.",
    1
);

static CVar<float> CVar_SunShadowDenoiserLuminanceSigmaScale(
    "r.sun_shadow.denoiser.luminance_sigma_scale",
    "Luminance difference tolerated by the spatial filter between a tap and the center pixel, "
    "in standard deviations of the luminance. Penumbra pixels carry a variance of their own: "
    "a high tolerance blends the whole penumbra and widens the shadow edge.",
    1.0f
);

static CVar<bool> CVar_SunShadowDenoiserHistoryClamp(
    "r.sun_shadow.denoiser.history_clamp",
    "Clip the history of a pixel into the range of the raw sun lighting of its 5x5 neighbourhood. "
    "A reprojection test cannot see a shadow that appeared or vanished on a surface that stays visible.",
    true
);

// Scalars only: keeps the C++ and HLSL layouts identical.
struct DenoiseSunShadowUB {
    uint32_t Reset;
    uint32_t FrameIndex;
    uint32_t MaxHistoryLength;
    float DepthHistoryThreshold;

    float HistoryNormalSigma;
    uint32_t HistoryClamp;
    float LuminanceSigmaScale;
    float MinLuminanceVariance;

    float NormalPower;
    float VarianceHistoryLength;
};

class SunShadowTemporalAccumulateShader : public RDGShader {
public:
    BEGIN_SHADER_PARAMETERS(Params)
        SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)
        SHADER_UNIFORM_BUFFER(DenoiseSunShadowUB, UB)
        SHADER_RESOURCE_PARAMETER(Texture2D, G_Normal)
        SHADER_RESOURCE_PARAMETER(Texture2D, G_Depth)
        SHADER_RESOURCE_PARAMETER(Texture2D, PreviousDepthTexture)
        SHADER_RESOURCE_PARAMETER(Texture2D, PreviousNormalTexture)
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

IMPLEMENT_RDG_COMPUTE_SHADER(SunShadowTemporalAccumulateShader,
    "mi/renderer/shaders/DenoiseSunShadow.hlsl", "SunShadowTemporalAccumulate");

class SunShadowAtrousBlurShader : public RDGShader {
public:
    BEGIN_SHADER_PARAMETERS(Params)
        SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)
        SHADER_UNIFORM_BUFFER(DenoiseSunShadowUB, UB)
        SHADER_RESOURCE_PARAMETER(Texture2D, G_Normal)
        SHADER_RESOURCE_PARAMETER(Texture2D, G_Depth)
        SHADER_RESOURCE_PARAMETER(Texture2D, BlurInputTexture)
        SHADER_RESOURCE_PARAMETER(Texture2D, HistoryLengthTexture)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWBlurOutputTexture)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Params)
    DECLARE_SHADER()
    constexpr static uint32_t kTileSize = 16;
    constexpr static uint32_t kMaxBlurPassCount = 4;
    static std::vector<std::string> GetShaderDefaultMacros() {
        return {
            "TILE_SIZE=" + std::to_string(kTileSize)
        };
    }
    static std::vector<std::string> GetShaderOptionalMacros() {
        std::vector<std::string> macros;
        for (uint32_t i = 0; i < kMaxBlurPassCount; i++) {
            macros.push_back("BLUR_PASS=" + std::to_string(i));
        }
        return macros;
    }
};

IMPLEMENT_RDG_COMPUTE_SHADER(SunShadowAtrousBlurShader,
    "mi/renderer/shaders/DenoiseSunShadow.hlsl", "SunShadowAtrousBlur");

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

void SunShadowDenoiserData::Allocate(RenderGraphBuilder &builder, RendererView *view) {
    denoised_radiance = CreateRadianceTexture(builder, view, "DenoisedSunRadiance");
    temporal_radiance = CreateRadianceTexture(builder, view, "SunShadowTemporalRadiance");
    blur_temporaries[0] = CreateRadianceTexture(builder, view, "SunShadowBlurTemporaryA");
    blur_temporaries[1] = CreateRadianceTexture(builder, view, "SunShadowBlurTemporaryB");
    history_length = CreateHistoryLengthTexture(builder, view, "CurrentSunShadowHistoryLength");
}

bool SunShadowDenoiserPersistentData::MakeSureExists(RendererView *view, RenderGraphBuilder &builder) {
    bool created = false;
    if (!prev_radiance) {
        prev_radiance = CreateRadianceTexture(builder, view, "PrevSunRadiance");
        created = true;
    }
    if (!prev_history_length) {
        prev_history_length = CreateHistoryLengthTexture(builder, view, "PrevSunShadowHistoryLength");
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

void SunShadowDenoiserPersistentData::FinalUpdate(RendererView *view) {
    // Update persistent data
    auto denoiser = view->sun_shadow_denoiser_.Raw();
    prev_radiance = denoiser->temporal_radiance;
    prev_radiance->SetName("PrevSunRadiance");
    prev_radiance->SetExport();

    prev_history_length = denoiser->history_length;
    prev_history_length->SetName("PrevSunShadowHistoryLength");
    prev_history_length->SetExport();
}

void Renderer::Render_DenoiseSunShadow(RendererView *view, RenderGraphBuilder &builder) {
    if (!view->sun_shadow_denoiser_) {
        // The path is off: drop the history, so that it restarts when the path comes back
        view->persistent_data_->sun_shadow_denoiser_persistent_data_ = nullptr;
        return;
    }
    RDGSectionGuard section(builder, "Render_DenoiseSunShadow");
    if (!CVar_SunShadowDenoiserEnable.Get()) {
        // The history would go stale: drop it, so that it restarts when the denoiser comes back
        view->persistent_data_->sun_shadow_denoiser_persistent_data_ = nullptr;
        Helpers::CopyTexture(builder, view->sun_shadow_lighting_->radiance.Raw(),
            view->sun_shadow_denoiser_->denoised_radiance.Raw());
        return;
    }
    // The persistent data is created here and nowhere earlier: its creation is what resets the
    // history, and textures created earlier in the frame would be read uninitialized.
    if (!view->persistent_data_->sun_shadow_denoiser_persistent_data_) {
        view->persistent_data_->sun_shadow_denoiser_persistent_data_ = new SunShadowDenoiserPersistentData();
    }
    // The inputs of the denoiser jump whenever the history is rebuilt
    bool need_reset = view->persistent_data_->sun_shadow_denoiser_persistent_data_->MakeSureExists(view, builder);
    need_reset |= CVar_SunShadowDenoiserReset.Get();

    auto & lib = RDGShaderLibrary::Get();
    auto denoiser = view->sun_shadow_denoiser_.Raw();
    auto sun_lighting = view->sun_shadow_lighting_.Raw();
    auto & g_buffer = *view->g_buffer_;
    auto & g_buffer_history = *view->persistent_data_->g_buffer_data_;

    auto UB = builder.Allocate<DenoiseSunShadowUB>();
    {
        UB->Reset = need_reset;
        UB->FrameIndex = view->persistent_data_->frame_index_;
        UB->MaxHistoryLength = uint32_t(std::max(CVar_SunShadowDenoiserMaxHistoryLength.Get(), 1));
        UB->DepthHistoryThreshold = 0.001f;
        // The sun lighting follows the normal through NdotL: the history of a tilted neighbour is not comparable
        UB->HistoryNormalSigma = 0.01f;
        UB->HistoryClamp = CVar_SunShadowDenoiserHistoryClamp.Get() ? 1u : 0u;
        UB->LuminanceSigmaScale = glm::max(CVar_SunShadowDenoiserLuminanceSigmaScale.Get(), 0.1f);
        UB->MinLuminanceVariance = 1e-8f;

        UB->NormalPower = 32.f;
        UB->VarianceHistoryLength = 4.f;
    }
    {
        auto shader = lib.GetShader<SunShadowTemporalAccumulateShader>();
        auto params = builder.Allocate<SunShadowTemporalAccumulateShader::Params>();
        params->View = view->view_common_params_;
        params->UB = UB;
        params->G_Normal = g_buffer.G_normal_.Raw();
        params->G_Depth = g_buffer.G_depth_.Raw();
        params->PreviousDepthTexture = g_buffer_history.prev_G_depth_.Raw();
        params->PreviousNormalTexture = g_buffer_history.prev_G_normal_.Raw();
        params->InRadianceTexture = sun_lighting->radiance.Raw();
        params->PreviousRadianceTexture = view->persistent_data_->sun_shadow_denoiser_persistent_data_->prev_radiance.Raw();
        params->PreviousHistoryLengthTexture = view->persistent_data_->sun_shadow_denoiser_persistent_data_->prev_history_length.Raw();
        params->RWTemporalRadianceTexture = denoiser->temporal_radiance.Raw();
        params->RWHistoryLengthTexture = denoiser->history_length.Raw();
        params->PointBorder0Sampler = RHI::Get().GetGlobalSamplers().point_border_0;
        Helpers::AddComputePass<SunShadowTemporalAccumulateShader>(
            builder, shader, params,
            DivideAndRoundUp(view->film_width_, SunShadowTemporalAccumulateShader::kTileSize),
            DivideAndRoundUp(view->film_height_, SunShadowTemporalAccumulateShader::kTileSize)
        );
    }
    // Spatial filter: a-trous passes with a doubling step
    const int blur_pass_count = std::clamp(CVar_SunShadowDenoiserSpatialPasses.Get(),
        0, int(SunShadowAtrousBlurShader::kMaxBlurPassCount));
    if (blur_pass_count == 0) {
        Helpers::CopyTexture(builder, denoiser->temporal_radiance.Raw(), denoiser->denoised_radiance.Raw());
    }
    TRef<RDGTexture> input_texture = denoiser->temporal_radiance;
    for (int i = 0; i < blur_pass_count; i++) {
        auto ini = RDGShaderInitializationInfo{};
        ini.optional_macros.push_back("BLUR_PASS=" + std::to_string(i));
        auto shader = lib.GetShader<SunShadowAtrousBlurShader>(ini);
        auto params = builder.Allocate<SunShadowAtrousBlurShader::Params>();
        params->View = view->view_common_params_;
        params->UB = UB;
        params->G_Normal = g_buffer.G_normal_.Raw();
        params->G_Depth = g_buffer.G_depth_.Raw();
        params->HistoryLengthTexture = denoiser->history_length.Raw();
        params->BlurInputTexture = input_texture.Raw();
        // The last pass writes the result, the others ping-pong between the temporaries
        TRef<RDGTexture> output_texture = (i == blur_pass_count - 1)
            ? denoiser->denoised_radiance
            : denoiser->blur_temporaries[i % 2];
        params->RWBlurOutputTexture = output_texture.Raw();
        Helpers::AddComputePass<SunShadowAtrousBlurShader>(
            builder, shader, params,
            DivideAndRoundUp(view->film_width_, SunShadowAtrousBlurShader::kTileSize),
            DivideAndRoundUp(view->film_height_, SunShadowAtrousBlurShader::kTileSize)
        );
        input_texture = output_texture;
    }
}

MI_NAMESPACE_END
