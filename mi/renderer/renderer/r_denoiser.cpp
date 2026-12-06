/*
 * Created: 2025/9/22
 * Author:  hineven
 * See LICENSE for licensing.
 */
#include <rdg/rdg_shader.h>
#include <rdg/rdg_builder.h>
#include <rdg/rdg_helper.h>
#include <algorithm>
#include <renderer/mi_cvar.h>
#include <renderer/mi_renderer.h>
#include "r_view_common.h"
#include "r_persistent.h"
#include "r_denoiser.h"

#include "r_diffuse_direct_lighting.h"
#include "r_diffuse_indirect_lighting.h"
#include "../include/renderer/r_geometry_buffer.h"
MI_NAMESPACE_BEGIN
static CVar<bool> CVar_UseDilatedConvolution("r.denoiser.diffuse_direct_lighting.use_dilated_convolution",
     "Whether to use dilated convolution for denoising diffuse direct lighting. If false, bypass that and output prefiltered result.",
     true);

static CVar<float> CVar_DilatedConvolutionLuminanceSize("r.denoiser.diffuse_direct_lighting.dilated_convolution_luminance_size",
    "Luminance similarity size for dilated convolution. Larger is more aggressive denoising but may lose details.",
    1.0f
);

static CVar<float> CVar_ConvolutionNormalDifferenceWeight("r.denoiser.diffuse_direct_lighting.convolution_normal_difference_weight",
    "Weight for normal difference when computing weights in the dilated convolution. Larger, the stricter.",
    5.0f
);

static CVar<bool> CVar_DenoiseDiffuseIndirect("r.denoiser.diffuse_indirect.enable",
    "Whether to denoise diffuse indirect lighting.",
    true
);

static CVar<int> CVar_DiffuseIndirectMaxHistoryLength("r.denoiser.diffuse_indirect.max_history_length",
    "Maximum number of frames accumulated into the diffuse indirect history.",
    32
);

static CVar<int> CVar_DiffuseIndirectMaxFastHistoryLength("r.denoiser.diffuse_indirect.max_fast_history_length",
    "Maximum number of frames accumulated into the fast history of the diffuse indirect lighting. Where the slow "
    "history disagrees with the fast one, it follows it.",
    8
);

static CVar<bool> CVar_DiffuseIndirectAntiLag("r.denoiser.diffuse_indirect.anti_lag.enable",
    "Whether the slow history of the diffuse indirect lighting follows its fast history when the two disagree.",
    true
);

static CVar<float> CVar_DiffuseIndirectAntiLagSigma("r.denoiser.diffuse_indirect.anti_lag.sigma",
    "Disagreement between the two histories at which the slow one starts to follow the fast one, in standard "
    "deviations of the disagreement under noise. All radiance comparisons of the anti-lag are made in the "
    "gamma-compressed luminance of RadianceToLuminance. The slow history moves towards a new lighting by "
    "itself, so the two disagree at most by about 40 % of the step: with the defaults a step of the raw "
    "lighting of 6 to 7 % is followed.",
    5.0f
);

static CVar<float> CVar_DiffuseIndirectAntiLagMinRelative("r.denoiser.diffuse_indirect.anti_lag.min_relative",
    "Lower bound of that disagreement, relative to the luminance of the fast history.",
    0.005f
);

static CVar<float> CVar_DiffuseIndirectAntiLagQuietSigma("r.denoiser.diffuse_indirect.anti_lag.quiet_sigma",
    "Change of the fast history between two frames, in standard deviations of its input, below which the input "
    "counts as quiet. While the slow history follows, a quiet frame counts for it and a frame that is not quiet "
    "against it.",
    2.0f
);

static CVar<int> CVar_DiffuseIndirectAntiLagHoldFrames("r.denoiser.diffuse_indirect.anti_lag.hold_frames",
    "Quiet frames of the fast history, counted as described by quiet_sigma, after which the slow history stops "
    "following it.",
    16
);

void DenoiserViewData::Allocate(RenderGraphBuilder &builder, RendererView *view) {
    history_length = builder.CreateTexture2D(
        view->film_width_, view->film_height_,
        PixelFormatType::kR8_UNORM
    );
    history_length->SetName("CurrentLightingHistoryLength");
    prefiltered_diffuse_direct_lighting = builder.CreateTexture2D(
        view->film_width_, view->film_height_,
        PixelFormatType::kR16G16B16A16_FLOAT
    );
    prefiltered_diffuse_direct_lighting->SetName("CurrentPreFilteredDiffuseDirectLighting");
    denoised_diffuse_indirect_lighting = builder.CreateTexture2D(
        view->film_width_, view->film_height_,
        PixelFormatType::kR16G16B16A16_FLOAT,
        RHITextureUsageFlagBits::kUnorderedAccess
        | RHITextureUsageFlagBits::kShaderResource
        | RHITextureUsageFlagBits::kTransfer
    );
    denoised_diffuse_indirect_lighting->SetName("CurrentDenoisedDiffuseIndirectLighting");
    denoised_diffuse_direct_lighting = builder.CreateTexture2D(
        view->film_width_, view->film_height_,
        PixelFormatType::kR16G16B16A16_FLOAT,
        RHITextureUsageFlagBits::kUnorderedAccess
        | RHITextureUsageFlagBits::kShaderResource
        | RHITextureUsageFlagBits::kTransfer
    );
    denoised_diffuse_direct_lighting->SetName("CurrentDenoisedDiffuseDirectLighting");
    fast_diffuse_indirect = builder.CreateTexture2D(
        view->film_width_, view->film_height_,
        PixelFormatType::kR16G16B16A16_FLOAT,
        RHITextureUsageFlagBits::kUnorderedAccess
        | RHITextureUsageFlagBits::kShaderResource
    );
    fast_diffuse_indirect->SetName("CurrentFastDiffuseIndirect");
}

bool DenoiserPersistentData::MakeSureExists(
    [[maybe_unused]] RendererView * view,
    [[maybe_unused]] RenderGraphBuilder & builder) {
    bool flag = false;
    // Actually, we don't need to do anything. Passing null resources to shader
    // fallbacks to a default and safe behavior. Just tell the shader not to use history.
    if (!prev_history_length) {
        flag = true;
    }
    if (!prev_prefiltered_diffuse_direct_lighting) {
        flag = true;
    }
    if (!prev_denoised_diffuse_indirect_lighting) {
        flag = true;
    }
    if (!prev_fast_diffuse_indirect) {
        flag = true;
    }
    return flag;
}

void DenoiserPersistentData::FinalUpdate(RendererView *view) {
    // Finally, update persistent data
    auto persistent = view->persistent_data_->denoiser_persistent_data_;
    auto denoiser_data = view->denoiser_.Raw();
    persistent->prev_history_length = denoiser_data->history_length;
    persistent->prev_history_length->SetName("PrevLightingHistoryLength");
    persistent->prev_history_length->SetExport();

    persistent->prev_prefiltered_diffuse_direct_lighting = denoiser_data->prefiltered_diffuse_direct_lighting;
    persistent->prev_prefiltered_diffuse_direct_lighting->SetName("PrevPreFilteredDiffuseDirectLighting");
    persistent->prev_prefiltered_diffuse_direct_lighting->SetExport();

    persistent->prev_denoised_diffuse_indirect_lighting = denoiser_data->denoised_diffuse_indirect_lighting;
    persistent->prev_denoised_diffuse_indirect_lighting->SetName("PrevDenoisedDiffuseIndirectLighting");
    persistent->prev_denoised_diffuse_indirect_lighting->SetExport();

    persistent->prev_fast_diffuse_indirect = denoiser_data->fast_diffuse_indirect;
    persistent->prev_fast_diffuse_indirect->SetName("PrevFastDiffuseIndirect");
    persistent->prev_fast_diffuse_indirect->SetExport();

}


// Scalars only: keeps the C++ and HLSL layouts identical.
struct DenoiseDiffuseLightingUB {
    uint  Reset;
    uint  FrameIndex;
    uint  MaxHistoryLength;
    uint  MaxFastHistoryLength;
    float DepthHistoryThreshold;
    float DilatedConvolutionLuminanceSize;
    float ConvolutionNormalDifferenceWeight;
    uint32_t DenoiseDiffuseIndirect;
    uint32_t MaxIndirectHistoryLength;
    uint32_t AntiLagEnable;
    float AntiLagSigma;
    float AntiLagMinRelative;
    float AntiLagQuietSigma;
    float AntiLagHoldFrames;
    float Padding0;
    float Padding1;
};
static_assert(sizeof(DenoiseDiffuseLightingUB) % 16 == 0);

class PreFilterDiffuseLightingAndTemporalAccumulateShader : public RDGShader {
public:
    BEGIN_SHADER_PARAMETERS(Params)
        SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)
        SHADER_UNIFORM_BUFFER(DenoiseDiffuseLightingUB, UB)
        SHADER_RESOURCE_PARAMETER(Texture2D, G_Normal)
        SHADER_RESOURCE_PARAMETER(Texture2D, G_Depth)
        SHADER_RESOURCE_PARAMETER(Texture2D, PreviousDepthTexture)
        SHADER_RESOURCE_PARAMETER(Texture2D, InputDiffuseDirectRadianceTexture)
        SHADER_RESOURCE_PARAMETER(Texture2D, InputDiffuseIndirectRadianceTexture)
        SHADER_RESOURCE_PARAMETER(Texture2D, PreviousHistoryLengthTexture)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWHistoryLengthTexture)

        SHADER_RESOURCE_PARAMETER(Texture2D, PreviousPreFilteredDiffuseDirectRadianceTexture)
        SHADER_RESOURCE_PARAMETER(Texture2D, PreviousDenoisedDiffuseIndirectRadianceTexture)
        SHADER_RESOURCE_PARAMETER(Texture2D, PreviousFastDiffuseIndirectTexture)

        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWPreFilteredDiffuseDirectRadianceTexture)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWDenoisedDiffuseDirectRadianceTexture)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWDenoisedDiffuseIndirectRadianceTexture)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWFastDiffuseIndirectTexture)

        // New share textures
        SHADER_RESOURCE_PARAMETER(SamplerState, PointBorder0Sampler)
        SHADER_RESOURCE_PARAMETER(SamplerState, PointEdgeSampler)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Params)
    DECLARE_SHADER()
    constexpr static uint32_t kTileSize = 16;
    static std::vector<std::string> GetShaderDefaultMacros() {
        return { "TILE_SIZE=" + std::to_string(kTileSize) };
    }
};

IMPLEMENT_RDG_COMPUTE_SHADER(PreFilterDiffuseLightingAndTemporalAccumulateShader, "mi/renderer/shaders/DenoiseDiffuseLighting.hlsl", "PreFilterDiffuseLightingAndTemporalAccumulate");

class DilatedFilterDiffuseDirectLightingShader : public RDGShader {
public:
    BEGIN_SHADER_PARAMETERS(Params)
        SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)
        SHADER_UNIFORM_BUFFER(DenoiseDiffuseLightingUB, UB)
        SHADER_RESOURCE_PARAMETER(Texture2D, G_Normal)
        SHADER_RESOURCE_PARAMETER(Texture2D, G_Depth)
        SHADER_RESOURCE_PARAMETER(Texture2D, PreviousDepthTexture)
        SHADER_RESOURCE_PARAMETER(Texture2D, HistoryLengthTexture)
        SHADER_RESOURCE_PARAMETER(Texture2D, DilatedFilterInputDiffuseDirectRadianceTexture)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWDilatedFilterOutputFilteredDiffuseDirectRadiance)
        SHADER_RESOURCE_PARAMETER(SamplerState, PointBorder0Sampler)
        SHADER_RESOURCE_PARAMETER(SamplerState, PointEdgeSampler)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Params)
    DECLARE_SHADER()
    constexpr static uint32_t kTileSize = 16;
    static std::vector<std::string> GetShaderDefaultMacros() {
        return {
            "TILE_SIZE=" + std::to_string(kTileSize)
        };
    }
    static std::vector<std::string> GetShaderOptionalMacros() {
        return {
            "DILATED_FILTER_PASS=0",
            "DILATED_FILTER_PASS=1",
            "DILATED_FILTER_PASS=2",
            "LAST_PASS"
        };
    }
};

IMPLEMENT_RDG_COMPUTE_SHADER(DilatedFilterDiffuseDirectLightingShader, "mi/renderer/shaders/DenoiseDiffuseLighting.hlsl", "DilatedFilterDiffuseDirectLighting");

void Renderer::Render_DenoiseLighting(RendererView *view, RenderGraphBuilder &builder) {
    RDGSectionGuard section(builder, "Render_DenoiseLighting");
    bool need_reset = false;
    if (!view->persistent_data_->denoiser_persistent_data_) {
        view->persistent_data_->denoiser_persistent_data_ = new DenoiserPersistentData();
    }
    need_reset |= view->persistent_data_->denoiser_persistent_data_->MakeSureExists(view, builder);

    auto denoiser_data = view->denoiser_.Raw();

    auto & lib = RDGShaderLibrary::Get();
    auto UB = builder.Allocate<DenoiseDiffuseLightingUB>();
    {
        UB->Reset = need_reset || IsDiffuseIndirectLightingResetRequested();
        UB->FrameIndex = view->persistent_data_->frame_index_;
        UB->MaxHistoryLength = 32;
        UB->MaxFastHistoryLength = uint32_t(std::max(CVar_DiffuseIndirectMaxFastHistoryLength.Get(), 1));
        UB->MaxIndirectHistoryLength = uint32_t(std::max(CVar_DiffuseIndirectMaxHistoryLength.Get(), 1));
        UB->AntiLagEnable = CVar_DiffuseIndirectAntiLag.Get() ? 1 : 0;
        UB->AntiLagSigma = std::max(CVar_DiffuseIndirectAntiLagSigma.Get(), 0.0f);
        UB->AntiLagMinRelative = std::max(CVar_DiffuseIndirectAntiLagMinRelative.Get(), 0.0f);
        UB->AntiLagQuietSigma = std::max(CVar_DiffuseIndirectAntiLagQuietSigma.Get(), 0.0f);
        UB->AntiLagHoldFrames = float(std::max(CVar_DiffuseIndirectAntiLagHoldFrames.Get(), 1));
        UB->Padding0 = 0;
        UB->Padding1 = 0;
        UB->DepthHistoryThreshold = 0.001f;
        UB->DilatedConvolutionLuminanceSize = glm::clamp(CVar_DilatedConvolutionLuminanceSize.Get(), 0.01f, 100.f);
        UB->ConvolutionNormalDifferenceWeight = glm::clamp(CVar_ConvolutionNormalDifferenceWeight.Get(), 0.01f, 100.f);
        UB->DenoiseDiffuseIndirect = CVar_DenoiseDiffuseIndirect.Get() ? 1 : 0;
    }
    {
        auto ini = RDGShaderInitializationInfo {};
        if (!CVar_UseDilatedConvolution.Get()) {
            ini.optional_macros.push_back("OUTPUT_DIRECTLY");
        }
        auto shader = lib.GetShader<PreFilterDiffuseLightingAndTemporalAccumulateShader>(ini);
        auto params = builder.Allocate<PreFilterDiffuseLightingAndTemporalAccumulateShader::Params>();
        params->View = view->view_common_params_;
        params->UB = UB;
        params->G_Normal = view->g_buffer_->G_normal_.Raw();
        params->G_Depth = view->g_buffer_->G_depth_.Raw();
        params->PreviousDepthTexture = view->persistent_data_->g_buffer_data_->prev_G_depth_.Raw();
        params->InputDiffuseDirectRadianceTexture = view->diffuse_direct_lighting_->radiance.Raw();
        params->InputDiffuseIndirectRadianceTexture = view->diffuse_indirect_lighting_->radiance.Raw();
        params->PreviousHistoryLengthTexture = view->persistent_data_->denoiser_persistent_data_->prev_history_length.Raw();
        params->RWHistoryLengthTexture = denoiser_data->history_length.Raw();
        params->PreviousPreFilteredDiffuseDirectRadianceTexture = view->persistent_data_->denoiser_persistent_data_->prev_prefiltered_diffuse_direct_lighting.Raw();
        params->PreviousDenoisedDiffuseIndirectRadianceTexture = view->persistent_data_->denoiser_persistent_data_->prev_denoised_diffuse_indirect_lighting.Raw();
        params->RWPreFilteredDiffuseDirectRadianceTexture = denoiser_data->prefiltered_diffuse_direct_lighting.Raw();
        if (!CVar_UseDilatedConvolution.Get()) {
            // Skip dilated convolution, output directly
            params->RWDenoisedDiffuseDirectRadianceTexture = denoiser_data->denoised_diffuse_direct_lighting.Raw();
        } else {
            params->RWDenoisedDiffuseDirectRadianceTexture = nullptr;
        }
        params->RWDenoisedDiffuseIndirectRadianceTexture = denoiser_data->denoised_diffuse_indirect_lighting.Raw();
        params->PreviousFastDiffuseIndirectTexture = view->persistent_data_->denoiser_persistent_data_->prev_fast_diffuse_indirect.Raw();
        params->RWFastDiffuseIndirectTexture = denoiser_data->fast_diffuse_indirect.Raw();
        // Bind new share textures
        params->PointBorder0Sampler = RHI::Get().GetGlobalSamplers().point_border_0;
        params->PointEdgeSampler = RHI::Get().GetGlobalSamplers().point_edge;
        Helpers::AddComputePass<PreFilterDiffuseLightingAndTemporalAccumulateShader>(
            builder, shader, params,
            DivideAndRoundUp(view->film_width_, PreFilterDiffuseLightingAndTemporalAccumulateShader::kTileSize),
            DivideAndRoundUp(view->film_height_, PreFilterDiffuseLightingAndTemporalAccumulateShader::kTileSize)
        );
    }
    // Dilated convolution
    if (CVar_UseDilatedConvolution.Get()) {
        constexpr int kMaxPasses = 2;
        TRef<RDGTexture> input_texture, output_texture;
        input_texture = denoiser_data->prefiltered_diffuse_direct_lighting;
        for (int i = 0; i < kMaxPasses; i++) {
            auto params = builder.Allocate<DilatedFilterDiffuseDirectLightingShader::Params>();
            auto ini = RDGShaderInitializationInfo {};
            ini.optional_macros.push_back("DILATED_FILTER_PASS=" + std::to_string(i));
            if (i == kMaxPasses - 1) {
                ini.optional_macros.push_back("LAST_PASS");
            }
            auto shader = lib.GetShader<DilatedFilterDiffuseDirectLightingShader>(ini);
            params->View = view->view_common_params_;
            params->UB = UB;
            params->G_Normal = view->g_buffer_->G_normal_.Raw();
            params->G_Depth = view->g_buffer_->G_depth_.Raw();
            params->PreviousDepthTexture = view->persistent_data_->g_buffer_data_->prev_G_depth_.Raw();
            params->HistoryLengthTexture = denoiser_data->history_length.Raw();
            params->DilatedFilterInputDiffuseDirectRadianceTexture = input_texture.Raw();
            if (i != kMaxPasses - 1) {
                output_texture = builder.CreateTexture2D(view->film_width_, view->film_height_, PixelFormatType::kR16G16B16A16_FLOAT);
            } else {
                output_texture = denoiser_data->denoised_diffuse_direct_lighting;
            }
            params->RWDilatedFilterOutputFilteredDiffuseDirectRadiance = output_texture.Raw();
            params->PointBorder0Sampler = RHI::Get().GetGlobalSamplers().point_border_0;
            params->PointEdgeSampler = RHI::Get().GetGlobalSamplers().point_edge;
            Helpers::AddComputePass<DilatedFilterDiffuseDirectLightingShader>(
                builder, shader, params,
                DivideAndRoundUp(view->film_width_, DilatedFilterDiffuseDirectLightingShader::kTileSize),
                DivideAndRoundUp(view->film_height_, DilatedFilterDiffuseDirectLightingShader::kTileSize)
            );
            // Ping pong
            input_texture = output_texture;
        }
    }
}


MI_NAMESPACE_END