/*
 * Created: 2026/12/08
 * Author:  hineven
 * See LICENSE for licensing.
 */
#include "r_auto_exposure.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include <rdg/rdg_builder.h>
#include <rdg/rdg_cmd.h>
#include <rdg/rdg_helper.h>
#include <rdg/rdg_shader.h>
#include <renderer/mi_renderer.h>
#include <renderer/mi_renderer_view.h>
#include <rhi/rhi.h>

MI_NAMESPACE_BEGIN

CVar<float> CVar_Exposure(
    "r.output.exposure",
    "Natural-log exposure for the final output. With automatic exposure enabled, this is the exposure compensation.",
    0.25f
);

CVar<bool> CVar_PurkinjeEnabled(
    "r.output.purkinje",
    "Apply the Kirk-O'Brien low-light color appearance approximation before tone mapping.",
    true
);

namespace {

CVar<bool> CVar_EnableAutoExposure(
    "r.exposure.auto",
    "Use delayed HDR histogram feedback and CPU adaptation for the final output exposure.",
    true
);
CVar<float> CVar_AutoExposureKey(
    "r.exposure.key",
    "Target luminance of the trimmed geometric mean measured by automatic exposure.",
    0.22f
);
CVar<float> CVar_AutoExposureMinimum(
    "r.exposure.min",
    "Minimum final natural-log automatic exposure, including compensation.",
    -8.0f
);
CVar<float> CVar_AutoExposureMaximum(
    "r.exposure.max",
    "Maximum final natural-log automatic exposure, including compensation.",
    2.3f
);
CVar<float> CVar_AutoExposureBrightenTau(
    "r.exposure.brighten_tau",
    "Seconds of exponential adaptation when the scene becomes brighter and exposure decreases.",
    0.75f
);
CVar<float> CVar_AutoExposureDarkenTau(
    "r.exposure.darken_tau",
    "Seconds of exponential adaptation when the scene becomes darker and exposure increases.",
    2.0f
);
CVar<float> CVar_LowLightAdaptationTau(
    "r.output.purkinje_adaptation_tau",
    "Seconds of exponential low-light visual adaptation, independent of exposure adaptation.",
    12.0f
);

std::pair<float, float> GetExposureBounds() {
    return std::minmax(CVar_AutoExposureMinimum.Get(), CVar_AutoExposureMaximum.Get());
}

class AutoExposureHistogramShader : public RDGShader {
public:
    BEGIN_SHADER_PARAMETERS(Params)
        SHADER_RESOURCE_PARAMETER(Texture2D, InTexture)
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWHistogram)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Params)
    DECLARE_SHADER()
    static std::vector<std::string> GetShaderDefaultMacros() {
        return {
            "AUTO_EXPOSURE_BIN_COUNT=" + std::to_string(AutoExposureViewData::kHistogramBinCount),
            "AUTO_EXPOSURE_MIN_LOG=" + std::to_string(AutoExposureViewData::kMinLogLuminance),
            "AUTO_EXPOSURE_LOG_RANGE=" + std::to_string(
                AutoExposureViewData::kMaxLogLuminance - AutoExposureViewData::kMinLogLuminance),
            "TILE_SIZE=16"
        };
    }
};

IMPLEMENT_RDG_COMPUTE_SHADER(AutoExposureHistogramShader,
    "mi/renderer/shaders/AutoExposure.hlsl", "BuildAutoExposureHistogram");

} // namespace

void AutoExposureViewData::BeginFrame(uint64_t frame_index) {
    histogram = nullptr;
    if (!CVar_EnableAutoExposure.Get()) enabled_last_frame = false;
    ResolveReadback(frame_index);
}

void AutoExposureViewData::ResolveReadback(uint64_t frame_index) {
    if (frame_index < 2) return;
    const uint64_t source_frame = frame_index - 2;
    auto & slot = readback_slots[source_frame % readback_slots.size()];
    if (slot.frame_index != source_frame || !slot.buffer) return;

    std::array<uint32_t, kHistogramBinCount> result {};
    const auto * mapped = static_cast<const uint32_t *>(slot.buffer->Map());
    if (!mapped) return;
    std::memcpy(result.data(), mapped, sizeof(result));
    slot.buffer->Unmap();

    uint64_t total = 0;
    for (const uint32_t count : result) total += count;
    if (total == 0) return;

    // Discard the darkest tail and the top two percent before averaging. The
    // geometric mean drives exposure; the arithmetic mean represents adapting light.
    const double low_cut = static_cast<double>(total) * 0.20;
    const double high_cut = static_cast<double>(total) * 0.98;
    double cumulative = 0.0;
    double weighted_log_sum = 0.0;
    double weighted_exp_sum = 0.0;
    double weight_sum = 0.0;
    constexpr double bin_count = static_cast<double>(kHistogramBinCount);
    constexpr double log_range = static_cast<double>(kMaxLogLuminance - kMinLogLuminance);
    for (uint32_t i = 0; i < kHistogramBinCount; ++i) {
        const double begin = cumulative;
        const double end = begin + result[i];
        const double weight = std::max(0.0, std::min(end, high_cut) - std::max(begin, low_cut));
        if (weight > 0.0) {
            const double center = static_cast<double>(kMinLogLuminance)
                + (static_cast<double>(i) + 0.5) * log_range / bin_count;
            weighted_log_sum += center * weight;
            // x^3, more sensitive for high values
            weighted_exp_sum += std::exp2(center * 3) * weight;
            weight_sum += weight;
        }
        cumulative = end;
    }
    if (weight_sum <= 0.0) return;

    last_histogram = result;
    last_histogram_frame = source_frame;
    metered_luminance = static_cast<float>(std::exp2(weighted_log_sum / weight_sum));
    adaptation_field_luminance = static_cast<float>(std::pow(weighted_exp_sum / weight_sum, 1/3));
    if (!adapted_luminance_initialized) {
        adapted_luminance = adaptation_field_luminance;
        adapted_luminance_initialized = true;
    }
    const auto [minimum, maximum] = GetExposureBounds();
    const float target = std::log(std::max(CVar_AutoExposureKey.Get(), 1e-6f)
        / std::max(metered_luminance, 1e-6f)) + CVar_Exposure.Get();
    const float snap_exposure = 0.f;
    const float target_snapped = (target * 1.f + snap_exposure * 0.3f) / 1.3f;
    target_exposure = std::clamp(target_snapped, minimum, maximum);
}

void AutoExposureViewData::UpdateExposure(float delta_time_seconds) {
    const auto [minimum, maximum] = GetExposureBounds();
    if (!enabled_last_frame) {
        current_exposure = std::clamp(CVar_Exposure.Get(), minimum, maximum);
        if (last_histogram_frame == UINT64_MAX) target_exposure = current_exposure;
        enabled_last_frame = true;
    }
    current_exposure = std::clamp(current_exposure, minimum, maximum);
    const float tau = target_exposure < current_exposure
        ? CVar_AutoExposureBrightenTau.Get() : CVar_AutoExposureDarkenTau.Get();
    const float alpha = tau > 0.0f
        ? 1.0f - std::exp(-std::max(delta_time_seconds, 0.0f) / tau) : 1.0f;
    current_exposure += (target_exposure - current_exposure) * std::clamp(alpha, 0.0f, 1.0f);
}

void AutoExposureViewData::UpdateLowLightAdaptation(float delta_time_seconds) {
    if (!adapted_luminance_initialized) return;
    const float tau = CVar_LowLightAdaptationTau.Get();
    const float alpha = tau > 0.0f
        ? 1.0f - std::exp(-std::max(delta_time_seconds, 0.0f) / tau) : 1.0f;
    adapted_luminance += (adaptation_field_luminance - adapted_luminance)
        * std::clamp(alpha, 0.0f, 1.0f);
}

TRef<RHIBuffer> AutoExposureViewData::PrepareReadback(uint64_t frame_index) {
    auto & slot = readback_slots[frame_index % readback_slots.size()];
    if (!slot.buffer) {
        slot.buffer = RHI::Get().CreateBuffer(kHistogramBinCount * sizeof(uint32_t),
            RHIBufferUsageFlagBits::kReadback);
        slot.buffer->SetName("Auto Exposure Histogram Readback");
    }
    slot.frame_index = frame_index;
    return slot.buffer;
}

float GetOutputExposure(const RendererView * view) {
    if (CVar_EnableAutoExposure.Get() && view && view->auto_exposure_) {
        return view->auto_exposure_->current_exposure;
    }
    return CVar_Exposure.Get();
}

RDGBuffer * Renderer::Render_AutoExposure(
    RendererView * view, RenderGraphBuilder & builder, RDGTexture * frame) {
    if (!frame || !view->auto_exposure_) return nullptr;
    const bool exposure_enabled = CVar_EnableAutoExposure.Get();
    if (!exposure_enabled && !CVar_PurkinjeEnabled.Get()) return nullptr;
    auto & exposure = *view->auto_exposure_;
    if (exposure_enabled) exposure.UpdateExposure(view->delta_time_seconds_);
    exposure.UpdateLowLightAdaptation(view->delta_time_seconds_);

    const size_t byte_size = AutoExposureViewData::kHistogramBinCount * sizeof(uint32_t);
    exposure.histogram = builder.CreateBuffer(RHIBufferUsageFlagBits::kStorage, byte_size);
    exposure.histogram->SetName("Auto Exposure Histogram");
    exposure.histogram->SetExport();
    Helpers::Clear(builder, exposure.histogram.Raw());

    auto shader = RDGShaderLibrary::Get().GetShader<AutoExposureHistogramShader>();
    auto params = builder.Allocate<AutoExposureHistogramShader::Params>();
    params->InTexture = frame;
    params->RWHistogram = exposure.histogram.Raw();
    const auto dimensions = frame->GetDesc().dimensions;
    const uint32_t groups_x = DivideAndRoundUp(dimensions.width, 16u);
    const uint32_t groups_y = DivideAndRoundUp(dimensions.height, 16u);
    Helpers::AddComputePass(builder, shader, params, groups_x, groups_y, 1)
        ->SetName("Build Auto Exposure Histogram");

    auto readback = exposure.PrepareReadback(RHI::Get().GetFrameIndex());
    Helpers::ReadbackWithRDG(builder, exposure.histogram.Raw(), 0,
        RHIBufferSpan {readback.Raw(), 0, byte_size});
    return exposure.histogram.Raw();
}

MI_NAMESPACE_END
