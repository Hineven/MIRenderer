/*
 * Created: 2026/12/08
 * Author:  hineven
 * See LICENSE for licensing.
 */
#ifndef MI_R_AUTO_EXPOSURE_H
#define MI_R_AUTO_EXPOSURE_H

#include <array>
#include <rdg/rdg.h>
#include <rhi/rhi_buffer.h>
#include <renderer/mi_cvar.h>

MI_NAMESPACE_BEGIN

extern CVar<float> CVar_Exposure;
extern CVar<bool> CVar_PurkinjeEnabled;

// Per-view HDR metering, automatic exposure and low-light visual adaptation.
// GPU histograms arrive through the same n-2, non-blocking cadence as the other
// renderer readbacks. Exposure and visual adaptation use independent timelines.
struct AutoExposureViewData : public RefCounted<> {
    static constexpr uint32_t kHistogramBinCount = 128;
    static constexpr float kMinLogLuminance = -16.0f;
    static constexpr float kMaxLogLuminance = 16.0f;

    struct ReadbackSlot {
        TRef<RHIBuffer> buffer;
        uint64_t frame_index = UINT64_MAX;
    };

    std::array<ReadbackSlot, 3> readback_slots {};
    std::array<uint32_t, kHistogramBinCount> last_histogram {};
    uint64_t last_histogram_frame = UINT64_MAX;
    float metered_luminance = 0.18f;
    // The arithmetic field represents the adapting light of the whole view;
    // the geometric mean above remains dedicated to photographic exposure.
    float adaptation_field_luminance = 0.18f;
    float adapted_luminance = 0.18f;
    bool adapted_luminance_initialized = false;
    float current_exposure = 0.25f;
    float target_exposure = 0.25f;
    bool enabled_last_frame = false;

    TRef<RDGBuffer> histogram;

    void BeginFrame(uint64_t frame_index);
    void UpdateExposure(float delta_time_seconds);
    void UpdateLowLightAdaptation(float delta_time_seconds);
    TRef<RHIBuffer> PrepareReadback(uint64_t frame_index);

private:
    void ResolveReadback(uint64_t frame_index);
};

struct RendererView;
float GetOutputExposure(const RendererView * view);

MI_NAMESPACE_END

#endif // MI_R_AUTO_EXPOSURE_H
