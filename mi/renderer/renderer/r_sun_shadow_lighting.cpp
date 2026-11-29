/*
 * Created: 2026/11/28
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "r_sun_shadow_lighting.h"

#include <algorithm>
#include <cmath>

#include <rdg/rdg_builder.h>
#include <rdg/rdg_helper.h>
#include <rdg/rdg_resource.h>
#include <rdg/rdg_shader.h>
#include <renderer/mi_renderer.h>
#include <renderer/mi_renderer_view.h>
#include <renderer/r_geometry_buffer.h>

#include "r_directional_light.h"
#include "r_direct_lighting.h"
#include "r_diffuse_direct_lighting.h"
#include "r_persistent.h"
#include "r_view_common.h"
#include "shaders/shared/SharedSunShadow.hlsl"

MI_NAMESPACE_BEGIN

static CVar<float> CVar_SunShadowAngularRadius(
    "r.sun_shadow.angular_radius",
    "Angular radius of the solar disk in radians for the independent sun-light path.",
    0.004675f
);
static CVar<float> CVar_SunShadowMaxDistance(
    "r.sun_shadow.max_distance",
    "Maximum world-space sun-shadow distance in meters.",
    65536.0f
);
static CVar<int> CVar_SunShadowMaxMarchSteps(
    "r.sun_shadow.max_march_steps",
    "Maximum texel traversal steps for one far-field sun-shadow query.",
    192
);
static CVar<int> CVar_SunShadowMaxStepsPerLevel(
    "r.sun_shadow.max_steps_per_level",
    "Maximum texel traversal steps in one clipmap level for one sun-shadow query.",
    48
);
static CVar<int> CVar_SunShadowRefineSteps(
    "r.sun_shadow.refine_steps",
    "Binary refinement steps after a sun-shadow depth crossing.",
    4
);
static CVar<float> CVar_SunShadowDepthBiasScale(
    "r.sun_shadow.depth_bias_scale",
    "Depth bias scale in light-space texels for clipmap sun-shadow queries.",
    2.0f
);
static CVar<bool> CVar_SunShadowDebugFullRT(
    "r.sun_shadow.debug_full_rt",
    "Trace the entire sun-shadow distance with RT and bypass clipmap marching for A/B validation.",
    false
);
static CVar<bool> CVar_SunShadowDebugDualRT(
    "r.sun_shadow.debug_dual_rt",
    "Produce same-frame segmented and full-distance RT sun-shadow outputs for validation.",
    false
);
static CVar<bool> CVar_SunShadowDebugMapNear(
    "r.sun_shadow.debug_map_near",
    "Use clipmap marching from the receiver instead of near-field RT visibility for isolated A/B validation.",
    false
);
static CVar<bool> CVar_SunShadowDebugFreezeFrameSeed(
    "r.sun_shadow.debug.freeze_frame_seed",
    "Use a fixed solar-disk sample sequence for RT and clipmap A/B validation.",
    false
);

void SunShadowLightingData::Allocate(RenderGraphBuilder & builder, RendererView * view) {
    visibility = builder.CreateTexture2D(view->film_width_, view->film_height_,
        PixelFormatType::kR16G16_FLOAT,
        RHITextureUsageFlagBits::kUnorderedAccess | RHITextureUsageFlagBits::kShaderResource
        | RHITextureUsageFlagBits::kTransferSrc);
    visibility->SetName("SunShadowVisibility");
    radiance = builder.CreateTexture2D(view->film_width_, view->film_height_,
        PixelFormatType::kR16G16B16A16_FLOAT,
        RHITextureUsageFlagBits::kUnorderedAccess | RHITextureUsageFlagBits::kShaderResource
        | RHITextureUsageFlagBits::kTransferSrc);
    radiance->SetName("SunDirectLightingTexture");
    if (CVar_SunShadowDebugDualRT.Get()) {
        reference_visibility = builder.CreateTexture2D(view->film_width_, view->film_height_,
            PixelFormatType::kR16G16_FLOAT,
            RHITextureUsageFlagBits::kUnorderedAccess | RHITextureUsageFlagBits::kShaderResource
            | RHITextureUsageFlagBits::kTransferSrc);
        reference_visibility->SetName("SunShadowReferenceVisibility");
        reference_radiance = builder.CreateTexture2D(view->film_width_, view->film_height_,
            PixelFormatType::kR16G16B16A16_FLOAT,
            RHITextureUsageFlagBits::kUnorderedAccess | RHITextureUsageFlagBits::kShaderResource
            | RHITextureUsageFlagBits::kTransferSrc);
        reference_radiance->SetName("SunDirectReferenceTexture");
    } else {
        reference_visibility = nullptr;
        reference_radiance = nullptr;
    }
}

BEGIN_SHADER_PARAMETERS(SunShadowLightingPassParameters)
    SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)
    SHADER_UNIFORM_BUFFER(SunShadowLightingShaderParameters, SunShadow_UB)
    SHADER_UNIFORM_BUFFER(HybridTracingUB, HybridTracing_UB)
    SHADER_RESOURCE_PARAMETER(Texture2D, G_DepthTexture)
    SHADER_RESOURCE_PARAMETER(Texture2D, G_NormalTexture)
    SHADER_RESOURCE_PARAMETER(Texture2D, G_GeometryNormal)
    SHADER_RESOURCE_PARAMETER(Texture2D, G_RenderPosition)
    SHADER_RESOURCE_PARAMETER(Texture2D, G_HiZBuffer)
    SHADER_RESOURCE_PARAMETER(Texture2D, G_HistoryDepthTexture)
    SHADER_RESOURCE_PARAMETER(Texture2D, G_FlagsTexture)
    SHADER_RESOURCE_PARAMETER(Texture2D, OrFlagsTexture)
    SHADER_RESOURCE_PARAMETER(SamplerState, PointEdgeSampler)
    SHADER_RESOURCE_PARAMETER(SamplerState, PointBorder1Sampler)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWSunShadowRayCount)
    SHADER_RESOURCE_PARAMETER(StructuredBuffer, SunShadowRayCount)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWSunShadowScreenRayCount)
    SHADER_RESOURCE_PARAMETER(StructuredBuffer, SunShadowScreenRayCount)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWSunShadowScreenRayListBuffer)
    SHADER_RESOURCE_PARAMETER(StructuredBuffer, SunShadowScreenRayListBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWSunShadowRayContinuationCount)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWSunShadowRayContinuationListBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWSunShadowRayDirectionBuffer)
    SHADER_RESOURCE_PARAMETER(StructuredBuffer, SunShadowRayDirectionBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWSunShadowRayOriginBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWSunShadowRayStateBuffer)
    SHADER_RESOURCE_PARAMETER(StructuredBuffer, SunShadowRayStateBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWSunShadowReferenceStateBuffer)
    SHADER_RESOURCE_PARAMETER(StructuredBuffer, SunShadowReferenceStateBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWSunShadowRayTMaxBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWSunShadowRayPixelIndexBuffer)
    SHADER_RESOURCE_PARAMETER(StructuredBuffer, SunShadowRayPixelIndexBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWSunShadowStats)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWSunShadowMarchDebug)
    SHADER_RESOURCE_PARAMETER(Texture2DArray, SunShadowDepthArray)
    SHADER_RESOURCE_PARAMETER(StructuredBuffer, SunShadowLevels)
    SHADER_RESOURCE_PARAMETER(RWTexture2D, RWSunShadowVisibility)
    SHADER_RESOURCE_PARAMETER(RWTexture2D, RWSunDirectLightingTexture)
    SHADER_RESOURCE_PARAMETER(RWTexture2D, RWSunShadowReferenceVisibility)
    SHADER_RESOURCE_PARAMETER(RWTexture2D, RWSunDirectReferenceTexture)
    SHADER_RESOURCE_PARAMETER(Texture2D, SunDirectLightingTexture)
    SHADER_RESOURCE_PARAMETER(RWTexture2D, RWDiffuseDirectLightingTexture)
END_SHADER_PARAMETERS()

IMPLEMENT_SHADER_PARAMETERS(SunShadowLightingPassParameters)

class SunShadowLightingShader : public RDGShader {
public:
    using RDGShader::RDGShader;
};

class SpawnSunShadowRaysShader : public SunShadowLightingShader {
public:
    RDG_SHADER_USE_PARAMETERS(SunShadowLightingPassParameters)
    DECLARE_SHADER(SunShadowLightingShader)
};
IMPLEMENT_RDG_COMPUTE_SHADER_SHADER_SHARED_PARAMETER(SpawnSunShadowRaysShader,
    "mi/renderer/shaders/SunShadowLighting.hlsl", "SpawnSunShadowRays");

class ScreenSpaceTraceSunShadowRaysShader : public SunShadowLightingShader {
public:
    RDG_SHADER_USE_PARAMETERS(SunShadowLightingPassParameters)
    DECLARE_SHADER(SunShadowLightingShader)
};
IMPLEMENT_RDG_COMPUTE_SHADER_SHADER_SHARED_PARAMETER(ScreenSpaceTraceSunShadowRaysShader,
    "mi/renderer/shaders/SunShadowLighting.hlsl", "ScreenSpaceTraceSunShadowRays");

class CombineSunShadowRaysShader : public SunShadowLightingShader {
public:
    RDG_SHADER_USE_PARAMETERS(SunShadowLightingPassParameters)
    DECLARE_SHADER(SunShadowLightingShader)
};
IMPLEMENT_RDG_COMPUTE_SHADER_SHADER_SHARED_PARAMETER(CombineSunShadowRaysShader,
    "mi/renderer/shaders/SunShadowLighting.hlsl", "CombineSunShadowRays");

class AccumulateSunDirectLightingShader : public SunShadowLightingShader {
public:
    RDG_SHADER_USE_PARAMETERS(SunShadowLightingPassParameters)
    DECLARE_SHADER(SunShadowLightingShader)
};
IMPLEMENT_RDG_COMPUTE_SHADER_SHADER_SHARED_PARAMETER(AccumulateSunDirectLightingShader,
    "mi/renderer/shaders/SunShadowLighting.hlsl", "AccumulateSunDirectLighting");

void Renderer::Render_SunShadowLighting(RendererView * view, RenderGraphBuilder & builder) {
    if (!view->sun_shadow_lighting_ || !CVar_SunShadowEnable.Get()
        || CVar_DirectLightingEnableSunSampling.Get() || !CVar_DrawRegistryEnable.Get()) return;
    const auto * clipmap = view->persistent_data_->sun_shadow_clipmap_.Raw();
    if (!clipmap->IsReady()) return;

    RDGSectionGuard section(builder, "Render_SunShadowLighting");
    auto * output = view->sun_shadow_lighting_.Raw();
    Helpers::Clear(builder, output->visibility.Raw());
    Helpers::Clear(builder, output->radiance.Raw());
    if (output->reference_visibility) Helpers::Clear(builder, output->reference_visibility.Raw());
    if (output->reference_radiance) Helpers::Clear(builder, output->reference_radiance.Raw());
    DirectionalLightUniform light {};
    FillUniformBufferForDirectionalLight(view, &light);
    if (!light.Enabled) return;

    const uint32_t num_pixels = view->film_width_ * view->film_height_;
    const bool debug_full_rt = CVar_SunShadowDebugFullRT.Get();
    const bool debug_dual_rt = CVar_SunShadowDebugDualRT.Get();
    const bool debug_map_near = CVar_SunShadowDebugMapNear.Get();
    const bool main_full_rt = debug_full_rt && !debug_dual_rt && !debug_map_near;
    auto ray_count = builder.CreateBuffer<uint32_t>();
    ray_count->SetName("SunShadowRayCount");
    auto screen_ray_count = builder.CreateBuffer<uint32_t>();
    screen_ray_count->SetName("SunShadowScreenRayCount");
    auto screen_ray_list = builder.CreateBuffer<uint32_t>(num_pixels);
    screen_ray_list->SetName("SunShadowScreenRayList");
    auto ray_continuation_count = builder.CreateBuffer<uint32_t>();
    ray_continuation_count->SetName("SunShadowRayContinuationCount");
    auto ray_continuation_list = builder.CreateBuffer<uint32_t>(num_pixels);
    ray_continuation_list->SetName("SunShadowRayContinuationList");
    auto ray_direction = builder.CreateBuffer<glm::vec3>(num_pixels);
    ray_direction->SetName("SunShadowRayDirectionBuffer");
    auto ray_origin = builder.CreateBuffer<glm::vec3>(num_pixels);
    ray_origin->SetName("SunShadowRayOriginBuffer");
    auto ray_state = builder.CreateBuffer<uint32_t>(num_pixels);
    ray_state->SetName("SunShadowRayStateBuffer");
    TRef<RDGBuffer> reference_ray_state;
    if (debug_dual_rt) {
        reference_ray_state = builder.CreateBuffer<uint32_t>(num_pixels);
        reference_ray_state->SetName("SunShadowReferenceStateBuffer");
    }
    auto ray_tmax = builder.CreateBuffer<float>(num_pixels);
    ray_tmax->SetName("SunShadowRayTMaxBuffer");
    auto ray_pixel = builder.CreateBuffer<uint32_t>(num_pixels);
    ray_pixel->SetName("SunShadowRayPixelIndexBuffer");
    auto stats = builder.CreateBuffer<uint32_t>(SUN_SHADOW_STATS_COUNT);
    stats->SetName("SunShadowStats");
    TRef<RDGBuffer> march_debug;
    if (CVar_SunShadowDebugDualRT.Get()) {
        march_debug = builder.CreateBuffer<glm::vec4>(num_pixels * 2);
        march_debug->SetName("SunShadowMarchDebug");
    }
    Helpers::Clear(builder, ray_count.Raw(), 0);
    Helpers::Clear(builder, screen_ray_count.Raw(), 0);
    Helpers::Clear(builder, ray_continuation_count.Raw(), 0);
    Helpers::Clear(builder, stats.Raw(), 0);

    auto UB = builder.Allocate<SunShadowLightingShaderParameters>();
    UB->ToLightDirection = light.ToLightDirection;
    UB->FrameIndex = CVar_SunShadowDebugFreezeFrameSeed.Get()
        ? 0 : view->persistent_data_->frame_index_;
    UB->Irradiance = light.Irradiance;
    UB->CosAngularRadius = std::cos(glm::clamp(CVar_SunShadowAngularRadius.Get(), 0.0f, 0.25f));
    UB->CameraNearDistance = kSunShadowFinestExtentMeters;
    UB->MaxDistance = std::max(UB->CameraNearDistance, CVar_SunShadowMaxDistance.Get());
    UB->MaxMarchSteps = static_cast<uint32_t>(glm::clamp(CVar_SunShadowMaxMarchSteps.Get(), 1, 4096));
    UB->MaxStepsPerLevel = static_cast<uint32_t>(glm::clamp(CVar_SunShadowMaxStepsPerLevel.Get(), 1, 512));
    UB->RefineSteps = static_cast<uint32_t>(glm::clamp(CVar_SunShadowRefineSteps.Get(), 0, 16));
    UB->Flags = (debug_full_rt ? SUN_SHADOW_LIGHTING_FULL_RT : 0u)
        | (debug_dual_rt ? SUN_SHADOW_LIGHTING_DUAL_RT : 0u)
        | (debug_map_near ? SUN_SHADOW_LIGHTING_MAP_NEAR : 0u);
    UB->DepthBiasScale = std::max(0.0f, CVar_SunShadowDepthBiasScale.Get());
    UB->Padding = 0;

    auto hybrid_UB = builder.Allocate<HybridTracingUB>();
    FillUniformBufferForHybridTracing(view, hybrid_UB);

    auto params = builder.Allocate<SunShadowLightingPassParameters>();
    params->View = view->view_common_params_;
    params->SunShadow_UB = UB;
    params->HybridTracing_UB = hybrid_UB;
    params->G_DepthTexture = view->g_buffer_->G_depth_.Raw();
    params->G_NormalTexture = view->g_buffer_->G_normal_.Raw();
    params->G_GeometryNormal = view->g_buffer_->G_geometry_normal_.Raw();
    params->G_RenderPosition = view->g_buffer_->G_render_position_.Raw();
    params->G_HiZBuffer = view->hzb_.Raw();
    params->G_HistoryDepthTexture = view->persistent_data_->g_buffer_data_->prev_G_depth_.Raw();
    params->G_FlagsTexture = view->g_buffer_->G_flags_.Raw();
    params->OrFlagsTexture = view->or_flags_.Raw();
    params->PointEdgeSampler = RHI::Get().GetGlobalSamplers().point_edge;
    params->PointBorder1Sampler = RHI::Get().GetGlobalSamplers().point_border_1;
    params->RWSunShadowRayCount = ray_count.Raw();
    params->SunShadowRayCount = ray_count.Raw();
    params->RWSunShadowScreenRayCount = screen_ray_count.Raw();
    params->SunShadowScreenRayCount = screen_ray_count.Raw();
    params->RWSunShadowScreenRayListBuffer = screen_ray_list.Raw();
    params->SunShadowScreenRayListBuffer = screen_ray_list.Raw();
    params->RWSunShadowRayContinuationCount = ray_continuation_count.Raw();
    params->RWSunShadowRayContinuationListBuffer = ray_continuation_list.Raw();
    params->RWSunShadowRayDirectionBuffer = ray_direction.Raw();
    params->SunShadowRayDirectionBuffer = ray_direction.Raw();
    params->RWSunShadowRayOriginBuffer = ray_origin.Raw();
    params->RWSunShadowRayStateBuffer = ray_state.Raw();
    params->SunShadowRayStateBuffer = ray_state.Raw();
    params->RWSunShadowReferenceStateBuffer = reference_ray_state.Raw();
    params->SunShadowReferenceStateBuffer = reference_ray_state.Raw();
    params->RWSunShadowRayTMaxBuffer = ray_tmax.Raw();
    params->RWSunShadowRayPixelIndexBuffer = ray_pixel.Raw();
    params->SunShadowRayPixelIndexBuffer = ray_pixel.Raw();
    params->RWSunShadowStats = stats.Raw();
    params->RWSunShadowMarchDebug = march_debug.Raw();
    params->SunShadowDepthArray = clipmap->GetDepthArray();
    params->SunShadowLevels = ctx.sun_shadow.d_level_parameters.Raw();
    params->RWSunShadowVisibility = output->visibility.Raw();
    params->RWSunDirectLightingTexture = output->radiance.Raw();
    params->RWSunShadowReferenceVisibility = output->reference_visibility.Raw();
    params->RWSunDirectReferenceTexture = output->reference_radiance.Raw();
    params->SunDirectLightingTexture = output->radiance.Raw();
    params->RWDiffuseDirectLightingTexture = view->diffuse_direct_lighting_->radiance.Raw();
    mi_assert(params->SunShadowLevels, "Published sun-shadow parameters are missing.");
    if (!params->SunShadowLevels) return;

    auto & lib = RDGShaderLibrary::Get();
    {
        auto shader = lib.GetShader<SpawnSunShadowRaysShader>();
        Helpers::AddComputePass<SpawnSunShadowRaysShader>(builder, shader, params,
            DivideAndRoundUp(view->film_width_, 8u), DivideAndRoundUp(view->film_height_, 8u));
    }
    if (main_full_rt) {
        Render_HardwareShadowRayTracing(view, builder, ray_count.Raw(), nullptr,
            ray_direction.Raw(), ray_state.Raw(), nullptr, ray_origin.Raw(), ray_tmax.Raw(), true, true);
    } else {
        auto screen_command = Helpers::SpawnDispatchIndirectCommand1D(
            builder, screen_ray_count.Raw(), num_pixels, 64);
        auto shader = lib.GetShader<ScreenSpaceTraceSunShadowRaysShader>();
        Helpers::AddComputeIndirectPass<ScreenSpaceTraceSunShadowRaysShader>(
            builder, shader, params, screen_command.Raw());
        Render_HardwareShadowRayTracing(view, builder,
            ray_continuation_count.Raw(), ray_continuation_list.Raw(),
            ray_direction.Raw(), ray_state.Raw(), nullptr, ray_origin.Raw(), ray_tmax.Raw(), true, true);
    }
    if (debug_dual_rt) {
        Render_HardwareShadowRayTracing(view, builder, ray_count.Raw(), nullptr,
            ray_direction.Raw(), reference_ray_state.Raw(), nullptr,
            ray_origin.Raw(), ray_tmax.Raw(), true, true);
    }
    auto combine_command = Helpers::SpawnDispatchIndirectCommand1D(
        builder, ray_count.Raw(), num_pixels, 64);
    {
        auto shader = lib.GetShader<CombineSunShadowRaysShader>();
        Helpers::AddComputeIndirectPass<CombineSunShadowRaysShader>(
            builder, shader, params, combine_command.Raw());
    }
    {
        auto shader = lib.GetShader<AccumulateSunDirectLightingShader>();
        Helpers::AddComputePass<AccumulateSunDirectLightingShader>(builder, shader, params,
            DivideAndRoundUp(view->film_width_, 8u), DivideAndRoundUp(view->film_height_, 8u));
    }
}

MI_NAMESPACE_END
