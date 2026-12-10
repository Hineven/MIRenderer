/*
 * Created: 2026/11/25
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <algorithm>

#include <rdg/rdg.h>
#include <rdg/rdg_shader.h>
#include <rdg/rdg_helper.h>
#include <rdg/rdg_builder.h>
#include <renderer/mi_renderer.h>
#include <renderer/r_geometry_buffer.h>

#include "r_view_common.h"
#include "r_persistent.h"
#include "r_sky.h"
#include "r_light_structure.h"
#include "r_world_radiance_cache.h"
#include "r_diffuse_indirect_lighting.h"
#include "r_specular_indirect_lighting.h"

MI_NAMESPACE_BEGIN

static CVar<bool> CVar_EnableSpecularIndirectLighting(
    "r.specular_indirect_lighting.enable",
    "Whether to compute specular indirect lighting (reflections).",
    true);

static CVar<float> CVar_TraceMaxRoughness(
    "r.specular_indirect_lighting.trace_max_roughness",
    "Pixels with roughness up to this value have their reflection fully resolved by ray tracing. "
    "Lower values trace fewer rays.",
    0.4f);

static CVar<float> CVar_ProbeMinRoughness(
    "r.specular_indirect_lighting.probe_min_roughness",
    "Pixels with roughness from this value up rely on the screen probe radiance only. "
    "The two terms are blended linearly between trace_max_roughness and this value.",
    0.6f);

static CVar<float> CVar_RadianceClamp(
    "r.specular_indirect_lighting.radiance_clamp",
    "Outgoing specular radiance is clamped to this value. Guards against fireflies and the FP16 range of the result.",
    60000.f);

static CVar<float> CVar_EnvironmentMapLODBias(
    "r.specular_indirect_lighting.environment_lod_bias",
    "Bias added to the environment map mip matched to the reflection lobe for rays reaching the sky.",
    0.f);

static CVar<bool> CVar_ResetSpecularIndirectLighting(
    "r.specular_indirect_lighting.reset",
    "Reset the history of the specular indirect lighting (the denoiser).",
    false
);

static CVar<bool> CVar_EnableLiquidReflection(
    "r.liquid.reflection.enable",
    "Trace perfect-mirror reflections for the shared liquid layer.",
    true
);
static CVar<float> CVar_LiquidReflectionStrength(
    "r.liquid.reflection.strength",
    "Multiplier of the dielectric Fresnel reflection of the liquid surface.",
    1.0f
);

// Scalars only: keeps the C++ and HLSL layouts identical.
struct SpecularIndirectLightingUB {
    float TraceMaxRoughness;
    float ProbeMinRoughness;
    float RadianceClamp;
    float EnvironmentMapLODBias;

    float EnvironmentMapResolution;
    float EnvironmentMapMaxLOD;
    float EnvironmentMapMultiplierR;
    float EnvironmentMapMultiplierG;

    float EnvironmentMapMultiplierB;
    uint32_t FrameIndex;
    uint32_t ResetHistory;
    uint32_t EnableAerialPerspective;

    // Screen probe atlas layout (see DiffuseIndirectLighting.hlsl)
    glm::uvec2 ProbeTileDimensions;
    uint32_t ProbeHeaderTileDimension;
    uint32_t ProbeHeaderMipLevelCount;
    float ProbeReprojectionSearchSize;
    float Padding1;
};

BEGIN_SHADER_PARAMETERS(SpecularIndirectLightingParams)
    SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)
    SHADER_UNIFORM_BUFFER(SpecularIndirectLightingUB, UB)
    SHADER_UNIFORM_BUFFER(HashGridWorldCacheUB, HashGrids_UB)

    // G-buffer
    SHADER_RESOURCE_PARAMETER(Texture2D, G_Depth)
    SHADER_RESOURCE_PARAMETER(Texture2D, G_Normal)
    SHADER_RESOURCE_PARAMETER(Texture2D, G_GeometryNormal)
    // GI works in the render space: positions are relative to the render origin
    SHADER_RESOURCE_PARAMETER(Texture2D, G_RenderPosition)
    SHADER_RESOURCE_PARAMETER(Texture2D, G_Albedo)
    SHADER_RESOURCE_PARAMETER(Texture2D, G_MetallicRoughness)

    // Liquid reflection inputs. They are bound only by the liquid variants;
    // the hit resolve below is shared with glossy reflections.
    SHADER_RESOURCE_PARAMETER(Texture2D, LiquidLayer)
    SHADER_RESOURCE_PARAMETER(Texture2D, LiquidFaceNormal)
    SHADER_RESOURCE_PARAMETER(Texture2D, LiquidShadingNormal)

    // Previous frame
    SHADER_RESOURCE_PARAMETER(Texture2D, PreviousDepthTexture)
    SHADER_RESOURCE_PARAMETER(Texture2D, PreviousNormalTexture)
    SHADER_RESOURCE_PARAMETER(Texture2D, PreviousShadedSurfaceRadiance)
    SHADER_RESOURCE_PARAMETER(TextureCube, EnvironmentMap)
    SHADER_RESOURCE_PARAMETER(Texture3D, LiquidReflectionAerialPerspectiveLUT)
    SHADER_RESOURCE_PARAMETER(Texture3D, LiquidReflectionAerialPerspectiveTransmittanceLUT)

    // Screen probes (written by the diffuse indirect lighting)
    SHADER_RESOURCE_PARAMETER(Texture2D, ScreenProbeFilteredRadianceDepthTexture)
    SHADER_RESOURCE_PARAMETER(Texture2D, TileScreenProbeHeaderTexture)

    // Reflection rays
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWReflectionRayCount)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWReflectionRayDirectionBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWReflectionRayStateBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWReflectionRayOriginBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWReflectionRayOriginPixelBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWReflectionRayWeightBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWReflectionRayLobeBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWReflectionRayResultBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWReflectionRayRadianceBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWReflectionHitShadingPointAllocator)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWReflectionHitShadingPointListBuffer)
    SHADER_RESOURCE_PARAMETER(RWTexture2D, RWReflectionRayIndexTexture)

    // Results
    SHADER_RESOURCE_PARAMETER(RWTexture2D, RWSpecularRayInfoTexture)
    SHADER_RESOURCE_PARAMETER(RWTexture2D, RWSpecularRadianceTexture)

    // Samplers
    SHADER_RESOURCE_PARAMETER(SamplerState, PointEdgeSampler)
    SHADER_RESOURCE_PARAMETER(SamplerState, LinearWrapSampler)
    SHADER_RESOURCE_PARAMETER(SamplerState, LinearEdgeSampler)
END_SHADER_PARAMETERS()

IMPLEMENT_SHADER_PARAMETERS(SpecularIndirectLightingParams)

namespace SpecularIndirectLightingShaders {
    class SpecularIndirectLightingShader : public RDGShader {
    public:
        constexpr static uint32_t kTileSize = 8;
        static std::vector<std::string> GetShaderDefaultMacros() {
            return {
                "WAVE_SIZE=" + std::to_string(RHI::Get().GetDeviceProperties().wave_size),
                "TILE_SIZE=" + std::to_string(kTileSize)
            };
        }
        using RDGShader::RDGShader;
    };

    class GenerateReflectionRaysShader : public SpecularIndirectLightingShader {
    public:
        RDG_SHADER_USE_PARAMETERS(SpecularIndirectLightingParams)
        DECLARE_SHADER(SpecularIndirectLightingShader)
    };

    IMPLEMENT_RDG_COMPUTE_SHADER_SHADER_SHARED_PARAMETER(GenerateReflectionRaysShader,
        "mi/renderer/shaders/SpecularIndirectLighting.hlsl", "GenerateReflectionRays");

    class GenerateLiquidReflectionRaysShader : public SpecularIndirectLightingShader {
    public:
        RDG_SHADER_USE_PARAMETERS(SpecularIndirectLightingParams)
        DECLARE_SHADER(SpecularIndirectLightingShader)
    };
    IMPLEMENT_RDG_COMPUTE_SHADER_SHADER_SHARED_PARAMETER(GenerateLiquidReflectionRaysShader,
        "mi/renderer/shaders/SpecularIndirectLighting.hlsl", "GenerateLiquidReflectionRays");

    class ResolveReflectionHitsFromScreenHistoryShader : public SpecularIndirectLightingShader {
    public:
        RDG_SHADER_USE_PARAMETERS(SpecularIndirectLightingParams)
        DECLARE_SHADER(SpecularIndirectLightingShader)
    };

    IMPLEMENT_RDG_COMPUTE_SHADER_SHADER_SHARED_PARAMETER(ResolveReflectionHitsFromScreenHistoryShader,
        "mi/renderer/shaders/SpecularIndirectLighting.hlsl", "ResolveReflectionHitsFromScreenHistory");

    class ComposeSpecularIndirectShader : public SpecularIndirectLightingShader {
    public:
        RDG_SHADER_USE_PARAMETERS(SpecularIndirectLightingParams)
        DECLARE_SHADER(SpecularIndirectLightingShader)
    };

    IMPLEMENT_RDG_COMPUTE_SHADER_SHADER_SHARED_PARAMETER(ComposeSpecularIndirectShader,
        "mi/renderer/shaders/SpecularIndirectLighting.hlsl", "ComposeSpecularIndirect");

    class ComposeLiquidReflectionShader : public SpecularIndirectLightingShader {
    public:
        RDG_SHADER_USE_PARAMETERS(SpecularIndirectLightingParams)
        DECLARE_SHADER(SpecularIndirectLightingShader)
    };
    IMPLEMENT_RDG_COMPUTE_SHADER_SHADER_SHARED_PARAMETER(ComposeLiquidReflectionShader,
        "mi/renderer/shaders/SpecularIndirectLighting.hlsl", "ComposeLiquidReflection");
}

using namespace SpecularIndirectLightingShaders;

bool IsSpecularIndirectLightingEnabled() {
    return CVar_EnableSpecularIndirectLighting.Get();
}

bool IsSpecularIndirectLightingHistoryResetRequested() {
    // The specular lighting reads the screen probes: rebuilding them changes its input
    return CVar_ResetSpecularIndirectLighting.Get() || IsDiffuseIndirectLightingResetRequested();
}

bool IsLiquidReflectionEnabled() {
    return CVar_EnableLiquidReflection.Get();
}

float GetLiquidReflectionStrength() {
    return IsLiquidReflectionEnabled() ? glm::clamp(CVar_LiquidReflectionStrength.Get(), 0.0f, 1.0f) : 0.0f;
}

void SpecularIndirectLightingData::Allocate(RenderGraphBuilder &builder, RendererView *view) {
    radiance = builder.CreateTexture2D(
        view->film_width_, view->film_height_, PixelFormatType::kR16G16B16A16_FLOAT,
        RHITextureUsageFlagBits::kUnorderedAccess
        | RHITextureUsageFlagBits::kShaderResource
        | RHITextureUsageFlagBits::kTransfer
    );
    radiance->SetName("SpecularIndirectRadiance");
    ray_info = builder.CreateTexture2D(
        view->film_width_, view->film_height_, PixelFormatType::kR16G16B16A16_FLOAT,
        RHITextureUsageFlagBits::kUnorderedAccess
        | RHITextureUsageFlagBits::kShaderResource
        | RHITextureUsageFlagBits::kTransfer
    );
    ray_info->SetName("SpecularIndirectRayInfo");
}

// Glossy and liquid reflections share ray storage and all three secondary-hit
// resolve layers. Only the receiver-specific ray generation and final compose
// differ between them.
static void AllocateReflectionRayBatch(
    RenderGraphBuilder & builder, RendererView * view, SpecularIndirectLightingData & data,
    const char * debug_name
) {
    const uint32_t num_pixels = view->film_width_ * view->film_height_;
    auto & batch = data.ray_batch;
    batch.debug_name = debug_name;
    batch.count = builder.CreateBuffer<uint32_t>();
    batch.count->SetName("ReflectionRayCount");
    batch.direction = builder.CreateBuffer<glm::vec3>(num_pixels);
    batch.direction->SetName("ReflectionRayDirection");
    batch.state = builder.CreateBuffer<uint32_t>(num_pixels);
    batch.state->SetName("ReflectionRayState");
    batch.origin = builder.CreateBuffer<glm::vec3>(num_pixels);
    batch.origin->SetName("ReflectionRayOrigin");
    batch.origin_screen_coords = builder.CreateBuffer<uint32_t>(num_pixels);
    batch.origin_screen_coords->SetName("ReflectionRayOriginPixel");
    batch.result = builder.CreateBuffer<glm::uvec2>(num_pixels);
    batch.result->SetName("ReflectionRayHitMaterial");
    batch.radiance = builder.CreateBuffer<glm::uvec2>(num_pixels);
    batch.radiance->SetName("ReflectionRayRadiance");
    batch.scratch = new SecondaryHitResolveScratch();
    batch.scratch->Allocate(builder, num_pixels);
    batch.sample_seed = view->persistent_data_->frame_index_ + 7198272u;

    data.weight_buffer = builder.CreateBuffer<glm::vec3>(num_pixels);
    data.weight_buffer->SetName("ReflectionRaySampleWeight");
    data.lobe_buffer = builder.CreateBuffer<glm::vec2>(num_pixels);
    data.lobe_buffer->SetName("ReflectionRayLobe");
    data.ray_index_texture = builder.CreateTexture2D(
        view->film_width_, view->film_height_, PixelFormatType::kR32_UINT,
        RHITextureUsageFlagBits::kShaderResource | RHITextureUsageFlagBits::kUnorderedAccess
    );
    data.ray_index_texture->SetName("ReflectionRayIndex");
}

static SpecularIndirectLightingUB * AllocateReflectionUB(
    RenderGraphBuilder & builder, RendererView * view
) {
    auto UB = builder.Allocate<SpecularIndirectLightingUB>();
    float trace_max_roughness = glm::clamp(CVar_TraceMaxRoughness.Get(), 0.0f, 1.0f);
    UB->TraceMaxRoughness = trace_max_roughness;
    UB->ProbeMinRoughness = glm::max(glm::clamp(CVar_ProbeMinRoughness.Get(), 0.0f, 1.0f), trace_max_roughness);
    UB->RadianceClamp = glm::max(CVar_RadianceClamp.Get(), 0.0f);
    UB->EnvironmentMapLODBias = CVar_EnvironmentMapLODBias.Get();

    auto environment_map = GetSceneEnvironmentMap(view->scene_, view, builder);
    uint32_t environment_map_mip_levels = GetSceneEnvironmentMapMipLevels(view->scene_, view);
    UB->EnvironmentMapResolution = environment_map ? float(environment_map->GetDesc().dimensions.width) : 1.0f;
    UB->EnvironmentMapMaxLOD = float(std::max(environment_map_mip_levels, 1u) - 1u);
    glm::vec3 environment_light_multiplier = glm::max(glm::vec3(0.f), CVar_EnvironmentLightMultiplier.Get());
    UB->EnvironmentMapMultiplierR = environment_light_multiplier.x;
    UB->EnvironmentMapMultiplierG = environment_light_multiplier.y;
    UB->EnvironmentMapMultiplierB = environment_light_multiplier.z;

    UB->FrameIndex = view->persistent_data_->frame_index_;
    UB->ResetHistory = view->persistent_data_->prev_shaded_surface_radiance_ ? 0 : 1;
    UB->EnableAerialPerspective = (CVar_EnableDynamicSky.Get() && CVar_EnableAerialPerspective.Get()) ? 1u : 0u;

    auto probe_atlas = GetScreenProbeAtlas(view);
    UB->ProbeTileDimensions = probe_atlas.tile_dimensions;
    UB->ProbeHeaderTileDimension = probe_atlas.header_tile_dimension;
    UB->ProbeHeaderMipLevelCount = probe_atlas.header_mip_level_count;
    UB->ProbeReprojectionSearchSize = probe_atlas.reprojection_search_size;
    UB->Padding1 = 0;
    return UB;
}

static void FillSharedReflectionParams(
    RenderGraphBuilder & builder, RendererView * view,
    SpecularIndirectLightingData & data, SpecularIndirectLightingParams * params
) {
    params->View = view->view_common_params_;
    params->UB = AllocateReflectionUB(builder, view);
    auto HashGrid_UB = builder.Allocate<HashGridWorldCacheUB>();
    FillUniformBufferForHashGridCache(view, HashGrid_UB);
    params->HashGrids_UB = HashGrid_UB;

    params->PreviousDepthTexture = view->persistent_data_->g_buffer_data_->prev_G_depth_.Raw();
    params->PreviousNormalTexture = view->persistent_data_->g_buffer_data_->prev_G_normal_.Raw();
    params->PreviousShadedSurfaceRadiance = view->persistent_data_->prev_shaded_surface_radiance_.Raw();
    params->EnvironmentMap = GetSceneEnvironmentMap(view->scene_, view, builder);
    params->LiquidReflectionAerialPerspectiveLUT =
        view->persistent_data_->liquid_reflection_aerial_.radiance_lut_.Raw();
    params->LiquidReflectionAerialPerspectiveTransmittanceLUT =
        view->persistent_data_->liquid_reflection_aerial_.transmittance_lut_.Raw();

    auto & batch = data.ray_batch;
    params->RWReflectionRayCount = batch.count.Raw();
    params->RWReflectionRayDirectionBuffer = batch.direction.Raw();
    params->RWReflectionRayStateBuffer = batch.state.Raw();
    params->RWReflectionRayOriginBuffer = batch.origin.Raw();
    params->RWReflectionRayOriginPixelBuffer = batch.origin_screen_coords.Raw();
    params->RWReflectionRayWeightBuffer = data.weight_buffer.Raw();
    params->RWReflectionRayLobeBuffer = data.lobe_buffer.Raw();
    params->RWReflectionRayResultBuffer = batch.result.Raw();
    params->RWReflectionRayRadianceBuffer = batch.radiance.Raw();
    params->RWReflectionHitShadingPointAllocator = batch.scratch->hit_shading_point_allocator.Raw();
    params->RWReflectionHitShadingPointListBuffer = batch.scratch->hit_shading_point_list.Raw();
    params->RWReflectionRayIndexTexture = data.ray_index_texture.Raw();
    params->RWSpecularRayInfoTexture = data.ray_info.Raw();
    params->RWSpecularRadianceTexture = data.radiance.Raw();
    params->PointEdgeSampler = RHI::Get().GetGlobalSamplers().point_edge;
    params->LinearWrapSampler = RHI::Get().GetGlobalSamplers().linear_wrap;
    params->LinearEdgeSampler = RHI::Get().GetGlobalSamplers().linear_edge;
}

void Renderer::Render_UpdateSpecularIndirectLighting(RendererView * view, RenderGraphBuilder & builder) {
    RDGSectionGuard section(builder, "Render_UpdateSpecularIndirectLighting");
    auto data = view->specular_indirect_lighting_.Raw();
    if (!CVar_EnableSpecularIndirectLighting.Get()) return;
    auto & lib = RDGShaderLibrary::Get();

    // At most one reflection ray per pixel.
    const uint32_t num_pixels = view->film_width_ * view->film_height_;
    AllocateReflectionRayBatch(builder, view, *data, "Specular");
    auto & batch = data->ray_batch;

    auto params = builder.Allocate<SpecularIndirectLightingParams>();
    FillSharedReflectionParams(builder, view, *data, params);
    params->G_Depth = view->g_buffer_->G_depth_.Raw();
    params->G_Normal = view->g_buffer_->G_normal_.Raw();
    params->G_GeometryNormal = view->g_buffer_->G_geometry_normal_.Raw();
    params->G_RenderPosition = view->g_buffer_->G_render_position_.Raw();
    params->G_Albedo = view->g_buffer_->G_albedo_.Raw();
    params->G_MetallicRoughness = view->g_buffer_->G_metallic_roughness_.Raw();
    params->LiquidLayer = nullptr;
    params->LiquidFaceNormal = nullptr;
    params->LiquidShadingNormal = nullptr;
    params->ScreenProbeFilteredRadianceDepthTexture = GetScreenProbeAtlas(view).radiance_depth_atlas;
    params->TileScreenProbeHeaderTexture = GetScreenProbeAtlas(view).probe_headers;
    data->shader_params = params;

    uint32_t wave_size = RHI::Get().GetDeviceProperties().wave_size;
    Helpers::Clear(builder, batch.count.Raw());
    {
        auto shader = lib.GetShader<GenerateReflectionRaysShader>();
        Helpers::AddComputePass<GenerateReflectionRaysShader>(
            builder, shader, params,
            DivideAndRoundUp(view->film_width_, SpecularIndirectLightingShader::kTileSize),
            DivideAndRoundUp(view->film_height_, SpecularIndirectLightingShader::kTileSize)
        );
    }

    // Trace the reflection rays. The coarse trace suffices: only the albedo and the geometry
    // normal of the hit are needed to resolve its radiance. The origins are in the render space.
    Render_HardwareVisibilityRayTracing(
        view, builder,
        batch.count.Raw(),
        nullptr,
        batch.direction.Raw(),
        batch.state.Raw(),
        nullptr,
        batch.origin.Raw(),
        nullptr,
        batch.result.Raw(),
        view->persistent_data_->frame_index_ * 718 + 53,
        VisibilityTraceType::kCoarseWithExactVolumeScattering,
        true
    );

    // Resolve layer 1: surface radiance from the screen history
    {
        auto cmd = Helpers::SpawnDispatchIndirectCommand1D(builder, batch.count.Raw(), num_pixels, wave_size);
        auto shader = lib.GetShader<ResolveReflectionHitsFromScreenHistoryShader>();
        Helpers::AddComputeIndirectPass<ResolveReflectionHitsFromScreenHistoryShader>(
            builder, shader, params, cmd.Raw()
        );
    }

    // Resolve layer 3: direct lighting at the unresolved hits (accumulating into the world cache)
    Render_ShadeSecondaryHitsWithDirectLighting(view, builder, batch);
}

void Renderer::Render_FinishSpecularIndirectLighting(RendererView * view, RenderGraphBuilder & builder) {
    RDGSectionGuard section(builder, "Render_FinishSpecularIndirectLighting");
    auto & lib = RDGShaderLibrary::Get();
    auto data = view->specular_indirect_lighting_.Raw();
    if (!CVar_EnableSpecularIndirectLighting.Get()) {
        // Keep the outputs valid (black) for the consumers
        Helpers::Clear(builder, data->radiance.Raw());
        Helpers::Clear(builder, data->ray_info.Raw());
        return;
    }
    auto & batch = data->ray_batch;

    // Resolve layer 2: world cache radiance for the hits that were not bypassed
    Render_ResolveSecondaryHitsFromWorldCache(view, builder, batch);

    auto params = data->shader_params;
    auto shader = lib.GetShader<ComposeSpecularIndirectShader>();
    Helpers::AddComputePass<ComposeSpecularIndirectShader>(
        builder, shader, params,
        DivideAndRoundUp(view->film_width_, SpecularIndirectLightingShader::kTileSize),
        DivideAndRoundUp(view->film_height_, SpecularIndirectLightingShader::kTileSize)
    );
}

void Renderer::Render_UpdateLiquidReflection(RendererView * view, RenderGraphBuilder & builder) {
    RDGSectionGuard section(builder, "Render_UpdateLiquidReflection");
    auto data = view->liquid_reflection_.Raw();
    if (!IsLiquidReflectionEnabled()) return;
    auto & lib = RDGShaderLibrary::Get();

    // A liquid pixel reflects along one mirror direction. There is no BSDF
    // sample, roughness blend or screen-probe term in this path.
    const uint32_t num_pixels = view->film_width_ * view->film_height_;
    AllocateReflectionRayBatch(builder, view, *data, "Liquid");
    auto & batch = data->ray_batch;
    auto params = builder.Allocate<SpecularIndirectLightingParams>();
    FillSharedReflectionParams(builder, view, *data, params);
    auto & g_buffer = *view->g_buffer_;
    params->G_Depth = g_buffer.L_depth_.Raw();
    params->G_Normal = nullptr;
    params->G_GeometryNormal = nullptr;
    params->G_RenderPosition = nullptr;
    params->G_Albedo = nullptr;
    params->G_MetallicRoughness = nullptr;
    params->ScreenProbeFilteredRadianceDepthTexture = nullptr;
    params->TileScreenProbeHeaderTexture = nullptr;
    params->LiquidLayer = g_buffer.L_layer_.Raw();
    params->LiquidFaceNormal = g_buffer.L_normal_.Raw();
    params->LiquidShadingNormal = g_buffer.L_shading_normal_.Raw();
    data->shader_params = params;

    const uint32_t wave_size = RHI::Get().GetDeviceProperties().wave_size;
    Helpers::Clear(builder, batch.count.Raw());
    {
        auto shader = lib.GetShader<GenerateLiquidReflectionRaysShader>();
        Helpers::AddComputePass<GenerateLiquidReflectionRaysShader>(
            builder, shader, params,
            DivideAndRoundUp(view->film_width_, SpecularIndirectLightingShader::kTileSize),
            DivideAndRoundUp(view->film_height_, SpecularIndirectLightingShader::kTileSize)
        );
    }

    Render_HardwareVisibilityRayTracing(
        view, builder,
        batch.count.Raw(),
        nullptr,
        batch.direction.Raw(),
        batch.state.Raw(),
        nullptr,
        batch.origin.Raw(),
        nullptr,
        batch.result.Raw(),
        view->persistent_data_->frame_index_ * 718 + 157,
        VisibilityTraceType::kCoarseWithExactVolumeScattering,
        true
    );

    // The three resolve layers are identical to glossy reflections. The
    // liquid lobe is a zero-roughness mirror, so a miss samples environment
    // mip 0 and a hit uses the same shaded-surface history and direct lighting.
    {
        auto cmd = Helpers::SpawnDispatchIndirectCommand1D(builder, batch.count.Raw(), num_pixels, wave_size);
        auto shader = lib.GetShader<ResolveReflectionHitsFromScreenHistoryShader>();
        Helpers::AddComputeIndirectPass<ResolveReflectionHitsFromScreenHistoryShader>(
            builder, shader, params, cmd.Raw()
        );
    }
    Render_ShadeSecondaryHitsWithDirectLighting(view, builder, batch);
}

void Renderer::Render_FinishLiquidReflection(RendererView * view, RenderGraphBuilder & builder) {
    RDGSectionGuard section(builder, "Render_FinishLiquidReflection");
    auto data = view->liquid_reflection_.Raw();
    if (!IsLiquidReflectionEnabled()) {
        Helpers::Clear(builder, data->radiance.Raw());
        Helpers::Clear(builder, data->ray_info.Raw());
        return;
    }
    Render_ResolveSecondaryHitsFromWorldCache(view, builder, data->ray_batch);

    auto & lib = RDGShaderLibrary::Get();
    auto shader = lib.GetShader<ComposeLiquidReflectionShader>();
    Helpers::AddComputePass<ComposeLiquidReflectionShader>(
        builder, shader, data->shader_params,
        DivideAndRoundUp(view->film_width_, SpecularIndirectLightingShader::kTileSize),
        DivideAndRoundUp(view->film_height_, SpecularIndirectLightingShader::kTileSize)
    );
}

MI_NAMESPACE_END
