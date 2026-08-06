/*
 * Created: 2026/8/5
 * Author:  hineven
 * See LICENSE for licensing.
 */
#include "r_cloud.h"

#include <cmath>
#include <cstring>
#include <vector>

#include <core/rounding.h>
#include <rdg/rdg_shader.h>
#include <rdg/rdg_builder.h>
#include <rdg/rdg_helper.h>
#include <renderer/mi_cvar.h>
#include <renderer/mi_noise.h>
#include <renderer/mi_renderer.h>
#include <renderer/mi_renderer_view.h>
#include <renderer/mi_scene.h>

#include "r_sky.h" // kSolarIrradianceTOA
#include "r_view_common.h"
#include "renderer/r_geometry_buffer.h"

MI_NAMESPACE_BEGIN

CVar<bool> CVar_EnableCloud("r.cloud.enable", "Enable procedural volumetric cloud rendering", false);
CVar<float> CVar_CloudDensityTileSize("r.cloud.density.tile_size", "Horizontal world extent (m) tiled by the 128^3 density texture", 10000.0f);
CVar<float> CVar_CloudDensityFrequency("r.cloud.density.frequency", "Base Worley cells across the texture (x / z, clamped [4, 32]); octave multipliers {1,2,4} scale it. Puff world size ~ tile_size / frequency", 8.0f);
CVar<float> CVar_CloudDensityTileSizeY("r.cloud.density.tile_size_y", "Vertical world extent (m) tiled by the density texture; keeps vertical resolution independent of the horizontal tile", 8000.0f);
CVar<int> CVar_CloudDensitySeed("r.cloud.density.seed", "Noise seed", 0);
CVar<int> CVar_CloudDensityOctaves("r.cloud.density.octaves", "Domain-warped Worley octaves combined at march time (1..3); applies live, no re-bake", 3);
CVar<float> CVar_CloudDensityScale("r.cloud.density.scale", "Global density multiplier", 0.1f);
CVar<float> CVar_CloudDensityHeightFloor("r.cloud.density.height_floor", "Cloud layer base height (m)", 800.0f);
CVar<float> CVar_CloudDensityHeightCeil("r.cloud.density.height_ceil", "Cloud layer top height (m)", 2500.0f);
CVar<float> CVar_CloudDensityCoverage("r.cloud.density.coverage", "Global coverage multiplier [0,1]", 0.5f);
CVar<bool> CVar_CloudCoverageMap("r.cloud.coverage.enable_map", "Use the CPU-generated 2D coverage map", false);
CVar<float> CVar_CloudCoverageMapScale("r.cloud.coverage.map_scale", "World extent (m) tiled by the CPU coverage map", 64000.0f);
CVar<int> CVar_CloudCoverageSeed("r.cloud.coverage.seed", "Coverage map noise seed", 0);
CVar<int> CVar_CloudMarchSteps("r.cloud.march.steps", "Max ray march steps", 64);
CVar<float> CVar_CloudMarchExtinction("r.cloud.march.extinction", "Extinction coefficient per unit density (1/m)", 0.02f);
CVar<float> CVar_CloudMarchPowder("r.cloud.march.powder", "Powder effect strength (0 = off)", 0.0f);
CVar<bool> CVar_CloudDetailEnable("r.cloud.detail.enable", "Enable HZD-style detail erosion (bites cloud edges, strongest near the base)", true);
CVar<float> CVar_CloudDetailTileSize("r.cloud.detail.tile_size", "World extent (m) tiled by the 64^3 detail texture; erosion feature sizes ~ tile / 3 .. tile / 24", 1200.0f);
CVar<float> CVar_CloudDetailErosion("r.cloud.detail.erosion", "Detail erosion amount subtracted from the shape density [0,1]", 0.35f);
CVar<int> CVar_CloudDebugMode("r.cloud.debug.mode", "Debug output mode (0 normal, 1 density, 2 transmittance, 3 density slice)", 0);
CVar<float> CVar_CloudDebugSliceHeight("r.cloud.debug.slice_height", "Density slice debug height (m)", 2500.0f);

// Must stay in sync with the shader-side CloudParameters in Cloud.hlsl (16-byte
// alignment, cbuffer size 112).
struct CloudUB {
    glm::vec3 SunDirection;      // toward the sun (light falls from the layer top down)
    float  DensityTileSize;      // world extent tiled by the density texture (x / z)
    glm::vec3 SunIrradiance;     // sun radiance (TOA spectrum * color * intensity)
    float  DensityFrequency;     // base Worley cells across the texture (octaves scale it)
    float  DensityTileSizeY;     // vertical world extent tiled by the density texture (y)
    float  DensityScale;         // global density multiplier
    uint   DensitySeed;          // noise seed offset
    float  HeightFloor;          // cloud layer base height (world Y)
    float  HeightCeil;           // cloud layer top height
    float  Coverage;             // global coverage multiplier [0, 1]
    float  CoverageMapScale;     // world extent tiled by the CPU coverage map
    uint   UseCoverageMap;       // sample the CPU coverage map
    uint   DensityOctaves;       // Worley octaves combined at march time (1..3)
    uint   MarchSteps;           // max ray march steps
    uint   DebugMode;            // 0 normal, 1 density, 2 transmittance, 3 density slice
    float  Extinction;           // extinction coefficient per unit density (1/m)
    float  Powder;               // powder effect strength (0 = off)
    float  DebugSliceHeight;     // density slice debug height (world Y)
    uint   DensityRes;           // density texture resolution (per axis)
    float  DetailTileSize;       // world extent tiled by the 64^3 detail texture (all axes)
    float  DetailErosion;        // detail erosion amount subtracted from shape density
    uint   UseDetail;            // sample the detail erosion texture
    uint   DetailRes;            // detail texture resolution (per axis)
};

// Density field resolution (must match the texture created in
// RendererViewPersistentData::Init and the shader's period assumptions).
constexpr uint32_t kCloudDensityRes = 128;
// Detail field resolution (must match the texture created in
// RendererViewPersistentData::Init).
constexpr uint32_t kCloudDetailRes = 64;
// CPU coverage map resolution (periodic Perlin repeat, see GenerateCloudCoverageMap).
constexpr uint32_t kCloudCoverageMapRes = 512;
// Coverage map FBM octaves (R = coverage).
constexpr uint32_t kCloudCoverageMapOctaves = 4;
// Cloud-type FBM octaves (G channel; fewer octaves = broader, smoother regions).
constexpr uint32_t kCloudTypeMapOctaves = 2;

class CloudDensityBakeShader : public RDGShader {
public:
    DECLARE_SHADER()
    BEGIN_SHADER_PARAMETERS(Parameters)
        SHADER_UNIFORM_BUFFER(CloudUB, Cloud)
        SHADER_RESOURCE_PARAMETER(RWTexture3D, CloudDensityOutput)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Parameters)
};

IMPLEMENT_RDG_COMPUTE_SHADER(CloudDensityBakeShader, "mi/renderer/shaders/Cloud.hlsl", "BakeCloudDensity")

class CloudDetailBakeShader : public RDGShader {
public:
    DECLARE_SHADER()
    BEGIN_SHADER_PARAMETERS(Parameters)
        SHADER_UNIFORM_BUFFER(CloudUB, Cloud)
        SHADER_RESOURCE_PARAMETER(RWTexture3D, CloudDetailOutput)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Parameters)
};

IMPLEMENT_RDG_COMPUTE_SHADER(CloudDetailBakeShader, "mi/renderer/shaders/Cloud.hlsl", "BakeCloudDetail")

class CloudRayMarchShader : public RDGShader {
public:
    DECLARE_SHADER()
    BEGIN_SHADER_PARAMETERS(Parameters)
        SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)
        SHADER_UNIFORM_BUFFER(CloudUB, Cloud)
        SHADER_RESOURCE_PARAMETER(Texture3D, CloudDensity)
        SHADER_RESOURCE_PARAMETER(Texture3D, CloudDetail)
        SHADER_RESOURCE_PARAMETER(Texture2D, CloudCoverageMap)
        SHADER_RESOURCE_PARAMETER(Texture2D, G_Depth)
        SHADER_RESOURCE_PARAMETER(SamplerState, LinearWrapSampler)
        SHADER_RESOURCE_PARAMETER(SamplerState, PointEdgeSampler)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, CloudOutput)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Parameters)
};

IMPLEMENT_RDG_COMPUTE_SHADER(CloudRayMarchShader, "mi/renderer/shaders/Cloud.hlsl", "CloudRayMarch")

void CloudLightingData::Allocate(RenderGraphBuilder &builder, RendererView *view) {
    radiance = builder.CreateTexture2D(
        view->film_width_, view->film_height_,
        PixelFormatType::kR16G16B16A16_FLOAT
    );
    radiance->SetName("CloudRadianceTransmittance");
}

// Fill the per-frame cloud parameters shared by the bake / march passes.
static void FillCloudUB(CloudUB & cloud, RendererView *view) {
    // Direction TOWARD the sun (same convention as the atmosphere, see r_sky.cpp
    // FillAtmosphereUB: the directional light's direction is the light's *travel*
    // direction, so the sun lives in the opposite direction). The cloud light path goes
    // from the layer top down to the sample.
    glm::vec3 to_sun = glm::vec3(0.0f, 1.0f, 0.0f);
    glm::vec3 sun_color = glm::vec3(1.0f);
    float sun_intensity = 1.0f;
    if (view->scene_) {
        to_sun = -view->scene_->directional_light_.direction;
        sun_color = view->scene_->directional_light_.color;
        sun_intensity = view->scene_->directional_light_.intensity;
    }
    if (glm::length(to_sun) < 1e-6f) to_sun = glm::vec3(0.0f, 1.0f, 0.0f);

    cloud.SunDirection = glm::normalize(to_sun);
    cloud.SunIrradiance = kSolarIrradianceTOA * sun_color * sun_intensity;
    cloud.DensityTileSize = CVar_CloudDensityTileSize.Get();
    cloud.DensityFrequency = CVar_CloudDensityFrequency.Get();
    cloud.DensityTileSizeY = CVar_CloudDensityTileSizeY.Get();
    cloud.DensityScale = CVar_CloudDensityScale.Get();
    cloud.DensitySeed = (uint32_t)CVar_CloudDensitySeed.Get();
    cloud.HeightFloor = CVar_CloudDensityHeightFloor.Get();
    cloud.HeightCeil = CVar_CloudDensityHeightCeil.Get();
    cloud.Coverage = CVar_CloudDensityCoverage.Get();
    cloud.CoverageMapScale = CVar_CloudCoverageMapScale.Get();
    cloud.UseCoverageMap = CVar_CloudCoverageMap.Get() ? 1u : 0u;
    cloud.DensityOctaves = (uint32_t)CVar_CloudDensityOctaves.Get();
    cloud.MarchSteps = (uint32_t)CVar_CloudMarchSteps.Get();
    cloud.DebugMode = (uint32_t)CVar_CloudDebugMode.Get();
    cloud.Extinction = CVar_CloudMarchExtinction.Get();
    cloud.Powder = CVar_CloudMarchPowder.Get();
    cloud.DebugSliceHeight = CVar_CloudDebugSliceHeight.Get();
    cloud.DensityRes = kCloudDensityRes;
    cloud.DetailTileSize = CVar_CloudDetailTileSize.Get();
    cloud.DetailErosion = CVar_CloudDetailErosion.Get();
    cloud.UseDetail = CVar_CloudDetailEnable.Get() ? 1u : 0u;
    cloud.DetailRes = kCloudDetailRes;
}

// Generate a periodic 2D weather map on the CPU (the "CPU data channel" of the cloud
// system): R = coverage (periodic Perlin FBM), G = cloud type (an independent, broader
// Perlin FBM: 0 = stratus, 0.5 = cumulus, 1 = cirrus; consumed by the march-time
// height-profile interpolation). The map is sampled at march time in world space with
// its own period, so its size never has to match the density tile's period. Swap this
// generator for richer CPU-driven data (density maps, weather textures, ...) - the
// march only consumes the channels.
static std::vector<uint8_t> GenerateCloudCoverageMap(int size, int seed) {
    std::vector<uint8_t> data(size * size * 4);
    constexpr float kBaseAmplitude = 0.5f;
    // Non-integer base offset: with integer lattice coordinates (x / y are texel
    // indices, octave frequencies are powers of two) every sample lands exactly on a
    // Perlin lattice point, whose gradient contribution is zero - the whole map
    // collapsed to a constant 0.5. The offset must stay non-integer after the octave
    // doubling, which a non-integer base value guarantees. The seed shifts the sample
    // window further; the lattice wrap keeps the map periodic.
    const float seed_offset = (float)seed * 137.0359f;
    // Perlin FBM helper: `frequency` scales the lattice, `repeat` must be the lattice
    // period (size * frequency) so the noise tiles at exactly `size` texels.
    auto fbm = [&](float x, float y, float frequency, uint32_t octaves) {
        float sum = 0.0f, normalization = 0.0f;
        float amplitude = kBaseAmplitude, freq = frequency;
        for (uint32_t octave = 0; octave < octaves; octave++) {
            sum += amplitude * NoiseHelpers::PerlinNoise2D(
                x * freq, y * freq, (int)lroundf((float)size * freq));
            normalization += amplitude;
            amplitude *= 0.5f;
            freq *= 2.0f;
        }
        return sum / normalization * 0.5f + 0.5f; // [-1, 1] -> [0, 1]
    };
    for (int y = 0; y < size; y++) {
        for (int x = 0; x < size; x++) {
            float coverage = fbm(x + 0.37f + seed_offset, y + 0.71f + seed_offset,
                                 1.0f, kCloudCoverageMapOctaves);
            // The type field uses a distant sample window so it decorrelates from the
            // coverage, and fewer octaves so its regions span broader areas.
            float type_value = fbm(x + 97.3f + seed_offset, y + 43.1f + seed_offset,
                                   1.0f, kCloudTypeMapOctaves);
            uint8_t * texel = &data[(y * size + x) * 4];
            texel[0] = (uint8_t)(coverage * 255.0f);   // coverage
            texel[1] = (uint8_t)(type_value * 255.0f); // cloud type (stratus -> cirrus)
            texel[2] = 0;
            texel[3] = 255;
        }
    }
    return data;
}

void Renderer::Render_UpdateCloudDensity(RendererView *view, RenderGraphBuilder &builder) {
    auto & cloud = view->persistent_data_->cloud_;

    // Re-bake when any *shape* CVar changed (snapshot comparison; the first frame
    // bakes unconditionally). Coverage / height / scale / octave-mix are march-time
    // parameters and deliberately NOT in the snapshot, so they apply live without a
    // re-bake.
    CloudDensityParams current {
        CVar_CloudDensityTileSize.Get(), CVar_CloudDensityFrequency.Get(),
        CVar_CloudDensityTileSizeY.Get(), CVar_CloudDensitySeed.Get(),
    };
    if (!cloud.params_valid_ || !(cloud.baked_params_ == current)) {
        cloud.need_bake_ = true;
        cloud.baked_params_ = current;
        cloud.params_valid_ = true;
    }

    // Coverage map (CPU data channel): (re)generate and upload when it is enabled and
    // either the first upload is pending or the seed changed. The upload is a dedicated
    // RDG pass (staging buffer + CopyBufferToTexture); the map is consumed at march
    // time, so no ordering vs. the density bake matters.
    if (CVar_CloudCoverageSeed.IsDirty()) {
        CVar_CloudCoverageSeed.ClearDirty();
        cloud.need_coverage_update_ = true;
    }
    if (CVar_CloudCoverageMap.Get() && cloud.need_coverage_update_) {
        auto data = GenerateCloudCoverageMap(kCloudCoverageMapRes, CVar_CloudCoverageSeed.Get());
        auto staging = RHI::Get().CreateBuffer(data.size(), RHIBufferUsageFlagBits::kStaging);
        memcpy(staging->Map(), data.data(), data.size());
        auto coverage = cloud.coverage_.Raw();
        builder.AddPass("UploadCloudCoverageMap", RDGPassType::kGeneric, {}, {}, {}, {},
            [staging, coverage]([[maybe_unused]] RDGPass * pass, RHICommandQueueGraphics & queue) {
                queue.CopyBufferToTexture(staging->GetSpan(), coverage->GetRHI());
            }
        )->AddTexture(coverage,
            RHITextureLayoutType::kTransferDstOptimal,
            RHIGPUAccessFlagBits::kTransferWrite,
            RHIPipelineStageFlagBits::kTransfer
        );
        cloud.need_coverage_update_ = false;
    }

    if (!cloud.need_bake_) return;
    cloud.need_bake_ = false;

    auto & lib = RDGShaderLibrary::Get();
    auto shader = lib.GetShader<CloudDensityBakeShader>();
    auto params = builder.Allocate<CloudDensityBakeShader::ShaderParameters>();
    auto ub = builder.Allocate<CloudUB>();
    FillCloudUB(*ub, view);
    params->Cloud = ub;
    params->CloudDensityOutput = cloud.density_.Raw();
    Helpers::AddComputePass(
        builder, shader, params,
        kCloudDensityRes / 4, kCloudDensityRes / 4, kCloudDensityRes / 4,
        RDGPassFlagBits::kNeverCull
    );

    // Detail field: depends only on the seed (fixed cell count), so it is re-baked
    // together with the shape field whenever the snapshot fires.
    auto detail_shader = lib.GetShader<CloudDetailBakeShader>();
    auto detail_params = builder.Allocate<CloudDetailBakeShader::ShaderParameters>();
    detail_params->Cloud = ub;
    detail_params->CloudDetailOutput = cloud.detail_.Raw();
    Helpers::AddComputePass(
        builder, detail_shader, detail_params,
        kCloudDetailRes / 4, kCloudDetailRes / 4, kCloudDetailRes / 4,
        RDGPassFlagBits::kNeverCull
    );
}

void Renderer::Render_CloudRayMarch(RendererView *view, RenderGraphBuilder &builder) {
    if (!CVar_EnableCloud.Get()) {
        // No cloud resources: downstream passes (composition) bind them as nullptr,
        // which RDG treats as a pure-black texture.
        view->cloud_lighting_ = nullptr;
        return;
    }

    view->cloud_lighting_.Recreate()->Allocate(builder, view);

    auto & lib = RDGShaderLibrary::Get();
    auto shader = lib.GetShader<CloudRayMarchShader>();
    auto params = builder.Allocate<CloudRayMarchShader::ShaderParameters>();
    params->View = view->view_common_params_;
    auto ub = builder.Allocate<CloudUB>();
    FillCloudUB(*ub, view);
    params->Cloud = ub;
    params->CloudDensity = view->persistent_data_->cloud_.density_.Raw();
    params->CloudDetail = view->persistent_data_->cloud_.detail_.Raw();
    params->CloudCoverageMap = view->persistent_data_->cloud_.coverage_.Raw();
    params->G_Depth = view->g_buffer_->G_depth_.Raw();
    params->LinearWrapSampler = RHI::Get().GetGlobalSamplers().linear_wrap;
    params->PointEdgeSampler = RHI::Get().GetGlobalSamplers().point_edge;
    params->CloudOutput = view->cloud_lighting_->radiance.Raw();
    constexpr uint32_t kTileSize = 8;
    auto groups_x = DivideAndRoundUp(view->film_width_, kTileSize);
    auto groups_y = DivideAndRoundUp(view->film_height_, kTileSize);
    Helpers::AddComputePass(builder, shader, params, groups_x, groups_y, 1, RDGPassFlagBits::kNeverCull);
}

MI_NAMESPACE_END
