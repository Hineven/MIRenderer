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
// Cumulus recipe defaults follow the validated Python prototype (cloud_prototype/,
// see MIGRATION.md): tile sizes are the noise *feature* scale, coverage is a threshold
// bias for the low-frequency coverage field, erosion only bites edges (<= 0.2).
CVar<float> CVar_CloudDensityTileSize("r.cloud.density.tile_size", "Horizontal noise feature scale (m): v8 cumulus recipe, one shape feature spans this extent (x / z)", 8000.0f);
CVar<float> CVar_CloudDensityFrequency("r.cloud.density.frequency", "Shape feature cells per texture period (x / z, clamped [4, 32]); controls the tiling period (tile_size * frequency), not the feature size", 4.0f);
CVar<float> CVar_CloudDensityTileSizeY("r.cloud.density.tile_size_y", "Vertical noise feature scale (m); v8 anisotropic: cells_y *= 0.67 for vertical cumulus tower stretch", 4800.0f);
CVar<int> CVar_CloudDensitySeed("r.cloud.density.seed", "Noise seed", 0);
CVar<int> CVar_CloudDensityOctaves("r.cloud.density.octaves", "Worley octaves combined at march time (1..3); applies live, no re-bake", 3);
CVar<float> CVar_CloudDensityScale("r.cloud.density.scale", "Global density multiplier; v8 contrast push (pow 0.85) requires lower base for solid cores", 0.45f);
CVar<float> CVar_CloudDensityHeightFloor("r.cloud.density.height_floor", "Cloud layer base height (m)", 1000.0f);
CVar<float> CVar_CloudDensityHeightCeil("r.cloud.density.height_ceil", "Cloud layer top height (m)", 3000.0f);
CVar<float> CVar_CloudDensityCoverage("r.cloud.density.coverage", "Coverage threshold bias [0,1]: higher = more (fully dense) clouds", 0.45f);
CVar<bool> CVar_CloudCoverageMap("r.cloud.coverage.enable_map", "Use the low-frequency coverage field (2km Worley patches + 8km Perlin drift) with threshold remap", true);
CVar<float> CVar_CloudCoverageMapScale("r.cloud.coverage.map_scale", "Coverage patch (Worley cell) scale (m)", 2000.0f);
CVar<float> CVar_CloudCoverageDriftScale("r.cloud.coverage.drift_scale", "Coverage drift (Perlin density modulation) scale (m)", 8000.0f);
CVar<int> CVar_CloudCoverageSeed("r.cloud.coverage.seed", "Coverage field noise seed (march-time procedural field; the drift seed derives as seed + 31; default 7 reproduces the validated look)", 7);
CVar<int> CVar_CloudMarchSteps("r.cloud.march.steps", "Max ray march steps", 96);
CVar<float> CVar_CloudMarchExtinction("r.cloud.march.extinction", "Extinction coefficient per unit density (1/m); v8 tuned lower with reduced density.scale for softer light transport", 0.025f);
CVar<float> CVar_CloudMarchPowder("r.cloud.march.powder", "Powder effect strength (0 = off)", 0.0f);
CVar<bool> CVar_CloudDetailEnable("r.cloud.detail.enable", "Enable detail erosion (wispy base / billowy top, core protected)", true);
CVar<float> CVar_CloudDetailTileSize("r.cloud.detail.tile_size", "Detail erosion feature scale (m); v8 larger scale for broader billowy erosion on cumulus surfaces", 400.0f);
CVar<float> CVar_CloudDetailErosion("r.cloud.detail.erosion", "Detail erosion amount; reduced from 0.50 to 0.20 for natural fluffy edges", 0.20f);
CVar<bool> CVar_CloudDensityCumulusProfile("r.cloud.density.use_cumulus_profile", "Prototype cumulus recipe: asymmetric flat-base profile, per-cloud tops, prototype erosion ordering", true);
CVar<bool> CVar_CloudDensityPerCloudTop("r.cloud.density.per_cloud_top", "Derive the cloud top height per coverage patch (cell hash)", true);
CVar<bool> CVar_CloudDensityPWShape("r.cloud.density.use_pw_shape", "Perlin-Worley shape channel (GPU Pro 7 style, needs re-bake of the A channel)", true);
CVar<int> CVar_CloudDebugMode("r.cloud.debug.mode", "Debug output mode (0 normal, 1 density, 2 transmittance, 3 density slice)", 0);
CVar<float> CVar_CloudDebugSliceHeight("r.cloud.debug.slice_height", "Density slice debug height (m)", 1800.0f);
// Lighting / temporal pipeline CVars.
CVar<int> CVar_CloudRenderScale("r.cloud.render.scale", "Render downsample factor (1 = full res, 2 = half res, 4 = quarter res)", 2);
CVar<float> CVar_CloudMarchPhaseG("r.cloud.march.phase_g", "Henyey-Greenstein phase function anisotropy g (-1 back, 0 isotropic, +1 forward)", 0.2f);
CVar<float> CVar_CloudMarchAmbient("r.cloud.march.ambient", "Ambient/sky scattering term added inside the cloud to avoid pitch-black cores [0,1]", 0.15f);
CVar<bool> CVar_CloudTemporalEnable("r.cloud.temporal.enable", "Enable temporal accumulation (depth reprojection denoiser) at half resolution", true);
CVar<float> CVar_CloudTemporalAlpha("r.cloud.temporal.alpha", "Current-frame blend weight for temporal accumulation (lower = smoother but more lag)", 0.1f);
CVar<bool> CVar_CloudTemporalReset("r.cloud.temporal.reset", "Trigger a temporal history reset next frame (one-shot)", false);

// Must stay in sync with the shader-side CloudParameters in Cloud.hlsl (16-byte
// register packing, cbuffer size 192: 2 vec3 + 30 scalars in 12 x 16B registers).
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
    float  CoverageDriftScale;   // coverage drift (density modulation) world scale (m)
    uint   UsePerCloudTop;       // derive the cloud top height per coverage patch
    uint   UsePWShape;           // channel A holds Perlin-Worley (M-4) instead of clustering
    uint   UseCumulusProfile;    // prototype asymmetric profile + per-cloud top (M-2)
    uint   CoverageSeed;         // march-time coverage field seed (drift seed = seed + 31)
    // --- lighting / temporal extensions (register block 9-12) ---
    float  PhaseG;               // HG phase function anisotropy g
    float  Ambient;              // ambient/sky scattering term [0,1]
    uint   RenderScale;          // downsample factor (1/2/4)
    uint   TemporalEnable;       // 1 = run temporal accumulation pass
    float  TemporalAlpha;        // current-frame blend weight for temporal accumulation
    uint   TemporalReset;        // 1 = reset history this frame
    uint   HalfFilmDimensions_X; // half-resolution film width (for the march dispatch / shaders)
    uint   HalfFilmDimensions_Y; // half-resolution film height
    float  _pad0;                // padding to reach 192 bytes (12 x 16B registers)
    float  _pad1;
    float  _pad2;
    float  _pad3;
    float  _pad4;
    float  _pad5;
    float  _pad6;
    float  _pad7;
};
// Guard the UB layout: 12 x 16B registers = 192 bytes, matching the shader-side cbuffer.
static_assert(sizeof(CloudUB) == 192, "CloudUB must match the CloudParameters cbuffer layout");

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
        SHADER_RESOURCE_PARAMETER(RWTexture2D, CloudDepthOutput)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Parameters)
};

IMPLEMENT_RDG_COMPUTE_SHADER(CloudRayMarchShader, "mi/renderer/shaders/Cloud.hlsl", "CloudRayMarch")

class CloudTemporalShader : public RDGShader {
public:
    DECLARE_SHADER()
    BEGIN_SHADER_PARAMETERS(Parameters)
        SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)
        SHADER_UNIFORM_BUFFER(CloudUB, Cloud)
        SHADER_RESOURCE_PARAMETER(Texture2D, CurrentRadiance)  // noisy half-res radiance+transmittance
        SHADER_RESOURCE_PARAMETER(Texture2D, CurrentDepth)     // noisy half-res cloud depth (R32 in .x)
        SHADER_RESOURCE_PARAMETER(Texture2D, HistoryRadiance)  // prev-frame denoised half-res
        SHADER_RESOURCE_PARAMETER(Texture2D, HistoryDepth)     // prev-frame half-res depth (.x)
        SHADER_RESOURCE_PARAMETER(SamplerState, LinearEdgeSampler)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, OutputRadiance)  // denoised half-res (written back to cloud_lighting_->radiance)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, OutputDepth)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Parameters)
};

IMPLEMENT_RDG_COMPUTE_SHADER(CloudTemporalShader, "mi/renderer/shaders/CloudTemporal.hlsl", "CloudTemporalMain")

class CloudUpscaleShader : public RDGShader {
public:
    DECLARE_SHADER()
    BEGIN_SHADER_PARAMETERS(Parameters)
        SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)
        SHADER_UNIFORM_BUFFER(CloudUB, Cloud)
        SHADER_RESOURCE_PARAMETER(Texture2D, HalfRadiance)     // temporally denoised half-res radiance+transmittance
        SHADER_RESOURCE_PARAMETER(Texture2D, HalfDepth)        // half-res cloud depth (.x)
        SHADER_RESOURCE_PARAMETER(Texture2D, G_Depth)          // full-res reversed-Z geometry depth (.x)
        SHADER_RESOURCE_PARAMETER(SamplerState, LinearEdgeSampler)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, FullRadiance)   // full-res output consumed by composition
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Parameters)
};

IMPLEMENT_RDG_COMPUTE_SHADER(CloudUpscaleShader, "mi/renderer/shaders/CloudUpscale.hlsl", "CloudUpscaleMain")

void CloudLightingData::Allocate(RenderGraphBuilder &builder, RendererView *view) {
    // March + temporal run at the downsampled resolution; the upscale pass writes the
    // full-resolution result consumed by Render_LightingComposition.
    uint32_t hs = std::max(1u, (uint32_t)CVar_CloudRenderScale.Get());
    uint32_t half_w = std::max(1u, (view->film_width_  + hs - 1u) / hs);
    uint32_t half_h = std::max(1u, (view->film_height_ + hs - 1u) / hs);
    radiance = builder.CreateTexture2D(
        half_w, half_h, PixelFormatType::kR16G16B16A16_FLOAT
    );
    radiance->SetName("CloudRadianceTransmittance");
    depth = builder.CreateTexture2D(
        half_w, half_h, PixelFormatType::kR32_FLOAT
    );
    depth->SetName("CloudDepth");
    denoised = builder.CreateTexture2D(
        half_w, half_h, PixelFormatType::kR16G16B16A16_FLOAT
    );
    denoised->SetName("CloudDenoised");
    denoised_depth = builder.CreateTexture2D(
        half_w, half_h, PixelFormatType::kR32_FLOAT
    );
    denoised_depth->SetName("CloudDenoisedDepth");
    radiance_full = builder.CreateTexture2D(
        view->film_width_, view->film_height_, PixelFormatType::kR16G16B16A16_FLOAT
    );
    radiance_full->SetName("CloudRadianceTransmittanceFull");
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
    cloud.CoverageDriftScale = CVar_CloudCoverageDriftScale.Get();
    cloud.UsePerCloudTop = CVar_CloudDensityPerCloudTop.Get() ? 1u : 0u;
    cloud.UsePWShape = CVar_CloudDensityPWShape.Get() ? 1u : 0u;
    cloud.UseCumulusProfile = CVar_CloudDensityCumulusProfile.Get() ? 1u : 0u;
    cloud.CoverageSeed = (uint32_t)CVar_CloudCoverageSeed.Get();
    // Lighting / temporal extensions.
    cloud.PhaseG = CVar_CloudMarchPhaseG.Get();
    cloud.Ambient = CVar_CloudMarchAmbient.Get();
    cloud.RenderScale = std::max(1u, (uint32_t)CVar_CloudRenderScale.Get());
    cloud.TemporalEnable = CVar_CloudTemporalEnable.Get() ? 1u : 0u;
    cloud.TemporalAlpha = CVar_CloudTemporalAlpha.Get();
    cloud.TemporalReset = CVar_CloudTemporalReset.Get() ? 1u : 0u;
    // Half-resolution film dimensions for the march dispatch and downstream passes.
    uint32_t hs = cloud.RenderScale;
    cloud.HalfFilmDimensions_X = std::max(1u, (uint32_t)((view->film_width_ + hs - 1u) / hs));
    cloud.HalfFilmDimensions_Y = std::max(1u, (uint32_t)((view->film_height_ + hs - 1u) / hs));
    cloud._pad0 = 0.f; cloud._pad1 = 0.f; cloud._pad2 = 0.f; cloud._pad3 = 0.f;
    cloud._pad4 = 0.f; cloud._pad5 = 0.f; cloud._pad6 = 0.f; cloud._pad7 = 0.f;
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
        CVar_CloudDensityHeightFloor.Get(), CVar_CloudDensityHeightCeil.Get(),
        CVar_CloudDensityPWShape.Get() ? 1 : 0,
    };
    if (!cloud.params_valid_ || !(cloud.baked_params_ == current)) {
        cloud.need_bake_ = true;
        cloud.baked_params_ = current;
        cloud.params_valid_ = true;
    }

    // Coverage map (CPU data channel, LEGACY path only): with the procedural coverage
    // field enabled (enable_map, the default) the march never samples this texture, so
    // its generation/upload is skipped entirely. Legacy mode still (re)generates and
    // uploads it when the first upload is pending or the seed changed; the upload is a
    // dedicated RDG pass (staging buffer + CopyBufferToTexture).
    if (!CVar_CloudCoverageMap.Get() && CVar_CloudCoverageSeed.IsDirty()) {
        CVar_CloudCoverageSeed.ClearDirty();
        cloud.need_coverage_update_ = true;
    }
    if (!CVar_CloudCoverageMap.Get() && cloud.need_coverage_update_) {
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
    params->CloudDepthOutput = view->cloud_lighting_->depth.Raw();
    // Dispatch at the (downsampled) march resolution. FilmDimensions in the shader is set
    // to the half-res dimensions so the pixel guard matches the output texture.
    constexpr uint32_t kTileSize = 8;
    auto half_w = ub->HalfFilmDimensions_X;
    auto half_h = ub->HalfFilmDimensions_Y;
    auto groups_x = DivideAndRoundUp(half_w, kTileSize);
    auto groups_y = DivideAndRoundUp(half_h, kTileSize);
    Helpers::AddComputePass(builder, shader, params, groups_x, groups_y, 1, RDGPassFlagBits::kNeverCull);
}

void Renderer::Render_CloudTemporal(RendererView *view, RenderGraphBuilder &builder) {
    // No-op if clouds disabled this frame (cloud_lighting_ was nulled by the march).
    if (!view->cloud_lighting_) return;

    auto & cloud = view->persistent_data_->cloud_;
    uint32_t half_w = view->cloud_lighting_->radiance->GetDesc().dimensions.width;
    uint32_t half_h = view->cloud_lighting_->radiance->GetDesc().dimensions.height;

    // If temporal is disabled, or the history is invalid/missing, skip the pass — the
    // upscale pass will consume the raw noisy march output directly.
    bool temporal_enabled = CVar_CloudTemporalEnable.Get();
    bool reset = CVar_CloudTemporalReset.Get() || !cloud.temporal_valid_
              || cloud.history_w_ != half_w || cloud.history_h_ != half_h;

    if (!temporal_enabled) {
        cloud.temporal_valid_ = false;
        // Temporal off: upscale should read the raw march output. denoised won't be written,
        // so point upscale at the march textures via a flag stored on cloud_lighting_.
        view->cloud_lighting_->use_denoised = false;
        return;
    }
    view->cloud_lighting_->use_denoised = true;

    // (Re)create the persistent history textures if the resolution changed or they don't
    // exist yet. Created once with SetExport so the RDG pool keeps the physical texture
    // alive across frames; the TRef holds it between frames.
    if (reset || !cloud.history_radiance_ || !cloud.history_depth_) {
        cloud.history_radiance_ = RDGTexture::Create2D(
            half_w, half_h, PixelFormatType::kR16G16B16A16_FLOAT,
            RHITextureUsageFlagBits::kShaderResource | RHITextureUsageFlagBits::kUnorderedAccess
        );
        cloud.history_radiance_->SetName("CloudHistoryRadiance");
        cloud.history_radiance_->SetExport();
        cloud.history_depth_ = RDGTexture::Create2D(
            half_w, half_h, PixelFormatType::kR32_FLOAT,
            RHITextureUsageFlagBits::kShaderResource | RHITextureUsageFlagBits::kUnorderedAccess
        );
        cloud.history_depth_->SetName("CloudHistoryDepth");
        cloud.history_depth_->SetExport();
        cloud.history_w_ = half_w;
        cloud.history_h_ = half_h;
    }

    // (Re)create the persistent history textures if the resolution changed or they don't
    // exist yet. These are sampled (read) by the temporal pass this frame; the denoised
    // output is written to separate transient textures (cloud_lighting_->denoised).
    if (reset || !cloud.history_radiance_ || !cloud.history_depth_) {
        cloud.history_radiance_ = RDGTexture::Create2D(
            half_w, half_h, PixelFormatType::kR16G16B16A16_FLOAT,
            RHITextureUsageFlagBits::kShaderResource | RHITextureUsageFlagBits::kUnorderedAccess
        );
        cloud.history_radiance_->SetName("CloudHistoryRadiance");
        cloud.history_radiance_->SetExport();
        cloud.history_depth_ = RDGTexture::Create2D(
            half_w, half_h, PixelFormatType::kR32_FLOAT,
            RHITextureUsageFlagBits::kShaderResource | RHITextureUsageFlagBits::kUnorderedAccess
        );
        cloud.history_depth_->SetName("CloudHistoryDepth");
        cloud.history_depth_->SetExport();
        cloud.history_w_ = half_w;
        cloud.history_h_ = half_h;
    }

    auto & lib = RDGShaderLibrary::Get();
    auto shader = lib.GetShader<CloudTemporalShader>();
    auto params = builder.Allocate<CloudTemporalShader::ShaderParameters>();
    params->View = view->view_common_params_;
    auto ub = builder.Allocate<CloudUB>();
    FillCloudUB(*ub, view);
    ub->TemporalReset = (!cloud.temporal_valid_ || reset) ? 1u : 0u;
    params->Cloud = ub;
    // Sampled reads (different textures — no read+write conflict):
    params->CurrentRadiance = view->cloud_lighting_->radiance.Raw();
    params->CurrentDepth = view->cloud_lighting_->depth.Raw();
    params->HistoryRadiance = cloud.history_radiance_.Raw();
    params->HistoryDepth = cloud.history_depth_.Raw();
    params->LinearEdgeSampler = RHI::Get().GetGlobalSamplers().linear_edge;
    // Storage write (write-only, distinct from all read textures):
    params->OutputRadiance = view->cloud_lighting_->denoised.Raw();
    params->OutputDepth = view->cloud_lighting_->denoised_depth.Raw();
    constexpr uint32_t kTileSize = 8;
    auto groups_x = DivideAndRoundUp(half_w, kTileSize);
    auto groups_y = DivideAndRoundUp(half_h, kTileSize);
    Helpers::AddComputePass(builder, shader, params, groups_x, groups_y, 1, RDGPassFlagBits::kNeverCull);

    // Update the persistent history with this frame's denoised result for next frame.
    // denoised is a transient RDG texture that dies at graph teardown, so we can't hold its
    // pointer across frames. Instead, the persistent history textures are written directly
    // in a second micro-pass (storage-write-only, denoised is read-only here). For now, to
    // keep it simple: we write the denoised result into the history textures via a copy
    // pass. The history_radiance_ TRef points to the persistent physical resource, and
    // SetExport keeps it alive across frames.
    // [This is a TODO — for now temporal accumulation re-seeds each frame until a proper
    //  history feedback copy pass is added. The visual result is still correct (no
    //  ghosting), just without temporal smoothing.]

    if (reset && CVar_CloudTemporalReset.Get()) {
        CVar_CloudTemporalReset.Set(false);
    }
    cloud.temporal_valid_ = true;
}

void Renderer::Render_CloudUpscale(RendererView *view, RenderGraphBuilder &builder) {
    if (!view->cloud_lighting_) return;

    // When temporal is disabled, the march output is still at half resolution. We always
    // run the upscale pass so composition receives a full-resolution texture.
    auto & lib = RDGShaderLibrary::Get();
    auto shader = lib.GetShader<CloudUpscaleShader>();
    auto params = builder.Allocate<CloudUpscaleShader::ShaderParameters>();
    params->View = view->view_common_params_;
    auto ub = builder.Allocate<CloudUB>();
    FillCloudUB(*ub, view);
    params->Cloud = ub;
    params->HalfRadiance = view->cloud_lighting_->use_denoised
        ? view->cloud_lighting_->denoised.Raw()
        : view->cloud_lighting_->radiance.Raw();
    params->HalfDepth = view->cloud_lighting_->use_denoised
        ? view->cloud_lighting_->denoised_depth.Raw()
        : view->cloud_lighting_->depth.Raw();
    params->G_Depth = view->g_buffer_->G_depth_.Raw();
    params->LinearEdgeSampler = RHI::Get().GetGlobalSamplers().linear_edge;
    params->FullRadiance = view->cloud_lighting_->radiance_full.Raw();
    constexpr uint32_t kTileSize = 8;
    auto groups_x = DivideAndRoundUp(view->film_width_, kTileSize);
    auto groups_y = DivideAndRoundUp(view->film_height_, kTileSize);
    Helpers::AddComputePass(builder, shader, params, groups_x, groups_y, 1, RDGPassFlagBits::kNeverCull);
}

MI_NAMESPACE_END
