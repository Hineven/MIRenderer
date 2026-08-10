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
CVar<float> CVar_CloudDensityScale("r.cloud.density.scale", "Global density multiplier; v8 contrast push (pow 0.85) requires lower base for solid cores", 0.55f);
CVar<float> CVar_CloudDensityHeightFloor("r.cloud.density.height_floor", "Cloud layer base height (m)", 1000.0f);
CVar<float> CVar_CloudDensityHeightCeil("r.cloud.density.height_ceil", "Cloud layer top height (m)", 3000.0f);
CVar<float> CVar_CloudDensityCoverage("r.cloud.density.coverage", "Coverage threshold bias [0,1]: higher = more (fully dense) clouds", 0.52f);
CVar<bool> CVar_CloudCoverageMap("r.cloud.coverage.enable_map", "Use the low-frequency coverage field (2km Worley patches + 8km Perlin drift) with threshold remap", true);
CVar<float> CVar_CloudCoverageMapScale("r.cloud.coverage.map_scale", "Coverage patch (Worley cell) scale (m)", 2000.0f);
CVar<float> CVar_CloudCoverageDriftScale("r.cloud.coverage.drift_scale", "Coverage drift (Perlin density modulation) scale (m)", 8000.0f);
CVar<int> CVar_CloudCoverageSeed("r.cloud.coverage.seed", "Coverage field noise seed (march-time procedural field; the drift seed derives as seed + 31; default 7 reproduces the validated look)", 7);
CVar<int> CVar_CloudMarchSteps("r.cloud.march.steps", "Max ray march steps. The march now uses a view-stable ADAPTIVE step (step_dt = kMinStep + t*growth, clamped to kMaxStep, see Cloud.hlsl), so a step here is NOT a fixed world distance. Rough budget: ~32 (performance), ~48 (high quality, default), ~64 (ultra). Empty-space skipping + temporal accumulation fill in below the Nyquist rate, so fewer steps than the worst-case horizon path is fine. The loop exits early at t_far / transmittance cutoff regardless.", 48);
CVar<float> CVar_CloudMarchExtinction("r.cloud.march.extinction", "Extinction coefficient per unit density (1/m); lower lets light penetrate deeper into cloud bodies (less pancake / flat look)", 0.008f);
CVar<float> CVar_CloudMarchPowder("r.cloud.march.powder", "Powder effect strength (0 = off)", 0.0f);
CVar<bool> CVar_CloudDetailEnable("r.cloud.detail.enable", "Enable detail erosion (wispy base / billowy top, core protected)", true);
CVar<float> CVar_CloudDetailTileSize("r.cloud.detail.tile_size", "Detail erosion feature scale (m); v8 larger scale for broader billowy erosion on cumulus surfaces", 400.0f);
CVar<float> CVar_CloudDetailErosion("r.cloud.detail.erosion", "Detail erosion amount; reduced for natural fluffy edges", 0.12f);
CVar<bool> CVar_CloudDensityCumulusProfile("r.cloud.density.use_cumulus_profile", "Prototype cumulus recipe: asymmetric flat-base profile, per-cloud tops, prototype erosion ordering", true);
CVar<bool> CVar_CloudDensityPerCloudTop("r.cloud.density.per_cloud_top", "Derive the cloud top height per coverage patch (cell hash)", true);
CVar<bool> CVar_CloudDensityPWShape("r.cloud.density.use_pw_shape", "Perlin-Worley shape channel (GPU Pro 7 style, needs re-bake of the A channel)", true);
CVar<int> CVar_CloudDebugMode("r.cloud.debug.mode", "Debug output mode (0 normal, 1 density, 2 transmittance, 3 density slice)", 0);
CVar<float> CVar_CloudDebugSliceHeight("r.cloud.debug.slice_height", "Density slice debug height (m)", 1800.0f);
// Lighting / temporal pipeline CVars.
CVar<int> CVar_CloudRenderScale("r.cloud.render.scale", "Render downsample factor (1 = full res, 2 = half res, 4 = quarter res)", 2);
CVar<float> CVar_CloudMarchPhaseG("r.cloud.march.phase_g", "Henyey-Greenstein phase function anisotropy g (-1 back, 0 isotropic, +1 forward)", 0.4f);
CVar<float> CVar_CloudMarchAmbient("r.cloud.march.ambient", "Ambient/sky scattering term added inside the cloud to avoid pitch-black cores [0,1]", 0.25f);
CVar<bool> CVar_CloudTemporalEnable("r.cloud.temporal.enable", "Enable temporal accumulation (depth reprojection denoiser) at half resolution", true);
CVar<float> CVar_CloudTemporalAlpha("r.cloud.temporal.alpha", "Current-frame blend weight for temporal accumulation (lower = smoother but more lag)", 0.1f);
CVar<float> CVar_CloudTemporalForceBlend("r.cloud.temporal.force_blend", "DEBUG: override the temporal history blend weight (-1 = off, 0..1 = force this value regardless of dynamic/confidence terms). Use to test convergence: set high (e.g. 0.97) and check if noise converges.", -1.0f);
CVar<bool> CVar_CloudTemporalReset("r.cloud.temporal.reset", "Trigger a temporal history reset next frame (one-shot)", false);
// Self-shadowing / multi-scatter light CVars.
CVar<int> CVar_CloudLightSteps("r.cloud.light.steps", "Number of samples along the light direction for per-sample self-shadowing (0 = cheap vertical approximation)", 6);
CVar<float> CVar_CloudLightStepSize("r.cloud.light.step_size", "Light-march step length (m); the light march covers steps * step_size meters toward the sun", 250.0f);
CVar<float> CVar_CloudMultiScatter("r.cloud.light.multi_scatter", "Multi-scattering approximation strength [0,1]: augments single-scatter sun with an isotropic ambient bounce to brighten shadowed cores", 0.4f);
CVar<float> CVar_CloudPowderFactor("r.cloud.march.powder_factor", "Beer-Powder factor for the light term (darkens light-facing edges → volumetric rounded look); 0 disables", 2.0f);
CVar<float> CVar_CloudLightIntensity("r.cloud.light.intensity", "Global multiplier on the sun in-scatter term; calibrates overall cloud brightness against the renderer's tonemapper (the physically-normalized HG phase + TOA irradiance render clouds far too dark by default)", 8.0f);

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
    // --- self-shadowing / multi-scatter light extensions ---
    uint   LightSteps;           // light-direction march sample count (0 = vertical approximation)
    float  LightStepSize;        // light-march step length (m)
    float  MultiScatter;         // multi-scattering ambient bounce strength [0,1]
    float  PowderFactor;         // Beer-Powder factor for the light term (0 disables)
    float  LightIntensity;       // global sun in-scatter brightness multiplier
    float  TemporalForceBlend;   // DEBUG: override temporal history weight (-1 = off)
    float  _pad0;                // padding to reach 192 bytes (12 x 16B registers)
    float  _pad1;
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
        SHADER_RESOURCE_PARAMETER(Texture2D, CurrentRadiance)  // noisy half-res radiance+transmittance (sampled read)
        SHADER_RESOURCE_PARAMETER(Texture2D, CurrentDepth)     // noisy half-res cloud depth (sampled read)
        SHADER_RESOURCE_PARAMETER(Texture2D, HistoryRadiance)  // prev-frame denoised half-res (sampled read, ping-pong)
        SHADER_RESOURCE_PARAMETER(Texture2D, HistoryDepth)     // prev-frame half-res depth (sampled read, ping-pong)
        SHADER_RESOURCE_PARAMETER(SamplerState, LinearEdgeSampler)
        // Storage write target — a distinct physical texture from the read pair (ping-pong),
        // so each texture is purely sampled-read OR storage-write within this pass.
        SHADER_RESOURCE_PARAMETER(RWTexture2D, OutputRadiance)  // this frame's denoised radiance (storage write)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, OutputDepth)     // this frame's denoised depth (storage write)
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
    // March runs at the downsampled resolution; the temporal pass ping-pongs between the two
    // persistent history pairs (read one, write the other — no transient denoised pair
    // needed); the upscale pass writes the full-resolution result consumed by composition.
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
    // Self-shadowing / multi-scatter light extensions.
    cloud.LightSteps = (uint32_t)std::max(0, CVar_CloudLightSteps.Get());
    cloud.LightStepSize = CVar_CloudLightStepSize.Get();
    cloud.MultiScatter = CVar_CloudMultiScatter.Get();
    cloud.PowderFactor = CVar_CloudPowderFactor.Get();
    cloud.LightIntensity = CVar_CloudLightIntensity.Get();
    cloud.TemporalForceBlend = CVar_CloudTemporalForceBlend.Get();
    cloud._pad0 = 0.f; cloud._pad1 = 0.f;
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

    // If temporal is disabled, skip the pass entirely — the upscale pass will consume the
    // raw noisy march output directly. Invalidate history so a later re-enable seeds cleanly.
    if (!CVar_CloudTemporalEnable.Get()) {
        cloud.temporal_valid_ = false;
        view->cloud_lighting_->use_denoised = false;
        return;
    }

    // A reset is forced on the first valid frame, on explicit CVar request, or when the
    // history resolution no longer matches the half-res film.
    bool reset = CVar_CloudTemporalReset.Get() || !cloud.temporal_valid_
              || cloud.history_w_ != half_w || cloud.history_h_ != half_h
              || !cloud.history_radiance_ || !cloud.history_depth_
              || !cloud.history_radiance_write_ || !cloud.history_depth_write_;

    // Ensure both ping-pong pairs exist at the current half resolution AND the expected
    // format. Created once with SetExport so the RDG pool keeps the physical textures alive
    // across frames; the TRefs hold them between frames. Recreated on resolution change, first
    // run, or format change (e.g. depth history migrated from R32 to R16G16B16A16 to carry
    // the accumulation count). The depth history is R16G16B16A16 (R=depth, G=accum count)
    // so the count travels with the depth through reprojection without a third texture.
    auto ensure_pair = [&](TRef<RDGTexture> & rad, TRef<RDGTexture> & dep, const char * rad_name, const char * dep_name) {
        auto matches = [&](const TRef<RDGTexture> & t, PixelFormatType fmt) {
            return t && t->GetDesc().dimensions.width == half_w
                      && t->GetDesc().dimensions.height == half_h
                      && t->GetDesc().format == fmt;
        };
        if (matches(rad, PixelFormatType::kR16G16B16A16_FLOAT) &&
            matches(dep, PixelFormatType::kR16G16B16A16_FLOAT)) return;
        rad = RDGTexture::Create2D(
            half_w, half_h, PixelFormatType::kR16G16B16A16_FLOAT,
            RHITextureUsageFlagBits::kShaderResource | RHITextureUsageFlagBits::kUnorderedAccess | RHITextureUsageFlagBits::kTransfer);
        rad->SetName(rad_name);
        rad->SetExport();
        dep = RDGTexture::Create2D(
            half_w, half_h, PixelFormatType::kR16G16B16A16_FLOAT,
            RHITextureUsageFlagBits::kShaderResource | RHITextureUsageFlagBits::kUnorderedAccess | RHITextureUsageFlagBits::kTransfer);
        dep->SetName(dep_name);
        dep->SetExport();
    };
    ensure_pair(cloud.history_radiance_,       cloud.history_depth_,       "CloudHistoryRadianceA", "CloudHistoryDepthA");
    ensure_pair(cloud.history_radiance_write_, cloud.history_depth_write_, "CloudHistoryRadianceB", "CloudHistoryDepthB");
    cloud.history_w_ = half_w;
    cloud.history_h_ = half_h;

    // Ping-pong swap: this frame we READ what was written last frame (now in the "read"
    // TRefs after the swap) and WRITE the other pair. After the swap the write targets are
    // distinct physical textures from the read sources, so the temporal shader samples the
    // read pair and storage-writes the write pair — each texture is purely read OR purely
    // write within the pass, avoiding any cross-thread reprojection read/write hazard.
    std::swap(cloud.history_radiance_, cloud.history_radiance_write_);
    std::swap(cloud.history_depth_,    cloud.history_depth_write_);

    auto & lib = RDGShaderLibrary::Get();
    auto shader = lib.GetShader<CloudTemporalShader>();
    auto params = builder.Allocate<CloudTemporalShader::ShaderParameters>();
    params->View = view->view_common_params_;
    auto ub = builder.Allocate<CloudUB>();
    FillCloudUB(*ub, view);
    ub->TemporalReset = reset ? 1u : 0u;
    params->Cloud = ub;
    // Sampled reads (the noisy march output).
    params->CurrentRadiance = view->cloud_lighting_->radiance.Raw();
    params->CurrentDepth    = view->cloud_lighting_->depth.Raw();
    params->HistoryRadiance = cloud.history_radiance_.Raw();
    params->HistoryDepth    = cloud.history_depth_.Raw();
    params->LinearEdgeSampler = RHI::Get().GetGlobalSamplers().linear_edge;
    // Storage write target (the write pair — distinct from the read pair). On reset the
    // shader writes the current frame verbatim, seeding next frame's history.
    params->OutputRadiance = cloud.history_radiance_write_.Raw();
    params->OutputDepth    = cloud.history_depth_write_.Raw();
    constexpr uint32_t kTileSize = 8;
    auto groups_x = DivideAndRoundUp(half_w, kTileSize);
    auto groups_y = DivideAndRoundUp(half_h, kTileSize);
    Helpers::AddComputePass(builder, shader, params, groups_x, groups_y, 1, RDGPassFlagBits::kNeverCull);

    // The upscale pass reads this frame's denoised result from the write pair.
    view->cloud_lighting_->use_denoised = true;

    // Consume the one-shot reset CVar. temporal_valid_ becomes true now that the write
    // pair holds a real denoised frame (next frame it will be the read pair after the swap).
    if (reset && CVar_CloudTemporalReset.Get()) {
        CVar_CloudTemporalReset.Set(false);
    }
    cloud.temporal_valid_ = true;
}

void Renderer::Render_CloudUpscale(RendererView *view, RenderGraphBuilder &builder) {
    if (!view->cloud_lighting_) return;

    // Always run the upscale pass so composition receives a full-resolution texture. When
    // temporal ran, read the denoised result from the history write pair; otherwise read
    // the raw march output.
    auto & cloud = view->persistent_data_->cloud_;
    RDGTexture * half_radiance = view->cloud_lighting_->use_denoised
        ? cloud.history_radiance_write_.Raw() : view->cloud_lighting_->radiance.Raw();
    RDGTexture * half_depth = view->cloud_lighting_->use_denoised
        ? cloud.history_depth_write_.Raw() : view->cloud_lighting_->depth.Raw();

    auto & lib = RDGShaderLibrary::Get();
    auto shader = lib.GetShader<CloudUpscaleShader>();
    auto params = builder.Allocate<CloudUpscaleShader::ShaderParameters>();
    params->View = view->view_common_params_;
    auto ub = builder.Allocate<CloudUB>();
    FillCloudUB(*ub, view);
    params->Cloud = ub;
    params->HalfRadiance = half_radiance;
    params->HalfDepth = half_depth;
    params->G_Depth = view->g_buffer_->G_depth_.Raw();
    params->LinearEdgeSampler = RHI::Get().GetGlobalSamplers().linear_edge;
    params->FullRadiance = view->cloud_lighting_->radiance_full.Raw();
    constexpr uint32_t kTileSize = 8;
    auto groups_x = DivideAndRoundUp(view->film_width_, kTileSize);
    auto groups_y = DivideAndRoundUp(view->film_height_, kTileSize);
    Helpers::AddComputePass(builder, shader, params, groups_x, groups_y, 1, RDGPassFlagBits::kNeverCull);
}

MI_NAMESPACE_END
