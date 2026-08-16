/*
 * Created: 2026/8/5
 * Author:  hineven
 * See LICENSE for licensing.
 */
#include "r_cloud.h"

#include <cmath>
#include <cstring>
#include <fstream>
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
CVar<float> CVar_CloudDensityTileSize("r.cloud.density.tile_size", "Horizontal Worley cell size (m): one shape feature spans this extent. Nubis cumulus recipe: 2000m = cumulus-scale discrete clouds; tile period = tile_size * frequency = 16km", 2000.0f);
CVar<float> CVar_CloudDensityFrequency("r.cloud.density.frequency", "Shape feature cells per texture period (x / z, clamped [4, 32]); controls the tiling period (tile_size * frequency), not the feature size", 8.0f);
CVar<float> CVar_CloudDensityTileSizeY("r.cloud.density.tile_size_y", "Vertical noise feature scale (m); v8 anisotropic: cells_y *= 0.67 for vertical cumulus tower stretch", 4800.0f);
CVar<int> CVar_CloudDensitySeed("r.cloud.density.seed", "Noise seed. Changing this triggers a re-bake of the 128^3 density texture next frame.", 0);
CVar<int> CVar_CloudDensityOctaves("r.cloud.density.octaves", "Worley octaves combined at march time (1..3); applies live, no re-bake", 3);
CVar<float> CVar_CloudDensityScale("r.cloud.density.scale", "Global density multiplier. Rebalanced 0.9 -> 1.15 with the preintegrated CloudLightingLUT lighting (the old BeerPowder+ms_octave hand terms had a different energy balance; 0.9 under the LUT rendered thin milky bodies).", 1.15f);
CVar<float> CVar_CloudDensityHeightFloor("r.cloud.density.height_floor", "Cloud layer base height (m)", 1000.0f);
CVar<float> CVar_CloudDensityHeightCeil("r.cloud.density.height_ceil", "Cloud layer top height (m)", 3000.0f);
CVar<float> CVar_CloudDensityCoverage("r.cloud.density.coverage", "Coverage amount [0,1]: baked into the coverage map via cov_bias (re-bakes on change, like coverage.seed — one-frame delay, no march-time cost). ~0.30 = neutral scattered cumulus; 0.5 = many clouds; 0.65+ saturates to a connected deck. Default 0.42 (rebalanced with the LUT lighting for solid cumulus bodies).", 0.42f);
CVar<bool> CVar_CloudCoverageMap("r.cloud.coverage.enable_map", "Use the low-frequency coverage field (2km Worley patches + 8km Perlin drift) with threshold remap", true);
CVar<float> CVar_CloudCoverageMapScale("r.cloud.coverage.map_scale", "Coverage patch (Worley cell) scale (m)", 2000.0f);
CVar<float> CVar_CloudCoverageDriftScale("r.cloud.coverage.drift_scale", "Coverage drift (Perlin density modulation) scale (m)", 8000.0f);
CVar<int> CVar_CloudCoverageSeed("r.cloud.coverage.seed", "Coverage field noise seed (march-time procedural field; the drift seed derives as seed + 31; default 7 reproduces the validated look)", 7);
CVar<int> CVar_CloudMarchSteps("r.cloud.march.steps", "Max ray march steps. The march now uses a view-stable ADAPTIVE step (step_dt = kMinStep + t*growth, clamped to kMaxStep, see Cloud.hlsl), so a step here is NOT a fixed world distance. Rough budget: ~32 (performance), ~42 (high quality, default; 44 measured 6.19 ms wall-clock on the cloud-filling view), ~64 (ultra). Empty-space skipping + temporal accumulation fill in below the Nyquist rate, so fewer steps than the worst-case horizon path is fine. The loop exits early at t_far / transmittance cutoff regardless.", 42);
CVar<float> CVar_CloudMarchExtinction("r.cloud.march.extinction", "Extinction coefficient per unit density (1/m); lower lets light penetrate deeper into cloud bodies (less pancake / flat look). 0.020: with the preintegrated LUT lighting, 0.012 left clouds translucent and flat (weak top-lit / base-shadow separation)", 0.020f);
CVar<float> CVar_CloudMarchPowder("r.cloud.march.powder", "Powder effect strength (0 = off)", 0.0f);
CVar<bool> CVar_CloudDetailEnable("r.cloud.detail.enable", "Enable detail erosion (wispy base / billowy top, core protected)", true);
CVar<float> CVar_CloudDetailTileSize("r.cloud.detail.tile_size", "Detail erosion feature scale (m); v8 larger scale for broader billowy erosion on cumulus surfaces", 400.0f);
CVar<float> CVar_CloudDetailErosion("r.cloud.detail.erosion", "Detail erosion amount; 0.25 with the Perlin-Worley base gives natural fluffy edges without shrinking the body", 0.25f);
CVar<bool> CVar_CloudDensityCumulusProfile("r.cloud.density.use_cumulus_profile", "Prototype cumulus recipe: asymmetric flat-base profile, per-cloud tops, prototype erosion ordering", true);
CVar<bool> CVar_CloudDensityPerCloudTop("r.cloud.density.per_cloud_top", "Derive the cloud top height per coverage patch (cell hash)", true);
CVar<bool> CVar_CloudDensityPWShape("r.cloud.density.use_pw_shape", "Perlin-Worley shape channel (GPU Pro 7 style, needs re-bake of the A channel)", true);
CVar<int> CVar_CloudDebugMode("r.cloud.debug.mode", "Debug output mode (0 normal, 1 density, 2 transmittance, 3 density slice)", 0);
CVar<float> CVar_CloudDebugSliceHeight("r.cloud.debug.slice_height", "Density slice debug height (m)", 1800.0f);
// Lighting / temporal pipeline CVars.
CVar<int> CVar_CloudRenderScale("r.cloud.render.scale", "Render downsample factor (1 = full res, 2 = half res, 4 = quarter res)", 2);
CVar<float> CVar_CloudMarchPhaseG("r.cloud.march.phase_g", "Henyey-Greenstein phase function anisotropy g (-1 back, 0 isotropic, +1 forward). 0.6 matches HZD; the shader uses a dual-lobe max(HG(g), 0.7*HG(0.89)) for the silver lining.", 0.6f);
CVar<float> CVar_CloudMarchAmbient("r.cloud.march.ambient", "Ambient/sky scattering term added inside the cloud to avoid pitch-black cores [0,1]. 0.15: the LUT keeps more energy in shadow columns than the old hand terms, so the ambient fill backs off to preserve base shadows.", 0.15f);
CVar<bool> CVar_CloudTemporalEnable("r.cloud.temporal.enable", "Enable temporal accumulation (depth reprojection denoiser) at half resolution", true);
CVar<float> CVar_CloudTemporalAlpha("r.cloud.temporal.alpha", "Floor on the per-frame current-frame blend weight for temporal accumulation. The actual current weight is max(this, 1/(count+1)) so the history grows toward (1 - this) as a pixel accumulates. Lower = stronger denoising but more lag. 0.02 under SPARSE sampling: a pixel only takes a fresh (jittered) sample every 16 frames, the other 15 are pure history carry, so a 2% floor converges ~2.5x faster in wall-clock frames than 0.008 while measured temporal std stays ~10x below the dense-mode baseline. 0.02: with the sparse-divergence bugs fixed (inactive-carry ratchet + asymmetric fast-rejection), the steady-state noise floor scales with this floor — 0.035 left visible frozen grain, 0.02 halves it at the cost of ~2x slower settling after resets/motion.", 0.02f);
CVar<float> CVar_CloudTemporalForceBlend("r.cloud.temporal.force_blend", "DEBUG: override the temporal history blend weight (-1 = off, 0..1 = force this value regardless of dynamic/confidence terms). Use to test convergence: set high (e.g. 0.97) and check if noise converges.", -1.0f);
CVar<bool> CVar_CloudTemporalReset("r.cloud.temporal.reset", "Trigger a temporal history reset next frame (one-shot)", false);
// Camera-motion ghost kill: while the camera translates/rotates, arm a short DENSE
// refresh (every pixel takes a fresh sample; the clip against the fully-populated current
// neighborhood rejects stale history within ~1 frame). Without it the sparse carry blends
// 16-frame-old reprojected content through a 96.5% history weight — ghosts decay over
// hundreds of frames (user-reported severe motion ghosting). 0 disables.
// (removed r.cloud.temporal.motion_warmup: rotation-triggered dense refresh + history-weight
//  clamp — replaced by the unified count-driven pipeline; see Render_CloudTemporal)
// Self-shadowing / multi-scatter light CVars.
CVar<int> CVar_CloudLightSteps("r.cloud.light.steps", "Number of samples along the light direction for per-sample self-shadowing (0 = cheap vertical approximation). 6 steps = ~11% shading error vs a fine 24x64m reference (slightly over-bright shadows); 7-8 narrow it but cost 0.4-0.9 ms/frame — over the 6 ms budget on the cloud-filling view.", 6);
CVar<float> CVar_CloudLightStepSize("r.cloud.light.step_size", "Light-march step length (m); the light march covers steps * step_size meters toward the sun", 250.0f);
CVar<float> CVar_CloudMultiScatter("r.cloud.light.multi_scatter", "Multi-scatter octave energy ATTENUATION per scattering order (0..1, was 'overall strength' before the preintegrated LUT). 0.5 = each higher-order bounce carries half the energy; drives the CloudLightingLUT bake (re-bakes on change).", 0.5f);
CVar<float> CVar_CloudPowderFactor("r.cloud.march.powder_factor", "DEAD (kept only to preserve the CloudUB layout): the Beer-Powder term was subsumed by the preintegrated CloudLightingLUT (B1). The UB field is always 0 and read by no shader. Setting this cvar has NO effect.", 0.0f);
CVar<float> CVar_CloudLightIntensity("r.cloud.light.intensity", "Global multiplier on the sun in-scatter term; calibrates overall cloud brightness against the renderer's tonemapper (the physically-normalized HG phase + TOA irradiance render clouds far too dark by default)", 8.0f);
// Cone / mip sampling.
CVar<float> CVar_CloudConeMipScale("r.cloud.march.cone_mip_scale", "Cone/mip density sampling scale (0 = off / point sampling). The density mip is log2(step / geometric_mean_texel) * this, capped at cone_mip_max. Averages the density over the march step cell to reduce per-frame jitter variance at the cost of blur. The density field is anisotropic (horizontal texel ~250m, vertical ~15.6m); the geometric-mean reference (~62m) partially addresses vertical jitter (the dominant noise source) without destroying cloud features (8000m). 0.6-1.0 is a good range; measure with inter-frame L1.", 0.0f);
CVar<float> CVar_CloudConeMipMax("r.cloud.march.cone_mip_max", "Maximum density mip level for cone sampling (caps blur). The 128^3 texture has 7 mips; 3-4 keeps cloud structure readable.", 3.0f);
// Sparse sampling / wind advection (Nubis 1/16 temporal reconstruction).
// DEFAULT = 16 (sparse on). Halves the march cost (7.1 vs 14.2 ms measured) and suppresses
// temporal jitter. The original reconstruction (active pixels blend WITHOUT a neighborhood
// clip — the current-frame 3x3 is 15/16 sky-sentinels) accumulated stable per-4x4-block
// offsets that read as 8px blocky staircase edges after deep accumulation. FIXED: active
// pixels now clip against the HISTORY neighborhood (fully populated, no sentinels) with a
// loosened alpha k (2..4 vs dense 1..3 — the carried history is spatially smooth so its
// local sigma is small; dense k fattened clouds via edge diffusion). Verified: no periodic
// sawtooth, edge smoothness ~8/10 (zoomed Doubao), sky coverage matches dense (0.56 vs 0.55).
CVar<int> CVar_CloudSparsePattern("r.cloud.sparse.pattern", "Sparse sampling: 16 = 1/16 stochastic (default; one pixel per 4x4 block per frame, history-neighborhood-clipped reconstruction), 0 = dense (2x march cost, marginally smoother edges).", 16);
CVar<int> CVar_CloudWarmupFrames("r.cloud.warmup.frames", "Number of DENSE march frames after a temporal reset before switching back to sparse sampling. Sparse only samples each pixel every 16 frames, so without a dense warm-up a reset takes ~250 frames to converge; ~28 dense frames reaches a ~3.5% residual (one fresh sample per pixel per frame), after which sparse steady-state maintains it. 40: post-reset stipple settles visibly sooner than 28 with the raised extinction (denser gradients converge slower per sample).", 40);
CVar<float> CVar_CloudWindVelX("r.cloud.wind.velocity_x", "Cloud advection wind velocity X (m/s). History reprojection offsets by this to keep long history aligned with drifting clouds (anti-ghost). 0 = static.", 0.0f);
CVar<float> CVar_CloudWindVelY("r.cloud.wind.velocity_y", "Cloud advection wind velocity Y (m/s, usually 0 for horizontal cumulus advection).", 0.0f);
CVar<float> CVar_CloudWindVelZ("r.cloud.wind.velocity_z", "Cloud advection wind velocity Z (m/s).", 0.0f);
// Authored weather map: RAW RGBA8 file, kCloudCoverageMapRes^2 texels, R = coverage
// [0,1]. When non-empty, its content REPLACES the procedural coverage bake (uploaded
// once on change through the staging path — see Render_UpdateCloudDensity). This is the
// hand-painted weather-map channel from the Nubis talks: authored cloud distribution
// (clusters, clear lanes, per-region density) that procedural noise fields cannot
// express. Generate with tmp/make_weather_map.py (writes the .raw next to a .png preview).
CVar<std::string> CVar_CloudCoverageMapFile("r.cloud.coverage.map_file", "RAW RGBA8 1024x1024 weather map file (R=coverage 0-1, G=cloud type 0-1). Replaces the procedural coverage bake when set. Upload fires once per change.", "");
// Authored 3D shape texture: RAW RGBA8, kCloudDensityRes^3, RGBA = the same channel layout
// the procedural bake produces (RGB center-high billow octaves, A Perlin-Worley-like base).
// Replaces the GPU Worley bake; the mip chain is regenerated after upload. Generate with
// tmp/make_shape_texture.py (varied-size soft puff primitives — reads as cotton clusters,
// not the uniform isotropic Worley grain the procedural bake produces).
CVar<std::string> CVar_CloudShapeFile("r.cloud.density.shape_file", "RAW RGBA8 256x256x256 shape texture file. Replaces the procedural density bake when set; mips regenerate after upload.", "");
// Authored detail texture: RAW RGBA8, kCloudDetailRes^3. Channel layout matches the bake:
// RG = 2 erosion octaves, BA = curl (finite-difference of a potential — must be reproduced
// by the offline generator, see tmp/make_detail_texture.py).
CVar<std::string> CVar_CloudDetailFile("r.cloud.detail.file", "RAW RGBA8 64x64x64 detail texture file (RG erosion octaves, BA curl). Replaces the procedural detail bake when set; mips regenerate after upload.", "");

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
    float  ConeMipScale;         // cone/mip density sampling scale (0 = off)
    float  ConeMipMax;           // max density mip level for cone sampling
    // --- sparse sampling / wind advection (Nubis 1/16 temporal reconstruction) ---
    glm::vec3 WindVelocityWorld; // global cloud advection velocity (m/s); 0 = static clouds
    float     WindDeltaTime;     // frame delta time (s) for reprojection / advection
    uint      SparsePattern;     // 0 = dense (every pixel every frame), 16 = 1/16 stochastic
    float     CoverageExtent;    // world extent (m) tiled by the baked coverage map
    uint      CoverageRes;       // baked coverage map resolution (per axis)
    uint      _pad2;
};
// Guard the UB layout: 14 x 16B registers = 224 bytes, matching the shader-side cbuffer.
static_assert(sizeof(CloudUB) == 224, "CloudUB must match the CloudParameters cbuffer layout");

// Density field resolution (must match the texture created in
// RendererViewPersistentData::Init and the shader's period assumptions).

// Detail field resolution (must match the texture created in
// RendererViewPersistentData::Init).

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

// 3D mip chain generation: 2x2x2 box filter from level i-1 into level i. The kernel is
// generic over the bound views (the pass binds the SAME texture twice — read UAV at mip
// i-1, write UAV at mip i, the same in-place downsample pattern the GI tile-header
// pyramid uses; see Render_UpdateCloudDensity for the per-level dispatch loop).
class CloudTextureMipGenShader : public RDGShader {
public:
    DECLARE_SHADER()
    BEGIN_SHADER_PARAMETERS(Parameters)
        SHADER_RESOURCE_PARAMETER(RWTexture3D, SourceMip)
        SHADER_RESOURCE_PARAMETER(RWTexture3D, DestMip)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Parameters)
};

IMPLEMENT_RDG_COMPUTE_SHADER(CloudTextureMipGenShader, "mi/renderer/shaders/Cloud.hlsl", "BakeCloudTextureMips")

class CloudLightingLUTBakeShader : public RDGShader {
public:
    DECLARE_SHADER()
    BEGIN_SHADER_PARAMETERS(Parameters)
        SHADER_UNIFORM_BUFFER(CloudUB, Cloud)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, CloudLightingLUTOutput)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Parameters)
};

IMPLEMENT_RDG_COMPUTE_SHADER(CloudLightingLUTBakeShader, "mi/renderer/shaders/Cloud.hlsl", "BakeCloudLightingLUT")

class CloudCoverageBakeShader : public RDGShader {
public:
    DECLARE_SHADER()
    BEGIN_SHADER_PARAMETERS(Parameters)
        SHADER_UNIFORM_BUFFER(CloudUB, Cloud)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, CloudCoverageOutput)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Parameters)
};

IMPLEMENT_RDG_COMPUTE_SHADER(CloudCoverageBakeShader, "mi/renderer/shaders/Cloud.hlsl", "BakeCloudCoverage")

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
        SHADER_RESOURCE_PARAMETER(Texture2D, HistoryDepthCount)  // prev-frame depth+count (per-pixel warm-up)
        SHADER_RESOURCE_PARAMETER(TextureCube, EnvironmentMap)    // dynamic sky cube: sky-dome ambient
        SHADER_RESOURCE_PARAMETER(Texture2D, CloudLightingLUT)     // preintegrated sun energy E(cos, tau)
        SHADER_RESOURCE_PARAMETER(SamplerState, LinearWrapSampler)
        SHADER_RESOURCE_PARAMETER(SamplerState, PointEdgeSampler)
        SHADER_RESOURCE_PARAMETER(SamplerState, LinearEdgeSampler)   // CloudLightingLUT tap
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
        SHADER_RESOURCE_PARAMETER(RWTexture2D, FullDepth)      // full-res cloud depth (aerial perspective in composition)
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
    depth_full = builder.CreateTexture2D(
        view->film_width_, view->film_height_, PixelFormatType::kR32_FLOAT
    );
    depth_full->SetName("CloudDepthFull");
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
    // Atmosphere-coupled sun irradiance: attenuate the TOA spectrum by the clear-sky
    // transmittance along the sun ray AT THE CLOUD LAYER'S MID ALTITUDE (matching the
    // direct-light path, which uses the ground-level variant — see r_directional_light.h).
    // Without this, clouds stayed at full TOA brightness at every sun elevation while the
    // sky and terrain dimmed/reddened — an inconsistent, pasted-on look compensated only
    // by the r.cloud.light.intensity global multiplier.
    const float cloud_alt = 0.5f * (CVar_CloudDensityHeightFloor.Get() + CVar_CloudDensityHeightCeil.Get());
    cloud.SunIrradiance = kSolarIrradianceTOA * ComputeAtmosphereSunTransmittance(to_sun, cloud_alt)
                        * sun_color * sun_intensity;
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
    // PowderFactor: FULLY DEAD field (Beer-Powder subsumed by the lighting LUT; the
    // temporal warm-up flag borrow was removed with the rotation-triggered clamp).
    // Always 0, never read by any shader. HISTORY: when it was still filled from the
    // cvar (default 2.0 > the shader's 0.5 threshold) it kept a history-weight cap
    // permanently engaged — a 19x temporal-noise floor that never converged.
    cloud.PowderFactor = 0.0f;
    cloud.LightIntensity = CVar_CloudLightIntensity.Get();
    cloud.TemporalForceBlend = CVar_CloudTemporalForceBlend.Get();
    cloud.ConeMipScale = CVar_CloudConeMipScale.Get();
    cloud.ConeMipMax = CVar_CloudConeMipMax.Get();
    // Sparse sampling / wind advection (Nubis 1/16 temporal).
    cloud.SparsePattern = (uint32_t)std::max(0, CVar_CloudSparsePattern.Get());
    cloud.WindVelocityWorld = glm::vec3(CVar_CloudWindVelX.Get(),
                                        CVar_CloudWindVelY.Get(),
                                        CVar_CloudWindVelZ.Get());
    // TODO: pull real frame delta time from the view (HZD uses actual dt for advection).
    // 1/60 placeholder — wind velocity is calibrated for 60 fps; inactive-pixel history
    // reprojection offsets by WindVelocityWorld * WindDeltaTime to stay aligned with drift.
    cloud.WindDeltaTime = 1.0f / 60.0f;
    cloud.CoverageExtent = kCloudCoverageMapExtent;
    cloud.CoverageRes = kCloudCoverageMapRes;
    cloud._pad2 = 0u;
}

static void GenerateCloudTextureMips (RenderGraphBuilder &builder, RDGTexture *density, RDGTexture *detail);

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

    // Lighting LUT (B1): baked once, and re-baked when the octave parameters change
    // (PhaseG drives the per-octave eccentricity progression; MultiScatter is the octave
    // energy attenuation). The sum itself is parameter-free otherwise (E(cos, tau)).
    if (!cloud.lighting_lut_valid_ || CVar_CloudMarchPhaseG.IsDirty() || CVar_CloudMultiScatter.IsDirty()) {
        CVar_CloudMarchPhaseG.ClearDirty();
        CVar_CloudMultiScatter.ClearDirty();
        cloud.lighting_lut_valid_ = true;
        cloud.need_lighting_lut_bake_ = true;
    }
    if (cloud.need_lighting_lut_bake_) {
        auto lut_shader = RDGShaderLibrary::Get().GetShader<CloudLightingLUTBakeShader>();
        auto lut_params = builder.Allocate<CloudLightingLUTBakeShader::ShaderParameters>();
        auto lut_ub = builder.Allocate<CloudUB>();
        FillCloudUB(*lut_ub, view);
        lut_params->Cloud = lut_ub;
        lut_params->CloudLightingLUTOutput = cloud.lighting_lut_.Raw();
        Helpers::AddComputePass(builder, lut_shader, lut_params,
            64 / 8, 64 / 8, 1, RDGPassFlagBits::kNeverCull);
        cloud.need_lighting_lut_bake_ = false;
    }

    // Coverage map: baked on the GPU by BakeCloudCoverage (R = coverage; one texture fetch
    // replaces the old per-sample procedural Worley+Perlin evaluation in the march). Re-baked
    // on the first frame, whenever the coverage seed changes, OR whenever the coverage AMOUNT
    // (r.cloud.density.coverage) changes — the amount is baked in via cov_bias in
    // EvaluateCoverageField, so it only takes effect on a re-bake. Treating it like the seed
    // (dirty-check -> re-bake) makes it live-ish (one-frame delay) WITHOUT a per-pixel
    // march-time remap (which was a performance regression).
    if (CVar_CloudCoverageSeed.IsDirty() || CVar_CloudDensityCoverage.IsDirty()) {
        CVar_CloudCoverageSeed.ClearDirty();
        CVar_CloudDensityCoverage.ClearDirty();
        cloud.need_coverage_update_ = true;
    }

    // Authored weather map upload (CPU texture upload path): when map_file is set/changed,
    // read the RAW RGBA8 file and upload it over the coverage texture through the staging
    // path (Helpers::Upload_Async handles the staging buffer + transfer barriers; the
    // immediate-queue upload completes before this frame's graph executes, same pattern as
    // the GigaVoxel header uploads). The authored map REPLACES the procedural bake until
    // the cvar is cleared — procedural re-bakes are suppressed so they cannot overwrite it.
    if (CVar_CloudCoverageMapFile.IsDirty()) {
        CVar_CloudCoverageMapFile.ClearDirty();
        auto path = CVar_CloudCoverageMapFile.Get();
        cloud.coverage_map_active_ = false;
        if (!path.empty()) {
            std::ifstream file(path, std::ios::binary);
            std::vector<uint8_t> data((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
            constexpr size_t kExpectedSize = size_t(kCloudCoverageMapRes) * kCloudCoverageMapRes * 4;
            RHITexture * coverage_texture = cloud.coverage_->GetRHI();
            if (data.size() == kExpectedSize && coverage_texture) {
                Helpers::Upload_Async(RHI::Get().GetGraphicsCommandQueue(), coverage_texture,
                    data.data(), data.size(), RHITextureLayoutType::kGeneral, RHIGPUAccessFlagBits::kShaderRW);
                cloud.coverage_map_active_ = true;
                MI_LOG(MIInfraLogType::kInfo, "Cloud coverage map uploaded from {}", path);
            } else {
                MI_LOG(MIInfraLogType::kWarning, "Cloud coverage map file rejected (size {}, expected {}): {}",
                    data.size(), kExpectedSize, path);
            }
        }
    }
    if (cloud.coverage_map_active_) {
        // Authored map owns the texture; suppress the procedural bake for this frame.
        cloud.need_coverage_update_ = false;
    }

    // Authored detail texture upload: same staging path over the detail texture mip 0.
    if (CVar_CloudDetailFile.IsDirty()) {
        auto path = CVar_CloudDetailFile.Get();
        cloud.detail_file_active_ = false;
        cloud.need_shape_mips_ = false;
        if (!path.empty()) {
            std::ifstream file(path, std::ios::binary);
            std::vector<uint8_t> data((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
            constexpr size_t kExpectedDetailSize = size_t(kCloudDetailRes) * kCloudDetailRes * kCloudDetailRes * 4;
            RHITexture * detail_texture = cloud.detail_->GetRHI();
            if (data.size() == kExpectedDetailSize && detail_texture) {
                Helpers::Upload_Async(RHI::Get().GetGraphicsCommandQueue(), detail_texture,
                    data.data(), data.size(), RHITextureLayoutType::kGeneral, RHIGPUAccessFlagBits::kShaderRW);
                cloud.detail_file_active_ = true;
                cloud.need_shape_mips_ = true;
                CVar_CloudDetailFile.ClearDirty();
                MI_LOG(MIInfraLogType::kInfo, "Cloud detail texture uploaded from {} ({} bytes)", path, data.size());
            } else if (!detail_texture && data.size() == kExpectedDetailSize) {
                // RHI texture not yet allocated this early in startup: keep the cvar dirty
                // so the upload retries next frame (this exact transient rejected both
                // asset uploads after a restart and silently fell back to procedural).
                MI_LOG(MIInfraLogType::kInfo, "Cloud detail texture not yet allocated, retrying next frame");
            } else {
                CVar_CloudDetailFile.ClearDirty();
                MI_LOG(MIInfraLogType::kWarning, "Cloud detail file rejected (size {}, expected {}): {}",
                    data.size(), kExpectedDetailSize, path);
            }
        }
    }

    // Authored 3D shape texture upload: same staging path, over the density texture mip 0.
    // The mip chain must be REGENERATED after the upload (the march cone-LODs read it), so
    // set need_shape_mips_ — the mipgen loop below runs for (need_bake_ || need_shape_mips_)
    // while the procedural bake itself is skipped while a shape file is active.
    if (CVar_CloudShapeFile.IsDirty()) {
        auto path = CVar_CloudShapeFile.Get();
        cloud.shape_file_active_ = false;
        cloud.need_shape_mips_ = false;
        if (!path.empty()) {
            std::ifstream file(path, std::ios::binary);
            std::vector<uint8_t> data((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
            constexpr size_t kExpectedShapeSize = size_t(kCloudDensityRes) * kCloudDensityRes * kCloudDensityRes * 4;
            RHITexture * density_texture = cloud.density_->GetRHI();
            if (data.size() == kExpectedShapeSize && density_texture) {
                Helpers::Upload_Async(RHI::Get().GetGraphicsCommandQueue(), density_texture,
                    data.data(), data.size(), RHITextureLayoutType::kGeneral, RHIGPUAccessFlagBits::kShaderRW);
                cloud.shape_file_active_ = true;
                cloud.need_shape_mips_ = true;
                CVar_CloudShapeFile.ClearDirty();
                MI_LOG(MIInfraLogType::kInfo, "Cloud shape texture uploaded from {} ({} bytes)", path, data.size());
            } else if (!density_texture && data.size() == kExpectedShapeSize) {
                MI_LOG(MIInfraLogType::kInfo, "Cloud shape texture not yet allocated, retrying next frame");
            } else {
                CVar_CloudShapeFile.ClearDirty();
                MI_LOG(MIInfraLogType::kWarning, "Cloud shape file rejected (size {}, expected {}): {}",
                    data.size(), kExpectedShapeSize, path);
            }
        }
    }

    auto & lib = RDGShaderLibrary::Get();

    if (cloud.need_coverage_update_) {
        auto cov_shader = lib.GetShader<CloudCoverageBakeShader>();
        auto cov_params = builder.Allocate<CloudCoverageBakeShader::ShaderParameters>();
        auto cov_ub = builder.Allocate<CloudUB>();
        FillCloudUB(*cov_ub, view);
        cov_params->Cloud = cov_ub;
        cov_params->CloudCoverageOutput = cloud.coverage_.Raw();
        Helpers::AddComputePass(builder, cov_shader, cov_params,
            kCloudCoverageMapRes / 8, kCloudCoverageMapRes / 8, 1,
            RDGPassFlagBits::kNeverCull);
        cloud.need_coverage_update_ = false;
    }

    if (!cloud.need_bake_ && !cloud.need_shape_mips_) return;
    bool run_procedural_bake = cloud.need_bake_ && !cloud.shape_file_active_;
    cloud.need_bake_ = false;
    cloud.need_shape_mips_ = false;
    if (!run_procedural_bake) {
        // Authored shape file owns mip 0 — jump straight to the mip chain regeneration.
        GenerateCloudTextureMips(builder, cloud.density_.Raw(), cloud.detail_.Raw());
        return;
    }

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
    // together with the shape field whenever the snapshot fires — UNLESS an authored
    // detail file owns the texture (r.cloud.detail.file).
    if (!cloud.detail_file_active_) {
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

    GenerateCloudTextureMips(builder, cloud.density_.Raw(), cloud.detail_.Raw());
}

// Regenerate the 3D mip chains. One dispatch per level: the read UAV binds level i-1 and
// the write UAV binds level i (per-mip binding is supported end-to-end by RDG/RHI:
// RDGShaderTextureParameter::mip_level) — the in-place downsample pattern from the GI
// tile-header pyramid. Runs after every procedural bake AND after an authored shape
// texture upload (the march cone-LODs read the mips).
static void GenerateCloudTextureMips (RenderGraphBuilder &builder, RDGTexture *density, RDGTexture *detail) {
    auto & lib = RDGShaderLibrary::Get();
    auto mip_shader = lib.GetShader<CloudTextureMipGenShader>();
    if (!mip_shader) return;
    for (uint32_t mip = 1; mip < kCloudDensityMips; mip++) {
        uint32_t src = kCloudDensityRes >> (mip - 1);
        auto p = builder.Allocate<CloudTextureMipGenShader::ShaderParameters>();
        p->SourceMip = density;
        p->SourceMip.mip_level = mip - 1;
        p->DestMip = density;
        p->DestMip.mip_level = mip;
        Helpers::AddComputePass(
            builder, mip_shader, p,
            DivideAndRoundUp(src, 4u), DivideAndRoundUp(src, 4u), DivideAndRoundUp(src, 4u),
            RDGPassFlagBits::kNeverCull
        );
    }
    for (uint32_t mip = 1; mip < kCloudDetailMips; mip++) {
        uint32_t src = kCloudDetailRes >> (mip - 1);
        auto p = builder.Allocate<CloudTextureMipGenShader::ShaderParameters>();
        p->SourceMip = detail;
        p->SourceMip.mip_level = mip - 1;
        p->DestMip = detail;
        p->DestMip.mip_level = mip;
        Helpers::AddComputePass(
            builder, mip_shader, p,
            DivideAndRoundUp(src, 4u), DivideAndRoundUp(src, 4u), DivideAndRoundUp(src, 4u),
            RDGPassFlagBits::kNeverCull
        );
    }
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
    // Dense warm-up: on the first valid frame (history not yet seeded), an explicit temporal
    // reset, or while the warm-up counter is running, march EVERY pixel so the temporal pass
    // seeds/blends history with real samples instead of the sparse sky sentinel. Seeding
    // sentinel would leave 15/16 pixels starting at "sky" and taking hundreds of frames
    // (0.02/16 convergence rate) to shed it — the static 4x4 weave. The warm-up counter
    // extends this over N dense frames (one sample per pixel per frame) so a reset converges
    // to a ~5% residual in ~15-20 frames instead of ~250; the count-based EMA ramp then
    // converges the remaining dense dither noise. Sparse reconstruction is only meaningful
    // once a valid history exists, so this also correctly forces dense when temporal
    // accumulation is disabled (temporal_valid_ never becomes true and the raw march is
    // consumed directly by the upscale).
    bool warming_up = CVar_CloudTemporalReset.Get() || !view->persistent_data_->cloud_.temporal_valid_
                   || view->persistent_data_->cloud_.warmup_frames_ > 0;
    if (warming_up) {
        ub->SparsePattern = 0u;
    }
    params->Cloud = ub;
    params->CloudDensity = view->persistent_data_->cloud_.density_.Raw();
    params->CloudDetail = view->persistent_data_->cloud_.detail_.Raw();
    params->CloudCoverageMap = view->persistent_data_->cloud_.coverage_.Raw();
    params->G_Depth = view->g_buffer_->G_depth_.Raw();
    // The per-pixel warm-up reads the accumulation count from the LATEST history depth. At
    // this point in the frame the temporal pass has NOT yet swapped the ping-pong pairs, so
    // the "write" TRef still holds last frame's output (the latest history). On the very first
    // frame it is null → RDG binds a black texture (count 0), but the global warm-up forces
    // dense anyway so the count is never read.
    params->HistoryDepthCount = view->persistent_data_->cloud_.history_depth_write_.Raw();
    // Dynamic sky cubemap (or scene env): the cloud ambient integrates the ACTUAL sky, so
    // cloud shadows follow the sky's real colors (sunset warms the undersides automatically)
    // instead of the old hand-tinted constant. See the ambient section in Cloud.hlsl.
    params->EnvironmentMap = GetSceneEnvironmentMap(view->scene_, view, builder);
    params->CloudLightingLUT = view->persistent_data_->cloud_.lighting_lut_.Raw();
    params->LinearWrapSampler = RHI::Get().GetGlobalSamplers().linear_wrap;
    params->LinearEdgeSampler = RHI::Get().GetGlobalSamplers().linear_edge;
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

    // NO camera-motion trigger: the temporal pipeline is count-driven end to end
    // (off-screen reseed -> count=2, per-pixel warm-up -> dense march + blend while
    // count<16, neighborhood clips for stale in-box values). A speed-thresholded
    // motion warm-up (dense refresh + history-weight clamp above ~0.57 deg/frame) was
    // tried and removed: it binary-armed a 40% fresh-sample blend across the whole
    // screen during fast rotation (a full-screen grain burst against the converged
    // baseline) while equivalent slow rotation never engaged it.

    // A reset is forced on the first valid frame, on explicit CVar request, or when the
    // history resolution no longer matches the half-res film.
    bool reset = CVar_CloudTemporalReset.Get() || !cloud.temporal_valid_
              || cloud.history_w_ != half_w || cloud.history_h_ != half_h
              || !cloud.history_radiance_ || !cloud.history_depth_
              || !cloud.history_radiance_write_ || !cloud.history_depth_write_;

    // On reset, arm the dense-march warm-up so the fresh history converges in ~15-20 frames
    // instead of the ~250 frames sparse sampling would need (see the march pass).
    if (reset) {
        cloud.warmup_frames_ = (uint32_t)std::max(0, CVar_CloudWarmupFrames.Get());
    }
    // The temporal pass must mirror the march's dense decision: during the warm-up the march
    // overrides SparsePattern=0 (all pixels marched), so the temporal pass must also treat
    // every pixel as active — otherwise it would "carry" history for 15/16 pixels even though
    // they were freshly marched, throwing away the warm-up samples.
    bool warming_up = reset || cloud.warmup_frames_ > 0;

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
    if (warming_up) {
        ub->SparsePattern = 0u;  // mirror the march's dense warm-up (see warming_up above):
        // during a reset warm-up every pixel marched densely, so the temporal pass must
        // BLEND those fresh samples instead of carrying history for 15/16 of them.
    }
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
    // Count down the dense warm-up after this frame's (dense) temporal blend has been issued.
    // On the reset frame reset==true so the counter is left at kWarmupFrames (it was just
    // armed); each subsequent warm-up frame decrements it once.
    if (!reset && cloud.warmup_frames_ > 0) {
        cloud.warmup_frames_--;
    }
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
    params->FullDepth = view->cloud_lighting_->depth_full.Raw();
    constexpr uint32_t kTileSize = 8;
    auto groups_x = DivideAndRoundUp(view->film_width_, kTileSize);
    auto groups_y = DivideAndRoundUp(view->film_height_, kTileSize);
    Helpers::AddComputePass(builder, shader, params, groups_x, groups_y, 1, RDGPassFlagBits::kNeverCull);
}

MI_NAMESPACE_END
