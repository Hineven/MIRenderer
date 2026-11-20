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

#include "r_sky.h"
#include "r_view_common.h"
#include "renderer/r_geometry_buffer.h"

MI_NAMESPACE_BEGIN

CVar<bool> CVar_EnableCloud("r.cloud.enable", "Enable procedural volumetric clouds.", false);
CVar<float> CVar_CloudDensityTileSize("r.cloud.density.tile_size", "Horizontal size of one cloud shape feature in meters.", 2000.0f);
CVar<float> CVar_CloudDensityFrequency("r.cloud.density.frequency", "Number of shape cells per texture period in the horizontal plane.", 6.0f);
CVar<int> CVar_CloudDensitySeed("r.cloud.density.seed", "Seed for the procedural density texture.", 0);
CVar<float> CVar_CloudDensityScale("r.cloud.density.scale", "Multiplier applied to cloud density.", 1.15f);
CVar<float> CVar_CloudDensityHeightFloor("r.cloud.density.height_floor", "Cloud layer base height in meters.", 1000.0f);
CVar<float> CVar_CloudDensityHeightCeil("r.cloud.density.height_ceil", "Cloud layer top height in meters.", 3000.0f);
CVar<float> CVar_CloudDensityCoverage("r.cloud.density.coverage", "Cloud coverage amount.", 0.34f);
CVar<bool> CVar_CloudCoverageMap("r.cloud.coverage.enable_map", "Enable the low-frequency coverage field.", true);
CVar<float> CVar_CloudCoverageMapScale("r.cloud.coverage.map_scale", "World size of coverage patches in meters.", 2000.0f);
CVar<float> CVar_CloudCoverageDriftScale("r.cloud.coverage.drift_scale", "World scale of coverage drift in meters.", 8000.0f);
CVar<int> CVar_CloudCoverageSeed("r.cloud.coverage.seed", "Seed for the procedural coverage field.", 7);
CVar<float> CVar_CloudCoverageBias("r.cloud.coverage.bias", "Offset applied to the coverage envelope.", 0.0f);
CVar<int> CVar_CloudMarchSteps("r.cloud.march.steps", "Maximum number of view-ray samples per cloud layer.", 96);
CVar<float> CVar_CloudMarchExtinction("r.cloud.march.extinction", "Extinction coefficient per unit cloud density.", 0.020f);
CVar<float> CVar_CloudMarchPowder("r.cloud.march.powder", "Optical-depth falloff in the experimental second-order scattering term.", 0.0f);
CVar<bool> CVar_CloudDetailEnable("r.cloud.detail.enable", "Enable cloud detail erosion.", true);
CVar<float> CVar_CloudDetailTileSize("r.cloud.detail.tile_size", "World size of detail features in meters.", 300.0f);
CVar<float> CVar_CloudDetailErosion("r.cloud.detail.erosion", "Strength of detail erosion.", 1.0f);
CVar<float> CVar_CloudHeightCarve("r.cloud.density.height_carve", "Strength of the subtractive cloud-top carve.", 0.65f);
CVar<float> CVar_CloudBaseRemapFloor("r.cloud.density.base_remap_floor", "Lower cutoff of the Perlin-Worley base remap.", 0.30f);
CVar<float> CVar_CloudDetailCoreProtection("r.cloud.detail.core_protection", "Protection applied to dense cloud cores during erosion.", 1.0f);
CVar<float> CVar_CloudDensityVerticalCells("r.cloud.density.vertical_cells", "Number of shape cells across the cloud layer height.", 6.0f);
CVar<int> CVar_CloudDebugMode("r.cloud.debug.mode", "Cloud debug output mode.", 0);
CVar<float> CVar_CloudDebugSliceHeight("r.cloud.debug.slice_height", "Height of the density debug slice in meters.", 1800.0f);

CVar<int> CVar_CloudRenderScale("r.cloud.render.scale", "Cloud render downsample factor.", 2);
CVar<float> CVar_CloudMarchPhaseG("r.cloud.march.phase_g", "Forward-lobe anisotropy for water clouds.", 0.6f);
CVar<float> CVar_CloudPhaseGBack("r.cloud.march.phase_g_back", "Backward-lobe anisotropy for water clouds.", -0.2f);
CVar<float> CVar_CloudPhaseBackWeight("r.cloud.march.phase_back_weight", "Backward-lobe weight for water clouds.", 0.25f);
CVar<float> CVar_CloudPhaseGIce("r.cloud.march.phase_g_ice", "Forward-lobe anisotropy for ice clouds.", 0.85f);
CVar<float> CVar_CloudPhaseGIceBack("r.cloud.march.phase_g_ice_back", "Broad-lobe anisotropy for ice clouds.", 0.2f);
CVar<float> CVar_CloudPhaseIceBackWeight("r.cloud.march.phase_ice_back_weight", "Broad-lobe weight for ice clouds.", 0.5f);
CVar<float> CVar_CloudMarchAmbient("r.cloud.march.ambient", "Scale of ambient sky scattering inside clouds.", 2.4f);
CVar<bool> CVar_CloudAmbientUseEnv("r.cloud.march.ambient_use_env", "Use the dynamic sky cubemap for cloud ambient lighting.", true);
CVar<int> CVar_CloudAmbientShape("r.cloud.march.ambient_shape", "Ambient occlusion mode. 0 uses transmittance; 1 uses a diffusion approximation.", 1);
CVar<bool> CVar_CloudTemporalEnable("r.cloud.temporal.enable", "Enable temporal cloud reconstruction.", true);
CVar<float> CVar_CloudTemporalForceBlend("r.cloud.temporal.force_blend", "Override the current-frame temporal weight. Negative values use automatic accumulation.", -1.0f);
CVar<bool> CVar_CloudTemporalReset("r.cloud.temporal.reset", "Reset cloud temporal history for one frame.", false);

CVar<int> CVar_CloudLightSteps("r.cloud.light.steps", "Number of samples along each light ray.", 6);
CVar<float> CVar_CloudLightStepSize("r.cloud.light.step_size", "Base light-march step length in meters.", 125.0f);
CVar<float> CVar_CloudLightStepGrowth("r.cloud.light.step_growth", "Geometric growth ratio of light-march steps.", 1.6f);
CVar<float> CVar_CloudLightMipClamp("r.cloud.light.mip_clamp", "Maximum density mip sampled by the light march.", 99.0f);
CVar<float> CVar_CloudLightIntensity("r.cloud.light.intensity", "Scale of sunlight scattered by clouds.", 1.0f);
CVar<int> CVar_CloudMsMode("r.cloud.light.ms_mode", "Multi-scatter mode. 1 uses an analytic octave series; 2 uses a precomputed slab table.", 1);
CVar<int> CVar_CloudMsOctaves("r.cloud.light.ms_octaves", "Number of scattering orders in analytic multi-scatter mode.", 2);
CVar<float> CVar_CloudMsAttenuation("r.cloud.light.ms_attenuation", "Extinction falloff between scattering orders.", 0.25f);
CVar<float> CVar_CloudMsContribution("r.cloud.light.ms_contribution", "Energy contribution between scattering orders.", 0.5f);
CVar<float> CVar_CloudMsEccentricity("r.cloud.light.ms_eccentricity", "Phase anisotropy falloff between scattering orders.", 0.5f);
CVar<float> CVar_CloudMsSideWeight("r.cloud.light.ms_side_weight", "Weight of side-entry lighting in slab table mode.", 1.1f);
CVar<float> CVar_CloudMsPhaseG("r.cloud.light.ms_phase_g", "Angular correction for slab-table multi-scattering.", 0.15f);
CVar<float> CVar_CloudSilverLiningG("r.cloud.march.silver_lining_g", "Anisotropy of the silver-lining forward lobe.", 0.95f);
CVar<float> CVar_CloudSilverLiningWeight("r.cloud.march.silver_lining_weight", "Weight of the silver-lining forward lobe.", 0.8f);
CVar<float> CVar_CloudEdgeGate("r.cloud.density.edge_gate", "Width of the soft coverage-edge gate.", 0.04f);
CVar<float> CVar_CloudConeMipScale("r.cloud.march.cone_mip_scale", "Weight of the experimental second-order scattering term.", 0.0f);

CVar<float> CVar_CloudHighBandFloor("r.cloud.highband.floor", "High cloud layer base height in meters.", 9000.0f);
CVar<float> CVar_CloudHighBandCeil("r.cloud.highband.ceil", "High cloud layer top height in meters.", 9300.0f);
CVar<float> CVar_CloudHighBandExtent("r.cloud.highband.extent", "World extent of one high-band texture tile in meters.", 32000.0f);
CVar<int> CVar_CloudHighBandSeed("r.cloud.highband.seed", "Seed for the high-band texture.", 11);
CVar<float> CVar_CloudHighBandCcAmount("r.cloud.highband.cirrocumulus", "Cirrocumulus amount.", 0.0f);
CVar<float> CVar_CloudHighBandCiAmount("r.cloud.highband.cirrus", "Cirrus amount.", 0.3f);
CVar<float> CVar_CloudHighBandDensityScale("r.cloud.highband.density_scale", "Density multiplier for the high cloud layer.", 12.0f);
CVar<float> CVar_CloudHighBandDetailStrength("r.cloud.highband.detail_strength", "Strength of high-band detail.", 0.25f);
CVar<float> CVar_CloudHighBandMinStep("r.cloud.highband.min_step", "Minimum march step in the high cloud layer.", 200.0f);
CVar<float> CVar_CloudHighBandShear("r.cloud.highband.shear", "Altitude shear of the high-band field.", 0.05f);
CVar<int> CVar_CloudHighBandDetailOctaves("r.cloud.highband.detail_octaves", "Number of high-band detail octaves.", 4);
CVar<int> CVar_CloudHighBandWindShear("r.cloud.highband.wind_shear", "Wind-aligned shear of the high-band lattice.", 8);
CVar<float> CVar_CloudHighBandBaseCells("r.cloud.highband.base_cells", "Base cells per high-band texture tile.", 2.0f);
CVar<float> CVar_CloudHighBandShearVary("r.cloud.highband.shear_vary", "Spatial variation of the high-band shear direction.", 0.0f);
CVar<float> CVar_CloudHighBandContrast("r.cloud.highband.contrast", "Contrast of the high-band field.", 2.0f);
CVar<float> CVar_CloudHighBandWarp("r.cloud.highband.warp", "Curl-warp magnitude of the high-band field.", 0.3f);
CVar<float> CVar_CloudHighBandDetailCells("r.cloud.highband.detail_cells", "Detail cells per high-band texture tile.", 8.0f);

CVar<float> CVar_CloudWindVelX("r.cloud.wind.velocity_x", "Cloud wind velocity along X in meters per second.", 0.0f);
CVar<float> CVar_CloudWindVelY("r.cloud.wind.velocity_y", "Cloud wind velocity along Y in meters per second.", 0.0f);
CVar<float> CVar_CloudWindVelZ("r.cloud.wind.velocity_z", "Cloud wind velocity along Z in meters per second.", 0.0f);
CVar<std::string> CVar_CloudCoverageMapFile("r.cloud.coverage.map_file", "Optional RAW RGBA8 weather map. R stores coverage and G stores cloud type.", "");
CVar<std::string> CVar_CloudShapeFile("r.cloud.density.shape_file", "Optional RAW RGBA8 256^3 cloud shape texture.", "");
CVar<std::string> CVar_CloudDetailFile("r.cloud.detail.file", "Optional RAW RGBA8 64^3 cloud detail texture.", "");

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

// One box-filter dispatch per mip, reading level i-1 and writing level i of the same texture.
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
        SHADER_RESOURCE_PARAMETER(RWTexture3D, CloudLightingLUTOutput)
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
        SHADER_RESOURCE_PARAMETER(RWTexture2D, CloudAuxFieldOutput)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Parameters)
};

IMPLEMENT_RDG_COMPUTE_SHADER(CloudCoverageBakeShader, "mi/renderer/shaders/Cloud.hlsl", "BakeCloudCoverage")

// RGBA: cirrocumulus, cirrus, coverage patches, and detail erosion.
// Weather amounts remain march-time parameters.
class CloudHighBandBakeShader : public RDGShader {
public:
    DECLARE_SHADER()
    BEGIN_SHADER_PARAMETERS(Parameters)
        SHADER_UNIFORM_BUFFER(CloudUB, Cloud)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, CloudHighBandOutput)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Parameters)
};

IMPLEMENT_RDG_COMPUTE_SHADER(CloudHighBandBakeShader, "mi/renderer/shaders/Cloud.hlsl", "BakeCloudHighBand")

// 2D variant of the in-place mip chain downsample (for the high-band map).
class CloudTextureMipGen2DShader : public RDGShader {
public:
    DECLARE_SHADER()
    BEGIN_SHADER_PARAMETERS(Parameters)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, SourceMip2D)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, DestMip2D)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Parameters)
};

IMPLEMENT_RDG_COMPUTE_SHADER(CloudTextureMipGen2DShader, "mi/renderer/shaders/Cloud.hlsl", "BakeCloudTextureMips2D")

class CloudRayMarchShader : public RDGShader {
public:
    DECLARE_SHADER()
    BEGIN_SHADER_PARAMETERS(Parameters)
        SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)
        SHADER_UNIFORM_BUFFER(CloudUB, Cloud)
        SHADER_RESOURCE_PARAMETER(Texture3D, CloudDensity)
        SHADER_RESOURCE_PARAMETER(Texture3D, CloudDetail)
        SHADER_RESOURCE_PARAMETER(Texture2D, CloudCoverageMap)
        SHADER_RESOURCE_PARAMETER(Texture2D, CloudAuxField)
        SHADER_RESOURCE_PARAMETER(Texture2D, CloudHighBand)
        SHADER_RESOURCE_PARAMETER(Texture2D, G_Depth)
        SHADER_RESOURCE_PARAMETER(Texture2D, SamplingHistoryDepth) // previous raw luminance variance in A
        SHADER_RESOURCE_PARAMETER(TextureCube, EnvironmentMap)    // dynamic sky cube: sky-dome ambient
        SHADER_RESOURCE_PARAMETER(Texture3D, CloudLightingLUT)      // preintegrated sun energy E(cos, tau, density)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, SobolBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, SobolScramblingTileBuffer)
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
        SHADER_RESOURCE_PARAMETER(Texture2D, HalfDepth)        // half-res cloud centroid + first dense depth
        SHADER_RESOURCE_PARAMETER(Texture2D, G_Depth)          // full-res reversed-Z geometry depth (.x)
        SHADER_RESOURCE_PARAMETER(SamplerState, LinearEdgeSampler)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, FullRadiance)   // full-res output consumed by composition
        SHADER_RESOURCE_PARAMETER(RWTexture2D, FullDepth)      // full-res cloud depth (aerial perspective in composition)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Parameters)
};

IMPLEMENT_RDG_COMPUTE_SHADER(CloudUpscaleShader, "mi/renderer/shaders/CloudUpscale.hlsl", "CloudUpscaleMain")

void CloudLightingData::Allocate(RenderGraphBuilder &builder, RendererView *view) {
// March and temporal history use the scaled resolution; upscale produces the composition input.
    uint32_t hs = std::max(1u, (uint32_t)CVar_CloudRenderScale.Get());
    uint32_t half_w = std::max(1u, (view->film_width_  + hs - 1u) / hs);
    uint32_t half_h = std::max(1u, (view->film_height_ + hs - 1u) / hs);
    radiance = builder.CreateTexture2D(
        half_w, half_h, PixelFormatType::kR16G16B16A16_FLOAT
    );
    radiance->SetName("CloudRadianceTransmittance");
    depth = builder.CreateTexture2D(
        half_w, half_h, PixelFormatType::kR32G32_FLOAT
    );
    depth->SetName("CloudDepth");
    radiance_full = builder.CreateTexture2D(
        view->film_width_, view->film_height_, PixelFormatType::kR16G16B16A16_FLOAT,
        RHITextureUsageFlagBits::kShaderResource | RHITextureUsageFlagBits::kUnorderedAccess
        | RHITextureUsageFlagBits::kTransferSrc
    );
    radiance_full->SetName("CloudRadianceTransmittanceFull");
    depth_full = builder.CreateTexture2D(
        view->film_width_, view->film_height_, PixelFormatType::kR32G32_FLOAT
    );
    depth_full->SetName("CloudDepthFull");
}

// Fill cloud parameters shared by the bake, march, and path-tracing passes.
void FillCloudUB(CloudUB & cloud, RendererView *view) {
    // SunDirection points toward the sun; directional_light_ points along light travel.
    glm::vec3 to_sun = glm::vec3(0.0f, 1.0f, 0.0f);
    if (view->scene_) to_sun = -view->scene_->directional_light_.direction;
    const glm::vec3 solar_irradiance_toa = GetSolarIrradianceTOA(view->scene_);
    if (glm::length(to_sun) < 1e-6f) to_sun = glm::vec3(0.0f, 1.0f, 0.0f);

    cloud.SunDirection = glm::normalize(to_sun);
    // Evaluate sun irradiance at the cloud layer's mid altitude.
    const float cloud_alt = 0.5f * (CVar_CloudDensityHeightFloor.Get() + CVar_CloudDensityHeightCeil.Get());
    cloud.SunIrradiance = solar_irradiance_toa
        * ComputeAtmosphereSunTransmittance(to_sun, cloud_alt);
    cloud.DensityTileSize = CVar_CloudDensityTileSize.Get();
    cloud.DensityFrequency = CVar_CloudDensityFrequency.Get();
    cloud.DensityScale = CVar_CloudDensityScale.Get();
    cloud.DensitySeed = (uint32_t)CVar_CloudDensitySeed.Get();
    cloud.HeightFloor = CVar_CloudDensityHeightFloor.Get();
    cloud.HeightCeil = CVar_CloudDensityHeightCeil.Get();
    cloud.Coverage = CVar_CloudDensityCoverage.Get();
    cloud.CoverageMapScale = CVar_CloudCoverageMapScale.Get();
    cloud.UseCoverageMap = CVar_CloudCoverageMap.Get() ? 1u : 0u;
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
    cloud.CoverageSeed = (uint32_t)CVar_CloudCoverageSeed.Get();
    // Lighting / temporal extensions.
    cloud.PhaseG = CVar_CloudMarchPhaseG.Get();
    cloud.Ambient = CVar_CloudMarchAmbient.Get();
    cloud.TemporalReset = CVar_CloudTemporalReset.Get() ? 1u : 0u;
    cloud.HistoryVarianceValid =
        (cloud.TemporalReset == 0u && view->persistent_data_->cloud_.temporal_valid_ &&
         view->persistent_data_->cloud_.history_depth_) ? 1u : 0u;
    // Half-resolution film dimensions for the march dispatch and downstream passes.
    uint32_t hs = std::max(1u, (uint32_t)CVar_CloudRenderScale.Get());
    cloud.HalfFilmDimensions_X = std::max(1u, (uint32_t)((view->film_width_ + hs - 1u) / hs));
    cloud.HalfFilmDimensions_Y = std::max(1u, (uint32_t)((view->film_height_ + hs - 1u) / hs));
    // Self-shadowing / multi-scatter light extensions.
    cloud.LightSteps = (uint32_t)std::max(0, CVar_CloudLightSteps.Get());
    cloud.LightStepSize = CVar_CloudLightStepSize.Get();
    cloud.LightStepGrowth = std::max(1.0f, CVar_CloudLightStepGrowth.Get());
    cloud.LightMipClamp = CVar_CloudLightMipClamp.Get();
    cloud.LightIntensity = CVar_CloudLightIntensity.Get();
    cloud.TemporalForceBlend = CVar_CloudTemporalForceBlend.Get();
    cloud.ConeMipScale = CVar_CloudConeMipScale.Get();
    // Wind advection (reprojection offset in the temporal pass).
    cloud.WindVelocityWorld = glm::vec3(CVar_CloudWindVelX.Get(),
                                        CVar_CloudWindVelY.Get(),
                                        CVar_CloudWindVelZ.Get());
    // TODO: pull real frame delta time from the view (HZD uses actual dt for advection).
    // 1/60 placeholder — wind velocity is calibrated for 60 fps.
    cloud.WindDeltaTime = 1.0f / 60.0f;
    cloud.CoverageExtent = kCloudCoverageMapExtent;
    cloud.CoverageRes = kCloudCoverageMapRes;
    cloud.AuthoredCoverageMap = 0u; // the coverage bake pass overrides this from the active state
    // Ambient generalization flags (see the CVars above).
    cloud.AmbientFlags = (CVar_CloudAmbientUseEnv.Get() ? 1u : 0u)
                       | (CVar_CloudAmbientShape.Get() != 0 ? 2u : 0u);
    cloud.CoverageBias = CVar_CloudCoverageBias.Get();
    // The high band receives less atmospheric attenuation than the low band.
    const float high_alt = 0.5f * (CVar_CloudHighBandFloor.Get() + CVar_CloudHighBandCeil.Get());
    cloud.SunIrradianceHigh = solar_irradiance_toa
        * ComputeAtmosphereSunTransmittance(to_sun, high_alt);
    cloud.HighBandExtent = CVar_CloudHighBandExtent.Get();
    cloud.HighBandFloor = CVar_CloudHighBandFloor.Get();
    cloud.HighBandCeil = CVar_CloudHighBandCeil.Get();
    cloud.HighBandDensityScale = CVar_CloudHighBandDensityScale.Get();
    cloud.HighBandDetailStrength = CVar_CloudHighBandDetailStrength.Get();
    cloud.HighBandCcAmount = CVar_CloudHighBandCcAmount.Get();
    cloud.HighBandCiAmount = CVar_CloudHighBandCiAmount.Get();
    cloud.HighBandMinStep = CVar_CloudHighBandMinStep.Get();
    cloud.HighBandSeed = (uint32_t)CVar_CloudHighBandSeed.Get();
    // Multi-scatter source mode (march-time only; the LUT bake is unaffected).
    cloud.MsMode = (uint32_t)std::clamp(CVar_CloudMsMode.Get(), 1, 2);
    cloud.MsOctaves = (uint32_t)std::max(1, std::min(4, CVar_CloudMsOctaves.Get()));
    cloud.MsAttenuation = CVar_CloudMsAttenuation.Get();
    cloud.MsContribution = CVar_CloudMsContribution.Get();
    cloud.MsEccentricity = CVar_CloudMsEccentricity.Get();
    // Slab-MC side-entry blend (LUT bake input; the dirty check re-keys the bake).
    cloud.MsSideWeight = std::clamp(CVar_CloudMsSideWeight.Get(), 0.0f, 2.0f);
    cloud.MsPhaseG = std::clamp(CVar_CloudMsPhaseG.Get(), 0.0f, 0.95f);
    cloud.SilverLiningG = std::clamp(CVar_CloudSilverLiningG.Get(), 0.0f, 0.999f);
    cloud.SilverLiningWeight = std::clamp(CVar_CloudSilverLiningWeight.Get(), 0.0f, 1.0f);
    cloud.EdgeGate = std::clamp(CVar_CloudEdgeGate.Get(), 0.0005f, 0.2f);
    cloud.HighBandShear = std::clamp(CVar_CloudHighBandShear.Get(), 0.0f, 0.2f);
    cloud.HighBandDetailOctaves = (uint32_t)std::clamp(CVar_CloudHighBandDetailOctaves.Get(), 0, 4);
    cloud.HighBandWindShear = std::clamp(CVar_CloudHighBandWindShear.Get(), -8, 8);
    cloud.HighBandBaseCells = std::clamp(CVar_CloudHighBandBaseCells.Get(), 1.0f, 32.0f);
    cloud.HighBandDetailCells = std::clamp(CVar_CloudHighBandDetailCells.Get(), 2.0f, 256.0f);
    cloud.HighBandShearVary = std::clamp(CVar_CloudHighBandShearVary.Get(), 0.0f, 2.0f);
    cloud.HighBandContrast = std::clamp(CVar_CloudHighBandContrast.Get(), 0.5f, 6.0f);
    cloud.HighBandWarp = std::clamp(CVar_CloudHighBandWarp.Get(), 0.0f, 2.0f);
    cloud.PhaseGBack = CVar_CloudPhaseGBack.Get();
    cloud.PhaseBackWeight = std::clamp(CVar_CloudPhaseBackWeight.Get(), 0.0f, 1.0f);
    cloud.PhaseGIce = CVar_CloudPhaseGIce.Get();
    cloud.PhaseGIceBack = CVar_CloudPhaseGIceBack.Get();
    cloud.PhaseIceBackWeight = std::clamp(CVar_CloudPhaseIceBackWeight.Get(), 0.0f, 1.0f);
    cloud.HeightCarve = std::clamp(CVar_CloudHeightCarve.Get(), 0.0f, 1.5f);
    cloud.DetailCoreProtection = std::clamp(CVar_CloudDetailCoreProtection.Get(), 0.0f, 1.0f);
    cloud.BaseRemapFloor = std::clamp(CVar_CloudBaseRemapFloor.Get(), 0.0f, 0.9f);
    cloud.DensityVerticalCells = std::clamp(CVar_CloudDensityVerticalCells.Get(), 1.0f, 16.0f);
}

static void GenerateCloudTextureMips (RenderGraphBuilder &builder, RDGTexture *density, RDGTexture *detail);
static void GenerateCloudTextureMips2D (RenderGraphBuilder &builder, RDGTexture *tex, uint32_t res, uint32_t mips);

void Renderer::Render_UpdateCloudDensity(RendererView *view, RenderGraphBuilder &builder) {
    auto & cloud = view->persistent_data_->cloud_;

    // Re-bake only when the noise generation itself changes. World-space placement,
    // coverage and density composition are march-time parameters and stay live.
    CloudDensityParams current {
        CVar_CloudDensityFrequency.Get(), CVar_CloudDensitySeed.Get(),
        CVar_CloudDensityVerticalCells.Get(),
    };
    if (!cloud.params_valid_ || !(cloud.baked_params_ == current)) {
        cloud.need_bake_ = true;
        cloud.baked_params_ = current;
        cloud.params_valid_ = true;
    }

    // The slab table is baked only in mode 2 and when its inputs change.
    const bool mode_dirty = CVar_CloudMsMode.IsDirty();
    const bool side_weight_dirty = CVar_CloudMsSideWeight.IsDirty();
    CVar_CloudMsMode.ClearDirty();
    CVar_CloudMsSideWeight.ClearDirty();
    const float lut_sun_y = view->scene_ ? -view->scene_->directional_light_.direction.y : 1.0f;
    if (CVar_CloudMsMode.Get() == 2
        && (!cloud.lighting_lut_valid_ || mode_dirty || side_weight_dirty
            || lut_sun_y != cloud.lut_baked_sun_y_)) {
        cloud.lut_baked_sun_y_ = lut_sun_y;
        cloud.lighting_lut_valid_ = true;
        cloud.need_lighting_lut_bake_ = true;
    }
    if (cloud.need_lighting_lut_bake_ && CVar_CloudMsMode.Get() == 2) {
        auto lut_shader = RDGShaderLibrary::Get().GetShader<CloudLightingLUTBakeShader>();
        auto lut_params = builder.Allocate<CloudLightingLUTBakeShader::ShaderParameters>();
        auto lut_ub = builder.Allocate<CloudUB>();
        FillCloudUB(*lut_ub, view);
        lut_params->Cloud = lut_ub;
        lut_params->CloudLightingLUTOutput = cloud.lighting_lut_.Raw();
        // 3D bake: 64 cos x 16 tau x 16 density texels, 8x8x8 workgroups.
        Helpers::AddComputePass(builder, lut_shader, lut_params,
            64 / 8, 16 / 8, 16 / 8, RDGPassFlagBits::kNeverCull);
        cloud.need_lighting_lut_bake_ = false;
    } else if (CVar_CloudMsMode.Get() != 2) {
        cloud.need_lighting_lut_bake_ = false;
    }

    // Coverage amount, feature scales and bias are baked into the field and require a re-bake.
    if (CVar_CloudCoverageSeed.IsDirty() || CVar_CloudDensityCoverage.IsDirty()
        || CVar_CloudDensitySeed.IsDirty() || CVar_CloudDetailTileSize.IsDirty()
        || CVar_CloudCoverageMapScale.IsDirty() || CVar_CloudCoverageDriftScale.IsDirty()
        || CVar_CloudCoverageBias.IsDirty()) {
        CVar_CloudCoverageSeed.ClearDirty();
        CVar_CloudDensityCoverage.ClearDirty();
        CVar_CloudDensitySeed.ClearDirty();
        CVar_CloudDetailTileSize.ClearDirty();
        CVar_CloudCoverageMapScale.ClearDirty();
        CVar_CloudCoverageDriftScale.ClearDirty();
        CVar_CloudCoverageBias.ClearDirty();
        cloud.need_coverage_update_ = true;
    }

    // An authored weather map replaces the procedural coverage bake until the path is cleared.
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

    // Authored detail texture upload.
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
                // Keep the CVar dirty until the RHI texture exists.
                MI_LOG(MIInfraLogType::kInfo, "Cloud detail texture not yet allocated, retrying next frame");
            } else {
                CVar_CloudDetailFile.ClearDirty();
                MI_LOG(MIInfraLogType::kWarning, "Cloud detail file rejected (size {}, expected {}): {}",
                    data.size(), kExpectedDetailSize, path);
            }
        }
    }

    // Authored shape upload replaces mip 0; regenerate the dependent mip chain.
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
        cov_ub->AuthoredCoverageMap = cloud.coverage_map_active_ ? 1u : 0u;
        cov_params->CloudCoverageOutput = cloud.coverage_.Raw();
        cov_params->CloudAuxFieldOutput = cloud.aux_field_.Raw();
        Helpers::AddComputePass(builder, cov_shader, cov_params,
            kCloudCoverageMapRes / 8, kCloudCoverageMapRes / 8, 1,
            RDGPassFlagBits::kNeverCull);
        cloud.need_coverage_update_ = false;
    }

    // High-band weather amounts are evaluated during the march and do not trigger a bake.
    if (CVar_CloudHighBandSeed.IsDirty() || CVar_CloudHighBandExtent.IsDirty()
        || CVar_CloudHighBandFloor.IsDirty() || CVar_CloudHighBandCeil.IsDirty()
        || CVar_CloudHighBandDetailOctaves.IsDirty()) {
        CVar_CloudHighBandSeed.ClearDirty();
        CVar_CloudHighBandExtent.ClearDirty();
        CVar_CloudHighBandFloor.ClearDirty();
        CVar_CloudHighBandCeil.ClearDirty();
        CVar_CloudHighBandDetailOctaves.ClearDirty();
        cloud.need_high_band_update_ = true;
    }
    if (CVar_CloudHighBandWindShear.IsDirty() || CVar_CloudHighBandBaseCells.IsDirty()
        || CVar_CloudHighBandDetailCells.IsDirty() || CVar_CloudHighBandContrast.IsDirty()
        || CVar_CloudHighBandWarp.IsDirty()) {
        CVar_CloudHighBandWindShear.ClearDirty();
        CVar_CloudHighBandBaseCells.ClearDirty();
        CVar_CloudHighBandDetailCells.ClearDirty();
        CVar_CloudHighBandContrast.ClearDirty();
        CVar_CloudHighBandWarp.ClearDirty();
        cloud.need_high_band_update_ = true;
    }
    if (cloud.need_high_band_update_) {
        auto hb_shader = lib.GetShader<CloudHighBandBakeShader>();
        auto hb_params = builder.Allocate<CloudHighBandBakeShader::ShaderParameters>();
        auto hb_ub = builder.Allocate<CloudUB>();
        FillCloudUB(*hb_ub, view);
        hb_params->Cloud = hb_ub;
        hb_params->CloudHighBandOutput = cloud.high_band_.Raw();
        Helpers::AddComputePass(builder, hb_shader, hb_params,
            kCloudHighBandRes / 8, kCloudHighBandRes / 8, 1, RDGPassFlagBits::kNeverCull);
        GenerateCloudTextureMips2D(builder, cloud.high_band_.Raw(), kCloudHighBandRes, kCloudHighBandMips);
        cloud.need_high_band_update_ = false;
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

    // An authored detail file keeps ownership of its texture.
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

// Generate each mip from the previous level after procedural bakes and authored uploads.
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

// 2D variant for the high-band map.
static void GenerateCloudTextureMips2D (RenderGraphBuilder &builder, RDGTexture *tex, uint32_t res, uint32_t mips) {
    auto & lib = RDGShaderLibrary::Get();
    auto mip_shader = lib.GetShader<CloudTextureMipGen2DShader>();
    if (!mip_shader) return;
    for (uint32_t mip = 1; mip < mips; mip++) {
        uint32_t src = res >> (mip - 1);
        auto p = builder.Allocate<CloudTextureMipGen2DShader::ShaderParameters>();
        p->SourceMip2D = tex;
        p->SourceMip2D.mip_level = mip - 1;
        p->DestMip2D = tex;
        p->DestMip2D.mip_level = mip;
        Helpers::AddComputePass(
            builder, mip_shader, p,
            DivideAndRoundUp(src, 8u), DivideAndRoundUp(src, 8u), 1u,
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
    params->Cloud = ub;
    params->CloudDensity = view->persistent_data_->cloud_.density_.Raw();
    params->CloudDetail = view->persistent_data_->cloud_.detail_.Raw();
    params->CloudCoverageMap = view->persistent_data_->cloud_.coverage_.Raw();
    params->CloudAuxField = view->persistent_data_->cloud_.aux_field_.Raw();
    params->CloudHighBand = view->persistent_data_->cloud_.high_band_.Raw();
    params->G_Depth = view->g_buffer_->G_depth_.Raw();
    params->SamplingHistoryDepth = view->persistent_data_->cloud_.history_depth_
        ? view->persistent_data_->cloud_.history_depth_.Raw()
        : view->cloud_lighting_->radiance.Raw(); // valid fallback; HistoryVarianceValid is zero
    params->EnvironmentMap = GetSceneEnvironmentMap(view->scene_, view, builder);
    params->CloudLightingLUT = view->persistent_data_->cloud_.lighting_lut_.Raw();
    params->SobolBuffer = builder.Import(sobol_256x256_.Raw());
    params->SobolScramblingTileBuffer = builder.Import(sobol_scrambling_tile_256x256x8_.Raw());
    params->LinearWrapSampler = RHI::Get().GetGlobalSamplers().linear_wrap;
    params->LinearEdgeSampler = RHI::Get().GetGlobalSamplers().linear_edge;
    params->PointEdgeSampler = RHI::Get().GetGlobalSamplers().point_edge;
    params->CloudOutput = view->cloud_lighting_->radiance.Raw();
    params->CloudDepthOutput = view->cloud_lighting_->depth.Raw();
    constexpr uint32_t kTileSize = 8;
    auto half_w = ub->HalfFilmDimensions_X;
    auto half_h = ub->HalfFilmDimensions_Y;
    auto groups_x = DivideAndRoundUp(half_w, kTileSize);
    auto groups_y = DivideAndRoundUp(half_h, kTileSize);
    Helpers::AddComputePass(builder, shader, params, groups_x, groups_y, 1, RDGPassFlagBits::kNeverCull);
}

void Renderer::Render_CloudTemporal(RendererView *view, RenderGraphBuilder &builder) {
    // Invalidate history while clouds are disabled.
    if (!view->cloud_lighting_) {
        view->persistent_data_->cloud_.temporal_valid_ = false;
        return;
    }

    auto & cloud = view->persistent_data_->cloud_;
    uint32_t half_w = view->cloud_lighting_->radiance->GetDesc().dimensions.width;
    uint32_t half_h = view->cloud_lighting_->radiance->GetDesc().dimensions.height;

    // Bypass temporal reconstruction and seed fresh history on the next enable.
    if (!CVar_CloudTemporalEnable.Get()) {
        cloud.temporal_valid_ = false;
        view->cloud_lighting_->use_denoised = false;
        return;
    }

    bool reset = CVar_CloudTemporalReset.Get() || !cloud.temporal_valid_
              || cloud.history_w_ != half_w || cloud.history_h_ != half_h
              || !cloud.history_radiance_ || !cloud.history_depth_
              || !cloud.history_radiance_write_ || !cloud.history_depth_write_;


    // Keep two exported ping-pong pairs alive across frames.
    // Depth stores centroid, first-dense distance, history count, and raw variance.
    auto ensure_pair = [&](TRef<RDGTexture> & rad, TRef<RDGTexture> & dep, const char * rad_name, const char * dep_name) {
        auto matches = [&](const TRef<RDGTexture> & t, PixelFormatType fmt) {
            return t && t->GetDesc().dimensions.width == half_w
                      && t->GetDesc().dimensions.height == half_h
                      && t->GetDesc().format == fmt;
        };
        // FP32 preserves small radiance updates during long accumulation.
        if (matches(rad, PixelFormatType::kR32G32B32A32_FLOAT) &&
            matches(dep, PixelFormatType::kR16G16B16A16_FLOAT)) return;
        rad = RDGTexture::Create2D(
            half_w, half_h, PixelFormatType::kR32G32B32A32_FLOAT,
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

    // Swap so this pass reads last frame's pair and writes distinct textures.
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
    params->CurrentRadiance = view->cloud_lighting_->radiance.Raw();
    params->CurrentDepth    = view->cloud_lighting_->depth.Raw();
    params->HistoryRadiance = cloud.history_radiance_.Raw();
    params->HistoryDepth    = cloud.history_depth_.Raw();
    params->LinearEdgeSampler = RHI::Get().GetGlobalSamplers().linear_edge;
    params->OutputRadiance = cloud.history_radiance_write_.Raw();
    params->OutputDepth    = cloud.history_depth_write_.Raw();
    constexpr uint32_t kTileSize = 8;
    auto groups_x = DivideAndRoundUp(half_w, kTileSize);
    auto groups_y = DivideAndRoundUp(half_h, kTileSize);
    Helpers::AddComputePass(builder, shader, params, groups_x, groups_y, 1, RDGPassFlagBits::kNeverCull);

    // The upscale pass reads this frame's denoised result from the write pair.
    view->cloud_lighting_->use_denoised = true;

    if (reset && CVar_CloudTemporalReset.Get()) {
        CVar_CloudTemporalReset.Set(false);
    }
    cloud.temporal_valid_ = true;
}

void Renderer::Render_CloudUpscale(RendererView *view, RenderGraphBuilder &builder) {
    if (!view->cloud_lighting_) return;

    // Select the temporal output or the raw march.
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
