/*
 * Created: 2026/8/5
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MI_R_CLOUD_H
#define MI_R_CLOUD_H

#include <core/refcounted.h>
#include <rdg/rdg_fwd.h>
#include <renderer/mi_cvar.h>
#include <renderer/mi_renderer_fwd.h>

MI_NAMESPACE_BEGIN

// Density field resolution (per axis). Shared by the texture creation
// (RendererViewPersistentData::Init) and the bake dispatch / UB fill (r_cloud.cpp).
// 256: ~62 m horizontal texels — removes the visible voxel-lattice blobs that 128
// (~125 m texels) left on cloud surfaces.
constexpr uint32_t kCloudDensityRes = 256;

// Cloud lighting channel: screen-space ray-marched radiance of the procedural cloud
// layer (r_cloud.cpp). Kept as an independent channel (like DiffuseDirectLightingData)
// so a dedicated cloud denoiser can consume it later (denoised_cloud_radiance + a
// use_denoised switch in the composition, mirroring
// r.composition.use_denoised_direct_lighting).
struct CloudLightingData : public RefCounted<> {
    // RGB = in-scattered cloud radiance, A = transmittance to the march end (clipped at
    // the geometry depth). `radiance` / `depth` are the march output (half-res, noisy).
    // When the temporal pass runs it writes the denoised result directly into the
    // persistent ping-pong history textures (cloud_.history_*_write_), and the upscale
    // pass reads those; when temporal is off the upscale reads the raw march textures.
    // `radiance_full` is the upscaled full-res result consumed by composition.
    // `use_denoised` selects which half-res pair the upscale pass binds (history write pair vs raw march).
    TRef<RDGTexture> radiance;        // march output: noisy half-res radiance+transmittance
    TRef<RDGTexture> depth;           // march output: half-res cloud depth
    TRef<RDGTexture> radiance_full;   // full film resolution (after upscale), consumed by composition
    TRef<RDGTexture> depth_full;      // full-res cloud march depth (upscale output; aerial perspective in composition)
    bool use_denoised { true };       // upscale reads denoised (temporal on) or radiance (temporal off)

    void Allocate (RenderGraphBuilder & builder, RendererView * view);
};

// Cloud rendering CVars (defined in r_cloud.cpp). Prefix: r.cloud.*
extern CVar<bool> CVar_EnableCloud;
extern CVar<float> CVar_CloudDensityTileSize;
extern CVar<float> CVar_CloudDensityFrequency;
extern CVar<float> CVar_CloudDensityTileSizeY;
extern CVar<int> CVar_CloudDensitySeed;
extern CVar<int> CVar_CloudDensityOctaves;
extern CVar<float> CVar_CloudDensityScale;
extern CVar<float> CVar_CloudDensityHeightFloor;
extern CVar<float> CVar_CloudDensityHeightCeil;
extern CVar<float> CVar_CloudDensityCoverage;
extern CVar<bool> CVar_CloudCoverageMap;
extern CVar<float> CVar_CloudCoverageMapScale;
extern CVar<int> CVar_CloudCoverageSeed;
extern CVar<int> CVar_CloudMarchSteps;
extern CVar<float> CVar_CloudMarchExtinction;
extern CVar<float> CVar_CloudMarchPowder;
extern CVar<int> CVar_CloudDebugMode;
extern CVar<float> CVar_CloudDebugSliceHeight;
// Lighting / temporal pipeline CVars.
extern CVar<int> CVar_CloudRenderScale;
extern CVar<float> CVar_CloudMarchPhaseG;
extern CVar<float> CVar_CloudMarchAmbient;
extern CVar<bool> CVar_CloudTemporalEnable;
extern CVar<float> CVar_CloudTemporalAlpha;
extern CVar<float> CVar_CloudTemporalForceBlend;
extern CVar<bool> CVar_CloudTemporalReset;
// Self-shadowing / multi-scatter light CVars.
extern CVar<int> CVar_CloudLightSteps;
extern CVar<float> CVar_CloudLightStepSize;
extern CVar<float> CVar_CloudMultiScatter;
extern CVar<float> CVar_CloudPowderFactor;
extern CVar<float> CVar_CloudLightIntensity;

MI_NAMESPACE_END

#endif //MI_R_CLOUD_H
