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

// Cloud lighting channel: screen-space ray-marched radiance of the procedural cloud
// layer (r_cloud.cpp). Kept as an independent channel (like DiffuseDirectLightingData)
// so a dedicated cloud denoiser can consume it later (denoised_cloud_radiance + a
// use_denoised switch in the composition, mirroring
// r.composition.use_denoised_direct_lighting).
struct CloudLightingData : public RefCounted<> {
    // RGB = in-scattered cloud radiance, A = transmittance to the march end (clipped at
    // the geometry depth). `radiance` / `depth` are the march output (half-res, noisy);
    // `denoised` / `denoised_depth` are the temporal-pass result (half-res, clean, and also
    // used as the history source next frame); `radiance_full` is the upscaled full-res result.
    TRef<RDGTexture> radiance;        // march output: noisy half-res radiance+transmittance
    TRef<RDGTexture> depth;           // march output: half-res cloud depth
    TRef<RDGTexture> denoised;        // temporal output: denoised half-res radiance+transmittance
    TRef<RDGTexture> denoised_depth;  // temporal output: denoised half-res cloud depth
    TRef<RDGTexture> radiance_full;   // full film resolution (after upscale), consumed by composition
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
extern CVar<bool> CVar_CloudTemporalReset;

MI_NAMESPACE_END

#endif //MI_R_CLOUD_H
