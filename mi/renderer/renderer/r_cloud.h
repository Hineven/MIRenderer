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
#include <glm/glm.hpp>

MI_NAMESPACE_BEGIN

// Must stay in sync with the shader-side CloudParameters in headers/CloudAppearance.hlsl
// (DX cbuffer layout: 16-byte register packing, a vec3 must not straddle a 16B boundary).
// Shared by the cloud bake / march passes AND the reference path tracer (which integrates
// the same medium unbiasedly — the lighting ground truth).
// The RDG layer only validates the TOTAL cbuffer size against shader reflection, NOT
// member offsets — so any field added/removed/reordered here MUST be mirrored in
// CloudAppearance.hlsl in the same position, and the size guard below re-checked.
struct CloudUB {
    glm::vec3 SunDirection;      // toward the sun (light falls from the layer top down)
    float  DensityTileSize;      // world extent tiled by the density texture (x / z)
    glm::vec3 SunIrradiance;     // sun radiance (TOA spectrum * color * intensity)
    float  DensityFrequency;     // base Worley cells across the texture (octaves scale it)
    float  DensityScale;         // global density multiplier
    uint32_t   DensitySeed;          // noise seed offset
    float  HeightFloor;          // cloud layer base height (world Y)
    float  HeightCeil;           // cloud layer top height
    float  Coverage;             // global coverage multiplier [0, 1]
    float  CoverageMapScale;     // world extent tiled by the CPU coverage map
    uint32_t   UseCoverageMap;        // sample the CPU coverage map
    uint32_t   DensityOctaves;       // Worley octaves combined at march time (1..3)
    uint32_t   MarchSteps;           // max ray march steps
    uint32_t   DebugMode;            // 0 normal, 1 density, 2 transmittance, 3 density slice
    float  Extinction;           // extinction coefficient per unit density (1/m)
    float  Powder;               // Wrenninge hook: tau falloff a in exp(-tau*a); 0 = off
    float  DebugSliceHeight;     // density slice debug height (world Y)
    uint32_t   DensityRes;           // density texture resolution (per axis)
    float  DetailTileSize;       // world extent tiled by the 64^3 detail texture (all axes)
    float  DetailErosion;        // detail erosion amount subtracted from shape density
    uint32_t   UseDetail;            // sample the detail erosion texture
    uint32_t   DetailRes;            // detail texture resolution (per axis)
    float  CoverageDriftScale;   // coverage drift (density modulation) world scale (m)
    uint32_t   UsePWShape;           // channel A holds Perlin-Worley (M-4) instead of clustering
    uint32_t   UseCumulusProfile;    // prototype asymmetric profile + per-cloud top (M-2)
    uint32_t   CoverageSeed;         // march-time coverage field seed (drift seed = seed + 31)
    // --- lighting / temporal extensions (register block 9-12) ---
    float  PhaseG;               // HG phase function anisotropy g
    float  Ambient;              // ambient/sky scattering term [0,1]
    float  TemporalAlpha;        // current-frame blend weight for temporal accumulation
    uint32_t   TemporalReset;        // 1 = reset history this frame
    uint32_t   HalfFilmDimensions_X; // half-resolution film width (for the march dispatch / shaders)
    uint32_t   HalfFilmDimensions_Y; // half-resolution film height
    // --- self-shadowing / multi-scatter light extensions ---
    uint32_t   LightSteps;           // light-direction march sample count (0 = vertical approximation)
    float  LightStepSize;        // light-march step length (m)
    float  LightIntensity;       // global sun in-scatter brightness multiplier
    float  TemporalForceBlend;   // DEBUG: override temporal history weight (-1 = off)
    float  ConeMipScale;         // Wrenninge hook: 2nd-order octave weight; 0 = off
    // --- sparse sampling / wind advection (Nubis 1/16 temporal reconstruction) ---
    glm::vec3 WindVelocityWorld; // global cloud advection velocity (m/s); 0 = static clouds
    float     WindDeltaTime;     // frame delta time (s) for reprojection / advection
    float     CoverageExtent;    // world extent (m) tiled by the baked coverage map
    uint32_t      CoverageRes;       // baked coverage map resolution (per axis)
    uint32_t      AuthoredCoverageMap; // 1 = an authored map owns coverage mip 0 (bake writes aux only)
    uint32_t      AmbientFlags;      // bit0: ambient integrates the sky cube (generalizes lighting conditions); bit1: veil occlusion shape
    float     CoverageBias;      // additive coverage-envelope offset (r.cloud.coverage.bias): extends
                                 // coverage range to empty-sky <-> full overcast; 0 = no change
    float     LightStepGrowth;   // light-march geometric step growth (1 = uniform steps)
    float     LightMipClamp;     // max density mip sampled by the light march (large = off)
    // --- high band (cirrus family, thin 2D slab at ~9-11 km) ---
    float     HighBandPad0_ {0.0f}; // cbuffer alignment: vec3 below must not straddle a 16B slot
    glm::vec3 SunIrradianceHigh; // sun irradiance at the high-band mid altitude (less haze)
    float     HighBandExtent;    // world extent (m) tiled by the baked high-band map
    float     HighBandFloor;     // high band base height (world Y)
    float     HighBandCeil;      // high band top height
    float     HighBandDensityScale; // high-band density multiplier (cirrus tau << cumulus)
    float     HighBandDetailStrength; // cirrocumulus detail erosion strength
    float     HighBandCcAmount;  // cirrocumulus amount [0,1] (0 = off; march-time, no rebake)
    float     HighBandCiAmount;  // cirrus amount [0,1] (0 = off)
    float     HighBandMinStep;   // in-band march min step (m): the 2D field is smooth
    uint32_t  HighBandSeed;      // high-band bake noise seed
    // --- multi-scatter source mode (Schneider octave series vs fitted LUT) ---
    uint32_t  MsMode;            // 0 = fitted CloudLightingLUT tap (default), 1 = analytic octave series
    uint32_t  MsOctaves;         // series mode: scattering orders k = 1..N summed (clamped 1..4)
    float     MsAttenuation;     // series mode: per-order extinction falloff a (order k sees exp(-tau * a^k))
    float     MsContribution;    // series mode: per-order energy weight c (order k carries c^k)
    float     MsEccentricity;    // series mode: per-order phase falloff (order k phase g * e^k)
    // --- per-band phase model (water low band / ice high band dual-lobe HG) ---
    // The medium's angular scattering description, shared verbatim with the reference
    // path tracer. Degenerate parameters (PhaseBackWeight = 0, PhaseGIce = PhaseG,
    // PhaseIceBackWeight = 0) reproduce the legacy single-lobe HG(PhaseG) bit-exactly.
    float     PhaseGBack;         // water (low band) backward-lobe g (silver lining / backscatter)
    float     PhaseBackWeight;    // water backward-lobe mixture weight [0,1] (0 = legacy single lobe)
    float     PhaseGIce;          // ice (high band) forward-lobe g (narrow diffraction peak)
    float     PhaseGIceBack;      // ice broad-base-lobe g (halo plateau; still forward-biased)
    float     PhaseIceBackWeight; // ice broad-base mixture weight [0,1]
    // --- cloud-type morphing (stratus <-> cumulus <-> Cb) ---
    // Coverage map G channel = cloud type in [0,1]; TypeStrength scales the morph applied
    // in EvaluateCloudDensity. 0 reproduces the legacy type-agnostic field bit-exactly.
    float     TypeStrength;       // [0,2], default 1
    // --- slab-MC side-entry blend (MsMode 2) ---
    // Scales the sun-elevation-driven share (cz/(sy+cz)) of the vertical-wall side-entry
    // MC table blended into the top-entry slab table at LUT bake time. 0 = legacy
    // top-only table (bit-exact); 1 = projected-area blend of a convex cloud body.
    float     MsSideWeight;       // [0,2], default 1
    // Detail-carve inversion rate: detail_mod = lerp(detail, 1-detail, saturate(h*rate)).
    // Legacy 10 completes the inversion 200 m above the base = inside typical clouds, which
    // punches holes through 20% of columns. Lower = inversion higher up. 10 = legacy.
    float     CloudDetailInvertRate;
    // Multi-scatter phase anisotropy: the LUT/slab table supplies only the MS energy;
    // this applies a mild HG lobe on top so the MS angular distribution is forward-biased
    // like PT's (measured PT MS corr +0.95 vs march -0.68 with cos_theta). 0 = legacy.
    float     MsPhaseG;
    // Silver lining: blends a high-g HG lobe into the cloud phase's forward lobe
    // (w*HG(g_sl) + (1-w)*HG(g_fwd)). HG alone has no narrow forward peak, so a back-lit
    // cloud rim never lights up. Photon uses max(KleinNishina(2600), HG(0.8)); a normalized
    // HG mixture gives the same effect and stays exactly sampleable by the PT. 0 = legacy.
    float     SilverLiningG;      // spike lobe g (Photon's KN(2600) ~ HG(0.9))
    float     SilverLiningWeight; // spike share of the forward lobe
    // Coverage-edge gate width: the density is multiplied by smoothstep(0, EdgeGate, cov).
    // Legacy 0.04 spans 88-158 m of world distance = an alpha-like fade; real cumulus
    // edges fall within tens of metres. 0.04 = legacy (bit-exact).
    float     EdgeGate;
    // Fringe erosion floor: the detail carve is scaled by lerp(FringeErosion, 1,
    // smoothstep(0.04,0.40,density)), so the legacy 0.15 leaves the cloud boundary almost
    // un-eroded (smooth alpha-like edge). Raising it lets the carve reach the silhouette.
    float     FringeErosion;
    // Bilateral-upscale color-sigma floor. The legacy max(luma*2, 0.5) is 12x the local
    // luma variation of a cloud interior (~0.04), so every 4x4 tap gets weight ~1 and the
    // upscale degenerates to a box blur, flattening interior structure the PT resolves.
    // Lowering the floor preserves that structure. 0.5 = legacy (bit-exact).
    float     UpscaleColorSigma;
    // High-band altitude shear: shifts the 2D slab sample horizontally by h*shear (in
    // units of the band extent) so the pattern changes with altitude instead of extruding
    // vertically into streaks. 0 = legacy (bit-exact).
    float     HighBandShear;
    // Cirrus fine-detail octaves in the high-band bake (0 = legacy smooth field). Photon
    // subtracts 4 detail octaves with decreasing amplitude and progressive shear; without
    // them the high band has no content below ~1 km and reads as smooth repetitive blobs.
    uint32_t  HighBandDetailOctaves;
    // Wind-aligned anisotropic lattice (bake): the cirrus field is baked at
    // p = (uv.x*C, uv.y*C + WindShear*uv.x*C) — an INTEGER shear matrix, so the bake stays
    // exactly tileable (the matrix maps the integer lattice to itself). Isotropic blobs
    // smeared by a grazing view produce a radial fan of streaks; fibers that are already
    // elongated along the wind project to coherent, parallel cirrus bands. 0 = legacy.
    int32_t   HighBandWindShear;
    // Base / detail lattice cell counts of the high-band bake (cells per tile). Coarser
    // lattices give larger, longer-lived fibers; 6 / 24 = legacy (bit-exact).
    float     HighBandBaseCells;
    float     HighBandDetailCells;
    // Meandering altitude-shear direction (march-time, cheap 2-sine rotation). A single
    // global shear direction turns the slab integral into a directional filter and fills
    // the sky with parallel bands; letting the direction drift with a ~30 km wavelength
    // makes the fibers meander. 0 = fixed direction (legacy, bit-exact).
    float     HighBandShearVary;
    // High-band field contrast expansion about the mean (bake-time). 1.0 = legacy.
    float     HighBandContrast;
    // Curl-warp magnitude of the high-band bake (bake-time). The warp displacement is
    // ~1.2 * |curl| * extent = 12 km at the default, i.e. >2x the base feature size, so it
    // swirled the wind-aligned fibers back into isotropic turbulence. 1.2 = legacy.
    float     HighBandWarp;
};
// Guard the UB layout: 356 bytes (DXC reports the trailing scalar without 16B tail
// rounding; glm::vec3 is 4-aligned in this build, so the C++ size matches exactly).
static_assert(sizeof(CloudUB) == 368, "CloudUB must match the CloudParameters cbuffer layout");

// Fill the per-frame cloud parameters shared by the bake / march / path-tracing passes.
void FillCloudUB (CloudUB & cloud, RendererView * view);

// Density field resolution (per axis). Shared by the texture creation
// (RendererViewPersistentData::Init) and the bake dispatch / UB fill (r_cloud.cpp).
// 256: ~62 m horizontal texels — removes the visible voxel-lattice blobs that 128
// (~125 m texels) left on cloud surfaces.
constexpr uint32_t kCloudDensityRes = 256;
// Full mip chain lengths for the two 3D noise textures (1 + log2(res)). The march and
// light march sample real filtered mips for cone LOD (structure-preserving prefilter);
// generated by BakeCloudTextureMips right after each bake.
constexpr uint32_t kCloudDensityMips = 9;  // 256 -> 1
// Detail (erosion + curl) texture resolution — raised from 64 for surface fidelity.
constexpr uint32_t kCloudDetailRes = 128;
constexpr uint32_t kCloudDetailMips  = 8;  // 128 -> 1 (detail raised to 128^3 for surface fidelity)
// High-band (cirrus family) 2D slab map: RGBA16F, 2048^2 over HighBandExtent (32 km) =
// ~15.6 m texels; full mip chain feeds the march's cone LOD on grazing crossings.
constexpr uint32_t kCloudHighBandRes  = 2048;
constexpr uint32_t kCloudHighBandMips = 12; // 2048 -> 1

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
extern CVar<float> CVar_CloudLightStepGrowth;
extern CVar<float> CVar_CloudLightMipClamp;
extern CVar<float> CVar_CloudLightIntensity;
// Multi-scatter source mode CVars (Schneider octave series vs fitted LUT).
extern CVar<int> CVar_CloudMsMode;
extern CVar<int> CVar_CloudMsOctaves;
extern CVar<float> CVar_CloudMsAttenuation;
extern CVar<float> CVar_CloudMsContribution;
extern CVar<float> CVar_CloudMsEccentricity;
// Slab-MC side-entry blend weight (MsMode 2): scales the cz/(sy+cz) side-table share.
extern CVar<float> CVar_CloudMsSideWeight;
extern CVar<float> CVar_CloudMsPhaseG;
extern CVar<float> CVar_CloudSilverLiningG;
extern CVar<float> CVar_CloudSilverLiningWeight;
extern CVar<float> CVar_CloudEdgeGate;
extern CVar<float> CVar_CloudFringeErosion;
extern CVar<float> CVar_CloudUpscaleColorSigma;
extern CVar<float> CVar_CloudHighBandShear;
extern CVar<int> CVar_CloudHighBandDetailOctaves;
// Wind-aligned anisotropic bake lattice (integer shear + base/detail cell counts).
extern CVar<int> CVar_CloudHighBandWindShear;
extern CVar<float> CVar_CloudHighBandBaseCells;
extern CVar<float> CVar_CloudHighBandDetailCells;
extern CVar<float> CVar_CloudHighBandShearVary;
extern CVar<float> CVar_CloudHighBandContrast;
extern CVar<float> CVar_CloudHighBandWarp;
extern CVar<float> CVar_CloudDetailInvertRate;
// Per-band phase model CVars (water low band / ice high band dual-lobe HG).
extern CVar<float> CVar_CloudPhaseGBack;
extern CVar<float> CVar_CloudPhaseBackWeight;
extern CVar<float> CVar_CloudPhaseGIce;
extern CVar<float> CVar_CloudPhaseGIceBack;
extern CVar<float> CVar_CloudPhaseIceBackWeight;
// Cloud-type morphing strength (coverage map G channel drives the stratus/cumulus/Cb
// shape morph in EvaluateCloudDensity; 0 = legacy type-agnostic field).
extern CVar<float> CVar_CloudTypeStrength;
// High band (cirrus family) CVars.
extern CVar<float> CVar_CloudHighBandFloor;
extern CVar<float> CVar_CloudHighBandCeil;
extern CVar<float> CVar_CloudHighBandExtent;
extern CVar<int> CVar_CloudHighBandSeed;
extern CVar<float> CVar_CloudHighBandCcAmount;
extern CVar<float> CVar_CloudHighBandCiAmount;
extern CVar<float> CVar_CloudHighBandDensityScale;
extern CVar<float> CVar_CloudHighBandDetailStrength;
extern CVar<float> CVar_CloudHighBandMinStep;

MI_NAMESPACE_END

#endif //MI_R_CLOUD_H
