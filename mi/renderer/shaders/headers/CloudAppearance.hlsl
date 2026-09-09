// Procedural volumetric cloud APPEARANCE - the physical medium description shared by the
// screen march (Cloud.hlsl) and the reference path tracer (ReferencePathTracer.hlsl):
// parameters, baked noise textures, procedural noise primitives, the coverage field, the
// density tap (EvaluateCloudDensity) and the layer slab bounds. Lighting models do NOT
// live here: the march shades with the preintegrated LUT, the path tracer integrates the
// medium exactly (free-flight sampling + delta tracking).
#ifndef CLOUD_APPEARANCE_HLSL
#define CLOUD_APPEARANCE_HLSL

#include "../resources/CommonSamplerResources.hlsl"
#include "Hash.hlsl"

// March distance cap: the layer is horizontally unbounded; cap the marched distance.
static const float kCloudMaxMarchDistance = 20000.0f;

struct CloudParameters {
    float3 SunDirection;      // toward the sun (light falls from the layer top down)
    float  DensityTileSize;   // world extent tiled by the density texture (x / z)
    float3 SunIrradiance;     // sun radiance (TOA spectrum * color * intensity)
    float  DensityFrequency;  // base lattice cells across the texture (x / z); octaves double it
    float  DensityScale;      // global density multiplier
    uint   DensitySeed;       // noise seed offset
    float  HeightFloor;       // cloud layer base height (world Y)
    float  HeightCeil;        // cloud layer top height
    float  Coverage;          // global coverage multiplier [0, 1]
    float  CoverageMapScale;  // world extent tiled by the CPU coverage map
    uint   UseCoverageMap;    // sample the CPU coverage map
    uint   DensityOctaves;    // Worley octaves combined at march time (1..3)
    uint   MarchSteps;        // max ray march steps
    uint   DebugMode;         // 0 normal, 1 density, 2 transmittance, 3 density slice
    float  Extinction;        // extinction coefficient per unit density (1/m)
    float  Powder;            // Wrenninge hook: tau falloff a in exp(-tau*a); 0 = off
    float  DebugSliceHeight;  // density slice debug height (world Y)
    uint   DensityRes;        // density texture resolution (per axis)
    float  DetailTileSize;    // world extent tiled by the 64^3 detail texture (all axes)
    float  DetailErosion;     // detail erosion amount subtracted from shape density
    uint   UseDetail;         // sample the detail erosion texture
    uint   DetailRes;         // detail texture resolution (per axis)
    float  CoverageDriftScale; // coverage drift (density modulation) world scale (m)
    uint   UsePWShape;        // channel A holds Perlin-Worley (M-4) instead of clustering
    uint   UseCumulusProfile; // prototype asymmetric profile + per-cloud top (M-2)
    uint   CoverageSeed;      // march-time coverage field seed (drift seed = seed + 31)
    // --- lighting / temporal extensions ---
    float  PhaseG;            // HG phase function anisotropy g
    float  Ambient;           // ambient/sky scattering term [0,1]
    float  TemporalAlpha;     // current-frame blend weight for temporal accumulation
    uint   TemporalReset;     // 1 = reset history this frame
    uint   HalfFilmDimensions_X; // half-resolution film width
    uint   HalfFilmDimensions_Y; // half-resolution film height
    // --- self-shadowing / multi-scatter light extensions ---
    uint   LightSteps;        // light-direction march sample count (0 = vertical approximation)
    float  LightStepSize;     // light-march step length (m)
    float  LightIntensity;    // global sun in-scatter brightness multiplier
    float  TemporalForceBlend; // DEBUG: override temporal history weight (-1 = off)
    float  ConeMipScale;       // Wrenninge hook: 2nd-order octave weight; 0 = off
    // --- sparse sampling / wind advection (Nubis 1/16 temporal reconstruction) ---
    float3 WindVelocityWorld;  // global cloud advection velocity (m/s); 0 = static
    float  WindDeltaTime;      // frame delta time (s) for reprojection offset
    float  CoverageExtent;     // world extent (m) tiled by the baked coverage map
    uint   CoverageRes;        // baked coverage map resolution (per axis)
    uint   AuthoredCoverageMap; // 1 = an authored map owns coverage mip 0 (bake writes aux only)
    uint   AmbientFlags;       // bit0: ambient integrates the sky cube; bit1: veil occlusion shape
    float  CoverageBias;       // additive coverage-envelope offset (extends r.cloud.density.coverage:
                               // ~-0.6 = empty sky, ~+0.5 = full overcast; 0 = no change)
    float  LightStepGrowth;    // light-march geometric step growth (1 = uniform steps)
    float  LightMipClamp;      // max density mip sampled by the light march (large = off)
    // --- high band (cirrus family): thin 2D slab at ~9-11 km, baked 2D field ---
    float  HighBandPad0;     // cbuffer alignment: float3 below must not straddle a 16B slot
    float3 SunIrradianceHigh;  // sun irradiance at the high-band mid altitude (less haze)
    float  HighBandExtent;     // world extent (m) tiled by the baked high-band map
    float  HighBandFloor;      // high band base height (world Y)
    float  HighBandCeil;       // high band top height
    float  HighBandDensityScale; // high-band density multiplier (cirrus tau << cumulus)
    float  HighBandDetailStrength; // cirrocumulus detail erosion strength
    float  HighBandCcAmount;   // cirrocumulus amount [0,1] (0 = off; march-time, no rebake)
    float  HighBandCiAmount;   // cirrus amount [0,1] (0 = off)
    float  HighBandMinStep;    // in-band march min step (m): the 2D field is smooth
    uint   HighBandSeed;       // high-band bake noise seed
    // --- multi-scatter source mode (Schneider octave series vs fitted LUT) ---
    uint   MsMode;           // 0 = fitted CloudLightingLUT tap (default), 1 = analytic octave series
    uint   MsOctaves;        // series mode: scattering orders k = 1..N summed (1..4)
    float  MsAttenuation;    // series mode: per-order extinction falloff a (order k sees exp(-tau * a^k))
    float  MsContribution;   // series mode: per-order energy weight c (order k carries c^k)
    float  MsEccentricity;   // series mode: per-order phase falloff (order k phase g * e^k)
    // --- per-band phase model (water low band / ice high band dual-lobe HG) ---
    float  PhaseGBack;         // water (low band) backward-lobe g
    float  PhaseBackWeight;    // water backward-lobe mixture weight [0,1] (0 = legacy single lobe)
    float  PhaseGIce;          // ice (high band) forward-lobe g (narrow diffraction peak)
    float  PhaseGIceBack;      // ice broad-base-lobe g (halo plateau)
    float  PhaseIceBackWeight; // ice broad-base mixture weight [0,1]
    // --- cloud-type morphing (stratus <-> cumulus <-> Cb) ---
    // Coverage map G channel = cloud type in [0,1] (0 = stratus, 0.5 = cumulus = legacy
    // shape, 1 = Cb). TypeStrength scales the morph amount; 0 reproduces the legacy
    // (type-agnostic) density field bit-exactly (every morph multiplies by exactly 1).
    float  TypeStrength;       // [0,2], default 1
    // --- slab-MC side-entry blend (MsMode 2) ---
    // Scales the sun-elevation-driven share (cz/(sy+cz)) of the vertical-wall side-entry
    // MC table blended into the top-entry slab table at LUT bake time. 0 = legacy
    // top-only table (bit-exact); 1 = projected-area blend of a convex cloud body.
    float  MsSideWeight;       // [0,2], default 1
    float  CloudDetailInvertRate; // detail-carve inversion rate; 10 = legacy
    float  MsPhaseG;           // multi-scatter phase anisotropy; 0 = legacy isotropic
    float  SilverLiningG;      // silver-lining spike lobe g; 0 = legacy (no spike)
    float  SilverLiningWeight; // spike share of the forward lobe
    float  EdgeGate;           // coverage-edge soft-gate width; 0.04 = legacy
    float  FringeErosion;      // erosion floor at the cloud fringe; 0.15 = legacy
    float  UpscaleColorSigma;  // bilateral upscale color-sigma floor; 0.5 = legacy
    float  HighBandShear;      // high-band altitude shear; 0 = legacy
    uint   HighBandDetailOctaves; // cirrus fine-detail octaves in the bake; 0 = legacy
    int    HighBandWindShear;  // integer lattice shear (wind-aligned fibers); 0 = legacy
    float  HighBandBaseCells;  // base lattice cells per tile; 6 = legacy
    float  HighBandDetailCells; // detail lattice cells per tile; 24 = legacy
    float  HighBandShearVary;   // meandering altitude-shear direction amount; 0 = fixed
    float  HighBandContrast;    // bake-time field contrast expansion; 1 = legacy
    float  HighBandWarp;        // bake-time curl-warp magnitude; 1.2 = legacy
};
ConstantBuffer<CloudParameters> Cloud;

Texture3D<float4>  CloudDensity;         // 128^3 world-tiling shape noise (RGBA: warped Worley 1/2/4 + clustering)
Texture3D<float4>  CloudDetail;          // 64^3 high-frequency Worley detail (RGBA, octaves 1/2/4/8) for edge erosion
Texture2D<float4>  CloudCoverageMap;     // CPU weather map: R = coverage, G = cloud type
Texture2D<float4>  CloudAuxField;        // baked per-position 2D fields (BakeCloudCoverage):
                                         // R = base altitude offset (+-300 m), G = cloud-top
                                         // modulator n (0.85 + 0.30 n), B = shape variation,
                                         // A = vertical shape warp (+-0.5)
Texture2D<float4>  CloudHighBand;        // baked cirrus-family 2D slab field (BakeCloudHighBand):
                                         // R = cirrocumulus cell base, G = cirrus streak base,
                                         // B = coverage patches, A = cc detail erosion

// ------------------------------------------------------------------
// Per-band dual-lobe phase — the medium's ANGULAR scattering description. Although this
// header otherwise holds no lighting models, the phase is a MEDIUM property: the screen
// march shades with it and the reference path tracer both evaluates (NEE) and samples
// (direction continuation) this exact same function.
//   Water droplets (low band): forward lobe PhaseG + backward lobe PhaseGBack (the HZD
//     dual-HG — lifts back-lit bodies, rounds out the silver lining).
//   Ice crystals (high band): a narrow forward diffraction peak (PhaseGIce) over a broad
//     still-forward base lobe (PhaseGIceBack — the halo plateau of hexagonal columns).
// Standard-HG convention: cos_theta = +1 is FORWARD scatter (view direction aligned with
// the light travel direction — the glare geometry; the march passes
// dot(view_dir, -SunDirection)).
// Degenerate parameters (PhaseBackWeight = 0, PhaseGIce = PhaseG, PhaseIceBackWeight = 0)
// reproduce the legacy single-lobe HG(PhaseG) for both bands.
float CloudPhaseHG (float cos_theta, float g) {
    float g2 = g * g;
    float denom = 1.0f + g2 - 2.0f * g * cos_theta;
    return (1.0f - g2) / (4.0f * 3.14159265f * max(denom * sqrt(denom), 1e-8f));
}

// The band's lobe triple (forward g, backward/base g, base weight). pos_y selects the band
// (same HighBandFloor split as the density / irradiance paths).
void GetCloudPhaseLobes (float pos_y, out float g_fwd, out float g_back, out float w_back) {
    bool ice = pos_y >= Cloud.HighBandFloor;
    g_fwd = ice ? Cloud.PhaseGIce : Cloud.PhaseG;
    g_back = ice ? Cloud.PhaseGIceBack : Cloud.PhaseGBack;
    w_back = saturate(ice ? Cloud.PhaseIceBackWeight : Cloud.PhaseBackWeight);
}

float EvaluateCloudPhase (float cos_theta, float pos_y) {
    float g_fwd, g_back, w_back;
    GetCloudPhaseLobes(pos_y, g_fwd, g_back, w_back);
    float p_fwd = CloudPhaseHG(cos_theta, g_fwd);
    // [SILVER LINING] HG has no narrow forward peak, so a back-lit cloud rim never lights
    // up (at the user's view cos_theta = 0.9875, 9 deg off the sun, our phase is 4.3x
    // dimmer than Photon's). Photon's clouds_phase_single max()es a narrow Klein-Nishina
    // spike with a broad HG lobe — max() (not a sum) keeps the peak from double-counting
    // and hands over smoothly around cos ~0.97.
    // We use a NORMALIZED MIXTURE instead of max(): f = w*HG(g_sl) + (1-w)*HG(g_fwd), both
    // lobes HG, weights summing to 1. Same forward-peak effect, but it stays a true phase
    // function (sphere integral 1) AND is exactly sampleable by the reference path tracer's
    // HG mixture sampler — max() is not, and an unmatched sampler would bias the PT that we
    // use as ground truth. SilverLiningG <= 0 disables the term (bit-exact).
    if (Cloud.SilverLiningG > 0.0f) {
        float w_sl = saturate(Cloud.SilverLiningWeight);
        p_fwd = w_sl * CloudPhaseHG(cos_theta, Cloud.SilverLiningG) + (1.0f - w_sl) * p_fwd;
    }
    // lerp(a, b, 0) is exactly a in IEEE float, so the degenerate water path stays
    // bit-identical to the legacy single-lobe HG.
    return lerp(p_fwd, CloudPhaseHG(cos_theta, g_back), w_back);
}

// ------------------------------------------------------------------
// Periodic Worley (cellular) noise
float HashToUnit (uint h) {
    return float(h & 0x00FFFFFF) / float(0x00FFFFFF);
}

float WorleyShape (float3 p, float3 cells) {
    float3 cell = floor(p);
    float3 f = frac(p);
    float best_sq = 1e6f;
    [unroll]
    for (int dz = -1; dz <= 1; dz++) {
        [unroll]
        for (int dy = -1; dy <= 1; dy++) {
            [unroll]
            for (int dx = -1; dx <= 1; dx++) {
                float3 offset = float3(dx, dy, dz);
                float3 neighbor = cell + offset;
                // Mathematical modulo into [0, cells) - negative indices must wrap.
                float3 wrapped = neighbor - floor(neighbor / cells) * cells;
                uint h0 = pcgHash(uint3(wrapped));
                uint h1 = pcgHash(uint3(h0, h0, h0));
                uint h2 = pcgHash(uint3(h1, h1, h1));
                float3 feature = offset + float3(HashToUnit(h0), HashToUnit(h1), HashToUnit(h2));
                float3 d = feature - f;
                best_sq = min(best_sq, dot(d, d));
            }
        }
    }
    return saturate(1.0f - sqrt(best_sq));
}

// Perlin-Worley noise (Schneider, SIGGRAPH 2015): Perlin-style trilinear blend of
// gradients pointing at the nearest Worley feature point per lattice corner.
float PerlinWorleyPeriodic (float3 p, float3 cells, uint seed) {
    float3 cell = floor(p);
    float3 f = p - cell;
    float3 u = f * f * f * (f * (f * 6.0f - 15.0f) + 10.0f);
    float result = 0.0f;
    [unroll]
    for (int k = 0; k < 2; k++) {
        [unroll]
        for (int j = 0; j < 2; j++) {
            [unroll]
            for (int i = 0; i < 2; i++) {
                float3 corner = cell + float3(i, j, k);
                float3 feature = 0.0f;
                float best_sq = 1e30f;
                [unroll]
                for (int dz = -1; dz <= 1; dz++) {
                    [unroll]
                    for (int dy = -1; dy <= 1; dy++) {
                        [unroll]
                        for (int dx = -1; dx <= 1; dx++) {
                            float3 wcell = cell + float3(i + dx, j + dy, k + dz);
                            float3 wrapped = wcell - floor(wcell / cells) * cells;
                            uint3 s = uint3(seed, seed + 0x9E3779B9u, seed + 0x85EBCA6Bu);
                            uint h0 = pcgHash(uint3(wrapped) ^ s);
                            uint h1 = pcgHash(uint3(h0, h0, h0) ^ s);
                            uint h2 = pcgHash(uint3(h1, h1, h1) ^ s);
                            float3 fp = wcell + float3(HashToUnit(h0), HashToUnit(h1), HashToUnit(h2));
                            float3 d = fp - corner;
                            float d2 = dot(d, d);
                            if (d2 < best_sq) { best_sq = d2; feature = fp; }
                        }
                    }
                }
                float3 grad = normalize(feature - corner);
                float3 off = f - float3(i, j, k);
                float w = (i == 0 ? 1.0f - u.x : u.x)
                        * (j == 0 ? 1.0f - u.y : u.y)
                        * (k == 0 ? 1.0f - u.z : u.z);
                result += dot(grad, off) * w;
            }
        }
    }
    return result;
}

// Periodic trilinear value noise (quintic fade): the warp / clustering workhorse.
// Each lattice corner wraps mod `cells` per axis independently, so the noise tiles
// with exactly that period.
uint CornerHash (float3 i0, float3 cells, uint3 offset) {
    float3 c = i0 + float3(offset);
    c = c - floor(c / cells) * cells;
    return pcgHash(uint3(c));
}

float PValueNoise (float3 p, float3 cells) {
    float3 i0 = floor(p);
    float3 f = p - i0;
    float3 u = f * f * f * (f * (f * 6.0f - 15.0f) + 10.0f);

    float c000 = HashToUnit(CornerHash(i0, cells, uint3(0, 0, 0)));
    float c100 = HashToUnit(CornerHash(i0, cells, uint3(1, 0, 0)));
    float c010 = HashToUnit(CornerHash(i0, cells, uint3(0, 1, 0)));
    float c110 = HashToUnit(CornerHash(i0, cells, uint3(1, 1, 0)));
    float c001 = HashToUnit(CornerHash(i0, cells, uint3(0, 0, 1)));
    float c101 = HashToUnit(CornerHash(i0, cells, uint3(1, 0, 1)));
    float c011 = HashToUnit(CornerHash(i0, cells, uint3(0, 1, 1)));
    float c111 = HashToUnit(CornerHash(i0, cells, uint3(1, 1, 1)));

    return lerp(lerp(lerp(c000, c100, u.x), lerp(c010, c110, u.x), u.y),
                lerp(lerp(c001, c101, u.x), lerp(c011, c111, u.x), u.y), u.z);
}

// ------------------------------------------------------------------
// Prototype-aligned noise (march time, 1:1 with cloud_prototype/noise.py)
uint ProtoHash (int3 c, uint seed) {
    uint h = uint(c.x) * 374761393u + uint(c.y) * 668265263u + uint(c.z) * 1274126177u + seed;
    h = (h ^ (h >> 13u)) * 1103515245u;
    return h ^ (h >> 16u);
}

float ProtoRand1 (int3 c, uint seed) {
    return float(ProtoHash(c, seed)) / 4294967296.0f;
}

// Classic 12-gradient Perlin gradient term (prototype _grad3).
float ProtoGrad (uint h, float x, float y, float z) {
    uint g = h & 15u;
    if (g == 0u) return  x + y;
    if (g == 1u) return -x + y;
    if (g == 2u) return  x - y;
    if (g == 3u) return -x - y;
    if (g == 4u) return  x + z;
    if (g == 5u) return -x + z;
    if (g == 6u) return  x - z;
    if (g == 7u) return -x - z;
    if (g == 8u) return  y + z;
    if (g == 9u) return -y + z;
    if (g == 10u) return  y - z;
    if (g == 11u) return -y - z;
    if (g == 12u) return  y + x;
    if (g == 13u) return -y + z;
    if (g == 14u) return  y - x;
    return -y - z;
}

float ProtoPerlinCorner (int3 i0, int3 off, float3 f, uint seed) {
    return ProtoGrad(ProtoHash(i0 + off, seed), float(off.x) - f.x, float(off.y) - f.y, float(off.z) - f.z);
}

// 3D gradient Perlin, ~[-0.85, 0.85] (prototype perlin3: quintic fade, 12 gradients,
// 0.85 normalization). Non-periodic: the march-time coverage drift field spans an
// unbounded world; the baked shape texture uses the periodic Worley / value noise above.
float ProtoPerlin3 (float3 p, uint seed) {
    int3 i0 = int3(floor(p));
    float3 f = p - float3(i0);
    float3 u = f * f * f * (f * (f * 6.0f - 15.0f) + 10.0f);
    float v000 = ProtoPerlinCorner(i0, int3(0, 0, 0), f, seed);
    float v100 = ProtoPerlinCorner(i0, int3(1, 0, 0), f, seed);
    float v010 = ProtoPerlinCorner(i0, int3(0, 1, 0), f, seed);
    float v110 = ProtoPerlinCorner(i0, int3(1, 1, 0), f, seed);
    float v001 = ProtoPerlinCorner(i0, int3(0, 0, 1), f, seed);
    float v101 = ProtoPerlinCorner(i0, int3(1, 0, 1), f, seed);
    float v011 = ProtoPerlinCorner(i0, int3(0, 1, 1), f, seed);
    float v111 = ProtoPerlinCorner(i0, int3(1, 1, 1), f, seed);
    // Trilinear interpolation with correct axis/weight pairing (a y/z weight swap here
    // made the field C0-discontinuous across integer y/z).
    float x00 = lerp(v000, v100, u.x); // z=0, y=0
    float x10 = lerp(v010, v110, u.x); // z=0, y=1
    float y0  = lerp(x00, x10, u.y);   // z=0 plane
    float x01 = lerp(v001, v101, u.x); // z=1, y=0
    float x11 = lerp(v011, v111, u.x); // z=1, y=1
    float y1  = lerp(x01, x11, u.y);   // z=1 plane
    return lerp(y0, y1, u.z) * 0.85f;
}

// 2D Perlin FBM ~[0, 1] (coverage drift field; prototype fbm_perlin2).
float FBMPerlin2 (float2 p, uint seed, int octaves) {
    float sum = 0.0f, norm = 0.0f, amp = 0.5f;
    for (int o = 0; o < octaves; o++) {
        sum += amp * ProtoPerlin3(float3(p, 0.0f), seed + uint(o * 7919));
        norm += amp;
        amp *= 0.5f;
        p *= 2.0f;
    }
    return sum / norm * 0.5f + 0.5f;
}

// Periodic gradient Perlin (prototype perlin3): lattice corners wrap mod `period` per axis
// so the noise tiles with exactly that period; `period` must be an integer cell count.
// (Defined before the coverage field so both it and BakeCloudDensity can call it.)
float ProtoPerlin3Periodic (float3 p, uint seed, float3 period) {
    int3 i0 = int3(floor(p));
    float3 f = p - float3(i0);
    float3 u = f * f * f * (f * (f * 6.0f - 15.0f) + 10.0f);
    float corners[8];
    [unroll]
    for (int k = 0; k < 2; k++) {
        [unroll]
        for (int j = 0; j < 2; j++) {
            [unroll]
            for (int i = 0; i < 2; i++) {
                float3 c = float3(i0 + int3(i, j, k));
                c = c - floor(c / period) * period; // lattice wrap (tile period)
                corners[i + j * 2 + k * 4] = ProtoGrad(
                    ProtoHash(int3(c), seed), float(i) - f.x, float(j) - f.y, float(k) - f.z);
            }
        }
    }
    // Trilinear with correct axis/weight pairing (see ProtoPerlin3 for the bug this
    // fixes: swapping y/z weights makes the field C0-discontinuous across integer y/z).
    float x00 = lerp(corners[0], corners[1], u.x); // z=0, y=0
    float x10 = lerp(corners[2], corners[3], u.x); // z=0, y=1
    float y0  = lerp(x00, x10, u.y);               // z=0 plane
    float x01 = lerp(corners[4], corners[5], u.x); // z=1, y=0
    float x11 = lerp(corners[6], corners[7], u.x); // z=1, y=1
    float y1  = lerp(x01, x11, u.y);               // z=1 plane
    return lerp(y0, y1, u.z) * 0.85f;
}

// Periodic 2D gradient-Perlin FBM ~[0,1] over [0, cells]. `cells` is the integer base
// lattice count per axis (one tile); each octave doubles frequency AND period so the whole
// FBM tiles exactly once per tile. Periodic replacement for the non-periodic FBMPerlin2.
float FBMPerlin2Periodic (float2 p, float cells, uint seed, int octaves) {
    float sum = 0.0f, norm = 0.0f, amp = 0.5f;
    for (int o = 0; o < octaves; o++) {
        float mult = exp2(float(o));
        float cells_o = cells * mult;
        sum += amp * ProtoPerlin3Periodic(float3(p * mult, 0.0f), seed + uint(o * 7919),
                                          float3(cells_o, cells_o, cells_o));
        norm += amp;
        amp *= 0.5f;
    }
    return sum / norm * 0.5f + 0.5f;
}

// saturate((x - a) / (b - a)) — the linear_step of the shader-pack recipes.
float LinearStep (float a, float b, float x) { return saturate((x - a) / max(b - a, 1e-6f)); }

// 2D curl of a periodic gradient-Perlin potential (central differences, bake-time only):
// a divergence-free warp field — the cirrus / cirrocumulus fibrous-streak signature
// (Photon: curl2D of iq gradient noise). p and the return value are in lattice units.
float2 Curl2D (float2 p, float cells, uint seed) {
    const float e = 0.35f; // finite-difference offset (lattice units)
    float3 per = float3(cells, cells, cells);
    float nx1 = ProtoPerlin3Periodic(float3(p + float2(e, 0.0f), 0.0f), seed, per);
    float nx0 = ProtoPerlin3Periodic(float3(p - float2(e, 0.0f), 0.0f), seed, per);
    float nz1 = ProtoPerlin3Periodic(float3(p + float2(0.0f, e), 0.0f), seed, per);
    float nz0 = ProtoPerlin3Periodic(float3(p - float2(0.0f, e), 0.0f), seed, per);
    return float2(nz1 - nz0, -(nx1 - nx0)) / (2.0f * e);
}

// Periodic 2D Worley F1 (tiles with integer `cells` per axis). Returns the F1 distance
// and the hash id of the nearest cell.
void Worley2DF1Periodic (float2 p, float2 cells, uint seed, out float f1, out uint cell_id) {
    float2 cell = floor(p);
    float2 f = frac(p);
    float best_sq = 1e30f;
    cell_id = 0u;
    [unroll]
    for (int dy = -1; dy <= 1; dy++) {
        [unroll]
        for (int dx = -1; dx <= 1; dx++) {
            float2 neighbor = cell + float2(dx, dy);
            float2 wrapped = neighbor - floor(neighbor / cells) * cells;
            uint h0 = pcgHash(uint3(uint2(int2(wrapped)), seed));
            uint h1 = pcgHash(uint3(h0, h0, h0));
            float2 feature = float2(dx, dy) + float2(HashToUnit(h0), HashToUnit(h1));
            float2 d = feature - f;
            float d2 = dot(d, d);
            if (d2 < best_sq) {
                best_sq = d2;
                cell_id = pcgHash(uint3(h0, h0, seed ^ 0x5F3759DFu));
            }
        }
    }
    f1 = sqrt(best_sq);
}

void EvaluateCoverageField (float2 xz, out float cov, out uint cell_id, out float cloud_type) {
    // Coverage field: a discrete Worley patch envelope (where clouds form) driven
    // primarily by thresholded patch-scale Perlin iso-contours.
    float tile = Cloud.CoverageExtent;

    // Integer lattice cell counts per tile, snapped from the CVar feature scales. The
    // feature scale only sets the cell count; sampling below always spans exactly `cells`
    // over [0, tile), which is what guarantees the wrap is seamless.
    int worley_cells = max(int(round(tile / max(Cloud.CoverageMapScale, 1.0f))), 2);
    float wc = float(worley_cells);
    float drift_cells = max(round(tile / max(Cloud.CoverageDriftScale, 1.0f)), 1.0f);
    float patch_cells = max(round(tile / max(Cloud.CoverageMapScale / 1.7f, 1.0f)), 1.0f);

    // Worley patch cell space (spans exactly [0, wc] over the tile). Domain warp is
    // periodic Perlin at the same cell scale; the two axes use different seeds (no
    // non-integer offset — that would break tiling).
    float2 wuv = xz / tile * wc;
    float2 warp_off;
    warp_off.x = FBMPerlin2Periodic(wuv, wc, Cloud.CoverageSeed + 911u, 3) - 0.5f;
    warp_off.y = FBMPerlin2Periodic(wuv, wc, Cloud.CoverageSeed + 977u, 3) - 0.5f;
    float f1;
    Worley2DF1Periodic(wuv + warp_off * 1.2f, wc.xx, Cloud.CoverageSeed, f1, cell_id);
    float cell = 1.0f - f1;  // kept only for cell_id + a mild discrete boost

    // Broad drift (km scale): modulates cloud CLUSTER density (where decks form), but is
    // NOT the silhouette driver — too broadband alone, it connects everything into a sheet.
    float drift = FBMPerlin2Periodic(xz / tile * drift_cells, drift_cells, Cloud.CoverageSeed + 31u, 4) - 0.5f;
    // Patch-scale Perlin (PRIMARY silhouette driver): its iso-contours are irregular, so
    // thresholding it carves discrete, organic-edged cloud bodies — NOT circular Worley
    // domes. Higher octave count gives enough high-frequency detail for varied outlines.
    float patch = FBMPerlin2Periodic(xz / tile * patch_cells, patch_cells, Cloud.CoverageSeed + 71u, 4) - 0.5f;

    // Patch-scale Perlin PRIMARY silhouette: thresholding its irregular iso-contours carves
    // discrete, organic-edged cloud bodies. The bias shifts the threshold (coverage amount).
    float cov_bias = (saturate(Cloud.Coverage) - 0.30f) * 0.9f + Cloud.CoverageBias;
    float envelope = patch + 0.35f * drift + 0.20f * cell + cov_bias;
    cov = smoothstep(0.10f, 0.40f, envelope);
    cov = saturate(cov);

    // Cloud type (coverage map G channel): a convective-instability proxy. Where the
    // patch-scale Perlin dominates the broad drift, active updraft cores grow into
    // towering Cb (type -> 1); broad drift-dominated decks stay stratus (type -> 0);
    // the mid range is ordinary cumulus (type ~ 0.5 = legacy shape). A per-cell hash
    // jitter keeps neighboring cells from collapsing onto one morphological class.
    float instability = patch - 0.5f * drift;
    float cell_jitter = (HashToUnit(cell_id ^ 0xA53A9D1Bu) - 0.5f) * 0.25f;
    cloud_type = saturate(smoothstep(-0.15f, 0.25f, instability) + cell_jitter);
}

// ------------------------------------------------------------------
// March-time density composition
// Nubis remap: linear remap of v from [in_min, in_max] to [out_min, out_max], clamped.
float remap (float v, float in_min, float in_max, float out_min, float out_max) {
    return out_min + saturate((v - in_min) / max(in_max - in_min, 1e-5f)) * (out_max - out_min);
}

// Cumulus height gradient: flat base + height-decaying taper (下宽上窄), whose SHAPE varies
// per cloud via `shape_var` (round domes vs tapered towers).
float CumulusHeightGradientVarying (float h, float top_frac, float shape_var) {
    // Crisper base ramp (3.5% of the layer ~ 70 m): the condensation level is sharp.
    float bottom    = smoothstep(0.0f, 0.035f, h);
    float nh        = saturate(h / max(top_frac, 0.05f));
    // Dome start varies with shape_var: round -> more tapered.
    float dome_start = lerp(0.55f, 0.75f, shape_var);
    float dome      = 1.0f - smoothstep(dome_start, 1.0f, nh);
    return bottom * dome;
}

// Coarse LOD density: thresholded coverage × height gradient, used by the cone/mip LOD
// early-out (lod_factor >= 0.99). Applies the SAME height contraction as the full path
// (EvaluateCloudDensity stage 3) so far clouds keep the narrow-top silhouette. type_m is
// the cloud-type morph amount (Cb side keeps dense cores aloft), mirrored from the caller.
float CoarseLodDensity (float coverage, float height_frac, float top_frac, float shape_var, float type_m = 0.0f) {
    float nh_c = saturate(height_frac / max(top_frac, 0.05f));
    float contract_floor = lerp(0.35f, 0.65f, saturate(max(type_m, 0.0f)));
    float cov_eff = coverage * lerp(1.0f, contract_floor, nh_c * nh_c);
    float thresholded = saturate((2.0f * cov_eff - 1.0f) / max(cov_eff, 1e-4f));
    return thresholded * CumulusHeightGradientVarying(height_frac, top_frac, shape_var);
}

// Combine the baked channels: warped Worley octaves with decreasing weights, carved by
// the clustering channel.
float CombineShapeDensity (float4 shape) {
    float3 w = float3(0.625f, 0.25f, 0.125f);
    if (Cloud.DensityOctaves < 2) w.y = 0.0f;
    if (Cloud.DensityOctaves < 3) w.z = 0.0f;
    float base = saturate(dot(shape.rgb, w) / (w.x + w.y + w.z));

    float clustering = saturate(shape.a * 1.6f - 0.3f);
    return base * lerp(1.0f, clustering, 0.55f);
}

// Perlin-Worley shape combine (prototype stage P1-1 / GPU Pro 7): channel A is the
// Perlin-Worley base, remapped by the Worley fBm (low_fbm boosts the dense core).
float CombineShapePerlinWorley (float4 shape) {
    float3 w = float3(0.625f, 0.25f, 0.125f);
    if (Cloud.DensityOctaves < 2) w.y = 0.0f;
    if (Cloud.DensityOctaves < 3) w.z = 0.0f;
    // low_fbm source = shape.rgb (center-high Worley octaves); shape.a = Perlin-Worley.
    float low_fbm = dot(shape.rgb, w);
    // pw_result (center-high) sets the body envelope; low_fbm boosts the dense core
    // (up to 2x at cloud centers) and leaves clearings near zero.
    float s = shape.a * lerp(0.5f, 1.0f, low_fbm);
    // pw window recalibrated for the periodic bake: s clusters ~[0.5, 0.95] at cloud
    float remapped = saturate((s - 0.42f) / (0.92f - 0.42f));
    return pow(remapped, 1.4f);
}

// The Worley octave mix is naturally bright; push contrast for an internal density gradient.
float ShapeContrast (float shape) {
    return saturate(smoothstep(0.35f, 1.05f, shape) * 1.15f); // higher lower-bound for internal density gradient
}

// Combine the four baked detail octave channels (same decreasing-weight scheme as the
// shape mix; all four octaves always contribute - the detail texture is tiny, so there
// is no cvar to gate them).
float CombineDetailDensity (float4 detail) {
    // All four octaves contribute; the previous 0.0 weight on W wasted the finest
    // erosion channel baked into the texture.
    float4 w = float4(0.5f, 0.25f, 0.15f, 0.1f);
    return saturate(dot(detail, w));
}

// ------------------------------------------------------------------
// HIGH BAND (cirrus family): thin 2D slab sampled from the baked CloudHighBand map
// (Photon planar-layer recipe, translated to a shared density field so the reference
// path tracer sees the same medium). Amounts/thresholds live at march time — changing
// weather amounts does NOT rebake the map.
float EvaluateHighBandDensity (float3 world, float density_mip) {
    if (world.y >= Cloud.HighBandCeil) return 0.0f;
    float cc_amt = Cloud.HighBandCcAmount, ci_amt = Cloud.HighBandCiAmount;
    if (cc_amt + ci_amt <= 1e-3f) return 0.0f;
    float h = (world.y - Cloud.HighBandFloor) / max(Cloud.HighBandCeil - Cloud.HighBandFloor, 1.0f);
    // [ALTITUDE SHEAR] The band is a 2D field; without shear the SAME pattern sits at every
    // altitude, so a grazing ray travels 1.8-2.7 pattern features vertically while the
    // field only varies horizontally — each cloud column projects to a long vertical streak
    // (measured: density correlates +0.99 between altitudes 800 m apart). Real cirrus and
    // altostratus are sheared by wind (the layers slide over each other), which is exactly
    // Photon's recipe (their detail octaves each advect 0.3*wind*age more than the last).
    // Displacing the sample coordinate horizontally by h * shear breaks the extrusion and
    // makes the slab read as a thin, layered sheet. 0 = legacy (bit-exact).
    float2 hb_uv = world.xz / Cloud.HighBandExtent;
    if (Cloud.HighBandShear != 0.0f) {
        // deterministic direction, magnitude in units of the band extent
        float2 shear_dir = float2(0.786f, 0.618f);
        // [ALIGN WITH THE FIBERS] The baked lattice shear elongates every feature along
        // the uv direction (1, -k). The altitude shear is what the ray INTEGRATES along,
        // so unless the two agree the integral runs across the fibers and smooths them
        // away (that mismatch made the wind-lattice build read as soft haze). Point the
        // altitude shear down the fiber direction.
        if (Cloud.HighBandWindShear != 0) {
            shear_dir = normalize(float2(1.0f, -float(Cloud.HighBandWindShear)));
        }
        // [MEANDERING WIND] A single global shear direction turns the altitude integral
        // into a directional filter: the sky fills with bands all parallel to that one
        // direction. Rotating the direction with a low-frequency field makes the fibers
        // meander (real cirrus winds are not uniform), which breaks the comb. Wavelength
        // ~30 km so the direction varies within one view. 0 = fixed direction (legacy).
        if (Cloud.HighBandShearVary > 0.0f) {
            float a = Cloud.HighBandShearVary
                    * sin(world.x * 2.1e-4f) * sin(world.z * 2.6e-4f + 1.3f) * 2.5f;
            float ca = cos(a), sa = sin(a);
            shear_dir = float2(shear_dir.x * ca - shear_dir.y * sa,
                               shear_dir.x * sa + shear_dir.y * ca);
        }
        hb_uv += Cloud.HighBandShear * h * shear_dir;
    }
    float4 hb = CloudHighBand.SampleLevel(LinearWrapSampler, hb_uv, density_mip);
    float hwin = 1.0f - abs(1.0f - 2.0f * h); // triangle window across the slab
    float d = 0.0f;
    if (cc_amt > 1e-3f) {
        // Cirrocumulus: patch gate -> coverage threshold -> sqr detail erosion (honeycomb
        // holes) -> pow4 grain contrast (only cell cores survive: "mackerel sky").
        float cov = 5.0f * LinearStep(0.25f, 0.9f, cc_amt * hb.b);
        float cc = LinearStep(1.0f - cov, 1.0f, hb.r);
        cc -= hb.a * Cloud.HighBandDetailStrength;
        float g = saturate(cc); g *= g; g *= g; // pow4
        d += 0.25f * g * hwin;
    }
    if (ci_amt > 1e-3f) {
        // Cirrus: soft threshold + cubic contrast + squared window (thin fibrous veils).
        // The 0.15 weight keeps the veil's column tau ~0.1-0.3 (cirrus is a wide thin
        // haze; cirrocumulus cells carry the peak tau instead).
        float ci = max(LinearStep(0.7f - ci_amt, 1.0f, hb.g), 0.0f);
        d += 0.15f * ci * ci * ci * hwin * hwin;
    }
    return d * Cloud.HighBandDensityScale;
}

// Compose the cloud density at a world position. Pipeline (Nubis, Schneider SIGGRAPH
// 2015): coverage early-out -> baked aux fields -> shape noise x height gradient ->
// coverage threshold with height contraction -> detail erosion.
float EvaluateCloudDensity (float3 world, float density_mip = 0.0f, bool skip_detail = false) {
    // Band dispatch by altitude BEFORE any texture fetch: the low-band coverage
    // early-out below must not suppress high-band clouds overhead, and the empty gap
    // between the bands must not pay for the 3D fetches. (Bit-identical to the single-band
    // path: CumulusHeightGradientVarying is exactly 0 beyond h in [0, 1], and the baked
    // aux base_offset reaches at most +-300 m.)
    if (world.y >= Cloud.HighBandFloor) return EvaluateHighBandDensity(world, density_mip);
    if (world.y > Cloud.HeightCeil + 300.0f) return 0.0f; // the gap between the bands
    // cells per texture period (x/z). Vertical: the shape texture's [0,1] in Y maps to the
    // FULL layer thickness, so the bake's 6 vertical cells span HeightCeil-HeightFloor
    // (no vertical wrap inside the cloud band).
    float cells_xz = clamp(round(Cloud.DensityFrequency), 4.0f, 32.0f);
    float layer_thick0 = max(Cloud.HeightCeil - Cloud.HeightFloor, 1e-4f);
    float3 tile_scale = float3(Cloud.DensityTileSize * cells_xz,
                               layer_thick0,
                               Cloud.DensityTileSize * cells_xz);

    // ---- coverage field: baked 2D weather map (one texture fetch replaces the
    // per-sample procedural coverage evaluation) ----
    float cov = saturate(Cloud.Coverage);
    float cloud_type = 0.5f; // cumulus (legacy shape) when coverage comes from the scalar cvar
    if (Cloud.UseCoverageMap != 0) {
        // R = coverage, G = cloud type (0 = stratus .. 0.5 = cumulus .. 1 = Cb). The
        // procedural bake (BakeCloudCoverage) derives G from the patch/drift instability;
        // an authored weather map owns both channels outright.
        float4 cov_tap = CloudCoverageMap.SampleLevel(LinearWrapSampler, world.xz / Cloud.CoverageExtent, 0);
        cov = cov_tap.r;
        cloud_type = cov_tap.g;
        // Cheap early-out (threshold 0.005): only genuinely-clear pixels skip the 3D
        // texture samples; the soft edge below keeps the [0, 0.04] band continuous.
        if (cov <= 0.005f) return 0.0f;
    }

    // ---- cone/mip LOD (from step size, see ComputeDensityConeMip) ----
    float lod_factor = saturate(density_mip / 3.0f);
    // Per-position 2D fields (base altitude offset, top modulator, shape variation,
    // vertical warp) come from ONE baked tap (CloudAuxField) — their analytic FBM form
    // cost ~14 Perlin octaves per density sample, the dominant march / path-tracer
    // expense. The warp is periodized at CoverageExtent by the bake.
    float4 aux = CloudAuxField.SampleLevel(LinearWrapSampler, world.xz / Cloud.CoverageExtent, 0);
    float base_offset = (aux.r - 0.5f) * 600.0f;   // +-300 m condensation-level variation
    float h_global = (world.y - Cloud.HeightFloor - base_offset) / layer_thick0;
    float top_frac  = lerp(0.10f, 0.55f, smoothstep(0.25f, 0.85f, cov)) * (0.85f + 0.30f * aux.g);
    float shape_var = aux.b;

    // Cloud-type morph amount in [-1, 1] (stratus .. Cb). TypeStrength = 0 (or type = 0.5)
    // makes every morph below multiply/divide by exactly 1 -> the bit-exact legacy
    // (type-agnostic) density field, which is also what the reference path tracer sees.
    float type_m = (cloud_type - 0.5f) * 2.0f * Cloud.TypeStrength;
    // Top height: stratus decks stay thin and flat, Cb columns tower toward the layer top.
    top_frac *= 1.0f + type_m * (type_m >= 0.0f ? 0.75f : 0.7f);
    float nh_cloud = saturate(h_global / max(top_frac, 0.05f));

    // Pure coarse early-out: skip ALL 3D texture sampling for far samples.
    if (Cloud.UsePWShape != 0 && Cloud.UseCumulusProfile != 0 && lod_factor >= 0.99f) {
        return CoarseLodDensity(cov, h_global, top_frac, shape_var, type_m) * Cloud.DensityScale;
    }

    // ---- shape noise (baked; octave weights applied at march time) ----
    float3 shape_uv = world / tile_scale;
    shape_uv.y += (aux.a - 0.5f) * 0.04f; // ~4% of the layer — vertical variety, flat base kept
    // Cb anvil: lower the horizontal shape frequency toward the top so the crown spreads
    // sideways (a divide by exactly 1 on the stratus/legacy side is bit-identical).
    shape_uv.xz /= 1.0f + max(type_m, 0.0f) * 1.2f * smoothstep(0.45f, 1.0f, nh_cloud);

    float4 shape4 = CloudDensity.SampleLevel(LinearWrapSampler, shape_uv, density_mip);
    float density;

    if (Cloud.UsePWShape != 0 && Cloud.UseCumulusProfile != 0) {
        // ====================================================================
        // NUBIS DENSITY PIPELINE (Schneider, SIGGRAPH 2015).

        // Billowy dilation weights lean on the BASE Worley octave for rounder, larger
        // billows (the old fine-leaning 0.28/0.36/0.36 made every cloud equally lumpy).
        float3 worley_w = float3(0.50f, 0.30f, 0.20f);
        float worley_fbm = dot(shape4.rgb, worley_w);
        float base = remap(shape4.a, worley_fbm - 1.0f, 1.0f, 0.0f, 1.0f);

        // (2) Cumulus height gradient with per-cloud top (big domes vs short clouds).
        float hg = CumulusHeightGradientVarying(h_global, top_frac, shape_var);
        base *= hg;

        // (3) Coverage threshold with HEIGHT CONTRACTION (下宽上窄 + cauliflower tops).
        // Cb morph: the contraction floor rises so towering columns keep dense cores
        // aloft instead of tapering to cauliflower puffs.
        float contract_floor = lerp(0.35f, 0.65f, saturate(max(type_m, 0.0f)));
        float cov_eff = cov * lerp(1.0f, contract_floor, nh_cloud * nh_cloud);
        float full_density;
        if (Cloud.UseCoverageMap != 0) {
            full_density = remap(base, 1.0f - cov_eff, 1.0f, 0.0f, 1.0f);
            // SOFT coverage edge (replaces the old hard `cov <= 0.02 -> 0`): a smoothstep
            // ramp keeps the density CONTINUOUS across the clearing boundary so jittered
            // edge samples no longer binary-jump between 0 and the remap output.
            full_density *= smoothstep(0.0f, Cloud.EdgeGate, cov);
        } else {
            full_density = base * cov;
        }

        // (4) Detail erosion: Worley fBm, INVERTED near the base (HZD form), scaled up
        // with height and gated off at the flat base. skip_detail: light-march samples
        // integrate over cells >> the detail wavelength — erosion averages out there.
        if (Cloud.UseDetail != 0 && !skip_detail && full_density > 0.0f) {
            float3 detail_coord = world / Cloud.DetailTileSize;
            float4 detail4 = CloudDetail.SampleLevel(LinearWrapSampler, detail_coord, density_mip);
            float detail_fbm = dot(detail4.rgb, float3(0.625f, 0.25f, 0.125f));
            // detail_mod inverts below/above the condensation ramp so the base stays wispy
            // and the crown is carved. The legacy rate (h*10) completes the inversion at
            // h_global = 0.10, i.e. 200 m above the layer base — INSIDE a typical cloud
            // (median height ~330 m), so the carve flips sign in the middle of the body and
            // punches a hole through 20% of cloud columns (measured runs>1: 20.4% at rate 10
            // vs 1.0% at rate 4). Lower rates push the inversion higher; 10 = legacy.
            float detail_mod = lerp(detail_fbm, 1.0f - detail_fbm,
                                    saturate(h_global * Cloud.CloudDetailInvertRate));
            float erosion_scale = lerp(0.25f, 2.5f, smoothstep(0.10f, 0.85f, nh_cloud));
            float erosion = detail_mod * Cloud.DetailErosion * erosion_scale
                          * smoothstep(0.0f, 0.12f, h_global); // flat-base gate
            // Fringe-fade gate (2026-08-20): where the pre-erosion density is thin,
            // subtractive erosion (remap) carves THROUGH and shatters the region into
            // detached popcorn shreds hovering around cloud crowns. Scaling erosion down
            // at low density turns those fringes into continuous wispy veils instead;
            // thick cores keep the full carve.
            // EDGE LOOK: the 0.15 floor keeps only 15% of the carve at the fringe, so the
            // silhouette is a smooth blob boundary (an alpha-like fade) rather than the
            // ragged, eroded edge of a real cumulus. FringeErosion raises the floor toward
            // 1.0 so the detail carve reaches the boundary. 0.15 = legacy (bit-exact).
            erosion *= lerp(Cloud.FringeErosion, 1.0f, smoothstep(0.04f, 0.40f, full_density));
            // Cloud-type morph: Cb cores get a harder cauliflower carve, stratus decks
            // stay smooth (a multiply by exactly 1 on the legacy side is bit-identical).
            erosion *= 1.0f + type_m * 0.5f;
            full_density = remap(full_density, erosion, 1.0f, 0.0f, 1.0f);
        }

        density = full_density;
        if (density <= 0.0f) return 0.0f;
    } else {
        // ====================================================================
        // LEGACY PATH (A/B comparison): the previous multi-stage approach.
        float shape = Cloud.UsePWShape != 0
            ? CombineShapePerlinWorley(shape4)
            : ShapeContrast(CombineShapeDensity(shape4));

        float height_gradient;
        float h;
        if (Cloud.UseCumulusProfile != 0) {
            float top_noise = ProtoPerlin3Periodic(
                float3(world.x * 2.7f / Cloud.CoverageMapScale, 0.0f, world.z * 2.7f / Cloud.CoverageMapScale),
                Cloud.DensitySeed + 4000u,
                float3(2.7f, 1.0f, 2.7f)) * 0.5f + 0.5f;
            float local_top = 0.35f + 0.90f * top_noise;
            h = h_global / local_top;
            h = min(h, 1.5f);
            float bottom = smoothstep(0.0f, 0.08f, h);
            float top = 1.0f - smoothstep(0.55f, 1.1f, h);
            height_gradient = bottom * top;
            float width_noise = ProtoPerlin3Periodic(
                float3(world.x * 3.3f / Cloud.CoverageMapScale, (world.y - Cloud.HeightFloor) * 1.0f / layer_thick0, world.z * 3.3f / Cloud.CoverageMapScale),
                Cloud.DensitySeed + 3000u,
                float3(3.3f, 1.0f, 3.3f)) * 0.5f + 0.5f;
            float width_mod = 0.55f + 0.45f * width_noise;
            float h_factor = sin(3.14159f * min(h, 1.0f));
            float width_effect = 1.0f - (1.0f - width_mod) * (1.0f - h_factor);
            height_gradient *= width_effect;
        } else {
            h = h_global;
            height_gradient = smoothstep(0.0f, 0.25f, h) * (1.0f - smoothstep(0.55f, 1.0f, h));
        }
        density = shape * height_gradient;

        if (Cloud.UseCoverageMap != 0) {
            float thr_lo = saturate(1.0f - cov * 1.15f);
            float thr_hi = saturate(thr_lo + 0.35f);
            density = smoothstep(thr_lo, thr_hi, density);
            density *= smoothstep(0.0f, 0.04f, cov); // soft edge, same as the Nubis path
        } else {
            density *= cov;
        }

        if (Cloud.UseDetail != 0 && density > 0.0f) {
            // Detail erosion noise: sampled isotropically in world space (all axes use
            // the same detail tile size).
            float3 detail_coord = world / Cloud.DetailTileSize;
            float4 detail4 = CloudDetail.SampleLevel(LinearWrapSampler, detail_coord, density_mip);
            float hf = CombineDetailDensity(detail4);
            float modifier;
            float amount;
            if (Cloud.UseCumulusProfile != 0) {
                float base_boost = 1.0f - smoothstep(0.0f, 0.5f, h_global);
                modifier = (1.0f - hf) * (0.5f + 0.5f * base_boost);
                amount = modifier * Cloud.DetailErosion;
                amount *= saturate(1.0f - density * 0.8f);
            } else {
                float base_falloff = pow(saturate(1.0f - h_global), 1.5f);
                amount = Cloud.DetailErosion * (1.0f - hf) * (0.25f + 0.75f * base_falloff);
            }
            density = saturate((density - amount) / max(1.0f - amount, 1e-4f));
            density = pow(saturate(density), 0.95f);
        }
    }

    if (h_global <= 0.0f || h_global >= 1.0f) return 0.0f;
    // Density contrast push: sharpen the core/edge boundary (实芯虚边) — a solid core
    // with a thinner soft edge instead of uniformly fluffy cotton.
    density = pow(saturate(density), 1.4f);
    return density * Cloud.DensityScale;
}

// ------------------------------------------------------------------
// Screen-space ray march
bool IntersectCloudLayer (float3 ro, float3 rd, float floor_y, float ceil_y,
                          out float t_near, out float t_far) {
    bool inside = ro.y >= floor_y && ro.y <= ceil_y;
    t_near = t_far = 0.0f;
    if (inside) {
        // Camera inside the layer: march from the camera to the layer boundary.
        t_near = 0.0f;
        if (abs(rd.y) < 1e-6f) {
            t_far = kCloudMaxMarchDistance; // horizontal ray
        } else {
            float t_boundary = rd.y > 0.0f
                ? (ceil_y - ro.y) / rd.y
                : (floor_y - ro.y) / rd.y;
            t_far = min(t_boundary, kCloudMaxMarchDistance);
        }
        return true;
    }
    if (abs(rd.y) < 1e-6f) {
        return false; // horizontal ray below or above the layer
    }
    float t_floor = (floor_y - ro.y) / rd.y;
    float t_ceil = (ceil_y - ro.y) / rd.y;
    t_near = min(t_floor, t_ceil);
    t_far = max(t_floor, t_ceil);
    if (t_far < 0.0f) {
        return false; // layer entirely behind the camera
    }
    t_near = max(t_near, 0.0f);
    return t_far > t_near;
}

// Union-of-slabs intersection: band 0 = the cumulus slab [HeightFloor, HeightCeil],
// band 1 = the cirrus-family high band [HighBandFloor, HighBandCeil] (skipped when both
// amounts are ~0 — the single-band path then stays bit-identical). Fills up to two
// disjoint ascending [t0, t1) intervals and returns their count. Shared by the screen
// march AND the reference path tracer (both must see the same medium).
uint IntersectCloudBands (float3 ro, float3 rd, out float2 seg0, out float2 seg1) {
    seg0 = seg1 = float2(0.0f, 0.0f);
    uint n = 0;
    float tn, tf;
    if (IntersectCloudLayer(ro, rd, Cloud.HeightFloor, Cloud.HeightCeil, tn, tf)) {
        seg0 = float2(tn, tf); n = 1u;
    }
    if (Cloud.HighBandCcAmount + Cloud.HighBandCiAmount > 1e-3f
        && IntersectCloudLayer(ro, rd, Cloud.HighBandFloor, Cloud.HighBandCeil, tn, tf)) {
        // The low band sits below the high band, but rays from above (rare) reverse the
        // order; the callers march intervals in ascending t, so sort by entry.
        float2 hb = float2(tn, tf);
        if (n == 0u) { seg0 = hb; n = 1u; }
        else if (hb.x < seg0.x) { seg1 = seg0; seg0 = hb; n = 2u; }
        else { seg1 = hb; n = 2u; }
    }
    return n;
}

#endif // CLOUD_APPEARANCE_HLSL
