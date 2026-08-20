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

// March distance cap: the layer is horizontally unbounded, but the density field's
static const float kCloudMaxMarchDistance = 20000.0f;

struct CloudParameters {
    float3 SunDirection;      // toward the sun (light falls from the layer top down)
    float  DensityTileSize;   // world extent tiled by the density texture (x / z)
    float3 SunIrradiance;     // sun radiance (TOA spectrum * color * intensity)
    float  DensityFrequency;  // base lattice cells across the texture (x / z); octaves double it
    float  DensityTileSizeY;  // vertical world extent tiled by the density texture (y)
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
    float  Powder;            // powder effect strength (0 = off)
    float  DebugSliceHeight;  // density slice debug height (world Y)
    uint   DensityRes;        // density texture resolution (per axis)
    float  DetailTileSize;    // world extent tiled by the 64^3 detail texture (all axes)
    float  DetailErosion;     // detail erosion amount subtracted from shape density
    uint   UseDetail;         // sample the detail erosion texture
    uint   DetailRes;         // detail texture resolution (per axis)
    float  CoverageDriftScale; // coverage drift (density modulation) world scale (m)
    uint   UsePerCloudTop;    // derive the cloud top height per coverage patch
    uint   UsePWShape;        // channel A holds Perlin-Worley (M-4) instead of clustering
    uint   UseCumulusProfile; // prototype asymmetric profile + per-cloud top (M-2)
    uint   CoverageSeed;      // march-time coverage field seed (drift seed = seed + 31)
    // --- lighting / temporal extensions ---
    float  PhaseG;            // HG phase function anisotropy g
    float  Ambient;           // ambient/sky scattering term [0,1]
    uint   RenderScale;       // downsample factor (1/2/4)
    uint   TemporalEnable;    // 1 = run temporal accumulation pass
    float  TemporalAlpha;     // current-frame blend weight for temporal accumulation
    uint   TemporalReset;     // 1 = reset history this frame
    uint   HalfFilmDimensions_X; // half-resolution film width
    uint   HalfFilmDimensions_Y; // half-resolution film height
    // --- self-shadowing / multi-scatter light extensions ---
    uint   LightSteps;        // light-direction march sample count (0 = vertical approximation)
    float  LightStepSize;     // light-march step length (m)
    float  MultiScatter;      // multi-scattering ambient bounce strength [0,1]
    float  PowderFactor;      // Beer-Powder factor for the light term (0 disables)
    float  LightIntensity;    // global sun in-scatter brightness multiplier
    float  TemporalForceBlend; // DEBUG: override temporal history weight (-1 = off)
    float  ConeMipScale;       // cone/mip density sampling scale (0 = off)
    float  ConeMipMax;         // max density mip level for cone sampling
    // --- sparse sampling / wind advection (Nubis 1/16 temporal reconstruction) ---
    float3 WindVelocityWorld;  // global cloud advection velocity (m/s); 0 = static
    float  WindDeltaTime;      // frame delta time (s) for reprojection offset
    float  CoverageExtent;     // world extent (m) tiled by the baked coverage map
    uint   CoverageRes;        // baked coverage map resolution (per axis)
    uint   AuthoredCoverageMap; // 1 = an authored map owns coverage mip 0 (bake writes aux only)
    uint   AmbientFlags;       // bit0: ambient integrates the sky cube; bit1: veil occlusion shape
    float  CoverageBias;       // additive coverage-envelope offset (extends r.cloud.density.coverage:
                               // ~-0.6 = empty sky, ~+0.5 = full overcast; 0 = no change)
};
ConstantBuffer<CloudParameters> Cloud;

Texture3D<float4>  CloudDensity;         // 128^3 world-tiling shape noise (RGBA: warped Worley 1/2/4 + clustering)
Texture3D<float4>  CloudDetail;          // 64^3 high-frequency Worley detail (RGBA, octaves 1/2/4/8) for edge erosion
Texture2D<float4>  CloudCoverageMap;     // CPU weather map: R = coverage, G = cloud type
Texture2D<float4>  CloudAuxField;        // baked per-position 2D fields (BakeCloudCoverage):
                                         // R = base altitude offset (+-300 m), G = cloud-top
                                         // modulator n (0.85 + 0.30 n), B = shape variation,
                                         // A = vertical shape warp (+-0.5)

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

// Perlin-Worley noise (Schneider, SIGGRAPH 2015): Perlin's smooth lattice interpolation,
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
                // TRUE Perlin-Worley (Schneider, SIGGRAPH 2015): the Perlin gradient at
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

// 2D Worley F1 (coverage patch field). Returns the F1 distance and the hash id of the
// cell holding the nearest feature point (consumed for the per-cloud top height).
void Worley2DF1 (float2 p, uint seed, out float f1, out uint cell_id) {
    int2 xi = int2(floor(p));
    float best = 1e30f;
    cell_id = 0u;
    [unroll]
    for (int dy = -1; dy <= 1; dy++) {
        [unroll]
        for (int dx = -1; dx <= 1; dx++) {
            int2 c = xi + int2(dx, dy);
            float jx = ProtoRand1(int3(c, 0), seed);
            float jy = ProtoRand1(int3(c, 0), seed + 1013904223u);
            float2 d = float2(c) + float2(jx, jy) - p;
            float d2 = dot(d, d);
            if (d2 < best) {
                best = d2;
                cell_id = ProtoHash(int3(c, 0), seed ^ 0x5F3759DFu);
            }
        }
    }
    f1 = sqrt(best);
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
    // Trilinear interpolation. The previous version swapped the y and z weights:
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

// Low-frequency coverage field: discrete Worley patches (cloud *envelope* — where clouds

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

// Periodic 2D Worley F1 (tiles with integer `cells` per axis). Returns the F1 distance and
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

void EvaluateCoverageField (float2 xz, out float cov, out uint cell_id) {
    // Coverage field redesign (retained): drive the patch envelope primarily from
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
    float cov_bias = (saturate(Cloud.Coverage) - 0.30f) * 0.9f + Cloud.CoverageBias;
    float envelope = patch + 0.35f * drift + 0.20f * cell + cov_bias;
    cov = smoothstep(0.10f, 0.40f, envelope);
    cov = saturate(cov);
}

// ------------------------------------------------------------------
// March-time density composition
float4 CloudTypeProfile (float type_t) {
    float4 stratus = float4(0.05f, 0.25f, 0.35f, 0.6f);
    float4 cumulus = float4(0.10f, 0.50f, 0.60f, 1.0f);
    float4 cirrus  = float4(0.55f, 0.85f, 0.95f, 0.4f);
    float t = saturate(type_t);
    return t < 0.5f ? lerp(stratus, cumulus, t * 2.0f)
                    : lerp(cumulus, cirrus, t * 2.0f - 1.0f);
}

// Nubis remap: linear remap of v from [in_min, in_max] to [out_min, out_max], clamped.
float remap (float v, float in_min, float in_max, float out_min, float out_max) {
    return out_min + saturate((v - in_min) / max(in_max - in_min, 1e-5f)) * (out_max - out_min);
}

// Consistent cumulus height gradient (Nubis approach): a SINGLE profile applied uniformly
float CumulusHeightGradient (float h) {
    // Flat cumulus base: a SHARP ramp at the condensation level (5% of the layer ≈ 100 m)
    float bottom = smoothstep(0.0f, 0.05f, h);
    float top    = 1.0f - smoothstep(0.80f, 1.0f, h);
    return bottom * top;
}

// Per-cloud top height fraction (normalized layer height). LOW cumulus humilis is a FLAT
float CloudTopFraction (float2 xz, float cov) {
    float tile = Cloud.CoverageExtent;
    float cells = 4.0f;  // ~4 km per height region
    float n = FBMPerlin2Periodic(xz / tile * cells, cells, Cloud.CoverageSeed + 1234u, 3);
    // Strong SIZE->HEIGHT differentiation (user: "不同高度的云没有区分，云太高"): lone cells
    // are ~200 m wisps, patch cores reach ~640 m — a 3.2x visible height hierarchy. The old
    // 0.18-0.42 range left all clouds similarly tall towers.
    float size_t = smoothstep(0.30f, 0.75f, cov);   // 0 = lone cell, 1 = patch core
    float top    = lerp(0.14f, 0.38f, size_t);      // short wisp .. modest flat-top humilis
    return top * (0.85f + 0.30f * n);               // ±15% regional variety
}

// Per-cloud SHAPE variation (how "full/rounded" vs "sharp/pointy" each cloud's taper is).
float CloudShapeVariation (float2 xz) {
    float tile = Cloud.CoverageExtent;
    float cells = 3.0f;  // ~5.3 km per shape region
    return FBMPerlin2Periodic(xz / tile * cells, cells, Cloud.CoverageSeed + 4321u, 3);
}

// Cumulus height gradient: flat base + height-decaying taper (下宽上窄), whose SHAPE varies
float CumulusHeightGradientVarying (float h, float top_frac, float shape_var) {
    // Crisper base ramp (3.5% of the layer ~ 70 m): the condensation level is sharp in real
    float bottom    = smoothstep(0.0f, 0.035f, h);
    float nh        = saturate(h / max(top_frac, 0.05f));
    // Dome starts HIGH (0.55-0.75): the top silhouette is carved by the height-contracting
    float dome_start = lerp(0.55f, 0.75f, shape_var);  // round -> more tapered
    float dome      = 1.0f - smoothstep(dome_start, 1.0f, nh);
    return bottom * dome;
}

// Coarse LOD density: thresholded coverage × height gradient. Used by the cone/mip LOD
float CoarseLodDensity (float coverage, float height_frac, float top_frac, float shape_var) {
    // Apply the SAME height contraction as the full path (EvaluateCloudDensity stage 3):
    // without this, far/LOD clouds were vertical prisms with no "narrow top, wide bottom"
    // silhouette, breaking the size hierarchy at distance (user report).
    float nh_c = saturate(height_frac / max(top_frac, 0.05f));
    float cov_eff = coverage * lerp(1.0f, 0.35f, nh_c * nh_c);
    float thresholded = saturate((2.0f * cov_eff - 1.0f) / max(cov_eff, 1e-4f));
    return thresholded * CumulusHeightGradientVarying(height_frac, top_frac, shape_var);
}

// Combine the baked channels: warped Worley octaves with decreasing weights, carved by
float CombineShapeDensity (float4 shape) {
    float3 w = float3(0.625f, 0.25f, 0.125f);
    if (Cloud.DensityOctaves < 2) w.y = 0.0f;
    if (Cloud.DensityOctaves < 3) w.z = 0.0f;
    float base = saturate(dot(shape.rgb, w) / (w.x + w.y + w.z));

    float clustering = saturate(shape.a * 1.6f - 0.3f);
    return base * lerp(1.0f, clustering, 0.55f);
}

// Perlin-Worley shape combine (prototype stage P1-1 / GPU Pro 7): channel A is the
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

// The Worley octave mix is naturally bright (every 1 - F1 channel stays high near its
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

// Compose the cloud density at a world position. Prototype (cloud_prototype) order:
float EvaluateCloudDensity (float3 world, float density_mip = 0.0f) {
    // cells per texture period (x/z); vertical: one period per DensityTileSizeY,
    // stacked to cover the layer (no vertical wrap inside the cloud band).
    float cells_xz = clamp(round(Cloud.DensityFrequency), 4.0f, 32.0f);
    float layer_thick0 = max(Cloud.HeightCeil - Cloud.HeightFloor, 1e-4f);
    // tile_scale.y == the full layer thickness: the texture's [0,1] in Y maps exactly to the
    float3 tile_scale = float3(Cloud.DensityTileSize * cells_xz,
                               layer_thick0,
                               Cloud.DensityTileSize * cells_xz);

    // ---- coverage field: baked 2D weather map (one texture fetch replaces ~15-20
    float cov = saturate(Cloud.Coverage);
    if (Cloud.UseCoverageMap != 0) {
        // R-only: the procedural bake (BakeCloudCoverage) writes G = 0, so a .rg read made
        cov = CloudCoverageMap.SampleLevel(LinearWrapSampler, world.xz / Cloud.CoverageExtent, 0).r;
        // Cheap early-out (M1), threshold LOWERED from 0.02 to 0.005: only genuinely-clear
        // pixels skip the texture samples. The soft edge below keeps the [0, 0.04] band
        // continuous (no binary gate → no jitter at cloud/sky edges).
        if (cov <= 0.005f) return 0.0f;
    }

    // ---- cone/mip LOD (from step size, see ComputeDensityConeMip) ----
    float lod_factor = saturate(density_mip / 3.0f);
    // Per-position 2D fields (base altitude offset, top modulator, shape variation,
    // vertical warp) come from ONE baked tap (CloudAuxField) — their analytic FBM form
    // cost ~14 Perlin octaves per density sample, the dominant march / path-tracer
    // expense. The warp is periodized at CoverageExtent by the bake: a value jump every
    // 16 km, hidden behind the far cone-LOD and aerial haze. top_frac is decomposed as
    // a live cov factor times the baked modulator (0.85 + 0.30 n) — identical to
    // CloudTopFraction for both the map and the scalar-cov path.
    float4 aux = CloudAuxField.SampleLevel(LinearWrapSampler, world.xz / Cloud.CoverageExtent, 0);
    float base_offset = (aux.r - 0.5f) * 600.0f;   // +-300 m condensation-level variation
    float h_global = (world.y - Cloud.HeightFloor - base_offset) / layer_thick0;
    float top_frac  = lerp(0.10f, 0.55f, smoothstep(0.25f, 0.85f, cov)) * (0.85f + 0.30f * aux.g);
    float shape_var = aux.b;

    // Pure coarse early-out: skip ALL 3D texture sampling for far samples.
    if (Cloud.UsePWShape != 0 && Cloud.UseCumulusProfile != 0 && lod_factor >= 0.99f) {
        return CoarseLodDensity(cov, h_global, top_frac, shape_var) * Cloud.DensityScale;
    }

    // ---- shape noise (baked; octave weights applied at march time) ----
    float3 shape_uv = world / tile_scale;
    shape_uv.y += (aux.a - 0.5f) * 0.04f; // ~4% of the layer — vertical variety, flat base kept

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

        // (3) Coverage threshold with HEIGHT CONTRACTION (下宽上窄 + cauliflower tops):
        float nh_cloud = saturate(h_global / max(top_frac, 0.05f));
        float cov_eff = cov * lerp(1.0f, 0.35f, nh_cloud * nh_cloud);
        float full_density;
        if (Cloud.UseCoverageMap != 0) {
            full_density = remap(base, 1.0f - cov_eff, 1.0f, 0.0f, 1.0f);
            // SOFT coverage edge (replaces the old hard `cov <= 0.02 -> 0`): a smoothstep
            // ramp over [0, 0.04] keeps the density CONTINUOUS across the clearing boundary
            // so jittered edge samples no longer binary-jump between 0 and the remap output.
            full_density *= smoothstep(0.0f, 0.04f, cov);
        } else {
            full_density = base * cov;
        }

        // (4) Detail erosion: Worley fBm, INVERTED near the base (HZD form), gated OFF in
        if (Cloud.UseDetail != 0 && full_density > 0.0f) {
            float3 detail_coord = world / Cloud.DetailTileSize;
            float4 detail4 = CloudDetail.SampleLevel(LinearWrapSampler, detail_coord, density_mip);
            float detail_fbm = dot(detail4.rgb, float3(0.625f, 0.25f, 0.125f));
            float detail_mod = lerp(detail_fbm, 1.0f - detail_fbm, saturate(h_global * 10.0f));
            float nh_erode = saturate(h_global / max(top_frac, 0.05f));
            float erosion_scale = lerp(0.25f, 2.5f, smoothstep(0.10f, 0.85f, nh_erode));
            float erosion = detail_mod * Cloud.DetailErosion * erosion_scale
                          * smoothstep(0.0f, 0.12f, h_global); // flat-base gate
            // Fringe-fade gate (2026-08-20): where the pre-erosion density is thin,
            // subtractive erosion (remap) carves THROUGH and shatters the region into
            // detached popcorn shreds hovering around cloud crowns. Scaling erosion down
            // at low density turns those fringes into continuous wispy veils instead;
            // thick cores keep the full carve.
            erosion *= lerp(0.15f, 1.0f, smoothstep(0.04f, 0.40f, full_density));
            full_density = remap(full_density, erosion, 1.0f, 0.0f, 1.0f);
        }

        // Cone/mip LOD: the texture samples above ALREADY read the requested mip level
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
            // Detail erosion noise: sampled ISOTROPICALLY in world space (all axes use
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
    // Density contrast push: sharpen the core/edge boundary (实芯虚边). pow>1 compresses the
    // low-density fringe so the cloud body reaches opacity faster, leaving a solid core with
    // a thinner soft edge — the "weight" of a real cumulus instead of uniformly fluffy cotton.
    density = pow(saturate(density), 1.4f);
    return density * Cloud.DensityScale;
}

// LIGHT-MARCH density: the detail erosion octave is high-frequency noise whose net
// optical-depth contribution over >=100 m light-march steps averages to ~zero — skipping
// it removes one texture tap + remaps per light step (~30% step cost). Any residual
// systematic bias is measured against the mode-14 GT (detail ON) by the calibration tool
// and absorbed by the LUT re-fit.
float EvaluateCloudDensityLight (float3 world, float density_mip = 0.0f) {
    float cells_xz = clamp(round(Cloud.DensityFrequency), 4.0f, 32.0f);
    float layer_thick0 = max(Cloud.HeightCeil - Cloud.HeightFloor, 1e-4f);
    float3 tile_scale = float3(Cloud.DensityTileSize * cells_xz, layer_thick0,
                               Cloud.DensityTileSize * cells_xz);
    float cov = saturate(Cloud.Coverage);
    if (Cloud.UseCoverageMap != 0) {
        cov = CloudCoverageMap.SampleLevel(LinearWrapSampler, world.xz / Cloud.CoverageExtent, 0).r;
        if (cov <= 0.005f) return 0.0f;
    }
    float lod_factor = saturate(density_mip / 3.0f);
    float4 aux = CloudAuxField.SampleLevel(LinearWrapSampler, world.xz / Cloud.CoverageExtent, 0);
    float base_offset = (aux.r - 0.5f) * 600.0f;
    float h_global = (world.y - Cloud.HeightFloor - base_offset) / layer_thick0;
    float top_frac  = lerp(0.10f, 0.55f, smoothstep(0.25f, 0.85f, cov)) * (0.85f + 0.30f * aux.g);
    if (Cloud.UsePWShape != 0 && Cloud.UseCumulusProfile != 0 && lod_factor >= 0.99f) {
        return CoarseLodDensity(cov, h_global, top_frac, aux.b) * Cloud.DensityScale;
    }
    float3 shape_uv = world / tile_scale;
    shape_uv.y += (aux.a - 0.5f) * 0.04f;
    float4 shape4 = CloudDensity.SampleLevel(LinearWrapSampler, shape_uv, density_mip);
    float base = remap(shape4.a, dot(shape4.rgb, float3(0.28f, 0.36f, 0.36f)) - 1.0f, 1.0f, 0.0f, 1.0f);
    float hg = CumulusHeightGradientVarying(h_global, top_frac, aux.b);
    base *= hg;
    float nh_cloud = saturate(h_global / max(top_frac, 0.05f));
    float cov_eff = cov * lerp(1.0f, 0.35f, nh_cloud * nh_cloud);
    float full_density;
    if (Cloud.UseCoverageMap != 0) {
        full_density = remap(base, 1.0f - cov_eff, 1.0f, 0.0f, 1.0f);
        full_density *= smoothstep(0.0f, 0.04f, cov);
    } else {
        full_density = base * cov;
    }
    // detail erosion SKIPPED (the entire point); still gate the outer band
    if (h_global <= 0.0f || h_global >= 1.0f) return 0.0f;
    return pow(saturate(full_density), 1.4f) * Cloud.DensityScale;
}

// ------------------------------------------------------------------
// Screen-space ray march
bool IntersectCloudLayer (float3 ro, float3 rd, out float t_near, out float t_far) {
    bool inside = ro.y >= Cloud.HeightFloor && ro.y <= Cloud.HeightCeil;
    t_near = t_far = 0.0f;
    if (inside) {
        // Camera inside the layer: march from the camera to the layer boundary in the
        t_near = 0.0f;
        if (abs(rd.y) < 1e-6f) {
            t_far = kCloudMaxMarchDistance; // horizontal ray
        } else {
            float t_boundary = rd.y > 0.0f
                ? (Cloud.HeightCeil - ro.y) / rd.y
                : (Cloud.HeightFloor - ro.y) / rd.y;
            t_far = min(t_boundary, kCloudMaxMarchDistance);
        }
        return true;
    }
    if (abs(rd.y) < 1e-6f) {
        return false; // horizontal ray below or above the layer
    }
    float t_floor = (Cloud.HeightFloor - ro.y) / rd.y;
    float t_ceil = (Cloud.HeightCeil - ro.y) / rd.y;
    t_near = min(t_floor, t_ceil);
    t_far = max(t_floor, t_ceil);
    if (t_far < 0.0f) {
        return false; // layer entirely behind the camera
    }
    t_near = max(t_near, 0.0f);
    return t_far > t_near;
}

// ------------------------------------------------------------------
// Empty-space acceleration for delta tracking (reference path tracer).
// EvaluateCloudDensity is EXACTLY zero where its bilinear mip-0 coverage read is
// <= kCloudEmptyCoverage (the early-out above). The coverage MAX-mip chain
// (BakeCloudCoverageMaxMips) upper-bounds that read over coarse cells: a bilinear
// probe of the chain at kCloudSkipLod covers the 2x2 mip-0 texels a density
// evaluation at the probe point can touch (both bilinear filters bracket the point
// on the same side per axis), so a cell probing <= the threshold is provably empty
// and free-flight / ratio walks may hop it whole.
static const float kCloudEmptyCoverage = 0.005f;
static const uint  kCloudSkipLod = 5;  // 32x32 cells ~ 500 m at the 16 km / 1024^2 map

bool CloudSkipEnabled () {
    return Cloud.UseCoverageMap != 0u;
}

float CloudSkipCellSize () {
    return Cloud.CoverageExtent / float(max(uint(Cloud.CoverageRes) >> kCloudSkipLod, 1u));
}

bool CloudSkipCellEmpty (float3 p) {
    float cov_max = CloudCoverageMap.SampleLevel(LinearWrapSampler,
        p.xz / Cloud.CoverageExtent, float(kCloudSkipLod)).r;
    return cov_max <= kCloudEmptyCoverage;
}

// Ray distance to the next skip-cell boundary in xz. The boundary grid is the LOD
// texel grid itself (extent / (res >> lod)), so hops land exactly on texel edges.
float CloudSkipCellExitDistance (float3 p, float3 rd) {
    float cell = CloudSkipCellSize();
    float2 f = frac(p.xz / cell);
    float2 to_boundary; // meters to the next boundary, per axis (sign of travel picks the side)
    to_boundary.x = rd.x > 0.0f ? (1.0f - f.x) : f.x;
    to_boundary.y = rd.z > 0.0f ? (1.0f - f.y) : f.y;
    float2 t_axis = to_boundary / max(abs(rd.xz), 1e-7f.xx);     // ray t, per axis
    return max(min(t_axis.x, t_axis.y), 0.0f) + 1e-3f;
}

#endif // CLOUD_APPEARANCE_HLSL
