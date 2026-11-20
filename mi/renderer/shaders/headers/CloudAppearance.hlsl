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
    float3 SunDirection;
    float  DensityTileSize;

    float3 SunIrradiance;
    float  DensityFrequency;

    float  DensityScale;
    uint   DensitySeed;
    float  HeightFloor;
    float  HeightCeil;

    float  Coverage;
    float  CoverageMapScale;
    uint   UseCoverageMap;
    uint   MarchSteps;

    uint   DebugMode;
    float  Extinction;
    float  Powder;
    float  DebugSliceHeight;

    uint   DensityRes;
    float  DetailTileSize;
    float  DetailErosion;
    uint   UseDetail;

    uint   DetailRes;
    float  CoverageDriftScale;
    uint   CoverageSeed;
    float  PhaseG;

    float  Ambient;
    float  TemporalPad0;
    uint   TemporalReset;
    uint   HalfFilmDimensions_X;

    uint   HalfFilmDimensions_Y;
    uint   LightSteps;
    float  LightStepSize;
    float  LightIntensity;

    float  TemporalForceBlend;
    float  ConeMipScale;
    uint   HistoryVarianceValid;
    float  WindPad0;

    float3 WindVelocityWorld;
    float  WindDeltaTime;

    float  CoverageExtent;
    uint   CoverageRes;
    uint   AuthoredCoverageMap;
    uint   AmbientFlags;

    float  CoverageBias;
    float  LightStepGrowth;
    float  LightMipClamp;
    float  HighBandPad0;

    float3 SunIrradianceHigh;
    float  HighBandExtent;

    float  HighBandFloor;
    float  HighBandCeil;
    float  HighBandDensityScale;
    float  HighBandDetailStrength;

    float  HighBandCcAmount;
    float  HighBandCiAmount;
    float  HighBandMinStep;
    uint   HighBandSeed;

    uint   MsMode;
    uint   MsOctaves;
    float  MsAttenuation;
    float  MsContribution;

    float  MsEccentricity;
    float  PhaseGBack;
    float  PhaseBackWeight;
    float  PhaseGIce;

    float  PhaseGIceBack;
    float  PhaseIceBackWeight;
    float  MsSideWeight;
    float  MsPhaseG;

    float  SilverLiningG;
    float  SilverLiningWeight;
    float  EdgeGate;
    float  UpscalePad0;

    float  HighBandShear;
    uint   HighBandDetailOctaves;
    int    HighBandWindShear;
    float  HighBandBaseCells;

    float  HighBandDetailCells;
    float  HighBandShearVary;
    float  HighBandContrast;
    float  HighBandWarp;

    float  HeightCarve;
    float  DetailCoreProtection;
    float  BaseRemapFloor;
    float  DensityVerticalCells;
};
ConstantBuffer<CloudParameters> Cloud;

Texture3D<float4>  CloudDensity;         // 256^3 shape noise (RGB = Worley 1/2/4, A = Perlin-Worley)
Texture3D<float4>  CloudDetail;          // 128^3 Worley detail (octaves 1/2/4/8) for edge erosion
Texture2D<float4>  CloudCoverageMap;     // Weather map: R = coverage, G = authored cloud type (reserved)
Texture2D<float4>  CloudAuxField;        // Baked position fields:
                                         // R = base altitude offset, G = cloud-top modulator,
                                         // B = reserved, A = vertical shape warp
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

// Evaluate the same phase model with every lobe isotropized for a higher scattering order.
float EvaluateCloudPhaseOctave (float cos_theta, float pos_y, float eccentricity) {
    float g_fwd, g_back, w_back;
    GetCloudPhaseLobes(pos_y, g_fwd, g_back, w_back);
    float p_fwd = CloudPhaseHG(cos_theta, g_fwd * eccentricity);
    if (Cloud.SilverLiningG > 0.0f) {
        float w_sl = saturate(Cloud.SilverLiningWeight);
        p_fwd = lerp(p_fwd, CloudPhaseHG(cos_theta, Cloud.SilverLiningG * eccentricity), w_sl);
    }
    return lerp(p_fwd, CloudPhaseHG(cos_theta, g_back * eccentricity), w_back);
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
                [loop]
                for (int dz = -1; dz <= 1; dz++) {
                    [loop]
                    for (int dy = -1; dy <= 1; dy++) {
                        [loop]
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

// Photon-style subtractive height shaping. The bottom ramp runs before detail erosion;
// FinishCarvedCumulusDensity applies the complementary edge lift and bottom wisps after it.
float CarveCumulusHeight (float density, float nh) {
    nh = saturate(nh);
    density -= smoothstep(0.20f, 1.0f, nh) * Cloud.HeightCarve;
    density *= smoothstep(0.0f, 0.20f, nh);
    return max(density, 0.0f);
}

float FinishCarvedCumulusDensity (float density, float nh) {
    float edge = lerp(3.0f, 12.0f, saturate(nh));
    density = (density + density * edge) / (1.0f + density * edge);
    return density * (0.10f + 0.90f * smoothstep(0.20f, 0.70f, nh));
}

// Coarse LOD follows the same coverage, height carve and edge lift as the full path.
// The threshold uses the mean base-field approximation to avoid a second 3D texture tap.
float CoarseLodDensity (float coverage, float height_frac, float top_frac) {
    float nh = saturate(height_frac / max(top_frac, 0.05f));
    if (nh >= 1.0f) return 0.0f;
    float thresholded = saturate((2.0f * coverage - 1.0f) / max(coverage, 1e-4f));
    float carved = CarveCumulusHeight(thresholded, nh);
    return FinishCarvedCumulusDensity(carved, nh);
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

// Compose the low-band density from a Perlin-Worley body, a coverage threshold,
// subtractive height shaping and density-protected detail erosion. The high band has
// its own thin-slab recipe above; both bands share this entry point with the path tracer.
float EvaluateCloudDensity (float3 world, float density_mip = 0.0f, bool skip_detail = false) {
    if (world.y >= Cloud.HighBandFloor) return EvaluateHighBandDensity(world, density_mip);
    if (world.y > Cloud.HeightCeil + 300.0f) return 0.0f;

    float cells_xz = clamp(round(Cloud.DensityFrequency), 4.0f, 32.0f);
    float layer_thickness = max(Cloud.HeightCeil - Cloud.HeightFloor, 1e-4f);
    float3 tile_scale = float3(Cloud.DensityTileSize * cells_xz,
                               layer_thickness,
                               Cloud.DensityTileSize * cells_xz);

    float coverage = saturate(Cloud.Coverage);
    if (Cloud.UseCoverageMap != 0) {
        coverage = CloudCoverageMap.SampleLevel(
            LinearWrapSampler, world.xz / Cloud.CoverageExtent, 0).r;
    }
    if (coverage <= 0.005f) return 0.0f;

    // One baked tap supplies condensation offset, local top and vertical shape warp.
    float4 aux = CloudAuxField.SampleLevel(LinearWrapSampler, world.xz / Cloud.CoverageExtent, 0);
    float base_offset = (aux.r - 0.5f) * 600.0f;
    float height_frac = (world.y - Cloud.HeightFloor - base_offset) / layer_thickness;
    if (height_frac <= 0.0f || height_frac >= 1.0f) return 0.0f;
    float top_frac = lerp(0.10f, 0.55f, smoothstep(0.25f, 0.85f, coverage))
                   * (0.85f + 0.30f * aux.g);
    float nh = saturate(height_frac / max(top_frac, 0.05f));

    float lod_factor = saturate(density_mip / 3.0f);
    if (lod_factor >= 0.99f)
        return CoarseLodDensity(coverage, height_frac, top_frac) * Cloud.DensityScale;

    float3 shape_uv = world / tile_scale;
    shape_uv.y += (aux.a - 0.5f) * 0.04f;
    float4 shape = CloudDensity.SampleLevel(LinearWrapSampler, shape_uv, density_mip);

    float worley_fbm = dot(shape.rgb, float3(0.50f, 0.30f, 0.20f));
    float base = remap(shape.a, worley_fbm - 1.0f, 1.0f, 0.0f, 1.0f);
    // The dilation remap has a positive lower bound with the current baked noise.
    // Restore a true-zero range before applying coverage.
    base = remap(base, Cloud.BaseRemapFloor, 1.0f, 0.0f, 1.0f);

    float density;
    if (Cloud.UseCoverageMap != 0) {
        density = remap(base, 1.0f - coverage, 1.0f, 0.0f, 1.0f);
        density *= smoothstep(0.0f, Cloud.EdgeGate, coverage);
    } else {
        density = base * coverage;
    }

    density = CarveCumulusHeight(density, nh);
    if (nh >= 1.0f) return 0.0f;

    if (Cloud.UseDetail != 0 && !skip_detail && density > 0.0f) {
        float3 detail_coord = world / Cloud.DetailTileSize;
        float4 detail = CloudDetail.SampleLevel(LinearWrapSampler, detail_coord, density_mip);
        float protection = lerp(1.0f, 1.0f - density * density, Cloud.DetailCoreProtection);
        float detail_fade = 0.60f
            + 0.20f * smoothstep(0.85f, 1.0f, 1.0f - nh)
            - 0.35f * smoothstep(0.05f, 0.50f, nh);
        float erosion = (0.33f * detail.r * detail.r
                       + 0.40f * detail.a * detail.a * detail_fade)
                      * Cloud.DetailErosion * protection;
        density = max(density - erosion, 0.0f);
    }

    density = FinishCarvedCumulusDensity(density, nh);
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
