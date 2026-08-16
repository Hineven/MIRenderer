// Procedural volumetric clouds.
//
// Architecture (phase 2, HZD-style shape generation):
//
// Density field: a 128^3 RGBA8 texture (BakeCloudDensity) holding *raw shape signals* -
// no coverage / height / scale is baked in:
//   R, G, B = domain-warped periodic Worley (1 - F1) at octave multipliers {1, 2, 4}
//   A       = low-frequency periodic value-noise *clustering* field
// Worley noise produces the crisp, billowy cloud silhouettes that value-noise FBM blurs
// away (phase 1). Raw Worley alone is a uniform grid of identical round blobs, so the
// bake warps the sampling domain with periodic value noise (breaks the spherical
// symmetry, masses merge into irregular bodies), and channel A carves large regions of
// solid deck vs. scattered puffs at march time so cloud masses vary in size and spacing.
// Each octave's cell indices wrap mod its own per-axis cell count (base_cells * mult),
// the warp field shares the tile period, and the base cell counts follow the tile aspect
// ratio (the y tile is shorter than x / z), so the baked field tiles seamlessly for any
// octave count and features are near-isotropic in world space. The channels are combined
// at *march time* (weights ~ 0.625 / 0.25 / 0.125), so the octave count cvar applies
// live without a re-bake.
//
// Coverage / weather: applied at *march time*. The optional CPU weather map is sampled
// in world space (period = CoverageMapScale, independent of the density tile period):
// R = coverage, G = cloud type. Coverage erodes the shape, and the type selects an
// HZD-style flat-bottom height profile (stratus / cumulus / cirrus, interpolated).
//
// Detail erosion (phase 3): a second 64^3 RGBA8 texture (BakeCloudDetail) holds four
// Worley octaves at a much smaller world tile (DetailTileSize). At march time the
// combined detail subtracts from the shape density - strongest near the cloud base
// (ragged bottoms, billowing tops), fading toward the layer top.
//
// CloudRayMarch integrates the layer with Beer-Lambert transmittance and a simplified
// single-scattering sun term (light path estimated vertically from the layer top), plus
// an optional powder boost. The march end is clipped at the geometry depth (G_Depth),
// so clouds behind geometry contribute nothing and clouds in front occlude it naturally
// - the composition applies the same "radiance * transmittance + in-scatter" semantics
// as the volume terms.
//
// Debug modes (Cloud.DebugMode) rewrite the output for density-field debugging:
// 0 = normal radiance, 1 = integrated density (1 - T), 2 = transmittance,
// 3 = composed density slice at Cloud.DebugSliceHeight (pseudo-colored).

#include "resources/CommonSamplerResources.hlsl"
#include "shared/SharedView.hlsl"
#include "headers/Camera.hlsl"
#include "headers/Hash.hlsl"
#include "headers/Random.hlsl"

// March distance cap: the layer is horizontally unbounded, but the density field's
// features live at the noise lattice scale (DensityTileSize / base cells meters per
// lattice), so a fixed horizon distance keeps the per-step spacing sane while covering
// the visible cloud coverage. A huge t_far (e.g. the 1e9 "infinite" geometry depth for
// empty pixels) would spread the fixed step count over millions of meters and each
// step's wrap-sampled density would land on a pseudo-random texel (snowy noise).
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
    uint   SparsePattern;      // 0 = dense, 16 = 1/16 stochastic sparse (one pixel per 4x4 block)
    float  CoverageExtent;     // world extent (m) tiled by the baked coverage map
    uint   CoverageRes;        // baked coverage map resolution (per axis)
    uint   _pad2;
};
ConstantBuffer<CloudParameters> Cloud;

Texture3D<float4>  CloudDensity;         // 128^3 world-tiling shape noise (RGBA: warped Worley 1/2/4 + clustering)
Texture3D<float4>  CloudDetail;          // 64^3 high-frequency Worley detail (RGBA, octaves 1/2/4/8) for edge erosion
Texture2D<float4>  CloudCoverageMap;     // CPU weather map: R = coverage, G = cloud type
Texture2D<float>   G_Depth;              // reversed-Z geometry depth (march clip)
TextureCube<float4> EnvironmentMap;      // dynamic sky cube (blurred): sky-dome ambient source.
                                         // Convention (AGENTS.md): texel D holds radiance of light
                                         // TRAVELING along D — sky seen "from below at direction w"
                                         // is sampled at -w (daytime sky lives around -Y).
Texture2D<float4>  HistoryDepthCount;    // prev-frame temporal depth+count (R=depth, G=accum count) — per-pixel warm-up
RWTexture2D<float4> CloudOutput;         // RGB = cloud radiance, A = transmittance
RWTexture2D<float>  CloudDepthOutput;    // march-end t distance (R32_FLOAT, for temporal reprojection + upscale)
RWTexture3D<float4> CloudDensityOutput;  // shape bake target
RWTexture3D<float4> CloudDetailOutput;   // detail bake target
RWTexture2D<float4> CloudCoverageOutput; // coverage bake target (R = coverage)

// ------------------------------------------------------------------
// Periodic Worley (cellular) noise
// ------------------------------------------------------------------
// Crisp cloud silhouettes: Worley noise places one random feature point per cell and
// returns the distance to the nearest one (F1). Cell indices wrap mod `cells` per axis,
// so the noise tiles with exactly that period; distances are computed in *unwrapped*
// space (neighbor offsets relative to the query cell), which keeps the field continuous
// across the wrap. Returns 1 - F1 (high at cell centers = cloud centers).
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
// but each lattice corner's gradient is the direction from that corner to the Worley feature
// point of its cell. The result keeps Perlin's smoothness while inheriting Worley's cellular,
// billowy structure — the signature HZD base-shape noise that gives cumulus its cauliflower
// clusters (pure Perlin FBM only makes smooth round blobs). Periodic over `cells` (lattice
// corners wrap mod their per-axis count) so the baked texture tiles seamlessly.
// Returns ~[-0.87, 0.87] (the maximum |corner→sample| distance within a unit cell).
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
                // each lattice corner is the direction to the NEAREST Worley feature point
                // (in the 3x3x3 neighbouring Worley cells), not a random vector. The
                // gradients converge on feature points, pinching the field into cellular
                // "cauliflower" lumps — a plain random-gradient Perlin (the previous code)
                // reads as one smooth round blob, which was the root cause of the
                // "rounded rectangle / no cauliflower" morphology.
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
// ------------------------------------------------------------------
// The cumulus recipe was validated in the Python prototype (cloud_prototype/). These
// functions replicate its lattice hash / Worley / gradient-Perlin so the march-time
// coverage field and per-cloud parameters behave identically in HLSL.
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
    //   y0 = lerp(x00, x01, u.y); y1 = lerp(x10, x11, u.y); return lerp(y0, y1, u.z);
    // where x00/x01 are the z=0 / z=1 layers. Mixing z-layers with the y weight (and
    // then y-pairs with the z weight) produces a field that is C0-DISCONTINUOUS across
    // every integer y=0 and z=0 plane — the "world-space x-z quadrant split" seam.
    // Correct order: build each z-layer by interpolating x then y, then mix the two
    // z-layers with u.z. (Equivalent to any valid trilinear nesting; the key is that
    // each axis weight is applied to the pair that differs ONLY along that axis.)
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
// can form) blended with a continuous multi-octave Perlin field (cloud *density variation*
// within and between patches), so coverage is a continuous [0,1] field rather than the
// hard binary blobs the single-Worley + narrow smoothstep produced (egg-carton dots).
// Cloud.Coverage acts as a *threshold bias*: higher coverage lowers the density threshold
// so more patches survive, each still fully dense. Returns coverage in [0, 1] + patch id.
//
// PERIODICITY (vertical-cliff fix): this field is baked into a tiling 2D map
// (Cloud.CoverageExtent) sampled with REPEAT wrapping, so EVERY primitive here MUST tile
// over that extent. The previous non-periodic Worley/Perlin had a hard discontinuity at
// the wrap boundary (world x/z = k * CoverageExtent), which projected as a straight
// "vertical cliff" through every cloud height whenever that boundary was on screen. All
// primitives below use integer lattice cell counts (snapped from the CVar feature scales)
// so each tiles exactly once per tile and the seam vanishes.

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
// the hash id of the winning cell. Cells wrap modulo `cells` with float math (negative
// indices wrap correctly), matching WorleyShape's convention. Periodic replacement for the
// prototype Worley2DF1.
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
    // multi-octave Perlin (whose iso-contours are inherently irregular), demote Worley to
    // a secondary term that supplies per-patch discrete identity, and domain-warp the
    // Worley so even its secondary contribution cannot re-impose a round silhouette.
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
    // organic-edged cloud bodies; the Worley cell adds only a mild discrete modulation.
    // (A cell-dominant mix — 0.62*cell with a narrow smoothstep window — turned every cloud
    // into ONE round warped Worley cell: circular "mooncake" outlines with clear gaps, a
    // severe shape regression. The cell term must stay a modulation, not the silhouette.)
    float cov_bias = (saturate(Cloud.Coverage) - 0.30f) * 0.9f;
    float envelope = patch + 0.35f * drift + 0.20f * cell + cov_bias;
    cov = smoothstep(0.10f, 0.40f, envelope);
    cov = saturate(cov);
}


// ------------------------------------------------------------------
// Density field bake — Nubis layout (Schneider, SIGGRAPH 2015)
// ------------------------------------------------------------------
// RGB: domain-warped Worley (1-F1) at standard octave frequencies {1, 2, 4}.
//      March-time fBm (weights 0.625/0.25/0.125) uses these for the Nubis dilation.
// A:   Perlin-Worley base shape (domain-warped, 3 vertical cells): dark = clearings
//      (density ~0), bright = cloud cores (density ~1). The march-time pipeline
//      dilates A with the RGB Worley fBm via remap().
[numthreads(4, 4, 4)]
void BakeCloudDensity (uint3 DispatchThreadID : SV_DispatchThreadID) {
    uint3 res = Cloud.DensityRes.xxx;
    if (any(DispatchThreadID >= res)) return;

    float cells_xz = clamp(round(Cloud.DensityFrequency), 4.0f, 32.0f);
    // 3 vertical cells for the dilation octaves (octave multipliers make the finer octaves
    // 6 / 12 vertically => ~667 / 333 / 167 m features). VERTICAL STRUCTURE IS REQUIRED:
    // with cells_y = 1 the Worley dilation was constant along Y, so the density was just
    // (2D coverage) x (smooth height dome) — an extruded, uniform "cube" per cloud (user
    // report). The earlier cells_y = 2 banded because ONE coarse 1 km boundary dominated;
    // three finer cells plus the height-differentiated erosion break the coherence without
    // a visible slab. The light-march slab artifact that co-occurred was separately fixed
    // (per-pixel frame-frozen light dither in SampleLightTransmittance).
    float cells_y = 6.0f;  // 333 m base-octave vertical features (octaves: 333/167/83 m) —
                           // matched to the ~200-640 m cloud heights: with 3 cells (667 m+)
                           // a 400 m cloud saw less than one vertical feature and read as an
                           // extruded slab again (user: uniform vertical density).
    float3 base_cells = float3(cells_xz, cells_y, cells_xz);

    // Noise coordinate: spans exactly base_cells across the texture. The seed offset is
    // non-integer so it shifts the sample window without breaking periodicity.
    float3 q = (float3(DispatchThreadID) + 0.5f) / float(Cloud.DensityRes) * base_cells
             + float3(0.37f, 0.73f, 0.51f) * float(Cloud.DensitySeed);

    // Domain warp for Worley (breaks spherical cell symmetry → irregular organic bodies).
    float3 warp;
    warp.x = PValueNoise(q * 2.0f + float3( 0.0f, 13.7f,  5.1f), base_cells * 2.0f) - 0.5f;
    warp.y = PValueNoise(q * 2.0f + float3(41.3f,  0.0f, 91.2f), base_cells * 2.0f) - 0.5f;
    warp.z = PValueNoise(q * 2.0f + float3(17.9f, 62.4f,  0.0f), base_cells * 2.0f) - 0.5f;
    float3 warp2;
    warp2.x = PValueNoise(q * 4.0f + float3( 7.3f, 55.9f, 23.8f), base_cells * 4.0f) - 0.5f;
    warp2.y = PValueNoise(q * 4.0f + float3(83.1f, 19.4f,  0.0f), base_cells * 4.0f) - 0.5f;
    warp2.z = PValueNoise(q * 4.0f + float3(29.6f,  0.0f, 67.5f), base_cells * 4.0f) - 0.5f;
    float3 qw = q + warp * 0.42f + warp2 * 0.18f;

    // --- RGB: Worley octaves {1x, 2x, 4x} for march-time dilation fBm ---
    float w1 = WorleyShape(qw,        base_cells);
    float w2 = WorleyShape(qw * 2.0f, base_cells * 2.0f);
    float w3 = WorleyShape(qw * 4.0f, base_cells * 4.0f);

    // --- A: Perlin-Worley base shape (HZD Schneider 2015) ---
    // A single Perlin-Worley noise at the base cell scale, with 3 vertical cells so the base
    // has vertical billow structure (the Worley RGB keeps cells_y=1 to avoid deck-split; the
    // Perlin-Worley's smooth interpolation has no hard cell-boundary valleys, so extra vertical
    // cells give cauliflower bumps instead of stacked slabs). Stored mapped to [0,1]; the
    // march-time Nubis dilation remap(base, worley_fbm - 1, 1) recovers the billowy gradient.
    float3 pw_cells = float3(cells_xz, 5.0f, cells_xz);  // 400 m vertical PW features
    float3 qp = (float3(DispatchThreadID) + 0.5f) / float(Cloud.DensityRes) * pw_cells
              + float3(0.91f, 0.37f, 0.63f) * float(Cloud.DensitySeed);
    // Light domain warp (periodic value noise) to break residual lattice alignment.
    float3 pw_warp;
    pw_warp.x = PValueNoise(qp * 2.0f + float3( 0.0f, 13.7f,  5.1f), pw_cells * 2.0f) - 0.5f;
    pw_warp.y = PValueNoise(qp * 2.0f + float3(41.3f,  0.0f, 91.2f), pw_cells * 2.0f) - 0.5f;
    pw_warp.z = PValueNoise(qp * 2.0f + float3(17.9f, 62.4f,  0.0f), pw_cells * 2.0f) - 0.5f;
    float3 qpw = qp + pw_warp * 0.35f;
    float perlin_worley = PerlinWorleyPeriodic(qpw, pw_cells, Cloud.DensitySeed + 900u);
    float perlin_worley01 = saturate(perlin_worley * 0.5f + 0.5f);

    CloudDensityOutput[DispatchThreadID] = float4(w1, w2, w3, perlin_worley01);
}

// ------------------------------------------------------------------
// Detail field bake (four Worley octaves into RGBA)
// ------------------------------------------------------------------
// High-frequency erosion noise: a small world tile (DetailTileSize) keeps features in
// the tens-of-meters range, far below the shape texture's resolution. The Worley domain is
// WARPED (periodic value noise) before sampling — plain unwarped Worley leaves its regular
// 3x3x3 cell lattice aligned, which at high erosion reads as a visible "grid-like artifact"
// on the cloud surface (the same reason the shape bake warps its Worley). Cells wrap mod
// their count, so the texture tiles seamlessly.
[numthreads(4, 4, 4)]
void BakeCloudDetail (uint3 DispatchThreadID : SV_DispatchThreadID) {
    uint3 res = Cloud.DetailRes.xxx;
    if (any(DispatchThreadID >= res)) return;

    // 1 feature cell per axis per texture period: octave multipliers {1, 2, 4, 8}
    // give erosion features of tile_size / 1, /2, /4, /8 (prototype parity: the detail
    // tile is the erosion *feature* scale, ~1/8 of the shape blob scale).
    const float cells = 3.0f; // 3 cells for vertical variation (avoid banding from single-cell repeat)
    float3 q = (float3(DispatchThreadID) + 0.5f) / float(Cloud.DetailRes) * cells
             + float3(0.61f, 0.29f, 0.83f) * float(Cloud.DensitySeed);

    // Periodic domain warp (breaks the regular Worley cell grid). `q * 2` with period
    // `cells * 2` makes the warp periodic with period `cells`, matching WorleyShape's wrap.
    float3 warp;
    warp.x = PValueNoise(q * 2.0f + float3( 0.0f, 11.3f,  7.9f), (cells * 2.0f).xxx) - 0.5f;
    warp.y = PValueNoise(q * 2.0f + float3(31.7f,  0.0f, 53.1f), (cells * 2.0f).xxx) - 0.5f;
    warp.z = PValueNoise(q * 2.0f + float3(17.9f, 62.4f,  0.0f), (cells * 2.0f).xxx) - 0.5f;
    float3 qw = q + warp * 0.5f;

    // Four Worley erosion octaves {1x, 2x, 4x, 8x}; the march's fBm weights select the mix.
    // (A curl-in-BA channel layout was tried for domain warping; it forced the march to read
    // the erosion octaves from the warp's 4x-broader sampling coordinate, silently scaling
    // erosion features 4x too large. Keep this texture single-purpose.)
    float4 detail;
    detail.x = WorleyShape(qw, cells.xxx);
    detail.y = WorleyShape(qw * 2.0f, (cells * 2.0f).xxx);
    detail.z = WorleyShape(qw * 4.0f, (cells * 4.0f).xxx);
    detail.w = WorleyShape(qw * 8.0f, (cells * 8.0f).xxx);
    CloudDetailOutput[DispatchThreadID] = detail;
}

// ------------------------------------------------------------------
// 3D mip chain generation (2x2x2 box filter, level i-1 -> level i)
// ------------------------------------------------------------------
// The march and light march cone-LOD sample REAL filtered mips: hardware trilinear
// filtering low-passes the ACTUAL density field (structure-preserving), unlike the old
// analytic CoarseLodDensity blend which replaced the density with a coverage slab and
// flattened/inflated distant clouds. The pass binds the SAME texture twice: SourceMip
// = read UAV at level i-1, DestMip = write UAV at level i (per-mip views; the same
// in-place pyramid pattern as the GI tile-header downsample). Indices wrap mod the
// source dimensions, matching the seamless tiling of the baked field.
RWTexture3D<float4> SourceMip;
RWTexture3D<float4> DestMip;

[numthreads(4, 4, 4)]
void BakeCloudTextureMips (uint3 DispatchThreadID : SV_DispatchThreadID) {
    uint3 dims;
    SourceMip.GetDimensions(dims.x, dims.y, dims.z);
    // Dest level is half the source resolution on every axis (>= 1 texel).
    if (any(DispatchThreadID >= max(dims >> 1, uint3(1, 1, 1)))) return;
    float4 acc = 0.0f.xxxx;
    [unroll]
    for (uint dz = 0; dz < 2; dz++) {
        [unroll]
        for (uint dy = 0; dy < 2; dy++) {
            [unroll]
            for (uint dx = 0; dx < 2; dx++) {
                uint3 c = (DispatchThreadID * 2u + uint3(dx, dy, dz)) % dims;
                acc += SourceMip[c];
            }
        }
    }
    DestMip[DispatchThreadID] = acc * 0.125f;
}

// ------------------------------------------------------------------
// Coverage bake — the low-frequency cloud envelope, baked into a 2D texture.
// ------------------------------------------------------------------
// The coverage field (domain-warped Worley + multi-octave Perlin, ~15-20 procedural noise
// evaluations per sample) was previously recomputed at EVERY march AND light-march sample,
// making it the dominant per-sample cost. Nubis/HZD use a pre-baked 2D weather map sampled
// with one texture fetch. This bake evaluates EvaluateCoverageField once per texel over a
// fixed world tile (Cloud.CoverageExtent) and stores R = coverage; the march then samples it
// with REPEAT wrapping. The tile extent (>= 2x the drift scale) keeps the non-periodic field's
// seam far outside the visible region for typical scenes. Re-baked only when the seed changes.
[numthreads(8, 8, 1)]
void BakeCloudCoverage (uint2 tid : SV_DispatchThreadID) {
    uint2 res = Cloud.CoverageRes.xx;
    if (any(tid >= res)) return;
    float2 uv = (float2(tid) + 0.5f) / float2(res);
    float2 xz = uv * Cloud.CoverageExtent;
    float cov; uint cell_id;
    EvaluateCoverageField(xz, cov, cell_id);
    CloudCoverageOutput[tid] = float4(cov, 0.0f, 0.0f, 1.0f);
}

// ------------------------------------------------------------------
// March-time density composition
// ------------------------------------------------------------------
// HZD-style cloud-type height profiles, interpolated over the weather map's type
// channel (0 = stratus, 0.5 = cumulus, 1 = cirrus). Heights are normalized layer
// coordinates (0 = HeightFloor, 1 = HeightCeil). All types share the flat-bottom
// shape: a quick ramp from the base, a soft fade at the type's own ceiling.
// Returns (bottom fade end, top fade start, top fade end, density multiplier).
float4 CloudTypeProfile (float type_t) {
    float4 stratus = float4(0.05f, 0.25f, 0.35f, 0.6f);
    float4 cumulus = float4(0.10f, 0.50f, 0.60f, 1.0f);
    float4 cirrus  = float4(0.55f, 0.85f, 0.95f, 0.4f);
    float t = saturate(type_t);
    return t < 0.5f ? lerp(stratus, cumulus, t * 2.0f)
                    : lerp(cumulus, cirrus, t * 2.0f - 1.0f);
}

// Nubis remap: linear remap of v from [in_min, in_max] to [out_min, out_max], clamped.
// This is the core operator of the Schneider (SIGGRAPH 2015) cloud density pipeline.
// Used at three stages: (1) dilate Perlin-Worley with Worley fBm, (2) coverage threshold,
// (3) detail edge erosion. The clamped form preserves solid cores (values at/above in_max
// map to out_max) while zeroing values below in_min — the key to eroding ONLY edges.
float remap (float v, float in_min, float in_max, float out_min, float out_max) {
    return out_min + saturate((v - in_min) / max(in_max - in_min, 1e-5f)) * (out_max - out_min);
}

// Consistent cumulus height gradient (Nubis approach): a SINGLE profile applied uniformly
// across the whole layer — no per-cloud variation. The shape noise + coverage provide all
// horizontal variety; the height gradient only shapes the vertical density distribution.
// Classic cumulus: flat (sharp) base, full billowy body, gradual dome taper at top.
float CumulusHeightGradient (float h) {
    // Flat cumulus base: a SHARP ramp at the condensation level (5% of the layer ≈ 100 m)
    // so every cloud shares a clean horizontal base line (uniform base is a valid low-cumulus
    // simplification). The top taper starts high (0.80) and is short, so the shape noise's
    // Worley bumps show through as cauliflower instead of being smoothed into one big dome.
    float bottom = smoothstep(0.0f, 0.05f, h);
    float top    = 1.0f - smoothstep(0.80f, 1.0f, h);
    return bottom * top;
}

// Per-cloud top height fraction (normalized layer height). LOW cumulus humilis is a FLAT
// pancake (vertical thickness only a few hundred metres in the ~2 km layer), so the top is
// SHORT and scales with the cloud's own size:
//   (1) SIZE coupling: the top tracks the local coverage value — a big patch (cov → 1) is a
//       taller dome, while a small/lone cell (cov near the carve threshold) is a short,
//       near-flat wisp. This stops a narrow "single-pixel" cloud reading as a tall column:
//       it has low cov, so it stays short instead of stretching to the full cloud height.
//   (2) Regional variety: a low-frequency periodic Perlin so neighbouring regions differ in
//       overall cloud height (a few taller domes among many short humilis). Periodic over
//       the coverage tile so it tiles with the coverage map (no seam).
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
// A low-frequency periodic Perlin at ~5 km wavelength — coarser than a single cloud so a cloud
// is one uniform shape, but fine enough that neighbouring clouds differ. This is what breaks
// the monotony of the uniform taper: without it every cloud is the identical "nail" cone.
// Returns [0,1].
float CloudShapeVariation (float2 xz) {
    float tile = Cloud.CoverageExtent;
    float cells = 3.0f;  // ~5.3 km per shape region
    return FBMPerlin2Periodic(xz / tile * cells, cells, Cloud.CoverageSeed + 4321u, 3);
}

// Cumulus height gradient: flat base + height-decaying taper (下宽上窄), whose SHAPE varies
// per cloud. `shape_var` in [0,1] shifts the DOME START so some clouds are fuller/rounder and
// some taper earlier, but the top is always a smoothstep DOME — never the sharp pow() cone
// that read as the monotonous "nail" (钉子). The base stays full so all clouds share the same
// flat condensation base.
float CumulusHeightGradientVarying (float h, float top_frac, float shape_var) {
    // Crisper base ramp (3.5% of the layer ~ 70 m): the condensation level is sharp in real
    // cumulus, and Doubao comparisons flagged the missing "flat cloud base" — the previous
    // 6% ramp + detail erosion left the base visibly domed/frayed even with the erosion
    // gate below. The bottom smoothstep is also PER-CLOUD FLAT: it depends only on the
    // absolute layer height, so every cloud in a region shares one horizontal base line.
    float bottom    = smoothstep(0.0f, 0.035f, h);
    float nh        = saturate(h / max(top_frac, 0.05f));
    // Dome starts HIGH (0.55-0.75): the top silhouette is carved by the height-contracting
    // coverage threshold in EvaluateCloudDensity (crispy Worley lobes), so this multiplicative
    // dome only bounds the extreme top instead of softly fading the whole upper cloud — the
    // old low dome_start (0.35-0.62) multiplied most of the upper body down uniformly and
    // read as a foggy round blob ("卡通感", Doubao).
    float dome_start = lerp(0.55f, 0.75f, shape_var);  // round -> more tapered
    float dome      = 1.0f - smoothstep(dome_start, 1.0f, nh);
    return bottom * dome;
}

// Coarse LOD density: thresholded coverage × height gradient. Used by the cone/mip LOD
// blend in EvaluateCloudDensity for far march steps and the light march, where the
// high-frequency 3D shape texture would cause excessive per-jitter variance. The coverage
// field is smooth (~2km patches) so the coarse density has near-zero temporal variance.
//
// Thresholding cov via remap(cov, 1-cov, 1, 0, 1) carves clearings the same way the full
// pipeline carves them via remap(base, 1-cov, 1) — without this, cov*hg fills in uniform
// density everywhere coverage > 0, producing a continuous opaque deck instead of discrete
// cloud bodies. remap(cov, 1-cov, 1, 0, 1) simplifies to saturate((2*cov - 1) / cov):
//   cov <= 0.5 → 0 (clearing), cov = 0.75 → 0.67, cov = 1.0 → 1.0.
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
// the low-frequency clustering field (channel A) so broad regions alternate between
// solid decks and scattered puffs - this is what breaks the "uniform blob grid" look.
// The octave count is march-time: extra weights zero out and the rest renormalizes, so
// the cvar applies live without a re-bake.
float CombineShapeDensity (float4 shape) {
    float3 w = float3(0.625f, 0.25f, 0.125f);
    if (Cloud.DensityOctaves < 2) w.y = 0.0f;
    if (Cloud.DensityOctaves < 3) w.z = 0.0f;
    float base = saturate(dot(shape.rgb, w) / (w.x + w.y + w.z));

    float clustering = saturate(shape.a * 1.6f - 0.3f);
    return base * lerp(1.0f, clustering, 0.55f);
}

// Perlin-Worley shape combine (prototype stage P1-1 / GPU Pro 7): channel A is the
// Perlin-Worley signal, RGB are the three center-high Worley octaves (1 - F1) forming a
// low-frequency FBM that reinforces dense cores - "clumpy inflation" with round, rolling
// edges instead of faceted Worley spheres. Both shape.a and shape.rgb are center-high
// (max near cloud centers, min in clearings), so the combine multiplies them rather than
// the previous sign-flipping affine form that was a workaround for the reversed bake.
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
    // centers, so the remap lower bound moves up to leave genuine low values for
    // coverage to carve. The pow(., 1.4) sharpens the core/edge contrast so the shape
    // has solid centers with wispy fringes instead of a uniform mush.
    float remapped = saturate((s - 0.42f) / (0.92f - 0.42f));
    return pow(remapped, 1.4f);
}

// The Worley octave mix is naturally bright (every 1 - F1 channel stays high near its
// feature points, and the fine octaves fill the gaps), so the raw combination centers
// around ~0.85 - a mushy field where the coverage remap erodes almost nothing. Push
// the distribution toward a cloud-like balance (dense cores, open sky between).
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

// Henyey-Greenstein phase function: probability of scattering from direction `wi` into
// direction `wo`, parameterized by anisotropy g (>0 forward, <0 back, 0 isotropic).
// Used to weight the single-scatter sun contribution by the view/light angle.
float HenyeyGreenstein (float cos_theta, float g) {
    float g2 = g * g;
    float denom = 1.0f + g2 - 2.0f * g * cos_theta;
    return (1.0f - g2) / (4.0f * 3.14159265f * max(denom * sqrt(denom), 1e-8f));
}

// ------------------------------------------------------------------
// Preintegrated cloud sun-energy LUT (B1, Nubis multi-scatter octaves)
// ------------------------------------------------------------------
// E(cos_theta, tau) = sum_{n=0..4} a^n * HG(g0^(n+1), cos_theta) * exp(-tau * 2^-n):
// the n-th scattering order is more isotropic (g decays geometrically), travels a shorter
// effective optical depth (extinction halves per bounce, Wrenninge), and carries less
// energy (a^n). Baking the sum replaces the per-sample BeerPowder + ms_octave hand terms
// with ONE texture tap that includes the single-scatter phase*Beer as its n=0 octave —
// removing the failure modes those approximations introduced (dark ghost plates, flat
// shadows, powder edge hacks). The per-sample march code samples CloudLightingLUT.
static const uint  kCloudLightLUTRes    = 64;
static const float kCloudLightLUTTauMax = 12.0f;
Texture2D<float4>   CloudLightingLUT;            // march-time sample (see the march loop)
RWTexture2D<float4> CloudLightingLUTOutput;      // bake target

[numthreads(8, 8, 1)]
void BakeCloudLightingLUT (uint2 tid : SV_DispatchThreadID) {
    if (any(tid >= uint2(kCloudLightLUTRes, kCloudLightLUTRes))) return;
    float cos_t = (float(tid.x) + 0.5f) / float(kCloudLightLUTRes) * 2.0f - 1.0f;
    float tau   = (float(tid.y) + 0.5f) / float(kCloudLightLUTRes) * kCloudLightLUTTauMax;
    float a  = saturate(Cloud.MultiScatter);   // octave energy attenuation (reparameterized)
    float g0 = Cloud.PhaseG;
    float e = 0.0f;
    // 6 octaves at high energy (a~0.9): cloud albedo is ~0.9 in reality — the lit face of a
    // cloud viewed with the sun behind the camera is BACKWARD scattering, where every HG
    // lobe is near its floor; ONLY the accumulated high-order (near-isotropic) octaves make
    // lit faces bright. a=0.75 left E(backward)~0.05 (gray-black faces, user report);
    // a~0.9 + the 6th octave doubles it to the physically-expected level.
    //
    // TAU RESPONSE per octave: HZD's exp(-tau * 2^-n) weakens the optical-depth response of
    // high orders (n=5 divides tau by 32), so thick shadow columns barely darken until
    // tau > 10 — measured as "明暗平化" (lit-top/shadow-base contrast only 1.29:1; real cumulus
    // photos are ~1.8:1). Physically, order-n light has traversed n legs — the effective
    // optical depth does NOT shrink to near zero with n. Each octave keeps a meaningful tau
    // response (floor 0.75 of tau; 0.60 left deep bodies ~2x too bright through the
    // intensity multiplier — the "mostly flat white, faint base shading" evaluation).
    [unroll]
    for (int n = 0; n < 6; n++) {
        float gn = sign(g0) * pow(abs(g0), float(n + 1));
        float an = pow(a, float(n));
        float tn = tau * lerp(0.75f, 1.0f, exp(-float(n) * 0.9f));
        e += an * HenyeyGreenstein(cos_t, gn) * exp(-tn);
    }
    CloudLightingLUTOutput[tid] = float4(e, 0.0f, 0.0f, 1.0f);
}

// Cone/mip density sampling: the full-cell march jitter spans `step_world` meters along the
// ray. At mip 0 each frame's jitter hits different texels → high per-frame variance that
// temporal accumulation must converge. Sampling at a coarser LOD averages over ~the step cell
// and returns a stable value instead, reducing per-frame noise.
//
// The density field is anisotropic: the horizontal texel (DensityTileSize*cells_xz / DensityRes
// ≈ 62 m) is far larger than the vertical texel (layer_thickness / DensityRes), so vertical
// jitter — which moves the sample through the cloud's steep base/top gradients — is a major
// noise source. The horizontal texel keeps the LOD conservative: near steps (< 62 m) get full
// detail; the light march (250 m) reads mip ~1.6-2 (prefiltered, smooth shadows).
//
// IMPLEMENTATION: the texture has a full mip chain (BakeCloudTextureMips), so this value is a
// REAL SampleLevel LOD — hardware trilinear filtering low-passes the actual density field
// (structure-preserving). The old analytic coverage-slab blend was removed (it flattened
// structure and inflated coverage).
float ComputeDensityConeMip (float step_world) {
    float cells_xz     = clamp(round(Cloud.DensityFrequency), 4.0f, 32.0f);
    // Use the HORIZONTAL texel as the LOD reference (not the geometric mean). The horizontal
    // texel (~125 m) is the scale at which the density field has meaningful variation in the
    // marching direction; the vertical texel (~15.6 m) is smaller but the vertical structure
    // is dominated by the analytic height gradient, not the texture. Using the horizontal texel
    // keeps the LOD conservative: near steps (< 125 m) get full detail, only far steps and the
    // light march (250 m) blend toward the coarse coverage density.
    float horiz_texel  = Cloud.DensityTileSize * cells_xz / float(Cloud.DensityRes);
    float raw_mip      = log2(max(step_world / horiz_texel, 1.0f));
    return clamp(raw_mip, 0.0f, 4.0f);
}

// Compose the cloud density at a world position. Prototype (cloud_prototype) order:
// shape noise -> cumulus height profile (flat base, per-cloud top) -> coverage
// threshold remap -> edge-only detail erosion -> density scale. The legacy path
// (coverage map disabled) keeps the original global-coverage behavior for A/B.
//
// `density_mip` (default 0) selects the mip level for the shape/detail texture samples.
// The main march passes a distance-derived mip so distant samples use a filtered (lower-
// frequency) version of the density field, which compensates for the coarser step size at
// range (HDRP "ErosionMipOffset" / cone-sampling technique). 0 = full resolution.
float EvaluateCloudDensity (float3 world, float density_mip = 0.0f) {
    // cells per texture period (x/z); vertical: one period per DensityTileSizeY,
    // stacked to cover the layer (no vertical wrap inside the cloud band).
    float cells_xz = clamp(round(Cloud.DensityFrequency), 4.0f, 32.0f);
    float layer_thick0 = max(Cloud.HeightCeil - Cloud.HeightFloor, 1e-4f);
    // tile_scale.y == the full layer thickness: the texture's [0,1] in Y maps exactly to the
    // cloud band, so it never repeats in Y (no horizontal slab repeats) regardless of how many
    // vertical Worley cells the bake laid down (BakeCloudDensity uses cells_y > 1 for billowy
    // vertical structure — see that comment).
    float3 tile_scale = float3(Cloud.DensityTileSize * cells_xz,
                               layer_thick0,
                               Cloud.DensityTileSize * cells_xz);

    // ---- coverage field: baked 2D weather map (one texture fetch replaces ~15-20
    // procedural noise evals; see BakeCloudCoverage). Tiles over Cloud.CoverageExtent. ----
    // The coverage AMOUNT (r.cloud.density.coverage) is baked into the map via cov_bias in
    // EvaluateCoverageField (bake-time, NOT march-time — keeps the march a single fetch).
    // The cvar triggers a coverage re-bake on change (see r_cloud.cpp, like coverage.seed),
    // so it is live-ish: change it, the map re-bakes next frame. Default 0.32 gives
    // scattered cumulus (~30% sky cloud); 0.65+ saturates to a connected deck.
    float cov = saturate(Cloud.Coverage);
    if (Cloud.UseCoverageMap != 0) {
        // R-only: the procedural bake (BakeCloudCoverage) writes G = 0, so a .rg read made
        // cloud_type = 0 and silently scaled every procedural cloud's top height to 0.65x
        // (the lerp(0.65, 1.10, type) multiplier below). A G-channel cloud-type mix only
        // makes sense with an authored weather map that actually writes G.
        cov = CloudCoverageMap.SampleLevel(LinearWrapSampler, world.xz / Cloud.CoverageExtent, 0).r;
        // Cheap early-out (M1), threshold LOWERED from 0.02 to 0.005: only genuinely-clear
        // pixels skip the texture samples. The soft edge below keeps the [0, 0.04] band
        // continuous (no binary gate → no jitter at cloud/sky edges).
        if (cov <= 0.005f) return 0.0f;
    }

    // ---- cone/mip LOD (from step size, see ComputeDensityConeMip) ----
    // 0 = full shape+detail pipeline (near steps). 1+ = real filtered mip levels
    // (hardware trilinear over the generated chain low-passes the ACTUAL density —
    // structure-preserving, unlike the removed analytic coverage-slab blend). Far
    // samples (light march at 250 m, far/empty-skip view steps) read prefiltered
    // density, which removes the per-sample high-frequency variance that fed both
    // temporal noise AND the frozen-dither static grain.
    float lod_factor = saturate(density_mip / 3.0f);
    // Per-cloud BASE ALTITUDE variation: real cumulus condensation levels vary by a couple
    // hundred metres between air masses, so cloud bases form at slightly different heights —
    // a single fixed HeightFloor aligned every cloud's base into one ruler-straight line
    // ("底部云排布齐平无层次", Doubao). A low-frequency periodic Perlin (~2 cells per coverage
    // tile, several km) offsets the effective floor smoothly per REGION, keeping each
    // individual cloud's base flat (the offset varies slower than a cloud's footprint).
    float base_offset = (FBMPerlin2Periodic(world.xz / Cloud.CoverageExtent * 2.0f, 2.0f,
                                            Cloud.CoverageSeed + 777u, 2) - 0.5f) * 300.0f;
    float h_global = (world.y - Cloud.HeightFloor - base_offset) / layer_thick0;
    // Per-cloud top height + shape (shared by full and coarse paths so the far LOD keeps the
    // same big/small + round/pointy hierarchy as the near path — otherwise distant clouds
    // flatten to a deck of identical cones).
    float top_frac  = CloudTopFraction(world.xz, cov);
    float shape_var = CloudShapeVariation(world.xz);

    // Pure coarse early-out: skip ALL 3D texture sampling for far samples.
    if (Cloud.UsePWShape != 0 && Cloud.UseCumulusProfile != 0 && lod_factor >= 0.99f) {
        return CoarseLodDensity(cov, h_global, top_frac, shape_var) * Cloud.DensityScale;
    }

    // ---- shape noise (baked; octave weights applied at march time) ----
    // With tile_scale.y == layer_thick (see above), the texture's [0,1] in Y maps exactly
    // to the cloud band, so it never wraps and cannot produce slab repeats. A small vertical
    // domain warp (driven by horizontal position) still adds per-column vertical variety so
    // the single Worley cell's dome doesn't read as one flat sheet — but the amplitude is
    // kept modest in world units (the texture coordinate space is now 1 period = full layer).
    // (A horizontal curl-noise warp experiment lived here; it interacted with the erosion
    // scale and was removed with the density-chain revert — see BakeCloudDetail.)
    float3 shape_uv = world / tile_scale;
    float2 warp_freq = world.xz / (Cloud.DetailTileSize * 3.0f);
    float warp_x = FBMPerlin2(warp_freq + float2(0.0f, 17.3f), Cloud.DensitySeed + 8800u, 3) - 0.5f;
    float warp_z = FBMPerlin2(warp_freq + float2(53.1f, 0.0f), Cloud.DensitySeed + 9900u, 3) - 0.5f;
    float vert_warp = (warp_x + warp_z) * 0.5f; // ~[-0.5, 0.5]
    shape_uv.y += vert_warp * 0.04f; // ~4% of the layer — enough vertical variety without a wavy base

    float4 shape4 = CloudDensity.SampleLevel(LinearWrapSampler, shape_uv, density_mip);
    float density;

    if (Cloud.UsePWShape != 0 && Cloud.UseCumulusProfile != 0) {
        // ====================================================================
        // NUBIS DENSITY PIPELINE (Schneider, SIGGRAPH 2015).
        // 4 stages, each using the remap() operator:
        //   (1) Dilate Perlin-Worley base with Worley fBm
        //   (2) Apply a CONSISTENT height gradient (no per-cloud variation)
        //   (3) Coverage threshold (carve clearings)
        //   (4) Detail erosion at edges (Worley, inverted at base)
        // The height gradient is uniform — the shape noise + coverage provide ALL horizontal
        // variety. This replaces the previous per-cloud-top / width-modulation approach which
        // used multiple extra Perlin fields that introduced coherent grid/ridge artifacts.
        // ====================================================================

        // Billowy dilation weights lean toward the FINER Worley octaves (500m/250m) so the
        // dilation imprints small cauliflower bumps on the smooth Perlin-Worley base; the
        // coarse 2000m octave only sets the broad body envelope. The full-range dilation
        // bound (fbm - 1.0, i.e. [-1, 0]) keeps interiors continuous — a weak bound
        // (fbm - 0.9, meteoros form) leaves the base a smooth round blob ("月饼" reading
        // with the cell-dominant coverage; validated A/B in the pre-rewrite state).
        float3 worley_w = float3(0.28f, 0.36f, 0.36f);
        float worley_fbm = dot(shape4.rgb, worley_w);
        float base = remap(shape4.a, worley_fbm - 1.0f, 1.0f, 0.0f, 1.0f);

        // (2) Cumulus height gradient with per-cloud top (big domes vs short clouds).
        float hg = CumulusHeightGradientVarying(h_global, top_frac, shape_var);
        base *= hg;

        // (3) Coverage threshold with HEIGHT CONTRACTION (下宽上窄 + cauliflower tops):
        // remap with (1 - cov_eff) as the lower bound, where cov_eff CONTRACTS quadratically
        // toward the cloud's own top (normalized height nh). Two effects:
        //   (a) Near the top, the higher carve threshold lets the high-frequency Worley
        //       structure decide what survives — crispy cauliflower lobes instead of the
        //       smooth multiplicative dome fade (which read as a foggy round blob).
        //   (b) Less of the base survives at height, so clouds narrow horizontally toward
        //       their tops — the classic cumulus "wider base, narrower top" silhouette.
        // MIRenderer's coverage field is a saturating [0,1] field (0 = clear sky, 1 = patch
        // center). (The HZD weather-map form `remap(base, cov, 1) * cov` assumes a soft
        // coverage in ~[0.3, 0.8] and breaks at cov=1, hollowing out patch centers.)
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
        // the bottom of the layer (flat-base gate — real cumulus condensation levels are
        // sharp and horizontal), and HEIGHT-DIFFERENTIATED: weak in the solid lower body
        // (0.25x, keeps volume) ramping to ~1.8x at the cloud's top so the inverted
        // erosion carves cauliflower lobes exactly where the billow structure lives.
        // Sampled at the NATIVE detail tile (the removed curl experiment read these
        // octaves from a 4x-broader coordinate — 4x oversized erosion features).
        if (Cloud.UseDetail != 0 && full_density > 0.0f) {
            float3 detail_coord = world / Cloud.DetailTileSize;
            float4 detail4 = CloudDetail.SampleLevel(LinearWrapSampler, detail_coord, density_mip);
            float detail_fbm = dot(detail4.rgb, float3(0.625f, 0.25f, 0.125f));
            float detail_mod = lerp(detail_fbm, 1.0f - detail_fbm, saturate(h_global * 10.0f));
            float nh_erode = saturate(h_global / max(top_frac, 0.05f));
            float erosion_scale = lerp(0.25f, 1.8f, smoothstep(0.10f, 0.85f, nh_erode));
            float erosion = detail_mod * Cloud.DetailErosion * erosion_scale
                          * smoothstep(0.0f, 0.12f, h_global); // flat-base gate
            full_density = remap(full_density, erosion, 1.0f, 0.0f, 1.0f);
        }

        // Cone/mip LOD: the texture samples above ALREADY read the requested mip level
        // (real mip chain since the BakeCloudTextureMips pass exists — hardware trilinear
        // filtering low-passes the actual field, structure-preserving). The old analytic
        // blend toward CoarseLodDensity replaced distant clouds with a coverage slab that
        // flattened structure and inflated coverage (+70% cloud pixels, measured) — removed.
        density = full_density;
        if (density <= 0.0f) return 0.0f;
    } else {
        // ====================================================================
        // LEGACY PATH (A/B comparison): the previous multi-stage approach.
        // ====================================================================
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
            // DetailTileSize). The old vertical override (y -> cloud layer) stretched the
            // detail's vertical features to the full layer thickness (~20x coarser than
            // horizontal), which read as high-frequency VERTICAL streaks and made tile_size
            // appear not to affect the vertical detail. The texture wraps seamlessly (periodic
            // Worley), so the finer vertical repeat is just invisible high-frequency noise.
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

// Beer-Powder light modulation. `beer` is the Beer-Lambert light transmittance from the
// light-direction march (1.0 = nothing between sample and sun, 0 = fully shadowed).
//
// We want two things the plain `beer` term does not give:
//   (a) correct directional self-shadowing — thick bodies (low beer) go dark; THIS is what
//       `beer` already provides, and we keep it as the base so bright sun-facing tops stay
//       bright (beer≈1 → light≈1).
//   (b) the "powder" darkening of THIN edges seen back-lit — a thin cloud edge has low
//       optical depth so beer≈1 (no shadow), but real clouds still look slightly darker
//       there due to the powder effect. We approximate that with an additive term
//       proportional to (1 - beer^2) * powder_factor, scaled down so it never dominates.
//
// The previous implementation multiplied beer by (1-beer^2), which zeroed the light term
// at beer=1 (bright tops went black) — that was the bug making clouds uniformly dark.
float BeerPowder (float beer, float powder_factor) {
    float powder = 1.0f - beer * beer; // grows with optical depth (0 at bright tops → 1 at shadowed)
    // Additive edge/depth darkening; strength tunable, clamped so it can't exceed ~50%.
    float darken = saturate(powder_factor) * powder * 0.5f;
    return max(beer - darken, 0.0f);
}

// Sample the sun-direction optical depth from a point inside the cloud toward the sun,
// returning the resulting light transmittance (how much sunlight reaches the sample after
// self-shadowing through the cloud column above it toward the light). This replaces the old
// "vertical approximation" (light_dist from the layer top using a single density sample),
// which produced flat shading with no real directional self-shadowing.
//
// Marches `LightSteps` samples of length `LightStepSize` meters toward Cloud.SunDirection,
// accumulating Beer-Lambert extinction. When SunDirection.y is very small (sun near the
// horizon) the light path stays inside the layer for a long distance; the fixed sample
// budget still covers it (just with coarser sampling). When LightSteps == 0 the caller
// falls back to the cheap vertical approximation for A/B comparison.
// NOTE: must be defined AFTER EvaluateCloudDensity (DXC does not resolve forward references
// to free functions across the file).

// Spatiotemporal dither that combines IGN (low-discrepancy, good temporal coverage) with a
// per-pixel hash offset that BREAKS IGN's inherent ~4px grid period. Pure IGN on the pixel
// grid produces a visible halftone-like lattice in the final image because the same 4-pixel
// phase pattern repeats across the whole screen. Adding a hash-derived fractional offset to
// the IGN input coordinate decorrelates neighboring pixels' phases without reintroducing the
// white-noise clumping IGN was meant to avoid.
//
// The hash offset folds FrameIdx so the decorrelation ROTATES temporally — this avoids the
// frozen-spatial-grain artifact that a STATIC per-pixel offset produces (a fixed dither
// texture that survives temporal convergence and reads as static noise on smooth cloud
// bodies). The cost is higher per-frame variance (the offset is independent each frame),
// which must be handled by temporal accumulation + the YCoCg neighborhood clip. `pixel` is
// the screen pixel (DispatchThreadID); `salt` differentiates independent dithers within the
// same pixel (e.g. per march-step, per light-step).
float CloudDither (uint2 pixel, uint salt, uint frame) {
    uint h = pcgHash(uint3(pixel, salt ^ frame * 0x9E3779B9u));
    float hashOffset = float(h & 0x00FFFFFFu) / float(0x00FFFFFFu); // [0,1)
    float ign = InterleavedGradientNoise(float2(pixel) + 0.5f.xx + hashOffset * 7.3f.xx,
                                         float(frame));
    return frac(ign + hashOffset);
}

float SampleLightTransmittance (float3 p, float3 sun_dir, float step_density_scale, uint2 march_pixel) {
    uint n = Cloud.LightSteps;
    if (n == 0u) return 1.0f; // caller handles the vertical fallback
    float step = Cloud.LightStepSize;
    float optical_depth = 0.0f;
    // DETERMINISTIC midpoint sampling (HZD/Nubis style — their light march uses fixed sample
    // offsets). The previous full-cell per-frame jitter made every view sample's shadow a
    // per-frame random variable: pixels whose jittered light samples landed in dense cells
    // got dark "cavity" pits (块状龋齿), and the temporal pass needed hundreds of frames to
    // average them out (slow convergence). A fixed midpoint offset is mildly biased toward
    // the cell center, but the light-path density is pre-filtered by the cone-mip LOD below
    // so the bias is small and — crucially — STABLE: the shadow pattern no longer flickers
    // and the temporal accumulation converges the (already much lower-variance) view-march
    // residual within the dense warm-up alone.
    // Per-pixel dither + TEMPORAL low-discrepance rotation. A frame-FROZEN per-pixel
    // dither (the old `CloudDither(march_pixel, 0x51, 0)`) converges to a DIFFERENT
    // fixed sub-cell offset per pixel — spatial noise the temporal pass can NEVER
    // average out (measured as the "static fine grain" Doubao flagged on every view;
    // switching to a constant dither visibly reduced it). The fix rotates the offset by
    // a golden-ratio fractional step per frame: each pixel's samples walk the sub-cell
    // uniformly, and the temporal EMA averages them into the true integral. The old
    // "animated jitter causes cavities" problem applied to FULL-CELL random jitter on
    // the raw high-frequency field; here the amplitude is one light-step SUB-cell and
    // the density is prefiltered through the real mip chain (LOD ~1.6-2 at 250 m
    // steps), so per-frame variance is small and converges within the warm-up.
    // CONSTANT dither: with real mips prefiltering the light path (LOD ~1.9 at 75 m steps),
    // the slab coherence the dither existed to break is already suppressed. A per-PIXEL
    // dither (frozen OR animated) turns into shading speckle: frozen = permanent spatial
    // grain; animated = temporal grain that the 1/16-refresh EMA only partially averages
    // (~30% residual after 150 frames) — the "均匀颗粒/暗部点绘" reading. Deterministic
    // midpoint everywhere = no grain of either kind.
    float light_dither = 0.5f;
    [loop]
    for (uint i = 0; i < n; i++) {
        float3 sp = p + sun_dir * (step * (float(i) + light_dither));
        // LOD: cone mip at the FULL light step size (the 250 m step maps to mip ~2 with
        // 62 m texels). The prefiltered density low-passes the light path — with a lesser
        // scale (0.8) the view-march jitter moved each sample's light-ray ORIGIN over the
        // residual high-frequency band, showing as shading stipple (light_beer variance
        // is the dominant residual noise source after the density-side fixes).
        float d = EvaluateCloudDensity(sp, ComputeDensityConeMip(step));
        optical_depth += d * step;
    }
    // step_density_scale folds in the per-sample extinction; Cloud.Extinction is per unit
    // density, so optical_depth * Extinction is the dimensionless optical depth.
    return exp(-optical_depth * Cloud.Extinction * step_density_scale);
}

// ------------------------------------------------------------------
// Screen-space ray march
// ------------------------------------------------------------------
// Intersect the camera ray with the cloud layer slab (world-space horizontal band
// [HeightFloor, HeightCeil]). t is in meters along the unnormalized ray (see
// Camera.hlsl: |rd| scales with the linear depth). Rays pointing away from the layer,
// or horizontal rays below/above it, miss.
bool IntersectCloudLayer (float3 ro, float3 rd, out float t_near, out float t_far) {
    bool inside = ro.y >= Cloud.HeightFloor && ro.y <= Cloud.HeightCeil;
    t_near = t_far = 0.0f;
    if (inside) {
        // Camera inside the layer: march from the camera to the layer boundary in the
        // ray's vertical direction, capped by a horizon distance - the layer is
        // horizontally unbounded, but the density field's features live at the noise
        // lattice scale, so a few tiles suffice (the cap also keeps very shallow rays
        // from blowing up the step spacing). A huge t_far here - e.g. the 1e9 "infinite"
        // geometry depth for empty pixels - would spread the fixed step count over
        // millions of meters, and each step's wrap-sampled density would land on a
        // pseudo-random texel (snowy noise).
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

// Sparse sampling active-pixel test (Nubis 1/16 temporal reconstruction). When SparsePattern
// != 0, only one pixel per 4x4 block is marched each frame (16-frame cycle for full coverage).
// Inactive pixels are reconstructed from reprojected history by the temporal pass — this is
// what lets a pixel avoid the jittery march source 15/16 frames and is the main anti-edge-
// popping mechanism (the user's "忽隐忽现" symptom). SparsePattern==0 disables (dense).
// The SAME function is recomputed in CloudTemporalMain so the temporal pass knows which
// pixels were sampled this frame (no extra mask texture needed — option c).
bool SparseActive (uint2 pixel, uint frame) {
    if (Cloud.SparsePattern == 0u) return true;
    // Per-block phase offset: decorrelates the sparse pattern. The old fixed linear scan
    // (cell = (frame&3, frame>>2)) marched every 4x4 block's cell in lockstep, so the active
    // pixels formed a rigid grid whose 4-pixel X-phase rotated like a "shutter" each frame —
    // leaving a static 4x4 weave that reads as regular vertical stripes (the user's "垂向纹路").
    // Shifting the 16-frame phase by a fixed per-block hash keeps each pixel marching exactly
    // once per cycle (uniform coverage) while de-aligning adjacent blocks, so the weave no
    // longer lines up into stripes. Deterministic (same hash in march + temporal passes).
    // PER-CYCLE ROTATION (+ cycle * 7): the camera carries a period-8 Halton TAA jitter, so
    // any FIXED period-16 refresh schedule locks each pixel to ONE camera-jitter phase (16
    // is a multiple of 8) — every refresh re-injected the same sub-pixel camera offset and
    // the pixel converged to the value AT THAT OFFSET, never to its true pixel mean: a
    // frozen 4x4-block-coherent pattern that no amount of accumulation removes (measured
    // +0.019 mean drift after 600 frames, 92% of the variance block-coherent). Rotating the
    // phase by an odd step each 16-frame cycle makes the refresh residue walk over all
    // camera-jitter phases, restoring an unbiased per-pixel mean.
    uint2 block = pixel >> 2;
    uint phase = (frame + (pcgHash(uint2(block)) & 15u) + (frame / 16u) * 7u) & 15u;
    uint2 cell = uint2(phase & 3u, phase >> 2);
    return (pixel.x & 3u) == cell.x && (pixel.y & 3u) == cell.y;
}

// Per-pixel warm-up (Nubis-style): a pixel whose temporal accumulation count is still low —
// it just entered the view / was disoccluded, so the temporal pass reset its history count to
// 1 — must be marched DENSELY until it re-converges, instead of waiting 16 frames for its
// sparse slot. This is what makes newly-revealed clouds (camera rotation) converge as fast as
// the initial reset, instead of taking ~250 frames. The count lives in the history depth
// texture's G channel (written by CloudTemporal). Load at the same half-res pixel: for a
// static camera that is exactly this pixel's own accumulation; after a camera move the temporal
// pass resets disoccluded pixels' counts, so the NEXT frame this forces a dense warm-up (one
// frame of lag, negligible). Matches r.cloud.warmup.frames (~20 dense samples).
static const float kPerPixelWarmupCount = 16.0f;
bool NeedsPerPixelWarmup (uint2 pixel) {
    if (Cloud.SparsePattern == 0u) return false;   // dense mode has no sparse slot to override
    float count = HistoryDepthCount.Load(int3(pixel, 0)).g;
    return count < kPerPixelWarmupCount;
}

[numthreads(8, 8, 1)]
void CloudRayMarch (uint2 DispatchThreadID : SV_DispatchThreadID) {
    CameraParameters C = GetActiveCamera();
    // The march runs at a downsampled resolution: guard against the half-res film
    // dimensions (HalfFilmDimensions), NOT the full-res C.FilmDimensions.
    uint2 half_dims = uint2(Cloud.HalfFilmDimensions_X, Cloud.HalfFilmDimensions_Y);
    if (any(DispatchThreadID >= half_dims)) return;

    // Sparse sampling early-out (Nubis 1/16): inactive pixels write the sky sentinel and
    // return without marching. The temporal pass reconstructs them from reprojected history
    // (15/16 frames carry history — this is the anti-edge-popping mechanism). Sentinel is
    // the same sky convention (a=1, depth=1e9) so the texture is fully defined for upscale.
    // A pixel with a low accumulation count (newly revealed / disoccluded) overrides the
    // sparse pattern and marches DENSELY until it re-converges (per-pixel warm-up).
    // DebugMode 7 (reference transmittance march) bypasses sparse entirely: the reference
    // must sample EVERY pixel EVERY frame so frame-averaging it yields an unbiased ground
    // truth for Stage-A convergence testing of the production path.
    bool march_this_pixel = (Cloud.DebugMode == 7)
                         || SparseActive(DispatchThreadID, GetViewFrameIndex());
    if (!march_this_pixel) {
        march_this_pixel = NeedsPerPixelWarmup(DispatchThreadID);
    }
    if (!march_this_pixel) {
        CloudOutput[DispatchThreadID] = float4(0.0f, 0.0f, 0.0f, 1.0f);
        CloudDepthOutput[DispatchThreadID] = 1e9f;
        return;
    }

    // Map the half-res pixel to NDC. The half-res grid spans the same UV [0,1] range as
    // full-res, so UV = (pixel + 0.5) / half_dims. Use the shared UVToNDC2 conversion
    // (which applies the renderer's Y-flip convention: NDC.y = -2*(UV.y-0.5)).
    float2 half_uv = (float2(DispatchThreadID) + 0.5f) / float2(half_dims);
    float2 NDC2 = UVToNDC2(half_uv);
    float3 ro = NDC2ToCameraOrigin(C, NDC2);
    float3 rd = NDC2ToCameraDirectionUnnormalized(C, NDC2); // t in meters

    float t_near, t_far;
    if (!IntersectCloudLayer(ro, rd, t_near, t_far)) {
        CloudOutput[DispatchThreadID] = float4(0.0f, 0.0f, 0.0f, 1.0f);
        CloudDepthOutput[DispatchThreadID] = 1e9f;
        return;
    }

    // Sample the full-res geometry depth at the corresponding full-res pixel. Map the
    // half-res pixel back to full-res coordinates for the depth lookup.
    float2 full_pixel = half_uv * float2(C.FilmDimensions);
    float ReversedZDepth = G_Depth.Load(uint3(uint2(full_pixel), 0));
    // Empty pixels (ReversedZDepth = 0) are treated as infinitely far away (not far plane).
    float linear_depth = ReversedZDepth == 0 ? 1e9f : ReversedZDepthToLinearDepth(C, ReversedZDepth);
    t_far = min(t_far, linear_depth);
    // Safety cap on the marched distance: extremely shallow rays can still produce a
    // huge layer path (e.g. entering the layer near the horizon from below), which would
    // spread the fixed step count over millions of meters and decorrelate the
    // wrap-sampled densities into snow.
    t_far = min(t_far, t_near + kCloudMaxMarchDistance);
    if (t_far <= t_near) {
        CloudOutput[DispatchThreadID] = float4(0.0f, 0.0f, 0.0f, 1.0f);
        CloudDepthOutput[DispatchThreadID] = 1e9f;
        return;
    }

    // ------------------------------------------------------------------------
    // [Stage-A reference] DebugMode 7: SIMPLEST unbiased transmittance march.
    // Fixed uniform steps over the SAME [t_near, t_far] domain as production
    // (layer intersection + geometry-depth clip + max-distance clamp above), ONE
    // animated per-step jitter, no adaptive step, no empty-space skip, no distance
    // LOD, no transmittance early-out, no lighting. Averaging many raw frames of
    // this kernel yields the ground-truth transmittance the production march +
    // temporal reconstruction must converge to (and its per-frame std is the
    // noise scale of an ideal jittered estimator).
    // ------------------------------------------------------------------------
    if (Cloud.DebugMode == 7) {
        // 512 steps: at the worst-case 30 km layer path this is ~60 m/step — the density
        // texel scale. A coarse-step reference (96 steps = 200-800 m) is NOT a ground
        // truth: jittered sampling of a nonlinear integrand with large steps carries a
        // Jensen bias (E[exp(-sigma*dl)] >= exp(-E[sigma]*dl)) that overestimates
        // transmittance by ~0.05 mean-abs — larger than the effects under test.
        const uint kRefSteps = 512;
        float ref_step = (t_far - t_near) / float(kRefSteps);
        float ref_T = 1.0f;
        [loop]
        for (uint i = 0; i < kRefSteps; i++) {
            float j = CloudDither(DispatchThreadID, i + 100u, GetViewFrameIndex());
            float t_mid = t_near + (float(i) + j) * ref_step;
            float3 p = ro + rd * t_mid;
            float d = EvaluateCloudDensity(p, 0.0f);
            ref_T *= exp(-d * Cloud.Extinction * ref_step);
        }
        CloudOutput[DispatchThreadID] = float4(ref_T.xxx, ref_T);
        CloudDepthOutput[DispatchThreadID] = t_far;
        return;
    }

    uint MaxSteps = max(Cloud.MarchSteps, 1u);

    // Frame index for IGN's per-frame temporal offset (see the march-start phase below).
    uint FrameIdx = GetViewFrameIndex();

    float3 radiance = 0.0f;
    float transmittance = 1.0f;
    float accumulated_density = 0.0f;
    float march_end_t = t_far;
    // RADIANCE-WEIGHTED CENTROID depth: the transport depth for temporal reprojection.
    // The old march-exit depth (transmittance-cutoff point = the FAR side of the last
    // cloud layer) sat ~2x farther than where the visible light actually comes from,
    // under-shifting the parallax transport by half and smearing carried content under
    // camera translation (mode-8 measured +1.04 half-texel where the radiance-weighted
    // expectation is ~2 at this scene's depths).
    float centroid_w = 0.0f;
    float centroid_t = 0.0f;

    // Phase function + multi-scatter ambient (precomputed once for the whole march).
    // DUAL HG phase (Nubis): a forward lobe (silver lining when backlit) plus a backward
    // lobe (base/ambient glow seen from below). A single HG can't represent both — it either
    // over-brightens forward scatter (blown rim) or under-lights the backward direction.
    float3 view_dir = normalize(-rd);
    // Scattering angle = angle between the light TRAVEL direction (sun -> sample) and the
    // view direction (sample -> camera). SunDirection points TOWARD the sun, so the light
    // travels along -SunDirection. The HG phase must peak when the two align (forward
    // scattering) — this is what produces the backlit "silver lining" rim when the camera
    // looks toward the sun. Using dot(view_dir, +SunDirection) inverted the sign and gave
    // BACKWARD scattering for backlit clouds, killing the rim (prior bug).
    float cos_theta = dot(view_dir, -Cloud.SunDirection);
    // HZD dual-lobe phase (HGModified, Schneider 2015): a forward lobe (anisotropy g) plus a
    // TIGHT "silver-lining" lobe (g ~ 0.89). The max() keeps the baseline forward scattering
    // while adding a bright rim where the view is nearly aligned with the sun — the backlit
    // "silver lining" that makes thin edges read as glowing/translucent instead of opaque
    // plaster. Replaces the previous blended backward lobe (which over-lit the flat underside).
    float phase_fwd = HenyeyGreenstein(cos_theta, Cloud.PhaseG);
    float silver_base = HenyeyGreenstein(cos_theta, 0.89f);
    // NOTE: the final per-sample phase (march loop) combines these angle terms with a
    // THINNESS boost on the silver lobe: real silver lining lives on thin translucent edges
    // where the light penetrates. Applying the lobe uniformly at all densities outlined
    // EVERY edge equally and read as an artificial contour ("人工勾边感", Doubao).
    float phase_iso = 1.0f / (4.0f * 3.14159265f);
    // Sky-dome ambient: cool diffuse BLUE-SKY light that lifts the shadowed underside from
    // dead black to a dark cool blue-gray. Real cloud shadows are lit by the sky dome, NOT by
    // the (possibly warm, low-sun) direct beam — deriving the fill from raw SunIrradiance
    // tinted shadows warm at low sun elevations ("脏灰"). Use the sun's LUMINANCE with an
    // explicit cool tint so shadows stay blue-gray at any sun color. The underside must stay
    // clearly DARKER than the lit top (shadow logic), so the strength (Cloud.Ambient) is kept
    // modest. Modulated per-sample by (1 - light_beer): strongest in shadow, fades on the
    // lit side.
    // (An EnvironmentMap 5-tap hemisphere integration was tried for "atmosphere fusion";
    // with the dominant lower-hemisphere tap it mostly read the below-horizon region of the
    // sky cube — bright gray haze — filling shadow interiors with flat gray instead of the
    // graduated blue-gray this constant gives. Reverted.)
    float3 sky_ambient_radiance = dot(Cloud.SunIrradiance, 0.333f.xxx) * float3(0.38f, 0.56f, 0.94f);

    // -------------------------------------------------------------------------
    // Distance-dependent step march with transmittance early-out.
    //
    // CRITICAL design constraint for temporal stability: the step size must be a pure
    // function of the ray parameter t (and the fixed step index i), NOT of the sampled
    // density. If step size reacted to a discrete density test (e.g. "if density > 0 use
    // small step, else use big step"), a tiny camera move could flip a sample from 0 to >0
    // at a coverage boundary, cascading a completely different step sequence down the rest
    // of the ray — the temporal pass cannot reproject that, so it reads as shape flickering.
    //
    // Strategy: step size grows with distance along the ray. Near the camera (looking up
    // through a thin vertical cloud band) steps are small and uniform → accurate, stable.
    // Far away (grazing the horizon, long path through the layer) steps grow large → the
    // ray is covered efficiently and distant clouds (which are small in screen space) don't
    // need per-meter resolution. Both regimes are handled by one smooth formula.
    //
    // Empty-space efficiency comes from EvaluateCloudDensity's internal coverage early-out
    // (cov <= 0.005 → return 0 in a few instructions) plus the transmittance early-out below
    // (stop entirely once the cloud column is opaque).
    // -------------------------------------------------------------------------
    // Early-out floor 0.005 (was 0.02): the cutoff pins deep-column transmittance at the
    // threshold, biasing opaque interiors +0.02 vs the full integral (E2-a isolation:
    // removing it cut the march bias by 0.003). 0.005 keeps the perf win with ~4x less bias.
    const float TransmittanceCutoff = 0.01f;

    // -------------------------------------------------------------------------
    // VIEW-STABLE ADAPTIVE STEP (industry-standard: HDRP / Frostbite / HZD).
    //
    // step(t) grows with the ABSOLUTE world distance t along the ray, then is clamped to
    // [kMinStep, kMaxStep]:
    //   - near camera (t≈0): step ≈ kMinStep  (fine, accurate close-up sampling)
    //   - far away (t large): step → kMaxStep (efficient; distant clouds are sub-pixel anyway)
    //   - the growth factor kStepGrowth controls how aggressively far-field steps coarsen.
    //
    // Two earlier designs both failed:
    //   1. MarchRange-normalized step (t_near + Range*f(i)): every step's world position was a
    //      function of the TOTAL path length, so rotating the camera (which changes Range) moved
    //      the same world point to a different step index → clouds changed shape with view angle.
    //   2. CONSTANT step: view-stable but O(N) cost over the full 20 km path, far too slow.
    // step(t)=f(absolute t) is the fix: the SAME world point at the SAME distance always gets
    // the SAME step size regardless of view angle (view-stable), AND far-field steps coarsen
    // (efficient). This is exactly how HDRP (_MaxStepSize + distance falloff) and Frostbite do it.
    //
    // CONCENTRIC-RING ALIASING — the key subtlety. A previous distance-dependent step combined
    // with an EVEN sampling phase (t_cur = t_near + i*step) produced concentric rings: all rays
    // at the same distance t sample at the same phase, coherently aliasing the density field on
    // each distance shell. The fix is NOT to abandon adaptive step (that costs performance) but
    // to break the phase coherence with a PER-PIXEL, PER-FRAME phase offset on the start
    // position (HDRP: integrationNoise*stepS; HZD: blue-noise start offset). Each pixel then
    // samples the density field at a different phase on each distance shell, and the temporal
    // pass converges the residual dither. The per-pixel phase is why the rings don't come back.
    //
    // EMPTY-SPACE SKIP. wasEmpty tracks whether the PREVIOUS sample hit cloud; in clear sky the
    // step quadruples (kMaxStep is already large there, but this also shortens the near-field
    // clearings). This is a LOCAL property (does THIS pixel have cloud here), not a function of
    // distance t, so it introduces no coherent ring pattern. Combined with the adaptive step,
    // a 20 km horizon path crosses clear sky in a handful of iterations instead of hundreds.
    // -------------------------------------------------------------------------
    // Tuned sweet spot (measured): kMaxStep=80 -> jitter ±40m = 0.32 density texel (125m).
    // Below ~100m, temporal ALPHA std drops sharply (p99 0.029 -> 0.020, -34%) AND spatial grain
    // drops too (fine steps integrate the density field more smoothly per sample). Above ~100m
    // jitter spans >0.4 texel and noise returns to baseline (kMax=120/400 measured no improvement).
    // Cost: dense frame ~12.7ms -> sparse ~6.4ms (measured). The SPARSE 1/16 path
    // (r.cloud.sparse.pattern=16, see SparseActive) is now the DEFAULT and WORKS: an early
    // version injected a 4x4 "weave" (rigid lockstep active grid) and stale-carry bias, but
    // the current implementation fixes both — per-block hash phase decorrelation (no stripes),
    // per-pixel warm-up (newly-revealed pixels march dense), real-sample accumulation count
    // (no under-converged weave), and the temporal pass skips the neighborhood clip for sparse
    // active pixels (no fake-sky bias). Measured: ALPHA p99 0.0204 -> 0.0036 (-82%), RGB p99
    // 0.0214 -> 0.0034 (-84%), no detectable 4x4 weave, identical brightness/coverage.
    const float kMinStep   = 30.0f;
    const float kMaxStep   = 64.0f;
    const float kStepGrowth = 0.04f;  // step_dt = kMinStep + t*growth (per-meter), clamped to kMaxStep

    // Per-pixel + per-frame phase offset on the START position (HDRP integrationNoise*stepS).
    // This is the ring-breaker: every pixel samples the density field at a different phase on
    // each distance shell, so the adaptive step can't form coherent concentric aliasing. The
    // phase offset is bounded to one near-field step so it never shifts the sample by more than
    // kMinStep meters — small enough that the temporal pass converges the residual dither.
    //
    // SPATIAL dither uses INTERLEAVED GRADIENT NOISE (IGN) — not white noise. White noise
    // (pcgHash per pixel) has low-frequency energy that clumps into visible bands/slabs on the
    // regular pixel grid; temporal averaging of spatially-correlated samples can't remove it.
    // IGN is a low-discrepancy sequence on the 2D pixel grid: consecutive pixels get maximally
    // spread phases, pushing the residual aliasing to high frequency where the bilateral
    // upscale + temporal pass actually converge it. IGN is what HDRP/UE use for ALL ray-march
    // dithering (volumetric clouds/fog, shadow ray threshold, stochastic SSR). The FrameIdx
    // argument drives IGN's internal per-frame offset (a ~(47,17)*0.695 walk per frame) so
    // consecutive frames sample DIFFERENT phases at the same pixel → temporally incoherent.
    float ignPhase = CloudDither(DispatchThreadID, 0u, FrameIdx);
    float t_cur = t_near + ignPhase * kMinStep;   // seed phase ∈ [0, kMinStep) — initial sub-cell offset
    bool wasEmpty = false; // accelerate after the first empty sample (updated in the loop)
    [loop]
    for (uint i = 0; i < MaxSteps; i++) {
        // Adaptive step anchored to absolute distance t (view-stable), then empty-space skip.
        float step_dt = clamp(kMinStep + t_cur * kStepGrowth, kMinStep, kMaxStep);
        // In clear sky, quadruple the step (capped 600 m). NOTE: finer skip variants
        // (flat x2/128 m, progressive x2->x4) measured as bias/perf trades that both
        // lose: flat x2 halves the Jensen transmittance bias (0.020 -> 0.014) but costs
        // +2 ms/frame; progressive gives the perf back but also the bias (0.023). The
        // x4 cell bias (~0.02 transmittance, marginally thinner clouds) is below the
        // visible threshold — the budget stays with image quality elsewhere.
        step_dt = wasEmpty ? min(step_dt * 4.0f, 600.0f) : step_dt;
        float t_next = t_cur + step_dt;
        if (t_cur >= t_far) break;
        t_next = min(t_next, t_far);
        // Integrated length for this sample (clamped at boundaries).
        float seg_dt = t_next - max(t_cur, t_near);

        // FULL-CELL midpoint jitter (HDRP-style): the sample lands at a uniformly-random
        // position within [t_cur, t_next], not the fixed midpoint. This is REQUIRED for the
        // march integral to be temporally UNBIASED — a fixed midpoint biases every step's
        // contribution toward the cell center, and because the adaptive step grows with distance
        // (up to kMaxStep=400m), the BIAS GROWS with distance too, so distant clouds have a
        // coherent, per-frame-stable error that reads as banding / slab structure temporal
        // accumulation cannot remove (it converges to the biased value, not the true one).
        // Full-cell jitter means each frame samples a different sub-position but the EXPECTED
        // value is the true integral; IGN + temporal accumulation converges to the unbiased
        // result. The jitter is keyed by pixel + step index + frame (low-discrepancy 2D+T).
        // CRITICAL: jitter amplitude scales with the LOCAL step size (not kMinStep), so far
        // cells (400m) get the full ±200m spread they need, not the ±30m a kMinStep-scaled
        // jitter would give (which left distant samples nearly coherent → ring banding).
        // Reducing the amplitude (capping) biases the integral toward the cell midpoint —
        // this was tried and rejected because the bias manifests as visible slab/layer
        // artifacts in the cloud body. The correct variance-reduction path is cone/mip
        // sampling (smoothing the DENSITY FIELD at coarse steps, unbiased), not reducing
        // the jitter amplitude.
        float midJitter = CloudDither(DispatchThreadID, i + 100u, FrameIdx);
        float t_mid = max(t_cur, t_near) + seg_dt * midJitter;
        float3 p = ro + rd * t_mid;
        // Main march: distance LOD (real mips — structure-preserving prefilter). A
        // fractional SampleLevel LOD trilinearly blends the chain, so the LOD varies
        // smoothly with t (view-stable). Beyond ~2 km a density texel subtends less
        // than a half-res pixel, so filtering it costs nothing visible but halves the
        // per-sample jitter variance of distant clouds.
        float dist_mip = clamp(log2(max(t_mid / 2000.0f, 1.0f)), 0.0f, 3.0f);
        float density = EvaluateCloudDensity(p, dist_mip);
        // Update empty-space skip flag for the NEXT iteration: a non-empty sample means we
        // are inside cloud, so the next step reverts to the fine adaptive step; an empty
        // sample means clear sky, so the next step quadruples to cross it faster. The 4x
        // multiplier on an already-clamped step (≤ kMaxStep*4 = 1600 m) could in principle
        // leap a thin cloud band, but the per-pixel phase + the immediately-reverted fine
        // step on re-entering cloud keep this from producing coherent aliasing.
        wasEmpty = (density <= 0.0f);
        if (density > 0.0f) {
            float sigma = density * Cloud.Extinction;
            float step_transmittance = exp(-sigma * seg_dt);
            transmittance *= step_transmittance;

            // Light-direction self-shadowing: march a few samples toward the sun and
            // accumulate the optical depth, giving real directional shadows (clouds shadow
            // themselves on the side away from the sun). LightSteps==0 falls back to the
            // cheap vertical approximation for A/B comparison.
            //
            // Cheap-light mode (HZD/Schneider): once the accumulated view transmittance is
            // low (< 0.3), this sample sits deep in an already-opaque column — the sunlight
            // reaching it is negligible AND its contribution is multiplied by transmittance
            // (< 0.3) anyway, so the full light march is wasted there. Treat it as fully
            // shadowed instead. This cuts most of the light-march cost (the march is the
            // main per-frame bottleneck) without a visible self-shadowing change, because the
            // samples it skips contribute little to the image.
            float light_beer;
            if (Cloud.LightSteps > 0u && transmittance >= 0.3f) {
                light_beer = SampleLightTransmittance(p, Cloud.SunDirection, 1.0f, DispatchThreadID);
            } else if (Cloud.LightSteps > 0u) {
                // Deep in an already-opaque view column: skip the full light march, but do
                // NOT hard-clamp the shadow to pitch black. The vertical single-sample
                // approximation (local sigma over the remaining column to the layer top)
                // is smooth, varies with local density, and is continuous with the full
                // march near the branch boundary. The 0.04 floor keeps a faint deep-fill
                // so dense bodies shade rather than go dead black ("gray shadow plates"
                // appear when this floor drops near zero and the ambient flattens what's
                // left).
                float light_dist_deep = (Cloud.HeightCeil - p.y) / max(Cloud.SunDirection.y, 1e-4f);
                light_beer = max(exp(-sigma * light_dist_deep), 0.04f);
            } else {
                float light_dist = (Cloud.HeightCeil - p.y) / max(Cloud.SunDirection.y, 1e-4f);
                light_beer = exp(-sigma * light_dist);
            }
            // Preintegrated sun energy (B1): ONE LUT tap covers the single-scatter
            // phase*Beer (the n=0 octave) AND the multi-scatter octaves — replacing the
            // BeerPowder + ms_octave hand terms whose failure modes (dark ghost plates,
            // flat shadows, edge hacks) kept recurring. See BakeCloudLightingLUT.
            float tau_light = -log(max(light_beer, 1e-4f));
            float lut_u = saturate(cos_theta * 0.5f + 0.5f);
            float lut_v = saturate(tau_light / kCloudLightLUTTauMax);
            float e_sun = CloudLightingLUT.SampleLevel(LinearEdgeSampler,
                                                       float2(lut_u, lut_v), 0).r;
            // Thin-selective silver excess over the baked single lobe, kept OUTSIDE the LUT:
            // it depends on the local VIEW density (thin rims), which the (cos, tau) LUT
            // domain cannot see. HEAD magnitudes (0.7 base, +2x thin) — the boosted form
            // (1.0 base, +3x, 1.8x thin band) pushed sparkle noise at cloud edges. Gated by
            // `thin` and the single-scatter Beer so the lobe lives on sun-facing translucent
            // edges only, never in deep shadow bodies.
            float thin = 1.0f - saturate(density * 2.5f);
            float silver_excess = max(0.7f * silver_base * (1.0f + 2.0f * thin) - phase_fwd, 0.0f)
                                * thin * light_beer;
            float3 sun_scatter = Cloud.SunIrradiance * (e_sun + silver_excess)
                               * Cloud.LightIntensity;
            // Cool sky ambient fills the shadow side (light_beer low); fades on the lit side.
            // Scaled by Cloud.Ambient (r.cloud.march.ambient) — the cvar existed but was never
            // wired, so the fill was uncontrolled and washed cloud bases to uniform white
            // (Doubao: "渲染云几乎无暗部"). With it wired, 0.1-0.2 gives naturally dark,
            // cool-shadowed bases under a backlit sun.
            float3 sky_ambient = sky_ambient_radiance * Cloud.Ambient * phase_iso * 4.0f * (1.0f - light_beer);
            float3 scatter = sun_scatter + sky_ambient;
            radiance += transmittance * sigma * seg_dt * scatter;
            {
                float w = transmittance * sigma * seg_dt * dot(scatter, 0.333f.xxx);
                centroid_w += w;
                centroid_t += w * (0.5f * (t_cur + t_next));   // segment midpoint
            }

            accumulated_density += density * seg_dt;
            march_end_t = t_next;

            // Early-out: cloud column is opaque, remaining samples contribute negligibly.
            if (transmittance < TransmittanceCutoff) break;
        }

        // Advance to the next step (view-stable: t_next is an absolute world distance).
        t_cur = t_next;
    }

    // Debug modes rewrite the output for density-field debugging (see file header).
    float3 out_rgb = radiance;
    if (Cloud.DebugMode == 1) {
        out_rgb = (1.0f - transmittance).xxx; // integrated density
    } else if (Cloud.DebugMode == 2) {
        out_rgb = transmittance.xxx;
    } else if (Cloud.DebugMode == 3) {
        // Slice of the composed density field at DebugSliceHeight: intersect the camera
        // ray with that height plane and evaluate the density (pseudo-colored).
        float t_slice = (Cloud.DebugSliceHeight - ro.y) / rd.y;
        if (t_slice > 0.0f) {
            float3 p = ro + rd * t_slice;
            float d = EvaluateCloudDensity(p);
            // /DensityScale normalizes to the raw composed density [0,1]; *1.6 keeps
            // mid-density structure visible (the old *10 saturated everything > 0.1 to
            // white, hiding the puff/crevice pattern).
            out_rgb = lerp(float3(0.05f, 0.1f, 0.3f), 1.0f.xxx,
                           saturate(d / max(Cloud.DensityScale, 1e-3f) * 1.6f));
        } else {
            out_rgb = 0.0f;
        }
    } else if (Cloud.DebugMode == 5) {
        // [diagnostic] light-march optical depth: evaluate the FIRST in-cloud sample along
        // each ray and output tau_light (0..12) pseudo-colored R, with its normalized layer
        // height in G — verifies the light march actually measures deep tau in cloud bases.
        float3 p = 0.0f.xxx;
        bool found = false;
        float tau_out = 0.0f; float h_out = 0.0f;
        [loop]
        for (uint i = 0; i < 128u && !found; i++) {
            float t_test = t_near + float(i) * 60.0f;
            if (t_test >= t_far) break;
            float3 sp = ro + rd * t_test;
            float dtest = EvaluateCloudDensity(sp);
            if (dtest > 0.0f) {
                float lb = SampleLightTransmittance(sp, Cloud.SunDirection, 1.0f, DispatchThreadID);
                tau_out = -log(max(lb, 1e-6f));
                h_out = saturate((sp.y - Cloud.HeightFloor) / max(Cloud.HeightCeil - Cloud.HeightFloor, 1e-4f));
                found = true;
                p = sp;
            }
        }
        if (found) {
            // e_sun the march would use at this sample (cos_theta of the march)
            float3 vd = normalize(-rd);
            float ct = dot(vd, -Cloud.SunDirection);
            float e = CloudLightingLUT.SampleLevel(LinearEdgeSampler,
                float2(saturate(ct * 0.5f + 0.5f), saturate(tau_out / 12.0f)), 0).r;
            out_rgb = float3(saturate(tau_out / 12.0f), h_out, saturate(e * 8.0f));
        } else out_rgb = 0.0f.xxx;
    } else if (Cloud.DebugMode == 6) {
        // [diagnostic] raw CloudLightingLUT visualization: x = u (cos_theta -1..1),
        // y = v (tau 0..12). Direct read of the LUT content for bake verification.
        float u = float(DispatchThreadID.x) / max(float(C.FilmDimensions.x - 1.0f), 1.0f);
        float v = float(DispatchThreadID.y) / max(float(C.FilmDimensions.y - 1.0f), 1.0f);
        float e = CloudLightingLUT.SampleLevel(LinearEdgeSampler, float2(u, v), 0).r;
        out_rgb = float(saturate(e * 8.0f)).xxx;
    } else if (Cloud.DebugMode == 4) {
        // Y-profile diagnostic: each pixel column samples the RAW composed density along a
        // vertical line through the cloud layer at a FIXED world (x,z), parameterized only by Y.
        // The horizontal axis of the image maps to Y from HeightFloor (left) to HeightCeil (right).
        // Each pixel row uses a slightly different (x,z) probe column so the whole image shows
        // many independent Y-profiles stacked vertically — a vertical bright stripe in this image
        // means a Y-height where density is systematically high/low across MANY xz columns (true
        // banding), NOT a rendering/march artifact. Bypasses ray marching entirely.
        float diag_layer_thick = max(Cloud.HeightCeil - Cloud.HeightFloor, 1e-4f);
        float u = float(DispatchThreadID.x) / max(float(C.FilmDimensions.x - 1), 1.0f);
        float y_world = Cloud.HeightFloor + u * diag_layer_thick;
        // Probe column: scan a range of x across the image rows so we see spatial variation.
        float v = float(DispatchThreadID.y) / max(float(C.FilmDimensions.y - 1), 1.0f);
        float x_probe = lerp(-1500.0f, 1500.0f, v);
        float z_probe = 0.0f;
        float3 probe = float3(x_probe, y_world, z_probe);
        float d = EvaluateCloudDensity(probe);
        out_rgb = lerp(float3(0.02f, 0.05f, 0.15f), 1.0f.xxx, saturate(d * 5.0f));
    }

    // Debug mode 6 maps the whole screen to LUT texels; force alpha=0 (cloud present) so
    // composition displays the channel everywhere instead of gating it by march transmittance.
    float out_alpha = (Cloud.DebugMode == 6) ? 0.0f : transmittance;
    CloudOutput[DispatchThreadID] = float4(out_rgb, out_alpha);
    // Cloud depth for temporal reprojection + bilateral upscale. Store the RADIANCE-
    // WEIGHTED CENTROID t (where the visible light comes from — the correct parallax
    // reference for reprojection; the march-exit t was ~2x too far, under-shifting the
    // transport). Fall back to the exit t when no energy was accumulated (fully
    // shadowed columns); sky / no-cloud pixels get a sentinel far value.
    float out_depth = (centroid_w > 1e-6f) ? (centroid_t / centroid_w) : march_end_t;
    CloudDepthOutput[DispatchThreadID] = (transmittance >= 0.999f) ? 1e9f : out_depth;
}
