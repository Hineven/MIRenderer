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
    float  _pad0; float _pad1;
};
ConstantBuffer<CloudParameters> Cloud;

Texture3D<float4>  CloudDensity;         // 128^3 world-tiling shape noise (RGBA: warped Worley 1/2/4 + clustering)
Texture3D<float4>  CloudDetail;          // 64^3 high-frequency Worley detail (RGBA, octaves 1/2/4/8) for edge erosion
Texture2D<float4>  CloudCoverageMap;     // CPU weather map: R = coverage, G = cloud type
Texture2D<float>   G_Depth;              // reversed-Z geometry depth (march clip)
RWTexture2D<float4> CloudOutput;         // RGB = cloud radiance, A = transmittance
RWTexture2D<float>  CloudDepthOutput;    // march-end t distance (R32_FLOAT, for temporal reprojection + upscale)
RWTexture3D<float4> CloudDensityOutput;  // shape bake target
RWTexture3D<float4> CloudDetailOutput;   // detail bake target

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
void EvaluateCoverageField (float2 xz, out float cov, out uint cell_id) {
    // Coverage field redesign to kill disk artifacts.
    //
    // Root cause of the recurring "disk-like" circular cloud silhouettes: the original
    // field was dominated by a single-point Worley (1 - F1). Each Voronoi feature point
    // produces a RADIALLY SYMMETRIC dome, and no amount of domain warping removes that
    // per-point radial symmetry — a warped dome is still locally circular, so threshold
    // slices still read as disks (confirmed objectively: max disk-score 0.85 vs 0.45 for
    // a genuinely irregular blob). Anisotropic stretch only turns circles into ellipses.
    //
    // Fix: drive the patch envelope primarily from multi-octave Perlin (whose iso-contours
    // are inherently irregular and never circular), and demote the Worley to a secondary
    // term that supplies per-patch discrete identity (cell_id for the per-cloud seed)
    // without dictating the silhouette. The Worley is also domain-warped so even its
    // secondary contribution cannot re-impose a round shape.
    float2 wuv = xz / Cloud.CoverageMapScale;
    float2 warp_off;
    warp_off.x = FBMPerlin2(xz / (Cloud.CoverageMapScale * 1.4f), Cloud.CoverageSeed + 911u, 3) - 0.5f;
    warp_off.y = FBMPerlin2(xz / (Cloud.CoverageMapScale * 1.4f) + 57.3f, Cloud.CoverageSeed + 977u, 3) - 0.5f;
    float f1;
    Worley2DF1(wuv + warp_off * 1.2f, Cloud.CoverageSeed, f1, cell_id);
    float cell = 1.0f - f1;  // kept only for cell_id + a mild discrete boost
    // Broad drift (km scale): modulates cloud CLUSTER density (where decks form), but is
    // NOT the silhouette driver — too broadband alone, it connects everything into a sheet.
    float drift = FBMPerlin2(xz / Cloud.CoverageDriftScale, Cloud.CoverageSeed + 31u, 4) - 0.5f;
    // Patch-scale Perlin (PRIMARY silhouette driver, non-integer ratio of map_scale for
    // delocking): its iso-contours are irregular, so thresholding it carves discrete,
    // organic-edged cloud bodies — NOT circular Worley domes. Higher octave count gives
    // enough high-frequency detail that the carved bodies have varied, non-round outlines.
    float patch = FBMPerlin2(xz / (Cloud.CoverageMapScale / 1.7f), Cloud.CoverageSeed + 71u, 4) - 0.5f;
    float cov_bias = (saturate(Cloud.Coverage) - 0.30f) * 0.9f;
    // Envelope: patch-scale Perlin dominates the silhouette (carves discrete bodies via
    // its iso-contours); drift only biases WHERE clusters form (broad); the Worley cell
    // adds a mild discrete modulation so the field still feels patchy rather than sheet.
    // The narrow smoothstep window keeps the carved bodies distinct (clear sky between).
    float envelope = patch + 0.35f * drift + 0.20f * cell + cov_bias;
    cov = smoothstep(0.10f, 0.40f, envelope);
    cov = saturate(cov);
}

// Periodic gradient Perlin (prototype perlin3) for the bake: lattice corners wrap mod
// `period` per axis so the noise tiles with exactly that period.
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

// ------------------------------------------------------------------
// Density field bake (warped Worley octaves + clustering into RGBA)
// ------------------------------------------------------------------
[numthreads(4, 4, 4)]
void BakeCloudDensity (uint3 DispatchThreadID : SV_DispatchThreadID) {
    uint3 res = Cloud.DensityRes.xxx;
    if (any(DispatchThreadID >= res)) return;

    // Base Worley cells on x / z; the y cell count follows the tile aspect ratio so
    // noise features are near-isotropic in world space (the y tile is shorter than
    // x / z; rounding keeps the residual anisotropy under ~7%). The octave multipliers
    // {1, 2, 4} double/halve these counts, and each octave's wrap period equals its
    // coverage exactly - seamless on the texture wrap for all channels.
    // Prototype semantics: one noise feature spans DensityTileSize (x/z) and
    // DensityTileSizeY (y); `DensityFrequency` = feature cells per texture period
    // (x / z), the vertical stacks enough periods to cover the cloud layer.
    float cells_xz = clamp(round(Cloud.DensityFrequency), 4.0f, 32.0f);
    float layer_thick = max(Cloud.HeightCeil - Cloud.HeightFloor, 1e-4f);
    // Y banding root cause: the 3D shape texture wraps in Y with `cells_y` Worley cells,
    // and each cell's 1-F1 dome center sits at a fixed world height -> N stacked horizontal
    // slabs ("repeat N times"). For low cumulus only, pin cells_y = 1 so there is exactly
    // ONE vertical cell through the whole layer: no slab repeat at all. The trilinear Y
    // interpolation collapses to bilinear, but Y is then sampled only in [0.5, 1.0) of the
    // single cell (cloud base/top are killed by the height profile anyway), so the loss of
    // vertical noise variation is immaterial. Higher/taller cloud types will use a separate
    // generation path later.
    float cells_y = 1.0f;
    float3 base_cells = float3(cells_xz, cells_y, cells_xz);

    // Noise coordinate in cell units: q spans exactly base_cells across the texture.
    // The seed shifts the sample window by a non-integer offset (the noise is periodic,
    // so the offset cannot break the tiling).
    float3 q = (float3(DispatchThreadID) + 0.5f) / float(Cloud.DensityRes) * base_cells
             + float3(0.37f, 0.73f, 0.51f) * float(Cloud.DensitySeed);

    // Domain warp: periodic value noise displaces the Worley sampling coordinate, which
    // breaks the spherical symmetry of the raw blobs and lets adjacent cells merge into
    // irregular cloud bodies. Two octaves, both sharing the tile period (cells * k), so
    // the warped field still tiles seamlessly. Amplitudes are in base-cell units.
    float3 warp;
    warp.x = PValueNoise(q * 2.0f + float3( 0.0f, 13.7f,  5.1f), base_cells * 2.0f) - 0.5f;
    warp.y = PValueNoise(q * 2.0f + float3(41.3f,  0.0f, 91.2f), base_cells * 2.0f) - 0.5f;
    warp.z = PValueNoise(q * 2.0f + float3(17.9f, 62.4f,  0.0f), base_cells * 2.0f) - 0.5f;
    float3 warp2;
    warp2.x = PValueNoise(q * 4.0f + float3( 7.3f, 55.9f, 23.8f), base_cells * 4.0f) - 0.5f;
    warp2.y = PValueNoise(q * 4.0f + float3(83.1f, 19.4f,  0.0f), base_cells * 4.0f) - 0.5f;
    warp2.z = PValueNoise(q * 4.0f + float3(29.6f,  0.0f, 67.5f), base_cells * 4.0f) - 0.5f;
    float3 qw = q + warp * 0.42f + warp2 * 0.18f;

    // Raw shape only: coverage / height / scale / octave mixing are applied at march
    // time so their cvars never trigger a re-bake.
    float4 shape;
    shape.x = WorleyShape(qw, base_cells);              // octave x1 (large puffs)
    shape.y = WorleyShape(qw * 2.0f, base_cells * 2.0f);
    shape.z = WorleyShape(qw * 4.0f, base_cells * 4.0f);

    // Large-scale clustering: low-frequency periodic value noise decides which broad
    // regions form solid decks and which break into scattered puffs (applied at march
    // time in CombineShapeDensity). Half and full base frequency keep it far larger
    // than a single Worley cell.
    float m0 = PValueNoise(q * 0.5f + float3(31.7f, 11.3f, 74.9f), max(float3(2.0f, 1.0f, 2.0f), base_cells * 0.5f));
    float m1 = PValueNoise(q + float3(77.7f, 3.1f, 19.6f), base_cells);
    shape.w = saturate(m0 * 0.667f + m1 * 0.333f);

    if (Cloud.UsePWShape != 0) {
        // Disk-pattern root cause: a raw Worley octave 1 - F1 is a single spherical
        // dome per cell, so its 3D projection reads as a round disk. FBM-summing several
        // unwarped domes (the previous w1/w_mid/w_small all sampled the *same* unwarped
        // coordinate q) does NOT break the symmetry - the dominant w1 dome still dictates
        // a circular silhouette. The fix is to warp EVERY octave's sampling coordinate
        // with independent low-frequency Perlin fields, so each dome is stretched /
        // translated differently and their sum is an irregular, connected body rather
        // than a nest of aligned spheres.
        // Shared coarse warp (low freq so neighboring cells move coherently into clumps).
        float3 pw_warp;
        pw_warp.x = ProtoPerlin3Periodic(q * 0.5f + float3(0.0f, 13.7f, 5.1f), Cloud.DensitySeed + 100u, base_cells * 0.5f);
        pw_warp.y = ProtoPerlin3Periodic(q * 0.5f + float3(31.7f, 47.3f, 0.0f), Cloud.DensitySeed + 200u, base_cells * 0.5f);
        pw_warp.z = ProtoPerlin3Periodic(q * 0.5f + float3(71.1f, 93.7f, 0.0f), Cloud.DensitySeed + 300u, base_cells * 0.5f);
        // Warp amplitude ~0.6 cell units: large enough to slide feature points past cell
        // boundaries and merge neighbors into irregular bodies, but below 1.0 so the
        // periodic tiling stays intact (warp is added before WorleyShape's own mod wrap).
        float3 qw1 = q + pw_warp * 0.60f;
        // Per-octave secondary warps at different phases so the medium / fine domes do
        // not sit on top of the main dome (which was the other reason the sum stayed round).
        float3 pw_warp2;
        pw_warp2.x = ProtoPerlin3Periodic(q * 0.5f + float3(91.3f, 5.7f, 64.1f), Cloud.DensitySeed + 400u, base_cells * 0.5f);
        pw_warp2.y = ProtoPerlin3Periodic(q * 0.5f + float3(12.9f, 80.3f, 33.0f), Cloud.DensitySeed + 500u, base_cells * 0.5f);
        pw_warp2.z = ProtoPerlin3Periodic(q * 0.5f + float3(54.5f, 21.7f, 9.9f), Cloud.DensitySeed + 600u, base_cells * 0.5f);

        // Large scale: main convective towers (vertical stretch via anisotropic cells).
        float w1 = WorleyShape(qw1, base_cells);
        // Medium scale: bumps on tower surfaces, warped with a different field so their
        // dome centers land away from w1's centers, breaking the aligned-sphere sum.
        float3 mid_cells = base_cells * 2.5f;
        mid_cells.y = base_cells.y * 2.5f * 0.77f;
        float3 qw_mid = q * 2.5f + (pw_warp + pw_warp2 * 0.5f) * 0.45f * 2.5f;
        float w_mid = WorleyShape(qw_mid, mid_cells);
        // Small scale: fine detail on bumps (isotropic), own warp.
        float3 qw_small = q * 6.0f + pw_warp2 * 0.30f * 6.0f;
        float w_small = WorleyShape(qw_small, base_cells * 6.0f);
        // Warped octave at an intermediate scale for connected rolling bodies.
        float3 warped_cells = base_cells * 1.8f;
        warped_cells.y = base_cells.y * 1.8f * 0.77f;
        float3 qw2 = q * 1.8f + pw_warp * 0.55f * 1.8f;
        float w2 = WorleyShape(qw2, warped_cells);
        // Weighted FBM combine: center-high octaves (1 - F1) summed with decreasing
        // weights. The main octave w1 dominates for connected billowy bodies; the finer
        // octaves fill small-scale detail on the body surface. The previous max combine
        // of *inverted* octaves (1 - w) concentrated density in the clearings (where F1
        // distance is largest) and let a single nearest blob dominate each pixel - a
        // sign-reversed field of isolated lumps.
        float worley_fbm = w1 * 0.5f + w_mid * 0.25f + w2 * 0.15f + w_small * 0.1f;
        // High-frequency Perlin detail: surface texture only
        float perlin_detail = ProtoPerlin3Periodic(q * 4.0f + float3(31.0f, 31.0f, 31.0f), Cloud.DensitySeed + 31u, base_cells * 4.0f) * 0.5f + 0.5f;
        float shape_raw = worley_fbm * 0.75f + perlin_detail * 0.25f;
        // Soft remap preserving transitions (matches prototype remap(0.25, 0.70))
        float pw_result = saturate((shape_raw - 0.25f) / (0.70f - 0.25f));
        // CombineShapePerlinWorley reads shape.rgb as center-high Worley octaves for
        // low_fbm and shape.a as the Perlin-Worley signal - both center-high now.
        shape = float4(w1, w_mid, w_small, pw_result);
    }

    CloudDensityOutput[DispatchThreadID] = shape;
}

// ------------------------------------------------------------------
// Detail field bake (four Worley octaves into RGBA)
// ------------------------------------------------------------------
// High-frequency erosion noise: a small world tile (DetailTileSize) keeps features in
// the tens-of-meters range, far below the shape texture's resolution. Plain Worley is
// fine here (no warp): the detail only bites into existing edges, it never defines
// silhouettes. Cells wrap mod their count, so the texture tiles seamlessly.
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

    float4 detail;
    detail.x = WorleyShape(q, cells.xxx);
    detail.y = WorleyShape(q * 2.0f, (cells * 2.0f).xxx);
    detail.z = WorleyShape(q * 4.0f, (cells * 4.0f).xxx);
    detail.w = WorleyShape(q * 8.0f, (cells * 8.0f).xxx);
    CloudDetailOutput[DispatchThreadID] = detail;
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
    // Y banding root cause: the 3D shape texture wraps in Y with period `tile_size_y * cells_y`.
    // When that period < layer thickness, the texture repeats several times through the cloud
    // band and each repeat's high-density ridge aligns into a horizontal slab. Fix: make the Y
    // period EXACTLY the layer thickness (one period spans the whole band), so the texture
    // never repeats in Y and there is no slab. This is the cumulus-only assumption (one
    // vertical Worley cell covers the whole layer); taller cloud types will use a separate path.
    float cells_y = 1.0f;
    float3 tile_scale = float3(Cloud.DensityTileSize * cells_xz,
                               layer_thick0,
                               Cloud.DensityTileSize * cells_xz);

    // ---- coverage field (prototype P0-1): 2km Worley patches * 8km Perlin drift ----
    float cov = saturate(Cloud.Coverage);
    uint cov_cell_id = 0u;
    if (Cloud.UseCoverageMap != 0) {
        EvaluateCoverageField(world.xz, cov, cov_cell_id);
        // Cheap early-out (M1): the threshold remap below hard-zeros cov <= 0.02 anyway,
        // so clear-sky pixels can skip the shape / detail texture samples entirely.
        if (cov <= 0.02f) return 0.0f;
    }

    // ---- shape noise (baked; octave weights applied at march time) ----
    // With tile_scale.y == layer_thick (see above), the texture's [0,1] in Y maps exactly
    // to the cloud band, so it never wraps and cannot produce slab repeats. A small vertical
    // domain warp (driven by horizontal position) still adds per-column vertical variety so
    // the single Worley cell's dome doesn't read as one flat sheet — but the amplitude is
    // kept modest in world units (the texture coordinate space is now 1 period = full layer).
    float3 shape_uv = world / tile_scale;
    float2 warp_freq = world.xz / (Cloud.DetailTileSize * 3.0f);
    float warp_x = FBMPerlin2(warp_freq + float2(0.0f, 17.3f), Cloud.DensitySeed + 8800u, 3) - 0.5f;
    float warp_z = FBMPerlin2(warp_freq + float2(53.1f, 0.0f), Cloud.DensitySeed + 9900u, 3) - 0.5f;
    float vert_warp = (warp_x + warp_z) * 0.5f; // ~[-0.5, 0.5]
    shape_uv.y += vert_warp * 0.08f; // ~8% of the layer thickness — gentle vertical swirl
    float4 shape4 = CloudDensity.SampleLevel(LinearWrapSampler, shape_uv, density_mip);
    float shape = Cloud.UsePWShape != 0
        ? CombineShapePerlinWorley(shape4)
        : ShapeContrast(CombineShapeDensity(shape4));

    // ---- height profile ----
    float layer_thick = max(Cloud.HeightCeil - Cloud.HeightFloor, 1e-4f);
    float h_global = (world.y - Cloud.HeightFloor) / layer_thick;
    float height_gradient;
    float h;
    if (Cloud.UseCumulusProfile != 0) {
        // ----------------------------------------------------------------
        // FREQUENCY-DELOCKED cumulus profile.
        // The previous design keyed local_top / width / bump all to CoverageMapScale
        // with INTEGER cell counts (3, 2, 8). Because every one of those periodic
        // fields shares the same base period (CoverageMapScale), they phase-lock into
        // a standing pattern whose features line up across the whole deck — the root
        // cause of the recurring "vertical separation axis" / columnar-grid / ridge
        // artifacts. The fix is structural: give each modulator a NON-integer,
        // mutually-prime frequency ratio so no two fields ever re-align in space.
        // ----------------------------------------------------------------
        // Per-cloud top height: ~2.7 cells per coverage patch (was 3.0). 2.7 shares no
        // common factor with the Worley lattice (1.0) or the width field below (3.3),
        // so tower-height variation never sits on the same grid as the coverage blobs.
        float top_noise = ProtoPerlin3Periodic(
            float3(world.x * 2.7f / Cloud.CoverageMapScale, 0.0f, world.z * 2.7f / Cloud.CoverageMapScale),
            Cloud.DensitySeed + 4000u,
            float3(2.7f, 1.0f, 2.7f)) * 0.5f + 0.5f;
        // WIDE height range from this low-frequency field only (gentle horizontal
        // gradient -> no vertical walls); the high-frequency bump that caused ridges
        // is gone. Cauliflower detail comes from the shape texture + detail erosion.
        float local_top = 0.35f + 0.90f * top_noise; // wider height range: short puff→tall tower
        h = h_global / local_top;
        h = min(h, 1.5f); // allow slight overshoot
        // Asymmetric cumulus profile: very steep bottom ramp (flat base), and a top decay
        // that starts LATE (0.70) so the cloud body stays thick instead of thinning over
        // the whole upper half (an early 0.45 start was a major cause of the "pancake"
        // look - the body was only dense in the lower ~40% of its height).
        float bottom = smoothstep(0.0f, 0.08f, h);
        float top = 1.0f - smoothstep(0.55f, 1.1f, h); // rounder, more gradual dome top
        height_gradient = bottom * top;
        // Width modulation: ~3.3 cells per coverage patch (was 2.0). 3.3 is coprime with
        // both the Worley lattice and top_noise's 2.7, so it cannot reinforce either.
        // A small vertical (Y) component is included so this is NOT a pure XZ field — a
        // pure-horizontal modulation smears its gradient down entire vertical columns,
        // which reads as a vertical wall / axis. Letting it vary with Y breaks that.
        float width_noise = ProtoPerlin3Periodic(
            float3(world.x * 3.3f / Cloud.CoverageMapScale, (world.y - Cloud.HeightFloor) * 1.0f / layer_thick, world.z * 3.3f / Cloud.CoverageMapScale),
            Cloud.DensitySeed + 3000u,
            float3(3.3f, 1.0f, 3.3f)) * 0.5f + 0.5f;
        float width_mod = 0.55f + 0.45f * width_noise; // [0.55, 1.0] - stronger body shaping
        float h_factor = sin(3.14159f * min(h, 1.0f)); // mid=1, ends=0
        float width_effect = 1.0f - (1.0f - width_mod) * (1.0f - h_factor);
        height_gradient *= width_effect;
    } else {
        // Legacy: global smoothstep envelope (all clouds share one profile).
        h = h_global;
        height_gradient = smoothstep(0.0f, 0.25f, h) * (1.0f - smoothstep(0.55f, 1.0f, h));
    }
    float density = shape * height_gradient;

    // ---- coverage application ----
    if (Cloud.UseCoverageMap != 0) {
        // Coverage modulates where the shape survives: high cov = cloud region (lower
        // threshold so more of the shape field survives), low cov = clearing. The previous
        // hard linear remap saturate((d-(1-cov))/cov) zeroed everything below d = 1-cov,
        // which — combined with a low DensityScale — left only isolated shape peaks as
        // tiny fragmented blobs. The soft smoothstep window preserves connected bodies:
        // the lower edge fades in gradually instead of a hard cut, so mid-density shape
        // regions survive as coherent cloud masses rather than being chopped into specks.
        // Threshold tracks cov (more coverage -> lower survival threshold); the window is
        // kept narrow so clearings stay clear instead of filling with faint haze.
        float thr_lo = saturate(1.0f - cov * 1.15f);
        float thr_hi = saturate(thr_lo + 0.35f); // wider window for softer cloud edges
        density = smoothstep(thr_lo, thr_hi, density);
        if (cov <= 0.02f) density = 0.0f;
    } else {
        // Legacy: global coverage multiplier (keeps the old A/B behavior).
        density *= cov;
    }

    // ---- detail erosion ----
    if (Cloud.UseDetail != 0 && density > 0.0f) {
        // Detail texture is isotropic (equal cells per axis, see BakeCloudDetail). On XZ it
        // wraps many times across the deck — that is fine, it is high-frequency surface
        // erosion. But a Y wrap smaller than the layer thickness stacks horizontal ridges
        // (detail banding). So scale the Y coordinate to exactly one period across the layer
        // (matching the shape texture's Y convention): one detail period covers the whole band,
        // no horizontal repeat. The XZ channels keep their fine erosion frequency.
        float3 detail_coord = world / Cloud.DetailTileSize;
        detail_coord.y = (world.y - Cloud.HeightFloor) / layer_thick0; // one period over the layer
        float4 detail4 = CloudDetail.SampleLevel(LinearWrapSampler, detail_coord, density_mip);
        float hf = CombineDetailDensity(detail4);
        float modifier;
        float amount;
        if (Cloud.UseCumulusProfile != 0) {
            // Consistent erosion direction: (1 - hf) erodes where the detail field is thin
            // (cloud fringe), leaving the billowy Worley centers intact. Previously the
            // base used hf (eroding the densest detail points = pitting cores) and flipped
            // to (1 - hf) near the top, an unphysical sign change that produced smeared
            // texture. The base gets a stronger dose (wispy frayed base), tapering to a
            // lighter top dose so cauliflower bumps keep their rounded silhouette.
            float base_boost = 1.0f - smoothstep(0.0f, 0.5f, h_global); // 1 at base, 0 by mid
            modifier = (1.0f - hf) * (0.5f + 0.5f * base_boost);
            amount = modifier * Cloud.DetailErosion;
            amount *= saturate(1.0f - density * 0.8f); // protect solid cores
        } else {
            // Legacy: strongest at the base, fades toward the top.
            float base_falloff = pow(saturate(1.0f - h_global), 1.5f);
            amount = Cloud.DetailErosion * (1.0f - hf) * (0.25f + 0.75f * base_falloff);
        }
        density = saturate((density - amount) / max(1.0f - amount, 1e-4f));
        density = pow(saturate(density), 0.95f); // contrast push: lower densities drop faster
    }

    if (h_global <= 0.0f || h_global >= 1.0f) return 0.0f;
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
float SampleLightTransmittance (float3 p, float3 sun_dir, float step_density_scale, uint2 march_pixel) {
    uint n = Cloud.LightSteps;
    if (n == 0u) return 1.0f; // caller handles the vertical fallback
    float step = Cloud.LightStepSize;
    float optical_depth = 0.0f;
    // Jitter each light sample's position along the light ray to break the even-spacing
    // aliasing. Without this, samples land at a FIXED vertical spacing (step * sun_dir.y) and
    // alias against the density field into horizontal bands. We use IGN (same low-discrepancy
    // generator as the main march) keyed by the SCREEN pixel + light-step index: this couples
    // the light-march dither to the main march's, so the two dithers reinforce rather than
    // fight, and consecutive pixels/frames get maximally-spread phases (high-frequency residual
    // the temporal pass converges). The caller's DispatchThreadID identifies the march pixel;
    // the light-step index i varies the phase along the light ray.
    uint lightFrame = GetViewFrameIndex();
    [loop]
    for (uint i = 0; i < n; i++) {
        // Full-cell jitter (±0.5 step, i.e. amplitude 1.0). The sample lands at a uniformly-random
        // position within step cell [i, i+1] along the light ray, which is REQUIRED for the
        // light-march integral to be temporally UNBIASED: a smaller amplitude (e.g. 0.15) biases
        // every sample toward the cell center (i+0.5), so the integral systematically over/under-
        // estimates optical depth depending on the density gradient, and — worse — the bias is
        // COHERENT across frames, so temporal accumulation can't remove it (it converges to the
        // biased value, not the true one). Full-cell jitter means each frame samples a different
        // sub-position but the EXPECTED value is the true integral; temporal accumulation then
        // converges to the correct, unbiased result.
        // IGN (low-discrepancy in 2D pixel space + temporally rotated by the frame arg) replaces
        // white noise so the residual variance is high-frequency / converges fast.
        float jitter = InterleavedGradientNoise(
            float2(march_pixel) + float2(0.5f, float(i) * 17.0f + 0.5f), float(lightFrame));
        float3 sp = p + sun_dir * (step * (float(i) + jitter));   // full cell [i, i+1)
        float d = EvaluateCloudDensity(sp);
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

[numthreads(8, 8, 1)]
void CloudRayMarch (uint2 DispatchThreadID : SV_DispatchThreadID) {
    CameraParameters C = GetActiveCamera();
    // The march runs at a downsampled resolution: guard against the half-res film
    // dimensions (HalfFilmDimensions), NOT the full-res C.FilmDimensions.
    uint2 half_dims = uint2(Cloud.HalfFilmDimensions_X, Cloud.HalfFilmDimensions_Y);
    if (any(DispatchThreadID >= half_dims)) return;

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

    uint MaxSteps = max(Cloud.MarchSteps, 1u);

    // Frame index for IGN's per-frame temporal offset (see the march-start phase below).
    uint FrameIdx = GetViewFrameIndex();

    float3 radiance = 0.0f;
    float transmittance = 1.0f;
    float accumulated_density = 0.0f;
    float march_end_t = t_far;

    // Phase function + multi-scatter ambient (precomputed once for the whole march).
    // Two phase terms are used: the view-sun angle for single scatter, and an isotropic
    // phase (1/4pi) for the multi-scatter ambient bounce so it has no view dependence.
    float3 view_dir = normalize(-rd);
    float cos_theta = dot(view_dir, Cloud.SunDirection);
    float phase = HenyeyGreenstein(cos_theta, Cloud.PhaseG);
    float phase_iso = 1.0f / (4.0f * 3.14159265f);
    // The directional-light irradiance already carries sun color * intensity; the Ambient
    // CVar is a small constant fill, MultiScatter augments sun single-scatter with an
    // isotropic bounce that brightens shadowed cores (approximates the light that bounced
    // around inside the cloud before reaching the sample).
    float3 ambient_term = Cloud.SunIrradiance * Cloud.Ambient * phase_iso * 4.0f;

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
    // (cov <= 0.02 → return 0 in a few instructions) plus the transmittance early-out below
    // (stop entirely once the cloud column is opaque).
    // -------------------------------------------------------------------------
    const float TransmittanceCutoff = 0.02f;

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
    const float kMinStep   = 60.0f;   // near-field step (m): below the 400 m detail tile → clean
    const float kMaxStep   = 400.0f;  // far-field step (m): capped at the density feature scale
                                      //   (800 m tile); a step larger than what it samples = aliasing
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
    float ignPhase = InterleavedGradientNoise(float2(DispatchThreadID) + 0.5f.xx, float(FrameIdx));
    float t_cur = t_near + ignPhase * kMinStep;   // seed phase ∈ [0, kMinStep) — initial sub-cell offset
    bool wasEmpty = false; // accelerate after the first empty sample (updated in the loop)
    [loop]
    for (uint i = 0; i < MaxSteps; i++) {
        // Adaptive step anchored to absolute distance t (view-stable), then empty-space skip.
        float step_dt = clamp(kMinStep + t_cur * kStepGrowth, kMinStep, kMaxStep);
        // In clear sky, quadruple the step — but cap at the density feature scale (800 m tile)
        // so a single empty step can never leap an entire cloud band. This keeps the skip fast
        // (clearings crossed in a few steps) without risking skipped thin clouds.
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
        float midJitter = InterleavedGradientNoise(
            float2(DispatchThreadID) + float2(float(i) * 47.0f + 0.5f, 0.5f), float(FrameIdx));
        float t_mid = max(t_cur, t_near) + seg_dt * midJitter;
        float3 p = ro + rd * t_mid;
        float density = EvaluateCloudDensity(p);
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
            float light_beer;
            if (Cloud.LightSteps > 0u) {
                light_beer = SampleLightTransmittance(p, Cloud.SunDirection, 1.0f, DispatchThreadID);
            } else {
                float light_dist = (Cloud.HeightCeil - p.y) / max(Cloud.SunDirection.y, 1e-4f);
                light_beer = exp(-sigma * light_dist);
            }
            // Beer-Powder darkens the light-facing edge → volumetric rounded shading.
            float light_term = BeerPowder(light_beer, Cloud.PowderFactor);

            // Multi-scatter: an isotropic ambient sun bounce (independent of view angle),
            // scaled by the light transmittance so shadowed cores still get some bounce but
            // less than directly-lit tops. This is the cheap surrogate for the N-order
            // scattering integral (Schneider 2015 approximates it with two HG lobes; we use
            // one isotropic term gated by the same light_beer).
            float3 multi_scatter = Cloud.SunIrradiance * Cloud.MultiScatter * phase_iso * 4.0f
                                 * lerp(0.3f, 1.0f, light_beer);

            // Sun single-scatter + multi-scatter bounce share the global intensity boost (so
            // brightening the sun lifts both the lit edges and the bounce-lit cores); the
            // ambient_term is a separate constant fill and is NOT scaled by it.
            float3 sun_scatter = (Cloud.SunIrradiance * light_term * phase + multi_scatter)
                               * Cloud.LightIntensity;
            float3 scatter = sun_scatter + ambient_term;
            radiance += transmittance * sigma * seg_dt * scatter;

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
            out_rgb = lerp(float3(0.05f, 0.1f, 0.3f), 1.0f.xxx, saturate(d * 10.0f));
        } else {
            out_rgb = 0.0f;
        }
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

    CloudOutput[DispatchThreadID] = float4(out_rgb, transmittance);
    // Cloud depth for temporal reprojection + bilateral upscale. Store the march-exit t
    // distance; sky / no-cloud pixels get a sentinel far value so the temporal pass and
    // upscale treat them as "no depth constraint".
    CloudDepthOutput[DispatchThreadID] = (transmittance >= 0.999f) ? 1e9f : march_end_t;
}
