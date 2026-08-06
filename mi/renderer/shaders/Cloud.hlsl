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
};
ConstantBuffer<CloudParameters> Cloud;

Texture3D<float4>  CloudDensity;         // 128^3 world-tiling shape noise (RGBA: warped Worley 1/2/4 + clustering)
Texture3D<float4>  CloudDetail;          // 64^3 high-frequency Worley detail (RGBA, octaves 1/2/4/8) for edge erosion
Texture2D<float4>  CloudCoverageMap;     // CPU weather map: R = coverage, G = cloud type
Texture2D<float>   G_Depth;              // reversed-Z geometry depth (march clip)
RWTexture2D<float4> CloudOutput;         // RGB = cloud radiance, A = transmittance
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
    float cells_xz = clamp(round(Cloud.DensityFrequency), 4.0f, 32.0f);
    float cells_y = max(1.0f, round(cells_xz * Cloud.DensityTileSizeY / Cloud.DensityTileSize));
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

    // 3 base cells per axis: octave multipliers {1, 2, 4, 8} -> 3 / 6 / 12 / 24 cells,
    // i.e. erosion features from tile_size / 3 down to tile_size / 24.
    const float cells = 3.0f;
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

// The Worley octave mix is naturally bright (every 1 - F1 channel stays high near its
// feature points, and the fine octaves fill the gaps), so the raw combination centers
// around ~0.85 - a mushy field where the coverage remap erodes almost nothing. Push
// the distribution toward a cloud-like balance (dense cores, open sky between).
float ShapeContrast (float shape) {
    return saturate(smoothstep(0.25f, 0.95f, shape) * 1.15f);
}

// Combine the four baked detail octave channels (same decreasing-weight scheme as the
// shape mix; all four octaves always contribute - the detail texture is tiny, so there
// is no cvar to gate them).
float CombineDetailDensity (float4 detail) {
    float4 w = float4(0.625f, 0.25f, 0.125f, 0.0625f);
    return saturate(dot(detail, w));
}

// Compose the cloud density at a world position: the baked raw shape remapped by the
// march-time coverage, eroded by the high-frequency detail, shaped by the cloud-type
// height profile, scaled.
float EvaluateCloudDensity (float3 world) {
    float3 tile_scale = float3(Cloud.DensityTileSize, Cloud.DensityTileSizeY, Cloud.DensityTileSize);

    // Coverage / type: global multiplier modulated by the world-space weather map.
    // Sampled at march time with the map's own period (CoverageMapScale), independent
    // of the density tile period - no tiling seam - and the large-scale weather
    // variation spans the whole map instead of repeating every density tile.
    float coverage = saturate(Cloud.Coverage);
    float cloud_type = 0.5f; // cumulus when the weather map is disabled
    if (Cloud.UseCoverageMap != 0) {
        float4 weather = CloudCoverageMap.SampleLevel(LinearWrapSampler, world.xz / Cloud.CoverageMapScale, 0);
        coverage *= weather.r;
        cloud_type = weather.g;
    }
    if (coverage <= 0.0f) return 0.0f;

    float4 shape4 = CloudDensity.SampleLevel(LinearWrapSampler, world / tile_scale, 0);
    float shape = ShapeContrast(CombineShapeDensity(shape4));
    // The classic coverage remap: erode the shape wherever it falls below the coverage
    // level (coverage = 1 keeps the full shape, coverage -> 0 erodes everything).
    float density = saturate((shape - (1.0f - coverage)) / max(coverage, 1e-4f));

    // Cloud-type height profile: flat bottom (quick ramp from the base), soft top fade
    // at the type's own ceiling - replaces the phase-1 tent profile.
    float4 profile = CloudTypeProfile(cloud_type);
    float h = (world.y - Cloud.HeightFloor) / max(Cloud.HeightCeil - Cloud.HeightFloor, 1e-4f);

    // HZD-style detail erosion: the high-frequency field bites into the shape density,
    // strongest near the cloud base (ragged, torn bottoms) and fading toward the layer
    // top so the crowns stay billowing. Applied in shape space (before the height
    // gradient and density scale) so the erosion amount is coverage-independent.
    if (Cloud.UseDetail != 0 && density > 0.0f) {
        float4 detail4 = CloudDetail.SampleLevel(LinearWrapSampler, world / Cloud.DetailTileSize, 0);
        float detail = CombineDetailDensity(detail4);
        float base_falloff = pow(saturate(1.0f - h), 1.5f); // 1 at the base -> 0 at the top
        float erosion = Cloud.DetailErosion * (1.0f - detail) * (0.25f + 0.75f * base_falloff);
        density = max(0.0f, density - erosion);
    }

    float height_gradient = smoothstep(0.0f, profile.x, h) * (1.0f - smoothstep(profile.y, profile.z, h));

    return density * height_gradient * profile.w * Cloud.DensityScale;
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
    if (any(DispatchThreadID >= C.FilmDimensions)) return;

    float2 NDC2 = ScreenCoordsToNDC2(C, DispatchThreadID);
    float3 ro = NDC2ToCameraOrigin(C, NDC2);
    float3 rd = NDC2ToCameraDirectionUnnormalized(C, NDC2); // t in meters

    float t_near, t_far;
    if (!IntersectCloudLayer(ro, rd, t_near, t_far)) {
        CloudOutput[DispatchThreadID] = float4(0.0f, 0.0f, 0.0f, 1.0f);
        return;
    }

    // Clip the march at the geometry depth: clouds behind geometry contribute nothing,
    // clouds in front occlude it (the composition applies the transmittance uniformly).
    float ReversedZDepth = G_Depth.Load(uint3(DispatchThreadID, 0));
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
        return;
    }

    uint steps = max(Cloud.MarchSteps, 1u);
    float dt = (t_far - t_near) / float(steps);
    float t = t_near;
    float3 radiance = 0.0f;

    float transmittance = 1.0f;
    float accumulated_density = 0.0f;
    for (uint i = 0; i < steps; i++) {
        float3 p = ro + rd * (t + dt * 0.5f); // midpoint
        float density = EvaluateCloudDensity(p);
        if (density > 0.0f) {
            float sigma = density * Cloud.Extinction;
            float step_transmittance = exp(-sigma * dt);
            transmittance *= step_transmittance;

            // Simplified single scattering: the sun light path is estimated vertically
            // from the layer top down to the sample (exact for overhead suns, cheap).
            // Phase 1: isotropic scattering, no phase function.
            float light_dist = (Cloud.HeightCeil - p.y) / max(Cloud.SunDirection.y, 1e-4f);
            float light_transmittance = exp(-sigma * light_dist);

            // Powder boost: accumulated density brightens the scattering - a cheap proxy
            // for the extra light that multiple scattering bounces back out of the cloud.
            float powder = 1.0f - exp(-Cloud.Powder * accumulated_density);

            radiance += transmittance * sigma * dt
                      * Cloud.SunIrradiance * light_transmittance * (1.0f + powder);
        }
        accumulated_density += density * dt;
        t += dt;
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
    }

    CloudOutput[DispatchThreadID] = float4(out_rgb, transmittance);
}
