// Procedural volumetric clouds (HZD / Nubis style): baked 3D shape + detail textures,
// 2D coverage fields, adaptive view march with cone-LOD mip sampling and an analytic
// multi-scatter octave series. Shared CBuffers / resources declared here are bound
// per-pass; unused ones are stripped by the compiler.

#include "resources/CommonSamplerResources.hlsl"
#include "resources/SobolResources.hlsl"
#include "shared/SharedView.hlsl"
#include "headers/Camera.hlsl"
#include "headers/Hash.hlsl"
#include "headers/Random.hlsl"
#include "headers/CloudAppearance.hlsl"

Texture2D<float>   G_Depth;              // reversed-Z geometry depth (march clip)
Texture2D<float4>  SamplingHistoryDepth; // A = previous short-term raw luminance variance
TextureCube<float4> EnvironmentMap;      // dynamic sky cube (blurred): sky-dome ambient source.
RWTexture2D<float4> CloudOutput;         // RGB = cloud radiance, A = transmittance
RWTexture2D<float2> CloudDepthOutput;    // RG32: scaled centroid and first dense sample; zero for sky
RWTexture3D<float4> CloudDensityOutput;  // shape bake target
RWTexture3D<float4> CloudDetailOutput;   // detail bake target
RWTexture2D<float4> CloudCoverageOutput; // coverage bake target (R = coverage)
RWTexture2D<float4> CloudAuxFieldOutput; // aux per-position fields target (decode: EvaluateCloudDensity)
RWTexture2D<float4> CloudHighBandOutput; // high-band (cirrus family) slab bake target

// Shared depth encoding for the march, temporal history and bilateral upscale. Power-of-two
// scaling preserves FP16 relative precision while covering 65504 * 1024 m (~67,000 km), so
// the FP16 history does not need to represent the linear 1e9 sky sentinel. Zero marks sky.
float EncodeCloudDepth (float Depth) {
    return Depth >= 1e8f ? 0.0f : max(Depth, 1e-3f) * (1.0f / 1024.0f);
}

float DecodeCloudDepth (float Encoded) {
    return Encoded > 0.0f ? Encoded * 1024.0f : 1e9f;
}

// Cloud rays use pixel centers without TAA jittering. Adding the camera jitter
// here cancels the subtraction in NDC2ToCameraDirectionUnnormalized.
float2 CloudSampleNDC (CameraParameters C, float2 BaseNDC) {
    if (GetCameraType(C) == CAMERA_TYPE_PERSPECTIVE) return BaseNDC + C.Jitter;
    return BaseNDC;
}

// ------------------------------------------------------------------
// Density field bake — Nubis layout (Schneider, SIGGRAPH 2015)
[numthreads(4, 4, 4)]
void BakeCloudDensity (uint3 DispatchThreadID : SV_DispatchThreadID) {
    if (any(DispatchThreadID >= Cloud.DensityRes.xxx)) return;

    float NumCellsXZ = clamp(round(Cloud.DensityFrequency), 4.0f, 32.0f);
    // Vertical cells span the full layer height at march time. Keep the Worley and
    // Perlin-Worley lattices on adjacent cell counts (6 -> 5 by default).
    float  NumCellsY = clamp(round(Cloud.DensityVerticalCells), 1.0f, 16.0f);
    float3 BaseCells = float3(NumCellsXZ, NumCellsY, NumCellsXZ);

    // Noise coordinate: spans exactly BaseCells across the texture. The seed offset is
    // non-integer so it shifts the sample window without breaking periodicity.
    float3 q = (float3(DispatchThreadID) + 0.5f) / float(Cloud.DensityRes) * BaseCells
             + float3(0.37f, 0.73f, 0.51f) * float(Cloud.DensitySeed);

    // Domain warp for Worley (breaks spherical cell symmetry → irregular organic bodies).
    float3 Warp;
    Warp.x = PValueNoise(q * 2.0f + float3( 0.0f, 13.7f,  5.1f), BaseCells * 2.0f) - 0.5f;
    Warp.y = PValueNoise(q * 2.0f + float3(41.3f,  0.0f, 91.2f), BaseCells * 2.0f) - 0.5f;
    Warp.z = PValueNoise(q * 2.0f + float3(17.9f, 62.4f,  0.0f), BaseCells * 2.0f) - 0.5f;
    float3 Warp2;
    Warp2.x = PValueNoise(q * 4.0f + float3( 7.3f, 55.9f, 23.8f), BaseCells * 4.0f) - 0.5f;
    Warp2.y = PValueNoise(q * 4.0f + float3(83.1f, 19.4f,  0.0f), BaseCells * 4.0f) - 0.5f;
    Warp2.z = PValueNoise(q * 4.0f + float3(29.6f,  0.0f, 67.5f), BaseCells * 4.0f) - 0.5f;
    float3 qw = q + Warp * 0.42f + Warp2 * 0.18f;

    // --- RGB: Worley octaves {1x, 2x, 4x} for march-time dilation fBm ---
    float w1 = WorleyShape(qw,        BaseCells);
    float w2 = WorleyShape(qw * 2.0f, BaseCells * 2.0f);
    float w3 = WorleyShape(qw * 4.0f, BaseCells * 4.0f);

    // --- A: Perlin-Worley base shape (HZD Schneider 2015) ---
    float3 PWCells = float3(NumCellsXZ, max(NumCellsY - 1.0f, 1.0f), NumCellsXZ);
    float3 qp = (float3(DispatchThreadID) + 0.5f) / float(Cloud.DensityRes) * PWCells
              + float3(0.91f, 0.37f, 0.63f) * float(Cloud.DensitySeed);
    // Light domain warp (periodic value noise) to break residual lattice alignment.
    float3 PWWarp;
    PWWarp.x = PValueNoise(qp * 2.0f + float3( 0.0f, 13.7f,  5.1f), PWCells * 2.0f) - 0.5f;
    PWWarp.y = PValueNoise(qp * 2.0f + float3(41.3f,  0.0f, 91.2f), PWCells * 2.0f) - 0.5f;
    PWWarp.z = PValueNoise(qp * 2.0f + float3(17.9f, 62.4f,  0.0f), PWCells * 2.0f) - 0.5f;
    float3 qpw = qp + PWWarp * 0.35f;
    float PWValue = PerlinWorleyPeriodic(qpw, PWCells, Cloud.DensitySeed + 900u);
    float PWValue01 = saturate(PWValue * 0.5f + 0.5f);

    CloudDensityOutput[DispatchThreadID] = float4(w1, w2, w3, PWValue01);
}

// ------------------------------------------------------------------
// Detail field bake (four Worley octaves into RGBA)
[numthreads(4, 4, 4)]
void BakeCloudDetail (uint3 DispatchThreadID : SV_DispatchThreadID) {
    if (any(DispatchThreadID >= Cloud.DetailRes.xxx)) return;

    // Three feature cells per axis per texture period (a single-cell period bands).
    // Octave multipliers {1, 2, 4, 8} provide erosion features from tile_size / 3 down to
    // tile_size / 24.
    const float NumCells = 3.0f;
    float3 q = (float3(DispatchThreadID) + 0.5f) / float(Cloud.DetailRes) * NumCells
             + float3(0.61f, 0.29f, 0.83f) * float(Cloud.DensitySeed);

    // Two periodic warp octaves decorrelate the Worley cells at multiple wavelengths.
    // The warp periods match the Worley lattice, preserving seamless tiling.
    float3 Warp;
    Warp.x = PValueNoise(q * 2.0f + float3( 0.0f, 11.3f,  7.9f), (NumCells * 2.0f).xxx) - 0.5f;
    Warp.y = PValueNoise(q * 2.0f + float3(31.7f,  0.0f, 53.1f), (NumCells * 2.0f).xxx) - 0.5f;
    Warp.z = PValueNoise(q * 2.0f + float3(17.9f, 62.4f,  0.0f), (NumCells * 2.0f).xxx) - 0.5f;
    float3 Warp2;
    Warp2.x = PValueNoise(q * 4.0f + float3( 7.3f, 55.9f, 23.8f), (NumCells * 4.0f).xxx) - 0.5f;
    Warp2.y = PValueNoise(q * 4.0f + float3(83.1f, 19.4f,  0.0f), (NumCells * 4.0f).xxx) - 0.5f;
    Warp2.z = PValueNoise(q * 4.0f + float3(29.6f,  0.0f, 67.5f), (NumCells * 4.0f).xxx) - 0.5f;
    float3 qw = q + Warp * 1.5f + Warp2 * 0.75f;

    // Four Worley erosion octaves {1x, 2x, 4x, 8x}; the march's fBm weights select the mix.
    float4 OutDetail;
    OutDetail.x = WorleyShape(qw, NumCells.xxx);
    OutDetail.y = WorleyShape(qw * 2.0f, (NumCells * 2.0f).xxx);
    OutDetail.z = WorleyShape(qw * 4.0f, (NumCells * 4.0f).xxx);
    OutDetail.w = WorleyShape(qw * 8.0f, (NumCells * 8.0f).xxx);
    CloudDetailOutput[DispatchThreadID] = OutDetail;
}

// ------------------------------------------------------------------
// 3D mip chain generation (2x2x2 box filter, level i-1 -> level i)
RWTexture3D<float4> SourceMip;
RWTexture3D<float4> DestMip;
RWTexture2D<float4> SourceMip2D; // 2D variant (high-band map mip chain)
RWTexture2D<float4> DestMip2D;

[numthreads(4, 4, 4)]
void BakeCloudTextureMips (uint3 DispatchThreadID : SV_DispatchThreadID) {
    uint3 Dimensions;
    SourceMip.GetDimensions(Dimensions.x, Dimensions.y, Dimensions.z);
    // Dest level is half the source resolution on every axis (>= 1 texel).
    if (any(DispatchThreadID >= max(Dimensions >> 1, uint3(1, 1, 1)))) return;
    float4 Sum = 0.0f.xxxx;
    [unroll]
    for (uint dz = 0; dz < 2; dz++) {
        [unroll]
        for (uint dy = 0; dy < 2; dy++) {
            [unroll]
            for (uint dx = 0; dx < 2; dx++) {
                uint3 c = (DispatchThreadID * 2u + uint3(dx, dy, dz)) % Dimensions;
                Sum += SourceMip[c];
            }
        }
    }
    DestMip[DispatchThreadID] = Sum * 0.125f;
}

// 2D variant (high-band map): 2x2 box with toroidal wrap (the field tiles).
[numthreads(8, 8, 1)]
void BakeCloudTextureMips2D (uint2 DispatchThreadID : SV_DispatchThreadID) {
    uint2 Dimensions;
    SourceMip2D.GetDimensions(Dimensions.x, Dimensions.y);
    if (any(DispatchThreadID >= max(Dimensions >> 1, uint2(1, 1)))) return;
    float4 Sum = 0.0f.xxxx;
    [unroll]
    for (uint dy = 0; dy < 2; dy++) {
        [unroll]
        for (uint dx = 0; dx < 2; dx++) {
            uint2 c = (DispatchThreadID * 2u + uint2(dx, dy)) % Dimensions;
            Sum += SourceMip2D[c];
        }
    }
    DestMip2D[DispatchThreadID] = Sum * 0.25f;
}

// ------------------------------------------------------------------
// Coverage bake — the low-frequency cloud envelope, baked into a 2D texture.
[numthreads(8, 8, 1)]
void BakeCloudCoverage (uint2 tid : SV_DispatchThreadID) {
    uint2 res = Cloud.CoverageRes.xx;
    if (any(tid >= res)) return;
    float2 uv = (float2(tid) + 0.5f) / float2(res);
    float2 xz = (uv - 0.5f) * Cloud.CoverageExtent;
    float cov; float cloud_type; float amplitude;
    EvaluateCoverageField(xz, cov, cloud_type, amplitude);
    // With an authored weather map the file owns the coverage texture — skip its write
    // but still bake the aux fields below (they stay procedural in both modes).
    // R = coverage, G = cloud type, B = condensate amplitude.
    if (Cloud.AuthoredCoverageMap == 0u)
        CloudCoverageOutput[tid] = float4(cov, cloud_type, amplitude, 1.0f);
    // Aux fields MUST stay formula-identical to the decode in EvaluateCloudDensity
    // (CloudAppearance.hlsl) — one bake replaces ~14 Perlin octaves per density sample.
    float tile = Cloud.CoverageExtent;
    float base_offset = (FBMPerlin2Periodic(xz / tile * 2.0f, 2.0f, Cloud.CoverageSeed + 777u, 2) - 0.5f) * 300.0f;
    float top_n = FBMPerlin2Periodic(xz / tile * 4.0f, 4.0f, Cloud.CoverageSeed + 1234u, 3);
    float2 warp_freq = xz / (Cloud.DetailTileSize * 3.0f);
    float warp_x = FBMPerlin2(warp_freq + float2(0.0f, 17.3f), Cloud.DensitySeed + 8800u, 3) - 0.5f;
    float warp_z = FBMPerlin2(warp_freq + float2(53.1f, 0.0f), Cloud.DensitySeed + 9900u, 3) - 0.5f;
    CloudAuxFieldOutput[tid] = float4(base_offset / 600.0f + 0.5f,
                                      saturate(top_n),
                                      0.0f,
                                      saturate((warp_x + warp_z) * 0.5f + 0.5f));
}

// ------------------------------------------------------------------
// High-band bake — the cirrus-family 2D slab field (decode: EvaluateHighBandDensity).
// One tile spans HighBandExtent (32 km). All cell counts are integers so every channel
// wraps seamlessly. Amounts/thresholds are applied at march time: this bake depends only
// on seed/extent (the CVar dirty check in r_cloud.cpp).
//   R = cirrocumulus cell base (curl-warped mid-frequency FBM)
//   G = cirrus streak base (low-frequency FBM, heavily curl-warped: fibrous shear)
//   B = large coverage patches (the cc patch gate / ci amount driver)
//   A = cc honeycomb detail erosion (2-octave squared FBM, subtractive)
[numthreads(8, 8, 1)]
void BakeCloudHighBand (uint2 tid : SV_DispatchThreadID) {
    uint2 res;
    CloudHighBandOutput.GetDimensions(res.x, res.y);
    if (any(tid >= res)) return;
    float2 uv01 = (float2(tid) + 0.5f) / float2(res);
    uint seed = Cloud.HighBandSeed;
    // Curl warp (divergence-free): two octaves of a periodic Perlin potential's curl.
    float2 curl = 0.5f  * Curl2D(uv01 * 8.0f,  8.0f,  seed + 100u)
                + 0.25f * Curl2D(uv01 * 16.0f, 16.0f, seed + 200u);
    float cc_base = FBMPerlin2Periodic(uv01 * 64.0f + curl * 0.35f, 64.0f, seed + 2u, 2);
    // [WIND-ALIGNED FIBERS] Sampling lattice p = (uv.x*C, uv.y*C + k*uv.x*C). The matrix
    // [[1,0],[k,1]] is integer, so it maps the lattice onto itself and the bake stays
    // exactly tileable; the field's features become elongated ~sqrt(1+k^2) along the
    // (1,-k) direction. Isotropic blobs smeared by the grazing view produce the radial
    // fan of streaks; pre-elongated fibers project to coherent parallel cirrus bands.
    // k = 0 reproduces the legacy lattice bit-exactly.
    float BaseCells = Cloud.HighBandBaseCells;
    float2 lat = uv01 * BaseCells;
    if (Cloud.HighBandWindShear != 0) lat.y += float(Cloud.HighBandWindShear) * lat.x;
    float ci_base = FBMPerlin2Periodic(lat + curl * Cloud.HighBandWarp, BaseCells, seed + 3u, 3);
    // [CIRRUS FINE DETAIL] The base FBM above carries all its energy at 1-8 km wavelengths,
    // so the high band reads as smooth repetitive blobs instead of wispy cirrus. Photon's
    // recipe subtracts 4 detail octaves (2e-5 * 2^i lattice, decreasing amplitude 0.2*0.6^i)
    // and advects each one progressively more — that per-octave shear is what makes the
    // fibrous streaks. We do the same in the bake: subtract detail octaves from ci_base and
    // give each a different curl offset. HighBandDetailOctaves = 0 reproduces the legacy
    // channel bit-exactly.
    if (Cloud.HighBandDetailOctaves > 0u) {
        // The base's curl multiplier is 1.2, so start the detail at 1.5 and grow per octave.
        float det_amp = 0.45f * Cloud.HighBandDetailStrength;
        float det_cells = Cloud.HighBandDetailCells;  // 1333 m at 32 km (legacy)
        // detail warp keeps the legacy 1.5/1.2 ratio to the base warp
        float det_curl = 1.5f * (Cloud.HighBandWarp / 1.2f);
        [unroll]
        for (uint o = 0u; o < 4u; o++) {
            if (o >= Cloud.HighBandDetailOctaves) break;
            float2 dlat = uv01 * det_cells;
            if (Cloud.HighBandWindShear != 0) dlat.y += float(Cloud.HighBandWindShear) * dlat.x;
            float2 det_uv = dlat + curl * det_curl;
            float det = FBMPerlin2Periodic(det_uv, det_cells, seed + 10u + o, 1);
            // CENTERED subtraction: the march thresholds ci_base against (0.7 - amount),
            // so subtracting raw [0,1] noise shifts the mean below the threshold and wipes
            // the cloud. (det - 0.5) adds texture without moving the mean.
            ci_base -= (det - 0.5f) * det_amp;
            det_amp *= 0.6f;
            det_cells *= 2.0f;
            det_curl *= 2.0f;
        }
        ci_base = saturate(ci_base);
    }
    // [FIELD CONTRAST] The FBM distribution is narrow (std ~0.074), so the march's
    // threshold ramp LinearStep(0.7-amount, 1, ci) spans ~8 sigma and essentially every
    // texel sits mid-ramp: the band reads as a uniform low-contrast veil instead of the
    // discrete, bright masses with feathered edges that real cirrus shows. Expanding the
    // contrast about the mean makes the ramp span 2-3 sigma, so the threshold produces
    // distinct masses whose cores reach high optical depth. 1.0 = legacy (bit-exact).
    if (Cloud.HighBandContrast != 1.0f) {
        ci_base = saturate(0.5f + (ci_base - 0.5f) * Cloud.HighBandContrast);
    }
    float patches = FBMPerlin2Periodic(uv01 * 2.0f, 2.0f, seed + 1u, 2);
    float d1 = FBMPerlin2Periodic(uv01 * 128.0f, 128.0f, seed + 4u, 1);
    float d2 = FBMPerlin2Periodic(uv01 * 256.0f, 256.0f, seed + 5u, 1);
    CloudHighBandOutput[tid] = float4(cc_base, ci_base, patches,
                                      d1 * d1 * 0.65f + d2 * d2 * 0.35f);
}

// Cone/mip density sampling LOD from the march step size: the density mip averages the
// field over the step cell (structure-preserving prefilter against per-frame jitter).
float ComputeDensityConeMip (float step_world) {
    float NumCellsXZ     = clamp(round(Cloud.DensityFrequency), 4.0f, 32.0f);
    // Horizontal texel as the LOD reference (the field is anisotropic; vertical jitter is
    // handled by the tau cap / temporal accumulation instead).
    float horiz_texel  = Cloud.DensityTileSize * NumCellsXZ / float(Cloud.DensityRes);
    float raw_mip      = log2(max(step_world / horiz_texel, 1.0f));
    return clamp(raw_mip, 0.0f, 4.0f);
}
// Spatiotemporal dither that combines IGN (low-discrepancy, good temporal coverage) with a
// per-pixel hash offset.
float CloudDither (uint2 pixel, uint salt, uint frame) {
    uint h = pcgHash(uint3(pixel, salt ^ frame * 0x9E3779B9u));
    float hashOffset = float(h & 0x00FFFFFFu) / float(0x00FFFFFFu); // [0,1)
    float ign = InterleavedGradientNoise(float2(pixel) + 0.5f.xx + hashOffset * 7.3f.xx,
                                         float(frame));
    return frac(ign + hashOffset);
}

// Sky+ground ambient integral for the march: full-sphere quadrature of the dynamic sky
// cube (4 upper equal-cos bands incl. a 6-tap horizon ring, + the Lambertian ground
// bands). The cube re-integrates EVERY frame from the atmosphere state, so the ambient
// tracks any lighting-condition change (the reference path tracer lights the medium from
// this same cube). Texel D holds the radiance of light TRAVELING along D, so the sky seen
// from below toward w is sampled at -w (daytime sky lives around -Y).
// Dome quadrature:
static const float3 kDirs[15] = {
    float3( 0.000f, 1.000f,  0.000f),   // zenith band
    float3( 0.780f, 0.625f,  0.000f),   // ~51 deg ring (3 taps)
    float3(-0.390f, 0.625f,  0.676f),
    float3(-0.390f, 0.625f, -0.676f),
    float3( 0.464f, 0.375f,  0.803f),   // ~68 deg ring (3 taps)
    float3(-0.927f, 0.375f,  0.000f),
    float3( 0.464f, 0.375f, -0.803f),
    float3( 0.992f, 0.125f,  0.000f),   // ~7 deg elevation horizon ring (6 taps)
    float3( 0.496f, 0.125f,  0.860f),
    float3(-0.496f, 0.125f,  0.860f),
    float3(-0.992f, 0.125f,  0.000f),
    float3(-0.496f, 0.125f, -0.860f),
    float3( 0.496f, 0.125f, -0.860f),
    float3( 0.927f,-0.375f,  0.000f),   // lower hemisphere: the Lambertian GROUND bounce
    float3( 0.000f,-1.000f,  0.000f),   // (smooth — one tap per band is enough)
};
static const float kTapW[15] = { 1.0f, 0.33333f, 0.33333f, 0.33333f, 0.33333f, 0.33333f, 0.33333f,
                                 0.16667f, 0.16667f, 0.16667f, 0.16667f, 0.16667f, 0.16667f,
                                 2.0f, 2.0f };

float3 SkyDomeAmbient () {
    // The lowest band (elevations 0-14.5 deg) gets a 6-tap ring: at low sun the bright
    // horizon band carries disproportionate energy and a single tap can miss it.
    float3 acc = 0.0f.xxx;
    [unroll]
    for (int i = 0; i < 15; i++)
        acc += EnvironmentMap.SampleLevel(LinearWrapSampler, -kDirs[i], 0.0f).rgb * kTapW[i];
    // Each upper band covers pi/2 sr; each lower-hemisphere tap covers pi sr.
    return acc * (0.25f * 2.0f * 3.14159265f);
}

float SampleLightTransmittance (float3 p, float3 sun_dir, float step_density_scale,
                                uint2 march_pixel, uint sample_seed, out float tau) {
    // Accelerations on the fixed midpoint march (a dynamic while-loop with per-cell
    // hopping measured SLOWER: warp divergence + an extra max-mip tap per step):
    //  1) ANALYTIC SLAB CLIP: the density field is identically zero outside
    //     [HeightFloor - 400, HeightCeil + 400] (+-300 m aux base offset + margin) —
    //     march only the in-band segment (two divides, zero per-step cost).
    //  2) TAU SATURATION: past tau_sat the single-scatter term exp(-tau) is below
    //     2e-4 — break. Saves the deep-core tail.
    //  3) GEOMETRIC STEP GROWTH: near-field fine (Beer error is dominated by the near
    //     veil), far-field coarse. Wider far steps sample coarser mips — acceptable
    //     there because a saturated far column reads dark either way (|dT| metric).
    tau = 0.0f;
    uint n = Cloud.LightSteps;
    if (n == 0u) return 1.0f; // caller handles the vertical fallback
    float step0 = Cloud.LightStepSize;
    const float kGrowth = Cloud.LightStepGrowth;
    float coverage = (kGrowth <= 1.0f) ? step0 * float(n)
                     : step0 * (pow(kGrowth, float(n)) - 1.0f) / (kGrowth - 1.0f);
    // Band-aware slab clip: a high-band sample's upward light path leaves through the
    // slab top and (except at grazing sun) never re-enters the low band, so clip to the
    // high slab there; low-band samples keep the original +-400 m clip and pick up the
    // cirrus veil analytically below.
    const bool in_high = p.y >= Cloud.HighBandFloor;
    const float band_lo = in_high ? Cloud.HighBandFloor : Cloud.HeightFloor - 400.0f;
    const float band_hi = in_high ? Cloud.HighBandCeil : Cloud.HeightCeil + 400.0f;
    // slab exit: the sample sits inside the band, so the exit is the only far bound
    float t_exit = coverage;
    if (sun_dir.y > 1e-4f) t_exit = min(t_exit, (band_hi - p.y) / sun_dir.y);
    else if (sun_dir.y < -1e-4f) t_exit = min(t_exit, max(band_lo - p.y, 0.0f) / sun_dir.y);
    const float tau_sat = 8.5f;
    const float mip_clamp = max(Cloud.LightMipClamp, 0.0f);
    const float ext_scale = Cloud.Extinction * step_density_scale;
    const float inv_ext_scale = 1.0f / max(ext_scale, 1e-6f);
    float optical_depth = 0.0f;
    float t = 0.0f;
    float dt = step0;
    const uint frame_idx = sample_seed;
    const float light_phase = CloudDither(march_pixel, 7919u, frame_idx);
    [loop]
    for (uint i = 0; i < n; i++) {
        if (t >= t_exit) break;
        dt = min(dt, t_exit - t);
        // R1-stratified light samples share one phase per ray and frame. This retains
        // temporal coverage without independent white-noise draws at every step.
        float jitter = frac(light_phase + float(i) * 0.61803398875f);
        float3 sp = p + sun_dir * (t + dt * jitter);
        float d = EvaluateCloudDensity(sp, min(ComputeDensityConeMip(dt), mip_clamp), false);
        optical_depth += d * dt;
        if (optical_depth * ext_scale > tau_sat) { // tau saturated — deeper is dead
            optical_depth = tau_sat * inv_ext_scale;
            break;
        }
        t += dt;
        dt *= kGrowth;
    }
    // HIGH-BAND VEIL: a low-band sample's sun path crosses the cirrus slab overhead —
    // add its bulk tau analytically (one coarse-mip midpoint sample; the 2D field is
    // smooth, so a single tap carries the veil). Captures "cirrus shades the cumulus".
    if (!in_high && Cloud.HighBandCcAmount + Cloud.HighBandCiAmount > 1e-3f) {
        float vb0, vb1;
        if (IntersectCloudLayer(p, sun_dir, Cloud.HighBandFloor, Cloud.HighBandCeil, vb0, vb1)) {
            float span = min(vb1 - vb0, 8000.0f); // 2 km slab; grazing sun up to ~7.7 km
            float3 mp = p + sun_dir * (vb0 + 0.5f * span);
            optical_depth += EvaluateCloudDensity(mp, 2.0f) * span;
            optical_depth = min(optical_depth, tau_sat * inv_ext_scale);
        }
    }
    tau = optical_depth * ext_scale;
    return exp(-tau);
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
    float2 SampleNDC = CloudSampleNDC(C, NDC2);
    float3 RayOrigin = NDC2ToCameraOrigin(C, SampleNDC);
    float3 RayDirection = NDC2ToCameraDirectionUnnormalized(C, SampleNDC); // t in meters

    // Union-of-slabs intersection to skip empty vertical bands without any clouds
    float2 CloudBandIntersections[2];
    uint NumBands = IntersectCloudBands(RayOrigin, RayDirection, CloudBandIntersections[0], CloudBandIntersections[1]);
    if (NumBands == 0u) {
        CloudOutput[DispatchThreadID] = float4(0.0f, 0.0f, 0.0f, 1.0f);
        CloudDepthOutput[DispatchThreadID] = float2(0.0f, 0.0f);
        return;
    }

    // Clip against the farthest surface in the full-res footprint. A sky texel makes the
    // footprint unclipped. This can over-march behind nearer geometry, but never removes
    // cloud needed by another covered pixel; full-res reconstruction rejects occluded taps.
    uint2 DepthScale = (uint2(C.FilmDimensions) + half_dims - 1u) / half_dims;
    uint2 DepthBase = DispatchThreadID * DepthScale;
    float SolidFootprintDepth = 1.0f;
    for (uint y = 0; y < DepthScale.y; ++y) {
        for (uint x = 0; x < DepthScale.x; ++x) {
            uint2 Pixel = min(DepthBase + uint2(x, y), uint2(C.FilmDimensions) - 1u);
            SolidFootprintDepth = min(SolidFootprintDepth, G_Depth.Load(uint3(Pixel, 0)));
        }
    }
    float MaxLinearDepth = SolidFootprintDepth == 0.0f
        ? 1e9f : ReversedZDepthToLinearDepth(C, SolidFootprintDepth);

    uint MaxSteps = max(Cloud.MarchSteps, 1u);

    // Frame index for IGN's per-frame temporal offset (see the march-start phase below).
    uint FrameIdx = GetViewFrameIndex();

    const float kAdaptiveVarianceThreshold = 0.025f;
    uint reps = 1u;
    if (Cloud.DebugMode == 0u && Cloud.HistoryVarianceValid != 0u) {
        float Variance = SamplingHistoryDepth.Load(uint3(DispatchThreadID, 0)).a;
        reps = Variance > kAdaptiveVarianceThreshold ? 2u : 1u;
    }
    float4 AccumulatedOutRadiance = 0.0f;
    float SumFinalDepth = 0.0f;
    float Sum_T_FirstDense = 0.0f;
    float SumFinalDepthWeight = 0.0f;
    for (uint rep = 0u; rep < reps; rep++) {
    // Multi-sample pixels use independent view and light-march seeds for each repetition.
    uint RepSeed = (reps > 1u) ? (FrameIdx * 64u + rep) : FrameIdx;
    float3 IndirectRadiance = 0.0f;
    float3 DirectRadiance = 0.0f;
    float transmittance = 1.0f;
    float T_End = 0.0f; // set per segment below (dense samples refine it)
    // radiance-weighted cendroid depth
    float SumCendroidWeight = 0.0f;
    float SumCendroidT = 0.0f;
    float T_FirstDense = 1e9f;

    float3 view_dir = normalize(-RayDirection);
    // Scattering cosine between the light TRAVEL direction (sun -> sample) and the
    // direction toward the camera (+1 = forward scatter / glare). Cloud.SunDirection
    // points TOWARD the sun (FillCloudUB).
    float cos_theta = dot(view_dir, -Cloud.SunDirection);
    // The phase depends only on cos_theta and the BAND (low/water vs high/ice), both of
    // which are fixed for the whole march of this pixel. Evaluate the single-scatter phase
    // and one isotropized phase per multi-scatter octave once instead of per sample.
    float phase_low = EvaluateCloudPhase(cos_theta, Cloud.HeightFloor);
    float phase_high = EvaluateCloudPhase(cos_theta, Cloud.HighBandFloor);
    float ms_phase_low[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float ms_phase_high[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float octave_eccentricity = Cloud.MsEccentricity;
    [loop]
    for (uint ms_k = 0u; ms_k < min(Cloud.MsOctaves, 4u); ms_k++) {
        ms_phase_low[ms_k] = EvaluateCloudPhaseOctave(cos_theta, Cloud.HeightFloor, octave_eccentricity);
        ms_phase_high[ms_k] = EvaluateCloudPhaseOctave(cos_theta, Cloud.HighBandFloor, octave_eccentricity);
        octave_eccentricity *= Cloud.MsEccentricity;
    }
    float phase_iso = 1.0f / (4.0f * 3.14159265f);
    // Sky-dome ambient or a constant fallback for A/B comparisons.
    float3 SkyAmbientIncomingRadiance;
    if (Cloud.Ambient > 0.0f && (Cloud.AmbientFlags & 1u) != 0u) {
        SkyAmbientIncomingRadiance = SkyDomeAmbient();
    } else {
        SkyAmbientIncomingRadiance = dot(Cloud.SunIrradiance, 0.333f.xxx) * float3(0.388f, 0.572f, 0.802f);
    }

    // -------------------------------------------------------------------------
    // Distance-dependent step march with transmittance early-out.
    const float TransmittanceCutoff = 0.01f;

    // VIEW-STABLE ADAPTIVE STEP (industry-standard: HDRP / Frostbite / HZD).
    const float kMinStep   = 30.0f;
    const float kMaxStep   = 64.0f;
    const float kStepGrowth = 0.04f;  // Step_dt = kMinStep + t*growth (per-meter), clamped
    const float kFarStepStart = 1500.0f;

    // Owen-scrambled Sobol distributes the per-pixel phase error as screen-space blue noise.
    // Mask the time index before its float conversion to preserve the golden-ratio increment.
    float u = SampleSobol(int(DispatchThreadID.x), int(DispatchThreadID.y),
                                 int(RepSeed & 1023u), 0);
    [loop]
    for (uint BandIndex = 0u; BandIndex < NumBands; BandIndex++) {
        uint step_i = 0u;
        float Band_TMin = CloudBandIntersections[BandIndex].x;
        float Band_TFar = min(CloudBandIntersections[BandIndex].y, MaxLinearDepth);
        // Safety cap on the marched distance under grazing angles for bands
        Band_TFar = min(Band_TFar, Band_TMin + kCloudMaxMarchDistance);
        if (Band_TFar <= Band_TMin) continue;
        T_End = Band_TFar;
        // The high band's 2D slab field is smooth: enforce a larger in-band floor step.
        bool bIsInHighBand = (RayOrigin.y + RayDirection.y * Band_TMin) >= Cloud.HighBandFloor;
        float T_Current = Band_TMin + u * kMinStep;   // seed phase ∈ [0, kMinStep) — initial sub-cell offset
        bool bLastStepEmpty = false; // accelerate after the first empty sample (updated in the loop)
        float LastStepDensity = 0.0f; // guides the optical-depth step refinement below
        // Light-veil reuse state (see the march loop): previous dense sample's light march
        // result, reused for negligible-weight samples.
        float PrevLightBeer = 1.0f;
        float PrevLightTau = 0.0f;
        bool bPrevLightSampled = false;
        [loop]
        for (; step_i < MaxSteps; step_i++) {
            if (T_Current >= Band_TFar) break;

            // Adaptive step anchored to absolute distance t (view-stable), then empty-space skip.
            float max_step = kMaxStep + max(T_Current - kFarStepStart, 0.0f) * kStepGrowth;
            float T_Delta = clamp(kMinStep + T_Current * kStepGrowth, kMinStep, max_step);
            // try to keep the per-step tau (optical depth) at ~0.3 (previous sample's density
            // guides the next step)
            if (false && LastStepDensity > 0.0f) {
                T_Delta = min(T_Delta, 0.3f / max(LastStepDensity * Cloud.Extinction, 1e-4f));
            }
            // In clear sky, double the step
            T_Delta = bLastStepEmpty ? min(T_Delta * 2.0f, max_step) : T_Delta;
            // Increase step size in high band
            if (bIsInHighBand) T_Delta = max(T_Delta, Cloud.HighBandMinStep);
            float T_Next = T_Current + T_Delta;

            // One offset per ray keeps the step samples correlated. Averaging successive offset
            // sequences still covers the interval while avoiding independent per-step white noise.
            float Jitter = u;
            float T_Mid = T_Current + T_Delta * Jitter;
            float3 SampledPosition = RayOrigin + RayDirection * T_Mid;
            // mip 3+ uses the coarse analytic density.
            float MipLevel = clamp(log2(max(T_Mid / 2000.0f, 1.0f)), 0.0f, 4.0f);
            float Density = EvaluateCloudDensity(SampledPosition, MipLevel, false, T_Mid);
            LastStepDensity = Density;
            // Update empty-space skip flag for the NEXT iteration: a non-empty sample means one
            bLastStepEmpty = (Density <= 0.0f);
            if (Density > 0.0f) {
                T_FirstDense = min(T_FirstDense, T_Mid);
                float Sigma = Density * Cloud.Extinction;

                float StepTransmittance = exp(-Sigma * T_Delta);
                float SegmentWeight = transmittance * (1.0f - StepTransmittance);
                transmittance *= StepTransmittance;

                // Reuse the previous light march when this sample has negligible weight.
                float LightBeer;
                float LightTau;
                if (Cloud.DebugMode == 0u && bPrevLightSampled && SegmentWeight < 0.006f) {
                    LightBeer = PrevLightBeer;
                    LightTau  = PrevLightTau;
                } else if (Cloud.LightSteps > 0u) {
                    LightBeer = SampleLightTransmittance(SampledPosition, Cloud.SunDirection, 1.0f,
                                                          DispatchThreadID, RepSeed, LightTau);
                }
                PrevLightBeer = LightBeer;
                PrevLightTau = LightTau;
                bPrevLightSampled = true;
                // Schneider's octave series approximates successive scattering orders.
                float tau_k = LightTau * Cloud.MsAttenuation;
                float w_k = Cloud.MsContribution;
                float3 E_Sun = 0.0f.xxx;
                for (uint MultiScatterK = 0u; MultiScatterK < Cloud.MsOctaves; MultiScatterK++) {
                    float phase_k = bIsInHighBand ? ms_phase_high[MultiScatterK] : ms_phase_low[MultiScatterK];
                    E_Sun += w_k * phase_k.xxx * exp(-tau_k);
                    tau_k *= Cloud.MsAttenuation;
                    w_k *= Cloud.MsContribution;
                }
                // Add analytic single scattering separately from the multi-scatter estimate.
                float phase_p = bIsInHighBand ? phase_high : phase_low;
                float3 E_Direct = phase_p.xxx * exp(-LightTau);

                // Evaluate sunlight at the altitude of the current cloud band.
                float3 SunIrradiance = bIsInHighBand ? Cloud.SunIrradianceHigh : Cloud.SunIrradiance;
                float3 SegmentDirectRadiance = SegmentWeight * SunIrradiance * E_Direct * Cloud.LightIntensity;
                DirectRadiance += SegmentDirectRadiance;
                // Ambient lighting
                float3 AmbientRadiance = 0;
                {
                    float AO = ((Cloud.AmbientFlags & 2u) != 0u)
                        ? exp(-0.85f * sqrt(max(LightTau, 0.0f) + 0.15f))
                        : LightBeer;
                    AmbientRadiance = SkyAmbientIncomingRadiance * Cloud.Ambient * phase_iso * AO;
                }
                float3 SegmentScatteredRadiance = SegmentWeight * (SunIrradiance * E_Sun * Cloud.LightIntensity + AmbientRadiance);
                IndirectRadiance += SegmentScatteredRadiance;
                {
                    float w = SegmentWeight * dot(SegmentScatteredRadiance + SegmentDirectRadiance, 0.333f.xxx);
                    SumCendroidWeight += w;
                    SumCendroidT += w * (0.5f * (T_Current + T_Next));   // segment midpoint
                }
                T_End = T_Next;

                // Early-out: cloud column is opaque, remaining samples contribute negligibly.
                if (transmittance < TransmittanceCutoff) break;
            }

            // Advance to the next step (view-stable: t_next is an absolute world distance).
            T_Current = T_Next;
        }
        if (transmittance < TransmittanceCutoff) break; // opaque column: skip farther segments
    } // band segment loop

    // Debug modes rewrite the output for density-field debugging.
    float3 OutRadiance = IndirectRadiance + DirectRadiance;
    if (Cloud.DebugMode == 1) {
        OutRadiance = (1.0f - transmittance).xxx; // integrated density
    } else if (Cloud.DebugMode == 2) {
        OutRadiance = transmittance.xxx;
    } else if (Cloud.DebugMode == 3) {
        // Slice of the composed density field at DebugSliceHeight: intersect the camera
        // ray with that height plane and evaluate the density (pseudo-colored).
        float t_slice = (Cloud.DebugSliceHeight - RayOrigin.y) / RayDirection.y;
        if (t_slice > 0.0f) {
            float3 p = RayOrigin + RayDirection * t_slice;
            float d = EvaluateCloudDensity(p);
            // /DensityScale normalizes to the raw composed density [0,1]; *1.6 keeps
            // mid-density structure visible.
            OutRadiance = lerp(float3(0.05f, 0.1f, 0.3f), 1.0f.xxx,
                           saturate(d / max(Cloud.DensityScale, 1e-3f) * 1.6f));
        } else {
            OutRadiance = 0.0f;
        }
    }

    AccumulatedOutRadiance += float4(OutRadiance, transmittance);
    // Keep the radiance-weighted centroid for temporal transport and aerial perspective.
    // The first dense sample is a separate conservative depth for opaque occlusion tests.
    float OutDepth = (SumCendroidWeight > 1e-6f) ? (SumCendroidT / SumCendroidWeight) : T_End;
    float rep_depth = (transmittance >= 0.999f) ? 1e9f : OutDepth;
    if (rep_depth < 1e8f) {
        SumFinalDepth += rep_depth;
        Sum_T_FirstDense += T_FirstDense;
        SumFinalDepthWeight += 1.0f;
    }
    } // sample repetition loop

    CloudOutput[DispatchThreadID] = AccumulatedOutRadiance / float(reps);
    if (SumFinalDepthWeight > 0.0f) {
        CloudDepthOutput[DispatchThreadID] = float2(
            EncodeCloudDepth(SumFinalDepth / SumFinalDepthWeight),
            EncodeCloudDepth(Sum_T_FirstDense / SumFinalDepthWeight));
    } else {
        CloudDepthOutput[DispatchThreadID] = float2(0.0f, 0.0f);
    }
}
