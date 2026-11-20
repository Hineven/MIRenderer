// Procedural volumetric clouds (HZD / Nubis style): baked 3D shape + detail textures,
// 2D coverage field, adaptive view march with cone-LOD mip sampling, preintegrated
// lighting LUT. Shared CBuffers / resources declared here are bound per-pass; unused
// ones are stripped by the compiler.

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
                                         // Convention (AGENTS.md): texel D holds radiance of light
                                         // TRAVELING along D — sky seen "from below at direction w"
                                         // is sampled at -w (daytime sky lives around -Y).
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
float EncodeCloudDepth (float depth) {
    return depth >= 1e8f ? 0.0f : max(depth, 1e-3f) * (1.0f / 1024.0f);
}

float DecodeCloudDepth (float encoded) {
    return encoded > 0.0f ? encoded * 1024.0f : 1e9f;
}

// Cloud rays use pixel centers rather than the main TAA jitter. Adding the camera jitter
// here cancels the subtraction in NDC2ToCameraDirectionUnnormalized.
float2 CloudSampleNDC (CameraParameters C, float2 base_ndc) {
    if (GetCameraType(C) == CAMERA_TYPE_PERSPECTIVE) return base_ndc + C.Jitter;
    return base_ndc;
}

// ------------------------------------------------------------------
// Density field bake — Nubis layout (Schneider, SIGGRAPH 2015)
[numthreads(4, 4, 4)]
void BakeCloudDensity (uint3 DispatchThreadID : SV_DispatchThreadID) {
    uint3 res = Cloud.DensityRes.xxx;
    if (any(DispatchThreadID >= res)) return;

    float cells_xz = clamp(round(Cloud.DensityFrequency), 4.0f, 32.0f);
    // Vertical cells span the full layer height at march time. Keep the Worley and
    // Perlin-Worley lattices on adjacent cell counts (6 -> 5 by default).
    float cells_y = clamp(round(Cloud.DensityVerticalCells), 1.0f, 16.0f);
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
    float3 pw_cells = float3(cells_xz, max(cells_y - 1.0f, 1.0f), cells_xz);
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
[numthreads(4, 4, 4)]
void BakeCloudDetail (uint3 DispatchThreadID : SV_DispatchThreadID) {
    uint3 res = Cloud.DetailRes.xxx;
    if (any(DispatchThreadID >= res)) return;

    // Three feature cells per axis per texture period. Octave multipliers {1, 2, 4, 8}
    // provide erosion features from tile_size / 3 down to tile_size / 24.
    const float cells = 3.0f; // 3 cells for vertical variation (avoid banding from single-cell repeat)
    float3 q = (float3(DispatchThreadID) + 0.5f) / float(Cloud.DetailRes) * cells
             + float3(0.61f, 0.29f, 0.83f) * float(Cloud.DensitySeed);

    // Two periodic warp octaves decorrelate the Worley cells at multiple wavelengths.
    // The warp periods match the Worley lattice, preserving seamless tiling.
    float3 warp;
    warp.x = PValueNoise(q * 2.0f + float3( 0.0f, 11.3f,  7.9f), (cells * 2.0f).xxx) - 0.5f;
    warp.y = PValueNoise(q * 2.0f + float3(31.7f,  0.0f, 53.1f), (cells * 2.0f).xxx) - 0.5f;
    warp.z = PValueNoise(q * 2.0f + float3(17.9f, 62.4f,  0.0f), (cells * 2.0f).xxx) - 0.5f;
    float3 warp2;
    warp2.x = PValueNoise(q * 4.0f + float3( 7.3f, 55.9f, 23.8f), (cells * 4.0f).xxx) - 0.5f;
    warp2.y = PValueNoise(q * 4.0f + float3(83.1f, 19.4f,  0.0f), (cells * 4.0f).xxx) - 0.5f;
    warp2.z = PValueNoise(q * 4.0f + float3(29.6f,  0.0f, 67.5f), (cells * 4.0f).xxx) - 0.5f;
    float3 qw = q + warp * 1.5f + warp2 * 0.75f;

    // Four Worley erosion octaves {1x, 2x, 4x, 8x}; the march's fBm weights select the mix.
    float4 detail;
    detail.x = WorleyShape(qw, cells.xxx);
    detail.y = WorleyShape(qw * 2.0f, (cells * 2.0f).xxx);
    detail.z = WorleyShape(qw * 4.0f, (cells * 4.0f).xxx);
    detail.w = WorleyShape(qw * 8.0f, (cells * 8.0f).xxx);
    CloudDetailOutput[DispatchThreadID] = detail;
}

// ------------------------------------------------------------------
// 3D mip chain generation (2x2x2 box filter, level i-1 -> level i)
RWTexture3D<float4> SourceMip;
RWTexture3D<float4> DestMip;
RWTexture2D<float4> SourceMip2D; // 2D variant (high-band map mip chain)
RWTexture2D<float4> DestMip2D;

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

// 2D variant (high-band map): 2x2 box with toroidal wrap (the field tiles).
[numthreads(8, 8, 1)]
void BakeCloudTextureMips2D (uint2 DispatchThreadID : SV_DispatchThreadID) {
    uint2 dims;
    SourceMip2D.GetDimensions(dims.x, dims.y);
    if (any(DispatchThreadID >= max(dims >> 1, uint2(1, 1)))) return;
    float4 acc = 0.0f.xxxx;
    [unroll]
    for (uint dy = 0; dy < 2; dy++) {
        [unroll]
        for (uint dx = 0; dx < 2; dx++) {
            uint2 c = (DispatchThreadID * 2u + uint2(dx, dy)) % dims;
            acc += SourceMip2D[c];
        }
    }
    DestMip2D[DispatchThreadID] = acc * 0.25f;
}

// ------------------------------------------------------------------
// Coverage bake — the low-frequency cloud envelope, baked into a 2D texture.
[numthreads(8, 8, 1)]
void BakeCloudCoverage (uint2 tid : SV_DispatchThreadID) {
    uint2 res = Cloud.CoverageRes.xx;
    if (any(tid >= res)) return;
    float2 uv = (float2(tid) + 0.5f) / float2(res);
    float2 xz = uv * Cloud.CoverageExtent;
    float cov; uint cell_id; float cloud_type;
    EvaluateCoverageField(xz, cov, cell_id, cloud_type);
    // With an authored weather map the file owns the coverage texture — skip its write
    // but still bake the aux fields below (they stay procedural in both modes).
    // G preserves the authored cloud-type channel in the weather-map layout. The current
    // low-band density recipe reads only R; aux fields are still baked in both modes.
    if (Cloud.AuthoredCoverageMap == 0u)
        CloudCoverageOutput[tid] = float4(cov, cloud_type, 0.0f, 1.0f);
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
    float base_cells = Cloud.HighBandBaseCells;
    float2 lat = uv01 * base_cells;
    if (Cloud.HighBandWindShear != 0) lat.y += float(Cloud.HighBandWindShear) * lat.x;
    float ci_base = FBMPerlin2Periodic(lat + curl * Cloud.HighBandWarp, base_cells, seed + 3u, 3);
    // [CIRRUS FINE DETAIL] The base FBM above carries all its energy at 1-8 km wavelengths,
    // so the high band reads as smooth repetitive blobs instead of wispy cirrus. Photon's
    // recipe subtracts 4 detail octaves (2e-5 * 2^i lattice, decreasing amplitude 0.2*0.6^i)
    // and advects each one progressively more — that per-octave shear is what makes the
    // fibrous streaks. We do the same in the bake: subtract detail octaves from ci_base and
    // give each a different curl offset. HighBandDetailOctaves = 0 reproduces the legacy
    // channel bit-exactly.
    if (Cloud.HighBandDetailOctaves > 0u) {
        // Photon's detail octaves each get a LARGER curl advection than the last — that
        // progressive shear is what turns blobs into fibrous streaks. The base's curl
        // multiplier is 1.2, so start the detail at 1.5 and grow.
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

// Precomputed slab multi-scatter table used by lighting mode 2.
static const uint  kCloudLightLUTRes    = 64;   // cos axis texels
static const uint  kCloudLightLUTResT   = 16;   // tau axis texels
static const uint  kCloudLightLUTResD   = 16;   // density axis texels
static const float kCloudLightLUTTauMax = 8.0f;
static const float kCloudLightLUTDensMax = 1.6f;
Texture3D<float4>   CloudLightingLUT;            // march-time sample (see the march loop)
RWTexture3D<float4> CloudLightingLUTOutput;      // bake target

// [SLAB-MS-TABLE BEGIN]
// Canonical-slab Monte Carlo multi-scatter tables. Direct scattering is evaluated separately
// in the march. The table uses the default water-cloud phase and does not track phase CVars.
// Scale invariance in optical units makes the third (density) LUT axis redundant.
static const float kSlabElev[5] = { 0.08f, 0.20f, 0.40f, 0.65f, 0.90f };
static const float kSlabTau[6]  = { 0.00f, 0.50f, 1.50f, 3.00f, 5.00f, 8.00f };
static const float kSlabMS[5][8][6] = {
    { // elev 0.08
        { 0.01567f, 0.01298f, 0.00995f, 0.00792f, 0.00663f, 0.00563f },
        { 0.01156f, 0.00980f, 0.00772f, 0.00633f, 0.00553f, 0.00467f },
        { 0.01025f, 0.00885f, 0.00705f, 0.00581f, 0.00514f, 0.00435f },
        { 0.01010f, 0.00864f, 0.00684f, 0.00568f, 0.00492f, 0.00419f },
        { 0.01075f, 0.00916f, 0.00714f, 0.00579f, 0.00499f, 0.00428f },
        { 0.01308f, 0.01069f, 0.00784f, 0.00627f, 0.00536f, 0.00452f },
        { 0.01961f, 0.01521f, 0.01037f, 0.00751f, 0.00612f, 0.00504f },
        { 0.05593f, 0.03927f, 0.02172f, 0.01210f, 0.00858f, 0.00676f },
    },
    { // elev 0.20
        { 0.03714f, 0.03156f, 0.02396f, 0.01796f, 0.01372f, 0.00971f },
        { 0.02987f, 0.02580f, 0.02001f, 0.01533f, 0.01174f, 0.00827f },
        { 0.02785f, 0.02398f, 0.01873f, 0.01446f, 0.01111f, 0.00788f },
        { 0.02817f, 0.02401f, 0.01868f, 0.01426f, 0.01099f, 0.00782f },
        { 0.03085f, 0.02614f, 0.02002f, 0.01483f, 0.01130f, 0.00806f },
        { 0.03761f, 0.03084f, 0.02251f, 0.01627f, 0.01234f, 0.00864f },
        { 0.05595f, 0.04412f, 0.02932f, 0.01968f, 0.01425f, 0.00986f },
        { 0.15049f, 0.10845f, 0.05990f, 0.03193f, 0.01973f, 0.01302f },
    },
    { // elev 0.40
        { 0.06748f, 0.05914f, 0.04493f, 0.03077f, 0.01950f, 0.00992f },
        { 0.05970f, 0.05248f, 0.03995f, 0.02765f, 0.01745f, 0.00886f },
        { 0.05858f, 0.05108f, 0.03916f, 0.02728f, 0.01740f, 0.00882f },
        { 0.06122f, 0.05358f, 0.04049f, 0.02767f, 0.01764f, 0.00894f },
        { 0.06879f, 0.05941f, 0.04422f, 0.02991f, 0.01883f, 0.00929f },
        { 0.08413f, 0.07133f, 0.05153f, 0.03386f, 0.02094f, 0.01051f },
        { 0.12178f, 0.10043f, 0.06811f, 0.04239f, 0.02511f, 0.01248f },
        { 0.28325f, 0.22456f, 0.13232f, 0.06815f, 0.03632f, 0.01723f },
    },
    { // elev 0.65
        { 0.09841f, 0.08823f, 0.06632f, 0.04130f, 0.02061f, 0.00658f },
        { 0.09443f, 0.08493f, 0.06416f, 0.03997f, 0.02007f, 0.00634f },
        { 0.09694f, 0.08669f, 0.06595f, 0.04096f, 0.02051f, 0.00660f },
        { 0.10404f, 0.09402f, 0.07068f, 0.04374f, 0.02203f, 0.00702f },
        { 0.11711f, 0.10591f, 0.07971f, 0.04870f, 0.02450f, 0.00789f },
        { 0.13835f, 0.12690f, 0.09496f, 0.05717f, 0.02846f, 0.00910f },
        { 0.17970f, 0.16879f, 0.12359f, 0.07354f, 0.03600f, 0.01160f },
        { 0.00000f, 0.22826f, 0.20942f, 0.11567f, 0.05356f, 0.01734f },
    },
    { // elev 0.90
        { 0.12565f, 0.11504f, 0.08615f, 0.04886f, 0.01980f, 0.00406f },
        { 0.12774f, 0.11897f, 0.09006f, 0.05146f, 0.02082f, 0.00420f },
        { 0.13421f, 0.12703f, 0.09754f, 0.05613f, 0.02291f, 0.00470f },
        { 0.14247f, 0.13832f, 0.10864f, 0.06353f, 0.02591f, 0.00538f },
        { 0.14918f, 0.15305f, 0.12410f, 0.07350f, 0.03072f, 0.00651f },
        { 0.14395f, 0.16875f, 0.14575f, 0.08895f, 0.03790f, 0.00825f },
        { 0.00000f, 0.15867f, 0.17451f, 0.11236f, 0.04939f, 0.01103f },
        { 0.00000f, 0.15059f, 0.21742f, 0.15529f, 0.07218f, 0.01762f },
    },
};
static const float kSlabMSSide[5][8][6] = {
    { // elev 0.08
        { 0.14219f, 0.13319f, 0.10149f, 0.05605f, 0.02107f, 0.00376f },
        { 0.14674f, 0.14435f, 0.11442f, 0.06499f, 0.02479f, 0.00447f },
        { 0.14372f, 0.15277f, 0.12826f, 0.07589f, 0.02981f, 0.00545f },
        { 0.11965f, 0.15414f, 0.14284f, 0.08913f, 0.03625f, 0.00682f },
        { 0.00000f, 0.13030f, 0.15314f, 0.10455f, 0.04535f, 0.00885f },
        { 0.00000f, 0.09385f, 0.15294f, 0.11999f, 0.05600f, 0.01205f },
        { 0.00000f, 0.08256f, 0.15365f, 0.13547f, 0.06985f, 0.01628f },
        { 0.00000f, 0.11194f, 0.19274f, 0.16616f, 0.08790f, 0.02233f },
    },
    { // elev 0.20
        { 0.14272f, 0.13519f, 0.10355f, 0.05785f, 0.02205f, 0.00403f },
        { 0.14636f, 0.14682f, 0.11797f, 0.06890f, 0.02714f, 0.00498f },
        { 0.13513f, 0.15232f, 0.13258f, 0.08143f, 0.03262f, 0.00620f },
        { 0.00000f, 0.14540f, 0.14474f, 0.09528f, 0.04041f, 0.00808f },
        { 0.00000f, 0.10427f, 0.14872f, 0.10968f, 0.04999f, 0.01058f },
        { 0.00000f, 0.07860f, 0.14309f, 0.12215f, 0.06154f, 0.01406f },
        { 0.00000f, 0.07315f, 0.14303f, 0.13435f, 0.07357f, 0.01866f },
        { 0.00000f, 0.10636f, 0.18601f, 0.16510f, 0.09053f, 0.02432f },
    },
    { // elev 0.40
        { 0.14164f, 0.13555f, 0.10547f, 0.06090f, 0.02458f, 0.00495f },
        { 0.13769f, 0.14568f, 0.12260f, 0.07454f, 0.03142f, 0.00646f },
        { 0.00000f, 0.14188f, 0.13508f, 0.08936f, 0.03928f, 0.00844f },
        { 0.00000f, 0.10049f, 0.13872f, 0.10260f, 0.04867f, 0.01130f },
        { 0.00000f, 0.07000f, 0.12909f, 0.11296f, 0.05882f, 0.01493f },
        { 0.00000f, 0.05807f, 0.12096f, 0.11929f, 0.06901f, 0.01911f },
        { 0.00000f, 0.05949f, 0.12428f, 0.12851f, 0.07910f, 0.02391f },
        { 0.00000f, 0.09629f, 0.17231f, 0.15947f, 0.09306f, 0.02828f },
    },
    { // elev 0.65
        { 0.13104f, 0.12864f, 0.10335f, 0.06445f, 0.03024f, 0.00811f },
        { 0.00000f, 0.12897f, 0.11998f, 0.08149f, 0.04055f, 0.01160f },
        { 0.00000f, 0.07708f, 0.11751f, 0.09440f, 0.05125f, 0.01575f },
        { 0.00000f, 0.05070f, 0.10165f, 0.09945f, 0.06075f, 0.02029f },
        { 0.00000f, 0.04049f, 0.09004f, 0.09940f, 0.06829f, 0.02538f },
        { 0.00000f, 0.03756f, 0.08657f, 0.10136f, 0.07342f, 0.02979f },
        { 0.00000f, 0.04382f, 0.09543f, 0.10933f, 0.08038f, 0.03352f },
        { 0.00000f, 0.08079f, 0.14933f, 0.14407f, 0.09333f, 0.03555f },
    },
    { // elev 0.90
        { 0.00000f, 0.09580f, 0.08345f, 0.05869f, 0.03725f, 0.01857f },
        { 0.00000f, 0.03221f, 0.06358f, 0.06500f, 0.04841f, 0.02624f },
        { 0.00000f, 0.02053f, 0.04679f, 0.05839f, 0.05084f, 0.03143f },
        { 0.00000f, 0.01636f, 0.03972f, 0.05306f, 0.05087f, 0.03448f },
        { 0.00000f, 0.01547f, 0.03741f, 0.05153f, 0.05116f, 0.03669f },
        { 0.00000f, 0.01695f, 0.03997f, 0.05439f, 0.05374f, 0.03881f },
        { 0.00000f, 0.02340f, 0.05179f, 0.06556f, 0.06046f, 0.04088f },
        { 0.00000f, 0.05512f, 0.10421f, 0.10618f, 0.07885f, 0.04339f },
    },
};

float EvalSlabMS (float sun_y, float cos_t, float tau) {
    // fractional axis coordinates (PWL; cos axis is uniform cell-centered)
    float fe = 0.0f, ft = 0.0f;
    [unroll] for (int i = 0; i < 4; i++)
        if (sun_y > kSlabElev[i] && sun_y < kSlabElev[i + 1])
            fe = float(i) + (sun_y - kSlabElev[i]) / (kSlabElev[i + 1] - kSlabElev[i]);
    fe = sun_y >= kSlabElev[4] ? 4.0f : fe;
    [unroll] for (int j = 0; j < 5; j++)
        if (tau > kSlabTau[j] && tau < kSlabTau[j + 1])
            ft = float(j) + (tau - kSlabTau[j]) / (kSlabTau[j + 1] - kSlabTau[j]);
    ft = tau >= kSlabTau[5] ? 5.0f : ft;
    float fc = clamp((cos_t - (-0.875f)) / 0.25f, 0.0f, 7.0f);
    int ie0 = int(fe), it0 = int(ft), ic0 = int(fc);
    float we = fe - ie0, wt = ft - it0, wc = fc - ic0;
    int ie1 = min(ie0 + 1, 4), it1 = min(it0 + 1, 5), ic1 = min(ic0 + 1, 7);
    float e00 = lerp(kSlabMS[ie0][ic0][it0], kSlabMS[ie0][ic0][it1], wt);
    float e01 = lerp(kSlabMS[ie0][ic1][it0], kSlabMS[ie0][ic1][it1], wt);
    float e10 = lerp(kSlabMS[ie1][ic0][it0], kSlabMS[ie1][ic0][it1], wt);
    float e11 = lerp(kSlabMS[ie1][ic1][it0], kSlabMS[ie1][ic1][it1], wt);
    return lerp(lerp(e00, e01, wc), lerp(e10, e11, wc), we);
}
float EvalSlabMSSide (float sun_y, float cos_t, float tau) {
    // fractional axis coordinates (PWL; cos axis is uniform cell-centered)
    float fe = 0.0f, ft = 0.0f;
    [unroll] for (int i = 0; i < 4; i++)
        if (sun_y > kSlabElev[i] && sun_y < kSlabElev[i + 1])
            fe = float(i) + (sun_y - kSlabElev[i]) / (kSlabElev[i + 1] - kSlabElev[i]);
    fe = sun_y >= kSlabElev[4] ? 4.0f : fe;
    [unroll] for (int j = 0; j < 5; j++)
        if (tau > kSlabTau[j] && tau < kSlabTau[j + 1])
            ft = float(j) + (tau - kSlabTau[j]) / (kSlabTau[j + 1] - kSlabTau[j]);
    ft = tau >= kSlabTau[5] ? 5.0f : ft;
    float fc = clamp((cos_t - (-0.875f)) / 0.25f, 0.0f, 7.0f);
    int ie0 = int(fe), it0 = int(ft), ic0 = int(fc);
    float we = fe - ie0, wt = ft - it0, wc = fc - ic0;
    int ie1 = min(ie0 + 1, 4), it1 = min(it0 + 1, 5), ic1 = min(ic0 + 1, 7);
    float e00 = lerp(kSlabMSSide[ie0][ic0][it0], kSlabMSSide[ie0][ic0][it1], wt);
    float e01 = lerp(kSlabMSSide[ie0][ic1][it0], kSlabMSSide[ie0][ic1][it1], wt);
    float e10 = lerp(kSlabMSSide[ie1][ic0][it0], kSlabMSSide[ie1][ic0][it1], wt);
    float e11 = lerp(kSlabMSSide[ie1][ic1][it0], kSlabMSSide[ie1][ic1][it1], wt);
    return lerp(lerp(e00, e01, wc), lerp(e10, e11, wc), we);
}
// [SLAB-MS-TABLE END]

[numthreads(8, 8, 8)]
void BakeCloudLightingLUT (uint3 tid : SV_DispatchThreadID) {
    if (any(tid >= uint3(kCloudLightLUTRes, kCloudLightLUTResT, kCloudLightLUTResD))) return;
    float cos_t = (float(tid.x) + 0.5f) / float(kCloudLightLUTRes) * 2.0f - 1.0f;
    float tau = (float(tid.y) + 0.5f) / float(kCloudLightLUTResT) * kCloudLightLUTTauMax;
    float sy = Cloud.SunDirection.y;
    float e_ms = EvalSlabMS(sy, cos_t, tau);
    if (Cloud.MsSideWeight > 0.0f) {
        float cz = sqrt(max(1.0f - sy * sy, 1e-6f));
        float w_side = saturate(cz / max(sy + cz, 1e-4f) * Cloud.MsSideWeight);
        e_ms = lerp(e_ms, EvalSlabMSSide(sy, cos_t, tau), w_side);
    }
    CloudLightingLUTOutput[tid] = float4(e_ms, e_ms, e_ms, 1.0f);
}


// Cone/mip density sampling LOD from the march step size: the density mip averages the
// field over the step cell (structure-preserving prefilter against per-frame jitter).
float ComputeDensityConeMip (float step_world) {
    float cells_xz     = clamp(round(Cloud.DensityFrequency), 4.0f, 32.0f);
    // Horizontal texel as the LOD reference (the field is anisotropic; vertical jitter is
    // handled by the tau cap / temporal accumulation instead).
    float horiz_texel  = Cloud.DensityTileSize * cells_xz / float(Cloud.DensityRes);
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
// this same cube). Convention (AGENTS.md): texel D holds radiance of light TRAVELING
// along D — the sky seen from below toward w is sampled at -w (daytime sky ~ -Y).
// Dome quadrature (shared by SkyDomeAmbient and its phase-weighted variant):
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
    //  2) TAU SATURATION: beyond kCloudLightLUTTauMax the LUT clamps and
    //     exp(-tau) < 2e-4 is dead — break. Saves the deep-core tail.
    //  3) GEOMETRIC STEP GROWTH: near-field fine (Beer error is dominated by the near
    //     veil), far-field coarse. Wider far steps sample coarser mips — acceptable
    //     there because a saturated far column reads dark either way (|dT| metric).
    //  4) NO DETAIL EROSION: light steps span cells much larger than the detail
    //     wavelength, so erosion averages out; skipping it halves the 3D taps.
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
    const float tau_sat = kCloudLightLUTTauMax + 0.5f;
    // EXPERIMENT (tmp): a NEGATIVE mip clamp also skips detail erosion in the light march.
    const bool skip_detail = Cloud.LightMipClamp < 0.0f;
    const float mip_clamp = abs(Cloud.LightMipClamp);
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
        float d = EvaluateCloudDensity(sp, min(ComputeDensityConeMip(dt), mip_clamp), skip_detail);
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
    float3 ro = NDC2ToCameraOrigin(C, SampleNDC);
    float3 rd = NDC2ToCameraDirectionUnnormalized(C, SampleNDC); // t in meters

    // Union-of-slabs intersection (up to 2 bands; the empty 3-9 km gap is NOT marched).
    // With the high band off (amounts ~ 0) exactly one interval comes back and the path
    // below stays bit-identical to the old single-slab march.
    float2 cloud_segs[2];
    uint num_segs = IntersectCloudBands(ro, rd, cloud_segs[0], cloud_segs[1]);
    if (num_segs == 0u) {
        CloudOutput[DispatchThreadID] = float4(0.0f, 0.0f, 0.0f, 1.0f);
        CloudDepthOutput[DispatchThreadID] = float2(0.0f, 0.0f);
        return;
    }

    // Clip against the farthest surface in the full-res footprint. A sky texel makes the
    // footprint unclipped. This can over-march behind nearer geometry, but never removes
    // cloud needed by another covered pixel; full-res reconstruction rejects occluded taps.
    uint2 depth_scale = (uint2(C.FilmDimensions) + half_dims - 1u) / half_dims;
    uint2 depth_base = DispatchThreadID * depth_scale;
    float footprint_depth = 1.0f;
    for (uint y = 0; y < depth_scale.y; ++y) {
        for (uint x = 0; x < depth_scale.x; ++x) {
            uint2 Pixel = min(depth_base + uint2(x, y), uint2(C.FilmDimensions) - 1u);
            footprint_depth = min(footprint_depth, G_Depth.Load(uint3(Pixel, 0)));
        }
    }
    float linear_depth = footprint_depth == 0.0f
        ? 1e9f : ReversedZDepthToLinearDepth(C, footprint_depth);

    uint MaxSteps = max(Cloud.MarchSteps, 1u);

    // Frame index for IGN's per-frame temporal offset (see the march-start phase below).
    uint FrameIdx = GetViewFrameIndex();

    const float kAdaptiveVarianceThreshold = 0.025f;
    uint reps = 1u;
    if (Cloud.DebugMode == 0u && Cloud.HistoryVarianceValid != 0u) {
        float Variance = SamplingHistoryDepth.Load(uint3(DispatchThreadID, 0)).a;
        reps = Variance > kAdaptiveVarianceThreshold ? 2u : 1u;
    }
    float4 acc_out = 0.0f;
    float acc_depth = 0.0f;
    float acc_entry = 0.0f;
    float acc_depth_w = 0.0f;
    for (uint rep = 0u; rep < reps; rep++) {
    // Multi-sample pixels use independent view and light-march seeds for each repetition.
    uint RepSeed = (reps > 1u) ? (FrameIdx * 64u + rep) : FrameIdx;
    float3 radiance = 0.0f;
    float3 direct_radiance = 0.0f;
    float transmittance = 1.0f;
    float accumulated_density = 0.0f;
    float march_end_t = 0.0f; // set per segment below (dense samples refine it)
    // RADIANCE-WEIGHTED CENTROID depth (temporal transport / aerial reference): the
    // march-exit depth sits ~2x farther than where the visible light comes from.
    float centroid_w = 0.0f;
    float centroid_t = 0.0f;
    float first_dense_t = 1e9f;

    float3 view_dir = normalize(-rd);
    // Scattering cosine between the light TRAVEL direction (sun -> sample) and the
    // direction toward the camera (+1 = forward scatter / glare). Cloud.SunDirection
    // points TOWARD the sun (FillCloudUB).
    float cos_theta = dot(view_dir, -Cloud.SunDirection);
    // The phase depends only on cos_theta and the BAND (low/water vs high/ice), both of
    // which are fixed for the whole march of this pixel — evaluate the two band values once
    // instead of per sample (EvaluateCloudPhase now carries the silver-lining mixture).
    float phase_low = EvaluateCloudPhase(cos_theta, Cloud.HeightFloor);
    float phase_high = EvaluateCloudPhase(cos_theta, Cloud.HighBandFloor);
    float ms_phase_low[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float ms_phase_high[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (Cloud.MsMode == 1u) {
        float octave_eccentricity = Cloud.MsEccentricity;
        [loop]
        for (uint ms_k = 0u; ms_k < min(Cloud.MsOctaves, 4u); ms_k++) {
            ms_phase_low[ms_k] = EvaluateCloudPhaseOctave(cos_theta, Cloud.HeightFloor, octave_eccentricity);
            ms_phase_high[ms_k] = EvaluateCloudPhaseOctave(cos_theta, Cloud.HighBandFloor, octave_eccentricity);
            octave_eccentricity *= Cloud.MsEccentricity;
        }
    }
    float phase_iso = 1.0f / (4.0f * 3.14159265f);
    // Sky-dome ambient or a constant fallback for A/B comparisons.
    float3 sky_ambient_radiance;
    if (Cloud.Ambient > 0.0f && (Cloud.AmbientFlags & 1u) != 0u) {
        sky_ambient_radiance = SkyDomeAmbient();
    } else {
        sky_ambient_radiance = dot(Cloud.SunIrradiance, 0.333f.xxx) * float3(0.388f, 0.572f, 0.802f);
    }

    // -------------------------------------------------------------------------
    // Distance-dependent step march with transmittance early-out.
    const float TransmittanceCutoff = 0.01f;

    // VIEW-STABLE ADAPTIVE STEP (industry-standard: HDRP / Frostbite / HZD).
    const float kMinStep   = 30.0f;
    const float kMaxStep   = 64.0f;
    const float kStepGrowth = 0.04f;  // step_dt = kMinStep + t*growth (per-meter), clamped to kMaxStep

    // Owen-scrambled Sobol distributes the per-pixel phase error as screen-space blue noise.
    // Mask the time index before its float conversion to preserve the golden-ratio increment.
    float ignPhase = SampleSobol(int(DispatchThreadID.x), int(DispatchThreadID.y),
                                 int(RepSeed & 1023u), 0);
    [loop]
    for (uint seg = 0u; seg < num_segs; seg++) {
    // PER-SEGMENT step budget (was: shared across band segments). A shallow ray's low-band
    // crossing spans up to the 20 km march cap and alone can eat 42 steps — with a shared
    // budget the cirrus band above was never reached on shallow rays (the PT delta-tracking
    // walks both bands exactly; the march's mid-elevation sky read ~2x dark once cirrus was
    // enabled). The bands are disjoint in t, so per-segment budgets never overlap in cost;
    // the high band's 200 m min step bounds its share to ~10-70 cheap 2D taps.
    uint step_i = 0u;
    float t_near = cloud_segs[seg].x;
    float t_far = min(cloud_segs[seg].y, linear_depth);
    // Safety cap on the marched distance: extremely shallow rays can still produce a
    // very long in-band segment.
    t_far = min(t_far, t_near + kCloudMaxMarchDistance);
    if (t_far <= t_near) continue;
    march_end_t = t_far;
    // The high band's 2D slab field is smooth: enforce a larger in-band floor step.
    bool seg_high = (ro.y + rd.y * (0.5f * (t_near + t_far))) >= Cloud.HighBandFloor;
    float t_cur = t_near + ignPhase * kMinStep;   // seed phase ∈ [0, kMinStep) — initial sub-cell offset
    bool wasEmpty = false; // accelerate after the first empty sample (updated in the loop)
    float last_density = 0.0f; // guides the optical-depth step refinement below
    // Light-veil reuse state (see the march loop): previous dense sample's light march
    // result, reused for negligible-weight samples.
    float prev_light_beer = 1.0f;
    float prev_light_tau = 0.0f;
    bool have_prev_light = false;
    [loop]
    for (; step_i < MaxSteps; step_i++) {
        // Adaptive step anchored to absolute distance t (view-stable), then empty-space skip.
        float step_dt = clamp(kMinStep + t_cur * kStepGrowth, kMinStep, kMaxStep);
        // OPTICAL-DEPTH REFINEMENT: cap the per-step tau at ~0.3 (previous sample's density
        // guides the next step) — a 30-64 m step in dense cloud otherwise carries tau ~0.8
        // and the raw transmittance sample goes bimodal under the per-frame jitter.
        if (last_density > 0.0f) {
            step_dt = min(step_dt, 0.3f / max(last_density * Cloud.Extinction, 1e-4f));
        }
        // In clear sky, double the step (capped at 300 m). The previous 4x / 600 m skip
        // made boundary crossings dominate edge variance; 2x plus the 96-step budget
        // measurably reduces both that noise and far-path truncation.
        step_dt = wasEmpty ? min(step_dt * 2.0f, 300.0f) : step_dt;
        if (seg_high) step_dt = max(step_dt, Cloud.HighBandMinStep);
        float t_next = t_cur + step_dt;
        if (t_cur >= t_far) break;
        t_next = min(t_next, t_far);
        // Integrated length for this sample (clamped at boundaries).
        float seg_dt = t_next - max(t_cur, t_near);

        // One offset per ray keeps the step samples correlated. Averaging successive offset
        // sequences still covers the interval while avoiding independent per-step white noise.
        float midJitter = ignPhase;
        float t_mid = max(t_cur, t_near) + seg_dt * midJitter;
        float3 p = ro + rd * t_mid;
        // Main march: distance LOD (real mips — structure-preserving prefilter).
        float dist_mip = clamp(log2(max(t_mid / 2000.0f, 1.0f)), 0.0f, 1.0f);
        float density = EvaluateCloudDensity(p, dist_mip);
        last_density = density;
        // Update empty-space skip flag for the NEXT iteration: a non-empty sample means one
        wasEmpty = (density <= 0.0f);
        if (density > 0.0f) {
            first_dense_t = min(first_dense_t, t_mid);
            float seg_density = density;
            float sigma = seg_density * Cloud.Extinction;
            // EXACT SEGMENT WEIGHT: the scatter weight is the exact segment integral of
            // view transmittance, T_entry * (1 - exp(-sigma*dt)), NOT the first-order
            // Riemann T_exit * sigma * dt (which decays to 0 for optically thick steps,
            // dropping the sun-lit boundary slab after an empty-skip hop — the direct
            // channel measured 2.3-3.3x under vs PT before this fix). Single-sample
            // all-or-nothing charging is a fair roulette estimator; substep refinement
            // measured worse (double-discounts the empty fraction).
            float step_transmittance = exp(-sigma * seg_dt);
            float seg_w = transmittance * (1.0f - step_transmittance);
            transmittance *= step_transmittance;

            // Reuse the previous light march when this sample has negligible weight.
            float light_beer;
            float light_tau;
            if (Cloud.DebugMode == 0u && have_prev_light && seg_w < 0.006f) {
                light_beer = prev_light_beer;
                light_tau = prev_light_tau;
            } else if (Cloud.LightSteps > 0u) {
                light_beer = SampleLightTransmittance(p, Cloud.SunDirection, 1.0f,
                                                      DispatchThreadID, RepSeed, light_tau);
            } else {
                float top_ceil = (p.y >= Cloud.HighBandFloor) ? Cloud.HighBandCeil : Cloud.HeightCeil;
                float light_dist = (top_ceil - p.y) / max(Cloud.SunDirection.y, 1e-4f);
                light_beer = exp(-sigma * light_dist);
                light_tau = sigma * light_dist;
            }
            prev_light_beer = light_beer;
            prev_light_tau = light_tau;
            have_prev_light = true;
            float3 e_sun;
            if (Cloud.MsMode == 1u) {
                // Schneider's octave series approximates successive scattering orders.
                float tau_k = light_tau * Cloud.MsAttenuation;
                float w_k = Cloud.MsContribution;
                e_sun = 0.0f.xxx;
                for (uint ms_k = 0u; ms_k < Cloud.MsOctaves; ms_k++) {
                    float phase_k = (p.y >= Cloud.HighBandFloor) ? ms_phase_high[ms_k] : ms_phase_low[ms_k];
                    e_sun += w_k * phase_k.xxx * exp(-tau_k);
                    tau_k *= Cloud.MsAttenuation;
                    w_k *= Cloud.MsContribution;
                }
            } else {
                float3 lut_uvw = float3(saturate(cos_theta * 0.5f + 0.5f),
                                        saturate(light_tau / kCloudLightLUTTauMax),
                                        saturate(seg_density / kCloudLightLUTDensMax));
                e_sun = CloudLightingLUT.SampleLevel(LinearEdgeSampler, lut_uvw, 0).rgb;
            }
            // Slab mode applies a small angular correction to its achromatic table.
            if (Cloud.MsMode == 2u) {
                e_sun *= 1.0f + Cloud.MsPhaseG * cos_theta;
            }
            // Add analytic single scattering separately from the multi-scatter estimate.
            float phase_p = (p.y >= Cloud.HighBandFloor) ? phase_high : phase_low;
            float3 e_direct = phase_p.xxx * exp(-light_tau);
            // Optional second-order scattering experiment.
            if (Cloud.ConeMipScale > 0.0f) {
                float phase2 = CloudPhaseHG(cos_theta, Cloud.PhaseG * 0.5f);
                e_sun += Cloud.ConeMipScale * phase2 * exp(-light_tau * Cloud.Powder);
            }
            // Evaluate sunlight at the altitude of the current cloud band.
            float3 sun_irr = (p.y >= Cloud.HighBandFloor) ? Cloud.SunIrradianceHigh : Cloud.SunIrradiance;
            float3 sun_scatter = sun_irr * e_sun * Cloud.LightIntensity;
            direct_radiance += seg_w * sun_irr * e_direct * Cloud.LightIntensity;
            // Sky-dome ambient scales with UPWARD visibility (sky light lives on tops).
            // Occlusion shape (AmbientFlags bit1): 0 = legacy sun-march Beer term
            // (collapses at low sun: a long grazing light path reads as thick occlusion
            // even under open sky); 1 = diffusion form exp(-C*sqrt(tau)) — the sky light
            // entering thick cores decays diffusively, far slower than Beer.
            float ambient_occlusion = ((Cloud.AmbientFlags & 2u) != 0u)
                ? exp(-0.85f * sqrt(max(light_tau, 0.0f) + 0.15f))
                : light_beer;
            float3 sky_ambient = sky_ambient_radiance * Cloud.Ambient * phase_iso * ambient_occlusion;
            float3 scatter = sun_scatter + sky_ambient;
            radiance += seg_w * scatter;
            {
                float w = seg_w * dot(scatter, 0.333f.xxx);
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
    if (transmittance < TransmittanceCutoff) break; // opaque column: skip farther segments
    } // band segment loop

    radiance += direct_radiance;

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
            // mid-density structure visible.
            out_rgb = lerp(float3(0.05f, 0.1f, 0.3f), 1.0f.xxx,
                           saturate(d / max(Cloud.DensityScale, 1e-3f) * 1.6f));
        } else {
            out_rgb = 0.0f;
        }
    }

    acc_out += float4(out_rgb, transmittance);
    // Keep the radiance-weighted centroid for temporal transport and aerial perspective.
    // The first dense sample is a separate conservative depth for opaque occlusion tests.
    float out_depth = (centroid_w > 1e-6f) ? (centroid_t / centroid_w) : march_end_t;
    float rep_depth = (transmittance >= 0.999f) ? 1e9f : out_depth;
    if (rep_depth < 1e8f) {
        acc_depth += rep_depth;
        acc_entry += first_dense_t;
        acc_depth_w += 1.0f;
    }
    } // sample repetition loop
    CloudOutput[DispatchThreadID] = acc_out / float(reps);
    if (acc_depth_w > 0.0f) {
        CloudDepthOutput[DispatchThreadID] = float2(
            EncodeCloudDepth(acc_depth / acc_depth_w),
            EncodeCloudDepth(acc_entry / acc_depth_w));
    } else {
        CloudDepthOutput[DispatchThreadID] = float2(0.0f, 0.0f);
    }
}
