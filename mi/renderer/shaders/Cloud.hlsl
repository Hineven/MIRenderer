// Procedural volumetric clouds (HZD / Nubis style): baked 3D shape + detail textures,
// 2D coverage field, adaptive view march with cone-LOD mip sampling, preintegrated
// lighting LUT, sparse 1/16 temporal output. Shared CBuffers / resources declared here
// are bound per-pass; unused ones are stripped by the compiler.

#include "resources/CommonSamplerResources.hlsl"
#include "shared/SharedView.hlsl"
#include "headers/Camera.hlsl"
#include "headers/Hash.hlsl"
#include "headers/Random.hlsl"
#include "headers/CloudAppearance.hlsl"

Texture2D<float>   G_Depth;              // reversed-Z geometry depth (march clip)
TextureCube<float4> EnvironmentMap;      // dynamic sky cube (blurred): sky-dome ambient source.
                                         // Convention (AGENTS.md): texel D holds radiance of light
                                         // TRAVELING along D — sky seen "from below at direction w"
                                         // is sampled at -w (daytime sky lives around -Y).
RWTexture2D<float4> CloudOutput;         // RGB = cloud radiance, A = transmittance
RWTexture2D<float>  CloudDepthOutput;    // march-end t distance (R32_FLOAT, for temporal reprojection + upscale)
RWTexture3D<float4> CloudDensityOutput;  // shape bake target
RWTexture3D<float4> CloudDetailOutput;   // detail bake target
RWTexture2D<float4> CloudCoverageOutput; // coverage bake target (R = coverage)
RWTexture2D<float4> CloudAuxFieldOutput; // aux per-position fields target (decode: EvaluateCloudDensity)

// ------------------------------------------------------------------
// Density field bake — Nubis layout (Schneider, SIGGRAPH 2015)
[numthreads(4, 4, 4)]
void BakeCloudDensity (uint3 DispatchThreadID : SV_DispatchThreadID) {
    uint3 res = Cloud.DensityRes.xxx;
    if (any(DispatchThreadID >= res)) return;

    float cells_xz = clamp(round(Cloud.DensityFrequency), 4.0f, 32.0f);
    // 3 vertical cells for the dilation octaves (octave multipliers make the finer octaves
    float cells_y = 6.0f;  // 333 m base-octave vertical features (octaves: 333/167/83 m) —
                           // matched to the ~200-640 m cloud heights: with 3 cells (667 m+)
                           // a 400 m cloud saw less than one vertical feature and read as an
                           // extruded slab again (user: uniform vertical density).
                           // [BANDING-PROBE 2026-08-17] cells_y 6->24 changed NOTHING about
                           // the far-field horizontal strata -> the strata are NOT the shape
                           // texture's vertical noise periodicity (see tmp/eval_cloud/ROADMAP.md).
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
[numthreads(8, 8, 1)]
void BakeCloudCoverage (uint2 tid : SV_DispatchThreadID) {
    uint2 res = Cloud.CoverageRes.xx;
    if (any(tid >= res)) return;
    float2 uv = (float2(tid) + 0.5f) / float2(res);
    float2 xz = uv * Cloud.CoverageExtent;
    float cov; uint cell_id;
    EvaluateCoverageField(xz, cov, cell_id);
    // With an authored weather map the file owns the coverage texture — skip its write
    // but still bake the aux fields below (they stay procedural in both modes).
    if (Cloud.AuthoredCoverageMap == 0u)
        CloudCoverageOutput[tid] = float4(cov, 0.0f, 0.0f, 1.0f);
    // Aux fields MUST stay formula-identical to the decode in EvaluateCloudDensity
    // (CloudAppearance.hlsl) — one bake replaces ~14 Perlin octaves per density sample.
    float tile = Cloud.CoverageExtent;
    float base_offset = (FBMPerlin2Periodic(xz / tile * 2.0f, 2.0f, Cloud.CoverageSeed + 777u, 2) - 0.5f) * 300.0f;
    float top_n = FBMPerlin2Periodic(xz / tile * 4.0f, 4.0f, Cloud.CoverageSeed + 1234u, 3);
    float shape_var = FBMPerlin2Periodic(xz / tile * 3.0f, 3.0f, Cloud.CoverageSeed + 4321u, 3);
    float2 warp_freq = xz / (Cloud.DetailTileSize * 3.0f);
    float warp_x = FBMPerlin2(warp_freq + float2(0.0f, 17.3f), Cloud.DensitySeed + 8800u, 3) - 0.5f;
    float warp_z = FBMPerlin2(warp_freq + float2(53.1f, 0.0f), Cloud.DensitySeed + 9900u, 3) - 0.5f;
    CloudAuxFieldOutput[tid] = float4(base_offset / 600.0f + 0.5f,
                                      saturate(top_n),
                                      saturate(shape_var),
                                      saturate((warp_x + warp_z) * 0.5f + 0.5f));
}

// ------------------------------------------------------------------
// Coverage MAX-mip chain (2x2 MAX reduction, level i-1 -> level i): conservative
// upper bound of the coverage field. The reference path tracer probes this chain to
// hop provably-empty cells (~500 m) during free-flight / ratio tracking instead of
// stepping at the majorant mean free path (~43 m) — see CloudAppearance.hlsl.
RWTexture2D<float4> CoverageSourceMip;
RWTexture2D<float4> CoverageDestMip;

[numthreads(8, 8, 1)]
void BakeCloudCoverageMaxMips (uint2 DispatchThreadID : SV_DispatchThreadID) {
    uint2 dims;
    CoverageSourceMip.GetDimensions(dims.x, dims.y);
    if (any(DispatchThreadID >= max(dims >> 1, uint2(1, 1)))) return;
    float4 acc = 0.0f.xxxx;
    [unroll]
    for (uint dy = 0; dy < 2; dy++) {
        [unroll]
        for (uint dx = 0; dx < 2; dx++) {
            uint2 c = (DispatchThreadID * 2u + uint2(dx, dy)) % dims;
            acc = max(acc, CoverageSourceMip[c]);
        }
    }
    CoverageDestMip[DispatchThreadID] = acc;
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
// Preintegrated cloud sun-energy LUT (B1). 3D: E(cos_theta, tau_far, density).
// tau_far = optical depth of the sun veil above the sample (real 6-step light march);
// density = the sample's segment density — the 3rd axis separates dense-pocket diffusion
// from wisp edges, which (cos, tau) provably cannot (2D basis-fit floor ~0.153 cloud-L1;
// the density axis removes ~31% of the sun-term residual, 4-view gate).
static const uint  kCloudLightLUTRes    = 64;   // cos axis texels
static const uint  kCloudLightLUTResT   = 16;   // tau axis texels
static const uint  kCloudLightLUTResD   = 16;   // density axis texels
static const float kCloudLightLUTTauMax = 8.0f;
static const float kCloudLightLUTDensMax = 1.6f;
Texture3D<float4>   CloudLightingLUT;            // march-time sample (see the march loop)
RWTexture3D<float4> CloudLightingLUTOutput;      // bake target

// fit-grid geometry: 8 cos cells over [-1,1], 6 tau cells over [0,8], 4 dens cells over [0,1.6]
// [2026-08-14] A NON-UNIFORM warped 12x8x2 variant (forward-peak/low-tau concentration,
// warp/unwarp machinery) was built and swept (sweep_v3, fit5) — controlled same-14-set
// comparison: pure-LUT improved (0.2407 -> 0.2258) but the DEPLOYED split mode regressed
// badly (0.1882 -> 0.2220): the fine peak cells duplicate the analytic direct term while
// the split residual actually lives in mid-cos/back cells, which the new grid starved.
// Uniform 8x6x4 + split stays the champion; see tmp/eval_cloud/ROADMAP.md.
static const float kFitCosW = 0.25f;      // 2.0 / 8
static const float kFitTauW = 1.33333f;   // 8.0 / 6
static const float kFitDensW = 0.4f;      // 1.6 / 4

// [2026-08-19] fitted split scale on the ANALYTIC direct term, applied AT MARCH TIME
// (see the march loop). [DIRECT-CHAIN ROOT CAUSE + LUT-EDGE FIX] the direct term no longer
// goes through the LUT at all: the bake-time per-texel add (the fold-leak fix from earlier
// the same day) still clamped HG to the cos-texel-63 value (~1.99 vs the true 6.5 peak) and
// exp(-tau) to the tau-texel grid, leaving cos/tau-edge residuals of 1.7-1.8x vs the
// 1-bounce PT reference. March-time evaluation is exact in cos AND tau at trivial cost.
// fit9 (2026-08-19, post exact-weight chain): s landed at 0.88 as predicted — the direct
// chain is unbiased, the fit only trims a few percent. emit_split.py rewrites this value.
// fit10 (2026-08-19): PER-CHANNEL s + bumps (indirect chroma — the gray-table look was
// visibly cooler/flatter than PT at lowsun). emit_split.py rewrites all three channels.
// [fit11, 2026-08-19] VIEW-TAU RESPONSE CORRECTIONS, fitted against the PT references:
// (a) the analytic direct's delivery is view-tau structured (skip-roulette thin-segment
//     miss: edge x0.51-0.56, body x0.78-0.85 vs the flat noskip reference) — absorbed by
//     kDirectTauCorr instead of letting the indirect bumps compensate (the body-band
//     seesaw). The table also carries the overall direct scale (replacing the former
//     scalar kDirectSplitS in production; debug modes 300/302/303/305 keep flat 1.0).
// (b) the sky ambient over-delivers at depth at low sun (ambient_occlusion
//     exp(-1.2*sqrt(tau_sun)) under-occludes vs PT's through-deck sky transport) —
//     absorbed by kAmbientTauCorr, rows keyed by sun elevation sin {0.2503, 0.7071,
//     0.8660} (14.5/45/60 deg), linearly interpolated, columns keyed by the segment's
//     SUN-VEIL tau (dual_tau.y) — the same axis the occlusion term eats.
// The direct table applies as a per-segment multiplier evaluated at the view-tau
// segment midpoint tau_mid (the tau-cap bounds sigma*seg_dt <= 0.3 in cloud, so the
// midpoint evaluation is accurate); the ambient table at the segment's sun-veil tau.
// Knots at {0, .5, 1, 2, 3.5, 5.5}, clamped outward.
// emit_split.py rewrites both tables (identity defaults below = fit10 flat behavior).
static const float3 kDirectTauCorr[6] = { float3(0.9672f, 1.0675f, 1.0650f), float3(0.9672f, 1.0675f, 1.0650f), float3(0.9672f, 1.0675f, 1.0650f), float3(0.9672f, 1.0675f, 1.0650f), float3(0.9672f, 1.0675f, 1.0650f), float3(0.9672f, 1.0675f, 1.0650f) };
static const float3 kAmbientTauCorr[4][6] = {
    // sunset row (6.3 deg): fit11 stage-A q x (0.15/0.888) — boosts the ambient fill with
    // sun-veil tau where the measured PT core deficit lives (2026-08-20).
    { float3(0.8510f, 0.7303f, 0.7438f), float3(0.8719f, 0.7701f, 0.8002f), float3(1.0478f, 0.9276f, 0.9631f), float3(1.4447f, 1.2523f, 1.3020f), float3(1.9227f, 1.6694f, 1.8186f), float3(3.3320f, 2.9937f, 3.3780f) },
    { float3(1.0000f, 1.0000f, 1.0000f), float3(1.0000f, 1.0000f, 1.0000f), float3(1.0000f, 1.0000f, 1.0000f), float3(1.0000f, 1.0000f, 1.0000f), float3(1.0000f, 1.0000f, 1.0000f), float3(1.0000f, 1.0000f, 1.0000f) },
    { float3(1.0000f, 1.0000f, 1.0000f), float3(1.0000f, 1.0000f, 1.0000f), float3(1.0000f, 1.0000f, 1.0000f), float3(1.0000f, 1.0000f, 1.0000f), float3(1.0000f, 1.0000f, 1.0000f), float3(1.0000f, 1.0000f, 1.0000f) },
    { float3(1.0000f, 1.0000f, 1.0000f), float3(1.0000f, 1.0000f, 1.0000f), float3(1.0000f, 1.0000f, 1.0000f), float3(1.0000f, 1.0000f, 1.0000f), float3(1.0000f, 1.0000f, 1.0000f), float3(1.0000f, 1.0000f, 1.0000f) } };

// [T-CHANNEL SKIP/STEP BIAS CORRECTION, 2026-08-19] the production march (42 steps +
// x4 empty-skip) under-integrates view optical depth vs the converged noskip-256
// reference: bin-mean map tau_raw -> tau_true measured (0.02->0.04, 0.73->1.11,
// 1.48->1.77, 2.68->3.02, 4.51->4.57), i.e. ~+0.44 additive tau at moderate depth.
// Sources (separated via resid_v256): ~60% skip lottery (the saturated hit charge is
// fair for RADIANCE but its arithmetic temporal mean is Jensen-biased HIGH for T),
// ~40% step count (within-step density variation, same Jensen mechanism). Both vanish
// at 256 steps. Correcting the OUTPUT alpha is free (the radiance channels are fitted
// against PT and do not change). PWL through the measured map, evaluated at the raw
// -ln(T). Production (DebugMode 0) only — diagnostic exports keep the raw T so the
// measurement/fit chain (direct7/resid/mS2f alpha) stays comparable across sessions.
static const float kTransTauCorr[6] = { 0.0f, 0.766f, 1.348f, 2.313f, 3.715f, 5.414f };

// Scalar PWL evaluation of a 6-knot table at view tau (same abscissae as EvalTauCorr6).
float EvalTauCorr1 (const float knots[6], float tau) {
    static const float kTauKnots[6] = { 0.0f, 0.5f, 1.0f, 2.0f, 3.5f, 5.5f };
    if (tau <= kTauKnots[0]) return knots[0];
    [unroll]
    for (int j = 1; j < 6; j++) {
        if (tau < kTauKnots[j]) {
            float t = (tau - kTauKnots[j - 1]) / (kTauKnots[j] - kTauKnots[j - 1]);
            return lerp(knots[j - 1], knots[j], t);
        }
    }
    return knots[5];
}

// Piecewise-linear evaluation of a 6-knot correction table at view tau (clamped).
float3 EvalTauCorr6 (const float3 knots[6], float tau) {
    static const float kTauKnots[6] = { 0.0f, 0.5f, 1.0f, 2.0f, 3.5f, 5.5f };
    if (tau <= kTauKnots[0]) return knots[0];
    [unroll]
    for (int j = 1; j < 6; j++) {
        if (tau < kTauKnots[j]) {
            float t = (tau - kTauKnots[j - 1]) / (kTauKnots[j] - kTauKnots[j - 1]);
            return lerp(knots[j - 1], knots[j], t);
        }
    }
    return knots[5];
}

// Ambient correction row for the current sun elevation (PWL over the three rows).
// Ambient response-law correction on the SUN-VEIL tau axis, 4 elevation rows keyed by
// sun_dir_y (toward-sun y): sunset 6.3 deg / lowsun 14.5 deg / midsun 45 deg / highsun 60 deg.
float3 EvalAmbientTauCorr (float tau, float sun_dir_y) {
    static const float kElev[4] = { 0.1094f, 0.2503f, 0.7071f, 0.8660f };
    if (sun_dir_y <= kElev[0]) return EvalTauCorr6(kAmbientTauCorr[0], tau);
    [unroll]
    for (int r = 1; r < 4; r++) {
        if (sun_dir_y < kElev[r]) {
            float t = (sun_dir_y - kElev[r - 1]) / (kElev[r] - kElev[r - 1]);
            return lerp(EvalTauCorr6(kAmbientTauCorr[r - 1], tau), EvalTauCorr6(kAmbientTauCorr[r], tau), t);
        }
    }
    return EvalTauCorr6(kAmbientTauCorr[3], tau);
}

float FitBump (float x, float center, float width) {
    float b = cos(clamp((x - center) / width, -1.0f, 1.0f) * 1.57079632f);
    return b * b;
}

[numthreads(8, 8, 8)]
void BakeCloudLightingLUT (uint3 tid : SV_DispatchThreadID) {
    if (any(tid >= uint3(kCloudLightLUTRes, kCloudLightLUTResT, kCloudLightLUTResD))) return;
    float cos_t = (float(tid.x) + 0.5f) / float(kCloudLightLUTRes) * 2.0f - 1.0f;
    float tau   = (float(tid.y) + 0.5f) / float(kCloudLightLUTResT) * kCloudLightLUTTauMax;
    float dens  = (float(tid.z) + 0.5f) / float(kCloudLightLUTResD) * kCloudLightLUTDensMax;
    // [FITCAMPAIGN-3D basis probe] DebugMode in [100, 164): THREE smooth basis bumps of
    // the 8x6x4 (cos x tau x dens) grid packed into the R/G/B channels as the whole LUT
    // (batch b = DebugMode - 100 carries probes 3b, 3b+1, 3b+2; probe k = kr*24 + kt*4 + kd).
    // The march response is per-channel linear in the LUT (out[c] = SunIrr[c] * e_sun[c]
    // * achromatic weights), so one render measures three basis responses; the offline fit
    // normalizes each channel by its own SunIrr[c] to recover the achromatic response.
    if (Cloud.DebugMode >= 100 && Cloud.DebugMode < 164) {
        int batch = Cloud.DebugMode - 100;
        float3 e = 0.0f;
        [unroll] for (int ch = 0; ch < 3; ch++) {
            int probe = batch * 3 + ch;
            int kr = probe / 24, kt = (probe / 4) % 6, kd = probe % 4;
            e[ch] = FitBump(cos_t, -1.0f + (float(kr) + 0.5f) * kFitCosW, kFitCosW)
                  * FitBump(tau, (float(kt) + 0.5f) * kFitTauW, kFitTauW)
                  * FitBump(dens, (float(kd) + 0.5f) * kFitDensW, kFitDensW);
        }
        CloudLightingLUTOutput[tid] = float4(e, 1.0f);
        return;
    }
    // [DIRECT-BASIS probe] DebugMode 300: the LUT carries ZERO and the march adds the
    // analytic direct HG(cos)*exp(-dual_tau.y) at march time (s = 1) — the response render
    // measures the deployed direct channel EXACTLY (no LUT texel clamps), so the offline
    // fit can subtract it and solve the LUT for the INDIRECT residual only.
    // DebugMode 302: same, WITHOUT the 64 internal march reps (the rep loop multiplies the
    // light-march cost per frame; unusable with fine light-march cvar overrides).
    // DebugMode 303: legacy A/B alias of 302 (the exact segment weight it introduced is
    // now the unconditional production path).
    // DebugMode 306: zero LUT like 302, but the march applies the FITTED kDirectTauCorr
    // (production correction path) instead of flat 1.0 — end-to-end validation of the
    // per-segment correction against the per-pixel measurement it was derived from.
    if (Cloud.DebugMode == 300 || Cloud.DebugMode == 302 || Cloud.DebugMode == 303 || Cloud.DebugMode == 305 || Cloud.DebugMode == 306) {
        CloudLightingLUTOutput[tid] = float4(0.0f.xxx, 1.0f);
        return;
    }

    // [DIRECT-NOEXP probe] DebugMode 301: HG(cos) ONLY (no exp(-tau)) — paired with mode
    // 300 (HG*exp) it cancels every common factor (phase, sigma integral, SunIrr), so
    // response300/response301 = the march's effective sun transmittance and
    // true_direct/response301 = the PT's — isolating WHERE the 6.6x direct mismatch lives.
    if (Cloud.DebugMode == 301) {
        CloudLightingLUTOutput[tid] = float4(HenyeyGreenstein(cos_t, Cloud.PhaseG).xxx, 1.0f);
        return;
    }

    // [FITCAMPAIGN-3D result] fitted coefficients on the 8x6x4 grid (per-channel RGB),
    // solved offline by non-negative least squares over 192 probe-basis march responses
    // against the 512spp path-traced reference (4-view dataset). Evaluated as the SAME
    // raised-cosine bump product the probes used, so the render equals the linear
    // combination of probe responses EXACTLY (do not replace with a trilinear table).
    // The table carries BUMPS ONLY (the 2026-08-19 direct-fold leak fix): the analytic
    // direct term s*HG(cos)*exp(-tau) is added AT MARCH TIME (see kDirectSplitS above) —
    // folding it into any LUT/basis representation loses the HG forward peak and the
    // tau<0.667 band (56% of the direct energy through the 8x6x4 fit basis; 1.7-1.8x
    // cos/tau-edge residuals even through the fine 64x16x16 LUT).
    static const float3 kFitted3D[8][6][4] = {
        // cos cell 0 (-0.875)
        { float3(0.01746, 0.01726, 0.01765), float3(0.09950, 0.09771, 0.09746), float3(0.11604, 0.10946, 0.10599), float3(0.11255, 0.10694, 0.10308) },
        { float3(0.00905, 0.00992, 0.00885), float3(0.04350, 0.03945, 0.04131), float3(0.10780, 0.10113, 0.09569), float3(0.10791, 0.10232, 0.09785) },
        { float3(0.00875, 0.00926, 0.00781), float3(0.04176, 0.04656, 0.04745), float3(0.10257, 0.09721, 0.09123), float3(0.09898, 0.09422, 0.08985) },
        { float3(0.00235, 0.00455, 0.00534), float3(0.00822, 0.00747, 0.00892), float3(0.08635, 0.07920, 0.07647), float3(0.08376, 0.07947, 0.07704) },
        { float3(0.00686, 0.01001, 0.01051), float3(0.02389, 0.02551, 0.02403), float3(0.07905, 0.07107, 0.07127), float3(0.07347, 0.07030, 0.06858) },
        { float3(0.00475, 0.00700, 0.00626), float3(0.00000, 0.00407, 0.00545), float3(0.05950, 0.06172, 0.06050), float3(0.06311, 0.06293, 0.06087) },
        // cos cell 1 (-0.625)
        { float3(0.01538, 0.01437, 0.01445), float3(0.11531, 0.10647, 0.10360), float3(0.12063, 0.11253, 0.10896), float3(0.11684, 0.11090, 0.10723) },
        { float3(0.00655, 0.00758, 0.00914), float3(0.00106, 0.01990, 0.02594), float3(0.10927, 0.10373, 0.09976), float3(0.11232, 0.10699, 0.10279) },
        { float3(0.00000, 0.00430, 0.00307), float3(0.00000, 0.00000, 0.00000), float3(0.09878, 0.09472, 0.08922), float3(0.10141, 0.09769, 0.09323) },
        { float3(0.00305, 0.00315, 0.00130), float3(0.00000, 0.00000, 0.01118), float3(0.08059, 0.07656, 0.07501), float3(0.08432, 0.08204, 0.07896) },
        { float3(0.00275, 0.00311, 0.00000), float3(0.01420, 0.03321, 0.03484), float3(0.06257, 0.06254, 0.06119), float3(0.06797, 0.06773, 0.06513) },
        { float3(0.00184, 0.00438, 0.00571), float3(0.02681, 0.02183, 0.01907), float3(0.04780, 0.04775, 0.04448), float3(0.05502, 0.05670, 0.05350) },
        // cos cell 2 (-0.375)
        { float3(0.02844, 0.02540, 0.02460), float3(0.10074, 0.09955, 0.10236), float3(0.13152, 0.12275, 0.12026), float3(0.12594, 0.11976, 0.11640) },
        { float3(0.00833, 0.01173, 0.01253), float3(0.10354, 0.10654, 0.10247), float3(0.14915, 0.13906, 0.13325), float3(0.12619, 0.12031, 0.11589) },
        { float3(0.00000, 0.00547, 0.00373), float3(0.00000, 0.00544, 0.01806), float3(0.13064, 0.13286, 0.12417), float3(0.11255, 0.11041, 0.10521) },
        { float3(0.01526, 0.01217, 0.00965), float3(0.00000, 0.00000, 0.00000), float3(0.09039, 0.09403, 0.08818), float3(0.08900, 0.08931, 0.08505) },
        { float3(0.00868, 0.01472, 0.01789), float3(0.04307, 0.03056, 0.03336), float3(0.05779, 0.05869, 0.05504), float3(0.06449, 0.06708, 0.06340) },
        { float3(0.00521, 0.00860, 0.00960), float3(0.00000, 0.00000, 0.00000), float3(0.01577, 0.02445, 0.01354), float3(0.04065, 0.04837, 0.04350) },
        // cos cell 3 (-0.125)
        { float3(0.03145, 0.02822, 0.02820), float3(0.11853, 0.11934, 0.12031), float3(0.13632, 0.13125, 0.12942), float3(0.13581, 0.12996, 0.12724) },
        { float3(0.01231, 0.01327, 0.01363), float3(0.13074, 0.13045, 0.12907), float3(0.13449, 0.12894, 0.12524), float3(0.13098, 0.12534, 0.12182) },
        { float3(0.01830, 0.02138, 0.01803), float3(0.03011, 0.02805, 0.02958), float3(0.10468, 0.10154, 0.09637), float3(0.11529, 0.11170, 0.10754) },
        { float3(0.01435, 0.01237, 0.00684), float3(0.01548, 0.01577, 0.02033), float3(0.07718, 0.07659, 0.07253), float3(0.09362, 0.09346, 0.08980) },
        { float3(0.01428, 0.02817, 0.03453), float3(0.03435, 0.02643, 0.02508), float3(0.05465, 0.05477, 0.05240), float3(0.06702, 0.07130, 0.06831) },
        { float3(0.00291, 0.00281, 0.00093), float3(0.00000, 0.00385, 0.00435), float3(0.00249, 0.00912, 0.00977), float3(0.02732, 0.04525, 0.04343) },
        // cos cell 4 (+0.125)
        { float3(0.04088, 0.03723, 0.03821), float3(0.18823, 0.18707, 0.18542), float3(0.15974, 0.15366, 0.15181), float3(0.15052, 0.14358, 0.14145) },
        { float3(0.00022, 0.00587, 0.00490), float3(0.12836, 0.12042, 0.12165), float3(0.14392, 0.13484, 0.13229), float3(0.14312, 0.13579, 0.13317) },
        { float3(0.00826, 0.01387, 0.01184), float3(0.03143, 0.04028, 0.04125), float3(0.13555, 0.12314, 0.11935), float3(0.13459, 0.12774, 0.12451) },
        { float3(0.00008, 0.00362, 0.00411), float3(0.02046, 0.02790, 0.02804), float3(0.12996, 0.12087, 0.11796), float3(0.12208, 0.11841, 0.11502) },
        { float3(0.02239, 0.02616, 0.02350), float3(0.05761, 0.03406, 0.03442), float3(0.10220, 0.09763, 0.09464), float3(0.09502, 0.09591, 0.09250) },
        { float3(0.00216, 0.00231, 0.00091), float3(0.00013, 0.00723, 0.00786), float3(0.00202, 0.00791, 0.00941), float3(0.04887, 0.05535, 0.05343) },
        // cos cell 5 (+0.375)
        { float3(0.05802, 0.05415, 0.05457), float3(0.24318, 0.23336, 0.23295), float3(0.18005, 0.17161, 0.17044), float3(0.16369, 0.15522, 0.15377) },
        { float3(0.00533, 0.01132, 0.01099), float3(0.09726, 0.09659, 0.09661), float3(0.15230, 0.14445, 0.14274), float3(0.15559, 0.14744, 0.14579) },
        { float3(0.01748, 0.01982, 0.02048), float3(0.09583, 0.08980, 0.08920), float3(0.17185, 0.16246, 0.15950), float3(0.15687, 0.14959, 0.14742) },
        { float3(0.00631, 0.01202, 0.01144), float3(0.02572, 0.03303, 0.03203), float3(0.21611, 0.21440, 0.20625), float3(0.15775, 0.15441, 0.15067) },
        { float3(0.01034, 0.01335, 0.01332), float3(0.05159, 0.03143, 0.03808), float3(0.22879, 0.23310, 0.21762), float3(0.13494, 0.13684, 0.13113) },
        { float3(0.00000, 0.00195, 0.00076), float3(0.01174, 0.01549, 0.01564), float3(0.01802, 0.03685, 0.02686), float3(0.06689, 0.07428, 0.07026) },
        // cos cell 6 (+0.625)
        { float3(0.11605, 0.10581, 0.10674), float3(0.22860, 0.22308, 0.22098), float3(0.18132, 0.17160, 0.17063), float3(0.16856, 0.15834, 0.15753) },
        { float3(0.00671, 0.02208, 0.02439), float3(0.08046, 0.07400, 0.07407), float3(0.16001, 0.15030, 0.15050), float3(0.16196, 0.15217, 0.15185) },
        { float3(0.02196, 0.02377, 0.02543), float3(0.11107, 0.10550, 0.10080), float3(0.19246, 0.18113, 0.18628), float3(0.16460, 0.15584, 0.15662) },
        { float3(0.00325, 0.01576, 0.01463), float3(0.06728, 0.05216, 0.06312), float3(0.20858, 0.20093, 0.20741), float3(0.15879, 0.15301, 0.15343) },
        { float3(0.02223, 0.01805, 0.01704), float3(0.04217, 0.01136, 0.00627), float3(0.17066, 0.17583, 0.17023), float3(0.12625, 0.12652, 0.12457) },
        { float3(0.00000, 0.00122, 0.00087), float3(0.01204, 0.01733, 0.01793), float3(0.00000, 0.01636, 0.02899), float3(0.06387, 0.06788, 0.06973) },
        // cos cell 7 (+0.875)
        { float3(0.20063, 0.17542, 0.17574), float3(0.18024, 0.15416, 0.15258), float3(0.17257, 0.15641, 0.15556), float3(0.16738, 0.15456, 0.15395) },
        { float3(0.00000, 0.00000, 0.00440), float3(0.16876, 0.13387, 0.13065), float3(0.16188, 0.14574, 0.14538), float3(0.16103, 0.14894, 0.14882) },
        { float3(0.00000, 0.03077, 0.03007), float3(0.11032, 0.12020, 0.12391), float3(0.14919, 0.14084, 0.14311), float3(0.15291, 0.14330, 0.14411) },
        { float3(0.00000, 0.01550, 0.01706), float3(0.06822, 0.02675, 0.02071), float3(0.13008, 0.11499, 0.11563), float3(0.13680, 0.12757, 0.12787) },
        { float3(0.00000, 0.03582, 0.04584), float3(0.03143, 0.05269, 0.05094), float3(0.09004, 0.08778, 0.08597), float3(0.10299, 0.09902, 0.09836) },
        { float3(0.00114, 0.00269, 0.00124), float3(0.00079, 0.00779, 0.00895), float3(0.00000, 0.00000, 0.00000), float3(0.05887, 0.05420, 0.05502) }
    };


    float3 e = 0.0f.xxx;
    [unroll]
    for (int kr = 0; kr < 8; kr++) {
        float bc = FitBump(cos_t, -1.0f + (float(kr) + 0.5f) * kFitCosW, kFitCosW);
        [unroll]
        for (int kt = 0; kt < 6; kt++) {
            float bt = FitBump(tau, (float(kt) + 0.5f) * kFitTauW, kFitTauW);
            [unroll]
            for (int kd = 0; kd < 4; kd++) {
                float bd = FitBump(dens, (float(kd) + 0.5f) * kFitDensW, kFitDensW);
                e += kFitted3D[kr][kt][kd] * (bc * bt * bd);
            }
        }
    }
    CloudLightingLUTOutput[tid] = float4(e, 1.0f);
}


// Cone/mip density sampling: the full-cell march jitter spans `step_world` meters along the
float ComputeDensityConeMip (float step_world) {
    float cells_xz     = clamp(round(Cloud.DensityFrequency), 4.0f, 32.0f);
    // Use the HORIZONTAL texel as the LOD reference (not the geometric mean). The horizontal
    float horiz_texel  = Cloud.DensityTileSize * cells_xz / float(Cloud.DensityRes);
    float raw_mip      = log2(max(step_world / horiz_texel, 1.0f));
    return clamp(raw_mip, 0.0f, 4.0f);
}

// Beer-Powder light modulation. `beer` is the Beer-Lambert light transmittance from the
float BeerPowder (float beer, float powder_factor) {
    float powder = 1.0f - beer * beer; // grows with optical depth (0 at bright tops → 1 at shadowed)
    // Additive edge/depth darkening; strength tunable, clamped so it can't exceed ~50%.
    float darken = saturate(powder_factor) * powder * 0.5f;
    return max(beer - darken, 0.0f);
}

// Sample the sun-direction optical depth from a point inside the cloud toward the sun,

// Spatiotemporal dither that combines IGN (low-discrepancy, good temporal coverage) with a
// per-pixel hash offset.
float CloudDither (uint2 pixel, uint salt, uint frame) {
    uint h = pcgHash(uint3(pixel, salt ^ frame * 0x9E3779B9u));
    float hashOffset = float(h & 0x00FFFFFFu) / float(0x00FFFFFFu); // [0,1)
    float ign = InterleavedGradientNoise(float2(pixel) + 0.5f.xx + hashOffset * 7.3f.xx,
                                         float(frame));
    return frac(ign + hashOffset);
}

// Sky+ground ambient integral for the march: FULL-SPHERE quadrature of the dynamic sky
// cube (4 upper equal-cos bands incl. a 6-tap horizon ring, + the Lambertian ground bands). The cube re-integrates EVERY frame from the atmosphere
// state (sun direction + atmosphere parameters), so the ambient tracks ANY lighting-
// condition change — a hard-fitted constant cannot (lighting-condition generalization;
// the reference path tracer lights the medium from this same cube via path continuation).
// Convention (AGENTS.md): texel D holds radiance of light TRAVELING along D, so the sky
// seen "from below toward w" is sampled at -w (the daytime sky lives around -Y).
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
                                 1.0f, 1.0f };

float3 SkyDomeAmbient () {
    // Band representatives: cos midpoints .875 / .625 / .375 / .125; the lowest band
    // (elevations 0-14.5 deg) gets a 6-TAP ring — at low sun the warm bright horizon
    // band carries disproportionate energy and a single tap can miss it entirely
    // (fitted lowsun ambient chroma came out 3.6x R/B with a 1-tap band).
    float3 acc = 0.0f.xxx;
    [unroll]
    for (int i = 0; i < 15; i++)
        acc += EnvironmentMap.SampleLevel(LinearWrapSampler, -kDirs[i], 0.0f).rgb * kTapW[i];
    // Each band's mean times its solid-angle share (0.25 * 2pi).
    // NOTE (open item): the fitted ambient still needs a ~0.59x scale correction between
    // high/low sun — the effective sky light is directional (sun-side dome weighted by
    // per-direction occlusion), which a single occluded-integral approximation cannot
    // express. Sun-bias lobes and HG-view weighting both made the cross-condition ratio
    // WORSE (0.50 / 0.12 vs 0.586) — left as the plain dome until a directional-occlusion
    // axis (e.g. a 2-tap sun/anti-sun dome pair keyed on tau) is fitted with >2 conditions.
    return acc * (0.25f * 2.0f * 3.14159265f);
}

// dual_tau.x = optical depth of the FIRST HALF of the light steps (the local veil above
// the sample), dual_tau.y = the full light column — the (near, far) pair discriminates
// locally-lit pockets (small near, large far) from uniformly deep shadow (both large),
// which a single tau cannot (3D LUT descriptor, see BakeCloudLightingLUT3D).

// [LIGHT-MARCH GROUND TRUTH] debug-only (DebugMode 14): full-resolution (mip 0) density,
// 1000 x 10 m = 10 km coverage, sub-texel quadrature — low sun (14.5 deg) needs ~7.7 km
// and the production coverage (steps x step_size = 1500 m at 6 x 250) CLIPS the veil tail
// at low elevations. Feeds the calibration tool (tmp/eval_cloud/lightmarch_calib.py):
// per-pixel scatter-weighted tau under the production march (mode 11) vs this reference.
float SampleLightTransmittanceGT (float3 p, float3 sun_dir, float step_density_scale, out float2 dual_tau) {
    dual_tau = 0.0f.xx;
    const uint n = 1000u;   // near-perfect: 1000 x 10 m (sub-texel; vertical texel ~15.6 m)
    const float step = 10.0f;
    float od = 0.0f;
    const uint n_near = n / 2u;
    [loop]
    for (uint i = 0; i < n; i++) {
        float3 sp = p + sun_dir * (step * (float(i) + 0.5f));
        float d = EvaluateCloudDensity(sp, 0.0f);   // mip 0: the medium's ground truth
        od += d * step;
        if (i + 1u == n_near) dual_tau.x = od * Cloud.Extinction * step_density_scale;
    }
    dual_tau.y = od * Cloud.Extinction * step_density_scale;
    return exp(-dual_tau.y);
}

float SampleLightTransmittance (float3 p, float3 sun_dir, float step_density_scale, uint2 march_pixel, out float2 dual_tau) {
    // OPTIMIZED light march (08-17 calibration): two EXACT, GPU-friendly accelerations on
    // the fixed midpoint march (a dynamic while-loop with per-cell hopping measured SLOWER:
    // warp divergence + an extra max-mip tap per step cost more than the hops saved):
    //  1) ANALYTIC SLAB CLIP: the density field is identically zero outside the layer band
    //     [HeightFloor - 400, HeightCeil + 400] (the +-300 m aux base offset + margin) BY
    //     CONSTRUCTION — intersect the sun ray with that slab analytically (two divides)
    //     and march only the in-band segment. Zero per-step cost; at high sun this removes
    //     the entire above-layer stretch from the budget.
    //  2) TAU SATURATION: beyond kCloudLightLUTTauMax the LUT clamps (saturate(uvw.y)) and
    //     exp(-tau) < 2e-4 is dead — break. Exact w.r.t. the shading pipeline; saves the
    //     deep-core tail (the dominant march cost on thick low-sun columns).
    dual_tau = 0.0f.xx;
    uint n = Cloud.LightSteps;
    if (n == 0u) return 1.0f; // caller handles the vertical fallback
    float step = Cloud.LightStepSize;
    float coverage = step * float(n);
    const float band_lo = Cloud.HeightFloor - 400.0f;
    const float band_hi = Cloud.HeightCeil + 400.0f;
    // slab entry: the sample sits inside the band, so the exit is the only far bound
    float t_exit = coverage;
    if (sun_dir.y > 1e-4f) t_exit = min(t_exit, (band_hi - p.y) / sun_dir.y);
    else if (sun_dir.y < -1e-4f) t_exit = min(t_exit, max(band_lo - p.y, 0.0f) / sun_dir.y);
    uint n_eff = uint(clamp(t_exit / step + 0.5f, 1.0f, float(n)));
    const float tau_sat = kCloudLightLUTTauMax + 0.5f;
    const float ext_scale = Cloud.Extinction * step_density_scale;
    const float inv_ext_scale = 1.0f / max(ext_scale, 1e-6f);
    float optical_depth = 0.0f;
    uint n_near = max(n_eff / 2u, 1u);
    bool done = false;
    [loop]
    for (uint i = 0; i < n_eff; i++) {
        float3 sp = p + sun_dir * (step * (float(i) + 0.5f));
        float d = EvaluateCloudDensity(sp, ComputeDensityConeMip(step));
        optical_depth += d * step;
        if (i + 1u == n_near) dual_tau.x = optical_depth * ext_scale;
        if (optical_depth * ext_scale > tau_sat) { // tau saturated — deeper is dead
            optical_depth = tau_sat * inv_ext_scale;
            break;
        }
        done = true;
    }
    if (n_near >= n_eff) dual_tau.x = optical_depth * ext_scale;
    dual_tau.y = optical_depth * ext_scale;
    return exp(-dual_tau.y);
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
    t_far = min(t_far, t_near + kCloudMaxMarchDistance);
    if (t_far <= t_near) {
        CloudOutput[DispatchThreadID] = float4(0.0f, 0.0f, 0.0f, 1.0f);
        CloudDepthOutput[DispatchThreadID] = 1e9f;
        return;
    }

    // ------------------------------------------------------------------------
    // [Stage-A reference] DebugMode 7: SIMPLEST unbiased transmittance march.
    if (Cloud.DebugMode == 7) {
        // 512 steps: at the worst-case 30 km layer path this is ~60 m/step — the density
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

    // [PROBE FAST-SWEEP internal averaging] Probe/basis debug modes (>= 100: bump batches,
    // 300/301 direct basis) average kProbeInternalReps jitter realizations PER FRAME inside
    // the march instead of relying on ~200 temporal accumulation frames to suppress the
    // dither noise. The averaged output is mathematically the same quantity the temporal
    // EMA converges to (all dithers are seeded per-rep below), at a fraction of the wall
    // clock: one frame of 64 reps replaces 64 temporal frames of settle.
    // clock: one frame of 64 reps replaces 64 temporal frames of settle.
    // Modes 302/303 opt out: the direct-chain root-cause experiment pairs the analytic
    // basis bake with a 300-600 step fine light march, which 64 internal reps would make
    // prohibitively slow; 8-16 temporal frames of dither are enough for median statistics.
    const uint kProbeInternalReps = 64u;
    uint reps = (Cloud.DebugMode >= 100u && Cloud.DebugMode != 302u && Cloud.DebugMode != 303u && Cloud.DebugMode != 305u && Cloud.DebugMode != 306u)
              ? kProbeInternalReps : 1u;
    float4 acc_out = 0.0f;
    float acc_depth = 0.0f;
    float acc_depth_w = 0.0f;
    for (uint rep = 0u; rep < reps; rep++) {
    // Per-rep dither seed: distinct realization per (frame, rep) pair in probe mode; the
    // normal path (reps == 1) keeps the historical seed sequence bit-identical.
    uint RepSeed = (reps > 1u) ? (FrameIdx * kProbeInternalReps + rep) : FrameIdx;
    float3 radiance = 0.0f;
    // fit11: analytic direct accumulates SEPARATELY and is scaled once per pixel after
    // the march (see the pixel-level application note below).
    float3 direct_radiance = 0.0f;
    float transmittance = 1.0f;
    float accumulated_density = 0.0f;
    float march_end_t = t_far;
// RADIANCE-WEIGHTED CENTROID depth (temporal transport / aerial reference): the march-exit
// depth sits ~2x farther than where the visible light comes from (under-shifts parallax).
    float centroid_w = 0.0f;
    float centroid_t = 0.0f;
    // FITCAMPAIGN diagnostics (DebugMode 11): raw scatter-integration weights and the
    // light-tau they see, for offline LUT fitting against the path-traced reference.
    float sun_w = 0.0f;
    float sun_wtau = 0.0f;
    float sun_wnear = 0.0f;
    float sun_wd = 0.0f;      // weighted local (segment) density
    float sun_wT = 0.0f;      // weighted view transmittance AT the sample

    // Phase function + multi-scatter ambient (precomputed once for the whole march).
    float3 view_dir = normalize(-rd);
    // Scattering angle = angle between the light TRAVEL direction (sun -> sample) and the
    // direction toward the camera: cos = dot(-SunDirection, view_dir) (+1 = forward
    // scatter / glare). Cloud.SunDirection points TOWARD the sun (FillCloudUB), so this
    // is the negated to_sun dot — feeding the STANDARD-form HenyeyGreenstein below the
    // physical scattering cosine. (Verified against the PT: the paired T_sun dump showed
    // the PT's own NEE phase was the flipped one — see ReferencePathTracer.hlsl.)
    float cos_theta = dot(view_dir, -Cloud.SunDirection);
    // HZD dual-lobe phase (HGModified, Schneider 2015): a forward lobe (anisotropy g) plus a
    float phase_fwd = HenyeyGreenstein(cos_theta, Cloud.PhaseG);
    float silver_base = HenyeyGreenstein(cos_theta, 0.89f);
    // NOTE: the final per-sample phase (march loop) combines these angle terms with a
    float phase_iso = 1.0f / (4.0f * 3.14159265f);
    // Sky-dome ambient: cool diffuse BLUE-SKY light that lifts the shadowed underside from
    // pitch black. SOURCE GENERALIZES LIGHTING CONDITIONS (AmbientFlags bit0): integrate
    // the dynamic sky cube over the upper hemisphere — the cube re-integrates every frame
    // from the atmosphere state (sun direction + atmosphere parameters), so any condition
    // change flows through automatically. The legacy branch keeps the 08-14 hard-fitted
    // tint for A/B only; it does NOT generalize (its magnitude keys on the sun, its color
    // on one fitted condition).
    float3 sky_ambient_radiance;
    if (Cloud.Ambient > 0.0f && (Cloud.AmbientFlags & 1u) != 0u) {
        sky_ambient_radiance = SkyDomeAmbient();
    } else {
        sky_ambient_radiance = dot(Cloud.SunIrradiance, 0.333f.xxx) * float3(0.388f, 0.572f, 0.802f);
    }

    // -------------------------------------------------------------------------
    // Distance-dependent step march with transmittance early-out.
    const float TransmittanceCutoff = 0.01f;

    // -------------------------------------------------------------------------
    // VIEW-STABLE ADAPTIVE STEP (industry-standard: HDRP / Frostbite / HZD).
    const float kMinStep   = 30.0f;
    const float kMaxStep   = 64.0f;
    const float kStepGrowth = 0.04f;  // step_dt = kMinStep + t*growth (per-meter), clamped to kMaxStep

    // Per-pixel + per-frame phase offset on the START position (HDRP integrationNoise*stepS).
    float ignPhase = CloudDither(DispatchThreadID, 0u, RepSeed);
    float t_cur = t_near + ignPhase * kMinStep;   // seed phase ∈ [0, kMinStep) — initial sub-cell offset
    bool wasEmpty = false; // accelerate after the first empty sample (updated in the loop)
    float last_density = 0.0f; // guides the optical-depth step refinement below
    [loop]
    for (uint i = 0; i < MaxSteps; i++) {
        // Adaptive step anchored to absolute distance t (view-stable), then empty-space skip.
        float step_dt = clamp(kMinStep + t_cur * kStepGrowth, kMinStep, kMaxStep);
        // OPTICAL-DEPTH REFINEMENT: in dense cloud a 30-64 m step carries tau ~0.8 —
        // the per-frame jitter then decides where the opacity regime is crossed and the
        // raw transmittance sample goes BIMODAL (spread ~0.5 in the thick band), which
        // the temporal refresh can only average down as visible once-per-cycle jumps.
        // Cap the per-step tau at ~0.3 (previous sample's density guides the next step).
        if (last_density > 0.0f) {
            step_dt = min(step_dt, 0.3f / max(last_density * Cloud.Extinction, 1e-4f));
        }
        // In clear sky, quadruple the step (capped 600 m). NOTE: finer skip variants
        // [SKIP-ROULETTE — investigated 2026-08-19, kept as-is] the all-or-nothing charge
        // of a boundary-straddling skip step is NOT the accident it looks like: the
        // saturated weight T_entry*(1-exp(-sigma*dt_big)) -> T_entry approximately equals
        // the whole boundary slab's energy, compensating the triggers that miss. Two
        // "fixes" were tried and both measurably WORSE vs the noskip reference (mode 305,
        // residual 1.01-1.03 flat): (a) resample the hit segment at base step and charge
        // it — thin-tau bin ratio 1.6-2.4 (massive under-delivery: charging only the
        // first base segment drops the slab energy the saturated charge was carrying);
        // (b) rewind without charging (re-march the position at base step next
        // iteration) — statistically equivalent to (a) plus one wasted iteration per
        // re-entry. Plain skip: graze med 1.21 / side 1.03-1.05 (GPU-SunIrr-normalized);
        // the structured residual is documented in REPORT.md and left to the fit.
        step_dt = wasEmpty ? min(step_dt * (Cloud.DebugMode == 305u ? 1.0f : 4.0f), 600.0f) : step_dt;
        float t_next = t_cur + step_dt;
        if (t_cur >= t_far) break;
        t_next = min(t_next, t_far);
        // Integrated length for this sample (clamped at boundaries).
        float seg_dt = t_next - max(t_cur, t_near);

        // FULL-CELL midpoint jitter (HDRP-style): the sample lands at a uniformly-random
        float midJitter = CloudDither(DispatchThreadID, i + 100u, RepSeed);
        float t_mid = max(t_cur, t_near) + seg_dt * midJitter;
        float3 p = ro + rd * t_mid;
        // Main march: distance LOD (real mips — structure-preserving prefilter). A
        float dist_mip = clamp(log2(max(t_mid / 2000.0f, 1.0f)), 0.0f, 1.0f);
        float density = EvaluateCloudDensity(p, dist_mip);
        last_density = density;
        // Update empty-space skip flag for the NEXT iteration: a non-empty sample means we
        wasEmpty = (density <= 0.0f);
        if (density > 0.0f) {
            // (The historical "trapezoid segment density" was dead code: last_density was
            // assigned BEFORE this point, so seg_density collapsed to density. The jittered
            // midpoint sample plus the exact segment weight below is already the unbiased
            // thin-segment estimator — no adjacent-sample averaging.)
            float seg_density = density;
            float sigma = seg_density * Cloud.Extinction;
            // [EXACT SEGMENT WEIGHT, 2026-08-19 — direct-chain root cause] the scatter
            // weight is the exact segment integral of view transmittance,
            //   integral_t T_entry*exp(-sigma*t) dt = T_entry * (1 - exp(-sigma*dt)),
            // NOT the first-order Riemann T_exit * sigma * dt. The Riemann form decays as
            // sigma*dt*exp(-sigma*dt) -> 0 for optically THICK steps while the truth tends
            // to T_entry: empty-space skipping (up to 600 m steps, no tau-cap because
            // last_density == 0) into a dense boundary produced exactly such steps and
            // dropped the sun-lit boundary slab's entire contribution — the direct channel
            // measured PT/march = 2.3 (side/top) to 3.3 (graze), and the fit's split scale
            // s = 2.565 was compensating exactly this. Mode-303 A/B vs 1-bounce PT:
            // s_phys 2.35 -> 1.37 (side_lowsun), 2.15 -> 1.19 (side_highsun),
            // 2.30 -> 1.37 (top_lowsun), 3.35 -> 1.70 (graze_lowsun).
            // NOTE: a 4-substep refinement of thick steps was tried and REVERTED — the
            // binary "full charge on dense hit / skip on empty miss" of the single-sample
            // form is a fair roulette estimator of a boundary-straddling segment
            // (E = (1-f)*T ~ true T*(1-exp(-sigma*(1-f)*dt))), while substepping only the
            // dense-hit branch double-discounts the empty fraction (measured WORSE:
            // graze 1.53 -> 1.83).
            float step_transmittance = exp(-sigma * seg_dt);
            float seg_w = transmittance * (1.0f - step_transmittance);
            transmittance *= step_transmittance;

            // Light-direction self-shadowing: ALWAYS the real light march (the old
            // transmittance>=0.3 deep shortcut replaced the faithful dual-tau with
            // sigma*dist.xx — degenerate (near==far) exactly in the deep cores that
            // need the descriptor, and its max(beer, 0.04) floor over-lit them).
            // Budget: 6 steps is ~0.4-0.9 ms on the cloud-filling view, well within
            // the 6 ms cloud budget.
            float light_beer;
            float2 dual_tau;
            if (Cloud.DebugMode == 14) {
                light_beer = SampleLightTransmittanceGT(p, Cloud.SunDirection, 1.0f, dual_tau);
            } else if (Cloud.LightSteps > 0u) {
                light_beer = SampleLightTransmittance(p, Cloud.SunDirection, 1.0f, DispatchThreadID, dual_tau);
            } else {
                float light_dist = (Cloud.HeightCeil - p.y) / max(Cloud.SunDirection.y, 1e-4f);
                light_beer = exp(-sigma * light_dist);
                dual_tau = sigma * light_dist.xx;
            }
            // Preintegrated sun energy (B1): ONE 3D LUT tap covers the single-scatter
            // AND multi-scatter energy. Axes: (cos_theta, sun-veil tau, segment density).
            float lut_u = saturate(cos_theta * 0.5f + 0.5f);
            // TAU DITHER (2026-08-18 banding fix): the fitted response's tau-axis wiggle
            // (a real feature of the 6-bump fit, see tmp/eval_cloud/ROADMAP.md) paints
            // coherent iso-tau shells onto cloud bodies ("分层"). A per-pixel per-frame
            // jitter of the LUT tau coordinate decorrelates the wiggle into noise that
            // the temporal accumulation averages away. +-1 texel keeps the mean response
            // almost intact while fully breaking shell coherence.
            float lut_tau_jitter = (CloudDither(DispatchThreadID, 977u, RepSeed) - 0.5f)
                                 * (2.0f / float(kCloudLightLUTResT));
            float3 lut_uvw = float3(lut_u, saturate(dual_tau.y / kCloudLightLUTTauMax + lut_tau_jitter),
                                    saturate(seg_density / kCloudLightLUTDensMax));
            float3 e_sun = CloudLightingLUT.SampleLevel(LinearEdgeSampler, lut_uvw, 0).rgb;
            // [MARCH-TIME ANALYTIC DIRECT] the fitted/split direct term is added here, NOT
            // through the LUT: exact in cos (no texel-63 peak clamp) and tau (no texel
            // grid/clamp, no dither). Probe batches (DebugMode 100..163) measure the pure
            // bump-basis response and must NOT see it; the 300/302/303 direct-basis modes
            // bake a zero LUT and add the same term with s = 1 to measure the deployed
            // direct chain exactly. Mode 301 (no-exp pair) stays LUT-only by construction.
            // fit11: production applies the fitted view-tau correction kDirectTauCorr.
            // [PIXEL-LEVEL APPLICATION, 2026-08-19] the correction was MEASURED per-pixel
            // against the pixel's TOTAL view tau (noskip/direct7 binned by -ln(T_final));
            // a per-segment multiplier at tau_mid cannot express that law: deep columns
            // draw their direct from the boundary slab (tau_mid ~ 0.3 -> x1.4 boost where
            // 1.0 was measured -> mode-306 A/B overshoot 1.10-1.18 on side views) while
            // thin columns mix knots downward (0.82-0.91, under). The direct term is
            // therefore accumulated UNCORRECTED into direct_radiance and multiplied by
            // c(-ln T_final) once, after the march — deployment-faithful to the fit by
            // construction. Debug direct-basis modes keep the FLAT 1.0 response so the
            // fit's direct7 predictor stays the raw chain.
            float3 e_direct = 0.0f.xxx;
            if (!((Cloud.DebugMode >= 100u && Cloud.DebugMode < 164u) || Cloud.DebugMode == 301u)) {
                e_direct = HenyeyGreenstein(cos_theta, Cloud.PhaseG).xxx * exp(-dual_tau.y);
            }
            // [WRENNINGE 2ND-ORDER EXPERIMENT] analytic multi-scatter octave on top of the
            // fitted LUT: a second-order scatter effectively sees ~half the optical depth
            // with an isotropized phase (Wrenninge, Production Volume Rendering; the UE /
            // HZD multi-scatter approximation). Lifts deep cores / dark sides that the
            // descriptor LUT under-delivers (deployed sun ratio 0.55 at low-sun side
            // views). HIJACKED dead UB fields (all default 0 = off; shader-only experiment,
            // no rebuild): ConeMipScale = octave weight, Powder = tau falloff a in
            // exp(-tau * a). The g attenuation is fixed at the canonical 0.5.
            if (Cloud.ConeMipScale > 0.0f) {
                float phase2 = HenyeyGreenstein(cos_theta, Cloud.PhaseG * 0.5f);
                e_sun += Cloud.ConeMipScale * phase2 * exp(-dual_tau.y * Cloud.Powder);
            }
            // FITCAMPAIGN diagnostics
            float sw = seg_w;
            sun_w += sw;
            sun_wtau += sw * dual_tau.y;
            sun_wnear += sw * dual_tau.x;
            sun_wd += sw * seg_density;
            sun_wT += sw * transmittance;
            // Thin-selective silver excess over the baked single lobe, kept OUTSIDE the LUT:
            float thin = 1.0f - saturate(density * 2.5f);
            float silver_excess = max(0.7f * silver_base * (1.0f + 2.0f * thin) - phase_fwd, 0.0f)
                                * thin * light_beer * 0.0f; // FITCAMPAIGN: zeroed for clean sun-term fits
            // Sun scatter: the 3D LUT is fitted PER CHANNEL — chroma is inside the table
            // (a separate hand tint fought the fitted chroma and caused a green cast).
            float3 sun_scatter = Cloud.SunIrradiance * (e_sun + silver_excess)
                               * Cloud.LightIntensity;
            direct_radiance += seg_w * Cloud.SunIrradiance * e_direct * Cloud.LightIntensity;
            // Sky-dome ambient: scales with UPWARD visibility (light_beer proxies the
            // up optical depth at high sun) — sky light lives on TOPS, not in shadows
            // (the old (1 - light_beer) shape was inverted vs the reference decomposition:
            // PT lit-view cores are 61% sky-ambient).
            // Occlusion shape (AmbientFlags bit1): the legacy full sun-march transmittance
            // collapses at low sun elevations (long grazing light path reads as thick
            // occlusion even though the sky above is open); the veil variant uses the
            // first-half optical depth — a direction-robust local-occlusion proxy.
            // Occlusion shape (AmbientFlags bit1 = r.cloud.march.ambient_shape): 0 = the legacy
            // sun-march Beer term; 1 = the DIFFUSION form exp(-C*sqrt(tau)) — the sky light
            // entering thick cores decays diffusively (multi-scatter fill), far slower than
            // the single-scatter Beer term. Measured symptom of the mismatch: per-view
            // ambient scale spread 2.2x (light_beer cannot fit tops and undersides at once).
            // The earlier veil variant exp(-tau_near) performed worse and was replaced.
            float ambient_occlusion = ((Cloud.AmbientFlags & 2u) != 0u)
                ? exp(-0.85f * sqrt(max(dual_tau.y, 0.0f) + 0.15f))
                : light_beer;
            // fit11: fitted SUN-VEIL-tau response law on the ambient (per sun-elevation
            // row); the item-3 over-delivery lives on the sun-veil axis (the occlusion
            // term eats dual_tau.y), so the correction key is dual_tau.y as well.
            // Identity default reproduces the pre-fit11 chain exactly.
            float3 sky_ambient = sky_ambient_radiance * Cloud.Ambient * phase_iso * 4.0f * ambient_occlusion
                               * EvalAmbientTauCorr(dual_tau.y, Cloud.SunDirection.y);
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

    // [fit11 PIXEL-LEVEL DIRECT APPLICATION] the accumulated analytic direct is scaled
    // ONCE by c(-ln T_final) — the same per-pixel law the correction was measured and
    // fitted against (per-segment application provably misfires, see the march-loop
    // note). Debug direct-basis modes (300/302/303/305) keep flat 1.0 so their response
    // stays the raw chain; 306 takes the fitted table (= production).
    if (!((Cloud.DebugMode >= 100u && Cloud.DebugMode < 164u) || Cloud.DebugMode == 301u)) {
        bool flat_direct = (Cloud.DebugMode == 300u || Cloud.DebugMode == 302u || Cloud.DebugMode == 303u || Cloud.DebugMode == 305u);
        float3 corr = flat_direct ? 1.0f.xxx
                    : EvalTauCorr6(kDirectTauCorr, -log(max(transmittance, 1e-6f)));
        radiance += direct_radiance * corr;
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
                float2 dummy_tau;
                float lb = SampleLightTransmittance(sp, Cloud.SunDirection, 1.0f, DispatchThreadID, dummy_tau);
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
                float3(saturate(ct * 0.5f + 0.5f), saturate(tau_out / kCloudLightLUTTauMax), 0.5f), 0).r;
            out_rgb = float3(saturate(tau_out / kCloudLightLUTTauMax), h_out, saturate(e * 8.0f));
        } else out_rgb = 0.0f.xxx;
    } else if (Cloud.DebugMode == 6) {
        // [diagnostic] raw CloudLightingLUT visualization: x = cos axis, y = tau axis,
        // density slice at the middle. Direct read for bake verification.
        float u = float(DispatchThreadID.x) / max(float(C.FilmDimensions.x - 1.0f), 1.0f);
        float v = float(DispatchThreadID.y) / max(float(C.FilmDimensions.y - 1.0f), 1.0f);
        float e = CloudLightingLUT.SampleLevel(LinearEdgeSampler, float3(u, v, 0.5f), 0).r;
        out_rgb = float(saturate(e * 8.0f)).xxx;
    } else if (Cloud.DebugMode == 14) {
        // [LIGHT-MARCH GT] same encoding as mode 11 (R = scatter-weighted tau / 12), but
        // the tau comes from SampleLightTransmittanceGT (mip 0, 8000 m coverage).
        float sw = max(sun_w, 1e-6f);
        out_rgb = float3(saturate(sun_wtau / sw / 12.0f), saturate(sun_w / 20.0f), transmittance);
    } else if (Cloud.DebugMode == 11) {
        // [FITCAMPAIGN] per-pixel scatter-weighted light tau (R = tau_bar/12) and total
        // scatter weight (G = sum(T*sigma*dt)/20); B = transmittance. Offline LUT fitting
        // associates the per-pixel reference/march sun-energy ratio with (cos, tau_bar).
        float sw = max(sun_w, 1e-6f);
        out_rgb = float3(saturate(sun_wtau / sw / 12.0f), saturate(sun_w / 20.0f), transmittance);
    } else if (Cloud.DebugMode == 12) {
        // [FITCAMPAIGN-3D gate] candidate 3rd-axis descriptors, scatter-weighted:
        // R = tau_far/12 (the sun veil above the sample), G = local density/2,
        // B = sun_w/20. (tau_near was dropped: the aux-field band is ~+-300 m thin,
        // so near==far everywhere — degenerate on this medium.)
        float sw = max(sun_w, 1e-6f);
        out_rgb = float3(saturate(sun_wtau / sw / 12.0f), saturate(sun_wd / sw / 2.0f),
                         saturate(sun_w / 20.0f));
    } else if (Cloud.DebugMode == 13) {
        // [FITCAMPAIGN-3D gate] R = tau_far/12, G = view transmittance AT the sample
        // (how deep the sample sits from the VIEWER side), B = sun_w/20.
        float sw = max(sun_w, 1e-6f);
        out_rgb = float3(saturate(sun_wtau / sw / 12.0f), saturate(sun_wT / sw),
                         saturate(sun_w / 20.0f));
    } else if (Cloud.DebugMode == 15) {
        // [FITCAMPAIGN-4D gate] R = scattering cosine cos_theta (biased to [0,1]),
        // G = view transmittance AT the sample (same as mode 13), B = sun_w/20.
        // cos is dumped (not rebuilt offline from camera geometry) so the gate analysis
        // shares the march's exact angle convention.
        float sw = max(sun_w, 1e-6f);
        out_rgb = float3(saturate(cos_theta * 0.5f + 0.5f), saturate(sun_wT / sw),
                         saturate(sun_w / 20.0f));
    } else if (Cloud.DebugMode == 4) {
        // Y-profile diagnostic: each pixel column samples the RAW composed density along a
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

    // [T-CHANNEL BIAS CORRECTION] production only; diagnostics keep the raw T (see the
    // kTransTauCorr comment). After all raw-transmittance consumers (direct pixel-level
    // correction above keys on the raw tau by measurement convention).
    if (Cloud.DebugMode == 0u) {
        transmittance = exp(-EvalTauCorr1(kTransTauCorr, -log(max(transmittance, 1e-6f))));
    }

    // Debug mode 6 maps the whole screen to LUT texels; force alpha=0 (cloud present) so
    // composition displays the channel everywhere instead of gating it by march transmittance.
    float out_alpha = (Cloud.DebugMode == 6) ? 0.0f : transmittance;
    acc_out += float4(out_rgb, out_alpha);
    // Cloud depth for temporal reprojection + bilateral upscale. Store the RADIANCE-
    float out_depth = (centroid_w > 1e-6f) ? (centroid_t / centroid_w) : march_end_t;
    float rep_depth = (transmittance >= 0.999f) ? 1e9f : out_depth;
    if (rep_depth < 1e8f) { acc_depth += rep_depth; acc_depth_w += 1.0f; }
    } // rep loop (probe internal averaging)
    CloudOutput[DispatchThreadID] = acc_out / float(reps);
    CloudDepthOutput[DispatchThreadID] = (acc_depth_w > 0.0f) ? acc_depth / acc_depth_w : 1e9f;
}
