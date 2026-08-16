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
static const float kFitCosW = 0.25f;      // 2.0 / 8
static const float kFitTauW = 1.33333f;   // 8.0 / 6
static const float kFitDensW = 0.4f;      // 1.6 / 4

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
    // [FITCAMPAIGN-3D basis probe] DebugMode in [100, 292): ONE smooth basis bump of the
    // 8x6x4 (cos x tau x dens) grid as the whole LUT (k = kr*24 + kt*4 + kd). The march
    // response to each basis is linear in the LUT, so 192 probe renders + offline NNLS
    // recover the per-sample-exact 3D LUT against the path-traced reference.
    if (Cloud.DebugMode >= 100 && Cloud.DebugMode < 292) {
        int probe = Cloud.DebugMode - 100;
        int kr = probe / 24, kt = (probe / 4) % 6, kd = probe % 4;
        float bc = FitBump(cos_t, -1.0f + (float(kr) + 0.5f) * kFitCosW, kFitCosW);
        float bt = FitBump(tau, (float(kt) + 0.5f) * kFitTauW, kFitTauW);
        float bd = FitBump(dens, (float(kd) + 0.5f) * kFitDensW, kFitDensW);
        CloudLightingLUTOutput[tid] = float4(bc * bt * bd, 0.0f, 0.0f, 1.0f);
        return;
    }
    // [FITCAMPAIGN-3D result] fitted coefficients on the 8x6x4 grid (per-channel RGB),
    // solved offline by non-negative least squares over 192 probe-basis march responses
    // against the 512spp path-traced reference (4-view dataset). Evaluated as the SAME
    // raised-cosine bump product the probes used, so the render equals the linear
    // combination of probe responses EXACTLY (do not replace with a trilinear table).
    static const float3 kFitted3D[8][6][4] = {
        // cos cell 0 (-0.875)
        { float3(0.37734, 0.37734, 0.37734), float3(0.37734, 0.37734, 0.37734), float3(0.37734, 0.37734, 0.37734), float3(0.37734, 0.37734, 0.37734) },
        { float3(0.19415, 0.19415, 0.19415), float3(0.19415, 0.19415, 0.19415), float3(0.19415, 0.19415, 0.19415), float3(0.19415, 0.19415, 0.19415) },
        { float3(0.13251, 0.13251, 0.13251), float3(0.13251, 0.13251, 0.13251), float3(0.13251, 0.13251, 0.13251), float3(0.13251, 0.13251, 0.13251) },
        { float3(0.05468, 0.05468, 0.05468), float3(0.05468, 0.05468, 0.05468), float3(0.05468, 0.05468, 0.05468), float3(0.05468, 0.05468, 0.05468) },
        { float3(0.01219, 0.01219, 0.01219), float3(0.01219, 0.01219, 0.01219), float3(0.01219, 0.01219, 0.01219), float3(0.01219, 0.01219, 0.01219) },
        { float3(0.00181, 0.00181, 0.00181), float3(0.00181, 0.00181, 0.00181), float3(0.00181, 0.00181, 0.00181), float3(0.00181, 0.00181, 0.00181) },
        // cos cell 1 (-0.625)
        { float3(0.35690, 0.35690, 0.35690), float3(0.35690, 0.35690, 0.35690), float3(0.35690, 0.35690, 0.35690), float3(0.35690, 0.35690, 0.35690) },
        { float3(0.08978, 0.08978, 0.08978), float3(0.08978, 0.08978, 0.08978), float3(0.08978, 0.08978, 0.08978), float3(0.08978, 0.08978, 0.08978) },
        { float3(0.17897, 0.17897, 0.17897), float3(0.17897, 0.17897, 0.17897), float3(0.17897, 0.17897, 0.17897), float3(0.17897, 0.17897, 0.17897) },
        { float3(0.06664, 0.06664, 0.06664), float3(0.06664, 0.06664, 0.06664), float3(0.06664, 0.06664, 0.06664), float3(0.06664, 0.06664, 0.06664) },
        { float3(0.00000, 0.00000, 0.00000), float3(0.00000, 0.00000, 0.00000), float3(0.00000, 0.00000, 0.00000), float3(0.00000, 0.00000, 0.00000) },
        { float3(0.00000, 0.00000, 0.00000), float3(0.00000, 0.00000, 0.00000), float3(0.00000, 0.00000, 0.00000), float3(0.00000, 0.00000, 0.00000) },
        // cos cell 2 (-0.375)
        { float3(0.15045, 0.15045, 0.15045), float3(0.15045, 0.15045, 0.15045), float3(0.15045, 0.15045, 0.15045), float3(0.15045, 0.15045, 0.15045) },
        { float3(0.01016, 0.01016, 0.01016), float3(0.01016, 0.01016, 0.01016), float3(0.01016, 0.01016, 0.01016), float3(0.01016, 0.01016, 0.01016) },
        { float3(0.32723, 0.32723, 0.32723), float3(0.32723, 0.32723, 0.32723), float3(0.32723, 0.32723, 0.32723), float3(0.32723, 0.32723, 0.32723) },
        { float3(0.13106, 0.13106, 0.13106), float3(0.13106, 0.13106, 0.13106), float3(0.13106, 0.13106, 0.13106), float3(0.13106, 0.13106, 0.13106) },
        { float3(0.00000, 0.00000, 0.00000), float3(0.00000, 0.00000, 0.00000), float3(0.00000, 0.00000, 0.00000), float3(0.00000, 0.00000, 0.00000) },
        { float3(0.00000, 0.00000, 0.00000), float3(0.00000, 0.00000, 0.00000), float3(0.00000, 0.00000, 0.00000), float3(0.00000, 0.00000, 0.00000) },
        // cos cell 3 (-0.125)
        { float3(0.18844, 0.18844, 0.18844), float3(0.18844, 0.18844, 0.18844), float3(0.18844, 0.18844, 0.18844), float3(0.18844, 0.18844, 0.18844) },
        { float3(0.01272, 0.01272, 0.01272), float3(0.01272, 0.01272, 0.01272), float3(0.01272, 0.01272, 0.01272), float3(0.01272, 0.01272, 0.01272) },
        { float3(0.27573, 0.27573, 0.27573), float3(0.27573, 0.27573, 0.27573), float3(0.27573, 0.27573, 0.27573), float3(0.27573, 0.27573, 0.27573) },
        { float3(0.11044, 0.11044, 0.11044), float3(0.11044, 0.11044, 0.11044), float3(0.11044, 0.11044, 0.11044), float3(0.11044, 0.11044, 0.11044) },
        { float3(0.00000, 0.00000, 0.00000), float3(0.00000, 0.00000, 0.00000), float3(0.00000, 0.00000, 0.00000), float3(0.00000, 0.00000, 0.00000) },
        { float3(0.00000, 0.00000, 0.00000), float3(0.00000, 0.00000, 0.00000), float3(0.00000, 0.00000, 0.00000), float3(0.00000, 0.00000, 0.00000) },
        // cos cell 4 (+0.125)
        { float3(0.16866, 0.16866, 0.16866), float3(0.16866, 0.16866, 0.16866), float3(0.16866, 0.16866, 0.16866), float3(0.16866, 0.16866, 0.16866) },
        { float3(0.01138, 0.01138, 0.01138), float3(0.01138, 0.01138, 0.01138), float3(0.01138, 0.01138, 0.01138), float3(0.01138, 0.01138, 0.01138) },
        { float3(0.18851, 0.18851, 0.18851), float3(0.18851, 0.18851, 0.18851), float3(0.18851, 0.18851, 0.18851), float3(0.18851, 0.18851, 0.18851) },
        { float3(0.07550, 0.07550, 0.07550), float3(0.07550, 0.07550, 0.07550), float3(0.07550, 0.07550, 0.07550), float3(0.07550, 0.07550, 0.07550) },
        { float3(0.00000, 0.00000, 0.00000), float3(0.00000, 0.00000, 0.00000), float3(0.00000, 0.00000, 0.00000), float3(0.00000, 0.00000, 0.00000) },
        { float3(0.00000, 0.00000, 0.00000), float3(0.00000, 0.00000, 0.00000), float3(0.00000, 0.00000, 0.00000), float3(0.00000, 0.00000, 0.00000) },
        // cos cell 5 (+0.375)
        { float3(0.08167, 0.08167, 0.08167), float3(0.08167, 0.08167, 0.08167), float3(0.08167, 0.08167, 0.08167), float3(0.08167, 0.08167, 0.08167) },
        { float3(0.00551, 0.00551, 0.00551), float3(0.00551, 0.00551, 0.00551), float3(0.00551, 0.00551, 0.00551), float3(0.00551, 0.00551, 0.00551) },
        { float3(0.17331, 0.17331, 0.17331), float3(0.17331, 0.17331, 0.17331), float3(0.17331, 0.17331, 0.17331), float3(0.17331, 0.17331, 0.17331) },
        { float3(0.06941, 0.06941, 0.06941), float3(0.06941, 0.06941, 0.06941), float3(0.06941, 0.06941, 0.06941), float3(0.06941, 0.06941, 0.06941) },
        { float3(0.00000, 0.00000, 0.00000), float3(0.00000, 0.00000, 0.00000), float3(0.00000, 0.00000, 0.00000), float3(0.00000, 0.00000, 0.00000) },
        { float3(0.00000, 0.00000, 0.00000), float3(0.00000, 0.00000, 0.00000), float3(0.00000, 0.00000, 0.00000), float3(0.00000, 0.00000, 0.00000) },
        // cos cell 6 (+0.625)
        { float3(0.14466, 0.14466, 0.14466), float3(0.14466, 0.14466, 0.14466), float3(0.14466, 0.14466, 0.14466), float3(0.14466, 0.14466, 0.14466) },
        { float3(0.03220, 0.03220, 0.03220), float3(0.03220, 0.03220, 0.03220), float3(0.03220, 0.03220, 0.03220), float3(0.03220, 0.03220, 0.03220) },
        { float3(0.09935, 0.09935, 0.09935), float3(0.09935, 0.09935, 0.09935), float3(0.09935, 0.09935, 0.09935), float3(0.09935, 0.09935, 0.09935) },
        { float3(0.03807, 0.03807, 0.03807), float3(0.03807, 0.03807, 0.03807), float3(0.03807, 0.03807, 0.03807), float3(0.03807, 0.03807, 0.03807) },
        { float3(0.00000, 0.00000, 0.00000), float3(0.00000, 0.00000, 0.00000), float3(0.00000, 0.00000, 0.00000), float3(0.00000, 0.00000, 0.00000) },
        { float3(0.00000, 0.00000, 0.00000), float3(0.00000, 0.00000, 0.00000), float3(0.00000, 0.00000, 0.00000), float3(0.00000, 0.00000, 0.00000) },
        // cos cell 7 (+0.875)
        { float3(0.13640, 0.13640, 0.13640), float3(0.13640, 0.13640, 0.13640), float3(0.13640, 0.13640, 0.13640), float3(0.13640, 0.13640, 0.13640) },
        { float3(0.09990, 0.09990, 0.09990), float3(0.09990, 0.09990, 0.09990), float3(0.09990, 0.09990, 0.09990), float3(0.09990, 0.09990, 0.09990) },
        { float3(0.08787, 0.08787, 0.08787), float3(0.08787, 0.08787, 0.08787), float3(0.08787, 0.08787, 0.08787), float3(0.08787, 0.08787, 0.08787) },
        { float3(0.02824, 0.02824, 0.02824), float3(0.02824, 0.02824, 0.02824), float3(0.02824, 0.02824, 0.02824), float3(0.02824, 0.02824, 0.02824) },
        { float3(0.00000, 0.00000, 0.00000), float3(0.00000, 0.00000, 0.00000), float3(0.00000, 0.00000, 0.00000), float3(0.00000, 0.00000, 0.00000) },
        { float3(0.00000, 0.00000, 0.00000), float3(0.00000, 0.00000, 0.00000), float3(0.00000, 0.00000, 0.00000), float3(0.00000, 0.00000, 0.00000) }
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
float CloudDither (uint2 pixel, uint salt, uint frame) {
    uint h = pcgHash(uint3(pixel, salt ^ frame * 0x9E3779B9u));
    float hashOffset = float(h & 0x00FFFFFFu) / float(0x00FFFFFFu); // [0,1)
    float ign = InterleavedGradientNoise(float2(pixel) + 0.5f.xx + hashOffset * 7.3f.xx,
                                         float(frame));
    return frac(ign + hashOffset);
}

// dual_tau.x = optical depth of the FIRST HALF of the light steps (the local veil above
// the sample), dual_tau.y = the full light column — the (near, far) pair discriminates
// locally-lit pockets (small near, large far) from uniformly deep shadow (both large),
// which a single tau cannot (3D LUT descriptor, see BakeCloudLightingLUT3D).
float SampleLightTransmittance (float3 p, float3 sun_dir, float step_density_scale, uint2 march_pixel, out float2 dual_tau) {
    dual_tau = 0.0f.xx;
    uint n = Cloud.LightSteps;
    if (n == 0u) return 1.0f; // caller handles the vertical fallback
    float step = Cloud.LightStepSize;
    float optical_depth = 0.0f;
    // DETERMINISTIC midpoint sampling (HZD/Nubis style — their light march uses fixed sample
    float light_dither = 0.5f;
    uint n_near = max(n / 2u, 1u);
    [loop]
    for (uint i = 0; i < n; i++) {
        float3 sp = p + sun_dir * (step * (float(i) + light_dither));
        // LOD: cone mip at the FULL light step size (the 250 m step maps to mip ~2 with
        float d = EvaluateCloudDensity(sp, ComputeDensityConeMip(step));
        optical_depth += d * step;
        if (i + 1u == n_near) dual_tau.x = optical_depth * Cloud.Extinction * step_density_scale;
    }
    dual_tau.y = optical_depth * Cloud.Extinction * step_density_scale;
    // step_density_scale folds in the per-sample extinction; Cloud.Extinction is per unit
    // density, so optical_depth * Extinction is the dimensionless optical depth.
    return exp(-optical_depth * Cloud.Extinction * step_density_scale);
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

    float3 radiance = 0.0f;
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
    float cos_theta = dot(view_dir, -Cloud.SunDirection);
    // HZD dual-lobe phase (HGModified, Schneider 2015): a forward lobe (anisotropy g) plus a
    float phase_fwd = HenyeyGreenstein(cos_theta, Cloud.PhaseG);
    float silver_base = HenyeyGreenstein(cos_theta, 0.89f);
    // NOTE: the final per-sample phase (march loop) combines these angle terms with a
    float phase_iso = 1.0f / (4.0f * 3.14159265f);
    // Sky-dome ambient: cool diffuse BLUE-SKY light that lifts the shadowed underside from
    // pitch black. Tint fitted per-channel against the 512spp reference's sun-off sky
    // transport (4-view dataset): the old (0.38, 0.56, 0.94) over-saturated the blue.
    float3 sky_ambient_radiance = dot(Cloud.SunIrradiance, 0.333f.xxx) * float3(0.388f, 0.572f, 0.802f);

    // -------------------------------------------------------------------------
    // Distance-dependent step march with transmittance early-out.
    const float TransmittanceCutoff = 0.01f;

    // -------------------------------------------------------------------------
    // VIEW-STABLE ADAPTIVE STEP (industry-standard: HDRP / Frostbite / HZD).
    const float kMinStep   = 30.0f;
    const float kMaxStep   = 64.0f;
    const float kStepGrowth = 0.04f;  // step_dt = kMinStep + t*growth (per-meter), clamped to kMaxStep

    // Per-pixel + per-frame phase offset on the START position (HDRP integrationNoise*stepS).
    float ignPhase = CloudDither(DispatchThreadID, 0u, FrameIdx);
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
        step_dt = wasEmpty ? min(step_dt * 4.0f, 600.0f) : step_dt;
        float t_next = t_cur + step_dt;
        if (t_cur >= t_far) break;
        t_next = min(t_next, t_far);
        // Integrated length for this sample (clamped at boundaries).
        float seg_dt = t_next - max(t_cur, t_near);

        // FULL-CELL midpoint jitter (HDRP-style): the sample lands at a uniformly-random
        float midJitter = CloudDither(DispatchThreadID, i + 100u, FrameIdx);
        float t_mid = max(t_cur, t_near) + seg_dt * midJitter;
        float3 p = ro + rd * t_mid;
        // Main march: distance LOD (real mips — structure-preserving prefilter). A
        float dist_mip = clamp(log2(max(t_mid / 2000.0f, 1.0f)), 0.0f, 3.0f);
        float density = EvaluateCloudDensity(p, dist_mip);
        last_density = density;
        // Update empty-space skip flag for the NEXT iteration: a non-empty sample means we
        wasEmpty = (density <= 0.0f);
        if (density > 0.0f) {
            // Trapezoid segment density (adjacent-sample average): damps the response to
            // the midpoint jitter — the raw sample variance source (esp. the bimodal
            // exit transmittance in the thick band). Zero extra density evals.
            float seg_density = 0.5f * (density + max(last_density, 0.0f));
            float sigma = seg_density * Cloud.Extinction;
            float step_transmittance = exp(-sigma * seg_dt);
            transmittance *= step_transmittance;

            // Light-direction self-shadowing: ALWAYS the real light march (the old
            // transmittance>=0.3 deep shortcut replaced the faithful dual-tau with
            // sigma*dist.xx — degenerate (near==far) exactly in the deep cores that
            // need the descriptor, and its max(beer, 0.04) floor over-lit them).
            // Budget: 6 steps is ~0.4-0.9 ms on the cloud-filling view, well within
            // the 6 ms cloud budget.
            float light_beer;
            float2 dual_tau;
            if (Cloud.LightSteps > 0u) {
                light_beer = SampleLightTransmittance(p, Cloud.SunDirection, 1.0f, DispatchThreadID, dual_tau);
            } else {
                float light_dist = (Cloud.HeightCeil - p.y) / max(Cloud.SunDirection.y, 1e-4f);
                light_beer = exp(-sigma * light_dist);
                dual_tau = sigma * light_dist.xx;
            }
            // Preintegrated sun energy (B1): ONE 3D LUT tap covers the single-scatter
            // AND multi-scatter energy. Axes: (cos_theta, sun-veil tau, segment density).
            float lut_u = saturate(cos_theta * 0.5f + 0.5f);
            float3 lut_uvw = float3(lut_u, saturate(dual_tau.y / kCloudLightLUTTauMax),
                                    saturate(seg_density / kCloudLightLUTDensMax));
            float3 e_sun = CloudLightingLUT.SampleLevel(LinearEdgeSampler, lut_uvw, 0).rgb;
            // FITCAMPAIGN diagnostics
            float sw = transmittance * sigma * seg_dt;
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
            // Sky-dome ambient: scales with UPWARD visibility (light_beer proxies the
            // up optical depth at high sun) — sky light lives on TOPS, not in shadows
            // (the old (1 - light_beer) shape was inverted vs the reference decomposition:
            // PT lit-view cores are 61% sky-ambient).
            float3 sky_ambient = sky_ambient_radiance * Cloud.Ambient * phase_iso * 4.0f * light_beer;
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

    // Debug mode 6 maps the whole screen to LUT texels; force alpha=0 (cloud present) so
    // composition displays the channel everywhere instead of gating it by march transmittance.
    float out_alpha = (Cloud.DebugMode == 6) ? 0.0f : transmittance;
    CloudOutput[DispatchThreadID] = float4(out_rgb, out_alpha);
    // Cloud depth for temporal reprojection + bilateral upscale. Store the RADIANCE-
    float out_depth = (centroid_w > 1e-6f) ? (centroid_t / centroid_w) : march_end_t;
    CloudDepthOutput[DispatchThreadID] = (transmittance >= 0.999f) ? 1e9f : out_depth;
}
