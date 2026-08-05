#include "resources/CommonSamplerResources.hlsl"
#include "shared/SharedView.hlsl"
#include "headers/Camera.hlsl"
#include "headers/Transform.hlsl"
#include "headers/Math.hlsl"

struct VS_Output {
    float4 Position : SV_POSITION;
};

VS_Output VS_Main (
    uint VertexIndex : SV_VERTEXID
) {
    VS_Output Out;
    Out.Position = float4(
        VertexIndex == 1 ? 3.0 : -1.0,
        VertexIndex == 2 ? 3.0 : -1.0,
        0,
        1
    );
    return Out;
}

TextureCube<float4> SkyTexture;

struct AtmosphereParameters {
    float3 RayleighScattering;
    float  RayleighHeight;
    float3 MieScattering;
    float  MieHeight;
    float  MieAbsorption;
    float  MiePhaseG;
    float2 OzoneHeightRange;
    float3 OzoneAbsorption;
    float  PlanetRadius;
    float3 SolarIrradiance;
    float  AtmosphereRadius;
    float3 SunDirection;
    uint   SkyCubeResolution;
    uint   UseTransmittanceLUT;
    float3 Padding; // keep 16-byte alignment (cbuffer size rounds to 112)
};
ConstantBuffer<AtmosphereParameters> Atmosphere;

float4 PS_Main (
    float4 Position : SV_POSITION
) : SV_TARGET {
    float2 UV  = Position.xy / View.Camera.FilmDimensions;
    float2 NDC = UVToNDC2(UV);
    float3 Direction = NDC2ToCameraDirectionUnnormalized(View.Camera, NDC); // into-scene (CameraForward)
    // Query the cubemap with the toward-camera direction (-Direction). This matches the renderer's
    // envmap convention: EvaluateEnvironmentMap takes the radiance-propagation / toward-camera dir.

    float3 Radiance = SkyTexture.SampleLevel(LinearWrapSampler, -Direction, 0).rgb;
    float3 SunDirection = normalize(Atmosphere.SunDirection);
    float CosSun = dot(-Direction, SunDirection);
    float SunAngularRadius = 0.004675f;
    if (CosSun > cos(SunAngularRadius)) {
        // TODO better approax
        Radiance += Atmosphere.SolarIrradiance * 20.0f;
    }

    return float4(Radiance, 1.f);
}

RWTexture2DArray<float4> DynamicSkyOutput;

// Precomputed transmittance LUT (baked by BakeTransmittanceLUT, 256x64 R16G16B16A16_FLOAT).
// RGB = optical depth per channel from a point to the atmosphere top along the ray direction
// (i.e. -ln(transmittance)); A = normalized height (sqrt mapped, for debugging). Sampling side:
// GetAtmosphereRadiance. Storing optical depth instead of transmittance keeps 16-bit precision:
// -ln(T) is well conditioned near the ground where T ~ 1, and linear interpolation in optical
// depth space does not amplify relative error (exp(OD1 - OD2) for two-point transmittance).
Texture2D<float4> TransmittanceLUT;
RWTexture2D<float4> TransmittanceLUTOutput;

static const float kPI = 3.14159265f;

float3 GetCubemapDirection(uint Face, float2 uv) {
    float2 p = uv * 2.0f - 1.0f;
    switch (Face) {
        case 0: return normalize(float3(1.0f, -p.y, -p.x));
        case 1: return normalize(float3(-1.0f, -p.y, p.x));
        case 2: return normalize(float3(p.x, 1.0f, p.y));
        case 3: return normalize(float3(p.x, -1.0f, -p.y));
        case 4: return normalize(float3(p.x, -p.y, 1.0f));
        case 5: return normalize(float3(-p.x, -p.y, -1.0f));
    }
    return float3(0.0f, 1.0f, 0.0f);
}

float RayleighPhase(float CosTheta) {
    return 3.0f / (16.0f * kPI) * (1.0f + CosTheta * CosTheta);
}

float HenyeyGreenstein(float CosTheta, float g) {
    float g2 = g * g;
    return (1.0f - g2) / pow(1.0f + g2 - 2.0f * g * CosTheta, 1.5f);
}

// Ozone absorption density (tent between OzoneHeightRange, in meters).
float3 GetOzoneExtinction(float h) {
    float lo = Atmosphere.OzoneHeightRange.x;
    float hi = Atmosphere.OzoneHeightRange.y;
    if (h <= lo || h >= hi) return 0.f.xxx;
    float mid = 0.5f * (lo + hi);
    float density = (h < mid) ? ((h - lo) / (mid - lo)) : ((hi - h) / (hi - mid));
    return Atmosphere.OzoneAbsorption * density;
}

float3 GetRayleighExt (float h) {
    return Atmosphere.RayleighScattering * exp(-h / Atmosphere.RayleighHeight);
}

float3 GetMieExt (float h) {
    return Atmosphere.MieScattering * exp(-h / Atmosphere.MieHeight);
}

// Per-channel extinction coefficient at altitude h (Rayleigh scattering + Mie scattering +
// Mie absorption + ozone absorption). Shared by the transmittance LUT bake and the in-shader
// sky integration so both always use identical atmosphere physics.
float3 GetExtinction(float h) {
    float3 RayleighExt = GetRayleighExt(h);
    float3 MieExt = GetMieExt(h);
    float3 MieAbsorption = Atmosphere.MieAbsorption * exp(-h / Atmosphere.MieHeight);
    return RayleighExt + MieExt + MieAbsorption + GetOzoneExtinction(h);
}

// Sky radiance for a given BSDF view direction.
// CONVENTION (must match the rest of the renderer's envmap, see EnvironmentLightResource.hlsl):
//   `ViewDirection` is the direction TOWARD the camera/eye (the BSDF ViewDirection) - the same
//   argument other shaders pass to EvaluateEnvironmentMap. The eye ray itself travels INTO the
//   scene along `RayDir = -ViewDirection` (what CameraForward means elsewhere). So the cubemap
//   texel for a spatial direction `Dir` stores the radiance seen looking along `-Dir`, i.e.
//   exactly what EvaluateEnvironmentMap(Dir) returns.
float3 GetAtmosphereRadiance(float3 ViewDirection, float3 SunDirection) {
    // Eye ray travels into the scene, away from the camera.
    float3 RayDir = -ViewDirection;
    float3 Origin = float3(0.0f, Atmosphere.PlanetRadius, 0.0f);
    float OriginDotRayDir = dot(Origin, RayDir);
    float AtomDiscriminant = OriginDotRayDir * OriginDotRayDir
        + Atmosphere.AtmosphereRadius * Atmosphere.AtmosphereRadius
        - Atmosphere.PlanetRadius * Atmosphere.PlanetRadius;
    if (AtomDiscriminant < 0.0f) return 0.0f;
    float T_Atmosphere = -OriginDotRayDir + sqrt(AtomDiscriminant);

    // The ray starts exactly on the planet surface (t = 0). View directions pointing
    // downward hit the planet immediately: the ground occludes the entire sky, so the
    // atmosphere contributes nothing. (Clamping to the far planet intersection instead
    // marches through the planet interior, where exp(-h/H) overflows to +Inf and the
    // 0 * Inf accumulation yields NaN in the sky cubemap.)
    float t_planet = -2.0f * dot(Origin, RayDir);
    if (t_planet > 0.0f) return 0.0f;

    float3 radiance = 0.0f;
    float3 ViewOpticalDepth = 0.0f;
    const int kViewSteps = 24;  // raised from 6: coarse sampling made the horizon band aliased/hard-edged
    float dt = T_Atmosphere / float(kViewSteps);

    for (int i = 0; i < kViewSteps; i++) {
        float t = (float(i) + 0.5f) * dt;
        // March ALONG the eye ray (into the scene, away from the camera).
        float3 p = Origin + RayDir * t;
        float h = length(p) - Atmosphere.PlanetRadius;

        float3 Extinction = GetExtinction(h);

        ViewOpticalDepth += Extinction * dt;

        float p_dot_sun = dot(p, SunDirection);
        float SunDiscriminant = p_dot_sun * p_dot_sun
            + Atmosphere.AtmosphereRadius * Atmosphere.AtmosphereRadius
            - dot(p, p);
        float t_sun = -p_dot_sun + sqrt(SunDiscriminant);

        // Planet shadow: if the sun sits below the local horizon at sample point p, the planet
        // blocks direct sunlight, so this point contributes no in-scattered sunlight. Previously
        // the sun march walked *through* the planet (huge, numerically unstable extinction). Guard it.
        float b = p_dot_sun;
        float c = dot(p, p) - Atmosphere.PlanetRadius * Atmosphere.PlanetRadius;
        bool sun_occluded = (b < 0.0f) && (b * b >= c);

        float3 sun_optical_depth = 0.0f;
        const int kSunSteps = 12;
        if (!sun_occluded) {
            if (Atmosphere.UseTransmittanceLUT != 0) {
                // Precomputed transmittance LUT: optical depth from this point to the atmosphere
                // top along the sun direction. Interpolation happens in optical-depth space,
                // which keeps 16-bit precision near the ground (where transmittance ~ 1). The
                // LUT covers mu in [-1, 1] with the same planet-occlusion rule as above, so a
                // non-occluded ray (even slightly below the local horizon) reads a valid
                // far-side-exit optical depth.
                float h_frac = saturate(sqrt(h / (Atmosphere.AtmosphereRadius - Atmosphere.PlanetRadius)));
                float mu_sun = p_dot_sun / length(p);
                float mu_prime = sign(mu_sun) * sqrt(abs(mu_sun)); // invert the bake's sqrt mapping
                float2 lut_uv = float2(h_frac, (mu_prime + 1.0f) * 0.5f);
                sun_optical_depth = TransmittanceLUT.SampleLevel(LinearEdgeSampler, lut_uv, 0).rgb;
            } else {
                float ds = t_sun / float(kSunSteps);
                for (int j = 0; j < kSunSteps; j++) {
                    float s = (float(j) + 0.5f) * ds;
                    float3 ps = p + SunDirection * s;
                    float hs = length(ps) - Atmosphere.PlanetRadius;
                    sun_optical_depth += GetExtinction(hs) * ds;
                }
            }
        } else {
            sun_optical_depth = 1e30f; // -> transmittance 0 -> no in-scatter from this point
        }

        float3 transmittance = exp(-(ViewOpticalDepth + sun_optical_depth));
        float CosTheta = dot(RayDir, SunDirection);
        float phase_r = RayleighPhase(CosTheta);
        float phase_m = HenyeyGreenstein(CosTheta, Atmosphere.MiePhaseG);

        float3 RayleighExt = GetRayleighExt(h);
        float3 MieExt = GetMieExt(h);
        // Single scattering: in-scattered sunlight = transmittance * scattering * phase * dt
        radiance += transmittance * (RayleighExt * phase_r + MieExt * phase_m) * dt;
    }

    radiance *= Atmosphere.SolarIrradiance;

//   High frequency sunlight is accounted for by DirectionalLight, so we don't need to add it here.
//     float cos_sun = dot(RayDir, SunDirection);
//     float sun_angular_radius = 0.004675f;
//     if (cos_sun > cos(sun_angular_radius)) {
//         radiance += Atmosphere.SolarIrradiance * 20.0f;
//     }

    return radiance;
}

[numthreads(8, 8, 1)]
void DynamicSkyIntegrate(uint3 DispatchThreadID : SV_DispatchThreadID) {
    if (DispatchThreadID.x >= Atmosphere.SkyCubeResolution
    || DispatchThreadID.y >= Atmosphere.SkyCubeResolution
    || DispatchThreadID.z >= 6) return;

    float2 uv = (float2(DispatchThreadID.xy) + 0.5f) / float2(Atmosphere.SkyCubeResolution.xx);
    float3 Dir = GetCubemapDirection(DispatchThreadID.z, uv);
    float3 SunDirection = normalize(Atmosphere.SunDirection);

    // The dynamic sky cubemap follows the renderer's envmap convention (see
    // EnvironmentLightResource.hlsl): a texel for spatial direction `Dir` stores the radiance seen
    // looking along `-Dir`, which is exactly what EvaluateEnvironmentMap(Dir) returns. So we pass
    // `Dir` as the toward-camera `ViewDirection`; GetAtmosphereRadiance flips it internally to the
    // into-scene ray direction. PS_Main then queries with -Direction (also toward-camera), so it
    // stays consistent with every other envmap consumer.
    float3 radiance = GetAtmosphereRadiance(Dir, SunDirection);
    DynamicSkyOutput[DispatchThreadID] = float4(radiance, 1.0f);
}

// --- Transmittance LUT bake ---
// Axis mapping (must match the sampling side in GetAtmosphereRadiance):
//   u = h_frac = sqrt(h / (AtmosphereRadius - PlanetRadius))   (sqrt: more texels near ground)
//   v = (mu' + 1) / 2, mu' = sign(mu) * sqrt(|mu|), mu = cos(view zenith) in [-1, 1]
// The sqrt mapping on mu concentrates texels near the horizon, where the optical depth
// varies ~ 1/mu and a linear mu grid would interpolate badly (measured ~20% error at
// mu = 0.03 with a uniform grid).
static const float kTransmittanceLUTWidth  = 256.0f;
static const float kTransmittanceLUTHeight = 64.0f;
static const float kMaxOpticalDepth = 65504.0f; // R16F max; exp(-x) = 0

[numthreads(8, 8, 1)]
void BakeTransmittanceLUT(uint3 DispatchThreadID : SV_DispatchThreadID) {
    if (DispatchThreadID.x >= kTransmittanceLUTWidth
    || DispatchThreadID.y >= kTransmittanceLUTHeight) return;

    float u = (float(DispatchThreadID.x) + 0.5f) / kTransmittanceLUTWidth;
    float v = (float(DispatchThreadID.y) + 0.5f) / kTransmittanceLUTHeight;
    float h = u * u * (Atmosphere.AtmosphereRadius - Atmosphere.PlanetRadius);
    float mu_prime = v * 2.0f - 1.0f;      // sqrt-mapped mu (denser texels near the horizon)
    float mu = mu_prime * abs(mu_prime);   // mu = cos(view zenith)

    // Ray from the point along direction (sin_theta, mu) in the XY plane. The atmosphere is
    // spherically symmetric, so any plane through the planet center is equivalent.
    float sin_theta = sqrt(max(1.0f - mu * mu, 0.0f));
    float3 p = float3(0.0f, Atmosphere.PlanetRadius + h, 0.0f);
    float3 dir = float3(sin_theta, mu, 0.0f);

    float b = dot(p, dir);
    float c = dot(p, p) - Atmosphere.PlanetRadius * Atmosphere.PlanetRadius;

    float3 optical_depth = 0.0f;
    if ((b < 0.0f) && (b * b >= c)) {
        // The ray hits the planet before leaving the atmosphere: transmittance is 0.
        // (Matches the sun_occluded rule in GetAtmosphereRadiance.)
        optical_depth = kMaxOpticalDepth.xxx;
    } else {
        // Distance to the atmosphere exit: the top for upward rays, the far-side top for
        // downward rays that miss the planet. Heights along the march are always >= 0, so
        // exp(-h/H) can never overflow (see the horizon NaN fix history).
        float t_exit = -b + sqrt(b * b + Atmosphere.AtmosphereRadius * Atmosphere.AtmosphereRadius - dot(p, p));
        const int kSteps = 32;
        float dt = t_exit / float(kSteps);
        for (int i = 0; i < kSteps; i++) {
            float t = (float(i) + 0.5f) * dt;
            float3 ps = p + dir * t;
            float hs = length(ps) - Atmosphere.PlanetRadius;
            optical_depth += GetExtinction(hs) * dt;
        }
    }

    TransmittanceLUTOutput[DispatchThreadID.xy] = float4(optical_depth, u * u);
}

TextureCube<float4> DynamicSkyInput;
RWTexture2DArray<float4> DynamicSkyBlurredOutput;

static const float kBlurWeights[3] = { 0.227027f, 0.316216f, 0.070270f };

[numthreads(8, 8, 1)]
void DynamicSkyBlur(uint3 DispatchThreadID : SV_DispatchThreadID) {
    if (DispatchThreadID.x >= Atmosphere.SkyCubeResolution || DispatchThreadID.y >= Atmosphere.SkyCubeResolution || DispatchThreadID.z >= 6) return;

    uint Face = DispatchThreadID.z;
    float3 Result        = 0.0f;
    float  WeightSum     = 0.0f;
    float  AngularRadius_Deg = 0.1f;
    float  OffsetBasisLength = tan(DegreeToRadians(AngularRadius_Deg));
    float3 Tangent, Bitangent;
    float2 CubemapUV = (float2(DispatchThreadID.xy) + 0.5f) / float2(Atmosphere.SkyCubeResolution.xx);
    float3 Direction = GetCubemapDirection(Face, CubemapUV);
    GetOrthoVectors(Direction, Tangent, Bitangent);
    for (int y = -2; y <= 2; y++) {
        for (int x = -2; x <= 2; x++) {
            float3 SampledDirection = normalize(Direction + Tangent * (x * OffsetBasisLength) + Bitangent * (y * OffsetBasisLength)); 
            float Weight = kBlurWeights[abs(x)] * kBlurWeights[abs(y)];
            float3 Sampled = DynamicSkyInput.SampleLevel(LinearWrapSampler, SampledDirection, 0).xyz;

            Result += Sampled * Weight;

            WeightSum += Weight;
        }
    }

    DynamicSkyBlurredOutput[DispatchThreadID] = float4(Result / max(WeightSum, 1e-6f), 1.0f);
}
