/*
 * Shared atmosphere parameters and finite-segment aerial-perspective baking.
 *
 * The including pass supplies LinearEdgeSampler. TransmittanceLUT stores
 * optical depth to the atmosphere top; MultiScatterSourceLUT supplies the
 * isotropic multiple-scattering source. The finite-segment helper is used by
 * low-resolution LUT bakes; full-resolution shading samples the baked results.
 */
#ifndef MI_ATMOSPHERE_HLSL
#define MI_ATMOSPHERE_HLSL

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
    uint   UseMultiScatterLUT;
    uint   UsePreviousMultiScatterLUT;
    uint   AerialUpdateSliceOffset;
    float3 MoonDirection;
    float  MoonDirectionPadding;
    float3 MoonIrradiance;
    float  MoonIrradiancePadding;
    float3 NightSkyRadiance;
    float  Padding;
};
ConstantBuffer<AtmosphereParameters> Atmosphere;

Texture2D<float4> TransmittanceLUT;
Texture2D<float4> MultiScatterSourceLUT;

static const float kPI = 3.14159265f;
static const float kInv4PI = 1.0f / (4.0f * kPI);

float RayleighPhase(float CosTheta) {
    return 3.0f / (16.0f * kPI) * (1.0f + CosTheta * CosTheta);
}

// Unnormalized Henyey-Greenstein lobe. Callers multiply by kInv4PI.
float HenyeyGreenstein(float CosTheta, float g) {
    float g2 = g * g;
    return (1.0f - g2) / pow(1.0f + g2 - 2.0f * g * CosTheta, 1.5f);
}

float3 GetOzoneExtinction(float h) {
    float lo = Atmosphere.OzoneHeightRange.x;
    float hi = Atmosphere.OzoneHeightRange.y;
    if (h <= lo || h >= hi) return 0.0f.xxx;
    float mid = 0.5f * (lo + hi);
    float density = (h < mid) ? ((h - lo) / (mid - lo)) : ((hi - h) / (hi - mid));
    return Atmosphere.OzoneAbsorption * density;
}

float3 GetRayleighExt(float h) {
    return Atmosphere.RayleighScattering * exp(-h / Atmosphere.RayleighHeight);
}

float3 GetMieExt(float h) {
    return Atmosphere.MieScattering * exp(-h / Atmosphere.MieHeight);
}

float3 GetExtinction(float h) {
    float3 RayleighExt = GetRayleighExt(h);
    float3 MieExt = GetMieExt(h);
    float3 MieAbsorption = Atmosphere.MieAbsorption * exp(-h / Atmosphere.MieHeight);
    return RayleighExt + MieExt + MieAbsorption + GetOzoneExtinction(h);
}

float3 GetScattering(float h) {
    return GetRayleighExt(h) + GetMieExt(h);
}

// Optical depth from an atmosphere sample towards one celestial body.
float3 GetAtmosphereLightOpticalDepth(float3 p, float3 LightDirection) {
    float p_dot_light = dot(p, LightDirection);
    float b = p_dot_light;
    float c = dot(p, p) - Atmosphere.PlanetRadius * Atmosphere.PlanetRadius;
    bool light_occluded = (b < 0.0f) && (b * b >= c);
    if (light_occluded) return 1.0e30f.xxx;

    float h = length(p) - Atmosphere.PlanetRadius;
    if (Atmosphere.UseTransmittanceLUT != 0) {
        float h_frac = saturate(sqrt(max(h, 0.0f) / (Atmosphere.AtmosphereRadius - Atmosphere.PlanetRadius)));
        float mu_light = p_dot_light / length(p);
        float mu_prime = sign(mu_light) * sqrt(abs(mu_light));
        float2 lut_uv = float2(h_frac, (mu_prime + 1.0f) * 0.5f);
        return TransmittanceLUT.SampleLevel(LinearEdgeSampler, lut_uv, 0).rgb;
    }

    float t_light = -p_dot_light + sqrt(max(0.0f,
        p_dot_light * p_dot_light + Atmosphere.AtmosphereRadius * Atmosphere.AtmosphereRadius - dot(p, p)));
    const int kLightSteps = 12;
    float ds = t_light / float(kLightSteps);
    float3 optical_depth = 0.0f;
    for (int j = 0; j < kLightSteps; j++) {
        float s = (float(j) + 0.5f) * ds;
        float3 ps = p + LightDirection * s;
        float hs = length(ps) - Atmosphere.PlanetRadius;
        optical_depth += GetExtinction(hs) * ds;
    }
    return optical_depth;
}

struct AerialPerspectiveSegment {
    float3 InScattering;
    float3 Transmittance;
};

// Integrate one finite air segment from a world-space origin. The march stops
// at the requested endpoint, the planet, or the atmosphere top, whichever is
// nearest. Its transmittance covers exactly the same segment as in-scattering.
AerialPerspectiveSegment EvaluateAerialPerspectiveSegment(
    float3 WorldOrigin, float3 RayDirection, float Distance
) {
    float3 Origin = WorldOrigin + float3(0.0f, Atmosphere.PlanetRadius, 0.0f);
    Origin.y = max(Origin.y, Atmosphere.PlanetRadius);
    float3 RayDir = normalize(RayDirection);

    float b = dot(Origin, RayDir);
    float c = dot(Origin, Origin) - Atmosphere.PlanetRadius * Atmosphere.PlanetRadius;
    bool hits_ground = (b < 0.0f) && (b * b >= c);
    float t_ground = hits_ground ? (-b - sqrt(max(b * b - c, 0.0f))) : 1e30f;
    float t_atmosphere = -b + sqrt(max(
        b * b + Atmosphere.AtmosphereRadius * Atmosphere.AtmosphereRadius - dot(Origin, Origin), 0.0f));
    float t_max = max(min(max(Distance, 0.0f), min(t_ground, t_atmosphere)), 0.0f);

    float3 InScatteringSingle = 0.0f;
    float3 InScatteringSingleMoon = 0.0f;
    float3 InScatteringMulti = 0.0f;
    const bool MoonEnabled = any(Atmosphere.MoonIrradiance > 0.0f.xxx);
    float3 ViewOpticalDepth = 0.0f;
    float3 SunDirection = normalize(Atmosphere.SunDirection);
    const int kSteps = 24;
    float dt = t_max / float(kSteps);
    for (int i = 0; i < kSteps; i++) {
        float t = (float(i) + 0.5f) * dt;
        float3 p = Origin + RayDir * t;
        float h = length(p) - Atmosphere.PlanetRadius;
        float3 Extinction = GetExtinction(h);
        float3 T_view = exp(-(ViewOpticalDepth + Extinction * (0.5f * dt)));

        float3 T_sun = exp(-GetAtmosphereLightOpticalDepth(p, SunDirection));
        float CosThetaSun = dot(RayDir, SunDirection);
        InScatteringSingle += T_view * T_sun * dt * (
            GetRayleighExt(h) * RayleighPhase(CosThetaSun)
            + kInv4PI * GetMieExt(h) * HenyeyGreenstein(CosThetaSun, Atmosphere.MiePhaseG));
        if (MoonEnabled) {
            float3 MoonDirection = normalize(Atmosphere.MoonDirection);
            float3 T_moon = exp(-GetAtmosphereLightOpticalDepth(p, MoonDirection));
            float CosThetaMoon = dot(RayDir, MoonDirection);
            InScatteringSingleMoon += T_view * T_moon * dt * (
                GetRayleighExt(h) * RayleighPhase(CosThetaMoon)
                + kInv4PI * GetMieExt(h) * HenyeyGreenstein(CosThetaMoon, Atmosphere.MiePhaseG));
        }
        if (Atmosphere.UseMultiScatterLUT != 0) {
            float h_frac = saturate(sqrt(max(h, 0.0f) /
                (Atmosphere.AtmosphereRadius - Atmosphere.PlanetRadius)));
            float mu_sun = dot(p, SunDirection) / length(p);
            float mu_sun_prime = sign(mu_sun) * sqrt(abs(mu_sun));
            float v_sun = (mu_sun_prime + 1.0f) * 0.5f;
            float3 A = MultiScatterSourceLUT.SampleLevel(LinearEdgeSampler, float2(h_frac, v_sun), 0).rgb;
            InScatteringMulti += T_view * A * GetScattering(h) * dt;
        }
        ViewOpticalDepth += Extinction * dt;
    }

    AerialPerspectiveSegment Segment;
    Segment.InScattering = InScatteringSingle * Atmosphere.SolarIrradiance
        + InScatteringSingleMoon * Atmosphere.MoonIrradiance + InScatteringMulti;
    Segment.Transmittance = exp(-ViewOpticalDepth);
    return Segment;
}

#endif // MI_ATMOSPHERE_HLSL
