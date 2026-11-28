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
    uint   UseMultiScatterLUT;
    uint   UsePreviousMultiScatterLUT;
    float  Padding; // keep 16-byte alignment (cbuffer size rounds to 112)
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

// --- Multi-scatter LUTs ---
// MultiScatterSourceLUT (2D 64x64: h x mu_sun): A(h, mu_sun) = average over all directions of
// the single-scattered sun radiance at height h - the "equivalent isotropic source" that
// multiple-scattered light is scattered from (after the first scattering, radiance is nearly
// isotropic; the average phase over the sphere is 1/4pi for both normalized phase functions).
Texture2D<float4> MultiScatterSourceLUT;
RWTexture2D<float4> MultiScatterSourceLUTOutput;

// MultiScatterLUT (32^3: h x mu_sun x mu_view): M(h, mu_sun,
// mu_view) = multi-scattered (>= 2nd order) radiance seen from height h along mu_view with
// the sun at mu_sun:  M = integral along the view ray of T_view(s) * A(h_s, mu_sun) * beta_scat(h_s) ds
static const float kMultiScatterLUTSize = 32.0f;
Texture3D<float4> MultiScatterLUT;
RWTexture3D<float4> MultiScatterLUTOutput;
// Previous frame's MultiScatterLUT (the ping-pong partner): read by the source bake for the
// cross-frame fixed-point iteration of the isotropic source term.
Texture3D<float4> PreviousMultiScatterLUT;

static const float kPI = 3.14159265f;
static const float kInv4PI = 1.0f / (4.0f * kPI);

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

// Unnormalized Henyey-Greenstein lobe. `CosTheta` is dot(view ray into the scene, toward-sun):
// +1 = looking at the sun (forward-scattering peak). This is the same convention as the
// normalized `HenyeyGreensteinPhaseFunction` used by the cloud/material shaders, which form is
//   (1 - g^2) / (4*pi * (1 + g^2 - 2*g*cos)^1.5).
// Callers here multiply by kInv4PI so the phase integrates to 1 over the sphere; the shared
// `HenyeyGreensteinPhaseFunction` (headers/Scattering.hlsl) uses the opposite (-cos / +2g*cos)
// convention and must not be substituted for this one.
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

// Per-channel scattering coefficient at altitude h (Rayleigh + Mie scattering only, no
// absorption). Used by the multi-scatter LUTs: the isotropic source term scatters light
// but does not absorb it.
float3 GetScattering(float h) {
    return GetRayleighExt(h) + GetMieExt(h);
}

// Atmosphere single+multi scattering integral for an EYE RAY that does NOT enter the
// planet. GetAtmosphereRadiance (below) is the public entry point; it also handles
// below-horizon eye rays.
float3 IntegrateAtmosphereRadiance (float3 RayDir, float3 SunDirection) {
    float3 Origin = float3(0.0f, Atmosphere.PlanetRadius, 0.0f);
    float OriginDotRayDir = dot(Origin, RayDir);
    float AtomDiscriminant = OriginDotRayDir * OriginDotRayDir
        + Atmosphere.AtmosphereRadius * Atmosphere.AtmosphereRadius
        - Atmosphere.PlanetRadius * Atmosphere.PlanetRadius;
    if (AtomDiscriminant < 0.0f) return 0.0f;
    float T_Atmosphere = -OriginDotRayDir + sqrt(AtomDiscriminant);

    // SAFETY: a ray entering the planet would march its interior, where exp(-h/H)
    // overflows to +Inf and the 0 * Inf accumulation yields NaN. The public wrapper never
    // passes such a ray; return black if one slips through.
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

        // The sample point p sits at the step midpoint, so the optical depth from the camera to
        // p is the accumulated depth plus HALF a step. The old code advanced ViewOpticalDepth by
        // the full step before using it, which evaluated the transmittance at the step end and
        // biased the in-scattering towards the far end. The bias is largest where the step is
        // long in optical depth (the horizon ray: blue beta*dt ~ 1.5 on the first step), and it
        // darkened/reddened the horizon band by up to ~2x. Keep accumulating the optical depth
        // per step (midpoint extinction); only the evaluation point moves to the sample.
        float3 ViewOpticalDepthAtSample = ViewOpticalDepth + Extinction * (0.5f * dt);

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

        float3 transmittance = exp(-(ViewOpticalDepthAtSample + sun_optical_depth));
        float CosTheta = dot(RayDir, SunDirection);
        float phase_r = RayleighPhase(CosTheta);
        // HG is the unnormalized lobe (see its definition); normalize it here so Mie scattering
        // matches UE's HenyeyGreensteinPhase (which folds 1/(4*pi) into the function).
        float phase_m = kInv4PI * HenyeyGreenstein(CosTheta, Atmosphere.MiePhaseG);

        float3 RayleighExt = GetRayleighExt(h);
        float3 MieExt = GetMieExt(h);
        // Single scattering: in-scattered sunlight = transmittance * scattering * phase * dt
        radiance += transmittance * (RayleighExt * phase_r + MieExt * phase_m) * dt;

        ViewOpticalDepth += Extinction * dt;
    }

    radiance *= Atmosphere.SolarIrradiance;

    // Multiple scattering (>= 2nd order): sample the precomputed isotropic-source LUT. The
    // camera sits on the planet surface (Origin.y = PlanetRadius), so the LUT's height
    // coordinate is 0 and both zenith cosines are measured against the local up (+y).
    // Both axes use the raw texel-center coordinate (x + 1) / 2: with linear filtering the
    // hardware reconstruction knots sit on the baked slice centers (z + 0.5) / 32, so no
    // half-texel offset applies here (unlike the old 2D-array layer indexing).
    if (Atmosphere.UseMultiScatterLUT != 0) {
        float mu_sun_prime  = sign(SunDirection.y) * sqrt(abs(SunDirection.y));
        float mu_view_prime = sign(RayDir.y) * sqrt(abs(RayDir.y));
        float3 multi = MultiScatterLUT.SampleLevel(LinearEdgeSampler,
            float3(0.0f, (mu_sun_prime + 1.0f) * 0.5f,
                   (mu_view_prime + 1.0f) * 0.5f), 0).rgb;
        radiance += multi;
    }

//   High frequency sunlight is accounted for by DirectionalLight, so we don't need to add it here.
//     float cos_sun = dot(RayDir, SunDirection);
//     float sun_angular_radius = 0.004675f;
//     if (cos_sun > cos(sun_angular_radius)) {
//         radiance += Atmosphere.SolarIrradiance * 20.0f;
//     }

    return radiance;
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
    if (RayDir.y >= -1e-4f) return IntegrateAtmosphereRadiance(RayDir, SunDirection);
    // BELOW-HORIZON eye rays: the planet surface. The old branch (horizon/zenith hue blend
    // * exp(-2.2*depression)) rendered the lower hemisphere as LUMINOUS fake haze — at low
    // sun that painted an orange glow under the clouds, and the reference path tracer
    // (which lights the cloud medium from this cube via path continuation) then gave cloud
    // bases a warm bounce from "underground" that does not physically exist (user-caught:
    // the PT reference is not ground truth while the lower hemisphere is fake). Physical
    // replacement: a Lambertian ground — albedo * (direct sun irradiance through the
    // transmittance LUT + hemispherical diffuse sky) / pi, hazed into the horizon color
    // over the first few degrees of depression (C0 at the horizon; distant ground IS
    // aerial-hazed). A plain black floor was tried before and read as a void — the lit
    // ground is not black, it is the terrain-shaded average under the clouds.
    float depression = asin(clamp(-RayDir.y, 0.0f, 1.0f));
    float3 horizon_dir = normalize(float3(RayDir.x, 1e-4f, RayDir.z));
    float3 horizon_rad = IntegrateAtmosphereRadiance(horizon_dir, SunDirection);
    float3 zenith_rad  = IntegrateAtmosphereRadiance(float3(0.0f, 1.0f, 0.0f), SunDirection);
    float mu_sun = saturate(SunDirection.y);
    float mu_prime = sign(mu_sun) * sqrt(abs(mu_sun));
    float2 tlut_uv = float2(0.0f, (mu_prime + 1.0f) * 0.5f);
    float3 T_sun_ground = (Atmosphere.UseTransmittanceLUT != 0)
        ? exp(-TransmittanceLUT.SampleLevel(LinearEdgeSampler, tlut_uv, 0).rgb)
        : 1.0f.xxx;
    static const float kGroundAlbedo = 0.25f;
    float3 E_direct = Atmosphere.SolarIrradiance * T_sun_ground * mu_sun;
    float3 E_sky = 3.14159265f * 0.5f * (horizon_rad + zenith_rad); // hemispherical diffuse
    float3 L_ground = kGroundAlbedo * (E_direct + E_sky) / 3.14159265f;
    float haze = smoothstep(0.0f, 0.10f, depression); // ~5.7 deg aerial blend into the horizon
    return lerp(horizon_rad, L_ground, haze);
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
// Fully occluded paths need zero transmittance, not an FP16-sized optical-depth spike.
// A finite cap keeps bilinear OD samples across the planet terminator from collapsing
// into a near-binary seam; exp(-50) is already negligible and exceeds valid grazing ODs.
static const float kMaxOpticalDepth = 50.0f;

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

// --- Multi-scatter source (isotropic average) bake ---
// Axis mappings match the transmittance LUT (sqrt on h and mu). 64x64 texels.
static const float kMultiScatterSourceLUTWidth  = 64.0f;
static const float kMultiScatterSourceLUTHeight = 64.0f;

[numthreads(8, 8, 1)]
void BakeMultiScatterSource(uint3 DispatchThreadID : SV_DispatchThreadID) {
    if (DispatchThreadID.x >= kMultiScatterSourceLUTWidth
    || DispatchThreadID.y >= kMultiScatterSourceLUTHeight) return;

    float u = (float(DispatchThreadID.x) + 0.5f) / kMultiScatterSourceLUTWidth;
    float v = (float(DispatchThreadID.y) + 0.5f) / kMultiScatterSourceLUTHeight;
    float h = u * u * (Atmosphere.AtmosphereRadius - Atmosphere.PlanetRadius);
    float mu_sun_prime = v * 2.0f - 1.0f;
    float v_sun = (mu_sun_prime + 1.0f) * 0.5f;

    // Average over all directions of the single-scattered sun radiance at height h. The
    // average phase over the sphere is 1/4pi (both phase functions are normalized) and the
    // average view transmittance is approximated by the vertical one (standard practice).
    //   A(h, mu_sun) = E_sun / 4pi * integral_0^top T_vert(s) * T_sun(s) * beta_scat(h_s) ds
    // Transmittances come from the transmittance LUT (vertical lookup at v = 1 clamps to the
    // top row, mu ~ 0.97 - a ~2% underestimate of the vertical transmittance, acceptable).
    float t_exit = Atmosphere.AtmosphereRadius - (Atmosphere.PlanetRadius + h); // vertical ray
    const int kSteps = 24;
    float dt = t_exit / float(kSteps);
    float3 A = 0.0f;
    for (int i = 0; i < kSteps; i++) {
        float hs = h + (float(i) + 0.5f) * dt;
        float h_frac = saturate(sqrt(hs / (Atmosphere.AtmosphereRadius - Atmosphere.PlanetRadius)));
        float3 t_vert = exp(-TransmittanceLUT.SampleLevel(LinearEdgeSampler, float2(h_frac, 1.0f), 0).rgb);
        float3 t_sun  = exp(-TransmittanceLUT.SampleLevel(LinearEdgeSampler, float2(h_frac, v_sun), 0).rgb);
        A += t_vert * t_sun * GetScattering(hs) * dt;
    }
    A *= Atmosphere.SolarIrradiance / (4.0f * kPI);

    // Cross-frame fixed-point iteration: add the average over all view directions of the
    // PREVIOUS frame's multi-scatter radiance, so higher-order scattering feeds back into
    // the isotropic source and the iteration converges to the full multiple scattering.
    //   A_multi = (1/4pi)∫_4pi M dΩ = (1/2)∫_{-1}^{1} M dmu_view   (azimuth symmetry)
    //           = ∫_{-1}^{1} M(mu')·|mu'| dmu'   (sqrt-mapped mu axis: dmu = 2|mu'| dmu')
    //           ≈ (1/16) Σ_i M(mu'_i)·|mu'_i|    (32 uniform layers)
    // Skipped on the first frame (no history yet) via UsePreviousMultiScatterLUT.
    if (Atmosphere.UsePreviousMultiScatterLUT != 0) {
        float3 A_multi = 0.0f;
        for (int i = 0; i < 32; i++) {
            float mu_v_prime = (float(i) + 0.5f) / 32.0f * 2.0f - 1.0f;
            // (i + 0.5) / 32 is exactly the slice-center coordinate, so the 3D linear
            // interpolation weights 1.0 on the slice - identical to the old per-layer read.
            A_multi += PreviousMultiScatterLUT.SampleLevel(LinearEdgeSampler,
                float3(u, v_sun, (float(i) + 0.5f) / 32.0f), 0).rgb * abs(mu_v_prime);
        }
        A += A_multi / 16.0f;
    }

    MultiScatterSourceLUTOutput[DispatchThreadID.xy] = float4(A, u * u);
}

// --- Multi-scatter LUT bake ---
// 32^3 texels (h x mu_sun x mu_view), sqrt-mapped axes like the transmittance LUT.
// DispatchThreadID.z = mu_view slice.

[numthreads(4, 4, 4)]
void BakeMultiScatterLUT(uint3 DispatchThreadID : SV_DispatchThreadID) {
    if (DispatchThreadID.x >= kMultiScatterLUTSize
    || DispatchThreadID.y >= kMultiScatterLUTSize
    || DispatchThreadID.z >= kMultiScatterLUTSize) return;

    float u = (float(DispatchThreadID.x) + 0.5f) / kMultiScatterLUTSize;
    float v = (float(DispatchThreadID.y) + 0.5f) / kMultiScatterLUTSize;
    float w = (float(DispatchThreadID.z) + 0.5f) / kMultiScatterLUTSize;
    float h = u * u * (Atmosphere.AtmosphereRadius - Atmosphere.PlanetRadius);
    float mu_sun_prime  = v * 2.0f - 1.0f;
    float mu_view_prime = w * 2.0f - 1.0f;
    float mu_view = mu_view_prime * abs(mu_view_prime);

    // Multi-scattered radiance: integral along the view ray of the scattering of the
    // isotropic source A. T_view is accumulated in-march (exact for the discretized path;
    // avoids the two-point LUT difference, whose parallel-ray offset is invalid in
    // spherical geometry).
    float sin_view = sqrt(max(1.0f - mu_view * mu_view, 0.0f));
    float3 p = float3(0.0f, Atmosphere.PlanetRadius + h, 0.0f);
    float3 dir = float3(sin_view, mu_view, 0.0f);
    float b = dot(p, dir);
    float c = dot(p, p) - Atmosphere.PlanetRadius * Atmosphere.PlanetRadius;

    float3 M = 0.0f;
    if (!((b < 0.0f) && (b * b >= c))) {
        float t_exit = -b + sqrt(b * b + Atmosphere.AtmosphereRadius * Atmosphere.AtmosphereRadius - dot(p, p));
        const int kSteps = 24;
        float dt = t_exit / float(kSteps);
        float3 T_view = 1.0f;
        for (int i = 0; i < kSteps; i++) {
            float t = (float(i) + 0.5f) * dt;
            float3 ps = p + dir * t;
            float hs = length(ps) - Atmosphere.PlanetRadius;
            float3 Extinction = GetExtinction(hs);
            // Same step-midpoint transmittance rule as the sky/AP marches: ps is the midpoint,
            // so use half a step of extinction for the sample and advance the full step after.
            float3 T_viewAtSample = T_view * exp(-Extinction * (0.5f * dt));

            float h_frac = saturate(sqrt(hs / (Atmosphere.AtmosphereRadius - Atmosphere.PlanetRadius)));
            // The source LUT's v axis is (mu_sun' + 1) / 2 - exactly this texel's v.
            float3 A = MultiScatterSourceLUT.SampleLevel(LinearEdgeSampler, float2(h_frac, v), 0).rgb;
            M += T_viewAtSample * A * GetScattering(hs) * dt;

            T_view *= exp(-Extinction * dt);
        }
    }

    MultiScatterLUTOutput[DispatchThreadID] = float4(M, 0.0f);
}

// --- Aerial perspective LUT bake ---
// Per-frame, per-camera LUTs (32^3, R16G16B16A16_FLOAT). AerialPerspectiveLUT:
// RGB = in-scattered radiance integrated from the camera to the slice's view depth; A = slice
// index (debug). AerialPerspectiveTransmittanceLUT: RGB = per-channel transmittance over the
// same segment (a float3 cannot fit in the RGBA alpha channel without losing the Rayleigh
// chromaticity of long-range fog). LightingComposition applies them to mesh pixels:
// Radiance = Radiance * T(d) + L_in(d); sky pixels are excluded because the sky already
// integrates the full atmosphere. The depth axis is quadratic-distributed between the camera
// near and far planes (dense near the camera, where the atmosphere changes fastest); the
// sampling side in LightingComposition.hlsl inverts the same mapping. The in-scattering
// integral mirrors GetAtmosphereRadiance (same source term: single scattering plus the
// multi-scatter isotropic source, gated by UseMultiScatterLUT), so at the atmosphere boundary
// the mesh fog converges to the sky color by construction.
static const float kAerialPerspectiveLUTSize = 32.0f;
RWTexture3D<float4> AerialPerspectiveLUTOutput;
RWTexture3D<float4> AerialPerspectiveTransmittanceLUTOutput;

[numthreads(4, 4, 4)]
void BakeAerialPerspective(uint3 DispatchThreadID : SV_DispatchThreadID) {
    if (DispatchThreadID.x >= kAerialPerspectiveLUTSize
    || DispatchThreadID.y >= kAerialPerspectiveLUTSize
    || DispatchThreadID.z >= kAerialPerspectiveLUTSize) return;

    CameraParameters C = View.Camera;
    float2 uv = (float2(DispatchThreadID.xy) + 0.5f) / kAerialPerspectiveLUTSize;
    float2 NDC2 = UVToNDC2(uv);
    float3 RayDir = NDC2ToCameraDirection(C, NDC2);
    // Atmosphere frame: the planet center is at the origin and the surface at
    // y = PlanetRadius (see GetAtmosphereRadiance's hardcoded origin, which corresponds to a
    // camera at world ground level). World space has the ground at y = 0, so the camera
    // position must be lifted by the planet radius before any sphere math - using the raw
    // world position would put the camera 6360 km underground (h ~ -6360000, exp(-h/H)
    // overflows to +Inf, sqrt of negative h in h_frac -> NaN everywhere).
    float3 Origin = NDC2ToCameraOrigin(C, NDC2) + float3(0.0f, Atmosphere.PlanetRadius, 0.0f);
    // A camera below the world ground has no valid outward integral from the planet interior.
    // Use the same surface convention as the dynamic-sky path; accepting the negative near
    // intersection there would otherwise make both the march length and in-scattering negative.
    Origin.y = max(Origin.y, Atmosphere.PlanetRadius);

    // Slice view depth: quadratic distribution (w^2) between the near and far planes.
    float w = (float(DispatchThreadID.z) + 0.5f) / kAerialPerspectiveLUTSize;
    float ViewDepth = lerp(C.NearPlane, C.FarPlane, w * w);

    // The LUT depth axis is the view-axis depth (what the depth buffer reconstructs); off the
    // view axis the same view depth corresponds to a longer Euclidean path (1 / cos(theta)).
    float CosTheta = dot(RayDir, C.Direction);
    float t_slice = ViewDepth / max(CosTheta, 1e-4f);

    // Sphere intersections from the camera: the planet surface and the atmosphere top.
    // Both integrations stop at the nearest boundary and use transmittance over that
    // same clamped segment, so a visible mesh at the planet surface is not discarded.
    float b = dot(Origin, RayDir);
    float c = dot(Origin, Origin) - Atmosphere.PlanetRadius * Atmosphere.PlanetRadius;
    bool hits_ground = (b < 0.0f) && (b * b >= c);
    float t_ground = hits_ground ? (-b - sqrt(b * b - c)) : 1e30f;
    float t_atmosphere = -b + sqrt(max(
        b * b + Atmosphere.AtmosphereRadius * Atmosphere.AtmosphereRadius - dot(Origin, Origin), 0.0f));
    float t_max = max(min(t_slice, min(t_ground, t_atmosphere)), 0.0f);

    float3 InScatteringSingle = 0.0f;
    float3 InScatteringMulti = 0.0f;
    float3 ViewOpticalDepth = 0.0f;
    float3 SunDirection = normalize(Atmosphere.SunDirection);
    const int kSteps = 24;
    float dt = t_max / float(kSteps);
    for (int i = 0; i < kSteps; i++) {
        float t = (float(i) + 0.5f) * dt;
        float3 p = Origin + RayDir * t;
        float h = length(p) - Atmosphere.PlanetRadius;
        float3 Extinction = GetExtinction(h);
        // Sample p is the step midpoint: evaluate the view transmittance there (half a step),
        // then advance the accumulated optical depth by the full step at the end. See the same
        // fix in IntegrateAtmosphereRadiance.
        float3 T_view = exp(-(ViewOpticalDepth + Extinction * (0.5f * dt)));

        // Sun transmittance from the transmittance LUT, identical to GetAtmosphereRadiance
        // (same sqrt-mapped lookup and planet-occlusion rule).
        float p_dot_sun = dot(p, SunDirection);
        float sun_b = p_dot_sun;
        float sun_c = dot(p, p) - Atmosphere.PlanetRadius * Atmosphere.PlanetRadius;
        bool sun_occluded = (sun_b < 0.0f) && (sun_b * sun_b >= sun_c);
        // max(h, 0): |p| - PlanetRadius loses precision near the ground (fp32 ulp of ~6360 km
        // is ~0.5 m), so a camera only a few meters up can compute h slightly negative;
        // sqrt of a negative would poison h_frac with NaN.
        float h_frac = saturate(sqrt(max(h, 0.0f) / (Atmosphere.AtmosphereRadius - Atmosphere.PlanetRadius)));
        float mu_sun = p_dot_sun / length(p);
        float mu_sun_prime = sign(mu_sun) * sqrt(abs(mu_sun));
        float v_sun = (mu_sun_prime + 1.0f) * 0.5f;
        float3 T_sun = 0.0f;
        if (!sun_occluded) {
            T_sun = exp(-TransmittanceLUT.SampleLevel(LinearEdgeSampler, float2(h_frac, v_sun), 0).rgb);
        }

        float CosThetaSun = dot(RayDir, SunDirection);
        // Single scattering (E_sun applied after the march, mirroring GetAtmosphereRadiance).
        InScatteringSingle += T_view * T_sun * dt * (
            GetRayleighExt(h) * RayleighPhase(CosThetaSun)
            + kInv4PI * GetMieExt(h) * HenyeyGreenstein(CosThetaSun, Atmosphere.MiePhaseG));
        // Multiple scattering: isotropic source A(h, mu_sun) from the source LUT. A already
        // includes E_sun and the average phase 1/4pi (see BakeMultiScatterSource), matching the
        // M-LUT integration in BakeMultiScatterLUT.
        if (Atmosphere.UseMultiScatterLUT != 0) {
            float3 A = MultiScatterSourceLUT.SampleLevel(LinearEdgeSampler, float2(h_frac, v_sun), 0).rgb;
            InScatteringMulti += T_view * A * GetScattering(h) * dt;
        }

        ViewOpticalDepth += Extinction * dt;
    }

    float3 InScattering = InScatteringSingle * Atmosphere.SolarIrradiance + InScatteringMulti;

    // Transmittance over the same clamped march segment as the in-scattering integral.
    // Ground-hit meshes still receive their direct and indirect surface radiance.
    float3 T_view = exp(-ViewOpticalDepth);

    AerialPerspectiveLUTOutput[DispatchThreadID] = float4(InScattering, w);
    AerialPerspectiveTransmittanceLUTOutput[DispatchThreadID] = float4(T_view, 0.0f);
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
