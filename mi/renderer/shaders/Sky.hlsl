#include "resources/CommonSamplerResources.hlsl"
#include "shared/SharedView.hlsl"
#include "headers/Camera.hlsl"
#include "headers/Transform.hlsl"
#include "headers/Math.hlsl"
#include "headers/Atmosphere.hlsl"
#include "headers/AerialPerspectiveLUT.hlsl"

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
RWTexture2D<float4> TransmittanceLUTOutput;

// --- Multi-scatter LUTs ---
// MultiScatterSourceLUT (2D 64x64: h x mu_sun): A(h, mu_sun) = average over all directions of
// the single-scattered sun radiance at height h - the "equivalent isotropic source" that
// multiple-scattered light is scattered from (after the first scattering, radiance is nearly
// isotropic; the average phase over the sphere is 1/4pi for both normalized phase functions).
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

    float3 sun_radiance = 0.0f;
    float3 moon_radiance = 0.0f;
    const bool MoonEnabled = any(Atmosphere.MoonIrradiance > 0.0f.xxx);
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

        float3 view_transmittance = exp(-ViewOpticalDepthAtSample);
        float3 sun_optical_depth = GetAtmosphereLightOpticalDepth(p, SunDirection);
        float CosTheta = dot(RayDir, SunDirection);
        float phase_r = RayleighPhase(CosTheta);
        float phase_m = kInv4PI * HenyeyGreenstein(CosTheta, Atmosphere.MiePhaseG);

        float3 RayleighExt = GetRayleighExt(h);
        float3 MieExt = GetMieExt(h);
        sun_radiance += view_transmittance * exp(-sun_optical_depth)
            * (RayleighExt * phase_r + MieExt * phase_m) * dt;

        if (MoonEnabled) {
            float3 MoonDirection = normalize(Atmosphere.MoonDirection);
            float3 moon_optical_depth = GetAtmosphereLightOpticalDepth(p, MoonDirection);
            float MoonCosTheta = dot(RayDir, MoonDirection);
            float MoonPhaseR = RayleighPhase(MoonCosTheta);
            float MoonPhaseM = kInv4PI * HenyeyGreenstein(MoonCosTheta, Atmosphere.MiePhaseG);
            moon_radiance += view_transmittance * exp(-moon_optical_depth)
                * (RayleighExt * MoonPhaseR + MieExt * MoonPhaseM) * dt;
        }

        ViewOpticalDepth += Extinction * dt;
    }

    float3 radiance = sun_radiance * Atmosphere.SolarIrradiance
        + moon_radiance * Atmosphere.MoonIrradiance;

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

    // Airglow and unresolved starlight persist after astronomical twilight. Their
    // low-frequency environment term is independent of the direct-light fades;
    // the longer emission path near the horizon gives a gentle brightness lift.
    float NightHorizon = pow(1.0f - saturate(RayDir.y), 4.0f);
    radiance += Atmosphere.NightSkyRadiance * (1.0f + 0.5f * NightHorizon);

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
    float3 MoonDirection = normalize(Atmosphere.MoonDirection);
    float3 T_moon_ground = exp(-GetAtmosphereLightOpticalDepth(
        float3(0.0f, Atmosphere.PlanetRadius, 0.0f), MoonDirection));
    E_direct += Atmosphere.MoonIrradiance * T_moon_ground * saturate(MoonDirection.y);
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

// --- Incremental aerial perspective LUT bakes ---
// Both tables have 32 quadratic distance slices. A normal frame updates two
// slices (1/16 of the texels); the one-shot rebake CVar dispatches all slices.
// The camera table uses a full-sphere direction, so camera rotation does not
// change its coordinates. Its origin still follows the camera position.
[[vk::image_format("rgba16f")]]
RWTexture3D<float4> AerialPerspectiveLUTOutput;
[[vk::image_format("rgba16f")]]
RWTexture3D<float4> AerialPerspectiveTransmittanceLUTOutput;

[numthreads(4, 4, 2)]
void BakeAerialPerspective(uint3 DispatchThreadID : SV_DispatchThreadID) {
    if (DispatchThreadID.x >= kCameraAerialDirectionSize
    || DispatchThreadID.y >= kCameraAerialDirectionSize) return;
    uint DepthSlice = (Atmosphere.AerialUpdateSliceOffset + DispatchThreadID.z)
        % uint(kAerialPerspectiveDepthSize);

    CameraParameters C = View.Camera;
    float2 uv = (float2(DispatchThreadID.xy) + 0.5f) / kCameraAerialDirectionSize;
    float3 RayDirection = DecodeCameraAerialDirection(uv);
    float w = (float(DepthSlice) + 0.5f) / kAerialPerspectiveDepthSize;
    float Distance = DecodeAerialPerspectiveDistance(w);
    AerialPerspectiveSegment Segment = EvaluateAerialPerspectiveSegment(
        NDC2ToCameraOrigin(C, 0.0f.xx), RayDirection, Distance);
    uint3 OutputTexel = uint3(DispatchThreadID.xy, DepthSlice);
    AerialPerspectiveLUTOutput[OutputTexel] = float4(Segment.InScattering, w);
    AerialPerspectiveTransmittanceLUTOutput[OutputTexel] = float4(Segment.Transmittance, 0.0f);
}

// The reflection table shares the distance axis and update cursor. Its origin
// is the fixed sea-level approximation and its directions cover only +Y.
[[vk::image_format("rgba16f")]]
RWTexture3D<float4> LiquidReflectionAerialPerspectiveLUTOutput;
[[vk::image_format("rgba16f")]]
RWTexture3D<float4> LiquidReflectionAerialPerspectiveTransmittanceLUTOutput;

[numthreads(4, 4, 2)]
void BakeLiquidReflectionAerialPerspective(uint3 DispatchThreadID : SV_DispatchThreadID) {
    if (DispatchThreadID.x >= kLiquidReflectionAerialDirectionSize
    || DispatchThreadID.y >= kLiquidReflectionAerialDirectionSize) return;
    uint DepthSlice = (Atmosphere.AerialUpdateSliceOffset + DispatchThreadID.z)
        % uint(kAerialPerspectiveDepthSize);

    float2 uv = (float2(DispatchThreadID.xy) + 0.5f) / kLiquidReflectionAerialDirectionSize;
    float3 RayDirection = DecodeLiquidReflectionAerialDirection(uv);
    float w = (float(DepthSlice) + 0.5f) / kAerialPerspectiveDepthSize;
    float Distance = DecodeAerialPerspectiveDistance(w);
    AerialPerspectiveSegment Segment = EvaluateAerialPerspectiveSegment(
        float3(0.0f, 0.0f, 0.0f), RayDirection, Distance);
    uint3 OutputTexel = uint3(DispatchThreadID.xy, DepthSlice);
    LiquidReflectionAerialPerspectiveLUTOutput[OutputTexel] = float4(Segment.InScattering, w);
    LiquidReflectionAerialPerspectiveTransmittanceLUTOutput[OutputTexel] =
        float4(Segment.Transmittance, 0.0f);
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
