// Shading of the liquid layer of a pixel.
//
// The pass shades liquid over the current binary radiance. At a liquid pixel,
// the view ray bends at the surface and samples the binary layer at one offset
// UV. The offset is capped at the film boundary. A sample in front of the liquid
// rejects the whole offset, matching Photon's inexpensive refraction fallback.
// Absorption uses the original layer distance, and the liquid gains scattered
// light on the way. The pass writes the radiance leaving the surface toward the
// camera, with alpha 1. A separately traced mirror reflection arrives without
// its Fresnel multiplier and is combined with the transmitted radiance here.
// LiquidComposite and the final TAA consume this result. A pixel without liquid
// gets zero.
//
// The surface is uneven. The normal of its face is tilted by the slope of a
// pattern of waves that lies on the horizontal plane and is fixed to the
// world.
#include "headers/Camera.hlsl"
#include "headers/AerialPerspectiveLUT.hlsl"
#include "headers/LiquidSurface.hlsl"
#include "resources/CommonSamplerResources.hlsl"

// The layer the raster pass of the liquid wrote. Its alpha is the coverage of
// the liquid.
Texture2D<float4> LayerTexture;
// xyz: the normal of the face of the liquid surface, mapped to 0..1.
Texture2D<float4> LiquidNormalTexture;
// xyz: the resolved wave normal; a: the liquid coverage.
Texture2D<float4> LiquidShadingNormalTexture;
// Denoised mirror radiance without its Fresnel multiplier.
Texture2D<float4> ReflectionRadianceTexture;
// Reversed-Z depth of the liquid surface and of the binary layer.
Texture2D<float> LiquidDepthTexture;
Texture2D<float> DepthTexture;
// The current jittered radiance of the binary layer, and the sorted translucent
// fragments behind the liquid surface.
Texture2D<float4> RadianceTexture;
Texture2D<float4> TranslucentUnderTexture;
// Camera-to-liquid aerial perspective. The binary radiance already contains
// atmospheric scattering all the way to the underlying binary surface.
Texture3D<float4> AerialPerspectiveLUT;
Texture3D<float4> AerialPerspectiveTransmittanceLUT;

[[vk::image_format("rgba16f")]]
RWTexture2D<float4> RWShadedTexture;

// The refractive index of water. The ray enters the liquid.
static const float kAirToLiquidRefractiveIndex = 1.0f / 1.333f;

// Exact unpolarized dielectric Fresnel for a ray entering water from air.
float LiquidFresnel(float cos_incident) {
    const float ior = 1.333f;
    cos_incident = saturate(cos_incident);
    float sin_transmitted2 = (1.0f - cos_incident * cos_incident) / (ior * ior);
    float cos_transmitted = sqrt(saturate(1.0f - sin_transmitted2));
    float rs = (cos_incident - ior * cos_transmitted)
             / max(cos_incident + ior * cos_transmitted, 1e-6f);
    float rp = (cos_transmitted - ior * cos_incident)
             / max(cos_transmitted + ior * cos_incident, 1e-6f);
    return 0.5f * (rs * rs + rp * rp);
}

// Whether one proposed refraction sample is on the film and shows the binary
// layer behind the source water surface. The depths are reversed-Z: what lies
// in front has the larger depth. Photon uses the same single depth rejection,
// without trying to rescue a partial offset by walking along the screen.
bool RefractionSampleIsValid(CameraParameters C, float2 uv, float surface_depth) {
    int2 texel = int2(floor(uv * C.FilmDimensions));
    if (any(uint2(texel) >= C.FilmDimensions)) return false;
    return DepthTexture.Load(uint3(texel, 0)).r <= surface_depth;
}

// Largest fraction of one UV offset that keeps its target on the film. Both
// axes use the same fraction, so the offset direction stays unchanged and its
// length approaches zero continuously at the nearest screen boundary.
float RefractionOffsetScaleToFilm(float base, float offset, float lower, float upper) {
    if (offset > 0.0f) return (upper - base) / offset;
    if (offset < 0.0f) return (lower - base) / offset;
    return 1e30f;
}

[numthreads(8, 8, 1)]
void LiquidShading(uint2 tid : SV_DispatchThreadID) {
    CameraParameters C = GetActiveCamera();
    if (any(tid >= C.FilmDimensions)) return;

    // Every texel is written: nothing of an earlier frame stays behind.
    if (LayerTexture.Load(uint3(tid, 0)).a <= 0.0f) {
        RWShadedTexture[tid] = 0.0f.xxxx;
        return;
    }

    // The point of the liquid surface the pixel shows, and the view ray that
    // reaches it.
    float2 uv = (float2(tid) + 0.5f) * C.InvFilmDimensions;
    float liquid_depth = LiquidDepthTexture.Load(uint3(tid, 0)).r;
    float liquid_linear_depth = ReversedZDepthToLinearDepth(C, liquid_depth);
    float3 render_position = RecoverRenderPositionNDC2(C, UVToNDC2(uv), liquid_linear_depth);
    float3 view = normalize(render_position - C.RenderPosition);

    // The depth of the binary layer behind the surface, along the axis of the
    // camera. It is the far plane where the layer has nothing there.
    float bottom_depth = DepthTexture.Load(uint3(tid, 0)).r;
    float depth_gap = max(ReversedZDepthToLinearDepth(C, bottom_depth) - liquid_linear_depth, 0.0f);

    // The face is seen from either side: its normal faces the viewer.
    float3 flat_normal = normalize(LiquidNormalTexture.Load(uint3(tid, 0)).xyz * 2.0f - 1.0f);
    if (dot(flat_normal, view) > 0.0f) flat_normal = -flat_normal;

    // A surface that faces down toward the viewer, with nothing of the binary
    // layer behind it: the viewer is under the liquid and looks up through its
    // surface into the sky. The depth behind is the far plane then, so the way
    // up to the surface is taken to be one thickness instead (Limits.y).
    bool under_surface = flat_normal.y < 0.0f && bottom_depth <= 0.0f;

    // Reflection and refraction share the normal resolved once for this frame.
    float3 normal = normalize(LiquidShadingNormalTexture.Load(uint3(tid, 0)).xyz);

    // Photon displaces the background only by the wave-induced tangent normal,
    // capped to an 8 m layer and divided by view distance. The full Snell ray
    // still determines absorption, but it does not add a large grazing-angle
    // screen offset that would fail near the film boundary.
    float3 refracted = refract(view, normal, kAirToLiquidRefractiveIndex);
    float axial_travel = max(dot(refracted, C.Direction), 0.1f);
    float offset_depth_gap = min(depth_gap / max(dot(view, C.Direction), 0.1f), UB.WaveOrigin.z);
    float view_distance = max(length(render_position - C.RenderPosition), 1.0f);
    float3 wave_tilt = normal - flat_normal * dot(normal, flat_normal);
    float2 normal_screen = float2(
        dot(wave_tilt, C.NormalizedRight), -dot(wave_tilt, C.NormalizedUp));
    float2 offset_uv = normal_screen * (0.1f * UB.Waves.y * offset_depth_gap / view_distance);
    float2 offset_pixels = offset_uv * C.FilmDimensions;
    float offset_length = length(offset_pixels);
    if (offset_length > UB.Limits.x) offset_pixels *= UB.Limits.x / max(offset_length, 1e-6f);
    offset_uv = offset_pixels * C.InvFilmDimensions;
    // Binary radiance and liquid share the current jittered raster grid.
    float2 surface_uv = uv;
    float2 lower_uv = 0.5f * C.InvFilmDimensions;
    float2 upper_uv = 1.0f - lower_uv;
    float2 boundary_scale = float2(
        RefractionOffsetScaleToFilm(surface_uv.x, offset_uv.x, lower_uv.x, upper_uv.x),
        RefractionOffsetScaleToFilm(surface_uv.y, offset_uv.y, lower_uv.y, upper_uv.y));
    float boundary_fraction = saturate(min(boundary_scale.x, boundary_scale.y));
    // Squaring the available fraction keeps the target inside the film. A
    // direct clamp would gather many source pixels onto the same edge row.
    offset_uv *= boundary_fraction * boundary_fraction;
    float2 sample_uv = surface_uv + offset_uv;
    // From under the surface there is nothing to refract on the film. Above
    // it, reject the entire offset when its one target sample is invalid.
    if (under_surface || !RefractionSampleIsValid(C, sample_uv, liquid_depth)) {
        sample_uv = surface_uv;
    }

    // Photon keeps the original layer distance for absorption even when the
    // background sample moves or falls back. Recomputing it from the sampled
    // texel makes occlusion cutoffs change the water color itself.
    float path = under_surface
        ? UB.Limits.y / max(dot(view, C.Direction), 0.1f)
        : max(ReversedZDepthToLinearDepth(C, bottom_depth) - liquid_linear_depth, 0.0f) / axial_travel;
    float4 under = TranslucentUnderTexture.SampleLevel(LinearEdgeSampler, sample_uv, 0.0f);
    float3 binary = RadianceTexture.SampleLevel(LinearEdgeSampler, sample_uv, 0.0f).rgb;
    float3 behind = under.rgb + (1.0f - saturate(under.a)) * binary;

    float3 transmittance = exp(-UB.Absorption.xyz * path);
    float3 water_scattering = (1.0f - transmittance) * UB.Scattering.xyz;

    float3 aerial_in_scattering = 0.0f.xxx;
    float3 aerial_transmittance = 1.0f.xxx;
    if (!under_surface && UB.Limits.z != 0.0f) {
        float2 direction_uv = EncodeCameraAerialDirection(view);
        float distance_w = EncodeAerialPerspectiveDistance(length(render_position - C.RenderPosition));
        float3 uvw = float3(direction_uv, distance_w);
        aerial_in_scattering = AerialPerspectiveLUT.SampleLevel(LinearEdgeSampler, uvw, 0.0f).rgb;
        aerial_transmittance = AerialPerspectiveTransmittanceLUT.SampleLevel(
            LinearEdgeSampler, uvw, 0.0f).rgb;
    }

    // The binary background is already fogged from the camera to its bottom
    // surface. Removing the camera-to-liquid in-scattering leaves exactly the
    // part that still needs to pass through the liquid and the near air segment.
    float3 behind_at_liquid = max(behind - aerial_in_scattering, 0.0f.xxx);
    float3 radiance = transmittance * behind_at_liquid + aerial_transmittance * water_scattering;

    // Reflection and transmission share the surface energy. The underside
    // approximation predates medium tracking and keeps its existing result.
    float reflection_weight = under_surface ? 0.0f
        : saturate(LiquidFresnel(dot(normal, -view)) * UB.Waves.w);
    float3 reflection = ReflectionRadianceTexture.Load(uint3(tid, 0)).rgb * aerial_transmittance;
    radiance = lerp(radiance, reflection, reflection_weight) + aerial_in_scattering;
    RWShadedTexture[tid] = float4(radiance, 1.0f);
}
