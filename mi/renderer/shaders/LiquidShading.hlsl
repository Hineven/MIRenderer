// Shading of the liquid layer of a pixel.
//
// The pass runs once the binary layer is temporally resolved. A pixel that
// holds liquid (the alpha of its texel of the layer texture) shows the
// radiance behind it through the body of the liquid: the view ray bends at
// the surface, reads the radiance of the binary layer where the bent ray
// reaches the depth of that layer, loses part of it on its way through the
// liquid and gains the light scattered inside the liquid. The end of the
// bent ray lies where the liquid is seen on the film; where the way to it
// leaves the liquid, the pixel shows the liquid up to that point instead.
// What the pass writes is the radiance that leaves the surface toward the
// camera, with alpha 1. A separately traced mirror reflection arrives without
// its Fresnel multiplier and is combined with the transmitted radiance here.
// The temporal resolve and the composite of the layer take it from there. A
// pixel without liquid gets zero.
//
// The surface is uneven. The normal of its face is tilted by the slope of a
// pattern of waves that lies on the horizontal plane and is fixed to the
// world.
#include "headers/Camera.hlsl"
#include "headers/LiquidSurface.hlsl"
#include "resources/BlueNoiseResources.hlsl"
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
// The radiance of the binary layer, temporally resolved, and the sorted
// translucent fragments behind the liquid surface.
Texture2D<float4> RadianceTexture;
Texture2D<float4> TranslucentUnderTexture;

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

// The way from the surface of a pixel to the end of its refracted ray is

// walked in this many equal steps. The step that first leaves the liquid is
// halved this many times towards the one before it.
static const int kRefractionSteps = 8;
static const int kRefractionRefinements = 3;

// Whether the refracted ray of a pixel can end at a point of the film: the
// point lies on the film, the liquid is seen there, and what the binary layer
// shows there lies behind the surface of the pixel. The depths are
// reversed-Z: what lies in front has the larger depth.
bool RefractionEndsAt(CameraParameters C, float2 uv, float surface_depth) {
    int2 texel = int2(floor(uv * C.FilmDimensions));
    if (any(uint2(texel) >= C.FilmDimensions)) return false;
    if (LayerTexture.Load(uint3(texel, 0)).a <= 0.0f) return false;
    return DepthTexture.Load(uint3(texel, 0)).r <= surface_depth;
}

// How far along `offset` the refracted ray of a pixel still ends in the
// liquid, as a fraction of the offset. The end of the ray may lie past the
// shore of the liquid or on something standing in it. The pixel then shows
// the liquid up to the last point of the way that lies in it, so the offset
// shrinks towards such a place instead of dropping to nothing at once.
float RefractionReach(CameraParameters C, float2 surface_uv, float2 offset, float surface_depth) {
    float last_inside = 0.0f;
    float first_outside = 1.0f;
    [unroll]
    for (int step = 1; step <= kRefractionSteps; ++step) {
        float candidate = float(step) / float(kRefractionSteps);
        if (!RefractionEndsAt(C, surface_uv + offset * candidate, surface_depth)) {
            first_outside = candidate;
            break;
        }
        last_inside = candidate;
    }
    if (last_inside < 1.0f) {
        [unroll]
        for (int refinement = 0; refinement < kRefractionRefinements; ++refinement) {
            float candidate = 0.5f * (last_inside + first_outside);
            if (RefractionEndsAt(C, surface_uv + offset * candidate, surface_depth)) last_inside = candidate;
            else first_outside = candidate;
        }
    }
    return last_inside;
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

    // The view ray through the liquid. The binary layer behind the surface is
    // taken as a plane perpendicular to the axis of the camera: the bent ray
    // reaches it after the depth gap of the pixel along that axis.
    float3 refracted = refract(view, normal, kAirToLiquidRefractiveIndex);
    float axial_travel = max(dot(refracted, C.Direction), 0.1f);
    // Limit only the distance that drives the screen-space offset. Absorption
    // below still uses the actual layer distance. Photon caps this at 8 m to
    // avoid large excursions into unrelated silhouettes on distant water.
    float offset_depth_gap = min(depth_gap, UB.WaveOrigin.z);
    float3 exit_position = render_position + refracted * (offset_depth_gap / axial_travel);
    float4 exit_clip = mul(C.RenderToNDC, float4(exit_position, 1.0f));
    float2 exit_uv = NDC2ToUV(exit_clip.xy / max(exit_clip.w, 1e-6f));

    // The binary layer is resolved on the grid without the jitter, and the
    // surface of this pixel lies on it where the raster pass of this frame
    // put it, not at the center of the pixel.
    float2 surface_uv = uv - 0.5f * float2(C.Jitter.x, -C.Jitter.y);
    float2 offset_pixels = (exit_uv - uv) * UB.Waves.y * C.FilmDimensions;
    float offset_length = length(offset_pixels);
    if (offset_length > UB.Limits.x) offset_pixels *= UB.Limits.x / max(offset_length, 1e-6f);
    float2 offset_uv = offset_pixels * C.InvFilmDimensions;
    // From under the surface there is nothing to refract on the film: the sky is seen straight up.
    float reach = under_surface ? 0.0f : RefractionReach(C, surface_uv, offset_uv, liquid_depth);

    // Fade the offset out with a continuous vignette. The requested target
    // gives one weight against the film edge, and the reach gives another for
    // the occlusion walk. Blue noise perturbs only the transition of a
    // weight: at 0 and 1 it has no effect. With the liquid TAA the noise
    // changes every frame and temporal accumulation smooths the transition;
    // without it the transition stays deterministic. A zero width leaves
    // both weights unmodified.
    float effective_reach = reach;
    if (reach > 0.0f && UB.Limits.z > 0.0f) {
        float2 target_pixel = (surface_uv + offset_uv) * C.FilmDimensions;
        float2 edge_distance = min(target_pixel, float2(C.FilmDimensions) - target_pixel);
        float edge = saturate(min(edge_distance.x, edge_distance.y) / UB.Limits.z);
        float edge_noise = 0.0f;
        float occlusion_noise = 0.0f;
        if (UB.Limits.w > 0.0f) {
            edge_noise = SampleBlueNoise(tid & 127u, GetViewFrameIndex()) - 0.5f;
            occlusion_noise = SampleBlueNoise(tid & 127u, GetViewFrameIndex() + 1u) - 0.5f;
        }
        float edge_transition = saturate(edge + edge_noise * (edge * (1.0f - edge)));
        float reach_transition = saturate(reach + occlusion_noise * (reach * (1.0f - reach)));
        effective_reach = reach * smoothstep(0.0f, 1.0f, edge_transition)
                               * smoothstep(0.0f, 1.0f, reach_transition);
    }
    float2 sample_uv = surface_uv + offset_uv * effective_reach;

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
    float3 radiance = transmittance * behind + (1.0f - transmittance) * UB.Scattering.xyz;

    // Reflection and transmission share the surface energy. The underside
    // approximation predates medium tracking and keeps its existing result.
    float reflection_weight = under_surface ? 0.0f
        : saturate(LiquidFresnel(dot(normal, -view)) * UB.Waves.w);
    float3 reflection = ReflectionRadianceTexture.Load(uint3(tid, 0)).rgb;
    radiance = lerp(radiance, reflection, reflection_weight);
    RWShadedTexture[tid] = float4(radiance, 1.0f);
}
