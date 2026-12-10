// Composites the liquid layer over the radiance behind it, then the sorted
// translucent fragments in front of the liquid over that result.
//
// The liquid layer is premultiplied: rgb is the color of the liquid times its
// coverage, alpha the coverage. The radiance behind it is the binary layer
// (opaque and masked). All current jittered samples are blended here, then the
// complete result is resolved once by TAA.

Texture2D<float4> LiquidLayerTexture;
Texture2D<float4> RadianceTexture;
Texture2D<float4> TranslucentFrontTexture;

[[vk::image_format("rgba16f")]]
RWTexture2D<float4> RWRadianceTexture;

[numthreads(8, 8, 1)]
void LiquidComposite(uint2 tid : SV_DispatchThreadID) {
    uint width, height;
    RWRadianceTexture.GetDimensions(width, height);
    if (any(tid >= uint2(width, height))) return;
    float4 Liquid = max(LiquidLayerTexture.Load(uint3(tid, 0)), 0.0f);
    float4 Radiance = RadianceTexture.Load(uint3(tid, 0));
    float4 Front = max(TranslucentFrontTexture.Load(uint3(tid, 0)), 0.0f);
    float3 liquid_result = Liquid.rgb + (1.0f - saturate(Liquid.a)) * Radiance.rgb;
    // TAA treats sky as alpha zero. Liquid or translucent coverage over that
    // sky is still a surface and uses its own front-layer motion.
    float surface_mask = max(saturate(Radiance.a), max(saturate(Liquid.a), saturate(Front.a)));
    RWRadianceTexture[tid] = float4(
        Front.rgb + (1.0f - saturate(Front.a)) * liquid_result, surface_mask);
}
