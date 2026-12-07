// Composites the liquid layer over the radiance behind it, then the sorted
// translucent fragments in front of the liquid over that result.
//
// The liquid layer is premultiplied and temporally accumulated: rgb is the
// color of the liquid times its coverage, alpha the coverage. The radiance
// behind it is the binary layer (opaque and masked), after its own temporal
// accumulation. Both are evaluated on the un-jittered pixel grid, so the
// composite is a plain per-pixel blend.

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
    RWRadianceTexture[tid] = float4(
        Front.rgb + (1.0f - saturate(Front.a)) * liquid_result, Radiance.a);
}
