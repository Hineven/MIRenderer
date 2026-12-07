/*
 * Resolves the shared shading normal of the liquid surface once per frame.
 * Reflection, refraction and the later reflection denoiser consume this same
 * normal; alpha carries the liquid coverage for those consumers.
 */
#include "headers/Camera.hlsl"
#include "headers/LiquidSurface.hlsl"

Texture2D<float4> LayerTexture;
Texture2D<float4> LiquidNormalTexture;
Texture2D<float> LiquidDepthTexture;

[[vk::image_format("rgba16f")]]
RWTexture2D<float4> RWLiquidShadingNormalTexture;

[numthreads(8, 8, 1)]
void LiquidSurfaceResolve(uint2 tid : SV_DispatchThreadID) {
    CameraParameters C = GetActiveCamera();
    if (any(tid >= C.FilmDimensions)) return;

    float coverage = LayerTexture.Load(uint3(tid, 0)).a;
    float liquid_depth = LiquidDepthTexture.Load(uint3(tid, 0)).r;
    if (coverage <= 0.0f || liquid_depth <= 0.0f) {
        RWLiquidShadingNormalTexture[tid] = 0.0f.xxxx;
        return;
    }

    float2 uv = (float2(tid) + 0.5f) * C.InvFilmDimensions;
    float liquid_linear_depth = ReversedZDepthToLinearDepth(C, liquid_depth);
    float3 render_position = RecoverRenderPositionNDC2(C, UVToNDC2(uv), liquid_linear_depth);
    float3 view = normalize(render_position - C.RenderPosition);

    float3 flat_normal = normalize(LiquidNormalTexture.Load(uint3(tid, 0)).xyz * 2.0f - 1.0f);
    if (dot(flat_normal, view) > 0.0f) flat_normal = -flat_normal;
    float3 normal = ResolveLiquidWaveNormal(
        flat_normal, view, render_position, liquid_linear_depth, C.FilmPixelWorldSize.y
    );
    RWLiquidShadingNormalTexture[tid] = float4(normal, coverage);
}
